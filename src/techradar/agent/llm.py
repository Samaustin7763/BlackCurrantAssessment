"""Pluggable LLM provider. Default: Groq (llama-3.3-70b-versatile). Ollama and Anthropic
are wired behind the same interface so the agent code is provider-agnostic.

Select with TECHRADAR_LLM_PROVIDER = groq | ollama | anthropic.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from ..config import env


class LLMError(RuntimeError):
    pass


class LLMProvider(ABC):
    name = "base"

    @abstractmethod
    def generate(self, system: str, user: str, temperature: float = 0.2,
                 max_tokens: int = 1800, json_mode: bool = False) -> str:
        ...

    def generate_json(self, system: str, user: str, temperature: float = 0.1,
                      max_tokens: int = 1800) -> dict:
        sys = system + "\n\nRespond with a single valid JSON object and nothing else."
        # Try strict JSON mode first; some providers 400 if the model emits non-JSON, so
        # fall back to plain generation + lenient extraction rather than failing the run.
        try:
            raw = self.generate(sys, user, temperature=temperature,
                                max_tokens=max_tokens, json_mode=True)
            return _parse_json(raw)
        except Exception:
            raw = self.generate(sys, user, temperature=temperature,
                                max_tokens=max_tokens, json_mode=False)
            return _parse_json(raw)


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw).rstrip("`").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Scan for the first balanced {...} object that parses (handles prose around the JSON).
    start = raw.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = raw.find("{", start + 1)
    raise LLMError(f"Could not parse JSON from model output: {raw[:200]}")


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self):
        key = env("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY not set. Add it to .env or switch TECHRADAR_LLM_PROVIDER.")
        from groq import Groq

        self.client = Groq(api_key=key)
        self.model = env("GROQ_MODEL", "llama-3.3-70b-versatile")

    def generate(self, system, user, temperature=0.2, max_tokens=1800, json_mode=False) -> str:
        kw = {}
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature, max_tokens=max_tokens, **kw,
        )
        return resp.choices[0].message.content or ""


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self):
        import requests

        self.requests = requests
        self.host = env("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.model = env("OLLAMA_MODEL", "llama3.1:8b")

    def generate(self, system, user, temperature=0.2, max_tokens=1800, json_mode=False) -> str:
        payload = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        r = self.requests.post(f"{self.host}/api/chat", json=payload, timeout=300)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self):
        key = env("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY not set.")
        import anthropic

        self.client = anthropic.Anthropic(api_key=key)
        self.model = env("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")

    def generate(self, system, user, temperature=0.2, max_tokens=1800, json_mode=False) -> str:
        if json_mode:
            user += "\n\nReturn only a valid JSON object."
        msg = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


_PROVIDERS = {"groq": GroqProvider, "ollama": OllamaProvider, "anthropic": AnthropicProvider}


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or env("TECHRADAR_LLM_PROVIDER", "groq")).lower()
    if name not in _PROVIDERS:
        raise LLMError(f"Unknown LLM provider: {name}")
    return _PROVIDERS[name]()
