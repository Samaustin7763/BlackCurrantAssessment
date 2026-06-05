"""Configuration: paths, environment, and the source registry (sources.yaml)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

# Repo root = two levels up from this file (src/techradar/config.py).
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "techradar.db"
CHROMA_DIR = DATA_DIR / "chroma"
SOURCES_YAML = ROOT / "config" / "sources.yaml"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def env_bool(key: str, default: bool = False) -> bool:
    return env(key, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class SourceConfig:
    name: str
    connector: str
    bucket: str
    enabled: bool
    cadence: str
    storage_mode: str
    fetch: dict[str, Any] = field(default_factory=dict)
    request_delay_seconds: float = 3.0
    default_lookback_days: int = 365


def load_sources() -> dict[str, SourceConfig]:
    raw = yaml.safe_load(SOURCES_YAML.read_text())
    defaults = raw.get("defaults", {})
    out: dict[str, SourceConfig] = {}
    for name, blk in raw.get("sources", {}).items():
        out[name] = SourceConfig(
            name=name,
            connector=blk["connector"],
            bucket=blk["bucket"],
            enabled=blk.get("enabled", True),
            cadence=blk.get("cadence", "manual"),
            storage_mode=blk.get("storage_mode", "abstract_only"),
            fetch=blk.get("fetch", {}),
            request_delay_seconds=blk.get(
                "request_delay_seconds", defaults.get("request_delay_seconds", 3.0)
            ),
            default_lookback_days=blk.get(
                "default_lookback_days", defaults.get("default_lookback_days", 365)
            ),
        )
    return out
