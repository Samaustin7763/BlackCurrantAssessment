"""Multi-step research agent.

Pipeline (not a single retrieve-then-generate call):
  1. DECOMPOSE the query into sub-questions and ROUTE each to a KB bucket.
  2. RETRIEVE per sub-question, bucket-scoped (records the KB-vs-web resolution path).
  3. ITERATE once: propose follow-up queries from intermediate findings and retrieve them.
  4. ASSEMBLE context deduped + ordered by source priority, with staleness flags inline.
  5. SYNTHESIZE a structured brief, explicitly reconciling regulatory vs. research sources.
  6. FRESHNESS CHECK: any evidence resting on a stale source is flagged in the brief.
"""
from __future__ import annotations

import re
from typing import Optional

from ..rag.retrieve import Hit, Retriever

_TAG = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    """Strip stray HTML/markup so noisy full-text chunks don't derail the LLM."""
    return re.sub(r"\s+", " ", _TAG.sub(" ", text)).strip()
from .brief import Citation, Conflict, Evidence, ResearchBrief
from .llm import LLMProvider, get_provider

MAX_CONTEXT_CHUNKS = 18
SNIPPET_CHARS = 600

DECOMPOSE_SYS = (
    "You are a research planner for an energy-systems and AI-infrastructure knowledge base. "
    "The KB has three buckets: 'research' (academic papers from ArXiv), 'regulatory' "
    "(FERC/DOE rules and notices from the US Federal Register), and 'practitioner' "
    "(open-source tools and repositories from GitHub). "
    "Break the user's topic into 2-4 focused sub-questions. Route each to the single most "
    "appropriate bucket, or 'all' when it needs evidence from more than one."
)
DECOMPOSE_USER = (
    'Topic: "{q}"\n\nReturn JSON: '
    '{{"sub_questions":[{{"question":"...","bucket":"research|regulatory|practitioner|all"}}]}}'
)

FOLLOWUP_SYS = (
    "You refine a research plan. Given the titles already retrieved, propose up to 2 follow-up "
    "search queries that would fill clear gaps (e.g. a regulatory angle missing from technical "
    "findings, or vice-versa). If coverage is adequate, return an empty list."
)
FOLLOWUP_USER = (
    'Topic: "{q}"\nRetrieved so far:\n{titles}\n\n'
    'Return JSON: {{"followups":[{{"query":"...","bucket":"research|regulatory|practitioner|all"}}]}}'
)

SYNTH_SYS = (
    "You are a domain analyst writing a research brief an expert can act on immediately. "
    "Use ONLY the provided context items, each tagged [C#] with its bucket and a STALE marker "
    "when outdated. Cite every claim with the [C#] labels it rests on. When regulatory and "
    "research sources conflict or align on the same point, surface it explicitly. Treat "
    "regulatory sources as authoritative for compliance/policy and research sources as "
    "authoritative for technical mechanism. Never present a STALE regulatory item as current "
    "guidance — if you must mention it, say it is superseded/outdated. "
    "Use ONLY the [C#] labels that appear in the provided context — never invent context items "
    "or citation labels that are not listed."
)
SYNTH_USER = (
    'Topic: "{q}"\n\nContext items:\n{context}\n\n'
    "Return JSON with keys: "
    '"key_findings":[str], '
    '"evidence":[{{"finding":str,"citations":[\"C#\"]}}], '
    '"conflicts":[{{"topic":str,"regulatory_position":str,"research_position":str,"assessment":str}}], '
    '"confidence_notes":str, "gaps":[str], "follow_up_queries":[str]'
)


class ResearchAgent:
    def __init__(self, retriever: Optional[Retriever] = None, provider: Optional[LLMProvider] = None):
        self.retriever = retriever or Retriever()
        self.provider = provider or get_provider()
        self.available_buckets = self.retriever.index.buckets() or ["research", "regulatory"]

    # ---- step 1 ----
    def _decompose(self, query: str) -> list[dict]:
        try:
            data = self.provider.generate_json(DECOMPOSE_SYS, DECOMPOSE_USER.format(q=query))
            subs = data.get("sub_questions") or []
            cleaned = [{"question": s["question"], "bucket": self._norm_bucket(s.get("bucket"))}
                       for s in subs if s.get("question")]
            return cleaned or [{"question": query, "bucket": None}]
        except Exception:
            return [{"question": query, "bucket": None}]

    def _norm_bucket(self, b: Optional[str]) -> Optional[list[str]]:
        if not b or b in ("both", "all"):
            return None  # search all buckets
        return [b] if b in self.available_buckets else None

    # ---- step 2/3 retrieval ----
    def _retrieve(self, question: str, buckets: Optional[list[str]], top_k: int) -> tuple[list[Hit], str]:
        res = self.retriever.retrieve(question, buckets=buckets, top_k=top_k)
        return res.hits, res.resolution_path

    # ---- step 4 context assembly ----
    def _assemble(self, hits: list[Hit]) -> tuple[str, dict[str, Hit]]:
        seen, unique = set(), []
        for h in hits:
            if h.doc_id in seen:
                continue
            seen.add(h.doc_id)
            unique.append(h)
        # Order by source authority then similarity; cap the window.
        unique.sort(key=lambda h: (h.source_priority, -h.score))
        unique = unique[:MAX_CONTEXT_CHUNKS]

        registry: dict[str, Hit] = {}
        lines = []
        for i, h in enumerate(unique, 1):
            ref = f"C{i}"
            registry[ref] = h
            stale = " [STALE: %s]" % (h.stale_reason or "outdated") if h.is_stale else ""
            lines.append(
                f"[{ref}] ({h.bucket}/{h.source}, {h.publication_date or 'n.d.'}){stale} "
                f"{_clean(h.title)}\n{_clean(h.text)[:SNIPPET_CHARS]}"
            )
        return "\n\n".join(lines), registry

    # ---- run ----
    def run(self, query: str, top_k: int = 6) -> ResearchBrief:
        sub_questions = self._decompose(query)

        all_hits: list[Hit] = []
        plan_rows: list[dict] = []
        for sq in sub_questions:
            hits, path = self._retrieve(sq["question"], sq["bucket"], top_k)
            all_hits.extend(hits)
            plan_rows.append({
                "question": sq["question"],
                "bucket": ",".join(sq["bucket"]) if sq["bucket"] else "all",
                "resolution_path": path,
            })

        # step 3: one iterative gap-filling round
        try:
            titles = "\n".join(f"- {h.title} ({h.bucket})" for h in all_hits[:20])
            fu = self.provider.generate_json(FOLLOWUP_SYS, FOLLOWUP_USER.format(q=query, titles=titles))
            for f in (fu.get("followups") or [])[:2]:
                hits, path = self._retrieve(f["query"], self._norm_bucket(f.get("bucket")), top_k)
                all_hits.extend(hits)
                plan_rows.append({"question": f"(follow-up) {f['query']}",
                                  "bucket": f.get("bucket", "all"), "resolution_path": path})
        except Exception:
            pass

        context, registry = self._assemble(all_hits)
        if not registry:
            return ResearchBrief(
                query=query, provider=self.provider.name,
                data_freshness=self.retriever.db.data_freshness(),
                confidence_notes="No knowledge-base evidence retrieved for this query.",
                sub_questions=plan_rows,
            )

        data = self._synthesize(query, context)
        # Occasionally the model returns a well-formed but empty object; retry once warmer.
        if not data.get("key_findings") and not data.get("evidence"):
            data = self._synthesize(query, context, temperature=0.4)
        return self._build_brief(query, data, registry, plan_rows)

    def _synthesize(self, query: str, context: str, temperature: float = 0.1) -> dict:
        try:
            return self.provider.generate_json(
                SYNTH_SYS, SYNTH_USER.format(q=query, context=context),
                temperature=temperature, max_tokens=2200,
            )
        except Exception:
            return {}

    def _build_brief(self, query: str, data: dict, registry: dict[str, Hit],
                     plan_rows: list[dict]) -> ResearchBrief:
        import re

        used_refs: set[str] = set()
        evidence: list[Evidence] = []
        for e in data.get("evidence", []):
            refs = [r for r in e.get("citations", []) if r in registry]
            used_refs.update(refs)
            stale_flag = any(registry[r].is_stale for r in refs)
            evidence.append(Evidence(finding=e.get("finding", ""), citations=refs, stale_flag=stale_flag))

        conflicts = [Conflict(
            topic=c.get("topic", ""), regulatory_position=c.get("regulatory_position", ""),
            research_position=c.get("research_position", ""), assessment=c.get("assessment", ""),
        ) for c in data.get("conflicts", [])]

        # Capture [C#] labels the model referenced in free-text fields (conflicts, findings)
        # so every cited source appears in the Citations list, not just structured evidence.
        blob = " ".join([*data.get("key_findings", []),
                         *(f"{c.topic} {c.regulatory_position} {c.research_position} {c.assessment}"
                           for c in conflicts)])
        used_refs.update(r for r in re.findall(r"C\d+", blob) if r in registry)

        # Citations: those referenced by evidence (fall back to all retrieved if none cited).
        refs_to_emit = [r for r in registry if r in used_refs] or list(registry)
        citations = []
        for ref in refs_to_emit:
            h = registry[ref]
            citations.append(Citation(
                ref=ref, doc_id=h.doc_id, title=h.title, url=h.canonical_url,
                bucket=h.bucket, source=h.source, publication_date=h.publication_date,
                is_stale=h.is_stale, stale_reason=h.stale_reason,
            ))

        return ResearchBrief(
            query=query,
            key_findings=data.get("key_findings", []),
            evidence=evidence,
            conflicts=conflicts,
            confidence_notes=data.get("confidence_notes", ""),
            gaps=data.get("gaps", []),
            follow_up_queries=data.get("follow_up_queries", []),
            citations=citations,
            sub_questions=plan_rows,
            data_freshness=self.retriever.db.data_freshness(),
            provider=self.provider.name,
        )
