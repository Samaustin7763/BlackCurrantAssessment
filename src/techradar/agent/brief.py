"""Structured research-brief data model + markdown rendering."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class Citation:
    ref: str          # in-brief label, e.g. "C1"
    doc_id: str
    title: str
    url: str
    bucket: str
    source: str
    publication_date: str | None
    is_stale: bool
    stale_reason: str | None = None


@dataclass
class Evidence:
    finding: str
    citations: list[str] = field(default_factory=list)  # refs into Citation.ref
    stale_flag: bool = False


@dataclass
class Conflict:
    topic: str
    regulatory_position: str
    research_position: str
    assessment: str


@dataclass
class ResearchBrief:
    query: str
    key_findings: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    confidence_notes: str = ""
    gaps: list[str] = field(default_factory=list)
    follow_up_queries: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    sub_questions: list[dict] = field(default_factory=list)   # {question, bucket, resolution_path}
    data_freshness: str | None = None
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def render_markdown(self) -> str:
        L: list[str] = []
        L.append(f"# Research Brief — {self.query}\n")
        L.append(f"*Generated {self.generated_at} · LLM: {self.provider} · "
                 f"KB data freshness: {self.data_freshness}*\n")

        if self.sub_questions:
            L.append("## Research plan (decomposition & routing)")
            for sq in self.sub_questions:
                L.append(f"- **{sq.get('question')}** → bucket `{sq.get('bucket')}` "
                         f"_(resolution: {sq.get('resolution_path','kb_only')})_")
            L.append("")

        L.append("## Key findings")
        for f in self.key_findings:
            L.append(f"- {f}")
        L.append("")

        L.append("## Evidence")
        for e in self.evidence:
            refs = " ".join(f"[{c}]" for c in e.citations)
            flag = " ⚠️ **STALE SOURCE**" if e.stale_flag else ""
            L.append(f"- {e.finding} {refs}{flag}")
        L.append("")

        if self.conflicts:
            L.append("## Cross-source analysis (regulatory ↔ research)")
            for c in self.conflicts:
                L.append(f"- **{c.topic}**")
                L.append(f"  - Regulatory: {c.regulatory_position}")
                L.append(f"  - Research: {c.research_position}")
                L.append(f"  - Assessment: {c.assessment}")
            L.append("")

        L.append("## Confidence & caveats")
        L.append(self.confidence_notes or "_n/a_")
        L.append("")

        if self.gaps:
            L.append("## Identified gaps")
            for g in self.gaps:
                L.append(f"- {g}")
            L.append("")

        if self.follow_up_queries:
            L.append("## Suggested follow-up queries")
            for q in self.follow_up_queries:
                L.append(f"- {q}")
            L.append("")

        L.append("## Citations")
        for c in self.citations:
            stale = " — ⚠️ STALE: " + (c.stale_reason or "outdated") if c.is_stale else ""
            date = c.publication_date or "n.d."
            L.append(f"- **[{c.ref}]** {c.title} ({c.source}/{c.bucket}, {date}) — {c.url}{stale}")
        L.append("")
        return "\n".join(L)
