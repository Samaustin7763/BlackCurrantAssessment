# TechRadar Agent — Design Document

A research agent that monitors the energy-systems / AI-infrastructure domain, ingests
public sources into a typed knowledge base, exposes it over MCP, and produces structured
research briefs. This document covers the decisions, the tradeoffs I made deliberately,
what is fragile, and what I'd do with more time.

> **On AI tools:** this solution was built with an AI coding assistant (Claude Code). I
> directed the architecture and every design decision below; the assistant accelerated
> implementation and test scaffolding.

---

## 1. Architecture at a glance

```
sources (ArXiv / Federal Register / GitHub)
   │  connectors (config-driven, independently triggerable)
   ▼
ingestion pipeline ── dedup (hash + natural key + cross-source) ── SQLite (typed docs + run log)
   │                                                                  │
   │  staleness detection (regulatory lifecycle)                      │
   ▼                                                                  ▼
RAG layer ── chunk-by-type ── embed (bge-small) ── ChromaDB (one collection per bucket)
   │
   ├── MCP server (kb_search / kb_get_document / kb_status)  ◄── Claude Code
   └── Research agent (decompose → route → retrieve → synthesize → freshness-check)
                                                                     │
                                                              Evaluation harness
```

Two stores by design: **SQLite** is the canonical typed record (metadata + full text + run
log + staleness state); **ChromaDB** holds only chunk vectors. The DB is the source of
truth, the index is a derived, rebuildable artifact.

---

## 2. Verticals & sources

| Bucket | Source | Why | Storage mode |
|---|---|---|---|
| research | **ArXiv** (eess.SY/SP, cs.AI/LG/DC/AR/NI) | bulk technical literature | abstract-only |
| regulatory | **Federal Register API** (FERC + DOE) | structured rule lifecycle | full-text (rules) / abstract / hyperlink |
| practitioner | **GitHub** search API | open-source tooling | abstract-only |

**Deviations from the suggested source list, and why** (the spec invites this):
- **Federal Register API instead of scraping ferc.gov/nerc.com.** It is a free, public-domain
  US-government JSON API that returns FERC and DOE documents with exactly the structured
  lifecycle metadata staleness detection needs: document type (Proposed Rule → Rule),
  effective dates, regulation id numbers (RIN), docket numbers, and `correction_of` pointers.
  Scraping the FERC eLibrary HTML would be far more fragile and give worse metadata.
- **GitHub replaced DOE OSTI as the third source.** OSTI was the original plan, but its
  servers are unreachable from the build environment (no response even on the homepage — a
  network block, not a bug). The OSTI connector is implemented and left in the tree
  (`ingest/osti.py`, disabled in `sources.yaml`); GitHub gives a reachable third source and a
  genuine third vertical (practitioner), which strengthens cross-source synthesis.

**Configurability.** Every source is a block in `config/sources.yaml` (cadence, fetch
strategy, storage mode, enabled flag) and is independently triggerable without touching code:
`ingest --source <name>`, on-demand `--all`, and date-bounded `backfill --since --until`.
Adding a source = one connector subclass + one YAML block.

---

## 3. Schema & idempotency

Every document conforms to a typed pydantic `Document` (see `schema.py`): stable `doc_id`
(`{source}:{native_id}`), canonical URL, source/doc_type/bucket/sub_bucket, publication +
fetch + last-checked dates, title/abstract/full_text, domain tags, source-specific IDs
(arxiv_id, DOI, OSTI ID, docket/RIN), version + `superseded_by`, `storage_mode`, and a
`content_hash`. Chunks copy their parent's bucket metadata so retrieval can pre-filter.

**Re-running against an unchanged source produces zero new records.** Three mechanisms:
1. **Deterministic `doc_id`** → a re-fetched item maps to the same row.
2. **`content_hash`** over canonical fields → byte-identical re-fetch = `skipped` (only
   `last_checked` is bumped). A changed hash = `updated`.
3. **Cross-source dedup**: exact DOI / ArXiv-ID match, then a **cross-source-only**
   title-similarity fallback (rapidfuzz ≥ 95). Same-source records are never title-deduped —
   distinct FERC notices legitimately share titles ("Combined Notice of Filings").

Every run logs `fetched / new / updated / skipped / duplicate / failed` to `run_log`.

---

## 4. Staleness (regulatory correctness)

Silently surfacing outdated regulatory guidance is a correctness failure, so staleness is
conservative — when in doubt, flag and record why. After each run `detect_staleness` flags a
regulatory record when:
- its **effective period has ended** (`effective_end < today`), or
- a **newer version of the same RIN/docket** exists (later publication, Final Rule over its
  Proposed Rule) → sets `superseded_by` to the current document, or
- the source signals **deprecation** (withdrawal/correction marker).

A staleness report is emitted each run. Retrieval excludes stale documents by default; the
agent flags any stale source it must mention.

---

## 5. RAG layer

**Chunking varies by document type.** Abstract-only docs (ArXiv, GitHub) are a single
coherent unit (~150–300 words) — splitting them hurts retrieval, so they stay as one chunk.
Full-text regulatory rules are long and cross-referential, so they're split into ~800-token
windows with 100-token overlap to preserve clause context.

**Embeddings: `BAAI/bge-small-en-v1.5`** (384-dim). Chosen for a strong quality/latency/size
balance at 50k scale on a laptop. Alternatives considered: `all-MiniLM-L6-v2` (faster, weaker
recall), `bge-base/large` (better, 3–5× slower and larger). The query path uses bge's
recommended retrieval prefix; passages are embedded raw. An optional cross-encoder reranker
(`bge-reranker-base`) is wired and off by default.

**Bucket isolation is structural — one ChromaDB collection per bucket.** A regulatory query
opens the `regulatory` collection and the ArXiv vectors are *never scanned*. This is the
spec's "pre-filter at the index level, not post-filter" requirement taken literally: bucket
scoping costs nothing because the other index is not touched at all. Sub-bucket, date, and
staleness filters are applied as Chroma `where` pre-filters *within* the selected collection
(evaluated during search, not after a full scan).

---

## 6. Storage policy & the pull-on-demand tradeoff

**Storage policy.** ArXiv/GitHub → abstract-only (the abstract/description is what we embed;
full PDFs add cost without retrieval benefit at this scale). Federal Register rules →
full-text (regulatory precision matters), with graceful fallback to abstract-only, then
hyperlink-only when no text exists. The retrieval layer handles all three modes.

**KB vs. live web search.** A pre-crawled KB gives low latency, reproducibility, and
controlled provenance, but bounded coverage/freshness. Live web search gives unbounded reach
at the cost of latency and unknown provenance. I chose a **hybrid: KB-first, web fallback
only when KB confidence is low** (top-1 similarity below a threshold) **or the query is beyond
the last crawl.** Every retrieval logs its `resolution_path` (`kb_only | kb+web |
web_fallback`). The web path is deliberately thin (a free DuckDuckGo provider, disabled by
default): the architectural commitment is the *decision rule* and the *logging*, not a second
RAG stack. For an auditable research tool I weight provenance over reach, so the default
leans KB-only and treats web results as clearly-labelled, lower-trust supplements.

---

## 7. MCP server

`kb_search` (bucket/sub-bucket scoping, date filter, stale exclusion), `kb_get_document`,
`kb_status`. Auto-discovered via `.mcp.json` / `.claude/mcp.json`. **Starts in <2s** because
nothing heavy is constructed at import — the DB, index, and embedding model load lazily on
first use. Every response is stamped with `data_freshness` (max last-checked across corpus).

---

## 8. Research agent

Not a single retrieve-then-generate call. The loop: **decompose** the topic into sub-questions
and **route** each to a bucket → **retrieve** per sub-question (bucket-scoped, resolution path
logged) → **iterate once** (propose follow-up queries from intermediate findings) →
**assemble** a deduped context ordered by source authority (regulatory > research >
practitioner) with staleness flags inline → **synthesize** a structured brief that explicitly
reconciles regulatory vs. research evidence → **freshness-check** so any evidence resting on a
stale source is flagged. Output: key findings, evidence with citations, cross-source analysis,
confidence notes, gaps, follow-ups. The LLM is pluggable (Groq default; Ollama / Anthropic
wired) behind one interface.

---

## 9. What is fragile

- **Connector coupling to external schemas.** ArXiv (Atom) and GitHub/Federal Register (JSON)
  field shapes can change; connectors are defensive but not bulletproof. ArXiv also throttles
  aggressively (HTTP 429) — handled with backoff, but a cold run can be slow.
- **Lexical relevance proxy in eval.** Precision@k uses keyword presence, not human judgments
  (see RESULTS.md). It rewards lexical overlap and can under-credit good semantic matches.
- **Title-similarity dedup threshold (95)** is a heuristic; too low risks merging distinct
  works, too high misses real cross-source dups. Cross-source-only scoping reduces the blast
  radius but doesn't eliminate it.
- **Practitioner relevance.** GitHub keyword search returns some off-topic repos even with
  domain-locked queries; star-sorting helps but isn't a precision filter.
- **Staleness is heuristic, not authoritative.** RIN/docket grouping captures the common
  Proposed→Final lifecycle but can't model every regulatory nuance (partial amendments, stays).

---

## 10. What I'd do with more time

- Replace the lexical eval proxy with a small set of human-labelled relevance judgments and add
  an LLM-as-judge faithfulness metric with agreement checks.
- Authenticated, incremental connectors (GitHub token, ArXiv resumption, OSTI once reachable),
  plus a real scheduler (launchd/cron) driving the per-source cadences already declared.
- Hybrid dense+BM25 retrieval with the reranker on by default, tuned per bucket.
- Fetch and chunk ArXiv full-text PDFs for a subset where deep technical retrieval matters.
- Push the corpus to the full 50k (the pipeline already supports it — it's run time, not
  architecture) and measure how retrieval precision and latency scale.
