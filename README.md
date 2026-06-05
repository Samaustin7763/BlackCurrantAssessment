# TechRadar Agent

An agentic research system for the **energy-systems & AI-infrastructure** domain. It ingests
public sources into a typed knowledge base, serves them over an **MCP** tool server for Claude
Code, and runs a **multi-step research agent** that produces structured, citation-backed briefs.

- **Data pipeline** — config-driven, idempotent ingestion with content hashing, cross-source
  dedup, regulatory staleness detection, and per-run logging.
- **RAG** — chunk-by-type, `bge-small` embeddings, ChromaDB with **one collection per bucket**
  (true index-level bucket isolation).
- **MCP server** — `kb_search` / `kb_get_document` / `kb_status`, auto-discoverable, <2s start.
- **Research agent** — decompose → route → retrieve → synthesize → freshness-check.
- **Evaluation harness** — four implemented metrics with honest interpretation (see RESULTS.md).

See **[DESIGN.md](DESIGN.md)** for decisions/tradeoffs and **[RESULTS.md](RESULTS.md)** for eval results.

---

## Corpus at submission (`kb_status`)

```json
{
  "total_documents": 11914,
  "documents_by_bucket": { "research": 9493, "regulatory": 1761, "practitioner": 660 },
  "documents_by_source": { "arxiv": 9493, "federal_register": 1761, "github": 660 },
  "stale_by_bucket":     { "regulatory": 593 },
  "index_chunks_by_bucket": { "research": 9493, "regulatory": 11950, "practitioner": 660 },
  "last_fetch_per_source": {
    "arxiv": "2026-06-04T18:25Z", "federal_register": "2026-06-04T20:06Z", "github": "2026-06-04T18:34Z"
  },
  "data_freshness": "2026-06-04T23:34:00+05:00"
}
```

Three verticals / three sources: **ArXiv** (research), **Federal Register / FERC+DOE**
(regulatory), **GitHub** (practitioner). The demo corpus is ~12k documents; the pipeline is
built for 50k+ (it's run time, not architecture — see DESIGN.md §2). All three storage modes
are exercised: 10,501 abstract-only, 795 full-text rules, 618 hyperlink-only notices.

---

## Setup

Requires Python 3.10+. The project uses [uv](https://docs.astral.sh/uv/) (fast, self-contained):

```bash
# 1. install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. create the env and install
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[web,dev]"

# 3. configure the LLM (research agent only — ingestion/RAG/MCP need no key)
cp .env.example .env      # then set GROQ_API_KEY=... (free at console.groq.com/keys)
```

> Plain `pip` works too: `python -m venv .venv && .venv/bin/pip install -e ".[web,dev]"`.

## Build the knowledge base

```bash
.venv/bin/python -m techradar.cli ingest --all      # fetch + dedup + persist + staleness
.venv/bin/python -m techradar.cli reindex           # chunk + embed + build vector index
.venv/bin/python -m techradar.cli stats             # corpus health (kb_status)
```

Ingestion is **idempotent** — re-running `ingest --all` against unchanged sources reports
`new=0`. Sources are configured in [config/sources.yaml](config/sources.yaml) and triggerable
independently:

```bash
.venv/bin/python -m techradar.cli ingest --source arxiv
.venv/bin/python -m techradar.cli backfill --source federal_register --since 2022-01-01 --until 2022-12-31
```

## Use it from Claude Code (MCP)

The server is auto-discovered via [.mcp.json](.mcp.json) / [.claude/mcp.json](.claude/mcp.json).
Open this folder in Claude Code and the `techradar` tools appear automatically. Example of a
**bucket-scoped** search (regulatory only — the ArXiv index is never scanned):

```
> Use techradar kb_search to find regulatory documents about
  "large load interconnection", scoped to the regulatory bucket, excluding stale docs.

  → kb_search(query="large load interconnection", buckets=["regulatory"], exclude_stale=true)
  ← { "data_freshness": "2026-06-04T23:34Z", "resolution_path": "kb_only",
      "results": [ { "doc_id": "fedreg:...", "bucket": "regulatory", "is_stale": false, ... } ] }
```

Tools: `kb_search(query, buckets?, sub_buckets?, date_from?, date_to?, exclude_stale?, top_k?)`,
`kb_get_document(doc_id)`, `kb_status()`. Every response is stamped with `data_freshness`.

(To run the server directly: `.venv/bin/python -m techradar.cli mcp`.)

## Run the research agent

```bash
.venv/bin/python -m techradar.cli research \
  "regulatory and technical view of connecting hyperscale data centers to the power grid" \
  --out briefs/sample_brief.md
```

A complete multi-bucket example is in **[briefs/sample_brief.md](briefs/sample_brief.md)**.

## Evaluate

```bash
.venv/bin/python -m techradar.cli eval        # writes eval/results/{eval_results.json,summary.txt}
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q          # idempotency, dedup, chunking, staleness invariants
```

---

## Project layout

```
config/sources.yaml          source registry (cadence, fetch strategy, storage mode, enabled)
src/techradar/
  schema.py  db.py           typed Document/Chunk + SQLite store (idempotency, staleness, run log)
  ingest/                    BaseConnector + arxiv/osti/federal_register/github, pipeline, staleness
  rag/                       chunk, embed, index (per-bucket ChromaDB), retrieve, websearch
  agent/                     pluggable llm, research_agent, brief
  mcp_server/server.py       MCP tools
  cli.py                     ingest / backfill / reindex / stats / research / eval / mcp
eval/                        queries.yaml, metrics.py, run_eval.py, results/
tests/                       fast invariant tests
```

## Constraints & notes

Free tools, local models, open data only. LLM via Groq free tier by default (Ollama / Anthropic
wired behind the same interface). Embeddings run locally (`sentence-transformers`). The Federal
Register API and GitHub substitute for the suggested ferc.gov/OSTI sources (rationale in
DESIGN.md §2). Built with an AI coding assistant — see DESIGN.md.
