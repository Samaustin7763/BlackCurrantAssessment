"""TechRadar command-line interface.

    techradar ingest --all [--since YYYY-MM-DD] [--until YYYY-MM-DD]
    techradar ingest --source arxiv
    techradar backfill --source federal_register --since 2022-01-01 --until 2022-12-31
    techradar reindex [--rebuild] [--bucket regulatory]
    techradar stats
    techradar research "grid interconnection of large datacenter loads" [--out briefs/x.md]
    techradar eval [--out eval/results]
    techradar mcp        # run the MCP server (normally launched by Claude Code)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path


def _parse_date(s: str | None):
    return date.fromisoformat(s) if s else None


def cmd_ingest(args) -> None:
    from .ingest.pipeline import run_ingest

    sources = None if args.all else ([args.source] if args.source else None)
    if not args.all and not args.source:
        print("Specify --all or --source <name>", file=sys.stderr)
        sys.exit(2)
    run_ingest(
        sources=sources, since=_parse_date(args.since), until=_parse_date(args.until),
        dedup=not args.no_dedup,
    )


def cmd_reindex(args) -> None:
    from .db import Database
    from .rag.embed import Embedder
    from .rag.index import VectorIndex

    db, index, embedder = Database(), VectorIndex(), Embedder()
    if args.rebuild:
        index.reset(args.bucket)
        # force full re-index by clearing indexed flags
        db.conn.execute("UPDATE documents SET indexed=0" + (" WHERE kb_bucket=?" if args.bucket else ""),
                        ((args.bucket,) if args.bucket else ()))
        db.conn.commit()
    buckets = [args.bucket] if args.bucket else None
    added = index.index_documents(db, embedder, buckets=buckets, only_unindexed=not args.rebuild)
    print("Indexed chunks:", json.dumps(added))
    for b in index.buckets():
        print(f"  collection '{b}': {index.count(b)} chunks")
    db.close()


def cmd_stats(args) -> None:
    from .db import Database
    from .rag.index import VectorIndex

    db, index = Database(), VectorIndex()
    status = {
        "total_documents": db.total_docs(),
        "documents_by_bucket": db.counts_by_bucket(),
        "documents_by_source": db.counts_by_source(),
        "stale_by_bucket": db.stale_counts_by_bucket(),
        "last_fetch_per_source": db.last_fetch_per_source(),
        "index_chunks_by_bucket": {b: index.count(b) for b in index.buckets()},
        "data_freshness": db.data_freshness(),
    }
    print(json.dumps(status, indent=2, default=str))
    db.close()


def cmd_research(args) -> None:
    from .agent.research_agent import ResearchAgent

    agent = ResearchAgent()
    brief = agent.run(args.query, top_k=args.top_k)
    md = brief.render_markdown()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
        print(f"Wrote brief -> {args.out}")
    if args.json:
        print(json.dumps(brief.to_dict(), indent=2, default=str))
    else:
        print("\n" + md)


def cmd_eval(args) -> None:
    # eval/ lives at the repo root (not in src) — ensure it's importable.
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from eval.run_eval import run

    run(out_dir=args.out)


def cmd_mcp(args) -> None:
    from .mcp_server.server import main

    main()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="techradar", description="TechRadar Agent CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="fetch + dedup + persist documents")
    pi.add_argument("--all", action="store_true", help="run all enabled sources")
    pi.add_argument("--source", help="run a single source by name")
    pi.add_argument("--since", help="lower bound publication date (YYYY-MM-DD)")
    pi.add_argument("--until", help="upper bound publication date (YYYY-MM-DD)")
    pi.add_argument("--no-dedup", action="store_true", help="disable cross-source dedup")
    pi.set_defaults(func=cmd_ingest)

    pb = sub.add_parser("backfill", help="date-bounded backfill (alias for ingest)")
    pb.add_argument("--source", required=True)
    pb.add_argument("--since", required=True)
    pb.add_argument("--until", required=True)
    pb.add_argument("--no-dedup", action="store_true")
    pb.set_defaults(func=cmd_ingest, all=False)

    pr = sub.add_parser("reindex", help="chunk + embed + (re)build the vector index")
    pr.add_argument("--rebuild", action="store_true", help="drop and rebuild from scratch")
    pr.add_argument("--bucket", help="limit to a single bucket")
    pr.set_defaults(func=cmd_reindex)

    ps = sub.add_parser("stats", help="print corpus health (kb_status)")
    ps.set_defaults(func=cmd_stats)

    prs = sub.add_parser("research", help="run the research agent on a query")
    prs.add_argument("query")
    prs.add_argument("--top-k", type=int, default=6)
    prs.add_argument("--out", help="write the markdown brief to this path")
    prs.add_argument("--json", action="store_true", help="also print the brief as JSON")
    prs.set_defaults(func=cmd_research)

    pe = sub.add_parser("eval", help="run the evaluation harness")
    pe.add_argument("--out", default="eval/results")
    pe.set_defaults(func=cmd_eval)

    pm = sub.add_parser("mcp", help="run the MCP server over stdio")
    pm.set_defaults(func=cmd_mcp)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
