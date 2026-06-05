"""Run the evaluation harness and write results + a human-readable summary.

    python -m techradar.cli eval            # or: python eval/run_eval.py

Retrieval metrics (M1-M3) need only the index. Agent metrics (M4) need an LLM provider;
if none is configured they are skipped with an explicit note rather than failing.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))

from eval import metrics as M  # noqa: E402
from techradar.rag.retrieve import Retriever  # noqa: E402

QUERIES = Path(__file__).parent / "queries.yaml"

# A small set of agent runs for the LLM-dependent metric (kept small to bound cost/time).
AGENT_QUERY_IDS = ["q09", "q11"]


def run(out_dir: str = "eval/results") -> dict:
    queries = yaml.safe_load(QUERIES.read_text())["queries"]
    retriever = Retriever()

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "total_documents": retriever.db.total_docs(),
            "by_bucket": retriever.db.counts_by_bucket(),
            "index_chunks": {b: retriever.index.count(b) for b in retriever.index.buckets()},
        },
        "metrics": {},
    }

    print("Running M1: retrieval precision@k ...")
    results["metrics"]["retrieval_precision"] = M.retrieval_precision(retriever, queries)
    print("Running M2: bucket pre-filter leakage ...")
    results["metrics"]["bucket_isolation"] = M.bucket_isolation(retriever, queries)
    print("Running M3: stale-document exclusion ...")
    results["metrics"]["stale_exclusion"] = M.stale_exclusion(retriever, queries)

    # M4: agent-dependent
    print("Running M4: citation grounding (requires LLM) ...")
    try:
        from techradar.agent.research_agent import ResearchAgent

        agent = ResearchAgent(retriever=retriever)
        briefs = []
        for q in queries:
            if q["id"] in AGENT_QUERY_IDS:
                print(f"  agent run on {q['id']}: {q['query']}")
                briefs.append(agent.run(q["query"]).to_dict())
        results["metrics"]["citation_grounding"] = M.citation_grounding(briefs)
    except Exception as e:
        results["metrics"]["citation_grounding"] = {
            "metric": "citation_grounding", "skipped": True, "reason": str(e),
        }

    out = ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(results, indent=2, default=str))
    summary = _summary(results)
    (out / "summary.txt").write_text(summary)
    print("\n" + summary)
    print(f"\nWrote {out/'eval_results.json'} and {out/'summary.txt'}")
    return results


def _summary(r: dict) -> str:
    m = r["metrics"]
    L = ["=" * 64, "TechRadar — Evaluation Summary", "=" * 64]
    c = r["corpus"]
    L.append(f"Corpus: {c['total_documents']} docs {c['by_bucket']} | index {c['index_chunks']}")
    L.append("")
    rp = m["retrieval_precision"]
    L.append(f"M1 retrieval precision@{rp['k']} (lexical proxy): {rp['macro_precision']}  "
             f"| bucket alignment: {rp['macro_bucket_alignment']}")
    bi = m["bucket_isolation"]
    L.append(f"M2 bucket pre-filter purity: {bi['purity']}  "
             f"({bi['searches_with_leakage']}/{bi['scoped_searches']} scoped searches leaked)")
    se = m["stale_exclusion"]
    pr = se["direct_probe"]
    L.append(f"M3 stale exclusion rate: {se['exclusion_rate']}  "
             f"(stale in corpus={se['stale_docs_in_corpus']}; "
             f"direct probe: {pr['reachable']}/{pr['probed']} reachable, {pr['leaked']} leaked; "
             f"query scan: {se['query_scan']['reachable']} reachable, {se['query_scan']['leaked']} leaked)")
    cg = m["citation_grounding"]
    if cg.get("skipped"):
        L.append(f"M4 citation grounding: SKIPPED ({cg['reason']})")
    else:
        L.append(f"M4 grounded-evidence rate: {cg['grounded_evidence_rate']} | "
                 f"valid-citation rate: {cg['valid_citation_rate']} | "
                 f"stale-flagging rate: {cg['stale_flagging_rate']}")
        L.append(f"   KB-vs-web resolution split: {cg['kb_vs_web_resolution_split']}")
    L.append("=" * 64)
    return "\n".join(L)


if __name__ == "__main__":
    run()
