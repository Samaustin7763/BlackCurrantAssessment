"""Metric implementations. Each is a pure function over retrieval/agent outputs so it can
be unit-tested and re-run independently. See RESULTS.md for interpretation."""
from __future__ import annotations

from statistics import mean
from typing import Optional

from techradar.rag.retrieve import Hit, Retriever


def _relevant(hit: Hit, expect_terms: list[str]) -> bool:
    hay = f"{hit.title} {hit.text}".lower()
    return any(t.lower() in hay for t in expect_terms)


# ---- M1: retrieval precision@k (lexical proxy) + natural bucket alignment ----
def retrieval_precision(retriever: Retriever, queries: list[dict], k: int = 8) -> dict:
    per_query, bucket_align = [], []
    for q in queries:
        res = retriever.retrieve(q["query"], buckets=None, top_k=k)  # unscoped on purpose
        hits = res.hits
        if not hits:
            per_query.append({"id": q["id"], "precision": 0.0, "n": 0})
            continue
        rel = sum(_relevant(h, q["expect_terms"]) for h in hits)
        prec = rel / len(hits)
        in_bucket = sum(h.bucket in q["expected_buckets"] for h in hits) / len(hits)
        per_query.append({"id": q["id"], "precision": round(prec, 3),
                          "bucket_alignment": round(in_bucket, 3), "n": len(hits)})
        bucket_align.append(in_bucket)
    macro = mean([p["precision"] for p in per_query]) if per_query else 0.0
    return {
        "metric": "retrieval_precision_at_k (lexical proxy)",
        "k": k,
        "macro_precision": round(macro, 3),
        "macro_bucket_alignment": round(mean(bucket_align), 3) if bucket_align else 0.0,
        "per_query": per_query,
    }


# ---- M2: bucket pre-filter leakage (index-level isolation correctness) ----
def bucket_isolation(retriever: Retriever, queries: list[dict], k: int = 10) -> dict:
    """Scope each query to ONE bucket and verify zero results leak from other buckets."""
    checks, leaks = 0, 0
    details = []
    available = retriever.index.buckets()
    for q in queries:
        for b in q["expected_buckets"]:
            if b not in available:
                continue
            res = retriever.retrieve(q["query"], buckets=[b], top_k=k, exclude_stale=False)
            checks += 1
            wrong = [h.doc_id for h in res.hits if h.bucket != b]
            if wrong:
                leaks += 1
                details.append({"id": q["id"], "scoped_to": b, "leaked": wrong[:3]})
    return {
        "metric": "bucket_prefilter_leakage",
        "scoped_searches": checks,
        "searches_with_leakage": leaks,
        "purity": round(1.0 - (leaks / checks), 4) if checks else 1.0,
        "details": details,
    }


# ---- M3: stale-document exclusion (no silent outdated guidance) ----
def stale_exclusion(retriever: Retriever, queries: list[dict], k: int = 10,
                    probe_limit: int = 40) -> dict:
    """Two complementary checks:
    (a) query-set scan — do stale docs leak into normal query results?
    (b) direct probe — query each stale doc by its own title (a near-guaranteed match) and
        confirm it is withheld with exclude_stale=True but reachable with exclude_stale=False.
        This exercises exclusion on the real stale population, not just incidental hits."""
    stale_docs = [d for d in retriever.db.iter_documents() if d.is_stale]
    stale_ids = {d.doc_id for d in stale_docs}

    # (a) query-set scan
    leaked, surfaced = set(), set()
    for q in queries:
        excl = retriever.retrieve(q["query"], top_k=k, exclude_stale=True)
        leaked |= {h.doc_id for h in excl.hits if h.doc_id in stale_ids}
        allowed = retriever.retrieve(q["query"], top_k=k, exclude_stale=False)
        surfaced |= {h.doc_id for h in allowed.hits if h.doc_id in stale_ids}

    # (b) direct probe on real stale docs
    probed = reachable_probe = leaked_probe = 0
    for d in stale_docs[:probe_limit]:
        probed += 1
        allowed = retriever.retrieve(d.title, top_k=k, exclude_stale=False)
        if d.doc_id in {h.doc_id for h in allowed.hits}:
            reachable_probe += 1
            excl = retriever.retrieve(d.title, top_k=k, exclude_stale=True)
            if d.doc_id in {h.doc_id for h in excl.hits}:
                leaked_probe += 1

    total_reachable = len(surfaced) + reachable_probe
    total_leaked = len(leaked) + leaked_probe
    return {
        "metric": "stale_exclusion",
        "stale_docs_in_corpus": len(stale_ids),
        "query_scan": {"reachable": len(surfaced), "leaked": len(leaked)},
        "direct_probe": {"probed": probed, "reachable": reachable_probe, "leaked": leaked_probe},
        "exclusion_rate": round(1.0 - (total_leaked / total_reachable), 4) if total_reachable else 1.0,
    }


# ---- M4: citation grounding + KB-vs-web split (LLM-dependent) ----
def citation_grounding(briefs: list[dict]) -> dict:
    total_ev, grounded_ev = 0, 0
    total_refs, valid_refs = 0, 0
    stale_cited, stale_flagged = 0, 0
    resolution_split: dict[str, int] = {}
    for b in briefs:
        valid_ref_set = {c["ref"] for c in b.get("citations", [])}
        stale_ref_set = {c["ref"] for c in b.get("citations", []) if c.get("is_stale")}
        for e in b.get("evidence", []):
            total_ev += 1
            refs = e.get("citations", [])
            if refs:
                grounded_ev += 1
            for r in refs:
                total_refs += 1
                if r in valid_ref_set:
                    valid_refs += 1
                if r in stale_ref_set:
                    stale_cited += 1
                    if e.get("stale_flag"):
                        stale_flagged += 1
        for sq in b.get("sub_questions", []):
            p = sq.get("resolution_path", "kb_only")
            resolution_split[p] = resolution_split.get(p, 0) + 1
    return {
        "metric": "citation_grounding",
        "briefs_evaluated": len(briefs),
        "grounded_evidence_rate": round(grounded_ev / total_ev, 3) if total_ev else None,
        "valid_citation_rate": round(valid_refs / total_refs, 3) if total_refs else None,
        "stale_citations": stale_cited,
        "stale_citations_flagged": stale_flagged,
        "stale_flagging_rate": round(stale_flagged / stale_cited, 3) if stale_cited else None,
        "kb_vs_web_resolution_split": resolution_split,
    }
