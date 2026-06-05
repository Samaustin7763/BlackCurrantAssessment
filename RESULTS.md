# Evaluation Results & Commentary

Run with `python -m techradar.cli eval`. Raw output: [eval/results/eval_results.json](eval/results/eval_results.json)
and [eval/results/summary.txt](eval/results/summary.txt). Numbers below are from the submission corpus
(~12k docs: 9,493 research / 1,761 regulatory / 660 practitioner; see README `kb_status`). Interpretation
matters more than the digits — that's the point of this section.

## What I chose to measure, and why

The harness implements **four** metrics. Two are deterministic correctness checks on the parts the
rubric calls out (bucket pre-filtering, staleness); two measure end-to-end quality (retrieval
relevance, citation grounding). A mediocre number with an honest reason is more useful than a polished
one with none, so each metric below has a "what it doesn't tell you."

---

### M1 — Retrieval precision@8 (lexical proxy)  ·  macro = 0.979
For 12 curated queries I count a top-8 hit "relevant" if its title+snippet contains any expected term.
High precision means the dense retriever is surfacing on-topic documents for realistic domain queries.

**Honest caveats.** This is a *lexical proxy*, not human judgment: it rewards keyword overlap and will
(a) over-credit a hit that contains the word but misses the intent, and (b) under-credit a strong
semantic match that happens to avoid the exact terms. The `expect_terms` lists are mine, so there's
designer bias. "Bucket alignment" (0.812) is lower because several queries are intentionally
multivertical — top hits legitimately span buckets, so being below 1.0 here is *expected*, not a failure.

### M2 — Bucket pre-filter purity  ·  1.0  (0 leaks across all scoped searches)
For every query I scope retrieval to its expected bucket(s) and assert **zero** results come from any
other bucket. This validates the core architectural claim: bucket scoping is an **index-level
pre-filter** (one ChromaDB collection per bucket), not a post-filter over a shared index. A regulatory
query never scans the ArXiv vectors at all.

**What it doesn't tell you.** Purity is correctness, not relevance — it proves isolation works, not that
the retrieved docs are good (that's M1's job). It's effectively a structural invariant; I'd be alarmed
if it were *not* 1.0.

### M3 — Stale-document exclusion  ·  exclusion rate 1.0  (direct probe: 38/40 reachable, 0 leaked)
Two checks: (a) a **query-set scan** — do stale docs leak into normal results? (9 reachable, 0 leaked)
and (b) a **direct probe** — query each stale doc by its own title (a near-guaranteed match) and confirm
it is withheld when `exclude_stale=True` but reachable when `exclude_stale=False`. The probe is the
meaningful one: it exercises exclusion against the *real* stale population (593 superseded FERC/DOE
documents — 38 of 40 probed were reachable, none leaked past the filter).

**Honest caveats.** Exclusion is only as good as detection. M3 measures "given a doc is flagged stale,
is it correctly withheld" — it does **not** measure whether we flagged the *right* documents. Staleness
detection itself (RIN/docket supersession, effective-end) is heuristic; its correctness is pinned by
`tests/test_pipeline.py`, not by this metric. The query-set scan finds few naturally-reachable stale
docs because stale docs are, by design, excluded and the stale population is niche procedural filings.

### M4 — Citation grounding + KB-vs-web split  ·  grounded-evidence 1.0, valid-citation 1.0
The agent runs on the multivertical queries and we check, deterministically, that **every `[C#]`
citation in a brief maps to a document that was actually in the retrieved context** (no fabricated
citations), and that **every evidence statement carries at least one citation** (no unsupported claims).
We also report the KB-vs-web resolution split.

**What this caught.** An early version *did* fabricate a citation (a non-existent "California PUC"
decision) and crashed strict JSON parsing on an HTML-polluted regulatory chunk. That failure is exactly
what an eval harness is for: I added (1) HTML stripping in context assembly, (2) an explicit "use only
the provided [C#] labels" instruction, and (3) a plain-mode JSON fallback with balanced-brace
extraction. Valid-citation rate went to 1.0.

**Honest caveats.** Grounding ≠ faithfulness. We verify a citation *exists in context*, not that the
sentence is *entailed* by it — a true LLM-as-judge faithfulness check is future work (DESIGN §10).
`stale-flagging rate` is reported as `None` when no stale source happened to be cited in the sampled
briefs (nothing to flag); the flagging path itself is exercised by rendering (stale citations always
render with a ⚠️ marker) and by the staleness tests. KB-vs-web split is **all `kb_only`** here, which is
the intended default: the web path triggers only on low KB confidence and is off unless enabled.

---

## Honest bottom line

- **Strong, and structurally so:** bucket isolation (M2) and stale exclusion (M3) are correctness
  invariants the architecture enforces, and they hold.
- **Good but proxy-limited:** retrieval precision (M1) is high but measured lexically; treat it as a
  smoke test for "is dense retrieval working," not a precision guarantee.
- **Working, with a real failure caught and fixed:** citation grounding (M4) is the metric that earned
  its keep — it surfaced a hallucinated citation and a parsing crash that I then fixed.
- **Biggest gap:** no human relevance labels and no entailment-level faithfulness check. Both are the
  first things I'd add with more time. The regulatory bucket still carries procedural-notice noise
  alongside the 795 substantive full-text rules, so cross-source synthesis quality is bounded by how
  often retrieval surfaces a *substantive* rule vs. a notice for a given query.
