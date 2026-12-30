# Architecture

## Design goals

1. Every scored number must be reproducible from files in `data/` (no live network, no hidden state).
2. Retrieval is the product's backbone; the learned reranker is a swappable component behind one interface.
3. Nothing in the evaluation path may depend on git being available - fix pairs are materialised to JSON at ingest time and versioned as artifacts.

## Components and data flow

```
repos.txt ──> ingest.py ──> fix_pairs.json ──> holdout.py ──> train pool / eval gold set
 (URLs)       (GitPython     (CommitRecord       (temporal        (post-cutoff pairs,
              mine_fix_pairs)  pairs + lines)     split)           frozen + hashed)
                              │
repo snapshot ──> chunk.py ──> ChunkRetriever (BM25) ──> model_localizer / baselines
 (git archive)    (AST per function)                     │
PR diff ──────> gitlog.changed_lines_from_unified ───────┤
                                                         v
                                    pipeline.review_diff (RRF fusion with static
                                          analyzer locations, FP-budget gate)
                                                         v
                                    serve.py (FastAPI) ──> /review proposals
                                                         v
                                    cli.py eval ──> metrics report + run log
```

## Module contracts

- `gitlog.FixPair`: `repo`, `bug: CommitRecord`, `fix: CommitRecord`. `gold_files` = files touched by fix; `gold_lines` = new-side line numbers from the fix diff (`changed_lines_from_unified`). Serialization is stable JSON; hashes of the gold file are logged per run.
- `chunk.Chunk`: `(path, name, start_line, end_line, code, language)`; `doc_id = path:start_line`. Retrieval granularity is one function/method/class body.
- `bm25.BM25Index`: pure Okapi BM25, `k1=1.5, b=0.75`, deterministic tie-break `(score desc, doc_id asc)`. Chosen over a library so scoring behavior is auditable and zero-dependency.
- `retriever.ChunkRetriever`: chunks -> tokens -> BM25; `files_for()` collapses chunk ranks to a file ranking. `reciprocal_rank_fusion()` merges heterogeneous rankings (retrieval, static analyser, learned reranker) with weights.
- `baselines`: `RandomLocator` (seeded), `LastChangedLocator` (recency, then churn), `parse_pylint_json` / `parse_spotbugs_xml` adapters that normalize both analysers into `DefectLocation(path, line, rule, message, tool)`.
- `model_localizer.Localizer` protocol: `localize(ReviewCase, top_k) -> list[Proposal]`. `RetrievalLocalizer` implements it today; `HybridModelLocalizer` (fine-tuned code encoder) raises `NotImplementedError` until the week-3 training job produces a checkpoint - deliberate, so nobody can silently ship an untrained head.
- `pipeline.review_diff`: diff -> `ReviewCase` -> localizer -> optional RRF fusion with static locations -> FP-budget gate -> `DefectProposal` list.
- `metrics`: file Top-k accuracy, precision@k, conditional line hit rate with tolerance window, `max_comments_within_budget(precision, fp_budget)`.
- `holdout`: `temporal_split` keyed on the **fix commit date** (the model may have seen the buggy code; it must not have seen knowledge that it got fixed), plus 5-gram Jaccard leak measurement per pair.
- `serve.create_app(index_root)`: builds the index at startup from a mounted repo snapshot; endpoints `/healthz`, `/review`. `/review` caps proposals at `CRD_TOP_K_FILES` unless the request carries its own `top_k`, and `/healthz` echoes the cap the deployment is running.

## Scaling and extension points

- Index is per-repo, in-process, ~O(total function tokens); a 500k-LOC Python repo chunks to roughly 40-60k functions and stays under a few hundred MB. If it exceeds a laptop, the drop-in is a persistent index (SQLite FTS5 first, FAISS later) behind the same `ChunkRetriever` interface.
- The learned reranker plugs into `HybridModelLocalizer.score_functions`; nothing else changes, which keeps the eval harness identical across baselines and models.
- Comment generation (natural-language review text) is intentionally **out of scope for the core metric**: proposals are locations + rationale strings. Generation is a stretch goal so evaluation honesty is never traded for demo polish.

## Failure posture

- Missing chunker for a language => files surface via `pipeline.unindexed_sources()` (loud, not silent).
- torch absent => API still serves `RetrievalLocalizer`; only `HybridModelLocalizer.__init__` fails, with an explicit message.
- Empty diff => 422. No index => 503. Precision estimate absent => budget gate no-ops (documented in README risks).
