# Evaluation Plan

## Ground truth: historical fixes, not opinions

The eval unit is a **fix pair**: a bug-introducing commit `B` and the later fixing commit `F`.
- Gold files: files `F` touches (that is where the defect lived).
- Gold functions: `F`'s changed lines mapped through `B`-snapshot AST chunks (`chunk.py`).
- Gold lines: line numbers of `F`'s hunks (new-side), intersected with what `B` introduced.

Mining (`ingest.mine_fix_pairs`): fix-message keyword filter (same family of heuristics as the
SStuB literature; tool: https://github.com/mast-group/mineSStuBs) + file-overlap backwalk (the
most recent earlier commit touching a fixed file, capped lookback, merges and test-only fixes
dropped). Week 1 adds a 100-pair manual audit; mining precision target >= 90% or the heuristic
tightens.

**Known noise**: `F` touching a file does not prove `B` is *the* commit that broke it. The metric
is therefore "did the assistant point at the right file/function/line where a defect was later
fixed", which is exactly what a reviewer needs; per-commit causal claims are out of scope.

## Datasets and their role

| Source | Role | Notes |
|---|---|---|
| Self-mined recent pairs (top GitHub Python/Java repos, fix dates >= cutoff) | **Primary eval holdout** | Mined locally, cannot have been curated into any public benchmark |
| ManySStuBs4J (https://zenodo.org/records/3653444, arXiv:1905.13334) | Train pool + secondary eval | Java, 2014-2018 fixes: assume contaminated for eval, fine for training |
| Defects4J (https://github.com/rjust/defects4j) | Diagnostic only | Curated faults (835 defects, 17 projects); old, widely cited => heavily leaked |

## Contamination protocol

1. Temporal holdout is enforced by `holdout.temporal_split` (fix date on/after `CRD_HOLDOUT_CUTOFF`), default 2024-06-01; report headline numbers on this split only.
2. `holdout.build_contamination_report` computes 5-gram containment of each eval pair's patch signature against every training blob; pairs above threshold (0.5) are flagged in the report and excluded from the *strict* score column.
3. Every metrics report ships both `score_all` and `score_clean` (flagged pairs removed). A gap > 5 points between them invalidates the run's external claims until analysed.
4. Defects4J/ManySStuBs4J results are always labelled "possibly leaked" in README tables.

## Metrics (implemented in `metrics.py`)

- **Top-k file accuracy** (k=1,5): gold file inside top-k ranking.
- **Precision@k files**: share of shipped top-k files that are gold - proxy for comment precision.
- **Line hit rate**: conditional on file being gold; a prediction within +/-2 lines of a gold line. Reported at k=5.
- **Accepted-comment precision** (human): week-4/5 dogfood on >= 20 real PRs; every proposal logged with accept/reject by the reviewer. This is the only metric with a human in the loop.
- **False-positive budget**: `max_comments_within_budget(precision, fp_budget)` caps comments/PR so expected FPs <= 1.0 at the holdout-estimated precision. Shown alongside every precision number: precision without a budget is vanity.

Baselines, all run through the same harness: random (floor), last-changed-file/churn (the honest no-ML competitor), pylint/SpotBugs adapters (precision anchor). **Ship gate: the model must beat last-changed by >= 10 points absolute on Top-5 file accuracy at FP budget 1.0, or it is not shipped** - README states the outcome either way.

## Success targets (5-week, to be reported as achieved or missed)

| Metric | Baseline expectation | Target |
|---|---|---|
| Top-1 file acc | last-changed ~20-25% | model >= 35% |
| Top-5 file acc | last-changed ~40-45% | model >= 55% |
| Line hit rate @5 | near zero for random | >= 25% |
| Accepted-comment precision | pylint varies wildly | >= 50% at <= 1 FP/PR |

## Error analysis loop

Each eval release samples 100 scored cases into buckets: wrong file / right file wrong function /
line off by >10 / gold-noise (fix not attributable) / retrieval miss vs model miss. Bucket counts
drive the next week's fix; the bucket sheet is committed as an artifact. Failure modes we expect:
multi-file refactors as "fixes", generated-code directories polluting the index (skip lists in
`pipeline._SKIP_DIRS`), and diffs whose added tokens match unrelated functions (mitigation: RRF
with last-changed prior).
