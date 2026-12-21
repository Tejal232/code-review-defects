# Code-Review Assistant with Honest Defect Localisation

A Docker-local assistant that retrieves over a real repository and tells a reviewer which file, function and line most likely hides a new defect - graded against historical bug-fix commits on a temporally held-out benchmark, not vibes.

## Problem statement, target user, business impact

Senior reviewers burn 10-20% of engineering time reading pull requests, mostly deciding *where* to look. AI review tools today comment on style trivia, cannot demonstrate they catch real defects, and get switched off after a week of noise. The target user is a staff engineer or tech lead on a 20-100 developer Java or Python codebase who owns review quality but has no ML platform team. The product answer is a service that, given a PR diff and a repository snapshot, returns ranked defect locations with a rationale. Business impact shows in numbers teams already track: review latency, reviewer-hours per merged PR, and escaped defects missed in review. If the assistant narrows attention to the risky two or three functions in a 40-file PR, it shortens review even when it misses defects - but only if it demonstrably beats the cheap heuristics a human would use otherwise, which is what this project's evaluation exists to prove or disprove. 

## Why this is L4-level

This is an end-to-end ML systems problem, not a prompt wrapper: mining weak supervision from git history, building a retrieval substrate, deciding whether a fine-tuned encoder earns its complexity, and defending a number against contamination, noise, and a baseline that might simply win. The differentiator is evaluation honesty - ground truth is the pair (bug-introducing commit, later fixing commit), so localisation is checkable without human labels; the temporal holdout plus a measured n-gram leakage report answers the fact that most public defect benchmarks leak into LLM training corpora; and an explicit kill criterion (beat a static analyser and a last-changed-file heuristic under a false-positive budget, or do not ship) is the judgment senior roles are hired for. The scaffold enforces discipline: typed modules, a CI suite that runs without torch, deterministic metrics, replayable artifacts.

## Datasets

- **Primary (self-mined, holdout-safe)**: bug-introducing/fixing commit pairs mined with GitPython from 15-25 active Python and Java repositories chosen for stars and recent activity. Fix dates on/after the cutoff (default 2024-06-01) form the evaluation gold set; everything older is the training pool. Mined locally, so the eval split provably postdates any model's training data.
- **ManySStuBs4J**: 153,652 single-statement Java bug fixes from 1,000 projects - Zenodo https://zenodo.org/records/3653444, tool https://github.com/mast-group/mineSStuBs, paper arXiv:1905.13334. Training and secondary evaluation, always labelled as possibly leaked (2014-2018 fixes).
- **Defects4J**: curated reproducible Java faults, https://github.com/rjust/defects4j. Diagnostics and ablations only; old and widely cited => heavily leaked.
- **Static baseline tooling**: SpotBugs (https://github.com/spotbugs/spotbugs) for Java, pylint for Python. SWE-bench (https://github.com/swe-bench/SWE-bench) is cited only as contamination context, not used as a benchmark.

## Labeling plan

No manual annotation is required for the primary metric: the fixing commit *is* the label. Gold granularity is derived mechanically - files touched by the fix, the AST functions containing those hunks, and the exact hunk line numbers. Heuristic controls: merges excluded, test-only "fixes" dropped, lookback capped, keyword filter with file-overlap verification (the mineSStuBs recipe). Quality gate: a 100-pair manual audit targeting >= 90% mining precision before any model trains on the pool; failures tighten the rules, not the reporting. The one human-labeled dataset comes in week 4-5: every proposal served during dogfooding on >= 20 real PRs is logged with reviewer accept/reject, giving the "precision of accepted comments" metric. The gold set is frozen, hashed, and committed to the run log so reported numbers cannot drift.

## System architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest (offline)"]
        R[repo mirrors<br/>GitPython clones] --> I[fix-pair miner<br/>ingest.mine_fix_pairs]
        I --> H[temporal holdout<br/>train pool vs eval gold]
        R --> C[AST chunker<br/>chunk.py py + java]
        C --> B[BM25 index<br/>bm25.py / ChunkRetriever]
    end
    subgraph Serve["Serve (FastAPI)"]
        D[PR diff parser<br/>gitlog.changed_lines_from_unified] --> L[localizer<br/>retrieval + optional fine-tuned reranker]
        B --> L
        S[static analyser<br/>pylint / SpotBugs adapters] --> F[RRF fusion + FP-budget gate<br/>pipeline.review_diff]
        L --> F
        F --> P[ranked defect proposals<br/>file / function / line + rationale]
    end
    H --> M[eval harness<br/>metrics.py + contamination report]
    P --> M
    P --> G[review comments]
    G -->|accept / reject log| M
```

## Tech stack

Python 3.11, PyTorch + transformers (guarded; import-skipped in CI), FastAPI + uvicorn, Docker Compose (`api` plus batch `ingest`/`evaluate` services), pure-Python BM25, GitPython, javalang, pylint, SpotBugs in a JVM sidecar, pytest/ruff/mypy in CI. AWS stays optional with named ceilings: ECR private storage for the image (budget alarm $1.00/month, weekly untagged-image lifecycle) and, only for a webhook demo, one EC2 t3.small inside the free tier (750 hours, manually stopped). Every README number is reproducible on a laptop with zero AWS access. GPU constraint stated plainly: fine-tuning uses a free-tier Colab T4 (16 GB, ~4 h sessions) - the ranking head trains on a few thousand (diff window, candidate function) pairs within that budget; the fallback is zero-shot embeddings plus a trained linear head on CPU, and if even that loses to the baselines, the retrieval model ships instead.

## Models, baselines, and rationale for each

- **Random (seeded)**: floor. Any tool that cannot beat shuffled files is measuring benchmark bias.
- **Last-changed-file / churn heuristic**: the real competitor. Reviewers already look where the author just looked; this is cheap, explainable, and strong. Implemented in `baselines.LastChangedLocator`.
- **Static analyser (SpotBugs/pylint adapters)**: precision anchor and independent prior. Its locations are fused into the ranking by reciprocal rank fusion rather than trusted blindly - analysers know where *a* bug pattern is, not whether this PR introduced one.
- **Retrieval model (shipped baseline)**: BM25 over function chunks queried by the diff's added lines, biased to lines the PR touches. No training, no GPU, auditable scores - this is what serves traffic if nothing else earns the right.
- **Fine-tuned reranker**: a small code encoder (`microsoft/codebert-base` as the starting checkpoint) trained with pairwise ranking loss on pre-cutoff fix pairs to score (diff window, candidate function) pairs, fused with retrieval via RRF. Rationale: localisation is a ranking problem over a few dozen retrieved candidates, so a 125M encoder beats prompting a 7B model on latency, cost, and verifiability, and fits a free T4. Kill criterion per evaluation plan; outcome documented either way.

## Evaluation metrics, error analysis, success targets

Metrics: Top-1/Top-5 file accuracy; precision@k files (proxy for comment precision); line hit rate at k=5 with a +/-2-line tolerance window, conditional on the file being gold; human accept/reject precision of served comments; expected false positives per PR under a hard 1.0 budget. All implemented and unit-tested in `metrics.py`; `crdefects eval` scores any prediction file against the frozen gold set. Targets (stated as targets, reported as achieved-or-missed): Top-5 file accuracy >= 55% versus a last-changed baseline expected near 40-45%; Top-1 >= 35%; line hit >= 25%; accepted-comment precision >= 50% within the FP budget. Error analysis: every release audits 100 cases into buckets - wrong file, right file/wrong function, line off by >10, gold noise, retrieval miss versus model miss - and the bucket counts decide next week's change. Contamination reporting is part of the metric set: scores ship for all pairs and for leak-clean pairs only.

## Deployment design (latency, cost, scaling, monitoring)

Everything runs in Docker Compose: `api` (FastAPI, builds the BM25 index at startup from a bind-mounted repo snapshot) plus `batch`-profiled `ingest` and `evaluate` jobs. Latency budget on laptop-class CPU for a ~500k-LOC Python repo: index build under 60 s per snapshot; p50 review request under 800 ms; p95 under 2.5 s (retrieval + fusion + gate; no LLM generation in the scored path). Cost: $0 - the image runs on a 16 GB laptop. Scaling path: per-repo index processes behind a queue, SQLite FTS5 or FAISS replacing in-memory BM25, LRU cache across repos; one t3-scale box handles dozens of mid-size repos since retrieval is sub-second. Monitoring: structured JSON run logs keyed by (repo, index build, gold-set hash, model version); a weekly eval regression job diffs against the last release; `/healthz` exposes index size, model name, FP budget and holdout cutoff so stale indices and config drift are visible instantly. Accept/reject feedback flows back into the metrics store, closing the loop to labeling.

## Risks, failure modes, mitigations

- **Contamination inflates scores** - many public benchmarks leak into LLM training. Mitigation: self-mined post-cutoff holdout, enforced split keyed on fix date, measured n-gram leakage per pair, dual score columns (all vs clean).
- **Gold noise: the fix commit may not mark the true defect origin.** Mitigation: test-only and merge fixes dropped, capped lookback, 100-pair audit gate at >= 90% mining precision, "gold noise" error bucket kept visible in reports.
- **Model loses to the last-changed heuristic.** Real possibility; that is the point. Kill criterion triggers, retrieval model ships, README says so - the honest negative result is the resume story.
- **False-positive spam destroys reviewer trust.** Mitigation: FP budget gate computed from holdout precision (`max_comments_within_budget`), shadow mode until the precision target is met, hard top-k cap per PR.
- **Java tooling weight (JVM sidecar, SpotBugs classpaths).** Mitigation: adapters degrade to pylint/random; `unindexed_sources()` fails loudly instead of silently skipping Java.
- **Index staleness on fast-moving repos.** Mitigation: index rebuild keyed to commit SHA in the run log; stale indices refuse to serve scores.

## Week-by-week plan (1-5)

- **Week 1 - Data substrate**: clone 15-25 repos, land `chunk_java_source`, mine fix pairs, freeze the gold set at the cutoff, score random and last-changed baselines, audit 100 mined pairs. Exit: baselines scored, gold set hashed.
- **Week 2 - Retrieval + static baselines**: BM25 service end-to-end on real PRs; pylint/SpotBugs adapters fused via RRF; contamination report v1. Exit: retrieval beats random; static numbers published.
- **Week 3 - Model**: train the reranker on pre-cutoff pairs (Colab T4 or CPU fallback), score on holdout, run the kill criterion explicitly. Exit: go/no-go recorded with both score columns.
- **Week 4 - Service hardening + dogfood**: Compose polish, FP-budget gate wired to live precision, shadow review on >= 20 PRs with accept/reject logging. Exit: accepted-comment precision estimate exists.
- **Week 5 - Analysis + writeup**: error buckets, ablations (retrieval depth, fusion weights, chunk granularity), final report against targets, timeboxed stretch attempt.

## Repository layout

```
code-review-defects/
├── README.md
├── docs/architecture.md, docs/evaluation-plan.md
├── pyproject.toml, requirements.txt, Makefile, Dockerfile, docker-compose.yml
├── .env.example, .gitignore, LICENSE, .github/workflows/ci.yml
├── src/crdefects/
│   ├── config.py          # typed settings from env
│   ├── chunk.py           # AST function chunker (py done, java = week 1)
│   ├── bm25.py            # pure Okapi BM25
│   ├── retriever.py       # ChunkRetriever + reciprocal rank fusion
│   ├── gitlog.py          # FixPair model, numstat + unified-diff parsers
│   ├── ingest.py          # fix-pair mining (pure) + GitPython clone/log
│   ├── baselines.py       # random, last-changed, pylint/SpotBugs adapters
│   ├── model_localizer.py # Localizer protocol, retrieval + hybrid stubs
│   ├── metrics.py         # top-k, precision, line hit, FP budget
│   ├── holdout.py         # temporal split + contamination report
│   ├── pipeline.py        # diff -> index -> fusion -> gate -> proposals
│   ├── serve.py           # FastAPI create_app, /healthz, /review
│   └── cli.py             # eval / holdout / contamination commands
├── tests/                 # behavior-named pytest files, torch import-skipped
└── data/                  # repos/ and artifacts/ (gitignored, bind-mounted)
```

## Resume bullets (exactly two, quantified, phrased as targets)

- Build a pull-request defect-localisation assistant over 15-25 real Java/Python repositories, targeting Top-5 file accuracy of 55%+ on a temporally held-out 2024+ fix-pair benchmark versus a 40-45% last-changed-file baseline, with per-case n-gram contamination auditing and all scores replayable from frozen artifacts.
- Ship a Docker Compose FastAPI review service with a hard 1-false-positive-per-PR budget gate, targeting >= 50% accepted-comment precision across 20+ dogfooded pull requests and p95 localisation latency under 2.5s on CPU-only hardware.

## Stretch goals

Line-level fix *suggestions* from a small code model on the top-ranked function; GitHub webhook + status-check demo (the one EC2 use case); cross-repo transfer evaluation (train on Java, test on Python); an active-learning loop retraining the reranker on accept/reject logs; publishing the self-mined recent-commit fix-pair set as a contamination-resistant benchmark if the manual audit clears 90%.