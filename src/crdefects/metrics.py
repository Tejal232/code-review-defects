"""Metrics and the false-positive budget for reviewer tolerance.

All functions take case-level (gold, prediction) pairs and are pure Python so
the evaluation harness has no hidden dependencies and is unit-testable.
Definitions and motivation: docs/evaluation-plan.md.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def top_k_file_accuracy(gold: Mapping[str, set[str]], ranked: Mapping[str, Sequence[str]], k: int) -> float:
    """Fraction of cases where any gold file appears within the top-k ranking."""
    case_ids = sorted(gold.keys())
    if not case_ids:
        return 0.0
    hits = 0
    for case_id in case_ids:
        ranking = list(ranked.get(case_id, []))[:k]
        if any(path in gold[case_id] for path in ranking):
            hits += 1
    return hits / len(case_ids)

def precision_at_k_files(
    gold: Mapping[str, set[str]], ranked: Mapping[str, Sequence[str]], k: int
) -> float:
    """Mean precision@k over cases: how much of the shipped list was correct."""
    case_ids = sorted(gold.keys())
    if not case_ids:
        return 0.0
    total = 0.0
    for case_id in case_ids:
        ranking = list(ranked.get(case_id, []))[:k]
        if not ranking:
            continue
        correct = sum(1 for path in ranking if path in gold[case_id])
        total += correct / len(ranking)
    return total / len(case_ids)

def line_hit_rate(
    gold_lines: Mapping[str, Mapping[str, set[int]]],
    ranked_files: Mapping[str, Sequence[str]],
    ranked_lines: Mapping[str, Mapping[str, Sequence[int]]],
    k: int = 5,
    tolerance: int = 2,
) -> float:
    """Fraction of cases with a line-level hit in a file that was served in top-k.

    A hit means some predicted line (among the top-k predictions within that
    file) lies within ``tolerance`` lines of a gold line. File-level misses
    count as line-level misses: line accuracy is conditional on retrieval
    being honest end to end, so a file the ranker never surfaced inside the
    reviewer's top-k cannot earn line credit even when the locator happens to
    be right.
    """
    case_ids = sorted(gold_lines.keys())
    if not case_ids:
        return 0.0
    hits = 0
    for case_id in case_ids:
        served = set(ranked_files.get(case_id, [])[:k])
        if not served:
            continue
        for path, lines in ranked_lines.get(case_id, {}).items():
            gold = gold_lines[case_id].get(path)
            if not gold or path not in served:
                continue
            for predicted in list(lines)[:k]:
                if any(abs(predicted - g) <= tolerance for g in gold):
                    hits += 1
                    break
            else:
                continue
            break
    return hits / len(case_ids)

def expected_false_positives(precision: float, comments_per_pr: float) -> float:
    """Expected false-positive comments per PR at a given precision."""
    return comments_per_pr * (1.0 - precision)

def max_comments_within_budget(precision: float, fp_budget_per_pr: float) -> int:
    """Largest number of comments per PR keeping expected FPs within budget.

    n * (1 - precision) <= budget. Perfect precision -> unbounded (capped at
    an int max sentinel the caller interprets as 'no gate needed').
    """
    if precision >= 1.0:
        return sys_maxsize()
    if precision <= 0.0:
        return 0
    return max(0, math.floor(fp_budget_per_pr / (1.0 - precision)))

def sys_maxsize() -> int:
    return 2**31 - 1  # stable sentinel across platforms

def format_report(scores: Mapping[str, float]) -> str:
    return "\n".join(f"{name:>24s}: {value:.3f}" for name, value in sorted(scores.items()))
