import pytest

from crdefects.metrics import (
    expected_false_positives,
    line_hit_rate,
    max_comments_within_budget,
    precision_at_k_files,
    top_k_file_accuracy,
)

GOLD_FILES = {"case1": {"src/a.py"}, "case2": {"src/b.py"}}
RANKED_FILES = {"case1": ["src/x.py", "src/a.py"], "case2": ["src/b.py", "src/y.py"]}


def test_topk_file_counts_case_hit_only_when_gold_inside_k():
    assert top_k_file_accuracy(GOLD_FILES, RANKED_FILES, k=1) == 0.5  # case1's hit is rank 2
    assert top_k_file_accuracy(GOLD_FILES, RANKED_FILES, k=2) == 1.0
    assert top_k_file_accuracy({}, RANKED_FILES, k=5) == 0.0


def test_precision_at_k_rewards_short_correct_rankings():
    # each case has exactly one gold file in its top-2 -> mean precision 0.5
    assert precision_at_k_files(GOLD_FILES, RANKED_FILES, k=2) == pytest.approx(0.5)


def test_line_hit_requires_prediction_within_tolerance_of_gold_line():
    gold_lines = {"case1": {"src/a.py": {10}}}
    near = {"case1": {"src/a.py": [8]}}
    far = {"case1": {"src/a.py": [40]}}
    files = {"case1": ["src/a.py"]}
    assert line_hit_rate(gold_lines, files, near, k=3, tolerance=2) == 1.0
    assert line_hit_rate(gold_lines, files, far, k=3, tolerance=2) == 0.0
    assert line_hit_rate(gold_lines, files, near, k=3, tolerance=1) == 0.0


def test_line_hit_cannot_exceed_file_localisation_success():
    # prediction lives in a file that is not gold -> no line credit
    assert line_hit_rate({"c": {"src/a.py": {1}}}, {"c": ["src/b.py"]}, {"c": {"src/b.py": {1}}}, k=3) == 0.0


def test_false_positive_budget_caps_comment_count_at_reviewer_tolerance():
    assert expected_false_positives(precision=0.8, comments_per_pr=5) == pytest.approx(1.0)
    assert max_comments_within_budget(precision=0.8, fp_budget_per_pr=1.0) == 5
    assert max_comments_within_budget(precision=0.5, fp_budget_per_pr=1.0) == 2
    assert max_comments_within_budget(precision=0.0, fp_budget_per_pr=1.0) == 0
    assert max_comments_within_budget(precision=1.0, fp_budget_per_pr=1.0) > 1000
