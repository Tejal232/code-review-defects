"""A file the ranker never served cannot earn line credit.

`line_hit_rate` documented that "file-level misses count as line-level misses",
but it only checked whether a predicted path was *gold* — it never looked at the
file ranking, so a submission could rank the gold file last (or omit it from
`files` entirely), place one line prediction near the gold in the `lines` map,
and post line_hit_rate 1.0 beside top_k_file_accuracy 0.0 from the same
`crdefects eval` run. That makes the headline line-localisation number forceable
to 1.0 by any submission that guesses the file exists.
"""
from __future__ import annotations

from crdefects.metrics import line_hit_rate, top_k_file_accuracy

GOLD_LINES = {"c1": {"src/a.py": {10}}}
GOLD_FILES = {"c1": {"src/a.py"}}
# The locator is right: line 11 is within the default tolerance of gold 10.
HIT_LINES = {"c1": {"src/a.py": [11]}}


def test_hit_counts_when_the_file_is_served_inside_the_reviewer_budget() -> None:
    ranked_files = {"c1": ["src/a.py", "src/b.py"]}
    assert line_hit_rate(GOLD_LINES, ranked_files, HIT_LINES, k=2) == 1.0
    assert top_k_file_accuracy(GOLD_FILES, ranked_files, k=2) == 1.0


def test_a_file_ranked_past_k_is_a_miss_even_with_a_correct_line() -> None:
    """The reviewer sees 5 files; gold is 6th, so its line hit is never shipped."""
    ranked_files = {"c1": [f"src/f{i}.py" for i in range(5)] + ["src/a.py"]}
    assert top_k_file_accuracy(GOLD_FILES, ranked_files, k=5) == 0.0
    assert line_hit_rate(GOLD_LINES, ranked_files, HIT_LINES, k=5) == 0.0


def test_a_file_absent_from_the_ranking_is_a_miss() -> None:
    """Predicted lines for a file the ranker never listed cannot be served."""
    assert line_hit_rate(GOLD_LINES, {"c1": ["src/b.py"]}, HIT_LINES, k=5) == 0.0


def test_line_hit_never_exceeds_file_localisation_success() -> None:
    """The suite invariant the old implementation could not enforce."""
    cases = [
        ({"c1": ["src/a.py"]}, 1.0),
        ({"c1": ["src/b.py", "src/a.py"]}, 0.0),  # gold pushed out of the top-1
        ({"c1": [f"src/f{i}.py" for i in range(5)] + ["src/a.py"]}, 0.0),
        ({"c1": []}, 0.0),
    ]
    for ranked_files, expected_file in cases:
        file_acc = top_k_file_accuracy(GOLD_FILES, ranked_files, k=1)
        line_hit = line_hit_rate(GOLD_LINES, ranked_files, HIT_LINES, k=1)
        assert file_acc == expected_file
        assert line_hit <= file_acc, ranked_files
