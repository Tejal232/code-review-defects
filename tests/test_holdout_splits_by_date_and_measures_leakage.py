from crdefects.gitlog import CommitRecord, FileChange, FixPair
from crdefects.holdout import (
    build_contamination_report,
    ngram_overlap,
    patch_signature,
    temporal_split,
    word_shingles,
)


def _pair(fix_date: str, subject: str) -> FixPair:
    return FixPair(
        repo="acme/api",
        bug=CommitRecord(sha="a" * 40, date="2022-01-01", subject="Rework", changes=(FileChange("src/a.py", 3, 1),)),
        fix=CommitRecord(sha="c" * 40, date=fix_date, subject=subject, changes=(FileChange("src/a.py", 1, 1),)),
    )


def test_temporal_holdout_keeps_post_cutoff_fixes_out_of_training():
    old = _pair("2023-01-01", "Fix crash")
    new = _pair("2024-08-15", "Fix leak")
    train, holdout = temporal_split([old, new], cutoff="2024-06-01")
    assert train == [old]
    assert holdout == [new]


def test_split_is_keyed_on_fix_date_not_bug_date():
    # bug commit is ancient, fix is recent: pair belongs to the holdout
    pair = _pair("2025-02-01", "Fix regression")
    _, holdout = temporal_split([pair], cutoff="2024-06-01")
    assert holdout == [pair]


def test_ngram_overlap_detects_verbatim_leakage():
    pair = _pair("2024-07-01", "Fix off-by-one in pagination loop")
    leaked = patch_signature(pair)
    assert ngram_overlap(leaked, leaked, n=5) == 1.0
    assert ngram_overlap("totally unrelated prose here now", leaked, n=5) < 0.1


def test_word_shingles_use_sliding_window():
    assert word_shingles("a b c d e f", n=5) == {"a b c d e", "b c d e f"}


def test_contamination_report_flags_and_counts_leaked_pairs():
    pair_a = _pair("2024-07-01", "Fix off-by-one in pagination loop")
    pair_b = _pair("2024-09-01", "Fix race in cache eviction")
    blobs = [patch_signature(pair_a)]  # only pair_a leaked verbatim
    report = build_contamination_report([pair_a, pair_b], blobs, cutoff="2024-06-01", threshold=0.5)
    assert report.n_eval == 2
    assert [p.case_id for p in report.leaked] == [pair_a.case_id]
    assert report.leak_rate == 0.5
    assert report.as_dict()["n_flagged"] == 1
