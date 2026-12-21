from crdefects.gitlog import CommitRecord, FileChange
from crdefects.ingest import is_fix_subject, mine_fix_pairs


def _commit(sha_char: str, date: str, subject: str, paths: list[str]) -> CommitRecord:
    return CommitRecord(
        sha=sha_char * 40,
        date=date,
        subject=subject,
        changes=tuple(FileChange(p, 2, 1) for p in paths),
    )


def test_fix_messages_are_recognised_and_merges_rejected():
    assert is_fix_subject("Fix NPE in order serialization")
    assert is_fix_subject("resolves crash on empty input")
    assert not is_fix_subject("Add dark mode toggle")
    assert not is_fix_subject("Merge branch 'main' into feature")


def test_mining_pairs_fix_with_most_recent_commit_touching_same_file():
    commits = [
        _commit("a", "2023-01-01", "Rework parser", ["src/parser.py"]),
        _commit("b", "2023-01-02", "Bump docs", ["README.md"]),
        _commit("c", "2023-01-03", "Improve parser speed", ["src/parser.py"]),
        _commit("d", "2023-01-04", "Fix crash in parser", ["src/parser.py", "tests/test_parser.py"]),
    ]
    pairs = mine_fix_pairs("acme/api", commits)
    assert len(pairs) == 1
    bug, fix = pairs[0].bug, pairs[0].fix
    assert bug.sha == "c" * 40  # most recent same-file commit before the fix
    assert fix.sha == "d" * 40


def test_pairs_whose_fix_only_touches_tests_are_dropped():
    commits = [
        _commit("a", "2023-01-01", "Rework parser", ["src/parser.py"]),
        _commit("f", "2023-01-05", "Fix flaky test", ["tests/test_parser.py"]),
    ]
    assert mine_fix_pairs("acme/api", commits) == []
