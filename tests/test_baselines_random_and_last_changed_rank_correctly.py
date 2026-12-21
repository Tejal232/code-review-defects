from crdefects.baselines import LastChangedLocator, RandomLocator, rank_by_recency
from crdefects.gitlog import CommitRecord, FileChange


def _commit(sha: str, date: str, path: str, added: int) -> CommitRecord:
    return CommitRecord(sha=sha * 40, date=date, subject="tweak", changes=(FileChange(path, added, 0),))


def test_random_locator_is_seeded_and_reproducible():
    files = [f"src/mod{i}.py" for i in range(12)]
    assert RandomLocator(seed=7).rank(files) == RandomLocator(seed=7).rank(files)
    assert sorted(RandomLocator(seed=7).rank(files)) == sorted(files)


def test_last_changed_file_heuristic_prefers_recency_then_churn():
    history = [
        _commit("1", "2023-01-01", "src/old.py", 500),
        _commit("2", "2024-05-01", "src/new.py", 5),
        _commit("3", "2023-06-01", "src/mid.py", 10),
    ]
    ranked = rank_by_recency(["src/old.py", "src/mid.py", "src/new.py", "src/unseen.py"], history)
    assert ranked[0] == "src/new.py"
    assert ranked[-1] == "src/unseen.py"  # never-changed candidates sink


def test_locator_object_wraps_history():
    history = [_commit("1", "2024-01-01", "a.py", 1)]
    assert LastChangedLocator(history).rank(["b.py", "a.py"]) == ["a.py", "b.py"]
