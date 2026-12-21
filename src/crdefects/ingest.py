"""Mine bug-introducing -> fixing commit pairs from real repository history.

The pure mining logic (:func:`mine_fix_pairs`, :func:`is_fix_subject`) works on
in-memory :class:`~crdefects.gitlog.CommitRecord` lists and is fully unit
tested. The GitPython helpers at the bottom do the actual clone/log work and
are only used by ``make ingest`` (they need a real repo and network).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from crdefects.gitlog import CommitRecord, FileChange, FixPair


FIX_KEYWORDS = re.compile(
    r"\b(fix|fixes|fixed|bug|bugfix|crash|regression|defect|repair|resolve[sd]?|error handling|null ?pointr?)\b",
    re.IGNORECASE,
)
MERGE_SUBJECT = re.compile(r"^merge\b", re.IGNORECASE)

def is_fix_subject(subject: str) -> bool:
    """Heuristic: commit message claims a repair. Week 1 tightens this with the
    mineSStuBs file-overlap checks (a real fix must touch code, not only tests/docs).
    """
    if MERGE_SUBJECT.match(subject.strip()):
        return False
    return bool(FIX_KEYWORDS.search(subject))

def mine_fix_pairs(
    repo: str,
    commits: Sequence[CommitRecord],
    max_lookback: int = 20,
) -> list[FixPair]:
    """Pair each fix commit with the most recent earlier commit sharing a file.

    ``commits`` must be oldest-first. The earlier commit is the candidate
    bug-introducing change (same rationale as the SStuB mining literature: the
    file overlap plus temporal adjacency is weak but checkable supervision).
    Pairs where the overlap is only test files are dropped.
    """
    pairs: list[FixPair] = []
    for index, fix_commit in enumerate(commits):
        if not is_fix_subject(fix_commit.subject):
            continue
        touched = {path for path in fix_commit.files if not _is_test_path(path)}
        if not touched:
            continue
        for back in range(index - 1, max(index - max_lookback, 0) - 1, -1):
            earlier = commits[back]
            if touched & set(earlier.files):
                pairs.append(FixPair(repo=repo, bug=earlier, fix=fix_commit))
                break
    return pairs

def _is_test_path(path: str) -> bool:
    lowered = path.lower()
    return "/test" in f"/{lowered}" or lowered.endswith(("_test.py", "test_.py")) or "tests/" in lowered

def clone_or_pull(url: str, dest: Path) -> Path:
    """Clone ``url`` into ``dest`` (or fetch if present). Needs git + network."""
    from git import Repo  # GitPython; import guarded so tests never require a clone

    if (dest / ".git").exists():
        Repo(dest).remotes.origin.fetch("--tags")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(url, dest)
    return dest

def collect_commits(repo_dir: Path, max_count: int = 5000) -> list[CommitRecord]:
    """Read history oldest-first as CommitRecords (numstat only, no patches)."""
    from git import Repo

    records: list[CommitRecord] = []
    repo = Repo(repo_dir)
    for commit in repo.iter_commits(max_count=max_count):
        parent = commit.parents[0] if commit.parents else commit
        added_total: dict[str, tuple[int, int]] = {}
        for d in commit.diff(parent, create_patch=True):
            path = d.b_path or d.a_path or ""
            text = d.diff.decode("utf-8", "replace") if isinstance(d.diff, bytes) else str(d.diff)
            added = sum(1 for ln in text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
            deleted = sum(1 for ln in text.splitlines() if ln.startswith("-") and not ln.startswith("---"))
            added_total[path] = (added, deleted)
        records.append(
            CommitRecord(
                sha=commit.hexsha,
                date=commit.committed_datetime.strftime("%Y-%m-%d"),
                subject=commit.message.splitlines()[0] if commit.message else "",
                changes=tuple(FileChange(p, a, dl) for p, (a, dl) in added_total.items()),
            )
        )
    return list(reversed(records))
