"""Fix-pair data model, commit-metadata parsing, and unified-diff parsing.

A FixPair is the atomic ground-truth unit: the commit that introduced the
bug (gold location) paired with the later commit that fixed it (gold label
derived from which files/hunks the fix touched). Everything downstream -
baselines, model, metrics, contamination holdout - consumes these records.
Git access itself lives in :mod:`crdefects.ingest`; this module is pure and
fully unit-tested so evaluation reproducibility never depends on a live clone.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FileChange:
    path: str
    added: int = 0
    deleted: int = 0

@dataclass(frozen=True)
class CommitRecord:
    sha: str
    date: str  # ISO-8601, e.g. "2023-11-04" or full timestamp
    subject: str = ""
    changes: tuple[FileChange, ...] = ()
    changed_lines: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(change.path for change in self.changes)

@dataclass(frozen=True)
class FixPair:
    repo: str
    bug: CommitRecord
    fix: CommitRecord

    @property
    def case_id(self) -> str:
        return f"{self.repo}:{self.bug.sha[:7]}->{self.fix.sha[:7]}"

    @property
    def gold_files(self) -> frozenset[str]:
        """Files the fixing commit touched: where the defect lived."""
        return frozenset(self.fix.files)

    @property
    def gold_lines(self) -> dict[str, frozenset[int]]:
        """Gold lines = fix-commit changed lines mapped back onto the bug commit."""
        return {path: frozenset(lines) for path, lines in self.fix.changed_lines.items()}


# ---------------------------------------------------------------------------
# Serialization (JSON; git-independent, so eval runs are replayable)
# ---------------------------------------------------------------------------

def pairs_to_json(pairs: list[FixPair]) -> str:
    return json.dumps([asdict(pair) for pair in pairs], indent=2)

def load_fix_pairs(path: str | Path) -> list[FixPair]:
    return parse_fix_pairs(Path(path).read_text(encoding="utf-8"))

def save_fix_pairs(pairs: list[FixPair], path: str | Path) -> None:
    Path(path).write_text(pairs_to_json(pairs), encoding="utf-8")

def parse_fix_pairs(payload: str) -> list[FixPair]:
    records: list[dict[str, Any]] = json.loads(payload)
    pairs: list[FixPair] = []
    for record in records:
        pairs.append(
            FixPair(
                repo=record["repo"],
                bug=_commit(record["bug"]),
                fix=_commit(record["fix"]),
            )
        )
    return pairs

def _commit(data: dict[str, Any]) -> CommitRecord:
    changes = tuple(FileChange(**change) for change in data.get("changes", []))
    changed_lines = {
        path: tuple(int(line) for line in lines) for path, lines in data.get("changed_lines", {}).items()
    }
    return CommitRecord(
        sha=data["sha"],
        date=data["date"],
        subject=data.get("subject", ""),
        changes=changes,
        changed_lines=changed_lines,
    )


# ---------------------------------------------------------------------------
# Git plumbing parsers (pure; feed them output captured in ingest.py)
# ---------------------------------------------------------------------------

def parse_numstat_line(line: str) -> FileChange | None:
    """Parse one ``git log --numstat`` row: 'added<TAB>deleted<TAB>path'."""
    parts = line.strip().split("\t")
    if len(parts) != 3:
        return None
    added_raw, deleted_raw, path = parts
    added = int(added_raw) if added_raw != "-" else 0
    deleted = int(deleted_raw) if deleted_raw != "-" else 0
    return FileChange(path=path, added=added, deleted=deleted)

def parse_numstat(blob: str) -> list[FileChange]:
    changes = []
    for line in blob.splitlines():
        change = parse_numstat_line(line)
        if change is not None:
            changes.append(change)
    return changes


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

def changed_lines_from_unified(diff_text: str) -> dict[str, list[int]]:
    """Map file path -> added-line numbers on the *new* side of a unified diff.

    This defines line-granularity ground truth: a fix commit's hunks say which
    lines were wrong, and a bug commit's hunks say which lines were introduced.
    """
    result: dict[str, list[int]] = {}
    current_path: str | None = None
    new_line = 0
    in_hunk = False
    for raw in diff_text.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            if target.startswith("b/"):
                target = target[2:]
            current_path = None if target == "/dev/null" else target
            in_hunk = False
        elif _HUNK_RE.match(raw):
            match = _HUNK_RE.match(raw)
            assert match is not None
            new_line = int(match.group(1))
            in_hunk = True
        elif raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        elif in_hunk and current_path is not None:
            if raw.startswith("+"):
                result.setdefault(current_path, []).append(new_line)
                new_line += 1
            elif raw.startswith("-"):
                continue
            else:  # context line
                new_line += 1
    return result
