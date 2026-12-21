"""Non-negotiable baselines. A model that cannot beat these is not shipped."""

from __future__ import annotations

import json
import random
import shlex
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

from crdefects.gitlog import CommitRecord


@dataclass(frozen=True)
class DefectLocation:
    """One proposed defect site at file/line granularity, from any source."""

    path: str
    line: int
    rule: str = ""
    message: str = ""
    tool: str = ""

def rank_by_recency(candidates: Sequence[str], history: Sequence[CommitRecord]) -> list[str]:
    """Most-recently-changed candidate first; ties broken by churn, then name.

    This is the "last-changed file" heuristic: in real repos, the file that
    was just edited is statistically the most likely next defect site, and it
    is what a no-ML reviewer shortcut looks like.
    """
    recency: dict[str, str] = {}
    churn: dict[str, int] = {}
    for commit in history:
        for change in commit.changes:
            if change.path in recency:
                if commit.date > recency[change.path]:
                    recency[change.path] = commit.date
            else:
                recency[change.path] = commit.date
            churn[change.path] = churn.get(change.path, 0) + change.added + change.deleted
    fallback = "0000-01-01"
    return sorted(candidates, key=lambda path: (recency.get(path, fallback), churn.get(path, 0), ), reverse=True)

class RandomLocator:
    """Seeded uniform ranking over candidates - the floor of usefulness."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def rank(self, candidates: Sequence[str]) -> list[str]:
        shuffled = list(candidates)
        random.Random(self.seed).shuffle(shuffled)
        return shuffled

class LastChangedLocator:
    def __init__(self, history: Sequence[CommitRecord]) -> None:
        self._history = list(history)

    def rank(self, candidates: Sequence[str]) -> list[str]:
        return rank_by_recency(candidates, self._history)


# ---------------------------------------------------------------------------
# Static analyser adapters
# ---------------------------------------------------------------------------

def build_pylint_command(files: Sequence[str], output_format: str = "json2") -> list[str]:
    return ["pylint", f"--output-format={output_format}", "--disable=missing-docstring", *files]

def parse_pylint_json(payload: str) -> list[DefectLocation]:
    """Parse pylint ``--output-format=json2`` (falls back to legacy json keys)."""
    data = json.loads(payload)
    items = data.get("messages", data) if isinstance(data, dict) else data
    locations: list[DefectLocation] = []
    for item in items:
        locations.append(
            DefectLocation(
                path=str(item.get("path", "")),
                line=int(item.get("line", 0) or 0),
                rule=str(item.get("message-id") or item.get("symbol") or "?"),
                message=str(item.get("message", "")),
                tool="pylint",
            )
        )
    return locations

def build_spotbugs_command(aux_classpath: Sequence[str], target_dir: str) -> list[str]:
    joined = ",".join(aux_classpath)
    return ["spotbugs", "-textui", "-auxclasspath", joined, "-xml:withMessages", target_dir]

def parse_spotbugs_xml(xml_text: str) -> list[DefectLocation]:
    """Parse SpotBugs ``-xml:withMessages`` output into DefectLocations."""
    root = ET.fromstring(xml_text)
    locations: list[DefectLocation] = []
    for bug in root.iter("BugInstance"):
        direct = bug.findall("SourceLine")
        source_line = next((sl for sl in direct if sl.get("primary") == "true"), None)
        if source_line is None:
            source_line = direct[0] if direct else next(bug.iter("SourceLine"), None)
        if source_line is None:
            continue
        path = source_line.get("sourcepath", "") or source_line.get("sourcefile", "")
        line = int(source_line.get("start", 0) or 0)
        locations.append(
            DefectLocation(
                path=path,
                line=line,
                rule=bug.get("type", "?"),
                message=(bug.findtext("LongMessage") or bug.findtext("ShortMessage") or "").strip(),
                tool="spotbugs",
            )
        )
    return locations

def spotbugs_cli_available() -> bool:
    """Cheap probe so Java evaluation can degrade to pylint/random cleanly."""
    import shutil

    return shutil.which("spotbugs") is not None

def shell_join(cmd: Sequence[str]) -> str:
    return shlex.join(cmd)
