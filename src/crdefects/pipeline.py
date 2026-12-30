"""End-to-end review pipeline: index a repo, parse a PR diff, gate proposals.

Glue that must actually run: directory indexing, diff -> query construction,
delegation to a localizer, and the false-positive budget gate.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from crdefects.baselines import DefectLocation
from crdefects.chunk import Chunk, chunk_python_source, language_for_path
from crdefects.config import DEFAULT_TOP_K_FILES
from crdefects.gitlog import changed_lines_from_unified
from crdefects.metrics import max_comments_within_budget
from crdefects.model_localizer import Proposal, RetrievalLocalizer, ReviewCase
from crdefects.retriever import ChunkRetriever, reciprocal_rank_fusion

_SKIP_DIRS = {".git", "node_modules", "__pycache__", "build", "dist", "venv", ".venv", "target"}

class ReviewRequest(BaseModel):
    repo: str
    diff: str = Field(description="Unified diff of the pull request under review.")
    top_k: int | None = Field(
        None,
        description="Proposals to keep. Omit to use the deployment's CRD_TOP_K_FILES.",
    )
    precision_estimate: float | None = Field(
        None,
        description="Holdout precision of the active localizer; used to size the FP budget.",
    )

    def resolve_top_k(self, configured: int) -> int:
        """A caller-set number wins; otherwise the deployment setting is the cap.

        The default lives here rather than in the field so an omitted `top_k` cannot
        silently outrank `CRD_TOP_K_FILES`.
        """
        return self.top_k if self.top_k is not None else configured

class DefectProposal(BaseModel):
    path: str
    line: int
    function: str
    score: float
    source: str
    rationale: str = ""

def build_index_from_dir(root: str | Path) -> tuple[ChunkRetriever, dict[str, list[Chunk]]]:
    """Walk a repo snapshot, chunk every Python file, build BM25.

    Java files are skipped until ``chunk_java_source`` lands (week 1); they are
    reported by :func:`unindexed_sources` so nothing fails silently.
    """
    root = Path(root)
    chunks: list[Chunk] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for filename in filenames:
            file_path = Path(dirpath) / filename
            rel = file_path.relative_to(root).as_posix()
            if language_for_path(rel) != "python":
                continue
            try:
                source = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            chunks.extend(chunk_python_source(rel, source))
    by_path: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_path[chunk.path].append(chunk)
    return ChunkRetriever(chunks), dict(by_path)

def unindexed_sources(root: str | Path) -> list[str]:
    """Files whose language chunker is not implemented yet (Java today)."""
    root = Path(root)
    skipped: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for filename in filenames:
            rel = (Path(dirpath) / filename).relative_to(root).as_posix()
            if language_for_path(rel) == "java":
                skipped.append(rel)
    return skipped

def query_text_from_diff(diff_text: str) -> str:
    """Concatenate added lines as the retrieval query; headers are noise."""
    lines: list[str] = []
    for raw in diff_text.splitlines():
        if raw.startswith("+") and not raw.startswith("+++"):
            lines.append(raw[1:])
    return "\n".join(lines)

def gate_by_fp_budget(
    proposals: Sequence[Proposal], precision: float | None, fp_budget_per_pr: float
) -> list[Proposal]:
    """Ship at most as many comments as the reviewer tolerance allows."""
    if precision is None or precision >= 1.0:
        return list(proposals)
    allowed = max_comments_within_budget(precision, fp_budget_per_pr)
    return list(proposals[:allowed])

def review_diff(
    request: ReviewRequest,
    retriever: ChunkRetriever,
    chunks_by_path: dict[str, Sequence[Chunk]],
    fp_budget_per_pr: float = 1.0,
    static_locations: Sequence[DefectLocation] | None = None,
    top_k_files: int = DEFAULT_TOP_K_FILES,
) -> list[DefectProposal]:
    """Localise likely defects for one PR diff.

    When static-analyser output is supplied, its file ranking is fused with
    the retrieval ranking via reciprocal rank fusion - the analyser acts as an
    independent prior, not as the product.
    """
    added_lines = changed_lines_from_unified(request.diff)
    case = ReviewCase(
        repo=request.repo,
        diff_text=request.diff,
        changed_paths=sorted(added_lines),
        added_lines=added_lines,
        query_text=query_text_from_diff(request.diff),
    )
    localizer = RetrievalLocalizer(retriever, {k: list(v) for k, v in chunks_by_path.items()})
    top_k = request.resolve_top_k(top_k_files)
    proposals = localizer.localize(case, top_k * 2)

    if static_locations:
        retrieval_files = [p.path for p in proposals]
        static_files = [loc.path for loc in static_locations]
        fused_files = reciprocal_rank_fusion([retrieval_files, static_files], [1.0, 0.6])
        by_path = {p.path: p for p in proposals}
        ordered = [by_path[f] for f in fused_files if f in by_path]
        extra = [p for p in proposals if p.path not in by_path]
        proposals = ordered + extra

    proposals = gate_by_fp_budget(proposals, request.precision_estimate, fp_budget_per_pr)[:top_k]
    return [
        DefectProposal(
            path=p.path,
            line=p.line,
            function=p.function,
            score=round(p.score, 4),
            source=localizer.name,
            rationale=p.rationale,
        )
        for p in proposals
    ]
