"""Localizer model: the learnable component that beats the baselines.

Interface contract: given a ReviewCase (a PR diff + repository snapshot),
return ranked (path, line, function) proposals. Everything trainable is
behind ``score_functions``; the wiring around it is plain Python and tested.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from crdefects.chunk import Chunk
from crdefects.retriever import ChunkRetriever


try:  # torch is optional at import time; tests run without it
    import torch as _torch
except ImportError:  # pragma: no cover
    _torch = None

def torch_available() -> bool:
    return _torch is not None

@dataclass(frozen=True)
class Proposal:
    path: str
    line: int
    function: str
    score: float
    rationale: str = ""

@dataclass
class ReviewCase:
    """Everything the localizer sees for one pull request."""

    repo: str
    diff_text: str
    changed_paths: list[str]
    added_lines: dict[str, list[int]] = field(default_factory=dict)
    query_text: str = ""

class Localizer(Protocol):
    name: str

    def localize(self, case: ReviewCase, top_k: int) -> list[Proposal]: ...

class RetrievalLocalizer:
    """Strong non-parametric model: rank candidate files/lines via BM25 only.

    This is the "retrieval over the repository" required component and the
    honest floor for the fine-tuned scorer: it needs no training and no GPU.
    """

    name = "retrieval-bm25"

    def __init__(self, retriever: ChunkRetriever, chunks_by_path: dict[str, Sequence[Chunk]]) -> None:
        self._retriever = retriever
        self._chunks_by_path = chunks_by_path

    def localize(self, case: ReviewCase, top_k: int) -> list[Proposal]:
        query = case.query_text or case.diff_text
        ranked_files = self._retriever.files_for(query, k=top_k)
        proposals: list[Proposal] = []
        for rank, path in enumerate(ranked_files):
            # Bias towards lines the PR itself touched: a review comment on
            # untouched code is noise by definition.
            candidate_lines = case.added_lines.get(path) or _first_lines(self._chunks_by_path.get(path, ()))
            if not candidate_lines:
                continue
            score = 1.0 / (rank + 1)
            proposals.append(
                Proposal(
                    path=path,
                    line=candidate_lines[0],
                    function=_function_at(self._chunks_by_path.get(path, ()), candidate_lines[0]),
                    score=score,
                    rationale=f"BM25 rank {rank + 1} for diff tokens",
                )
            )
        return proposals[:top_k]

class HybridModelLocalizer:
    """Fine-tuned code-encoder reranker fused with retrieval via RRF.

    Week-3 job (genuinely the builder's): load a pretrained code encoder
    (torch), encode (diff_window, candidate_function) pairs, train a pairwise
    ranking head on pre-cutoff fix pairs, and implement ``score_functions``.
    Guarded so the repo works and tests pass without torch installed.
    """

    name = "hybrid-reranker"

    def __init__(
        self,
        retriever: ChunkRetriever,
        chunks_by_path: dict[str, Sequence[Chunk]],
        alpha: float = 0.5,
    ) -> None:
        if _torch is None:
            raise RuntimeError("torch is required for HybridModelLocalizer; install the [model] extra")
        self._retriever = retriever
        self._chunks_by_path = chunks_by_path
        self._alpha = alpha

    def score_functions(self, case: ReviewCase, candidates: Sequence[Chunk]) -> list[float]:
        """Similarity scores from the fine-tuned encoder. Week-3 builder task."""
        raise NotImplementedError(
            "Train the encoder + ranking head on pre-cutoff fix pairs (week 3) and implement scoring here."
        )

    def localize(self, case: ReviewCase, top_k: int) -> list[Proposal]:
        raise NotImplementedError("Fuse score_functions with BM25 via reciprocal_rank_fusion (week 3).")

def _first_lines(chunks: Sequence[Chunk], limit: int = 5) -> list[int]:
    lines: list[int] = []
    for chunk in chunks:
        lines.extend(range(chunk.start_line, min(chunk.end_line, chunk.start_line + limit) + 1))
    return sorted(set(lines))

def _function_at(chunks: Sequence[Chunk], line: int) -> str:
    best = ""
    best_start = -1
    for chunk in chunks:
        if chunk.start_line <= line <= chunk.end_line and chunk.start_line > best_start:
            best, best_start = chunk.name, chunk.start_line
    return best
