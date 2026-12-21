"""Retrieval over repository chunks: BM25 now, hybrid fusion with embeddings."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from crdefects.bm25 import BM25Index
from crdefects.chunk import Chunk, tokenize_code


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float

class ChunkRetriever:
    """BM25 over function-level chunks of one repository snapshot."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.index = BM25Index()
        for chunk in chunks:
            self.chunks[chunk.doc_id] = chunk
            self.index.add(chunk.doc_id, tokenize_code(chunk.code))

    def retrieve(self, query_text: str, k: int = 10) -> list[ScoredChunk]:
        hits = self.index.search(tokenize_code(query_text), k=k)
        return [ScoredChunk(chunk=self.chunks[doc_id], score=score) for doc_id, score in hits]

    def files_for(self, query_text: str, k: int = 10) -> list[str]:
        """Ranked file paths touched by the top-k retrieved chunks (deduped)."""
        seen: dict[str, None] = {}
        for hit in self.retrieve(query_text, k=max(k * 3, k)):
            seen.setdefault(hit.chunk.path, None)
            if len(seen) >= k:
                break
        return list(seen)

def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float],
    k_constant: int = 60,
) -> list[str]:
    """Fuse ranked doc-id lists (e.g. BM25 + vector + static analyser).

    Deterministic: fused score desc, then doc_id asc.
    """
    if len(rankings) != len(weights):
        raise ValueError("rankings and weights must have equal length")
    scores: defaultdict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=False):
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] += weight / (k_constant + rank + 1)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
