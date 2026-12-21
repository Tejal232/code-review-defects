"""The learnable localizer must fail loudly until fine-tuning is done, and the
retrieval-only path must work everywhere. torch is guarded via importorskip.
"""

import pytest

from crdefects.chunk import Chunk
from crdefects.model_localizer import RetrievalLocalizer, ReviewCase
from crdefects.retriever import ChunkRetriever

CHUNKS = [
    Chunk(
        "src/cache.py",
        "evict_lru",
        5,
        20,
        "def evict_lru(cache, limit):\n    while len(cache) > limit:\n        cache.popitem(last=False)",
    ),
    Chunk("src/report.py", "render_pdf", 2, 15, "def render_pdf(rows):\n    return pdf.merge(rows)"),
]

CASE = ReviewCase(
    repo="acme/api",
    diff_text="diff stub",
    changed_paths=["src/cache.py"],
    added_lines={"src/cache.py": [7]},
    query_text="evict entries when cache exceeds limit",
)


def test_retrieval_localizer_proposes_function_and_line_without_torch():
    localizer = RetrievalLocalizer(ChunkRetriever(CHUNKS), {"src/cache.py": [CHUNKS[0]], "src/report.py": [CHUNKS[1]]})
    proposals = localizer.localize(CASE, top_k=1)
    assert proposals[0].path == "src/cache.py"
    assert proposals[0].function == "evict_lru"
    assert proposals[0].line in range(5, 21)


def test_hybrid_localizer_requires_finetuned_scorer_before_shipping():
    pytest.importorskip("torch", reason="fine-tuned reranker needs torch (GPU/optional extra)")
    from crdefects.model_localizer import HybridModelLocalizer

    localizer = HybridModelLocalizer(ChunkRetriever(CHUNKS), {"src/cache.py": [CHUNKS[0]]})
    with pytest.raises(NotImplementedError):
        localizer.score_functions(CASE, CHUNKS)
    with pytest.raises(NotImplementedError):
        localizer.localize(CASE, top_k=3)
