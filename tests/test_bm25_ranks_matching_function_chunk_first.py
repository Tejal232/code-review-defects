from crdefects.bm25 import BM25Index
from crdefects.chunk import Chunk, tokenize_code
from crdefects.retriever import ChunkRetriever, reciprocal_rank_fusion


def _chunks():
    return [
        Chunk("src/http.py", "parse_http_headers", 10, 30, "def parse_http_headers(raw):\n    return raw.split(':')"),
        Chunk("src/train.py", "train_model", 3, 25, "def train_model(data, epochs):\n    return fit(data, epochs)"),
    ]


def test_bm25_ranks_document_containing_query_terms_first():
    index = BM25Index()
    for chunk in _chunks():
        index.add(chunk.doc_id, tokenize_code(chunk.code))
    hits = index.search(tokenize_code("parse http headers"), k=2)
    assert hits[0][0] == "src/http.py:10"
    assert hits[0][1] > 0


def test_bm25_ties_break_deterministically_by_doc_id():
    index = BM25Index()
    index.add("z.py", tokenize_code("shared term"))
    index.add("a.py", tokenize_code("shared term"))
    hits = index.search(["shared", "term"], k=2)
    assert [doc_id for doc_id, _ in hits] == ["a.py", "z.py"]


def test_bm25_gives_zero_score_to_unknown_terms():
    index = BM25Index()
    index.add("a.py", tokenize_code("def alpha(): pass"))
    assert index.scores(["beta"]) == {}


def test_retriever_returns_chunks_and_ranks_files_for_query():
    retriever = ChunkRetriever(_chunks())
    scored = retriever.retrieve("train model epochs", k=2)
    assert scored[0].chunk.name == "train_model"
    assert retriever.files_for("parse http headers", k=1) == ["src/http.py"]


def test_hybrid_fusion_merges_two_rankings_by_weight():
    fused = reciprocal_rank_fusion(
        [["a", "b", "c"], ["b", "a"]],
        [1.0, 0.5],
    )
    assert fused == ["a", "b", "c"]


def test_fusion_rejects_mismatched_rankings_and_weights():
    import pytest

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], [1.0, 2.0])
