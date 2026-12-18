
import pytest

from src.partD_retrieval import (
    tokenize,
    reciprocal_rank_fusion,
    cross_encoder_rerank,
    reciprocal_rank,
    hit_at_k,
    bm25_search,
)

from app import rag


def make_result(doc_id, score=0.8):
    return {
        "doc_id": doc_id,
        "text": f"{doc_id}: sample policy",
        "score": score,
    }


def test_tokenize_uses_lowercase_alphanumeric_tokens():
    assert tokenize("Hello WORLD 123!") == [
        "hello", "world", "123"
    ]


def test_reciprocal_rank_fusion_combines_rankings():
    dense = [
        make_result("A"),
        make_result("B"),
    ]
    bm25 = [
        make_result("B"),
        make_result("C"),
    ]

    results = reciprocal_rank_fusion(
        dense,
        bm25,
        k=60,
        top_k=3,
    )

    assert results[0]["doc_id"] == "B"
    assert len(results) == 3
    assert results[0]["score"] > results[1]["score"]


def test_reciprocal_rank_fusion_respects_top_k():
    dense = [make_result("A"), make_result("B")]
    results = reciprocal_rank_fusion(
        dense, [], top_k=1
    )

    assert len(results) == 1
    assert results[0]["doc_id"] == "A"


def test_cross_encoder_fallback_preserves_hybrid_order():
    hybrid = [
        make_result("A"),
        make_result("B"),
    ]

    results = cross_encoder_rerank(
        "test question",
        hybrid,
        cross_encoder=None,
        top_k=2,
    )

    assert [item["doc_id"] for item in results] == [
        "A", "B"
    ]
    assert all(
        item["rerank_method"] == "hybrid_fallback"
        for item in results
    )


def test_cross_encoder_fallback_handles_empty_results():
    assert cross_encoder_rerank(
        "question", [], cross_encoder=None
    ) == []


def test_cross_encoder_model_reranks_results():
    class FakeCrossEncoder:
        def predict(self, pairs):
            return [0.2, 0.9]

    hybrid = [
        make_result("A"),
        make_result("B"),
    ]

    results = cross_encoder_rerank(
        "question",
        hybrid,
        cross_encoder=FakeCrossEncoder(),
    )

    assert results[0]["doc_id"] == "B"
    assert results[0]["rerank_method"] == "cross_encoder"
    assert results[0]["score"] == pytest.approx(0.9)


def test_reciprocal_rank():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]

    assert reciprocal_rank("B", results) == pytest.approx(0.5)
    assert reciprocal_rank("Z", results) == 0.0


def test_hit_at_k():
    results = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
        make_result("D"),
    ]

    assert hit_at_k("C", results, k=3) == 1
    assert hit_at_k("D", results, k=3) == 0


def test_bm25_returns_only_positive_score_documents():
    class FakeBM25:
        def get_scores(self, tokens):
            return [0.0, 2.5, 1.0]

    policies = [
        {"doc_id": "A", "text": "policy A"},
        {"doc_id": "B", "text": "policy B"},
        {"doc_id": "C", "text": "policy C"},
    ]

    results = bm25_search(
        "refund question",
        policies,
        FakeBM25(),
        top_k=3,
    )

    assert [item["doc_id"] for item in results] == [
        "B", "C"
    ]
    assert all(item["score"] > 0 for item in results)


def test_rag_refuses_below_threshold(monkeypatch):
    monkeypatch.setattr(
        rag,
        "dense_search",
        lambda *args, **kwargs: [make_result("A", 0.2)],
    )

    result = rag.answer(
        "unrelated question",
        0.25,
        None,
        None,
        [],
        None,
    )

    assert result["accepted"] is False
    assert result["answer"] == rag.REFUSAL_MESSAGE
    assert result["doc_id"] is None
    assert result["context"] is None


def test_rag_accepts_question_and_returns_hybrid_policy(
    monkeypatch,
):
    monkeypatch.setattr(
        rag,
        "dense_search",
        lambda *args, **kwargs: [make_result("A", 0.8)],
    )

    monkeypatch.setattr(
        rag,
        "hybrid_search",
        lambda *args, **kwargs: [make_result("B", 0.7)],
    )

    result = rag.answer(
        "refund question",
        0.25,
        None,
        None,
        [],
        None,
    )

    assert result["accepted"] is True
    assert result["doc_id"] == "B"
    assert result["answer"] == "B: sample policy"
    assert result["context"] == "B: sample policy"


def test_rag_refuses_when_hybrid_results_are_empty(
    monkeypatch,
):
    monkeypatch.setattr(
        rag,
        "dense_search",
        lambda *args, **kwargs: [make_result("A", 0.8)],
    )

    monkeypatch.setattr(
        rag,
        "hybrid_search",
        lambda *args, **kwargs: [],
    )

    result = rag.answer(
        "refund question",
        0.25,
        None,
        None,
        [],
        None,
    )

    assert result["accepted"] is False
    assert result["answer"] == rag.REFUSAL_MESSAGE
    assert result["doc_id"] is None
