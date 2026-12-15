
import numpy as np
import pytest

from src.reranking import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_TOP_K,
    RERANKING_MODEL,
    get_reranking_info,
    rerank_retrieval_results,
    rerank_results,
)


@pytest.fixture
def sample_results():
    return [
        {
            "chunk_id": "DOC_001_B0001_C001",
            "text": "Database indexes improve query performance by reducing data scans.",
            "metadata": {
                "document_id": "DOC_001",
                "document_name": "Database Guide",
                "category": "technical",
                "page_number": 1
            },
            "retrieval_score": 0.85,
            "retrieval_method": "hybrid"
        },
        {
            "chunk_id": "DOC_001_B0002_C001",
            "text": "Employee leave policies explain annual and sick leave entitlements.",
            "metadata": {
                "document_id": "DOC_001",
                "document_name": "Database Guide",
                "category": "technical",
                "page_number": 2
            },
            "retrieval_score": 0.72,
            "retrieval_method": "hybrid"
        },
        {
            "chunk_id": "DOC_001_B0003_C001",
            "text": "A B-tree index can help PostgreSQL locate matching rows efficiently.",
            "metadata": {
                "document_id": "DOC_001",
                "document_name": "Database Guide",
                "category": "technical",
                "page_number": 3
            },
            "retrieval_score": 0.68,
            "retrieval_method": "hybrid"
        }
    ]


def test_reranking_returns_valid_results(sample_results):
    query = "How do database indexes improve query performance?"

    results = rerank_results(
        query=query,
        retrieved_results=sample_results,
        top_k=3,
        batch_size=DEFAULT_BATCH_SIZE
    )

    assert len(results) == 3
    assert all("rerank_score" in result for result in results)
    assert all("rerank_rank" in result for result in results)

    scores = [result["rerank_score"] for result in results]

    assert np.isfinite(scores).all()
    assert scores == sorted(scores, reverse=True)

    assert [result["rerank_rank"] for result in results] == [1, 2, 3]


def test_reranking_preserves_metadata_and_retrieval_information(sample_results):
    query = "How do database indexes improve query performance?"

    results = rerank_results(
        query=query,
        retrieved_results=sample_results,
        top_k=3
    )

    original_by_id = {
        result["chunk_id"]: result
        for result in sample_results
    }

    for result in results:
        original = original_by_id[result["chunk_id"]]

        assert result["metadata"] == original["metadata"]
        assert result["retrieval_score"] == original["retrieval_score"]
        assert result["retrieval_method"] == original["retrieval_method"]
        assert isinstance(result["rerank_score"], float)


def test_reranking_respects_top_k(sample_results):
    results = rerank_results(
        query="How do database indexes improve query performance?",
        retrieved_results=sample_results,
        top_k=2
    )

    assert len(results) == 2
    assert [result["rerank_rank"] for result in results] == [1, 2]


def test_reranking_empty_results():
    results = rerank_results(
        query="How do database indexes work?",
        retrieved_results=[]
    )

    assert results == []


def test_reranking_response_structure(sample_results):
    response = rerank_retrieval_results(
        query="How do database indexes improve query performance?",
        retrieval_results={"results": sample_results},
        top_k=2
    )

    assert len(response["results"]) == 2
    assert response["reranking_model"] == RERANKING_MODEL
    assert response["reranking_device"] == DEFAULT_DEVICE


def test_reranking_invalid_query(sample_results):
    with pytest.raises(ValueError):
        rerank_results(
            query=" ",
            retrieved_results=sample_results
        )


def test_reranking_invalid_top_k(sample_results):
    with pytest.raises(ValueError):
        rerank_results(
            query="Database indexing",
            retrieved_results=sample_results,
            top_k=0
        )


def test_reranking_invalid_batch_size(sample_results):
    with pytest.raises(ValueError):
        rerank_results(
            query="Database indexing",
            retrieved_results=sample_results,
            batch_size=0
        )


def test_reranking_configuration():
    info = get_reranking_info()

    assert info["model"] == RERANKING_MODEL
    assert info["device"] == DEFAULT_DEVICE
    assert info["default_top_k"] == DEFAULT_TOP_K
    assert info["default_batch_size"] == DEFAULT_BATCH_SIZE
    assert info["score_type"] == "Raw cross-encoder relevance score"
