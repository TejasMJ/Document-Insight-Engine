
import numpy as np
import pytest

import src.pipeline as pipeline


def sample_retrieval_results():
    return [
        {
            "chunk_id": "DOC_001_P0001_C001",
            "text": "PostgreSQL uses B-tree indexes for standard index creation.",
            "metadata": {
                "document_id": "DOC_001",
                "document_name": "PostgreSQL Guide.pdf",
                "category": "technical",
                "page_number": 1
            },
            "retrieval_score": 0.85,
            "retrieval_method": "hybrid"
        },
        {
            "chunk_id": "DOC_002_B0001_C001",
            "text": "Employee policies explain annual leave entitlements.",
            "metadata": {
                "document_id": "DOC_002",
                "document_name": "Employee Handbook.html",
                "category": "corporate_hr"
            },
            "retrieval_score": 0.72,
            "retrieval_method": "hybrid"
        }
    ]


def test_generate_document_id():
    first = pipeline.generate_document_id()
    second = pipeline.generate_document_id()

    assert first.startswith("DOC_")
    assert second.startswith("DOC_")
    assert first != second


def test_prepare_chroma_metadata():
    chunk = {
        "chunk_id": "DOC_001_P0001_C001",
        "document_id": "DOC_001",
        "document_name": "PostgreSQL Guide.pdf",
        "category": "technical",
        "file_extension": ".pdf",
        "content_type": "page",
        "token_count": 250,
        "metadata": {
            "page_number": 12,
            "nested_value": {"ignored": True},
            "empty_value": None
        }
    }

    metadata = pipeline.prepare_chroma_metadata(chunk)

    assert metadata["document_id"] == "DOC_001"
    assert metadata["document_name"] == "PostgreSQL Guide.pdf"
    assert metadata["category"] == "technical"
    assert metadata["page_number"] == 12
    assert "nested_value" not in metadata
    assert "empty_value" not in metadata


def test_validate_chunks():
    chunks = [
        {
            "chunk_id": "DOC_001_B0001_C001",
            "document_id": "DOC_001",
            "document_name": "Guide.txt",
            "category": "technical",
            "text": "Example document content."
        }
    ]

    pipeline.validate_chunks(chunks)


def test_validate_chunks_rejects_duplicate_ids():
    chunk = {
        "chunk_id": "DOC_001_B0001_C001",
        "document_id": "DOC_001",
        "document_name": "Guide.txt",
        "category": "technical",
        "text": "Example document content."
    }

    with pytest.raises(ValueError):
        pipeline.validate_chunks([chunk, chunk.copy()])


def test_validate_chunks_rejects_empty_content():
    chunk = {
        "chunk_id": "DOC_001_B0001_C001",
        "document_id": "DOC_001",
        "document_name": "Guide.txt",
        "category": "technical",
        "text": " "
    }

    with pytest.raises(ValueError):
        pipeline.validate_chunks([chunk])


def test_dense_retrieval_pipeline(monkeypatch):
    expected = sample_retrieval_results()

    monkeypatch.setattr(
        pipeline.retrieval,
        "dense_retrieval",
        lambda **kwargs: expected
    )

    monkeypatch.setattr(
        pipeline.reranking,
        "rerank_results",
        lambda query, retrieved_results, top_k, batch_size:
            retrieved_results[:top_k]
    )

    result = pipeline.retrieve_documents(
        query="How does PostgreSQL use indexes?",
        strategy="dense",
        candidate_k=2,
        top_k=1
    )

    assert result["strategy"] == "dense"
    assert result["candidate_count"] == 2
    assert result["result_count"] == 1
    assert result["results"][0]["chunk_id"] == (
        "DOC_001_P0001_C001"
    )


def test_bm25_retrieval_pipeline(monkeypatch):
    expected = sample_retrieval_results()

    monkeypatch.setattr(
        pipeline.retrieval,
        "bm25_retrieval",
        lambda **kwargs: expected
    )

    monkeypatch.setattr(
        pipeline.reranking,
        "rerank_results",
        lambda query, retrieved_results, top_k, batch_size:
            retrieved_results[:top_k]
    )

    result = pipeline.retrieve_documents(
        query="employee leave policy",
        strategy="bm25",
        candidate_k=2,
        top_k=2,
        use_reranking=False
    )

    assert result["strategy"] == "bm25"
    assert result["result_count"] == 2
    assert result["reranking_enabled"] is False


def test_hybrid_retrieval_pipeline(monkeypatch):
    expected = sample_retrieval_results()
    captured = {}

    def fake_hybrid(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(
        pipeline.retrieval,
        "hybrid_retrieval",
        fake_hybrid
    )

    monkeypatch.setattr(
        pipeline.reranking,
        "rerank_results",
        lambda query, retrieved_results, top_k, batch_size:
            retrieved_results[:top_k]
    )

    result = pipeline.retrieve_documents(
        query="Compare document content",
        strategy="hybrid",
        candidate_k=2,
        top_k=2,
        category="technical"
    )

    assert result["strategy"] == "hybrid"
    assert captured["category"] == "technical"
    assert captured["candidate_k"] == 2
    assert result["result_count"] == 2


def test_retrieval_rejects_invalid_strategy():
    with pytest.raises(ValueError):
        pipeline.retrieve_documents(
            query="Test query",
            strategy="invalid"
        )


def test_retrieval_rejects_top_k_greater_than_candidates():
    with pytest.raises(ValueError):
        pipeline.retrieve_documents(
            query="Test query",
            candidate_k=5,
            top_k=10
        )


def test_ask_question_pipeline(monkeypatch):
    retrieved = sample_retrieval_results()

    monkeypatch.setattr(
        pipeline,
        "retrieve_documents",
        lambda **kwargs: {
            "query": kwargs["query"],
            "strategy": "hybrid",
            "candidate_count": 2,
            "result_count": 2,
            "reranking_enabled": True,
            "results": retrieved
        }
    )

    monkeypatch.setattr(
        pipeline.generation,
        "generate_answer",
        lambda **kwargs: {
            "status": "success",
            "answer": "PostgreSQL uses B-tree indexes [S1].",
            "citations": [],
            "model": "mock-model",
            "error": None
        }
    )

    result = pipeline.ask_question(
        query="How does PostgreSQL use indexes?"
    )

    assert result["generation"]["status"] == "success"
    assert len(result["retrieval"]["results"]) == 2


def test_document_comparison_requires_two_documents(monkeypatch):
    single_document = sample_retrieval_results()[:1]

    monkeypatch.setattr(
        pipeline,
        "retrieve_documents",
        lambda **kwargs: {
            "query": kwargs["query"],
            "strategy": "hybrid",
            "candidate_count": 1,
            "result_count": 1,
            "reranking_enabled": True,
            "results": single_document
        }
    )

    result = pipeline.compare_documents(
        query="Compare the documents."
    )

    assert result["generation"]["status"] == "insufficient_documents"


def test_document_comparison_with_multiple_documents(monkeypatch):
    retrieved = sample_retrieval_results()

    monkeypatch.setattr(
        pipeline,
        "retrieve_documents",
        lambda **kwargs: {
            "query": kwargs["query"],
            "strategy": "hybrid",
            "candidate_count": 2,
            "result_count": 2,
            "reranking_enabled": True,
            "results": retrieved
        }
    )

    monkeypatch.setattr(
        pipeline.generation,
        "compare_documents",
        lambda **kwargs: {
            "status": "success",
            "answer": "The documents cover different subjects.",
            "citations": [],
            "model": "mock-model",
            "error": None
        }
    )

    result = pipeline.compare_documents(
        query="Compare the documents."
    )

    assert result["generation"]["status"] == "success"


def test_save_chunks_atomically(tmp_path, monkeypatch):
    test_path = tmp_path / "document_chunks.json"

    monkeypatch.setattr(
        pipeline,
        "CHUNKS_PATH",
        test_path
    )

    chunks = [
        {
            "chunk_id": "DOC_001_B0001_C001",
            "text": "Example content."
        }
    ]

    pipeline.save_chunks_atomically(chunks)

    import json

    with open(test_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert saved == chunks


def test_pipeline_configuration():
    assert pipeline.COLLECTION_NAME == "document_insight_collection"
    assert pipeline.DEFAULT_RETRIEVAL_STRATEGY == "hybrid"
    assert pipeline.DEFAULT_TOP_K == 5
    assert pipeline.DEFAULT_CANDIDATE_K == 20
