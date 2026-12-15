
from types import SimpleNamespace

import pytest

import src.generation as generation


@pytest.fixture
def sample_results():
    return [
        {
            "chunk_id": "DOC_001_P0001_C001",
            "text": "PostgreSQL uses B-tree indexes by default for standard index creation.",
            "metadata": {
                "document_id": "DOC_001",
                "document_name": "PostgreSQL Guide.pdf",
                "category": "technical",
                "page_number": 12
            },
            "retrieval_score": 0.91,
            "retrieval_method": "hybrid"
        },
        {
            "chunk_id": "DOC_002_B0001_C001",
            "text": "Employee annual leave is governed by the organization's leave policy.",
            "metadata": {
                "document_id": "DOC_002",
                "document_name": "Employee Handbook.html",
                "category": "corporate_hr"
            },
            "retrieval_score": 0.78,
            "retrieval_method": "hybrid"
        }
    ]


def test_generation_context_and_citations(sample_results):
    context, citations = generation.build_generation_context(sample_results)

    assert "[S1]" in context
    assert "[S2]" in context
    assert "PostgreSQL Guide.pdf" in context
    assert "Employee Handbook.html" in context

    assert len(citations) == 2
    assert citations[0]["source_id"] == "S1"
    assert citations[0]["page_number"] == 12
    assert citations[0]["source_reference"] == (
        "PostgreSQL Guide.pdf, Page 12"
    )

    assert citations[1]["source_id"] == "S2"
    assert citations[1]["chunk_id"] == "DOC_002_B0001_C001"
    assert citations[1]["source_reference"] == (
        "Employee Handbook.html, Chunk DOC_002_B0001_C001"
    )


def test_generation_prompt_contains_grounding_instructions(sample_results):
    context, _ = generation.build_generation_context(sample_results)

    prompt = generation.build_generation_prompt(
        query="How does PostgreSQL use indexes?",
        context=context
    )

    assert "GROUNDING AND CITATION RULES" in prompt
    assert "Do not invent facts" in prompt
    assert "[S1]" in prompt
    assert "How does PostgreSQL use indexes?" in prompt


def test_conversation_history_formatting():
    history = [
        {"role": "user", "content": "What is a B-tree index?"},
        {"role": "assistant", "content": "It is a balanced tree index."}
    ]

    formatted = generation.format_conversation_history(history)

    assert "USER: What is a B-tree index?" in formatted
    assert "ASSISTANT: It is a balanced tree index." in formatted


def test_conversation_history_limit():
    history = [
        {"role": "user", "content": f"Question {index}"}
        for index in range(15)
    ]

    formatted = generation.format_conversation_history(history)

    assert "Question 14" in formatted
    assert "Question 5" in formatted
    assert "Question 4" not in formatted


def test_empty_retrieval_returns_no_context():
    result = generation.generate_answer(
        query="What is PostgreSQL?",
        retrieved_results=[]
    )

    assert result["status"] == "no_context"
    assert result["citations"] == []
    assert result["model"] == generation.GENERATION_MODEL
    assert result["error"] is None


def test_generation_success_with_mocked_gemini(
    sample_results,
    monkeypatch
):
    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == generation.GENERATION_MODEL
            assert "PostgreSQL" in kwargs["contents"]

            return SimpleNamespace(
                text="PostgreSQL uses B-tree indexes by default [S1]."
            )

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(
        generation,
        "create_gemini_client",
        lambda api_key=None: FakeClient()
    )

    result = generation.generate_answer(
        query="How does PostgreSQL use indexes?",
        retrieved_results=sample_results
    )

    assert result["status"] == "success"
    assert "[S1]" in result["answer"]
    assert len(result["citations"]) == 2
    assert result["error"] is None


def test_generation_handles_rate_limit(
    sample_results,
    monkeypatch
):
    def raise_rate_limit(api_key=None):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    monkeypatch.setattr(
        generation,
        "create_gemini_client",
        raise_rate_limit
    )

    result = generation.generate_answer(
        query="How does PostgreSQL use indexes?",
        retrieved_results=sample_results
    )

    assert result["status"] == "error"
    assert result["error"]["type"] == "rate_limit"
    assert result["citations"]


def test_generation_handles_service_unavailability(
    sample_results,
    monkeypatch
):
    def raise_service_error(api_key=None):
        raise RuntimeError("503 Service Unavailable")

    monkeypatch.setattr(
        generation,
        "create_gemini_client",
        raise_service_error
    )

    result = generation.generate_answer(
        query="How does PostgreSQL use indexes?",
        retrieved_results=sample_results
    )

    assert result["status"] == "error"
    assert result["error"]["type"] == "service_unavailable"


def test_document_comparison_prompt(sample_results):
    context, _ = generation.build_generation_context(sample_results)

    prompt = generation.build_generation_prompt(
        query="Compare these documents.",
        context=context,
        task_type="comparison"
    )

    assert "Compare the relevant documents" in prompt
    assert "similarities and differences" in prompt


def test_compare_documents_uses_comparison_task(
    sample_results,
    monkeypatch
):
    captured = {}

    def fake_generate_answer(**kwargs):
        captured.update(kwargs)
        return {"status": "success", "answer": "Comparison"}

    monkeypatch.setattr(
        generation,
        "generate_answer",
        fake_generate_answer
    )

    result = generation.compare_documents(
        query="Compare the documents.",
        retrieved_results=sample_results
    )

    assert result["status"] == "success"
    assert captured["task_type"] == "comparison"


def test_generation_rejects_invalid_query(sample_results):
    with pytest.raises(ValueError):
        generation.generate_answer(
            query=" ",
            retrieved_results=sample_results
        )


def test_generation_rejects_invalid_temperature(sample_results):
    with pytest.raises(ValueError):
        generation.generate_answer(
            query="Explain indexing.",
            retrieved_results=sample_results,
            temperature=3.0
        )


def test_generation_rejects_invalid_history(sample_results):
    with pytest.raises(ValueError):
        generation.generate_answer(
            query="Explain indexing.",
            retrieved_results=sample_results,
            conversation_history=[
                {"role": "system", "content": "Invalid role"}
            ]
        )


def test_generation_configuration():
    info = generation.get_generation_info()

    assert info["provider"] == "Google Gemini"
    assert info["model"] == generation.GENERATION_MODEL
    assert info["citation_format"] == "[S1], [S2], etc."
    assert "api_key_configured" in info
    assert "GEMINI_API_KEY" not in str(info)


def test_error_classification():
    assert (
        generation.classify_generation_error(
            RuntimeError("429 quota exceeded")
        )
        == "rate_limit"
    )

    assert (
        generation.classify_generation_error(
            RuntimeError("503 service unavailable")
        )
        == "service_unavailable"
    )

    assert (
        generation.classify_generation_error(
            RuntimeError("Request timed out")
        )
        == "timeout"
    )
