
import pytest

from app import chat


@pytest.fixture(autouse=True)
def reset_conversations():
    """Start every test with an isolated conversation store."""

    with chat._conversation_lock:
        chat._conversations.clear()

    yield

    with chat._conversation_lock:
        chat._conversations.clear()


@pytest.fixture
def conversation_id():
    result = chat.create_conversation()
    return result["conversation_id"]


@pytest.fixture
def mock_pipeline(monkeypatch):
    """Mock RAG question answering and document comparison."""

    calls = {
        "ask": [],
        "compare": []
    }

    def mock_ask_question(**kwargs):
        calls["ask"].append(kwargs)

        return {
            "status": "success",
            "answer": "B-tree indexes improve database lookup performance.",
            "sources": [
                {
                    "document_name": "postgresql.pdf",
                    "page_number": 25,
                    "chunk_id": "DOC_001_P0025_C001"
                }
            ]
        }

    def mock_compare_documents(**kwargs):
        calls["compare"].append(kwargs)

        return {
            "status": "success",
            "answer": "Document A discusses indexing, while Document B discusses transactions.",
            "sources": [
                {
                    "document_name": "document_a.pdf",
                    "page_number": 10
                },
                {
                    "document_name": "document_b.pdf",
                    "page_number": 15
                }
            ]
        }

    monkeypatch.setattr(
        chat.pipeline,
        "ask_question",
        mock_ask_question
    )

    monkeypatch.setattr(
        chat.pipeline,
        "compare_documents",
        mock_compare_documents
    )

    return calls


# ============================================================
# CONVERSATION CREATION AND RETRIEVAL
# ============================================================

def test_create_conversation():
    result = chat.create_conversation()

    assert result["status"] == "success"
    assert result["conversation_id"].startswith("CHAT_")
    assert result["conversation"]["messages"] == []

    print("Conversation Creation: PASS")


def test_get_conversation(conversation_id):
    result = chat.get_conversation(conversation_id)

    assert result["status"] == "success"
    assert (
        result["conversation"]["conversation_id"]
        == conversation_id
    )

    print("Conversation Retrieval: PASS")


def test_get_nonexistent_conversation():
    result = chat.get_conversation("CHAT_INVALID")

    assert result["status"] == "not_found"

    print("Missing Conversation Handling: PASS")


def test_list_conversations():
    first = chat.create_conversation()
    second = chat.create_conversation()

    conversations = chat.list_conversations()

    assert len(conversations) == 2

    conversation_ids = {
        item["conversation_id"]
        for item in conversations
    }

    assert first["conversation_id"] in conversation_ids
    assert second["conversation_id"] in conversation_ids

    print("Conversation Listing: PASS")


# ============================================================
# MESSAGE MANAGEMENT
# ============================================================

def test_add_message(conversation_id):
    message = chat.add_message(
        conversation_id,
        "user",
        "What are B-tree indexes?"
    )

    assert message["role"] == "user"
    assert message["content"] == "What are B-tree indexes?"
    assert message["message_id"].startswith("MSG_")

    print("Message Addition: PASS")


def test_invalid_message_role(conversation_id):
    with pytest.raises(ValueError):
        chat.add_message(
            conversation_id,
            "system",
            "Invalid message"
        )

    print("Invalid Message Role Handling: PASS")


def test_empty_message_validation(conversation_id):
    with pytest.raises(ValueError):
        chat.add_message(
            conversation_id,
            "user",
            "   "
        )

    print("Empty Message Validation: PASS")


def test_conversation_history(conversation_id):
    chat.add_message(
        conversation_id,
        "user",
        "First question"
    )

    chat.add_message(
        conversation_id,
        "assistant",
        "First answer"
    )

    result = chat.get_conversation_history(conversation_id)

    assert result["status"] == "success"
    assert len(result["messages"]) == 2

    print("Conversation History: PASS")


def test_conversation_history_limit(conversation_id):
    for index in range(5):
        chat.add_message(
            conversation_id,
            "user",
            f"Question {index}"
        )

    result = chat.get_conversation_history(
        conversation_id,
        limit=2
    )

    assert len(result["messages"]) == 2
    assert result["messages"][0]["content"] == "Question 3"
    assert result["messages"][1]["content"] == "Question 4"

    print("Conversation History Limit: PASS")


def test_invalid_history_limit(conversation_id):
    with pytest.raises(ValueError):
        chat.get_conversation_history(
            conversation_id,
            limit=-1
        )

    print("Invalid History Limit Handling: PASS")


# ============================================================
# CONVERSATION CONTEXT
# ============================================================

def test_prepare_conversation_context(conversation_id):
    chat.add_message(
        conversation_id,
        "user",
        "What is PostgreSQL?"
    )

    chat.add_message(
        conversation_id,
        "assistant",
        "PostgreSQL is a relational database."
    )

    context = chat.prepare_conversation_context(conversation_id)

    assert len(context) == 2
    assert context[0]["role"] == "user"
    assert context[1]["role"] == "assistant"

    print("Conversation Context Preparation: PASS")


def test_conversation_context_limit(conversation_id):
    for index in range(15):
        chat.add_message(
            conversation_id,
            "user",
            f"Question {index}"
        )

    context = chat.prepare_conversation_context(conversation_id)

    assert len(context) == chat.MAX_HISTORY_MESSAGES
    assert context[0]["content"] == "Question 5"

    print("Conversation Context Limit: PASS")


# ============================================================
# QUESTION ANSWERING
# ============================================================

def test_successful_question_answering(
    conversation_id,
    mock_pipeline
):
    result = chat.ask(
        conversation_id=conversation_id,
        question="How do B-tree indexes work?"
    )

    assert result["status"] == "success"

    assert "B-tree indexes" in result["answer"]

    assert len(result["sources"]) == 1

    assert len(
        chat.get_conversation_history(
            conversation_id
        )["messages"]
    ) == 2

    assert len(mock_pipeline["ask"]) == 1

    print("Question Answering: PASS")


def test_question_answering_preserves_follow_up_context(
    conversation_id,
    mock_pipeline
):
    chat.ask(
        conversation_id=conversation_id,
        question="What are B-tree indexes?"
    )

    chat.ask(
        conversation_id=conversation_id,
        question="Why are they useful?"
    )

    second_call = mock_pipeline["ask"][1]

    assert len(second_call["conversation_history"]) == 2

    assert (
        second_call["conversation_history"][0]["content"]
        == "What are B-tree indexes?"
    )

    assert (
        second_call["conversation_history"][1]["content"]
        == "B-tree indexes improve database lookup performance."
    )

    print("Follow-up Context Preservation: PASS")


def test_empty_question_validation(conversation_id):
    result = chat.ask(
        conversation_id=conversation_id,
        question="   "
    )

    assert result["status"] == "error"

    print("Empty Question Validation: PASS")


def test_question_with_invalid_conversation():
    result = chat.ask(
        conversation_id="CHAT_INVALID",
        question="What is PostgreSQL?"
    )

    assert result["status"] == "not_found"

    print("Invalid Conversation Question Handling: PASS")


# ============================================================
# SOURCE CITATIONS
# ============================================================

def test_source_extraction():
    result = {
        "sources": [
            {
                "document_name": "postgresql.pdf",
                "page_number": 25
            }
        ]
    }

    sources = chat.extract_sources(result)

    assert len(sources) == 1
    assert sources[0]["page_number"] == 25

    print("Source Extraction: PASS")


def test_invalid_source_extraction():
    assert chat.extract_sources(None) == []
    assert chat.extract_sources({"sources": "invalid"}) == []

    print("Invalid Source Extraction: PASS")


def test_question_answering_without_sources(
    conversation_id,
    monkeypatch
):
    monkeypatch.setattr(
        chat.pipeline,
        "ask_question",
        lambda **kwargs: {
            "status": "success",
            "answer": "No citations available.",
            "sources": []
        }
    )

    result = chat.ask(
        conversation_id,
        "Explain database indexing."
    )

    assert result["status"] == "success"
    assert result["sources"] == []

    print("Empty Source Handling: PASS")


# ============================================================
# DOCUMENT COMPARISON
# ============================================================

def test_document_comparison(
    conversation_id,
    mock_pipeline
):
    result = chat.compare_documents(
        conversation_id=conversation_id,
        question="Compare the documents.",
        document_ids=["DOC_001", "DOC_002"]
    )

    assert result["status"] == "success"
    assert len(result["sources"]) == 2
    assert len(mock_pipeline["compare"]) == 1

    print("Document Comparison: PASS")


def test_document_comparison_requires_two_documents(
    conversation_id
):
    result = chat.compare_documents(
        conversation_id=conversation_id,
        question="Compare these documents.",
        document_ids=["DOC_001"]
    )

    assert result["status"] == "error"

    print("Document Comparison Validation: PASS")


def test_document_comparison_rejects_duplicate_ids(
    conversation_id
):
    result = chat.compare_documents(
        conversation_id=conversation_id,
        question="Compare these documents.",
        document_ids=["DOC_001", "DOC_001"]
    )

    assert result["status"] == "error"

    print("Duplicate Comparison ID Validation: PASS")


# ============================================================
# CONVERSATION CLEANUP
# ============================================================

def test_clear_conversation_history(conversation_id):
    chat.add_message(
        conversation_id,
        "user",
        "Hello"
    )

    result = chat.clear_conversation_history(conversation_id)

    assert result["status"] == "success"

    history = chat.get_conversation_history(conversation_id)

    assert history["messages"] == []

    # Conversation itself should remain available.
    assert chat.get_conversation(conversation_id)["status"] == "success"

    print("Conversation History Cleanup: PASS")


def test_delete_conversation(conversation_id):
    result = chat.delete_conversation(conversation_id)

    assert result["status"] == "success"
    assert chat.get_conversation(conversation_id)["status"] == "not_found"

    print("Conversation Deletion: PASS")


def test_chat_module_information():
    info = chat.get_chat_info()

    assert info["maximum_history_messages"] == 10
    assert info["conversation_storage"] == "In-memory"

    print("Chat Module Configuration: PASS")
