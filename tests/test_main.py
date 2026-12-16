
import pytest
from fastapi.testclient import TestClient

from app import main


# ============================================================
# TEST FIXTURE
# ============================================================

@pytest.fixture
def client(monkeypatch):
    """Create an isolated FastAPI test client."""

    monkeypatch.setattr(
        main.document_manager,
        "initialize_storage",
        lambda: None
    )

    with TestClient(main.app) as test_client:
        yield test_client


# ============================================================
# ROOT AND HEALTH ENDPOINT TESTS
# ============================================================

def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "success"
    assert payload["data"]["application"] == main.APP_NAME
    assert payload["data"]["documentation"] == "/docs"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_application_info(client, monkeypatch):
    monkeypatch.setattr(
        main.document_manager,
        "get_document_manager_info",
        lambda: {"registered_documents": 3}
    )

    monkeypatch.setattr(
        main.chat,
        "get_chat_info",
        lambda: {"active_conversations": 2}
    )

    response = client.get("/api/v1/info")

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["document_manager"]["registered_documents"] == 3
    assert data["chat"]["active_conversations"] == 2


# ============================================================
# DOCUMENT MANAGEMENT TESTS
# ============================================================

def test_upload_document_success(client, monkeypatch):
    monkeypatch.setattr(
        main.document_manager,
        "upload_document",
        lambda **kwargs: {
            "status": "success",
            "document_id": "DOC_TEST_001",
            "filename": kwargs["filename"]
        }
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Document testing content",
                "text/plain"
            )
        },
        data={"category": "technical"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert response.json()["data"]["document_id"] == "DOC_TEST_001"


def test_upload_duplicate_document(client, monkeypatch):
    monkeypatch.setattr(
        main.document_manager,
        "upload_document",
        lambda **kwargs: {
            "status": "duplicate",
            "message": "Document already exists."
        }
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Existing document",
                "text/plain"
            )
        },
        data={"category": "technical"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "duplicate"


def test_upload_unsupported_file(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.exe",
                b"Invalid document",
                "application/octet-stream"
            )
        },
        data={"category": "technical"}
    )

    assert response.status_code == 400


def test_upload_empty_category(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Document content",
                "text/plain"
            )
        },
        data={"category": "   "}
    )

    assert response.status_code == 400


def test_list_documents(client, monkeypatch):
    documents = [
        {"document_id": "DOC_001"},
        {"document_id": "DOC_002"}
    ]

    monkeypatch.setattr(
        main.document_manager,
        "list_documents",
        lambda category=None: documents
    )

    response = client.get("/api/v1/documents")

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["total_documents"] == 2
    assert len(data["documents"]) == 2


def test_list_documents_with_category(client, monkeypatch):
    def mock_list_documents(category=None):
        assert category == "technical"

        return [
            {"document_id": "DOC_001", "category": category}
        ]

    monkeypatch.setattr(
        main.document_manager,
        "list_documents",
        mock_list_documents
    )

    response = client.get(
        "/api/v1/documents",
        params={"category": "technical"}
    )

    assert response.status_code == 200
    assert response.json()["data"]["total_documents"] == 1


def test_get_document(client, monkeypatch):
    monkeypatch.setattr(
        main.document_manager,
        "get_document_details",
        lambda document_id: {
            "status": "success",
            "document": {
                "document_id": document_id,
                "filename": "sample.txt"
            }
        }
    )

    response = client.get(
        "/api/v1/documents/DOC_001"
    )

    assert response.status_code == 200
    assert response.json()["data"]["document_id"] == "DOC_001"


def test_get_missing_document(client, monkeypatch):
    monkeypatch.setattr(
        main.document_manager,
        "get_document_details",
        lambda document_id: {
            "status": "not_found",
            "message": "Document not found."
        }
    )

    response = client.get(
        "/api/v1/documents/DOC_MISSING"
    )

    assert response.status_code == 404


def test_delete_document(client, monkeypatch):
    monkeypatch.setattr(
        main.document_manager,
        "delete_document",
        lambda document_id: {
            "status": "success",
            "document_id": document_id
        }
    )

    response = client.delete(
        "/api/v1/documents/DOC_001"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"


# ============================================================
# CONVERSATION TESTS
# ============================================================

def test_create_conversation(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "create_conversation",
        lambda: {
            "status": "success",
            "conversation_id": "CONV_001"
        }
    )

    response = client.post(
        "/api/v1/conversations",
        json={}
    )

    assert response.status_code == 200
    assert response.json()["data"]["conversation_id"] == "CONV_001"


def test_list_conversations(client, monkeypatch):
    conversations = [
        {"conversation_id": "CONV_001"},
        {"conversation_id": "CONV_002"}
    ]

    monkeypatch.setattr(
        main.chat,
        "list_conversations",
        lambda: conversations
    )

    response = client.get("/api/v1/conversations")

    assert response.status_code == 200
    assert response.json()["data"]["total_conversations"] == 2


def test_get_conversation(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "get_conversation",
        lambda conversation_id: {
            "status": "success",
            "conversation": {
                "conversation_id": conversation_id
            }
        }
    )

    response = client.get(
        "/api/v1/conversations/CONV_001"
    )

    assert response.status_code == 200
    assert (
        response.json()["data"]["conversation_id"]
        == "CONV_001"
    )


def test_get_missing_conversation(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "get_conversation",
        lambda conversation_id: {
            "status": "not_found",
            "message": "Conversation not found."
        }
    )

    response = client.get(
        "/api/v1/conversations/CONV_MISSING"
    )

    assert response.status_code == 404


def test_delete_conversation(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "delete_conversation",
        lambda conversation_id: {
            "status": "success",
            "conversation_id": conversation_id
        }
    )

    response = client.delete(
        "/api/v1/conversations/CONV_001"
    )

    assert response.status_code == 200


def test_clear_conversation_history(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "clear_conversation_history",
        lambda conversation_id: {
            "status": "success",
            "conversation_id": conversation_id
        }
    )

    response = client.delete(
        "/api/v1/conversations/CONV_001/messages"
    )

    assert response.status_code == 200


# ============================================================
# QUESTION ANSWERING TESTS
# ============================================================

def test_ask_question_success(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "ask",
        lambda **kwargs: {
            "status": "success",
            "answer": "The document describes the requested policy.",
            "sources": []
        }
    )

    response = client.post(
        "/api/v1/chat/ask",
        json={
            "conversation_id": "CONV_001",
            "question": "What does the document describe?"
        }
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert "answer" in response.json()["data"]


def test_ask_question_invalid_strategy(client):
    response = client.post(
        "/api/v1/chat/ask",
        json={
            "conversation_id": "CONV_001",
            "question": "Explain the document.",
            "strategy": "invalid"
        }
    )

    assert response.status_code == 400


def test_ask_question_invalid_retrieval_parameters(client):
    response = client.post(
        "/api/v1/chat/ask",
        json={
            "conversation_id": "CONV_001",
            "question": "Explain the document.",
            "top_k": 10,
            "candidate_k": 5
        }
    )

    assert response.status_code == 400


def test_ask_question_missing_required_fields(client):
    response = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "Explain the document."
        }
    )

    assert response.status_code == 422


# ============================================================
# DOCUMENT COMPARISON TESTS
# ============================================================

def test_compare_documents_success(client, monkeypatch):
    monkeypatch.setattr(
        main.chat,
        "compare_documents",
        lambda **kwargs: {
            "status": "success",
            "answer": "The documents have different policies.",
            "sources": []
        }
    )

    response = client.post(
        "/api/v1/documents/compare",
        json={
            "conversation_id": "CONV_001",
            "question": "Compare the policies.",
            "document_ids": [
                "DOC_001",
                "DOC_002"
            ]
        }
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_compare_documents_duplicate_ids(client):
    response = client.post(
        "/api/v1/documents/compare",
        json={
            "conversation_id": "CONV_001",
            "question": "Compare the documents.",
            "document_ids": [
                "DOC_001",
                "DOC_001"
            ]
        }
    )

    assert response.status_code == 400


def test_compare_documents_invalid_strategy(client):
    response = client.post(
        "/api/v1/documents/compare",
        json={
            "conversation_id": "CONV_001",
            "question": "Compare the documents.",
            "document_ids": [
                "DOC_001",
                "DOC_002"
            ],
            "strategy": "invalid"
        }
    )

    assert response.status_code == 400


def test_compare_documents_requires_multiple_ids(client):
    response = client.post(
        "/api/v1/documents/compare",
        json={
            "conversation_id": "CONV_001",
            "question": "Compare the documents.",
            "document_ids": ["DOC_001"]
        }
    )

    assert response.status_code == 422
