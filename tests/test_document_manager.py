
import json

import pytest

from app import document_manager as manager


@pytest.fixture
def temporary_storage(tmp_path, monkeypatch):
    """Configure isolated storage for document manager tests."""

    upload_dir = tmp_path / "uploads"
    registry_path = upload_dir / "document_registry.json"
    chunks_path = tmp_path / "document_chunks.json"

    monkeypatch.setattr(manager, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(manager, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(manager, "CHUNKS_PATH", chunks_path)

    manager.initialize_storage()

    chunks_path.write_text("[]", encoding="utf-8")

    return {
        "upload_dir": upload_dir,
        "registry_path": registry_path,
        "chunks_path": chunks_path
    }


@pytest.fixture
def mock_pipeline(monkeypatch):
    """Mock indexing and ChromaDB operations."""

    class MockCollection:
        def __init__(self):
            self.deleted_filters = []

        def delete(self, where):
            self.deleted_filters.append(where)

    collection = MockCollection()

    def mock_index_document(
        file_path,
        category,
        document_id
    ):
        return {
            "status": "success",
            "document_id": document_id,
            "document_name": file_path.name,
            "category": category,
            "file_extension": file_path.suffix,
            "chunks_created": 2,
            "embedding_dimensions": 384,
            "collection_count": 2
        }

    refresh_calls = []

    monkeypatch.setattr(
        manager.pipeline,
        "index_document",
        mock_index_document
    )

    monkeypatch.setattr(
        manager.pipeline,
        "get_vector_collection",
        lambda: collection
    )

    monkeypatch.setattr(
        manager.pipeline,
        "refresh_retrieval_resources",
        lambda: refresh_calls.append(True)
    )

    return {
        "collection": collection,
        "refresh_calls": refresh_calls
    }


def upload_sample_document(filename="sample.txt"):
    """Upload a sample document through the manager."""

    return manager.upload_document(
        filename=filename,
        file_content=(
            b"PostgreSQL database indexing and query optimization."
        ),
        category="technical"
    )


# ============================================================
# STORAGE INITIALIZATION
# ============================================================

def test_storage_initialization(temporary_storage):
    assert temporary_storage["upload_dir"].exists()
    assert temporary_storage["registry_path"].exists()

    with open(
        temporary_storage["registry_path"],
        "r",
        encoding="utf-8"
    ) as file:
        registry = json.load(file)

    assert registry == []

    print("Storage Initialization: PASS")


# ============================================================
# FILE VALIDATION
# ============================================================

def test_supported_file_validation():
    supported_files = [
        "report.pdf",
        "report.docx",
        "report.txt",
        "report.html",
        "report.htm"
    ]

    for filename in supported_files:
        sanitized_name, extension = (
            manager.validate_filename(filename)
        )

        assert sanitized_name == filename
        assert extension in manager.SUPPORTED_EXTENSIONS

    print("Supported File Validation: PASS")


def test_unsupported_file_validation():
    with pytest.raises(ValueError):
        manager.validate_filename("report.exe")

    print("Unsupported File Validation: PASS")


def test_empty_file_validation():
    with pytest.raises(ValueError):
        manager.validate_file_content(b"")

    print("Empty File Validation: PASS")


def test_oversized_file_validation(monkeypatch):
    monkeypatch.setattr(
        manager,
        "MAX_UPLOAD_SIZE_BYTES",
        10
    )

    with pytest.raises(ValueError):
        manager.validate_file_content(b"A" * 11)

    print("File Size Validation: PASS")


# ============================================================
# DOCUMENT UPLOAD
# ============================================================

def test_successful_document_upload(
    temporary_storage,
    mock_pipeline
):
    result = upload_sample_document()

    assert result["status"] == "success"

    document = result["document"]

    assert document["document_name"] == "sample.txt"
    assert document["category"] == "technical"
    assert document["file_extension"] == ".txt"
    assert document["chunks_created"] == 2
    assert document["indexing_status"] == "completed"

    stored_file = (
        temporary_storage["upload_dir"]
        / document["stored_filename"]
    )

    assert stored_file.exists()

    registry = manager.load_registry()

    assert len(registry) == 1
    assert registry[0]["document_id"] == document["document_id"]

    print("Successful Document Upload: PASS")


def test_duplicate_document_detection(
    temporary_storage,
    mock_pipeline
):
    first_result = upload_sample_document("first.txt")

    second_result = upload_sample_document("second.txt")

    assert first_result["status"] == "success"
    assert second_result["status"] == "duplicate"

    assert (
        first_result["document"]["document_id"]
        == second_result["document_id"]
    )

    registry = manager.load_registry()

    assert len(registry) == 1

    print("Duplicate Detection: PASS")


def test_indexing_failure_cleans_uploaded_file(
    temporary_storage,
    monkeypatch
):
    def failing_indexer(**kwargs):
        raise RuntimeError("Simulated indexing failure")

    monkeypatch.setattr(
        manager.pipeline,
        "index_document",
        failing_indexer
    )

    result = upload_sample_document()

    assert result["status"] == "error"
    assert "Simulated indexing failure" in result["message"]

    assert list(
        temporary_storage["upload_dir"].glob("DOC_*")
    ) == []

    assert manager.load_registry() == []

    print("Indexing Failure Cleanup: PASS")


# ============================================================
# DOCUMENT LISTING AND DETAILS
# ============================================================

def test_document_listing_and_category_filter(
    temporary_storage,
    mock_pipeline
):
    upload_sample_document("technical.txt")

    second_result = manager.upload_document(
        filename="finance.txt",
        file_content=b"Financial reporting and business analysis.",
        category="financial_business"
    )

    assert second_result["status"] == "success"

    all_documents = manager.list_documents()

    technical_documents = manager.list_documents(
        category="technical"
    )

    finance_documents = manager.list_documents(
        category="financial_business"
    )

    assert len(all_documents) == 2
    assert len(technical_documents) == 1
    assert len(finance_documents) == 1

    assert technical_documents[0]["category"] == "technical"

    print("Document Listing and Filtering: PASS")


def test_document_details(
    temporary_storage,
    mock_pipeline
):
    result = upload_sample_document()

    document_id = result["document"]["document_id"]

    details = manager.get_document_details(document_id)

    assert details["status"] == "success"
    assert details["document"]["document_id"] == document_id

    missing = manager.get_document_details("DOC_NOT_FOUND")

    assert missing["status"] == "not_found"

    print("Document Details: PASS")


# ============================================================
# DOCUMENT DELETION
# ============================================================

def test_document_deletion(
    temporary_storage,
    mock_pipeline
):
    result = upload_sample_document()

    assert result["status"] == "success"

    document = result["document"]
    document_id = document["document_id"]

    stored_file = (
        temporary_storage["upload_dir"]
        / document["stored_filename"]
    )

    assert stored_file.exists()

    # Add sample chunks for this document and another document.
    chunks = [
        {
            "chunk_id": f"{document_id}_C001",
            "document_id": document_id,
            "text": "Temporary document chunk."
        },
        {
            "chunk_id": "DOC_OTHER_C001",
            "document_id": "DOC_OTHER",
            "text": "Another document chunk."
        }
    ]

    with open(
        temporary_storage["chunks_path"],
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(chunks, file)

    deletion_result = manager.delete_document(document_id)

    assert deletion_result["status"] == "success"
    assert deletion_result["chunks_removed"] == 1

    # Verify uploaded file removal.
    assert not stored_file.exists()

    # Verify registry removal.
    assert manager.find_document(document_id) is None

    # Verify only the target document's chunks were removed.
    with open(
        temporary_storage["chunks_path"],
        "r",
        encoding="utf-8"
    ) as file:
        remaining_chunks = json.load(file)

    assert len(remaining_chunks) == 1
    assert remaining_chunks[0]["document_id"] == "DOC_OTHER"

    # Verify ChromaDB deletion was requested.
    assert mock_pipeline["collection"].deleted_filters == [
        {"document_id": document_id}
    ]

    # Verify retrieval resources were refreshed.
    assert len(mock_pipeline["refresh_calls"]) == 1

    print("Document Deletion: PASS")


def test_deleting_nonexistent_document(
    temporary_storage,
    mock_pipeline
):
    result = manager.delete_document("DOC_NOT_FOUND")

    assert result["status"] == "not_found"

    assert mock_pipeline["collection"].deleted_filters == []

    print("Nonexistent Document Deletion: PASS")


# ============================================================
# DOCUMENT MANAGER CONFIGURATION
# ============================================================

def test_document_manager_information(
    temporary_storage,
    mock_pipeline
):
    upload_sample_document()

    info = manager.get_document_manager_info()

    assert info["registered_documents"] == 1
    assert info["maximum_upload_size_mb"] == 50

    assert info["category_counts"]["technical"] == 1

    assert set(info["supported_extensions"]) == (
        manager.SUPPORTED_EXTENSIONS
    )

    print("Document Manager Configuration: PASS")
