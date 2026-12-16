
import hashlib
import json
import os
import re
import uuid

from pathlib import Path
from datetime import datetime, timezone

from src import pipeline


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UPLOAD_DIR = PROJECT_ROOT / "storage" / "uploads"
REGISTRY_PATH = UPLOAD_DIR / "document_registry.json"

CHUNKS_PATH = pipeline.CHUNKS_PATH

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".html",
    ".htm"
}

MAX_UPLOAD_SIZE_MB = 50
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

DEFAULT_CATEGORY = "general"


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def initialize_storage():
    """Create required storage directories and registry."""

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    if not REGISTRY_PATH.exists():
        save_registry([])


# ============================================================
# REGISTRY MANAGEMENT
# ============================================================

def load_registry():
    """Load the persistent document registry."""

    initialize_registry_directory()

    if not REGISTRY_PATH.exists():
        return []

    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
            registry = json.load(file)

        if not isinstance(registry, list):
            raise ValueError("Document registry must contain a list.")

        return registry

    except (json.JSONDecodeError, OSError) as error:
        raise RuntimeError(
            f"Unable to load document registry: {error}"
        ) from error


def initialize_registry_directory():
    """Ensure the registry directory exists."""

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def save_registry(registry):
    """Save registry atomically to prevent partial writes."""

    initialize_registry_directory()

    temporary_path = REGISTRY_PATH.with_suffix(".tmp")

    try:
        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                registry,
                file,
                indent=4,
                ensure_ascii=False
            )

        os.replace(temporary_path, REGISTRY_PATH)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_filename(filename):
    """Validate and sanitize an uploaded filename."""

    if not filename or not filename.strip():
        raise ValueError("A valid filename is required.")

    filename = Path(filename).name.strip()

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension or 'unknown'}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    sanitized_name = re.sub(
        r"[^a-zA-Z0-9._ -]",
        "_",
        filename
    )

    if sanitized_name in {"", ".", ".."}:
        raise ValueError("Invalid filename.")

    return sanitized_name, extension


def validate_file_content(file_content):
    """Validate uploaded file content and size."""

    if not isinstance(file_content, bytes):
        raise TypeError("File content must be provided as bytes.")

    if not file_content:
        raise ValueError("The uploaded document is empty.")

    if len(file_content) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError(
            f"File exceeds the maximum upload size of "
            f"{MAX_UPLOAD_SIZE_MB} MB."
        )


# ============================================================
# DOCUMENT IDENTIFICATION
# ============================================================

def calculate_file_hash(file_content):
    """Generate a SHA-256 hash for duplicate detection."""

    return hashlib.sha256(file_content).hexdigest()


def find_duplicate_document(file_hash, registry=None):
    """Find an existing document with identical content."""

    if registry is None:
        registry = load_registry()

    for document in registry:
        if document.get("file_hash") == file_hash:
            return document

    return None


def find_document(document_id, registry=None):
    """Find a registered document using its ID."""

    if registry is None:
        registry = load_registry()

    for document in registry:
        if document.get("document_id") == document_id:
            return document

    return None


# ============================================================
# DOCUMENT UPLOAD AND INDEXING
# ============================================================

def upload_document(
    filename,
    file_content,
    category=DEFAULT_CATEGORY
):
    """
    Save and index an uploaded document.

    Duplicate documents are detected using SHA-256 hashes.
    """

    initialize_storage()

    try:
        sanitized_name, extension = validate_filename(filename)

        validate_file_content(file_content)

        if not isinstance(category, str) or not category.strip():
            raise ValueError("A valid document category is required.")

        category = category.strip()

        file_hash = calculate_file_hash(file_content)

        registry = load_registry()

        duplicate = find_duplicate_document(
            file_hash,
            registry
        )

        if duplicate:
            return {
                "status": "duplicate",
                "message": "This document has already been indexed.",
                "document_id": duplicate["document_id"],
                "document_name": duplicate["document_name"]
            }

        document_id = f"DOC_{uuid.uuid4().hex[:12].upper()}"

        stored_filename = (
            f"{document_id}{extension}"
        )

        stored_path = UPLOAD_DIR / stored_filename

        # Save the uploaded file.
        with open(stored_path, "wb") as file:
            file.write(file_content)

        try:
            # Index the document using the existing RAG pipeline.
            indexing_result = pipeline.index_document(
                file_path=stored_path,
                category=category,
                document_id=document_id
            )

            if indexing_result.get("status") != "success":
                raise RuntimeError(
                    indexing_result.get(
                        "message",
                        "Document indexing failed."
                    )
                )

            document_record = {
                "document_id": document_id,
                "document_name": sanitized_name,
                "stored_filename": stored_filename,
                "category": category,
                "file_extension": extension,
                "file_size_bytes": len(file_content),
                "file_size_mb": round(
                    len(file_content) / (1024 * 1024),
                    4
                ),
                "file_hash": file_hash,
                "chunks_created": indexing_result.get(
                    "chunks_created",
                    0
                ),
                "uploaded_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "indexing_status": "completed"
            }

            registry.append(document_record)

            save_registry(registry)

            return {
                "status": "success",
                "message": "Document uploaded and indexed successfully.",
                "document": document_record,
                "indexing_result": indexing_result
            }

        except Exception:
            # Remove the uploaded file if indexing or registration fails.
            if stored_path.exists():
                stored_path.unlink()

            raise

    except Exception as error:
        return {
            "status": "error",
            "message": str(error)
        }


# ============================================================
# DOCUMENT LISTING
# ============================================================

def list_documents(category=None):
    """Return all indexed documents, optionally filtered by category."""

    registry = load_registry()

    if category:
        registry = [
            document
            for document in registry
            if document.get("category") == category
        ]

    return sorted(
        registry,
        key=lambda document: document.get("uploaded_at", ""),
        reverse=True
    )


def get_document_details(document_id):
    """Return details for a specific indexed document."""

    document = find_document(document_id)

    if document is None:
        return {
            "status": "not_found",
            "message": "Document not found."
        }

    return {
        "status": "success",
        "document": document
    }


# ============================================================
# DOCUMENT DELETION
# ============================================================

def delete_document(document_id):
    """
    Delete a document and its associated vectors,
    saved chunks, registry entry and uploaded file.
    """

    registry = load_registry()

    document = find_document(
        document_id,
        registry
    )

    if document is None:
        return {
            "status": "not_found",
            "message": "Document not found."
        }

    stored_path = UPLOAD_DIR / document["stored_filename"]

    # Load the current chunk records.
    try:
        with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
            original_chunks = json.load(file)

    except FileNotFoundError:
        original_chunks = []

    if not isinstance(original_chunks, list):
        raise RuntimeError(
            "The saved chunk file has an invalid structure."
        )

    remaining_chunks = [
        chunk
        for chunk in original_chunks
        if chunk.get("document_id") != document_id
    ]

    # Prepare the updated registry.
    updated_registry = [
        item
        for item in registry
        if item.get("document_id") != document_id
    ]

    # Save the original contents for rollback.
    original_registry = registry

    try:
        # Update saved chunks first.
        save_json_file(CHUNKS_PATH, remaining_chunks)

        # Update the document registry.
        save_registry(updated_registry)

        # Remove vectors belonging to this document.
        collection = pipeline.get_vector_collection()

        collection.delete(
            where={"document_id": document_id}
        )

        # Remove the uploaded file.
        if stored_path.exists():
            stored_path.unlink()

        # Refresh retrieval resources after deletion.
        pipeline.refresh_retrieval_resources()

        return {
            "status": "success",
            "message": "Document and associated data deleted successfully.",
            "document_id": document_id,
            "chunks_removed": (
                len(original_chunks) - len(remaining_chunks)
            )
        }

    except Exception as error:
        # Restore the saved chunks and registry if deletion fails.
        save_json_file(CHUNKS_PATH, original_chunks)
        save_registry(original_registry)

        raise RuntimeError(
            f"Document deletion failed: {error}"
        ) from error


# ============================================================
# JSON STORAGE UTILITY
# ============================================================

def save_json_file(file_path, data):
    """Save JSON data atomically."""

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    try:
        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

        os.replace(temporary_path, file_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


# ============================================================
# DOCUMENT MANAGER INFORMATION
# ============================================================

def get_document_manager_info():
    """Return document manager configuration."""

    registry = load_registry()

    category_counts = {}

    for document in registry:
        category = document.get("category", "uncategorized")

        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    return {
        "supported_extensions": sorted(
            SUPPORTED_EXTENSIONS
        ),
        "maximum_upload_size_mb": MAX_UPLOAD_SIZE_MB,
        "registered_documents": len(registry),
        "category_counts": category_counts,
        "upload_directory": str(UPLOAD_DIR)
    }
