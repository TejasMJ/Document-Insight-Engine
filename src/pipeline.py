
import importlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import chromadb

from src import chunking, embeddings, generation, ingestion, reranking
import src.retrieval as retrieval


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "document_chunks.json"
VECTOR_DB_DIR = PROJECT_ROOT / "storage" / "vector_db"

COLLECTION_NAME = "document_insight_collection"

DEFAULT_RETRIEVAL_STRATEGY = "hybrid"
DEFAULT_CANDIDATE_K = 20
DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60
DEFAULT_RERANKING_BATCH_SIZE = 8


def generate_document_id() -> str:
    """Generate a unique document identifier."""
    return f"DOC_{uuid.uuid4().hex[:12].upper()}"


def get_vector_collection():
    """Connect to the existing persistent ChromaDB collection."""

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    return client.get_collection(
        name=COLLECTION_NAME
    )


def load_saved_chunks() -> list[dict[str, Any]]:
    """Load the persistent chunk records used by BM25 retrieval."""

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Document chunks file not found: {CHUNKS_PATH}"
        )

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError(
            "The saved document chunks file must contain a JSON list."
        )

    return chunks


def save_chunks_atomically(chunks: list[dict[str, Any]]) -> None:
    """Write chunk records using an atomic file replacement."""

    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix="document_chunks_",
            dir=CHUNKS_PATH.parent,
            delete=False
        ) as temporary_file:
            json.dump(
                chunks,
                temporary_file,
                ensure_ascii=False,
                indent=2
            )
            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, CHUNKS_PATH)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def prepare_chroma_metadata(
    chunk: dict[str, Any]
) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata into ChromaDB-compatible scalar values."""

    metadata = {}

    nested_metadata = chunk.get("metadata") or {}

    if isinstance(nested_metadata, dict):
        metadata.update(nested_metadata)

    for key in (
        "document_id",
        "document_name",
        "category",
        "file_extension",
        "parent_block_id",
        "chunk_id",
        "content_type",
        "token_count",
        "source_block_id"
    ):
        if key in chunk and chunk[key] is not None:
            metadata[key] = chunk[key]

    prepared = {}

    for key, value in metadata.items():
        if value is None:
            continue

        if isinstance(value, (str, int, float, bool)):
            prepared[str(key)] = value

    if not prepared.get("document_id"):
        raise ValueError(
            f"Chunk {chunk.get('chunk_id')} has no document_id metadata."
        )

    if not prepared.get("category"):
        raise ValueError(
            f"Chunk {chunk.get('chunk_id')} has no category metadata."
        )

    return prepared


def validate_chunks(
    chunks: list[dict[str, Any]]
) -> None:
    """Validate generated chunks before persistent indexing."""

    if not chunks:
        raise ValueError("No document chunks were generated.")

    required_fields = (
        "chunk_id",
        "document_id",
        "document_name",
        "category",
        "text"
    )

    chunk_ids = []

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise TypeError(
                f"Chunk at index {index} must be a dictionary."
            )

        for field in required_fields:
            if chunk.get(field) is None:
                raise ValueError(
                    f"Chunk at index {index} is missing {field}."
                )

        if not isinstance(chunk["text"], str) or not chunk["text"].strip():
            raise ValueError(
                f"Chunk at index {index} has empty text."
            )

        chunk_ids.append(chunk["chunk_id"])

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Generated chunks contain duplicate chunk IDs.")


def refresh_retrieval_resources() -> None:
    """
    Reload retrieval module state after updating the persistent chunk file.

    This resets the lazy-loaded chunk and BM25 caches. ChromaDB remains
    persistent and is reopened by the retrieval module when required.
    """

    importlib.reload(retrieval)


def index_document(
    file_path: str | Path,
    category: str,
    document_id: str | None = None,
    embedding_batch_size: int = 32
) -> dict[str, Any]:
    """
    Extract, chunk, embed, and persist one document.

    Existing indexed documents are preserved. New chunks are added to
    both ChromaDB and the saved chunk JSON used by BM25 retrieval.
    """

    file_path = Path(file_path)

    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(
            f"Document file not found: {file_path}"
        )

    if not isinstance(category, str) or not category.strip():
        raise ValueError("Document category must be a non-empty string.")

    if (
        not isinstance(embedding_batch_size, int)
        or isinstance(embedding_batch_size, bool)
        or embedding_batch_size <= 0
    ):
        raise ValueError("Embedding batch size must be a positive integer.")

    assigned_document_id = document_id or generate_document_id()

    # Extract document content.
    document = ingestion.extract_document(file_path)

    document["document_id"] = assigned_document_id
    document["category"] = category.strip()

    # Generate token-aware chunks.
    new_chunks = chunking.chunk_document(
        document=document,
        document_id=assigned_document_id,
        category=category.strip()
    )

    validate_chunks(new_chunks)

    # Generate normalized document embeddings.
    texts = [
        chunk["text"]
        for chunk in new_chunks
    ]

    vectors = embeddings.generate_embeddings(
        texts,
        batch_size=embedding_batch_size,
        show_progress=False
    )

    if len(vectors) != len(new_chunks):
        raise RuntimeError(
            "Embedding count does not match the generated chunk count."
        )

    # Prepare ChromaDB records.
    chunk_ids = [
        chunk["chunk_id"]
        for chunk in new_chunks
    ]

    documents = texts

    metadatas = [
        prepare_chroma_metadata(chunk)
        for chunk in new_chunks
    ]

    collection = get_vector_collection()

    # Reject collisions before modifying persistent storage.
    existing_records = collection.get(
        ids=chunk_ids,
        include=["metadatas"]
    )

    if existing_records.get("ids"):
        raise ValueError(
            "One or more generated chunk IDs already exist in ChromaDB."
        )

    saved_chunks = load_saved_chunks()

    saved_ids = {
        chunk["chunk_id"]
        for chunk in saved_chunks
        if isinstance(chunk, dict) and chunk.get("chunk_id")
    }

    if saved_ids.intersection(chunk_ids):
        raise ValueError(
            "One or more generated chunk IDs already exist in the saved corpus."
        )

    # Add vectors first. Roll them back if the chunk file cannot be updated.
    collection.add(
        ids=chunk_ids,
        documents=documents,
        embeddings=vectors.tolist(),
        metadatas=metadatas
    )

    try:
        updated_chunks = saved_chunks + new_chunks
        save_chunks_atomically(updated_chunks)

    except Exception:
        collection.delete(ids=chunk_ids)
        raise

    # Rebuild the cached BM25 and chunk lookup resources.
    refresh_retrieval_resources()

    return {
        "status": "success",
        "document_id": assigned_document_id,
        "document_name": document["document_name"],
        "category": category.strip(),
        "file_extension": document["file_extension"],
        "chunks_created": len(new_chunks),
        "embedding_dimensions": int(vectors.shape[1]),
        "collection_count": collection.count()
    }


def retrieve_documents(
    query: str,
    strategy: str = DEFAULT_RETRIEVAL_STRATEGY,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    top_k: int = DEFAULT_TOP_K,
    document_id: str | None = None,
    category: str | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    use_reranking: bool = True
) -> dict[str, Any]:
    """
    Retrieve relevant chunks using dense, BM25, or hybrid retrieval.

    Optional cross-encoder reranking is applied to the candidate results.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if strategy not in {"dense", "bm25", "hybrid"}:
        raise ValueError(
            "strategy must be 'dense', 'bm25', or 'hybrid'."
        )

    if not isinstance(candidate_k, int) or isinstance(candidate_k, bool) or candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if top_k > candidate_k:
        raise ValueError("top_k cannot exceed candidate_k.")

    if not isinstance(use_reranking, bool):
        raise TypeError("use_reranking must be a boolean.")

    if strategy == "dense":
        candidates = retrieval.dense_retrieval(
            query=query,
            top_k=candidate_k,
            document_id=document_id,
            category=category
        )

    elif strategy == "bm25":
        candidates = retrieval.bm25_retrieval(
            query=query,
            top_k=candidate_k,
            document_id=document_id,
            category=category
        )

    else:
        candidates = retrieval.hybrid_retrieval(
            query=query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            document_id=document_id,
            category=category
        )

    if not isinstance(candidates, list):
        raise TypeError("Retrieval module returned an invalid result.")

    if use_reranking and candidates:
        final_results = reranking.rerank_results(
            query=query,
            retrieved_results=candidates,
            top_k=top_k,
            batch_size=DEFAULT_RERANKING_BATCH_SIZE
        )

    else:
        final_results = candidates[:top_k]

    return {
        "query": query,
        "strategy": strategy,
        "candidate_count": len(candidates),
        "result_count": len(final_results),
        "reranking_enabled": use_reranking,
        "results": final_results
    }


def ask_question(
    query: str,
    strategy: str = DEFAULT_RETRIEVAL_STRATEGY,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    top_k: int = DEFAULT_TOP_K,
    document_id: str | None = None,
    category: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    use_reranking: bool = True,
    model: str = generation.GENERATION_MODEL
) -> dict[str, Any]:
    """Retrieve relevant content and generate a grounded answer."""

    retrieval_response = retrieve_documents(
        query=query,
        strategy=strategy,
        candidate_k=candidate_k,
        top_k=top_k,
        document_id=document_id,
        category=category,
        use_reranking=use_reranking
    )

    generation_response = generation.generate_answer(
        query=query,
        retrieved_results=retrieval_response["results"],
        conversation_history=conversation_history,
        model=model
    )

    return {
        "query": query,
        "retrieval": retrieval_response,
        "generation": generation_response
    }


def compare_documents(
    query: str,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    top_k: int = DEFAULT_TOP_K,
    conversation_history: list[dict[str, str]] | None = None,
    use_reranking: bool = True,
    model: str = generation.GENERATION_MODEL
) -> dict[str, Any]:
    """Retrieve evidence across documents and generate a comparison."""

    retrieval_response = retrieve_documents(
        query=query,
        strategy="hybrid",
        candidate_k=candidate_k,
        top_k=top_k,
        use_reranking=use_reranking
    )

    document_ids = {
        result.get("metadata", {}).get("document_id")
        for result in retrieval_response["results"]
        if result.get("metadata", {}).get("document_id")
    }

    if len(document_ids) < 2:
        return {
            "query": query,
            "retrieval": retrieval_response,
            "generation": {
                "status": "insufficient_documents",
                "answer": (
                    "A comparison requires relevant content from at least "
                    "two different documents. The current retrieval results "
                    "did not include enough documents."
                ),
                "citations": [],
                "model": model,
                "error": None
            }
        }

    generation_response = generation.compare_documents(
        query=query,
        retrieved_results=retrieval_response["results"],
        conversation_history=conversation_history,
        model=model
    )

    return {
        "query": query,
        "retrieval": retrieval_response,
        "generation": generation_response
    }


def get_pipeline_info() -> dict[str, Any]:
    """Return the current indexing, retrieval, and generation configuration."""

    collection = get_vector_collection()

    return {
        "project": "Document Insight Engine",
        "embedding": embeddings.get_embedding_model_info(),
        "reranking": reranking.get_reranking_info(),
        "generation": generation.get_generation_info(),
        "retrieval_strategies": [
            "dense",
            "bm25",
            "hybrid"
        ],
        "default_retrieval_strategy": DEFAULT_RETRIEVAL_STRATEGY,
        "collection_name": COLLECTION_NAME,
        "collection_count": collection.count(),
        "chunk_file_exists": CHUNKS_PATH.exists()
    }
