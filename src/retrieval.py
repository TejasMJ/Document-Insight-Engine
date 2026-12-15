
import json
import re

from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from src.embeddings import (
    generate_query_embedding,
    EMBEDDING_MODEL
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "document_chunks.json"
)

VECTOR_DB_DIR = (
    PROJECT_ROOT
    / "storage"
    / "vector_db"
)

COLLECTION_NAME = "document_insight_collection"

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20
DEFAULT_RRF_K = 60

BM25_TOKEN_PATTERN = r"\b[a-zA-Z0-9_]+\b"

_metadata_fields = [
    "document_id",
    "document_name",
    "category",
    "file_extension"
]

_client = None
_collection = None
_chunks = None
_chunks_by_id = None
_bm25 = None
_bm25_chunk_indices = None


def tokenize_text(text: str) -> list[str]:
    """
    Tokenize text for BM25 retrieval.
    """

    return re.findall(
        BM25_TOKEN_PATTERN,
        text.lower()
    )


def load_chunks() -> list[dict[str, Any]]:
    """
    Load saved document chunks and create a chunk lookup.
    """

    global _chunks, _chunks_by_id

    if _chunks is None:

        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(
                f"Chunk file not found: {CHUNKS_PATH}"
            )

        with open(
            CHUNKS_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            _chunks = json.load(file)

        _chunks_by_id = {
            chunk["chunk_id"]: chunk
            for chunk in _chunks
        }

    return _chunks


def load_vector_collection():
    """
    Connect to the existing persistent ChromaDB collection.
    """

    global _client, _collection

    if _collection is None:

        if not VECTOR_DB_DIR.exists():
            raise FileNotFoundError(
                f"Vector database not found: {VECTOR_DB_DIR}"
            )

        _client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR)
        )

        try:
            _collection = _client.get_collection(
                name=COLLECTION_NAME
            )

        except Exception as error:
            raise RuntimeError(
                f"Could not load ChromaDB collection "
                f"'{COLLECTION_NAME}'."
            ) from error

    return _collection


def load_bm25_index():
    """
    Build the BM25 index from saved document chunks.
    """

    global _bm25, _bm25_chunk_indices

    if _bm25 is None:

        chunks = load_chunks()

        tokenized_corpus = []
        chunk_indices = []

        for index, chunk in enumerate(chunks):

            tokens = tokenize_text(
                chunk.get("text", "")
            )

            if tokens:
                tokenized_corpus.append(tokens)
                chunk_indices.append(index)

        if not tokenized_corpus:
            raise ValueError(
                "No valid text available for BM25 indexing."
            )

        _bm25 = BM25Okapi(tokenized_corpus)
        _bm25_chunk_indices = chunk_indices

    return _bm25, _bm25_chunk_indices


def normalize_metadata(
    metadata: dict[str, Any] | None,
    chunk: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Ensure retrieval results contain consistent document metadata.
    """

    normalized = dict(metadata or {})

    if chunk is not None:

        for field in _metadata_fields:

            if normalized.get(field) is None:
                normalized[field] = chunk.get(field)

    return normalized


def build_metadata_filter(
    document_id: str | None = None,
    category: str | None = None
) -> dict | None:
    """
    Construct a ChromaDB metadata filter.
    """

    conditions = []

    if document_id:
        conditions.append({
            "document_id": document_id
        })

    if category:
        conditions.append({
            "category": category
        })

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {
        "$and": conditions
    }


def matches_metadata_filter(
    chunk: dict[str, Any],
    document_id: str | None = None,
    category: str | None = None
) -> bool:
    """
    Apply metadata filters to a chunk.
    """

    metadata = normalize_metadata(
        chunk.get("metadata"),
        chunk
    )

    if document_id and metadata.get("document_id") != document_id:
        return False

    if category and metadata.get("category") != category:
        return False

    return True


def dense_retrieval(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    document_id: str | None = None,
    category: str | None = None
) -> list[dict[str, Any]]:
    """
    Retrieve relevant chunks using dense vector similarity.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    collection = load_vector_collection()
    collection_count = collection.count()

    if collection_count == 0:
        return []

    query_embedding = generate_query_embedding(
        query.strip()
    )

    metadata_filter = build_metadata_filter(
        document_id=document_id,
        category=category
    )

    query_arguments = {
        "query_embeddings": [
            query_embedding.tolist()
        ],
        "n_results": min(
            top_k,
            collection_count
        ),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if metadata_filter:
        query_arguments["where"] = metadata_filter

    results = collection.query(
        **query_arguments
    )

    chunks = load_chunks()

    retrieved_chunks = []

    for index, chunk_id in enumerate(results["ids"][0]):

        metadata = results["metadatas"][0][index] or {}

        source_chunk = _chunks_by_id.get(chunk_id)

        metadata = normalize_metadata(
            metadata,
            source_chunk
        )

        distance = float(
            results["distances"][0][index]
        )

        retrieved_chunks.append({
            "chunk_id": chunk_id,
            "text": results["documents"][0][index],
            "metadata": metadata,
            "distance": distance,
            "retrieval_score": 1.0 - distance,
            "retrieval_method": "dense"
        })

    return retrieved_chunks


def bm25_retrieval(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    document_id: str | None = None,
    category: str | None = None
) -> list[dict[str, Any]]:
    """
    Retrieve relevant chunks using BM25 keyword matching.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    bm25, chunk_indices = load_bm25_index()
    chunks = load_chunks()

    query_tokens = tokenize_text(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    retrieved_chunks = []

    for bm25_index in ranked_indices:

        if len(retrieved_chunks) >= top_k:
            break

        original_index = chunk_indices[bm25_index]
        chunk = chunks[original_index]

        if not matches_metadata_filter(
            chunk,
            document_id=document_id,
            category=category
        ):
            continue

        metadata = normalize_metadata(
            chunk.get("metadata"),
            chunk
        )

        retrieved_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "metadata": metadata,
            "retrieval_score": float(
                scores[bm25_index]
            ),
            "retrieval_method": "bm25"
        })

    return retrieved_chunks


def reciprocal_rank_fusion(
    retrieval_results: list[list[dict[str, Any]]],
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K
) -> list[dict[str, Any]]:
    """
    Combine ranked result lists using Reciprocal Rank Fusion.
    """

    if top_k <= 0 or rrf_k <= 0:
        raise ValueError(
            "top_k and rrf_k must be greater than zero."
        )

    fused_scores = {}
    chunk_lookup = {}

    for result_list in retrieval_results:

        for rank, result in enumerate(
            result_list,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (rrf_k + rank)
            )

            chunk_lookup[chunk_id] = result

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    fused_results = []

    for chunk_id in ranked_ids[:top_k]:

        result = chunk_lookup[chunk_id].copy()

        result["retrieval_score"] = fused_scores[chunk_id]
        result["retrieval_method"] = "hybrid"

        fused_results.append(result)

    return fused_results


def hybrid_retrieval(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K,
    document_id: str | None = None,
    category: str | None = None
) -> list[dict[str, Any]]:
    """
    Combine dense and BM25 retrieval using RRF.
    """

    if candidate_k <= 0:
        raise ValueError(
            "candidate_k must be greater than zero."
        )

    dense_results = dense_retrieval(
        query=query,
        top_k=candidate_k,
        document_id=document_id,
        category=category
    )

    bm25_results = bm25_retrieval(
        query=query,
        top_k=candidate_k,
        document_id=document_id,
        category=category
    )

    return reciprocal_rank_fusion(
        retrieval_results=[
            dense_results,
            bm25_results
        ],
        top_k=top_k,
        rrf_k=rrf_k
    )


def get_retrieval_info() -> dict[str, Any]:
    """
    Return retrieval configuration and resource information.
    """

    collection = load_vector_collection()
    _, chunk_indices = load_bm25_index()

    return {
        "embedding_model": EMBEDDING_MODEL,
        "vector_database": "ChromaDB",
        "collection_name": COLLECTION_NAME,
        "collection_count": collection.count(),
        "keyword_retrieval": "BM25Okapi",
        "bm25_indexed_chunks": len(chunk_indices),
        "hybrid_fusion": "Reciprocal Rank Fusion",
        "rrf_k": DEFAULT_RRF_K,
        "default_candidate_k": DEFAULT_CANDIDATE_K,
        "default_top_k": DEFAULT_TOP_K
    }