
from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder


RERANKING_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_DEVICE = "cpu"
DEFAULT_TOP_K = 5
DEFAULT_BATCH_SIZE = 8

_reranker = None


def load_reranker(device: str = DEFAULT_DEVICE) -> CrossEncoder:
    """Load and cache the cross-encoder model."""
    global _reranker

    if device != "cpu":
        raise ValueError("Reranking is configured to run on CPU.")

    if _reranker is None:
        _reranker = CrossEncoder(
            RERANKING_MODEL,
            device=device
        )

    return _reranker


def validate_reranking_inputs(
    query: str,
    retrieved_results: list[dict[str, Any]],
    top_k: int,
    batch_size: int
) -> None:
    """Validate reranking inputs and parameters."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(retrieved_results, list):
        raise TypeError("Retrieved results must be a list.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")

    for index, result in enumerate(retrieved_results):
        if not isinstance(result, dict):
            raise TypeError(
                f"Result at index {index} must be a dictionary."
            )

        if not isinstance(result.get("chunk_id"), str):
            raise ValueError(
                f"Result at index {index} has an invalid chunk_id."
            )

        if not isinstance(result.get("text"), str) or not result["text"].strip():
            raise ValueError(
                f"Result at index {index} has empty or invalid text."
            )


def rerank_results(
    query: str,
    retrieved_results: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
    batch_size: int = DEFAULT_BATCH_SIZE
) -> list[dict[str, Any]]:
    """
    Rerank retrieved candidates using cross-encoder relevance scores.

    Original retrieval fields and metadata are preserved.
    Reranking scores are raw relevance scores, not probabilities.
    """

    validate_reranking_inputs(
        query,
        retrieved_results,
        top_k,
        batch_size
    )

    if not retrieved_results:
        return []

    reranker = load_reranker()

    pairs = [
        (query.strip(), result["text"])
        for result in retrieved_results
    ]

    scores = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False
    )

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    if len(scores) != len(retrieved_results):
        raise RuntimeError(
            "The reranker returned an unexpected number of scores."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "The reranker produced non-finite relevance scores."
        )

    ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

    reranked_results = []

    for rank, index in enumerate(ranked_indices, start=1):
        result = retrieved_results[int(index)].copy()
        result["rerank_score"] = float(scores[index])
        result["rerank_rank"] = rank

        reranked_results.append(result)

    return reranked_results


def rerank_retrieval_results(
    query: str,
    retrieval_results: dict[str, Any],
    top_k: int = DEFAULT_TOP_K,
    batch_size: int = DEFAULT_BATCH_SIZE
) -> dict[str, Any]:
    """Rerank the results contained in a retrieval response."""

    if not isinstance(retrieval_results, dict):
        raise TypeError("Retrieval results must be a dictionary.")

    candidates = retrieval_results.get("results")

    if not isinstance(candidates, list):
        raise ValueError(
            "Retrieval response must contain a results list."
        )

    reranked = rerank_results(
        query=query,
        retrieved_results=candidates,
        top_k=top_k,
        batch_size=batch_size
    )

    response = retrieval_results.copy()
    response["results"] = reranked
    response["reranking_model"] = RERANKING_MODEL
    response["reranking_device"] = DEFAULT_DEVICE

    return response


def get_reranking_info() -> dict[str, Any]:
    """Return reranking configuration and model status."""

    return {
        "model": RERANKING_MODEL,
        "device": DEFAULT_DEVICE,
        "default_top_k": DEFAULT_TOP_K,
        "default_batch_size": DEFAULT_BATCH_SIZE,
        "score_type": "Raw cross-encoder relevance score",
        "model_loaded": _reranker is not None
    }
