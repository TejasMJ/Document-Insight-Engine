
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384

DEFAULT_BATCH_SIZE = 32
DEFAULT_DEVICE = "cpu"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

_embedding_model = None


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL,
    device: str = DEFAULT_DEVICE
) -> SentenceTransformer:
    """
    Load the sentence embedding model once and reuse it.
    """
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            model_name,
            device=device
        )

    return _embedding_model


def generate_embeddings(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False
) -> np.ndarray:
    """
    Generate normalized document embeddings.
    """

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError(
            "All input texts must be non-empty strings."
        )

    if batch_size <= 0:
        raise ValueError(
            "Batch size must be greater than zero."
        )

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.shape != (
        len(texts),
        EMBEDDING_DIMENSION
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Generated embeddings contain invalid values."
        )

    return embeddings


def generate_query_embedding(
    query: str
) -> np.ndarray:
    """
    Generate a normalized embedding for a search query.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    query_text = QUERY_INSTRUCTION + query.strip()

    embeddings = generate_embeddings(
        [query_text],
        batch_size=1
    )

    return embeddings[0]


def get_embedding_model_info() -> dict[str, Any]:
    """
    Return embedding model configuration.
    """

    return {
        "model_name": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "device": DEFAULT_DEVICE,
        "normalized": True,
        "query_instruction": QUERY_INSTRUCTION
    }
