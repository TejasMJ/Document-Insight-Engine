
from src.retrieval import (
    dense_retrieval,
    bm25_retrieval,
    hybrid_retrieval,
    reciprocal_rank_fusion,
    get_retrieval_info
)


QUERY = "How can database indexes improve PostgreSQL query performance?"
DOCUMENT_ID = "DOC_003"


def validate_results(results, method):

    assert len(results) > 0
    assert len({
        result["chunk_id"] for result in results
    }) == len(results)

    assert all(
        result["text"].strip()
        for result in results
    )

    print(f"{method}: PASS")
    print("Retrieved:", len(results))
    print("Top Chunk:", results[0]["chunk_id"])


def test_dense_retrieval():

    results = dense_retrieval(
        QUERY,
        top_k=5
    )

    validate_results(results, "Dense Retrieval")


def test_bm25_retrieval():

    results = bm25_retrieval(
        QUERY,
        top_k=5
    )

    validate_results(results, "BM25 Retrieval")


def test_hybrid_retrieval():

    results = hybrid_retrieval(
        QUERY,
        top_k=5,
        candidate_k=20
    )

    validate_results(results, "Hybrid Retrieval")


def test_document_filtering():

    dense_results = dense_retrieval(
        QUERY,
        top_k=5,
        document_id=DOCUMENT_ID
    )

    bm25_results = bm25_retrieval(
        QUERY,
        top_k=5,
        document_id=DOCUMENT_ID
    )

    hybrid_results = hybrid_retrieval(
        QUERY,
        top_k=5,
        candidate_k=20,
        document_id=DOCUMENT_ID
    )

    for results in [
        dense_results,
        bm25_results,
        hybrid_results
    ]:

        assert all(
            result["metadata"]["document_id"] == DOCUMENT_ID
            for result in results
        )

    print("Document Metadata Filtering: PASS")


def test_rrf():

    first = [
        {"chunk_id": "A", "text": "First"},
        {"chunk_id": "B", "text": "Second"}
    ]

    second = [
        {"chunk_id": "B", "text": "Second"},
        {"chunk_id": "C", "text": "Third"}
    ]

    results = reciprocal_rank_fusion(
        [first, second],
        top_k=3
    )

    assert results[0]["chunk_id"] == "B"
    assert len(results) == 3

    print("Reciprocal Rank Fusion: PASS")


def test_retrieval_resources():

    info = get_retrieval_info()

    assert info["collection_count"] == 8167
    assert info["bm25_indexed_chunks"] > 0

    print("Retrieval Resources: PASS")
    print("ChromaDB Records:", info["collection_count"])
    print("BM25 Indexed Chunks:", info["bm25_indexed_chunks"])


if __name__ == "__main__":

    test_dense_retrieval()
    test_bm25_retrieval()
    test_hybrid_retrieval()
    test_document_filtering()
    test_rrf()
    test_retrieval_resources()

    print("\nRETRIEVAL VALIDATION: 6/6 PASSED")
