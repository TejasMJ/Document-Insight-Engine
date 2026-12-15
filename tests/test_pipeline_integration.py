
import json

import chromadb
import pytest

import src.pipeline as pipeline


def test_document_indexing_and_retrieval_integration(
    tmp_path,
    monkeypatch
):
    # Record the original production collection size.
    original_count = pipeline.get_vector_collection().count()

    # Create an isolated temporary document and database.
    temporary_document = tmp_path / "integration_test.txt"

    temporary_document.write_text(
        """
        PostgreSQL database indexing and query optimization.

        B-tree indexes improve database query performance by allowing
        PostgreSQL to locate matching records efficiently.

        Database transactions maintain consistency and reliability.
        Indexing strategies help reduce unnecessary table scans.
        """,
        encoding="utf-8"
    )

    temporary_db = tmp_path / "temporary_vector_db"
    temporary_chunks = tmp_path / "temporary_document_chunks.json"

    temporary_chunks.write_text("[]", encoding="utf-8")

    # Configure the pipeline to use isolated storage.
    monkeypatch.setattr(
        pipeline,
        "VECTOR_DB_DIR",
        temporary_db
    )

    monkeypatch.setattr(
        pipeline,
        "CHUNKS_PATH",
        temporary_chunks
    )

    # Create an empty ChromaDB collection with cosine similarity.
    client = chromadb.PersistentClient(
        path=str(temporary_db)
    )

    client.get_or_create_collection(
        name=pipeline.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Index the temporary document using the real pipeline.
    indexing_result = pipeline.index_document(
        file_path=temporary_document,
        category="technical",
        document_id="DOC_INTEGRATION_TEST"
    )

    print("\nDOCUMENT INDEXING")
    print("=" * 60)
    print(json.dumps(indexing_result, indent=2))

    assert indexing_result["status"] == "success"
    assert indexing_result["document_id"] == "DOC_INTEGRATION_TEST"
    assert indexing_result["chunks_created"] > 0
    assert indexing_result["embedding_dimensions"] == 384

    # Verify the temporary ChromaDB collection.
    collection = client.get_collection(
        name=pipeline.COLLECTION_NAME
    )

    assert collection.count() == indexing_result["chunks_created"]

    # Verify the saved chunk records.
    with open(
        temporary_chunks,
        "r",
        encoding="utf-8"
    ) as file:
        saved_chunks = json.load(file)

    assert len(saved_chunks) == indexing_result["chunks_created"]

    assert all(
        chunk["document_id"] == "DOC_INTEGRATION_TEST"
        for chunk in saved_chunks
    )

    print("\nPERSISTENCE VALIDATION")
    print("=" * 60)
    print("ChromaDB records:", collection.count())
    print("Saved chunks:", len(saved_chunks))

    # The pipeline refreshes retrieval after indexing.
    # Point the refreshed retrieval module to temporary storage.
    monkeypatch.setattr(
        pipeline.retrieval,
        "VECTOR_DB_DIR",
        temporary_db
    )

    monkeypatch.setattr(
        pipeline.retrieval,
        "CHUNKS_PATH",
        temporary_chunks
    )

    query = (
        "How do B-tree indexes improve PostgreSQL database "
        "query performance?"
    )

    # Test all three actual retrieval strategies.
    for strategy in ("dense", "bm25", "hybrid"):

        result = pipeline.retrieve_documents(
            query=query,
            strategy=strategy,
            candidate_k=10,
            top_k=3,
            document_id="DOC_INTEGRATION_TEST",
            use_reranking=False
        )

        print(f"\n{strategy.upper()} RETRIEVAL")
        print("=" * 60)
        print("Candidates:", result["candidate_count"])
        print("Returned:", result["result_count"])

        for item in result["results"]:
            print(
                item["chunk_id"],
                "|",
                item["metadata"].get("document_id")
            )

        assert result["result_count"] > 0

        assert all(
            item["metadata"].get("document_id")
            == "DOC_INTEGRATION_TEST"
            for item in result["results"]
        )

    # Verify that the production collection was not modified.
    production_count_after = (
        chromadb.PersistentClient(
            path=str(
                pipeline.PROJECT_ROOT / "storage" / "vector_db"
            )
        )
        .get_collection(
            name=pipeline.COLLECTION_NAME
        )
        .count()
    )

    print("\nPRODUCTION DATABASE PRESERVATION")
    print("=" * 60)
    print("Original records:", original_count)
    print("Records after test:", production_count_after)

    assert production_count_after == original_count

    print("\nINTEGRATION TEST: PASS")
