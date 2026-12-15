
from src.chunking import (
    chunk_document,
    count_tokens,
    MAX_MODEL_TOKENS
)


def test_text_chunking():

    document = {
        "document_name": "sample.txt",
        "file_extension": ".txt",
        "content_blocks": [
            {
                "content_type": "paragraph",
                "text": (
                    "PostgreSQL is a powerful relational database system. "
                    * 500
                )
            }
        ]
    }

    chunks = chunk_document(
        document,
        document_id="DOC_TEST",
        category="technical"
    )

    assert len(chunks) > 1
    assert all(
        chunk["token_count"] <= MAX_MODEL_TOKENS
        for chunk in chunks
    )
    assert len({
        chunk["chunk_id"] for chunk in chunks
    }) == len(chunks)

    print("Text Chunking: PASS")
    print("Generated Chunks:", len(chunks))
    print("Maximum Tokens:", max(c["token_count"] for c in chunks))


def test_pdf_page_reference():

    document = {
        "document_name": "sample.pdf",
        "file_extension": ".pdf",
        "content_blocks": [
            {
                "content_type": "page",
                "page_number": 25,
                "text": "PostgreSQL indexing documentation. " * 100
            }
        ]
    }

    chunks = chunk_document(
        document,
        document_id="DOC_TEST",
        category="technical"
    )

    assert all(
        chunk["metadata"]["page_number"] == 25
        for chunk in chunks
    )

    assert all(
        chunk["parent_block_id"] == "DOC_TEST_P0025"
        for chunk in chunks
    )

    print("PDF Page References: PASS")


def test_table_preservation():

    document = {
        "document_name": "sample.html",
        "file_extension": ".html",
        "content_blocks": [
            {
                "content_type": "table",
                "table_number": 1,
                "rows": [
                    ["Employee", "Annual Leave"],
                    ["Employee A", "20 days"],
                    ["Employee B", "25 days"]
                ]
            }
        ]
    }

    chunks = chunk_document(
        document,
        document_id="DOC_TEST",
        category="corporate_hr"
    )

    assert len(chunks) >= 1

    assert all(
        chunk["header_rows"] == [["Employee", "Annual Leave"]]
        for chunk in chunks
    )

    assert all(
        chunk["token_count"] <= MAX_MODEL_TOKENS
        for chunk in chunks
    )

    print("Table Header Preservation: PASS")


if __name__ == "__main__":

    test_text_chunking()
    test_pdf_page_reference()
    test_table_preservation()

    print("\nCHUNKING VALIDATION: 3/3 PASSED")
