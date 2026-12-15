
from typing import Any

from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 480
CHUNK_OVERLAP = 80
MAX_MODEL_TOKENS = 512

_tokenizer = None
_text_splitter = None


def load_tokenizer():
    global _tokenizer, _text_splitter

    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL
        )

        _text_splitter = (
            RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
                _tokenizer,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                add_start_index=True
            )
        )

    return _tokenizer


def count_tokens(text: str) -> int:
    tokenizer = load_tokenizer()

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )
    )


def split_text(text: str) -> list[dict[str, Any]]:
    if not isinstance(text, str) or not text.strip():
        return []

    load_tokenizer()

    documents = _text_splitter.create_documents([text])

    chunks = []

    for document in documents:
        chunk_text = document.page_content.strip()

        if not chunk_text:
            continue

        token_count = count_tokens(chunk_text)

        if token_count > MAX_MODEL_TOKENS:
            raise ValueError(
                f"Chunk exceeds model limit: {token_count} tokens."
            )

        chunks.append({
            "text": chunk_text,
            "token_count": token_count,
            "start_index": document.metadata.get("start_index")
        })

    return chunks


def serialize_table_rows(
    rows: list[list[str]]
) -> str:
    return "\n".join(
        " | ".join(str(cell).strip() for cell in row)
        for row in rows
    )


def chunk_table(
    rows: list[list[str]],
    header_row_count: int = 1
) -> list[dict[str, Any]]:

    if not rows:
        return []

    header_rows = rows[:header_row_count]
    data_rows = rows[header_row_count:]

    if not data_rows:
        data_rows = []
        header_rows = rows

    chunks = []
    current_rows = []

    def create_table_chunk(table_rows):
        table_text = serialize_table_rows(table_rows)

        return {
            "text": table_text,
            "token_count": count_tokens(table_text),
            "table_rows": table_rows,
            "header_rows": header_rows
        }

    for row in data_rows:

        candidate_rows = current_rows + [row]
        candidate_table = header_rows + candidate_rows
        candidate_text = serialize_table_rows(candidate_table)

        if (
            current_rows
            and count_tokens(candidate_text) > CHUNK_SIZE
        ):
            chunks.append(
                create_table_chunk(header_rows + current_rows)
            )

            current_rows = [row]

        else:
            current_rows = candidate_rows

        current_text = serialize_table_rows(
            header_rows + current_rows
        )

        if count_tokens(current_text) > CHUNK_SIZE:

            if len(current_rows) == 1:
                row_text = serialize_table_rows(current_rows)
                row_chunks = split_text(row_text)

                for row_chunk in row_chunks:

                    combined_text = serialize_table_rows(
                        header_rows
                    )

                    if combined_text:
                        combined_text += "\n"

                    combined_text += row_chunk["text"]

                    token_count = count_tokens(combined_text)

                    if token_count > MAX_MODEL_TOKENS:
                        raise ValueError(
                            "Table content exceeds the model token limit."
                        )

                    chunks.append({
                        "text": combined_text,
                        "token_count": token_count,
                        "table_rows": [current_rows[0]],
                        "header_rows": header_rows
                    })

                current_rows = []

    if current_rows:
        chunks.append(
            create_table_chunk(header_rows + current_rows)
        )

    elif not data_rows and header_rows:
        chunks.append(
            create_table_chunk(header_rows)
        )

    return chunks


def chunk_document(
    document: dict[str, Any],
    document_id: str,
    category: str
) -> list[dict[str, Any]]:

    if not document_id or not category:
        raise ValueError(
            "Document ID and category are required."
        )

    document_name = document["document_name"]
    file_extension = document["file_extension"]

    content_blocks = document["content_blocks"]

    chunks = []

    for block_index, block in enumerate(
        content_blocks,
        start=1
    ):

        content_type = block["content_type"]

        if content_type == "page":
            page_number = block["page_number"]
            parent_block_id = (
                f"{document_id}_P{page_number:04d}"
            )
        else:
            parent_block_id = (
                f"{document_id}_B{block_index:04d}"
            )

        metadata = {
            "document_id": document_id,
            "document_name": document_name,
            "category": category,
            "file_extension": file_extension,
            "content_type": content_type
        }

        if "page_number" in block:
            metadata["page_number"] = block["page_number"]

        if "table_number" in block:
            metadata["table_number"] = block["table_number"]

        if "heading_level" in block:
            metadata["heading_level"] = block["heading_level"]

        if content_type == "table":

            block_chunks = chunk_table(
                block.get("rows", []),
                header_row_count=1
            )

        else:

            block_chunks = split_text(
                block.get("text", "")
            )

        for chunk_index, chunk in enumerate(
            block_chunks,
            start=1
        ):

            chunk_id = (
                f"{parent_block_id}_C{chunk_index:03d}"
            )

            chunks.append({
                "document_id": document_id,
                "document_name": document_name,
                "category": category,
                "file_extension": file_extension,
                "parent_block_id": parent_block_id,
                "chunk_id": chunk_id,
                "content_type": content_type,
                "text": chunk["text"],
                "metadata": metadata.copy(),
                "token_count": chunk["token_count"],
                "source_block_id": parent_block_id,
                "table_rows": chunk.get("table_rows"),
                "header_rows": chunk.get("header_rows")
            })

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            f"Duplicate chunk IDs detected for {document_name}."
        )

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]]
) -> list[dict[str, Any]]:

    all_chunks = []

    for document in documents:

        if "document_id" not in document:
            raise ValueError(
                "Each document must contain a document_id."
            )

        if "category" not in document:
            raise ValueError(
                "Each document must contain a category."
            )

        document_chunks = chunk_document(
            document=document,
            document_id=document["document_id"],
            category=document["category"]
        )

        all_chunks.extend(document_chunks)

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs detected across documents."
        )

    return all_chunks
