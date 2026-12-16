
import uuid
from datetime import datetime, timezone
from threading import RLock
from typing import Any

from src import pipeline


MAX_HISTORY_MESSAGES = 10

_conversations: dict[str, dict[str, Any]] = {}
_lock = RLock()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_sources(generation_result: dict) -> list[dict]:
    """Extract source citations from a generation response."""

    sources = (
        generation_result.get("citations")
        or generation_result.get("sources")
        or []
    )

    return [
        source for source in sources
        if isinstance(source, dict)
    ] if isinstance(sources, list) else []


def normalize_pipeline_result(result: dict) -> dict:
    """Normalize the nested response returned by src.pipeline."""

    if not isinstance(result, dict):
        return {
            "status": "error",
            "answer": "",
            "sources": [],
            "citations": [],
            "message": "The RAG pipeline returned an invalid response.",
            "pipeline_result": result
        }

    generation = result.get("generation") or {}
    retrieval = result.get("retrieval") or {}

    if not isinstance(generation, dict):
        generation = {}

    if not isinstance(retrieval, dict):
        retrieval = {}

    answer = generation.get("answer") or ""
    generation_status = generation.get("status", "unknown")

    citations = extract_sources(generation)
    retrieved_results = retrieval.get("results") or []

    if not isinstance(retrieved_results, list):
        retrieved_results = []

    citation_lookup = {
        citation.get("chunk_id"): citation
        for citation in citations
        if citation.get("chunk_id")
    }

    sources = []

    for item in retrieved_results:
        if not isinstance(item, dict):
            continue

        source = dict(item)
        metadata = source.get("metadata") or {}

        chunk_id = (
            source.get("chunk_id")
            or metadata.get("chunk_id")
        )

        citation = citation_lookup.get(chunk_id, {})

        source.update(citation)
        source["metadata"] = metadata
        sources.append(source)

    if generation_status == "success" and answer.strip():
        status = "success"
        message = "Answer generated successfully."

    elif generation_status == "no_context":
        status = "no_context"
        message = answer or "No relevant document content was retrieved."

    elif generation_status == "empty_response":
        status = "empty_response"
        message = generation.get("error") or "The generation service returned an empty response."

    elif generation_status == "insufficient_documents":
        status = "insufficient_documents"
        message = answer or "Not enough documents were retrieved for comparison."

    elif generation_status == "error":
        status = "error"
        error = generation.get("error")

        if isinstance(error, dict):
            message = error.get("message", "Answer generation failed.")
        else:
            message = str(error or "Answer generation failed.")

    else:
        status = "error"
        message = "The pipeline did not return a usable answer."

    return {
        "status": status,
        "answer": answer,
        "sources": sources,
        "citations": citations,
        "message": message,
        "pipeline_result": result
    }


def create_conversation(title: str | None = None) -> dict:
    """Create a new conversation."""

    conversation_id = str(uuid.uuid4())

    conversation = {
        "conversation_id": conversation_id,
        "title": title or "New conversation",
        "messages": [],
        "created_at": _timestamp(),
        "updated_at": _timestamp()
    }

    with _lock:
        _conversations[conversation_id] = conversation

    return {
        "status": "success",
        "conversation_id": conversation_id,
        "conversation": conversation
    }


def get_conversation(conversation_id: str) -> dict:
    with _lock:
        conversation = _conversations.get(conversation_id)

        if conversation is None:
            return {
                "status": "not_found",
                "message": "Conversation not found."
            }

        return {
            "status": "success",
            "conversation": conversation
        }


def list_conversations() -> list[dict]:
    with _lock:
        return [
            {
                "conversation_id": item["conversation_id"],
                "title": item["title"],
                "created_at": item["created_at"],
                "updated_at": item["updated_at"],
                "message_count": len(item["messages"])
            }
            for item in sorted(
                _conversations.values(),
                key=lambda item: item["updated_at"],
                reverse=True
            )
        ]


def delete_conversation(conversation_id: str) -> dict:
    with _lock:
        if conversation_id not in _conversations:
            return {
                "status": "not_found",
                "message": "Conversation not found."
            }

        del _conversations[conversation_id]

    return {
        "status": "success",
        "conversation_id": conversation_id
    }


def clear_conversation_history(conversation_id: str) -> dict:
    with _lock:
        conversation = _conversations.get(conversation_id)

        if conversation is None:
            return {
                "status": "not_found",
                "message": "Conversation not found."
            }

        conversation["messages"] = []
        conversation["updated_at"] = _timestamp()

    return {
        "status": "success",
        "conversation_id": conversation_id
    }


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: list | None = None
) -> dict:
    message = {
        "message_id": str(uuid.uuid4()),
        "role": role,
        "content": content,
        "sources": sources or [],
        "created_at": _timestamp()
    }

    with _lock:
        conversation = _conversations.get(conversation_id)

        if conversation is None:
            raise ValueError("Conversation not found.")

        conversation["messages"].append(message)
        conversation["updated_at"] = _timestamp()

        if role == "user" and conversation["title"] == "New conversation":
            conversation["title"] = content[:60]

    return message


def get_conversation_history(conversation_id: str) -> list[dict]:
    with _lock:
        conversation = _conversations.get(conversation_id)

        if conversation is None:
            return []

        messages = conversation["messages"][:-1]

        return [
            {
                "role": message["role"],
                "content": message["content"]
            }
            for message in messages[-MAX_HISTORY_MESSAGES:]
            if message["role"] in {"user", "assistant"}
        ]


def ask(
    conversation_id: str,
    question: str,
    category: str | None = None,
    document_id: str | None = None,
    strategy: str = "hybrid",
    top_k: int = 5,
    candidate_k: int = 20,
    use_reranking: bool = True
) -> dict:
    """Run question answering and preserve the complete RAG response."""

    if not isinstance(question, str) or not question.strip():
        return {
            "status": "error",
            "message": "Question cannot be empty."
        }

    with _lock:
        if conversation_id not in _conversations:
            return {
                "status": "not_found",
                "message": "Conversation not found."
            }

    history = get_conversation_history(conversation_id)

    add_message(
        conversation_id,
        "user",
        question.strip()
    )

    try:
        result = pipeline.ask_question(
            query=question.strip(),
            conversation_history=history,
            strategy=strategy,
            top_k=top_k,
            candidate_k=candidate_k,
            category=category,
            document_id=document_id,
            use_reranking=use_reranking
        )

        normalized = normalize_pipeline_result(result)

        if normalized["status"] == "success":
            add_message(
                conversation_id,
                "assistant",
                normalized["answer"],
                normalized["sources"]
            )

        return {
            **normalized,
            "conversation_id": conversation_id,
            "question": question.strip(),
            "assistant_message": (
                normalized["answer"]
                if normalized["status"] == "success"
                else None
            )
        }

    except Exception as error:
        return {
            "status": "error",
            "conversation_id": conversation_id,
            "answer": "",
            "sources": [],
            "citations": [],
            "message": str(error)
        }


def compare_documents(
    conversation_id: str,
    question: str,
    document_ids: list[str],
    strategy: str = "hybrid",
    top_k: int = 5,
    candidate_k: int = 20,
    use_reranking: bool = True
) -> dict:
    """Compare selected documents using the existing retrieval pipeline."""

    if not question or not question.strip():
        return {
            "status": "error",
            "message": "Comparison question cannot be empty."
        }

    if not isinstance(document_ids, list) or len(document_ids) < 2:
        return {
            "status": "insufficient_documents",
            "message": "Select at least two documents."
        }

    with _lock:
        if conversation_id not in _conversations:
            return {
                "status": "not_found",
                "message": "Conversation not found."
            }

    try:
        history = get_conversation_history(conversation_id)

        # The current pipeline comparison function searches the entire
        # collection. It does not yet support document ID filtering.
        result = pipeline.compare_documents(
            query=question.strip(),
            conversation_history=history,
            top_k=top_k,
            candidate_k=candidate_k,
            use_reranking=use_reranking
        )

        normalized = normalize_pipeline_result(result)

        if normalized["status"] == "insufficient_documents":
            return normalized

        if normalized["status"] == "success":
            add_message(
                conversation_id,
                "assistant",
                normalized["answer"],
                normalized["sources"]
            )

        return {
            **normalized,
            "conversation_id": conversation_id,
            "question": question.strip()
        }

    except Exception as error:
        return {
            "status": "error",
            "conversation_id": conversation_id,
            "answer": "",
            "sources": [],
            "citations": [],
            "message": str(error)
        }


def get_chat_info() -> dict:
    with _lock:
        return {
            "active_conversations": len(_conversations),
            "maximum_history_messages": MAX_HISTORY_MESSAGES
        }
