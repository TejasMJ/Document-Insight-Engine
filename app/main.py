
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import document_manager, chat


APP_NAME = "Document Insight Engine API"
APP_VERSION = "1.0.0"

MAX_UPLOAD_SIZE_BYTES = document_manager.MAX_UPLOAD_SIZE_BYTES
SUPPORTED_EXTENSIONS = document_manager.SUPPORTED_EXTENSIONS

DEFAULT_RETRIEVAL_STRATEGY = "hybrid"


class ConversationCreateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=150)


class QuestionRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=10000)

    category: Optional[str] = None
    document_id: Optional[str] = None

    strategy: str = DEFAULT_RETRIEVAL_STRATEGY

    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=100)

    use_reranking: bool = True


class DocumentComparisonRequest(BaseModel):
    conversation_id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=10000)

    document_ids: list[str] = Field(min_length=2, max_length=20)

    strategy: str = DEFAULT_RETRIEVAL_STRATEGY

    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=100)

    use_reranking: bool = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    document_manager.initialize_storage()
    app.state.initialized = True

    yield

    app.state.initialized = False


app = FastAPI(
    title=APP_NAME,
    description=(
        "Document ingestion, hybrid retrieval, conversational "
        "question answering and document comparison."
    ),
    version=APP_VERSION,
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"]
)


def success_response(data, message="Request completed successfully."):
    return {
        "status": "success",
        "message": message,
        "data": data
    }


def result_response(result: dict):
    """Preserve the actual chat result status in the API response."""

    status = result.get("status", "error")

    return {
        "status": status,
        "message": result.get("message", ""),
        "data": result
    }


def validate_strategy(strategy: str):
    if strategy not in {"dense", "bm25", "hybrid"}:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unsupported retrieval strategy.",
                "supported_strategies": ["dense", "bm25", "hybrid"]
            }
        )


def validate_retrieval_parameters(top_k: int, candidate_k: int):
    if top_k > candidate_k:
        raise HTTPException(
            status_code=400,
            detail="top_k cannot exceed candidate_k."
        )


def raise_for_manager_error(result: dict):
    if result.get("status") == "error":
        raise HTTPException(
            status_code=400,
            detail=result.get("message", "Document operation failed.")
        )

    if result.get("status") == "not_found":
        raise HTTPException(
            status_code=404,
            detail=result.get("message", "Resource not found.")
        )


@app.get("/")
async def root():
    return success_response(
        {
            "application": APP_NAME,
            "version": APP_VERSION,
            "documentation": "/docs",
            "health": "/health"
        },
        "Document Insight Engine API is running."
    )


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "application": APP_NAME,
        "version": APP_VERSION
    }


@app.get("/api/v1/info")
async def application_info():
    return success_response(
        {
            "application": APP_NAME,
            "version": APP_VERSION,
            "document_manager": document_manager.get_document_manager_info(),
            "chat": chat.get_chat_info()
        }
    )


@app.post("/api/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form(default="general")
):
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {extension or 'unknown'}."
        )

    if not category.strip():
        raise HTTPException(
            status_code=400,
            detail="Category cannot be empty."
        )

    file_content = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)

    if len(file_content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File exceeds the maximum upload size of "
                f"{document_manager.MAX_UPLOAD_SIZE_MB} MB."
            )
        )

    result = document_manager.upload_document(
        filename=filename,
        file_content=file_content,
        category=category
    )

    raise_for_manager_error(result)

    if result["status"] == "duplicate":
        return {
            "status": "duplicate",
            "message": result["message"],
            "data": result
        }

    return success_response(
        result,
        "Document uploaded and indexed successfully."
    )


@app.get("/api/v1/documents")
async def list_documents(category: Optional[str] = None):
    documents = document_manager.list_documents(category=category)

    return success_response(
        {
            "documents": documents,
            "total_documents": len(documents)
        }
    )


@app.get("/api/v1/documents/{document_id}")
async def get_document(document_id: str):
    result = document_manager.get_document_details(document_id)
    raise_for_manager_error(result)

    return success_response(result["document"])


@app.delete("/api/v1/documents/{document_id}")
async def delete_document(document_id: str):
    result = document_manager.delete_document(document_id)
    raise_for_manager_error(result)

    return success_response(result, "Document deleted successfully.")


@app.post("/api/v1/conversations")
async def create_conversation(request: ConversationCreateRequest):
    result = chat.create_conversation(request.title)

    return success_response(
        result,
        "Conversation created successfully."
    )


@app.get("/api/v1/conversations")
async def list_conversations():
    conversations = chat.list_conversations()

    return success_response(
        {
            "conversations": conversations,
            "total_conversations": len(conversations)
        }
    )


@app.get("/api/v1/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    result = chat.get_conversation(conversation_id)

    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])

    return success_response(result["conversation"])


@app.delete("/api/v1/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    result = chat.delete_conversation(conversation_id)

    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])

    return success_response(result, "Conversation deleted successfully.")


@app.delete("/api/v1/conversations/{conversation_id}/messages")
async def clear_conversation_history(conversation_id: str):
    result = chat.clear_conversation_history(conversation_id)

    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])

    return success_response(result, "Conversation history cleared.")


@app.post("/api/v1/chat/ask")
async def ask_question(request: QuestionRequest):
    validate_strategy(request.strategy)

    validate_retrieval_parameters(
        request.top_k,
        request.candidate_k
    )

    result = chat.ask(
        conversation_id=request.conversation_id,
        question=request.question,
        category=request.category,
        document_id=request.document_id,
        strategy=request.strategy,
        top_k=request.top_k,
        candidate_k=request.candidate_k,
        use_reranking=request.use_reranking
    )

    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])

    # Return the real result status instead of masking no_context/errors.
    return result_response(result)


@app.post("/api/v1/documents/compare")
async def compare_documents(request: DocumentComparisonRequest):
    validate_strategy(request.strategy)

    validate_retrieval_parameters(
        request.top_k,
        request.candidate_k
    )

    if len(set(request.document_ids)) != len(request.document_ids):
        raise HTTPException(
            status_code=400,
            detail="Document IDs must be unique."
        )

    result = chat.compare_documents(
        conversation_id=request.conversation_id,
        question=request.question,
        document_ids=request.document_ids,
        strategy=request.strategy,
        top_k=request.top_k,
        candidate_k=request.candidate_k,
        use_reranking=request.use_reranking
    )

    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])

    return result_response(result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
