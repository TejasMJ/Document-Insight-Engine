
import os
from typing import Optional

import requests
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

API_BASE_URL = os.getenv(
    "DOCUMENT_INSIGHT_API_URL",
    "http://127.0.0.1:8000/api/v1"
)

REQUEST_TIMEOUT = 180

SUPPORTED_FILE_TYPES = [
    "pdf",
    "docx",
    "txt",
    "html",
    "htm"
]

CATEGORIES = [
    "general",
    "corporate_hr",
    "financial_business",
    "technical",
    "other"
]

RETRIEVAL_STRATEGIES = {
    "Hybrid Search": "hybrid",
    "Dense Vector Search": "dense",
    "BM25 Keyword Search": "bm25"
}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Document Insight Engine",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# API CLIENT
# ============================================================

def api_request(
    method: str,
    endpoint: str,
    **kwargs
):
    """Send an HTTP request to the FastAPI backend."""

    url = f"{API_BASE_URL}{endpoint}"

    try:
        response = requests.request(
            method=method,
            url=url,
            timeout=REQUEST_TIMEOUT,
            **kwargs
        )

        try:
            payload = response.json()
        except ValueError:
            payload = {
                "detail": response.text
            }

        if not response.ok:
            if isinstance(payload, dict):
                detail = payload.get(
                    "detail",
                    payload.get("message", "API request failed.")
                )
            else:
                detail = str(payload)

            return {
                "status": "error",
                "message": detail
            }

        return payload

    except requests.exceptions.ConnectionError:
        return {
            "status": "error",
            "message": (
                "Cannot connect to the API. "
                "Make sure FastAPI is running on "
                f"{API_BASE_URL}."
            )
        }

    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "message": "The API request timed out."
        }

    except requests.exceptions.RequestException as exc:
        return {
            "status": "error",
            "message": str(exc)
        }


def get_data(response):
    """Extract the data field from an API response."""

    if isinstance(response, dict):
        return response.get("data", response)

    return response


# ============================================================
# SESSION STATE
# ============================================================

def initialize_session_state():
    defaults = {
        "conversation_id": None,
        "messages": [],
        "conversations": [],
        "documents": [],
        "api_connected": False,
        "last_sources": []
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ============================================================
# API HEALTH CHECK
# ============================================================

def check_api_connection():
    response = api_request(
        "GET",
        "/../../health"
    )

    # The health endpoint is outside the API version prefix.
    if response.get("status") == "healthy":
        st.session_state.api_connected = True
        return True

    health_response = api_request(
        "GET",
        "health",
    )

    if health_response.get("status") == "healthy":
        st.session_state.api_connected = True
        return True

    st.session_state.api_connected = False
    return False


def get_health():
    try:
        response = requests.get(
            "http://127.0.0.1:8000/health",
            timeout=5
        )

        if response.ok:
            st.session_state.api_connected = True
            return True

    except requests.exceptions.RequestException:
        pass

    st.session_state.api_connected = False
    return False


# ============================================================
# DOCUMENT MANAGEMENT
# ============================================================

def fetch_documents():
    response = api_request(
        "GET",
        "/documents"
    )

    if response.get("status") == "error":
        return []

    data = get_data(response)

    return data.get("documents", [])


def upload_document(uploaded_file, category):
    response = api_request(
        "POST",
        "/documents/upload",
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream"
            )
        },
        data={
            "category": category
        }
    )

    return response


def delete_document(document_id):
    return api_request(
        "DELETE",
        f"/documents/{document_id}"
    )


# ============================================================
# CONVERSATION MANAGEMENT
# ============================================================

def create_conversation():
    response = api_request(
        "POST",
        "/conversations",
        json={}
    )

    if response.get("status") == "error":
        return None

    data = get_data(response)

    conversation_id = data.get("conversation_id")

    if conversation_id:
        st.session_state.conversation_id = conversation_id
        st.session_state.messages = []
        return conversation_id

    return None


def fetch_conversations():
    response = api_request(
        "GET",
        "/conversations"
    )

    if response.get("status") == "error":
        return []

    data = get_data(response)

    return data.get("conversations", [])


def delete_conversation(conversation_id):
    return api_request(
        "DELETE",
        f"/conversations/{conversation_id}"
    )


# ============================================================
# QUESTION ANSWERING
# ============================================================

def ask_question(
    question,
    strategy,
    top_k,
    candidate_k,
    use_reranking,
    category=None,
    document_id=None
):
    if not st.session_state.conversation_id:
        return {
            "status": "error",
            "message": "Create a conversation first."
        }

    payload = {
        "conversation_id": st.session_state.conversation_id,
        "question": question,
        "strategy": strategy,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "use_reranking": use_reranking
    }

    if category and category != "All categories":
        payload["category"] = category

    if document_id and document_id != "All documents":
        payload["document_id"] = document_id

    return api_request(
        "POST",
        "/chat/ask",
        json=payload
    )


def compare_documents(
    question,
    document_ids,
    strategy,
    top_k,
    candidate_k,
    use_reranking
):
    payload = {
        "conversation_id": st.session_state.conversation_id,
        "question": question,
        "document_ids": document_ids,
        "strategy": strategy,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "use_reranking": use_reranking
    }

    return api_request(
        "POST",
        "/documents/compare",
        json=payload
    )


# ============================================================
# RESPONSE DISPLAY
# ============================================================

def extract_answer(response):
    data = get_data(response)

    if not isinstance(data, dict):
        return str(data), []

    answer = data.get(
        "answer",
        data.get("response", data.get("message", "No answer returned."))
    )

    sources = data.get(
        "sources",
        data.get("citations", [])
    )

    return answer, sources


def display_sources(sources):
    if not sources:
        st.caption("No source references were returned.")
        return

    with st.expander("📖 View source references", expanded=False):
        for index, source in enumerate(sources, start=1):
            if isinstance(source, dict):
                source_name = (
                    source.get("document_name")
                    or source.get("filename")
                    or source.get("document_id")
                    or f"Source {index}"
                )

                page = source.get(
                    "page_number",
                    source.get("page")
                )

                chunk_id = source.get("chunk_id")
                content = source.get("content", source.get("text"))

                st.markdown(f"**{index}. {source_name}**")

                if page is not None:
                    st.caption(f"Page: {page}")

                if chunk_id:
                    st.caption(f"Chunk: {chunk_id}")

                if content:
                    st.text(str(content)[:1500])

            else:
                st.write(source)


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():
    with st.sidebar:
        st.title("📚 Document Insight")
        st.caption("Advanced Document Intelligence")

        st.divider()

        if get_health():
            st.success("API Connected")
        else:
            st.error("API Disconnected")

        st.divider()

        st.subheader("Navigation")

        page = st.radio(
            "Select a workspace",
            [
                "💬 Chat",
                "📂 Documents",
                "🔍 Compare Documents"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        st.subheader("Conversation")

        if st.button(
            "➕ New Conversation",
            use_container_width=True
        ):
            conversation_id = create_conversation()

            if conversation_id:
                st.success("New conversation created.")
                st.rerun()

            else:
                st.error("Could not create conversation.")

        if st.button(
            "🔄 Refresh Conversations",
            use_container_width=True
        ):
            st.session_state.conversations = fetch_conversations()

        conversations = st.session_state.conversations

        for conversation in conversations:
            if not isinstance(conversation, dict):
                continue

            conversation_id = conversation.get("conversation_id")

            if not conversation_id:
                continue

            label = conversation.get(
                "title",
                conversation_id[:18]
            )

            is_active = (
                conversation_id == st.session_state.conversation_id
            )

            if st.button(
                f"{'●' if is_active else '○'} {label}",
                key=f"conversation_{conversation_id}",
                use_container_width=True
            ):
                response = api_request(
                    "GET",
                    f"/conversations/{conversation_id}"
                )

                if response.get("status") != "error":
                    st.session_state.conversation_id = conversation_id

                    data = get_data(response)

                    st.session_state.messages = (
                        data.get("messages", [])
                        if isinstance(data, dict)
                        else []
                    )

                    st.rerun()

        st.divider()

        st.caption("Document Insight Engine v1.0.0")

    return page


# ============================================================
# DOCUMENT PAGE
# ============================================================

def render_documents_page():
    st.title("📂 Document Library")
    st.write("Upload, manage and index your documents.")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=SUPPORTED_FILE_TYPES,
        help="Supported formats: PDF, DOCX, TXT, HTML and HTM."
    )

    category = st.selectbox(
        "Document category",
        CATEGORIES
    )

    if st.button(
        "Upload and Index Document",
        type="primary",
        disabled=uploaded_file is None
    ):
        with st.spinner("Uploading and indexing document..."):
            result = upload_document(
                uploaded_file,
                category
            )

        if result.get("status") == "success":
            st.success(result.get("message", "Upload successful."))

        elif result.get("status") == "duplicate":
            st.warning(result.get("message", "Document already exists."))

        else:
            st.error(result.get("message", "Upload failed."))

        st.rerun()

    st.divider()

    st.subheader("Indexed Documents")

    if st.button("🔄 Refresh Document Library"):
        st.session_state.documents = fetch_documents()

    documents = st.session_state.documents

    if not documents:
        documents = fetch_documents()
        st.session_state.documents = documents

    if not documents:
        st.info("No indexed documents found.")
        return

    st.metric("Total Indexed Documents", len(documents))

    for document in documents:
        if not isinstance(document, dict):
            continue

        document_id = document.get("document_id", "")
        filename = document.get(
            "filename",
            document.get("document_name", "Unnamed document")
        )

        with st.expander(f"📄 {filename}"):
            st.write(
                f"**Document ID:** {document_id}"
            )

            st.write(
                f"**Category:** {document.get('category', 'N/A')}"
            )

            st.write(
                f"**File type:** {document.get('file_extension', 'N/A')}"
            )

            if document_id:
                if st.button(
                    "Delete Document",
                    key=f"delete_{document_id}"
                ):
                    result = delete_document(document_id)

                    if result.get("status") == "success":
                        st.success("Document deleted.")
                        st.session_state.documents = fetch_documents()
                        st.rerun()
                    else:
                        st.error(result.get("message", "Deletion failed."))


# ============================================================
# CHAT PAGE
# ============================================================

def render_chat_page():
    st.title("💬 Document Question Answering")

    st.write(
        "Ask questions across your uploaded documents "
        "and receive answers with source references."
    )

    documents = fetch_documents()
    st.session_state.documents = documents

    if not st.session_state.conversation_id:
        st.info("Create a conversation to start asking questions.")

        if st.button("➕ Start New Conversation", type="primary"):
            if create_conversation():
                st.rerun()

        return

    with st.expander("⚙️ Retrieval Settings", expanded=False):
        strategy_label = st.selectbox(
            "Retrieval Strategy",
            list(RETRIEVAL_STRATEGIES.keys()),
            index=0
        )

        strategy = RETRIEVAL_STRATEGIES[strategy_label]

        top_k = st.slider(
            "Final Retrieved Documents",
            min_value=1,
            max_value=10,
            value=5
        )

        candidate_k = st.slider(
            "Candidate Retrieval Count",
            min_value=5,
            max_value=50,
            value=20
        )

        use_reranking = st.checkbox(
            "Enable Cross-Encoder Reranking",
            value=True
        )

        category_options = ["All categories"] + CATEGORIES

        selected_category = st.selectbox(
            "Filter by category",
            category_options
        )

        document_options = ["All documents"]

        document_lookup = {}

        for document in documents:
            if not isinstance(document, dict):
                continue

            document_id = document.get("document_id")

            if not document_id:
                continue

            filename = document.get(
                "filename",
                document.get("document_name", document_id)
            )

            document_options.append(filename)
            document_lookup[filename] = document_id

        selected_document = st.selectbox(
            "Filter by document",
            document_options
        )

    if top_k > candidate_k:
        st.error("Final retrieval count cannot exceed candidate count.")
        return

    # Display existing messages.
    for message in st.session_state.messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role", "assistant")

        if role not in ["user", "assistant"]:
            continue

        with st.chat_message(role):
            content = message.get(
                "content",
                message.get("message", "")
            )

            st.markdown(content)

            sources = message.get("sources", [])

            if role == "assistant" and sources:
                display_sources(sources)

    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        document_id = document_lookup.get(selected_document)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating an answer..."):
                response = ask_question(
                    question=question,
                    strategy=strategy,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    use_reranking=use_reranking,
                    category=selected_category,
                    document_id=document_id
                )

            if response.get("status") == "error":
                st.error(response.get("message", "Question failed."))
            else:
                answer, sources = extract_answer(response)

                st.markdown(answer)
                display_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

                st.session_state.last_sources = sources


# ============================================================
# DOCUMENT COMPARISON PAGE
# ============================================================

def render_comparison_page():
    st.title("🔍 Document Comparison")

    st.write(
        "Compare information across multiple indexed documents."
    )

    documents = fetch_documents()
    st.session_state.documents = documents

    if len(documents) < 2:
        st.info(
            "Upload at least two documents before using "
            "document comparison."
        )
        return

    if not st.session_state.conversation_id:
        st.warning("Create a conversation before comparing documents.")

        if st.button("Create Conversation", type="primary"):
            if create_conversation():
                st.rerun()

        return

    document_options = {}

    for document in documents:
        if not isinstance(document, dict):
            continue

        document_id = document.get("document_id")

        if not document_id:
            continue

        filename = document.get(
            "filename",
            document.get("document_name", document_id)
        )

        document_options[filename] = document_id

    selected_documents = st.multiselect(
        "Select documents to compare",
        options=list(document_options.keys())
    )

    question = st.text_area(
        "Comparison question",
        placeholder="What are the main differences between these documents?"
    )

    strategy_label = st.selectbox(
        "Retrieval Strategy",
        list(RETRIEVAL_STRATEGIES.keys()),
        key="comparison_strategy"
    )

    top_k = st.slider(
        "Final Retrieved Documents",
        1,
        10,
        5,
        key="comparison_top_k"
    )

    candidate_k = st.slider(
        "Candidate Retrieval Count",
        5,
        50,
        20,
        key="comparison_candidate_k"
    )

    use_reranking = st.checkbox(
        "Enable Reranking",
        value=True,
        key="comparison_reranking"
    )

    if top_k > candidate_k:
        st.error("Final retrieval count cannot exceed candidate count.")
        return

    if st.button(
        "Compare Selected Documents",
        type="primary"
    ):
        if len(selected_documents) < 2:
            st.error("Select at least two documents.")
            return

        if not question.strip():
            st.error("Enter a comparison question.")
            return

        document_ids = [
            document_options[name]
            for name in selected_documents
        ]

        with st.spinner("Comparing documents..."):
            response = compare_documents(
                question=question,
                document_ids=document_ids,
                strategy=RETRIEVAL_STRATEGIES[strategy_label],
                top_k=top_k,
                candidate_k=candidate_k,
                use_reranking=use_reranking
            )

        if response.get("status") == "error":
            st.error(response.get("message", "Comparison failed."))
        else:
            answer, sources = extract_answer(response)

            st.subheader("Comparison Results")
            st.markdown(answer)

            display_sources(sources)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    page = render_sidebar()

    if not st.session_state.api_connected:
        st.error(
            "FastAPI backend is unavailable. "
            "Start the backend before using the application."
        )

        st.code(
            "python -m uvicorn app.main:app "
            "--host 127.0.0.1 --port 8000 --reload",
            language="powershell"
        )

        st.stop()

    if page == "📂 Documents":
        render_documents_page()

    elif page == "💬 Chat":
        render_chat_page()

    elif page == "🔍 Compare Documents":
        render_comparison_page()


if __name__ == "__main__":
    main()
