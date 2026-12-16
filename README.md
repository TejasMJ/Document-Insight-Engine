# Document Insight Engine 📚
### Advanced RAG-Based Document Question Answering & Intelligence System

Document Insight Engine is an Advanced Retrieval-Augmented Generation (RAG) application designed to extract information, retrieve relevant content, and answer natural language questions across multiple user-uploaded documents.

The project combines document ingestion, intelligent text chunking, dense vector retrieval, BM25 keyword search, hybrid retrieval, cross-encoder reranking, and Large Language Model (LLM)-based answer generation to provide context-aware and source-grounded responses.

The application supports multiple document formats and provides an interactive interface for document management, conversational question answering, and document comparison.

---

## 🌟 Key Features

- Multi-format document ingestion supporting PDF, DOCX, TXT, HTML, and HTM.
- Automated document text extraction and preprocessing.
- Token-aware document chunking with configurable overlap.
- Semantic embedding generation using BAAI/bge-small-en-v1.5.
- Persistent vector storage using ChromaDB.
- Dense vector retrieval for semantic search.
- BM25 keyword-based retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder-based document reranking.
- Query-based document question answering using Gemini.
- Source-grounded responses with document references and page information where available.
- Multi-document question answering and retrieval filtering.
- Conversational question answering with conversation history.
- Document comparison capabilities.
- Persistent document storage and document management.
- Retrieval evaluation and RAG evaluation using RAGAS.
- Automated testing using Pytest.
- REST API development using FastAPI.
- Interactive application interface using Streamlit.

---

## 🗂️ Project Structure

```text
Document Insight Engine/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│
├── notebooks/
│   ├── 01_document_understanding.ipynb
│   ├── 02_document_exploration.ipynb
│   ├── 03_document_preparation.ipynb
│   ├── 04_embedding_development.ipynb
│   ├── 05_vector_database.ipynb
│   ├── 06_advanced_retrieval.ipynb
│   ├── 07_rag_development.ipynb
│   └── 08_rag_evaluation.ipynb
│
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── generation.py
│   └── pipeline.py
│
├── app/
│   ├── main.py
│   ├── document_manager.py
│   ├── chat.py
│   └── streamlit_app.py
│
├── storage/
│   ├── uploads/
│   └── vector_db/
│
├── tests/
│
├── reports/
│   └── figures/
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 🏗️ Project Architecture

```text
                  User Documents
                         |
                         v
                  Document Upload
                         |
                         v
                  Document Ingestion
                         |
                         v
                 Text Extraction
                         |
                         v
                Document Preparation
                         |
                         v
                 Token-Aware Chunking
                         |
                         v
                 Embedding Generation
                  BAAI/bge-small-en-v1.5
                         |
                         v
                  ChromaDB Storage
                         |
                         |
              User Natural Language Query
                         |
                         v
                  Query Processing
                         |
                         v
                 Hybrid Retrieval
                  +-------------+
                  |             |
                  v             v
             Dense Search   BM25 Search
                  |             |
                  +------+------+
                         |
                         v
                Reciprocal Rank Fusion
                         |
                         v
                 Cross-Encoder Reranking
                         |
                         v
                 Relevant Context Selection
                         |
                         v
                 LLM-Based Answer Generation
                         |
                         v
                 Source-Grounded Response
                         |
                         v
                 Interactive User Interface
```

---

## 📊 Document Corpus Overview

The initial document corpus was assembled from three knowledge categories to support document understanding and retrieval experimentation.

| Category | Document Sources |
|---|---|
| Corporate HR | Missouri State Employee Handbook, University of Michigan Staff Handbook |
| Financial Business | SEC 10-K filing, Apple Annual Report |
| Technical | PostgreSQL 18 Documentation, Python 3.12 Documentation |

### Document Collection

| Category | Original Documents |
|---|---|
| Corporate HR | 2 |
| Financial Business | 2 |
| Technical | PostgreSQL and Python documentation |
| **Total** | **506 files** |

The initial corpus contains approximately 37.1 MB of source documents and extracted documentation files.

In addition to the initial document corpus, the application supports uploading external documents through its interface.

---

## ⚙️ Document Processing & Embedding Development

### Document Ingestion

The ingestion pipeline supports multiple document formats.

| Format | File Extension |
|---|---|
| Portable Document Format | PDF |
| Microsoft Word | DOCX |
| Plain Text | TXT |
| HyperText Markup Language | HTML, HTM |

Extracted document content is prepared for downstream chunking and retrieval while retaining relevant document metadata.

### Document Chunking

A token-aware chunking strategy is used to divide documents into smaller, retrieval-friendly text segments.

| Parameter | Configuration |
|---|---:|
| Chunk Size | 480 tokens |
| Chunk Overlap | 80 tokens |
| Maximum Sequence Length | 512 tokens |

### Embedding Generation

**Embedding Model:** BAAI/bge-small-en-v1.5

| Parameter | Configuration |
|---|---|
| Embedding Dimensions | 384 |
| Execution Device | CPU |
| Batch Size | 32 |
| Vector Normalization | Enabled |

The generated embeddings represent document chunks in a semantic vector space, enabling similarity-based retrieval.

---

## 🔍 Advanced Retrieval System

The application implements multiple retrieval strategies to improve the relevance of retrieved document passages.

### Dense Vector Retrieval

Semantic search is performed using document embeddings stored in ChromaDB.

This approach identifies relevant passages based on semantic similarity rather than relying exclusively on exact keyword matches.

### BM25 Keyword Retrieval

BM25 provides lexical retrieval by ranking document chunks according to keyword relevance.

It helps retrieve passages containing important technical terms, names, and specific expressions.

### Hybrid Retrieval

Dense vector retrieval and BM25 are combined using Reciprocal Rank Fusion (RRF).

This approach combines semantic relevance and keyword matching to produce a unified retrieval ranking.

### Cross-Encoder Reranking

**Reranking Model:** cross-encoder/ms-marco-MiniLM-L-6-v2

The reranking component evaluates query-document relevance and reorders retrieved passages to prioritize the most relevant context before answer generation.

---

## 🤖 Retrieval-Augmented Generation

The RAG pipeline connects document retrieval with Large Language Model-based response generation.

The process consists of:

1. Accepting a natural language question.
2. Processing the query for retrieval.
3. Retrieving relevant document chunks.
4. Combining dense and lexical retrieval results.
5. Reranking candidate passages.
6. Constructing a context from relevant documents.
7. Passing the question and retrieved context to the LLM.
8. Generating a context-aware answer.
9. Returning source references and document information.

**Generation Model:** Gemini API

The generation component is designed to produce answers grounded in retrieved document content rather than relying solely on the model's general knowledge.

---

## 🧪 RAG Evaluation

The project includes retrieval evaluation and generation evaluation to assess the quality of the RAG pipeline.

### Retrieval Evaluation

The retrieval system is evaluated across different retrieval configurations.

| Retrieval Strategy | Description |
|---|---|
| Dense Retrieval | Semantic vector-based retrieval |
| BM25 Retrieval | Keyword-based retrieval |
| Hybrid Retrieval | Reciprocal Rank Fusion of dense and BM25 results |
| Reranked Retrieval | Cross-encoder-based reranking |

Evaluation focuses on retrieval relevance and the ability to identify useful document passages.

### RAG Evaluation

RAGAS is incorporated to evaluate the quality of generated responses.

| Evaluation Dimension | Description |
|---|---|
| Faithfulness | Measures whether generated answers are supported by retrieved context |
| Answer Relevancy | Measures the relevance of generated answers to user questions |
| Context Precision | Evaluates the ranking quality of retrieved context |
| Context Recall | Evaluates whether relevant reference information is retrieved |

Evaluation datasets include predefined questions and reference answers across the document categories.

---

## 🖥️ Application Development

The project includes a backend API and an interactive frontend.

### FastAPI Backend

FastAPI provides the REST API layer responsible for:

- Document uploading and indexing.
- Document listing and management.
- Document deletion.
- Conversation management.
- Question answering.
- Document comparison.
- Retrieval and pipeline information.

### Streamlit Frontend

Streamlit provides an interactive interface with the following sections:

| Section | Functionality |
|---|---|
| Chat | Ask questions about indexed documents |
| Documents | Upload, index, view, and delete documents |
| Compare Documents | Compare information across documents |

The interface communicates with the FastAPI backend to execute document operations and question-answering requests.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Document Processing | PyMuPDF, python-docx, BeautifulSoup |
| Tokenization | Hugging Face Transformers |
| Embeddings | Sentence Transformers |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | ChromaDB |
| Keyword Retrieval | Rank-BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Reranking Model | ms-marco-MiniLM-L-6-v2 |
| LLM Integration | Gemini API |
| Backend Framework | FastAPI |
| Frontend Framework | Streamlit |
| RAG Evaluation | RAGAS |
| Testing | Pytest |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## 🚀 Installation & Usage

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd "Document Insight Engine"
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root and configure the required API credentials.

```env
GEMINI_API_KEY=your_gemini_api_key
```

Use `.env.example` as the reference for the required environment variables.

### Start the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Start the Streamlit Application

Open a separate terminal, activate the virtual environment, and execute:

```bash
streamlit run app/streamlit_app.py
```

The application will be available at:

```text
http://localhost:8501
```

### Run Tests

Execute the test suite using:

```bash
python -m pytest tests/ -v
```

---

## 📌 Project Highlights

- Developed a complete document intelligence workflow using Advanced Retrieval-Augmented Generation.
- Implemented multi-format document ingestion and token-aware chunking.
- Generated semantic embeddings using BAAI/bge-small-en-v1.5.
- Integrated persistent vector storage using ChromaDB.
- Combined semantic and keyword retrieval using hybrid search and Reciprocal Rank Fusion.
- Implemented cross-encoder reranking for improved retrieval relevance.
- Integrated LLM-based question answering with source-grounded responses.
- Developed document upload, management, and deletion functionality.
- Built a REST API using FastAPI and an interactive frontend using Streamlit.
- Incorporated retrieval evaluation and RAGAS-based generation evaluation.
- Implemented automated testing using Pytest.

---

## 👨‍💻 Author

**[Your Name]**

- GitHub: [@tejas-jadhav](https://github.com/TejasMJ)
- LinkedIn: [Tejas Jadhav](https://www.linkedin.com/in/tejas-m-jadhav/)
