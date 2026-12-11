# GenAI Document Assistant – RAG-Based Chatbot

Ask questions in natural language about your own documents and get answers that are grounded in the source text, with references to the passages they came from.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI%20API-412991?logo=openai&logoColor=white)
![CI](https://github.com/shruti662/genai-document-assistant/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/status-in%20active%20development-orange)

> **Status:** This repository is in active development. The sections below describe the design and the planned scope; the [roadmap](#roadmap) shows what is done and what is next.

---

## Overview

Finding one answer in long PDFs, reports or internal documentation usually means manual searching and reading. The GenAI Document Assistant applies **Retrieval-Augmented Generation (RAG)** to this problem:

1. Documents are uploaded, split into chunks and converted into vector embeddings.
2. When a user asks a question, the most relevant chunks are retrieved by semantic search.
3. A large language model (LLM) generates an answer **only from the retrieved context** and cites the source passages.

The service is exposed through a **FastAPI** REST API, so it can be used on its own or integrated into other applications.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Upload PDF / TXT / DOCX] --> B[Text extraction]
        B --> C[Chunking<br/>RecursiveCharacterTextSplitter]
        C --> D[Embeddings<br/>OpenAI Embeddings]
        D --> E[(Vector store<br/>FAISS / ChromaDB)]
    end

    subgraph Question answering
        Q[User question] --> R[Retriever<br/>top-k semantic search]
        E --> R
        R --> P[Prompt template<br/>context + question]
        P --> L[LLM<br/>OpenAI API]
        L --> O[Answer + source references]
    end

    API[FastAPI endpoints] --- A
    API --- Q
```

### RAG pipeline

| Stage | What happens | Tools |
|---|---|---|
| Ingestion | Load documents and extract plain text | LangChain document loaders |
| Chunking | Split text into overlapping chunks so context is not cut mid-thought | `RecursiveCharacterTextSplitter` |
| Embedding | Convert each chunk into a dense vector | OpenAI embeddings |
| Indexing | Store vectors with metadata (file name, page) | FAISS (local) or ChromaDB (persistent) |
| Retrieval | Find the top-k chunks most similar to the question | LangChain retriever |
| Generation | Answer from the retrieved context only, citing sources; say "not found" when the context does not contain the answer | OpenAI API, prompt templates |

## Features

- Upload and index PDF, TXT and DOCX documents
- Natural-language question answering over the indexed documents
- Source references (document and page) for every answer
- Grounded prompting: the model is instructed to answer only from retrieved context
- Switchable vector store (FAISS, ChromaDB or Qdrant) through configuration
- REST API with automatic OpenAPI / Swagger documentation
- Configuration through environment variables (`.env`)

## Tech stack

| Area | Technologies |
|---|---|
| Language | Python 3.11 |
| LLM and embeddings | OpenAI API |
| LLM orchestration | LangChain |
| Vector search | FAISS, ChromaDB, Qdrant (switchable) |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Tooling | Git, pytest, ruff, GitHub Actions CI, Docker (planned) |

## Project structure

Layout of the repository (files for answer generation and the API are added next):

```
genai-document-assistant/
├── app/
│   ├── main.py              # FastAPI application and routes
│   ├── config.py            # Settings loaded from environment variables
│   ├── cli.py               # ingest / list / search / delete from the terminal
│   ├── indexing.py          # load -> chunk -> embed -> store for one file
│   ├── ingestion/
│   │   ├── loaders.py       # PDF / TXT / DOCX loading
│   │   └── chunking.py      # Text splitting
│   ├── rag/
│   │   ├── embeddings.py    # Embedding model setup
│   │   ├── vector_store.py  # FAISS / ChromaDB wrapper
│   │   ├── retriever.py     # Top-k semantic retrieval
│   │   └── chain.py         # Prompt template + LLM answer chain
│   └── schemas.py           # Pydantic request / response models
├── data/samples/            # Three self-written sample documents (PDF, MD, TXT)
├── tests/                   # Unit and API tests
├── .env.example
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Python 3.11+
- An OpenAI API key

### Installation

```bash
git clone https://github.com/shruti662/genai-document-assistant.git
cd genai-document-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your OPENAI_API_KEY
```

### Index and search documents (current milestone)

```bash
python -m app.cli ingest data/samples                # load, chunk, embed and store
python -m app.cli list                               # indexed documents and chunk counts
python -m app.cli search "Can I work from abroad?"   # top-k chunks with file, page and similarity
```

Set `VECTOR_STORE=chroma` or `VECTOR_STORE=qdrant` in `.env` to switch backends; nothing else changes. Qdrant runs embedded by default, or against a server via `QDRANT_URL`.

### Run the tests

```bash
pytest          # runs offline: no API key needed, embeddings are faked in tests
ruff check .
```

### Run the API (in progress)

```bash
uvicorn app.main:app --reload
```

Interactive API docs are then available at `http://localhost:8000/docs`.

### Planned API endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload and index one or more documents |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document from the index |
| `POST` | `/ask` | Ask a question; returns the answer and its sources |
| `GET` | `/health` | Health check |

## Roadmap

- [x] Project scope, architecture and RAG pipeline design
- [x] Document ingestion and chunking (PDF, DOCX, TXT, Markdown with file and page metadata)
- [x] Embeddings and FAISS / ChromaDB indexing behind one interface, with a command-line interface
- [ ] Retrieval and grounded answer generation with source references
- [ ] FastAPI endpoints with request validation
- [ ] Tests (pytest) for ingestion, retrieval and API (ingestion, chunking and vector store done)
- [ ] Simple web chat interface
- [ ] Conversation memory for follow-up questions
- [ ] Retrieval and answer quality evaluation
- [ ] Docker setup

## Author

**Shruti Gadilkar** · M.Sc. Computer Science (Complex and Intelligent Software Systems), University of Siegen
GitHub: [@shruti662](https://github.com/shruti662)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
