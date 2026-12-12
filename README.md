# GenAI Document Assistant – RAG-Based Chatbot

Ask questions in natural language about your own documents and get answers that are grounded in the source text, with references to the passages they came from.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI%20API-412991?logo=openai&logoColor=white)
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?logo=googlegemini&logoColor=white)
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
        C --> D[Embeddings<br/>local sentence-transformers or OpenAI]
        D --> E[(Vector store<br/>FAISS / ChromaDB)]
    end

    subgraph Question answering
        Q[User question] --> R[Retriever<br/>top-k semantic search]
        E --> R
        R --> P[Prompt template<br/>context + question]
        P --> L[LLM<br/>Gemini or OpenAI API]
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
| Embedding | Convert each chunk into a dense vector | Local `BAAI/bge-small-en-v1.5` (sentence-transformers) or OpenAI embeddings |
| Indexing | Store vectors with metadata (file name, page) | FAISS (local) or ChromaDB (persistent) |
| Retrieval | Find the top-k chunks most similar to the question | LangChain retriever |
| Generation | Answer from the retrieved context only, citing sources; say "not found" when the context does not contain the answer | Google Gemini or OpenAI API, prompt templates |

## Features

- Upload and index PDF, TXT and DOCX documents
- Natural-language question answering over the indexed documents
- Source references (document and page) for every answer
- Grounded prompting: the model is instructed to answer only from retrieved context, and the API abstains without calling the LLM when no passage is relevant enough
- Follow-up questions are rewritten into standalone questions using the chat history
- Evaluation script for retrieval quality, citations, grounding and abstention
- Switchable vector store (FAISS, ChromaDB or Qdrant) through configuration
- REST API with automatic OpenAPI / Swagger documentation
- Configuration through environment variables (`.env`)

## Tech stack

| Area | Technologies |
|---|---|
| Language | Python 3.11 |
| LLMs | Google Gemini, OpenAI API (switchable with `LLM_PROVIDER`) |
| Embeddings | sentence-transformers (local, free), OpenAI embeddings (switchable with `EMBEDDING_PROVIDER`) |
| LLM orchestration | LangChain |
| Vector search | FAISS, ChromaDB, Qdrant (switchable) |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Tooling | Git, pytest, ruff, GitHub Actions CI, Docker (planned) |

## Project structure

Layout of the repository:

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
│   ├── prompts/             # Prompt templates (answer, question rewrite, judge)
│   ├── rag/
│   │   ├── embeddings.py    # Embedding model setup
│   │   ├── llm.py           # Chat model setup
│   │   ├── vector_store.py  # FAISS / ChromaDB / Qdrant behind one interface
│   │   ├── retriever.py     # Top-k, similarity threshold, optional MMR
│   │   └── chain.py         # Question rewrite -> grounded prompt -> answer + citations
│   └── schemas.py           # Pydantic request / response models
├── evaluation/
│   ├── golden_samples.jsonl # 15 labelled questions for the sample documents
│   ├── metrics.py           # Hit rate, MRR, precision, citation accuracy, ...
│   └── run_eval.py          # Runs the five checks and writes a Markdown report
├── data/samples/            # Three self-written sample documents (PDF, MD, TXT)
├── tests/                   # Unit and API tests (run offline)
├── .github/workflows/ci.yml # Lint + tests on every push
├── .env.example
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Python 3.11 or newer (tested with 3.13)
- A free Google AI Studio API key for Gemini (no credit card needed). OpenAI is supported too, but it is paid.

### Run it for free

By default the project costs nothing to run:

| Part | Default | Cost |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5`, runs locally via sentence-transformers | Free, no limits, works offline after a ~130 MB download on first use |
| Answers | Google Gemini `gemini-3.5-flash-lite` via the free tier | Free within Google's daily and per-minute limits |
| Vector store | Qdrant in embedded mode (local files) | Free |

Get the Gemini key: open [Google AI Studio](https://aistudio.google.com/apikey), sign in with a Google account, click **Create API key**, and paste it into `.env` as `GOOGLE_API_KEY`.

> **Privacy note:** on the Gemini free tier, Google may use prompts and responses to improve its products. Use only public or sample documents, never confidential files. Embeddings run locally, so document text is only sent to Google for the passages used to answer a question.

Google retires older models for new API keys from time to time. If `/query` returns an error saying a model is not found or no longer available, set `CHAT_MODEL` in `.env` to the model the error message suggests.

To switch to OpenAI, set `LLM_PROVIDER=openai` and/or `EMBEDDING_PROVIDER=openai` and add `OPENAI_API_KEY`. Each embedding model keeps its own index folder, so re-ingest your documents after switching embeddings.

### Installation

```bash
git clone https://github.com/shruti662/genai-document-assistant.git
cd genai-document-assistant
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt  # first install takes a few minutes (PyTorch)
cp .env.example .env             # then paste your GOOGLE_API_KEY into .env
```

### Index and search from the command line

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

### Run the API

```bash
uvicorn app.main:app --reload
```

Open the Swagger UI at `http://localhost:8000/docs`, then:

1. `POST /documents` → **Try it out** → upload a text-based PDF → **Execute**. The response shows `document_id`, `pages_processed` and `chunks_indexed`.
2. `POST /query` with
   ```json
   {"question": "What is the main objective and methodology of this document?", "top_k": 5}
   ```
   The response contains the `answer` with [n] citations, `found` (false when the system abstains) and every retrieved passage in `sources` with file, page, similarity and whether the answer cited it.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload and index a PDF, DOCX, TXT or Markdown file |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{document_id}` | Remove a document from the index |
| `POST` | `/query` | Ask a question (optional `document_ids`, `history`); returns answer and sources |
| `GET` | `/health` | Health check and active configuration |

### Evaluate retrieval and answers

```bash
python -m evaluation.run_eval --judge --sleep 7   # --sleep keeps within Gemini free-tier limits
```

Reports chunks indexed, hit rate@k, MRR, precision@k, citation accuracy, grounding and abstention for a labelled question set. See [evaluation/README.md](evaluation/README.md) for evaluating your own PDFs.

## Roadmap

- [x] Project scope, architecture and RAG pipeline design
- [x] Document ingestion and chunking (PDF, DOCX, TXT, Markdown with file and page metadata)
- [x] Embeddings and FAISS / ChromaDB indexing behind one interface, with a command-line interface
- [x] Retrieval and grounded answer generation with source references
- [x] FastAPI endpoints with request validation
- [x] Tests (pytest) for ingestion, retrieval, answering, evaluation and API
- [x] Conversation memory for follow-up questions (question rewriting)
- [x] Retrieval and answer quality evaluation script
- [ ] Evaluation results on the sample set and a real PDF in this README
- [ ] Multi-document comparison mode (per-document retrieval)
- [ ] Simple web chat interface (React + TypeScript)
- [x] Free setup: Gemini free tier + local embeddings, providers switchable in `.env`
- [ ] Docker setup and deployment

## Author

**Shruti Gadilkar** · M.Sc. Computer Science (Complex and Intelligent Software Systems), University of Siegen
GitHub: [@shruti662](https://github.com/shruti662)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
