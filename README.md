# GenAI Document Assistant – Multilingual Document Search, RAG and an AI Agent

Search your documents **in any language**, see the answer highlighted on the PDF page, ask questions with cited sources, **translate PDFs with their layout kept**, or hand a bigger task to an **AI agent** that plans its own steps with these tools. Type a word or a question in Hindi, German or English and find the matching passages in a PDF written in another language, ranked by meaning and not only by exact words. Scanned pages are read with OCR.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-AI%20agent-1C3C3C)
![Multilingual](https://img.shields.io/badge/search-~100%20languages-6f42c1)
![OpenAI](https://img.shields.io/badge/OpenAI%20API-412991?logo=openai&logoColor=white)
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?logo=googlegemini&logoColor=white)
[![Live demo](https://img.shields.io/badge/live%20demo-online-2ea44f)](https://genai-document-assistant-fm1o.onrender.com)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![CI](https://github.com/shruti662/genai-document-assistant/actions/workflows/ci.yml/badge.svg)

**Live demo:** [genai-document-assistant-fm1o.onrender.com](https://genai-document-assistant-fm1o.onrender.com). It runs on a free server, so the first visit after a quiet period takes about a minute to wake up, and uploaded files are deleted on restart. Please upload only public documents. The [roadmap](#roadmap) lists what is built and what comes next.

---

## Overview

Finding one answer in long PDFs, reports or internal documentation usually means manual searching and reading. The GenAI Document Assistant applies **Retrieval-Augmented Generation (RAG)** to this problem:

1. Documents are uploaded, split into chunks and converted into vector embeddings.
2. When a user asks a question, the most relevant chunks are retrieved by semantic search.
3. A large language model (LLM) generates an answer **only from the retrieved context** and cites the source passages.

Search works across languages: **hybrid search** combines keyword matching (BM25, like a smarter Ctrl+F) with a **multilingual embedding model**, and a **cross-encoder reranker** puts the best passages first. See [How search works](#how-search-works).

For tasks with several steps there is a **tool-using agent** built with **LangGraph**. Instead of a fixed pipeline, the LLM decides which tool to call next (list documents, search, read a page, compare documents, translate a PDF), looks at the result and decides again, until it can answer. This is the ReAct pattern. See [How the agent works](#how-the-agent-works).

The service is exposed through a **FastAPI** REST API and a **React + TypeScript web app** with a PDF viewer: search in any language, see the matching sentences highlighted on the page, ask questions with clickable sources, and translate a PDF and download it.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Upload PDF / TXT / DOCX] --> B[Text extraction<br/>OCR for scanned pages]
        B --> C[Chunking<br/>RecursiveCharacterTextSplitter]
        C --> D[Embeddings<br/>local multilingual-e5, Gemini or OpenAI]
        D --> E[(Vector store<br/>FAISS / ChromaDB / Qdrant)]
    end

    subgraph Search
        Q[Query or question<br/>any language] --> K[Keyword search<br/>BM25]
        Q --> V[Vector search<br/>multilingual-e5]
        E --> V
        K --> F[Rank fusion<br/>RRF]
        V --> F
        F --> X[Reranker<br/>bge-reranker-v2-m3]
    end

    subgraph Question answering
        X --> R[Top-k passages]
        R --> P[Prompt template<br/>context + question]
        P --> L[LLM<br/>Gemini by default, or OpenAI]
        L --> O[Answer + source references]
    end

    API[FastAPI endpoints] --- A
    API --- Q
```

### RAG pipeline

| Step | What happens | Tools |
|---|---|---|
| 1. Read | Take the text out of each file, page by page. Scanned pages, which have no text, are read with OCR. | pypdf, docx2txt (LangChain loaders), Tesseract |
| 2. Split | Cut the text into pieces of about 1,000 characters that overlap a little, so a sentence is never lost at a cut. | LangChain `RecursiveCharacterTextSplitter` |
| 3. Embed | Turn each piece into a list of numbers that captures its meaning. Pieces with the same meaning get similar numbers in about 100 languages. | `intfloat/multilingual-e5-small`, run locally (default), or the Gemini or OpenAI embeddings API |
| 4. Store | Save the numbers with the file name and page, plus the plain text for keyword search. | FAISS, ChromaDB or Qdrant (set with `VECTOR_STORE`) |
| 5. Search | Find pieces by exact words (BM25) and by meaning, merge both lists, then re-score the best ones. | Own BM25 and rank fusion (RRF) code, `bge-reranker-v2-m3` cross-encoder (optional) |
| 6. Answer | If no piece is relevant enough, reply "I could not find this in the documents" without asking the LLM. Otherwise the LLM answers **only** from the numbered pieces and cites them as [1], [2]. File names and pages come from the code, not from the LLM, and citation numbers are checked. | Google Gemini (default, free tier) or OpenAI (set with `LLM_PROVIDER`), prompt files in `app/prompts/` |

## Features

- Web app (React, TypeScript, pdf.js): drag-and-drop upload, search, answers with clickable sources, highlighted hits on the PDF page, translation preview and download
- Upload and index PDF, TXT and DOCX documents
- Cross-lingual search: query in one language, find passages in another (about 100 languages)
- Four search modes to compare: `exact` (Ctrl+F), `keyword` (BM25), `vector` (meaning) and `hybrid` (both, fused), plus optional cross-encoder reranking
- Language-independent keyword search, including scripts written without spaces (Chinese, Japanese, Thai)
- OCR for scanned PDF pages (Tesseract, about 100 languages), so scans are searchable and highlightable too
- Translate an English PDF into another language and download it with the layout kept: same pages, images, colours, lines and boxes; only the text changes
- Search hits are located on the PDF page: passage and matched words come back as boxes (for a viewer) and as a highlighted page preview
- AI agent (LangGraph, ReAct loop with tool calling): give it a task such as "compare these two policies and give me the first one in German"; it chooses and chains its own tools, shows every step in the UI, cites sources, and remembers the conversation
- Multi-document comparison: the agent's `compare_documents` tool searches each document separately and lines the results up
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
| Embeddings | sentence-transformers with multilingual-e5 (local, free), Gemini or OpenAI embeddings APIs (switchable with `EMBEDDING_PROVIDER`) |
| Search | BM25, Reciprocal Rank Fusion, cross-encoder reranking (`BAAI/bge-reranker-v2-m3`) |
| LLM orchestration | LangChain |
| AI agent | LangGraph (state graph, tool calling, checkpointer memory) |
| Vector search | FAISS, ChromaDB, Qdrant (switchable) |
| PDF processing | pypdf (text), pdfplumber (word positions), pypdfium2 (page rendering), Tesseract via pytesseract (OCR), reportlab + fontTools + Noto Sans fonts (writing translated pages) |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Web app | React 19, TypeScript, Vite, pdf.js, Vitest |
| Tooling | Git, pytest, ruff, GitHub Actions CI, Docker, Render (free hosting) |

## Project structure

Layout of the repository:

```
genai-document-assistant/
├── app/
│   ├── main.py              # FastAPI application and routes
│   ├── config.py            # Settings loaded from environment variables
│   ├── cli.py               # ingest / list / search / delete from the terminal
│   ├── indexing.py          # load -> chunk -> embed -> store for one file
│   ├── highlight.py         # locate hits on the PDF page, render highlighted previews
│   ├── agent/
│   │   ├── tools.py         # the agent's tools and the source ids (S1, S2, ...)
│   │   └── graph.py         # LangGraph ReAct loop: agent node <-> tool node, step limit, memory
│   ├── translate/
│   │   ├── layout.py        # text blocks with position, size, weight and colour
│   │   ├── translator.py    # batched LLM translation (JSON in, JSON out)
│   │   ├── render.py        # remove the original text, draw the translation in place
│   │   └── pipeline.py      # PDF in -> translated PDF out, with a report
│   ├── ingestion/
│   │   ├── loaders.py       # PDF / TXT / DOCX loading
│   │   ├── ocr.py           # Tesseract OCR for scanned pages, with word boxes
│   │   └── chunking.py      # Text splitting
│   ├── prompts/             # Prompt templates (answer, question rewrite, judge, agent)
│   ├── rag/
│   │   ├── embeddings.py    # Embedding model setup
│   │   ├── llm.py           # Chat model setup
│   │   ├── vector_store.py  # FAISS / ChromaDB / Qdrant behind one interface
│   │   ├── retriever.py     # Search modes, similarity threshold, fusion, reranking, MMR
│   │   └── chain.py         # Question rewrite -> grounded prompt -> answer + citations
│   ├── search/
│   │   ├── text.py          # Unicode tokenizer for any language
│   │   ├── keyword.py       # BM25 and exact (Ctrl+F) matching
│   │   ├── fusion.py        # Reciprocal Rank Fusion
│   │   └── rerank.py        # Multilingual cross-encoder reranker
│   └── schemas.py           # Pydantic request / response models
├── evaluation/
│   ├── golden_samples.jsonl # 15 labelled questions for the sample documents
│   ├── metrics.py           # Hit rate, MRR, precision, citation accuracy, ...
│   ├── run_eval.py          # Runs the five checks and writes a Markdown report
│   └── benchmark_xlingual.py # Cross-lingual search benchmark on XQuAD
├── data/samples/            # Three self-written sample documents (PDF, MD, TXT)
├── data/scanned/            # A self-written, scanned German PDF for trying OCR
├── tests/                   # Unit and API tests (run offline)
├── web/                     # React + TypeScript web app (Vite, pdf.js)
│   └── src/
│       ├── App.tsx          # Layout: documents | search, ask, agent, translate | PDF viewer
│       ├── api.ts           # Typed client for the API
│       └── components/      # Library, SearchPanel, AskPanel, AgentPanel, TranslatePanel, PdfViewer
├── Dockerfile               # Builds the web app and the API into one image
├── Dockerfile.demo          # Slim image for the free 512 MB demo server
├── render.yaml              # Render Blueprint for the public demo
├── .github/workflows/ci.yml # Lint, tests and web build on every push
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
| Embeddings | `intfloat/multilingual-e5-small`, runs locally via sentence-transformers | Free, no limits, works offline after a ~470 MB download on first use |
| Reranker | `BAAI/bge-reranker-v2-m3`, runs locally | Free, ~2.2 GB download on first use; set `RERANK=false` to skip it |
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
python -m app.cli search "Can I work from abroad?"   # hybrid search + reranking (defaults)
python -m app.cli search "Arbeiten im Ausland"       # German query, English documents
python -m app.cli search "abroad" --mode exact       # plain Ctrl+F, for comparison
python -m app.cli search "MFA" --mode keyword --no-rerank
python -m app.cli search "abroad" --preview previews  # save highlighted page images of PDF hits
python -m app.cli translate data/samples/remote_work_policy.pdf --to de   # -> translated/remote_work_policy.de.pdf
```

Set `VECTOR_STORE=chroma` or `VECTOR_STORE=qdrant` in `.env` to switch backends; nothing else changes. Qdrant runs embedded by default, or against a server via `QDRANT_URL`.

### Run the tests

```bash
pytest          # runs offline: no API key needed, embeddings are faked in tests
ruff check .
```

### Run the web app

The web app needs Node.js 20 or newer (`brew install node` on a Mac). Run the API and the web app in two terminals:

```bash
uvicorn app.main:app --reload            # terminal 1: the API on port 8000
cd web && npm install && npm run dev     # terminal 2: the web app on http://localhost:5173
```

For a single server, build the web app once with `cd web && npm run build`. FastAPI then serves it at `http://localhost:8000`.

### Run with Docker

```bash
docker build -t genai-document-assistant .
docker run -p 7860:7860 -e GOOGLE_API_KEY=your-key genai-document-assistant
```

Open `http://localhost:7860`. The image contains the web app, the API, Tesseract and the embedding model. The sample documents are indexed on first start (`SEED_DIR`), and the reranker is off by default to keep it fast on small CPUs (`-e RERANK=true` turns it on).

### Deploy a free public demo

The demo runs on [Render](https://render.com)'s free tier (512 MB RAM, no credit card; it sleeps after 15 minutes without visitors and takes about a minute to wake up). The full image does not fit in 512 MB, because PyTorch and the local models alone need more. [Dockerfile.demo](Dockerfile.demo) therefore builds a slim image with [requirements-demo.txt](requirements-demo.txt): the same app, but embeddings come from the Gemini API (`EMBEDDING_PROVIDER=gemini`, `gemini-embedding-001`, free tier) and the reranker is off. Measured locally, the slim app peaks at about 220 MB while indexing, searching, translating and running OCR.

1. Sign in to Render with GitHub, open **New → Blueprint**, and pick this repository. Render reads [render.yaml](render.yaml).
2. Paste your Gemini key when Render asks for `GOOGLE_API_KEY`, then click **Apply**.

Render builds the image (about 10 minutes the first time) and deploys it again after every push to `main` once CI passes. The sample documents are indexed on first start.

> Uploaded files on the demo are public and temporary: the free server has no persistent disk, so everything resets when it restarts.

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
| `POST` | `/search` | Find passages in any language (`mode`: exact, keyword, vector, hybrid; `rerank`); PDF hits include highlight boxes and a `preview_url`; no LLM call |
| `GET` | `/documents/{document_id}/pages/{page}/preview` | The page as PNG, with a hit (`chunk_id`, `terms`) highlighted |
| `GET` | `/documents/{document_id}/file` | Download the original file |
| `POST` | `/translate?target=de` | Upload a PDF and download it translated, layout kept (report in the `X-Translation-Report` header) |
| `GET` | `/documents/{document_id}/translation?target=de` | An indexed PDF, translated (cached after the first time) |
| `POST` | `/query` | Ask a question (optional `document_ids`, `history`); returns answer and sources |
| `POST` | `/agent` | Give the agent a task (optional `conversation_id` to continue); returns answer, tool steps, sources and download links |
| `GET` | `/health` | Health check and active configuration |

### Evaluate retrieval and answers

```bash
python -m evaluation.run_eval --judge --sleep 7   # --sleep keeps within Gemini free-tier limits
```

Reports chunks indexed, hit rate@k, MRR, precision@k, citation accuracy, grounding and abstention for a labelled question set. See [evaluation/README.md](evaluation/README.md) for evaluating your own PDFs.

### Benchmark cross-lingual search

```bash
python -m evaluation.benchmark_xlingual --no-rerank
```

Compares Ctrl+F, BM25, vector, hybrid and hybrid + reranker on [XQuAD](https://github.com/google-deepmind/xquad) (the same 1190 questions in 11 languages, public data), reporting Recall@1, Recall@5 and MRR@10 per query language. See [evaluation/README.md](evaluation/README.md#cross-lingual-search-benchmark) for details and caveats.

#### Results

240 English Wikipedia paragraphs, the same 200 questions (fixed sample) asked in six languages, `multilingual-e5-small`, no reranker, run on a MacBook Air. **Recall@1** = the right paragraph is ranked first.

| Question language | Ctrl+F | Keyword (BM25) | Vector | Hybrid v1: equal weights | Hybrid v2: coverage-weighted | **Hybrid v3 (default)** |
| --- | --- | --- | --- | --- | --- | --- |
| English | 0.00 | 0.91 | 0.94 | 0.95 | 0.95 | **0.95** |
| German | 0.00 | 0.39 | 0.84 | 0.66 | 0.70 | **0.84** |
| Spanish | 0.00 | 0.22 | 0.91 | 0.65 | 0.66 | **0.88** |
| Hindi | 0.00 | 0.10 | 0.81 | 0.81 | 0.82 | **0.81** |
| Arabic | 0.00 | 0.07 | 0.71 | 0.71 | 0.71 | **0.71** |
| Chinese | 0.00 | 0.12 | 0.72 | 0.74 | 0.74 | **0.72** |

Recall@5 for vector search is 0.92 to 1.00 in every language. Search takes 5 to 8 ms per query.

What the numbers show:
- **Ctrl+F finds nothing** when you type a question, and keyword search collapses as soon as the question is in another language (0.91 in English, 0.10 in Hindi).
- **The multilingual model closes most of that gap**: 0.71 to 0.94 in every language.
- **Equal-weight hybrid search (v1) hurt German and Spanish** (0.84 to 0.66, 0.91 to 0.65). Those languages share names and some words with English, so BM25 pushed paragraphs that only share a name above the right answer.
- **v2 weighted the keyword ranking by query-term coverage**: the share of the question's words that exist in the documents at all (about 0.96 for English questions, 0.25 for German, 0.02 for Hindi). It only helped a little (German 0.70). In Reciprocal Rank Fusion, neighbouring ranks differ by tiny amounts (1/61 vs 1/62), so even a weight of 0.25 lets BM25 flip close calls.
- **v3 (current default)** ignores the keyword ranking when fewer than half of the question's words occur in the documents. A question like that is almost certainly in another language. Every English XQuAD question has coverage of at least 0.6, so English keeps the keyword boost. No language detection is needed.
- **Result:** v3 fixes German (0.66 back to 0.84, equal to vector) and most of Spanish (0.65 to 0.88, vector 0.91). It keeps the small English gain (0.95 vs 0.94) and matches vector for Hindi, Arabic and Chinese. On this benchmark, hybrid is now never clearly worse than vector. Its advantage on cross-language questions is zero, which is expected: keywords can't match across languages. Keywords help most with names, codes and exact numbers in same-language search.
- **Caveats:** a difference of 0.03 is 6 of 200 questions, close to noise. The 50% threshold was chosen from the coverage distribution without looking at which answers were right, but it is evaluated on the same benchmark, so a held-out check would be the next step.

## How search works

Plain Ctrl+F only finds the exact characters you type. It misses "vacation" when the document says "annual leave", and it can't find "Urlaub" (German) in an English document. This project combines two complementary methods and then double-checks the result:

1. **Keyword search with BM25** ([app/search/keyword.py](app/search/keyword.py)). Every chunk is scored by how many query words it contains, weighting rare words (like "GDPR" or "Article 17") higher than common ones and not rewarding long chunks just for being long. It is very good at names, numbers and codes. The tokenizer works on Unicode categories, so it handles any script. For Chinese, Japanese and Thai, which have no spaces between words, it indexes overlapping character pairs.
2. **Vector search with a multilingual embedding model** ([app/rag/embeddings.py](app/rag/embeddings.py)). `multilingual-e5` was trained on text in about 100 languages, so sentences with the same meaning get similar vectors whatever their language. This finds synonyms, paraphrases and translations, which keyword search can't.
3. **Reciprocal Rank Fusion** ([app/search/fusion.py](app/search/fusion.py)). The two ranked lists are merged by rank rather than by raw score (BM25 and cosine scores are on different scales): `score = Σ 1 / (60 + rank)`. A passage ranked high by both methods wins.
4. **Cross-encoder reranking** ([app/search/rerank.py](app/search/rerank.py)). The top 20 candidates are re-scored by `bge-reranker-v2-m3`, which reads the query and the passage *together*. That is more accurate than comparing two separate vectors, but too slow to run over every chunk, so it only sees the shortlist.

**Showing the hit on the page** ([app/highlight.py](app/highlight.py)). For PDF hits, pdfplumber lists every word on the page with its bounding box. The hit's text is aligned to those words with `difflib.SequenceMatcher`, which tolerates small differences between the text extractors. A chunk can be a whole page, so highlighting all of it would not point at the answer. The passage is therefore split into sentences, each sentence is scored against the query with the same multilingual embedding model, and the best one to three sentences get the strong highlight. Because the scoring is multilingual, a German question pinpoints the right English sentence too. The rest of the passage is shaded faintly, and query words that matched literally get their own boxes. `/search` returns the boxes in PDF points together with a `preview_url` that renders the page as PNG with the highlights:

![Search hit highlighted on its PDF page](docs/images/highlight-example.png)

**Scanned pages (OCR)** ([app/ingestion/ocr.py](app/ingestion/ocr.py)). A scanned page is a picture with no text layer. When a PDF page has (almost) no extractable text, it is rendered at 300 DPI and read by Tesseract in the languages set in `OCR_LANGUAGES` (for example `eng+deu`). Words with very low confidence are dropped, and the text is rebuilt line by line. Each word's position is converted back to PDF coordinates and saved, so hits on scanned pages are highlighted exactly like hits on digital pages. Try it with the scanned German sample:

```bash
brew install tesseract tesseract-lang          # once, on a Mac
python -m app.cli ingest data/scanned --ocr-lang deu
python -m app.cli search "How much does the hotel cost per night?" --preview previews
```

**Translating a PDF with its layout kept** ([app/translate/](app/translate/)). The goal is a document that looks like the original, only in another language.

1. **Find the text blocks.** pdfplumber gives every word with its position, font, size and colour. Words become lines, and lines become blocks (paragraphs, headings, list items, table cells): a new block starts at a larger gap, a change of font size, a new column, a list number, or a hard line break (the next line's first word would have fit on the line before).
2. **Translate the blocks.** They are sent to the LLM in batches as a JSON array, together with the rules (keep numbers, names and list numbering, use the register of an official document, same number of items back). Batching keeps the terminology consistent and stays within the Gemini free tier. If a reply is not a valid array of the right length, that batch is retried one block at a time, so a paragraph can never end up in the wrong place.
3. **Remove the original text.** pypdf rewrites each page's content streams (and its form XObjects) without the text objects (`BT ... ET`). Images, vector graphics, lines, boxes, links and the page size are not touched.
4. **Draw the translation in place.** reportlab draws each block at its original position with the original size, weight and colour, in Noto Sans, or Noto Sans SC / JP / KR for Chinese, Japanese and Korean (all SIL Open Font License, downloaded once and embedded as subsets, so every PDF viewer shows the same text). The CJK fonts are variable fonts; fontTools cuts a Regular and a Bold instance from them. Chinese and Japanese lines break between characters but never inside an English word or before closing punctuation. Translations are often longer than the English text: a one-line block can grow to the right up to the next box edge, column or the page margin, and a taller paragraph pushes the blocks below it down, keeping their gaps. If the page then runs past the bottom, the whole page is scaled down evenly (never below 60%), so headings and body text stay in proportion. The report says how many pages were shrunk or still overflow.

Current limits, stated honestly: scanned pages are left untranslated; right-to-left and Indic scripts (Arabic, Hebrew, Hindi, ...) are refused with a clear message because they need text shaping that reportlab can't do; complex tables and text on top of images may need a manual check.

In `vector` and `hybrid` mode, if no passage passes `MIN_SIMILARITY` the search returns nothing, so `/query` answers "not found" instead of guessing.

> **Tuning note:** e5 models give high cosine scores to almost everything (often 0.7 to 0.9), so `MIN_SIMILARITY` needs a higher value than with other models. Measure it with the evaluation script instead of guessing.

## How the agent works

The **Ask** tab is a fixed pipeline: search once, then answer. The **Agent** tab lets the LLM run the process itself. Code: [app/agent/](app/agent/).

```mermaid
flowchart LR
    S([User task]) --> A[Agent node<br/>LLM with tool schemas]
    A -- "calls tools" --> T[Tool node<br/>runs the tools]
    T -- "results with source ids" --> A
    A -- "final answer" --> E([Answer + sources + steps])
```

1. **Tools** ([app/agent/tools.py](app/agent/tools.py)). Five Python functions with typed arguments and docstrings: `list_documents`, `search_documents` (the hybrid multilingual search above), `read_page`, `compare_documents` (one search per document) and `translate_document` (a download link for the translated PDF). LangChain turns each function into a JSON schema, and the model sees the schemas through the provider's native **tool calling** (Gemini function calling or OpenAI tools).
2. **ReAct loop** ([app/agent/graph.py](app/agent/graph.py)). A LangGraph `StateGraph` with two nodes. The *agent* node sends the conversation to the LLM, which either requests tools or writes the answer. A conditional edge sends tool requests to the *tool* node (LangGraph's `ToolNode`), whose results are appended to the conversation, and the loop goes back to the agent. Reason, act, observe, repeat.
3. **Guard rails.** At most `AGENT_MAX_STEPS` (default 6) tool rounds per request. After that the model is called with `tool_choice="none"` and has to answer with what it has. This caps cost and free-tier usage and prevents endless loops. Tool errors (for example a wrong argument) are returned to the model as a message, so it can correct itself instead of crashing.
4. **Grounding.** Every passage a tool returns gets a source id (`[S1]`, `[S2]`, ...). The prompt ([app/prompts/agent_system.md](app/prompts/agent_system.md)) requires every fact to be cited with these ids. The API builds the source list from the tool results, never from the model's text, and reports ids the model invented.
5. **Memory.** A LangGraph checkpointer stores each conversation under its `conversation_id`, so follow-up questions work. Only the last four user turns go to the model, which keeps prompts small. Conversations are kept in memory, so they are lost when the server restarts.
6. **Transparency.** `/agent` returns every step (the model's short reasoning, the tool, its arguments and a shortened result), and the web app shows them under "How the agent worked".

Tests ([tests/test_agent.py](tests/test_agent.py)) run the real graph offline with a scripted model, covering tool choice, citations, the step limit, memory and tool errors.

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
- [x] Multi-document comparison (per-document retrieval, as an agent tool)
- [x] AI agent with LangGraph: tool calling, ReAct loop, step limit, conversation memory, steps shown in the UI
- [x] Web interface (React + TypeScript) with a PDF viewer
- [x] Free setup: Gemini free tier + local embeddings, providers switchable in `.env`
- [x] Docker image and free deployment setup (Render)

**Multilingual document toolkit**

- [x] Phase 1a: cross-lingual hybrid search (BM25 + multilingual embeddings + RRF + cross-encoder reranking), `/search` endpoint
- [x] Phase 1b: benchmark on public data: Ctrl+F vs BM25 vs vector vs hybrid vs hybrid + reranker, recall@k and MRR, same-language and cross-language queries
- [x] Phase 1c: highlight the matching words at their exact position on the PDF page
- [x] Phase 2: OCR for scanned pages (Tesseract, about 100 languages)
- [x] Phase 3: translate English PDFs into other languages and download them with the layout kept (Latin, Cyrillic, Greek and CJK scripts)
- [x] Phase 4: web UI with a PDF viewer and a free public demo
- [ ] Next: translation from any language to any language, right-to-left and Indic scripts, scanned pages, simple PDF editing

## Author

**Shruti Gadilkar** · M.Sc. Computer Science (Complex and Intelligent Software Systems), University of Siegen
GitHub: [@shruti662](https://github.com/shruti662)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
