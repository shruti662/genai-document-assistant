# One image for the whole app: the React web interface is built first, then served by FastAPI.
# Runs locally (docker run -p 7860:7860 --env-file .env ...) and on Hugging Face Spaces (free CPU).

# ---- 1. web interface ------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- 2. API ----------------------------------------------------------------
FROM python:3.11-slim

# Tesseract for OCR of scanned pages (English, German; add more tesseract-ocr-<lang> packages here)
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 app
WORKDIR /home/app/code

COPY requirements.txt .
# CPU-only PyTorch: the default wheel bundles CUDA and is several GB larger
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=app app/ app/
COPY --chown=app data/samples/ data/samples/
COPY --chown=app --from=web /web/dist web/dist

USER app
ENV HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    STORAGE_DIR=/home/app/storage \
    LLM_PROVIDER=gemini \
    EMBEDDING_PROVIDER=local \
    VECTOR_STORE=faiss \
    RERANK=false \
    SEED_DIR=/home/app/code/data/samples \
    PORT=7860

# Download the embedding model and the translation fonts at build time, so the first request
# is fast. The reranker (2 GB) is off by default on free CPU hardware; set RERANK=true to use it.
ARG PRELOAD_MODELS=1
RUN [ "$PRELOAD_MODELS" = "0" ] || python -c "from app.config import get_settings; from app.indexing import fonts_dir; \
from app.rag.embeddings import get_embeddings; from app.translate.render import get_fonts; \
s = get_settings(); get_embeddings(s).embed_query('warm up'); [get_fonts(l, fonts_dir(s)) for l in ('de', 'zh', 'ja', 'ko')]"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
