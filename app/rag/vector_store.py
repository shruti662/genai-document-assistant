"""Vector store wrapper: one interface over FAISS, ChromaDB and Qdrant.

The rest of the application only talks to `DocumentIndex`, so switching
between backends is a single setting (`VECTOR_STORE`).

- FAISS keeps the vectors in memory and is saved to disk explicitly.
  Very fast, ideal for prototypes and benchmarks.
- ChromaDB is an embedded database that persists vectors, text and metadata
  automatically and supports metadata filters natively.
- Qdrant is a vector database built for production: payload (metadata)
  filtering, horizontal scaling and a server mode. Here it runs embedded
  (local files) by default, or against a server when QDRANT_URL is set.

Next to the vectors we keep two small JSON files:
- manifest.json  one entry per document (name, type, pages, chunk ids). It lets
                 us list and delete documents the same way for every backend and
                 skip files that are already indexed.
- chunks.json    the text and metadata of every chunk, which keyword search
                 (BM25 and exact Ctrl+F matching, see app/search/) needs because
                 it works on words, not vectors.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

Backend = Literal["faiss", "chroma", "qdrant"]
COLLECTION_NAME = "documents"
_QDRANT_NAMESPACE = uuid.UUID("6f1c2b0e-8f1d-4f7a-9d55-0c3c2d7f9a10")


def _qdrant_id(chunk_id: str) -> str:
    # Qdrant point ids must be UUIDs or integers, so derive a stable UUID.
    return str(uuid.uuid5(_QDRANT_NAMESPACE, chunk_id))


class DocumentIndex:
    def __init__(
        self,
        embeddings: Embeddings,
        backend: Backend,
        storage_dir: str | Path,
        qdrant_url: str | None = None,
    ):
        self.embeddings = embeddings
        self.backend = backend
        self.qdrant_url = qdrant_url
        self._qdrant_client = None
        self.path = Path(storage_dir) / backend
        self.path.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.path / "manifest.json"
        self.manifest: dict[str, dict] = (
            json.loads(self._manifest_path.read_text()) if self._manifest_path.exists() else {}
        )
        self._chunks_path = self.path / "chunks.json"
        self.chunks: dict[str, dict] = (
            json.loads(self._chunks_path.read_text(encoding="utf-8"))
            if self._chunks_path.exists()
            else {}
        )
        self._keyword_index = None  # built lazily, reset whenever chunks change
        self._store: VectorStore | None = self._open_store()

    # ------------------------------------------------------------------ setup
    def _open_store(self) -> VectorStore | None:
        if self.backend == "chroma":
            from langchain_chroma import Chroma

            return Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=str(self.path / "chroma"),
                collection_metadata={"hnsw:space": "cosine"},
            )
        if self.backend == "faiss":
            from langchain_community.vectorstores import FAISS

            faiss_dir = self.path / "faiss"
            if (faiss_dir / "index.faiss").exists():
                # The pickle file was written by this application, so loading it is safe.
                return FAISS.load_local(
                    str(faiss_dir),
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                    normalize_L2=True,
                )
            return None  # FAISS needs at least one vector to create an index
        if self.backend == "qdrant":
            from qdrant_client import QdrantClient

            self._qdrant_client = (
                QdrantClient(url=self.qdrant_url)
                if self.qdrant_url
                else QdrantClient(path=str(self.path / "qdrant"))
            )
            if self._qdrant_client.collection_exists(COLLECTION_NAME):
                return self._qdrant_store()
            return None  # the collection is created on first insert (needs vector size)
        raise ValueError(f"Unknown vector store backend: {self.backend}")

    def _qdrant_store(self) -> VectorStore:
        from langchain_qdrant import QdrantVectorStore

        return QdrantVectorStore(
            client=self._qdrant_client, collection_name=COLLECTION_NAME, embedding=self.embeddings
        )

    def _create_qdrant_collection(self) -> None:
        from qdrant_client import models

        size = len(self.embeddings.embed_query("dimension probe"))
        self._qdrant_client.create_collection(
            COLLECTION_NAME,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
        self._store = self._qdrant_store()

    def _store_ids(self, chunk_ids: list[str]) -> list[str]:
        return [_qdrant_id(c) for c in chunk_ids] if self.backend == "qdrant" else chunk_ids

    def close(self) -> None:
        """Release file locks (Qdrant embedded mode allows one open client per folder)."""
        if self._qdrant_client is not None:
            self._qdrant_client.close()
            self._qdrant_client = None

    def _save(self) -> None:
        if self.backend == "faiss" and self._store is not None:
            self._store.save_local(str(self.path / "faiss"))
        self._manifest_path.write_text(json.dumps(self.manifest, indent=2))
        self._chunks_path.write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        self._keyword_index = None

    # ---------------------------------------------------------------- writing
    def add_chunks(self, chunks: list[Document]) -> dict[str, int]:
        """Embed and store chunks. Documents already in the index are skipped.

        Returns {doc_id: number_of_chunks_added} for the documents that were new.
        """
        new_chunks = [c for c in chunks if c.metadata["doc_id"] not in self.manifest]
        if not new_chunks:
            return {}

        ids = self._store_ids([c.metadata["chunk_id"] for c in new_chunks])
        to_store = [_drop_none_metadata(c) for c in new_chunks]

        if self._store is None and self.backend == "qdrant":
            self._create_qdrant_collection()
        if self._store is None:  # first FAISS insert creates the index
            from langchain_community.vectorstores import FAISS

            self._store = FAISS.from_documents(
                to_store, self.embeddings, ids=ids, normalize_L2=True
            )
        else:
            self._store.add_documents(to_store, ids=ids)

        added: dict[str, int] = {}
        for chunk in new_chunks:
            md = chunk.metadata
            entry = self.manifest.setdefault(
                md["doc_id"],
                {
                    "source": md["source"],
                    "file_type": md.get("file_type"),
                    "pages": [],
                    "chunk_ids": [],
                },
            )
            entry["chunk_ids"].append(md["chunk_id"])
            self.chunks[md["chunk_id"]] = {"text": chunk.page_content, "metadata": dict(md)}
            if md.get("page") is not None and md["page"] not in entry["pages"]:
                entry["pages"].append(md["page"])
            added[md["doc_id"]] = added.get(md["doc_id"], 0) + 1
        self._save()
        return added

    def delete_document(self, doc_id: str) -> bool:
        entry = self.manifest.get(doc_id)
        if entry is None:
            return False
        if self._store is not None:
            self._store.delete(ids=self._store_ids(entry["chunk_ids"]))
        for chunk_id in entry["chunk_ids"]:
            self.chunks.pop(chunk_id, None)
        del self.manifest[doc_id]
        self._save()
        return True

    # ---------------------------------------------------------------- reading
    def list_documents(self) -> list[dict]:
        return [
            {
                "doc_id": doc_id,
                "source": e["source"],
                "file_type": e["file_type"],
                "pages": len(e["pages"]) or None,
                "chunks": len(e["chunk_ids"]),
            }
            for doc_id, e in self.manifest.items()
        ]

    def chunk_texts(self, doc_ids: list[str] | None = None) -> dict[str, str]:
        """chunk_id -> text, optionally only for some documents."""
        allowed = self.chunk_ids_for(doc_ids)
        return {
            cid: c["text"] for cid, c in self.chunks.items() if allowed is None or cid in allowed
        }

    def chunk_ids_for(self, doc_ids: list[str] | None) -> set[str] | None:
        """The chunk ids of the given documents, or None for "all documents"."""
        if not doc_ids:
            return None
        return {cid for d in doc_ids for cid in self.manifest.get(d, {}).get("chunk_ids", [])}

    def get_chunk(self, chunk_id: str) -> Document:
        c = self.chunks[chunk_id]
        return _restore_metadata(Document(page_content=c["text"], metadata=dict(c["metadata"])))

    def keyword_index(self):
        """BM25 index over all chunks, built on first use and cached until chunks change."""
        if self._keyword_index is None:
            from app.search.keyword import BM25Index

            self._keyword_index = BM25Index(self.chunk_texts())
        return self._keyword_index

    def search(
        self, query: str, k: int = 4, doc_ids: list[str] | None = None
    ) -> list[tuple[Document, float]]:
        """Return the k chunks most similar to the query with their cosine similarity.

        `doc_ids` restricts the search to specific documents, which is what
        later enables questions such as "compare document A and document B".
        """
        if self._store is None or not self.manifest:
            return []
        kwargs: dict = {}
        if doc_ids:
            allowed = set(doc_ids)
            if self.backend == "chroma":
                kwargs["filter"] = {"doc_id": {"$in": list(allowed)}}
            elif self.backend == "qdrant":
                from qdrant_client import models

                kwargs["filter"] = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.doc_id", match=models.MatchAny(any=list(allowed))
                        )
                    ]
                )
            else:
                kwargs["filter"] = lambda md: md.get("doc_id") in allowed
                kwargs["fetch_k"] = max(50, k * 10)  # FAISS filters after fetching
        results = self._store.similarity_search_with_score(query, k=k, **kwargs)
        return [
            (_restore_metadata(doc), round(self._to_cosine(float(dist)), 4))
            for doc, dist in results
        ]

    def _to_cosine(self, distance: float) -> float:
        """Convert each backend's raw distance into cosine similarity (1 = same direction).

        - Qdrant (cosine distance configured) already returns cosine similarity
        - ChromaDB (cosine space) returns cosine distance d  ->  similarity = 1 - d
        - FAISS on L2-normalised vectors returns squared L2 distance d^2, and for
          unit vectors d^2 = 2 - 2*cos  ->  similarity = 1 - d^2 / 2
        """
        if self.backend == "qdrant":
            return distance
        if self.backend == "chroma":
            return 1.0 - distance
        return 1.0 - distance / 2.0

    @property
    def store(self) -> VectorStore | None:
        """The underlying LangChain vector store (used for retrievers in week 2)."""
        return self._store


def _drop_none_metadata(doc: Document) -> Document:
    # ChromaDB only accepts str/int/float/bool metadata values.
    md = {k: v for k, v in doc.metadata.items() if v is not None}
    return Document(page_content=doc.page_content, metadata=md)


def _restore_metadata(doc: Document) -> Document:
    doc.metadata.setdefault("page", None)
    return doc
