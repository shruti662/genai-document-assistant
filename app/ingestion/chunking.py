"""Chunking: split page-level Documents into overlapping passages.

Why chunk at all?
- An embedding of a whole document blurs many topics into one vector, so
  similarity search becomes imprecise.
- The LLM prompt has limited room; small passages let us send only the
  parts that matter.

`RecursiveCharacterTextSplitter` tries the separators in order (paragraph,
line, sentence, word) and only falls back to the next one when a piece is
still too long, so chunks tend to end at natural boundaries. The overlap
repeats the end of one chunk at the start of the next, so a sentence cut at a
boundary is still complete in one of the two chunks.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",  # keep the full stop with the sentence it ends
        add_start_index=True,  # character offset of the chunk inside its page
    )


def split_documents(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Document]:
    """Split Documents into chunks that keep the parent metadata.

    Each chunk gets two extra metadata fields:
        chunk_index  position of the chunk inside its document (0, 1, 2, ...)
        chunk_id     globally unique id "<doc_id>-<chunk_index>", used as the
                     id in the vector store so a document can be deleted later
    """
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)

    counters: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]
        index = counters.get(doc_id, 0)
        counters[doc_id] = index + 1
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{doc_id}-{index}"
    return chunks
