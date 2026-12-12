"""Question answering: retrieve -> grounded prompt -> LLM -> answer with sources.

Hallucination controls, in the order they act:
1. Retrieval gate: if no chunk passes MIN_SIMILARITY, return NOT_FOUND
   without calling the LLM at all.
2. Grounded prompt (app/prompts/answer_system.md): only use the numbered
   passages, cite every sentence, say NOT_FOUND otherwise.
3. Sources are built by this code from the retrieved chunks' metadata, so the
   model cannot invent a file name or page. Citation numbers the model writes
   are checked against the passages that actually exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.rag.retriever import RetrievedChunk, SearchMode, retrieve
from app.rag.vector_store import DocumentIndex
from app.search.rerank import Reranker

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
NOT_FOUND = "I could not find this in the documents."
CITATION_RE = re.compile(r"\[(\d+)\]")


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


@dataclass
class AnswerResult:
    question: str
    answer: str
    found: bool
    chunks: list[RetrievedChunk]
    cited: list[int] = field(default_factory=list)  # 1-based passage numbers cited
    search_query: str | None = None  # the standalone question used for retrieval
    invalid_citations: list[int] = field(default_factory=list)


def message_text(message) -> str:
    """Return only the text of a chat model reply.

    Most providers return a plain string, but some (e.g. newer Gemini models)
    return a list of content blocks such as
    [{"type": "text", "text": "..."}, {"type": "thinking", ...}] with extra
    metadata. Only the "text" blocks belong in the answer.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{i}] ({c.label})\n{c.document.page_content}" for i, c in enumerate(chunks, start=1)
    )


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{turn['role']}: {turn['content']}" for turn in history)


def rewrite_question(llm: BaseChatModel, question: str, history: list[dict]) -> str:
    prompt = load_prompt("rewrite_question.md").format(
        history=format_history(history), question=question
    )
    return message_text(llm.invoke([HumanMessage(prompt)])) or question


def extract_citations(answer: str, n_passages: int) -> tuple[list[int], list[int]]:
    numbers = sorted({int(n) for n in CITATION_RE.findall(answer)})
    valid = [n for n in numbers if 1 <= n <= n_passages]
    invalid = [n for n in numbers if n not in valid]
    return valid, invalid


def answer_question(
    question: str,
    index: DocumentIndex,
    llm: BaseChatModel,
    *,
    k: int = 4,
    min_similarity: float = 0.2,
    doc_ids: list[str] | None = None,
    history: list[dict] | None = None,
    use_mmr: bool = False,
    mode: SearchMode = "vector",
    reranker: Reranker | None = None,
    candidates: int = 20,
    keyword_weight: float | None = None,
) -> AnswerResult:
    search_query = rewrite_question(llm, question, history) if history else question
    chunks = retrieve(
        index,
        search_query,
        k=k,
        min_similarity=min_similarity,
        doc_ids=doc_ids,
        use_mmr=use_mmr,
        mode=mode,
        reranker=reranker,
        candidates=candidates,
        keyword_weight=keyword_weight,
    )
    if not chunks:
        return AnswerResult(question, NOT_FOUND, False, [], search_query=search_query)

    messages = [
        SystemMessage(load_prompt("answer_system.md")),
        HumanMessage(
            load_prompt("answer_user.md").format(
                context=format_context(chunks), question=search_query
            )
        ),
    ]
    answer = message_text(llm.invoke(messages))
    cited, invalid = extract_citations(answer, len(chunks))
    found = not answer.startswith(NOT_FOUND)
    return AnswerResult(
        question, answer, found, chunks, cited, search_query=search_query, invalid_citations=invalid
    )
