"""A tool-using document agent (ReAct loop) built with LangGraph.

The graph has two nodes and one decision:

    START -> agent --(the model asked for tools?)--> tools -> agent -> ... -> END
                   \\--(no: it wrote the answer)--> END

- agent  The chat model sees the conversation and the tool schemas, and either
         calls one or more tools or writes the final answer. This is the
         "reason" part of ReAct (Reason + Act).
- tools  LangGraph's ToolNode runs the requested tools and appends their
         results as ToolMessages. This is the "act" and "observe" part.

Guard rails:
- Step limit: after AGENT_MAX_STEPS tool rounds in one request, the model is
  called with tool_choice="none", so it must answer with what it has. This caps
  the cost (each round is one LLM call) and stops endless loops.
- Grounding: tool results carry source ids (see tools.py) and the answer's
  citations are checked against the sources that really exist.

Memory: a LangGraph checkpointer stores each conversation's messages under its
conversation id (thread_id), so follow-up questions work. Only the last
HISTORY_TURNS user turns are sent to the model, to keep prompts small.
"""

from __future__ import annotations

import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.agent.tools import SourceBook, build_tools
from app.config import Settings
from app.rag.chain import load_prompt, message_text
from app.rag.vector_store import DocumentIndex
from app.search.rerank import Reranker

HISTORY_TURNS = 4  # user turns the model sees (short-term memory window)
MAX_CONVERSATIONS = 100  # in-memory conversations kept before the oldest is forgotten
MAX_OBSERVATION_CHARS = 1500  # tool output returned to the UI per step
SOURCE_RE = re.compile(r"\[(S\d+)\]")
FINISH_NOTE = (
    "You have used all your tool steps. Do not call more tools: answer now with the "
    "information you already have, and say what is still missing."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def tool_rounds(messages: list[AnyMessage]) -> int:
    """Tool rounds since the user's latest message."""
    count = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.tool_calls:
            count += 1
    return count


def recent_window(messages: list[AnyMessage], turns: int = HISTORY_TURNS) -> list[AnyMessage]:
    """The messages from the last `turns` user messages on (never cuts a tool round apart)."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    return messages[starts[-turns] :] if len(starts) > turns else messages


def build_graph(llm: BaseChatModel, tools, max_steps: int, checkpointer=None):
    system = load_prompt("agent_system.md").replace("{max_steps}", str(max_steps))
    with_tools = llm.bind_tools(tools)
    no_tools = llm.bind_tools(tools, tool_choice="none")

    def agent(state: AgentState) -> dict:
        window = recent_window(state["messages"])
        if tool_rounds(state["messages"]) >= max_steps:
            reply = no_tools.invoke([SystemMessage(system + "\n\n" + FINISH_NOTE), *window])
        else:
            reply = with_tools.invoke([SystemMessage(system), *window])
        return {"messages": [reply]}

    def next_step(state: AgentState) -> str:
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        return "tools" if wants_tools and tool_rounds(state["messages"]) <= max_steps else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", next_step, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


@dataclass
class AgentStep:
    thought: str  # what the model said before calling the tool (may be empty)
    tool: str
    args: dict
    observation: str = ""


@dataclass
class AgentResult:
    conversation_id: str
    answer: str
    steps: list[AgentStep]
    sources: list[tuple[str, object, bool]]  # (id, Document, cited)
    downloads: list[dict] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    hit_step_limit: bool = False


class DocumentAgent:
    """Runs the graph for one request and turns the new messages into steps and sources."""

    def __init__(
        self,
        index: DocumentIndex,
        llm: BaseChatModel,
        settings: Settings,
        reranker: Reranker | None = None,
    ):
        self.index, self.llm, self.settings, self.reranker = index, llm, settings, reranker
        self.max_steps = settings.agent_max_steps
        self.checkpointer = InMemorySaver()
        self.books: OrderedDict[str, SourceBook] = OrderedDict()

    def _book(self, conversation_id: str) -> SourceBook:
        if conversation_id not in self.books:
            self.books[conversation_id] = SourceBook()
            while len(self.books) > MAX_CONVERSATIONS:
                old, _ = self.books.popitem(last=False)
                self.checkpointer.delete_thread(old)
        self.books.move_to_end(conversation_id)
        return self.books[conversation_id]

    def run(self, message: str, conversation_id: str | None = None) -> AgentResult:
        conversation_id = conversation_id or uuid.uuid4().hex
        book = self._book(conversation_id)
        book.downloads = []
        tools = build_tools(self.index, self.settings, book, self.reranker)
        graph = build_graph(self.llm, tools, self.max_steps, self.checkpointer)
        config = {
            "configurable": {"thread_id": conversation_id},
            "recursion_limit": 2 * self.max_steps + 6,
        }
        before = len(graph.get_state(config).values.get("messages", []))
        state = graph.invoke({"messages": [HumanMessage(message)]}, config)
        new = state["messages"][before + 1 :]  # what the agent did for this message

        steps: list[AgentStep] = []
        by_call: dict[str, AgentStep] = {}
        seen_now: set[str] = set()  # source ids the tools returned for this message
        for m in new:
            if isinstance(m, AIMessage) and m.tool_calls:
                thought = message_text(m)
                for call in m.tool_calls:
                    step = AgentStep(thought, call["name"], dict(call.get("args") or {}))
                    thought = ""  # show a shared thought once
                    steps.append(step)
                    by_call[call.get("id") or ""] = step
            elif isinstance(m, ToolMessage):
                text = message_text(m)
                seen_now.update(SOURCE_RE.findall(text))
                if m.tool_call_id in by_call:
                    by_call[m.tool_call_id].observation = text[:MAX_OBSERVATION_CHARS]

        answer = message_text(new[-1]) if new and isinstance(new[-1], AIMessage) else ""
        answer = answer or "I could not finish this task. Please try a simpler request."
        cited = list(dict.fromkeys(SOURCE_RE.findall(answer)))
        invalid = [s for s in cited if s not in book.sources]
        seen_now.update(sid for sid in cited if sid in book.sources)  # cited from earlier turns
        sources = [
            (sid, src.document, sid in cited)
            for sid, src in book.sources.items()
            if sid in seen_now
        ]
        return AgentResult(
            conversation_id=conversation_id,
            answer=answer,
            steps=steps,
            sources=sources,
            downloads=list(book.downloads),
            invalid_citations=invalid,
            hit_step_limit=tool_rounds(state["messages"]) >= self.max_steps,
        )
