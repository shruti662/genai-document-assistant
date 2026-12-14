import { useState } from "react";
import { api, type AgentResponse, type AgentSource, type AgentStep } from "../api";
import { splitSourceIds } from "../geometry";

interface Props {
  onOpenSource: (source: AgentSource) => void;
}

interface Turn {
  message: string;
  result?: AgentResponse;
  error?: string;
}

const EXAMPLES = [
  "Which documents do I have, and what is each one about?",
  "Compare the remote work policy and the IT security guidelines on passwords and devices.",
  "Wie viele Tage darf ich im EU-Ausland arbeiten? Gib mir auch die Richtlinie auf Deutsch.",
];

const TOOL_LABELS: Record<string, string> = {
  list_documents: "List documents",
  search_documents: "Search",
  read_page: "Read page",
  compare_documents: "Compare documents",
  translate_document: "Translate PDF",
};

/** Show **bold** from the model's Markdown as bold text (other Markdown stays as typed). */
function withBold(text: string, key: number) {
  return text.split("**").map((piece, i) => (i % 2 ? <strong key={`${key}-${i}`}>{piece}</strong> : piece));
}

function describeArgs(args: Record<string, unknown>): string {
  return Object.entries(args)
    .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : String(v)}`)
    .join(" · ");
}

function Steps({ steps, hitLimit }: { steps: AgentStep[]; hitLimit: boolean }) {
  if (!steps.length) return <p className="muted small">Answered without tools (from the conversation).</p>;
  return (
    <details className="steps">
      <summary>
        How the agent worked: {steps.length} tool {steps.length === 1 ? "call" : "calls"}
        {hitLimit && " (step limit reached)"}
      </summary>
      <ol>
        {steps.map((s, i) => (
          <li key={i}>
            {s.thought && <p className="thought">{s.thought}</p>}
            <div className="hit-head">
              <span className="badge">{TOOL_LABELS[s.tool] ?? s.tool}</span>
              <span className="muted args">{describeArgs(s.args)}</span>
            </div>
            <pre className="observation">{s.observation}</pre>
          </li>
        ))}
      </ol>
    </details>
  );
}

export function AgentPanel({ onOpenSource }: Props) {
  const [message, setMessage] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function send(text: string) {
    if (!text.trim() || busy) return;
    setBusy(true);
    setMessage("");
    setTurns((t) => [...t, { message: text }]);
    let update: Partial<Turn>;
    try {
      const result = await api.agent(text, conversationId);
      setConversationId(result.conversation_id);
      update = { result };
    } catch (e) {
      update = { error: (e as Error).message };
    }
    setTurns((t) => t.map((turn, i) => (i === t.length - 1 ? { ...turn, ...update } : turn)));
    setBusy(false);
  }

  function reset() {
    setTurns([]);
    setConversationId(null);
  }

  return (
    <div className="panel">
      <p className="muted small">
        Give the agent a task. It decides which tools to use (search, read a page, compare, translate), step by step,
        and answers with sources. It remembers this conversation.
      </p>
      {turns.length === 0 && (
        <div className="examples">
          {EXAMPLES.map((e) => (
            <button key={e} className="chip" onClick={() => void send(e)}>
              {e}
            </button>
          ))}
        </div>
      )}
      <div className="chat">
        {turns.map((turn, i) => {
          const byId = new Map(turn.result?.sources.map((s) => [s.id, s]));
          return (
            <div key={i} className="turn">
              <p className="user-msg">{turn.message}</p>
              {!turn.result && !turn.error && <p className="muted small">Working… (each step is one model call)</p>}
              {turn.error && <p className="error">{turn.error}</p>}
              {turn.result && (
                <>
                  <Steps steps={turn.result.steps} hitLimit={turn.result.hit_step_limit} />
                  <div className="answer agent-answer">
                    <p>
                      {splitSourceIds(turn.result.answer).map((part, j) => {
                        if (part.text !== undefined) return withBold(part.text, j);
                        const source = byId.get(part.id!);
                        return (
                          <button
                            key={j}
                            className="cite"
                            disabled={!source}
                            onClick={() => source && onOpenSource(source)}
                            title={source ? `${source.filename}, page ${source.page ?? "?"}` : "Unknown source"}
                          >
                            {part.id}
                          </button>
                        );
                      })}
                    </p>
                    {turn.result.downloads.map((d) => (
                      <a key={d.url} className="button download" href={d.url} target="_blank" rel="noreferrer">
                        Download {d.label}
                      </a>
                    ))}
                    {turn.result.downloads.length > 0 && (
                      <p className="muted small">The translation is made when you open the link (about a minute).</p>
                    )}
                  </div>
                  {turn.result.sources.some((s) => s.cited) && (
                    <ol className="hits">
                      {turn.result.sources
                        .filter((s) => s.cited)
                        .map((s) => (
                          <li key={s.id}>
                            <button onClick={() => onOpenSource(s)}>
                              <div className="hit-head">
                                <span className="badge">{s.id}</span>
                                <span className="doc-name">{s.filename}</span>
                                {s.page != null && <span className="badge">p. {s.page}</span>}
                              </div>
                              <p className="hit-focus">{s.text.slice(0, 200)}…</p>
                            </button>
                          </li>
                        ))}
                    </ol>
                  )}
                </>
              )}
            </div>
          );
        })}
      </div>
      <form
        className="query"
        onSubmit={(e) => {
          e.preventDefault();
          void send(message);
        }}
      >
        <input
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          placeholder={turns.length ? "Ask a follow-up" : "Give the agent a task"}
          aria-label="Task for the agent"
        />
        <button type="submit" disabled={busy}>
          {busy ? "Working…" : "Send"}
        </button>
      </form>
      {turns.length > 0 && (
        <button className="chip new-chat" onClick={reset} disabled={busy}>
          New conversation
        </button>
      )}
    </div>
  );
}
