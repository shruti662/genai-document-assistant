import { useState } from "react";
import { api, type QueryResponse, type Source } from "../api";
import { splitCitations } from "../geometry";

interface Props {
  documentIds: string[];
  onOpenSource: (source: Source) => void;
}

export function AskPanel({ documentIds, onOpenSource }: Props) {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function ask() {
    if (!question.trim()) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.ask(question, documentIds));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const byNumber = new Map(result?.sources.map((s) => [s.number, s]));
  return (
    <div className="panel">
      <form
        className="query"
        onSubmit={(e) => {
          e.preventDefault();
          void ask();
        }}
      >
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your documents"
          aria-label="Question"
        />
        <button type="submit" disabled={busy}>
          {busy ? "Thinking…" : "Ask"}
        </button>
      </form>
      <p className="muted small">Answers come only from your documents, with the source of every claim.</p>
      {error && <p className="error">{error}</p>}
      {result && (
        <div className={`answer ${result.found ? "" : "not-found"}`}>
          <p>
            {splitCitations(result.answer).map((part, i) => {
              if (typeof part === "string") return part;
              const source = byNumber.get(part);
              return (
                <button
                  key={i}
                  className="cite"
                  disabled={!source}
                  onClick={() => source && onOpenSource(source)}
                  title={source ? `${source.filename}, page ${source.page ?? "?"}` : undefined}
                >
                  {part}
                </button>
              );
            })}
          </p>
          <span className="muted small">{result.model}</span>
        </div>
      )}
      {result && result.sources.length > 0 && (
        <>
          <h3>Sources</h3>
          <ol className="hits">
            {result.sources.map((s) => (
              <li key={s.chunk_id} className={s.cited ? "" : "uncited"}>
                <button onClick={() => onOpenSource(s)}>
                  <div className="hit-head">
                    <span className="badge">[{s.number}]</span>
                    <span className="doc-name">{s.filename}</span>
                    {s.page != null && <span className="badge">p. {s.page}</span>}
                    {!s.cited && <span className="muted">not cited</span>}
                  </div>
                  <p className="hit-focus">{s.text.slice(0, 240)}…</p>
                </button>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  );
}
