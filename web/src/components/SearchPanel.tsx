import { useState } from "react";
import { api, type SearchHit, type SearchMode, type SearchResponse } from "../api";

const MODES: [SearchMode, string][] = [
  ["hybrid", "Hybrid (meaning + words)"],
  ["vector", "Meaning only"],
  ["keyword", "Words only (BM25)"],
  ["exact", "Exact text (Ctrl+F)"],
];

const EXAMPLES = ["Kann ich im Ausland arbeiten?", "¿Cuántos días puedo trabajar desde casa?", "如何报告钓鱼邮件？"];

interface Props {
  documentIds: string[];
  onOpen: (hit: SearchHit) => void;
  activeChunk: string | null;
  rerankAvailable: boolean;
}

function Marked({ text, terms }: { text: string; terms: string[] }) {
  if (!terms.length) return <>{text}</>;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const parts = text.split(new RegExp(`(${escaped.join("|")})`, "giu"));
  return (
    <>
      {parts.map((p, i) => (i % 2 ? <mark key={i}>{p}</mark> : p))}
    </>
  );
}

function scoreLabel(hit: SearchHit) {
  if (hit.rerank_score != null) return `relevance ${hit.rerank_score.toFixed(2)}`;
  if (hit.similarity != null) return `similarity ${hit.similarity.toFixed(2)}`;
  if (hit.keyword_score != null) return `keyword ${hit.keyword_score.toFixed(1)}`;
  return `score ${hit.score.toFixed(3)}`;
}

export function SearchPanel({ documentIds, onOpen, activeChunk, rerankAvailable }: Props) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [rerank, setRerank] = useState(true);
  const useRerank = rerank && rerankAvailable;
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(q = query) {
    if (!q.trim()) return;
    setQuery(q);
    setBusy(true);
    setError(null);
    try {
      const r = await api.search(q, mode, useRerank, documentIds);
      setResult(r);
      if (r.hits[0]) onOpen(r.hits[0]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="panel">
      <form
        className="query"
        onSubmit={(e) => {
          e.preventDefault();
          void run();
        }}
      >
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search in any language: words or a question"
          aria-label="Search"
          autoFocus
        />
        <button type="submit" disabled={busy}>
          {busy ? "Searching…" : "Search"}
        </button>
      </form>
      <div className="options">
        <select value={mode} onChange={(e) => setMode(e.target.value as SearchMode)} aria-label="Search mode">
          {MODES.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <label title={rerankAvailable ? "Re-score the top hits with a cross-encoder" : "Turned off on this server"}>
          <input
            type="checkbox"
            checked={useRerank}
            disabled={!rerankAvailable}
            onChange={(e) => setRerank(e.target.checked)}
          />{" "}
          Rerank
        </label>
        {documentIds.length > 0 && <span className="muted">in the selected document</span>}
      </div>
      {!result && (
        <div className="examples">
          <span className="muted">Try:</span>
          {EXAMPLES.map((q) => (
            <button key={q} className="chip" onClick={() => void run(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {result && result.hits.length === 0 && (
        <p className="muted">Nothing relevant found{result.mode === "exact" ? " (exact mode needs the same words)" : ""}.</p>
      )}
      <ol className="hits">
        {result?.hits.map((hit) => (
          <li key={hit.chunk_id} className={hit.chunk_id === activeChunk ? "active" : ""}>
            <button onClick={() => onOpen(hit)}>
              <div className="hit-head">
                <span className="doc-name">{hit.filename}</span>
                {hit.page != null && <span className="badge">p. {hit.page}</span>}
                <span className="muted">{scoreLabel(hit)}</span>
              </div>
              <p className="hit-focus">
                <Marked
                  text={hit.highlights?.focus_text.join(" ") || hit.text.slice(0, 280)}
                  terms={hit.matched_terms}
                />
              </p>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}
