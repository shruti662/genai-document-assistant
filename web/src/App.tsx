import { useCallback, useEffect, useState } from "react";
import { api, type AgentSource, type DocumentInfo, type Health, type PageHighlights, type SearchHit, type Source } from "./api";
import { AgentPanel } from "./components/AgentPanel";
import { AskPanel } from "./components/AskPanel";
import { Library } from "./components/Library";
import { PdfViewer } from "./components/PdfViewer";
import { SearchPanel } from "./components/SearchPanel";
import { TranslatePanel, type Translation } from "./components/TranslatePanel";

type Tab = "search" | "ask" | "agent" | "translate";

interface Open {
  doc: DocumentInfo;
  page: number;
  highlights: PageHighlights | null;
  chunk: string | null;
  text: string | null; // passage text, for non-PDF documents
}

export default function App() {
  const [tab, setTab] = useState<Tab>("search");
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [open, setOpen] = useState<Open | null>(null);
  const [scoped, setScoped] = useState(false); // search only the open document
  const [translation, setTranslation] = useState<Translation | null>(null);
  const [showTranslation, setShowTranslation] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(() => {
    api.documents().then(
      (docs) => {
        setDocuments(docs);
        setOffline(false);
        setOpen((o) => (o && !docs.some((d) => d.document_id === o.doc.document_id) ? null : o));
      },
      () => setOffline(true),
    );
  }, []);

  useEffect(() => {
    refresh();
    api.health().then(setHealth, () => setOffline(true));
  }, [refresh]);

  useEffect(() => {
    // a new document or language makes the old translation stale
    setShowTranslation(false);
    setTranslation((t) => {
      if (t) URL.revokeObjectURL(t.url);
      return null;
    });
  }, [open?.doc.document_id]);

  const find = (id: string) => documents.find((d) => d.document_id === id);

  function openDocument(doc: DocumentInfo) {
    setOpen({ doc, page: 1, highlights: null, chunk: null, text: null });
  }

  function openHit(hit: SearchHit) {
    const doc = find(hit.document_id);
    if (!doc) return;
    setShowTranslation(false);
    setOpen({ doc, page: hit.page ?? 1, highlights: hit.highlights, chunk: hit.chunk_id, text: hit.text });
  }

  function openSource(source: Source | AgentSource) {
    const doc = find(source.document_id);
    if (!doc) return;
    setShowTranslation(false);
    setOpen({ doc, page: source.page ?? 1, highlights: null, chunk: source.chunk_id, text: source.text });
  }

  const docIds = scoped && open ? [open.doc.document_id] : [];
  const isPdf = open?.doc.file_type === "pdf";
  const viewing = showTranslation && translation ? translation : null;

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <h1>GenAI Document Assistant</h1>
          <span className="muted">Search in any language · see the answer on the page · translate PDFs</span>
        </div>
        {health && (
          <span className="muted small status" title={`Embeddings: ${health.embedding_model}`}>
            {health.llm_provider} · {health.chat_model}
          </span>
        )}
      </header>
      {offline && (
        <p className="error banner">
          The API is not reachable. Start it with <code>uvicorn app.main:app --reload</code>.
        </p>
      )}
      <main className="layout">
        <Library documents={documents} selected={open?.doc.document_id ?? null} onSelect={openDocument} onChange={refresh} />
        <section className="work">
          <nav className="tabs" role="tablist">
            {(["search", "ask", "agent", "translate"] as Tab[]).map((t) => (
              <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
                {{ search: "Search", ask: "Ask", agent: "Agent", translate: "Translate" }[t]}
              </button>
            ))}
          </nav>
          {open && (tab === "search" || tab === "ask") && (
            <label className="scope small">
              <input type="checkbox" checked={scoped} onChange={(e) => setScoped(e.target.checked)} /> Only in{" "}
              {open.doc.filename}
            </label>
          )}
          <div hidden={tab !== "search"}>
            <SearchPanel
              documentIds={docIds}
              onOpen={openHit}
              activeChunk={open?.chunk ?? null}
              rerankAvailable={Boolean(health?.reranker)}
            />
          </div>
          <div hidden={tab !== "ask"}>
            <AskPanel documentIds={docIds} onOpenSource={openSource} />
          </div>
          <div hidden={tab !== "agent"}>
            <AgentPanel onOpenSource={openSource} />
          </div>
          <div hidden={tab !== "translate"}>
            <TranslatePanel
              document={open?.doc ?? null}
              translation={translation}
              onTranslated={(t) => {
                setTranslation(t);
                setShowTranslation(true);
              }}
            />
          </div>
        </section>
        {open && isPdf ? (
          <PdfViewer
            key={viewing ? viewing.url : open.doc.document_id}
            url={viewing ? viewing.url : api.fileUrl(open.doc.document_id)}
            title={viewing ? viewing.filename : open.doc.filename}
            page={open.page}
            onPageChange={(page) => setOpen({ ...open, page })}
            highlights={viewing ? null : open.highlights}
            toolbar={
              translation && (
                <div className="switch" role="group" aria-label="Show original or translation">
                  <button className={!showTranslation ? "active" : ""} onClick={() => setShowTranslation(false)}>
                    Original
                  </button>
                  <button className={showTranslation ? "active" : ""} onClick={() => setShowTranslation(true)}>
                    {translation.target.toUpperCase()}
                  </button>
                </div>
              )
            }
          />
        ) : (
          <section className="viewer empty">
            {open ? (
              <div className="text-view">
                <h3>{open.doc.filename}</h3>
                <p>{open.text ?? "Search or ask to see a passage from this document."}</p>
              </div>
            ) : (
              <div className="hint">
                <h3>How it works</h3>
                <ol>
                  <li>Add a PDF on the left (scans are read with OCR).</li>
                  <li>Search in any language. The best hit opens here, with the matching sentences highlighted.</li>
                  <li>Ask a question to get an answer with sources, or translate the PDF and download it.</li>
                  <li>Or give the Agent a bigger task: it plans its own steps with search, compare and translate.</li>
                </ol>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
