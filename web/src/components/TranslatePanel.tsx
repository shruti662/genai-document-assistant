import { useState } from "react";
import { api, type DocumentInfo } from "../api";

// Scripts the PDF writer can draw (Latin, Cyrillic, Greek, CJK). Arabic, Hebrew and Indic
// scripts need text shaping and are refused by the backend for now.
export const LANGUAGES: [string, string][] = [
  ["de", "German"], ["fr", "French"], ["es", "Spanish"], ["it", "Italian"], ["pt", "Portuguese"],
  ["nl", "Dutch"], ["pl", "Polish"], ["cs", "Czech"], ["sv", "Swedish"], ["da", "Danish"],
  ["fi", "Finnish"], ["ro", "Romanian"], ["hu", "Hungarian"], ["tr", "Turkish"], ["el", "Greek"],
  ["ru", "Russian"], ["uk", "Ukrainian"], ["vi", "Vietnamese"], ["id", "Indonesian"],
  ["zh", "Chinese (Simplified)"], ["ja", "Japanese"], ["ko", "Korean"],
];

export interface Translation {
  url: string;
  filename: string;
  target: string;
}

interface Props {
  document: DocumentInfo | null;
  translation: Translation | null;
  onTranslated: (t: Translation) => void;
}

export function TranslatePanel({ document, translation, onTranslated }: Props) {
  const [target, setTarget] = useState("de");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [seconds, setSeconds] = useState<number | null>(null);

  const isPdf = document?.file_type === "pdf";

  async function translate() {
    if (!document) return;
    setBusy(true);
    setError(null);
    setSeconds(null);
    try {
      const started = performance.now();
      const { blob, filename } = await api.translate(document.document_id, target);
      onTranslated({ url: URL.createObjectURL(blob), filename, target });
      setSeconds(Math.round((performance.now() - started) / 100) / 10);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="panel">
      <p>
        Translate an English PDF and download it with the same layout: pages, images, colours and boxes stay;
        only the text changes.
      </p>
      {!document && <p className="muted">Pick a PDF from your documents first.</p>}
      {document && !isPdf && <p className="error">Only PDFs can be translated. “{document.filename}” is not a PDF.</p>}
      {document && isPdf && (
        <>
          <p>
            <strong>{document.filename}</strong>
          </p>
          <div className="options">
            <select value={target} onChange={(e) => setTarget(e.target.value)} aria-label="Target language">
              {LANGUAGES.map(([code, name]) => (
                <option key={code} value={code}>
                  {name}
                </option>
              ))}
            </select>
            <button onClick={() => void translate()} disabled={busy}>
              {busy ? "Translating…" : "Translate"}
            </button>
          </div>
          {busy && <p className="muted small">This takes a few seconds per page. The result is cached.</p>}
        </>
      )}
      {error && <p className="error">{error}</p>}
      {translation && !busy && (
        <div className="note">
          <p>
            Ready{seconds != null ? ` in ${seconds}s` : ""}. The translation is shown on the right.
          </p>
          <a className="button" href={translation.url} download={translation.filename}>
            Download {translation.filename}
          </a>
        </div>
      )}
      <p className="muted small">
        Not yet supported: right-to-left and Indic scripts (Arabic, Hebrew, Hindi), and scanned pages.
      </p>
    </div>
  );
}
