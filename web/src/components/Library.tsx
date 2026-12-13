import { useRef, useState } from "react";
import { api, type DocumentInfo } from "../api";

interface Props {
  documents: DocumentInfo[];
  selected: string | null;
  onSelect: (doc: DocumentInfo) => void;
  onChange: () => void;
}

const OCR_CHOICES = [
  ["eng+deu", "English + German"],
  ["eng", "English"],
  ["deu", "German"],
  ["fra", "French"],
  ["spa", "Spanish"],
  ["hin", "Hindi"],
  ["chi_sim", "Chinese"],
] as const;

/** Upload area and the list of indexed documents. */
export function Library({ documents, selected, onSelect, onChange }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const [ocr, setOcr] = useState("eng+deu");
  const [dragging, setDragging] = useState(false);

  async function upload(files: FileList | File[]) {
    for (const file of Array.from(files)) {
      setBusy(`Indexing ${file.name}…`);
      try {
        const r = await api.upload(file, ocr);
        const scans = r.ocr_pages ? `, ${r.ocr_pages} read with OCR` : "";
        setMessage({
          text:
            r.status === "already indexed"
              ? `${r.filename} was already indexed.`
              : `${r.filename}: ${r.pages_processed} pages${scans}, ${r.chunks_indexed} passages.`,
        });
      } catch (e) {
        setMessage({ text: `${file.name}: ${(e as Error).message}`, error: true });
      }
    }
    setBusy(null);
    onChange();
  }

  async function remove(doc: DocumentInfo) {
    try {
      await api.remove(doc.document_id);
      onChange();
    } catch (e) {
      setMessage({ text: (e as Error).message, error: true });
    }
  }

  return (
    <aside className="library">
      <div
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void upload(e.dataTransfer.files);
        }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === "Enter" && input.current?.click()}
      >
        <strong>{busy ?? "Add documents"}</strong>
        <span className="muted">PDF, DOCX, TXT or Markdown. Drop here or click.</span>
        <input
          ref={input}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.md"
          hidden
          onChange={(e) => e.target.files && void upload(e.target.files)}
        />
      </div>
      <label className="ocr">
        Scanned pages are read as
        <select value={ocr} onChange={(e) => setOcr(e.target.value)}>
          {OCR_CHOICES.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>
      {message && <p className={message.error ? "error" : "note"}>{message.text}</p>}

      <h2>Documents</h2>
      {documents.length === 0 && <p className="muted">Nothing indexed yet.</p>}
      <ul className="doc-list">
        {documents.map((d) => (
          <li key={d.document_id} className={d.document_id === selected ? "active" : ""}>
            <button className="doc" onClick={() => onSelect(d)} title={d.filename}>
              <span className="doc-name">{d.filename}</span>
              <span className="muted">
                {d.file_type?.toUpperCase()}
                {d.pages ? ` · ${d.pages} page${d.pages > 1 ? "s" : ""}` : ""}
              </span>
            </button>
            <button className="icon" onClick={() => void remove(d)} aria-label={`Remove ${d.filename}`}>
              ×
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
