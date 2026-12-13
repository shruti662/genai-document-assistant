import * as pdfjs from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { useEffect, useRef, useState } from "react";
import type { PageHighlights } from "../api";
import { scrollTarget, toPixels } from "../geometry";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;

interface Props {
  url: string;
  title: string;
  page: number;
  onPageChange: (page: number) => void;
  highlights?: PageHighlights | null;
  toolbar?: React.ReactNode;
}

/** One PDF page drawn with pdf.js, with the search hit's boxes on top. */
export function PdfViewer({ url, title, page, onPageChange, highlights, toolbar }: Props) {
  const [doc, setDoc] = useState<pdfjs.PDFDocumentProxy | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [width, setWidth] = useState(0);
  const [rendered, setRendered] = useState(0); // width the current page was drawn at
  const scroller = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let cancelled = false;
    setDoc(null);
    setError(null);
    const task = pdfjs.getDocument({
      url,
      cMapUrl: "/pdfjs/cmaps/",
      cMapPacked: true,
      standardFontDataUrl: "/pdfjs/standard_fonts/",
    });
    task.promise.then(
      (d) => !cancelled && setDoc(d),
      (e) => !cancelled && setError(String(e?.message ?? e)),
    );
    return () => {
      cancelled = true;
      void task.destroy();
    };
  }, [url]);

  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(Math.floor(el.clientWidth - 32)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!doc || !canvas.current || width <= 0) return;
    let task: ReturnType<pdfjs.PDFPageProxy["render"]> | null = null;
    let cancelled = false;
    const number = Math.min(Math.max(page, 1), doc.numPages);
    doc.getPage(number).then((p) => {
      if (cancelled || !canvas.current) return;
      const base = p.getViewport({ scale: 1 });
      const ratio = window.devicePixelRatio || 1;
      const viewport = p.getViewport({ scale: (width / base.width) * ratio });
      const c = canvas.current;
      c.width = Math.floor(viewport.width);
      c.height = Math.floor(viewport.height);
      c.style.width = `${width}px`;
      c.style.height = `${Math.floor(viewport.height / ratio)}px`;
      task = p.render({ canvas: c, viewport });
      task.promise.then(
        () => !cancelled && setRendered(width),
        () => undefined, // cancelled by a newer render
      );
    });
    return () => {
      cancelled = true;
      task?.cancel();
    };
  }, [doc, page, width]);

  const boxes = highlights && highlights.page === page && rendered ? highlights : null;

  useEffect(() => {
    if (!boxes || !scroller.current) return;
    const target = boxes.focus.length ? boxes.focus : boxes.passage;
    scroller.current.scrollTo({ top: scrollTarget(target, boxes.width, rendered), behavior: "smooth" });
  }, [boxes, rendered]);

  const pages = doc?.numPages ?? 0;
  const layer = (list: PageHighlights["passage"], kind: string) =>
    boxes && list.map((b, i) => <div key={`${kind}${i}`} className={`hl hl-${kind}`} style={toPixels(b, boxes.width, rendered)} />);

  return (
    <section className="viewer" aria-label="PDF viewer">
      <header className="viewer-bar">
        <span className="viewer-title" title={title}>
          {title}
        </span>
        <div className="pager">
          <button onClick={() => onPageChange(page - 1)} disabled={page <= 1} aria-label="Previous page">
            ‹
          </button>
          <span>
            {page} / {pages || "…"}
          </span>
          <button onClick={() => onPageChange(page + 1)} disabled={!pages || page >= pages} aria-label="Next page">
            ›
          </button>
        </div>
        {toolbar}
      </header>
      <div className="viewer-scroll" ref={scroller}>
        {error && <p className="error">Could not open the PDF: {error}</p>}
        {!doc && !error && <p className="muted">Loading PDF…</p>}
        <div className="page" style={{ display: doc ? "block" : "none" }}>
          <canvas ref={canvas} />
          {layer(boxes?.passage ?? [], "passage")}
          {layer(boxes?.focus ?? [], "focus")}
          {layer(boxes?.terms ?? [], "term")}
        </div>
      </div>
    </section>
  );
}
