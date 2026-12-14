// Typed client for the FastAPI backend (same origin in production, proxied by Vite in dev).

export type SearchMode = "exact" | "keyword" | "vector" | "hybrid";

export interface DocumentInfo {
  document_id: string;
  filename: string;
  file_type: string | null;
  pages: number | null;
  chunks: number;
}

export interface UploadResult {
  document_id: string;
  filename: string;
  status: "indexed" | "already indexed";
  pages_processed: number;
  chunks_indexed: number;
  ocr_pages: number;
}

export interface Box {
  x0: number;
  top: number;
  x1: number;
  bottom: number;
}

export interface PageHighlights {
  page: number;
  width: number;
  height: number;
  passage: Box[];
  focus: Box[];
  terms: Box[];
  focus_text: string[];
}

export interface SearchHit {
  rank: number;
  filename: string;
  page: number | null;
  document_id: string;
  chunk_id: string;
  score: number;
  similarity: number | null;
  keyword_score: number | null;
  rerank_score: number | null;
  matched_terms: string[];
  text: string;
  highlights: PageHighlights | null;
}

export interface SearchResponse {
  query: string;
  mode: SearchMode;
  reranked: boolean;
  hits: SearchHit[];
}

export interface Source {
  number: number;
  filename: string;
  page: number | null;
  document_id: string;
  chunk_id: string;
  similarity: number | null;
  cited: boolean;
  text: string;
}

export interface QueryResponse {
  question: string;
  answer: string;
  found: boolean;
  sources: Source[];
  model: string;
}

export interface AgentStep {
  thought: string;
  tool: string;
  args: Record<string, unknown>;
  observation: string;
}

export interface AgentSource {
  id: string; // "S1", "S2", ...
  filename: string;
  page: number | null;
  document_id: string;
  chunk_id: string;
  text: string;
  cited: boolean;
}

export interface AgentResponse {
  conversation_id: string;
  answer: string;
  steps: AgentStep[];
  sources: AgentSource[];
  downloads: { label: string; url: string }[];
  hit_step_limit: boolean;
  model: string;
}

export interface TranslationReport {
  target: string;
  pages: number;
  translated_pages: number;
  blocks: number;
  shrunk_pages: number;
  overflow_pages: number;
  seconds: number;
}

export interface Health {
  status: string;
  llm_provider: string;
  chat_model: string;
  embedding_model: string;
  search_mode: SearchMode;
  reranker: string | null;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function check(res: Response): Promise<Response> {
  if (res.ok) return res;
  let message = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* not JSON */
  }
  throw new ApiError(res.status, message);
}

const json = async <T>(res: Promise<Response>): Promise<T> => (await check(await res)).json();

const post = (url: string, body: unknown) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  health: () => json<Health>(fetch("/health")),
  documents: () => json<DocumentInfo[]>(fetch("/documents")),
  upload: (file: File, ocrLanguages?: string) => {
    const form = new FormData();
    form.append("file", file);
    const qs = ocrLanguages ? `?${new URLSearchParams({ ocr_languages: ocrLanguages })}` : "";
    return json<UploadResult>(fetch(`/documents${qs}`, { method: "POST", body: form }));
  },
  remove: async (id: string) => {
    await check(await fetch(`/documents/${id}`, { method: "DELETE" }));
  },
  search: (query: string, mode: SearchMode, rerank: boolean, documentIds?: string[]) =>
    json<SearchResponse>(
      post("/search", { query, mode, rerank, top_k: 8, document_ids: documentIds?.length ? documentIds : null }),
    ),
  ask: (question: string, documentIds?: string[]) =>
    json<QueryResponse>(post("/query", { question, document_ids: documentIds?.length ? documentIds : null })),
  agent: (message: string, conversationId: string | null) =>
    json<AgentResponse>(post("/agent", { message, conversation_id: conversationId })),
  fileUrl: (id: string) => `/documents/${id}/file`,
  translate: async (id: string, target: string): Promise<{ blob: Blob; filename: string }> => {
    const res = await check(await fetch(`/documents/${id}/translation?${new URLSearchParams({ target })}`));
    const disposition = res.headers.get("content-disposition") ?? "";
    const filename = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition)?.[1] ?? `translated.${target}.pdf`;
    return { blob: await res.blob(), filename: decodeURIComponent(filename) };
  },
};
