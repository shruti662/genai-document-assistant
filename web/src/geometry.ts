import type { Box } from "./api";

/** A highlight box in PDF points (top-left origin) -> CSS pixels on a page drawn `renderWidth` wide. */
export function toPixels(box: Box, pageWidth: number, renderWidth: number, pad = 1.5) {
  const s = renderWidth / pageWidth;
  return {
    left: box.x0 * s - pad,
    top: box.top * s - pad,
    width: (box.x1 - box.x0) * s + 2 * pad,
    height: (box.bottom - box.top) * s + 2 * pad,
  };
}

/** Where to scroll so the first box sits a little below the top of the view. */
export function scrollTarget(boxes: Box[], pageWidth: number, renderWidth: number, margin = 80): number {
  if (!boxes.length) return 0;
  const top = Math.min(...boxes.map((b) => b.top));
  return Math.max(0, top * (renderWidth / pageWidth) - margin);
}

/** Split an answer like "Yes [1], within the EU [2][3]." into text and citation parts. */
export function splitCitations(answer: string): (string | number)[] {
  const parts: (string | number)[] = [];
  let last = 0;
  for (const m of answer.matchAll(/\[(\d+)\]/g)) {
    if (m.index! > last) parts.push(answer.slice(last, m.index));
    parts.push(Number(m[1]));
    last = m.index! + m[0].length;
  }
  if (last < answer.length) parts.push(answer.slice(last));
  return parts;
}

/** Split an agent answer into text and source ids: "A [S1][S2]." -> ["A ", "S1", "S2", "."] */
export function splitSourceIds(answer: string): { text?: string; id?: string }[] {
  const parts: { text?: string; id?: string }[] = [];
  let last = 0;
  for (const m of answer.matchAll(/\[(S\d+)\]/g)) {
    if (m.index! > last) parts.push({ text: answer.slice(last, m.index) });
    parts.push({ id: m[1] });
    last = m.index! + m[0].length;
  }
  if (last < answer.length) parts.push({ text: answer.slice(last) });
  return parts;
}
