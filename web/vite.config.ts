import { cpSync } from "node:fs";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

// pdf.js needs its character maps (CJK text in PDFs with non-embedded fonts) and standard
// font data at runtime. Copy them into public/pdfjs so dev and production serve them.
function pdfjsAssets(): Plugin {
  return {
    name: "pdfjs-assets",
    buildStart() {
      for (const dir of ["cmaps", "standard_fonts"]) {
        cpSync(`node_modules/pdfjs-dist/${dir}`, `public/pdfjs/${dir}`, { recursive: true });
      }
    },
  };
}

// In development the API runs separately (uvicorn on :8000); in production FastAPI serves
// the built files from web/dist, so the same relative URLs work in both.
const api = "http://localhost:8000";
export default defineConfig({
  plugins: [pdfjsAssets(), react()],
  build: { chunkSizeWarningLimit: 1500 }, // pdf.js is large; it is loaded once and cached
  server: {
    proxy: Object.fromEntries(
      ["/documents", "/search", "/query", "/translate", "/health"].map((p) => [p, api]),
    ),
  },
});
