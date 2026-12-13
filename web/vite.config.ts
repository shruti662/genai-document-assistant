import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs separately (uvicorn on :8000); in production FastAPI serves
// the built files from web/dist, so the same relative URLs work in both.
const api = "http://localhost:8000";
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1500 }, // pdf.js is large; it is loaded once and cached
  server: {
    proxy: Object.fromEntries(
      ["/documents", "/search", "/query", "/translate", "/health"].map((p) => [p, api]),
    ),
  },
});
