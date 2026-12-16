import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
        xfwd: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/react") || id.includes("node_modules/scheduler")) {
            return "react-vendor";
          }
          // No manual chunk for strategyGuides.ts: Rollup's function-form manualChunks drags a chunk's
          // unassigned dependencies into it, which would pull the tiny strategyGuideMeta.ts (needed by the
          // first screen) into the 95 KB guide chunk and modulepreload it on '/'. Left alone, the guides
          // land in their own shared chunk that only the lazy workspaces/modals that need them load.
          // Only the long tooltip texts are split out (fetched lazily per language by i18n.tsx); the small
          // label map in glossary.ts stays in the entry chunk because first-screen headings need it.
          if (id.includes("/src/glossaryTipsEn.ts")) {
            return "glossary-tips-en";
          }
          if (id.includes("/src/glossaryTipsRu.ts")) {
            return "glossary-tips-ru";
          }
          return undefined;
        },
      },
    },
  },
});
