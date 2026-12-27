import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach } from "vitest";
import { loadGlossaryTips } from "../i18n";

// Production fetches glossary tooltips lazily; tests assert tooltip texts synchronously, so warm both chunks
// up front (the not-yet-loaded placeholder path is covered explicitly in i18n.test.ts).
await Promise.all([loadGlossaryTips("en"), loadGlossaryTips("ru")]);

// Lazy workspaces load through real dynamic imports: on a busy machine the default second is not enough.
configure({ asyncUtilTimeout: 5_000 });

afterEach(() => {
  cleanup();
  // Language preference and URL path are persisted; keep every test starting cleanly at "/" in EN.
  try {
    window.localStorage.clear();
  } catch {
    // ignore
  }
  try {
    window.history.replaceState(null, "", "/");
  } catch {
    // ignore
  }
});
