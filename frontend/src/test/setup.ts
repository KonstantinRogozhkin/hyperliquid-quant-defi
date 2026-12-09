import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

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
