import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    pool: "threads",
    isolate: false,
    maxWorkers: 2,
    // Above the 5 s that a query may wait for a lazy workspace (src/test/setup.ts).
    testTimeout: 20_000,
    setupFiles: ["./src/test/setup.ts"],
    css: false,
    restoreMocks: true,
    clearMocks: true,
  },
});
