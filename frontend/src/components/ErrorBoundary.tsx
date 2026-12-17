// Section/modal-scoped error boundary with soft reload after a deploy; see ScopedErrorBoundary.tsx and chunkReload.ts.
export { ErrorBoundary } from "./ScopedErrorBoundary";
export { CHUNK_RELOAD_COOLDOWN_MS, CHUNK_RELOAD_KEY, isChunkLoadError, pageReload, tryChunkReload } from "../chunkReload";
