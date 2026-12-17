/** Soft recovery when a lazy chunk is gone after a deploy (one automatic reload, then a manual prompt). */

/** sessionStorage key holding the time of the last automatic reload after a failed chunk load. */
export const CHUNK_RELOAD_KEY = "hl_chunk_reload_at";
/** At most one automatic reload per this window, so a chunk that stays broken can never cause a reload loop. */
export const CHUNK_RELOAD_COOLDOWN_MS = 5 * 60_000;

/**
 * A lazy chunk that is gone (old hashes removed from Nginx by a deploy) or failed to download. Covers webpack's
 * `ChunkLoadError` and the dynamic-import messages of Chrome, Firefox and Safari, plus Vite's CSS preload error.
 */
export function isChunkLoadError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  if (error.name === "ChunkLoadError") return true;
  return /Failed to fetch dynamically imported module|error loading dynamically imported module|Importing a module script failed|Loading (CSS )?chunk [\w-]+ failed|Unable to preload CSS/i.test(
    error.message,
  );
}

/** Indirection so tests can observe reloads (jsdom's `location.reload` cannot be spied on). */
export const pageReload = { reload: () => window.location.reload() };

/** Reload once per cooldown window. Returns whether a reload was started. */
export function tryChunkReload(now: number = Date.now()): boolean {
  try {
    const last = Number(window.sessionStorage.getItem(CHUNK_RELOAD_KEY));
    if (Number.isFinite(last) && last > 0 && now - last < CHUNK_RELOAD_COOLDOWN_MS) return false;
    window.sessionStorage.setItem(CHUNK_RELOAD_KEY, String(now));
  } catch {
    // Without sessionStorage there is no loop guard: never reload automatically.
    return false;
  }
  pageReload.reload();
  return true;
}
