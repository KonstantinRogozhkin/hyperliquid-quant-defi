/**
 * Interval polling that pauses while the tab is hidden.
 *
 * Ticks that fall while `document.visibilityState === "hidden"` are skipped; if at least one was
 * skipped, a single catch-up tick runs as soon as the tab becomes visible again, so a returning user
 * never sees data older than one interval without hammering the API from background tabs.
 *
 * Returns a cleanup function (clears the interval and the visibility listener) for use in effects.
 */
export function startVisiblePolling(tick: () => void, intervalMs: number): () => void {
  let missed = false;
  const id = window.setInterval(() => {
    if (document.visibilityState === "hidden") {
      missed = true;
      return;
    }
    tick();
  }, intervalMs);
  const onVisibility = () => {
    if (document.visibilityState !== "visible" || !missed) return;
    missed = false;
    tick();
  };
  document.addEventListener("visibilitychange", onVisibility);
  return () => {
    window.clearInterval(id);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}
