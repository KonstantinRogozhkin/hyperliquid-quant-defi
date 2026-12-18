/**
 * Interval polling that pauses while the tab is hidden.
 *
 * Ticks that fall while `document.visibilityState === "hidden"` are skipped; if at least one was
 * skipped, a single catch-up tick runs as soon as the tab becomes visible again, so a returning user
 * never sees data older than one interval without hammering the API from background tabs.
 *
 * With `refreshOnVisible: true` every return to the tab ticks once, whether or not a tick was skipped
 * (for the main desk refresh and the live wallet, where a returning user expects current numbers at once).
 *
 * Returns a cleanup function (clears the interval and the visibility listener) for use in effects.
 */
export function startVisiblePolling(
  tick: () => void,
  intervalMs: number,
  { refreshOnVisible = false }: { refreshOnVisible?: boolean } = {},
): () => void {
  let missed = false;
  const id = window.setInterval(() => {
    if (document.visibilityState === "hidden") {
      missed = true;
      return;
    }
    tick();
  }, intervalMs);
  const onVisibility = () => {
    if (document.visibilityState !== "visible" || !(missed || refreshOnVisible)) return;
    missed = false;
    tick();
  };
  document.addEventListener("visibilitychange", onVisibility);
  return () => {
    window.clearInterval(id);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}
