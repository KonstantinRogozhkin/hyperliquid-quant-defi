import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { startVisiblePolling } from "../visibilityPolling";

function setVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
  document.dispatchEvent(new Event("visibilitychange"));
}

describe("startVisiblePolling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    setVisibility("visible");
  });
  afterEach(() => {
    vi.useRealTimers();
    setVisibility("visible");
  });

  it("ticks every interval while visible", () => {
    const tick = vi.fn();
    const stop = startVisiblePolling(tick, 1000);
    vi.advanceTimersByTime(3000);
    expect(tick).toHaveBeenCalledTimes(3);
    stop();
  });

  it("skips ticks while hidden and catches up exactly once when visible again", () => {
    const tick = vi.fn();
    const stop = startVisiblePolling(tick, 1000);
    setVisibility("hidden");
    vi.advanceTimersByTime(5000);
    expect(tick).not.toHaveBeenCalled();
    setVisibility("visible");
    expect(tick).toHaveBeenCalledTimes(1);
    // A second visibility event with nothing missed does not refetch.
    setVisibility("visible");
    expect(tick).toHaveBeenCalledTimes(1);
    stop();
  });

  it("does not refetch on a quick hide/show with no missed tick", () => {
    const tick = vi.fn();
    const stop = startVisiblePolling(tick, 1000);
    setVisibility("hidden");
    vi.advanceTimersByTime(500);
    setVisibility("visible");
    expect(tick).not.toHaveBeenCalled();
    stop();
  });

  it("with refreshOnVisible ticks on every return to the tab, even without a missed tick", () => {
    const tick = vi.fn();
    const stop = startVisiblePolling(tick, 1000, { refreshOnVisible: true });
    setVisibility("hidden");
    vi.advanceTimersByTime(500);
    setVisibility("visible");
    expect(tick).toHaveBeenCalledTimes(1);
    setVisibility("hidden");
    vi.advanceTimersByTime(3000);
    expect(tick).toHaveBeenCalledTimes(1);
    setVisibility("visible");
    expect(tick).toHaveBeenCalledTimes(2);
    stop();
  });

  it("stops the interval and the visibility listener on cleanup", () => {
    const tick = vi.fn();
    const stop = startVisiblePolling(tick, 1000);
    setVisibility("hidden");
    vi.advanceTimersByTime(1000);
    stop();
    setVisibility("visible");
    vi.advanceTimersByTime(5000);
    expect(tick).not.toHaveBeenCalled();
  });
});
