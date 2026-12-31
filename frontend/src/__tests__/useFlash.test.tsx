import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useFlash } from "../useFlash";

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

it("turns itself off after the given time", () => {
  const { result } = renderHook(() => useFlash(1500));
  act(() => result.current[1](true));
  expect(result.current[0]).toBe(true);
  act(() => void vi.advanceTimersByTime(1499));
  expect(result.current[0]).toBe(true);
  act(() => void vi.advanceTimersByTime(1));
  expect(result.current[0]).toBe(false);
});

it("leaves no timer behind when the page is closed", () => {
  const { result, unmount } = renderHook(() => useFlash(1500));
  act(() => result.current[1](true));
  unmount();
  expect(vi.getTimerCount()).toBe(0);
});
