import { afterEach, describe, expect, it, vi } from "vitest";
import { overviewUrl } from "../dataScope";
import { consumeEarlyOverviewFetch, startEarlyOverviewFetch } from "../earlyOverview";

describe("earlyOverview", () => {
  afterEach(() => {
    consumeEarlyOverviewFetch();
    vi.restoreAllMocks();
  });

  it("propagates consumer AbortSignal so timeout/unmount aborts the prefetched overview request", async () => {
    let capturedSignal: AbortSignal | null | undefined;
    vi.spyOn(globalThis, "fetch").mockImplementation((_input, init) => {
      capturedSignal = init?.signal;
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    });

    startEarlyOverviewFetch();
    expect(vi.mocked(fetch).mock.calls.map(([input]) => String(input))).toEqual([overviewUrl("full")]);
    const consumerCtrl = new AbortController();
    const pending = consumeEarlyOverviewFetch(consumerCtrl.signal);
    expect(pending).not.toBeNull();
    expect(capturedSignal?.aborted).toBe(false);

    consumerCtrl.abort();
    expect(capturedSignal?.aborted).toBe(true);
    await expect(pending!).rejects.toMatchObject({ name: "AbortError" });
  });

  it("prefetches the scoped URL and discards it when the first load needs a different scope", () => {
    const signals: (AbortSignal | null | undefined)[] = [];
    const urls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      urls.push(String(input));
      signals.push(init?.signal);
      return new Promise<Response>(() => undefined);
    });

    startEarlyOverviewFetch("/api/v1/overview?include=payback");
    expect(urls).toEqual(["/api/v1/overview?include=payback"]);
    expect(consumeEarlyOverviewFetch(undefined, "/api/v1/overview")).toBeNull();
    expect(signals[0]?.aborted).toBe(true);
    // Consumed (and aborted) once — later loads fetch on their own.
    expect(consumeEarlyOverviewFetch(undefined, "/api/v1/overview")).toBeNull();

    startEarlyOverviewFetch("/api/v1/overview?include=payback");
    expect(consumeEarlyOverviewFetch(undefined, "/api/v1/overview?include=payback")).not.toBeNull();
    expect(signals[1]?.aborted).toBe(false);
  });
});
