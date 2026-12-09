import { afterEach, describe, expect, it, vi } from "vitest";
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
    const consumerCtrl = new AbortController();
    const pending = consumeEarlyOverviewFetch(consumerCtrl.signal);
    expect(pending).not.toBeNull();
    expect(capturedSignal?.aborted).toBe(false);

    consumerCtrl.abort();
    expect(capturedSignal?.aborted).toBe(true);
    await expect(pending!).rejects.toMatchObject({ name: "AbortError" });
  });
});
