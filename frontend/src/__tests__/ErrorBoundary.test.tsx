import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { lazy, Suspense } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import {
  CHUNK_RELOAD_COOLDOWN_MS,
  CHUNK_RELOAD_KEY,
  ErrorBoundary,
  isChunkLoadError,
  pageReload,
} from "../components/ErrorBoundary";

function chunkError(): Error {
  return new TypeError("Failed to fetch dynamically imported module: https://hl.example.com/assets/ApiWorkspace-0ld.js");
}

/** A fresh lazy component per call: React.lazy caches the rejected import on the instance. */
function brokenChunk() {
  return lazy(() => Promise.reject(chunkError()));
}

describe("scoped ErrorBoundary", () => {
  beforeEach(() => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    window.sessionStorage.clear();
  });
  afterEach(() => {
    window.sessionStorage.clear();
    vi.unstubAllGlobals();
  });

  it("recognises chunk-load failures from every browser and nothing else", () => {
    expect(isChunkLoadError(chunkError())).toBe(true);
    expect(isChunkLoadError(new TypeError("error loading dynamically imported module"))).toBe(true);
    expect(isChunkLoadError(new TypeError("Importing a module script failed."))).toBe(true);
    expect(isChunkLoadError(Object.assign(new Error("Loading chunk 42 failed."), { name: "ChunkLoadError" }))).toBe(true);
    expect(isChunkLoadError(new Error("Unable to preload CSS for /assets/x.css"))).toBe(true);
    expect(isChunkLoadError(new TypeError("Cannot read properties of undefined (reading 'map')"))).toBe(false);
    expect(isChunkLoadError("Failed to fetch dynamically imported module")).toBe(false);
  });

  it("a crash inside one workspace keeps the navigation and topbar, and Home recovers", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    window.history.replaceState(null, "", "/portfolios");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify({ generated_at_utc: "2026-12-17 10:00 UTC" }), { status: 200 });
      }
      // Unexpected shape: `portfolios` is not an array, so the compare page throws while rendering.
      if (url.endsWith("/api/v1/portfolios")) return new Response(JSON.stringify({ portfolios: "oops" }), { status: 200 });
      return new Response("{}", { status: 404 });
    });

    render(<App />);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("This section failed to render");
    const nav = screen.getByRole("navigation", { name: /Dashboard sections/i });
    expect(within(nav).getAllByRole("button").length).toBeGreaterThan(3);
    expect(screen.getByRole("heading", { name: /Hyperliquid Quant DeFi/ })).toBeInTheDocument();

    fireEvent.click(within(alert).getByRole("button", { name: "Back to Home" }));
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    expect(window.location.pathname).toBe("/");
    expect(await screen.findByTestId("home-workspace")).toBeInTheDocument();
  });

  it("shows RU texts and resets when the route changes", () => {
    let explode = true;
    function Section() {
      if (explode) throw new Error("bad payload");
      return <p>section ok</p>;
    }
    const view = (route: string) => (
      <ErrorBoundary scope="section" lang="ru" resetKeys={[route]} onHome={() => undefined}>
        <Section />
      </ErrorBoundary>
    );
    const { rerender } = render(view("radar"));
    expect(screen.getByRole("alert")).toHaveTextContent("Не удалось отобразить раздел");
    expect(screen.getByRole("button", { name: "На главную" })).toBeInTheDocument();
    explode = false;
    rerender(view("system"));
    expect(screen.getByText("section ok")).toBeInTheDocument();
  });

  it("a missing chunk reloads the page once, then offers a manual reload instead of looping", async () => {
    const reload = vi.spyOn(pageReload, "reload").mockImplementation(() => undefined);
    const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);

    const Broken1 = brokenChunk();
    const first = render(
      <ErrorBoundary scope="section" lang="en">
        <Suspense fallback={null}>
          <Broken1 />
        </Suspense>
      </ErrorBoundary>,
    );
    expect(await screen.findByTestId("chunk-reload")).toHaveTextContent("A new version of the desk is available");
    expect(reload).toHaveBeenCalledTimes(1);
    expect(window.sessionStorage.getItem(CHUNK_RELOAD_KEY)).toBe("1000000");
    first.unmount();

    // The "reloaded" page still cannot load the chunk: no second automatic reload.
    now.mockReturnValue(1_000_000 + 30_000);
    const Broken2 = brokenChunk();
    render(
      <ErrorBoundary scope="section" lang="ru">
        <Suspense fallback={null}>
          <Broken2 />
        </Suspense>
      </ErrorBoundary>,
    );
    const box = await screen.findByTestId("chunk-reload");
    expect(box).toHaveTextContent("Доступна новая версия дашборда");
    expect(reload).toHaveBeenCalledTimes(1);

    // The user can still reload by hand.
    await act(async () => {
      fireEvent.click(within(box).getByRole("button", { name: "Перезагрузить" }));
    });
    expect(reload).toHaveBeenCalledTimes(2);
    expect(CHUNK_RELOAD_COOLDOWN_MS).toBeGreaterThan(30_000);
  });

  it("never reloads automatically when sessionStorage is unavailable", async () => {
    const reload = vi.spyOn(pageReload, "reload").mockImplementation(() => undefined);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("denied", "SecurityError");
    });
    const Broken = brokenChunk();
    render(
      <ErrorBoundary scope="modal" lang="en" onClose={() => undefined}>
        <Suspense fallback={null}>
          <Broken />
        </Suspense>
      </ErrorBoundary>,
    );
    expect(await screen.findByTestId("chunk-reload")).toBeInTheDocument();
    expect(reload).not.toHaveBeenCalled();
  });
});
