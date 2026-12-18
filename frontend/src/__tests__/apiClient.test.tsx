import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { ApiError, apiErrorMessage, apiFetch, apiJson, isAbortError } from "../apiClient";
import { ApiWorkspace } from "../components/ApiWorkspace";
import { LangProvider } from "../i18n";

const SIGNED_OUT = {
  authenticated: false,
  address: null,
  is_admin: false,
  admin_lock_enabled: false,
  expires_at_utc: null,
  available_accounts: [],
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("apiClient", () => {
  it("applies same-origin credentials and no-store cache by default and keeps caller options", async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const ctrl = new AbortController();

    await apiFetch("/api/v1/overview", { signal: ctrl.signal, headers: { "If-None-Match": 'W/"x"' } });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/overview");
    expect(init).toMatchObject({ credentials: "same-origin", cache: "no-store", headers: { "If-None-Match": 'W/"x"' } });
    expect(init?.signal).toBe(ctrl.signal);
  });

  it("serialises `json` bodies with a JSON content type", async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    await apiFetch("/api/v1/auth/api-token", { method: "POST", json: { ttl_days: 30 } });

    const init = fetchMock.mock.calls[0][1];
    expect(init).toMatchObject({ method: "POST", credentials: "same-origin", body: '{"ttl_days":30}' });
    expect(init?.headers).toEqual({ "Content-Type": "application/json" });
    expect(init).not.toHaveProperty("json");
  });

  it("parses JSON and raises a typed ApiError with the backend detail on non-2xx", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.endsWith("/ok")
          ? new Response(JSON.stringify({ value: 7 }), { status: 200 })
          : new Response(JSON.stringify({ detail: "Wallet session required" }), { status: 401 }),
      ),
    );

    await expect(apiJson<{ value: number }>("/api/v1/ok")).resolves.toEqual({ value: 7 });
    const err = await apiJson("/api/v1/denied").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 401, url: "/api/v1/denied", detail: "Wallet session required", message: "HTTP 401" });
    expect(apiErrorMessage(err)).toBe("Wallet session required");
    expect(apiErrorMessage(new ApiError(503, "/x", null))).toBe("HTTP 503");
  });

  it("keeps `detail` null when the error body is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("Bad Gateway", { status: 502 })));
    const err = (await apiJson("/api/v1/overview").catch((e: unknown) => e)) as ApiError;
    expect(err.detail).toBeNull();
    expect(err.message).toBe("HTTP 502");
  });

  it("propagates aborts as AbortError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_url: string, init?: RequestInit) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
          }),
      ),
    );
    const ctrl = new AbortController();
    const pending = apiJson("/api/v1/activity", { signal: ctrl.signal }).catch((e: unknown) => e);
    ctrl.abort();
    expect(isAbortError(await pending)).toBe(true);
  });
});

describe("every same-origin API call goes through apiClient", () => {
  // Source guard: components must not call `fetch` directly. A call that deliberately bypasses the client
  // has to be listed here with the reason.
  const RAW_FETCH_ALLOWED: Record<string, string> = {
    "../apiClient.ts": "the client itself",
  };

  it("has no raw fetch() calls outside apiClient.ts", () => {
    const sources = import.meta.glob(["../**/*.ts", "../**/*.tsx", "!../__tests__/**", "!../test/**"], {
      query: "?raw",
      import: "default",
      eager: true,
    }) as Record<string, string>;
    expect(Object.keys(sources).length).toBeGreaterThan(20);
    const offenders = Object.entries(sources)
      .filter(([path]) => !(path in RAW_FETCH_ALLOWED))
      .filter(([, src]) => /(^|[^\w.$])fetch\s*\(/m.test(src.replace(/\/\/.*$|\/\*[\s\S]*?\*\//gm, "")))
      .map(([path]) => path);
    expect(offenders).toEqual([]);
  });

  it("App sends every request with same-origin credentials and no-store", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/v1/auth/session")) return new Response(JSON.stringify(SIGNED_OUT), { status: 200 });
      if (url.includes("/build-info.json")) {
        return new Response(JSON.stringify({ service: "hl-frontend", sha: "abc", built_at: "t" }), { status: 200 });
      }
      if (url.includes("/api/v1/overview")) {
        return new Response(JSON.stringify({ generated_at_utc: "2026-12-17 10:00 UTC" }), { status: 200 });
      }
      return new Response("{}", { status: 404 });
    });
    render(<App />);
    await waitFor(() => {
      const urls = fetchSpy.mock.calls.map(([u]) => String(u));
      expect(urls.some((u) => u.includes("/api/v1/overview"))).toBe(true);
      expect(urls.some((u) => u.includes("/api/v1/auth/session"))).toBe(true);
      expect(urls.some((u) => u.includes("/build-info.json"))).toBe(true);
    });
    for (const [url, init] of fetchSpy.mock.calls) {
      expect(typeof url, String(url)).toBe("string");
      expect(init, String(url)).toMatchObject({ credentials: "same-origin", cache: "no-store" });
    }
  });

  it("ApiWorkspace sign-in, token mint, token verify and logout all use same-origin credentials", async () => {
    const addr = "0x3333333333333333333333333333333333333333";
    Object.defineProperty(window, "ethereum", {
      configurable: true,
      value: {
        request: vi.fn(async ({ method }: { method: string }) => {
          if (method === "eth_requestAccounts") return [addr];
          if (method === "eth_chainId") return "0x1";
          if (method === "personal_sign") return "0xsig";
          return null;
        }),
      },
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/auth/session")) return new Response(JSON.stringify(SIGNED_OUT), { status: 200 });
      if (url.includes("/auth/nonce")) {
        return new Response(
          JSON.stringify({
            nonce: "n".repeat(32),
            domain: "localhost",
            uri: "http://localhost",
            chain_id: 1,
            issued_at: "2026-12-17T10:00:00Z",
            expiration_time: "2026-12-17T10:05:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/auth/verify")) {
        return new Response(JSON.stringify({ ...SIGNED_OUT, authenticated: true, address: addr }), { status: 200 });
      }
      if (url.includes("/auth/api-token/current")) return new Response(JSON.stringify({ present: false }), { status: 200 });
      if (url.includes("/auth/api-token/verify")) {
        return new Response(
          JSON.stringify({ valid: true, scope: "stats:read", address: addr, is_admin: false, expires_at_utc: "x" }),
          { status: 200 },
        );
      }
      if (url.includes("/auth/api-token")) {
        return new Response(
          JSON.stringify({
            token: "hlro_a.b",
            token_preview: "hlro_a...b",
            scope: "stats:read",
            address: addr,
            is_admin: false,
            ttl_days: 30,
            issued_at_utc: "x",
            expires_at_utc: "y",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/auth/logout")) return new Response(JSON.stringify({ ok: true }), { status: 200 });
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <LangProvider>
        <ApiWorkspace />
      </LangProvider>,
    );
    fireEvent.click(await screen.findByRole("button", { name: /Sign In with MetaMask/i }));
    fireEvent.click(await screen.findByRole("button", { name: /Generate Read-Only Token/i }));
    await screen.findByTestId("api-token-value");
    fireEvent.click(screen.getByRole("button", { name: /^Verify$/i }));
    await screen.findByText(/Token valid/i);
    fireEvent.click(screen.getByRole("button", { name: /Sign out|Log out|Logout/i }));
    await waitFor(() => expect(fetchMock.mock.calls.some(([u]) => String(u).includes("/auth/logout"))).toBe(true));

    const paths = fetchMock.mock.calls.map(([u]) => String(u).split("?")[0]);
    for (const p of [
      "/api/v1/auth/session",
      "/api/v1/auth/nonce",
      "/api/v1/auth/verify",
      "/api/v1/auth/api-token",
      "/api/v1/auth/api-token/verify",
      "/api/v1/auth/logout",
    ]) {
      expect(paths).toContain(p);
    }
    for (const [url, init] of fetchMock.mock.calls) {
      expect(init, String(url)).toMatchObject({ credentials: "same-origin", cache: "no-store" });
    }
    const verifyInit = fetchMock.mock.calls.find(([u]) => String(u).includes("/api-token/verify"))?.[1];
    expect(verifyInit?.headers).toEqual({ Authorization: "Bearer hlro_a.b" });
  });
});
