import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LangProvider } from "../i18n";
import { utf8ToHex } from "../siwe";
import type { AuthSessionPayload } from "../types";
import { useWalletSession, WalletSessionProvider } from "../walletSession";

const ADDR = "0x4444444444444444444444444444444444444444";
const SIGNED_OUT: AuthSessionPayload = {
  authenticated: false,
  address: null,
  is_admin: false,
  admin_lock_enabled: true,
  expires_at_utc: null,
  available_accounts: [],
};
const SIGNED_IN: AuthSessionPayload = {
  authenticated: true,
  address: ADDR,
  is_admin: false,
  admin_lock_enabled: true,
  expires_at_utc: "2026-12-31 10:00 UTC",
  available_accounts: [{ address: ADDR, label: "Connected Wallet", default_network: "mainnet", source: "connected_wallet" }],
} as AuthSessionPayload;
const NONCE = {
  nonce: "0123456789abcdef0123456789abcdef",
  domain: "evil.example",
  uri: "https://evil.example",
  chain_id: 42161,
  issued_at: "2026-12-17T10:00:00Z",
  expiration_time: "2026-12-17T10:05:00Z",
};

interface Routes {
  session?: () => Response;
  nonce?: () => Response;
  verify?: () => Response;
  logout?: () => Response;
}

function stubFetch(routes: Routes = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = String(input);
    if (url.includes("/auth/session")) return routes.session?.() ?? new Response(JSON.stringify(SIGNED_OUT), { status: 200 });
    if (url.includes("/auth/nonce")) return routes.nonce?.() ?? new Response(JSON.stringify(NONCE), { status: 200 });
    if (url.includes("/auth/verify")) return routes.verify?.() ?? new Response(JSON.stringify(SIGNED_IN), { status: 200 });
    if (url.includes("/auth/logout")) return routes.logout?.() ?? new Response("{}", { status: 200 });
    return new Response("{}", { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function stubWallet(sign: (params: unknown[]) => Promise<unknown> = async () => "0xsig", chainId: unknown = "0xa4b1") {
  const request = vi.fn(async ({ method, params }: { method: string; params?: unknown[] }) => {
    if (method === "eth_requestAccounts") return [ADDR];
    if (method === "eth_chainId") return chainId;
    if (method === "personal_sign") return sign(params ?? []);
    throw new Error(`unexpected ${method}`);
  });
  Object.defineProperty(window, "ethereum", { configurable: true, writable: true, value: { request } });
  return request;
}

const withProvider = ({ children }: { children: ReactNode }) => (
  <LangProvider>
    <WalletSessionProvider>{children}</WalletSessionProvider>
  </LangProvider>
);

function expectedMessage(statement: string, domain: string, uri: string): string {
  return [
    `${domain} wants you to sign in with your Ethereum account:`,
    ADDR,
    "",
    statement,
    "",
    `URI: ${uri}`,
    "Version: 1",
    "Chain ID: 42161",
    `Nonce: ${NONCE.nonce}`,
    `Issued At: ${NONCE.issued_at}`,
    `Expiration Time: ${NONCE.expiration_time}`,
  ].join("\n");
}

describe("useWalletSession", () => {
  beforeEach(() => {
    window.localStorage.setItem("hl_desk_lang", "en");
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    Object.defineProperty(window, "ethereum", { configurable: true, writable: true, value: undefined });
  });

  it("restores the session once on mount and shares it between every consumer", async () => {
    const fetchMock = stubFetch({ session: () => new Response(JSON.stringify(SIGNED_IN), { status: 200 }) });
    const { result } = renderHook(() => ({ a: useWalletSession(), b: useWalletSession() }), { wrapper: withProvider });
    expect(result.current.a.loading).toBe(true);
    await waitFor(() => expect(result.current.a.session?.address).toBe(ADDR));
    expect(result.current.b.session).toBe(result.current.a.session);
    expect(result.current.a.loading).toBe(false);
    expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith("/api/v1/auth/session"))).toHaveLength(1);
  });

  it("happy path (live_account): nonce for the wallet chain, hex personal_sign of the unchanged SIWE text, verify", async () => {
    const fetchMock = stubFetch();
    const wallet = stubWallet();
    const { result } = renderHook(() => ({ a: useWalletSession(), b: useWalletSession() }), { wrapper: withProvider });
    await waitFor(() => expect(result.current.a.loading).toBe(false));

    let returned: AuthSessionPayload | null = null;
    await act(async () => {
      returned = await result.current.a.signIn("live_account");
    });

    expect(returned).toEqual(SIGNED_IN);
    expect(result.current.b.session).toEqual(SIGNED_IN);
    expect(result.current.a.busy).toBe(false);
    expect(fetchMock.mock.calls.some(([u]) => String(u) === "/api/v1/auth/nonce?chain_id=42161")).toBe(true);

    // jsdom runs on localhost, the local-dev branch where the nonce reply's domain / URI are used (outside local
    // dev the page's own host and origin are signed instead).
    expect(window.location.hostname).toBe("localhost");
    const message = expectedMessage(
      "Sign in to Hyperliquid Quant DeFi Live Desk (read-only portfolio session, zero gas).",
      NONCE.domain,
      NONCE.uri,
    );
    const signCalls = wallet.mock.calls.filter(([a]) => a.method === "personal_sign");
    expect(signCalls).toHaveLength(1);
    expect(signCalls[0][0].params).toEqual([utf8ToHex(message), ADDR]);
    // Only the SIWE login text is ever signed: no typed data, no transactions.
    expect(wallet.mock.calls.map(([a]) => a.method)).toEqual(["eth_requestAccounts", "eth_chainId", "personal_sign"]);

    const verify = fetchMock.mock.calls.find(([u]) => String(u).includes("/auth/verify"));
    expect(verify?.[1]).toMatchObject({ method: "POST", credentials: "same-origin" });
    expect(JSON.parse(String(verify?.[1]?.body))).toEqual({ address: ADDR, message, signature: "0xsig" });
  });

  it("happy path (api_token): plain-text personal_sign of the server-issued domain and URI", async () => {
    stubFetch();
    const wallet = stubWallet();
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await act(async () => {
      await result.current.signIn("api_token");
    });
    const message = expectedMessage(
      "Sign in to Hyperliquid Quant DeFi Live Desk (read-only API token & portfolio stats, zero gas).",
      NONCE.domain,
      NONCE.uri,
    );
    const signCall = wallet.mock.calls.find(([a]) => a.method === "personal_sign");
    expect(signCall?.[0].params).toEqual([message, ADDR]);
    expect(result.current.session?.authenticated).toBe(true);
  });

  it("live_account retries with the plain text only when the wallet rejects the hex payload", async () => {
    stubFetch();
    const sign = vi
      .fn<(params: unknown[]) => Promise<unknown>>()
      .mockRejectedValueOnce({ code: -32602 })
      .mockResolvedValueOnce("0xsig2");
    stubWallet(sign);
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await act(async () => {
      await result.current.signIn("live_account");
    });
    expect(sign).toHaveBeenCalledTimes(2);
    expect(String(sign.mock.calls[0][0][0]).startsWith("0x")).toBe(true);
    expect(String(sign.mock.calls[1][0][0])).toContain("wants you to sign in with your Ethereum account:");
  });

  it("logout posts to /auth/logout and signs every consumer out, keeping admin_lock_enabled", async () => {
    const fetchMock = stubFetch({ session: () => new Response(JSON.stringify(SIGNED_IN), { status: 200 }) });
    const { result } = renderHook(() => ({ a: useWalletSession(), b: useWalletSession() }), { wrapper: withProvider });
    await waitFor(() => expect(result.current.a.session?.authenticated).toBe(true));

    await act(async () => {
      await result.current.a.logout();
    });

    const logout = fetchMock.mock.calls.find(([u]) => String(u).includes("/auth/logout"));
    expect(logout?.[1]).toMatchObject({ method: "POST", credentials: "same-origin" });
    expect(result.current.b.session).toMatchObject({
      authenticated: false,
      address: null,
      is_admin: false,
      admin_lock_enabled: true,
      available_accounts: [],
    });
  });

  it("logout without network hides the wallet, says so, and ends the server session when the connection is back", async () => {
    let online = false;
    const fetchMock = stubFetch({
      session: () => new Response(JSON.stringify(SIGNED_IN), { status: 200 }),
      logout: () => {
        if (!online) throw new TypeError("Failed to fetch");
        return new Response("{}", { status: 200 });
      },
    });
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await waitFor(() => expect(result.current.session?.authenticated).toBe(true));
    await act(async () => {
      await expect(result.current.logout()).rejects.toThrow(/not confirmed the sign-out/);
    });
    expect(result.current.session?.authenticated).toBe(false);

    // A reload while still offline: the cookie is alive, and the wallet must not come back.
    const sessionCalls = () => fetchMock.mock.calls.filter(([u]) => String(u).includes("/auth/session")).length;
    const before = sessionCalls();
    const reloaded = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await waitFor(() => expect(reloaded.result.current.loading).toBe(false));
    expect(reloaded.result.current.session?.authenticated).toBe(false);
    expect(sessionCalls()).toBe(before);

    online = true;
    await act(async () => {
      window.dispatchEvent(new Event("online"));
    });
    await waitFor(() => expect(window.localStorage.getItem("hl_logout_pending")).toBeNull());
  });

  it("logout keeps the session and says so when the server refuses: its HttpOnly cookies are still there", async () => {
    stubFetch({
      session: () => new Response(JSON.stringify(SIGNED_IN), { status: 200 }),
      logout: () => new Response("Bad gateway", { status: 502 }),
    });
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await waitFor(() => expect(result.current.session?.authenticated).toBe(true));
    await act(async () => {
      await expect(result.current.logout()).rejects.toThrow(/still signed in|ещё в сессии/);
    });
    expect(result.current.session?.authenticated).toBe(true);
  });

  it("error: verify failure rejects with the backend detail and leaves the session signed out", async () => {
    stubFetch({ verify: () => new Response(JSON.stringify({ detail: "SIWE nonce expired" }), { status: 401 }) });
    stubWallet();
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await waitFor(() => expect(result.current.loading).toBe(false));
    await act(async () => {
      await expect(result.current.signIn("live_account")).rejects.toThrow("SIWE nonce expired");
    });
    expect(result.current.session?.authenticated).toBe(false);
    expect(result.current.busy).toBe(false);
  });

  it("error: profile-specific texts for a nonce failure, a rejected signature and a missing wallet", async () => {
    stubFetch({ nonce: () => new Response("{}", { status: 503 }) });
    stubWallet();
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await act(async () => {
      await expect(result.current.signIn("api_token")).rejects.toThrow("Failed to obtain SIWE nonce (HTTP 503)");
      await expect(result.current.signIn("live_account")).rejects.toThrow("Failed to obtain SIWE nonce from backend");
    });

    stubFetch();
    stubWallet(async () => {
      throw { code: 4001 };
    });
    await act(async () => {
      await expect(result.current.signIn("live_account")).rejects.toThrow("Signature request rejected in wallet");
    });

    Object.defineProperty(window, "ethereum", { configurable: true, writable: true, value: undefined });
    await act(async () => {
      await expect(result.current.signIn("api_token")).rejects.toThrow(/wallet extension not detected/);
      await expect(result.current.signIn("live_account")).rejects.toThrow(/No EIP-1193 wallet detected/);
    });
  });

  it("expire() after a 401 drops the address but keeps the rest of the session", async () => {
    stubFetch({ session: () => new Response(JSON.stringify(SIGNED_IN), { status: 200 }) });
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await waitFor(() => expect(result.current.session?.authenticated).toBe(true));
    act(() => result.current.expire());
    expect(result.current.session).toMatchObject({ authenticated: false, address: null, expires_at_utc: SIGNED_IN.expires_at_utc });
  });

  it("a slow session probe never overwrites a newer sign-in", async () => {
    let releaseProbe: (r: Response) => void = () => undefined;
    stubFetch({ session: () => new Response(JSON.stringify(SIGNED_OUT), { status: 200 }) });
    const fetchMock = vi.mocked(globalThis.fetch);
    const base = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation((input, init) =>
      String(input).includes("/auth/session")
        ? new Promise<Response>((resolve) => {
            releaseProbe = resolve;
          })
        : base(input, init),
    );
    stubWallet();
    const { result } = renderHook(() => useWalletSession(), { wrapper: withProvider });
    await act(async () => {
      await result.current.signIn("live_account");
    });
    await act(async () => {
      releaseProbe(new Response(JSON.stringify(SIGNED_OUT), { status: 200 }));
    });
    expect(result.current.session?.address).toBe(ADDR);
  });

  it("outside a provider each component gets its own store that does not probe until asked", async () => {
    const fetchMock = stubFetch();
    const { result } = renderHook(() => useWalletSession(), { wrapper: LangProvider });
    expect(fetchMock).not.toHaveBeenCalled();
    act(() => result.current.ensureLoaded());
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
