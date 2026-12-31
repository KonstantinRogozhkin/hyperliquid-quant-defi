import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { API_ENDPOINTS, ApiWorkspace, buildApiDocsMarkdown } from "../components/ApiWorkspace";
import { LangProvider } from "../i18n";

describe("ApiWorkspace", () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("authenticates via MetaMask SIWE, mints & verifies a read-only token without browser storage, and copies MD docs", async () => {
    const addr = "0x1111111111111111111111111111111111111111";
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });

    const ethRequest = vi.fn(async ({ method }: { method: string }) => {
      if (method === "eth_requestAccounts") return [addr];
      if (method === "eth_chainId") return "0x1";
      if (method === "personal_sign") return "0xdeadbeef";
      return null;
    });
    Object.defineProperty(window, "ethereum", {
      configurable: true,
      value: { request: ethRequest },
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/v1/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: false,
            address: null,
            is_admin: false,
            admin_lock_enabled: false,
            expires_at_utc: null,
            available_accounts: [],
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/auth/nonce")) {
        return new Response(
          JSON.stringify({
            nonce: "a".repeat(50),
            domain: "localhost",
            uri: "http://localhost",
            chain_id: 1,
            issued_at: "2026-12-01T15:00:00Z",
            expiration_time: "2026-12-01T15:05:00Z",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/auth/verify")) {
        return new Response(
          JSON.stringify({
            authenticated: true,
            address: addr,
            is_admin: false,
            admin_lock_enabled: false,
            expires_at_utc: "2026-12-15 15:00 UTC",
            available_accounts: [],
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/auth/api-token/current")) {
        return new Response(JSON.stringify({ present: false }), { status: 200 });
      }
      if (url.includes("/api/v1/auth/api-token/verify")) {
        return new Response(
          JSON.stringify({
            valid: true,
            scope: "stats:read",
            address: addr,
            is_admin: false,
            expires_at_utc: "2026-12-31 15:00 UTC",
          }),
          { status: 200 },
        );
      }
      if (url.includes("/api/v1/auth/api-token")) {
        return new Response(
          JSON.stringify({
            token: "hlro_testpayload.testsig",
            token_preview: "hlro_testpay...estsig",
            scope: "stats:read",
            address: addr,
            is_admin: false,
            ttl_days: 30,
            issued_at_utc: "2026-12-01 15:00 UTC",
            expires_at_utc: "2026-12-31 15:00 UTC",
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <LangProvider>
        <ApiWorkspace walletSession={null} />
      </LangProvider>,
    );

    const signBtn = await screen.findByRole("button", { name: /Sign In with MetaMask/i });
    fireEvent.click(signBtn);

    const genBtn = await screen.findByRole("button", { name: /Generate Read-Only Token/i });
    fireEvent.click(genBtn);

    const tokEl = await screen.findByTestId("api-token-value");
    expect(tokEl.textContent).toBe("hlro_testpayload.testsig");

    // Token must never be persisted to localStorage or sessionStorage
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);

    // Verify token button
    fireEvent.click(screen.getByRole("button", { name: /^Verify$/i }));
    await screen.findByText(/Token valid/i);

    // Copy Markdown docs button
    fireEvent.click(screen.getByRole("button", { name: /Copy Docs \(\.md\)/i }));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    const copiedMd = String(writeText.mock.calls.at(-1)?.[0] ?? "");
    // The docs are pasted into chats: without a separate choice they carry the placeholder, not the token.
    expect(copiedMd).not.toContain("hlro_testpay");
    expect(copiedMd).toContain("<YOUR_READ_ONLY_TOKEN>");
    expect(copiedMd).toContain("/api/v1/live/account");
    expect(copiedMd).toContain("/api/v1/trades");
    expect(copiedMd).toContain("/api/v1/trades/{trade_id}/timeline");
    expect(copiedMd).toContain("/api/v1/diagnostics/doctor");
    expect(copiedMd).toContain("/api/v1/diagnostics/gates");
    expect(copiedMd).toContain("/api/v1/mm/diagnostics");
    expect(copiedMd).toContain("/api/v1/live/reconciliation-bridge");
    expect(copiedMd).toContain("/api/v1/strategies/{strategy_id}");
    expect(copiedMd).toContain("/api/v1/strategies/{strategy_id}/export.csv");
    expect(copiedMd).toContain("/api/v1/build-info.json");

    fireEvent.click(screen.getByRole("checkbox", { name: /Put my token into the file/i }));
    fireEvent.click(screen.getByRole("button", { name: /Docs Copied|Copy Docs/i }));
    await waitFor(() => expect(String(writeText.mock.calls.at(-1)?.[0])).toContain("hlro_testpayload.testsig"));

    // Hiding the token also masks it in the Markdown preview
    fireEvent.click(screen.getByRole("button", { name: /^Hide$/i }));
    const previewEl = screen.getByTestId("api-docs-markdown-preview");
    expect(previewEl.textContent).not.toContain("hlro_testpayload.testsig");
    expect(previewEl.textContent).toContain("hlro_testpay...estsig");
  });

  it("restores the signed-in wallet's last token from the HttpOnly cookie endpoint after a reload", async () => {
    const addr = "0x2222222222222222222222222222222222222222";
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/v1/auth/api-token/current")) {
        return new Response(
          JSON.stringify({
            present: true,
            token: "hlro_restoredpayload.restoredsig",
            token_preview: "hlro_restore...redsig",
            scope: "stats:read",
            address: addr,
            is_admin: false,
            ttl_days: 30,
            issued_at_utc: "2026-12-01 15:00 UTC",
            expires_at_utc: "2026-12-31 15:00 UTC",
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const session = {
      authenticated: true,
      address: addr,
      is_admin: false,
      admin_lock_enabled: false,
      expires_at_utc: "2026-12-15 15:00 UTC",
      available_accounts: [],
    };
    const { rerender } = render(
      <LangProvider>
        <ApiWorkspace walletSession={session} />
      </LangProvider>,
    );

    // Restored token is masked by default and can be revealed
    const tokEl = await screen.findByTestId("api-token-value");
    expect(tokEl.textContent).toBe("hlro_restore...redsig");
    fireEvent.click(screen.getByRole("button", { name: /^Show$/i }));
    expect(screen.getByTestId("api-token-value").textContent).toBe("hlro_restoredpayload.restoredsig");
    expect(screen.getByRole("button", { name: /Regenerate Read-Only Token/i })).toBeTruthy();
    expect(fetchMock.mock.calls.some(([u]) => String(u).includes("/api/v1/auth/api-token/current"))).toBe(true);
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);

    // Signing out elsewhere (session prop flips to unauthenticated) hides the token
    rerender(
      <LangProvider>
        <ApiWorkspace walletSession={{ ...session, authenticated: false, address: null }} />
      </LangProvider>,
    );
    await waitFor(() => expect(screen.queryByTestId("api-token-value")).toBeNull());
  });

  it("escapes pipe separators in Markdown endpoint table cells so every row preserves 5 columns", () => {
    for (const lang of ["en", "ru"] as const) {
      const md = buildApiDocsMarkdown("https://hl.rogozhkin.com/", lang);
      const tableRows = md
        .split("\n")
        .filter((line) => line.startsWith("| `GET` |") || line.startsWith("| `POST` |"));

      expect(tableRows).toHaveLength(API_ENDPOINTS.length);

      for (let i = 0; i < API_ENDPOINTS.length; i += 1) {
        const ep = API_ENDPOINTS[i];
        const row = tableRows[i];
        // Split only on unescaped `|` separators so escaped `\|` stays inside its cell
        const unescapedCells = row
          .slice(1, -1)
          .split(/(?<!\\)\|/)
          .map((cell) => cell.trim());

        expect(unescapedCells).toHaveLength(5);
        expect(unescapedCells[1]).toBe(`\`${ep.path}\``);
        expect(unescapedCells[4]).toBe(lang === "ru" ? ep.summaryRu : ep.summaryEn);
        if (ep.params?.includes("|")) {
          expect(unescapedCells[3]).toContain("\\|");
        }
      }

      expect(md).toContain("`window=itd\\|7d\\|24h\\|since_deploy, epoch_id=...`");
    }
  });

  it("documents 14 /trades strategies, 17 arb venues, missing query params, and optional Bearer auth on /metrics", () => {
    const byPath = new Map(API_ENDPOINTS.map((ep) => [ep.path, ep]));
    const trades = byPath.get("/api/v1/trades");
    const strategies = (trades?.params ?? "").match(/strategy=([^,]+)/)?.[1]?.split("|") ?? [];
    expect(strategies).toHaveLength(14);
    expect(strategies).toContain("xs_funding_vr_paper");
    expect(strategies).toContain("listing_short_paper");
    expect(strategies).toContain("promoted_alpha_pool_paper");
    expect(byPath.get("/api/v1/promoted-alphas")).toBeDefined();

    expect(byPath.get("/api/v1/overview")?.params).toBe("include=all|summary|anomalies|scheduler|payback, view=desk");
    expect(byPath.get("/api/v1/scanner/pair-history")?.params).toContain("short=");
    expect(byPath.get("/api/v1/scanner/pair-history")?.params).toContain("long=");
    expect(byPath.get("/api/v1/scanner/pair-history")?.params).toContain("source=persistence|live");
    expect(byPath.get("/api/v1/live/arb-depth")?.params).toContain("force=false");
    expect(byPath.get("/api/v1/live/arb-history")?.params).toContain("venue=bybit|v1:v2");
    expect(byPath.get("/api/v1/live/arb-history")?.params).toContain("force=false");

    const spreads = byPath.get("/api/v1/live/arb-spreads");
    expect(spreads?.summaryEn).toContain("17 venues");
    expect(spreads?.summaryEn).toContain("Gate.io");
    expect(spreads?.summaryEn).toContain("GRVT");
    expect(spreads?.summaryRu).toContain("17 площадкам");

    const metrics = byPath.get("/api/v1/metrics");
    expect(metrics?.auth).toBe("optional_bearer");
    expect(metrics?.summaryEn).toContain("HL_METRICS_BEARER_TOKEN");
    expect(metrics?.summaryRu).toContain("HL_METRICS_BEARER_TOKEN");
    expect(buildApiDocsMarkdown("https://hl.rogozhkin.com", "en")).toContain("Optional Bearer");
    expect(buildApiDocsMarkdown("https://hl.rogozhkin.com", "ru")).toContain("опц. Bearer");
  });
});
