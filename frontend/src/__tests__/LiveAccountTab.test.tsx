import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { MarketRadarWorkspace } from "../components/MarketRadarWorkspace";
import { LangProvider } from "../i18n";
import type { OverviewPayload } from "../types";
import { UI_FEATURES } from "../uiMode";

/** The build ships with Simple mode switched off; tests of the Simple shell turn it on. */
function enableSimpleMode() {
  UI_FEATURES.simpleMode = true;
  window.localStorage.setItem("hl_desk_ui_mode", "simple");
}

const TEST_WALLET = "0x71C7656EC7ab88b098defB751B7401B5f6d8976F";

afterEach(() => {
  UI_FEATURES.simpleMode = false;
  vi.restoreAllMocks();
  delete window.ethereum;
  window.localStorage.clear();
});

describe("4-Workspace UX v2, Simple/PRO mode & MetaMask SIWE", () => {
  it("opens on Demo Portfolio with zero live API calls, scans live spreads in Market Radar, and connects MetaMask in Real Wallet mode", async () => {
    enableSimpleMode();
    window.localStorage.setItem("hl_desk_lang", "en");

    let isSignedIn = false;
    const personalSignCalls: unknown[][] = [];

    window.ethereum = {
      request: vi.fn(async ({ method, params }) => {
        if (method === "eth_requestAccounts") return [TEST_WALLET];
        if (method === "eth_chainId") return "0x1";
        if (method === "personal_sign") {
          personalSignCalls.push(params ?? []);
          return "0xdeadbeefsignature";
        }
        return null;
      }),
    };

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;

      if (url.includes("/api/v1/overview")) {
        return new Response(
          JSON.stringify({
            generated_at_utc: "2026-11-30 17:30 UTC",
            build_info: { service: "hl-backend", sha: "cd925848", built_at: "2026-11-30T17:00:00Z" },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/build-info.json")) {
        return new Response(
          JSON.stringify({ service: "hl-frontend", sha: "cd925848", built_at: "2026-11-30T17:00:00Z" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/analytics")) {
        return new Response(
          JSON.stringify({
            generated_at_utc: "2026-11-30T17:30:00Z",
            leaderboard: [],
            curves: {},
            correlation: { ids: [], matrix: [], overlap_days: 0 },
            market_exposure: {},
            risk_exposure: {
              leverage_by_strategy: [],
              venue_concentration: [],
              asset_tier_concentration: [],
              total_nav_guard_triggers: 0,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: isSignedIn,
            address: isSignedIn ? TEST_WALLET : null,
            is_admin: isSignedIn,
            admin_lock_enabled: true,
            expires_at_utc: isSignedIn ? "2026-12-14 17:30 UTC" : null,
            available_accounts: isSignedIn
              ? [{ address: TEST_WALLET, label: "Connected Wallet", default_network: "mainnet", source: "connected_wallet" }]
              : [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/auth/nonce")) {
        return new Response(
          JSON.stringify({
            nonce: "0123456789abcdef0123456789abcdef",
            domain: "hl.example.com",
            uri: "https://hl.example.com",
            chain_id: 1,
            version: "1",
            issued_at: "2026-11-30T17:30:00Z",
            expiration_time: "2026-11-30T17:35:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/auth/verify") && init?.method === "POST") {
        isSignedIn = true;
        return new Response(
          JSON.stringify({
            authenticated: true,
            address: TEST_WALLET,
            is_admin: true,
            admin_lock_enabled: true,
            expires_at_utc: "2026-12-14 17:30 UTC",
            available_accounts: [
              { address: TEST_WALLET, label: "Connected Wallet", default_network: "mainnet", source: "connected_wallet" },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/live/arb-spreads")) {
        return new Response(
          JSON.stringify({
            observed_at_utc: "2026-11-30 17:30:05 UTC",
            observed_at_ms: 1795887005000,
            cache_hit: false,
            cache_age_s: 0,
            cache_ttl_s: 4,
            hl_markets_count: 150,
            venues_ok: ["hyperliquid", "binance", "lighter"],
            venues_failed: {},
            price_mismatch_count: 3,
            total_candidates: 2,
            count: 2,
            rows: [
              {
                coin: "TRUMP",
                venue: "lighter",
                venue_label: "Lighter",
                venue_type: "DEX",
                direction: "Short HL / Long Lighter",
                short_hl: true,
                hl_mark_px: 12.5,
                venue_mark_px: 12.48,
                favorable_basis_bps: 16.0,
                hl_apr_pct: 80.0,
                venue_apr_pct: 8.0,
                spread_apr_pct: 72.0,
                rt_cost_bps: 9.0,
                breakeven_hours: 1.1,
                hl_vol_m: 45.2,
                venue_vol_m: 18.4,
                hl_oi_m: 22.0,
                venue_oi_m: 9.5,
              },
              {
                coin: "ETH",
                venue: "binance",
                venue_label: "Binance",
                venue_type: "CEX",
                direction: "Long HL / Short Binance",
                short_hl: false,
                hl_mark_px: 3049.0,
                venue_mark_px: 3051.0,
                favorable_basis_bps: 6.6,
                hl_apr_pct: 4.5,
                venue_apr_pct: 29.5,
                spread_apr_pct: 25.0,
                rt_cost_bps: 14.0,
                breakeven_hours: 4.9,
                hl_vol_m: 310.0,
                venue_vol_m: 980.0,
                hl_oi_m: 410.0,
                venue_oi_m: 1200.0,
                risk_flags: ["PRICE_GAP"],
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/live/account")) {
        return new Response(
          JSON.stringify({
            observed_at_utc: "2026-11-30 17:30:06 UTC",
            observed_at_ms: 1795887006000,
            network: "mainnet",
            account_address: TEST_WALLET,
            account_mode: "unifiedAccount",
            is_unified_account: true,
            degraded_sections: [],
            cache_hit: false,
            cache_age_s: 0,
            cache_ttl_s: 4,
            summary: {
              total_net_worth_usd: 15250.0,
              perp_equity_usd: 14050.0,
              raw_perp_account_value_usd: 12000.0,
              free_margin_usd: 9500.0,
              withdrawable_usd: 0.0,
              margin_used_usd: 2500.0,
              maintenance_margin_usd: 600.0,
              gross_notional_usd: 10000.0,
              net_delta_usd: -10000.0,
              gross_leverage: 0.712,
              unrealized_pnl_usd: 145.5,
              spot_total_usd: 14050.0,
              spot_non_usdc_usd: 2050.0,
              vaults_equity_usd: 1200.0,
              staking_hype: 10.0,
              staking_equity_usd: 250.0,
              open_positions_count: 1,
              open_orders_count: 1,
            },
            positions: [
              {
                coin: "HYPE",
                side: "SHORT",
                szi: -400.0,
                entry_px: 25.4,
                mark_px: 25.036,
                oracle_px: 25.04,
                liquidation_px: 48.2,
                position_value_usd: 10014.4,
                margin_used_usd: 2500.0,
                leverage_type: "cross",
                leverage_value: 4,
                unrealized_pnl_usd: 145.5,
                roe_pct: 5.82,
                funding_apr_pct: 28.4,
                cum_funding_since_open_usd: 34.2,
                cum_funding_all_time_usd: 89.0,
              },
            ],
            open_orders: [
              {
                oid: 42,
                coin: "HYPE",
                side: "BUY",
                limit_px: 24.5,
                sz: 100.0,
                orig_sz: 100.0,
                filled_sz: 0.0,
                notional_usd: 2450.0,
                order_type: "Limit",
                tif: "Alo",
                is_alo: true,
                reduce_only: true,
                is_trigger: false,
                timestamp_ms: 1795886900000,
                timestamp_utc: "2026-11-30 17:28:20 UTC",
              },
            ],
            spot_balances: [{ coin: "HYPE", total: 82.0, hold: 0.0, available: 82.0, mid_px_usd: 25.0, value_usd: 2050.0, entry_ntl_usd: 1900.0 }],
            vaults: [{ vault_address: "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303", name: "HLP Vault", is_hlp: true, equity_usd: 1200.0, locked_until_ms: null }],
            subaccounts: [],
            recent_fills: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("Not found", { status: 404 });
    });

    const user = userEvent.setup();
    render(<App />);

    await screen.findByText(/Updated:/i);

    // Simple mode sidebar: 5 client-portal items plus every other desk section under "More"
    const nav = screen.getByRole("navigation", { name: /Dashboard sections/i });
    expect(within(nav).getAllByRole("button")).toHaveLength(16);
    expect(screen.getByTestId("home-workspace")).toBeInTheDocument();

    // Zero /api/v1/live/* or /api/v1/auth/* calls while viewing Home Overview — except the single
    // local cookie check /api/v1/auth/session that restores a persisted MetaMask SIWE session.
    const liveCallsBefore = fetchSpy.mock.calls.filter(([u]) => {
      const s = String(u);
      return (s.includes("/api/v1/live/") || s.includes("/api/v1/auth/")) && !s.endsWith("/api/v1/auth/session");
    });
    expect(liveCallsBefore).toHaveLength(0);
    const sessionChecks = fetchSpy.mock.calls.filter(([u]) => String(u).endsWith("/api/v1/auth/session"));
    expect(sessionChecks).toHaveLength(1);

    // Open Market Radar -> Live Cross-Exchange Spreads load immediately; Simple mode hides PRO columns
    await user.click(within(nav).getByRole("button", { name: /Market Radar/i }));
    const spreadsSection = await screen.findByTestId("live-arb-spreads-section");
    expect(await within(spreadsSection).findByText("TRUMP")).toBeInTheDocument();
    expect(within(spreadsSection).getByText("Gross Spread APR")).toBeInTheDocument();
    expect(within(spreadsSection).queryByText("Net Spread APR")).not.toBeInTheDocument();
    expect(within(spreadsSection).queryByText("Entry Basis")).not.toBeInTheDocument();

    // Switching to PRO mode reveals Entry Basis column
    await user.click(screen.getByRole("button", { name: "PRO" }));
    expect(within(spreadsSection).getByText("Entry Basis")).toBeInTheDocument();
    // A torn market is flagged in its row, pairs beyond the 15% limit are counted above the table.
    expect(within(spreadsSection).getByText(/Price gap/)).toBeInTheDocument();
    expect(within(spreadsSection).getByText(/prices over 15% apart: 3/)).toBeInTheDocument();

    // Filter to CEX only -> TRUMP (DEX) disappears, ETH (Binance CEX) remains
    await user.click(within(spreadsSection).getByRole("button", { name: "CEX" }));
    expect(within(spreadsSection).queryByText("TRUMP")).not.toBeInTheDocument();
    expect(within(spreadsSection).getByText("ETH")).toBeInTheDocument();

    // Jump to Real Wallet via the sidebar wallet item -> Connect MetaMask & Sign SIWE
    await user.click(within(nav).getByRole("button", { name: /My Wallet|^Wallet$/i }));
    const connectBtn = await screen.findByTestId("connect-wallet-btn");
    await user.click(connectBtn);

    expect(personalSignCalls).toHaveLength(1);
    expect(await screen.findByText("$15 250")).toBeInTheDocument();
    expect(screen.getByText("Admin Access")).toBeInTheDocument();
    expect(screen.getByText(/HYPE staking: \$250/)).toBeInTheDocument();

    // Switch sub-tabs inside clean wallet card (Active Orders & Spot & HLP)
    await user.click(screen.getByRole("button", { name: /Active Orders/i }));
    expect(screen.getByText("Reduce-Only")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Spot & HLP/i }));
    expect(screen.getByText("HLP Vault")).toBeInTheDocument();
  });

  it("discards superseded slow Mainnet response after switching to Testnet", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");

    const deferred: { resolve: ((res: Response) => void) | null } = { resolve: null };

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;

      if (url.includes("/api/v1/overview")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              generated_at_utc: "2026-11-30 17:30 UTC",
              build_info: { service: "hl-backend", sha: "cd925848", built_at: "2026-11-30T17:00:00Z" },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url.includes("/build-info.json") || url.includes("/api/v1/analytics")) {
        return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }));
      }
      if (url.includes("/api/v1/auth/session")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              authenticated: true,
              address: TEST_WALLET,
              is_admin: true,
              admin_lock_enabled: true,
              expires_at_utc: "2026-12-14 17:30 UTC",
              available_accounts: [
                { address: TEST_WALLET, label: "Connected Wallet", default_network: "mainnet", source: "connected_wallet" },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url.includes("/api/v1/live/account") && url.includes("network=mainnet")) {
        return new Promise<Response>((resolve) => {
          deferred.resolve = resolve;
        });
      }
      if (url.includes("/api/v1/live/account") && url.includes("network=testnet")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              observed_at_utc: "2026-11-30 17:30:08 UTC",
              observed_at_ms: 1795887008000,
              network: "testnet",
              account_address: TEST_WALLET,
              account_mode: "standard",
              is_unified_account: false,
              degraded_sections: [],
              cache_hit: false,
              cache_age_s: 0,
              cache_ttl_s: 4,
              summary: {
                total_net_worth_usd: 943.12,
                perp_equity_usd: 943.12,
                raw_perp_account_value_usd: 943.12,
                free_margin_usd: 943.12,
                withdrawable_usd: 943.12,
                margin_used_usd: 0,
                maintenance_margin_usd: 0,
                gross_notional_usd: 0,
                net_delta_usd: 0,
                gross_leverage: 0,
                unrealized_pnl_usd: 0,
                spot_total_usd: 0,
                spot_non_usdc_usd: 0,
                vaults_equity_usd: 0,
                open_positions_count: 0,
                open_orders_count: 0,
              },
              positions: [],
              open_orders: [],
              spot_balances: [],
              vaults: [],
              subaccounts: [],
              recent_fills: [],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(new Response("Not found", { status: 404 }));
    });

    const user = userEvent.setup();
    render(<App />);
    const nav = screen.getByRole("navigation", { name: /Dashboard sections/i });
    await user.click(within(nav).getByRole("button", { name: /My Wallet|^Wallet$/i }));

    const pollSelect = await screen.findByLabelText("Live poll interval");
    await user.selectOptions(pollSelect, "0");
    await user.click(await screen.findByRole("button", { name: "Testnet" }));

    expect((await screen.findAllByText("$943")).length).toBeGreaterThan(0);

    deferred.resolve?.(
      new Response(
        JSON.stringify({
          observed_at_utc: "2026-11-30 17:30:01 UTC",
          observed_at_ms: 1795887001000,
          network: "mainnet",
          account_address: TEST_WALLET,
          account_mode: "standard",
          is_unified_account: false,
          degraded_sections: [],
          cache_hit: false,
          cache_age_s: 0,
          cache_ttl_s: 4,
          summary: {
            total_net_worth_usd: 99999.0,
            perp_equity_usd: 99999.0,
            raw_perp_account_value_usd: 99999.0,
            free_margin_usd: 99999.0,
            withdrawable_usd: 99999.0,
            margin_used_usd: 0,
            maintenance_margin_usd: 0,
            gross_notional_usd: 0,
            net_delta_usd: 0,
            gross_leverage: 0,
            unrealized_pnl_usd: 0,
            spot_total_usd: 0,
            spot_non_usdc_usd: 0,
            vaults_equity_usd: 0,
            open_positions_count: 0,
            open_orders_count: 0,
          },
          positions: [],
          open_orders: [],
          spot_balances: [],
          vaults: [],
          subaccounts: [],
          recent_fills: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByText("$99,999.00")).not.toBeInTheDocument();
    expect(screen.getAllByText("$943").length).toBeGreaterThan(0);
  });

  it("normalizes payback strategy IDs (spot_perp_paper -> spot_perp) when opening StrategyDetailModal", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const requestedStrategyUrls: string[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        return new Response(
          JSON.stringify({
            generated_at_utc: "2026-11-30 17:30 UTC",
            build_info: { service: "hl-backend", sha: "cd925848", built_at: "2026-11-30T17:00:00Z" },
            payback: {
              generated_at_utc: "2026-11-30 17:30 UTC",
              primary_strategy_id: "spot_perp_paper",
              strategies: [
                {
                  strategy_id: "spot_perp_paper",
                  label_en: "Spot + Perp + HLP ($100k)",
                  label_ru: "Спот + Перп + HLP ($100k)",
                  category: "Market Neutral",
                  is_live: false,
                  starting_capital_usd: 100000,
                  current_equity_usd: 100450,
                  net_delta_usd: 450,
                  net_delta_pct: 0.45,
                  gap_to_start_usd: 0,
                  profit_above_start_usd: 450,
                  sunk_entry_fees_usd: 40,
                  est_exit_cost_usd: 10,
                  total_fee_budget_usd: 50,
                  breakeven_required_usd: 0,
                  earned_carry_usd: 500,
                  basis_mtm_usd: 0,
                  fees_recovered_pct: 100,
                  raw_fees_recovered_pct: 100,
                  gross_carry_per_day_usd: 30,
                  mgmt_fee_per_day_usd: 2.74,
                  net_carry_per_day_usd: 27.26,
                  net_carry_per_month_usd: 817.8,
                  current_net_apr_pct: 9.95,
                  target_working_apr_pct: 11.0,
                  conservative_apr_pct: 6.0,
                  open_positions_count: 2,
                  active_notional_usd: 50000,
                  reserve_notional_usd: 10000,
                  eta_breakeven_days: 0,
                  eta_breakeven_date_utc: null,
                  eta_target_mode_days: 0,
                  status_code: "in_profit",
                  status_en: "In profit (+$450)",
                  status_ru: "В плюсе (+$450)",
                  history: [],
                  forecast_30d: [],
                  forecast_90d: [],
                },
              ],
              open_positions: [],
              churn_detectors: [],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/build-info.json") || url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({}), { status: 200 });
      }
      if (url.includes("/api/v1/strategies/")) {
        requestedStrategyUrls.push(url);
        return new Response(
          JSON.stringify({
            id: "spot_perp",
            name: "HyperCore Spot+Perp (+10% HLP)",
            summary: { id: "spot_perp", name: "HyperCore Spot+Perp (+10% HLP)", category: "Market Neutral" },
            mandate: { fee_structure: "1% mgmt + 20% perf" },
            series: [],
            positions: [],
            updates: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("Not found", { status: 404 });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByText(/Updated:/i);

    const nav = screen.getByRole("navigation", { name: /Dashboard sections/i });
    await user.click(within(nav).getByRole("button", { name: /Strategy Catalog/i }));
    await user.click(await screen.findByRole("button", { name: "Metrics table" }));
    await user.click(await screen.findByTestId("catalog-row-spot_perp"));
    await user.click(await screen.findByRole("button", { name: /Charts & Metrics/i }));

    expect(requestedStrategyUrls).toContain("/api/v1/strategies/spot_perp");
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("HyperCore Spot+Perp (+10% HLP)")).toBeInTheDocument();
    const perfTab = within(dialog).getByRole("tab", { name: "Performance" });
    expect(perfTab).toHaveClass("tab-active");
    expect(perfTab).toHaveAttribute("aria-selected", "true");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});

describe("Upgraded Market Scanner & MarketRadarWorkspace", () => {
  it("requests limit=500, renders risk trap & venue status badges, filters traps/best-per-coin, and opens L2 Depth Simulator", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");
    const requestedUrls: string[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      requestedUrls.push(url);

      if (url.includes("/api/v1/overview")) {
        return new Response(
          JSON.stringify({
            generated_at_utc: "2026-11-30 17:30 UTC",
            build_info: { service: "hl-backend", sha: "cd925848", built_at: "2026-11-30T17:00:00Z" },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/build-info.json") || url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({}), { status: 200 });
      }
      if (url.includes("/api/v1/live/arb-spreads")) {
        return new Response(
          JSON.stringify({
            observed_at_utc: "2026-11-30 17:30:05 UTC",
            observed_at_ms: 1795887005000,
            cache_hit: false,
            cache_age_s: 0,
            cache_ttl_s: 4,
            hl_markets_count: 150,
            venues_ok: ["hyperliquid", "binance", "bybit", "lighter"],
            venues_failed: { okx: "timeout" },
            venues_stale: { bitget: 45 },
            total_candidates: 3,
            count: 3,
            rows: [
              {
                coin: "SOL",
                venue: "bybit",
                venue_label: "Bybit",
                venue_type: "CEX",
                direction: "Short HL / Long Bybit",
                short_hl: true,
                hl_mark_px: 200.0,
                venue_mark_px: 199.5,
                favorable_basis_bps: 25.0,
                hl_apr_pct: 65.0,
                venue_apr_pct: 10.0,
                spread_apr_pct: 55.0,
                rt_cost_bps: 14.0,
                breakeven_hours: 2.2,
                hl_vol_m: 120.0,
                venue_vol_m: 400.0,
                hl_oi_m: 80.0,
                venue_oi_m: 200.0,
                risk_flags: [],
              },
              {
                coin: "SOL",
                venue: "lighter",
                venue_label: "Lighter",
                venue_type: "DEX",
                direction: "Short HL / Long Lighter",
                short_hl: true,
                hl_mark_px: 200.0,
                venue_mark_px: 199.8,
                favorable_basis_bps: 10.0,
                hl_apr_pct: 40.0,
                venue_apr_pct: 10.0,
                spread_apr_pct: 30.0,
                rt_cost_bps: 9.0,
                breakeven_hours: 2.6,
                hl_vol_m: 120.0,
                venue_vol_m: 15.0,
                hl_oi_m: 80.0,
                venue_oi_m: 10.0,
                risk_flags: ["ADVERSE_BASIS"],
              },
              {
                coin: "DOGE",
                venue: "binance",
                venue_label: "Binance",
                venue_type: "CEX",
                direction: "Long HL / Short Binance",
                short_hl: false,
                hl_mark_px: 0.4,
                venue_mark_px: 0.41,
                favorable_basis_bps: -35.0,
                hl_apr_pct: 5.0,
                venue_apr_pct: 50.0,
                spread_apr_pct: 45.0,
                rt_cost_bps: 14.0,
                breakeven_hours: 2.7,
                hl_vol_m: 90.0,
                venue_vol_m: 500.0,
                hl_oi_m: 60.0,
                venue_oi_m: 300.0,
                risk_flags: ["ORACLE_DECOUPLING"],
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/v1/live/arb-depth")) {
        return new Response(
          JSON.stringify({
            observed_at_utc: "2026-11-30 17:30:06 UTC",
            coin: "SOL",
            venue: "bybit",
            direction: "Short HL / Long Bybit",
            short_hl: true,
            clip_usd: 10000,
            book_mid_basis_bps: 22.5,
            maker_rt_bps: 3.5,
            taker_rt_bps: 14.0,
            clips: [
              {
                clip_usd: 10000,
                exec_basis_bps: 17.0,
                l2_slip_bps: 4.0,
                full_fill_ok: true,
                net_payback_maker_h: 1.5,
                net_payback_taker_h: 3.1,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("Not found", { status: 404 });
    });

    const user = userEvent.setup();
    render(<App />);
    await screen.findByText(/Updated:/i);

    const nav = screen.getByRole("navigation", { name: /Dashboard sections/i });
    await user.click(within(nav).getByRole("button", { name: /Market Radar/i }));
    const spreadsSection = await screen.findByTestId("live-arb-spreads-section");
    expect(await within(spreadsSection).findByText("DOGE")).toBeInTheDocument();

    // Verify limit=500 was requested
    expect(requestedUrls.some((u) => u.includes("/api/v1/live/arb-spreads") && u.includes("limit=500"))).toBe(true);

    // Venue failed & stale badges
    expect(within(spreadsSection).getByText("Failed: okx")).toBeInTheDocument();
    expect(within(spreadsSection).getByText(/Stale: bitget/i)).toBeInTheDocument();

    // Risk trap badges
    expect(within(spreadsSection).getByText("⚠️ Basis")).toBeInTheDocument();
    expect(within(spreadsSection).getByText("⚠️ Oracle")).toBeInTheDocument();

    // Hide traps filter hides ADVERSE_BASIS (Lighter SOL) and ORACLE_DECOUPLING (DOGE)
    await user.click(within(spreadsSection).getByLabelText("Hide traps"));
    expect(within(spreadsSection).queryByText("DOGE")).not.toBeInTheDocument();
    expect(within(spreadsSection).queryByText("⚠️ Basis")).not.toBeInTheDocument();
    expect(within(spreadsSection).getByText("SOL")).toBeInTheDocument();

    // Uncheck Hide traps -> DOGE returns, then toggle Best per coin -> deduplicates SOL
    await user.click(within(spreadsSection).getByLabelText("Hide traps"));
    expect(within(spreadsSection).getByText("DOGE")).toBeInTheDocument();
    await user.click(within(spreadsSection).getByLabelText("Best per coin"));
    expect(within(spreadsSection).getAllByText("SOL")).toHaveLength(1);

    // Click SOL row -> opens Spread Details & Chart modal with L2 Depth Simulator
    await user.click(within(spreadsSection).getByText("SOL"));
    const modal = await screen.findByTestId("live-arb-spread-modal");
    expect(modal).toHaveAttribute("role", "dialog");
    const drawer = within(modal).getByTestId("arb-depth-drawer");
    expect(within(drawer).getByText(/L2 Orderbook Depth Simulator: SOL/i)).toBeInTheDocument();
    expect(requestedUrls.some((u) => u.includes("/api/v1/live/arb-depth"))).toBe(true);
    expect(requestedUrls.some((u) => u.includes("/api/v1/live/arb-history"))).toBe(true);
  });

  it("renders RU payback unit (ч) in Market Scanner", async () => {
    window.localStorage.setItem("hl_desk_lang", "ru");

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes("/api/v1/overview")) {
        return new Response(
          JSON.stringify({
            generated_at_utc: "2026-11-30 17:30 UTC",
            build_info: { service: "hl-backend", sha: "cd925848", built_at: "2026-11-30T17:00:00Z" },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/build-info.json") || url.includes("/api/v1/analytics")) {
        return new Response(JSON.stringify({}), { status: 200 });
      }
      if (url.includes("/api/v1/live/arb-spreads")) {
        return new Response(
          JSON.stringify({
            observed_at_utc: "2026-11-30 17:30:05 UTC",
            observed_at_ms: 1795887005000,
            cache_hit: false,
            cache_age_s: 0,
            cache_ttl_s: 4,
            hl_markets_count: 150,
            venues_ok: ["hyperliquid", "binance"],
            venues_failed: {},
            total_candidates: 1,
            count: 1,
            rows: [
              {
                coin: "ETH",
                venue: "binance",
                venue_label: "Binance",
                venue_type: "CEX",
                direction: "Long HL / Short Binance",
                short_hl: false,
                hl_mark_px: 3000.0,
                venue_mark_px: 3002.0,
                favorable_basis_bps: 6.6,
                hl_apr_pct: 5.0,
                venue_apr_pct: 30.0,
                spread_apr_pct: 25.0,
                rt_cost_bps: 14.0,
                breakeven_hours: 4.9,
                hl_vol_m: 310.0,
                venue_vol_m: 980.0,
                hl_oi_m: 410.0,
                venue_oi_m: 1200.0,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("Not found", { status: 404 });
    });

    const user = userEvent.setup();
    render(<App />);
    const nav = await screen.findByRole("navigation", { name: /Разделы дашборда/i });
    await user.click(within(nav).getByRole("button", { name: /Сканер рынка/i }));
    const spreadsSection = await screen.findByTestId("live-arb-spreads-section");
    expect(await within(spreadsSection).findByText("ETH")).toBeInTheDocument();
    expect(within(spreadsSection).getByText("~4.9ч")).toBeInTheDocument();
  });

  it("upgrades MarketRadarWorkspace: actionable topBoros, HIP-3 Live L2 Opps, Spot+Perp card, freshness pills, and H4/H5 humanSignals", async () => {
    window.localStorage.setItem("hl_desk_lang", "en");

    const overview: OverviewPayload = {
      generated_at_utc: "2026-11-30 17:30 UTC",
      artifact_freshness: {
        hip3: { exists: true, path: "hip3.json", updated_at_utc: "2026-11-30 17:20 UTC", age_minutes: 10, is_stale: false },
        boros: { exists: true, path: "boros.json", updated_at_utc: "2026-11-30 16:00 UTC", age_minutes: 90, is_stale: true },
        cross_dex_scan: { exists: true, path: "dex.json", updated_at_utc: "2026-11-30 17:25 UTC", age_minutes: 5, is_stale: false },
        onchain_events: { exists: true, path: "onchain.json", updated_at_utc: "2026-11-30 17:28 UTC", age_minutes: 2, is_stale: false },
      },
      hip3: {
        observed_at_ms: 1795887000000,
        ny_session: "NY_OPEN",
        builders_discovered: 3,
        active_markets_count: 12,
        total_hip3_day_vol_usd: 5000000,
        cross_builder_opps: [
          {
            base_symbol: "NVDA",
            short_symbol: "xyz:NVDA",
            long_symbol: "flx:NVDA",
            spread_apr_pct: 42.5,
            net_apr_split_margin_pct: 21.2,
            oracle_divergence_bps: 18.0,
            oracle_risk_warning: true,
            both_growth_mode: true,
            l2_slip_5k_bps: 3.2,
            payback_hours_5k: 4.5,
            min_growth_lock_days_left: 14,
          },
        ],
      },
      boros: {
        active_markets_count: 2,
        hl_and_spread_count: 2,
        markets: [
          {
            market_id: 101,
            name: "THIN-NO-LIQ",
            symbol: "THIN-HL",
            underlying: "ETH",
            is_spread_market: false,
            days_to_maturity: 30,
            best_bid_apr_pct: 99.0,
            best_ask_apr_pct: 101.0,
            floating_apr_pct: 12.0,
            fixed_minus_float_bid_pct: 87.0,
            recommended_action: "Monitor",
            is_actionable: false,
          },
          {
            market_id: 102,
            name: "BTC-HL-DEC",
            symbol: "BTC-HL",
            underlying: "BTC",
            is_spread_market: false,
            days_to_maturity: 45,
            best_bid_apr_pct: 18.5,
            best_ask_apr_pct: 19.0,
            floating_apr_pct: 11.0,
            fixed_minus_float_bid_pct: 7.5,
            recommended_action: "Short Perp + Short Boros",
            is_actionable: true,
          },
        ],
      },
      spot_perp_scan: {
        observed_at_utc: "2026-11-30 17:25 UTC",
        hlp_apr_pct: 8.5,
        hlp_tvl_usd: 300000000,
        clip_usd: 10000,
        opportunities: [
          {
            base_symbol: "HYPE",
            spot_pair: "HYPE/USDC",
            spot_token: "HYPE",
            asset_tier: "large",
            is_proxy_hedge: false,
            spot_day_vol_usd: 15000000,
            funding_apr_pct: 28.4,
            net_deposit_apr_pct: 14.2,
            exec_basis_bps: 4.5,
            mark_basis_bps: 6.0,
            entry_l2_slip_bps: 2.0,
            payback_hours: 3.5,
            boros_fixed_apr_pct: null,
            eligible: true,
            reject_reason: "",
          },
        ],
      },
      onchain_events: {
        observed_at_utc: "2026-11-30 17:28 UTC",
        hlp_tvl_usd: 300000000,
        any_alert: true,
        active_alert_keys: ["H5: SOL", "H4: PRJX"],
        h2_events: [
          {
            coin: "BTC",
            mark_px: 95000,
            total_0_5_usd: 12000000,
            long_0_5_usd: 8000000,
            short_0_5_usd: 4000000,
            total_0_10_usd: 25000000,
            nearest_wall_pct: 2.4,
            cascade_bias: "downside_cascade",
            alert: false,
          },
        ],
        h5_events: [
          {
            coin: "SOL",
            hlp_side: "HLP_LONG",
            hlp_net_usd: 4500000,
            hlp_tvl_share_pct: 1.5,
            vaults_holding: 2,
            alert: true,
          },
        ],
        h4_events: [
          {
            dex: "PRJX",
            pool: "WHYPE/USDT0",
            peg_adjusted_spread_bps: 28.0,
            net_arb_bps: 18.5,
            slippage_25k_bps: 4.0,
            virtual_depth_usd: 500000,
            alert: true,
          },
        ],
        h6_events: [],
      },
    };

    const user = userEvent.setup();
    render(
      <LangProvider>
        <MarketRadarWorkspace data={overview} proMode />
      </LangProvider>,
    );

    // Switch to Subtab 2: Equities & Fixed Yield
    await user.click(screen.getByRole("button", { name: /Equities & Fixed Yield/i }));

    // Freshness pills on Subtab 2
    const yieldPills = screen.getByTestId("yield-freshness-pills");
    expect(within(yieldPills).getByText("HIP-3: 10m")).toBeInTheDocument();
    expect(within(yieldPills).getByText("Boros: 90m")).toHaveClass("pill-warn");

    // topBoros KPI skips THIN-NO-LIQ (is_actionable: false) and shows BTC-HL-DEC
    expect(screen.getByText("BTC-HL-DEC +18.5%")).toBeInTheDocument();
    expect(screen.queryByText("THIN-NO-LIQ +99.0%")).not.toBeInTheDocument();

    // Boros table badges: Actionable & Thin
    expect(screen.getByText("Actionable")).toBeInTheDocument();
    expect(screen.getByText("Thin")).toBeInTheDocument();

    // HIP-3 Live L2 Opps toggle & NY_OPEN badge
    expect(screen.getByText("US stocks: NY_OPEN")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Live L2 Opps" }));
    expect(screen.getByText("NVDA")).toBeInTheDocument();
    // legs render as Short / Long chips
    expect(screen.getByText("xyz:NVDA").closest(".leg-chip")?.className).toContain("leg-short");
    expect(screen.getByText("flx:NVDA").closest(".leg-chip")?.className).toContain("leg-long");
    expect(screen.getByText("Oracle Risk")).toBeInTheDocument();

    // Spot + Perp Carry Scanner card
    const spCard = screen.getByTestId("spot-perp-scanner-card");
    expect(within(spCard).getByText("HYPE/USDC")).toBeInTheDocument();
    expect(within(spCard).getByText("ELIGIBLE")).toBeInTheDocument();

    // Switch to Subtab 3: Market Signals & Whales
    await user.click(screen.getByRole("button", { name: /Market Signals & Whales/i }));
    const signalsPills = screen.getByTestId("signals-freshness-pills");
    expect(within(signalsPills).getByText("On-chain: 2m")).toBeInTheDocument();

    // humanSignals surfaces H5 and H4 alerts
    expect(screen.getByText(/HLP Inventory Skew: SOL/i)).toBeInTheDocument();
    expect(screen.getByText(/HyperEVM Arbitrage Dislocation: WHYPE\/USDT0/i)).toBeInTheDocument();

    // H2 live table shows Long / Short (0-5%) breakdown
    expect(screen.getByText("$8M")).toBeInTheDocument();
    expect(screen.getByText("$4M")).toBeInTheDocument();
  });
});
