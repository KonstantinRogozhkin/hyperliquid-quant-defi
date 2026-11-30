import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const TEST_WALLET = "0x71C7656EC7ab88b098defB751B7401B5f6d8976F";

afterEach(() => {
  vi.restoreAllMocks();
  delete window.ethereum;
  window.localStorage.clear();
});

describe("4-Workspace UX v2, Simple/PRO mode & MetaMask SIWE", () => {
  it("opens on Demo Portfolio with zero live API calls, scans live spreads in Market Radar, and connects MetaMask in Real Wallet mode", async () => {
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

    // Exactly 4 top-level human workspaces instead of 9 technical tabs
    expect(screen.getAllByRole("tab")).toHaveLength(4);

    // Zero /api/v1/live/* or /api/v1/auth/* calls while viewing Demo Portfolio
    const liveCallsBefore = fetchSpy.mock.calls.filter(([u]) => {
      const s = String(u);
      return s.includes("/api/v1/live/") || s.includes("/api/v1/auth/");
    });
    expect(liveCallsBefore).toHaveLength(0);

    // Open Market Radar -> Live Cross-Exchange Spreads load immediately; Simple mode hides PRO columns
    await user.click(screen.getByRole("tab", { name: /Market Radar/i }));
    const spreadsSection = await screen.findByTestId("live-arb-spreads-section");
    expect(await within(spreadsSection).findByText("TRUMP")).toBeInTheDocument();
    expect(within(spreadsSection).getByText("Gross Spread APR")).toBeInTheDocument();
    expect(within(spreadsSection).queryByText("Net Spread APR")).not.toBeInTheDocument();
    expect(within(spreadsSection).queryByText("Entry Basis")).not.toBeInTheDocument();

    // Switching to PRO mode reveals Entry Basis column
    await user.click(screen.getByRole("button", { name: "PRO" }));
    expect(within(spreadsSection).getByText("Entry Basis")).toBeInTheDocument();

    // Filter to CEX only -> TRUMP (DEX) disappears, ETH (Binance CEX) remains
    await user.click(within(spreadsSection).getByRole("button", { name: "CEX" }));
    expect(within(spreadsSection).queryByText("TRUMP")).not.toBeInTheDocument();
    expect(within(spreadsSection).getByText("ETH")).toBeInTheDocument();

    // Jump to Real Wallet via header 🦊 Wallet button -> Connect MetaMask & Sign SIWE
    await user.click(screen.getByRole("button", { name: /Wallet/i }));
    const connectBtn = await screen.findByTestId("connect-wallet-btn");
    await user.click(connectBtn);

    expect(personalSignCalls).toHaveLength(1);
    expect(await screen.findByText("$15,250.00")).toBeInTheDocument();
    expect(screen.getByText("Admin Access")).toBeInTheDocument();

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
    await user.click(await screen.findByTestId("scope-real-btn"));

    const pollSelect = await screen.findByLabelText("Live poll interval");
    await user.selectOptions(pollSelect, "0");
    await user.click(await screen.findByRole("button", { name: "Testnet" }));

    expect((await screen.findAllByText("$943.12")).length).toBeGreaterThan(0);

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
    expect(screen.getAllByText("$943.12").length).toBeGreaterThan(0);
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

    await user.click(screen.getByRole("tab", { name: /Strategies/i }));
    await user.click(screen.getByRole("button", { name: /Details →/i }));

    expect(requestedStrategyUrls).toContain("/api/v1/strategies/spot_perp");
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("HyperCore Spot+Perp (+10% HLP)")).toBeInTheDocument();
    expect(within(dialog).getByRole("button", { name: "Performance" })).toHaveClass("tab-active");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
