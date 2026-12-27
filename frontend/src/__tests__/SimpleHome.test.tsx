import { act, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { SimpleHome } from "../components/SimpleHome";
import { LangProvider } from "../i18n";
import type { AuthSessionPayload, OverviewPayload, PaperRiskWatch, PaybackStrategyRow } from "../types";

const tick = Date.parse("2026-12-15T12:40:00Z");
const stamp = Date.parse("2026-12-15T14:35:00Z");

const watch: PaperRiskWatch = {
  base_tick_ms: tick,
  ts_ms: stamp,
  budget: { day_utc: Math.floor(stamp / 86_400_000), daily_pnl_usd: 90, drawdown_pct: 0, opening_net_usd: 250_637, mode: "normal" },
  estimated_net_usd: 250_727,
  next_loss_buffer_usd: 461,
  urgent: false,
  quotes_received: 34,
  quotes_required: 34,
};

const payback = {
  strategy_id: "autopilot",
  starting_capital_usd: 250_000,
  current_equity_usd: 250_727,
  observed_net_pnl_per_day_usd: 41,
  current_net_apr_pct: 7.8,
  reference_tier0_apr_pct: 7.3,
  status_code: "in_profit",
  fees_recovered_pct: 100,
  history: [{ date: "2026-11-26", equity_usd: 250_000 }, { date: "2026-12-15", equity_usd: 250_727 }],
} as PaybackStrategyRow;

function overview(w: PaperRiskWatch | null, extra: Partial<OverviewPayload> = {}): OverviewPayload {
  return {
    generated_at_utc: "2026-12-15 14:35 UTC",
    autopilot: {
      last_tick_ms: tick,
      starting_capital_usd: 250_000,
      net_equity_usd: 250_727,
      sleeves: [
        { name: "hyperevm_yield_stack", actual_weight_pct: 50 },
        { name: "tier0_lending_reserve", actual_weight_pct: 25 },
        { name: "cex_dex_paper", actual_weight_pct: 8 },
        { name: "hip3_paper", actual_weight_pct: 5 },
        { name: "crisis_cta", actual_weight_pct: 12 },
      ],
    },
    autopilot_watch: w,
    frontier_history: { hlp_apr_pct: 3.9 },
    onchain_events: { observed_at_utc: "2026-12-15 14:30 UTC", any_alert: false },
    ...extra,
  } as unknown as OverviewPayload;
}

function view(data: OverviewPayload) {
  return (
    <LangProvider>
      <SimpleHome data={data} primaryPayback={payback} openDealsCount={32} walletSession={null} onNavigate={() => undefined} />
    </LangProvider>
  );
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(stamp);
  localStorage.setItem("hl_desk_lang", "en");
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  localStorage.removeItem("hl_desk_lang");
});

it("shows the client portfolio summary, fund details and plain-language allocation", () => {
  render(view(overview(watch)));
  const home = screen.getByTestId("simple-home");
  expect(home).toHaveTextContent("Fund status: Running normally");
  expect(home).toHaveTextContent("HLP Vault: +3.9% a year");
  expect(home).toHaveTextContent("Market: Stable");
  expect(home).toHaveTextContent("Demo capital");
  expect(home).toHaveTextContent("Current balance$250 727+$90 (+0.04%) today");
  expect(home).toHaveTextContent("Total invested$250 000Starting demo capital");
  expect(home).toHaveTextContent("Total income+$727+$41 a day on average");
  expect(home).toHaveTextContent("~7.8% APR");

  const fund = screen.getByTestId("simple-fund-card");
  expect(fund).toHaveTextContent("Started: 2026-11-26");
  expect(fund).toHaveTextContent("Average income: +$41 a day");
  expect(fund).toHaveTextContent("Active trades32");
  expect(fund).toHaveTextContent("Fund feesRecovered");
  expect(fund).toHaveTextContent("Risk limitProtected");
  // cex_dex + hip3 roll up into one plain-language bucket
  expect(fund).toHaveTextContent("HyperEVM yield strategies 50%");
  expect(fund).toHaveTextContent("Liquid reserve 25%");
  expect(fund).toHaveTextContent("Arbitrage & carry 13%");
  expect(fund).toHaveTextContent("Defensive assets 12%");
  // Demo fund: no fake deposit / withdrawal actions
  expect(within(fund).queryByRole("button", { name: /deposit|withdraw/i })).toBeNull();
  expect(screen.getByTestId("simple-wallet-card")).toHaveTextContent("Connect wallet");
});

it("does not call a losing fund paid back when only its interest covered the fees", () => {
  const losing = { ...payback, status_code: "churn_exceeds_carry", fees_recovered_pct: 100, current_equity_usd: 249_055 } as PaybackStrategyRow;
  render(<LangProvider><SimpleHome data={overview(watch)} primaryPayback={losing} openDealsCount={0} walletSession={null} onNavigate={() => undefined} /></LangProvider>);
  const fund = screen.getByTestId("simple-fund-card");
  expect(fund).toHaveTextContent("Fund fees100% covered by interest and funding");
  expect(fund).toHaveTextContent("Expected return, price moves excluded7.8% a year");
});

it("never presents an incomplete or stale estimate as a normal risk check", () => {
  const { rerender } = render(view(overview({ ...watch, quotes_received: 12 })));
  expect(screen.getByTestId("simple-home")).toHaveTextContent("Fund status: Partial estimate");
  expect(screen.getByRole("status")).toHaveTextContent("Incomplete data");
  expect(screen.getByTestId("simple-home")).not.toHaveTextContent("Protected");

  rerender(view(overview({ ...watch, base_tick_ms: tick - 1 })));
  const home = screen.getByTestId("simple-home");
  expect(home).toHaveTextContent("Waiting for a fresh risk check");
  expect(home).toHaveTextContent("Today's return—");
  // Falls back to the settled fund equity, labelled as since-start rather than today
  expect(home).toHaveTextContent("+$727 (+0.29%) since start");

  rerender(view(overview(watch, { circuit_breaker: { tripped: true } } as Partial<OverviewPayload>)));
  expect(screen.getByTestId("simple-home")).toHaveTextContent("Fund status: Protective pause");
  // Trouble on the Testnet account does not pause the fund.
  const testnetOnly = { circuit_breaker: { tripped: true, fund: { tripped: false, reasons: [] } } } as unknown as Partial<OverviewPayload>;
  rerender(view(overview(watch, testnetOnly)));
  expect(screen.getByTestId("simple-home")).not.toHaveTextContent("Protective pause");
});

it("shows the signed-in wallet read-only and never substitutes a partial balance", async () => {
  vi.useRealTimers();
  const session = { authenticated: true, address: "0x6b9C00000000000000000000000000000000a3fD" } as AuthSessionPayload;
  const payload = {
    summary: { total_net_worth_usd: null, perp_equity_usd: 9_000, open_positions_count: 2, open_orders_count: 4 },
    positions: [{ coin: "ETH", mark_px: 3000, liquidation_px: 2100 }],
    open_orders: [],
  };
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(payload), { status: 200 })));
  render(
    <LangProvider>
      <SimpleHome data={overview(watch)} primaryPayback={payback} openDealsCount={32} walletSession={session} onNavigate={() => undefined} />
    </LangProvider>,
  );
  const wallet = screen.getByTestId("simple-wallet-card");
  await waitFor(() => expect(wallet).toHaveTextContent("Open positionsActive (2)"));
  expect(wallet).toHaveTextContent("0x6b9C...a3fD");
  expect(wallet).toHaveTextContent("Account balanceSpot, perps and vaultsUnavailable");
  expect(wallet).not.toHaveTextContent("$9 000");
  expect(wallet).toHaveTextContent("Safety statusSafe");
  expect(within(wallet).queryByRole("button", { name: /deposit|withdraw/i })).toBeNull();
});

it("expires a fresh estimate on its own and flags a pending risk reduction", () => {
  const { rerender } = render(view(overview(watch)));
  expect(screen.getByTestId("simple-home")).toHaveTextContent("Running normally");
  // No new overview arrives: the 5-minute TTL alone must drop the estimate.
  act(() => vi.advanceTimersByTime(300_000));
  expect(screen.getByTestId("simple-home")).toHaveTextContent("Waiting for a fresh risk check");
  expect(screen.getByTestId("simple-home")).not.toHaveTextContent("Protected");

  vi.setSystemTime(stamp);
  rerender(view(overview({ ...watch, urgent: true })));
  const home = screen.getByTestId("simple-home");
  expect(home).toHaveTextContent("Fund status: Risk recalculation requested");
  expect(home).toHaveTextContent("Risk limitReduction pending");
  expect(home).not.toHaveTextContent("Running normally");
  expect(home).not.toHaveTextContent("Protected");
});

it("does not report a blocked reserve guard or a thin loss buffer as protected", () => {
  const { rerender } = render(view(overview({
    ...watch,
    reserve_guard: { blocked: true, reason: "peg_deviation", observed_ms: stamp, usdt0_per_usdc_deviation_bps: 70 },
  })));
  let home = screen.getByTestId("simple-home");
  expect(home).toHaveTextContent("Fund status: Reserve deposits paused");
  expect(home).toHaveTextContent("Risk limitReserves paused");
  expect(home).not.toHaveTextContent("Protected");

  rerender(view(overview({ ...watch, next_loss_buffer_usd: 1, estimated_net_usd: 250_387, budget: { ...watch.budget, daily_pnl_usd: -250 } })));
  home = screen.getByTestId("simple-home");
  expect(home).toHaveTextContent("Fund status: Close to the daily loss limit");
  expect(home).toHaveTextContent("Risk limitNear the limit");
  expect(home).not.toHaveTextContent("Protected");
});
