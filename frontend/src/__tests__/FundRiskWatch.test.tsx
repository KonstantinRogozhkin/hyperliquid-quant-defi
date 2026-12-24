import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { FundRiskWatch } from "../components/FundRiskWatch";
import { LangProvider } from "../i18n";
import type { PaperRiskWatch } from "../types";

const tick = Date.parse("2026-12-12T16:48:00Z");
const stamp = Date.parse("2026-12-12T20:01:00Z");
const mark: PaperRiskWatch = {
  base_tick_ms: tick,
  ts_ms: stamp,
  budget: { day_utc: Math.floor(stamp / 86400000), daily_pnl_usd: -40,
    drawdown_pct: 0.04, opening_net_usd: 250425, mode: "freeze" },
  estimated_net_usd: 250385,
  next_loss_buffer_usd: 461,
  urgent: false,
  quotes_received: 21,
  quotes_required: 21,
  since_tick_usd: { basket: 75, trend: -30 },
};
function view(watch: PaperRiskWatch, lastTick = tick) {
  return <LangProvider>
    <FundRiskWatch fund={{ last_tick_ms: lastTick }} watch={watch} sleeveName={(s) => s} />
  </LangProvider>;
}
beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(stamp);
  localStorage.setItem("hl_desk_lang", "en");
});
afterEach(() => {
  vi.useRealTimers();
  localStorage.removeItem("hl_desk_lang");
});

it("separates daily loss, the latched mode and changes since the last fund tick", () => {
  render(view(mark));
  const panel = screen.getByTestId("fund-risk-watch");
  expect(panel).toHaveTextContent("Risk increases frozen");
  expect(panel).toHaveTextContent("-$40");
  expect(panel).toHaveTextContent("To defensive mode$461");
  expect(panel).toHaveTextContent("21 / 21");
  expect(panel).toHaveTextContent(/16:48 UTC.*basket\+\$75.*trend-\$30/);
  act(() => vi.advanceTimersByTime(300000));
  expect(screen.queryByTestId("fund-risk-watch")).toBeNull();
});

it("suppresses a stale, mismatched or future estimate and clears it at midnight UTC", () => {
  const { rerender } = render(view(mark, tick + 1));
  expect(screen.queryByTestId("fund-risk-watch")).toBeNull();
  rerender(view({ ...mark, ts_ms: stamp + 5000 }));
  expect(screen.queryByTestId("fund-risk-watch")).toBeNull();
  const midnight = Date.parse("2026-12-13T00:00:00Z");
  vi.setSystemTime(midnight - 1000);
  rerender(view({ ...mark, ts_ms: midnight - 1000 }));
  expect(screen.getByTestId("fund-risk-watch")).toBeTruthy();
  act(() => vi.advanceTimersByTime(1000));
  expect(screen.queryByTestId("fund-risk-watch")).toBeNull();
});

it("keeps missing quotes visible and never presents an unreliable buffer as available", () => {
  localStorage.setItem("hl_desk_lang", "ru");
  const { rerender } = render(view({ ...mark, quotes_received: 12 }));
  expect(screen.getByRole("status")).toHaveTextContent("Данные неполные");
  expect(screen.getByTestId("fund-risk-watch")).toHaveTextContent("12 / 21");
  expect(screen.getByTestId("fund-risk-watch")).not.toHaveTextContent("$461");
  rerender(view({ ...mark, missing_books: ["basket"] }));
  expect(screen.getByRole("status")).toHaveTextContent("Данные неполные");
  rerender(view({ ...mark, budget: { ...mark.budget, mode: "defensive" } }));
  expect(screen.getByTestId("fund-risk-watch")).toHaveTextContent("Защитный режим");
  expect(screen.getByTestId("fund-risk-watch")).not.toHaveTextContent("$461");
});

it("shows reserve admission separately from the portfolio loss limit", () => {
  render(view({ ...mark, reserve_guard: {
    blocked: true, reason: "peg_deviation", observed_ms: stamp, usdt0_per_usdc_deviation_bps: 70,
  } }));
  expect(screen.getByTestId("fund-risk-watch")).toHaveTextContent("USDT0/USDC outside tolerance");
});

it("names the real cause of every reserve pause, in both languages", () => {
  const cases: Array<[string, RegExp, RegExp]> = [
    ["peg_deviation", /USDT0\/USDC outside tolerance/, /Курс USDT0\/USDC вышел за пределы допуска/],
    ["peg_unavailable", /No fresh USDT0\/USDC rate/, /Нет свежего курса USDT0\/USDC/],
    ["confirm_recovery", /waiting for a second quote/, /ждём вторую котировку/],
    ["protocol_data_stale", /scan is out of date/, /Данные скана HyperEVM или Yield Stack устарели/],
    // The scan's own peg reading: no scan measures a protocol's risk.
    ["protocol_alert", /HyperEVM scan saw USDT0\/USDC outside tolerance/, /скан HyperEVM показал курс USDT0\/USDC вне допуска/],
    ["something_new", /Waiting for fresh confirmation/, /Ожидаем подтверждения/],
  ];
  for (const [reason, en, ru] of cases) {
    for (const [lang, text] of [["en", en], ["ru", ru]] as const) {
      localStorage.setItem("hl_desk_lang", lang);
      const { unmount } = render(view({ ...mark, reserve_guard: {
        blocked: true, reason, observed_ms: stamp, usdt0_per_usdc_deviation_bps: 2,
      } }));
      expect(screen.getByRole("status")).toHaveTextContent(text);
      expect(screen.getByRole("status")).not.toHaveTextContent(/protocol risk|риску протокола/i);
      unmount();
    }
  }
});

it("explains a weak issuer stablecoin even without a fresh risk estimate", () => {
  const peg = (status: string) => [
    { check_id: "CARRY_NEGATIVE_EXCESS_ROE", status: "WARN", summary: "other" },
    { check_id: "YIELD_STACK_ISSUER_PEG", status, summary: "Stablecoin off its peg: axis $0.940" },
  ];
  const page = (status: string, watch: PaperRiskWatch | null = mark) => <LangProvider>
    <FundRiskWatch fund={{ last_tick_ms: tick }} watch={watch} sleeveName={(s) => s} alerts={peg(status)} />
  </LangProvider>;
  const { unmount } = render(page("WARN"));
  expect(screen.getByRole("status")).toHaveTextContent("below $0.99, unconfirmed or out of date");
  expect(screen.getByRole("status")).toHaveAttribute("title", expect.stringContaining("axis $0.940"));
  unmount();
  localStorage.setItem("hl_desk_lang", "ru");
  render(page("CRIT", null));
  expect(screen.getByText(/стоит меньше \$0\.97.*продаёт лот/)).toBeInTheDocument();
});
