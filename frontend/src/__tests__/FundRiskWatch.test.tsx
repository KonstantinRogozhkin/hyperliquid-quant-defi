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

it("keeps historical calculations available when the overview estimate expires", () => {
  render(<LangProvider>
    <FundRiskWatch fund={{ last_tick_ms: tick }} watch={mark} sleeveName={(s) => s}
      history={<section>Fund history</section>} />
  </LangProvider>);
  expect(screen.getByText("Risk increases frozen")).toBeVisible();
  expect(screen.getByText("basket")).toBeVisible();
  expect(screen.getByText("16:48 UTC")).toBeVisible();
  act(() => vi.advanceTimersByTime(300000));
  expect(screen.queryByText("basket")).toBeNull();
  expect(screen.queryByText("-$40")).toBeNull();
  expect(screen.getByText("Fund history")).toBeVisible();
  expect(screen.getByRole("status")).toHaveTextContent("Waiting for a fresh risk check");
});

it("never presents incomplete prices as a normal risk check in the overview", () => {
  render(<LangProvider>
    <FundRiskWatch fund={{ last_tick_ms: tick }} sleeveName={(s) => s}
      watch={{ ...mark, budget: { ...mark.budget, mode: "normal" }, quotes_received: 1 }}
      history={<section>Fund history</section>} />
  </LangProvider>);
  expect(screen.getByText("Partial estimate")).toBeVisible();
  expect(screen.queryByText("Normal mode")).toBeNull();
  expect(screen.getByTestId("fund-risk-watch")).not.toHaveTextContent("$461");
});
