import { render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { RebalanceSummary } from "../components/RebalanceSummary";
import { LangProvider } from "../i18n";

const risk = {
  gross_leverage: 1, leverage_30d_avg: 1, leverage_30d_max: 1, net_directional_exposure_pct: 0,
  directional_sleeve_pct: 0, reserve_sleeve_pct: 15, max_weight_drift_pct: 2.54, rebalanced_this_tick: false,
};

afterEach(() => localStorage.removeItem("hl_desk_lang"));

it("explains a failed payback despite exceeding the total drift threshold", () => {
  localStorage.setItem("hl_desk_lang", "ru");
  render(<LangProvider><RebalanceSummary risk={{
    ...risk, rebalance_deadband_pct: 5, rebalance_l1_deadband_pct: 10,
    pre_rebalance_l1_drift_pct: 10.972, rebalance_skip_reason: "payback_hurdle_failed",
    est_rebalance_cost_usd: 0.3692, delta_expected_daily_net_carry_usd: -0.8469,
  }} /></LangProvider>);
  expect(screen.getByText(/план не окупается/)).toBeInTheDocument();
  expect(screen.getByText(/Максимум/)).toHaveTextContent("2.5% / 5% · Сумма (L1) 11% / 10%");
  expect(screen.getByText(/Прогноз/)).toHaveTextContent("-$0.85");
  expect(screen.getByText(/Разовые затраты/)).toHaveTextContent("$0.37");
});

it("does not invent thresholds or expected returns for old fund ticks", () => {
  localStorage.setItem("hl_desk_lang", "en");
  render(<LangProvider><RebalanceSummary risk={risk} /></LangProvider>);
  expect(screen.getByText(/Pre-trade/)).toHaveTextContent("Max 2.5%");
  expect(screen.queryByText(/threshold|Projected|3%/)).toBeNull();
});
