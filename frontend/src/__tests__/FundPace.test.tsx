import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { FundPace } from "../components/FundPace";
import { LangProvider } from "../i18n";
import type { PaybackStrategyRow } from "../types";

it("keeps a realized loss separate from a positive carry estimate and handles old snapshots", () => {
  const row = { net_carry_per_day_usd: 35, current_net_apr_pct: 5 } as PaybackStrategyRow;
  const { rerender } = render(<LangProvider><FundPace row={row} /></LangProvider>);
  expect(screen.getByText("—")).toBeTruthy();
  rerender(
    <LangProvider>
      <FundPace row={{ ...row, observed_net_pnl_per_day_usd: -15, reference_tier0_apr_pct: 7 }} />
    </LangProvider>,
  );
  expect(screen.getByText(/-\$15\//)).toBeTruthy();
  expect(screen.getByText(/\+\$35\//)).toBeTruthy();
  expect(screen.getByText(/7% APR/)).toBeTruthy();
});

it("uses current NAV and observed net P&L for the target gap, even when carry is higher", () => {
  const row = {
    strategy_id: "autopilot", net_equity_usd: 250000, observed_net_pnl_per_day_usd: 23,
    net_carry_per_day_usd: 41, current_net_apr_pct: 6,
  } as PaybackStrategyRow;
  render(<LangProvider><FundPace row={row} /></LangProvider>);
  expect(screen.getByTestId("fund-goal")).toHaveTextContent(/20% APR.*\$137.*\$23.*\$114/);
});

it("separates observed APR, spot rates and the largest spread scenario", () => {
  const row = {
    strategy_id: "autopilot", observed_net_apr_pct: 3.81,
    net_carry_per_day_usd: 54, spot_net_carry_per_day_usd: 63, current_net_apr_pct: 7.9,
    largest_cex_dex_coin: "XMR", net_carry_without_top_cex_dex_per_day_usd: 47,
  } as PaybackStrategyRow;
  render(<LangProvider><FundPace row={row} /></LangProvider>);
  expect(screen.getByText(/3.8%/)).toBeTruthy();
  expect(screen.getByText(/\+\$63\//)).toBeTruthy();
  expect(screen.getByText(/XMR.*\+\$47\//)).toBeTruthy();
});

it("shows one-off rebalance costs next to the estimate that leaves them out", () => {
  const row = { strategy_id: "autopilot", net_carry_per_day_usd: 32, rebalance_one_off_cost_14d_usd: 629.19 } as PaybackStrategyRow;
  const { rerender } = render(<LangProvider><FundPace row={row} /></LangProvider>);
  expect(screen.getByText(/One-off rebalances.*-\$629/)).toBeTruthy();
  rerender(<LangProvider><FundPace row={{ ...row, rebalance_one_off_cost_14d_usd: 0 }} /></LangProvider>);
  expect(screen.queryByText(/One-off rebalances/)).toBeNull();
});
