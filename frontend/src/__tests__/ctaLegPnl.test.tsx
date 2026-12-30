/** The API sends 0 as the P&L of a Crisis-CTA leg in `payback.open_positions`: the fund does not measure it per leg. */
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { CapitalPaybackTab } from "../components/CapitalPaybackTab";
import { LangProvider } from "../i18n";
import type { PaybackPayload } from "../types";

const deal = (over: object) => ({
  strategy_label_en: "Book", strategy_label_ru: "Книга", direction: "Long Perp", notional_usd: 1_000, hours_held: 5,
  entry_plus_exit_cost_usd: 1, payback_pct: 0, carry_per_day_usd: 1, live_apr_pct: 5, eta_breakeven_hours: null,
  status_code: "flat", status_en: "Flat", status_ru: "Ровно", earned_carry_usd: 0, basis_mtm_usd: 0, net_pnl_usd: 0, ...over,
});

it("shows a dash instead of an invented zero for a CTA leg, and keeps a measured zero", async () => {
  const payback = {
    primary_strategy_id: "autopilot",
    strategies: [{ strategy_id: "autopilot", label_en: "Fund", label_ru: "Фонд", category: "Multi-Strategy", status_code: "flat", history: [] }],
    open_positions: [
      deal({ strategy_id: "autopilot", symbol: "BTC (CTA)" }),
      deal({ strategy_id: "hip3_paper", symbol: "GOLD" }),
      deal({ strategy_id: "hip3_paper", symbol: "TSLA", earned_carry_usd: -7, basis_mtm_usd: -9 }),
    ],
    churn_detectors: [],
  } as unknown as PaybackPayload;
  render(<LangProvider><CapitalPaybackTab overview={null} payback={payback} /></LangProvider>);

  const table = screen.getByText("BTC (CTA)").closest("table")!;
  const rows = () => within(table).getAllByRole("row").slice(1);
  const carryAndBasis = (symbol: string) => {
    const row = rows().find((r) => r.textContent?.startsWith(symbol))!;
    return [...row.querySelectorAll("td")].slice(5, 7).map((td) => td.textContent);
  };
  expect(carryAndBasis("BTC (CTA)")).toEqual(["—", "—"]);
  expect(carryAndBasis("GOLD")).toEqual(["$0", "$0"]);
  // An unknown value goes last in either direction, a measured zero does not.
  const header = within(table).getAllByRole("columnheader")[5];
  const user = userEvent.setup();
  for (const order of [["GOLD", "TSLA", "BTC (CTA)"], ["TSLA", "GOLD", "BTC (CTA)"]]) {
    await user.click(within(header).queryByRole("button") ?? header);
    expect(rows().map((r) => r.querySelector("strong")!.textContent)).toEqual(order);
  }
});
