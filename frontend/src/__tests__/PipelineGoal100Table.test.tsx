import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test } from "vitest";
import { PipelineGoal100Table } from "../components/PipelineGoal100Table";
import { LangProvider } from "../i18n";
import type { ForwardPaperCandidate } from "../types";

function candidate(candidate_id: string, signal_version?: number): ForwardPaperCandidate {
  return {
    candidate_id,
    label_en: candidate_id,
    venues: ["hyperliquid"],
    rebalance_hours: 120,
    group: "goal_100",
    rank: 1,
    status: "tracking",
    capital_weight_pct: 0,
    isolated_from_capital: true,
    initial_capital_usd: 25000,
    nav_usd: 25000,
    maker_nav_usd: 25000,
    net_return_pct: 0,
    maker_return_pct: 0,
    fee_drag_pct: 0,
    funding_pnl_usd: 0,
    max_dd_pct: 0,
    live_hours: 0,
    rebalance_cycles: 1,
    target_cycles: 8,
    signal_version,
    active_positions: 2,
    gross_exposure_pct: 64,
    gate_ready: false,
  };
}

test("a restarted track says why it counts from zero, an untouched one does not", async () => {
  const user = userEvent.setup();
  render(
    <LangProvider>
      <PipelineGoal100Table candidates={[candidate("RESTARTED", 2), candidate("UNTOUCHED")]} currentPhase={null} />
    </LangProvider>,
  );
  const row = (id: string) => screen.getAllByText(id)[0].closest("tr") as HTMLElement;
  expect(row("RESTARTED")).toHaveTextContent("track v2");
  expect(row("UNTOUCHED")).not.toHaveTextContent("track v");
  await user.click(row("RESTARTED"));
  expect(screen.getByTestId("oos-track-restarted")).toHaveTextContent("counts from zero");
  await user.click(row("UNTOUCHED"));
  expect(screen.queryByTestId("oos-track-restarted")).toBeNull();
});
