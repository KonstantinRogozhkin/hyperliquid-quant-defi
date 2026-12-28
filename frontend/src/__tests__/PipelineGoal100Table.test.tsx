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
  await user.keyboard("{Escape}");
  await user.click(row("UNTOUCHED"));
  expect(screen.queryByTestId("oos-track-restarted")).toBeNull();
});

test("lists the most profitable first and the strategies without a first tick last", () => {
  const withNet = (id: string, net: number, status = "tracking") => ({ ...candidate(id), net_return_pct: net, status });
  render(
    <LangProvider>
      <PipelineGoal100Table
        candidates={[withNet("LOSS", -2), withNet("PENDING", 0, "pending"), withNet("BEST", 9), withNet("GAIN", 1)]}
        currentPhase={null}
      />
    </LangProvider>,
  );
  const ids = screen.getAllByTestId(/^forward-paper-/).map((r) => r.getAttribute("data-testid"));
  expect(ids).toEqual(["forward-paper-BEST", "forward-paper-GAIN", "forward-paper-LOSS", "forward-paper-PENDING"]);
  expect(screen.getByRole("columnheader", { name: /Net return/ })).toHaveAttribute("aria-sort", "descending");
  expect(screen.getByTestId("forward-paper-PENDING")).not.toHaveTextContent("0%0%");
});

test("shows the cycles the gate counts and keeps empty rebalances apart", async () => {
  const user = userEvent.setup();
  const mixed = { ...candidate("MIXED"), rebalance_cycles: 18, traded_cycles: 6, target_cycles: 10 };
  const older = { ...candidate("OLDER_API"), rebalance_cycles: 18, target_cycles: 10 };
  render(
    <LangProvider>
      <PipelineGoal100Table candidates={[mixed, older]} currentPhase={null} />
    </LangProvider>,
  );
  expect(screen.getByTestId("forward-paper-MIXED")).toHaveTextContent("6/10");
  expect(screen.getByTestId("forward-paper-OLDER_API")).toHaveTextContent("—/10");
  await user.click(screen.getByTestId("forward-paper-MIXED"));
  const dialog = screen.getByRole("dialog");
  expect(dialog).toHaveTextContent("6 / 10");
  expect(dialog).toHaveTextContent("all 18");
  expect(dialog).not.toHaveTextContent("18 / 10");
});
