import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { AutopilotTrialBoard } from "../components/AutopilotTrialBoard";
import { LangProvider } from "../i18n";
import type { AutopilotTrial, AutopilotTrialProfile } from "../types";

const profile = (over: Partial<AutopilotTrialProfile>): AutopilotTrialProfile => ({
  is_live: false,
  caps: null,
  allocator: "model",
  net_pnl_usd: 0,
  excess_usd: 0,
  double_cost_excess_usd: 0,
  max_drawdown_pct: 0,
  coverage: true,
  days: 2,
  evidence_sufficient: false,
  mean_daily_excess_ci95_usd: null,
  cum_daily_excess_usd: [],
  ...over,
});

const trial: AutopilotTrial = {
  status: "collecting",
  live_profile: "F",
  start_ms: Date.parse("2026-12-16T20:40:00Z"),
  last_ms: Date.parse("2026-12-17T00:40:00Z"),
  days: 2,
  review_days: 30,
  aligned: true,
  complete: false,
  starting_capital_usd: 250000,
  environment_revision_count: 0,
  profiles: {
    B: profile({ net_pnl_usd: -56.79, excess_usd: -64.84 }),
    F: profile({
      is_live: true,
      net_pnl_usd: -110.67,
      excess_usd: -118.72,
      max_drawdown_pct: 0.0443,
      caps: { cta_cap: 0.1, xs_cap: 0.3, coin_cap: 0.02, freeze_loss: 0.002, defensive_loss: 0.004, defensive_drawdown: 0.01 },
    }),
  },
  comparisons: [
    { id: "F-B", candidate: "F", baseline: "B", delta_excess_usd: -53.88, mean_daily_delta_usd: null, simultaneous_ci95_usd: null, evidence_sufficient: false },
  ],
};

beforeEach(() => localStorage.setItem("hl_desk_lang", "en"));
afterEach(() => localStorage.removeItem("hl_desk_lang"));

it("shows each profile, marks the live one and the live-vs-control delta", () => {
  render(<LangProvider><AutopilotTrialBoard trial={trial} /></LangProvider>);
  const board = screen.getByTestId("autopilot-trial-board");
  expect(board).toHaveTextContent("Collecting data");
  expect(board).toHaveTextContent("Live profile F vs B");
  expect(board).toHaveTextContent("-$54");
  expect(board).toHaveTextContent("Not yet significant");
  expect(board).toHaveTextContent("Doubled risk budget");
  expect(board).toHaveTextContent("CTA 10%");
  expect(board).toHaveTextContent("-$119");
  expect(board).toHaveTextContent("2 / 30");
  expect(board.querySelector("tr.is-live")).toHaveTextContent("F");
});

it("renders nothing without trial data", () => {
  const { container } = render(<LangProvider><AutopilotTrialBoard trial={null} /></LangProvider>);
  expect(container).toBeEmptyDOMElement();
});

it("handles null live_profile without marking any trial profile live", () => {
  const noneLive: AutopilotTrial = {
    ...trial,
    live_profile: null,
    profiles: {
      B: profile({ net_pnl_usd: -56.79, excess_usd: -64.84 }),
      F: profile({ net_pnl_usd: -110.67, excess_usd: -118.72, max_drawdown_pct: 0.0443 }),
    },
  };
  render(<LangProvider><AutopilotTrialBoard trial={noneLive} /></LangProvider>);
  const board = screen.getByTestId("autopilot-trial-board");
  expect(board).not.toHaveTextContent("Live profile");
  expect(board.querySelector("tr.is-live")).toBeNull();
});
