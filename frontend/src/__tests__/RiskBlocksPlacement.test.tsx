import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { AnalyticsRiskTab } from "../components/AnalyticsRiskTab";
import { HomeWorkspace } from "../components/HomeWorkspace";
import { LangProvider } from "../i18n";
import type { AutopilotTrial, OverviewPayload, PaperRiskWatch } from "../types";

const stamp = Date.parse("2026-12-15T14:35:00Z");
const tick = Date.parse("2026-12-15T12:40:00Z");
const day = Math.floor(stamp / 86_400_000);

const watch: PaperRiskWatch = {
  base_tick_ms: tick,
  ts_ms: stamp,
  budget: { day_utc: day, daily_pnl_usd: -90, drawdown_pct: 0.03, opening_net_usd: 250_908, peak_net_usd: 250_950, mode: "normal" },
  estimated_net_usd: 250_818,
  next_loss_buffer_usd: 161,
  urgent: false,
  quotes_received: 34,
  quotes_required: 34,
};

const trial: AutopilotTrial = {
  status: "collecting",
  live_profile: "F",
  start_ms: Date.parse("2026-12-14T20:40:00Z"),
  last_ms: tick,
  days: 0,
  review_days: 30,
  aligned: true,
  complete: false,
  starting_capital_usd: 250_000,
  environment_revision_count: 0,
  profiles: {
    F: {
      is_live: true,
      caps: null,
      allocator: "model",
      net_pnl_usd: -110,
      excess_usd: -118,
      double_cost_excess_usd: -120,
      max_drawdown_pct: 0.04,
      coverage: true,
      days: 0,
      evidence_sufficient: false,
      mean_daily_excess_ci95_usd: null,
      cum_daily_excess_usd: [],
    },
  },
  comparisons: [],
};

const overview = {
  generated_at_utc: "2026-12-15 14:35 UTC",
  autopilot: { last_tick_ms: tick, starting_capital_usd: 250_000, sleeves: [] },
  autopilot_watch: watch,
  autopilot_trial: trial,
} as unknown as OverviewPayload;

beforeEach(() => {
  localStorage.setItem("hl_desk_lang", "en");
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(stamp);
});
afterEach(() => {
  vi.useRealTimers();
  localStorage.removeItem("hl_desk_lang");
});

it("shows the intraday risk watch and the risk-profile trial on the PRO Performance & Risk page", () => {
  render(
    <LangProvider>
      <AnalyticsRiskTab analytics={null} overview={overview} />
    </LangProvider>,
  );
  expect(screen.getByTestId("fund-risk-watch")).toHaveTextContent("Demo fund — Intraday risk");
  expect(screen.getByTestId("autopilot-trial-board")).toHaveTextContent("Risk profiles — forward trial");
});

it("keeps both PRO risk blocks off the Simple returns page", () => {
  render(
    <LangProvider>
      <AnalyticsRiskTab simple analytics={null} overview={overview} />
    </LangProvider>,
  );
  expect(screen.queryByTestId("fund-risk-watch")).toBeNull();
  expect(screen.queryByTestId("autopilot-trial-board")).toBeNull();
});

it("no longer renders the PRO risk blocks on the home screen", () => {
  render(
    <LangProvider>
      <HomeWorkspace data={overview} proMode walletSession={null} onNavigate={() => {}} />
    </LangProvider>,
  );
  expect(screen.queryByTestId("fund-risk-watch")).toBeNull();
  expect(screen.queryByTestId("autopilot-trial-board")).toBeNull();
});
