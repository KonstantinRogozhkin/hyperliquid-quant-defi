import { render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { TestnetAuditTable } from "../components/StrategiesResearchTables";
import { breakerReasonLabel } from "../fundBreaker";
import { LangProvider } from "../i18n";
import type { TestnetAuditRecord } from "../types";

afterEach(() => localStorage.removeItem("hl_desk_lang"));

const cycle: TestnetAuditRecord = {
  ts_ms: 1, observed_at_utc: "2026-12-24 16:10 UTC", status: "ok", violations: [], cancelled_count: 0, placed_count: 1,
  total_notional_usd: 33, high_water_mark_usd: 594, blocked_isolated_coins: [],
};

it("tells the leg check from the rebalance cycle before it", () => {
  localStorage.setItem("hl_desk_lang", "ru");
  const legs = { ...cycle, status: "neutrality_review", event: "leg_reconciliation" };
  render(
    <LangProvider>
      <TestnetAuditTable rows={[legs, cycle]} />
    </LangProvider>,
  );
  const [, first, second] = screen.getAllByRole("row");
  expect(within(first).getByText("сверка ног")).toBeInTheDocument();
  expect(within(second).queryByText("сверка ног")).toBeNull();
});

it("names a stopped market stress scan", () => {
  expect(breakerReasonLabel("h6_feed_stale").ru).toBe("Скан рыночного стресса устарел (H6)");
});
