import { describe, expect, it } from "vitest";
import { correlationGrid, dailyPnl, endAtLaunch, liveHistory, portfolioBeforeLaunch, rowHoldings } from "../portfolioHistory";
import type { AnalyticsPayload } from "../types";

const curve = (dates: string[], net_shares: number[]) => ({ dates, net_shares });

const analytics = {
  tier0_benchmark: { avg_tier0_apr_pct: 7.3 },
  curves: {
    cross_dex: curve(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"], [1, 1.01, 1.0201, 1.0201]),
    alpha_paper: curve(["2026-12-02", "2026-12-03", "2026-12-04"], [1, 0.98, 1]),
  },
  correlation: { ids: ["cross_dex", "alpha_paper"], matrix: [[1, null], [-0.4, 1]], overlap_days: 9 },
} as unknown as AnalyticsPayload;

describe("live history", () => {
  it("starts at 0% on launch and ends at the live figure", () => {
    const pts = liveHistory({ dates: ["2026-12-19", "2026-12-20"], return_pct: [0.09, 0.13] }, 0.2);
    expect(pts.map((p) => [p.date, p.pct])).toEqual([["2026-12-18", 0], ["2026-12-19", 0.09], ["2026-12-20", 0.2]]);
    // A curve that already carries its launch point keeps it.
    expect(liveHistory({ dates: ["2026-12-04", "2026-12-05"], return_pct: [0, 2.9] })).toHaveLength(2);
    // Day-1 single-point curve still uses liveReturnPct so it matches the headline figure.
    expect(liveHistory({ dates: ["2026-12-20"], return_pct: [0.1] }, 0.45).map((p) => [p.date, p.pct])).toEqual([
      ["2026-12-19", 0],
      ["2026-12-20", 0.45],
    ]);
    expect(liveHistory(null)).toEqual([]);
  });

  it("spreads several marks of one day in time but counts one P&L per day", () => {
    const pts = liveHistory({ dates: ["2026-12-22", "2026-12-22", "2026-12-23"], return_pct: [-0.1, -0.3, 0.1] });
    expect(new Set(pts.map((p) => p.ts)).size).toBe(4);
    const days = dailyPnl(pts, 100_000);
    expect(days.map((d) => d.date)).toEqual(["2026-12-22", "2026-12-23"]);
    expect(days[0].usd).toBeCloseTo(-300, 6);
    expect(days[1].usd).toBeCloseTo(400, 6);
    expect(days.reduce((s, d) => s + d.usd, 0)).toBeCloseTo(100, 6);
    expect(dailyPnl(pts, null)).toEqual([]);
  });
});

describe("before launch", () => {
  const launch = liveHistory({ dates: ["2026-12-05", "2026-12-06"], return_pct: [0.5, 0.6] })[0];

  it("shifts a backtest to end at 0% and drops days the live test already covers", () => {
    const pts = endAtLaunch({ dates: ["2026-12-01", "2026-12-02", "2026-12-04"], return_pct: [0, 25, 60] }, { ts: 0, date: "2026-12-03", pct: 0 });
    expect(pts.map((p) => p.date)).toEqual(["2026-12-01", "2026-12-02"]);
    expect(pts[1].pct).toBe(0);
    expect(pts[0].pct).toBeCloseTo(-20, 6);
    // Guards against invalid dates, null/NaN return_pct, and end <= 0.
    expect(
      endAtLaunch(
        { dates: ["bad-date", "2026-12-01", "2026-12-02"], return_pct: [1, Number.NaN, 10] },
        { ts: 0, date: "2026-12-03", pct: 0 },
      ),
    ).toEqual([]);
    expect(
      endAtLaunch(
        { dates: ["2026-12-01", "2026-12-02"], return_pct: [0, -100] },
        { ts: 0, date: "2026-12-03", pct: 0 },
      ),
    ).toEqual([]);
    expect(
      endAtLaunch(
        { dates: ["2026-12-01", "2026-12-02"], return_pct: [0, -120] },
        { ts: 0, date: "2026-12-03", pct: 0 },
      ),
    ).toEqual([]);
  });

  it("weights the strategies' own results and reserves, and stops before launch", () => {
    const pre = portfolioBeforeLaunch([{ name: "cross_dex_paper", pct: 50 }, { name: "tier0_lending_reserve", pct: 50 }], analytics, launch);
    expect(launch.date).toBe("2026-12-04");
    expect(pre?.coveragePct).toBe(100);
    expect(pre?.points.map((p) => p.date)).toEqual(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]);
    expect(pre?.points[3].pct).toBe(0);
    expect(pre?.points[3].ts).toBe(launch.ts);
    // +1%, +1% and 0% on half the capital, plus reserve interest on the other half (7.3% APR = 0.02% a day).
    expect(pre?.points[0].pct).toBeCloseTo((1 / (1.0051 ** 2 * 1.0001) - 1) * 100, 6);
  });

  it("draws nothing when most of the capital has no known history", () => {
    const weights = [{ name: "cross_dex_paper", pct: 30 }, { name: "unknown_paper", pct: 70 }];
    expect(portfolioBeforeLaunch(weights, analytics, launch)).toBeNull();
    expect(portfolioBeforeLaunch(weights, null, launch)).toBeNull();
  });
});

describe("correlations and holdings", () => {
  it("fills both halves of the grid from the lower triangle and leaves reserves out", () => {
    const grid = correlationGrid(["tier0_lending_reserve", "alpha_paper", "cross_dex_paper"], analytics);
    expect(grid?.names).toEqual(["alpha_paper", "cross_dex_paper"]);
    expect(grid?.cells).toEqual([[1, -0.4], [-0.4, 1]]);
    expect(grid?.minDays).toBe(2);
    expect(correlationGrid(["alpha_paper"], analytics)).toBeNull();
    expect(
      correlationGrid(["alpha_paper", "cross_dex_paper"], {
        ...analytics,
        correlation: { ids: ["cross_dex", "alpha_paper"], matrix: null as unknown as number[][], overlap_days: 9 },
      }),
    ).toBeNull();
  });

  it("uses sleeve weights when present and position shares otherwise", () => {
    const pos = (label: string, notional_usd: number, weight_pct: number | null) => ({ label, notional_usd, weight_pct });
    expect(rowHoldings({ positions: [pos("a", 10, 30), pos("b", 10, 70)] } as never).map((h) => h.pct)).toEqual([70, 30]);
    expect(rowHoldings({ positions: [pos("BTC", 300, null), pos("ETH", 100, null)] } as never)).toEqual([
      { name: "BTC", pct: 75 },
      { name: "ETH", pct: 25 },
    ]);
  });
});
