import { describe, expect, it } from "vitest";
import { sortLeaderboardRows, getLeaderboardHorizons } from "../analyticsTableSort";
import { isPeriodReturn, resolveDisplayApr } from "../displayApr";
import { evidenceNote, gradeLabel, shownReadiness } from "../evidence";
import type { LeaderboardRow, ReturnEvidence } from "../types";

const en = (s: string) => s;
const axes = { sharpe: 100, drawdown: 90, neutrality: 100, execution: 100, payback: 100, track_record: 100 };
const evidence = (over: Partial<ReturnEvidence> = {}): ReturnEvidence => ({
  status: "unproven", sharpe_low95: -1.73, days: 24, min_days: 90, score_pct: 65.8, axes: { ...axes, sharpe: 0 }, ...over,
});
const row = (over: Partial<LeaderboardRow> = {}) =>
  ({
    id: "xs", name: "XS", is_benchmark: false, category: "Market Neutral",
    net_returns: { "7d": 1, "30d": null, ytd: 7.68, all_time: 7.68 },
    net_apy: { "7d": null, "30d": null, ytd: 223.69, all_time: 223.69 },
    readiness: { score_pct: 98.1, tier: "Curated Core", recommended_cap_weight_pct: 35, axes },
    ...over,
  }) as unknown as LeaderboardRow;
const apr = (leaderboard: LeaderboardRow, isMaster = false) =>
  resolveDisplayApr({
    id: "xs", isMaster, isReserve: false, payback: undefined, leaderboard, data: null, analytics: null, autopilotPayback: undefined,
  });

describe("evidence behind a strategy's numbers", () => {
  it("replaces the tier and the score while the result is unproven", () => {
    expect(shownReadiness(row({ evidence: evidence() }))).toMatchObject({ scorePct: 65.8, grade: "unproven", axes: { sharpe: 0 } });
    expect(shownReadiness(row({ evidence: evidence({ status: "early", score_pct: 80 }) }))).toMatchObject({ scorePct: 80, grade: "early" });
    expect(shownReadiness(row({ evidence: evidence({ status: "proven", score_pct: 98.1 }) }))).toMatchObject({ grade: "Curated Core" });
    // The fund's own row and an older backend carry no evidence.
    expect(shownReadiness(row())).toMatchObject({ scorePct: 98.1, grade: "Curated Core" });
    expect(shownReadiness(undefined)).toBeNull();
    expect(gradeLabel(null, en)).toBe("");
  });

  it("explains every status that is not proven", () => {
    expect(evidenceNote(evidence(), en)).toContain("above -1.7");
    expect(evidenceNote(evidence({ status: "early", sharpe_low95: 4.2 }), en)).toContain("24 of 90 days");
    expect(evidenceNote(evidence({ sharpe_low95: null, days: 5 }), en)).toContain("too few");
    expect(evidenceNote(evidence({ status: "proven" }), en)).toBe("");
    expect(evidenceNote(undefined, en)).toBe("");
  });

  it("shows the period return instead of the APY in the catalog", () => {
    expect(apr(row({ evidence: evidence() }))).toMatchObject({ displayAprPct: 7.68, displayAprKind: "unproven", realizedAprPct: 223.69 });
    expect(apr(row({ evidence: evidence({ status: "early" }) }))).toMatchObject({ displayAprPct: 223.69, displayAprKind: "realized" });
    expect(apr(row(), true)).toMatchObject({ displayAprPct: 223.69, displayAprKind: "realized" });
    expect([isPeriodReturn("loss"), isPeriodReturn("unproven"), isPeriodReturn("realized")]).toEqual([true, true, false]);
  });

  it("blanks the APY and sorts by the shown score in the analytics table", () => {
    const lucky = row({ id: "lucky", evidence: evidence() });
    const steady = row({ id: "steady", readiness: { ...row().readiness!, score_pct: 90 }, evidence: evidence({ status: "early", score_pct: 85 }) });
    expect(getLeaderboardHorizons(lucky, "net", "apy").all_time).toBeNull();
    expect(getLeaderboardHorizons(lucky, "net", "returns").all_time).toBe(7.68);
    expect(getLeaderboardHorizons(steady, "net", "apy").all_time).toBe(223.69);
    const sorted = sortLeaderboardRows([lucky, steady], { key: "readiness", dir: "desc" }, {
      feeMode: "net", showMode: "returns", lang: "en", catLabel: (c) => c,
    });
    expect(sorted.map((r) => r.id)).toEqual(["steady", "lucky"]);
  });
});
