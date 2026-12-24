import { describe, expect, it } from "vitest";
import { curveSince, resetLabel } from "../arenaPeriod";

const RESET = Date.UTC(2026, 11, 22, 18);
const POINTS = [
  { d: "2026-12-20", v: 0 },
  { d: "2026-12-21", v: -1 },
  { d: "2026-12-22", v: -2 },
  { d: "2026-12-23", v: -1.02 },
];

describe("arena period", () => {
  it("restarts the curve from 0% at the reset, so earlier losses do not count", () => {
    const out = curveSince(POINTS, RESET);
    expect(out.map((p) => p.d)).toEqual(["2026-12-22", "2026-12-23"]);
    expect(out[0].v).toBe(0);
    expect(out[1].v).toBeCloseTo(1, 6);
  });

  it("takes the previous close as the base when the reset is in the morning", () => {
    const morning = Date.UTC(2026, 11, 22, 6);
    const out = curveSince(POINTS, morning);
    expect(out.map((p) => p.d)).toEqual(["2026-12-21", "2026-12-22", "2026-12-23"]);
    expect(out[0].v).toBe(0);
    // The 18 hours after the reset stay in the curve, as they do in the table
    expect(out[1].v).toBeCloseTo((0.98 / 0.99 - 1) * 100, 6);
  });

  it("keeps the whole curve without a reset and drops one that ended before it", () => {
    expect(curveSince(POINTS, undefined)).toBe(POINTS);
    expect(curveSince(POINTS.slice(0, 2), RESET)).toEqual([]);
  });

  it("names the reset day in UTC", () => {
    expect(resetLabel(RESET, "ru")).toMatch(/22 дек/);
    expect(resetLabel(RESET, "en")).toBe("22 Dec");
  });
});
