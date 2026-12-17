import { describe, expect, it } from "vitest";
import { fmtDuration, fmtGrouped, fmtLeverage, fmtPctNum, fmtScore } from "../helpers";

const NNBSP = " ";

describe("fmtGrouped signed", () => {
  it("prefixes positives with + and keeps zero unsigned", () => {
    expect(fmtGrouped(1.04, 1, true)).toBe("+1");
    expect(fmtGrouped(-2.35, 1, true)).toBe("-2.4");
    expect(fmtGrouped(0.04, 1, true)).toBe("0");
    expect(fmtGrouped(-0.04, 1, true)).toBe("0");
    expect(fmtGrouped(12345.6, 1, true)).toBe(`+12${NNBSP}345.6`);
  });

  it("stays unsigned by default", () => {
    expect(fmtGrouped(1.5, 1)).toBe("1.5");
    expect(fmtGrouped(null)).toBe("—");
  });
});

describe("fmtDuration", () => {
  it("strips trailing .0 and appends the unit verbatim", () => {
    expect(fmtDuration(18.04, "h")).toBe("18h");
    expect(fmtDuration(18, "h")).toBe("18h");
    expect(fmtDuration(2.25, " d")).toBe("2.3 d");
    expect(fmtDuration(4.96, "д")).toBe("5д");
  });

  it("supports whole-unit precision and narrow no-break space grouping", () => {
    expect(fmtDuration(36.6, "d", 0)).toBe("37d");
    expect(fmtDuration(1234.5, " h")).toBe(`1${NNBSP}234.5 h`);
    expect(fmtDuration(1234.5, " h")).not.toContain(",");
  });

  it("snaps sub-resolution values to 0 and renders missing values as a dash", () => {
    expect(fmtDuration(0.04, "h")).toBe("0h");
    expect(fmtDuration(-0.01)).toBe("0");
    expect(fmtDuration(null, "h")).toBe("—");
    expect(fmtDuration(undefined)).toBe("—");
    expect(fmtDuration(Number.NaN, "d")).toBe("—");
  });
});

describe("fmtLeverage", () => {
  it("keeps at most 2 decimals without trailing zeros", () => {
    expect(fmtLeverage(1.35)).toBe("1.35x");
    expect(fmtLeverage(2)).toBe("2x");
    expect(fmtLeverage(1.5)).toBe("1.5x");
    expect(fmtLeverage(0.004)).toBe("0x");
    expect(fmtLeverage(1.999)).toBe("2x");
    expect(fmtLeverage(null)).toBe("—");
  });
});

describe("fmtScore", () => {
  it("renders whole scores, optionally out of a maximum", () => {
    expect(fmtScore(72.6)).toBe("73");
    expect(fmtScore(72.6, 100)).toBe("73/100");
    expect(fmtScore(0)).toBe("0");
    expect(fmtScore(-0.3)).toBe("0");
    expect(fmtScore(1500, 2000)).toBe(`1${NNBSP}500/2${NNBSP}000`);
    expect(fmtScore(null, 100)).toBe("—");
  });
});

describe("fmtPctNum", () => {
  it("follows fmtPct Zero-Noise rules without the % sign", () => {
    expect(fmtPctNum(1.23)).toBe("+1.2");
    expect(fmtPctNum(-0.3)).toBe("-0.3");
    expect(fmtPctNum(-0.317)).toBe("-0.32");
    expect(fmtPctNum(25.43)).toBe("+25");
    expect(fmtPctNum(0.004)).toBe("0");
    expect(fmtPctNum(37, 2, false)).toBe("37");
    expect(fmtPctNum(null)).toBe("—");
  });
});
