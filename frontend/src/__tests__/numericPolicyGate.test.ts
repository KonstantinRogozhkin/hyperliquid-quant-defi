// @vitest-environment node
/**
 * Gate for the Zero-Noise numeric display policy (AGENTS.md "Numeric Display Policy").
 *
 * Every number a component renders goes through the shared formatters in `src/helpers.ts`. This test scans
 * `src/components/**\/*.tsx`, `src/App.tsx`, and `src/*.ts` helper/model files (excluding `src/helpers.ts`
 * and `*.d.ts`) for raw `.toFixed(` / `.toLocaleString(` calls. A call passes when:
 *
 * 1. its line, or the line before it, carries a `// numeric-policy: <reason>` comment — reserved for values
 *    that are not display numbers (SVG coordinates and path math: `// numeric-policy: svg`, CSS values); or
 * 2. it is counted in the committed per-file baseline `fixtures/numericPolicyBaseline.json`, which may only
 *    shrink (a file missing from the baseline is allowed 0 calls).
 *
 * Tighten the baseline after moving calls onto helpers (it never loosens: no new files, no higher limits):
 *
 *     cd frontend && NUMERIC_POLICY_UPDATE=1 npx vitest run src/__tests__/numericPolicyGate.test.ts
 */
import { describe, expect, it } from "vitest";
import baselineRaw from "./fixtures/numericPolicyBaseline.json?raw";
import { parseBaseline, relKey, tightened, updateRequested, writeBaseline, type Baseline } from "./ratchet";

const UPDATE_ENV = "NUMERIC_POLICY_UPDATE";
const UPDATE_CMD = `cd frontend && ${UPDATE_ENV}=1 npx vitest run src/__tests__/numericPolicyGate.test.ts`;
const BASELINE_URL = new URL("./fixtures/numericPolicyBaseline.json", import.meta.url);

const RAW_CALL = /\.(?:toFixed|toLocaleString)\(/g;
const MARKER = /\/\/\s*numeric-policy:\s*\S/;

const SOURCES: Record<string, string> = Object.fromEntries(
  Object.entries({
    ...import.meta.glob<string>(["../components/**/*.tsx", "!../components/**/__tests__/**"], {
      query: "?raw",
      import: "default",
      eager: true,
    }),
    ...import.meta.glob<string>("../App.tsx", { query: "?raw", import: "default", eager: true }),
    ...import.meta.glob<string>(["../*.ts", "!../helpers.ts", "!../*.d.ts"], {
      query: "?raw",
      import: "default",
      eager: true,
    }),
  }).map(([path, src]) => [relKey(path), src]),
);

/** Raw calls in `source` that carry no `// numeric-policy:` marker on their line or the line before. */
function unmarkedRawCalls(source: string): Array<{ line: number; text: string }> {
  const lines = source.split(/\r\n|\r|\n/);
  const hits: Array<{ line: number; text: string }> = [];
  lines.forEach((text, i) => {
    const calls = text.match(RAW_CALL)?.length ?? 0;
    if (calls === 0) return;
    if (MARKER.test(text) || (i > 0 && MARKER.test(lines[i - 1]))) return;
    for (let k = 0; k < calls; k += 1) hits.push({ line: i + 1, text: text.trim() });
  });
  return hits;
}

function currentCounts(): Baseline {
  const counts: Baseline = {};
  for (const [file, src] of Object.entries(SOURCES)) {
    const n = unmarkedRawCalls(src).length;
    if (n > 0) counts[file] = n;
  }
  return counts;
}

async function loadBaseline(): Promise<Baseline> {
  const baseline = parseBaseline(baselineRaw);
  if (!updateRequested(UPDATE_ENV)) return baseline;
  // A file with 0 calls is absent from `current`, so tightening drops it from the baseline.
  const next = tightened(baseline, currentCounts());
  if (JSON.stringify(next) !== JSON.stringify(baseline)) await writeBaseline(BASELINE_URL, next);
  return next;
}

const baseline = await loadBaseline();

describe("numeric display policy gate", () => {
  it("scans the component and helper sources", () => {
    expect(Object.keys(SOURCES).length).toBeGreaterThan(10);
    expect(SOURCES).toHaveProperty("App.tsx");
    expect(SOURCES).toHaveProperty("strategyCatalog.ts");
    expect(SOURCES).not.toHaveProperty("helpers.ts");
  });

  it("no file has more raw .toFixed/.toLocaleString calls than its baseline", () => {
    const over = Object.entries(SOURCES)
      .map(([file, src]) => ({ file, hits: unmarkedRawCalls(src), limit: baseline[file] ?? 0 }))
      .filter(({ hits, limit }) => hits.length > limit);
    const report = over
      .map(
        ({ file, hits, limit }) =>
          `  ${file}: ${hits.length} raw calls > limit ${limit}\n` +
          hits.map((h) => `    L${h.line}: ${h.text}`).join("\n"),
      )
      .join("\n");
    expect(
      over,
      `Raw .toFixed(/.toLocaleString( calls above the numeric-policy baseline:\n${report}\n` +
        "Render display numbers through the shared formatters in src/helpers.ts (fmtUsd, fmtPct, fmtBps, " +
        "fmtDuration, fmtLeverage, fmtScore, fmtGrouped, fmtPctNum, ...). For values that are not display " +
        "numbers (SVG coordinates, path math, CSS) add `// numeric-policy: svg` on the line or the line before. " +
        "Never raise a limit in src/__tests__/fixtures/numericPolicyBaseline.json.",
    ).toEqual([]);
  });

  it("baseline is tight", () => {
    const expected = tightened(baseline, currentCounts());
    const loose = Object.entries(baseline)
      .filter(([file, limit]) => expected[file] !== limit)
      .map(([file, limit]) => (file in expected ? `${file}: ${limit} -> ${expected[file]}` : `${file}: removed`));
    expect(
      loose,
      `Raw calls were removed; tighten the numeric-policy baseline:\n  ${loose.join("\n  ")}\nRun: ${UPDATE_CMD}`,
    ).toEqual([]);
  });

  it("counts unmarked calls and honours the marker on the line or the line before", () => {
    const src = [
      "const a = x.toFixed(1);",
      "// numeric-policy: svg",
      "const b = `${x.toFixed(1)},${y.toFixed(1)}`;",
      "const c = n.toLocaleString(); // numeric-policy: css",
      "// numeric-policy:",
      "const d = z.toFixed(2);",
    ].join("\n");
    expect(unmarkedRawCalls(src).map((h) => h.line)).toEqual([1, 6]);
  });

  it("tightening never loosens", () => {
    expect(tightened({ "a.tsx": 10, "b.tsx": 20, "gone.tsx": 5 }, { "a.tsx": 12, "b.tsx": 15, "new.tsx": 1 })).toEqual({
      "a.tsx": 10,
      "b.tsx": 15,
    });
  });
});
