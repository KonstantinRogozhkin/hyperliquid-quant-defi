// @vitest-environment node
/**
 * Ratchet: components in `src/components/*.tsx` may only shrink.
 *
 * Frontend twin of `tests/invariants/test_root_module_ratchet.py`. The committed baseline
 * `fixtures/componentSizeBaseline.json` maps each existing component to its line count:
 *
 * 1. A component in the baseline may not grow above its limit: move new code into a new, smaller component
 *    (or a helper module) and import it. Shrinking is always allowed.
 * 2. A new component (not in the baseline) must stay within NEW_COMPONENT_MAX_LINES.
 * 3. The baseline stays tight: a removed component leaves it and a shrunk one lowers its limit.
 *    Tighten it (it never loosens: no new entries, no higher limits) with:
 *
 *        cd frontend && COMPONENT_RATCHET_UPDATE=1 npx vitest run src/__tests__/componentSizeRatchet.test.ts
 */
import { describe, expect, it } from "vitest";
import baselineRaw from "./fixtures/componentSizeBaseline.json?raw";
import { lineCount, parseBaseline, tightened, updateRequested, writeBaseline, type Baseline } from "./ratchet";

const NEW_COMPONENT_MAX_LINES = 600;
const UPDATE_ENV = "COMPONENT_RATCHET_UPDATE";
const UPDATE_CMD = `cd frontend && ${UPDATE_ENV}=1 npx vitest run src/__tests__/componentSizeRatchet.test.ts`;
const BASELINE_URL = new URL("./fixtures/componentSizeBaseline.json", import.meta.url);

const SOURCES = import.meta.glob<string>("../components/*.tsx", { query: "?raw", import: "default", eager: true });

function current(): Baseline {
  const out: Baseline = {};
  for (const [path, src] of Object.entries(SOURCES)) out[path.replace(/^\.\.\/components\//, "")] = lineCount(src);
  return out;
}

async function loadBaseline(): Promise<Baseline> {
  const baseline = parseBaseline(baselineRaw);
  if (!updateRequested(UPDATE_ENV)) return baseline;
  const next = tightened(baseline, current());
  if (JSON.stringify(next) !== JSON.stringify(baseline)) await writeBaseline(BASELINE_URL, next);
  return next;
}

const baseline = await loadBaseline();

describe("component size ratchet", () => {
  it("scans the components", () => {
    expect(Object.keys(current()).length).toBeGreaterThan(10);
  });

  it("baselined components do not grow", () => {
    const grown = Object.entries(current())
      .filter(([name, n]) => name in baseline && n > baseline[name])
      .map(([name, n]) => `  ${name}: ${n} lines > limit ${baseline[name]} (+${n - baseline[name]})`);
    expect(
      grown,
      `Component(s) grew above their size ratchet baseline:\n${grown.join("\n")}\n` +
        "Components may only shrink. Move the new code into a new, smaller component or a helper module and " +
        "import it. Never raise a limit in src/__tests__/fixtures/componentSizeBaseline.json.",
    ).toEqual([]);
  });

  it(`new components stay within ${NEW_COMPONENT_MAX_LINES} lines`, () => {
    const big = Object.entries(current())
      .filter(([name, n]) => !(name in baseline) && n > NEW_COMPONENT_MAX_LINES)
      .map(([name, n]) => `  ${name}: ${n} lines > ${NEW_COMPONENT_MAX_LINES}`);
    expect(
      big,
      `New component(s) above ${NEW_COMPONENT_MAX_LINES} lines:\n${big.join("\n")}\n` +
        "Split them into smaller components. Never add a component to the baseline by hand.",
    ).toEqual([]);
  });

  it("baseline is tight", () => {
    const expected = tightened(baseline, current());
    const loose = Object.entries(baseline)
      .filter(([name, limit]) => expected[name] !== limit)
      .map(([name, limit]) => (name in expected ? `${name}: ${limit} -> ${expected[name]}` : `${name}: removed`));
    expect(
      loose,
      `Components shrank or were removed; tighten the size ratchet baseline:\n  ${loose.join("\n  ")}\nRun: ${UPDATE_CMD}`,
    ).toEqual([]);
  });

  it("line count matches wc -l", () => {
    expect(lineCount("")).toBe(0);
    expect(lineCount("a\nb\n")).toBe(2);
    expect(lineCount("a\nb")).toBe(2);
    expect(lineCount("a\r\nb\r\n\n")).toBe(3);
  });
});
