/**
 * Shared plumbing for the frontend ratchet tests (numeric display gate, component size ratchet).
 *
 * A ratchet baseline maps a file to a limit that may only go down: a fixed file lowers its limit, a
 * removed file leaves the baseline, and nothing is ever added or raised by hand. Mirrors
 * `tests/invariants/test_root_module_ratchet.py` on the Python side.
 */

export type Baseline = Record<string, number>;

/** Baseline after a tightening pass: drop files that are gone, lower limits; never add or raise. */
export function tightened(baseline: Baseline, current: Baseline): Baseline {
  const out: Baseline = {};
  for (const name of Object.keys(baseline).sort()) {
    if (name in current) out[name] = Math.min(baseline[name], current[name]);
  }
  return out;
}

/** Line count with Python `str.splitlines()` semantics (a trailing newline does not add a line), as `wc -l`. */
export function lineCount(source: string): number {
  if (source === "") return 0;
  const lines = source.split(/\r\n|\r|\n/);
  return lines[lines.length - 1] === "" ? lines.length - 1 : lines.length;
}

export function parseBaseline(raw: string): Baseline {
  const data: unknown = JSON.parse(raw);
  if (typeof data !== "object" || data === null || Array.isArray(data)) throw new Error("baseline must map file -> int");
  for (const [k, v] of Object.entries(data)) {
    if (!Number.isInteger(v)) throw new Error(`baseline value for ${k} must be an integer`);
  }
  return data as Baseline;
}

export function serializeBaseline(baseline: Baseline): string {
  const sorted: Baseline = {};
  for (const k of Object.keys(baseline).sort()) sorted[k] = baseline[k];
  return `${JSON.stringify(sorted, null, 1)}\n`;
}

/** `true` when the env var is "1"; Vitest mirrors `process.env` into `import.meta.env`. */
export function updateRequested(envVar: string): boolean {
  return String(import.meta.env[envVar] ?? "").trim() === "1";
}

/** Write a tightened baseline back to disk (update mode only); `node:fs` is loaded lazily, no @types/node needed. */
export async function writeBaseline(url: URL, baseline: Baseline): Promise<void> {
  const fsModule = "node:fs";
  const fs = await import(/* @vite-ignore */ fsModule);
  fs.writeFileSync(url, serializeBaseline(baseline), "utf-8");
}

/** Strip the glob prefix so keys read `components/Foo.tsx`, `App.tsx`. */
export function relKey(globPath: string): string {
  return globPath.replace(/^\.\.\//, "");
}
