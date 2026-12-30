// @vitest-environment node
/**
 * The desk polls `/api/v1/overview?view=desk`: the overview without the branches listed in
 * `src/hl_quant/api/overview_views.py`. A screen that starts to read one of those names would get `undefined`
 * without any error, so no source file may mention them. Take the name out of `overview_views.py` first.
 */
import { describe, expect, it } from "vitest";

const REPO = new URL("../../../", import.meta.url);

const SOURCES: Record<string, string> = import.meta.glob("../**/*.{ts,tsx}", { query: "?raw", import: "default", eager: true });
/** Type declarations and the prose of the release chronicle name the fields without reading them. */
const NOT_READERS = /^\.\.\/(?:__tests__\/|types\/|types(?:\.generated)?\.ts$|changelogData\.ts$)|^\.\//;

async function omittedNames(): Promise<string[]> {
  const fsModule = "node:fs";
  const fs = await import(/* @vite-ignore */ fsModule);
  const source: string = fs.readFileSync(new URL("src/hl_quant/api/overview_views.py", REPO), "utf-8");
  const block = (name: string) => new RegExp(`^${name}[^=]*= (?:frozenset\\()?\\s*[({]([^)}]*)[)}]`, "m").exec(source)?.[1] ?? "";
  const literals = (text: string) => [...text.matchAll(/^\s*"([^"]+)",/gm)].map((m) => m[1]);
  const paths = literals(block("DESK_OMITTED_PATHS"));
  const bookKeys = literals(block("DESK_OMITTED_BOOK_KEYS"));
  expect(paths).toContain("mm_session");
  expect(bookKeys).toContain("recent_gate_rejections");
  return [...new Set([...paths.map((path) => path.split(".").at(-1) as string), ...bookKeys])];
}

function readers(sources: Record<string, string>, names: string[]): Record<string, readonly string[]> {
  const word = new RegExp(`\\b(?:${names.join("|")})\\b`, "g");
  return Object.fromEntries(
    Object.entries(sources)
      .filter(([file]) => !NOT_READERS.test(file))
      .map(([file, text]) => [file, [...new Set(text.match(word) ?? [])]] as const)
      .filter(([, hits]) => hits.length > 0),
  );
}

describe("overview view=desk", () => {
  it("no screen reads a field that the desk view leaves out", async () => {
    expect(Object.keys(SOURCES).filter((file) => !NOT_READERS.test(file)).length).toBeGreaterThan(50);
    expect(readers(SOURCES, await omittedNames())).toEqual({});
  });

  it("catches a new reader", async () => {
    const names = await omittedNames();
    expect(readers({ "../components/New.tsx": "overview.hlp_hedge?.equity" }, names)).toEqual({ "../components/New.tsx": ["hlp_hedge"] });
    expect(readers({ "../types/overview.ts": "hlp_hedge?: unknown;" }, names)).toEqual({});
  });
});
