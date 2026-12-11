import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { GLOSSARY, type GlossaryKey } from "../glossary";
import { GLOSSARY_TIPS_EN } from "../glossaryTipsEn";
import { GLOSSARY_TIPS_RU } from "../glossaryTipsRu";
import { glossaryText, LangProvider, loadGlossaryTips, resetGlossaryTipsCacheForTests, useLang } from "../i18n";

function Probe({ k }: { k: GlossaryKey }) {
  const { g } = useLang();
  const { label, tip } = g(k);
  return (
    <p>
      <span data-testid="label">{label}</span>
      <span data-testid="tip">{tip}</span>
    </p>
  );
}

describe("glossary label / lazy tooltip split", () => {
  afterEach(async () => {
    // Test files share module state (isolate: false) — leave both chunks warm for the next file.
    await Promise.all([loadGlossaryTips("en"), loadGlossaryTips("ru")]);
  });

  it("keeps every label paired with a non-empty EN and RU tooltip", () => {
    const keys = Object.keys(GLOSSARY).sort();
    expect(Object.keys(GLOSSARY_TIPS_EN).sort()).toEqual(keys);
    expect(Object.keys(GLOSSARY_TIPS_RU).sort()).toEqual(keys);
    for (const key of keys as GlossaryKey[]) {
      expect(GLOSSARY[key].en.trim()).not.toBe("");
      expect(GLOSSARY[key].ru.trim()).not.toBe("");
      expect(GLOSSARY_TIPS_EN[key].trim()).not.toBe("");
      expect(GLOSSARY_TIPS_RU[key].trim()).not.toBe("");
    }
  });

  it("serves the label immediately and a non-empty placeholder tooltip before the chunk loads", () => {
    expect(glossaryText("pillSha", "en", null)).toEqual({ label: "Build versions", tip: "Loading explanation…" });
    expect(glossaryText("pillSha", "ru", null)).toEqual({ label: "Версии сборок", tip: "Загружаю пояснение…" });
    expect(glossaryText("pillSha", "ru", GLOSSARY_TIPS_RU).tip).toBe(GLOSSARY_TIPS_RU.pillSha);
  });

  it("loads only the active language and swaps the real tooltip in once it arrives", async () => {
    resetGlossaryTipsCacheForTests();
    window.localStorage.setItem("hl_desk_lang", "ru");
    render(
      <LangProvider>
        <Probe k="pillSha" />
      </LangProvider>,
    );
    expect(screen.getByTestId("label")).toHaveTextContent("Версии сборок");
    expect(screen.getByTestId("tip")).toHaveTextContent("Загружаю пояснение…");
    expect(await screen.findByText(GLOSSARY_TIPS_RU.pillSha)).toBeInTheDocument();
  });

  it("deduplicates concurrent loads and returns the cached map afterwards", async () => {
    resetGlossaryTipsCacheForTests();
    const [a, b] = await Promise.all([loadGlossaryTips("en"), loadGlossaryTips("en")]);
    expect(a).toBe(b);
    expect(await loadGlossaryTips("en")).toBe(a);
    expect(a).toBe(GLOSSARY_TIPS_EN);
  });
});
