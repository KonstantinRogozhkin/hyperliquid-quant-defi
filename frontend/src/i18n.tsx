import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { GLOSSARY, type GlossaryKey, type GlossaryTips } from "./glossary";

export type Lang = "en" | "ru";

const STORAGE_KEY = "hl_desk_lang";

interface LangContextValue {
  lang: Lang;
  setLang: (lang: Lang) => void;
  /** Tooltip texts for `lang`, or `null` while its lazy chunk is still loading. */
  tips: GlossaryTips | null;
}

// Default value keeps components usable outside the provider (e.g. isolated chart tests) in English.
const LangContext = createContext<LangContextValue>({ lang: "en", setLang: () => undefined, tips: null });

/*
 * Glossary tooltips (~120 kB of prose for both languages) are not needed to paint the first screen, so they are
 * fetched with a dynamic `import()` — only the active language — instead of riding along in the entry bundle.
 * Labels (`GLOSSARY`) stay synchronous so headings and column titles never flash empty.
 */
const tipsCache: Partial<Record<Lang, GlossaryTips>> = {};
const tipsInflight: Partial<Record<Lang, Promise<GlossaryTips>>> = {};
const TIPS_RETRY_DELAYS_MS = [2_000, 10_000, 30_000];

/** Fetch (once) and cache the tooltip texts for `lang`. A failed fetch is not cached, so it can be retried. */
export function loadGlossaryTips(lang: Lang): Promise<GlossaryTips> {
  const cached = tipsCache[lang];
  if (cached) return Promise.resolve(cached);
  let pending = tipsInflight[lang];
  if (!pending) {
    const chunk: Promise<GlossaryTips> =
      lang === "ru"
        ? import("./glossaryTipsRu").then((m) => m.GLOSSARY_TIPS_RU)
        : import("./glossaryTipsEn").then((m) => m.GLOSSARY_TIPS_EN);
    pending = chunk.then(
      (tips) => {
        tipsCache[lang] = tips;
        delete tipsInflight[lang];
        return tips;
      },
      (err: unknown) => {
        delete tipsInflight[lang];
        throw err;
      },
    );
    tipsInflight[lang] = pending;
  }
  return pending;
}

/** Test-only: forget loaded tooltip chunks to exercise the not-yet-loaded state. */
export function resetGlossaryTipsCacheForTests() {
  for (const lang of ["en", "ru"] as const) {
    delete tipsCache[lang];
    delete tipsInflight[lang];
  }
}

/**
 * Resolve a glossary key to the active-language label and tooltip. Until the tooltip chunk arrives the tooltip
 * shows a short placeholder rather than an empty string, so `<Tip>` keeps its anchor / info icon in place
 * (no layout shift) and the text swaps in on the next render.
 */
export function glossaryText(key: GlossaryKey, lang: Lang, tips: GlossaryTips | null) {
  const entry = GLOSSARY[key];
  const tip = tips?.[key] ?? (lang === "ru" ? "Загружаю пояснение…" : "Loading explanation…");
  return { label: lang === "ru" ? entry.ru : entry.en, tip };
}

export function detectInitialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "en" || saved === "ru") return saved;
  } catch {
    // Storage may be blocked (private mode, sandboxed iframe) — fall through to browser language.
  }
  const nav = typeof navigator !== "undefined" ? navigator.language || "" : "";
  return nav.toLowerCase().startsWith("ru") ? "ru" : "en";
}

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(detectInitialLang);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Non-persistent preference is fine.
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  // Bumped when a tooltip chunk lands: the re-render picks the texts up from `tipsCache`.
  const [, setTipsVersion] = useState(0);
  useEffect(() => {
    if (tipsCache[lang]) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const attempt = (n: number) => {
      loadGlossaryTips(lang).then(
        () => {
          if (alive) setTipsVersion((v) => v + 1);
        },
        () => {
          // Transient network / stale-deploy chunk failure: keep the placeholder and retry with backoff.
          const delay = TIPS_RETRY_DELAYS_MS[n];
          if (alive && delay !== undefined) timer = setTimeout(() => attempt(n + 1), delay);
        },
      );
    };
    attempt(0);
    return () => {
      alive = false;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [lang]);

  const tips = tipsCache[lang] ?? null;
  const value = useMemo(() => ({ lang, setLang, tips }), [lang, setLang, tips]);
  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export function useLang() {
  const { lang, setLang, tips: ctxTips } = useContext(LangContext);
  // Outside a provider (isolated component tests) fall back to whatever chunk is already cached.
  const tips = ctxTips ?? tipsCache[lang] ?? null;
  /** Pick the string for the active language. */
  const t = useCallback((en: string, ru: string) => (lang === "ru" ? ru : en), [lang]);
  /** Count-aware noun: English one/many, Russian one/few/many (1 тик, 3 тика, 5 тиков). */
  const p = useCallback(
    (n: number, enOne: string, enMany: string, ruOne: string, ruFew: string, ruMany: string) => {
      if (lang !== "ru") return Math.abs(n) === 1 ? enOne : enMany;
      return ruPlural(n, ruOne, ruFew, ruMany);
    },
    [lang],
  );
  /** Label + plain-language tooltip for a dashboard block or table column. */
  const g = useCallback((key: GlossaryKey) => glossaryText(key, lang, tips), [lang, tips]);
  return { lang, setLang, t, p, g };
}

export function ruPlural(n: number, one: string, few: string, many: string): string {
  if (!Number.isFinite(n)) return many;
  if (!Number.isInteger(n)) return few;
  const mod100 = Math.abs(Math.trunc(n)) % 100;
  const mod10 = mod100 % 10;
  if (mod100 >= 11 && mod100 <= 14) return many;
  if (mod10 === 1) return one;
  if (mod10 >= 2 && mod10 <= 4) return few;
  return many;
}

export function LangToggle() {
  const { lang, setLang } = useLang();
  return (
    <div className="segmented lang-toggle" role="group" aria-label="Language / Язык">
      {(["ru", "en"] as const).map((code) => (
        <button
          key={code}
          type="button"
          className={`btn btn-sm ${lang === code ? "tab-active" : ""}`}
          aria-pressed={lang === code}
          onClick={() => setLang(code)}
        >
          {code.toUpperCase()}
        </button>
      ))}
    </div>
  );
}
