import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiJson } from "../apiClient";
import { FETCH_TIMEOUT_MS } from "../helpers";
import { useLang, type Lang } from "../i18n";
import { humanSleeveName } from "../strategyGuideMeta";
import type { ActivityEvent, ActivityLogPayload } from "../types";
import { startVisiblePolling } from "../visibilityPolling";

type FacetKey = "level" | "category" | "mode" | "strategy";
type Filters = Record<FacetKey, string[]>;
type RangeKey = "1h" | "6h" | "24h" | "7d" | "all";

const EMPTY_FILTERS: Filters = { level: [], category: [], mode: [], strategy: [] };
const NO_STRATEGY = "__none__";
const PAGE = 150;
const AUTO_REFRESH_MS = 15_000;
const CHAIN_WINDOW_MS = 30 * 60_000;

const RANGE_MS: Record<RangeKey, number | null> = {
  "1h": 3_600_000,
  "6h": 6 * 3_600_000,
  "24h": 24 * 3_600_000,
  "7d": 7 * 24 * 3_600_000,
  all: null,
};

const LEVELS: Array<{ id: string; en: string; ru: string; tag: string }> = [
  { id: "error", en: "Errors", ru: "Ошибки", tag: "ERROR" },
  { id: "warn", en: "Warnings", ru: "Предупреждения", tag: "WARN" },
  { id: "success", en: "Success", ru: "Успех", tag: "OK" },
  { id: "info", en: "Info", ru: "Инфо", tag: "INFO" },
];

const CATEGORIES: Array<{ id: string; en: string; ru: string; mono: string }> = [
  { id: "execution", en: "Execution", ru: "Исполнение", mono: "EX" },
  { id: "mm", en: "Market making", ru: "Маркет-мейкинг", mono: "MM" },
  { id: "risk", en: "Risk", ru: "Риск", mono: "RK" },
  { id: "scheduler", en: "Scheduler", ru: "Планировщик", mono: "JB" },
  { id: "trade", en: "Trades", ru: "Сделки", mono: "TR" },
  { id: "rebalance", en: "Rebalance", ru: "Ребаланс", mono: "RB" },
  { id: "deploy", en: "Deploy", ru: "Деплой", mono: "DP" },
];

const MODES: Array<{ id: string; en: string; ru: string }> = [
  { id: "testnet", en: "Testnet", ru: "Testnet" },
  { id: "paper", en: "Paper", ru: "Paper" },
  { id: "dry_run", en: "Dry run", ru: "Dry run" },
  { id: "system", en: "System", ru: "Система" },
];

const STRATEGY_LABELS: Record<string, string> = {
  autopilot: "Autopilot",
  spot_perp: "Spot-Perp",
  spot_perp_paper: "Spot-Perp",
  cross_dex: "Cross-DEX",
  cross_dex_paper: "Cross-DEX",
  cex_dex_paper: "CEX×DEX",
  stat_arb_paper: "Stat-Arb",
  hip3_paper: "HIP-3",
  boros_paper: "Boros",
  micro_alpha_paper: "Micro-Alpha",
  xsec_alpha_paper: "X-Sec Alpha",
  metamodel: "Metamodel",
  crisis_cta: "Crisis CTA",
  testnet_alo: "Testnet ALO",
  mm_as: "MM (AS)",
  tier0_lending_reserve: "Tier-0 Lending",
  hlp_savings_reserve: "HLP Reserve",
  hyperevm_yield_stack: "HyperEVM Yield",
};

const SAVED_VIEWS: Array<{ id: string; en: string; ru: string; filters: Partial<Filters> }> = [
  { id: "all", en: "All events", ru: "Все события", filters: {} },
  { id: "problems", en: "Problems only", ru: "Только проблемы", filters: { level: ["error", "warn"] } },
  { id: "testnet", en: "Testnet execution", ru: "Исполнение testnet", filters: { category: ["execution", "mm"], mode: ["testnet"] } },
  { id: "risk", en: "Risk & circuit breaker", ru: "Риск и стоп-кран", filters: { category: ["risk"] } },
  { id: "jobs", en: "Scheduler jobs", ru: "Задачи планировщика", filters: { category: ["scheduler"] } },
];

function label(list: Array<{ id: string; en: string; ru: string }>, id: string, lang: Lang): string {
  const hit = list.find((x) => x.id === id);
  return hit ? (lang === "ru" ? hit.ru : hit.en) : id;
}

function strategyLabel(id: string | null | undefined, lang: Lang): string {
  return id ? STRATEGY_LABELS[id] ?? humanSleeveName(id, lang) : "—";
}

function facetValue(e: ActivityEvent, key: FacetKey): string {
  if (key === "strategy") return e.strategy_id || NO_STRATEGY;
  return String(e[key] ?? "");
}

function contextText(ctx: Record<string, unknown> | null | undefined): string {
  if (!ctx) return "";
  const parts: string[] = [];
  for (const v of Object.values(ctx)) {
    if (typeof v === "string" || typeof v === "number") parts.push(String(v));
    else if (Array.isArray(v)) parts.push(v.filter((x) => typeof x === "string" || typeof x === "number").join(" "));
  }
  return parts.join(" ");
}

function levelTag(level: string): string {
  return LEVELS.find((l) => l.id === level)?.tag ?? level.toUpperCase();
}

function fmtTime(tsMs: number, nowMs: number): string {
  const d = new Date(tsMs);
  const hms = d.toISOString().slice(11, 19);
  return nowMs - tsMs < 20 * 3_600_000 && new Date(nowMs).toISOString().slice(0, 10) === d.toISOString().slice(0, 10)
    ? hms
    : `${d.toISOString().slice(5, 10)} ${hms.slice(0, 5)}`;
}

export function matchesFilters(
  e: ActivityEvent,
  filters: Filters,
  query: string,
  sinceMs: number | null,
  skip?: FacetKey,
): boolean {
  for (const key of Object.keys(filters) as FacetKey[]) {
    if (key === skip) continue;
    const sel = filters[key];
    if (sel.length && !sel.includes(facetValue(e, key))) return false;
  }
  if (sinceMs !== null && e.ts_ms < sinceMs) return false;
  const q = query.trim().toLowerCase();
  if (q) {
    // Context carries the (already redacted) diagnostics, e.g. a failed job's ``last_error``.
    const hay =
      `${e.title_en} ${e.title_ru} ${e.detail_en} ${e.detail_ru} ${e.source} ${e.strategy_id ?? ""} ${contextText(e.context)}`.toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

export function ActivityWorkspace() {
  const { lang, t } = useLang();
  const [payload, setPayload] = useState<ActivityLogPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [live, setLive] = useState(true);
  const [filters, setFilters] = useState<Filters>(EMPTY_FILTERS);
  const [view, setView] = useState<string | null>("all");
  const [query, setQuery] = useState("");
  const [range, setRange] = useState<RangeKey>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [visible, setVisible] = useState(PAGE);
  const [copied, setCopied] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const body = await apiJson<ActivityLogPayload>("/api/v1/activity?limit=1000", { signal: controller.signal });
      if (controller.signal.aborted) return;
      setPayload(body);
      setError(null);
    } catch (e: unknown) {
      if (controller.signal.aborted && abortRef.current !== controller) return;
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      window.clearTimeout(timeoutId);
      if (abortRef.current === controller) { setLoading(false); abortRef.current = null; }
    }
  }, []);

  useEffect(() => {
    void load();
    return () => abortRef.current?.abort();
  }, [load]);

  // Live mode re-fetches up to 1000 events, so skip ticks while the tab is hidden and catch up once when it
  // becomes visible again. A tick never cancels a request in flight: a slow answer would then never arrive.
  useEffect(() => {
    if (!live) return undefined;
    return startVisiblePolling(() => void (abortRef.current ?? load()), AUTO_REFRESH_MS);
  }, [live, load]);

  const events = useMemo(() => payload?.events ?? [], [payload]);
  const nowMs = payload?.generated_at_ms ?? Date.now();
  const sinceMs = RANGE_MS[range] === null ? null : nowMs - (RANGE_MS[range] as number);

  const filtered = useMemo(
    () => events.filter((e) => matchesFilters(e, filters, query, sinceMs)),
    [events, filters, query, sinceMs],
  );

  const selected = useMemo(() => {
    const hit = selectedId ? events.find((e) => e.id === selectedId) : undefined;
    return hit ?? filtered[0] ?? null;
  }, [events, filtered, selectedId]);

  const chain = useMemo(() => {
    if (!selected) return [];
    // Incident context: the nearest events in time across all sources (e.g. breaker trip → executor de-risk → job).
    return events
      .filter((e) => Math.abs(e.ts_ms - selected.ts_ms) <= CHAIN_WINDOW_MS)
      .sort((a, b) => Math.abs(a.ts_ms - selected.ts_ms) - Math.abs(b.ts_ms - selected.ts_ms))
      .slice(0, 8)
      .sort((a, b) => b.ts_ms - a.ts_ms);
  }, [events, selected]);

  const strategyIds = useMemo(() => {
    const ids = new Set<string>();
    events.forEach((e) => ids.add(e.strategy_id || NO_STRATEGY));
    return Array.from(ids).sort((a, b) => (a === NO_STRATEGY ? 1 : b === NO_STRATEGY ? -1 : a.localeCompare(b)));
  }, [events]);

  const facetCount = (key: FacetKey, value: string) =>
    events.filter((e) => facetValue(e, key) === value && matchesFilters(e, filters, query, sinceMs, key)).length;

  const toggle = (key: FacetKey, value: string) => {
    setView(null);
    setVisible(PAGE);
    setFilters((prev) => {
      const cur = prev[key];
      return { ...prev, [key]: cur.includes(value) ? cur.filter((v) => v !== value) : [...cur, value] };
    });
  };

  const applyView = (id: string) => {
    const v = SAVED_VIEWS.find((x) => x.id === id);
    if (!v) return;
    setView(id);
    setVisible(PAGE);
    setFilters({ ...EMPTY_FILTERS, ...v.filters });
  };

  // Prefer the backend's current breaker state: a long-tripped breaker can fall out of the truncated history.
  const breaker = payload?.circuit_breaker ?? null;
  const latestRisk = events.find((e) => e.category === "risk" && e.source === "circuit_breaker.json");
  const breakerTripped = breaker ? breaker.tripped : latestRisk ? latestRisk.level === "error" : null;
  const breakerTs = breaker ? (breaker.tripped ? breaker.tripped_at_ms : breaker.evaluated_at_ms) : latestRisk?.ts_ms ?? null;
  const errCount = events.filter((e) => e.level === "error").length;
  const testnetCount = events.filter((e) => e.mode === "testnet").length;
  const lastEvent = events[0];

  const title = (e: ActivityEvent) => (lang === "ru" ? e.title_ru || e.title_en : e.title_en || e.title_ru);
  const detail = (e: ActivityEvent) => (lang === "ru" ? e.detail_ru || e.detail_en : e.detail_en || e.detail_ru);

  const copyJson = async () => {
    if (!selected) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(selected, null, 2));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  const facets: Array<{ key: FacetKey; title: string; options: Array<{ id: string; label: string; dot: string }> }> = [
    {
      key: "level",
      title: t("Level", "Уровень"),
      options: LEVELS.map((l) => ({ id: l.id, label: lang === "ru" ? l.ru : l.en, dot: `activity-dot-${l.id}` })),
    },
    {
      key: "category",
      title: t("Category", "Категория"),
      options: CATEGORIES.map((c) => ({ id: c.id, label: lang === "ru" ? c.ru : c.en, dot: `activity-dot-cat-${c.id}` })),
    },
    {
      key: "mode",
      title: t("Mode", "Режим"),
      options: MODES.map((m) => ({ id: m.id, label: lang === "ru" ? m.ru : m.en, dot: "activity-dot-neutral" })),
    },
    {
      key: "strategy",
      title: t("Strategy", "Стратегия"),
      options: strategyIds.map((id) => ({
        id,
        label: id === NO_STRATEGY ? t("No strategy", "Без стратегии") : strategyLabel(id, lang),
        dot: "activity-dot-neutral",
      })),
    },
  ];

  const hasFilters = Object.values(filters).some((v) => v.length > 0) || query.trim() !== "" || range !== "all";

  return (
    <div className="stack" data-testid="activity-workspace">
      <section className="card" style={{ padding: "12px 16px" }}>
        <div className="section-header" style={{ marginBottom: 0 }}>
          <div>
            <h2 className="section-title">{t("Activity Log", "Лог работы")}</h2>
            <div className="section-sub">
              {t(
                "Every recorded system action: order execution, risk checks, scheduler jobs, strategy trades and deploys",
                "Все действия системы: исполнение ордеров, риск-проверки, задачи планировщика, сделки стратегий и деплой",
              )}
            </div>
          </div>
          <div className="controls">
            <button
              type="button"
              className={`btn btn-sm activity-live ${live ? "activity-live-on" : ""}`}
              aria-pressed={live}
              onClick={() => setLive((v) => !v)}
            >
              <span className="activity-live-dot" aria-hidden="true" />
              {live ? t("Live · 15s", "Live · 15с") : t("Paused", "Пауза")}
            </button>
            <button type="button" className="btn btn-sm" onClick={() => void load()}>
              {t("Refresh", "Обновить")}
            </button>
          </div>
        </div>
      </section>

      <section className="activity-strip" aria-label={t("Activity summary", "Сводка активности")}>
        <div className="activity-strip-cell">
          <div className="kpi-label">{t("Circuit breaker", "Стоп-кран")}</div>
          <div className={`activity-strip-value ${breakerTripped ? "neg" : breakerTripped === false ? "pos" : "muted"}`}>
            {breakerTripped === null
              ? t("No data", "Нет данных")
              : `${breakerTripped ? t("Tripped", "Сработал") : t("Clear", "Чисто")}${breakerTs ? ` · ${fmtTime(breakerTs, nowMs)}` : ""}`}
          </div>
        </div>
        <div className="activity-strip-cell">
          <div className="kpi-label">{t("Errors in feed", "Ошибок в ленте")}</div>
          <div className={`activity-strip-value mono ${errCount > 0 ? "neg" : ""}`}>{errCount}</div>
        </div>
        <div className="activity-strip-cell">
          <div className="kpi-label">{t("Testnet actions", "Действий testnet")}</div>
          <div className="activity-strip-value mono">{testnetCount}</div>
        </div>
        <div className="activity-strip-cell">
          <div className="kpi-label">{t("Last event", "Последнее событие")}</div>
          <div className="activity-strip-value mono">{lastEvent ? `${fmtTime(lastEvent.ts_ms, nowMs)} UTC` : "—"}</div>
        </div>
      </section>

      {error && (
        <div className="error-box" role="alert">
          <strong>{t("Activity feed unavailable:", "Лента событий недоступна:")}</strong> {error}
        </div>
      )}

      <div className="activity-layout">
        <aside className="card activity-facets" aria-label={t("Filters", "Фильтры")}>
          <div className="activity-facet">
            <div className="activity-facet-title">{t("Saved views", "Сохранённые виды")}</div>
            {SAVED_VIEWS.map((v) => (
              <button
                key={v.id}
                type="button"
                className={`activity-view ${view === v.id ? "activity-view-active" : ""}`}
                aria-pressed={view === v.id}
                onClick={() => applyView(v.id)}
              >
                <span>{lang === "ru" ? v.ru : v.en}</span>
                <span className="mono muted">
                  {events.filter((e) => matchesFilters(e, { ...EMPTY_FILTERS, ...v.filters }, "", null)).length}
                </span>
              </button>
            ))}
          </div>
          {facets.map((f) => (
            <fieldset key={f.key} className="activity-facet">
              <legend className="activity-facet-title">{f.title}</legend>
              {f.options.map((o) => (
                <label key={o.id} className="activity-check">
                  <input
                    type="checkbox"
                    checked={filters[f.key].includes(o.id)}
                    onChange={() => toggle(f.key, o.id)}
                  />
                  <span className={`activity-dot ${o.dot}`} aria-hidden="true" />
                  <span className="activity-check-label">{o.label}</span>
                  <span className="mono muted">{facetCount(f.key, o.id)}</span>
                </label>
              ))}
            </fieldset>
          ))}
        </aside>

        <section className="card activity-feed" aria-label={t("Event feed", "Лента событий")}>
          <div className="activity-toolbar">
            <input
              className="input activity-search"
              type="search"
              value={query}
              placeholder={t("Search: coin, job, error text…", "Поиск: монета, job, текст ошибки…")}
              aria-label={t("Search events", "Поиск по событиям")}
              onChange={(e) => {
                setQuery(e.target.value);
                setVisible(PAGE);
              }}
            />
            <div className="segmented" role="group" aria-label={t("Period", "Период")}>
              {(Object.keys(RANGE_MS) as RangeKey[]).map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`btn btn-sm ${range === r ? "tab-active" : ""}`}
                  aria-pressed={range === r}
                  onClick={() => {
                    setRange(r);
                    setVisible(PAGE);
                  }}
                >
                  {r === "all" ? t("All", "Всё") : lang === "ru" ? r.replace("h", "ч").replace("d", "д") : r}
                </button>
              ))}
            </div>
            {hasFilters && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setFilters(EMPTY_FILTERS);
                  setQuery("");
                  setRange("all");
                  setView("all");
                }}
              >
                {t("Reset", "Сбросить")}
              </button>
            )}
            <span className="muted activity-count">
              {filtered.length} {t("of", "из")} {events.length}
              {payload?.truncated ? ` · ${t("newest", "последние")} ${payload.limit}` : ""}
            </span>
          </div>

          {loading && !payload ? (
            <div className="activity-empty muted">{t("Loading activity feed…", "Загрузка ленты событий…")}</div>
          ) : filtered.length === 0 ? (
            <div className="activity-empty muted">
              {events.length === 0
                ? t("No recorded actions yet", "Пока нет записанных действий")
                : t("No events match the filters", "Нет событий под выбранные фильтры")}
            </div>
          ) : (
            <ul className="activity-list">
              {filtered.slice(0, visible).map((e) => {
                const isSel = selected?.id === e.id;
                const cat = CATEGORIES.find((c) => c.id === e.category);
                return (
                  <li key={e.id}>
                    <button
                      type="button"
                      className={`activity-row ${isSel ? "activity-row-selected" : ""}`}
                      aria-pressed={isSel}
                      onClick={() => setSelectedId(e.id)}
                    >
                      <span className={`activity-mono activity-lv-${e.level}`} aria-hidden="true">
                        {cat?.mono ?? "··"}
                      </span>
                      <span className="activity-row-main">
                        <span className="activity-row-title">
                          <span className={`activity-tag activity-lv-${e.level}`}>{levelTag(e.level)}</span>
                          {title(e)}
                        </span>
                        <span className="activity-row-sub muted">
                          {label(CATEGORIES, e.category, lang)} · {strategyLabel(e.strategy_id, lang)}
                          {detail(e) ? ` · ${detail(e)}` : ""}
                        </span>
                      </span>
                      <span className="activity-row-meta">
                        <span className="mono muted">{fmtTime(e.ts_ms, nowMs)}</span>
                        <span className={`activity-mode activity-mode-${e.mode}`}>{label(MODES, e.mode, lang)}</span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
          {filtered.length > visible && (
            <button type="button" className="btn activity-more" onClick={() => setVisible((v) => v + PAGE)}>
              {t("Show more", "Показать ещё")} ({filtered.length - visible})
            </button>
          )}
        </section>

        <aside className="card activity-inspector" aria-label={t("Event details", "Детали события")}>
          {selected ? (
            <>
              <div className="stack" style={{ gap: 8 }}>
                <span className={`activity-tag activity-lv-${selected.level}`} style={{ alignSelf: "flex-start" }}>
                  {levelTag(selected.level)}
                </span>
                <h3 className="activity-inspector-title">{title(selected)}</h3>
                {detail(selected) && <p className="muted activity-inspector-detail">{detail(selected)}</p>}
              </div>
              <dl className="activity-kv">
                <dt>{t("Time", "Время")}</dt>
                <dd className="mono">{selected.observed_at_utc}</dd>
                <dt>{t("Category", "Категория")}</dt>
                <dd>{label(CATEGORIES, selected.category, lang)}</dd>
                <dt>{t("Strategy", "Стратегия")}</dt>
                <dd className="mono">{strategyLabel(selected.strategy_id, lang)}</dd>
                <dt>{t("Mode", "Режим")}</dt>
                <dd>{label(MODES, selected.mode, lang)}</dd>
                <dt>{t("Source", "Источник")}</dt>
                <dd className="mono activity-break">{selected.source}</dd>
              </dl>
              {chain.length > 1 && (
                <div className="stack" style={{ gap: 6 }}>
                  <div className="activity-facet-title">{t("Nearby chain · ±30 min", "Цепочка рядом · ±30 мин")}</div>
                  <ol className="activity-chain">
                    {chain.map((c) => (
                      <li key={c.id}>
                        <button
                          type="button"
                          className={`activity-chain-item ${c.id === selected.id ? "activity-chain-current" : ""}`}
                          onClick={() => setSelectedId(c.id)}
                        >
                          <span className={`activity-dot activity-dot-${c.level}`} aria-hidden="true" />
                          <span className="mono muted">{fmtTime(c.ts_ms, nowMs)}</span>
                          <span>{title(c)}</span>
                        </button>
                      </li>
                    ))}
                  </ol>
                </div>
              )}
              <pre className="activity-json">{JSON.stringify(selected.context, null, 2)}</pre>
              <button type="button" className="btn" onClick={() => void copyJson()}>
                {copied ? t("Copied", "Скопировано") : t("Copy JSON", "Копировать JSON")}
              </button>
            </>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              {t("Select an event to see its details", "Выберите событие, чтобы увидеть детали")}
            </p>
          )}
        </aside>
      </div>
    </div>
  );
}
