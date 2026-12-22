import { ArrowLeftIcon } from "@phosphor-icons/react/dist/csr/ArrowLeft";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiFetch, apiJson, ensureOk } from "../apiClient";
import { FETCH_TIMEOUT_MS, fmtGrouped, fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { sleeveDisplayName } from "../strategyGuides";
import type {
  PaperRiskWatch,
  PortfolioDetailPayload,
  PortfolioDetailState,
  PortfolioLivePayload,
  PortfolioPromotion,
  PortfolioRebalanceRecord,
} from "../types";
import { startVisiblePolling } from "../visibilityPolling";
import { EquityCurveChart, MultiSeriesChart } from "./Charts";
import { isRiskWatchUsable, lossBudgetLeft, NEAR_LIMIT_SHARE } from "./FundRiskWatch";
import { ago, applyLive, basisBadge, liveStatus, PortfolioPositionsTable, statusBadge, type T } from "./PortfoliosWorkspace";
import { RebalanceSummary } from "./RebalanceSummary";

const REFRESH_MS = 60_000;
const LIVE_REFRESH_MS = 5_000;
const REBALANCES_SHOWN = 10;
/** Weights below this share of equity (in %) are treated as an empty sleeve. */
const MIN_WEIGHT_PCT = 0.005;

type LoadState = "loading" | "ready" | "not_found" | "error";
type ChartView = "daily" | "ticks";

/* ---------------------------------------------------------------- limits */

type LimitKind = "frac" | "days" | "mult" | "bool";
const LIMIT_LABELS: Record<string, { en: string; ru: string; kind: LimitKind }> = {
  freeze_loss: { en: "Daily loss that freezes new risk", ru: "Дневной убыток, при котором риск не наращивается", kind: "frac" },
  defensive_loss: { en: "Daily loss that turns on defensive mode", ru: "Дневной убыток для защитного режима", kind: "frac" },
  defensive_drawdown: { en: "Drawdown that turns on defensive mode", ru: "Просадка для защитного режима", kind: "frac" },
  net_delta_cap: { en: "Net directional exposure cap", ru: "Лимит чистой направленной позиции", kind: "frac" },
  coin_cap: { en: "Per-coin exposure cap", ru: "Лимит на одну монету", kind: "frac" },
  coin_risk_cap: { en: "Per-coin cap on weight × daily volatility", ru: "Лимит на монету: вес × дневная волатильность", kind: "frac" },
  xs_cap: { en: "Cross-sectional baskets cap", ru: "Лимит XS-корзин", kind: "frac" },
  cta_cap: { en: "CTA sleeve cap", ru: "Лимит рукава CTA", kind: "frac" },
  sleeve_dd_scale: { en: "Sleeve drawdown scaling", ru: "Масштаб просадки рукава", kind: "mult" },
  active_budget: { en: "Active budget", ru: "Активный бюджет", kind: "frac" },
  max_sleeve_weight: { en: "Max sleeve weight", ru: "Макс. доля рукава", kind: "frac" },
  incubation_weight: { en: "Incubation weight", ru: "Доля на инкубации", kind: "frac" },
  min_history_days: { en: "Min history before weighting", ru: "Мин. история до получения веса", kind: "days" },
  lookback_days: { en: "Lookback window", ru: "Окно оценки", kind: "days" },
  mean_shrink_days: { en: "Mean shrinkage horizon", ru: "Горизонт сжатия средней", kind: "days" },
  override_config_caps: { en: "Policy caps override the config", ru: "Лимиты политики важнее конфига", kind: "bool" },
  cta_below_reserve_exit: { en: "CTA exits below the reserve", ru: "CTA выходит ниже резерва", kind: "bool" },
};
const LIMIT_META_KEYS = new Set(["name", "method"]); // name the policy, limit nothing

function limitValue(value: number | boolean | string, kind: LimitKind | null, t: T): string {
  if (typeof value === "boolean") return value ? t("yes", "да") : t("no", "нет");
  if (typeof value === "string") return value;
  if (kind === "frac") return fmtPct(value * 100, 2, false);
  if (kind === "days") return fmtInt(value, t(" d", " дн"));
  if (kind === "mult") return `×${fx(value, 2)}`;
  return fmtGrouped(value);
}

export function limitRows(limits: Record<string, number | boolean | string> | null | undefined, lang: "en" | "ru", t: T) {
  if (!limits) return [];
  return Object.entries(limits)
    .filter(([key]) => !LIMIT_META_KEYS.has(key))
    .map(([key, value]) => {
      const meta = LIMIT_LABELS[key];
      return {
        key,
        label: meta ? (lang === "ru" ? meta.ru : meta.en) : key.replace(/_/g, " "),
        value: limitValue(value, meta?.kind ?? null, t),
        known: Boolean(meta),
      };
    })
    .sort((a, b) => Number(b.known) - Number(a.known));
}

/* --------------------------------------------------------------- weights */

export interface SleeveWeightRow {
  name: string;
  target_pct: number | null;
  actual_pct: number | null;
  drift_pct: number | null;
  allocation_usd: number | null;
}

/** Current sleeve weights in % of equity; from `state.sleeves`, else from the weight maps (fractions). */
export function sleeveWeights(state: PortfolioDetailState | null | undefined): SleeveWeightRow[] {
  if (!state) return [];
  let rows: SleeveWeightRow[];
  if (Array.isArray(state.sleeves) && state.sleeves.length) {
    rows = state.sleeves.map((s) => ({
      name: s.name,
      target_pct: num(s.target_weight_pct),
      actual_pct: num(s.actual_weight_pct),
      drift_pct: num(s.drift_pct),
      allocation_usd: num(s.allocation_usd),
    }));
  } else {
    const target = state.target_weights ?? {};
    const actual = state.actual_weights ?? {};
    const alloc = state.sleeve_allocations_usd ?? {};
    const names = [...new Set([...Object.keys(target), ...Object.keys(actual), ...Object.keys(alloc)])];
    rows = names.map((name) => {
      const tw = num(target[name]);
      const aw = num(actual[name]);
      return {
        name,
        target_pct: tw === null ? null : tw * 100,
        actual_pct: aw === null ? null : aw * 100,
        drift_pct: tw === null || aw === null ? null : (aw - tw) * 100,
        allocation_usd: num(alloc[name]),
      };
    });
  }
  return rows
    .filter((r) => Math.abs(r.target_pct ?? 0) >= MIN_WEIGHT_PCT || Math.abs(r.actual_pct ?? 0) >= MIN_WEIGHT_PCT)
    .sort((a, b) => (b.actual_pct ?? b.target_pct ?? 0) - (a.actual_pct ?? a.target_pct ?? 0));
}

/* ------------------------------------------------------------ rebalances */

const REASON_LABELS: Record<string, { en: string; ru: string }> = {
  deadband_drift: { en: "Weight drift past the band", ru: "Отклонение веса за порогом" },
  deadband_l1_drift: { en: "Total drift past the band", ru: "Суммарное отклонение за порогом" },
  paper_risk_budget: { en: "Daily risk budget", ru: "Дневной бюджет риска" },
  hard_limit_breach: { en: "Hard limit breach", ru: "Нарушен жёсткий лимит" },
  cap_breach: { en: "Cap breach", ru: "Превышен лимит доли" },
  full_target: { en: "Full move to target", ru: "Полный переход к цели" },
  zero_target_tail_sweep: { en: "Closing leftover sleeves", ru: "Закрытие остатков в рукавах" },
  drift_band_breach: { en: "Drift band breach", ru: "Выход за полосу отклонения" },
  regime_shift: { en: "Regime shift", ru: "Смена режима" },
};

/** `deadband_drift(69.95%)` → "Weight drift past the band · 70%". Unknown codes keep their text. */
export function rebalanceReason(code: string | null | undefined, lang: "en" | "ru"): string {
  if (!code) return "—";
  const m = /^([a-z0-9_]+)(?:\(([-\d.]+)%?\))?$/.exec(code.trim());
  if (!m) return code;
  const meta = REASON_LABELS[m[1]];
  const label = meta ? (lang === "ru" ? meta.ru : meta.en) : m[1].replace(/_/g, " ");
  return m[2] !== undefined ? `${label} · ${fmtPct(Number(m[2]), 2, false)}` : label;
}

function rebalanceTime(r: PortfolioRebalanceRecord): string {
  const ms = num(r.tick_ms);
  if (ms !== null && ms > 0) return new Date(ms).toISOString().slice(0, 16).replace("T", " ") + " UTC";
  return r.observed_at_utc ?? "—";
}

/* ------------------------------------------------------------- promotion */

function blockerText(code: string, t: T): string {
  switch (code) {
    case "collecting":
      return t("Still collecting days", "Ещё набираем дни");
    case "ci_not_above_zero":
      return t("Confidence interval not above zero", "Доверительный интервал не выше нуля");
    case "depends_on_best_day":
      return t("Edge depends on one best day", "Преимущество держится на одном лучшем дне");
    case "drawdown":
      return t("Drawdown too deep", "Слишком глубокая просадка");
    case "fails_double_costs":
      return t("Fails at double costs", "Не выдерживает двойных издержек");
    case "no_risk_limits":
      return t("No risk limits (trial control): never promoted", "Без лимитов риска (контроль эксперимента): не продвигается");
    default:
      return code.replace(/_/g, " ");
  }
}

function PromotionGate({ promotion }: { promotion: PortfolioPromotion }) {
  const { t } = useLang();
  const ci = promotion.ci95_usd;
  const progress = promotion.min_days > 0 ? Math.min(1, promotion.days / promotion.min_days) : 1;
  const cells: Array<[string, string, string]> = [
    [t("Days compared", "Дней в сравнении"), `${fmtInt(promotion.days)} / ${fmtInt(promotion.min_days)}`, ""],
    [t("Excess vs live fund", "Сверх живого фонда"), fmtSignedUsd(promotion.delta_excess_usd), signCls(promotion.delta_excess_usd)],
    [t("Mean per day", "В среднем за день"), fmtSignedUsd(promotion.mean_daily_delta_usd), signCls(promotion.mean_daily_delta_usd)],
    [t("95% interval per day", "95% интервал за день"), ci ? `${fmtSignedUsd(ci[0])} … ${fmtSignedUsd(ci[1])}` : "—", ""],
    [t("Without the best day", "Без лучшего дня"), fmtSignedUsd(promotion.delta_without_best_day_usd), signCls(promotion.delta_without_best_day_usd)],
    [t("At double costs", "При двойных издержках"), fmtSignedUsd(promotion.stressed_delta_usd), signCls(promotion.stressed_delta_usd)],
    [t("Max drawdown", "Макс. просадка"), fmtPct(promotion.max_drawdown_pct, 2, false), ""],
  ];
  return (
    <section className="card" data-testid="portfolio-promotion">
      <div className="section-header">
        <div>
          <h3 className="section-title">{t("Promotion Gate", "Promotion Gate")}</h3>
          <div className="section-sub">
            {t(
              "Daily excess over Tier-0 against the live fund on the same UTC days. Read only: passing it never switches the fund.",
              "Дневная доходность сверх Tier-0 против живого фонда за те же дни UTC. Только для чтения: прохождение не переключает фонд.",
            )}
          </div>
        </div>
        <span className={`badge ${promotion.ready ? "badge-ok" : "badge-warn"}`} data-testid="portfolio-promotion-status">
          {promotion.ready ? t("Ready to promote", "Готов к продвижению") : t("Not ready", "Не готов")}
        </span>
      </div>
      <div
        className="fund-tile-meter pf-gate-meter"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(progress * 100)}
        aria-label={t("Days collected", "Собрано дней")}
      >
        <span style={{ width: `${Math.max(2, progress * 100)}%` }} />
      </div>
      <div className="pf-detail-grid">
        {cells.map(([label, value, cls]) => (
          <div key={label}>
            <div className="kpi-label">{label}</div>
            <div className={`mono ${cls}`}>{value}</div>
          </div>
        ))}
      </div>
      {promotion.blockers.length > 0 && (
        <div className="pf-tags" data-testid="portfolio-promotion-blockers">
          {promotion.blockers.map((b) => (
            <span key={b} className="badge badge-warn">
              {blockerText(b, t)}
            </span>
          ))}
        </div>
      )}
      {promotion.first_day && (
        <small className="muted">
          {promotion.first_day} — {promotion.last_day ?? "—"}
        </small>
      )}
    </section>
  );
}

/* ------------------------------------------------------------ risk watch */

function RiskWatchCard({ watch, state, nowMs }: { watch: PaperRiskWatch | null; state: PortfolioDetailState | null; nowMs: number }) {
  const { t } = useLang();
  if (!watch || !watch.budget) {
    return (
      <section className="card" data-testid="portfolio-risk-watch">
        <h3 className="section-title">{t("Minute risk watch", "Поминутный контроль риска")}</h3>
        <div className="muted">{t("No risk estimate for this portfolio yet.", "Для этого портфеля оценки риска пока нет.")}</div>
      </section>
    );
  }
  const mode = watch.budget.mode;
  const fresh = isRiskWatchUsable(
    watch,
    { last_tick_ms: num(state?.last_tick_ms) ?? undefined, nav_guard_pending_ms: num(state?.nav_guard_pending_ms) },
    nowMs,
  );
  const modeText =
    mode === "defensive"
      ? t("Defensive mode", "Защитный режим")
      : mode === "freeze"
        ? t("Risk increases frozen", "Наращивание риска остановлено")
        : t("Normal mode", "Штатный режим");
  const received = num(watch.quotes_received);
  const required = num(watch.quotes_required);
  const complete = required !== null && received === required && !watch.missing_books?.length;
  const left = lossBudgetLeft(watch);
  const tsMs = num(watch.ts_ms);
  return (
    <section className="card" data-testid="portfolio-risk-watch">
      <div className="section-header">
        <div>
          <h3 className="section-title">{t("Minute risk watch", "Поминутный контроль риска")}</h3>
          <div className="section-sub">
            {t(
              "Loss budget between hourly ticks, re-estimated every minute at live prices.",
              "Бюджет убытка между часовыми тиками, пересчёт каждую минуту по живым ценам.",
            )}
          </div>
        </div>
        <div className="pf-tags">
          <span className={`badge ${mode === "normal" ? "badge-ok" : mode === "defensive" ? "badge-danger" : "badge-warn"}`} data-testid="portfolio-risk-mode">
            {modeText}
          </span>
          <span
            className={`badge ${fresh ? "badge-ok" : "badge-warn"}`}
            title={t("Fresh = taken after the latest tick, within 5 minutes and today (UTC)", "Свежая = снята после последнего тика, не старше 5 минут и за сегодня (UTC)")}
            data-testid="portfolio-risk-freshness"
          >
            {fresh ? t("fresh", "свежая") : t("stale", "устарела")} · {ago(tsMs, nowMs, t)}
          </span>
          {watch.urgent && <span className="badge badge-danger">{t("Recalculation requested", "Запрошен пересчёт")}</span>}
        </div>
      </div>
      <div className="pf-detail-grid">
        <div>
          <div className="kpi-label">
            {mode === "defensive" ? t("Drawdown from peak", "Просадка от пика") : t("Loss buffer to next limit", "Запас до следующего лимита")}
          </div>
          <div className="mono" data-testid="portfolio-risk-buffer">
            {mode === "defensive" ? fmtPct(watch.budget.drawdown_pct, 2, false) : fmtUsd(watch.next_loss_buffer_usd)}
          </div>
          {left !== null && mode !== "defensive" && (
            <div
              className="fund-tile-meter"
              role="meter"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(left * 100)}
              aria-label={t("Loss allowance left today", "Остаток допустимого убытка на сегодня")}
            >
              <span className={left < NEAR_LIMIT_SHARE ? "is-low" : left < 0.5 ? "is-mid" : ""} style={{ width: `${Math.max(2, left * 100)}%` }} />
            </div>
          )}
        </div>
        <div>
          <div className="kpi-label">{t("Today's P&L — estimate", "За сегодня — оценка")}</div>
          <div className={`mono ${signCls(watch.budget.daily_pnl_usd)}`}>{fmtSignedUsd(watch.budget.daily_pnl_usd)}</div>
        </div>
        <div>
          <div className="kpi-label">{t("Estimated equity", "Оценка капитала")}</div>
          <div className="mono">{fmtUsd(watch.estimated_net_usd)}</div>
        </div>
        <div>
          <div className="kpi-label">{t("Drawdown from today's peak", "Просадка от пика дня")}</div>
          <div className="mono">{fmtPct(watch.budget.drawdown_pct, 2, false)}</div>
        </div>
        <div>
          <div className="kpi-label">{t("Fresh quotes", "Свежие цены")}</div>
          <div className={`mono ${complete ? "" : "warn"}`}>
            {received === null || required === null ? "—" : `${fmtInt(received)} / ${fmtInt(required)}`}
          </div>
        </div>
      </div>
      {watch.reserve_guard?.blocked && (
        <div className="warn" role="status">
          {t("New reserve deposits and yield accrual paused.", "Новые вложения в резервы и начисление процентов приостановлены.")}
        </div>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ page */

export function PortfolioPage({
  portfolioId,
  onBack,
  onOpenStrategy,
}: {
  portfolioId: string;
  onBack: () => void;
  onOpenStrategy?: (id: string) => void;
}) {
  const { t, lang } = useLang();
  const [payload, setPayload] = useState<PortfolioDetailPayload | null>(null);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [error, setError] = useState<string | null>(null);
  const [live, setLive] = useState<PortfolioLivePayload | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [chartView, setChartView] = useState<ChartView>("daily");
  const [allRebalances, setAllRebalances] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const liveAbortRef = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const url = `/api/v1/portfolios/${encodeURIComponent(portfolioId)}`;
      const res = await apiFetch(url, { signal: controller.signal });
      if (res.status === 404) {
        if (controller.signal.aborted) return;
        setPayload(null);
        setLoadState("not_found");
        return;
      }
      await ensureOk(res, url);
      const body = (await res.json()) as PortfolioDetailPayload;
      if (controller.signal.aborted) return;
      setPayload(body);
      setError(null);
      setLoadState("ready");
      setNowMs(Date.now());
    } catch (e: unknown) {
      if (controller.signal.aborted && abortRef.current !== controller) return;
      setError(e instanceof Error ? e.message : String(e));
      setLoadState((cur) => (cur === "ready" ? cur : "error"));
    } finally {
      window.clearTimeout(timeoutId);
    }
  }, [portfolioId]);

  useEffect(() => {
    setPayload(null);
    setLoadState("loading");
    void load();
    return () => abortRef.current?.abort();
  }, [load]);
  useEffect(() => startVisiblePolling(() => void load(), REFRESH_MS), [load]);

  const loadLive = useCallback(async () => {
    liveAbortRef.current?.abort();
    const controller = new AbortController();
    liveAbortRef.current = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const body = await apiJson<PortfolioLivePayload>("/api/v1/portfolios/live", { signal: controller.signal });
      if (controller.signal.aborted) return;
      setLive(body && body.marks && body.portfolios && !Array.isArray(body.portfolios) ? body : null);
      setNowMs(Date.now());
    } catch {
      if (controller.signal.aborted && liveAbortRef.current !== controller) return;
      setLive(null);
    } finally {
      window.clearTimeout(timeoutId);
    }
  }, []);
  useEffect(() => {
    void loadLive();
    return () => liveAbortRef.current?.abort();
  }, [loadLive]);
  useEffect(() => startVisiblePolling(() => void loadLive(), LIVE_REFRESH_MS), [loadLive]);

  const row = useMemo(() => (payload ? applyLive([payload.row], live)[0] : null), [payload, live]);
  const weights = useMemo(() => sleeveWeights(payload?.state), [payload]);
  const limits = useMemo(() => limitRows(payload?.spec?.limits, lang, t), [payload, lang, t]);
  const rebalances = useMemo(() => [...(payload?.rebalances ?? [])].reverse(), [payload]);
  const tickEquity = useMemo(
    () => (payload?.ticks ?? []).map((tk) => num(tk.net_equity_usd) ?? num(tk.equity_usd)).filter((v): v is number => v !== null),
    [payload],
  );

  const back = (
    <button type="button" className="sp-back" onClick={onBack} data-testid="portfolio-page-back">
      <ArrowLeftIcon size={14} aria-hidden="true" /> {t("All portfolios", "Все портфели")}
    </button>
  );

  if (loadState === "not_found") {
    return (
      <div className="stack" data-testid="portfolio-page-not-found">
        {back}
        <section className="card">
          <h2 className="section-title">{t("Portfolio not found", "Портфель не найден")}</h2>
          <p className="muted">
            {t(
              `There is no fund portfolio “${portfolioId}”. Pages exist for the live fund and its virtual copies listed on the compare page.`,
              `Портфеля фонда «${portfolioId}» нет. Страницы есть у живого фонда и его виртуальных копий со страницы сравнения.`,
            )}
          </p>
        </section>
      </div>
    );
  }

  if (!payload || !row) {
    return (
      <div className="stack" data-testid="portfolio-page">
        {back}
        {loadState === "error" ? (
          <div className="error-box" role="alert">
            <strong>{t("Portfolio data unavailable:", "Данные по портфелю недоступны:")}</strong> {error}{" "}
            <button type="button" className="btn btn-sm" onClick={() => void load()}>
              {t("Retry", "Повторить")}
            </button>
          </div>
        ) : (
          <div className="muted" role="status">
            {t("Loading portfolio…", "Загружаем портфель…")}
          </div>
        )}
      </div>
    );
  }

  const spec = payload.spec;
  const name = spec?.name || row.name;
  const st = statusBadge(row.status, t);
  const basis = basisBadge(row.pnl_basis, t);
  const liveBadge = liveStatus(live, t);
  const state = payload.state;
  const policyName = typeof spec?.limits?.name === "string" ? spec.limits.name : null;
  const curve = row.curve;
  const shownRebalances = allRebalances ? rebalances : rebalances.slice(0, REBALANCES_SHOWN);

  return (
    <div className="stack" data-testid="portfolio-page">
      {back}
      {error && (
        <div className="error-box" role="alert">
          <strong>{t("Refresh failed, showing the last data:", "Обновить не удалось, показаны последние данные:")}</strong> {error}
        </div>
      )}

      <section className="card" style={{ padding: "12px 16px" }}>
        <div className="section-header" style={{ marginBottom: 0 }}>
          <div>
            <h2 className="section-title" data-testid="portfolio-page-title">
              {name}
            </h2>
            <div className="pf-tags">
              <span className="badge">{payload.is_primary ? t("Live fund", "Живой фонд") : t("Virtual portfolio", "Виртуальный портфель")}</span>
              <span className="badge" title={t("Allocator", "Аллокатор")}>
                {t("Allocator", "Аллокатор")}: {spec?.allocator ?? "—"}
              </span>
              {policyName && (
                <span className="badge" title={t("Risk policy", "Политика риска")}>
                  {t("Policy", "Политика")}: {policyName}
                </span>
              )}
              <span className={`badge ${st.cls}`}>{st.text}</span>
              {spec && !spec.enabled && <span className="badge badge-warn">{t("disabled in config", "выключен в конфиге")}</span>}
              {basis ? (
                <span className={`badge ${basis.cls}`} title={basis.title}>
                  {basis.text}
                </span>
              ) : (
                <span className="badge" title={t("Values of the last hourly tick", "Значения последнего часового тика")}>
                  {t("tick values", "значения тика")}
                </span>
              )}
              <small className="muted">
                {t("updated", "обновлён")} {ago(row.last_update_ms, nowMs, t)}
              </small>
            </div>
            {spec?.description && <div className="section-sub">{spec.description}</div>}
          </div>
          <div className="controls">
            <span className={`badge ${liveBadge.cls}`} title={liveBadge.title} data-testid="portfolio-live-status">
              {liveBadge.text}
            </span>
            <button type="button" className="btn btn-sm" onClick={() => void load()}>
              {t("Refresh", "Обновить")}
            </button>
          </div>
        </div>
      </section>

      <section className="kpi-grid pf-kpis" aria-label={t("Key results", "Ключевые результаты")} data-testid="portfolio-kpis">
        <div className="card">
          <div className="kpi-label">{t("Return (net)", "Доходность (нетто)")}</div>
          <div className={`kpi-value ${signCls(row.return_pct)}`}>{fmtPct(row.return_pct)}</div>
          <div className="kpi-sub">
            {fmtSignedUsd(row.pnl_usd)} · {fmtUsd(row.net_equity_usd ?? row.equity_usd, 0)}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">{t("Over Tier-0", "Сверх Tier-0")}</div>
          <div className={`kpi-value ${signCls(row.excess_vs_tier0_pct)}`}>{fmtPct(row.excess_vs_tier0_pct)}</div>
          <div className="kpi-sub">{t("vs Tier-0 lending, same days", "против Tier-0 лендинга за те же дни")}</div>
        </div>
        <div className="card">
          <div className="kpi-label">{t("Sharpe", "Шарп")}</div>
          <div className="kpi-value">{row.sharpe === null ? "—" : fx(row.sharpe, 2)}</div>
          <div className="kpi-sub">
            {t("Sortino", "Сортино")} {row.sortino === null ? "—" : fx(row.sortino, 2)}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">{t("Max drawdown", "Макс. просадка")}</div>
          <div className="kpi-value">{fmtPct(row.max_drawdown_pct, 2, false)}</div>
          <div className="kpi-sub">
            {t("now", "сейчас")} {fmtPct(row.current_drawdown_pct, 2, false)}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">{t("Days tracked", "Дней в работе")}</div>
          <div className="kpi-value">{fmtInt(row.days_tracked)}</div>
          <div className="kpi-sub">
            {t("positive days", "дней в плюсе")} {fmtPct(row.positive_days_pct, 0, false)}
          </div>
        </div>
      </section>

      <section className="card" data-testid="portfolio-chart">
        <div className="section-header">
          <div>
            <h3 className="section-title">{t("Equity curve", "Кривая капитала")}</h3>
            <div className="section-sub">
              {chartView === "daily"
                ? t("Net return from the start, by UTC day.", "Чистая доходность с начала работы, по дням UTC.")
                : t("Net equity at each of the last hourly ticks.", "Чистый капитал на последних часовых тиках.")}
            </div>
          </div>
          <div className="segmented" role="group" aria-label={t("Chart view", "Вид графика")}>
            <button type="button" className={`btn btn-sm ${chartView === "daily" ? "tab-active" : ""}`} aria-pressed={chartView === "daily"} onClick={() => setChartView("daily")}>
              {t("Daily return", "Доходность по дням")}
            </button>
            <button type="button" className={`btn btn-sm ${chartView === "ticks" ? "tab-active" : ""}`} aria-pressed={chartView === "ticks"} onClick={() => setChartView("ticks")}>
              {t("Equity by tick", "Капитал по тикам")}
            </button>
          </div>
        </div>
        {chartView === "daily" ? (
          curve && curve.return_pct.length >= 2 ? (
            <MultiSeriesChart
              series={[{ id: row.id, name, color: "#10b981", values: curve.return_pct, dates: curve.dates }]}
              dates={curve.dates}
              height={240}
              label={t("Portfolio equity curve", "Кривая капитала портфеля")}
            />
          ) : (
            <div className="muted">{t("Not enough history for a chart yet.", "Для графика пока мало истории.")}</div>
          )
        ) : (
          <EquityCurveChart values={tickEquity} initialValue={num(row.starting_capital_usd)} totalTicks={tickEquity.length} height={200} />
        )}
      </section>

      <div className="pf-page-grid">
        <section className="card" data-testid="portfolio-weights">
          <div className="section-header">
            <div>
              <h3 className="section-title">{t("Sleeve weights", "Веса рукавов")}</h3>
              <RebalanceSummary risk={state?.risk_telemetry} />
            </div>
          </div>
          {weights.length ? (
            <div className="table-wrap">
              <table className="pf-table">
                <thead>
                  <tr>
                    <th>{t("Sleeve", "Рукав")}</th>
                    <th className="num">{t("Target", "Цель")}</th>
                    <th className="num">{t("Actual", "Факт")}</th>
                    <th className="num">{t("Drift", "Отклонение")}</th>
                    <th className="num">{t("Allocation", "Капитал")}</th>
                  </tr>
                </thead>
                <tbody>
                  {weights.map((w) => (
                    <tr key={w.name} data-testid={`portfolio-weight-${w.name}`}>
                      <td>
                        {onOpenStrategy ? (
                          <button type="button" className="pf-link" onClick={() => onOpenStrategy(w.name)}>
                            {sleeveDisplayName(w.name, lang)}
                          </button>
                        ) : (
                          sleeveDisplayName(w.name, lang)
                        )}
                      </td>
                      <td className="num">{fmtPct(w.target_pct, 2, false)}</td>
                      <td className="num">{fmtPct(w.actual_pct, 2, false)}</td>
                      <td className="num">{fmtPct(w.drift_pct)}</td>
                      <td className="num">{fmtUsd(w.allocation_usd, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="muted">{t("No sleeve weights yet: the portfolio has not ticked.", "Весов пока нет: портфель ещё не делал тик.")}</div>
          )}
        </section>

        <section className="card" data-testid="portfolio-limits">
          <div className="section-header">
            <div>
              <h3 className="section-title">{t("Risk limits", "Лимиты риска")}</h3>
              <div className="section-sub">{t("From the portfolio's policy in the fund config.", "Из политики портфеля в конфиге фонда.")}</div>
            </div>
          </div>
          {limits.length ? (
            <dl className="pf-limits">
              {limits.map((l) => (
                <div key={l.key} className="pf-limit">
                  <dt className={l.known ? undefined : "mono muted"}>{l.label}</dt>
                  <dd className="mono">{l.value}</dd>
                </div>
              ))}
            </dl>
          ) : (
            <div className="muted">{t("No policy limits in the config.", "В конфиге нет лимитов политики.")}</div>
          )}
        </section>
      </div>

      <RiskWatchCard watch={payload.risk_watch} state={state} nowMs={nowMs} />

      {row.promotion ? (
        <PromotionGate promotion={row.promotion} />
      ) : payload.is_primary ? (
        <p className="muted pf-note" data-testid="portfolio-baseline-note">
          {t(
            "This is the live fund: every virtual portfolio's Promotion Gate is measured against it.",
            "Это живой фонд: Promotion Gate каждого виртуального портфеля считается против него.",
          )}
        </p>
      ) : null}

      <section className="card" data-testid="portfolio-positions-card">
        <h3 className="section-title">
          {t("Open positions by sleeve", "Открытые позиции по рукавам")} <span className="muted">({fmtInt(row.positions_count)})</span>
        </h3>
        <div className="section-sub">
          {t(
            "A fund portfolio holds sleeves: each row is the capital in one sleeve and its open P&L.",
            "Портфель фонда держит рукава: каждая строка — капитал в одном рукаве и его PnL открытых позиций.",
          )}
        </div>
        <PortfolioPositionsTable rows={row.positions} truncated={row.positions_truncated} />
      </section>

      <section className="card" data-testid="portfolio-rebalances">
        <div className="section-header">
          <div>
            <h3 className="section-title">
              {t("Recent rebalances", "Последние ребалансы")} <span className="muted">({fmtInt(state?.rebalances_count ?? rebalances.length)})</span>
            </h3>
            <div className="section-sub">{t("Newest first.", "Сначала новые.")}</div>
          </div>
        </div>
        {rebalances.length ? (
          <>
            <div className="table-wrap">
              <table className="pf-table">
                <thead>
                  <tr>
                    <th>{t("Time", "Время")}</th>
                    <th>{t("Reason", "Причина")}</th>
                    <th>{t("Trigger", "Триггер")}</th>
                    <th className="num">{t("Turnover", "Оборот")}</th>
                    <th className="num">{t("Max drift", "Макс. отклонение")}</th>
                    <th className="num">{t("Cost", "Затраты")}</th>
                  </tr>
                </thead>
                <tbody>
                  {shownRebalances.map((r, i) => (
                    <tr key={`${r.tick_ms ?? i}-${i}`}>
                      <td className="mono">{rebalanceTime(r)}</td>
                      <td>{rebalanceReason(r.reason, lang)}</td>
                      <td className="muted">{rebalanceReason(r.trigger_reason, lang)}</td>
                      <td className="num">
                        {fmtUsd(r.turnover_usd, 0)} · {fmtPct(r.turnover_pct, 2, false)}
                      </td>
                      <td className="num">{fmtPct(r.max_drift_pct, 2, false)}</td>
                      <td className="num">{fmtUsd(r.cost_usd)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {rebalances.length > REBALANCES_SHOWN && (
              <button type="button" className="btn btn-sm" onClick={() => setAllRebalances((v) => !v)}>
                {allRebalances ? t("Show fewer", "Свернуть") : t(`Show all ${fmtInt(rebalances.length)}`, `Показать все ${fmtInt(rebalances.length)}`)}
              </button>
            )}
          </>
        ) : (
          <div className="muted">{t("No rebalances yet.", "Ребалансов пока не было.")}</div>
        )}
      </section>
    </div>
  );
}
