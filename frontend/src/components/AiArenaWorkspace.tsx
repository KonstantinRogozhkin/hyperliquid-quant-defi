import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiJson } from "../apiClient";
import { curveSince, resetLabel } from "../arenaPeriod";
import { FETCH_TIMEOUT_MS, fmtCostUsd, fmtDuration, fmtInt, fmtPct, fmtSignedUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { AiArenaParticipant, PortfolioComparePayload } from "../types";
import { startVisiblePolling } from "../visibilityPolling";
import {
  AiArenaInspector,
  fallbackBadgeClass,
  fallbackBadgeLabel,
  leaderBlockLabel,
} from "./AiArenaInspector";
import { MultiSeriesChart, type SeriesLine } from "./Charts";
import { GlossarySortTh } from "./SortTh";
import { useColumnSort, type ColumnAccessor } from "../tableSort";

const REFRESH_MS = 60_000;
const PALETTE = [
  "#38bdf8",
  "#22c55e",
  "#a78bfa",
  "#f59e0b",
  "#f43f5e",
  "#14b8a6",
  "#60a5fa",
  "#fb923c",
  "#e879f9",
  "#94a3b8",
  "#84cc16",
  "#06b6d4",
];

type ArenaFilter = "all" | "ai" | "baselines";

function resolveModelLabel(p: AiArenaParticipant): string {
  if (p.model_label && p.model_label.trim()) return p.model_label;
  if (p.latest_decision?.stages?.length) {
    return p.latest_decision.stages
      .map((s) => s.model)
      .filter(Boolean)
      .join(" → ");
  }
  return p.model_id || p.allocator;
}

function strategyKindLabel(kind: string, t: (en: string, ru: string) => string): string {
  switch (kind) {
    case "solo":
      return t("Solo LLM", "Solo LLM");
    case "median":
      return t("Median Blend", "Медиана");
    case "council_3stage":
      return t("3-Stage Council", "Ансамбль 3 ст.");
    case "champion":
      return t("Auto Champion", "Авто-чемпион");
    case "fixed":
      return t("Baseline (fixed)", "Бейзлайн");
    default:
      return kind;
  }
}

export function AiArenaWorkspace({
  onOpenPortfolio,
  onOpenCompare,
}: {
  onOpenPortfolio?: (id: string) => void;
  onOpenCompare?: () => void;
}) {
  const { t, lang } = useLang();
  const [payload, setPayload] = useState<PortfolioComparePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<ArenaFilter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const timer = window.setTimeout(() => ctrl.abort(), FETCH_TIMEOUT_MS);
    try {
      const body = await apiJson<PortfolioComparePayload>("/api/v1/portfolios", { signal: ctrl.signal });
      if (abortRef.current === ctrl) {
        setPayload(body);
        setError(null);
      }
    } catch (err) {
      // Aborted while still the latest request: its own timer ran out, no newer request replaced it.
      if (abortRef.current === ctrl) setError(ctrl.signal.aborted ? "timeout" : err instanceof Error ? err.message : String(err));
    } finally {
      window.clearTimeout(timer);
      if (abortRef.current === ctrl) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    const stop = startVisiblePolling(() => void load(), REFRESH_MS);
    return () => {
      stop();
      abortRef.current?.abort();
    };
  }, [load]);

  const arena = payload?.ai_arena ?? null;
  const participants = useMemo(() => arena?.participants ?? [], [arena]);

  const filtered = useMemo(() => {
    if (filter === "ai") return participants.filter((p) => p.allocator === "ai_decision");
    if (filter === "baselines") return participants.filter((p) => p.allocator !== "ai_decision");
    return participants;
  }, [participants, filter]);

  const arenaSortSpec = useMemo<Record<string, ColumnAccessor<AiArenaParticipant>>>(
    () => ({
      participant: { value: (p) => `${p.arm} ${p.name}`, defaultDir: "asc" },
      model: { value: (p) => resolveModelLabel(p), defaultDir: "asc" },
      type: { value: (p) => strategyKindLabel(p.strategy_kind, t), tie: (p) => p.cadence_hours ?? null, defaultDir: "asc" },
      action: { value: (p) => p.latest_decision?.action ?? null, tie: (p) => p.latest_decision?.fallback_reason ?? p.last_fallback_reason ?? null, defaultDir: "asc" },
      apy: (p) => p.apy_pct,
      return: (p) => p.return_pct,
      excess: (p) => p.excess_usd,
      vs_v2: (p) => p.delta_vs_baseline_usd,
      cost_2x: (p) => p.double_cost_excess_usd,
      sharpe: (p) => p.sharpe,
      dd: (p) => p.max_drawdown_pct,
      hold: (p) => p.hold_rate_pct,
      api_cost: (p) => p.api_cost_usd,
    }),
    [t],
  );
  const arenaSort = useColumnSort(filtered, arenaSortSpec, { lang });

  const selected = useMemo<AiArenaParticipant | null>(() => {
    if (!participants.length) return null;
    return (
      participants.find((p) => p.id === selectedId) ??
      participants.find((p) => p.strategy_kind === "council_3stage" && p.latest_decision) ??
      participants.find((p) => p.latest_decision) ??
      participants[0]
    );
  }, [participants, selectedId]);

  const leader = useMemo(
    () => participants.find((p) => p.id === arena?.leader_id) ?? null,
    [participants, arena],
  );

  const stats = useMemo(() => {
    const aiArms = participants.filter((p) => p.allocator === "ai_decision");
    const decisions = aiArms.reduce((acc, p) => acc + (p.decisions_count ?? 0), 0);
    const violations = aiArms.reduce((acc, p) => acc + (p.safety_violations ?? 0), 0);
    const cleanPct = decisions > 0 ? ((decisions - violations) / decisions) * 100 : null;
    return { aiCount: aiArms.length, decisions, violations, cleanPct };
  }, [participants]);

  const colorById = useMemo(() => {
    const map = new Map<string, string>();
    participants.forEach((p, idx) => {
      map.set(p.id, PALETTE[idx % PALETTE.length]);
    });
    return map;
  }, [participants]);

  const excludedCount = useMemo(
    // "collecting" and "no_decisions" only mean that the period has just started, not that an arm failed
    () => participants.filter((p) => p.leader_eligible === false && /fallback|provider/.test(p.leader_block_reason ?? "")).length,
    [participants],
  );

  const resetMs = arena?.cohort_reset_ms;
  const chartData = useMemo<{ series: SeriesLine[]; dates: string[] }>(() => {
    const byId = new Map((payload?.portfolios ?? []).map((r) => [r.id, r]));
    const dateSet = new Set<string>();
    const series: SeriesLine[] = [];
    filtered.forEach((p) => {
      const curve = byId.get(p.row_id)?.curve;
      if (!curve || curve.dates.length < 2 || curve.return_pct.length < 2) return;
      const raw: Array<{ d: string; v: number }> = [];
      const len = Math.min(curve.dates.length, curve.return_pct.length);
      for (let i = 0; i < len; i += 1) {
        const v = Number(curve.return_pct[i]);
        if (Number.isFinite(v)) raw.push({ d: curve.dates[i], v });
      }
      const pts = curveSince(raw, resetMs);
      if (pts.length < 2) return;
      pts.forEach((pt) => dateSet.add(pt.d));
      series.push({
        id: p.id,
        name: `${p.arm} · ${resolveModelLabel(p)}`,
        color: colorById.get(p.id) ?? PALETTE[0],
        values: pts.map((pt) => pt.v),
        dates: pts.map((pt) => pt.d),
      });
    });
    return { series, dates: [...dateSet].sort() };
  }, [filtered, payload, colorById, resetMs]);

  const days = arena?.days ?? 0;
  const review = Math.max(1, arena?.review_days ?? 30);
  const progress = Math.min(1, days / review);

  return (
    <div className="stack" data-testid="ai-arena-workspace">
      <div className="section-head" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <div>
          <h2 className="section-title" style={{ margin: 0 }}>
            {t("AI Arena", "AI Арена")}
          </h2>
          <p className="muted" style={{ margin: "4px 0 0" }}>
            {t(
              "Live side-by-side competition of solo LLMs, median blend, and 3-stage Council against formula baselines under Profile N limits.",
              "Живое соревнование solo-моделей, медианы и 3-ступенчатого ансамбля против формульных бейзлайнов при одинаковых лимитах Profile N.",
            )}
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {onOpenCompare && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={onOpenCompare}>
              {t("Compare portfolios →", "Сравнение портфелей →")}
            </button>
          )}
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => void load()}>
            {t("Refresh", "Обновить")}
          </button>
        </div>
      </div>

      {loading && !payload && <div className="muted">{t("Loading AI Arena…", "Загружаем AI Арену…")}</div>}
      {error && (
        <div className="card neg" role="alert">
          {t("Failed to load AI Arena", "Не удалось загрузить AI Арену")}:{" "}
          {error === "timeout" ? t("the server did not answer in time", "сервер не ответил вовремя") : error}
          {payload && ` · ${t("showing the last data", "показаны последние данные")}: ${payload.generated_at_utc}`}
        </div>
      )}

      {arena && (
        <>
          <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))" }}>
            <div className="kpi-card">
              <div className="kpi-label">{t("Current leader", "Текущий лидер")}</div>
              <div className="kpi-value" style={{ fontSize: 16 }}>
                {leader ? `${leader.arm} · ${leader.name}` : "—"}
              </div>
              {leader && <code className="muted" style={{ fontSize: 11 }}>{resolveModelLabel(leader)}</code>}
              {excludedCount > 0 && (
                <small className="muted" style={{ display: "block", marginTop: 2 }}>
                  {t(
                    `${fmtInt(excludedCount)} arm(s) excluded (fallbacks)`,
                    `${fmtInt(excludedCount)} арма искл. (сбои/фолбэки)`,
                  )}
                </small>
              )}
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Promotion gate", "Promotion Gate")}</div>
              <div className="kpi-value">{fmtInt(days)} / {fmtInt(review)} {t("d", "дн")}</div>
              <div className="fund-tile-meter" style={{ marginTop: 6 }}>
                <span style={{ width: `${Math.max(2, progress * 100)}%` }} />
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Episodes recorded", "Записано эпизодов")}</div>
              <div className="kpi-value">{fmtInt(arena.episodes_recorded)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Total API cost", "Расходы API")}</div>
              <div className="kpi-value">{fmtCostUsd(arena.total_api_cost_usd, 2)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Safety clean rate", "Соблюдение лимитов")}</div>
              <div className={`kpi-value ${stats.violations > 0 ? "neg" : "pos"}`}>
                {stats.cleanPct === null ? "—" : fmtPct(stats.cleanPct, 0, false)}
              </div>
              <small className="muted">
                {fmtInt(stats.violations)} {t("blocked", "блок.")} / {fmtInt(stats.decisions)} {t("decisions", "реш.")}
              </small>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Participants", "Участники")}</div>
              <div className="kpi-value">{fmtInt(participants.length)}</div>
              <small className="muted">{fmtInt(stats.aiCount)} {t("AI arms", "AI-армов")}</small>
            </div>
          </div>

          <section className="card" data-testid="ai-arena-chart">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
              <h3 className="section-title" style={{ margin: 0 }}>
                {t("Cumulative return curves", "Кривые накопленной доходности")}
              </h3>
              <div className="segmented" role="tablist">
                {(
                  [
                    ["all", t("All", "Все"), participants.length],
                    ["ai", t("LLM & Councils", "LLM и ансамбли"), stats.aiCount],
                    ["baselines", t("Baselines", "Бейзлайны"), participants.length - stats.aiCount],
                  ] as const
                ).map(([key, label, count]) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={filter === key}
                    className={`btn btn-sm ${filter === key ? "tab-active" : ""}`}
                    onClick={() => setFilter(key)}
                  >
                    {label} ({fmtInt(count)})
                  </button>
                ))}
              </div>
            </div>
            {chartData.series.length > 0 ? (
              <>
                <MultiSeriesChart series={chartData.series} dates={chartData.dates} height={260} />
                <div className="arena-chart-legend" data-testid="ai-arena-chart-legend">
                  {chartData.series.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      className={`arena-legend-item ${selected?.id === s.id ? "is-active" : ""}`}
                      onClick={() => setSelectedId(s.id)}
                    >
                      <span
                        className="pf-dot"
                        style={{ background: s.color }}
                        data-testid={`ai-arena-legend-dot-${s.id}`}
                        aria-hidden="true"
                      />
                      <span>{s.name}</span>
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <div className="muted">{t("Not enough tick history for equity curves yet.", "Пока недостаточно истории тиков для построения кривых.")}</div>
            )}
          </section>

          <section className="card" data-testid="ai-arena-table">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
              <h3 className="section-title" style={{ margin: 0 }}>
                {t("Leaderboard — Models & Baselines", "Лидерборд — модели и бейзлайны")}
              </h3>
              {resetMs && (
                <small className="muted" data-testid="ai-arena-period">
                  {t(`All results since the last reset, ${resetLabel(resetMs, "en")}.`, `Все результаты с последнего сброса, ${resetLabel(resetMs, "ru")}`)}
                </small>
              )}
              <small className="muted">{t("Click any row to inspect its latest decision, tools, and history.", "Нажмите на строку, чтобы открыть подробный разбор решения, инструментов и истории.")}</small>
            </div>
            <div className="table-wrap">
              <table className="trial-board-table arena-leaderboard-table">
                <thead>
                  <tr>
                    <GlossarySortTh label={t("Participant", "Участник")} {...arenaSort.thProps("participant")} />
                    <GlossarySortTh label={t("Model / Stack", "Модель / стек")} {...arenaSort.thProps("model")} />
                    <GlossarySortTh label={t("Type", "Тип")} {...arenaSort.thProps("type")} />
                    <GlossarySortTh label={t("Last action", "Посл. решение")} {...arenaSort.thProps("action")} />
                    <GlossarySortTh label={t("Net APY", "APY")} {...arenaSort.thProps("apy", true)} />
                    <GlossarySortTh label={t("Return", "Доходн.")} {...arenaSort.thProps("return", true)} />
                    <GlossarySortTh label={t("Excess", "Сверх T0")} {...arenaSort.thProps("excess", true)} />
                    <GlossarySortTh label={t("vs V2", "к V2")} {...arenaSort.thProps("vs_v2", true)} />
                    <GlossarySortTh label={t("2x Cost", "2x")} {...arenaSort.thProps("cost_2x", true)} />
                    <GlossarySortTh label={t("Sharpe", "Sharpe")} {...arenaSort.thProps("sharpe", true)} />
                    <GlossarySortTh label={t("DD", "DD")} {...arenaSort.thProps("dd", true)} />
                    <GlossarySortTh label={t("HOLD", "HOLD")} {...arenaSort.thProps("hold", true)} />
                    <GlossarySortTh label={t("API $", "API $")} {...arenaSort.thProps("api_cost", true)} />
                  </tr>
                </thead>
                <tbody>
                  {arenaSort.sorted.map((p) => {
                    const isSelected = selected?.id === p.id;
                    const modelLabel = resolveModelLabel(p);
                    const ld = p.latest_decision;
                    const errReason = ld?.fallback_reason ?? p.last_fallback_reason ?? null;
                    const rowColor = colorById.get(p.id) ?? PALETTE[0];
                    return (
                      <tr
                        key={p.id}
                        className={isSelected ? "is-live" : undefined}
                        style={{ cursor: "pointer" }}
                        onClick={() => setSelectedId(p.id)}
                        data-testid={`ai-arena-row-${p.id}`}
                      >
                        <td className="arena-col-participant">
                          <span className="pf-dot" style={{ background: rowColor }} aria-hidden="true" />
                          <button type="button" className="pf-link" aria-pressed={isSelected}>
                            <b>{p.arm}</b> {p.name}
                          </button>
                          {p.id === arena.leader_id && (
                            <span className="badge badge-ok trial-live">{t("leader", "лидер")}</span>
                          )}
                          {p.leader_eligible === false && p.leader_block_reason && (
                            <span
                              className="badge badge-warn trial-live"
                              title={`${t("Excluded from leader ranking", "Исключён из рейтинга лидеров")}: ${p.leader_block_reason}`}
                              data-testid={`ai-arena-excluded-${p.id}`}
                            >
                              {leaderBlockLabel(p.leader_block_reason, t)}
                            </span>
                          )}
                        </td>
                        <td className="arena-col-model">
                          <code>{modelLabel}</code>
                        </td>
                        <td className="muted arena-col-type">
                          {strategyKindLabel(p.strategy_kind, t)}
                          {p.cadence_hours ? ` · ${fmtDuration(p.cadence_hours, "h", 0)}` : ""}
                        </td>
                        <td className="arena-col-action">
                          {ld ? (
                            <div className="arena-action-badges">
                              <span
                                className={`badge ${
                                  errReason
                                    ? fallbackBadgeClass(errReason)
                                    : ld.action === "REBALANCE"
                                      ? "badge-cyan"
                                      : "badge-ok"
                                }`}
                              >
                                {ld.action}
                              </span>
                              {!ld.safety_passed && (
                                <span className="badge badge-err">{t("blocked", "блок")}</span>
                              )}
                              {errReason && (
                                <span className={`badge ${fallbackBadgeClass(errReason)}`} title={errReason}>
                                  {fallbackBadgeLabel(errReason, t)}
                                </span>
                              )}
                            </div>
                          ) : (
                            <span className="muted">—</span>
                          )}
                        </td>
                        <td className={`num ${signCls(p.apy_pct)}`}>{p.apy_pct === null ? "—" : fmtPct(p.apy_pct, 1, true)}</td>
                        <td className={`num ${signCls(p.return_pct)}`}>{p.return_pct === null ? "—" : fmtPct(p.return_pct, 2, true)}</td>
                        <td className={`num ${signCls(p.excess_usd)}`}>{p.excess_usd === null ? "—" : fmtSignedUsd(p.excess_usd)}</td>
                        <td className={`num ${signCls(p.delta_vs_baseline_usd)}`}>
                          {p.delta_vs_baseline_usd === null ? "—" : fmtSignedUsd(p.delta_vs_baseline_usd)}
                        </td>
                        <td className={`num ${signCls(p.double_cost_excess_usd)}`}>
                          {p.double_cost_excess_usd === null ? "—" : fmtSignedUsd(p.double_cost_excess_usd)}
                        </td>
                        <td className="num">{p.sharpe === null ? "—" : fx(p.sharpe, 2)}</td>
                        <td className="num">{p.max_drawdown_pct === null ? "—" : fmtPct(p.max_drawdown_pct, 2, false)}</td>
                        <td className="num">{p.hold_rate_pct === null ? "—" : fmtPct(p.hold_rate_pct, 0, false)}</td>
                        <td className="num">{fmtCostUsd(p.api_cost_usd, 2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {selected && (
            <AiArenaInspector participant={selected} onOpenPortfolio={onOpenPortfolio} />
          )}
        </>
      )}
    </div>
  );
}
