import { AutopilotTrialBoard } from "./AutopilotTrialBoard";
import { FundRiskWatch } from "./FundRiskWatch";
import { PerformanceOverview } from "./PerformanceOverview";
import { useMemo, useState } from "react";
import { MultiSeriesChart, OlsScatterChart, type SeriesLine } from "./Charts";
import { StrategyDetailModal } from "./StrategyDetailModal";
import { KpiLabel, SectionTitle, Th } from "./Tooltip";
import { RebalanceSummary } from "./RebalanceSummary";
import { fmtInt, fmtPct, fmtPriceUsd, fmtScore, fmtSignedUsd, fmtUsd, fx, signCls as sharedSignCls } from "../helpers";
import { useLang } from "../i18n";
import { humanSleeveName } from "../strategyGuideMeta";
import type { AnalyticsPayload, HorizonMetrics, LeaderboardRow, OverviewPayload } from "../types";

const SERIES_COLORS = [
  "#10b981",
  "#38bdf8",
  "#a855f7",
  "#f59e0b",
  "#ec4899",
  "#94a3b8",
  "#f97316",
  "#22d3ee",
  "#84cc16",
  "#eab308",
  "#f43f5e",
  "#6366f1",
];
const MONTHS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"];
const MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTH_LABELS_RU = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"];
const MONTH_NAMES_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const MONTH_NAMES_RU = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь"];
const MAX_STEP_BACK_MS = 2 * 86_400_000;
/** Mirrors backend MIN_STAT_OVERLAP_DAYS: rho/beta are only reported with >= 10 overlapping daily returns. */
const MIN_CORR_OVERLAP_DAYS = 10;
const EXPERIMENTAL_ANALYTICS_IDS = new Set(["metamodel", "testnet_alo_live", "mm_paper_queue"]);

function isAutopilotAllocatedAnalytics(overview: OverviewPayload | null | undefined, id?: string): boolean {
  if (!id || !overview?.autopilot?.sleeves) return false;
  const aliases =
    id === "metamodel" || id === "metamodel_paper"
      ? ["metamodel_paper", "metamodel"]
      : id === "mm_paper_queue"
        ? ["mm_paper_queue", "mm_as_sleeve"]
        : [id];
  return overview.autopilot.sleeves.some(
    (sl) =>
      aliases.includes(sl.name) &&
      ((sl.allocation_usd ?? 0) > 1 || (sl.actual_weight_pct ?? 0) > 0.01 || (sl.target_weight_pct ?? 0) > 0.01),
  );
}

function isExpAnalytics(id?: string, flag?: boolean, overview?: OverviewPayload | null): boolean {
  if (isAutopilotAllocatedAnalytics(overview, id)) return false;
  if (typeof flag === "boolean") return flag;
  return typeof id === "string" && EXPERIMENTAL_ANALYTICS_IDS.has(id);
}

function fmtNum(v: number | null | undefined, digits = 2, suffix = "", signed = false): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (suffix === "%") return fmtPct(v, digits, signed);
  const formatted = fx(v, digits, suffix);
  if (formatted === "—" || formatted === `0${suffix}`) return formatted;
  return signed && v > 0 ? `+${formatted}` : formatted;
}

/** Sign colour class; values that snap to zero under the Zero-Noise Policy are neutral. */
export function signCls(v: number | null | undefined, digits = 2): string {
  return sharedSignCls(v, digits);
}

function shortCorrHeader(label: string, maxLen = 14): string {
  const clean = label.trim();
  return clean.length <= maxLen ? clean : `${clean.slice(0, maxLen - 1)}…`;
}

function corrCellStyle(rho: number | null): { backgroundColor: string; color: string } {
  if (rho === null) return { backgroundColor: "transparent", color: "#475569" };
  if (rho >= 0.999) return { backgroundColor: "rgba(56, 189, 248, 0.22)", color: "#38bdf8" };
  if (rho > 0.25) return { backgroundColor: `rgba(239, 68, 68, ${Math.min(0.45, Math.abs(rho) * 0.55)})`, color: "#fca5a5" };
  if (rho < -0.15) return { backgroundColor: `rgba(16, 185, 129, ${Math.min(0.45, Math.abs(rho) * 0.65)})`, color: "#6ee7b7" };
  return { backgroundColor: "rgba(148, 163, 184, 0.10)", color: "#e2e8f0" };
}

export function AnalyticsRiskTab({
  simple = false,
  analytics,
  overview,
  analyticsError = null,
}: {
  analytics: AnalyticsPayload | null;
  overview: OverviewPayload | null;
  simple?: boolean;
  analyticsError?: string | null;
}) {
  const { lang, t, p } = useLang();
  const [detailed, setDetailed] = useState(false);
  const [feeMode, setFeeMode] = useState<"gross" | "net">("net");
  const [showMode, setShowMode] = useState<"returns" | "apy">("returns");
  const [categoryFilter, setCategoryFilter] = useState<string>("ALL");
  const [periodDays, setPeriodDays] = useState<number>(0); // 0 = All
  const [rebaseWindow, setRebaseWindow] = useState<boolean>(true);
  const [hiddenSeries, setHiddenSeries] = useState<Record<string, boolean>>({});
  const [showExperimentsOnChart, setShowExperimentsOnChart] = useState<boolean>(false);
  const [showMethodology, setShowMethodology] = useState<boolean>(false);
  const [detailStrategyId, setDetailStrategyId] = useState<string | null>(null);

  const factors = useMemo(() => Object.keys(analytics?.market_exposure ?? {}), [analytics]);
  const [selectedFactor, setSelectedFactor] = useState<string>("BTC");
  const activeFactor = factors.includes(selectedFactor) ? selectedFactor : (factors[0] ?? "BTC");
  const factorBlock = analytics?.market_exposure?.[activeFactor];

  const [selectedOlsStrat, setSelectedOlsStrat] = useState<string>("");
  const activeOlsRow = useMemo(() => {
    const rows = factorBlock?.rows ?? [];
    if (rows.length === 0) return null;
    return rows.find((r) => r.id === selectedOlsStrat) ?? rows[0];
  }, [factorBlock, selectedOlsStrat]);

  const strategyRows = useMemo(() => {
    const nonBench = (analytics?.leaderboard ?? []).filter((r) => !r.is_benchmark);
    const core = nonBench.filter((r) => !isExpAnalytics(r.id, r.is_experimental, overview));
    const exp = nonBench.filter((r) => isExpAnalytics(r.id, r.is_experimental, overview));
    return [...core, ...exp];
  }, [analytics, overview]);
  const [monthlyStratId, setMonthlyStratId] = useState<string>("");
  const activeMonthlyRow = useMemo(
    () => strategyRows.find((r) => r.id === monthlyStratId) ?? strategyRows[0] ?? null,
    [strategyRows, monthlyStratId],
  );

  const filteredLeaderboard = useMemo(() => {
    const rows = analytics?.leaderboard ?? [];
    if (categoryFilter === "ALL") return rows;
    return rows.filter((r) => r.category === categoryFilter);
  }, [analytics, categoryFilter]);

  const coreLeaderboard = useMemo(
    () => filteredLeaderboard.filter((r) => !isExpAnalytics(r.id, r.is_experimental, overview)),
    [filteredLeaderboard, overview],
  );
  const expLeaderboard = useMemo(
    () => filteredLeaderboard.filter((r) => isExpAnalytics(r.id, r.is_experimental, overview)),
    [filteredLeaderboard, overview],
  );

  const categories = useMemo(() => {
    const set = new Set((analytics?.leaderboard ?? []).map((r) => r.category));
    return ["ALL", ...Array.from(set)];
  }, [analytics]);

  const hasCoreOrBenchCurve = useMemo(
    () => Object.values(analytics?.curves ?? {}).some((c) => !isExpAnalytics(c.id, c.is_experimental, overview)),
    [analytics, overview],
  );
  const hasExpCurves = useMemo(
    () => Object.values(analytics?.curves ?? {}).some((c) => isExpAnalytics(c.id, c.is_experimental, overview)),
    [analytics, overview],
  );

  const isCurveHidden = (id: string, expFlag?: boolean): boolean => {
    if (id in hiddenSeries) return Boolean(hiddenSeries[id]);
    if (isExpAnalytics(id, expFlag, overview) && hasCoreOrBenchCurve && !showExperimentsOnChart) return true;
    return false;
  };

  const { chartLines, chartDates } = useMemo(() => {
    const curvesMap = analytics?.curves ?? {};
    const keys = Object.keys(curvesMap);
    const lines: SeriesLine[] = [];
    let longestDates: string[] = [];

    const parseMs = (raw: string): number | null => {
      if (!raw) return null;
      const trimmed = raw.trim();
      const iso = /^\d{4}-\d{2}-\d{2}$/.test(trimmed) ? `${trimmed}T00:00:00Z` : trimmed.replace(/ UTC$/, "Z");
      const ms = Date.parse(iso);
      return Number.isFinite(ms) ? ms : null;
    };

    let globalMaxMs: number | null = null;
    let earliestStrategyMs: number | null = null;
    for (const id of keys) {
      const c = curvesMap[id];
      if (isCurveHidden(id, c?.is_experimental)) continue;
      const ds = c?.dates ?? [];
      if (ds.length > 0) {
        const lastMs = parseMs(ds[ds.length - 1]);
        if (lastMs !== null && (globalMaxMs === null || lastMs > globalMaxMs)) {
          globalMaxMs = lastMs;
        }
        if (!c.is_benchmark) {
          const firstMs = parseMs(ds[0]);
          if (firstMs !== null && (earliestStrategyMs === null || firstMs < earliestStrategyMs)) {
            earliestStrategyMs = firstMs;
          }
        }
      }
    }

    const cutoffMs = periodDays > 0 && globalMaxMs !== null ? globalMaxMs - periodDays * 86_400_000 : null;

    keys.forEach((id, idx) => {
      const c = curvesMap[id];
      if (isCurveHidden(id, c?.is_experimental)) return;
      const rawShares = feeMode === "gross" ? c.gross_shares : c.net_shares;
      let startIdx = 0;

      // Whenever at least one desk strategy is visible (`earliestStrategyMs !== null`), always clamp
      // long-history benchmarks to the later of the selected window cutoff and earliest desk strategy
      // inception—even when "Rebase to window" is unchecked on "All"—so 370d benchmark history never
      // crushes young multi-day strategy curves into a 2px sliver. (Hiding all desk strategies sets
      // `earliestStrategyMs === null` and reveals the full benchmark history.)
      const seriesCutoffMs =
        c.is_benchmark && earliestStrategyMs !== null
          ? cutoffMs !== null
            ? Math.max(cutoffMs, earliestStrategyMs)
            : earliestStrategyMs
          : cutoffMs;

      if (seriesCutoffMs !== null && c.dates.length === rawShares.length && c.dates.length > 0) {
        const found = c.dates.findIndex((d) => {
          const ms = parseMs(d);
          return ms !== null && ms >= seriesCutoffMs;
        });
        if (found === -1) {
          // Stale series with zero observations inside the requested window: omit instead of plotting old tail.
          return;
        }
        const foundMs = parseMs(c.dates[found]);
        const prevMs = found > 0 ? parseMs(c.dates[found - 1]) : null;
        const canStepBack =
          found > 0 &&
          foundMs !== null &&
          foundMs > seriesCutoffMs &&
          prevMs !== null &&
          seriesCutoffMs - prevMs <= MAX_STEP_BACK_MS;
        startIdx = canStepBack ? found - 1 : found;
      } else if (periodDays > 0) {
        if (rawShares.length === 0) return;
        startIdx = Math.max(0, rawShares.length - periodDays);
      }

      const subShares = rawShares.slice(startIdx);
      const subDates = c.dates.slice(startIdx);
      if (subShares.length === 0) return;
      if (subDates.length > longestDates.length) longestDates = subDates;
      const cleanShares: number[] = [];
      const firstValid = subShares.find((raw) => typeof raw === "number" && Number.isFinite(raw) && raw > 0);
      let lastValid = firstValid ?? 1;
      for (const raw of subShares) {
        if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
          lastValid = raw;
        }
        cleanShares.push(lastValid);
      }
      // Benchmarks always rebase on finite windows (7D/30D/90D) or whenever clamped to visible desk strategies.
      const shouldRebase = rebaseWindow || (c.is_benchmark && (periodDays > 0 || earliestStrategyMs !== null));
      const base = shouldRebase ? (cleanShares[0] || 1) : 1;
      const pctVals = cleanShares.map((s) => (base > 0 ? (s / base - 1) * 100 : 0));
      lines.push({
        id,
        name: c.name,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        values: pctVals,
        dates: subDates,
      });
    });

    return { chartLines: lines, chartDates: longestDates };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analytics, feeMode, periodDays, rebaseWindow, hiddenSeries, showExperimentsOnChart, hasCoreOrBenchCurve]);

  const getHorizons = (r: LeaderboardRow): HorizonMetrics => {
    if (feeMode === "gross") {
      return showMode === "returns" ? r.gross_returns : r.gross_apy;
    }
    return showMode === "returns" ? r.net_returns : r.net_apy;
  };

  const csvCell = (val: unknown): string => {
    if (val === null || val === undefined) return "";
    if (typeof val === "number") return Number.isFinite(val) ? String(val) : "";
    let s = String(val);
    if (/^[=+\t\r@]/.test(s) || (s.startsWith("-") && Number.isNaN(Number(s)))) {
      s = `'${s}`;
    }
    if (/[",\n\r]/.test(s)) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  };

  const exportCsv = () => {
    const feeTag = feeMode.toUpperCase();
    const metricTag = `${feeTag}_${showMode.toUpperCase()}`;
    const header = [
      "Strategy",
      "Category",
      `7D_${metricTag}`,
      `30D_${metricTag}`,
      `YTD_${metricTag}`,
      `AllTime_${metricTag}`,
      `Sharpe90D_${feeTag}`,
      `Sortino90D_${feeTag}`,
      `MaxDD%_${feeTag}`,
      `DDRecovDays_${feeTag}`,
      `PosDays%_${feeTag}`,
      `WinLossStreak_${feeTag}`,
      `SharePx_${feeTag}`,
    ];
    const lines = filteredLeaderboard.map((r) => {
      const h = getHorizons(r);
      const sh = feeMode === "gross" ? r.sharpe_gross : r.sharpe_net;
      const so = feeMode === "gross" ? r.sortino_gross : r.sortino_net;
      const dd = feeMode === "gross" ? r.max_dd_gross_pct : r.max_dd_net_pct;
      const ddRec =
        feeMode === "gross"
          ? r.dd_recovery_days
          : (r.dd_recovery_net_days !== undefined ? r.dd_recovery_net_days : r.dd_recovery_days);
      const posDays = feeMode === "net" ? (r.positive_days_net_pct ?? r.positive_days_pct) : r.positive_days_pct;
      const winStreak = feeMode === "net" ? (r.longest_win_streak_net ?? r.longest_win_streak) : r.longest_win_streak;
      const lossStreak = feeMode === "net" ? (r.longest_loss_streak_net ?? r.longest_loss_streak) : r.longest_loss_streak;
      const sp = r.is_benchmark ? r.spot_price_usd : feeMode === "net" ? r.share_price_net : r.share_price_gross;
      const wl =
        winStreak !== undefined && lossStreak !== undefined ? `${winStreak}d/${lossStreak}d` : "";
      return [r.name, r.category, h["7d"], h["30d"], h.ytd, h.all_time, sh, so, dd, ddRec, posDays, wl, sp]
        .map(csvCell)
        .join(",");
    });
    const csv = [header.join(","), ...lines].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `hl_quant_analytics_${feeMode}_${showMode}.csv`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const autopilot = overview?.autopilot;
  const spotPerp = overview?.spot_perp_paper;
  const spotPerpScan = overview?.spot_perp_scan;
  const corr = analytics?.correlation;
  const risk = analytics?.risk_exposure;
  const dayUnit = t("d", "д");
  const modeLabel = feeMode === "gross" ? t("GROSS", "БРУТТО") : t("NET", "НЕТТО");
  const catLabel = (cat: string): string => {
    if (lang !== "ru") return cat;
    const map: Record<string, string> = {
      "Master Vault": "Мастер-хранилище",
      "Multi-Strategy": "Мульти-стратегия",
      "Market Neutral": "Рыночно-нейтральная",
      "Market Neutral (Obs)": "Рыночно-нейтральная (набл.)",
      "Savings / Reserve": "Резерв / Сбережения",
      "Directional CTA": "Направленный CTA",
      "Multi-Factor": "Мульти-факторная",
      "Execution Validation": "Проверка исполнения",
      "Live Testnet": "Живой Testnet",
      Experiments: "Эксперименты",
      "Experiments / Sandbox": "Эксперименты / Песочница",
      "Vault Benchmark": "Бенчмарк хранилища",
      Benchmark: "Бенчмарк",
      Other: "Прочее",
    };
    return map[cat] ?? cat;
  };
  const feeLabel = (fs: string): string => {
    if (lang !== "ru" || !fs) return fs;
    return fs
      .replace("mgmt", "упр.")
      .replace("perf (HWM)", "за результат (HWM)")
      .replace("perf", "за результат")
      .replace("Zero fees", "Без комиссий")
      .replace("No fees", "Без комиссий")
      .replace("Live Testnet (Maker ALO)", "Живой Testnet (мейкер ALO)")
      .replace("Execution fees only", "Только биржевые комиссии");
  };
  const venueTierLabel = (lbl: string): string => {
    if (lang !== "ru" || !lbl) return lbl;
    const map: Record<string, string> = {
      "Cash / USDC": "Кэш / USDC",
      "Free USDC Reserve": "Свободный резерв USDC",
      "Free USDC Buffer": "Свободный буфер USDC",
      "HyperCore HLP Vault": "Хранилище HLP (HyperCore)",
      "HLP Vault": "Хранилище HLP",
      "HLP Vault Reserve": "Резерв хранилища HLP",
      "HyperCore Spot": "Спот HyperCore",
      "HyperCore Perp Margin": "Маржа перпов HyperCore",
      "HyperCore Perp (CTA)": "Перпы HyperCore (CTA)",
      "HL x Lighter/Extended": "HL × Lighter / Extended",
      "HIP-3 Builders": "Билдеры HIP-3",
      "HL x CEX": "HL × CEX",
      "Crypto - Large Cap": "Крипто — крупная кап.",
      "Crypto - Mid Cap": "Крипто — средняя кап.",
      "Crypto - Small/Meme": "Крипто — малая кап. / мемы",
      "Crypto - Cross-DEX Neutral": "Крипто — кросс-DEX нейтрал",
      "Crypto - Directional CTA": "Крипто — направленный CTA",
      "Crypto - Multi-Factor": "Крипто — мульти-фактор",
      "US Equities / HIP-3 Builders": "Акции США / билдеры HIP-3",
      "Gold RWA": "Золото RWA",
    };
    return map[lbl] ?? lbl;
  };
  const rejectReasonLabel = (raw: string | undefined): string => {
    if (!raw) return t("SKIP", "ПРОПУСК");
    if (lang !== "ru") return raw;
    if (raw.startsWith("negative_funding_")) {
      return `отриц. фандинг (${raw.replace("negative_funding_", "").replace("pct", "%")})`;
    }
    if (raw.startsWith("low_apr_")) {
      return `низкий APR (${raw.replace("low_apr_", "").replace("pct", "%")})`;
    }
    if (raw.startsWith("high_slip_")) {
      return `высок. проск. (${raw.replace("high_slip_", "")})`;
    }
    return raw.replace(/_/g, " ");
  };

  const renderLeaderboardTable = (rows: LeaderboardRow[], emptyText?: string) => (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <Th k="colStratBench" />
            <Th k="colCategory" />
            <Th k="colReadiness" />
            <Th k="colCapacity" />
            <Th k="col7d" num />
            <Th k="col30d" num />
            <Th k="colYtd" num />
            <Th k="colAllTime" num />
            <Th k="colSharpe" num />
            <Th k="colSortino" num />
            <Th k="colMaxDd" num />
            <Th k="colDdRecov" num />
            <Th k="colPosDays" num />
            <Th k="colWinLoss" num />
            <Th k="colSharePx" num />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const h = getHorizons(r);
            const sh = feeMode === "gross" ? r.sharpe_gross : r.sharpe_net;
            const so = feeMode === "gross" ? r.sortino_gross : r.sortino_net;
            const dd = feeMode === "gross" ? r.max_dd_gross_pct : r.max_dd_net_pct;
            const ddRec =
              feeMode === "gross"
                ? r.dd_recovery_days
                : (r.dd_recovery_net_days !== undefined ? r.dd_recovery_net_days : r.dd_recovery_days);
            const ddUnder =
              feeMode === "gross"
                ? (r.current_underwater_days ?? 0)
                : (r.current_underwater_net_days ?? r.current_underwater_days ?? 0);
            const posDays = feeMode === "net" ? (r.positive_days_net_pct ?? r.positive_days_pct) : r.positive_days_pct;
            const winStreak =
              feeMode === "net" ? (r.longest_win_streak_net ?? r.longest_win_streak) : r.longest_win_streak;
            const lossStreak =
              feeMode === "net" ? (r.longest_loss_streak_net ?? r.longest_loss_streak) : r.longest_loss_streak;
            const sp = r.is_benchmark ? r.spot_price_usd : feeMode === "gross" ? r.share_price_gross : r.share_price_net;
            return (
              <tr key={r.id}>
                <td>
                  {r.is_benchmark ? (
                    <strong>{r.name}</strong>
                  ) : (
                    <button
                      type="button"
                      className="btn"
                      style={{ padding: "2px 8px", textAlign: "left" }}
                      onClick={() => setDetailStrategyId(r.id)}
                    >
                      <strong>{r.name}</strong>
                    </button>
                  )}
                  <div className="section-sub">{feeLabel(r.fee_schedule)}</div>
                </td>
                <td>
                  <span className={`badge ${r.is_benchmark ? "badge-warn" : "badge-cyan"}`}>{catLabel(r.category)}</span>
                </td>
                <td>
                  {r.is_benchmark || !r.readiness ? (
                    <span className="muted">—</span>
                  ) : (
                    <div
                      title={`Sharpe ${r.readiness.axes.sharpe} · DD ${r.readiness.axes.drawdown} · Neutral ${r.readiness.axes.neutrality} · Exec ${r.readiness.axes.execution} · Payback ${r.readiness.axes.payback} · Track ${r.readiness.axes.track_record}`}
                    >
                      <span
                        className={`badge ${
                          r.readiness.tier === "Curated Core"
                            ? "badge-ok"
                            : r.readiness.tier === "Sandbox"
                              ? "badge-warn"
                              : ""
                        }`}
                      >
                        {r.readiness.tier === "Curated Core"
                          ? t("Curated Core", "Ядро (Curated)")
                          : r.readiness.tier === "Sandbox"
                            ? t("Sandbox", "Песочница")
                            : t("Observation", "Наблюдение")}
                      </span>{" "}
                      <span className="section-sub">{fmtScore(r.readiness.score_pct, 100)}</span>
                    </div>
                  )}
                </td>
                <td>
                  {r.is_benchmark || !r.capacity ? (
                    <span className="muted">—</span>
                  ) : (
                    <div title={r.capacity.bottleneck_note}>
                      <div className={r.capacity.utilization_pct >= 80 ? "neg" : ""}>
                        {fmtUsd(r.capacity.allocated_usd, 0)} / {fmtUsd(r.capacity.capacity_cap_usd, 0)}
                      </div>
                      <div className="section-sub">{fmtPct(r.capacity.utilization_pct, 0, false)}</div>
                    </div>
                  )}
                </td>
                {(["7d", "30d", "ytd", "all_time"] as const).map((k) => {
                  const val = h[k];
                  const cls = val === null || val === undefined ? "muted" : signCls(val, 2);
                  return (
                    <td key={k} className={`num ${cls}`}>
                      {fmtNum(val, 2, "%", true)}
                    </td>
                  );
                })}
                <td className="num">{fmtNum(sh, 2)}</td>
                <td className="num">{fmtNum(so, 2)}</td>
                <td className={`num ${dd > 5 ? "neg" : ""}`}>{fmtNum(dd, 2, "%")}</td>
                <td className="num">
                  {fmtNum(ddRec, 1, dayUnit)}
                  {ddUnder > 0 ? (
                    <div className="section-sub neg">
                      {t("underwater", "под водой")} {fmtNum(ddUnder, 1, dayUnit)}
                    </div>
                  ) : null}
                </td>
                <td className="num">{fmtNum(posDays, 1, "%")}</td>
                <td className="num">
                  {winStreak !== undefined && lossStreak !== undefined && Number.isFinite(winStreak) && Number.isFinite(lossStreak)
                    ? `${fmtNum(winStreak, 0, dayUnit)} / ${fmtNum(lossStreak, 0, dayUnit)}`
                    : "—"}
                </td>
                <td className="num">{fmtPriceUsd(sp)}</td>
              </tr>
            );
          })}
          {rows.length === 0 && emptyText && (
            <tr>
              <td colSpan={15} className="muted">
                {emptyText}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );

  return (
    <div className="stack">
      {analyticsError && (
        <div className="error-box" role="alert">
          <strong>{t("Analytics feed error:", "Ошибка фида аналитики:")}</strong> {analyticsError}
          {analytics?.generated_at_utc
            ? ` (${t("showing last cached snapshot from", "показан последний кэшированный снимок от")} ${analytics.generated_at_utc})`
            : ""}
        </div>
      )}

      {!simple && overview?.autopilot && (
        <FundRiskWatch
          fund={overview.autopilot}
          watch={overview.autopilot_watch}
          ticks={overview.autopilot_equity_curve}
          sleeveName={(name) => humanSleeveName(name, lang)}
        />
      )}
      {!simple && <AutopilotTrialBoard trial={overview?.autopilot_trial} />}

      {simple && (
        <div className="desk-heading">
          <div>
            <h2>{t("Performance & risk", "Доходность и риски")}</h2>
            <p>{t("Demo fund", "Демофонд")}{analytics?.generated_at_utc && ` · ${analytics.generated_at_utc}`}</p>
          </div>
          <div className="history-tools">
            <div role="group" aria-label={t("Analysis view", "Режим анализа")}>
              <button aria-pressed={!detailed} onClick={() => setDetailed(false)}>{t("Summary", "Сводка")}</button>
              <button aria-pressed={detailed} onClick={() => setDetailed(true)}>{t("Detailed analysis", "Подробный анализ")}</button>
            </div>
          </div>
        </div>
      )}
      {simple && !detailed && (risk?.total_nav_guard_triggers ?? 0) > 0 && (
        <div role="status" className="badge badge-warn">
          {t("Protection triggers across all strategies", "Срабатывания защиты по всем стратегиям")} · {fmtInt(risk?.total_nav_guard_triggers)}
        </div>
      )}
      {simple && !detailed ? (
        <PerformanceOverview
          rows={strategyRows.filter((r) => !isExpAnalytics(r.id, r.is_experimental, overview))}
          curve={analytics?.curves?.autopilot}
          onSelect={setDetailStrategyId}
        />
      ) : <>
      {/* 1. Master Portfolio & Spot+Perp Flagship KPI Strip */}
      <section className="kpi-grid">
        <div className="card">
          <KpiLabel k="kpiAutopilot" />
          <div className="kpi-value">{fmtUsd(autopilot?.gross_equity_usd)}</div>
          <div className="kpi-sub">
            {t("Gross", "Брутто")} {fmtNum(autopilot?.gross_return_pct, 2, "%", true)} · {t("Net HWM", "Нетто HWM")}{" "}
            {fmtNum(autopilot?.net_return_pct, 2, "%", true)}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiAutopilotLev" />
          <div className="kpi-value">{fmtNum(autopilot?.risk_telemetry?.gross_leverage, 2, "x")}</div>
          <div className="kpi-sub">
            CTA {fmtNum(autopilot?.risk_telemetry?.directional_sleeve_pct, 1, "%")} (≤5%) · {t("Drift", "Отклонение")}{" "}
            {fmtNum(autopilot?.risk_telemetry?.max_weight_drift_pct, 2, "%")}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiSpotPerp" />
          <div className="kpi-value">{fmtUsd(spotPerp?.equity_usd)}</div>
          <div className="kpi-sub">
            {t("Blended APR", "Смеш. APR")} {fmtNum(spotPerp?.blended_portfolio_apr_pct, 2, "%", true)} · HLP{" "}
            {fmtNum(spotPerp?.hlp_reserve_share_pct, 1, "%")}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiSpotPerpLev" />
          <div className="kpi-value">{fmtNum(spotPerp?.risk_telemetry?.gross_leverage, 2, "x")}</div>
          <div className="kpi-sub">
            {t("30D max", "Макс. 30Д")} {fmtNum(spotPerp?.risk_telemetry?.leverage_30d_max, 2, "x")} · Δ{" "}
            {fmtNum(spotPerp?.risk_telemetry?.net_delta_pct, 3, "%", true)}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiNavGuards" />
          <div className="kpi-value">{risk?.total_nav_guard_triggers ?? 0}</div>
          <div className="kpi-sub">
            {t("Circuit-breaker triggers across desk ledgers", "Срабатывания предохранителей во всех журналах")}
          </div>
        </div>
      </section>

      {/* 2. Neutral-Style Performance vs Buy & Hold Leaderboard */}
      <section className="card">
        <div className="section-header">
          <div>
            <SectionTitle k="secLeaderboard" />
            <div className="section-sub">
              {t(
                "Trailing 90D Sharpe & Sortino · HWM Net-of-Fee simulation · APY requires ≥ 14d & non-negative return",
                "Шарп и Сортино за последние 90Д · симуляция net с HWM · APY требует ≥ 14д и неотрицательной доходности",
              )}
            </div>
          </div>
          <div className="filter-row">
            <div className="segmented" role="group" aria-label={t("Fee mode", "Учёт комиссий")}>
              <button
                type="button"
                className={`btn btn-sm ${feeMode === "gross" ? "tab-active" : ""}`}
                aria-pressed={feeMode === "gross"}
                onClick={() => setFeeMode("gross")}
              >
                {t("Gross", "Брутто")}
              </button>
              <button
                type="button"
                className={`btn btn-sm ${feeMode === "net" ? "tab-active" : ""}`}
                aria-pressed={feeMode === "net"}
                onClick={() => setFeeMode("net")}
              >
                {t("Net (HWM)", "Нетто (HWM)")}
              </button>
            </div>
            <div className="segmented" role="group" aria-label={t("Display mode", "Режим отображения")}>
              <button
                type="button"
                className={`btn btn-sm ${showMode === "returns" ? "tab-active" : ""}`}
                aria-pressed={showMode === "returns"}
                onClick={() => setShowMode("returns")}
              >
                {t("Returns", "Доходность")}
              </button>
              <button
                type="button"
                className={`btn btn-sm ${showMode === "apy" ? "tab-active" : ""}`}
                aria-pressed={showMode === "apy"}
                onClick={() => setShowMode("apy")}
              >
                APY
              </button>
            </div>
            <select
              className="select"
              aria-label={t("Filter leaderboard category", "Фильтр по категории")}
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
            >
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c === "ALL" ? t("All Categories", "Все категории") : catLabel(c)}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-sm"
              aria-expanded={showMethodology}
              onClick={() => setShowMethodology((v) => !v)}
            >
              {showMethodology ? t("Hide Methodology", "Скрыть методику") : t("How calculated", "Как считается")}
            </button>
            <button type="button" className="btn btn-sm" onClick={exportCsv}>
              {t("Export CSV", "Экспорт CSV")}
            </button>
          </div>
        </div>

        {showMethodology && (
          <div className="alert-banner">
            {lang === "ru" ? (
              <>
                <strong>Методика:</strong> Шарп и Сортино считаются по дневным
                лог-доходностям за последние 90 дней (годовой пересчёт на 365 дней). Net-значения учитывают постоянную
                годовую комиссию за управление и комиссию за результат по High-Water Mark (HWM) — только выше
                предыдущего пика net NAV. В режиме APY пересчёт в годовые требует не менее 14 календарных дней
                истории (<code>apy_min_days = 14</code>) и неотрицательного результата, поэтому прочерк &laquo;—&raquo;
                означает либо окно короче 14 дней (включая колонку 7Д), либо отрицательную доходность за период
                (переключитесь на «Доходность», чтобы увидеть короткие окна и убытки). Плюсовые дни, серии
                побед/поражений и восстановление после просадки считаются по дневным закрытиям выбранного режима
                (Gross или Net).
              </>
            ) : (
              <>
                <strong>Methodology:</strong> Sharpe &amp; Sortino use trailing 90-day daily log
                returns (365d annualization). Net figures apply continuous annual management fee + High-Water Mark (HWM)
                performance fee strictly above peak net NAV. Under APY view, annualization requires at least 14 elapsed
                days (<code>apy_min_days = 14</code>) and a non-negative return, so &ldquo;—&rdquo; indicates either
                &lt; 14 days of history (including the 7D column) or a negative period return (switch to Returns for
                short windows and losses). Positive days, win/loss streaks, and drawdown recovery days use daily NAV
                closes in the active fee mode (Gross or Net).
              </>
            )}
          </div>
        )}

        {renderLeaderboardTable(
          coreLeaderboard,
          expLeaderboard.length > 0
            ? t(
                "Only experimental sleeves match the selected category — see Experiments & R&D Sandbox below.",
                "По выбранной категории есть только экспериментальные рукава — см. блок «Эксперименты и Песочница» ниже.",
              )
            : analyticsError && !analytics
              ? t(
                  "Analytics endpoint unavailable — check the error banner above.",
                  "Эндпоинт аналитики недоступен — проверьте сообщение об ошибке выше.",
                )
              : t(
                  "No strategy ticks persisted yet. Run Spot+Perp or Autopilot ticks to populate analytics.",
                  "Тиков стратегий пока нет. Запустите тики Spot+Perp или Autopilot, чтобы заполнить аналитику.",
                ),
        )}
      </section>

      {/* 2B. Experiments & R&D Sandbox Leaderboard */}
      {expLeaderboard.length > 0 && (
        <section
          className="card"
          data-testid="analytics-experiments-section"
          style={{ borderLeft: "3px solid rgba(245, 158, 11, 0.65)" }}
        >
          <div className="section-header">
            <div>
              <strong>
                🧪 {t("Experiments & R&D Sandbox", "Эксперименты и Песочница")}
              </strong>
              <div className="section-sub">
                {t(
                  "Observation / Testnet / Queue simulators · 0% weight in Capital Autopilot · Hidden on main NAV chart by default",
                  "Рукава наблюдения, Testnet и симуляции очереди · 0% вес в Автопилоте капитала · По умолчанию скрыты на основном графике NAV",
                )}
              </div>
            </div>
            <span className="badge badge-warn">
              {t("0% Autopilot Weight · Sandbox", "0% в Автопилоте · Песочница")}
            </span>
          </div>
          {renderLeaderboardTable(expLeaderboard)}
        </section>
      )}

      {/* 3. Multi-Strategy Rebased Equity Comparison Chart */}
      <section className="card">
        <div className="section-header">
          <div>
            <SectionTitle k="secCumPerf" suffix={` (${modeLabel})`} />
            <div className="section-sub">
              {t(
                "Toggle strategies & benchmarks · benchmarks rebase to window start (or earliest strategy in All)",
                "Переключайте стратегии и бенчмарки · бенчмарки нормируются к началу окна (или старту первой стратегии в «Всё»)",
              )}
            </div>
          </div>
          <div className="filter-row">
            {[
              { label: t("7D", "7Д"), days: 7 },
              { label: t("30D", "30Д"), days: 30 },
              { label: t("90D", "90Д"), days: 90 },
              { label: t("All", "Всё"), days: 0 },
            ].map((pd) => (
              <button
                key={pd.label}
                type="button"
                className={`btn btn-sm ${periodDays === pd.days ? "tab-active" : ""}`}
                aria-pressed={periodDays === pd.days}
                onClick={() => setPeriodDays(pd.days)}
              >
                {pd.label}
              </button>
            ))}
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={rebaseWindow}
                onChange={(e) => setRebaseWindow(e.target.checked)}
              />
              {t("Rebase to window", "Отсчёт от начала окна")}
            </label>
            {hasExpCurves && (
              <button
                type="button"
                className={`btn btn-sm ${showExperimentsOnChart ? "tab-active" : ""}`}
                aria-pressed={showExperimentsOnChart}
                onClick={() => {
                  const next = !showExperimentsOnChart;
                  setShowExperimentsOnChart(next);
                  setHiddenSeries((prev) => {
                    const copy = { ...prev };
                    for (const c of Object.values(analytics?.curves ?? {})) {
                      if (isExpAnalytics(c.id, c.is_experimental, overview)) {
                        delete copy[c.id];
                      }
                    }
                    return copy;
                  });
                }}
              >
                🧪{" "}
                {showExperimentsOnChart
                  ? t("Hide experiments", "Скрыть эксперименты")
                  : t("Show experiments", "Показать эксперименты")}
              </button>
            )}
          </div>
        </div>

        <MultiSeriesChart series={chartLines} dates={chartDates} />

        <div className="filter-row" style={{ marginTop: 10 }}>
          {Object.values(analytics?.curves ?? {}).map((c, idx) => {
            const off = isCurveHidden(c.id, c.is_experimental);
            const isExp = isExpAnalytics(c.id, c.is_experimental, overview);
            const color = SERIES_COLORS[idx % SERIES_COLORS.length];
            return (
              <button
                key={c.id}
                type="button"
                className="pill"
                aria-pressed={!off}
                style={{
                  opacity: off ? 0.4 : 1,
                  borderColor: off ? "var(--border)" : color,
                  cursor: "pointer",
                }}
                onClick={() =>
                  setHiddenSeries((prev) => ({
                    ...prev,
                    [c.id]: !isCurveHidden(c.id, c.is_experimental),
                  }))
                }
              >
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: color, display: "inline-block" }} />
                {isExp ? `🧪 ${c.name}` : c.name}
              </button>
            );
          })}
        </div>
      </section>

      {/* 4. Risk & Correlation Grid: Pearson Heatmap + OLS Market Exposure */}
      <section className="grid-2">
        <div className="card">
          <div className="section-header">
            <div>
              <SectionTitle k="secCorrelation" />
              <div className="section-sub">
                {t("Lower-triangular daily log-return correlations", "Корреляции дневных лог-доходностей (нижний треугольник)")}{" "}
                ({corr?.overlap_days ?? 0}{" "}
                {p(corr?.overlap_days ?? 0, "overlapping day", "overlapping days", "общий день", "общих дня", "общих дней")})
              </div>
            </div>
          </div>
          {corr && corr.ids.length >= 2 && corr.overlap_days >= MIN_CORR_OVERLAP_DAYS ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <Th k="colCorrStrategy" />
                    {corr.ids.map((id) => {
                      const fullLabel = corr.labels?.[id] ?? id;
                      return (
                        <Th
                          key={id}
                          num
                          label={shortCorrHeader(fullLabel)}
                          tip={t(
                            `Correlation of each row strategy with "${fullLabel}" (−1…+1).`,
                            `Корреляция стратегии из строки со стратегией «${fullLabel}» (от −1 до +1).`,
                          )}
                        />
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {corr.ids.map((rowId, i) => (
                    <tr key={rowId}>
                      <td>
                        <strong>{corr.labels?.[rowId] ?? rowId}</strong>
                      </td>
                      {corr.ids.map((colId, j) => {
                        const val = corr.matrix[i]?.[j] ?? null;
                        const style = corrCellStyle(val);
                        return (
                          <td key={colId} className="num" style={style}>
                            {val === null ? "" : fmtNum(val, 2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="muted">
              {t(
                `Waiting for at least 2 strategies with ≥ ${MIN_CORR_OVERLAP_DAYS} overlapping days.`,
                `Ждём минимум 2 стратегии с ≥ ${MIN_CORR_OVERLAP_DAYS} общими днями.`,
              )}
            </div>
          )}
        </div>

        <div className="card">
          <div className="section-header">
            <div>
              <SectionTitle k="secOls" />
              <div className="section-sub">
                {t("Proof of market neutrality (β ≈ 0) against", "Проверка рыночной нейтральности (β ≈ 0) относительно")}{" "}
                {activeFactor} ({fmtNum(factorBlock?.factor_days ?? 0, 0, dayUnit)})
              </div>
            </div>
            <div className="filter-row" role="group" aria-label={t("Market factor", "Рыночный фактор")}>
              {factors.map((f) => (
                <button
                  key={f}
                  type="button"
                  className={`btn btn-sm ${activeFactor === f ? "tab-active" : ""}`}
                  aria-pressed={activeFactor === f}
                  onClick={() => setSelectedFactor(f)}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>
          {factorBlock && factorBlock.rows.length > 0 ? (
            <>
              <div className="table-wrap" style={{ marginBottom: 12 }}>
                <table>
                  <thead>
                    <tr>
                      <Th k="colOlsStrategy" />
                      <Th k="colBeta" num label={`β ${t("to", "к")} ${activeFactor}`} />
                      <Th k="colR2" num />
                      <Th k="colAlpha" num />
                      <Th k="colDays" num />
                    </tr>
                  </thead>
                  <tbody>
                    {factorBlock.rows.map((r) => {
                      const active = activeOlsRow?.id === r.id;
                      return (
                        <tr
                          key={r.id}
                          className="row-interactive"
                          tabIndex={0}
                          aria-selected={active}
                          onClick={() => setSelectedOlsStrat(r.id)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              setSelectedOlsStrat(r.id);
                            }
                          }}
                          style={{
                            backgroundColor: active ? "rgba(56, 189, 248, 0.10)" : undefined,
                          }}
                        >
                          <td>
                            <strong>{r.name}</strong>
                          </td>
                          <td className="num">{fmtNum(r.beta, 3)}</td>
                          <td className="num">{fmtNum(r.r2_pct, 1, "%")}</td>
                          <td className={`num ${signCls(r.alpha_ann_pct, 1)}`}>
                            {fmtNum(r.alpha_ann_pct, 1, "%", true)}
                          </td>
                          <td className="num">{r.days}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              {activeOlsRow && (
                <OlsScatterChart
                  points={activeOlsRow.scatter}
                  beta={activeOlsRow.beta}
                  alphaAnnPct={activeOlsRow.alpha_ann_pct}
                  factorName={activeFactor}
                  strategyName={activeOlsRow.name}
                />
              )}
            </>
          ) : (
            <div className="muted">
              {t(
                "Run Autopilot tick to populate HyperCore BTC/ETH/HYPE benchmark history for OLS.",
                "Запустите тик Autopilot, чтобы накопить историю бенчмарков BTC/ETH/HYPE для OLS.",
              )}
            </div>
          )}
        </div>
      </section>

      {/* 5. Monthly Historical Returns Matrix */}
      <section className="card">
        <div className="section-header">
          <div>
            <SectionTitle k="secMonthly" suffix={` (${modeLabel})`} />
            <div className="section-sub">
              {t("Compound monthly return heatmap per strategy", "Тепловая карта сложной месячной доходности по стратегии")}
            </div>
          </div>
          <select
            className="select"
            aria-label={t("Select strategy for monthly returns", "Стратегия для месячной доходности")}
            value={activeMonthlyRow?.id ?? ""}
            onChange={(e) => setMonthlyStratId(e.target.value)}
          >
            {strategyRows.map((r) => (
              <option key={r.id} value={r.id}>
                {isExpAnalytics(r.id, r.is_experimental, overview) ? `🧪 ${r.name}` : r.name}
              </option>
            ))}
          </select>
        </div>
        {activeMonthlyRow && (feeMode === "gross" ? activeMonthlyRow.monthly_gross : activeMonthlyRow.monthly_net).length > 0 ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <Th k="colYear" />
                  {MONTH_LABELS.map((m, i) => (
                    <Th
                      key={m}
                      num
                      label={lang === "ru" ? MONTH_LABELS_RU[i] : m}
                      tip={t(
                        `Strategy return for ${MONTH_NAMES_EN[i]} of that year.`,
                        `Доходность стратегии за ${MONTH_NAMES_RU[i]} этого года.`,
                      )}
                    />
                  ))}
                  <Th k="colYearYtd" num />
                </tr>
              </thead>
              <tbody>
                {(feeMode === "gross" ? activeMonthlyRow.monthly_gross : activeMonthlyRow.monthly_net).map((yr) => (
                  <tr key={yr.year}>
                    <td className="mono">
                      <strong>{yr.year}</strong>
                    </td>
                    {MONTHS.map((m) => {
                      const v = yr.months[m];
                      const partial = v !== undefined && yr.partial_first_month === m;
                      return (
                        <td
                          key={m}
                          className={`num ${v === undefined ? "muted" : signCls(v)}`}
                          title={
                            partial
                              ? t("Partial month: tracking started mid-month", "Неполный месяц: учёт начат в середине месяца")
                              : undefined
                          }
                        >
                          {v === undefined ? "—" : fmtNum(v, 2, "%", true)}
                          {partial ? "*" : ""}
                        </td>
                      );
                    })}
                    <td className={`num ${signCls(yr.ytd)}`}>
                      <strong>{fmtNum(yr.ytd, 2, "%", true)}</strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="muted">
            {t(
              "Monthly matrix will populate once multi-day NAV closes accrue.",
              "Матрица заполнится, когда накопятся дневные закрытия NAV за несколько дней.",
            )}
          </div>
        )}
      </section>

      {/* 6. Live Risk & Exposure Telemetry + Autopilot & Spot+Perp Drilldown */}
      <section className="grid-2">
        <div className="card">
          <div className="section-header">
            <div>
              <SectionTitle k="secLiveRisk" />
              <div className="section-sub">
                {t(
                  "Current / 30D Avg / 30D Max Leverage · Venue & Market-Cap Concentration",
                  "Плечо: текущее / ср. 30Д / макс. 30Д · концентрация по площадкам и капитализации",
                )}
              </div>
            </div>
          </div>
          <div className="table-wrap" style={{ marginBottom: 14 }}>
            <table>
              <thead>
                <tr>
                  <Th k="colRiskStrategy" />
                  <Th k="colLevCur" num />
                  <Th k="colLev30Avg" num />
                  <Th k="colLev30Max" num />
                  <Th k="colNetExp" num />
                  <Th k="colNavGuard" num />
                </tr>
              </thead>
              <tbody>
                {(risk?.leverage_by_strategy ?? []).map((row) => (
                  <tr key={row.id ?? row.strategy}>
                    <td>
                      <strong>{isExpAnalytics(row.id, undefined, overview) ? `🧪 ${row.strategy}` : row.strategy}</strong>
                    </td>
                    <td className="num">{fmtNum(row.current_leverage, 2, "x")}</td>
                    <td className="num">{fmtNum(row.leverage_30d_avg, 2, "x")}</td>
                    <td className="num">{fmtNum(row.leverage_30d_max, 2, "x")}</td>
                    <td className="num">{fmtNum(row.net_exposure_pct, 2, "%", true)}</td>
                    <td className="num">
                      <span className={`badge ${row.nav_guard_triggers > 0 ? "badge-warn" : "badge-ok"}`}>
                        {row.nav_guard_triggers}
                      </span>
                    </td>
                  </tr>
                ))}
                {(risk?.leverage_by_strategy ?? []).length === 0 && (
                  <tr>
                    <td colSpan={6} className="muted">
                      {t("No strategy risk rows persisted yet.", "Строки риска по стратегиям пока не сохранены.")}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="grid-2" style={{ marginBottom: 0 }}>
            <div>
              <KpiLabel k="blkVenueConc" />
              {(risk?.venue_concentration ?? []).map((v) => (
                <div key={v.label} className="bar-row">
                  <div className="bar-meta">
                    <span>{venueTierLabel(v.label)}</span>
                    <span className="mono">
                      {fmtUsd(v.usd, 0)} ({fmtNum(v.share_pct, 1, "%")})
                    </span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${Math.min(100, Math.max(0, v.share_pct))}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <div>
              <KpiLabel k="blkTierConc" />
              {(risk?.asset_tier_concentration ?? []).map((tr) => (
                <div key={tr.label} className="bar-row">
                  <div className="bar-meta">
                    <span>{venueTierLabel(tr.label)}</span>
                    <span className="mono">
                      {fmtUsd(tr.usd, 0)} ({fmtNum(tr.share_pct, 1, "%")})
                    </span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill bar-fill-green" style={{ width: `${Math.min(100, Math.max(0, tr.share_pct))}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="card">
          <div className="section-header">
            <div>
              <SectionTitle k="secSleeves" />
              <RebalanceSummary risk={autopilot?.risk_telemetry} />
            </div>
          </div>
          <div className="table-wrap" style={{ marginBottom: 14 }}>
            <table>
              <thead>
                <tr>
                  <Th k="colSleeve" />
                  <Th k="colSleeveCategory" />
                  <Th k="colTarget" num />
                  <Th k="colActual" num />
                  <Th k="colDriftPct" num />
                  <Th k="colAllocation" num />
                  {autopilot?.risk_telemetry?.rebalanced_this_tick && (
                    <th className="num">{t("Executed Δ weight", "Изменение веса")}</th>
                  )}
                  <th className="num" title={t("Marginal daily carry from the proposed transfer", "Вклад планируемого изменения веса в дневной доход")}>
                    {t("Plan Δ/day", "План Δ/день")}
                  </th>
                </tr>
              </thead>
              <tbody>
                {(autopilot?.sleeves ?? []).map((s) => (
                  <tr key={s.name}>
                    <td>
                      <strong>{s.name}</strong>
                    </td>
                    <td>{catLabel(s.category)}</td>
                    <td className="num">{fmtNum(s.target_weight_pct, 1, "%")}</td>
                    <td className="num">{fmtNum(s.actual_weight_pct, 1, "%")}</td>
                    <td className={`num ${Math.abs(s.drift_pct) >= (autopilot?.risk_telemetry?.rebalance_deadband_pct ?? Infinity) ? "warn" : ""}`}>
                      {fmtNum(s.drift_pct, 2, "%", true)}
                    </td>
                    <td className="num">{fmtUsd(s.allocation_usd, 0)}</td>
                    {autopilot?.risk_telemetry?.rebalanced_this_tick && (
                      <td className="num">
                        {autopilot.last_rebalance_deltas?.[s.name] == null ? "—" : fmtPct(autopilot.last_rebalance_deltas[s.name] * 100)}
                      </td>
                    )}
                    <td className="num">{fmtSignedUsd(autopilot?.risk_telemetry?.rebalance_contributions?.[s.name]?.daily_delta_usd)}</td>
                  </tr>
                ))}
                {(autopilot?.sleeves ?? []).length === 0 && (
                  <tr>
                    <td colSpan={autopilot?.risk_telemetry?.rebalanced_this_tick ? 8 : 7} className="muted">
                      {t("Awaiting first Autopilot tick.", "Ожидание первого тика Autopilot.")}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {spotPerpScan && (spotPerpScan.opportunities ?? []).length > 0 && (
            <>
              <KpiLabel
                k="blkSpotPerpScanner"
                style={{ marginTop: 10 }}
                suffix={` (HLP ${fmtNum(spotPerpScan.hlp_apr_pct, 2, "%", true)})`}
              />
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colPair" />
                      <Th k="colTier" />
                      <Th k="colPerpApr" num />
                      <Th k="colNetDepApr" num />
                      <Th k="colExecBasis" num />
                      <Th k="colL2Slip" num />
                      <Th k="colScanStatus" />
                    </tr>
                  </thead>
                  <tbody>
                    {spotPerpScan.opportunities.slice(0, 8).map((o) => (
                      <tr key={o.base_symbol}>
                        <td>
                          <strong>
                            {o.spot_token}→{o.base_symbol}
                          </strong>{" "}
                          <span className="muted mono">{o.spot_pair}</span>
                        </td>
                        <td>{venueTierLabel(o.asset_tier)}</td>
                        <td className={`num ${signCls(o.funding_apr_pct)}`}>{fmtNum(o.funding_apr_pct, 2, "%", true)}</td>
                        <td className={`num ${signCls(o.net_deposit_apr_pct)}`}>{fmtNum(o.net_deposit_apr_pct, 2, "%", true)}</td>
                        <td className="num">{fmtNum(o.exec_basis_bps, 1, " bps", true)}</td>
                        <td className="num">{fmtNum(o.entry_l2_slip_bps, 1, " bps")}</td>
                        <td>
                          <span className={`badge ${o.eligible ? "badge-ok" : "badge-warn"}`}>
                            {o.eligible ? t("ELIGIBLE", "ДОПУЩЕН") : rejectReasonLabel(o.reject_reason)}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </section>
      </>}
      {detailStrategyId && (
        <StrategyDetailModal
          strategyId={detailStrategyId}
          onClose={() => setDetailStrategyId(null)}
        />
      )}
    </div>
  );
}
