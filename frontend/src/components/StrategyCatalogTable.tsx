import { CaretDownIcon } from "@phosphor-icons/react/dist/csr/CaretDown";
import { Fragment, useMemo, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import type { GlossaryKey } from "../glossary";
import { fmtDuration, fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import {
  getStrategyGuide,
  STRATEGY_GUIDE_GROUPS,
  type StrategyGuide,
  type StrategyGuideGroup,
} from "../strategyGuides";
import type {
  AnalyticsCurve,
  AnalyticsPayload,
  AutopilotSleeveRow,
  LeaderboardRow,
  OverviewPayload,
  PaybackChurnRow,
  PaybackClosedSummaryRow,
  PaybackStrategyRow,
  StrategyLeverageRow,
} from "../types";
import type { ModalTab } from "./StrategyDetailModal";
import { Tip } from "./Tooltip";

const EXPERIMENTAL_CANONICAL_IDS = new Set([
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);

const SORT_LABELS: Record<CatalogSortKey, { en: string; ru: string }> = {
  smart: { en: "Default", ru: "Умный порядок" },
  name: { en: "Strategy", ru: "Название" },
  weight: { en: "Autopilot %", ru: "Вес в Автопилоте" },
  capital: { en: "Capital", ru: "Капитал" },
  apr: { en: "APR", ru: "APR" },
  risk: { en: "Readiness / DD", ru: "Готовность / Просадка" },
  activity: { en: "Positions", ru: "Позиции" },
  status: { en: "Status", ru: "Статус" },
  sharpe: { en: "Sharpe", ru: "Sharpe" },
  leverage: { en: "Leverage", ru: "Плечо" },
};

const GROUP_META: Record<
  StrategyGuideGroup,
  { color: string; badgeCls: string; shortEn: string; shortRu: string }
> = {
  master: { color: "#38bdf8", badgeCls: "badge-cyan", shortEn: "Master", shortRu: "Главный" },
  carry: { color: "#10b981", badgeCls: "badge-ok", shortEn: "Carry", shortRu: "Фандинг" },
  alpha: { color: "#a78bfa", badgeCls: "sc-badge-alpha", shortEn: "Alpha", shortRu: "Альфа" },
  hedge: { color: "#60a5fa", badgeCls: "sc-badge-hedge", shortEn: "Hedge", shortRu: "Защита" },
  reserve: { color: "#94a3b8", badgeCls: "sc-badge-reserve", shortEn: "Reserve", shortRu: "Резерв" },
  sandbox: { color: "#f59e0b", badgeCls: "badge-warn", shortEn: "Sandbox", shortRu: "Песочница" },
};

export type CatalogSortKey =
  | "smart"
  | "name"
  | "weight"
  | "capital"
  | "apr"
  | "risk"
  | "activity"
  | "status"
  | "sharpe"
  | "leverage";

type SortDir = "asc" | "desc";

export interface CatalogStrategyItem {
  id: string;
  detailId: string;
  nameEn: string;
  nameRu: string;
  group: StrategyGuideGroup;
  isMaster: boolean;
  isReserve: boolean;
  isExperimental: boolean;
  isLiveTestnet: boolean;
  hasDetailModal: boolean;
  guide?: StrategyGuide;
  payback?: PaybackStrategyRow;
  leaderboard?: LeaderboardRow;
  sleeve?: AutopilotSleeveRow;
  churn?: PaybackChurnRow;
  closed?: PaybackClosedSummaryRow;
  leverage?: StrategyLeverageRow;
  curve?: AnalyticsCurve;
  // Derived unified metrics
  actualWeightPct: number | null;
  targetWeightPct: number | null;
  allocationUsd: number | null;
  equityUsd: number | null;
  startingCapitalUsd: number | null;
  netDeltaUsd: number | null;
  netReturnPct: number | null;
  currentAprPct: number | null;
  targetAprPct: number | null;
  dailyCarryUsd: number | null;
  tickPnlUsd: number | null;
  maxDdPct: number | null;
  currentDdPct: number | null;
  readinessScore: number | null;
  readinessTier: string | null;
  openPositionsCount: number | null;
  paybackPct: number | null;
  rawPaybackPct: number | null;
  sharpeNet: number | null;
  positiveDaysPct: number | null;
  daysTracked: number | null;
  currentLeverage: number | null;
  netExposurePct: number | null;
  capacityUtilPct: number | null;
  sparkPoints: number[];
  statusCode: string;
  statusRank: number;
  statusCls: string;
  statusEn: string;
  statusRu: string;
  etaNoteEn: string | null;
  etaNoteRu: string | null;
}

export function canonicalCatalogId(rawId: string): string {
  if (rawId === "spot_perp_paper") return "spot_perp";
  if (rawId === "cross_dex_paper") return "cross_dex";
  if (rawId === "metamodel_paper") return "metamodel";
  if (rawId === "mm_as_sleeve") return "mm_paper_queue";
  return rawId;
}

function isAutopilotSleeveAllocated(sleeve?: AutopilotSleeveRow): boolean {
  if (!sleeve) return false;
  return (
    (num(sleeve.allocation_usd) ?? 0) > 1 ||
    (num(sleeve.actual_weight_pct) ?? 0) > 0.01 ||
    (num(sleeve.target_weight_pct) ?? 0) > 0.01
  );
}

function prettifyId(id: string): string {
  return id
    .replace(/_paper$/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function inferGroup(id: string, guide: StrategyGuide | undefined, isExp: boolean, category?: string): StrategyGuideGroup {
  if (guide) return guide.group;
  if (id === "autopilot") return "master";
  if (isExp) return "sandbox";
  const cat = (category ?? "").toLowerCase();
  if (cat.includes("reserve") || cat.includes("saving")) return "reserve";
  if (cat.includes("cta") || cat.includes("hedge") || cat.includes("fixed")) return "hedge";
  if (cat.includes("stat") || cat.includes("alpha") || cat.includes("factor")) return "alpha";
  return "carry";
}

function readinessTierLabel(tier: string | null, lang: "en" | "ru"): string {
  if (!tier) return "";
  if (lang !== "ru") return tier;
  if (tier === "Curated Core") return "Ядро";
  if (tier === "Sandbox") return "Песочница";
  if (tier === "Observation") return "Наблюд.";
  return tier;
}

function churnVerdictText(verdict: string, lang: "en" | "ru"): { cls: string; text: string } {
  if (verdict === "healthy_carry") {
    return { cls: "badge-ok", text: lang === "ru" ? "Кэри > комиссий" : "Carry > Fees" };
  }
  if (verdict === "idle_cash") {
    return { cls: "badge-warn", text: lang === "ru" ? "Ожидает входа" : "Idle in Cash" };
  }
  if (verdict === "thin_book_outlier") {
    return { cls: "badge-danger", text: lang === "ru" ? "Прострел стакана" : "Thin-Book Outlier" };
  }
  return { cls: "badge-warn", text: lang === "ru" ? "Комиссии > кэри" : "Fee Churn > Carry" };
}

export function buildCatalogRows(
  data: OverviewPayload | null,
  analytics: AnalyticsPayload | null,
): CatalogStrategyItem[] {
  const paybackById = new Map<string, PaybackStrategyRow>();
  const lbById = new Map<string, LeaderboardRow>();
  const sleeveById = new Map<string, AutopilotSleeveRow>();
  const churnById = new Map<string, PaybackChurnRow>();
  const closedById = new Map<string, PaybackClosedSummaryRow>();
  const levById = new Map<string, StrategyLeverageRow>();
  const curveById = new Map<string, AnalyticsCurve>();
  const openPosCountById = new Map<string, number>();

  const orderedIds: string[] = [];
  const pushId = (rawId: string) => {
    const cid = canonicalCatalogId(rawId);
    if (!orderedIds.includes(cid)) orderedIds.push(cid);
  };

  for (const row of data?.payback?.strategies ?? []) {
    const cid = canonicalCatalogId(row.strategy_id);
    paybackById.set(cid, row);
    pushId(cid);
  }
  for (const row of analytics?.leaderboard ?? []) {
    if (row.is_benchmark) continue;
    const cid = canonicalCatalogId(row.id);
    lbById.set(cid, row);
    pushId(cid);
  }
  for (const sl of data?.autopilot?.sleeves ?? []) {
    const cid = canonicalCatalogId(sl.name);
    sleeveById.set(cid, sl);
    pushId(cid);
  }
  for (const ch of data?.payback?.churn_detectors ?? []) {
    churnById.set(canonicalCatalogId(ch.strategy_id), ch);
  }
  for (const cl of data?.payback?.closed_summary ?? []) {
    closedById.set(canonicalCatalogId(cl.strategy_id), cl);
  }
  for (const lv of analytics?.risk_exposure?.leverage_by_strategy ?? []) {
    if (lv.id) levById.set(canonicalCatalogId(lv.id), lv);
  }
  for (const [key, curve] of Object.entries(analytics?.curves ?? {})) {
    if (curve.is_benchmark) continue;
    curveById.set(canonicalCatalogId(curve.id || key), curve);
  }
  for (const pos of data?.payback?.open_positions ?? []) {
    const cid = canonicalCatalogId(pos.strategy_id);
    openPosCountById.set(cid, (openPosCountById.get(cid) ?? 0) + 1);
  }

  return orderedIds.map((id): CatalogStrategyItem => {
    const payback = paybackById.get(id);
    const lb = lbById.get(id);
    const sleeve = sleeveById.get(id);
    const churn = churnById.get(id);
    const closed = closedById.get(id);
    const lev = levById.get(id);
    const curve = curveById.get(id);
    const guide = getStrategyGuide(id);

    const allocated = isAutopilotSleeveAllocated(sleeve);
    let isExperimental: boolean;
    if (allocated) {
      isExperimental = false;
    } else if (typeof payback?.is_experimental === "boolean") {
      isExperimental = payback.is_experimental;
    } else if (typeof lb?.is_experimental === "boolean") {
      isExperimental = lb.is_experimental;
    } else {
      isExperimental = guide?.group === "sandbox" || EXPERIMENTAL_CANONICAL_IDS.has(id);
    }

    const group = inferGroup(id, guide, isExperimental, payback?.category ?? lb?.category ?? sleeve?.category);
    const isMaster = id === "autopilot";
    const isReserve = group === "reserve";
    const isLiveTestnet = Boolean(payback?.is_live || id === "testnet_alo_live");
    const hasDetailModal = guide ? guide.hasDetailModal : !isReserve && Boolean(lb || payback);

    const nameEn = payback?.label_en || guide?.title.en || lb?.name || prettifyId(id);
    const nameRu = payback?.label_ru || guide?.title.ru || lb?.name || prettifyId(id);

    const actualWeightPct = sleeve ? num(sleeve.actual_weight_pct) : null;
    const targetWeightPct = sleeve ? num(sleeve.target_weight_pct) : null;
    const allocationUsd = sleeve ? num(sleeve.allocation_usd) : null;

    const equityUsd =
      num(payback?.current_equity_usd) ??
      num(lb?.equity_usd) ??
      (isReserve && allocationUsd !== null ? allocationUsd : null);
    const startingCapitalUsd = num(payback?.starting_capital_usd);
    const netDeltaUsd = num(payback?.net_delta_usd) ?? num(lb?.pnl_bridge?.net_total_pnl_usd);
    const netReturnPct = num(lb?.net_returns?.all_time) ?? num(payback?.net_delta_pct);

    const currentAprPct = num(payback?.current_net_apr_pct) ?? num(lb?.net_apy?.all_time);
    const targetAprPct = num(payback?.target_working_apr_pct);
    const dailyCarryUsd = num(payback?.net_carry_per_day_usd);
    const tickPnlUsd = sleeve ? num(sleeve.tick_pnl_usd) : null;

    const maxDdPct = num(lb?.max_dd_net_pct);
    const currentDdPct = num(lb?.current_dd_net_pct);
    const readinessScore = num(lb?.readiness?.score_pct);
    const readinessTier = lb?.readiness?.tier ?? null;

    const openPositionsCount =
      payback !== undefined
        ? payback.open_positions_count
        : openPosCountById.has(id)
          ? (openPosCountById.get(id) ?? 0)
          : null;
    const paybackPct = payback ? num(payback.fees_recovered_pct) : null;
    const rawPaybackPct = payback ? num(payback.raw_fees_recovered_pct) : null;

    const sharpeNet = num(lb?.sharpe_net);
    const positiveDaysPct = num(lb?.positive_days_net_pct ?? lb?.positive_days_pct);
    const daysTracked = num(lb?.days_tracked ?? payback?.days_observed);
    const currentLeverage = num(lev?.current_leverage);
    const netExposurePct = num(lev?.net_exposure_pct ?? lb?.neutrality_audit?.max_net_directional_pct_nav);
    const capacityUtilPct = num(lb?.capacity?.utilization_pct);

    const curvePts = (curve?.net_shares ?? []).filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
    const histPts = (payback?.history ?? [])
      .map((h) => h.equity_usd)
      .filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
    const sparkPoints = curvePts.length >= 2 ? curvePts : histPts.length >= 2 ? histPts : [];

    // Resolve status badge & rank
    let statusCode = "standby";
    let statusRank = 2;
    let statusCls = "sc-badge-reserve";
    let statusEn = "Standby";
    let statusRu = "Ожидает";
    let etaNoteEn: string | null = null;
    let etaNoteRu: string | null = null;

    if (payback) {
      statusCode = payback.status_code;
      if (isLiveTestnet) {
        statusCls = "badge-warn";
        statusEn = "⚡ Testnet Live";
        statusRu = "⚡ Testnet Live";
        statusRank = 3;
      } else if (payback.status_code === "in_profit") {
        statusCls = "badge-ok";
        statusEn = "In profit";
        statusRu = "В плюсе";
        statusRank = 5;
      } else if (payback.status_code === "recovering" || payback.status_code === "active_positions") {
        statusCls = "badge-cyan";
        statusEn = payback.status_code === "recovering" ? "Recovering" : "Active";
        statusRu = payback.status_code === "recovering" ? "Окупается" : "Активна";
        statusRank = 4;
        if (payback.eta_breakeven_days !== null && Number.isFinite(payback.eta_breakeven_days) && payback.eta_breakeven_days > 0) {
          etaNoteEn = `~${fmtDuration(payback.eta_breakeven_days, "d")} to par`;
          etaNoteRu = `~${fmtDuration(payback.eta_breakeven_days, "д")} до нуля`;
        } else if (payback.eta_target_mode_days !== null && Number.isFinite(payback.eta_target_mode_days) && payback.eta_target_mode_days > 0) {
          etaNoteEn = `~${fmtDuration(payback.eta_target_mode_days, "d")} @ target`;
          etaNoteRu = `~${fmtDuration(payback.eta_target_mode_days, "д")} в цели`;
        }
      } else if (payback.status_code === "churn_exceeds_carry") {
        statusCls = "badge-danger";
        statusEn = "Fees > Carry";
        statusRu = "Комиссии > кэри";
        statusRank = 1;
      } else if (payback.status_code === "in_cash_waiting") {
        statusCls = isExperimental ? "badge-warn" : "sc-badge-reserve";
        statusEn = "In cash";
        statusRu = "В кэше";
        statusRank = 2;
      } else {
        statusCls = isExperimental ? "badge-warn" : "sc-badge-reserve";
        statusEn = payback.status_en;
        statusRu = payback.status_ru;
        statusRank = 2;
      }
    } else if (isReserve) {
      if (allocated) {
        statusCode = "active_reserve";
        statusCls = "badge-ok";
        statusEn = "Yielding";
        statusRu = "Приносит доход";
        statusRank = 5;
      } else {
        statusCode = "standby_reserve";
        statusCls = "sc-badge-reserve";
        statusEn = "Reserve 0%";
        statusRu = "Резерв 0%";
        statusRank = 2;
      }
    } else if (allocated) {
      statusCode = (netReturnPct ?? 0) > 0.005 ? "in_profit" : "active_positions";
      statusCls = (netReturnPct ?? 0) > 0.005 ? "badge-ok" : "badge-cyan";
      statusEn = (netReturnPct ?? 0) > 0.005 ? "In profit" : "Active";
      statusRu = (netReturnPct ?? 0) > 0.005 ? "В плюсе" : "В работе";
      statusRank = (netReturnPct ?? 0) > 0.005 ? 5 : 4;
    } else if (isExperimental) {
      statusCode = "observation";
      statusCls = "badge-warn";
      statusEn = "Observation";
      statusRu = "Наблюдение";
      statusRank = 2;
    } else {
      statusCode = "in_cash_waiting";
      statusCls = "sc-badge-reserve";
      statusEn = "Waiting in cash";
      statusRu = "В кэше";
      statusRank = 2;
    }

    if (churn && (churn.verdict === "fee_churn_warning" || churn.verdict === "thin_book_outlier")) {
      etaNoteEn = churn.verdict === "thin_book_outlier" ? "Thin-book alert" : "Fee churn alert";
      etaNoteRu = churn.verdict === "thin_book_outlier" ? "Прострел стакана" : "Перерасход комиссий";
    }

    return {
      id,
      detailId: id,
      nameEn,
      nameRu,
      group,
      isMaster,
      isReserve,
      isExperimental,
      isLiveTestnet,
      hasDetailModal,
      guide,
      payback,
      leaderboard: lb,
      sleeve,
      churn,
      closed,
      leverage: lev,
      curve,
      actualWeightPct,
      targetWeightPct,
      allocationUsd,
      equityUsd,
      startingCapitalUsd,
      netDeltaUsd,
      netReturnPct,
      currentAprPct,
      targetAprPct,
      dailyCarryUsd,
      tickPnlUsd,
      maxDdPct,
      currentDdPct,
      readinessScore,
      readinessTier,
      openPositionsCount,
      paybackPct,
      rawPaybackPct,
      sharpeNet,
      positiveDaysPct,
      daysTracked,
      currentLeverage,
      netExposurePct,
      capacityUtilPct,
      sparkPoints,
      statusCode,
      statusRank,
      statusCls,
      statusEn,
      statusRu,
      etaNoteEn,
      etaNoteRu,
    };
  });
}

function MiniSparkline({ values, id }: { values: number[]; id: string }) {
  const { t } = useLang();
  if (values.length < 2) {
    return <span className="muted mono">—</span>;
  }
  const W = 64;
  const H = 22;
  const padX = 2;
  const padY = 3;
  const first = values[0];
  const last = values[values.length - 1];
  const diff = last - first;
  const relDiff = first > 0 ? Math.abs(diff / first) : 0;
  const isFlat = relDiff < 1e-5;
  const stroke = isFlat ? "#94a3b8" : diff > 0 ? "#10b981" : "#ef4444";

  const minV = Math.min(...values);
  const maxV = Math.max(...values);
  const span = maxV - minV;

  const coords = values.map((v, idx) => {
    const x = padX + ((W - padX * 2) * idx) / (values.length - 1);
    const y = span > 1e-12 ? padY + (H - padY * 2) * (1 - (v - minV) / span) : H / 2;
    return [x, y] as const;
  });

  // numeric-policy: svg
  const linePath = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  // numeric-policy: svg
  const areaPath = `${linePath} L${coords[coords.length - 1][0].toFixed(1)},${(H - 1).toFixed(1)} L${coords[0][0].toFixed(1)},${(H - 1).toFixed(1)} Z`;
  const baseY = coords[0][1];
  const lastPt = coords[coords.length - 1];
  const gradId = `sc-spark-${id.replace(/[^a-zA-Z0-9_-]/g, "")}`;

  const aria = isFlat
    ? t("Flat equity trend", "Ровная динамика")
    : diff > 0
      ? t("Positive equity trend", "Восходящая динамика")
      : t("Negative equity trend", "Нисходящая динамика");

  return (
    <svg
      width={W}
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      className="sc-spark"
      role="img"
      aria-label={aria}
    >
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={stroke} stopOpacity="0.28" />
          <stop offset="100%" stopColor={stroke} stopOpacity="0.01" />
        </linearGradient>
      </defs>
      <line
        x1={padX}
        x2={W - padX}
        y1={baseY}
        y2={baseY}
        stroke="rgba(148, 163, 184, 0.28)"
        strokeDasharray="2 2"
        strokeWidth="1"
      />
      <path d={areaPath} fill={`url(#${gradId})`} />
      <path d={linePath} fill="none" stroke={stroke} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx={lastPt[0]} cy={lastPt[1]} r="2.2" fill={stroke} />
    </svg>
  );
}

function SortableHeader({
  k,
  sortKey,
  activeSort,
  sortDir,
  onSort,
  numCol = false,
  className = "",
}: {
  k: GlossaryKey;
  sortKey?: CatalogSortKey;
  activeSort: CatalogSortKey;
  sortDir: SortDir;
  onSort: (key: CatalogSortKey) => void;
  numCol?: boolean;
  className?: string;
}) {
  const { g } = useLang();
  const entry = g(k);
  const isSorted = sortKey !== undefined && activeSort === sortKey;
  const ariaSort = isSorted ? (sortDir === "asc" ? "ascending" : "descending") : "none";

  if (!sortKey) {
    return (
      <th scope="col" className={`${numCol ? "num" : ""} ${className}`.trim()}>
        <Tip text={entry.tip} className="th-tip" focusable={false}>
          {entry.label}
        </Tip>
      </th>
    );
  }

  return (
    <th
      scope="col"
      aria-sort={ariaSort}
      className={`${numCol ? "num" : ""} sortable-th ${isSorted ? "sc-th-sorted" : ""} ${className}`.trim()}
      onClick={() => onSort(sortKey)}
    >
      <button
        type="button"
        className={`sc-sort-btn ${numCol ? "sc-sort-btn-num" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          onSort(sortKey);
        }}
      >
        <Tip text={entry.tip} className="th-tip" focusable={false}>
          {entry.label}
        </Tip>
        <span className={`sort-arrow ${isSorted ? "sc-sort-active" : "sc-sort-idle"}`} aria-hidden="true">
          {isSorted ? (sortDir === "asc" ? "▲" : "▼") : "⇅"}
        </span>
      </button>
    </th>
  );
}

function StrategyInlineDossier({
  row,
  onOpenModal,
  onOpenGuide,
  onOpenLab,
}: {
  row: CatalogStrategyItem;
  onOpenModal: (id: string, tab: ModalTab) => void;
  onOpenGuide: () => void;
  onOpenLab?: () => void;
}) {
  const { lang, t } = useLang();
  const guide = row.guide;
  const meta = GROUP_META[row.group];
  const earns = guide ? (lang === "ru" ? guide.howItEarns.ru : guide.howItEarns.en) : [];
  const axes = row.leaderboard?.readiness?.axes;
  const cap = row.leaderboard?.capacity;
  const churn = row.churn;
  const closed = row.closed;
  const pb = row.payback;
  const churnInfo = churn ? churnVerdictText(churn.verdict, lang) : null;

  const axisItems: Array<{ key: string; label: string; value: number }> = axes
    ? [
        { key: "sharpe", label: t("Sharpe", "Sharpe"), value: axes.sharpe },
        { key: "drawdown", label: t("Drawdown", "Просадка"), value: axes.drawdown },
        { key: "neutrality", label: t("Neutrality", "Нейтральность"), value: axes.neutrality },
        { key: "execution", label: t("Execution", "Исполнение"), value: axes.execution },
        { key: "payback", label: t("Payback", "Окупаемость"), value: axes.payback },
        { key: "track", label: t("Track record", "История"), value: axes.track_record },
      ]
    : [];

  return (
    <div className="sc-dossier" style={{ borderLeftColor: meta.color }} data-testid={`strategy-dossier-${row.id}`}>
      {/* Left pane: Plain-language explanation */}
      <div className="sc-dossier-main">
        {guide ? (
          <>
            <div className="sg-neutrality">
              <span className="sg-neutrality-dot" style={{ background: meta.color }} aria-hidden="true" />
              <span>{lang === "ru" ? guide.neutrality.ru : guide.neutrality.en}</span>
            </div>

            <div className="sc-dossier-block">
              <div className="sg-block-title">{t("How it works", "Как работает")}</div>
              <p className="sc-dossier-text">{lang === "ru" ? guide.howItWorks.ru : guide.howItWorks.en}</p>
            </div>

            {earns.length > 0 && (
              <div className="sc-dossier-block">
                <div className="sg-block-title">{t("Profit drivers", "Источники дохода")}</div>
                <ul className="sg-bullets sc-dossier-bullets">
                  {earns.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="sc-dossier-duo">
              <div className="sg-example">
                <div className="sg-block-title">{t("Trade example", "Пример сделки")}</div>
                <p className="sc-dossier-text">{lang === "ru" ? guide.example.ru : guide.example.en}</p>
              </div>
              <div className="sg-subbox sg-subbox-risk">
                <div className="sg-block-title">{t("Risks & safeguards", "Риски и защита")}</div>
                <p className="sc-dossier-text">{lang === "ru" ? guide.risksAndGuards.ru : guide.risksAndGuards.en}</p>
              </div>
            </div>
          </>
        ) : (
          <p className="muted" style={{ margin: 0 }}>
            {t(
              "Detailed guide will be added soon. Inspect live metrics and positions via the strategy modal.",
              "Подробное описание скоро появится. Живые метрики и позиции доступны в карточке стратегии.",
            )}
          </p>
        )}
      </div>

      {/* Right pane: Live economics, churn & readiness axes */}
      <div className="sc-dossier-side">
        <div className="sc-dossier-panel">
          <div className="sc-dossier-panel-head">
            <span className="sg-block-title">{t("Live Economics & Health", "Живая экономика и статус")}</span>
            {churnInfo && <span className={`badge ${churnInfo.cls}`}>{churnInfo.text}</span>}
          </div>

          <div className="sc-dossier-kpis">
            <div className="sc-dossier-kpi">
              <span className="sc-dossier-kpi-label">{t("Capital", "Капитал")}</span>
              <strong className="mono">
                {row.startingCapitalUsd !== null
                  ? `${fmtUsd(row.startingCapitalUsd, 0)} → ${fmtUsd(row.equityUsd, 0)}`
                  : fmtUsd(row.equityUsd, 0)}
              </strong>
            </div>
            <div className="sc-dossier-kpi">
              <span className="sc-dossier-kpi-label">{t("Autopilot Slot", "Слот Автопилота")}</span>
              <strong className="mono">
                {row.isMaster
                  ? t("Master Fund", "Главный фонд")
                  : row.actualWeightPct !== null
                    ? `${fx(row.actualWeightPct, 1, "%")} (${fmtUsd(row.allocationUsd, 0)})`
                    : "0%"}
              </strong>
            </div>
            {pb && (
              <>
                <div className="sc-dossier-kpi">
                  <span className="sc-dossier-kpi-label">{t("Earned Carry / Fees", "Кэри / Комиссии")}</span>
                  <strong className="mono">
                    <span className={signCls(pb.earned_carry_usd)}>{fmtSignedUsd(pb.earned_carry_usd, 1)}</span>
                    <span className="muted"> / </span>
                    <span className="warn">-{fmtUsd(pb.total_fee_budget_usd, 1)}</span>
                  </strong>
                </div>
                <div className="sc-dossier-kpi">
                  <span className="sc-dossier-kpi-label">{t("Basis MTM", "Базис MTM")}</span>
                  <strong className={`mono ${signCls(pb.basis_mtm_usd)}`}>{fmtSignedUsd(pb.basis_mtm_usd, 1)}</strong>
                </div>
              </>
            )}
            {closed && closed.closed_count > 0 && (
              <div className="sc-dossier-kpi">
                <span className="sc-dossier-kpi-label">{t("Closed Deals", "Закрыто сделок")}</span>
                <strong className="mono">
                  {closed.closed_count} · {fx(closed.payback_hit_rate_pct, 0, "%")}{" "}
                  <span className="muted">
                    ({fx(closed.avg_hold_hours, 1, t("h", "ч"))})
                  </span>
                </strong>
              </div>
            )}
            {row.leaderboard?.fee_schedule && (
              <div className="sc-dossier-kpi">
                <span className="sc-dossier-kpi-label">{t("Fee Schedule", "Комиссии")}</span>
                <strong className="mono" style={{ fontSize: 11.5 }}>{row.leaderboard.fee_schedule}</strong>
              </div>
            )}
          </div>

          {axisItems.length > 0 && (
            <div className="sc-axes">
              <div className="sc-axes-head">
                <span className="sg-block-title">{t("Readiness Breakdown", "Оценка готовности (6 осей)")}</span>
                <span className="mono" style={{ fontSize: 11.5 }}>
                  <strong>{fx(row.readinessScore, 0)}/100</strong>
                  {row.readinessTier ? ` · ${readinessTierLabel(row.readinessTier, lang)}` : ""}
                </span>
              </div>
              <div className="sc-axes-grid">
                {axisItems.map((ax) => {
                  const pct = Math.min(100, Math.max(0, ax.value));
                  const barCls = pct >= 70 ? "bar-fill-green" : pct >= 45 ? "" : "bar-fill-amber";
                  return (
                    <div key={ax.key} className="sc-axis-item">
                      <div className="sc-axis-row">
                        <span className="muted">{ax.label}</span>
                        <span className="mono">{Math.round(pct)}</span>
                      </div>
                      <div className="bar-track sc-mini-track">
                        <div className={`bar-fill ${barCls}`} style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {cap && (
            <div className="sc-cap-note">
              <span className="muted">{t("Capacity:", "Ёмкость:")}</span>{" "}
              <span className="mono">
                {fmtUsd(cap.allocated_usd, 0)} / {fmtUsd(cap.capacity_cap_usd, 0)} ({fx(cap.utilization_pct, 1, "%")})
              </span>
              {cap.bottleneck_note && <span className="muted"> · {cap.bottleneck_note}</span>}
            </div>
          )}

          <div className="sc-dossier-actions">
            {row.hasDetailModal ? (
              <>
                <button
                  type="button"
                  className="btn btn-sm tab-active"
                  onClick={() => onOpenModal(row.detailId, "performance")}
                >
                  {t("📊 Charts & Metrics →", "📊 Графики и метрики →")}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onOpenModal(row.detailId, "positions")}
                >
                  {t("Positions", "Позиции")}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onOpenModal(row.detailId, "risk")}
                >
                  {t("Risk", "Риски")}
                </button>
              </>
            ) : (
              <button type="button" className="btn btn-sm tab-active" onClick={onOpenGuide}>
                {t("📖 Open in Strategy Guide →", "📖 Открыть в полном гайде →")}
              </button>
            )}
            {row.isLiveTestnet && onOpenLab && (
              <button type="button" className="btn btn-sm" onClick={onOpenLab}>
                {t("⚡ Testnet Console →", "⚡ Полигон Testnet →")}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export function StrategyCatalogTable({
  compact = false,
  data,
  analytics,
  proMode,
  liveTnEquityUsd,
  onOpenModal,
  onOpenGuide,
  onNavigateLab,
}: {
  compact?: boolean;
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  proMode: boolean;
  liveTnEquityUsd: number | unknown;
  onOpenModal: (id: string, tab: ModalTab) => void;
  onOpenGuide: () => void;
  onNavigateLab?: () => void;
}) {
  const { lang, t, p } = useLang();
  const [groupFilter, setGroupFilter] = useState<"all" | StrategyGuideGroup>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [allocatedOnly, setAllocatedOnly] = useState<boolean>(false);
  const [activePosOnly, setActivePosOnly] = useState<boolean>(false);
  const [sortKey, setSortKey] = useState<CatalogSortKey>("smart");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const allItems = useMemo(() => buildCatalogRows(data, analytics), [data, analytics]);

  const { coreAll, expAll } = useMemo(() => {
    const core = allItems.filter((item) => !item.isExperimental);
    const exp = allItems.filter((item) => item.isExperimental);
    return { coreAll: compact ? core.filter((item) => !item.isMaster) : core, expAll: exp };
  }, [allItems, compact]);

  const catalogGroups = useMemo(
    () => STRATEGY_GUIDE_GROUPS.filter((g) => g.id !== "sandbox"),
    [],
  );

  const groupCounts = useMemo(() => {
    const counts: Record<string, number> = { all: coreAll.length };
    for (const item of coreAll) {
      counts[item.group] = (counts[item.group] ?? 0) + 1;
    }
    return counts;
  }, [coreAll]);

  const handleSort = (nextKey: CatalogSortKey) => {
    if (sortKey === nextKey) {
      setSortDir((prev) => (prev === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(nextKey);
      setSortDir(nextKey === "name" ? "asc" : "desc");
    }
  };

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const expandedCount = useMemo(
    () => Object.values(expandedIds).filter(Boolean).length,
    [expandedIds],
  );

  const sortRows = useMemo(() => {
    return (items: CatalogStrategyItem[]): CatalogStrategyItem[] => {
      const mul = sortDir === "asc" ? 1 : -1;
      const numVal = (v: number | null) => (v === null ? -Infinity : v);
      return [...items].sort((a, b) => {
        if (sortKey === "smart") {
          if (a.isMaster !== b.isMaster) return a.isMaster ? -1 : 1;
          const wDiff = (b.actualWeightPct ?? -1) - (a.actualWeightPct ?? -1);
          if (Math.abs(wDiff) > 0.01) return wDiff;
          const eDiff = (b.equityUsd ?? -1) - (a.equityUsd ?? -1);
          if (Math.abs(eDiff) > 1) return eDiff;
          return (b.readinessScore ?? -1) - (a.readinessScore ?? -1);
        }
        if (sortKey === "name") {
          const an = lang === "ru" ? a.nameRu : a.nameEn;
          const bn = lang === "ru" ? b.nameRu : b.nameEn;
          return mul * an.localeCompare(bn, lang === "ru" ? "ru" : "en");
        }
        if (sortKey === "weight") {
          const aw = a.isMaster ? 100.01 : numVal(a.actualWeightPct);
          const bw = b.isMaster ? 100.01 : numVal(b.actualWeightPct);
          return mul * (aw - bw);
        }
        if (sortKey === "capital") {
          return mul * (numVal(a.equityUsd) - numVal(b.equityUsd));
        }
        if (sortKey === "apr") {
          return mul * (numVal(a.currentAprPct) - numVal(b.currentAprPct));
        }
        if (sortKey === "risk") {
          const rDiff = numVal(a.readinessScore) - numVal(b.readinessScore);
          if (Math.abs(rDiff) > 0.01) return mul * rDiff;
          return -mul * ((a.maxDdPct ?? 999) - (b.maxDdPct ?? 999));
        }
        if (sortKey === "activity") {
          const pDiff = numVal(a.openPositionsCount) - numVal(b.openPositionsCount);
          if (pDiff !== 0) return mul * pDiff;
          return mul * (numVal(a.paybackPct) - numVal(b.paybackPct));
        }
        if (sortKey === "status") {
          return mul * (a.statusRank - b.statusRank);
        }
        if (sortKey === "sharpe") {
          return mul * (numVal(a.sharpeNet) - numVal(b.sharpeNet));
        }
        if (sortKey === "leverage") {
          return mul * (numVal(a.currentLeverage) - numVal(b.currentLeverage));
        }
        return 0;
      });
    };
  }, [sortKey, sortDir, lang]);

  const matchesFilters = (item: CatalogStrategyItem, applyGroupFilter: boolean): boolean => {
    if (applyGroupFilter && groupFilter !== "all" && item.group !== groupFilter) return false;
    if (allocatedOnly && !item.isMaster && (item.actualWeightPct ?? 0) <= 0.01) return false;
    if (activePosOnly && (item.openPositionsCount ?? 0) <= 0) return false;
    const q = searchQuery.trim().toLowerCase();
    if (!q) return true;
    const haystack = [
      item.id,
      item.nameRu,
      item.nameEn,
      item.guide?.title.ru ?? "",
      item.guide?.title.en ?? "",
      item.guide?.tagline.ru ?? "",
      item.guide?.tagline.en ?? "",
      ...(item.guide?.howItEarns.ru ?? []),
      ...(item.guide?.howItEarns.en ?? []),
      GROUP_META[item.group].shortRu,
      GROUP_META[item.group].shortEn,
    ]
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  };

  const visibleCore = useMemo(
    () => sortRows(coreAll.filter((it) => matchesFilters(it, true))),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [coreAll, groupFilter, allocatedOnly, activePosOnly, searchQuery, sortRows],
  );

  const visibleExp = useMemo(
    () => sortRows(expAll.filter((it) => matchesFilters(it, false))),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [expAll, allocatedOnly, activePosOnly, searchQuery, sortRows],
  );

  const hasActiveFilters =
    groupFilter !== "all" || searchQuery.trim().length > 0 || allocatedOnly || activePosOnly || sortKey !== "smart";

  // Summary metrics over core (strictly excluding experimental / sandbox rows)
  const summary = useMemo(() => {
    const masterRow = coreAll.find((r) => r.isMaster);
    const childCore = coreAll.filter((r) => !r.isMaster);
    const allocatedCount = childCore.filter((r) => (r.actualWeightPct ?? 0) > 0.01).length;
    const inProfitCount = coreAll.filter((r) => r.statusCode === "in_profit" || (r.netReturnPct ?? -1) > 0.005).length;
    const childWeightSum = childCore.reduce((acc, r) => acc + (r.actualWeightPct ?? 0), 0);
    const childAllocSum = childCore.reduce((acc, r) => acc + (r.allocationUsd ?? 0), 0);
    const fundEquityUsd =
      masterRow?.equityUsd ??
      num(data?.autopilot?.net_equity_usd) ??
      (childAllocSum > 0 ? childAllocSum : null);
    const fundAprPct = masterRow?.currentAprPct ?? null;
    const fundDailyUsd = masterRow?.dailyCarryUsd ?? null;
    const totalPositions =
      masterRow?.openPositionsCount ??
      childCore.reduce((acc, r) => acc + (r.openPositionsCount ?? 0), 0);
    const warningCount = coreAll.filter(
      (r) => r.statusCode === "churn_exceeds_carry" || r.churn?.verdict === "fee_churn_warning",
    ).length;

    return {
      totalCore: coreAll.length,
      allocatedCount,
      inProfitCount,
      childWeightSum,
      childAllocSum,
      fundEquityUsd,
      fundAprPct,
      fundDailyUsd,
      totalPositions,
      warningCount,
    };
  }, [coreAll, data]);

  // Footer totals for visible core rows (never double-counting master + children)
  const visibleFooter = useMemo(() => {
    const hasMaster = visibleCore.some((r) => r.isMaster);
    const visibleChildren = visibleCore.filter((r) => !r.isMaster);
    const visibleWeightSum = visibleChildren.reduce((acc, r) => acc + (r.actualWeightPct ?? 0), 0);
    const visibleAllocSum = visibleChildren.reduce((acc, r) => acc + (r.allocationUsd ?? 0), 0);
    const visibleStandaloneEquity = visibleChildren.reduce((acc, r) => acc + (r.equityUsd ?? 0), 0);
    const readinessVals = visibleCore
      .map((r) => r.readinessScore)
      .filter((v): v is number => v !== null);
    const avgReadiness =
      readinessVals.length > 0
        ? readinessVals.reduce((a, b) => a + b, 0) / readinessVals.length
        : null;
    const visiblePosSum = visibleChildren.reduce((acc, r) => acc + (r.openPositionsCount ?? 0), 0);
    return {
      hasMaster,
      visibleWeightSum,
      visibleAllocSum,
      visibleStandaloneEquity,
      avgReadiness,
      visiblePosSum,
      hasChildren: visibleChildren.length > 0,
    };
  }, [visibleCore]);

  const colCount = proMode ? 11 : 9;
  const hasAnyFallbackTestnet = !allItems.some((r) => r.isLiveTestnet);
  const showFallbackTestnetRow =
    hasAnyFallbackTestnet && !searchQuery.trim() && !allocatedOnly && !activePosOnly;
  const showSandboxSection = expAll.length > 0 || hasAnyFallbackTestnet;

  const renderStrategyRow = (row: CatalogStrategyItem) => {
    const isExpanded = Boolean(expandedIds[row.id]);
    const meta = GROUP_META[row.group];
    const displayName = lang === "ru" ? row.nameRu : row.nameEn;
    const primaryEarn = row.guide ? (lang === "ru" ? row.guide.howItEarns.ru[0] : row.guide.howItEarns.en[0]) : null;
    const tagline = row.guide ? (lang === "ru" ? row.guide.tagline.ru : row.guide.tagline.en) : null;
    const showEarnPrefix = !row.isReserve && !row.isExperimental && row.hasDetailModal && Boolean(primaryEarn);
    const drift =
      row.targetWeightPct !== null && row.actualWeightPct !== null
        ? row.targetWeightPct - row.actualWeightPct
        : 0;
    const showTargetDrift = !row.isMaster && Math.abs(drift) >= 0.25;
    const isAllocated = (row.actualWeightPct ?? 0) > 0.01;
    const readinessPct = row.readinessScore !== null ? Math.min(100, Math.max(0, row.readinessScore)) : null;
    const readinessBarCls =
      readinessPct === null ? "" : readinessPct >= 65 ? "bar-fill-green" : readinessPct >= 45 ? "" : "bar-fill-amber";

    const onRowKeyDown = (e: ReactKeyboardEvent<HTMLTableRowElement>) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleExpand(row.id);
      }
    };

    return (
      <Fragment key={row.id}>
        <tr
          className={`sc-row ${row.isMaster ? "sc-row-master" : ""} ${isExpanded ? "sc-row-expanded" : ""}`}
          data-testid={`catalog-row-${row.id}`}
          onClick={() => toggleExpand(row.id)}
          onKeyDown={onRowKeyDown}
          tabIndex={0}
          aria-expanded={isExpanded}
        >
          {/* 1. Strategy Identity + Plain-language edge */}
          <td className="sc-col-strategy">
            <div className="sc-strat-cell">
              <button
                type="button"
                className={`sc-expand-btn ${isExpanded ? "is-open" : ""}`}
                aria-label={
                  isExpanded
                    ? t(`Collapse ${displayName}`, `Свернуть ${displayName}`)
                    : t(`Expand ${displayName}`, `Раскрыть ${displayName}`)
                }
                aria-expanded={isExpanded}
                onClick={(e) => {
                  e.stopPropagation();
                  toggleExpand(row.id);
                }}
              >
                ▸
              </button>
              <div className="sc-strat-body">
                <div className="sc-strat-top">
                  <strong className="sc-strat-name">
                    <span className="sc-cat-dot" style={{ background: meta.color }} aria-hidden="true" />
                    {row.isExperimental ? "🧪 " : ""}
                    {displayName}
                  </strong>
                  <span className={`badge sc-cat-pill ${meta.badgeCls}`}>
                    {lang === "ru" ? meta.shortRu : meta.shortEn}
                  </span>
                </div>
                {showEarnPrefix && primaryEarn ? (
                  <div className="sc-strat-sub" title={primaryEarn}>
                    <span className="sc-earn-label">{t("Earns from:", "На чём зарабатывает:")}</span> {primaryEarn}
                  </div>
                ) : tagline ? (
                  <div className="sc-strat-sub" title={tagline}>
                    {tagline}
                  </div>
                ) : null}
              </div>
            </div>
          </td>

          {/* 2. Autopilot Weight & Allocation */}
          <td className="num sc-col-weight">
            {row.isMaster ? (
              <div className="sc-cell-stack">
                <span className="badge badge-cyan">{t("Master · 100%", "Мастер · 100%")}</span>
                <span className="sc-sub-mono">
                  {summary.allocatedCount} {p(summary.allocatedCount, "sleeve", "sleeves", "рукав", "рукава", "рукавов")}
                </span>
              </div>
            ) : row.actualWeightPct !== null ? (
              <div className="sc-weight-cell">
                <div className="sc-weight-top">
                  <strong className={isAllocated ? "" : "muted"}>{fx(row.actualWeightPct, 1, "%")}</strong>
                  {showTargetDrift && (
                    <span className="sc-drift-hint" title={t("Target weight", "Целевой вес")}>
                      →{fx(row.targetWeightPct, 1, "%")}
                    </span>
                  )}
                </div>
                <div className="bar-track sc-mini-track" aria-hidden="true">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${Math.min(100, Math.max(0, row.actualWeightPct))}%`,
                      background: meta.color,
                    }}
                  />
                </div>
                <div className="sc-sub-mono">
                  {isAllocated ? fmtUsd(row.allocationUsd, 0) : t("0% weight", "0% веса")}
                </div>
              </div>
            ) : (
              <span className="muted">—</span>
            )}
          </td>

          {/* 3. Capital / Net PnL */}
          <td className="num">
            <div className="sc-cell-stack">
              <strong>{fmtUsd(row.equityUsd, 0)}</strong>
              {row.netReturnPct !== null || row.netDeltaUsd !== null ? (
                <span className={`sc-sub-mono ${signCls(row.netReturnPct ?? row.netDeltaUsd)}`}>
                  {row.netReturnPct !== null ? fmtPct(row.netReturnPct, 2) : ""}
                  {row.netDeltaUsd !== null && Math.abs(row.netDeltaUsd) >= 0.5
                    ? `${row.netReturnPct !== null ? " · " : ""}${fmtSignedUsd(row.netDeltaUsd, 0)}`
                    : ""}
                </span>
              ) : (
                <span className="sc-sub-mono muted">
                  {row.isReserve ? t("Autopilot pool", "Пул Автопилота") : "—"}
                </span>
              )}
            </div>
          </td>

          {/* 4. APR / Daily Pace */}
          <td className="num">
            <div className="sc-cell-stack">
              {row.currentAprPct !== null ? (
                <div>
                  <strong className={signCls(row.currentAprPct, 1)}>{fmtPct(row.currentAprPct, 1)}</strong>
                  {row.targetAprPct !== null && (
                    <span className="muted" style={{ fontWeight: 400, fontSize: 11.5 }}>
                      {" "}
                      / {fx(row.targetAprPct, 0, "%")}
                    </span>
                  )}
                </div>
              ) : (
                <span className="muted">—</span>
              )}
              {row.dailyCarryUsd !== null ? (
                <span className={`sc-sub-mono ${signCls(row.dailyCarryUsd, 1)}`}>
                  {fmtSignedUsd(row.dailyCarryUsd, 1)}/{t("d", "д")}
                </span>
              ) : row.tickPnlUsd !== null && Math.abs(row.tickPnlUsd) >= 0.05 ? (
                <span className={`sc-sub-mono ${signCls(row.tickPnlUsd, 2)}`}>
                  {t("tick", "тик")} {fmtSignedUsd(row.tickPnlUsd, 1)}
                </span>
              ) : row.daysTracked !== null && row.daysTracked < 14 ? (
                <span className="sc-sub-mono muted">
                  {t(`${Math.round(row.daysTracked)}d history`, `история ${Math.round(row.daysTracked)}д`)}
                </span>
              ) : (
                <span className="sc-sub-mono muted">—</span>
              )}
            </div>
          </td>

          {/* 5. Equity Trend Sparkline */}
          <td className="sc-col-spark">
            <MiniSparkline values={row.sparkPoints} id={row.id} />
          </td>

          {/* 6. Max DD & Readiness */}
          <td className="num">
            <div className="sc-risk-cell">
              <div className="sc-risk-top">
                <span
                  className={
                    row.maxDdPct === null
                      ? "muted"
                      : row.maxDdPct >= 3
                        ? "neg"
                        : row.maxDdPct >= 1
                          ? "warn"
                          : "pos"
                  }
                  style={{ fontWeight: 600 }}
                >
                  {row.maxDdPct !== null
                    ? `${Math.abs(row.maxDdPct) < 0.005 ? "" : "-"}${fx(Math.abs(row.maxDdPct), 2, "%")}`
                    : "—"}
                </span>
                {readinessPct !== null && (
                  <span className="sc-ready-score">
                    {Math.round(readinessPct)}
                    <span className="muted">/100</span>
                  </span>
                )}
              </div>
              {readinessPct !== null ? (
                <>
                  <div className="bar-track sc-mini-track" aria-hidden="true">
                    <div className={`bar-fill ${readinessBarCls}`} style={{ width: `${readinessPct}%` }} />
                  </div>
                  <div className="sc-sub-mono muted">{readinessTierLabel(row.readinessTier, lang)}</div>
                </>
              ) : (
                <div className="sc-sub-mono muted">
                  {row.isReserve ? t("Low-vol reserve", "Базовый резерв") : "—"}
                </div>
              )}
            </div>
          </td>

          {/* 7. Positions / Payback */}
          <td className="num">
            <div className="sc-activity-cell">
              {row.openPositionsCount !== null ? (
                <div>
                  <strong>{row.openPositionsCount}</strong>{" "}
                  <span className="muted" style={{ fontSize: 11.5 }}>
                    {p(row.openPositionsCount, "pos", "pos", "поз.", "поз.", "поз.")}
                  </span>
                </div>
              ) : !proMode && row.currentLeverage !== null ? (
                <div>
                  <strong>{fx(row.currentLeverage, 2, "x")}</strong>{" "}
                  <span className="muted" style={{ fontSize: 11.5 }}>{t("lev", "плечо")}</span>
                </div>
              ) : row.capacityUtilPct !== null ? (
                <div>
                  <strong>{fx(row.capacityUtilPct, 0, "%")}</strong>{" "}
                  <span className="muted" style={{ fontSize: 11.5 }}>{t("cap", "ёмк.")}</span>
                </div>
              ) : (
                <span className="muted">{row.isReserve ? t("Reserve", "Резерв") : "—"}</span>
              )}

              {row.paybackPct !== null ? (
                <>
                  <div className="bar-track sc-mini-track" aria-hidden="true">
                    <div
                      className={`bar-fill ${
                        row.paybackPct >= 100
                          ? "bar-fill-green"
                          : row.paybackPct >= 40
                            ? ""
                            : "bar-fill-amber"
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, row.paybackPct))}%` }}
                    />
                  </div>
                  <div className="sc-sub-mono muted">
                    {t("Payback", "Окуп.")} {fx(row.paybackPct, 0, "%")}
                  </div>
                </>
              ) : (row.openPositionsCount !== null || (!proMode && row.currentLeverage !== null)) &&
                row.capacityUtilPct !== null ? (
                <div className="sc-sub-mono muted">
                  {t("Cap", "Ёмк.")} {fx(row.capacityUtilPct, 0, "%")}
                </div>
              ) : null}
            </div>
          </td>

          {/* PRO extra col 1: Sharpe / Positive Days */}
          {proMode && (
            <td className="num">
              <div className="sc-cell-stack">
                {row.sharpeNet !== null ? (
                  <strong className={row.sharpeNet >= 1 ? "pos" : row.sharpeNet < 0 ? "neg" : ""}>
                    {fx(row.sharpeNet, 2)}
                  </strong>
                ) : row.daysTracked !== null && row.daysTracked < 14 ? (
                  <span className="muted" style={{ fontSize: 11.5 }}>
                    {t(`Warmup ${Math.round(row.daysTracked)}/14d`, `Прогрев ${Math.round(row.daysTracked)}/14д`)}
                  </span>
                ) : (
                  <span className="muted">—</span>
                )}
                <span className="sc-sub-mono muted">
                  {row.positiveDaysPct !== null
                    ? `${fx(row.positiveDaysPct, 0, "%")} ${t("win d", "дн.+")}`
                    : "—"}
                </span>
              </div>
            </td>
          )}

          {/* PRO extra col 2: Leverage & Net Delta Exposure */}
          {proMode && (
            <td className="num">
              <div className="sc-cell-stack">
                <strong>{row.currentLeverage !== null ? fx(row.currentLeverage, 2, "x") : "—"}</strong>
                {row.netExposurePct !== null ? (
                  <span
                    className={`sc-sub-mono ${Math.abs(row.netExposurePct) <= 2 ? "pos" : Math.abs(row.netExposurePct) <= 5 ? "warn" : "neg"}`}
                  >
                    Δ {fmtPct(row.netExposurePct, 2)}
                  </span>
                ) : (
                  <span className="sc-sub-mono muted">—</span>
                )}
              </div>
            </td>
          )}

          {/* 8. Status */}
          <td>
            <div className="sc-status-cell">
              <span
                className={`badge ${row.statusCls}`}
                title={row.payback ? (lang === "ru" ? row.payback.status_ru : row.payback.status_en) : undefined}
              >
                {lang === "ru" ? row.statusRu : row.statusEn}
              </span>
              {(row.etaNoteRu || row.etaNoteEn) && (
                <span
                  className={`sc-sub-mono ${
                    row.churn?.verdict === "fee_churn_warning" || row.churn?.verdict === "thin_book_outlier"
                      ? "warn"
                      : "muted"
                  }`}
                >
                  {lang === "ru" ? row.etaNoteRu : row.etaNoteEn}
                </span>
              )}
            </div>
          </td>

          {/* 9. Actions */}
          <td
            className="sc-col-actions"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="sc-actions">
              {row.hasDetailModal ? (
                <>
                  {row.guide && (
                    <button
                      type="button"
                      className="btn sc-btn-xs sc-action-ghost"
                      onClick={() => onOpenModal(row.detailId, "about")}
                    >
                      {t("How it works", "Как работает")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn sc-btn-xs"
                    onClick={() => onOpenModal(row.detailId, "performance")}
                  >
                    {t("Details →", "Подробнее →")}
                  </button>
                </>
              ) : (
                <button type="button" className="btn sc-btn-xs" onClick={onOpenGuide}>
                  {t("Guide →", "Гайд →")}
                </button>
              )}
            </div>
          </td>
        </tr>

        {isExpanded && (
          <tr className="sc-detail-row" data-testid={`catalog-detail-${row.id}`}>
            <td colSpan={colCount}>
              <StrategyInlineDossier
                row={row}
                onOpenModal={onOpenModal}
                onOpenGuide={onOpenGuide}
                onOpenLab={onNavigateLab}
              />
            </td>
          </tr>
        )}
      </Fragment>
    );
  };

  const renderTableHead = () => (
    <thead>
      <tr>
        <SortableHeader k="colCatStrategy" sortKey="name" activeSort={sortKey} sortDir={sortDir} onSort={handleSort} />
        <SortableHeader
          k="colCatAutopilot"
          sortKey="weight"
          activeSort={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          numCol
        />
        <SortableHeader
          k="colCatCapital"
          sortKey="capital"
          activeSort={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          numCol
        />
        <SortableHeader
          k="colCatApr"
          sortKey="apr"
          activeSort={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          numCol
        />
        <SortableHeader k="colCatTrend" activeSort={sortKey} sortDir={sortDir} onSort={handleSort} className="sc-col-spark" />
        <SortableHeader
          k="colCatRisk"
          sortKey="risk"
          activeSort={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          numCol
        />
        <SortableHeader
          k="colCatActivity"
          sortKey="activity"
          activeSort={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          numCol
        />
        {proMode && (
          <SortableHeader
            k="colCatSharpe"
            sortKey="sharpe"
            activeSort={sortKey}
            sortDir={sortDir}
            onSort={handleSort}
            numCol
          />
        )}
        {proMode && (
          <SortableHeader
            k="colCatLevExp"
            sortKey="leverage"
            activeSort={sortKey}
            sortDir={sortDir}
            onSort={handleSort}
            numCol
          />
        )}
        <SortableHeader k="colCatStatus" sortKey="status" activeSort={sortKey} sortDir={sortDir} onSort={handleSort} />
        <SortableHeader
          k="colCatActions"
          activeSort={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          numCol
        />
      </tr>
    </thead>
  );

  return (
    <div className="stack" data-testid="strategy-catalog-container">
      {compact ? (
        <section className="catalog-list" data-testid="strategy-catalog-table">
          <div className="catalog-tools">
            <input type="search" value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)}
              aria-label={t("Search strategy catalog", "Поиск по каталогу стратегий")}
              placeholder={t("Find a strategy", "Найти стратегию")} />
            <select value={groupFilter} aria-label={t("Strategy type", "Тип стратегии")}
              onChange={(e) => setGroupFilter(e.target.value as typeof groupFilter)}>
              {catalogGroups.filter((g) => g.id === "all" || groupCounts[g.id]).map((g) => (
                <option key={g.id} value={g.id}>{lang === "ru" ? g.ru : g.en}</option>
              ))}
            </select>
            <button aria-pressed={allocatedOnly} onClick={() => setAllocatedOnly(!allocatedOnly)}>
              {t("In the fund", "В фонде")} · {fmtInt(summary.allocatedCount)}
            </button>
            <button aria-pressed={activePosOnly} onClick={() => setActivePosOnly(!activePosOnly)}>
              {t("With positions", "С позициями")}
            </button>
            {hasActiveFilters && <button onClick={() => {
              setGroupFilter("all");
              setSearchQuery("");
              setAllocatedOnly(false);
              setActivePosOnly(false);
              setSortKey("smart");
            }}>{t("Reset", "Сбросить")}</button>}
          </div>
          <div className="catalog-line catalog-labels">
            <span>{t("Strategies", "Стратегии")} · {fmtInt(visibleCore.length)}</span>
            <span>{t("Fund share", "Доля фонда")}</span>
            <span>{t("Allocated", "Вложено")}</span>
            <span>{t("Standalone return", "Доходность стратегии")}</span>
          </div>
          {!visibleCore.length && <p role="status">{t("No matching strategies", "Стратегии не найдены")}</p>}
          {visibleCore.map((row) => {
            const meta = GROUP_META[row.group];
            const expanded = Boolean(expandedIds[row.id]);
            return (
              <Fragment key={row.id}>
                <button data-testid={`catalog-row-${row.id}`} className="catalog-line catalog-entry" aria-expanded={expanded} onClick={() => toggleExpand(row.id)}>
                  <span>
                    <strong>{row.guide?.title[lang] || (lang === "ru" ? row.nameRu : row.nameEn)}</strong>
                    <small>{lang === "ru" ? meta.shortRu : meta.shortEn} · <span className={row.statusCls}>{lang === "ru" ? row.statusRu : row.statusEn}</span></small>
                  </span>
                  <span>
                    <small className="mobile-label">{t("Fund share", "Доля фонда")}</small>
                    {fmtPct(row.actualWeightPct, 2, false)}
                    <span className="weight-track"><i style={{ width: `${Math.min(100, Math.max(0, row.actualWeightPct ?? 0))}%` }} /></span>
                  </span>
                  <span><small className="mobile-label">{t("Allocated", "Вложено")}</small>{fmtUsd(row.allocationUsd)}</span>
                  <span className={signCls(row.netReturnPct)}>
                    <small className="mobile-label">{t("Standalone", "Отдельно")}</small>
                    {fmtPct(row.netReturnPct, 2)}
                  </span>
                  <CaretDownIcon aria-hidden="true" />
                </button>
                {expanded && <StrategyInlineDossier row={row} onOpenModal={onOpenModal}
                  onOpenGuide={onOpenGuide} onOpenLab={onNavigateLab} />}
              </Fragment>
            );
          })}
          <p>{t("Returns cover each strategy’s full history, independent of its weight in the demo fund.",
            "Доходность показана за всю историю каждой стратегии без учёта её доли в демофонде.")}</p>
        </section>
      ) : <>
      {/* Compact Core KPI Summary Bar (never includes 0% Sandbox sleeves) */}
      <section className="sc-kpi-strip" aria-label={t("Strategy catalog summary", "Сводка каталога стратегий")}>
        <div className="card sc-kpi-card">
          <div className="kpi-label">{t("Core Engines", "Рабочие стратегии")}</div>
          <div className="sc-kpi-val">
            {summary.totalCore}
            <span className="sc-kpi-muted">
              {" "}
              · {summary.allocatedCount} {t("allocated", "с весом")}
            </span>
          </div>
          <div className="kpi-sub">
            <span className="pos">{summary.inProfitCount}</span> {t("in profit / yielding", "в плюсе / доходные")}
          </div>
        </div>

        <div className="card sc-kpi-card">
          <div className="kpi-label">{t("Autopilot Fund", "Фонд Автопилота")}</div>
          <div className="sc-kpi-val">{fmtUsd(summary.fundEquityUsd, 0)}</div>
          <div className="kpi-sub">
            {summary.childWeightSum > 0
              ? `${fx(summary.childWeightSum, 1, "%")} ${t("deployed across sleeves", "размещено по рукавам")}`
              : t("Stand-alone sleeves active", "Независимые рукава активны")}
          </div>
        </div>

        <div className="card sc-kpi-card">
          <div className="kpi-label">{t("Blended Yield Pace", "Текущий темп")}</div>
          <div className={`sc-kpi-val ${signCls(summary.fundAprPct, 1)}`}>
            {summary.fundAprPct !== null ? `${fmtPct(summary.fundAprPct, 1)} APR` : "—"}
          </div>
          <div className="kpi-sub">
            {summary.fundDailyUsd !== null
              ? `${fmtSignedUsd(summary.fundDailyUsd, 1)}/${t("d", "д")} · ${t("net of fees", "чистыми")}`
              : t("Click any row to inspect", "Нажмите на строку для разбора")}
          </div>
        </div>

        <div className="card sc-kpi-card">
          <div className="kpi-label">{t("Active Deals & Alerts", "Позиции и сигналы")}</div>
          <div className="sc-kpi-val">
            {summary.totalPositions}{" "}
            <span className="sc-kpi-muted">{t("open", "открыто")}</span>
          </div>
          <div className="kpi-sub">
            {summary.warningCount > 0 ? (
              <span className="warn">
                ⚠ {summary.warningCount} {t("churn watch", "внимание к комиссиям")}
              </span>
            ) : (
              <span className="pos">{t("● All carry healthy", "● Издержки в норме")}</span>
            )}
          </div>
        </div>

        {showSandboxSection && (
          <button
            type="button"
            className="card sc-kpi-card sc-kpi-sandbox sc-kpi-clickable"
            onClick={() => {
              document.getElementById("showcase-sandbox-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
            }}
          >
            <div className="kpi-label">{t("Isolated Sandbox", "Изолированная песочница")}</div>
            <div className="sc-kpi-val warn">
              {expAll.length + (hasAnyFallbackTestnet ? 1 : 0)}{" "}
              <span className="sc-kpi-muted">· 0%</span>
            </div>
            <div className="kpi-sub">
              {t("Zero Autopilot weight · Jump ↓", "0% в Автопилоте · Перейти ↓")}
            </div>
          </button>
        )}
      </section>

      {/* Main Core Strategy Catalog Table Card */}
      <section className="card sc-table-card">
        <div className="sc-toolbar">
          <div className="sc-toolbar-left">
            <div className="segmented" role="group" aria-label={t("Filter strategy vaults", "Фильтр стратегий")}>
              {catalogGroups.map((grp) => {
                const count = groupCounts[grp.id] ?? 0;
                if (grp.id !== "all" && count === 0) return null;
                return (
                  <button
                    key={grp.id}
                    type="button"
                    className={`btn btn-sm ${groupFilter === grp.id ? "tab-active" : ""}`}
                    aria-pressed={groupFilter === grp.id}
                    onClick={() => setGroupFilter(grp.id)}
                  >
                    {lang === "ru" ? grp.ru : grp.en}
                    <span className="sc-pill-count">{count}</span>
                  </button>
                );
              })}
            </div>

            <div className="sc-quick-filters">
              <button
                type="button"
                className={`btn btn-sm ${allocatedOnly ? "tab-active" : ""}`}
                aria-pressed={allocatedOnly}
                onClick={() => setAllocatedOnly((v) => !v)}
              >
                {t("Allocated >0%", "В Автопилоте >0%")}
              </button>
              <button
                type="button"
                className={`btn btn-sm ${activePosOnly ? "tab-active" : ""}`}
                aria-pressed={activePosOnly}
                onClick={() => setActivePosOnly((v) => !v)}
              >
                {t("With Positions", "С позициями")}
              </button>
            </div>
          </div>

          <div className="sc-toolbar-sub">
            <span className="section-sub">
              {t(
                `Showing ${visibleCore.length} of ${coreAll.length} core strategies & reserves · Click any row to expand plain-language mechanics & live risk axes`,
                `Показано ${visibleCore.length} из ${coreAll.length} рабочих стратегий и резервов · Нажмите на любую строку, чтобы раскрыть механику и метрики`,
              )}
            </span>
            <div className="sc-toolbar-right">
              <input
                type="search"
                className="input sc-search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder={t("Filter by strategy or edge…", "Поиск по стратегии или механике…")}
                aria-label={t("Search strategy catalog", "Поиск по каталогу стратегий")}
              />
              {sortKey !== "smart" && (
                <span className="badge badge-cyan">
                  {t("Sorted:", "Сорт.:")} {lang === "ru" ? SORT_LABELS[sortKey].ru : SORT_LABELS[sortKey].en} (
                  {sortDir === "asc" ? "▲" : "▼"})
                </span>
              )}
              {expandedCount > 0 && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setExpandedIds({})}
                >
                  {t("Collapse all", "Свернуть все")}
                </button>
              )}
              {hasActiveFilters && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setGroupFilter("all");
                    setSearchQuery("");
                    setAllocatedOnly(false);
                    setActivePosOnly(false);
                    setSortKey("smart");
                    setSortDir("desc");
                  }}
                >
                  {t("Reset", "Сброс")}
                </button>
              )}
            </div>
          </div>

        </div>

        <div className="table-wrap sc-table-wrap">
          <table className="sc-table" data-testid="strategy-catalog-table">
            {renderTableHead()}
            <tbody>
              {visibleCore.map((row) => renderStrategyRow(row))}
              {visibleCore.length === 0 && (
                <tr>
                  <td colSpan={colCount} className="sc-empty-cell">
                    {t(
                      "No active strategies match your current filters.",
                      "По выбранным фильтрам активных стратегий не найдено.",
                    )}
                  </td>
                </tr>
              )}
            </tbody>
            {visibleCore.length > 0 && (
              <tfoot>
                <tr className="sc-footer-row">
                  <td className="sc-footer-summary-cell">
                    <strong>
                      {t("Summary", "Итого")} ({visibleCore.length})
                    </strong>
                    <div className="sc-sub-mono muted">
                      {t("Core sleeves only (excludes 0% Sandbox)", "Только рабочие (без 0% Песочницы)")}
                    </div>
                  </td>
                  <td className="num">
                    {visibleFooter.hasChildren && visibleFooter.visibleWeightSum > 0 ? (
                      <>
                        <strong>{fx(visibleFooter.visibleWeightSum, 1, "%")}</strong>
                        <div className="sc-sub-mono">{fmtUsd(visibleFooter.visibleAllocSum, 0)}</div>
                      </>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                  <td className="num">
                    {visibleFooter.hasMaster && summary.fundEquityUsd !== null ? (
                      <>
                        <strong>{fmtUsd(summary.fundEquityUsd, 0)}</strong>
                        <div className="sc-sub-mono muted">{t("Fund NAV", "NAV фонда")}</div>
                      </>
                    ) : visibleFooter.visibleStandaloneEquity > 0 ? (
                      <>
                        <strong>{fmtUsd(visibleFooter.visibleStandaloneEquity, 0)}</strong>
                        <div className="sc-sub-mono muted">{t("Sum accounts", "Сумма счетов")}</div>
                      </>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                  <td className="num">
                    {visibleFooter.hasMaster && summary.fundAprPct !== null ? (
                      <strong className={signCls(summary.fundAprPct, 1)}>{fmtPct(summary.fundAprPct, 1)}</strong>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                  <td className="sc-col-spark" />
                  <td className="num">
                    {visibleFooter.avgReadiness !== null ? (
                      <>
                        <strong>{Math.round(visibleFooter.avgReadiness)}/100</strong>
                        <div className="sc-sub-mono muted">{t("avg ready", "ср. готовн.")}</div>
                      </>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                  <td className="num">
                    <strong>{visibleFooter.hasMaster ? summary.totalPositions : visibleFooter.visiblePosSum}</strong>
                    <div className="sc-sub-mono muted">{t("active pos", "откр. поз.")}</div>
                  </td>
                  {proMode && <td className="num muted">—</td>}
                  {proMode && <td className="num muted">—</td>}
                  <td colSpan={2} className="num muted" style={{ fontSize: 11.5 }}>
                    {proMode ? t("PRO mode active", "Режим PRO") : t("Switch to PRO for Sharpe & Δ", "Включите PRO для Sharpe и Δ")}
                  </td>
                </tr>
              </tfoot>
            )}
          </table>
        </div>
      </section>

      </>}
      {/* Isolated Experiments & R&D Sandbox Table Section */}
      {showSandboxSection && (
        <section
          id="showcase-sandbox-section"
          className="card sc-table-card sc-sandbox-card"
          data-testid="showcase-experiments-section"
        >
          <div className="section-header" style={{ marginBottom: 10 }}>
            <div>
              <strong style={{ fontSize: 15 }}>
                🧪 {t("Experiments & R&D Sandbox", "Эксперименты и Песочница")}
              </strong>
              <div className="section-sub">
                {t(
                  "Observation models, live Testnet ALO execution & MM queue sleeves · Strictly isolated at 0% Capital Autopilot weight",
                  "Наблюдательные модели, боевой полигон Testnet ALO и симуляция очереди MM · Строго изолированы (0% вес в Автопилоте капитала)",
                )}
              </div>
            </div>
            <span className="badge badge-warn">
              {t("0% Autopilot Weight · Sandbox", "0% в Автопилоте · Песочница")}
            </span>
          </div>

          <div className="table-wrap sc-table-wrap">
            <table className="sc-table sc-table-sandbox" data-testid="sandbox-catalog-table">
              {renderTableHead()}
              <tbody>
                {visibleExp.map((row) => renderStrategyRow(row))}

                {showFallbackTestnetRow && (
                  <tr className="sc-row" data-testid="catalog-row-testnet_alo_fallback">
                    <td className="sc-col-strategy">
                      <div className="sc-strat-cell">
                        <span className="sc-expand-spacer" aria-hidden="true" />
                        <div className="sc-strat-body">
                          <div className="sc-strat-top">
                            <strong className="sc-strat-name">
                              <span className="sc-cat-dot" style={{ background: GROUP_META.sandbox.color }} aria-hidden="true" />
                              🧪 Testnet ALO &amp; Market Making
                            </strong>
                            <span className="badge sc-cat-pill badge-warn">
                              {lang === "ru" ? GROUP_META.sandbox.shortRu : GROUP_META.sandbox.shortEn}
                            </span>
                          </div>
                          {(() => {
                            const tnGuide = getStrategyGuide("testnet_alo_live");
                            const tag = tnGuide ? (lang === "ru" ? tnGuide.tagline.ru : tnGuide.tagline.en) : "";
                            return tag ? <div className="sc-strat-sub" title={tag}>{tag}</div> : null;
                          })()}
                        </div>
                      </div>
                    </td>
                    <td className="num">
                      <span className="muted">0.0%</span>
                    </td>
                    <td className="num">
                      <div className="sc-cell-stack">
                        <strong>{fmtUsd(liveTnEquityUsd)}</strong>
                        <span className="sc-sub-mono muted">{t("Testnet eq", "Баланс Testnet")}</span>
                      </div>
                    </td>
                    <td className="num">
                      <div className="sc-cell-stack">
                        <strong className="pos">
                          {fmtPct(data?.attribution?.maker_volume_share_pct, 1, false)}
                        </strong>
                        <span className="sc-sub-mono muted">{t("Maker share", "Доля мейкера")}</span>
                      </div>
                    </td>
                    <td className="sc-col-spark">
                      <span className="muted mono">—</span>
                    </td>
                    <td className="num muted">—</td>
                    <td className="num">
                      <strong>{String(data?.attribution?.total_fills ?? 0)}</strong>{" "}
                      <span className="muted" style={{ fontSize: 11.5 }}>{t("fills", "сделок")}</span>
                    </td>
                    {proMode && <td className="num muted">—</td>}
                    {proMode && <td className="num muted">—</td>}
                    <td>
                      <span className="badge badge-warn">⚡ Testnet Live</span>
                    </td>
                    <td className="sc-col-actions">
                      <div className="sc-actions">
                        <button
                          type="button"
                          className="btn sc-btn-xs"
                          onClick={() => onNavigateLab?.()}
                        >
                          {t("Execution Log →", "Журнал ордеров →")}
                        </button>
                      </div>
                    </td>
                  </tr>
                )}

                {visibleExp.length === 0 && !showFallbackTestnetRow && (
                  <tr>
                    <td colSpan={colCount} className="sc-empty-cell">
                      {t("No sandbox strategies match your filter.", "В песочнице нет стратегий по этому фильтру.")}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
