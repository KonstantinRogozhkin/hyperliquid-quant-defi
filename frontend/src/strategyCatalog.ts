/**
 * Pure data model and helpers for the strategy catalog (`/strategies`), showcase, metrics table,
 * and strategy detail pages. Extracted from `StrategyCatalogTable.tsx` and `StrategyShowcase.tsx`
 * so those components stay well within their size ratchet baselines.
 */

import { fmtDuration, num } from "./helpers";
import { getStrategyGuide, type StrategyGuide, type StrategyGuideGroup } from "./strategyGuides";
import type {
  AlphaPaperState,
  AnalyticsCurve,
  AnalyticsPayload,
  AutopilotSleeveRow,
  LeaderboardRow,
  OverviewPayload,
  PaybackChurnRow,
  PaybackClosedSummaryRow,
  PaybackStrategyRow,
  StrategyLeverageRow,
} from "./types";

const DAY_MS = 86_400_000;

export const SHORT_HISTORY_DAYS = 30;

export type RiskLevel = "low" | "medium" | "high" | "unrated";
export type DisplayAprKind = "realized" | "rate" | "forecast" | null;

const EXPERIMENTAL_CANONICAL_IDS = new Set([
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);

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
  hasLeveragedReserve: boolean;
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
  realizedAprPct: number | null;
  forecastAprPct: number | null;
  displayAprPct: number | null;
  displayAprKind: DisplayAprKind;
  /** Mirrored to `displayAprPct` so existing sorts/callers stay consistent. */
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
  isShortHistory: boolean;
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

function countPositionContainer(pos: unknown): number | null {
  if (Array.isArray(pos)) return pos.length;
  if (pos && typeof pos === "object") return Object.keys(pos as Record<string, unknown>).length;
  return null;
}

function countSleeveStatePositions(state: AlphaPaperState | Record<string, unknown> | null | undefined): number | null {
  if (!state || typeof state !== "object") return null;
  const s = state as Record<string, unknown>;
  const explicit = num(s.open_positions_count);
  if (explicit !== null) return Math.round(explicit);
  const primary = countPositionContainer(s.positions);
  const settlement = countPositionContainer(s.settlement_positions);
  if (primary === null && settlement === null) return null;
  return (primary ?? 0) + (settlement ?? 0);
}

export function countOverviewPositions(data: OverviewPayload | null, id: string): number | null {
  if (!data) return null;
  if (id === "crisis_cta") {
    const assets = data.autopilot?.cta_state?.assets;
    if (!assets || typeof assets !== "object") return null;
    let active = 0;
    for (const raw of Object.values(assets)) {
      if (!raw || typeof raw !== "object") continue;
      const rec = raw as unknown as Record<string, unknown>;
      const w = num(rec.weight ?? rec.position_weight);
      if (w !== null && Math.abs(w) >= 1e-4) active += 1;
    }
    return active;
  }
  const map: Record<string, AlphaPaperState | Record<string, unknown> | null | undefined> = {
    xs_funding_shock_paper: data.xs_funding_shock_paper,
    xs_clv_pressure_paper: data.xs_clv_pressure_paper,
    xs_funding_vr_paper: data.xs_funding_vr_paper,
    xsec_alpha_paper: data.xsec_alpha_paper,
    xs_session_vol_paper: data.xs_session_vol_paper,
    micro_alpha_paper: data.micro_alpha_paper,
    boros_paper: data.boros_paper,
    listing_short_paper: data.listing_short_paper,
    promoted_alpha_pool_paper: data.promoted_alpha_pool_paper,
  };
  if (!(id in map)) return null;
  return countSleeveStatePositions(map[id]);
}

function resolveReserveAprPct(
  id: string,
  data: OverviewPayload | null,
  analytics: AnalyticsPayload | null,
  autopilotPayback: PaybackStrategyRow | undefined,
): number | null {
  const rt = data?.autopilot?.risk_telemetry;
  if (id === "hyperevm_yield_stack") {
    return (
      num(data?.autopilot?.yield_stack_apr_pct) ??
      num(rt?.yield_stack_apr_pct) ??
      num(rt?.expected_apr_breakdown?.hyperevm_yield_stack?.expected_apr_pct)
    );
  }
  if (id === "tier0_lending_reserve") {
    return (
      num(rt?.tier0_lending_apr_pct) ??
      num(autopilotPayback?.reference_tier0_apr_pct) ??
      num(rt?.expected_apr_breakdown?.tier0_lending_reserve?.expected_apr_pct) ??
      num(analytics?.tier0_benchmark?.avg_tier0_apr_pct)
    );
  }
  if (id === "hlp_savings_reserve") {
    return (
      num(rt?.hlp_reserve_apr_pct) ??
      num(data?.yield_stack?.inputs?.hlp_apr_pct) ??
      num(data?.frontier_history?.hlp_apr_pct)
    );
  }
  return null;
}

function detectLeveragedReserve(
  id: string,
  allocated: boolean,
  data: OverviewPayload | null,
): boolean {
  if (id !== "hyperevm_yield_stack") return false;
  const lots = data?.autopilot?.yield_stack_held_lots;
  if (lots && typeof lots === "object" && Object.keys(lots).length > 0) {
    return Object.values(lots).some((lot) => {
      if (!lot || typeof lot !== "object") return false;
      return /loop/i.test(String(lot.instrument ?? "")) || num(lot.borrow_apr_pct) !== null;
    });
  }
  return allocated;
}

/**
 * Plain risk tier derived strictly from measured max net drawdown (%).
 * Returns `null` for paper-only sandbox strategies and `"unrated"` whenever drawdown history is absent
 * (never defaults reserves or the master fund to `"low"`).
 */
export function strategyRisk(item: CatalogStrategyItem): RiskLevel | null {
  if (item.isExperimental) return null;
  const dd = item.maxDdPct === null ? null : Math.abs(item.maxDdPct);
  if (dd !== null) return dd < 2 ? "low" : dd < 6 ? "medium" : "high";
  return "unrated";
}

/** Last 30 days of the strategy's NAV curve (dated when available) and its % change over that window. */
export function trailing30d(item: CatalogStrategyItem): { values: number[]; changePct: number | null } {
  const curve = item.curve;
  let values = item.sparkPoints;
  if (curve && curve.dates.length === curve.net_shares.length && curve.dates.length >= 2) {
    const end = Date.parse(`${curve.dates[curve.dates.length - 1]}T00:00:00Z`);
    const dated = curve.dates
      .map((d, i) => ({ ts: Date.parse(`${d}T00:00:00Z`), v: curve.net_shares[i] }))
      .filter((p) => Number.isFinite(p.ts) && p.ts >= end - 30 * DAY_MS && typeof p.v === "number" && p.v > 0);
    if (dated.length >= 2) values = dated.map((p) => p.v);
  } else {
    values = values.slice(-30);
  }
  const first = values[0];
  const last = values[values.length - 1];
  return { values, changePct: values.length >= 2 && first > 0 ? (last / first - 1) * 100 : null };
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

  const autopilotPayback = paybackById.get("autopilot");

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
    const hasLeveragedReserve = detectLeveragedReserve(id, allocated, data);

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

    // Unified APR model: prefer realized APY (matching StrategyPage), keep live reserve rate & forecast pace separate.
    const realizedAprPct = isReserve
      ? null
      : isMaster
        ? (num(lb?.net_apy?.all_time) ?? num(payback?.observed_net_apr_pct))
        : num(lb?.net_apy?.all_time);
    const forecastAprPct = isReserve
      ? resolveReserveAprPct(id, data, analytics, autopilotPayback)
      : num(payback?.current_net_apr_pct);

    let displayAprPct: number | null = null;
    let displayAprKind: DisplayAprKind = null;
    if (realizedAprPct !== null) {
      displayAprPct = realizedAprPct;
      displayAprKind = "realized";
    } else if (isReserve && forecastAprPct !== null) {
      displayAprPct = forecastAprPct;
      displayAprKind = "rate";
    } else if (forecastAprPct !== null) {
      displayAprPct = forecastAprPct;
      displayAprKind = "forecast";
    }

    const targetAprPct = num(payback?.target_working_apr_pct);
    const dailyCarryUsd = num(payback?.net_carry_per_day_usd);
    const tickPnlUsd = sleeve ? num(sleeve.tick_pnl_usd) : null;

    const maxDdPct = num(lb?.max_dd_net_pct);
    const currentDdPct = num(lb?.current_dd_net_pct);
    const readinessScore = num(lb?.readiness?.score_pct);
    const readinessTier = lb?.readiness?.tier ?? null;

    const overviewPosCount = countOverviewPositions(data, id);
    const openPositionsCount =
      payback !== undefined
        ? payback.open_positions_count
        : overviewPosCount !== null
          ? overviewPosCount
          : openPosCountById.has(id)
            ? (openPosCountById.get(id) ?? 0)
            : null;
    const paybackPct = payback ? num(payback.fees_recovered_pct) : null;
    const rawPaybackPct = payback ? num(payback.raw_fees_recovered_pct) : null;

    const sharpeNet = num(lb?.sharpe_net);
    const positiveDaysPct = num(lb?.positive_days_net_pct ?? lb?.positive_days_pct);
    const daysTracked = num(lb?.days_tracked ?? payback?.days_observed);
    const isShortHistory = daysTracked !== null && daysTracked < SHORT_HISTORY_DAYS;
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
      hasLeveragedReserve,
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
      realizedAprPct,
      forecastAprPct,
      displayAprPct,
      displayAprKind,
      currentAprPct: displayAprPct,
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
      isShortHistory,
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
