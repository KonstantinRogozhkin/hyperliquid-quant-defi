import { useCallback, useEffect, useMemo, useState } from "react";
import { apiJson } from "../apiClient";
import { FETCH_TIMEOUT_MS, fmtBeta, fmtCostUsd, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { overlayPauseLabel } from "../overlayReason";
import { getStrategyGuideMeta } from "../strategyGuideMeta";
import { sortRowsBySpec, type ColumnAccessor } from "../tableSort";
import type {
  AnalyticsPayload,
  AutopilotAttributionPayload,
  OverviewPayload,
  TradesPayload,
} from "../types";
import { isCtaDeal, isReserveDeal } from "./dealKinds";
import { PnlBoardFooter } from "./PnlBoardFooter";
import { PnlOpenCell } from "./PnlOpenCell";

export type PnlWindow = "24h" | "7d" | "since_deploy" | "itd";
type PnlSortKey =
  | "name"
  | "weight"
  | "itdPnl"
  | "closedCount"
  | "winRate"
  | "realizedPnl"
  | "fees"
  | "openPnl"
  | "avgHold";

const SANDBOX_SLEEVE_IDS = new Set([
  "metamodel_paper",
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "mm_as_sleeve",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);

const RESERVE_SLEEVE_IDS = new Set([
  "hyperevm_yield_stack",
  "tier0_lending_reserve",
  "hlp_savings_reserve",
]);

const ALIAS_TO_CANONICAL: Record<string, string> = {
  spot_perp: "spot_perp_paper",
  cross_dex: "cross_dex_paper",
  cex_dex: "cex_dex_paper",
  hip3: "hip3_paper",
  stat_arb: "stat_arb_paper",
  boros: "boros_paper",
  micro_alpha: "micro_alpha_paper",
  listing_short: "listing_short_paper",
  promoted_alpha_pool: "promoted_alpha_pool_paper",
  metamodel: "metamodel_paper",
  mm_as_sleeve: "mm_paper_queue",
};

const ROW_COLORS = [
  "#38bdf8",
  "#10b981",
  "#a855f7",
  "#f59e0b",
  "#ec4899",
  "#22d3ee",
  "#6366f1",
  "#14b8a6",
  "#f97316",
  "#94a3b8",
];

function canonicalId(raw: string): string {
  const clean = raw.trim();
  return ALIAS_TO_CANONICAL[clean] ?? clean;
}

function sleeveDisplayName(id: string, lang: "en" | "ru"): string {
  const guide = getStrategyGuideMeta(id);
  if (guide) {
    const full = lang === "ru" ? guide.title.ru : guide.title.en;
    return full.replace(/\s*\([^)]*\)\s*/g, "").trim();
  }
  const labels: Record<string, { en: string; ru: string }> = {
    hyperevm_yield_stack: { en: "HyperEVM Yield Stack", ru: "HyperEVM Yield Stack" },
    tier0_lending_reserve: { en: "Tier-0 USDC Lending", ru: "Резерв Tier-0 USDC" },
    hlp_savings_reserve: { en: "HLP Vault Reserve", ru: "Резерв HLP Vault" },
    crisis_cta: { en: "Crisis-CTA Hedge", ru: "Защитный Crisis-CTA" },
    xsec_alpha_paper: { en: "XSec RL Ensemble", ru: "XSec RL Ансамбль" },
    xs_funding_shock_paper: { en: "XS Funding Shock", ru: "XS Шок фандинга" },
    xs_session_vol_paper: { en: "XS Session Vol", ru: "XS Сессионная вол." },
    xs_clv_pressure_paper: { en: "XS CLV Pressure", ru: "XS Давление CLV" },
    xs_funding_vr_paper: { en: "XS Funding Vol-Ratio", ru: "XS Фандинг / Вол." },
    listing_short_paper: { en: "Listing Short (Sandbox)", ru: "Шорт листингов" },
    promoted_alpha_pool_paper: { en: "Promoted Alpha Pool (Sandbox)", ru: "Пул альф (Полигон)" },
    legacy_pre_schema_sleeves: { en: "Legacy Pre-Schema", ru: "Архивные сливы" },
  };
  if (labels[id]) return lang === "ru" ? labels[id].ru : labels[id].en;
  return id.replace(/_paper$/, "").replace(/_/g, " ");
}

function sleeveCategory(id: string, fallbackCat?: string): string {
  if (RESERVE_SLEEVE_IDS.has(id)) return id === "hyperevm_yield_stack" ? "Yield" : "Reserve";
  if (id === "crisis_cta") return "CTA";
  if (id.startsWith("xs_") || id === "xsec_alpha_paper") return "XSec";
  if (SANDBOX_SLEEVE_IDS.has(id)) return "Sandbox";
  if (fallbackCat && fallbackCat.trim()) return fallbackCat;
  if (id === "stat_arb_paper" || id === "micro_alpha_paper") return "Alpha";
  return "Carry";
}

function formatExitReasonLabel(raw: string, lang: "en" | "ru"): string {
  const map: Record<string, { en: string; ru: string }> = {
    rebalance: { en: "rebalance", ru: "ребаланс" },
    signal_flip: { en: "signal flip", ru: "смена сигнала" },
    below_exit_threshold: { en: "below hurdle", ru: "ниже порога" },
    stop_loss: { en: "stop loss", ru: "стоп-лосс" },
    take_profit: { en: "take profit", ru: "тейк-профит" },
    mean_reverted: { en: "mean reverted", ru: "возврат к среднему" },
    spread_inverted: { en: "spread inverted", ru: "инверсия спреда" },
    basis_blowout: { en: "basis blowout", ru: "расширение базиса" },
    oracle_divergence: { en: "oracle div", ru: "расхождение оракула" },
    risk_filter: { en: "risk filter", ru: "риск-фильтр" },
    max_hold: { en: "max hold", ru: "макс. удержание" },
    time_stop: { en: "time stop", ru: "тайм-стоп" },
    maturity: { en: "maturity", ru: "экспирация" },
    missing_market: { en: "missing market", ru: "рынок пропал" },
    other: { en: "other", ru: "прочее" },
  };
  const hit = map[raw];
  if (hit) return lang === "ru" ? hit.ru : hit.en;
  return raw.replace(/_/g, " ");
}

interface BoardRow {
  id: string;
  name: string;
  category: string;
  isSandbox: boolean;
  isReserve: boolean;
  hasDetail: boolean;
  detailId: string;
  actualWeightPct: number;
  targetWeightPct: number;
  allocationUsd: number;
  fundItdPnlUsd: number | null;
  closedCount: number;
  sampledClosedCount: number;
  wins: number;
  winRatePct: number | null;
  realizedNetPnlUsd: number | null;
  fundingPnlUsd: number | null;
  feesUsd: number | null;
  openCount: number;
  /** Mark-to-market of what is open now; the part partial closes already booked is in `openTrimmedUsd`. */
  openNetPnlUsd: number | null;
  openTrimmedUsd: number;
  avgHoldHours: number | null;
}

const SORT_SPEC: Record<PnlSortKey, ColumnAccessor<BoardRow>> = {
  name: (r) => r.name,
  weight: { value: (r) => r.actualWeightPct, tie: (r) => r.targetWeightPct },
  itdPnl: (r) => r.fundItdPnlUsd,
  closedCount: (r) => r.closedCount,
  winRate: (r) => r.winRatePct,
  realizedPnl: (r) => r.realizedNetPnlUsd,
  fees: (r) => r.feesUsd,
  openPnl: (r) => r.openNetPnlUsd,
  avgHold: (r) => r.avgHoldHours,
};

interface HighlightTrade {
  strategyId: string;
  strategyName: string;
  symbol: string;
  netPnlUsd: number;
  exitReason: string;
}

export function LivePnlBoard({
  data,
  analytics,
  proMode,
  compact = false,
  onOpenStrategy,
  onNavigateFundPnl,
}: {
  data: OverviewPayload | null;
  analytics?: AnalyticsPayload | null;
  proMode: boolean;
  compact?: boolean;
  onOpenStrategy?: (strategyId: string) => void;
  onNavigateFundPnl?: () => void;
}) {
  const { lang, t } = useLang();
  const [win, setWin] = useState<PnlWindow>("24h");
  const [showAllRows, setShowAllRows] = useState<boolean>(false);
  const [sortKey, setSortKey] = useState<PnlSortKey>("weight");
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [refreshTick, setRefreshTick] = useState<number>(0);

  // Each answer keeps the window it was asked for: figures of another window are never shown under this one.
  const [attributionRes, setAttributionRes] = useState<{ win: PnlWindow; body: AutopilotAttributionPayload } | null>(null);
  const [closedRes, setClosedRes] = useState<{ win: PnlWindow; body: TradesPayload } | null>(null);
  const [openTrades, setOpenTrades] = useState<TradesPayload | null>(null);
  const [fetching, setFetching] = useState<boolean>(false);
  const [refreshError, setRefreshError] = useState<boolean>(false);

  const overviewStamp = data?.generated_at_utc ?? "";

  useEffect(() => {
    let cleanedUp = false;
    const controllers: AbortController[] = [];
    const timers: number[] = [];
    setFetching(true);

    async function fetchJsonSafe<T>(url: string): Promise<T | null> {
      const ctrl = new AbortController();
      controllers.push(ctrl);
      const tId = window.setTimeout(() => ctrl.abort(), FETCH_TIMEOUT_MS);
      timers.push(tId);
      try {
        return await apiJson<T>(url, { signal: ctrl.signal });
      } catch {
        return null;
      } finally {
        window.clearTimeout(tId);
      }
    }

    void Promise.all([
      fetchJsonSafe<AutopilotAttributionPayload>(`/api/v1/autopilot/attribution?window=${encodeURIComponent(win)}`),
      fetchJsonSafe<TradesPayload>(`/api/v1/trades?status=closed&window=${encodeURIComponent(win)}&limit=500`),
      fetchJsonSafe<TradesPayload>("/api/v1/trades?status=open&limit=500"),
    ]).then(([att, trC, trO]) => {
      if (cleanedUp) return;
      if (att !== null) setAttributionRes({ win, body: att });
      if (trC !== null) setClosedRes({ win, body: trC });
      if (trO !== null) setOpenTrades(trO);
      setRefreshError(att === null || trC === null || trO === null);
      setFetching(false);
    });

    return () => {
      cleanedUp = true;
      for (const tId of timers) window.clearTimeout(tId);
      for (const ctrl of controllers) ctrl.abort();
    };
  }, [win, overviewStamp, refreshTick]);

  const toggleSort = useCallback((nextKey: PnlSortKey) => {
    setSortKey((prev) => {
      if (prev === nextKey) {
        setSortDir((d) => (d === "desc" ? "asc" : "desc"));
        return prev;
      }
      setSortDir(nextKey === "name" ? "asc" : "desc");
      return nextKey;
    });
  }, []);

  const attribution = attributionRes?.body ?? null; // since-inception figures and look-through, the same in every window
  const windowAttribution = attributionRes?.win === win ? attribution : null;
  const closedTrades = closedRes?.win === win ? closedRes.body : null;

  const apState = data?.autopilot ?? null;
  const apRt = (apState?.risk_telemetry ?? {}) as Record<string, unknown>;
  const paObj =
    apRt.portable_alpha && typeof apRt.portable_alpha === "object"
      ? (apRt.portable_alpha as Record<string, unknown>)
      : null;
  const lookthrough = attribution?.lookthrough ?? null;

  const apEquity = num(apState?.net_equity_usd) ?? num(apState?.gross_equity_usd);
  const apStart = num(apState?.starting_capital_usd) ?? 250_000;
  const apItdPnl =
    num(attribution?.master_net_pnl_itd_usd) ??
    (apEquity !== null ? apEquity - apStart : null);
  const apWindowPnl = num(windowAttribution?.window_pnl_usd) ?? (win === "itd" ? apItdPnl : null);
  const apWindowPct =
    apWindowPnl !== null && apEquity !== null && apEquity > 0
      ? (apWindowPnl / Math.max(apEquity - apWindowPnl, 1)) * 100
      : null;

  const { rows, totals, topWinners, topLosers, exitReasons, closedTruncated } = useMemo(() => {
    const map = new Map<string, BoardRow>();

    const ensureRow = (rawId: string, fallbackCat?: string): BoardRow => {
      const id = canonicalId(rawId);
      const existing = map.get(id);
      if (existing) return existing;
      const guide = getStrategyGuideMeta(id);
      const created: BoardRow = {
        id,
        name: sleeveDisplayName(id, lang),
        category: sleeveCategory(id, fallbackCat),
        isSandbox: SANDBOX_SLEEVE_IDS.has(id),
        isReserve: RESERVE_SLEEVE_IDS.has(id),
        hasDetail: Boolean(guide?.hasDetailModal),
        detailId: guide?.id ?? id,
        actualWeightPct: 0,
        targetWeightPct: 0,
        allocationUsd: 0,
        fundItdPnlUsd: null,
        closedCount: 0,
        sampledClosedCount: 0,
        wins: 0,
        winRatePct: null,
        realizedNetPnlUsd: null,
        fundingPnlUsd: null,
        feesUsd: null,
        openCount: 0,
        openNetPnlUsd: null,
        openTrimmedUsd: 0,
        avgHoldHours: null,
      };
      map.set(id, created);
      return created;
    };

    // 1. Seed from Autopilot overview sleeves (weights + USD allocation)
    for (const sl of apState?.sleeves ?? []) {
      if (!sl?.name) continue;
      const r = ensureRow(sl.name, sl.category);
      r.actualWeightPct = num(sl.actual_weight_pct) ?? r.actualWeightPct;
      r.targetWeightPct = num(sl.target_weight_pct) ?? r.targetWeightPct;
      r.allocationUsd = num(sl.allocation_usd) ?? r.allocationUsd;
    }

    // 2. Enrich with Autopilot attribution sleeves (ITD fund contribution)
    for (const sl of attribution?.sleeves ?? []) {
      const rawName = String(sl.sleeve ?? sl.name ?? "").trim();
      if (!rawName || rawName === "legacy_pre_schema_sleeves") continue;
      const r = ensureRow(rawName);
      const aw = num(sl.actual_weight_pct);
      const tw = num(sl.target_weight_pct);
      const itd = num(sl.pnl_itd_usd ?? sl.pnl_usd);
      if (aw !== null) r.actualWeightPct = aw;
      if (tw !== null) r.targetWeightPct = tw;
      if (itd !== null) r.fundItdPnlUsd = itd;
    }

    // 3. Aggregate closed trades in selected window
    const cRows = closedTrades?.trades ?? [];
    const cSummary = closedTrades?.summary_by_strategy ?? {};
    const holdAcc = new Map<string, { sum: number; n: number }>();
    const highlightCandidates: HighlightTrade[] = [];

    for (const tr of cRows) {
      const sid = String(tr.strategy_id ?? "").trim();
      if (!sid) continue;
      const r = ensureRow(sid);
      const net = num(tr.net_pnl_usd);
      const fund = num(tr.funding_pnl_usd);
      const fee = num(tr.round_trip_cost_usd) ?? num(tr.cost_usd);
      const hold = num(tr.hold_hours) ?? num(tr.hours_held);
      const reason = String(tr.exit_reason ?? "other").trim() || "other";

      r.sampledClosedCount += 1;
      if (net !== null) {
        if (net > 0) r.wins += 1;
        r.realizedNetPnlUsd = (r.realizedNetPnlUsd ?? 0) + net;
        highlightCandidates.push({
          strategyId: r.id,
          strategyName: r.name,
          symbol: String(tr.symbol ?? "?"),
          netPnlUsd: net,
          exitReason: reason,
        });
      }
      if (fund !== null) r.fundingPnlUsd = (r.fundingPnlUsd ?? 0) + fund;
      if (fee !== null) r.feesUsd = (r.feesUsd ?? 0) + fee;
      if (hold !== null && hold >= 0) {
        const cur = holdAcc.get(r.id) ?? { sum: 0, n: 0 };
        cur.sum += hold;
        cur.n += 1;
        holdAcc.set(r.id, cur);
      }
    }

    for (const r of map.values()) {
      r.closedCount = r.sampledClosedCount;
      const hc = holdAcc.get(r.id);
      if (hc && hc.n > 0) r.avgHoldHours = hc.sum / hc.n;
      if (r.sampledClosedCount > 0) {
        r.winRatePct = (r.wins / r.sampledClosedCount) * 100;
      }
    }

    // Reconcile against full server-side summary_by_strategy when trades list was capped
    for (const [sid, sumRow] of Object.entries(cSummary)) {
      if (!sumRow) continue;
      const r = ensureRow(sid);
      if (sumRow.closed_count > r.closedCount) {
        r.closedCount = sumRow.closed_count;
        r.realizedNetPnlUsd = num(sumRow.realized_net_pnl_usd) ?? r.realizedNetPnlUsd;
        if (sumRow.avg_hold_hours !== null) r.avgHoldHours = sumRow.avg_hold_hours;
      }
    }

    // 4. Aggregate currently open positions (MTM); fall back to overview payback only when /api/v1/trades is unavailable
    let hasCtaOpenFromTrades = false;
    if (openTrades !== null) {
      for (const tr of openTrades.trades ?? []) {
        const sid = String(tr.strategy_id ?? "").trim();
        if (!sid) continue;
        const r = ensureRow(sid);
        if (r.id === "crisis_cta") hasCtaOpenFromTrades = true;
        r.openCount += 1;
        const net = num(tr.net_pnl_usd);
        const trimmed = num(tr.partial_realized_pnl_usd) ?? 0;
        r.openTrimmedUsd += trimmed;
        if (net !== null) r.openNetPnlUsd = (r.openNetPnlUsd ?? 0) + net - trimmed;
      }
    } else if (data?.payback?.open_positions?.length) {
      for (const pos of data.payback.open_positions) {
        if (isReserveDeal(pos) || isCtaDeal(pos)) continue;
        const sid = String(pos.strategy_id ?? "").trim();
        if (!sid || sid === "autopilot") continue;
        const r = ensureRow(sid);
        r.openCount += 1;
        const net = num(pos.net_pnl_usd);
        if (net !== null) r.openNetPnlUsd = (r.openNetPnlUsd ?? 0) + net;
      }
    }

    // Merge active Crisis-CTA legs from payback.open_positions (build_trades_payload excludes CTA)
    if (!hasCtaOpenFromTrades && data?.payback?.open_positions?.length) {
      for (const pos of data.payback.open_positions) {
        if (!isCtaDeal(pos)) continue;
        const r = ensureRow("crisis_cta", "CTA");
        // Only the number of legs: the fund books the P&L of the whole sleeve, and the API sends 0 for a leg.
        // Without an amount the cell shows a dash.
        r.openCount += 1;
      }
    }

    const allRows = Array.from(map.values());
    const visible = showAllRows
      ? allRows
      : allRows.filter((r) => {
          const allocated = r.actualWeightPct >= 0.05 || r.targetWeightPct >= 0.05 || r.allocationUsd >= 10;
          if (r.isSandbox && !allocated) return false;
          return allocated || r.closedCount > 0 || r.openCount > 0;
        });

    // Rows without a figure go last in either direction; equal ones keep the weight order.
    visible.sort((a, b) => b.actualWeightPct - a.actualWeightPct || a.name.localeCompare(b.name));
    const sorted = sortRowsBySpec(visible, { key: sortKey, dir: sortDir }, SORT_SPEC, lang);

    // Totals across visible rows
    let totActW = 0;
    let totTgtW = 0;
    let totAlloc = 0;
    let totItd = 0;
    let hasItd = false;
    let totClosed = 0;
    let totSampledClosed = 0;
    let totWins = 0;
    let totRealized = 0;
    let hasRealized = false;
    let totFund = 0;
    let hasFund = false;
    let totFees = 0;
    let hasFees = false;
    let totOpen = 0;
    let totOpenPnl = 0;
    let totTrimmed = 0;
    let hasOpenPnl = false;
    let totHoldSum = 0;
    let totHoldN = 0;

    for (const r of visible) {
      totActW += r.actualWeightPct;
      totTgtW += r.targetWeightPct;
      totAlloc += r.allocationUsd;
      if (r.fundItdPnlUsd !== null) {
        totItd += r.fundItdPnlUsd;
        hasItd = true;
      }
      totClosed += r.closedCount;
      totSampledClosed += r.sampledClosedCount;
      totWins += r.wins;
      if (r.realizedNetPnlUsd !== null) {
        totRealized += r.realizedNetPnlUsd;
        hasRealized = true;
      }
      if (r.fundingPnlUsd !== null) {
        totFund += r.fundingPnlUsd;
        hasFund = true;
      }
      if (r.feesUsd !== null) {
        totFees += r.feesUsd;
        hasFees = true;
      }
      totOpen += r.openCount;
      totTrimmed += r.openTrimmedUsd;
      if (r.openNetPnlUsd !== null) {
        totOpenPnl += r.openNetPnlUsd;
        hasOpenPnl = true;
      }
      if (r.avgHoldHours !== null && r.closedCount > 0) {
        totHoldSum += r.avgHoldHours * r.closedCount;
        totHoldN += r.closedCount;
      }
    }

    const visibleIds = new Set(visible.map((r) => r.id));
    const visibleHighlights = highlightCandidates.filter((x) => visibleIds.has(x.strategyId));
    const visibleExitCounts = new Map<string, number>();
    for (const tr of cRows) {
      const sid = String(tr.strategy_id ?? "").trim();
      if (!sid || !visibleIds.has(canonicalId(sid))) continue;
      const reason = String(tr.exit_reason ?? "other").trim() || "other";
      visibleExitCounts.set(reason, (visibleExitCounts.get(reason) ?? 0) + 1);
    }

    const winners = [...visibleHighlights]
      .filter((x) => x.netPnlUsd > 0)
      .sort((a, b) => b.netPnlUsd - a.netPnlUsd)
      .slice(0, 3);
    const losers = [...visibleHighlights]
      .filter((x) => x.netPnlUsd < 0)
      .sort((a, b) => a.netPnlUsd - b.netPnlUsd)
      .slice(0, 3);
    const reasons = Array.from(visibleExitCounts.entries()).sort((a, b) => b[1] - a[1]);

    const truncated =
      closedTrades !== null &&
      typeof closedTrades.total_available === "number" &&
      closedTrades.total_available > (closedTrades.trades?.length ?? 0);

    return {
      rows: sorted,
      totals: {
        actualWeightPct: totActW,
        targetWeightPct: totTgtW,
        allocationUsd: totAlloc,
        fundItdPnlUsd: hasItd ? totItd : null,
        closedCount: closedTrades === null ? null : totClosed,
        sampledClosedCount: totSampledClosed,
        wins: totWins,
        winRatePct: totSampledClosed > 0 ? (totWins / totSampledClosed) * 100 : null,
        realizedNetPnlUsd: hasRealized ? totRealized : null,
        fundingPnlUsd: hasFund ? totFund : null,
        feesUsd: hasFees ? totFees : null,
        openCount: totOpen,
        openNetPnlUsd: hasOpenPnl ? totOpenPnl : null,
        openTrimmedUsd: totTrimmed,
        avgHoldHours: totHoldN > 0 ? totHoldSum / totHoldN : null,
      },
      topWinners: winners,
      topLosers: losers,
      exitReasons: reasons,
      closedTruncated: truncated,
    };
  }, [apState, attribution, closedTrades, openTrades, data, showAllRows, sortKey, sortDir, lang]);

  // The lookthrough model includes price assumptions beyond net carry.
  const primaryPb = useMemo(() => {
    const pb = data?.payback;
    if (!pb?.strategies?.length) return null;
    return pb.strategies.find((s) => s.strategy_id === pb.primary_strategy_id) ?? pb.strategies[0];
  }, [data]);
  const carryApr = num(primaryPb?.current_net_apr_pct);
  const expectedApr = carryApr ?? num(lookthrough?.expected_blended_net_apr_pct);
  const netBeta = num(lookthrough?.net_btc_beta);
  const idleCashPct = num(lookthrough?.lookthrough_idle_cash_pct);
  const apLbRow = useMemo(
    () => (analytics?.leaderboard ?? []).find((r) => r.id === "autopilot") ?? null,
    [analytics],
  );
  const maxDdPct = num(apLbRow?.max_dd_net_pct) ?? num(apLbRow?.max_dd_gross_pct);

  const paActive = Boolean(paObj?.active);
  const paWeightPct = num(paObj?.overlay_total_weight_pct);
  const paUsd = num(paObj?.overlay_total_usd);
  const paCumPnl = num(paObj?.cum_overlay_net_pnl_usd);
  const paReason = typeof paObj?.reason === "string" ? paObj.reason : null;
  const paMarginPct = num(paObj?.zero_netting_margin_util_pct);
  const paMmrX = num(paObj?.zero_netting_stressed_mmr_x);

  const rebalCount = Math.max(windowAttribution?.rebalances?.length ?? 0, Object.values(windowAttribution?.rebalance_reasons ?? {}).reduce((a, b) => a + b, 0)); // `rebalances` holds the latest 100 only
  const rebalTurnUsd = num(windowAttribution?.window_turnover_usd);
  const rebalCostUsd = num(windowAttribution?.window_rebalance_cost_usd);

  const winLabel =
    win === "24h"
      ? t("24h", "24ч")
      : win === "7d"
        ? t("7d", "7д")
        : win === "since_deploy"
          ? t("Deploy", "Релиз")
          : "ITD";

  const sortMark = (k: PnlSortKey) =>
    sortKey === k ? (sortDir === "desc" ? " ▼" : " ▲") : "";

  if (!data && !attribution && !closedTrades) return null;

  return (
    <section className="card pnl-board" data-testid="live-pnl-board">
      <div className="section-header pnl-board-head">
        <div>
          <h2 className="section-title">
            {t("Live PnL & Autopilot Status Board", "Живая PnL-таблица и статус Автопилота")}
          </h2>
          <div className="section-sub">
            {t(
              "Autopilot fund weights, ITD attribution, closed trades, funding, fees & live open MTM across all sleeves",
              "Веса Автопилота, вклад ITD, закрытые сделки, фандинг, комиссии и живой MTM по открытым позициям",
            )}
            {apState?.observed_at_utc ? ` · ${t("Last tick", "Тик")}: ${apState.observed_at_utc}` : ""}
          </div>
        </div>

        <div className="controls pnl-board-controls">
          <div
            className="segmented"
            role="group"
            aria-label={t("PnL board time window", "Окно расчёта PnL")}
          >
            {(
              [
                ["24h", t("24h", "24ч")],
                ["7d", t("7d", "7д")],
                ["since_deploy", t("Deploy", "Релиз")],
                ["itd", "ITD"],
              ] as const
            ).map(([wKey, label]) => (
              <button
                key={wKey}
                type="button"
                className={`btn btn-sm ${win === wKey ? "tab-active" : ""}`}
                aria-pressed={win === wKey}
                data-testid={`pnl-win-${wKey}`}
                onClick={() => setWin(wKey)}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className={`btn btn-sm ${showAllRows ? "tab-active" : ""}`}
            aria-pressed={showAllRows}
            data-testid="pnl-toggle-all"
            onClick={() => setShowAllRows((v) => !v)}
          >
            {showAllRows
              ? t("Showing All", "Показаны все")
              : t("Active & Allocated", "Активные")}
          </button>

          {refreshError && <span className="badge badge-warn" data-testid="pnl-refresh-stale" title={t("Last refresh partially failed; showing previous snapshot", "Часть последнего обновления не удалась; показаны предыдущие данные")}>{t("Stale", "Не обновл.")}</span>}
          <button
            type="button"
            className="btn btn-sm"
            disabled={fetching}
            onClick={() => setRefreshTick((n) => n + 1)}
            aria-label={t("Refresh PnL board", "Обновить PnL-таблицу")}
          >
            {fetching ? "…" : "↻"}
          </button>

          {compact && onNavigateFundPnl && (
            <button type="button" className="btn btn-sm" onClick={onNavigateFundPnl}>
              {t("Full Fund View →", "В раздел фонда →")}
            </button>
          )}
        </div>
      </div>

      {/* 6-Tile Autopilot & Trades Status Strip */}
      <div className="pnl-strip" data-testid="live-pnl-strip">
        <div className="pnl-tile">
          <div className="pnl-tile-label">
            {t(`Autopilot P&L (${winLabel})`, `P&L Автопилота (${winLabel})`)}
          </div>
          <div className={`pnl-tile-val mono ${signCls(apWindowPnl)}`}>
            {fmtSignedUsd(apWindowPnl)}
            {apWindowPct !== null && (
              <span className="pnl-tile-pct"> ({fmtPct(apWindowPct, 2)})</span>
            )}
          </div>
          <div className="pnl-tile-sub mono">
            ITD {fmtSignedUsd(apItdPnl)} · {fmtUsd(apEquity, 0)}
          </div>
        </div>

        <div className="pnl-tile">
          <div className="pnl-tile-label">
            {carryApr != null ? t("Net carry APR", "Чистый кэрри APR") : t("Model APR", "Модельный APR")}
          </div>
          <div className={`pnl-tile-val mono ${signCls(expectedApr)}`}>
            {expectedApr !== null ? fmtPct(expectedApr, 2) : "—"}
          </div>
          <div className="pnl-tile-sub mono">
            {idleCashPct !== null
              ? `${t("Idle", "Кэш")} ${fx(idleCashPct, 2, "%")}`
              : t("Lookthrough", "Сквозной расчёт")}
            {maxDdPct !== null ? ` · DD ${fx(maxDdPct, 2, "%")}` : ""}
          </div>
        </div>

        <div className="pnl-tile">
          <div className="pnl-tile-label">Portable Alpha Overlay</div>
          <div className="pnl-tile-val mono">
            {paActive ? (
              <span className="pos">
                {fx(paWeightPct, 1, "%")}{" "}
                <span className="pnl-tile-pct muted">({fmtUsd(paUsd, 0)})</span>
              </span>
            ) : (
              <span className={paReason === "disabled" ? "muted" : "warn"}>{overlayPauseLabel(paReason, lang)}</span>
            )}
          </div>
          <div className="pnl-tile-sub mono">
            {paCumPnl !== null ? `P&L ${fmtSignedUsd(paCumPnl)}` : "—"}
            {paMmrX !== null ? ` · MMR ${fx(paMmrX, 1, "x")}` : ""}
          </div>
        </div>

        <div className="pnl-tile">
          <div className="pnl-tile-label">
            {t("Neutrality & Margin", "Нейтральность и маржа")}
          </div>
          <div className="pnl-tile-val mono">
            <span className={netBeta !== null && Math.abs(netBeta) > 0.05 ? "warn" : "pos"}>
              β {netBeta !== null ? fmtBeta(netBeta) : "—"}
            </span>
          </div>
          <div className="pnl-tile-sub mono">
            {paMarginPct !== null
              ? `${t("0%-Net Margin", "Маржа 0%-net")}: ${fx(paMarginPct, 1, "%")}`
              : t("Delta-neutral target", "Дельта-нейтральность")}
          </div>
        </div>

        <div className="pnl-tile">
          <div className="pnl-tile-label">
            {t(`Closed Trades (${winLabel})`, `Закрытые сделки (${winLabel})`)}
          </div>
          <div className={`pnl-tile-val mono ${signCls(totals.realizedNetPnlUsd)}`}>
            {totals.closedCount ?? "—"}
            {totals.closedCount !== null && <span className="pnl-tile-pct"> ({fmtSignedUsd(totals.realizedNetPnlUsd)})</span>}
          </div>
          <div className="pnl-tile-sub mono">
            {totals.winRatePct !== null
              ? `Win ${fx(totals.winRatePct, 1, "%")} (${totals.wins}/${totals.sampledClosedCount})`
              : totals.closedCount !== null
                ? t("No closed trades", "Нет закрытых")
                : fetching ? t("Loading…", "Загрузка…") : t("No data for this window", "Нет данных за это окно")}
            {totals.feesUsd !== null ? ` · ${t("Fees", "Ком.")} ${fmtUsd(totals.feesUsd)}` : ""}
          </div>
        </div>

        <div className="pnl-tile">
          <div className="pnl-tile-label">
            {t("Open Positions (Live MTM)", "Открытые позиции (MTM)")}
          </div>
          <div className={`pnl-tile-val mono ${signCls(totals.openNetPnlUsd)}`}>
            {totals.openCount}{" "}
            <span className="pnl-tile-pct">
              ({fmtSignedUsd(totals.openNetPnlUsd)})
            </span>
          </div>
          {fmtSignedUsd(totals.openTrimmedUsd) !== "$0" && (
            <div className="pnl-tile-sub pnl-tile-sub-wrap mono" title={t("Already booked by partial closes of these positions, not open P&L", "Уже зафиксировано частичными закрытиями этих позиций, это не открытый P&L")}>
              {t("Partial closes", "Част. закрытия")}: {fmtSignedUsd(totals.openTrimmedUsd)}
            </div>
          )}
          <div className="pnl-tile-sub mono">
            {totals.avgHoldHours !== null
              ? `${t("Avg hold", "Ср. удерж.")}: ${fx(totals.avgHoldHours, 1, t("h", "ч"))}`
              : t("Live mark-to-market", "Текущая переоценка")}
          </div>
        </div>
      </div>

      {/* Main Sortable Strategy PnL Table */}
      <div className="table-wrap">
        <table className="pnl-table" data-testid="live-pnl-table">
          <thead>
            <tr>
              <th aria-sort={sortKey === "name" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("name")}>{t("Strategy / Sleeve", "Стратегия / Слив")}{sortMark("name")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "weight" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("weight")}>{t("Weight (Act → Tgt)", "Вес (Факт → Цель)")}{sortMark("weight")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "itdPnl" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("itdPnl")}>{t("Fund ITD P&L", "Вклад ITD ($250k)")}{sortMark("itdPnl")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "closedCount" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("closedCount")}>{t(`Closed (${winLabel})`, `Сделок (${winLabel})`)}{sortMark("closedCount")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "winRate" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("winRate")}>Winrate{sortMark("winRate")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "realizedPnl" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("realizedPnl")}>{t(`Net P&L (${winLabel})`, `Net P&L (${winLabel})`)}{sortMark("realizedPnl")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "fees" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("fees")}>{t("Funding / Fees", "Фандинг / Ком.")}{sortMark("fees")}</button>
              </th>
              <th className="num" aria-sort={sortKey === "openPnl" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("openPnl")}>{t("Open (MTM)", "Открыто (MTM)")}{sortMark("openPnl")}</button>
              </th>
              {proMode && (
                <th className="num" aria-sort={sortKey === "avgHold" ? (sortDir === "asc" ? "ascending" : "descending") : "none"}>
                  <button type="button" className="pnl-sort-btn" onClick={() => toggleSort("avgHold")}>{t("Avg Hold", "Ср. удерж.")}{sortMark("avgHold")}</button>
                </th>
              )}
            </tr>
          </thead>

          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={proMode ? 9 : 8} className="muted" style={{ textAlign: "center", padding: "18px 10px" }}>
                  {fetching
                    ? t("Loading live PnL snapshot...", "Загрузка живой PnL-таблицы...")
                    : t("No active strategies or trades in selected window.", "Нет активных стратегий или сделок в выбранном окне.")}
                </td>
              </tr>
            ) : (
              rows.map((r, idx) => {
                const color = ROW_COLORS[idx % ROW_COLORS.length];
                const barW = Math.min(100, Math.max(0, r.actualWeightPct * 2));
                const clickable = Boolean(r.hasDetail && onOpenStrategy);
                return (
                  <tr
                    key={r.id}
                    className={clickable ? "pnl-row-clickable" : undefined}
                    onClick={clickable ? () => onOpenStrategy?.(r.detailId) : undefined}
                  >
                    <td>
                      <div className="pnl-strat-cell">
                        <span className="home-alloc-swatch" style={{ background: color }} aria-hidden="true" />
                        <div>
                          <div className="pnl-strat-name">
                            {clickable ? (
                              <button
                                type="button"
                                className="pnl-strat-btn"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onOpenStrategy?.(r.detailId);
                                }}
                              >
                                <strong>{r.name}</strong>
                              </button>
                            ) : (
                              <strong>{r.name}</strong>
                            )}
                            <span className={`badge pnl-cat-badge ${r.isSandbox ? "badge-warn" : ""}`}>
                              {r.category}
                            </span>
                          </div>
                          {r.allocationUsd >= 1 && (
                            <div className="pnl-strat-sub mono muted">
                              {fmtUsd(r.allocationUsd, 0)}
                            </div>
                          )}
                        </div>
                      </div>
                    </td>

                    <td className="num">
                      <div className="pnl-weight-cell">
                        <span>
                          <strong>{fx(r.actualWeightPct, 1, "%")}</strong>
                          {Math.abs(r.targetWeightPct - r.actualWeightPct) >= 0.2 && (
                            <span className="muted"> → {fx(r.targetWeightPct, 1, "%")}</span>
                          )}
                        </span>
                        <div className="pnl-mini-bar" aria-hidden="true">
                          <div className="pnl-mini-bar-fill" style={{ width: `${barW}%`, background: color }} />
                        </div>
                      </div>
                    </td>

                    <td className={`num ${signCls(r.fundItdPnlUsd)}`}>
                      {r.fundItdPnlUsd !== null ? fmtSignedUsd(r.fundItdPnlUsd) : <span className="muted">—</span>}
                    </td>

                    <td className="num">
                      {r.closedCount > 0 ? r.closedCount : <span className="muted">{closedTrades ? 0 : "—"}</span>}
                    </td>

                    <td className="num">
                      {r.winRatePct !== null ? (
                        <span className={r.winRatePct >= 50 ? "pos" : r.winRatePct >= 35 ? "warn" : "neg"}>
                          {fx(r.winRatePct, 0, "%")}{" "}
                          <span className="muted">({r.wins}/{r.sampledClosedCount})</span>
                        </span>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>

                    <td className={`num ${signCls(r.realizedNetPnlUsd)}`} style={{ fontWeight: 600 }}>
                      {r.realizedNetPnlUsd !== null ? fmtSignedUsd(r.realizedNetPnlUsd) : <span className="muted">—</span>}
                    </td>

                    <td className="num">
                      {r.fundingPnlUsd !== null || r.feesUsd !== null ? (
                        <div className="pnl-dual-num">
                          <span className={signCls(r.fundingPnlUsd)}>
                            {r.fundingPnlUsd !== null ? fmtSignedUsd(r.fundingPnlUsd) : "—"}
                          </span>
                          <span className="muted">{r.feesUsd !== null ? fmtCostUsd(r.feesUsd) : "—"}</span>
                        </div>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>

                    <td className="num">
                      <PnlOpenCell count={r.openCount} mtmUsd={r.openNetPnlUsd} trimmedUsd={r.openTrimmedUsd} />
                    </td>

                    {proMode && (
                      <td className="num muted">
                        {r.avgHoldHours !== null ? fx(r.avgHoldHours, 1, t("h", "ч")) : "—"}
                      </td>
                    )}
                  </tr>
                );
              })
            )}
          </tbody>

          {rows.length > 0 && <PnlBoardFooter totals={totals} rowCount={rows.length} fundItdPnlUsd={apItdPnl} proMode={proMode} />}
        </table>
      </div>

      {/* Bottom Highlights: Top Winners / Losers / Exit Reasons / Rebalances */}
      {(topWinners.length > 0 || topLosers.length > 0 || exitReasons.length > 0 || rebalCount > 0) && (
        <div className="pnl-insights" data-testid="live-pnl-insights">
          {topWinners.length > 0 && (
            <div className="pnl-insight-group">
              <span className="pnl-insight-label pos">{t("Top Winners:", "Топ прибыли:")}</span>
              <div className="pnl-chips">
                {topWinners.map((w, i) => (
                  <span key={`${w.strategyId}-${w.symbol}-${i}`} className="badge badge-ok mono">
                    {w.symbol} {fmtSignedUsd(w.netPnlUsd, 0)}
                    <span className="muted"> · {w.strategyName}</span>
                  </span>
                ))}
              </div>
            </div>
          )}

          {topLosers.length > 0 && (
            <div className="pnl-insight-group">
              <span className="pnl-insight-label neg">{t("Top Losers:", "Топ убытков:")}</span>
              <div className="pnl-chips">
                {topLosers.map((l, i) => (
                  <span key={`${l.strategyId}-${l.symbol}-${i}`} className="badge badge-danger mono">
                    {l.symbol} {fmtSignedUsd(l.netPnlUsd, 0)}
                    <span className="muted"> · {formatExitReasonLabel(l.exitReason, lang)}</span>
                  </span>
                ))}
              </div>
            </div>
          )}

          {exitReasons.length > 0 && (
            <div className="pnl-insight-group">
              <span className="pnl-insight-label muted">{t("Exit Reasons:", "Причины закрытий:")}</span>
              <div className="pnl-chips">
                {exitReasons.slice(0, 8).map(([reason, cnt]) => (
                  <span key={reason} className="badge mono">
                    {formatExitReasonLabel(reason, lang)}: {cnt}
                  </span>
                ))}
              </div>
            </div>
          )}

          {rebalCount > 0 && (
            <div className="pnl-insight-group">
              <span className="pnl-insight-label muted">{t(`Rebalances (${winLabel}):`, `Ребалансировки (${winLabel}):`)}</span>
              <span className="mono section-sub">
                {rebalCount} · {t("Turnover", "Оборот")} {fmtUsd(rebalTurnUsd, 0)} ·{" "}
                {t("Cost", "Комиссия")} {fmtUsd(rebalCostUsd)}
              </span>
            </div>
          )}
        </div>
      )}

      <div className="pnl-footnote section-sub">
        {t(
          "Fund ITD P&L reflects Autopilot's weighted $250k allocation; per-strategy Closed / Open P&L reflects each sleeve's standalone paper account ($25k–$100k). Open (MTM) counts only what is open now; what partial closes of the same positions already booked stands apart as “trimmed”.",
          "«Вклад ITD ($250k)» — взвешенный вклад в мастер-портфель Автопилота; «Net P&L» и «Открыто (MTM)» — результат собственного бумажного счёта каждой стратегии ($25k–$100k). «Открыто (MTM)» — переоценка только открытых сейчас позиций; уже зафиксированное их частичными закрытиями показано отдельно («част. закр.»).",
        )}
        {closedTruncated && closedTrades && (
          <>
            {" "}
            {t(
              `Win rate, funding, fees, top trades and exit reasons cover the latest ${closedTrades.trades.length} of ${closedTrades.total_available} closed trades.`,
              `Winrate, фандинг, комиссии, топ сделок и причины закрытий — по последним ${closedTrades.trades.length} из ${closedTrades.total_available} закрытых сделок.`,
            )}
          </>
        )}
      </div>
    </section>
  );
}
