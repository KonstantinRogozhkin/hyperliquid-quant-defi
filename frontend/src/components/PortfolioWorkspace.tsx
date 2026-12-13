import { FundSummary } from "./FundSummary";
import { FundPace } from "./FundPace";
import { useEffect, useMemo, useState } from "react";
import { fmtInt, fmtPct, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { getStrategyGuide } from "../strategyGuides";
import type { AnalyticsPayload, AuthSessionPayload, OverviewPayload, PaybackOpenPositionRow } from "../types";
import { CapitalPaybackTab } from "./CapitalPaybackTab";
import { LiveAccountTab } from "./LiveAccountTab";
import { LivePnlBoard } from "./LivePnlBoard";
import { isCtaDeal, isReserveDeal, LegChip, parseLegs, PositionSpreadModal } from "./PositionSpreadModal";
import { SectionTitle, Th, Tip } from "./Tooltip";

export type AccountScope = "real" | "demo";
export type DemoSubTab = "summary" | "pnl" | "payback";
type DealCategoryFilter = "all" | "spread" | "cta" | "reserve";
type DealSortKey = "default" | "notional_desc" | "carry_desc" | "apr_desc" | "pnl_desc" | "pnl_asc" | "payback_desc";

const ALLOC_COLORS = ["#38bdf8", "#10b981", "#a855f7", "#f59e0b", "#ec4899", "#22d3ee", "#94a3b8"];

const EXPERIMENTAL_DEAL_STRATEGIES = new Set([
  "metamodel_paper",
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);

function humanSleeveName(rawName: string, lang: "en" | "ru"): string {
  const guide = getStrategyGuide(rawName);
  if (guide) {
    const full = lang === "ru" ? guide.title.ru : guide.title.en;
    return full.replace(/\s*\([^)]*\)\s*/g, "").trim();
  }
  return rawName.replace(/_paper$/, "").replace(/_/g, " ");
}

function dealCategory(d: PaybackOpenPositionRow): "spread" | "cta" | "reserve" {
  return isReserveDeal(d) ? "reserve" : isCtaDeal(d) ? "cta" : "spread";
}

function matchesSleeveDeal(sleeveName: string, deal: PaybackOpenPositionRow): boolean {
  if (sleeveName === deal.strategy_id) return true;
  if (sleeveName === "crisis_cta") return isCtaDeal(deal);
  if (sleeveName === "hlp_savings_reserve" || sleeveName === "tier0_lending_reserve" || sleeveName === "hyperevm_yield_stack") {
    if (!isReserveDeal(deal)) return false;
    const text = `${deal.symbol} ${deal.direction} ${deal.strategy_label_en} ${deal.strategy_label_ru}`.toLowerCase();
    if (sleeveName === "hlp_savings_reserve") return text.includes("hlp");
    if (sleeveName === "hyperevm_yield_stack") return text.includes("hyperevm") || text.includes("yield stack") || text.includes("evm");
    return (
      text.includes("lending") ||
      text.includes("tier-0") ||
      text.includes("tier0") ||
      text.includes("лендинг") ||
      (!text.includes("hlp") && !text.includes("hyperevm"))
    );
  }
  const g1 = getStrategyGuide(sleeveName);
  const g2 = getStrategyGuide(deal.strategy_id);
  return Boolean(g1 && g2 && g1.id === g2.id);
}

function matchesSleeveSelection(sleeveName: string, selectedFilter: string): boolean {
  if (sleeveName === selectedFilter) return true;
  const g1 = getStrategyGuide(sleeveName);
  const g2 = getStrategyGuide(selectedFilter);
  return Boolean(g1 && g2 && g1.id === g2.id);
}

function dealKey(d: PaybackOpenPositionRow): string {
  return `${d.strategy_id}|${d.symbol}`;
}

function isExpDeal(d: PaybackOpenPositionRow, data?: OverviewPayload | null): boolean {
  if (data?.autopilot?.sleeves) {
    const aliases =
      d.strategy_id === "metamodel_paper"
        ? ["metamodel_paper", "metamodel"]
        : d.strategy_id === "mm_paper_queue"
          ? ["mm_paper_queue", "mm_as_sleeve"]
          : [d.strategy_id];
    if (
      data.autopilot.sleeves.some(
        (sl) =>
          aliases.includes(sl.name) &&
          ((sl.allocation_usd ?? 0) > 1 || (sl.actual_weight_pct ?? 0) > 0.01 || (sl.target_weight_pct ?? 0) > 0.01),
      )
    ) {
      return false;
    }
  }
  if (typeof d.is_experimental === "boolean") return d.is_experimental;
  return EXPERIMENTAL_DEAL_STRATEGIES.has(d.strategy_id);
}

export function PortfolioWorkspace({
  data,
  analytics,
  proMode,
  accountScope,
  standaloneFundMode = false,
  demoSubTab: controlledDemoSubTab,
  onDemoSubTabChange,
  initialDealKey,
  onInitialDealConsumed,
  onAccountScopeChange,
  onSessionChange,
  onNavigateRadar,
  onNavigateStrategies,
  onOpenStrategy,
}: {
  data: OverviewPayload | null;
  analytics?: AnalyticsPayload | null;
  proMode: boolean;
  accountScope: AccountScope;
  standaloneFundMode?: boolean;
  demoSubTab?: DemoSubTab;
  onDemoSubTabChange?: (next: DemoSubTab) => void;
  initialDealKey?: string | null;
  onInitialDealConsumed?: () => void;
  onAccountScopeChange: (scope: AccountScope) => void;
  onSessionChange?: (session: AuthSessionPayload | null) => void;
  onNavigateRadar: () => void;
  onNavigateStrategies: () => void;
  onOpenStrategy?: (strategyId: string) => void;
}) {
  const { lang, t } = useLang();
  const [internalDemoSubTab, setInternalDemoSubTab] = useState<DemoSubTab>("summary");
  const demoSubTab = controlledDemoSubTab ?? internalDemoSubTab;
  const setDemoSubTab = (next: DemoSubTab) => {
    setInternalDemoSubTab(next);
    onDemoSubTabChange?.(next);
  };
  const [showExpSummaryDeals, setShowExpSummaryDeals] = useState<boolean>(false);
  const [openDealKey, setOpenDealKey] = useState<string | null>(null);
  const [dealCatFilter, setDealCatFilter] = useState<DealCategoryFilter>("all");
  const [dealStratFilter, setDealStratFilter] = useState<string>("all");
  const [dealQuery, setDealQuery] = useState<string>("");
  const [dealSort, setDealSort] = useState<DealSortKey>("default");
  const [showAllDeals, setShowAllDeals] = useState<boolean>(false);

  useEffect(() => {
    if (!initialDealKey) return;
    // Clear any conflicting filters and expand the full list so a Cmd+K selection
    // past row 20 or outside the current filter is revealed rather than dropped.
    setDealCatFilter("all");
    setDealStratFilter("all");
    setDealQuery("");
    setDealSort("default");
    setShowAllDeals(true);
    setOpenDealKey(initialDealKey);
    onInitialDealConsumed?.();
  }, [initialDealKey, onInitialDealConsumed]);

  const simpleFund = standaloneFundMode && !proMode && accountScope === "demo";
  const primaryPayback = useMemo(() => {
    const pb = data?.payback;
    if (!pb?.strategies?.length) return null;
    return pb.strategies.find((s) => s.strategy_id === pb.primary_strategy_id) ?? pb.strategies[0];
  }, [data]);

  const allocatedSleeves = useMemo(() => {
    const sleeves = data?.autopilot?.sleeves ?? [];
    return sleeves
      .filter((sl) => (num(sl.actual_weight_pct) ?? 0) >= 0.5)
      .sort((a, b) => (num(b.actual_weight_pct) ?? 0) - (num(a.actual_weight_pct) ?? 0))
      .slice(0, 7);
  }, [data]);

  const tnRisk = data?.testnet_risk ?? null;
  const tnRiskNewer =
    tnRisk !== null &&
    (!data?.attribution ||
      ((num(tnRisk.observed_at_ms) ?? 0) > 0 &&
        (num(tnRisk.observed_at_ms) ?? 0) > (num(data?.attribution?.observed_at_ms) ?? 0)));
  const liveTnEquityUsd = tnRiskNewer
    ? (num(tnRisk.oracle_adjusted_equity_usd) ?? num(tnRisk.equity_usd) ?? data?.attribution?.equity_usd)
    : data?.attribution?.equity_usd;

  const allOpenDeals = data?.payback?.open_positions ?? [];
  const openDeals = useMemo(() => allOpenDeals.filter((d) => !isExpDeal(d, data)), [allOpenDeals, data]);
  const expOpenDeals = useMemo(() => allOpenDeals.filter((d) => isExpDeal(d, data)), [allOpenDeals, data]);

  const dealCatCounts = useMemo(() => {
    const counts = { all: openDeals.length, spread: 0, cta: 0, reserve: 0 };
    for (const d of openDeals) {
      counts[dealCategory(d)] += 1;
    }
    return counts;
  }, [openDeals]);

  const dealStrategyOptions = useMemo(() => {
    const seen = new Map<string, string>();
    for (const d of openDeals) {
      if (!seen.has(d.strategy_id)) {
        seen.set(d.strategy_id, lang === "ru" ? d.strategy_label_ru : d.strategy_label_en);
      }
    }
    if (dealStratFilter !== "all" && !seen.has(dealStratFilter)) {
      seen.set(dealStratFilter, humanSleeveName(dealStratFilter, lang));
    }
    return Array.from(seen.entries());
  }, [openDeals, dealStratFilter, lang]);

  const filteredDeals = useMemo(() => {
    const q = dealQuery.trim().toLowerCase();
    const list = openDeals.filter((d) => {
      if (dealCatFilter !== "all" && dealCategory(d) !== dealCatFilter) return false;
      if (dealStratFilter !== "all" && !matchesSleeveDeal(dealStratFilter, d)) return false;
      if (q) {
        const hay = `${d.symbol} ${d.strategy_id} ${d.strategy_label_en} ${d.strategy_label_ru} ${d.direction}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    if (dealSort === "default") return list;
    return [...list].sort((a, b) => {
      switch (dealSort) {
        case "notional_desc":
          return (num(b.notional_usd) ?? -Infinity) - (num(a.notional_usd) ?? -Infinity);
        case "carry_desc":
          return (num(b.carry_per_day_usd) ?? -Infinity) - (num(a.carry_per_day_usd) ?? -Infinity);
        case "apr_desc":
          return (num(b.live_apr_pct) ?? -Infinity) - (num(a.live_apr_pct) ?? -Infinity);
        case "pnl_desc":
          return (num(b.net_pnl_usd) ?? -Infinity) - (num(a.net_pnl_usd) ?? -Infinity);
        case "pnl_asc":
          return (num(a.net_pnl_usd) ?? Infinity) - (num(b.net_pnl_usd) ?? Infinity);
        case "payback_desc":
          return (num(b.payback_pct) ?? -Infinity) - (num(a.payback_pct) ?? -Infinity);
        default:
          return 0;
      }
    });
  }, [openDeals, dealCatFilter, dealStratFilter, dealQuery, dealSort]);

  const visibleDeals = showAllDeals ? filteredDeals : filteredDeals.slice(0, 20);
  const filteredTotals = useMemo(() => {
    let notional = 0;
    let carryDay = 0;
    let netPnl = 0;
    for (const d of filteredDeals) {
      notional += num(d.notional_usd) ?? 0;
      carryDay += num(d.carry_per_day_usd) ?? 0;
      netPnl += num(d.net_pnl_usd) ?? 0;
    }
    return { notional, carryDay, netPnl };
  }, [filteredDeals]);
  const hasActiveDealFilters =
    dealCatFilter !== "all" || dealStratFilter !== "all" || dealQuery.trim() !== "" || dealSort !== "default";

  // Track the selected deal by identity, not row index: an overview refresh can drop / reorder positions.
  // Fall back to allOpenDeals when a deal was opened directly from Cmd+K (e.g. an isolated sandbox position).
  const openDealIdx = openDealKey !== null ? visibleDeals.findIndex((d) => dealKey(d) === openDealKey) : -1;
  const fallbackDeal =
    openDealKey !== null && openDealIdx < 0
      ? (allOpenDeals.find((d) => dealKey(d) === openDealKey) ?? null)
      : null;
  const activeDeal = openDealIdx >= 0 ? visibleDeals[openDealIdx] : fallbackDeal;
  const dealsLoaded = data !== null;
  useEffect(() => {
    if (openDealKey !== null && dealsLoaded && activeDeal === null) setOpenDealKey(null);
  }, [openDealKey, activeDeal, dealsLoaded]);
  const stepDeal = (delta: number) => {
    if (openDealIdx < 0 || visibleDeals.length === 0) return;
    const next = visibleDeals[(openDealIdx + delta + visibleDeals.length) % visibleDeals.length];
    setOpenDealKey(dealKey(next));
  };
  const demoEquity = data ? (primaryPayback?.current_equity_usd ?? data.autopilot?.net_equity_usd ?? 250_000) : null;
  const demoStart = data ? (primaryPayback?.starting_capital_usd ?? data.autopilot?.starting_capital_usd ?? 250_000) : null;
  const demoDelta = demoEquity !== null && demoStart !== null ? demoEquity - demoStart : null;
  const feesRecoveredPct = Math.min(100, Math.max(0, num(primaryPayback?.fees_recovered_pct) ?? 0));

  return (
    <div className={simpleFund ? "stack simple-fund" : "stack"} data-testid="portfolio-workspace">
      {/* Top Account Header: clean Fund header in standalone mode, or legacy Real/Demo switcher */}
      {simpleFund ? (
        <FundSummary
          fund={data?.payback?.strategies?.find((row) => row.strategy_id === "autopilot")}
          timestamp={data?.payback?.generated_at_utc}
        />
      ) : standaloneFundMode ? (
        <section className="card" style={{ padding: "12px 16px" }}>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div>
              <h2 className="section-title">
                {t("🧪 Autopilot Fund ($250k Demo)", "🧪 Автопилот-фонд ($250k Демо)")}
              </h2>
              <div className="section-sub">
                {t(
                  "Live-market $250k multi-strategy simulation (real quotes & fees, virtual capital) · Testnet & R&D Sandbox isolated at 0% weight",
                  "Живая симуляция мульти-стратегического фонда $250k на реальных котировках и комиссиях · Testnet и R&D Песочница изолированы (0% вес)",
                )}
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onAccountScopeChange("real")}
              data-testid="scope-real-btn"
            >
              {t("🦊 My Wallet (MetaMask) →", "🦊 Мой кошелёк (MetaMask) →")}
            </button>
          </div>
        </section>
      ) : (
        <section className="card" style={{ padding: "12px 16px" }}>
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div className="controls">
              <div className="segmented" role="group" aria-label={t("Portfolio scope", "Режим портфеля")}>
                <button
                  type="button"
                  className={`btn btn-sm ${accountScope === "real" ? "tab-active" : ""}`}
                  onClick={() => onAccountScopeChange("real")}
                  data-testid="scope-real-btn"
                >
                  {t("🟢 Real Wallet (MetaMask)", "🟢 Реальный кошелёк (MetaMask)")}
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${accountScope === "demo" ? "tab-active" : ""}`}
                  onClick={() => onAccountScopeChange("demo")}
                  data-testid="scope-demo-btn"
                >
                  {t("🧪 Demo Portfolio ($250k)", "🧪 Демо-портфель ($250k)")}
                </button>
              </div>
              <span className="section-sub">
                {accountScope === "real"
                  ? t(
                      "Your personal Hyperliquid Mainnet / Testnet wallet via read-only SIWE",
                      "Ваш личный счёт на Hyperliquid Mainnet / Testnet (только чтение)",
                    )
                  : t(
                      "Live-market $250k multi-strategy simulation (real quotes & fees, virtual capital)",
                      "Живая симуляция мульти-стратегического фонда $250k на реальных котировках и комиссиях",
                    )}
              </span>
            </div>

            {accountScope === "demo" && (
              <button
                type="button"
                className="btn btn-sm tab-active"
                onClick={() => onAccountScopeChange("real")}
              >
                {t("🦊 Connect My Wallet →", "🦊 Подключить свой кошелёк →")}
              </button>
            )}
          </div>
        </section>
      )}

      {accountScope === "real" ? (
        <LiveAccountTab viewMode="wallet" proMode={proMode} onSessionChange={onSessionChange} />
      ) : (
        <div className="stack">
          {!simpleFund && primaryPayback && (
            <section className="payback-strip" data-testid="overview-payback-strip">
              <div className="payback-strip-metrics">
                <span>
                  <strong>{lang === "ru" ? primaryPayback.label_ru : primaryPayback.label_en}:</strong>{" "}
                  <span className="mono">
                    {fmtUsd(primaryPayback.current_equity_usd)} / {fmtUsd(primaryPayback.starting_capital_usd, 0)}
                  </span>
                </span>
                <span className="mono">
                  {primaryPayback.status_code === "in_profit" ? (
                    <span className="pos">
                      {t("Surplus", "Сверх старта")} +{fmtUsd(primaryPayback.profit_above_start_usd)}
                    </span>
                  ) : primaryPayback.status_code === "in_cash_waiting" &&
                    (num(primaryPayback.breakeven_required_usd) ?? 0) <= 0.01 ? (
                    <span className="muted">{t("At Par ($0.00)", "Без просадки ($0.00)")}</span>
                  ) : (
                    <span className="warn">
                      {t("To breakeven", "До нуля")} +{fmtUsd(primaryPayback.breakeven_required_usd)}
                    </span>
                  )}
                </span>
                <span className={`mono ${signCls(primaryPayback.net_carry_per_day_usd)}`}>
                  {t("Estimated net carry", "Прогноз чистого кэрри")}:{" "}
                  {(num(primaryPayback.net_carry_per_day_usd) ?? 0) >= 0 ? "+" : ""}
                  {fmtUsd(primaryPayback.net_carry_per_day_usd)}/{t("d", "д")} (
                  {fmtPct(primaryPayback.current_net_apr_pct, 1)} APR)
                </span>
                <span className="mono">
                  {lang === "ru" ? primaryPayback.status_ru : primaryPayback.status_en} ·{" "}
                  {t("Fees recovered", "Отбито комиссий")} {fx(primaryPayback.fees_recovered_pct, 0, "%")}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setDemoSubTab(demoSubTab === "payback" ? "summary" : "payback")}
              >
                {demoSubTab === "payback"
                  ? t("← Back to Summary", "← Назад к сводке")
                  : t("Capital & Payback →", "Окупаемость и прогноз →")}
              </button>
            </section>
          )}

          {/* 4 Human-Centric Hero KPI Cards */}
          {!simpleFund && <section className="kpi-grid">
            <div className="card">
              <div className="kpi-label">{t("Portfolio Value (Demo)", "Капитал демо-портфеля")}</div>
              <div className="kpi-value">{fmtUsd(demoEquity)}</div>
              <div className={`kpi-sub ${signCls(demoDelta)}`}>
                {demoStart !== null && demoDelta !== null
                  ? `${t("Start", "Старт")} ${fmtUsd(demoStart, 0)} (${demoDelta >= 0 ? "+" : ""}${fmtUsd(demoDelta)})`
                  : t("Awaiting live snapshot", "Ожидание данных сервера")}
              </div>
            </div>

            <div className="card">
              <FundPace row={primaryPayback} />
              <div className="kpi-sub">HLP {fmtPct(data?.frontier_history?.hlp_apr_pct, 1)}</div>
            </div>
            {standaloneFundMode ? (
              <div className="card">
                <div className="kpi-label">{t("Active Deals & Reserve", "Сделки и резерв")}</div>
                <div className="kpi-value">
                  {openDeals.length} {t("active", "акт.")}
                </div>
                <div className="kpi-sub">
                  {primaryPayback
                    ? `${t("Active", "В работе")} ${fmtUsd(primaryPayback.active_notional_usd, 0)} · ${t("Reserve", "Резерв")} ${fmtUsd(primaryPayback.reserve_notional_usd, 0)}`
                    : `HLP ${fmtPct(data?.frontier_history?.hlp_apr_pct, 1)}`}
                </div>
              </div>
            ) : (
              <div className="card">
                <div className="kpi-label">{t("Testnet Live Account", "Боевой тест на Testnet")}</div>
                <div className="kpi-value">{fmtUsd(liveTnEquityUsd)}</div>
                <div className="kpi-sub">
                  {t("Maker", "Мейкер")} {fmtPct(data?.attribution?.maker_volume_share_pct, 1, false)} ·{" "}
                  {t("ALO Fill", "Исп. ALO")} {fmtPct(data?.attribution?.real_alo_fill_rate_pct, 1, false)}
                </div>
              </div>
            )}

            <div className="card">
              <div className="kpi-label">{t("Entry Fee Payback", "Окупаемость комиссий входа")}</div>
              <div className="kpi-value">
                {primaryPayback?.status_code === "in_profit"
                  ? t("Recovered ✓", "Окупился ✓")
                  : primaryPayback?.eta_breakeven_days != null
                    ? `~${fx(primaryPayback.eta_breakeven_days, 1, t("d", "д"))}`
                    : fx(primaryPayback?.fees_recovered_pct, 0, "%")}
              </div>
              <div className="progress-track" aria-hidden="true">
                <div className="progress-fill" style={{ width: `${feesRecoveredPct}%` }} />
              </div>
            </div>

            {proMode && (
              <>
                <div className="card">
                  <div className="kpi-label">{t("HLP Vault Benchmark", "Бенчмарк HLP Vault")}</div>
                  <div className="kpi-value">{fmtPct(data?.frontier_history?.hlp_apr_pct)}</div>
                  <div className="kpi-sub">TVL {fmtUsd(data?.onchain_events?.hlp_tvl_usd)}</div>
                </div>
                <div className="card">
                  <div className="kpi-label">{t("AS-MM Engine Latency", "Латентность движка MM")}</div>
                  <div className="kpi-value">{fx(data?.latency_bench?.p50_us, 1, " µs")}</div>
                  <div className="kpi-sub">
                    {data?.latency_bench
                      ? `p99 ${fx(data.latency_bench.p99_us, 1, " µs")} · ${
                          num(data.latency_bench.throughput_ticks_per_sec) !== null
                            ? fmtInt(data.latency_bench.throughput_ticks_per_sec, " tps")
                            : "— tps"
                        }`
                      : t("Benchmark not logged", "Бенчмарк не записан")}
                  </div>
                </div>
              </>
            )}
          </section>}

          {/* Clean Sub-Tabs inside Demo Portfolio */}
          <div className="subtabs" role="group" aria-label={t("Demo portfolio sections", "Разделы демо-портфеля")}>
            <button
              type="button"
              aria-pressed={demoSubTab === "summary"}
              className={`subtab ${demoSubTab === "summary" ? "subtab-active" : ""}`}
              onClick={() => setDemoSubTab("summary")}
            >
              {simpleFund ? t("Open positions", "Открытые сделки") : t("Active Deals & Allocation", "Открытые сделки и структура")} ({fmtInt(openDeals.length)})
            </button>
            <button
              type="button"
              aria-pressed={demoSubTab === "pnl"}
              className={`subtab ${demoSubTab === "pnl" ? "subtab-active" : ""}`}
              data-testid="fund-subtab-pnl"
              onClick={() => setDemoSubTab("pnl")}
            >
              {simpleFund ? t("Results", "Результаты") : t("Live PnL & Trades", "PnL-таблица и сделки")}
            </button>
            <button
              type="button"
              aria-pressed={demoSubTab === "payback"}
              className={`subtab ${demoSubTab === "payback" ? "subtab-active" : ""}`}
              onClick={() => setDemoSubTab("payback")}
            >
              {t("30D / 90D Payback & Forecast", "Окупаемость и прогноз 30/90д")}
            </button>
          </div>

          {allocatedSleeves.length > 0 && (!simpleFund || demoSubTab === "summary") && (
            <section className="card" style={{ padding: "12px 16px" }}>
              <div className="section-header" style={{ marginBottom: 8 }}>
                <strong style={{ fontSize: 13 }}>
                  {t("Capital Allocation by Strategy Sleeve", "Распределение капитала по стратегиям и резервам")}
                </strong>
                <span className="section-sub">
                  {t(
                    "Click a sleeve to filter active deals · rebalanced every 4h",
                    "Нажмите на стратегию для фильтра сделок · автобалансировка каждые 4ч",
                  )}
                </span>
              </div>
              <div className="home-alloc-bar" aria-label={t("Capital allocation", "Распределение капитала")}>
                {allocatedSleeves.map((sl, idx) => {
                  const selected = dealStratFilter !== "all" && matchesSleeveSelection(sl.name, dealStratFilter);
                  const label = humanSleeveName(sl.name, lang);
                  return (
                    <button
                      key={sl.name}
                      type="button"
                      className={`home-alloc-seg home-alloc-seg-btn ${selected ? "is-selected" : ""}`}
                      style={{
                        width: `${Math.max(2, num(sl.actual_weight_pct) ?? 0)}%`,
                        background: ALLOC_COLORS[idx % ALLOC_COLORS.length],
                      }}
                      title={`${label}: ${fx(sl.actual_weight_pct, 1, "%")}`}
                      aria-pressed={selected}
                      onClick={() => {
                        setDemoSubTab("summary");
                        setDealStratFilter((prev) =>
                          prev !== "all" && matchesSleeveSelection(sl.name, prev) ? "all" : sl.name,
                        );
                      }}
                    />
                  );
                })}
              </div>
              <div className="home-alloc-legend">
                {allocatedSleeves.map((sl, idx) => {
                  const selected = dealStratFilter !== "all" && matchesSleeveSelection(sl.name, dealStratFilter);
                  return (
                    <button
                      key={sl.name}
                      type="button"
                      className={`home-alloc-chip home-alloc-chip-btn ${selected ? "is-selected" : ""}`}
                      aria-pressed={selected}
                      onClick={() => {
                        setDemoSubTab("summary");
                        setDealStratFilter((prev) =>
                          prev !== "all" && matchesSleeveSelection(sl.name, prev) ? "all" : sl.name,
                        );
                      }}
                    >
                      <span
                        className="home-alloc-swatch"
                        style={{ background: ALLOC_COLORS[idx % ALLOC_COLORS.length] }}
                        aria-hidden="true"
                      />
                      {humanSleeveName(sl.name, lang)} {fx(sl.actual_weight_pct, 1, "%")}
                    </button>
                  );
                })}
              </div>
            </section>
          )}

          {demoSubTab === "payback" ? (
            <CapitalPaybackTab payback={data?.payback} overview={data} />
          ) : demoSubTab === "pnl" ? (
            <LivePnlBoard
              data={data}
              analytics={analytics}
              proMode={proMode}
              onOpenStrategy={onOpenStrategy}
            />
          ) : (
            <section className="card">
              <div className="section-header">
                <div>
                  <SectionTitle k="secActiveDeals" suffix={` (${openDeals.length})`} />
                  <div className="section-sub">
                    {t(
                      "Select a position to see its legs and spread chart",
                      "Выберите сделку, чтобы увидеть её состав и график спреда",
                    )}
                  </div>
                </div>
                <div className="controls">
                  <button type="button" className="btn btn-sm" onClick={onNavigateRadar}>
                    {t("⚡ Market Radar →", "⚡ Сканер рынка →")}
                  </button>
                  <button type="button" className="btn btn-sm" onClick={onNavigateStrategies}>
                    {t("🤖 All Strategies →", "🤖 Все стратегии →")}
                  </button>
                </div>
              </div>

              {openDeals.length > 0 && (
                <div className="deals-toolbar" data-testid="deals-toolbar">
                  <div className="segmented" role="group" aria-label={t("Filter deals by type", "Фильтр сделок по типу")}>
                    {(
                      [
                        ["all", t("All", "Все"), dealCatCounts.all],
                        ["spread", t("Spread / Carry", "Спред / Carry"), dealCatCounts.spread],
                        ["cta", t("CTA / Trend", "CTA / Тренд"), dealCatCounts.cta],
                        ["reserve", t("Reserves", "Резервы"), dealCatCounts.reserve],
                      ] as const
                    )
                      .filter(([key, , cnt]) => key === "all" || cnt > 0)
                      .map(([key, label, cnt]) => (
                        <button
                          key={key}
                          type="button"
                          className={`btn btn-sm ${dealCatFilter === key ? "tab-active" : ""}`}
                          aria-pressed={dealCatFilter === key}
                          onClick={() => setDealCatFilter(key)}
                        >
                          {label} ({cnt})
                        </button>
                      ))}
                  </div>

                  <div className="deals-toolbar-right">
                    {dealStrategyOptions.length > 1 && (
                      <select
                        className="select"
                        aria-label={t("Filter by strategy", "Фильтр по стратегии")}
                        value={dealStratFilter}
                        onChange={(e) => setDealStratFilter(e.target.value)}
                      >
                        <option value="all">{t("All strategies", "Все стратегии")}</option>
                        {dealStrategyOptions.map(([id, label]) => (
                          <option key={id} value={id}>
                            {label}
                          </option>
                        ))}
                      </select>
                    )}

                    <select
                      className="select"
                      aria-label={t("Sort open deals", "Сортировка сделок")}
                      value={dealSort}
                      onChange={(e) => setDealSort(e.target.value as DealSortKey)}
                    >
                      <option value="default">{t("Sort: Default", "Сортировка: По умолчанию")}</option>
                      <option value="notional_desc">{t("Notional ↓", "Объём ↓")}</option>
                      <option value="carry_desc">{t("Carry / Day ↓", "Доход / день ↓")}</option>
                      <option value="apr_desc">{t("Live APR ↓", "Live APR ↓")}</option>
                      <option value="pnl_desc">{t("Net PnL ↓", "Чистый PnL ↓")}</option>
                      <option value="pnl_asc">{t("Net PnL ↑", "Чистый PnL ↑")}</option>
                      <option value="payback_desc">{t("Payback % ↓", "Окупаемость ↓")}</option>
                    </select>

                    <input
                      type="search"
                      className="input deals-search"
                      value={dealQuery}
                      onChange={(e) => setDealQuery(e.target.value)}
                      placeholder={t("Search coin or leg…", "Поиск монеты или ноги…")}
                      aria-label={t("Search open deals", "Поиск по открытым сделкам")}
                    />

                    {hasActiveDealFilters && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setDealCatFilter("all");
                          setDealStratFilter("all");
                          setDealQuery("");
                          setDealSort("default");
                        }}
                      >
                        {t("Reset", "Сбросить")}
                      </button>
                    )}
                  </div>
                </div>
              )}

              {openDeals.length === 0 ? (
                <div className="muted">
                  {data === null
                    ? t(
                        "Telemetry currently unavailable — awaiting response from /api/v1/overview.",
                        "Телеметрия временно недоступна — ожидание ответа /api/v1/overview.",
                      )
                    : t(
                        "Strategies are currently parked in safe yield reserves waiting for high-conviction spreads.",
                        "Капитал сейчас размещён в защитном резерве (HLP / лендинг) в ожидании устойчивых спредов.",
                      )}
                </div>
              ) : filteredDeals.length === 0 ? (
                <div className="muted" style={{ padding: "12px 0" }}>
                  {t(
                    "No open positions match the current filter.",
                    "Нет открытых позиций под выбранные фильтры.",
                  )}
                </div>
              ) : (
                <>
                  <div className="table-wrap">
                    <table className={simpleFund ? "fund-deals" : undefined}>
                      <thead>
                        <tr>
                          <Th k="colDealAsset" />
                          <Th k="colDealStrategy" />
                          <Th k="colDealStructure" />
                          <Th k="colDealNotional" num />
                          <Th k="colDealCarryDay" num />
                          <Th k="colDealLiveApr" num />
                          {simpleFund ? <th className="num">{t("Result", "Итог")}</th> : <Th k="colDealNetPnl" num />}
                          <Th k="colDealPayback" />
                          <th aria-hidden="true" />
                        </tr>
                      </thead>
                      <tbody>
                        {visibleDeals.map((d, idx) => {
                          const legs = parseLegs(d.direction);
                          const cat = dealCategory(d);
                          const aprSpike = Math.abs(num(d.live_apr_pct) ?? 0) >= 200;
                          return (
                            <tr
                              key={`${d.strategy_id}-${d.symbol}-${idx}`}
                              className="deal-row"
                              data-cat={cat}
                              tabIndex={0}
                              aria-label={t(`Open chart for ${d.symbol}`, `Открыть график ${d.symbol}`)}
                              onClick={() => setOpenDealKey(dealKey(d))}
                              onKeyDown={(e) => {
                                if (e.key === "Enter" || e.key === " ") {
                                  e.preventDefault();
                                  setOpenDealKey(dealKey(d));
                                }
                              }}
                            >
                              <td className="mono">
                                <strong>{d.symbol}</strong>
                              </td>
                              <td>{lang === "ru" ? d.strategy_label_ru : d.strategy_label_en}</td>
                              <td>
                                {legs ? (
                                  <span className="deal-legs">
                                    {legs.map((l) => (
                                      <LegChip key={`${l.side}-${l.label}`} side={l.side} label={l.label} />
                                    ))}
                                  </span>
                                ) : (
                                  <span className="mono muted">{d.direction}</span>
                                )}
                              </td>
                              <td className="num">{fmtUsd(d.notional_usd, 0)}</td>
                              <td className={`num ${signCls(d.carry_per_day_usd)}`}>
                                {(num(d.carry_per_day_usd) ?? 0) >= 0 ? "+" : ""}
                                {fmtUsd(d.carry_per_day_usd)}
                              </td>
                              <td className={`num ${signCls(d.live_apr_pct, 1)}`}>
                                {fmtPct(d.live_apr_pct, 1)}
                                {aprSpike && (
                                  <Tip
                                    className="apr-spike"
                                    focusable={false}
                                    text={t(
                                      "Funding spike: this APR is from the last hour only and usually fades within hours. Judge the deal by Net PnL and Daily Carry over several days.",
                                      "Всплеск фандинга: этот APR посчитан по последнему часу и обычно угасает за несколько часов. Оценивайте сделку по чистому PnL и доходу за несколько дней.",
                                    )}
                                  >
                                    ⚡
                                  </Tip>
                                )}
                              </td>
                              <td className={`num ${signCls(d.net_pnl_usd)}`}>{fmtUsd(d.net_pnl_usd)}</td>
                              <td>
                                <span
                                  className={`badge ${
                                    d.payback_pct >= 100
                                      ? "badge-ok"
                                      : d.payback_pct >= 40
                                        ? "badge-cyan"
                                        : "badge-warn"
                                  }`}
                                >
                                  {lang === "ru" ? d.status_ru : d.status_en} ({fx(d.payback_pct, 0, "%")})
                                </span>
                              </td>
                              <td className="deal-chevron" aria-hidden="true">
                                ›
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                      {filteredDeals.length > 1 && (
                        <tfoot>
                          <tr className="deals-total-row" data-testid="deals-total-row">
                            <td colSpan={simpleFund ? 1 : 3}>
                              <strong>
                                {t(`Total (${filteredDeals.length} deals)`, `Итого (${filteredDeals.length} сделок)`)}
                              </strong>
                            </td>
                            {simpleFund && <td className="fund-total-spacer" />}
                            <td className="num">
                              <strong>{fmtUsd(filteredTotals.notional, 0)}</strong>
                            </td>
                            <td className={`num ${signCls(filteredTotals.carryDay)}`}>
                              <strong>
                                {filteredTotals.carryDay >= 0 ? "+" : ""}
                                {fmtUsd(filteredTotals.carryDay)}
                              </strong>
                            </td>
                            <td className="num muted">—</td>
                            <td className={`num ${signCls(filteredTotals.netPnl)}`}>
                              <strong>{fmtUsd(filteredTotals.netPnl)}</strong>
                            </td>
                            <td colSpan={simpleFund ? 1 : 2} />
                          </tr>
                        </tfoot>
                      )}
                    </table>
                  </div>
                  {filteredDeals.length > 20 && (
                    <div style={{ marginTop: 10, display: "flex", justifyContent: "center" }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => setShowAllDeals((v) => !v)}
                      >
                        {showAllDeals
                          ? t("Show top 20", "Показать первые 20")
                          : t(`Show all ${filteredDeals.length} deals`, `Показать все ${filteredDeals.length} сделок`)}
                      </button>
                    </div>
                  )}
                </>
              )}

              {expOpenDeals.length > 0 && (
                <div
                  data-testid="portfolio-experiments-card"
                  style={{
                    marginTop: 14,
                    paddingTop: 12,
                    borderTop: "1px dashed var(--border)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span className="section-sub">
                      🧪{" "}
                      {t(
                        `Experiments & R&D Sandbox: ${expOpenDeals.length} isolated legs (0% Autopilot weight)`,
                        `Эксперименты и Песочница: ${expOpenDeals.length} изолированных позиций (0% вес в Автопилоте)`,
                      )}
                    </span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      aria-expanded={showExpSummaryDeals}
                      onClick={() => setShowExpSummaryDeals((v) => !v)}
                    >
                      {showExpSummaryDeals
                        ? t("Hide experimental positions", "Скрыть экспериментальные позиции")
                        : t(
                            `Show experimental positions (${expOpenDeals.length})`,
                            `Показать экспериментальные позиции (${expOpenDeals.length})`,
                          )}
                    </button>
                  </div>
                  {showExpSummaryDeals && (
                    <div className="table-wrap" style={{ marginTop: 10 }}>
                      <table>
                        <thead>
                          <tr>
                            <th>{t("Asset", "Актив")}</th>
                            <th>{t("Sandbox Sleeve", "Рукав песочницы")}</th>
                            <th>{t("Position Structure", "Структура сделки")}</th>
                            <th className="num">{t("Notional", "Объём")}</th>
                            <th className="num">{t("Net PnL", "Чистый PnL")}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {expOpenDeals.slice(0, 20).map((d, idx) => (
                            <tr key={`exp-${d.strategy_id}-${d.symbol}-${idx}`}>
                              <td className="mono">
                                <strong>{d.symbol}</strong>
                              </td>
                              <td>🧪 {lang === "ru" ? d.strategy_label_ru : d.strategy_label_en}</td>
                              <td className="mono muted">{d.direction}</td>
                              <td className="num">{fmtUsd(d.notional_usd, 0)}</td>
                              <td className={`num ${signCls(d.net_pnl_usd)}`}>{fmtUsd(d.net_pnl_usd)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}
        </div>
      )}
      {activeDeal && (
        <PositionSpreadModal
          deal={activeDeal}
          onClose={() => setOpenDealKey(null)}
          onPrev={openDealIdx >= 0 ? () => stepDeal(-1) : undefined}
          onNext={openDealIdx >= 0 ? () => stepDeal(1) : undefined}
          position={openDealIdx >= 0 ? { index: openDealIdx, total: visibleDeals.length } : undefined}
        />
      )}
    </div>
  );
}
