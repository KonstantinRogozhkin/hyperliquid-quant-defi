import { FundSummary } from "./FundSummary";
import { FundPace } from "./FundPace";
import { useMemo, useState } from "react";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { fundDeals, matchesSleeveSelection } from "../fundDeals";
import { sleeveDisplayName } from "../strategyGuides";
import type { AnalyticsPayload, OverviewPayload } from "../types";
import { CapitalPaybackTab } from "./CapitalPaybackTab";
import { LiveAccountTab } from "./LiveAccountTab";
import { LivePnlBoard } from "./LivePnlBoard";
import { OpenDealsSection } from "./OpenDealsSection";

export type AccountScope = "real" | "demo";
export type DemoSubTab = "summary" | "pnl" | "payback";

const ALLOC_COLORS = ["#38bdf8", "#10b981", "#a855f7", "#f59e0b", "#ec4899", "#22d3ee", "#94a3b8"];

const humanSleeveName = sleeveDisplayName;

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
  const [dealStratFilter, setDealStratFilter] = useState<string>("all");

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

  const deals = useMemo(() => fundDeals(data, num(primaryPayback?.open_positions_count)), [data, primaryPayback]);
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
        <LiveAccountTab viewMode="wallet" proMode={proMode} />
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
                      {t("Surplus", "Сверх старта")} {fmtSignedUsd(primaryPayback.profit_above_start_usd)}
                    </span>
                  ) : primaryPayback.status_code === "in_cash_waiting" &&
                    (num(primaryPayback.breakeven_required_usd) ?? 0) <= 0.01 ? (
                    <span className="muted">{t("At Par ($0)", "Без просадки ($0)")}</span>
                  ) : (
                    <span className="warn">
                      {t("To breakeven", "До нуля")} {fmtSignedUsd(primaryPayback.breakeven_required_usd)}
                    </span>
                  )}
                </span>
                <span className={`mono ${signCls(primaryPayback.net_carry_per_day_usd)}`}>
                  {t("Estimated net carry", "Прогноз чистого кэрри")}: {fmtSignedUsd(primaryPayback.net_carry_per_day_usd)}/{t("d", "д")} (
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
                  ? `${t("Start", "Старт")} ${fmtUsd(demoStart, 0)} (${fmtSignedUsd(demoDelta)})`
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
                  {fmtInt(deals.dealCount)} {t("active", "акт.")}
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
                  {t("ALO fill, all time", "Исп. ALO за всё время")} {fmtPct(data?.attribution?.real_alo_fill_rate_pct, 1, false)}, {t("7 days", "за 7 дней")} {fmtPct(data?.attribution?.alo_fill_rate_7d_pct, 1, false)}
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
              {simpleFund ? t("Open positions", "Открытые сделки") : t("Active Deals & Allocation", "Открытые сделки и структура")} ({fmtInt(deals.dealCount)})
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
                    "Click a sleeve to filter active deals · weights are reviewed every hour",
                    "Нажмите на стратегию для фильтра сделок · веса пересматриваются каждый час",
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
            <OpenDealsSection
              data={data}
              deals={deals}
              simpleFund={simpleFund}
              stratFilter={dealStratFilter}
              onStratFilterChange={setDealStratFilter}
              onNavigateRadar={onNavigateRadar}
              onNavigateStrategies={onNavigateStrategies}
              initialDealKey={initialDealKey}
              onInitialDealConsumed={onInitialDealConsumed}
            />
          )}
        </div>
      )}
    </div>
  );
}
