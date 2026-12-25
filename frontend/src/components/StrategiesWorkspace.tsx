import { PoolCounts } from "./PoolCounts";
import { useMemo, useState } from "react";
import {
  fmtBps,
  fmtInt,
  fmtPct,
  fmtUsd,
  fx,
  normalizeSplitLabel,
  num,
  settlementDisplayTStat,
  settlementEffectiveTStat,
  settlementExTop1Bps,
  signCls,
} from "../helpers";
import { useLang } from "../i18n";
import type { AnalyticsPayload, CoinAttributionRow, OverviewPayload, SettlementStat } from "../types";
import { AnalyticsRiskTab } from "./AnalyticsRiskTab";
import { EquityCurveChart, KappaCalibrationChart } from "./Charts";
import { buildCatalogRows, StrategyCatalogTable } from "./StrategyCatalogTable";
import { StrategyDetailModal, type ModalTab } from "./StrategyDetailModal";
import { StrategyGuideSection } from "./StrategyGuidePanel";
import { StrategyShowcase } from "./StrategyShowcase";
import {
  MetaPaperPositionsTable,
  PromotedPoolMiniTable,
  SettlementStudyTable,
  TestnetAuditTable,
  TestnetPerCoinTable,
} from "./StrategiesResearchTables";
import { KpiLabel, SectionTitle } from "./Tooltip";

export type StrategiesSubView = "showcase" | "table" | "guide" | "analytics" | "execution" | "lab";

function toDetailStrategyId(rawId: string): string {
  if (rawId === "spot_perp_paper") return "spot_perp";
  if (rawId === "cross_dex_paper") return "cross_dex";
  if (rawId === "metamodel_paper") return "metamodel";
  if (rawId === "mm_as_sleeve") return "mm_paper_queue";
  return rawId;
}

export type StrategiesSectionMode = "all" | "catalog" | "lab";

export function StrategiesWorkspace({
  data,
  analytics,
  analyticsError,
  proMode,
  section = "all",
  activeSubView,
  onSubViewChange,
  onNavigateAnalytics,
  onNavigateLab,
  onNavigatePipeline,
  onNavigateFund,
  onOpenStrategyPage,
}: {
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  analyticsError: string | null;
  proMode: boolean;
  section?: StrategiesSectionMode;
  activeSubView?: StrategiesSubView;
  onSubViewChange?: (view: StrategiesSubView) => void;
  onNavigateAnalytics?: () => void;
  onNavigateLab?: () => void;
  onNavigatePipeline?: () => void;
  onNavigateFund?: () => void;
  onOpenStrategyPage?: (id: string) => void;
}) {
  const { t, p } = useLang();
  const defaultSubView: StrategiesSubView = section === "lab" ? "execution" : "showcase";
  const [internalSubView, setInternalSubView] = useState<StrategiesSubView>(defaultSubView);
  const subView = activeSubView ?? internalSubView;
  const setSubView = (next: StrategiesSubView) => {
    setInternalSubView(next);
    onSubViewChange?.(next);
  };
  const catalogCount = useMemo(
    () => (section === "catalog" ? buildCatalogRows(data, analytics).length : 0),
    [section, data, analytics],
  );
  const [modalStrategyId, setModalStrategyId] = useState<string | null>(null);
  const [modalInitialTab, setModalInitialTab] = useState<ModalTab>("performance");

  const openStrategyModal = (rawId: string, tab: ModalTab = "performance") => {
    setModalInitialTab(tab);
    setModalStrategyId(toDetailStrategyId(rawId));
  };

  // R&D Lab filters
  const [posQuery, setPosQuery] = useState<string>("");
  const [settlementSplit, setSettlementSplit] = useState<string>("OOS");

  const tnRisk = data?.testnet_risk ?? null;
  const tnRiskNewer =
    tnRisk !== null &&
    (!data?.attribution ||
      ((num(tnRisk.observed_at_ms) ?? 0) > 0 &&
        (num(tnRisk.observed_at_ms) ?? 0) > (num(data?.attribution?.observed_at_ms) ?? 0)));
  const liveTnEquityUsd = tnRiskNewer
    ? (num(tnRisk.oracle_adjusted_equity_usd) ?? num(tnRisk.equity_usd) ?? data?.attribution?.equity_usd)
    : data?.attribution?.equity_usd;
  const liveTnOpenPos = tnRiskNewer
    ? (num(tnRisk.open_positions) ?? data?.attribution?.open_positions_count)
    : data?.attribution?.open_positions_count;

  const mixedAccountWarn =
    typeof data?.attribution?.mixed_account_warning === "string" && data.attribution.mixed_account_warning.trim()
      ? data.attribution.mixed_account_warning.trim()
      : "";
  const liqWarnings = Array.isArray(data?.attribution?.liq_warnings)
    ? (data.attribution.liq_warnings as string[]).filter(Boolean)
    : [];
  const adlWarnings = Array.isArray(data?.attribution?.adl_warnings)
    ? (data.attribution.adl_warnings as string[]).filter(Boolean)
    : [];

  const perCoinAttribution = useMemo(() => {
    const raw = data?.attribution?.per_coin;
    if (!Array.isArray(raw)) return [];
    return [...(raw as CoinAttributionRow[])].sort((a, b) => {
      const aOpen = Math.abs(num(a.position_usd) ?? 0) > 0.01 ? 1 : 0;
      const bOpen = Math.abs(num(b.position_usd) ?? 0) > 0.01 ? 1 : 0;
      if (bOpen !== aOpen) return bOpen - aOpen;
      return Math.abs(num(b.position_usd) ?? 0) - Math.abs(num(a.position_usd) ?? 0);
    });
  }, [data]);

  const paperValues = (data?.paper_ticks ?? []).map((tk) => tk.equity_usd).filter((n) => Number.isFinite(n));
  const metaPosCount = data?.paper_positions?.length ?? 0;
  const paperPositionsFiltered = useMemo(() => {
    const rows = data?.paper_positions ?? [];
    const q = posQuery.trim().toUpperCase();
    return q ? rows.filter((r) => r.coin.toUpperCase().includes(q)) : rows;
  }, [data, posQuery]);

  const { settlementFiltered, verifiedSettlementSet } = useMemo(() => {
    const rows = data?.settlement_stats ?? [];
    const devByKey = new Map<string, SettlementStat>();
    for (const r of rows) {
      const sp = String(r.split ?? "").trim().toUpperCase();
      if (sp === "IS" || sp === "DEV") {
        devByKey.set(`${r.bucket}::${r.strategy}`, r);
      }
    }
    const splitFiltered =
      settlementSplit === "ALL"
        ? rows
        : rows.filter((r) => {
            const sp = String(r.split ?? "").trim().toUpperCase();
            if (settlementSplit === "OOS") return sp === "OOS" || sp === "HOLDOUT";
            if (settlementSplit === "IS") return sp === "IS" || sp === "DEV";
            return sp === settlementSplit;
          });
    const hasMinSample = splitFiltered.some((r) => (num(r.events) ?? 0) >= 10);
    const filtered = hasMinSample
      ? splitFiltered.filter((r) => (num(r.events) ?? 0) >= 10)
      : splitFiltered;
    const anyHasFdrField = rows.some((r) => "fdr_pass" in r && r.fdr_pass !== undefined);
    const isVerified = (r: SettlementStat): boolean => {
      if ((num(r.net_maker_bps) ?? -Infinity) <= 0) return false;
      if (anyHasFdrField ? r.fdr_pass !== true : r.fdr_pass === false) return false;
      if (settlementEffectiveTStat(r) < 2.0) return false;
      const exTop1Bps = settlementExTop1Bps(r);
      if (exTop1Bps !== null && exTop1Bps <= 0) return false;
      if (devByKey.size > 0) {
        const devRow = devByKey.get(`${r.bucket}::${r.strategy}`);
        if (!devRow || (num(devRow.net_maker_bps) ?? -Infinity) <= 0) return false;
      }
      return true;
    };
    const verified = new Set<SettlementStat>();
    for (const r of filtered) {
      if (isVerified(r)) verified.add(r);
    }
    const sorted = [...filtered]
      .sort(
        (a, b) =>
          Number(verified.has(b)) - Number(verified.has(a)) ||
          (num(b.net_maker_bps) ?? -Infinity) - (num(a.net_maker_bps) ?? -Infinity) ||
          settlementEffectiveTStat(b) - settlementEffectiveTStat(a),
      )
      .slice(0, 16);
    return { settlementFiltered: sorted, verifiedSettlementSet: verified };
  }, [data, settlementSplit]);

  const settlementDegradedMeta = data?.settlement_last_attempt?.degraded
    ? data.settlement_last_attempt
    : data?.settlement_meta?.degraded
      ? data.settlement_meta
      : null;

  const kappaBlock =
    Object.keys(data?.mm_calibration ?? {}).length === 0 ? (
      <section className="card muted">
        {t(
          "Avellaneda–Stoikov κ calibration curves will appear after the daily calibration job runs.",
          "Кривые калибровки κ Avellaneda–Stoikov появятся после выполнения суточной задачи калибровки.",
        )}
      </section>
    ) : (
      <div className="grid-2">
        {Object.values(data?.mm_calibration ?? {}).map((cal) => (
          <section className="card" key={cal.coin}>
            <div className="section-header">
              <SectionTitle k="secKappa" suffix={` (${cal.coin})`} />
              <div className="filter-row">
                {cal.calibration_ok === false && (
                  <span className="badge badge-warn">{t("Low sample / fallback", "Малая выборка")}</span>
                )}
                <span className="badge badge-cyan">R² = {fx(cal.r2_fit, 3)}</span>
              </div>
            </div>
            <KappaCalibrationChart cal={cal} />
            <div className="kpi-sub" style={{ marginTop: 8 }}>
              κ = {fx(cal.kappa_per_bp, 3, "/bp")} · σ_τ = {fmtBps(cal.empirical_sigma_tau_bps, 2)} ·{" "}
              {t("Min half-spread", "Мин. полуспред")} = {fmtBps(cal.implied_min_half_spread_bps, 2)} ·{" "}
              {cal.trades_count} {p(cal.trades_count, "trade", "trades", "сделка", "сделки", "сделок")}
            </div>
          </section>
        ))}
      </div>
    );

  return (
    <div className="stack" data-testid={section === "lab" ? "lab-workspace" : "strategies-workspace"}>
      {section === "lab" ? (
        <section
          className="card"
          style={{ padding: "12px 16px", borderLeft: "3px solid rgba(245, 158, 11, 0.7)" }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <h2 className="section-title">
                  {t("🧪 Testnet Execution & R&D Sandbox", "🧪 Полигон Testnet и Лаборатория R&D")}
                </h2>
                <span className="badge badge-warn">
                  {t("0% Autopilot Weight · Isolated", "0% вес в Автопилоте · Изолировано")}
                </span>
              </div>
              <div className="section-sub">
                {t(
                  "Live Testnet ALO order execution, market-making calibration, and observation-only research archives",
                  "Боевой полигон исполнения ALO-ордеров на Testnet, калибровка маркет-мейкинга и наблюдательный архив R&D",
                )}
              </div>
            </div>
            <div className="subtabs" role="group" aria-label={t("Lab sections", "Разделы полигона")}>
              <button
                type="button"
                className={`subtab ${subView === "execution" ? "subtab-active" : ""}`}
                onClick={() => setSubView("execution")}
              >
                {t("⚡ Testnet & Market Making", "⚡ Боевой тест (Testnet & MM)")}
              </button>
              <button
                type="button"
                className={`subtab ${subView === "lab" ? "subtab-active" : ""}`}
                onClick={() => setSubView("lab")}
              >
                {t("🔬 R&D Lab", "🔬 Лаборатория R&D")}
              </button>
            </div>
          </div>
        </section>
      ) : section === "catalog" ? (
        <section className="sc2-heading">
          <div className="sc2-title">
            <h2>
              {t("Strategy catalog", "Каталог стратегий")}
              {proMode && catalogCount > 0 && (
                <span className="sc2-count">
                  {t("", "Доступно ")}
                  {catalogCount} {p(catalogCount, "strategy", "strategies", "стратегия", "стратегии", "стратегий")}
                </span>
              )}
            </h2>
            <p>
              {proMode
                ? t(
                    "Quant and DeFi strategies of the demo fund with automatic risk management.",
                    "Количественные и DeFi стратегии демофонда. Автоматическое управление рисками.",
                  )
                : t(
                    "Demo-fund strategies with automatic management. Select one to see how it works and what can go wrong.",
                    "Стратегии демофонда с автоматическим управлением. Выберите, чтобы узнать, как она работает и чем рискует.",
                  )}
            </p>
          </div>
          <div className="controls">
            <div className="subtabs" role="group" aria-label={t("Strategies sections", "Разделы стратегий")}>
              <button
                type="button"
                className={`subtab ${subView === "showcase" ? "subtab-active" : ""}`}
                onClick={() => setSubView("showcase")}
              >
                {t("Catalog", "Каталог")}
              </button>
              <button
                type="button"
                className={`subtab ${subView === "table" ? "subtab-active" : ""}`}
                onClick={() => setSubView("table")}
              >
                {t("Metrics table", "Таблица метрик")}
              </button>
              <button
                type="button"
                className={`subtab ${subView === "guide" ? "subtab-active" : ""}`}
                onClick={() => setSubView("guide")}
              >
                {t("Strategy Guide", "Описание стратегий")}
              </button>
            </div>
            {onNavigateAnalytics && (
              <button type="button" className="btn btn-sm" onClick={onNavigateAnalytics}>
                {t("Risk & return", "Доходность и риски")}
              </button>
            )}
            {onNavigateLab && (
              <button type="button" className="btn btn-sm" onClick={onNavigateLab}>
                {t("Sandbox", "Полигон")}
              </button>
            )}
          </div>
        </section>
      ) : (
        <div className="subtabs" role="group" aria-label={t("Strategies sections", "Разделы стратегий")}>
          <button
            type="button"
            className={`subtab ${subView === "showcase" ? "subtab-active" : ""}`}
            onClick={() => setSubView("showcase")}
          >
            {t("Strategy Table", "Таблица стратегий")}
          </button>
          <button
            type="button"
            className={`subtab ${subView === "guide" ? "subtab-active" : ""}`}
            onClick={() => setSubView("guide")}
          >
            {t("Strategy Guide", "Описание стратегий")}
          </button>
          <button
            type="button"
            className={`subtab ${subView === "analytics" ? "subtab-active" : ""}`}
            onClick={() => setSubView("analytics")}
          >
            {t("Comparison & Risk", "Сравнение и риски")}
          </button>
          <button
            type="button"
            className={`subtab ${subView === "execution" ? "subtab-active" : ""}`}
            onClick={() => setSubView("execution")}
          >
            {t("Testnet & Market Making", "Боевой тест (Testnet & MM)")}
          </button>
          <button
            type="button"
            className={`subtab ${subView === "lab" ? "subtab-active" : ""}`}
            onClick={() => setSubView("lab")}
          >
            {t("🔬 R&D Lab", "🔬 Лаборатория R&D")}
          </button>
        </div>
      )}

      {/* 1. Strategy catalog: plain showcase (default) and the full metrics table */}
      {subView === "showcase" && section === "catalog" && (
        <StrategyShowcase
          data={data}
          analytics={analytics}
          proMode={proMode}
          onOpenModal={openStrategyModal}
          onOpenGuide={() => setSubView("guide")}
          onNavigateFund={onNavigateFund}
          onOpenStrategy={onOpenStrategyPage}
        />
      )}
      {(subView === "table" || (subView === "showcase" && section !== "catalog")) && (
        <StrategyCatalogTable
          key={proMode ? "pro" : "simple"}
          compact={section === "catalog" && !proMode}
          data={data}
          analytics={analytics}
          proMode={proMode}
          liveTnEquityUsd={liveTnEquityUsd}
          onOpenModal={openStrategyModal}
          onOpenGuide={() => setSubView("guide")}
          onNavigateLab={onNavigateLab ?? (() => setSubView("execution"))}
        />
      )}

      {/* 1b. Plain-Language Strategy Guide */}
      {subView === "guide" && (
        <StrategyGuideSection
          data={data}
          analytics={analytics}
          onOpenDetail={(id) => openStrategyModal(id, "performance")}
        />
      )}

      {/* 2. Analytics & Risk */}
      {subView === "analytics" && (
        <AnalyticsRiskTab analytics={analytics} overview={data} analyticsError={analyticsError} />
      )}

      {/* 3. Testnet & Market Making */}
      {subView === "execution" && (
        <div className="stack">
          {(mixedAccountWarn || liqWarnings.length > 0 || adlWarnings.length > 0) && (
            <div className="alert-banner" role="alert">
              {mixedAccountWarn && (
                <div>
                  <strong>{t("Account Hygiene:", "Гигиена аккаунта:")}</strong> {mixedAccountWarn}
                </div>
              )}
              {liqWarnings.length > 0 && (
                <div>
                  <strong>{t("Liquidation Warnings:", "Риск ликвидации:")}</strong> {liqWarnings.join(" · ")}
                </div>
              )}
              {adlWarnings.length > 0 && (
                <div>
                  <strong>{t("ADL Queue Warnings:", "Очередь ADL:")}</strong> {adlWarnings.join(" · ")}
                </div>
              )}
            </div>
          )}

          <section className="kpi-grid">
            <div className="card">
              <KpiLabel k="kpiTnEquity" />
              <div className="kpi-value">{fmtUsd(liveTnEquityUsd)}</div>
              <div className="kpi-sub">
                {t("Open pos", "Открыто поз.")}: {String(liveTnOpenPos ?? "—")} · {t("Fills", "Исполнений")}:{" "}
                {String(data?.attribution?.total_fills ?? "—")}
              </div>
            </div>
            <div className="card">
              <KpiLabel k="kpiMakerAlo" />
              {(() => {
                const makerPct = num(data?.attribution?.maker_volume_share_pct);
                const makerCls = makerPct === null ? "" : makerPct >= 80 ? "pos" : makerPct < 50 ? "warn" : "";
                return (
                  <div className={`kpi-value ${makerCls}`.trim()}>
                    {fmtPct(data?.attribution?.maker_volume_share_pct, 1, false)}
                  </div>
                );
              })()}
              <div className="kpi-sub">
                {t("ALO fill, all time", "Исп. ALO за всё время")} {fmtPct(data?.attribution?.real_alo_fill_rate_pct, 1, false)}, {t("7 days", "за 7 дней")} {fmtPct(data?.attribution?.alo_fill_rate_7d_pct, 1, false)} ·{" "}
                {t("Fee", "Комиссия")} {fmtBps(data?.attribution?.effective_fee_bps, 2)}
              </div>
            </div>
            <div className="card">
              <KpiLabel k="kpiNetAttr" />
              <div className={`kpi-value ${signCls(data?.attribution?.net_attributed_pnl_usd)}`}>
                {fmtUsd(data?.attribution?.net_attributed_pnl_usd)}
              </div>
              <div className="kpi-sub">
                {t("VW Markout", "VW маркаут")} {fmtBps(data?.attribution?.vw_markout_bps, 2)}
              </div>
            </div>
            <div className="card">
              <KpiLabel k="kpiApiQuota" />
              <div className="kpi-value">{String(data?.attribution?.api_quota_health ?? "—")}</div>
              <div className="kpi-sub">
                {t("Min liq dist", "Мин. до ликв.")} {fmtPct(data?.attribution?.min_liq_distance_pct, 1, false)} ·{" "}
                {t("Volume", "Объём")} {fmtUsd(data?.attribution?.total_volume_usd)}
              </div>
            </div>
          </section>

          {tnRisk && (
            <section className="kpi-grid">
              <div className="card">
                <KpiLabel k="kpiTnDrawdown" />
                <div className={`kpi-value ${(num(tnRisk.drawdown_pct) ?? 0) >= 3 ? "neg" : ""}`}>
                  {fmtPct(tnRisk.drawdown_pct, 2, false)}
                </div>
                <div className="kpi-sub">
                  HWM {fmtUsd(tnRisk.high_water_mark_usd)}
                  {num(tnRisk.kill_switch_drawdown_pct) !== null
                    ? ` · ${t("Limit", "Лимит")} ${fmtPct(tnRisk.kill_switch_drawdown_pct, 1, false)}`
                    : ""}
                  {num(tnRisk.drawdown_from_peak_pct) !== null &&
                  (num(tnRisk.drawdown_from_peak_pct) ?? 0) > (num(tnRisk.drawdown_pct) ?? 0) + 0.05
                    ? ` · ${t("Peak DD", "От пика")} ${fmtPct(tnRisk.drawdown_from_peak_pct, 2, false)}`
                    : ""}
                </div>
              </div>
              <div className="card">
                <KpiLabel k="kpiTnFreeMargin" />
                <div className="kpi-value">{fmtUsd(tnRisk.free_margin_usd)}</div>
                <div className="kpi-sub">
                  {t("Gross lev", "Валовое плечо")} {fx(tnRisk.gross_leverage, 2, "x")}
                </div>
              </div>
              <div className="card">
                <KpiLabel k="kpiTnOrphanRisk" />
                {(() => {
                  const orphanCount =
                    typeof tnRisk.orphan_positions === "number"
                      ? tnRisk.orphan_positions
                      : tnRisk.orphan_positions && typeof tnRisk.orphan_positions === "object"
                        ? Object.keys(tnRisk.orphan_positions).length
                        : 0;
                  const unmanagedCount = num(tnRisk.unmanaged_orphan_positions) ?? orphanCount;
                  return (
                    <>
                      <div className={`kpi-value ${unmanagedCount > 0 ? "warn" : ""}`.trim()}>
                        {fmtUsd(tnRisk.orphan_notional_usd)}
                      </div>
                      <div className="kpi-sub">
                        {t("Orphan pos", "Сирот")}: {orphanCount}
                      </div>
                    </>
                  );
                })()}
              </div>
              <div className="card">
                <KpiLabel k="kpiTnMarkOracle" />
                <div className={`kpi-value ${Math.abs(num(tnRisk.max_mark_oracle_dev_pct) ?? 0) >= 2.0 ? "warn" : ""}`}>
                  {fmtPct(tnRisk.max_mark_oracle_dev_pct, 2, false)}
                </div>
                <div className="kpi-sub">
                  {tnRisk.max_mark_oracle_dev_coin
                    ? `${t("Coin", "Монета")}: ${tnRisk.max_mark_oracle_dev_coin}`
                    : t("All marks aligned", "Марк и оракул синхронны")}
                </div>
              </div>
            </section>
          )}

          <section className="card">
            <div className="section-header">
              <SectionTitle k="secPerCoin" />
              <span className="section-sub">
                {perCoinAttribution.length}{" "}
                {p(
                  perCoinAttribution.length,
                  "tracked coin",
                  "tracked coins",
                  "отслеживаемая монета",
                  "отслеживаемые монеты",
                  "отслеживаемых монет",
                )}
              </span>
            </div>
            <TestnetPerCoinTable rows={perCoinAttribution} />
          </section>

          <section className="card">
            <div className="section-header">
              <SectionTitle k="secAudit" />
              <span className="section-sub">
                {t("Newest first from hl_testnet_audit.jsonl", "Сначала новые, из hl_testnet_audit.jsonl")}
              </span>
            </div>
            <TestnetAuditTable rows={data?.testnet_audit_recent ?? []} />
          </section>

          {proMode ? (
            kappaBlock
          ) : (
            <details className="details-pro">
              <summary>
                {t(
                  "📐 Show Avellaneda–Stoikov κ microstructure calibration curves",
                  "📐 Показать кривые микроструктурной калибровки κ (Avellaneda–Stoikov)",
                )}
              </summary>
              <div style={{ marginTop: 12 }}>{kappaBlock}</div>
            </details>
          )}
        </div>
      )}

      {/* 4. R&D Lab (Promoted Neutral Alpha Pool + Metamodel + 52d Settlement OOS Study) */}
      {subView === "lab" && (
        <div className="stack">
          <section className="card" style={{ padding: "12px 16px" }}>
            <div className="section-sub">
              {t(
                "🔬 Research & Archive: Daily-replenished Promoted Neutral Alpha Pool (isolated 8-feature sandbox), observation-only 6-family Metamodel, and 52-day :00 hourly funding settlement OOS study.",
                "🔬 Лабораторный архив R&D: ежедневно пополняемый пул отобранных нейтральных альф (изолированная 8-признаковая песочница), наблюдательная 6-семейная Метамодель и 52-дневное исследование расчётов :00 фандинга.",
              )}
            </div>
          </section>

          {(() => {
            const pool = data?.promoted_alpha_pool_summary;
            const poolSleeve = data?.promoted_alpha_pool_paper;
            const poolModels = pool?.models ?? [];
            const tiers = pool?.tier_counts ?? {};
            return (
              <section className="card" data-testid="promoted-alpha-pool-panel">
                <div className="section-header">
                  <div>
                    <h3 className="section-title">
                      {t("🧬 Daily Promoted Neutral Alpha Pool", "🧬 Ежедневный пул нейтральных альф")}
                    </h3>
                    <div className="section-sub">
                      {t(
                        "Participant strategies promoted after T0 deep gates, novelty >=45°, and progressive 1d/7d/14d forward holds",
                        "Стратегии участников, прошедшие T0-гейты, новизну >=45° и прогрессивный 1д/7д/14д форвард-холд",
                      )}
                      {pool?.last_replenished_date_utc
                        ? ` · ${t("Last sync", "Последнее пополнение")}: ${pool.last_replenished_date_utc}`
                        : ""}
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                    <span className="badge badge-cyan"><PoolCounts pool={pool} /></span>
                    <span className="badge">
                      Shadow {tiers.shadow ?? 0} · Sandbox {tiers.sandbox ?? 0} · Core {tiers.core ?? 0}
                    </span>
                    {(pool?.quarantined_models ?? 0) > 0 && (
                      <span className="badge badge-warn">
                        {t("Quarantined", "Карантин")}: {pool?.quarantined_models}
                      </span>
                    )}
                    {pool && pool.internal_netting_pct > 0 && (
                      <span className="badge badge-ok">
                        {t("Netting", "Неттинг")}: {fx(pool.internal_netting_pct, 1, "%")}
                      </span>
                    )}
                    {poolSleeve && (
                      <span className={`badge ${signCls(poolSleeve.total_return_pct)}`}>
                        {fmtUsd(poolSleeve.equity_usd)} ({fmtPct(poolSleeve.total_return_pct)})
                      </span>
                    )}
                    {pool?.graduation && (() => {
                      const g = pool.graduation;
                      const stageLabel =
                        g.stage === "core" ? "Core" : g.stage === "sandbox" ? "Sandbox" : "Shadow";
                      const badgeCls =
                        g.stage === "core" ? "badge-ok" : g.stage === "sandbox" ? "badge-cyan" : "badge-warn";
                      const capTxt =
                        g.cap_weight_pct > 0
                          ? `${t("cap", "лимит")} ${fx(g.cap_weight_pct, 0, "%")}`
                          : "0%";
                      const liveAp = num(g.autopilot_actual_weight_pct);
                      return (
                        <span className={`badge ${badgeCls}`} data-testid="promoted-pool-graduation-badge">
                          {t("Autopilot", "Автопилот")}: {stageLabel} ({capTxt}
                          {liveAp !== null ? ` · ${t("now", "сейчас")} ${fx(liveAp, 1, "%")}` : ""})
                        </span>
                      );
                    })()}
                    {onNavigatePipeline && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={onNavigatePipeline}
                      >
                        {t("Visual Pipeline 0→Prod →", "Конвейер 0→Прод →")}
                      </button>
                    )}
                  </div>
                </div>
                {pool?.graduation && (() => {
                  const g = pool.graduation;
                  const sbReq = g.sandbox_thresholds;
                  const coreReq = g.core_thresholds;
                  const hSuffix = t("h", "ч");
                  const targetH =
                    g.stage === "shadow"
                      ? (sbReq?.min_hours ?? 48)
                      : g.stage === "sandbox"
                        ? (coreReq?.min_hours ?? 168)
                        : (coreReq?.min_hours ?? 168);
                  const targetModels =
                    g.stage === "shadow"
                      ? (sbReq?.min_models ?? 2)
                      : (coreReq?.min_models ?? 3);
                  const readyModels =
                    g.stage === "shadow" ? g.sandbox_or_core_active_models : g.core_active_models;
                  const nextLabel =
                    g.next_stage === "sandbox"
                      ? `Sandbox (${t("up to", "до")} ${fx(g.next_stage_cap_weight_pct ?? 6, 0, "%")})`
                      : g.next_stage === "core"
                        ? `Core (${t("up to", "до")} ${fx(g.next_stage_cap_weight_pct ?? 15, 0, "%")})`
                        : null;
                  return (
                    <div
                      className="mono muted"
                      data-testid="promoted-pool-graduation-strip"
                      style={{
                        fontSize: 12,
                        marginBottom: 10,
                        display: "flex",
                        gap: 12,
                        flexWrap: "wrap",
                        alignItems: "center",
                      }}
                    >
                      <span>
                        {t("Graduation ladder", "Лестница допуска")}: Shadow 0% → Sandbox ({fx(sbReq?.min_hours ?? 48, 0, hSuffix)}+,{" "}
                        {t("up to", "до")} {fx(sbReq?.cap_weight_pct ?? 6, 0, "%")}) → Core (
                        {fx(coreReq?.min_hours ?? 168, 0, hSuffix)}+, {t("up to", "до")}{" "}
                        {fx(coreReq?.cap_weight_pct ?? 15, 0, "%")})
                      </span>
                      {pool.fund_policy_blocked && (
                        <span>{t("Risk policy excludes this pool", "Политика риска исключает пул")}</span>
                      )}
                      {nextLabel && (
                        <span>
                          {t("Next", "Далее")} {nextLabel}: {fx(g.sleeve_live_hours, 0, hSuffix)}/{fx(targetH, 0, hSuffix)} ·{" "}
                          {t("tier models", "моделей уровня")} {readyModels}/{targetModels}
                        </span>
                      )}
                    </div>
                  );
                })()}
                <PromotedPoolMiniTable models={poolModels} />
              </section>
            );
          })()}

          <section className="kpi-grid">
            <div className="card">
              <KpiLabel k="kpiMetaEquity" />
              <div className="kpi-value">{fmtUsd(data?.paper?.equity_usd)}</div>
              <div className="kpi-sub">
                {fmtPct(data?.paper?.return_pct)} · {data?.paper?.active_positions ?? 0} {t("pos", "поз.")} ·{" "}
                {data?.paper?.ticks ?? 0} {p(data?.paper?.ticks ?? 0, "tick", "ticks", "тик", "тика", "тиков")}
              </div>
            </div>
          </section>

          <div className="grid-2">
            <section className="card">
              <div className="section-header">
                <SectionTitle k="secEquityCurve" />
                <span className="section-sub">
                  {t(
                    "Multi-CEX (Bybit/Binance/OKX) + HL XS · Observation-Only (5.0 bps)",
                    "Мульти-CEX (Bybit/Binance/OKX) + HL XS · наблюдение (5.0 bps)",
                  )}
                </span>
              </div>
              <EquityCurveChart
                values={paperValues}
                initialValue={data?.paper?.starting_capital_usd}
                totalTicks={data?.paper?.ticks}
              />
            </section>

            <section className="card">
              <div className="section-header">
                <SectionTitle k="secSettlement" />
                <div className="filter-row">
                  <span className="section-sub">
                    {fx(data?.settlement_meta?.span_days, 0, t("d", "д"))} ·{" "}
                    {fmtInt(data?.settlement_meta?.total_settlement_events)}{" "}
                    {p(data?.settlement_meta?.total_settlement_events ?? 0, "event", "events", "событие", "события", "событий")}
                  </span>
                  <select
                    className="select"
                    aria-label={t("Settlement study split", "Выборка исследования расчётов")}
                    value={settlementSplit}
                    onChange={(e) => setSettlementSplit(e.target.value)}
                  >
                    <option value="OOS">{t("OOS only", "Только OOS")}</option>
                    <option value="IS">{t("IS only", "Только IS")}</option>
                    <option value="ALL">{t("All splits", "Все выборки")}</option>
                  </select>
                </div>
              </div>
              {settlementDegradedMeta && (
                <div className="alert-banner" role="status" style={{ marginBottom: 10 }}>
                  <span className="badge badge-warn" style={{ marginRight: 8 }}>
                    {t("Degraded collection", "Неполный сбор")}
                  </span>
                  {num(settlementDegradedMeta.coins_collected) !== null &&
                  num(settlementDegradedMeta.coins_requested) !== null
                    ? t(
                        `Last run collected ${settlementDegradedMeta.coins_collected}/${settlementDegradedMeta.coins_requested} coins (<80%); retaining last complete OOS snapshot.`,
                        `Последний запуск собрал ${settlementDegradedMeta.coins_collected}/${settlementDegradedMeta.coins_requested} монет (<80%); сохранён последний полный OOS-снимок.`,
                      )
                    : t(
                        "Last settlement collection was incomplete (<80% universe); retaining last complete OOS snapshot.",
                        "Последний сбор данных расчётов был неполным (<80% выборки); сохранён последний полный OOS-снимок.",
                      )}
                </div>
              )}
              <SettlementStudyTable
                rows={settlementFiltered}
                verifiedSet={verifiedSettlementSet}
                normalizeSplitLabel={normalizeSplitLabel}
                displayTStat={settlementDisplayTStat}
              />
            </section>
          </div>

          <section className="card">
            <div className="section-header">
              <div>
                <SectionTitle k="secMetaPositions" />
                <div className="section-sub">
                  {metaPosCount}{" "}
                  {p(
                    metaPosCount,
                    "active HL × CEX position sorted by |HL weight|",
                    "active HL × CEX positions sorted by |HL weight|",
                    "активная позиция HL × CEX, отсортировано по |весу HL|",
                    "активные позиции HL × CEX, отсортировано по |весу HL|",
                    "активных позиций HL × CEX, отсортировано по |весу HL|",
                  )}
                </div>
              </div>
              <input
                className="input"
                placeholder={t("Filter coin (e.g. BTC, ETH)", "Фильтр по монете (напр. BTC, ETH)")}
                value={posQuery}
                onChange={(e) => setPosQuery(e.target.value)}
              />
            </div>
            <MetaPaperPositionsTable rows={paperPositionsFiltered} />
          </section>
        </div>
      )}

      {modalStrategyId && (
        <StrategyDetailModal
          strategyId={modalStrategyId}
          initialTab={modalInitialTab}
          onClose={() => setModalStrategyId(null)}
        />
      )}
    </div>
  );
}
