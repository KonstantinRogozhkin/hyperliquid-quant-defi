import { useMemo, useState } from "react";
import {
  fmtBps,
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
import { StrategyDetailModal } from "./StrategyDetailModal";
import { KpiLabel, SectionTitle, Th } from "./Tooltip";

export type StrategiesSubView = "showcase" | "analytics" | "execution" | "lab";

const STRATEGY_DESCRIPTIONS: Record<string, { en: string; ru: string }> = {
  autopilot: {
    en: "Dynamic allocator balancing capital across delta-neutral sleeves, HLP Vault, and Tier-0 lending.",
    ru: "Автопилот капитала: распределяет средства между дельта-нейтральными стратегиями, HLP и лендингом.",
  },
  spot_perp: {
    en: "Buys Spot and shorts Perpetual on the same Hyperliquid account — zero cross-chain bridge risk.",
    ru: "Покупка спота + шорт фьючерса на едином счёте Hyperliquid без риска кроссчейн-мостов.",
  },
  spot_perp_paper: {
    en: "Buys Spot and shorts Perpetual on the same Hyperliquid account — zero cross-chain bridge risk.",
    ru: "Покупка спота + шорт фьючерса на едином счёте Hyperliquid без риска кроссчейн-мостов.",
  },
  hip3_paper: {
    en: "Captures funding rate spreads on equities (NVDA, MU) between builders inside HyperCore L1.",
    ru: "Зарабатывает разницу фандинга на акциях (NVDA, MU) между площадками внутри Hyperliquid.",
  },
  cross_dex: {
    en: "Delta-neutral funding carry between Hyperliquid, Lighter, and Extended with L2 slippage checks.",
    ru: "Арбитраж ставок финансирования между Hyperliquid, Lighter и Extended с контролем стакана L2.",
  },
  cross_dex_paper: {
    en: "Delta-neutral funding carry between Hyperliquid, Lighter, and Extended with L2 slippage checks.",
    ru: "Арбитраж ставок финансирования между Hyperliquid, Lighter и Extended с контролем стакана L2.",
  },
  cex_dex_paper: {
    en: "Pairs Hyperliquid passive maker quotes against Binance, Bybit, and OKX perpetual hedges.",
    ru: "Связка лимитных заявок на Hyperliquid с хеджем на крупнейших CEX (Binance, Bybit, OKX).",
  },
  stat_arb_paper: {
    en: "Market-neutral mean-reversion pairs trading on liquid Hyperliquid tokens with beta neutralization.",
    ru: "Рыночно-нейтральная парная торговля (возврат к среднему) внутри Hyperliquid с нулевой бетой.",
  },
  metamodel: {
    en: "Observation-only 6-family HL × CEX quantitative ensemble audited with real 5 bps BBO execution drag.",
    ru: "Наблюдательный ансамбль из 6 семейств сигналов HL × CEX с реальным учётом 5 bps издержек стакана.",
  },
  metamodel_paper: {
    en: "Observation-only 6-family HL × CEX quantitative ensemble audited with real 5 bps BBO execution drag.",
    ru: "Наблюдательный ансамбль из 6 семейств сигналов HL × CEX с реальным учётом 5 bps издержек стакана.",
  },
  testnet_alo_live: {
    en: "Live order execution testbed on Hyperliquid Testnet verifying pure post-only ALO maker fills.",
    ru: "Боевой полигон исполнения лимитных мейкер-заявок (ALO) и риск-лимитов на Hyperliquid Testnet.",
  },
  mm_paper_queue: {
    en: "Avellaneda–Stoikov limit-order queue simulator measuring 5s adverse selection and fill probability.",
    ru: "Симулятор очереди лимитных заявок Avellaneda–Stoikov (оценка 5с маркаута и вероятности исполнения).",
  },
};

const EXPERIMENTAL_SHOWCASE_IDS = new Set(["metamodel_paper", "testnet_alo_live", "mm_paper_queue"]);

function isExpShowcase(id?: string, flag?: boolean, data?: OverviewPayload | null): boolean {
  if (id && data?.autopilot?.sleeves) {
    const aliases =
      id === "metamodel_paper"
        ? ["metamodel_paper", "metamodel"]
        : id === "mm_paper_queue"
          ? ["mm_paper_queue", "mm_as_sleeve"]
          : [id];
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
  if (typeof flag === "boolean") return flag;
  return typeof id === "string" && EXPERIMENTAL_SHOWCASE_IDS.has(id);
}

function toDetailStrategyId(rawId: string): string {
  if (rawId === "spot_perp_paper") return "spot_perp";
  if (rawId === "cross_dex_paper") return "cross_dex";
  if (rawId === "metamodel_paper") return "metamodel";
  return rawId;
}

export function StrategiesWorkspace({
  data,
  analytics,
  analyticsError,
  proMode,
}: {
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  analyticsError: string | null;
  proMode: boolean;
}) {
  const { lang, t, p } = useLang();
  const [subView, setSubView] = useState<StrategiesSubView>("showcase");
  const [modalStrategyId, setModalStrategyId] = useState<string | null>(null);

  // R&D Lab filters
  const [posQuery, setPosQuery] = useState<string>("");
  const [settlementSplit, setSettlementSplit] = useState<string>("OOS");

  const paybackRows = data?.payback?.strategies ?? [];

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
    <div className="stack" data-testid="strategies-workspace">
      <div className="subtabs" role="group" aria-label={t("Strategies sections", "Разделы стратегий")}>
        <button
          type="button"
          className={`subtab ${subView === "showcase" ? "subtab-active" : ""}`}
          onClick={() => setSubView("showcase")}
        >
          {t("Strategy Vaults", "Витрина стратегий")}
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

      {/* 1. Strategy Vault Showcase */}
      {subView === "showcase" && (() => {
        const coreRowsRaw = paybackRows.filter((r) => !isExpShowcase(r.strategy_id, r.is_experimental, data));
        const expRows = paybackRows.filter((r) => isExpShowcase(r.strategy_id, r.is_experimental, data));
        const coreRows = coreRowsRaw.length > 0 ? coreRowsRaw : paybackRows;
        const renderShowcaseCard = (row: (typeof paybackRows)[number], isExp = false) => {
          const desc = STRATEGY_DESCRIPTIONS[row.strategy_id];
          const badgeCls =
            row.status_code === "in_profit"
              ? "badge-ok"
              : row.is_live || isExp
                ? "badge-warn"
                : "badge-cyan";
          return (
            <article key={row.strategy_id} className="strategy-card">
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                  <strong style={{ fontSize: 15 }}>
                    {isExp ? "🧪 " : ""}
                    {lang === "ru" ? row.label_ru : row.label_en}
                  </strong>
                  <span className={`badge ${badgeCls}`}>
                    {row.is_live ? "⚡ Testnet Live" : lang === "ru" ? row.status_ru : row.status_en}
                  </span>
                </div>
                <p className="muted" style={{ fontSize: 12.5, margin: "8px 0 0" }}>
                  {desc ? (lang === "ru" ? desc.ru : desc.en) : lang === "ru" ? row.status_ru : row.status_en}
                </p>
              </div>

              <div className="grid-2" style={{ gap: 8, marginBottom: 0, gridTemplateColumns: "1fr 1fr" }}>
                <div>
                  <div className="kpi-label">{t("Current / Target APR", "Текущий / Цел. APR")}</div>
                  <div className={`mono ${signCls(row.current_net_apr_pct)}`} style={{ fontWeight: 700 }}>
                    {fmtPct(row.current_net_apr_pct, 1)}{" "}
                    <span className="muted" style={{ fontWeight: 400 }}>
                      / {fmtPct(row.target_working_apr_pct, 0)}
                    </span>
                  </div>
                </div>
                <div>
                  <div className="kpi-label">{t("Capital", "Капитал")}</div>
                  <div className="mono" style={{ fontWeight: 700 }}>
                    {fmtUsd(row.current_equity_usd, 0)}
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span className="muted mono" style={{ fontSize: 12 }}>
                  {t("Positions", "Позиций")}: {row.open_positions_count} ·{" "}
                  {t("Payback", "Окупаемость")}: {fx(row.fees_recovered_pct, 0, "%")}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setModalStrategyId(toDetailStrategyId(row.strategy_id))}
                >
                  {t("Details →", "Подробнее →")}
                </button>
              </div>
            </article>
          );
        };

        return (
          <div className="stack">
            <div className="strategy-grid">{coreRows.map((row) => renderShowcaseCard(row, false))}</div>

            {(expRows.length > 0 || !paybackRows.some((r) => r.is_live)) && (
              <section
                className="card"
                data-testid="showcase-experiments-section"
                style={{ borderLeft: "3px solid rgba(245, 158, 11, 0.65)" }}
              >
                <div className="section-header">
                  <div>
                    <strong>
                      🧪 {t("Experiments & R&D Sandbox", "Эксперименты и Песочница")}
                    </strong>
                    <div className="section-sub">
                      {t(
                        "Observation, Testnet execution & MM queue sleeves · 0% weight in Capital Autopilot",
                        "Наблюдательные рукава, боевой полигон Testnet и симуляция очереди MM · 0% вес в Автопилоте капитала",
                      )}
                    </div>
                  </div>
                  <span className="badge badge-warn">
                    {t("0% Autopilot Weight · Sandbox", "0% в Автопилоте · Песочница")}
                  </span>
                </div>
                <div className="strategy-grid">
                  {expRows.map((row) => renderShowcaseCard(row, true))}
                  {!paybackRows.some((r) => r.is_live) && (
                    <article className="strategy-card">
                      <div>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                          <strong style={{ fontSize: 15 }}>🧪 Testnet ALO & Market Making</strong>
                          <span className="badge badge-warn">⚡ Testnet Live</span>
                        </div>
                        <p className="muted" style={{ fontSize: 12.5, margin: "8px 0 0" }}>
                          {lang === "ru"
                            ? STRATEGY_DESCRIPTIONS.testnet_alo_live.ru
                            : STRATEGY_DESCRIPTIONS.testnet_alo_live.en}
                        </p>
                      </div>
                      <div className="grid-2" style={{ gap: 8, marginBottom: 0, gridTemplateColumns: "1fr 1fr" }}>
                        <div>
                          <div className="kpi-label">{t("Maker Share", "Доля мейкера")}</div>
                          <div className="mono pos" style={{ fontWeight: 700 }}>
                            {fmtPct(data?.attribution?.maker_volume_share_pct, 1, false)}
                          </div>
                        </div>
                        <div>
                          <div className="kpi-label">{t("Account Equity", "Баланс Testnet")}</div>
                          <div className="mono" style={{ fontWeight: 700 }}>
                            {fmtUsd(liveTnEquityUsd)}
                          </div>
                        </div>
                      </div>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                        <span className="muted mono" style={{ fontSize: 12 }}>
                          {t("Fills", "Сделок")}: {String(data?.attribution?.total_fills ?? 0)}
                        </span>
                        <button type="button" className="btn btn-sm" onClick={() => setSubView("execution")}>
                          {t("Execution Log →", "Журнал ордеров →")}
                        </button>
                      </div>
                    </article>
                  )}
                </div>
              </section>
            )}
          </div>
        );
      })()}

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
                {t("ALO fill", "Исп. ALO")} {fmtPct(data?.attribution?.real_alo_fill_rate_pct, 1, false)} ·{" "}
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
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <Th k="colCoin" />
                    <Th k="colPositionUsd" num />
                    <Th k="colLeverage" />
                    <Th k="colFills" num />
                    <Th k="colMakerPct" num />
                    <Th k="colNetPnl" num />
                    <Th k="colVwMarkout" num />
                    <Th k="colLiqDist" num />
                    <Th k="colAdlRank" num />
                  </tr>
                </thead>
                <tbody>
                  {perCoinAttribution.map((c) => {
                    const isFlat = Math.abs(c.position_sz) <= 1e-12;
                    const isLong = c.position_sz > 1e-12;
                    return (
                      <tr key={c.coin}>
                        <td>
                          <strong>{c.coin}</strong>
                        </td>
                        <td className={`num ${isFlat ? "muted" : isLong ? "pos" : "neg"}`}>
                          {isFlat ? t("Flat", "Закрыта") : `${isLong ? "L " : "S "}${fmtUsd(c.position_usd)}`}
                        </td>
                        <td className="mono">{c.leverage_mode}</td>
                        <td className="num">{c.fills_count}</td>
                        <td className={`num ${c.fills_count === 0 ? "muted" : ""}`}>
                          {c.fills_count === 0 ? "—" : fmtPct(c.maker_share_pct, 0, false)}
                        </td>
                        <td className={`num ${signCls(c.net_pnl_usd)}`}>{fmtUsd(c.net_pnl_usd)}</td>
                        <td className="num">{fmtBps(c.vw_markout_bps, 1)}</td>
                        <td className={`num ${(c.liq_distance_pct ?? 999) < 20 ? "warn" : ""}`}>
                          {c.liq_distance_pct !== null ? fmtPct(c.liq_distance_pct, 1, false) : "—"}
                        </td>
                        <td className="num">
                          {c.adl_rank_score !== null ? (
                            <span className={`badge ${c.adl_rank_score >= 2.0 ? "badge-warn" : "badge-ok"}`}>
                              {fx(c.adl_rank_score, 2)}
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                      </tr>
                    );
                  })}
                  {perCoinAttribution.length === 0 && (
                    <tr>
                      <td colSpan={9} className="muted">
                        {t("No per-coin attribution snapshot yet.", "Снимка атрибуции по монетам пока нет.")}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="card">
            <div className="section-header">
              <SectionTitle k="secAudit" />
              <span className="section-sub">
                {t("Newest first from hl_testnet_audit.jsonl", "Сначала новые, из hl_testnet_audit.jsonl")}
              </span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <Th k="colTimeUtc" />
                    <Th k="colAuditStatus" />
                    <Th k="colCancelled" num />
                    <Th k="colPlacedAlo" num />
                    <Th k="colNotional" num />
                    <Th k="colHwm" num />
                    <Th k="colViolations" />
                  </tr>
                </thead>
                <tbody>
                  {(data?.testnet_audit_recent ?? []).map((rec, idx) => (
                    <tr key={idx}>
                      <td className="mono">{rec.observed_at_utc ?? "—"}</td>
                      <td>
                        <span
                          className={`badge ${
                            rec.status === "ok"
                              ? "badge-ok"
                              : rec.derisk_mode === "orphan_unwind_only" &&
                                  (rec.violations ?? []).length > 0 &&
                                  (rec.violations ?? []).every((v) => v.startsWith("missing_quote:"))
                                ? "badge-warn"
                                : "badge-danger"
                          }`}
                        >
                          {rec.status}
                        </span>
                        {rec.derisk_mode && rec.derisk_mode !== "none" && (
                          <>
                            {" "}
                            <span className="badge badge-warn">{rec.derisk_mode}</span>
                          </>
                        )}
                      </td>
                      <td className="num">{rec.cancelled_count}</td>
                      <td className="num">{rec.placed_count}</td>
                      <td className="num">{fmtUsd(rec.total_notional_usd)}</td>
                      <td className="num">{fmtUsd(rec.high_water_mark_usd)}</td>
                      <td className="mono">
                        {[
                          (rec.violations ?? []).length ? (rec.violations ?? []).join(", ") : "",
                          rec.blocked_isolated_coins?.length
                            ? `${t("isolated blocked", "блок isolated")}: ${rec.blocked_isolated_coins.join(", ")}`
                            : "",
                          rec.blocked_leverage_coins?.length
                            ? `${t("leverage blocked", "блок плеча")}: ${rec.blocked_leverage_coins.join(", ")}`
                            : "",
                          rec.cancel_failed_coins?.length
                            ? `${t("cancel failed", "сбой отмены")}: ${rec.cancel_failed_coins.join(", ")}`
                            : "",
                          rec.oracle_band_blocked_coins?.length
                            ? `${t("oracle band blocked", "блок расх. оракула")}: ${rec.oracle_band_blocked_coins.join(", ")}`
                            : "",
                          rec.thin_book_blocked_coins?.length
                            ? `${t("thin book blocked", "блок тонкого стакана")}: ${rec.thin_book_blocked_coins.join(", ")}`
                            : "",
                          rec.skipped_unquoted_coins?.length
                            ? `${t("skipped (no BBO)", "пропущено (нет BBO)")}: ${rec.skipped_unquoted_coins.join(", ")}`
                            : "",
                          rec.orphan_positions && Object.keys(rec.orphan_positions).length
                            ? `${t("orphans", "сироты")}: ${Object.keys(rec.orphan_positions).join(", ")}`
                            : "",
                          rec.foreign_coins?.length
                            ? `${t("MM/foreign", "MM/чужие")}: ${rec.foreign_coins.join(", ")}`
                            : "",
                        ]
                          .filter(Boolean)
                          .join(" · ") || "—"}
                      </td>
                    </tr>
                  ))}
                  {(data?.testnet_audit_recent ?? []).length === 0 && (
                    <tr>
                      <td colSpan={7} className="muted">
                        {t("No rebalance audit records yet.", "Записей аудита ребалансов пока нет.")}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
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

      {/* 4. R&D Lab (Metamodel + 52d Settlement OOS Study) */}
      {subView === "lab" && (
        <div className="stack">
          <section className="card" style={{ padding: "12px 16px" }}>
            <div className="section-sub">
              {t(
                "🔬 Research & Archive: Observation-only 6-family Metamodel (kept unallocated after real 5.0 bps BBO fill audit) and 52-day :00 hourly funding settlement OOS study.",
                "🔬 Лабораторный архив R&D: наблюдательный журнал 6-семейной Метамодели (без реального капитала после замера 5.0 bps издержек стакана) и 52-дневное статистическое исследование расчётов :00 фандинга.",
              )}
            </div>
          </section>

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
                    {data?.settlement_meta?.total_settlement_events?.toLocaleString() ?? "—"}{" "}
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
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colSettleStrategy" />
                      <Th k="colBucket" />
                      <Th k="colSettleSplit" />
                      <Th k="colEvents" num />
                      <Th k="colGross" num />
                      <Th k="colTStat" num />
                      <Th k="colNetMaker" num />
                    </tr>
                  </thead>
                  <tbody>
                    {settlementFiltered.map((row, idx) => {
                      const sp = normalizeSplitLabel(row.split);
                      const rawNetCls = signCls(row.net_maker_bps);
                      const netMakerCls =
                        rawNetCls === "pos" && !verifiedSettlementSet.has(row) ? "" : rawNetCls;
                      const displayT = settlementDisplayTStat(row);
                      return (
                        <tr key={idx}>
                          <td>{row.strategy}</td>
                          <td className="mono">{row.bucket}</td>
                          <td>
                            <span className={`badge ${sp.isOos ? "badge-ok" : "badge-cyan"}`}>{sp.label}</span>
                          </td>
                          <td className="num">{row.events}</td>
                          <td className={`num ${signCls(row.mean_gross_bps)}`}>{fmtBps(row.mean_gross_bps, 2)}</td>
                          <td className="num">{fx(displayT, 2)}</td>
                          <td className={`num ${netMakerCls}`.trim()}>{fmtBps(row.net_maker_bps, 2)}</td>
                        </tr>
                      );
                    })}
                    {settlementFiltered.length === 0 && (
                      <tr>
                        <td colSpan={7} className="muted">
                          {t("No settlement study rows loaded yet.", "Строки исследования расчётов пока не загружены.")}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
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
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <Th k="colCoin" />
                    <Th k="colHlWeight" num />
                    <Th k="colCexVenue" />
                    <Th k="colCexWeight" num />
                    <Th k="colLastHlPx" num />
                    <Th k="colL2Spread" num />
                    <Th k="colCumPnl" num />
                  </tr>
                </thead>
                <tbody>
                  {paperPositionsFiltered.map((pos) => {
                    const legEntries = pos.cex_legs ? Object.entries(pos.cex_legs) : [];
                    const showCexWeight =
                      num(pos.cex_weight) !== null &&
                      (Math.abs(pos.cex_weight) > 0 || Boolean(pos.cex_venue) || legEntries.length > 0);
                    return (
                      <tr key={pos.coin}>
                        <td>
                          <strong>{pos.coin}</strong>
                        </td>
                        <td className={`num ${signCls(pos.hl_weight)}`}>{fmtPct(pos.hl_weight * 100, 2)}</td>
                        <td>
                          {pos.cex_venue ? (
                            <span className="badge badge-cyan">{pos.cex_venue}</span>
                          ) : (
                            <span className="muted">{t("HL-only", "Только HL")}</span>
                          )}
                          {legEntries.length > 1 && (
                            <div className="section-sub mono">
                              {legEntries.map(([v, w]) => `${v} ${fmtPct(w * 100, 1)}`).join(" · ")}
                            </div>
                          )}
                        </td>
                        <td className="num">{showCexWeight ? fmtPct(pos.cex_weight * 100, 2) : "—"}</td>
                        <td className="num">{fmtUsd(pos.last_hl_px, 4)}</td>
                        <td className="num">{fmtBps(pos.l2_spread_bps, 2)}</td>
                        <td className={`num ${signCls(pos.cum_pnl_usd)}`}>{fmtUsd(pos.cum_pnl_usd)}</td>
                      </tr>
                    );
                  })}
                  {paperPositionsFiltered.length === 0 && (
                    <tr>
                      <td colSpan={7} className="muted">
                        {t(
                          "No active metamodel positions matching filter.",
                          "Нет активных позиций метамодели под этот фильтр.",
                        )}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {modalStrategyId && (
        <StrategyDetailModal strategyId={modalStrategyId} onClose={() => setModalStrategyId(null)} />
      )}
    </div>
  );
}
