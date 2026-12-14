import { useEffect, useMemo, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { cascadeBiasLabel, fmtBps, fmtInt, fmtPct, fmtPriceUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { OverviewPayload } from "../types";
import { decodeReason, splitReasons } from "../scannerReasons";
import { LiveAccountTab } from "./LiveAccountTab";
import { LegChip } from "./PositionSpreadModal";
import { ScannerPairModal } from "./ScannerPairModal";
import { KpiLabel, SectionTitle, Th, Tip } from "./Tooltip";

type ScanList = "persist" | "live" | "spot";
type ScanRow = { key: string; base: string; short?: string; long?: string };

/** Make a table row open the scanner modal by mouse or keyboard. */
function rowProps(label: string, open: () => void) {
  return {
    className: "deal-row",
    tabIndex: 0,
    "aria-label": label,
    onClick: open,
    onKeyDown: (e: ReactKeyboardEvent<HTMLTableRowElement>) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    },
  };
}

export type RadarView = "spreads" | "yield" | "signals";

export function MarketRadarWorkspace({
  data,
  proMode,
  activeView,
  onViewChange,
}: {
  data: OverviewPayload | null;
  proMode: boolean;
  activeView?: RadarView;
  onViewChange?: (view: RadarView) => void;
}) {
  const { lang, t, p, g } = useLang();
  const [internalRadarView, setInternalRadarView] = useState<RadarView>("spreads");
  const radarView = activeView ?? internalRadarView;
  const setRadarView = (next: RadarView) => {
    setInternalRadarView(next);
    onViewChange?.(next);
  };

  // Filters
  const [crossDexMinApr, setCrossDexMinApr] = useState<number>(0);
  const [steadyOnly, setSteadyOnly] = useState<boolean>(false);
  const [activeOnly, setActiveOnly] = useState<boolean>(true);
  const [hip3Query, setHip3Query] = useState<string>("");
  const [hip3Tab, setHip3Tab] = useState<"persistence" | "live">("persistence");
  const [scanSel, setScanSel] = useState<{ list: ScanList; key: string } | null>(null);

  const crossDexFiltered = useMemo(() => {
    const rows = data?.cross_dex_all ?? [];
    const filtered =
      crossDexMinApr <= 0 ? rows : rows.filter((r) => (num(r.spread_apr_pct) ?? -Infinity) >= crossDexMinApr);
    return [...filtered].sort(
      (a, b) =>
        Number(Boolean(b.depth_50k_ok)) - Number(Boolean(a.depth_50k_ok)) ||
        (num(b.spread_apr_pct) ?? -Infinity) - (num(a.spread_apr_pct) ?? -Infinity),
    );
  }, [data, crossDexMinApr]);

  const hip3PersistenceFiltered = useMemo(() => {
    const rows = data?.frontier_history?.hip3_persistence ?? [];
    const q = hip3Query.trim().toUpperCase();
    return rows.filter((r) => {
      if (activeOnly && r.active_in_latest_tick === false) return false;
      if (steadyOnly && ((r.direction_flips ?? 0) > 0 || r.clean_streak < 1)) return false;
      if (q && !r.base_symbol.toUpperCase().includes(q)) return false;
      return true;
    });
  }, [data, activeOnly, steadyOnly, hip3Query]);

  const hip3LiveOppsFiltered = useMemo(() => {
    const rows = data?.hip3?.cross_builder_opps ?? [];
    const q = hip3Query.trim().toUpperCase();
    return q ? rows.filter((r) => r.base_symbol.toUpperCase().includes(q)) : rows;
  }, [data, hip3Query]);

  const spotScanRows = useMemo(() => (data?.spot_perp_scan?.opportunities ?? []).slice(0, 10), [data]);
  // Selection is tracked by a stable row key so overview refreshes never silently swap the open row. Live HIP-3
  // rows are keyed by their exact pair (one base can appear with several builder combinations / directions).
  const scanRows = useMemo((): ScanRow[] => {
    if (!scanSel) return [];
    const rows: ScanRow[] =
      scanSel.list === "persist"
        ? hip3PersistenceFiltered.map((r) => ({ key: r.base_symbol, base: r.base_symbol, short: r.short_symbol, long: r.long_symbol }))
        : scanSel.list === "live"
          ? hip3LiveOppsFiltered.map((o) => ({
              key: `${o.base_symbol}|${o.short_symbol}|${o.long_symbol}`,
              base: o.base_symbol,
              short: o.short_symbol,
              long: o.long_symbol,
            }))
          : spotScanRows.map((o) => ({ key: o.base_symbol, base: o.base_symbol }));
    const seen = new Set<string>();
    return rows.filter((r) => (seen.has(r.key) ? false : (seen.add(r.key), true)));
  }, [scanSel, hip3PersistenceFiltered, hip3LiveOppsFiltered, spotScanRows]);
  const scanIdx = scanSel ? scanRows.findIndex((r) => r.key === scanSel.key) : -1;
  const scanRow = scanIdx >= 0 ? scanRows[scanIdx] : null;
  useEffect(() => {
    if (scanSel && data && scanIdx < 0) setScanSel(null);
  }, [scanSel, scanIdx, data]);
  const stepScan = (delta: number) => {
    if (!scanSel || scanIdx < 0 || scanRows.length === 0) return;
    setScanSel({ list: scanSel.list, key: scanRows[(scanIdx + delta + scanRows.length) % scanRows.length].key });
  };
  const openScan = (list: ScanList, key: string) => setScanSel({ list, key });

  const topHip3 = useMemo(() => {
    const list = (data?.frontier_history?.hip3_persistence ?? []).filter(
      (r) => r.active_in_latest_tick !== false && r.clean_streak >= 1,
    );
    return [...list].sort((a, b) => (num(b.latest_apr_pct) ?? -Infinity) - (num(a.latest_apr_pct) ?? -Infinity))[0];
  }, [data]);

  const topBoros = useMemo(() => {
    const list = data?.boros?.markets ?? [];
    const actionable = list.filter((m) => m.is_actionable !== false);
    const pool = actionable.length > 0 ? actionable : list;
    return [...pool].sort((a, b) => (num(b.best_bid_apr_pct) ?? -Infinity) - (num(a.best_bid_apr_pct) ?? -Infinity))[0];
  }, [data]);

  const hip3OpenPairs = Object.keys(data?.hip3_paper?.positions ?? {}).length;
  const anyAlert = Boolean(data?.onchain_events?.any_alert);
  const liveH2Events = data?.onchain_events?.h2_events ?? [];
  const useLiveH2 = liveH2Events.length > 0;
  const h2Rows = useLiveH2 ? liveH2Events : (data?.liq_funding?.clusters ?? []);
  const h5Events = data?.onchain_events?.h5_events ?? [];
  const h6Events = data?.onchain_events?.h6_events ?? [];

  const h4Events = useMemo(() => {
    const rawH4 = data?.onchain_events?.h4_events ?? [];
    const fallbackArb = (data?.hyperevm?.evm_arb ?? []).map((a) => ({
      dex: a.dex,
      pool: a.label,
      peg_adjusted_spread_bps: a.peg_adjusted_spread_bps,
      net_arb_bps: a.net_arb_bps,
      slippage_25k_bps: a.slippage_25k_bps,
      virtual_depth_usd: a.virtual_depth_usd,
      alert: a.executable,
    }));
    const src = rawH4.length > 0 ? rawH4 : fallbackArb;
    return [...src].sort(
      (a, b) =>
        Number(Boolean(b.alert)) - Number(Boolean(a.alert)) ||
        (num(b.net_arb_bps) ?? -Infinity) - (num(a.net_arb_bps) ?? -Infinity),
    );
  }, [data]);

  // Plain-language signal cards for end users
  const humanSignals = useMemo(() => {
    const cards: Array<{ key: string; severity: "warn" | "info" | "ok"; title: string; body: string; tag: string }> = [];
    for (const c of h2Rows.slice(0, 4)) {
      const coin = String(c.coin ?? "");
      const wallUsd = fmtUsd(c.total_0_5_usd ?? c.total_0_10_usd, 0);
      const dist = fmtPct(c.nearest_wall_pct ?? c.nearest_long_dist_pct, 1, false);
      const bias = cascadeBiasLabel(c.cascade_bias, lang);
      cards.push({
        key: `h2-${coin}`,
        severity: c.alert ? "warn" : "info",
        title: t(`Whale Liquidation Cluster: ${coin} (${wallUsd})`, `Стенка ликвидаций китов: ${coin} (${wallUsd})`),
        body: t(
          `Nearest concentration is ${dist} away from current price. Dominant risk: ${bias}.`,
          `Ближайшее скопление ликвидаций в ${dist} от текущей цены. Направление риска: ${bias}.`,
        ),
        tag: c.alert ? t("High Attention", "Внимание") : t("Monitoring", "Наблюдение"),
      });
    }
    for (const ev of h5Events.filter((e) => Boolean(e.alert)).slice(0, 3)) {
      const coin = String(ev.coin ?? "");
      const netUsd = fmtUsd(ev.hlp_net_usd, 0);
      const share = fmtPct(ev.hlp_tvl_share_pct, 2, false);
      const side = String(ev.hlp_side ?? "");
      cards.push({
        key: `h5-${coin}`,
        severity: "warn",
        title: t(`HLP Inventory Skew: ${coin} (${netUsd})`, `Перекос инвентаря HLP: ${coin} (${netUsd})`),
        body: t(
          `HLP child vaults hold ${share} of TVL in ${side}, absorbing heavy directional flow.`,
          `Дочерние волты HLP держат ${share} от TVL в позиции ${side}, принимая на себя сильный односторонний поток.`,
        ),
        tag: t("HLP Skew", "Перекос HLP"),
      });
    }
    for (const ev of h4Events.filter((e) => Boolean(e.alert)).slice(0, 3)) {
      const pool = String(ev.pool ?? "");
      const dex = String(ev.dex ?? "");
      const netArb = fmtBps(ev.net_arb_bps, 1, true);
      const slip = fmtBps(ev.slippage_25k_bps, 1);
      cards.push({
        key: `h4-${dex}-${pool}`,
        severity: "warn",
        title: t(
          `HyperEVM Arbitrage Dislocation: ${pool} (${netArb})`,
          `Арбитражная дислокация HyperEVM: ${pool} (${netArb})`,
        ),
        body: t(
          `Pool on ${dex} diverges from HyperCore after fees ($25k slip: ${slip}).`,
          `Пул на ${dex} отклонился от HyperCore после комиссий (слип $25k: ${slip}).`,
        ),
        tag: t("EVM Arb", "Арб. EVM"),
      });
    }
    for (const ev of h6Events.slice(0, 3)) {
      const coin = String(ev.coin ?? "");
      const apr = fmtPct(ev.funding_apr_pct, 1);
      cards.push({
        key: `h6-${coin}`,
        severity: ev.alert ? "warn" : "ok",
        title: t(`Orderbook / Funding Stress: ${coin} (${apr})`, `Перегрев фандинга / стакана: ${coin} (${apr})`),
        body: t(
          "Automated guards block risky new entries when mark diverges from oracle or funding is extreme.",
          "Автоматическая защита блокирует опасные входы при отрыве цены от оракула или экстремальном фандинге.",
        ),
        tag: t("Guard Active", "Защита активна"),
      });
    }
    return cards;
  }, [h2Rows, h4Events, h5Events, h6Events, lang, t]);

  const renderFreshnessPill = (key: string, label: string) => {
    const info = data?.artifact_freshness?.[key];
    if (!info || !info.exists) return null;
    const ageText = info.age_minutes != null ? `${Math.round(info.age_minutes)}${t("m", "м")}` : "ok";
    return (
      <span
        key={key}
        className={`pill ${info.is_stale ? "pill-warn" : "pill-ok"}`}
        title={info.updated_at_utc ?? undefined}
      >
        {label}: {ageText}
      </span>
    );
  };

  const deepDexBlock = (
    <div className="stack" style={{ marginTop: proMode ? 0 : 12 }}>
      <section className="kpi-grid">
        <div className="card">
          <KpiLabel k="kpiDualEquity" />
          <div className="kpi-value">{fmtUsd(data?.cross_dex_paper?.equity_usd)}</div>
          <div className="kpi-sub">
            {t("Start", "Старт")} {fmtUsd(data?.cross_dex_paper?.starting_capital_usd)}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiCumFunding" />
          <div className={`kpi-value ${signCls(data?.cross_dex_paper?.cum_funding_usd)}`}>
            {fmtUsd(data?.cross_dex_paper?.cum_funding_usd)}
          </div>
          <div className="kpi-sub">
            {t("Basis MTM", "Базис MTM")} {fmtUsd(data?.cross_dex_paper?.cum_basis_mtm_usd)}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiExecCosts" />
          <div className="kpi-value warn">
            {num(data?.cross_dex_paper?.cum_costs_usd) !== null
              ? fmtUsd(-Math.abs(data!.cross_dex_paper!.cum_costs_usd))
              : "—"}
          </div>
          <div className="kpi-sub">
            {t("Closed", "Закрыто")} {data?.cross_dex_paper?.closed_pairs_count ?? 0} · {t("Payback", "Окупилось")}{" "}
            {data?.cross_dex_paper?.payback_achieved_count ?? 0}
          </div>
        </div>
      </section>

      <section className="card">
        <div className="section-header">
          <SectionTitle k="secDualPositions" />
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <Th k="colCoin" />
                <Th k="colVenue" />
                <Th k="colDirection" />
                <Th k="colLegSize" num />
                <Th k="colHoursHeld" num />
                <Th k="colEntryApr" num />
                <Th k="colLiveAprDual" num />
                <Th k="colEntryBasis" num />
                <Th k="colFunding" num />
                <Th k="colBasisMtm" num />
                <Th k="colNetPnl" num />
              </tr>
            </thead>
            <tbody>
              {Object.values(data?.cross_dex_paper?.positions ?? {}).map((pos) => {
                const venueLabel =
                  pos.other_dex ||
                  (String(pos.direction ?? "").toLowerCase().includes("extended") ? "extended" : "lighter");
                return (
                  <tr key={pos.coin}>
                    <td>
                      <strong>{pos.coin}</strong>
                    </td>
                    <td className="mono">{venueLabel}</td>
                    <td className="mono">{pos.direction}</td>
                    <td className="num">{fmtUsd(pos.leg_notional_usd, 0)}</td>
                    <td className="num">{fx(pos.hours_held, 1, t("h", "ч"))}</td>
                    <td className="num">{fmtPct(pos.entry_spread_apr_pct, 1)}</td>
                    <td
                      className={`num ${
                        num(pos.live_spread_apr_pct) === null
                          ? "muted"
                          : pos.live_spread_apr_pct >= 10
                            ? "pos"
                            : pos.live_spread_apr_pct < 0
                              ? "neg"
                              : "warn"
                      }`}
                    >
                      {fmtPct(pos.live_spread_apr_pct, 1)}
                    </td>
                    <td className="num">{fmtBps(pos.entry_exec_basis_bps, 2)}</td>
                    <td className={`num ${signCls(pos.cum_funding_usd)}`}>{fmtUsd(pos.cum_funding_usd)}</td>
                    <td className={`num ${signCls(pos.cum_basis_mtm_usd)}`}>{fmtUsd(pos.cum_basis_mtm_usd)}</td>
                    <td className={`num ${signCls(pos.net_pnl_usd)}`}>{fmtUsd(pos.net_pnl_usd)}</td>
                  </tr>
                );
              })}
              {Object.keys(data?.cross_dex_paper?.positions ?? {}).length === 0 && (
                <tr>
                  <td colSpan={11} className="muted">
                    {t("No open dual-leg paper positions.", "Нет открытых двуногих paper-позиций.")}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="section-header">
          <SectionTitle k="secDexOpps" />
          <div className="filter-row">
            <span className="section-sub">{t("Min Spread APR:", "Мин. спред APR:")}</span>
            <select
              className="select"
              aria-label={t("Minimum Spread APR filter", "Фильтр минимального спреда APR")}
              value={crossDexMinApr}
              onChange={(e) => setCrossDexMinApr(Number(e.target.value))}
            >
              <option value={0}>{t("All", "Все")}</option>
              <option value={15}>≥ 15%</option>
              <option value={30}>≥ 30%</option>
              <option value={50}>≥ 50%</option>
            </select>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <Th k="colCoin" />
                <Th k="colVenue" />
                <Th k="colDirection" />
                <Th k="colHlApr" num />
                <Th k="colOtherApr" num />
                <Th k="colSpreadApr" num />
                <Th k="colFavBasis" num />
                <Th k="colDexL2Slip10k" num />
                <Th k="colBreakeven" num />
              </tr>
            </thead>
            <tbody>
              {crossDexFiltered.map((o, idx) => {
                const execBasis = o.exec_basis_10k_bps ?? o.favorable_basis_bps;
                const beHours = o.depth_be_10k_h !== undefined ? o.depth_be_10k_h : o.breakeven_hours;
                return (
                  <tr key={idx}>
                    <td>
                      <strong>{o.coin}</strong>
                    </td>
                    <td>
                      <span className="badge badge-cyan">{o.other_dex}</span>
                    </td>
                    <td className="mono">{o.direction}</td>
                    <td className="num">{fmtPct(o.hl_apr_pct, 1)}</td>
                    <td className="num">{fmtPct(o.other_apr_pct, 1)}</td>
                    <td className={`num ${signCls(o.spread_apr_pct, 1)}`}>{fmtPct(o.spread_apr_pct, 1)}</td>
                    <td className={`num ${signCls(execBasis, 1)}`}>{fmtBps(execBasis, 1, true)}</td>
                    <td className={`num ${(num(o.l2_slip_10k_bps) ?? 0) > 10 ? "warn" : ""}`}>
                      {fmtBps(o.l2_slip_10k_bps, 1)}
                    </td>
                    <td className="num">{fx(beHours, 1, t("h", "ч"))}</td>
                  </tr>
                );
              })}
              {crossDexFiltered.length === 0 && (
                <tr>
                  <td colSpan={9} className="muted">
                    {t("No cross-DEX opportunities matching filter.", "Нет возможностей 5-DEX под этот фильтр.")}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );

  const rawSignalsBlock = (
    <div className="stack" style={{ marginTop: proMode ? 0 : 12 }}>
      <section className="kpi-grid">
        <div className="card">
          <KpiLabel k="kpiHlpTvl" />
          <div className="kpi-value">{fmtUsd(data?.onchain_events?.hlp_tvl_usd)}</div>
          <div className="kpi-sub">
            {t("Source", "Источник")}:{" "}
            {(() => {
              const src = String(data?.onchain_events?.hlp_mm_pnl?.pnl_source ?? "—");
              if (lang !== "ru") return src;
              if (src === "vault_pnlHistory_deposit_clean") return "чистый PnL хранилища (без потоков)";
              return src.replace(/_/g, " ");
            })()}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiHlpDelta" />
          <div className={`kpi-value ${signCls(data?.onchain_events?.hlp_mm_pnl?.hlp_pnl_delta_usd)}`}>
            {fmtUsd(data?.onchain_events?.hlp_mm_pnl?.hlp_pnl_delta_usd)}
          </div>
          <div className="kpi-sub">
            {t("Regime", "Режим")}:{" "}
            {(() => {
              const reg = String(data?.onchain_events?.hlp_mm_pnl?.mm_pnl_regime ?? "—");
              if (lang !== "ru") return reg;
              const rMap: Record<string, string> = {
                CALM: "Спокойный",
                TOXIC_FLOW: "Токсичный поток",
                MM_GAIN: "Прибыль MM",
                INVERSION_ALERT: "Инверсия PnL",
              };
              return rMap[reg] ?? reg;
            })()}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiEvmChain" />
          <div className="kpi-value">
            {num(data?.hyperevm?.chain?.block_number) !== null
              ? `#${fmtInt(data?.hyperevm?.chain?.block_number)}`
              : "—"}
          </div>
          <div className="kpi-sub">
            {t("USDT0 peg disc", "Дисконт USDT0")} {fmtBps(data?.hyperevm?.chain?.usdt0_peg_discount_bps, 2)}
          </div>
        </div>
        <div className="card">
          <KpiLabel k="kpiWhales" />
          <div className="kpi-value">{data?.liq_funding?.whales_scanned ?? "—"}</div>
          <div className="kpi-sub">
            {t("With positions", "С позициями")}: {data?.liq_funding?.whales_with_positions ?? "—"}
          </div>
        </div>
      </section>

      <div className="grid-2">
        <section className="card">
          <div className="section-header">
            <SectionTitle k="secLiqClusters" />
            <span className="section-sub">
              {useLiveH2
                ? `${t("15m live feed", "15м поток")} (${data?.onchain_events?.observed_at_utc ?? ""})`
                : t("4h deep whale scan", "4ч скан китов")}
            </span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <Th k="colCoin" />
                  <Th k="colMark" num />
                  {useLiveH2 ? (
                    <>
                      <Th k="colTotal05" num />
                      <Th k="colLongShort05" num />
                    </>
                  ) : null}
                  <Th k="colTotal010" num />
                  {useLiveH2 ? (
                    <Th k="colNearestWall" num />
                  ) : (
                    <>
                      <Th k="colNearestL" num />
                      <Th k="colNearestS" num />
                    </>
                  )}
                  <Th k="colBias" />
                </tr>
              </thead>
              <tbody>
                {h2Rows.map((c, idx) => (
                  <tr key={idx}>
                    <td>
                      <strong>{String(c.coin)}</strong>{" "}
                      {Boolean(c.alert) && <span className="badge badge-danger">{t("ALERT", "АЛЕРТ")}</span>}
                    </td>
                    <td className="num">{fmtPriceUsd(c.mark_px)}</td>
                    {useLiveH2 ? (
                      <>
                        <td className="num">{fmtUsd(c.total_0_5_usd, 0)}</td>
                        <td className="num">
                          <span className="pos">{fmtUsd(c.long_0_5_usd, 0)}</span>
                          {" / "}
                          <span className="neg">{fmtUsd(c.short_0_5_usd, 0)}</span>
                        </td>
                      </>
                    ) : null}
                    <td className="num warn">{fmtUsd(c.total_0_10_usd, 0)}</td>
                    {useLiveH2 ? (
                      <td className="num">{fmtPct(c.nearest_wall_pct, 1, false)}</td>
                    ) : (
                      <>
                        <td className="num">{fmtPct(c.nearest_long_dist_pct, 1, false)}</td>
                        <td className="num">{fmtPct(c.nearest_short_dist_pct, 1, false)}</td>
                      </>
                    )}
                    <td>
                      <span className="badge badge-wrap">{cascadeBiasLabel(c.cascade_bias, lang)}</span>
                    </td>
                  </tr>
                ))}
                {h2Rows.length === 0 && (
                  <tr>
                    <td colSpan={useLiveH2 ? 7 : 6} className="muted">
                      {t(
                        "No dense liquidation walls detected in current scan.",
                        "В текущем скане плотных стен ликвидаций не найдено.",
                      )}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="section-header">
            <SectionTitle k="secL1Read" />
            {(data?.hyperevm?.observed_at_utc ?? data?.artifact_freshness?.hyperevm_defi?.updated_at_utc) && (
              <span className="section-sub">
                {t("4h EVM scan", "4ч EVM скан")} (
                {data?.hyperevm?.observed_at_utc ?? data?.artifact_freshness?.hyperevm_defi?.updated_at_utc})
              </span>
            )}
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <Th k="colCoin" />
                  <Th k="colL1ReadMark" num />
                  <Th k="colRestMark" num />
                  <Th k="colDrift" num />
                </tr>
              </thead>
              <tbody>
                {(data?.hyperevm?.l1_read_oracles ?? []).map((o, idx) => (
                  <tr key={idx}>
                    <td>
                      <strong>{String(o.coin)}</strong>
                    </td>
                    <td className="num">{fmtPriceUsd(o.l1read_mark_px)}</td>
                    <td className="num">{fmtPriceUsd(o.rest_mark_px)}</td>
                    <td
                      className={`num ${
                        num(o.drift_bps) === null ? "" : Math.abs(num(o.drift_bps)!) > 15 ? "warn" : "pos"
                      }`.trim()}
                    >
                      {fmtBps(o.drift_bps, 2)}
                    </td>
                  </tr>
                ))}
                {(data?.hyperevm?.l1_read_oracles ?? []).length === 0 && (
                  <tr>
                    <td colSpan={4} className="muted">
                      {t("No L1Read oracle snapshots loaded yet.", "Снимки оракулов L1Read пока не загружены.")}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {(h5Events.length > 0 || h6Events.length > 0) && (
        <div className="grid-2">
          {h5Events.length > 0 && (
            <section className="card">
              <div className="section-header">
                <SectionTitle k="secH5Skew" />
                {data?.onchain_events?.observed_at_utc && (
                  <span className="section-sub">{data.onchain_events.observed_at_utc}</span>
                )}
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colCoin" />
                      <Th k="colHlpSide" />
                      <Th k="colHlpNetUsd" num />
                      <Th k="colHlpTvlShare" num />
                      <Th k="colVaultsCount" num />
                      <Th k="colAlert" />
                    </tr>
                  </thead>
                  <tbody>
                    {h5Events.map((ev, idx) => (
                      <tr key={idx}>
                        <td>
                          <strong>{String(ev.coin)}</strong>
                        </td>
                        <td>
                          <span className={`badge ${String(ev.hlp_side) === "HLP_LONG" ? "badge-ok" : "badge-warn"}`}>
                            {lang === "ru"
                              ? String(ev.hlp_side) === "HLP_LONG"
                                ? "HLP ЛОНГ"
                                : String(ev.hlp_side) === "HLP_SHORT"
                                  ? "HLP ШОРТ"
                                  : String(ev.hlp_side ?? "—")
                              : String(ev.hlp_side ?? "—")}
                          </span>
                        </td>
                        <td className={`num ${signCls(ev.hlp_net_usd, 0)}`}>{fmtUsd(ev.hlp_net_usd, 0)}</td>
                        <td className="num">{fmtPct(ev.hlp_tvl_share_pct, 3, false)}</td>
                        <td className="num">{num(ev.vaults_holding) ?? "—"}</td>
                        <td>
                          {Boolean(ev.alert) ? (
                            <span className="badge badge-danger">{t("ALERT", "АЛЕРТ")}</span>
                          ) : (
                            <span className="muted">—</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {h6Events.length > 0 && (
            <section className="card">
              <div className="section-header">
                <SectionTitle k="secH6Stress" />
                {data?.onchain_events?.observed_at_utc && (
                  <span className="section-sub">{data.onchain_events.observed_at_utc}</span>
                )}
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colCoin" />
                      <Th k="colMidMarkBps" num />
                      <Th k="colMarkOracleBps" num />
                      <Th k="colFundingApr" num />
                      <Th k="colStressType" />
                    </tr>
                  </thead>
                  <tbody>
                    {h6Events.map((ev, idx) => {
                      const st = String(ev.stress_type ?? "—");
                      const badgeCls =
                        st === "CRASH_BOOK_STRESS"
                          ? "badge-danger"
                          : st === "ORACLE_DECOUPLING"
                            ? "badge-warn"
                            : "badge-cyan";
                      return (
                        <tr key={idx}>
                          <td>
                            <strong>{String(ev.coin)}</strong>{" "}
                            {Boolean(ev.alert) && <span className="badge badge-danger">{t("ALERT", "АЛЕРТ")}</span>}
                          </td>
                          <td className={`num ${Math.abs(num(ev.mid_vs_mark_bps) ?? 0) >= 50 ? "neg" : ""}`}>
                            {fmtBps(ev.mid_vs_mark_bps, 2, true)}
                          </td>
                          <td className={`num ${Math.abs(num(ev.mark_vs_oracle_bps) ?? 0) >= 50 ? "warn" : ""}`}>
                            {fmtBps(ev.mark_vs_oracle_bps, 2, true)}
                          </td>
                          <td className={`num ${signCls(ev.funding_apr_pct, 1)}`}>{fmtPct(ev.funding_apr_pct, 1)}</td>
                          <td>
                            <span className={`badge ${badgeCls}`}>
                              {lang === "ru"
                                ? ({
                                    CRASH_BOOK_STRESS: "Стресс стакана",
                                    ORACLE_DECOUPLING: "Отрыв от оракула",
                                    CROWDED_FUNDING_BASIS: "Перекос фандинга/базиса",
                                  }[st] ?? st)
                                : st}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}

      {h4Events.length > 0 && (
        <section className="card">
          <div className="section-header">
            <SectionTitle k="secH4Disloc" />
            {(data?.onchain_events?.observed_at_utc ||
              data?.hyperevm?.observed_at_utc ||
              data?.artifact_freshness?.hyperevm_defi?.updated_at_utc) && (
              <span className="section-sub">
                {data?.onchain_events?.observed_at_utc ??
                  data?.hyperevm?.observed_at_utc ??
                  data?.artifact_freshness?.hyperevm_defi?.updated_at_utc}
              </span>
            )}
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <Th k="colDex" />
                  <Th k="colPool" />
                  <Th k="colPegAdjSpread" num />
                  <Th k="colNetArb" num />
                  <Th k="colSlip25k" num />
                  <Th k="colV3Depth" num />
                  <Th k="colAlert" />
                </tr>
              </thead>
              <tbody>
                {h4Events.slice(0, 8).map((ev, idx) => (
                  <tr key={idx}>
                    <td>
                      <span className="badge badge-cyan">{String(ev.dex ?? "—")}</span>
                    </td>
                    <td className="mono">
                      <strong>{String(ev.pool ?? "—")}</strong>
                    </td>
                    <td className={`num ${signCls(ev.peg_adjusted_spread_bps)}`}>
                      {fmtBps(ev.peg_adjusted_spread_bps, 2, true)}
                    </td>
                    <td className={`num ${signCls(ev.net_arb_bps)}`}>{fmtBps(ev.net_arb_bps, 2, true)}</td>
                    <td className={`num ${(num(ev.slippage_25k_bps) ?? 0) >= 9999 ? "warn" : ""}`}>
                      {(num(ev.slippage_25k_bps) ?? 0) >= 9999
                        ? t(">9999 bps (thin)", ">9999 б.п. (тонкий)")
                        : fmtBps(ev.slippage_25k_bps, 1)}
                    </td>
                    <td className="num">{fmtUsd(ev.virtual_depth_usd, 0)}</td>
                    <td>
                      {Boolean(ev.alert) ? (
                        <span className="badge badge-danger">{t("ALERT", "АЛЕРТ")}</span>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );

  return (
    <div className={proMode ? "stack" : "stack simple-market"} data-testid="market-radar-workspace">
      <section className={proMode ? "card" : "market-heading"}>
        <div className={proMode ? "section-header" : "desk-heading"}>
          {!proMode ? (
            <div>
              <h2>{t("Markets", "Рынок")}</h2>
              <p>{radarView === "spreads"
                ? t("Annualized funding gaps before costs. Rates can change.", "Разница ставок фандинга в годовом выражении до расходов. Ставки меняются.")
                : radarView === "yield"
                  ? t("Compare equity funding and fixed rates.", "Сравните ставки по акциям и фиксированные ставки.")
                  : t("Large transfers and signs of market stress.", "Крупные переводы и признаки напряжённости на рынке.")}</p>
            </div>
          ) : (
          <div>
            <h2 className="section-title">
              {t("⚡ Market Radar & Live Opportunities", "⚡ Сканер рынка и живые возможности")}
            </h2>
            <div className="section-sub">
              {t(
                "Cross-exchange funding spreads across 8 venues, HIP-3 equities, Boros fixed rates, and whale/stress signals",
                "Межбиржевые спреды фандинга на 8 биржах, акции HIP-3, фиксированные ставки Boros и сигналы китов",
              )}
            </div>
          </div>
          )}
          <div className="subtabs" role="group" aria-label={t("Market Radar views", "Разделы сканера рынка")}>
            <button
              type="button"
              className={`subtab ${radarView === "spreads" ? "subtab-active" : ""}`}
              aria-pressed={radarView === "spreads"}
              onClick={() => setRadarView("spreads")}
            >
              {proMode ? t("Cross-Exchange Spreads (8 Venues Live)", "Межбиржевые спреды (8 бирж Live)") : t("Cross-exchange spreads", "Межбиржевые спреды")}
            </button>
            <button
              type="button"
              className={`subtab ${radarView === "yield" ? "subtab-active" : ""}`}
              aria-pressed={radarView === "yield"}
              onClick={() => setRadarView("yield")}
            >
              {proMode ? t("Equities & Fixed Yield (HIP-3 · Boros)", "Акции и фикс. ставки (HIP-3 · Boros)") : t("Equities & fixed yield", "Акции и фикс. ставки")}
            </button>
            <button
              type="button"
              className={`subtab ${radarView === "signals" ? "subtab-active" : ""}`}
              aria-pressed={radarView === "signals"}
              onClick={() => setRadarView("signals")}
            >
              {proMode ? t("Market Signals & Whales", "Сигналы рынка и киты") : t("Market signals & whales", "Сигналы рынка")}
              {anyAlert ? " ⚡" : ""}
            </button>
          </div>
        </div>
      </section>

      {radarView === "spreads" && (
        <div className="stack">
          <LiveAccountTab viewMode="spreads" proMode={proMode} />
          {proMode ? (
            deepDexBlock
          ) : (
            <details className="details-pro">
              <summary>
                {t(
                  "🔍 Show deep L2 orderbook liquidity scan ($10k / $50k) & 5-DEX paper ledger",
                  "🔍 Показать глубокую проверку стакана L2 ($10k / $50k) и 5-DEX paper-журнал",
                )}
              </summary>
              {deepDexBlock}
            </details>
          )}
        </div>
      )}

      {radarView === "yield" && (
        <div className="stack">
          {(data?.artifact_freshness?.hip3?.exists ||
            data?.artifact_freshness?.boros?.exists ||
            data?.artifact_freshness?.cross_dex_scan?.exists) && (
            <div className="filter-row" data-testid="yield-freshness-pills">
              {renderFreshnessPill("hip3", "HIP-3")}
              {renderFreshnessPill("boros", "Boros")}
              {renderFreshnessPill("cross_dex_scan", "5-DEX")}
            </div>
          )}

          <section className="kpi-grid market-rates">
            <div className="card">
              <KpiLabel k="kpiHip3Leader" />
              <div className="kpi-value">
                {topHip3 ? `${topHip3.base_symbol} ${fmtPct(topHip3.latest_apr_pct, 1)}` : "—"}
              </div>
              <div className="kpi-sub">
                {topHip3
                  ? `${t("Clean streak", "Чистая серия")} ${topHip3.clean_streak} · ${t("Flips", "Развороты")} ${topHip3.direction_flips ?? 0} · ${t("Div", "Расх.")} ${fmtBps(topHip3.median_oracle_div_bps)}`
                  : t("Awaiting persistence tick", "Ожидание тика устойчивости")}
              </div>
            </div>

            <div className="card">
              <KpiLabel k="kpiBorosTop" />
              <div className="kpi-value">
                {topBoros ? `${topBoros.name || topBoros.symbol} ${fmtPct(topBoros.best_bid_apr_pct, 1)}` : "—"}
              </div>
              <div className="kpi-sub">
                {topBoros
                  ? `${fx(topBoros.days_to_maturity, 0, t("d lock", "д до погашения"))}`
                  : t("No active locks", "Нет активных рынков")}
              </div>
            </div>

            <div className="card">
              <KpiLabel k="kpiHlp" />
              <div className="kpi-value">{fmtPct(data?.frontier_history?.hlp_apr_pct)}</div>
              <div className="kpi-sub">TVL {fmtUsd(data?.onchain_events?.hlp_tvl_usd)}</div>
            </div>
          </section>

          <section className="card">
            <div className="section-header">
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <SectionTitle k="secHip3Persist" />
                  {data?.hip3?.ny_session && <span className="badge badge-cyan">{data.hip3.ny_session}</span>}
                </div>
                <div className="section-sub">
                  {t(
                    "Same-chain equity & commodity funding spreads across Hyperliquid builders (zero bridge risk) · click a row for 7-day prices, basis and realized funding",
                    "Арбитраж фандинга на акции и сырьё внутри Hyperliquid без мостов · нажмите на строку — цены ног, базис и фактический фандинг за 7 дней",
                  )}
                </div>
              </div>
              <div className="filter-row">
                <div className="subtabs" role="group" aria-label={t("HIP-3 view mode", "Режим HIP-3")}>
                  <button
                    type="button"
                    className={`subtab ${hip3Tab === "persistence" ? "subtab-active" : ""}`}
                    onClick={() => setHip3Tab("persistence")}
                  >
                    {t("Persistence", "Устойчивость")}
                  </button>
                  <button
                    type="button"
                    className={`subtab ${hip3Tab === "live" ? "subtab-active" : ""}`}
                    onClick={() => setHip3Tab("live")}
                  >
                    {t("Live L2 Opps", "Живой L2-скан")}
                  </button>
                </div>
                <input
                  className="input"
                  placeholder={t("Filter ticker (e.g. AAPL, NVDA)", "Фильтр по тикеру (напр. AAPL, NVDA)")}
                  value={hip3Query}
                  onChange={(e) => setHip3Query(e.target.value)}
                />
                {hip3Tab === "persistence" && (
                  <>
                    <label className="checkbox-label">
                      <input type="checkbox" checked={activeOnly} onChange={(e) => setActiveOnly(e.target.checked)} />
                      {t("Active only", "Только активные")}
                    </label>
                    <label className="checkbox-label">
                      <input type="checkbox" checked={steadyOnly} onChange={(e) => setSteadyOnly(e.target.checked)} />
                      {t("Only steady (0 flips)", "Только стабильные (0 разворотов)")}
                    </label>
                  </>
                )}
              </div>
            </div>
            {hip3Tab === "persistence" ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colTicker" />
                      <Th k="colStatus" />
                      <Th k="colLegs" />
                      {proMode && <Th k="colTicks" num />}
                      {proMode && <Th k="colRawStreak" num />}
                      <Th k="colCleanStreak" num />
                      <Th k="colFlips" num />
                      <Th k="colLatestApr" num />
                      <Th k="colMedianApr" num />
                      <Th k="colMedianOracleDiv" num />
                      <Th k="colMode" />
                      <th aria-hidden="true" />
                    </tr>
                  </thead>
                  <tbody>
                    {hip3PersistenceFiltered.map((r) => (
                      <tr
                        key={r.base_symbol}
                        {...rowProps(t(`Open history for ${r.base_symbol}`, `Открыть историю ${r.base_symbol}`), () =>
                          openScan("persist", r.base_symbol),
                        )}
                      >
                        <td>
                          <strong>{r.base_symbol}</strong>
                        </td>
                        <td>
                          <Tip
                            focusable={false}
                            className={`badge badge-tip ${r.active_in_latest_tick === false ? "badge-warn" : "badge-ok"}`}
                            text={g(r.active_in_latest_tick === false ? "cellHip3Stale" : "cellHip3Active").tip}
                          >
                            {r.active_in_latest_tick === false
                              ? t(
                                  `Stale (-${r.ticks_since_last_seen ?? 1}t)`,
                                  `Устар. (-${r.ticks_since_last_seen ?? 1}т)`,
                                )
                              : t("Active", "Активна")}
                          </Tip>
                        </td>
                        <td>
                          <span className="deal-legs">
                            <LegChip side="short" label={r.short_symbol} />
                            <LegChip side="long" label={r.long_symbol} />
                          </span>
                        </td>
                        {proMode && <td className="num">{r.ticks_seen}</td>}
                        {proMode && <td className="num">{r.raw_apr_streak}</td>}
                        <td className="num">
                          <Tip
                            focusable={false}
                            className={`badge badge-tip ${r.clean_streak >= 2 ? "badge-ok" : ""}`}
                            text={g("cellCleanStreak").tip}
                          >
                            {r.clean_streak}
                          </Tip>
                        </td>
                        <td className="num">
                          <Tip
                            focusable={false}
                            className={`badge badge-tip ${(r.direction_flips ?? 0) > 0 ? "badge-warn" : "badge-ok"}`}
                            text={g("cellFlips").tip}
                          >
                            {r.direction_flips ?? 0}
                          </Tip>
                        </td>
                        <td className={`num ${signCls(r.latest_apr_pct, 1)}`}>{fmtPct(r.latest_apr_pct, 1)}</td>
                        <td className="num">{fmtPct(r.median_apr_pct, 1)}</td>
                        <td className={`num ${r.median_oracle_div_bps > 15 ? "warn" : ""}`}>
                          {fmtBps(r.median_oracle_div_bps)}
                        </td>
                        <td>
                          <Tip
                            focusable={false}
                            className={`badge badge-tip ${r.both_growth_mode ? "badge-cyan" : ""}`}
                            text={g(r.both_growth_mode ? "cellGrowthMode" : "cellStdMode").tip}
                          >
                            {r.both_growth_mode ? "⚡ GM" : t("Std", "Станд.")}
                          </Tip>
                        </td>
                        <td className="deal-chevron" aria-hidden="true">
                          ›
                        </td>
                      </tr>
                    ))}
                    {hip3PersistenceFiltered.length === 0 && (
                      <tr>
                        <td colSpan={proMode ? 12 : 10} className="muted">
                          {t("No HIP-3 persistence rows matching filters.", "Нет строк HIP-3 под эти фильтры.")}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colTicker" />
                      <Th k="colLegs" />
                      <Th k="colSpreadApr" num />
                      <Th k="colNetSplitApr" num />
                      <Th k="colOracleDiv" num />
                      <Th k="colL2Slip5k" num />
                      <Th k="colPayback5k" num />
                      <Th k="colGmLockDays" num />
                      <th aria-hidden="true" />
                    </tr>
                  </thead>
                  <tbody>
                    {hip3LiveOppsFiltered.map((o) => (
                      <tr
                        key={`${o.base_symbol}-${o.short_symbol}-${o.long_symbol}`}
                        {...rowProps(t(`Open history for ${o.base_symbol}`, `Открыть историю ${o.base_symbol}`), () =>
                          openScan("live", `${o.base_symbol}|${o.short_symbol}|${o.long_symbol}`),
                        )}
                      >
                        <td>
                          <strong>{o.base_symbol}</strong>
                        </td>
                        <td>
                          <span className="deal-legs">
                            <LegChip side="short" label={o.short_symbol} />
                            <LegChip side="long" label={o.long_symbol} />
                          </span>
                        </td>
                        <td className={`num ${signCls(o.spread_apr_pct, 1)}`}>{fmtPct(o.spread_apr_pct, 1)}</td>
                        <td className={`num ${signCls(o.net_apr_split_margin_pct, 1)}`}>
                          {fmtPct(o.net_apr_split_margin_pct, 1)}
                        </td>
                        <td className={`num ${o.oracle_divergence_bps > 15 ? "warn" : ""}`}>
                          {fmtBps(o.oracle_divergence_bps)}{" "}
                          {o.oracle_risk_warning && (
                            <span className="badge badge-warn">{t("Oracle Risk", "Риск оракула")}</span>
                          )}
                        </td>
                        <td className={`num ${(num(o.l2_slip_5k_bps) ?? 0) > 10 ? "warn" : ""}`}>
                          {fmtBps(o.l2_slip_5k_bps, 1)}
                        </td>
                        <td className="num">{fx(o.payback_hours_5k, 1, t("h", "ч"))}</td>
                        <td className="num">{fx(o.min_growth_lock_days_left, 0, t("d", "д"))}</td>
                        <td className="deal-chevron" aria-hidden="true">
                          ›
                        </td>
                      </tr>
                    ))}
                    {hip3LiveOppsFiltered.length === 0 && (
                      <tr>
                        <td colSpan={9} className="muted">
                          {t("No live HIP-3 L2 opportunities matching filter.", "Нет живых возможностей HIP-3 L2.")}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <div className="grid-2">
            <section className="card">
              <div className="section-header">
                <SectionTitle k="secBoros" />
                <span className="section-sub">
                  {data?.boros?.hl_and_spread_count ?? 0}{" "}
                  {p(
                    data?.boros?.hl_and_spread_count ?? 0,
                    "HL/Spread market",
                    "HL/Spread markets",
                    "рынок HL/спред",
                    "рынка HL/спред",
                    "рынков HL/спред",
                  )}
                </span>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colMarket" />
                      <Th k="colDtm" num />
                      <Th k="colFixedBid" num />
                      <Th k="colFloat" num />
                      <Th k="colLockEdge" num />
                      {proMode && <Th k="colLockHurdle" num />}
                      <Th k="colVolOi" num />
                      <Th k="colAction" />
                    </tr>
                  </thead>
                  <tbody>
                    {(data?.boros?.markets ?? []).slice(0, 10).map((m) => {
                      const extra = m as unknown as Record<string, unknown>;
                      const vol24h = num(extra.volume_24h);
                      const notionalOi = num(extra.notional_oi);
                      const hurdleApr = num(extra.dynamic_lock_hurdle_apr_pct);
                      const actionable = m.is_actionable !== false;
                      return (
                        <tr key={m.market_id}>
                          <td>
                            <div>
                              <strong>{m.name || m.symbol}</strong>{" "}
                              {m.market_id != null && <span className="muted mono">#{m.market_id}</span>}{" "}
                              {m.collateral_symbol && <span className="badge mono">{m.collateral_symbol}</span>}{" "}
                              {m.is_spread_market && <span className="badge badge-cyan">{t("SPREAD", "СПРЕД")}</span>}{" "}
                              <span className={`badge ${actionable ? "badge-ok" : "badge-warn"}`}>
                                {actionable ? t("Actionable", "Ликвидный") : t("Thin", "Тонкий")}
                              </span>
                            </div>
                            {m.name && m.symbol && m.name !== m.symbol && (
                              <div className="section-sub mono">{m.symbol}</div>
                            )}
                          </td>
                          <td className="num">{fx(m.days_to_maturity, 0, t("d", "д"))}</td>
                          <td className="num">{fmtPct(m.best_bid_apr_pct, 1)}</td>
                          <td className="num">{fmtPct(m.floating_apr_pct, 1)}</td>
                          <td className={`num ${signCls(m.fixed_minus_float_bid_pct, 1)}`}>
                            {fmtPct(m.fixed_minus_float_bid_pct, 1)}
                          </td>
                          {proMode && <td className="num">{fmtPct(hurdleApr, 1)}</td>}
                          <td className="num">
                            {vol24h !== null || notionalOi !== null
                              ? `${fmtUsd(vol24h, 0)} / ${fmtUsd(notionalOi, 0)}`
                              : "—"}
                          </td>
                          <td>
                            <span className="badge">
                              {lang === "ru" && m.recommended_action
                                ? m.recommended_action
                                    .replace("Hold Floating", "Держать плавающую")
                                    .replace("Short Perp + Short Boros", "Шорт перп + шорт Boros")
                                    .replace("Long Boros", "Лонг Boros")
                                    .replace("Monitor", "Наблюдение")
                                : m.recommended_action}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                    {(data?.boros?.markets ?? []).length === 0 && (
                      <tr>
                        <td colSpan={proMode ? 8 : 7} className="muted">
                          {t("No active Boros markets loaded yet.", "Активные рынки Boros пока не загружены.")}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="card">
              <div className="section-header">
                <SectionTitle k="secYieldStack" />
                <span className="section-sub">{t("vs HLP Benchmark", "против бенчмарка HLP")}</span>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <Th k="colYieldStrategy" />
                      <Th k="colRateType" />
                      <Th k="colNetApr" num />
                      <Th k="colVsHlp" num />
                      <Th k="colLiqBuf" num />
                    </tr>
                  </thead>
                  <tbody>
                    {(data?.yield_stack?.strategies ?? []).map((s, idx) => (
                      <tr key={idx}>
                        <td>{s.name}</td>
                        <td>
                          <span className="badge">
                            {lang === "ru" && s.rate_type
                              ? s.rate_type
                                  .replace("Fixed (Boros)", "Фикс. (Boros)")
                                  .replace("Floating", "Плавающая")
                                  .replace("Benchmark", "Бенчмарк")
                              : s.rate_type}
                          </span>
                        </td>
                        <td className={`num ${signCls(s.net_deposit_apr_pct)}`}>{fmtPct(s.net_deposit_apr_pct, 2)}</td>
                        <td className={`num ${signCls(s.spread_vs_hlp_pct)}`}>{fmtPct(s.spread_vs_hlp_pct, 2)}</td>
                        <td className="num">{fx(s.liq_buffer_pct, 0, "%")}</td>
                      </tr>
                    ))}
                    {(data?.yield_stack?.strategies ?? []).length === 0 && (
                      <tr>
                        <td colSpan={5} className="muted">
                          {t("No Yield Stack strategies loaded yet.", "Стратегии Yield Stack пока не загружены.")}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          <section className="card" data-testid="spot-perp-scanner-card">
            <div className="section-header">
              <div>
                <SectionTitle k="blkSpotPerpScanner" />
                <div className="section-sub">
                  {t(
                    "Click a row for 7-day spot vs perp prices, basis, realized funding and why the scanner skips it",
                    "Нажмите на строку — цены спота и перпа, базис, фактический фандинг за 7 дней и почему сканер пропускает рынок",
                  )}
                </div>
              </div>
              {data?.spot_perp_scan?.observed_at_utc && (
                <span className="section-sub">{data.spot_perp_scan.observed_at_utc}</span>
              )}
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <Th k="colCoin" />
                    <Th k="colPair" />
                    <Th k="colFundingApr" num />
                    <Th k="colNetDepApr" num />
                    <Th k="colMarkBasis" num />
                    <Th k="colBreakeven" num />
                    <Th k="colScanStatus" />
                    <th aria-hidden="true" />
                  </tr>
                </thead>
                <tbody>
                  {spotScanRows.map((o) => {
                    const reasons = o.eligible ? [] : splitReasons(o.reject_reason).map((c) => decodeReason(c, lang));
                    return (
                    <tr
                      key={`${o.base_symbol}-${o.spot_pair}`}
                      {...rowProps(t(`Open history for ${o.base_symbol}`, `Открыть историю ${o.base_symbol}`), () =>
                        openScan("spot", o.base_symbol),
                      )}
                    >
                      <td>
                        <strong>{o.base_symbol}</strong>
                      </td>
                      <td className="mono">{o.spot_pair}</td>
                      <td className={`num ${signCls(o.funding_apr_pct, 1)}`}>{fmtPct(o.funding_apr_pct, 1)}</td>
                      <td className={`num ${signCls(o.net_deposit_apr_pct, 1)}`}>{fmtPct(o.net_deposit_apr_pct, 1)}</td>
                      <td className={`num ${signCls(o.mark_basis_bps, 1)}`}>{fmtBps(o.mark_basis_bps, 1, true)}</td>
                      <td className="num">{fx(o.payback_hours, 1, t("h", "ч"))}</td>
                      <td>
                        <span className="reason-chips">
                          <Tip
                            focusable={false}
                            className={`badge badge-tip ${o.eligible ? "badge-ok" : "badge-warn"}`}
                            text={g(o.eligible ? "cellEligible" : "cellSkip").tip}
                          >
                            {o.eligible ? t("ELIGIBLE", "ПОДХОДИТ") : t("SKIP", "ПРОПУСК")}
                          </Tip>
                          {reasons.slice(0, 2).map((r) => (
                            <Tip key={r.code} focusable={false} className="reason-chip" text={`${r.tip} (${r.code})`}>
                              {r.label}
                            </Tip>
                          ))}
                          {reasons.length > 2 && (
                            <Tip
                              focusable={false}
                              className="reason-chip"
                              text={reasons
                                .slice(2)
                                .map((r) => `• ${r.label}`)
                                .join("\n")}
                            >
                              +{reasons.length - 2}
                            </Tip>
                          )}
                        </span>
                      </td>
                      <td className="deal-chevron" aria-hidden="true">
                        ›
                      </td>
                    </tr>
                    );
                  })}
                  {(data?.spot_perp_scan?.opportunities ?? []).length === 0 && (
                    <tr>
                      <td colSpan={8} className="muted">
                        {t("No Spot+Perp opportunities loaded yet.", "Возможности Spot+Perp пока не загружены.")}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {proMode && (
            <section className="card">
              <div className="section-header">
                <SectionTitle k="secHip3Paper" />
                <div className="mono muted">
                  {data?.hip3_paper?.observed_at_utc ?? t("awaiting first tick", "ожидание первого тика")}
                  {data?.hip3_paper?.ny_session ? ` · ${data.hip3_paper.ny_session}` : ""}
                </div>
              </div>
              <div className="kpi-grid">
                <div className="card">
                  <KpiLabel k="kpiHip3Equity" />
                  <div className="kpi-value">{fmtUsd(data?.hip3_paper?.equity_usd)}</div>
                  <div className={`kpi-sub ${signCls(data?.hip3_paper?.return_pct, 3)}`}>
                    {data?.hip3_paper ? fmtPct(data.hip3_paper.return_pct, 3) : "—"}
                  </div>
                </div>
                <div className="card">
                  <KpiLabel k="kpiHip3Margin" />
                  <div className="kpi-value">{fmtUsd(data?.hip3_paper?.margin_locked_usd)}</div>
                  <div className="kpi-sub">
                    {data?.hip3_paper
                      ? `${fx(data.hip3_paper.margin_utilization_pct, 1, "%")} ${t("util", "исп.")} · ${hip3OpenPairs}`
                      : "—"}
                  </div>
                </div>
                <div className="card">
                  <KpiLabel k="kpiHip3Pnl" />
                  <div className="kpi-value">{fmtUsd(data?.hip3_paper?.cum_funding_usd)}</div>
                  <div className="kpi-sub">
                    {t("Basis", "Базис")} {fmtUsd(data?.hip3_paper?.cum_basis_mtm_usd)} · {t("Fees", "Комиссии")}{" "}
                    {num(data?.hip3_paper?.cum_costs_usd) !== null
                      ? fmtUsd(-Math.abs(data!.hip3_paper!.cum_costs_usd))
                      : "—"}
                  </div>
                </div>
                <div className="card">
                  <KpiLabel k="kpiHip3Closed" />
                  <div className="kpi-value">{data?.hip3_paper?.closed_pairs_count ?? 0}</div>
                  <div className="kpi-sub">
                    {t("Payback achieved", "Окупилось")}: {data?.hip3_paper?.payback_achieved_count ?? 0}
                  </div>
                </div>
              </div>
              <div className="table-wrap" style={{ marginTop: "0.75rem" }}>
                <table>
                  <thead>
                    <tr>
                      <Th k="colTicker" />
                      <Th k="colLegs" />
                      <Th k="colMode" />
                      <Th k="colLegNotional" num />
                      <Th k="colLiveApr" num />
                      <Th k="colOracleDiv" num />
                      <Th k="colHours" num />
                      <Th k="colFunding" num />
                      <Th k="colBasisMtm" num />
                      <Th k="colNetPnl" num />
                    </tr>
                  </thead>
                  <tbody>
                    {Object.values(data?.hip3_paper?.positions ?? {}).map((pos) => (
                      <tr key={pos.base_symbol}>
                        <td>
                          <strong>{pos.base_symbol}</strong>
                        </td>
                        <td className="mono">{`S ${pos.short_symbol} / L ${pos.long_symbol}`}</td>
                        <td>
                          <span className={`badge ${pos.both_growth_mode ? "badge-cyan" : ""}`}>
                            {pos.both_growth_mode ? "⚡ GM" : t("Std", "Станд.")}
                          </span>{" "}
                          <span className={`badge ${pos.any_only_isolated ? "badge-warn" : "badge-ok"}`}>
                            {pos.any_only_isolated ? t("Isolated", "Изол.") : t("Cross", "Кросс")}
                          </span>
                        </td>
                        <td className="num">{fmtUsd(pos.leg_notional_usd)}</td>
                        <td className={`num ${signCls(pos.live_spread_apr_pct, 1)}`}>{fmtPct(pos.live_spread_apr_pct, 1)}</td>
                        <td className={`num ${pos.live_oracle_div_bps > 15 ? "warn" : ""}`}>
                          {fmtBps(pos.live_oracle_div_bps)}
                        </td>
                        <td className="num">{fx(pos.hours_held, 1, t("h", "ч"))}</td>
                        <td className={`num ${signCls(pos.cum_funding_usd)}`}>{fmtUsd(pos.cum_funding_usd)}</td>
                        <td className={`num ${signCls(pos.cum_basis_mtm_usd)}`}>{fmtUsd(pos.cum_basis_mtm_usd)}</td>
                        <td className={`num ${signCls(pos.net_pnl_usd)}`}>
                          <strong>{fmtUsd(pos.net_pnl_usd)}</strong>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}

      {radarView === "signals" && (
        <div className="stack">
          {(data?.artifact_freshness?.onchain_events?.exists ||
            data?.artifact_freshness?.cross_dex_scan?.exists) && (
            <div className="filter-row" data-testid="signals-freshness-pills">
              {renderFreshnessPill("onchain_events", t("On-chain", "Ончейн"))}
              {renderFreshnessPill("cross_dex_scan", "5-DEX")}
            </div>
          )}

          {anyAlert && (
            <div className="alert-banner">
              <strong>
                {t("Active On-Chain Alerts", "Активные on-chain алерты")} ({data?.onchain_events?.observed_at_utc}):
              </strong>{" "}
              <span className="mono">
                {((data?.onchain_events?.active_alert_keys ?? []).map((k) => {
                  if (lang !== "ru") return k;
                  return String(k)
                    .replace(/^H2:\s*/, "H2 (стенка ликвидаций): ")
                    .replace(/^H4:\s*/, "H4 (арбитраж HyperEVM): ")
                    .replace(/^H5:\s*/, "H5 (перекос HLP): ")
                    .replace(/^H6:\s*/, "H6 (стресс стакана): ");
                })).join(" · ") || t("Threshold active", "Порог превышен")}
              </span>
            </div>
          )}

          <section className="card">
            <div className="section-header">
              <div>
                <h2 className="section-title">
                  {proMode ? t("Plain-Language Market & Whale Summary", "Понятная сводка рыночных сигналов и китов") : t("Market events", "События на рынке")}
                </h2>
                <div className="section-sub">
                  {t(
                    "Liquidation clusters, extreme funding traps, and automated risk blocks explained simply",
                    "Крупные уровни ликвидаций, перегретый фандинг и защитные блокировки простыми словами",
                  )}
                </div>
              </div>
            </div>

            {humanSignals.length === 0 ? (
              <div className="muted">
                {t(
                  "Market microstructure is currently calm — no dense whale liquidation walls or stress alerts.",
                  "Рынок в спокойном режиме — крупных стенок ликвидаций и аномалий стакана сейчас нет.",
                )}
              </div>
            ) : (
              <div className="signal-grid">
                {humanSignals.map((sig) => (
                  <div key={sig.key} className="signal-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <strong style={{ fontSize: proMode ? 13.5 : 17 }}>{sig.title}</strong>
                      <span
                        className={`badge ${
                          sig.severity === "warn" ? "badge-warn" : sig.severity === "ok" ? "badge-ok" : "badge-cyan"
                        }`}
                      >
                        {sig.tag}
                      </span>
                    </div>
                    <div className="muted" style={{ fontSize: proMode ? 12.5 : 15, marginTop: 6 }}>
                      {sig.body}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {proMode ? (
            rawSignalsBlock
          ) : (
            <details className="details-pro">
              <summary>
                {t(
                  "🔬 Show raw on-chain & oracle telemetry tables (H2 / L1Read / H5 / H6 / H4)",
                  "🔬 Показать детальные ончейн-таблицы (ликвидации, оракулы L1Read, HLP и пулы HyperEVM)",
                )}
              </summary>
              {rawSignalsBlock}
            </details>
          )}
        </div>
      )}
      {scanSel && scanRow && (
        <ScannerPairModal
          kind={scanSel.list === "spot" ? "spot_perp" : "hip3"}
          base={scanRow.base}
          legs={scanRow.short && scanRow.long ? { short: scanRow.short, long: scanRow.long } : null}
          source={scanSel.list === "live" ? "live" : scanSel.list === "persist" ? "persistence" : undefined}
          liveApr={
            scanSel.list === "live"
              ? (hip3LiveOppsFiltered.find(
                  (o) => o.base_symbol === scanRow.base && o.short_symbol === scanRow.short && o.long_symbol === scanRow.long,
                )?.spread_apr_pct ?? null)
              : null
          }
          persist={
            (data?.frontier_history?.hip3_persistence ?? []).find(
              (r) => r.base_symbol === scanRow.base && r.short_symbol === scanRow.short && r.long_symbol === scanRow.long,
            ) ?? null
          }
          spot={scanSel.list === "spot" ? (spotScanRows.find((r) => r.base_symbol === scanRow.base) ?? null) : null}
          onClose={() => setScanSel(null)}
          onPrev={() => stepScan(-1)}
          onNext={() => stepScan(1)}
          position={{ index: scanIdx, total: scanRows.length }}
        />
      )}
    </div>
  );
}
