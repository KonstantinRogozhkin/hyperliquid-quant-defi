import { useMemo, useState } from "react";
import { PaybackFanChart } from "./Charts";
import { KpiLabel, SectionTitle, Th } from "./Tooltip";
import { useLang } from "../i18n";
import type { OverviewPayload, PaybackChurnRow, PaybackPayload, PaybackStrategyRow } from "../types";

function fmtUsd(v: unknown, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  const sign = v < 0 && abs >= 0.5 * Math.pow(10, -digits) ? "-" : "";
  return `${sign}$${abs.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtSignedUsd(v: unknown, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs < 0.5 * Math.pow(10, -digits)) return `$0.${"0".repeat(digits)}`;
  const sign = v > 0 ? "+" : "-";
  return `${sign}$${abs.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtPct(v: unknown, digits = 2, signed = true): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const norm = Math.abs(v) < 0.5 * Math.pow(10, -digits) ? 0 : v;
  return `${signed && norm >= 0 ? "+" : ""}${norm.toFixed(digits)}%`;
}

function signCls(v: unknown, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "";
  if (Math.abs(v) < 0.5 * Math.pow(10, -digits)) return "";
  return v > 0 ? "pos" : v < 0 ? "neg" : "";
}

function statusBadgeCls(code: string): string {
  if (code === "in_profit") return "badge-ok";
  if (code === "recovering") return "badge-cyan";
  if (code === "in_cash_waiting") return "badge-warn";
  return "badge-danger";
}

function verdictBadge(row: PaybackChurnRow, isRu: boolean): { cls: string; text: string } {
  if (row.verdict === "healthy_carry") {
    return { cls: "badge-ok", text: isRu ? "Кэри > комиссий" : "Carry > Fees" };
  }
  if (row.verdict === "idle_cash") {
    return { cls: "badge-warn", text: isRu ? "Ждёт входа в кэше" : "Idle in Cash" };
  }
  if (row.verdict === "thin_book_outlier") {
    return { cls: "badge-danger", text: isRu ? "Прострел тонкого стакана" : "Thin-Book Outlier" };
  }
  return { cls: "badge-warn", text: isRu ? "Комиссии > кэри" : "Fee Churn > Carry" };
}

export function CapitalPaybackTab({
  payback,
  overview,
}: {
  payback: PaybackPayload | null | undefined;
  overview: OverviewPayload | null;
}) {
  const { lang, t } = useLang();
  const isRu = lang === "ru";
  const strategies = payback?.strategies ?? [];
  const defaultId = payback?.primary_strategy_id ?? strategies[0]?.strategy_id ?? "autopilot";
  const [selectedId, setSelectedId] = useState<string>(defaultId);
  const [horizon, setHorizon] = useState<30 | 90>(30);

  const selectedStrategy: PaybackStrategyRow | null = useMemo(() => {
    if (strategies.length === 0) return null;
    return strategies.find((s) => s.strategy_id === selectedId) ?? strategies[0];
  }, [strategies, selectedId]);

  const openDeals = payback?.open_positions ?? [];
  const churnRows = payback?.churn_detectors ?? [];

  if (!payback || strategies.length === 0 || !selectedStrategy) {
    return (
      <div className="card muted">
        {overview
          ? t(
              "Payback telemetry is initializing — refresh in a few seconds.",
              "Расчёт окупаемости инициализируется — обновите страницу через несколько секунд.",
            )
          : t("Loading capital & payback telemetry...", "Загрузка расчёта окупаемости и капитала...")}
      </div>
    );
  }

  const s = selectedStrategy;
  const inSurplus = s.current_equity_usd >= s.starting_capital_usd + s.est_exit_cost_usd - 0.01;
  const forecastSeries = horizon === 90 ? s.forecast_90d : s.forecast_30d;

  return (
    <div className="stack" data-testid="capital-payback-tab">
      {/* Portfolio selector bar */}
      <section className="card" style={{ padding: "12px 16px" }}>
        <div className="section-header" style={{ marginBottom: 0 }}>
          <div>
            <strong>
              {t("Where We Are & Capital Trajectory:", "Где мы сейчас и куда движется капитал:")}
            </strong>{" "}
            <span className="section-sub">
              {t(
                "Select any portfolio below to inspect its breakeven distance, carry speed, and 30/90-day scenario fan.",
                "Выберите портфель, чтобы увидеть дистанцию до безубытка, скорость заработка и веер сценариев на 30/90 дней.",
              )}
            </span>
          </div>
          <div className="segmented" role="group" aria-label={t("Select strategy for payback view", "Выбор стратегии")}>
            {strategies.map((st) => {
              const active = st.strategy_id === s.strategy_id;
              return (
                <button
                  key={st.strategy_id}
                  type="button"
                  className={`btn btn-sm ${active ? "tab-active" : ""}`}
                  aria-pressed={active}
                  onClick={() => setSelectedId(st.strategy_id)}
                >
                  {isRu ? st.label_ru : st.label_en}
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* 1. Four Top KPI Cards */}
      <section className="kpi-grid">
        {/* Card 1: Distance to Breakeven or Net Surplus */}
        <div className="card">
          <KpiLabel k="kpiPaybackGap" />
          <div className={`kpi-value ${inSurplus ? "pos" : "warn"}`}>
            {inSurplus
              ? `+${fmtUsd(s.profit_above_start_usd)}`
              : `${t("Need", "До нуля")} +${fmtUsd(s.breakeven_required_usd)}`}
          </div>
          <div className="kpi-sub">
            {fmtUsd(s.current_equity_usd)} / {fmtUsd(s.starting_capital_usd)} ({fmtPct(s.net_delta_pct, 2)})
            {s.est_exit_cost_usd > 0.01
              ? ` · ${t("incl. exit", "с выходом")} ${fmtUsd(s.est_exit_cost_usd)}`
              : ""}
          </div>
        </div>

        {/* Card 2: Current Carry Velocity */}
        <div className="card">
          <KpiLabel k="kpiCarryVelocity" />
          <div className={`kpi-value ${signCls(s.net_carry_per_day_usd)}`}>
            {fmtSignedUsd(s.net_carry_per_day_usd)}/{t("day", "день")}
          </div>
          <div className="kpi-sub">
            ~{fmtSignedUsd(s.net_carry_per_month_usd, 0)}/{t("mo", "мес")} ·{" "}
            {fmtPct(s.current_net_apr_pct, 2)} {t("net APR", "чистых годовых")}
            {s.mgmt_fee_per_day_usd > 0.01
              ? ` (${t("mgmt", "упр.")} -${fmtUsd(s.mgmt_fee_per_day_usd)}/${t("d", "д")})`
              : ""}
          </div>
        </div>

        {/* Card 3: Estimated Breakeven ETA */}
        <div className="card">
          <KpiLabel k="kpiBreakevenEta" />
          <div
            className={`kpi-value ${
              s.status_code === "in_profit"
                ? "pos"
                : s.status_code === "recovering"
                  ? ""
                  : "warn"
            }`}
          >
            {s.status_code === "in_profit"
              ? t("0 d · In Profit", "0 дн. · В плюсе")
              : s.eta_breakeven_days !== null
                ? `~${s.eta_breakeven_days.toFixed(1)} ${t("days", "дн.")}`
                : s.eta_target_mode_days !== null
                  ? `~${s.eta_target_mode_days.toFixed(1)} ${t("d (target)", "дн. (цель)")}`
                  : "—"}
          </div>
          <div className="kpi-sub">
            {s.status_code === "recovering" && s.eta_breakeven_date_utc
              ? `${t("Target date", "Ожид. дата")}: ${s.eta_breakeven_date_utc}`
              : isRu
                ? s.status_ru
                : s.status_en}
          </div>
        </div>

        {/* Card 4: Sunk & Exit Fees Recovered Progress Bar */}
        <div className="card">
          <KpiLabel k="kpiFeeRecovery" />
          <div className="kpi-value">
            {s.raw_fees_recovered_pct > 100
              ? `${s.raw_fees_recovered_pct.toFixed(0)}%`
              : `${s.fees_recovered_pct.toFixed(1)}%`}
          </div>
          <div className="bar-track" style={{ marginTop: 8, marginBottom: 6 }}>
            <div
              className={`bar-fill ${
                s.fees_recovered_pct >= 100
                  ? "bar-fill-green"
                  : s.fees_recovered_pct >= 40
                    ? ""
                    : "bar-fill-amber"
              }`}
              style={{ width: `${Math.min(100, Math.max(0, s.fees_recovered_pct))}%` }}
            />
          </div>
          <div className="kpi-sub">
            {s.earned_carry_usd >= 0
              ? `${t("Earned", "Отбито")} ${fmtUsd(s.earned_carry_usd)} ${t("of", "из")} ${fmtUsd(s.total_fee_budget_usd)} ${t("fees", "комиссий")}`
              : `${t("Net funding", "Фандинг")} ${fmtSignedUsd(s.earned_carry_usd)} · ${t("fees", "комиссий")} ${fmtUsd(s.total_fee_budget_usd)}`}
          </div>
        </div>
      </section>

      {/* 2. Capital Curve + 30 / 90D 3-Scenario Fan Chart */}
      <section className="card">
        <div className="section-header">
          <div>
            <SectionTitle k="secPaybackFan" suffix={` · ${isRu ? s.label_ru : s.label_en}`} />
            <div className="section-sub">
              {t(
                `Formula: Breakeven Days = (Gap + Est. Exit Fee) / Net Daily Carry · Working target ${s.target_working_apr_pct.toFixed(1)}% APR`,
                `Формула: Дней до нуля = (Отставание от старта + Комиссия выхода) / Чистая скорость $/день · Целевой режим ${s.target_working_apr_pct.toFixed(1)}% годовых`,
              )}
            </div>
          </div>
          <div className="segmented" role="group" aria-label={t("Forecast horizon", "Горизонт прогноза")}>
            <button
              type="button"
              className={`btn btn-sm ${horizon === 30 ? "tab-active" : ""}`}
              aria-pressed={horizon === 30}
              onClick={() => setHorizon(30)}
            >
              {t("30 Days", "30 дней")}
            </button>
            <button
              type="button"
              className={`btn btn-sm ${horizon === 90 ? "tab-active" : ""}`}
              aria-pressed={horizon === 90}
              onClick={() => setHorizon(90)}
            >
              {t("90 Days", "90 дней")}
            </button>
          </div>
        </div>

        <PaybackFanChart
          history={s.history}
          forecast={forecastSeries}
          startingCapitalUsd={s.starting_capital_usd}
          etaDays={s.eta_breakeven_days}
          etaDateUtc={s.eta_breakeven_date_utc}
        />

        {forecastSeries.length >= 2 && (
          <div className="kpi-sub" style={{ marginTop: 8 }}>
            {(() => {
              const lastPt = forecastSeries[forecastSeries.length - 1];
              return t(
                `+${horizon}d projection (${lastPt.date}): Current pace ${fmtUsd(lastPt.current_pace_usd)} · Working mode ${fmtUsd(lastPt.target_mode_usd)} · Conservative ${fmtUsd(lastPt.conservative_usd)}`,
                `Прогноз через +${horizon} дн. (${lastPt.date}): Текущий темп ${fmtUsd(lastPt.current_pace_usd)} · Рабочий режим ${fmtUsd(lastPt.target_mode_usd)} · Осторожный ${fmtUsd(lastPt.conservative_usd)}`,
              );
            })()}
          </div>
        )}
      </section>

      {/* 3A. Payback Anatomy by Strategy */}
      <section className="card">
        <div className="section-header">
          <SectionTitle k="secPaybackStrategies" />
          <span className="section-sub">
            {t("Click a row to plot its forecast fan above", "Нажмите на строку, чтобы построить её прогноз выше")}
          </span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <Th k="colStratBench" />
                <Th k="colPbCapital" num />
                <Th k="colPbFeeBudget" num />
                <Th k="colPbEarnedCarry" num />
                <Th k="colBasisMtm" num />
                <Th k="colPbProgress" />
                <Th k="colPbVelocity" num />
                <Th k="colPbEtaStatus" />
              </tr>
            </thead>
            <tbody>
              {strategies.map((row) => {
                const isSel = row.strategy_id === s.strategy_id;
                return (
                  <tr
                    key={row.strategy_id}
                    className="row-interactive"
                    style={isSel ? { background: "rgba(56, 189, 248, 0.09)" } : undefined}
                    onClick={() => setSelectedId(row.strategy_id)}
                  >
                    <td>
                      <strong>{isRu ? row.label_ru : row.label_en}</strong>
                      <div className="section-sub">
                        {row.open_positions_count} {t("open pos", "откр. поз.")}
                        {row.reserve_notional_usd > 0
                          ? ` · HLP ${fmtUsd(row.reserve_notional_usd, 0)}`
                          : ""}
                      </div>
                    </td>
                    <td className="num">
                      <div>
                        {fmtUsd(row.starting_capital_usd, 0)} →{" "}
                        <strong className={signCls(row.net_delta_usd)}>{fmtUsd(row.current_equity_usd)}</strong>
                      </div>
                      <div className={`section-sub ${signCls(row.net_delta_usd)}`}>
                        {fmtSignedUsd(row.net_delta_usd)} ({fmtPct(row.net_delta_pct, 2)})
                      </div>
                    </td>
                    <td className="num warn">-{fmtUsd(row.total_fee_budget_usd)}</td>
                    <td className={`num ${signCls(row.earned_carry_usd)}`}>{fmtSignedUsd(row.earned_carry_usd)}</td>
                    <td className={`num ${signCls(row.basis_mtm_usd)}`}>{fmtSignedUsd(row.basis_mtm_usd)}</td>
                    <td style={{ minWidth: 145 }}>
                      <div className="bar-meta mono">
                        <span>{row.fees_recovered_pct.toFixed(0)}%</span>
                        <span className="muted">
                          {row.raw_fees_recovered_pct > 100 ? `(${row.raw_fees_recovered_pct.toFixed(0)}%)` : ""}
                        </span>
                      </div>
                      <div className="bar-track">
                        <div
                          className={`bar-fill ${
                            row.fees_recovered_pct >= 100
                              ? "bar-fill-green"
                              : row.fees_recovered_pct >= 40
                                ? ""
                                : "bar-fill-amber"
                          }`}
                          style={{ width: `${Math.min(100, Math.max(0, row.fees_recovered_pct))}%` }}
                        />
                      </div>
                    </td>
                    <td className={`num ${signCls(row.net_carry_per_day_usd)}`}>
                      <div>
                        {fmtSignedUsd(row.net_carry_per_day_usd)}/{t("d", "д")}
                      </div>
                      <div className="section-sub">{fmtPct(row.current_net_apr_pct, 2)} APR</div>
                    </td>
                    <td>
                      <span className={`badge ${statusBadgeCls(row.status_code)}`}>
                        {isRu ? row.status_ru : row.status_en}
                      </span>
                      {row.status_code !== "in_profit" &&
                        row.eta_breakeven_days === null &&
                        row.eta_target_mode_days !== null && (
                          <div className="section-sub mono">
                            {t("At target APR", "В рабочем режиме")}: ~{row.eta_target_mode_days.toFixed(1)}
                            {t("d", "д")}
                          </div>
                        )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 3B. Open Deals & Reserve Payback Anatomy */}
      <section className="card">
        <div className="section-header">
          <SectionTitle k="secPaybackDeals" />
          <span className="section-sub">
            {openDeals.length} {t("active legs / reserves", "активных позиций и резервов")}
          </span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <Th k="colCoin" />
                <Th k="colStratBench" />
                <Th k="colDirection" />
                <Th k="colNotional" num />
                <Th k="colPbFeeBudget" num />
                <Th k="colPbEarnedCarry" num />
                <Th k="colBasisMtm" num />
                <Th k="colPbProgress" />
                <Th k="colPbVelocity" num />
                <Th k="colPbEtaStatus" />
              </tr>
            </thead>
            <tbody>
              {openDeals.map((d, idx) => (
                <tr key={`${d.strategy_id}-${d.symbol}-${idx}`}>
                  <td>
                    <strong>{d.symbol}</strong>
                    {d.hours_held !== null && (
                      <div className="section-sub">
                        {d.hours_held.toFixed(1)} {t("h held", "ч в сделке")}
                      </div>
                    )}
                  </td>
                  <td>{isRu ? d.strategy_label_ru : d.strategy_label_en}</td>
                  <td className="mono">{d.direction}</td>
                  <td className="num">{fmtUsd(d.notional_usd, 0)}</td>
                  <td className="num warn">-{fmtUsd(d.entry_plus_exit_cost_usd)}</td>
                  <td className={`num ${signCls(d.earned_carry_usd)}`}>{fmtSignedUsd(d.earned_carry_usd)}</td>
                  <td className={`num ${signCls(d.basis_mtm_usd)}`}>{fmtSignedUsd(d.basis_mtm_usd)}</td>
                  <td style={{ minWidth: 120 }}>
                    <div className="bar-meta mono">
                      <span>{d.payback_pct.toFixed(0)}%</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${d.payback_pct >= 100 ? "bar-fill-green" : ""}`}
                        style={{ width: `${Math.min(100, Math.max(0, d.payback_pct))}%` }}
                      />
                    </div>
                  </td>
                  <td className={`num ${signCls(d.carry_per_day_usd)}`}>
                    {fmtSignedUsd(d.carry_per_day_usd)}/{t("d", "д")} · {fmtPct(d.live_apr_pct, 1)}
                  </td>
                  <td>
                    <span className={`badge ${statusBadgeCls(d.status_code)}`}>
                      {isRu ? d.status_ru : d.status_en}
                    </span>
                  </td>
                </tr>
              ))}
              {openDeals.length === 0 && (
                <tr>
                  <td colSpan={10} className="muted">
                    {t(
                      "All sleeves are currently waiting in cash for clean entry spreads.",
                      "Все рукава сейчас в кэше в ожидании устойчивого спреда для входа.",
                    )}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* 4. Churn vs Carry & Thin-Book Guard Detector */}
      <section className="card">
        <div className="section-header">
          <SectionTitle k="secChurnDetector" />
          <span className="badge badge-ok">
            {t("🛡 Testnet Thin-Book Guards Enabled", "🛡 Защита от пустого стакана активна")}
          </span>
        </div>
        <div className="grid-2" style={{ marginBottom: 0 }}>
          {churnRows.map((row) => {
            const vb = verdictBadge(row, isRu);
            return (
              <div key={row.strategy_id} className="card" style={{ background: "var(--panel-alt)" }}>
                <div className="section-header" style={{ marginBottom: 8 }}>
                  <strong>{isRu ? row.label_ru : row.label_en}</strong>
                  <span className={`badge ${vb.cls}`}>{vb.text}</span>
                </div>
                <div className="kpi-sub" style={{ marginBottom: 8 }}>
                  {t("Daily carry", "Доход кэри")}:{" "}
                  <strong className={signCls(row.daily_carry_usd)}>
                    {fmtSignedUsd(row.daily_carry_usd)}/{t("d", "д")}
                  </strong>{" "}
                  · {t("Fee burn", "Комиссии")}:{" "}
                  <strong className="warn">
                    -{fmtUsd(row.daily_fee_burn_usd)}/{t("d", "д")}
                  </strong>
                  {row.recovery_days_at_15pct_apr !== null && row.recovery_days_at_15pct_apr > 0
                    ? ` · ${t("15% APR recovery", "возврат при 15% APR")}: ~${row.recovery_days_at_15pct_apr.toFixed(0)}${t("d", "д")}`
                    : ""}
                </div>
                <div style={{ fontSize: 13 }}>{isRu ? row.note_ru : row.note_en}</div>
                {row.thin_book_guards_active && row.thin_book_guards && (
                  <div className="filter-row" style={{ marginTop: 10 }}>
                    <span className="badge badge-cyan">
                      {t("Spread", "Спред")} ≤ {row.thin_book_guards.max_entry_spread_bps} bps
                    </span>
                    <span className="badge badge-cyan">
                      {t("L2 Top-5", "Глубина L2")} ≥ ${row.thin_book_guards.min_entry_top5_depth_usd} /{" "}
                      {row.thin_book_guards.min_entry_depth_order_mult}x
                    </span>
                    <span className="badge badge-cyan">
                      {t("Oracle band", "Коридор оракула")} ≤ {row.thin_book_guards.max_entry_oracle_dev_pct}%
                    </span>
                    <span className="badge badge-cyan">
                      {t("Alt cap", "Вес альта")} ≤ {row.thin_book_guards.max_alt_coin_weight_pct}%
                    </span>
                    <span className="badge badge-cyan">
                      {t("Exit collar", "Коридор выхода")} ±{row.thin_book_guards.max_exit_oracle_collar_pct}%
                    </span>
                    {row.recent_blocked_coins.length > 0 && (
                      <span className="badge badge-warn">
                        {t("Blocked", "Отсечены")}: {row.recent_blocked_coins.join(", ")}
                      </span>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
