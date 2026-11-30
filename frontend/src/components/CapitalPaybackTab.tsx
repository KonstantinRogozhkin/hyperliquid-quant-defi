import { useMemo, useState } from "react";
import { PaybackFanChart } from "./Charts";
import { KpiLabel, SectionTitle, Th } from "./Tooltip";
import { useLang } from "../i18n";
import type {
  OverviewPayload,
  PaybackChurnRow,
  PaybackOpenPositionRow,
  PaybackPayload,
  PaybackStrategyRow,
} from "../types";

const EXPERIMENTAL_PAYBACK_IDS = new Set(["metamodel_paper", "testnet_alo_live", "mm_paper_queue"]);

function isAutopilotAllocated(overview: OverviewPayload | null | undefined, id?: string): boolean {
  if (!id || !overview?.autopilot?.sleeves) return false;
  const aliases =
    id === "metamodel_paper" || id === "metamodel"
      ? ["metamodel_paper", "metamodel"]
      : id === "mm_paper_queue"
        ? ["mm_paper_queue", "mm_as_sleeve"]
        : [id];
  return overview.autopilot.sleeves.some(
    (sl) =>
      aliases.includes(sl.name) &&
      (safeNum(sl.allocation_usd) > 1 || safeNum(sl.actual_weight_pct) > 0.01 || safeNum(sl.target_weight_pct) > 0.01),
  );
}

function isExpPayback(id?: string, flag?: boolean, overview?: OverviewPayload | null): boolean {
  if (isAutopilotAllocated(overview, id)) return false;
  if (typeof flag === "boolean") return flag;
  return typeof id === "string" && EXPERIMENTAL_PAYBACK_IDS.has(id);
}

function safeNum(v: unknown, fallback = 0): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function fmtUsd(v: unknown, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  const sign = v < 0 && abs >= 0.5 * Math.pow(10, -digits) ? "-" : "";
  return `${sign}$${abs.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtCostUsd(v: unknown, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs < 0.5 * Math.pow(10, -digits)) return `$0.${"0".repeat(digits)}`;
  return fmtUsd(-abs, digits);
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
  if (code === "recovering" || code === "active_positions") return "badge-cyan";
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
  const [scopeAll, setScopeAll] = useState<boolean>(false);
  const [showExpPositions, setShowExpPositions] = useState<boolean>(false);

  const selectedStrategy: PaybackStrategyRow | null = useMemo(() => {
    if (strategies.length === 0) return null;
    return strategies.find((s) => s.strategy_id === selectedId) ?? strategies[0];
  }, [strategies, selectedId]);

  const allOpenDeals = payback?.open_positions ?? [];
  const allChurnRows = payback?.churn_detectors ?? [];
  const allClosedSummaries = payback?.closed_summary ?? [];
  const allClosedDeals = payback?.recent_closed_deals ?? [];
  const borosLocks = payback?.boros_locks ?? [];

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
  const selectedIsExp = isExpPayback(s.strategy_id, s.is_experimental, overview);
  const coreStrategiesRaw = strategies.filter((st) => !isExpPayback(st.strategy_id, st.is_experimental, overview));
  const expStrategies = strategies.filter((st) => isExpPayback(st.strategy_id, st.is_experimental, overview));
  const coreStrategies = coreStrategiesRaw.length > 0 ? coreStrategiesRaw : strategies;

  const coreOpenDeals = allOpenDeals.filter((d) => !isExpPayback(d.strategy_id, d.is_experimental, overview));
  const expOpenDeals = allOpenDeals.filter((d) => isExpPayback(d.strategy_id, d.is_experimental, overview));
  const coreChurnRows = allChurnRows.filter((c) => !isExpPayback(c.strategy_id, c.is_experimental, overview));
  const expChurnRows = allChurnRows.filter((c) => isExpPayback(c.strategy_id, c.is_experimental, overview));
  const coreClosedSummaries = allClosedSummaries.filter((c) => !isExpPayback(c.strategy_id, c.is_experimental, overview));
  const coreClosedDeals = allClosedDeals.filter((d) => !isExpPayback(d.strategy_id, d.is_experimental, overview));

  const isMasterView = scopeAll || s.strategy_id === "autopilot";
  const openDeals =
    selectedIsExp && !scopeAll
      ? allOpenDeals.filter((d) => d.strategy_id === s.strategy_id)
      : isMasterView
        ? coreOpenDeals
        : coreOpenDeals.filter((d) => d.strategy_id === s.strategy_id);
  const churnRows =
    selectedIsExp && !scopeAll
      ? allChurnRows.filter((c) => c.strategy_id === s.strategy_id)
      : isMasterView
        ? coreChurnRows
        : coreChurnRows.filter((c) => c.strategy_id === s.strategy_id);
  const closedSummaries =
    selectedIsExp && !scopeAll
      ? allClosedSummaries.filter((c) => c.strategy_id === s.strategy_id)
      : isMasterView
        ? coreClosedSummaries
        : coreClosedSummaries.filter((c) => c.strategy_id === s.strategy_id);
  const closedDeals =
    selectedIsExp && !scopeAll
      ? allClosedDeals.filter((d) => d.strategy_id === s.strategy_id)
      : isMasterView
        ? coreClosedDeals
        : coreClosedDeals.filter((d) => d.strategy_id === s.strategy_id);
  const showBorosLocks = borosLocks.length > 0 && (isMasterView || s.strategy_id === "spot_perp_paper");
  const goLiveGate = payback.go_live_gate;
  const hasExperimentsSection = expStrategies.length > 0 || expChurnRows.length > 0 || expOpenDeals.length > 0;

  const renderStrategyRow = (row: PaybackStrategyRow) => {
    const isSel = row.strategy_id === s.strategy_id;
    const rowFeePct = safeNum(row.fees_recovered_pct);
    const rowRawPct = safeNum(row.raw_fees_recovered_pct);
    return (
      <tr
        key={row.strategy_id}
        className="row-interactive"
        tabIndex={0}
        aria-selected={isSel}
        style={isSel ? { background: "rgba(56, 189, 248, 0.09)" } : undefined}
        onClick={() => setSelectedId(row.strategy_id)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setSelectedId(row.strategy_id);
          }
        }}
      >
        <td>
          <strong>{isRu ? row.label_ru : row.label_en}</strong>
          <div className="section-sub">
            {row.open_positions_count} {t("open pos", "откр. поз.")}
            {safeNum(row.reserve_notional_usd) > 0 ? ` · HLP ${fmtUsd(row.reserve_notional_usd, 0)}` : ""}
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
        <td className={`num ${safeNum(row.total_fee_budget_usd) >= 0.005 ? "warn" : "muted"}`}>
          {fmtCostUsd(row.total_fee_budget_usd)}
        </td>
        <td className={`num ${signCls(row.earned_carry_usd)}`}>{fmtSignedUsd(row.earned_carry_usd)}</td>
        <td className={`num ${signCls(row.basis_mtm_usd)}`}>{fmtSignedUsd(row.basis_mtm_usd)}</td>
        <td style={{ minWidth: 145 }}>
          <div className="bar-meta mono">
            <span>{rowFeePct.toFixed(0)}%</span>
            <span className="muted">{rowRawPct > 100 ? `(${rowRawPct.toFixed(0)}%)` : ""}</span>
          </div>
          <div className="bar-track">
            <div
              className={`bar-fill ${
                rowFeePct >= 100 ? "bar-fill-green" : rowFeePct >= 40 ? "" : "bar-fill-amber"
              }`}
              style={{ width: `${Math.min(100, Math.max(0, rowFeePct))}%` }}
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
          <span className={`badge ${statusBadgeCls(row.status_code)}`}>{isRu ? row.status_ru : row.status_en}</span>
          {row.status_code !== "in_profit" &&
            row.eta_breakeven_days === null &&
            typeof row.eta_target_mode_days === "number" &&
            Number.isFinite(row.eta_target_mode_days) &&
            row.eta_target_mode_days > 0 && (
              <div className="section-sub mono">
                {t("At target APR", "В рабочем режиме")}: ~{row.eta_target_mode_days.toFixed(1)}
                {t("d", "д")}
              </div>
            )}
        </td>
      </tr>
    );
  };

  const renderOpenDealRow = (d: PaybackOpenPositionRow, idx: number) => {
    const dealPb = safeNum(d.payback_pct);
    const carryPb =
      typeof d.carry_payback_pct === "number" && Number.isFinite(d.carry_payback_pct) ? d.carry_payback_pct : null;
    return (
      <tr key={`${d.strategy_id}-${d.symbol}-${idx}`}>
        <td>
          <strong>{d.symbol}</strong>
          {typeof d.hours_held === "number" && Number.isFinite(d.hours_held) && (
            <div className="section-sub">
              {d.hours_held.toFixed(1)} {t("h held", "ч в сделке")}
            </div>
          )}
        </td>
        <td>{isRu ? d.strategy_label_ru : d.strategy_label_en}</td>
        <td className="mono">{d.direction}</td>
        <td className="num">{fmtUsd(d.notional_usd, 0)}</td>
        <td className={`num ${safeNum(d.entry_plus_exit_cost_usd) >= 0.005 ? "warn" : "muted"}`}>
          {fmtCostUsd(d.entry_plus_exit_cost_usd)}
        </td>
        <td className={`num ${signCls(d.earned_carry_usd)}`}>{fmtSignedUsd(d.earned_carry_usd)}</td>
        <td className={`num ${signCls(d.basis_mtm_usd)}`}>{fmtSignedUsd(d.basis_mtm_usd)}</td>
        <td style={{ minWidth: 120 }}>
          <div className="bar-meta mono">
            <span>{dealPb.toFixed(0)}%</span>
          </div>
          <div className="bar-track">
            <div
              className={`bar-fill ${dealPb >= 100 ? "bar-fill-green" : ""}`}
              style={{ width: `${Math.min(100, Math.max(0, dealPb))}%` }}
            />
          </div>
          {carryPb !== null && carryPb > dealPb + 1.0 && (
            <div className="section-sub">
              {t("Funding only", "Фандингом")}: {carryPb.toFixed(0)}%
            </div>
          )}
        </td>
        <td className={`num ${signCls(d.carry_per_day_usd)}`}>
          {fmtSignedUsd(d.carry_per_day_usd)}/{t("d", "д")} · {fmtPct(d.live_apr_pct, 1)}
        </td>
        <td>
          <span className={`badge ${statusBadgeCls(d.status_code)}`}>{isRu ? d.status_ru : d.status_en}</span>
        </td>
      </tr>
    );
  };

  const renderChurnCard = (row: PaybackChurnRow) => {
    const vb = verdictBadge(row, isRu);
    const blockedList = row.recent_blocked_coins ?? [];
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
          <strong className={safeNum(row.daily_fee_burn_usd) >= 0.005 ? "warn" : ""}>
            {fmtCostUsd(row.daily_fee_burn_usd)}/{t("d", "д")}
          </strong>
          {typeof row.recovery_days_at_15pct_apr === "number" && row.recovery_days_at_15pct_apr > 0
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
            {blockedList.length > 0 && (
              <span className="badge badge-warn">
                {t("Blocked", "Отсечены")}: {blockedList.join(", ")}
              </span>
            )}
          </div>
        )}
      </div>
    );
  };

  const atParIdle =
    s.status_code === "in_cash_waiting" && safeNum(s.breakeven_required_usd) <= 0.01 && safeNum(s.profit_above_start_usd) <= 0.01;
  const inSurplus =
    !atParIdle && safeNum(s.current_equity_usd) >= safeNum(s.starting_capital_usd) + safeNum(s.est_exit_cost_usd) - 0.01;
  const forecastSeries = horizon === 90 ? (s.forecast_90d ?? []) : (s.forecast_30d ?? []);
  const feePct = safeNum(s.fees_recovered_pct);
  const rawFeePct = safeNum(s.raw_fees_recovered_pct);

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
            {coreStrategies.map((st) => {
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
            {expStrategies.map((st) => {
              const active = st.strategy_id === s.strategy_id;
              return (
                <button
                  key={st.strategy_id}
                  type="button"
                  className={`btn btn-sm ${active ? "tab-active" : ""}`}
                  aria-pressed={active}
                  title={t("Experimental / Sandbox sleeve (0% Autopilot weight)", "Экспериментальный рукав / песочница (0% вес в Автопилоте)")}
                  onClick={() => setSelectedId(st.strategy_id)}
                >
                  🧪 {isRu ? st.label_ru : st.label_en}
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
          <div className={`kpi-value ${inSurplus ? "pos" : atParIdle ? "" : "warn"}`}>
            {inSurplus
              ? `+${fmtUsd(s.profit_above_start_usd)}`
              : atParIdle
                ? t("At Par ($0.00)", "Без просадки ($0.00)")
                : `${t("Need", "До нуля")} +${fmtUsd(s.breakeven_required_usd)}`}
          </div>
          <div className="kpi-sub">
            {fmtUsd(s.current_equity_usd)} / {fmtUsd(s.starting_capital_usd)} ({fmtPct(s.net_delta_pct, 2)})
            {safeNum(s.est_exit_cost_usd) > 0.01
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
            {safeNum(s.mgmt_fee_per_day_usd) > 0.01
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
                : s.status_code === "recovering" || atParIdle
                  ? ""
                  : "warn"
            }`}
          >
            {s.status_code === "in_profit"
              ? t("0 d · In Profit", "0 дн. · В плюсе")
              : atParIdle
                ? t("In Cash", "В кэше")
                : typeof s.eta_breakeven_days === "number" && Number.isFinite(s.eta_breakeven_days) && s.eta_breakeven_days > 0
                  ? `~${s.eta_breakeven_days.toFixed(1)} ${t("days", "дн.")}`
                  : typeof s.eta_target_mode_days === "number" && Number.isFinite(s.eta_target_mode_days) && s.eta_target_mode_days > 0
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
            {rawFeePct > 100 ? `${rawFeePct.toFixed(0)}%` : `${feePct.toFixed(1)}%`}
          </div>
          <div className="bar-track" style={{ marginTop: 8, marginBottom: 6 }}>
            <div
              className={`bar-fill ${
                feePct >= 100 ? "bar-fill-green" : feePct >= 40 ? "" : "bar-fill-amber"
              }`}
              style={{ width: `${Math.min(100, Math.max(0, feePct))}%` }}
            />
          </div>
          <div className="kpi-sub">
            {safeNum(s.earned_carry_usd) >= 0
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
                `Formula: Breakeven Days = (Gap + Est. Exit Fee) / Net Daily Carry · Working target ${safeNum(s.target_working_apr_pct).toFixed(1)}% APR`,
                `Формула: Дней до нуля = (Отставание от старта + Комиссия выхода) / Чистая скорость $/день · Целевой режим ${safeNum(s.target_working_apr_pct).toFixed(1)}% годовых`,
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
          history={s.history ?? []}
          forecast={forecastSeries}
          startingCapitalUsd={safeNum(s.starting_capital_usd, 100000)}
          etaDays={s.eta_breakeven_days}
          etaDateUtc={s.eta_breakeven_date_utc}
          estExitCostUsd={safeNum(s.est_exit_cost_usd)}
          etaTargetDays={s.eta_target_mode_days}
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

      {/* 3A. Payback Anatomy by Strategy (Core Portfolio) */}
      <section className="card">
        <div className="section-header">
          <div>
            <SectionTitle k="secPaybackStrategies" />
            <div className="section-sub">
              {t(
                "Core capital sleeves · Zero-weight experimental sleeves are isolated in Sandbox below",
                "Основные портфели капитала · Экспериментальные рукава с 0% весом вынесены в «Песочницу» ниже",
              )}
            </div>
          </div>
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
            <tbody>{coreStrategies.map((row) => renderStrategyRow(row))}</tbody>
          </table>
        </div>
      </section>

      {/* 3B. Open Deals & Reserve Payback Anatomy (Core Portfolio) */}
      <section className="card">
        <div className="section-header">
          <div>
            <SectionTitle k="secPaybackDeals" />
            <div className="section-sub">
              {openDeals.length} {t("active legs / reserves", "активных позиций и резервов")}
            </div>
          </div>
          {s.strategy_id !== "autopilot" && (
            <div className="segmented" role="group" aria-label={t("Deals scope", "Охват сделок")}>
              <button
                type="button"
                className={`btn btn-sm ${!scopeAll ? "tab-active" : ""}`}
                aria-pressed={!scopeAll}
                onClick={() => setScopeAll(false)}
              >
                {isRu ? s.label_ru : s.label_en}
              </button>
              <button
                type="button"
                className={`btn btn-sm ${scopeAll ? "tab-active" : ""}`}
                aria-pressed={scopeAll}
                onClick={() => setScopeAll(true)}
              >
                {t(`Core Desk (${coreOpenDeals.length})`, `Ядро деска (${coreOpenDeals.length})`)}
              </button>
            </div>
          )}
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
              {openDeals.map((d, idx) => renderOpenDealRow(d, idx))}
              {openDeals.length === 0 && (
                <tr>
                  <td colSpan={10} className="muted">
                    {t(
                      "No open positions in the selected portfolio — waiting in cash for clean entry spreads.",
                      "В выбранном портфеле сейчас нет открытых позиций — ожидание устойчивого спреда в кэше.",
                    )}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* 3C. Closed Deals & Payback Hit-Rate */}
      {closedSummaries.length > 0 && (
        <section className="card" data-testid="closed-payback-section">
          <div className="section-header">
            <div>
              <strong>
                {t("Closed Deals & Payback Hit-Rate", "Закрытые сделки и процент окупаемости")}
              </strong>
              <div className="section-sub">
                {t(
                  "Share of completed round-trips where earned funding & basis covered entry + exit fees.",
                  "Доля завершённых сделок, в которых накопленный фандинг и базис полностью отбили комиссии входа и выхода.",
                )}
              </div>
            </div>
            <span className="badge badge-cyan">
              {closedDeals.length} {t("recent round-trips", "последних закрытий")}
            </span>
          </div>

          <div className="grid-2" style={{ marginBottom: closedDeals.length > 0 ? 14 : 0 }}>
            {closedSummaries.map((cs) => {
              const hitPct = cs.payback_hit_rate_pct;
              const hasClosed = cs.closed_count > 0;
              return (
                <div key={cs.strategy_id} className="card" style={{ background: "var(--panel-alt)" }}>
                  <div className="section-header" style={{ marginBottom: 6 }}>
                    <strong>{isRu ? cs.label_ru : cs.label_en}</strong>
                    <span
                      className={`badge ${
                        !hasClosed
                          ? "badge-warn"
                          : safeNum(hitPct) >= 60
                            ? "badge-ok"
                            : safeNum(hitPct) >= 35
                              ? "badge-cyan"
                              : "badge-warn"
                      }`}
                    >
                      {hasClosed && typeof hitPct === "number"
                        ? `${cs.paid_back_count}/${cs.closed_count} (${hitPct.toFixed(0)}%)`
                        : t("0 closed yet", "Пока без закрытий")}
                    </span>
                  </div>
                  <div className="kpi-sub">
                    {t("Avg hold", "Средн. удержание")}:{" "}
                    <strong>
                      {typeof cs.avg_hold_hours === "number"
                        ? `${cs.avg_hold_hours.toFixed(1)} ${t("h", "ч")}`
                        : "—"}
                    </strong>
                    {" · "}
                    {t("Realized net PnL", "Зафиксированный итог")}:{" "}
                    <strong className={signCls(cs.realized_net_pnl_usd)}>
                      {cs.realized_net_pnl_usd !== null ? fmtSignedUsd(cs.realized_net_pnl_usd) : "—"}
                    </strong>
                  </div>
                </div>
              );
            })}
          </div>

          {closedDeals.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{t("Coin", "Монета")}</th>
                    <th>{t("Portfolio", "Портфель")}</th>
                    <th>{t("Closed UTC", "Закрыта (UTC)")}</th>
                    <th className="num">{t("Hold", "Удержание")}</th>
                    <th className="num">{t("Round-Trip Fees", "Комиссии круга")}</th>
                    <th className="num">{t("Realized Net PnL", "Чистый итог")}</th>
                    <th>{t("Payback", "Окупаемость")}</th>
                  </tr>
                </thead>
                <tbody>
                  {closedDeals.map((cd, idx) => (
                    <tr key={`${cd.strategy_id}-${cd.symbol}-${cd.closed_at_utc}-${idx}`}>
                      <td>
                        <strong>{cd.symbol}</strong>
                      </td>
                      <td>{isRu ? cd.strategy_label_ru : cd.strategy_label_en}</td>
                      <td className="mono muted">
                        {cd.closed_at_utc === "Closed" ? t("Closed", "Закрыта") : cd.closed_at_utc}
                      </td>
                      <td className="num mono">
                        {typeof cd.hours_held === "number" ? `${cd.hours_held.toFixed(1)} ${t("h", "ч")}` : "—"}
                      </td>
                      <td className="num warn">{fmtCostUsd(cd.round_trip_cost_usd)}</td>
                      <td className={`num ${signCls(cd.net_pnl_usd)}`}>
                        {cd.net_pnl_usd !== null ? fmtSignedUsd(cd.net_pnl_usd) : "—"}
                      </td>
                      <td>
                        <span className={`badge ${cd.paid_back ? "badge-ok" : "badge-warn"}`}>
                          {cd.paid_back
                            ? t("Paid back", "Окупилась")
                            : t("Exited early", "Выход до нуля")}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* 3D. Pendle Boros Fixed-Rate Funding Locks */}
      {showBorosLocks && (
        <section className="card" data-testid="boros-locks-section">
          <div className="section-header">
            <div>
              <strong>
                {t(
                  "Pendle Boros Fixed-Rate Funding Locks",
                  "Фиксация положительного фандинга через Pendle Boros",
                )}
              </strong>
              <div className="section-sub">
                {t(
                  "Actionable fixed-bid yield markets on Hyperliquid underlyings to lock positive carry until maturity.",
                  "Рынки фиксированной доходности по базовым монетам Hyperliquid для защиты кэри от смены знака фандинга.",
                )}
              </div>
            </div>
            <span className="badge badge-ok">
              {borosLocks.length} {t("fixed-rate markets", "рынков фикс. ставки")}
            </span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>{t("Underlying", "Актив")}</th>
                  <th>{t("Boros Market", "Рынок Boros")}</th>
                  <th className="num">{t("Maturity", "До экспирации")}</th>
                  <th className="num">{t("Fixed Bid APR", "Фикс. Bid APR")}</th>
                  <th className="num">{t("Floating APR", "Плавающий APR")}</th>
                  <th className="num">{t("Lock Edge", "Премия фиксации")}</th>
                  <th>{t("Hedge Note", "Комментарий")}</th>
                </tr>
              </thead>
              <tbody>
                {borosLocks.map((bl) => (
                  <tr key={bl.market_id}>
                    <td>
                      <strong>{bl.underlying}</strong>{" "}
                      {bl.held_in_spot_perp && (
                        <span className="badge badge-ok" style={{ marginLeft: 4 }}>
                          {t("Held in Spot+Perp", "В портфеле Spot+Perp")}
                        </span>
                      )}
                    </td>
                    <td className="mono">{bl.symbol}</td>
                    <td className="num mono">
                      {bl.days_to_maturity.toFixed(1)} {t("d", "дн.")}
                    </td>
                    <td className="num pos">
                      <strong>{fmtPct(bl.fixed_bid_apr_pct, 2)}</strong>
                    </td>
                    <td className={`num ${signCls(bl.floating_apr_pct)}`}>{fmtPct(bl.floating_apr_pct, 2)}</td>
                    <td className={`num ${signCls(bl.lock_edge_pct)}`}>{fmtPct(bl.lock_edge_pct, 2)}</td>
                    <td className="muted">{isRu ? bl.note_ru : bl.note_en}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* 4. Churn vs Carry & Thin-Book Guard Detector (Core Portfolio) */}
      {churnRows.length > 0 && (
        <section className="card">
          <div className="section-header">
            <SectionTitle k="secChurnDetector" />
            <span className="badge badge-ok">
              {t("🛡 Pre-Payback Guards Enabled", "🛡 Защита до окупаемости активна")}
            </span>
          </div>
          <div className="grid-2" style={{ marginBottom: 0 }}>
            {churnRows.map((row) => renderChurnCard(row))}
          </div>
        </section>
      )}

      {/* 4B. Experiments & R&D Sandbox (0% Autopilot Weight) */}
      {hasExperimentsSection && (
        <section
          className="card"
          data-testid="experiments-sandbox-section"
          style={{ borderLeft: "3px solid rgba(245, 158, 11, 0.65)" }}
        >
          <div className="section-header">
            <div>
              <strong>
                🧪 {t("Experiments & R&D Sandbox", "Эксперименты и Песочница")}
              </strong>
              <div className="section-sub">
                {t(
                  "0% weight in Capital Autopilot · Isolated from Core KPIs, NAV charts & desk open-position counters",
                  "0% вес в Автопилоте капитала · Изолировано от KPI основного портфеля, графиков NAV и счётчика позиций",
                )}
              </div>
            </div>
            <span className="badge badge-warn">
              {t("0% Autopilot Weight · Sandbox", "0% в Автопилоте · Песочница")}
            </span>
          </div>

          {expStrategies.length > 0 && (
            <div className="table-wrap" style={{ marginBottom: expChurnRows.length > 0 || expOpenDeals.length > 0 ? 14 : 0 }}>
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
                <tbody>{expStrategies.map((row) => renderStrategyRow(row))}</tbody>
              </table>
            </div>
          )}

          {expChurnRows.length > 0 && (
            <div className="grid-2" style={{ marginBottom: expOpenDeals.length > 0 ? 12 : 0 }}>
              {expChurnRows.map((row) => renderChurnCard(row))}
            </div>
          )}

          {expOpenDeals.length > 0 && (
            <div>
              <button
                type="button"
                className="btn btn-sm"
                aria-expanded={showExpPositions}
                onClick={() => setShowExpPositions((v) => !v)}
              >
                {showExpPositions
                  ? t(
                      `Hide experimental open positions (${expOpenDeals.length})`,
                      `Скрыть экспериментальные позиции (${expOpenDeals.length})`,
                    )
                  : t(
                      `Show experimental open positions (${expOpenDeals.length})`,
                      `Показать экспериментальные позиции (${expOpenDeals.length})`,
                    )}
              </button>
              {showExpPositions && (
                <div className="table-wrap" style={{ marginTop: 10 }}>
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
                    <tbody>{expOpenDeals.map((d, idx) => renderOpenDealRow(d, idx))}</tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* 5. Mainnet Go-Live Gate Checklist */}
      {goLiveGate && (
        <section className="card" data-testid="go-live-gate-section">
          <div className="section-header">
            <div>
              <strong>
                {t("Mainnet Go-Live Gate", "Готовность к Mainnet (Go-Live Gate)")}
              </strong>
              <div className="section-sub">{isRu ? goLiveGate.summary_ru : goLiveGate.summary_en}</div>
            </div>
            <span className={`badge ${goLiveGate.ready_for_mainnet ? "badge-ok" : "badge-cyan"}`}>
              {goLiveGate.passed_count}/{goLiveGate.total_count} ({goLiveGate.readiness_pct.toFixed(0)}%) ·{" "}
              {goLiveGate.ready_for_mainnet
                ? t("Ready for Mainnet", "Готово к Mainnet")
                : t("Accumulating Stats", "Сбор статистики")}
            </span>
          </div>
          <div className="bar-track" style={{ marginBottom: 14 }}>
            <div
              className={`bar-fill ${goLiveGate.ready_for_mainnet ? "bar-fill-green" : ""}`}
              style={{ width: `${Math.min(100, Math.max(0, goLiveGate.readiness_pct))}%` }}
            />
          </div>
          <div className="grid-2" style={{ marginBottom: 0 }}>
            {goLiveGate.criteria.map((cr) => (
              <div key={cr.id} className="card" style={{ background: "var(--panel-alt)" }}>
                <div className="section-header" style={{ marginBottom: 6 }}>
                  <strong>{isRu ? cr.label_ru : cr.label_en}</strong>
                  <span className={`badge ${cr.passed ? "badge-ok" : "badge-warn"}`}>
                    {cr.passed ? t("PASS", "ВЫПОЛНЕНО") : t("PENDING", "В ПРОЦЕССЕ")}
                  </span>
                </div>
                <div className="kpi-sub" style={{ marginBottom: 6 }}>
                  {t("Target", "Цель")}: <strong>{isRu ? cr.target_ru : cr.target_en}</strong> ·{" "}
                  {t("Actual", "Факт")}: <strong className={cr.passed ? "pos" : ""}>{isRu ? cr.actual_ru : cr.actual_en}</strong>
                </div>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${cr.passed ? "bar-fill-green" : cr.progress_pct >= 50 ? "" : "bar-fill-amber"}`}
                    style={{ width: `${Math.min(100, Math.max(0, cr.progress_pct))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
