import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { GlossaryKey } from "../glossary";
import { fmtPct, fmtPctNum, fmtScore, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { getStrategyGuide } from "../strategyGuides";
import type { HorizonMetrics, LeaderboardRow, MonthlyReturnRow, PnlBridge, StrategyDetailPayload } from "../types";
import { MultiSeriesChart } from "./Charts";
import { KpiCell } from "./PositionSpreadModal";
import { StrategyGuideBody } from "./StrategyGuidePanel";
import { InfoTip, Tip } from "./Tooltip";

export type ModalTab = "performance" | "about" | "risk" | "pnl" | "positions" | "terms";
type FeeMode = "net" | "gross";
const MODAL_TAB_ORDER: readonly ModalTab[] = ["performance", "about", "risk", "pnl", "positions", "terms"];

const C_NET = "#10b981";
const C_GROSS = "#38bdf8";
const C_BAD = "#ef4444";
const C_GRID = "#1e293b";
const C_AXIS = "#94a3b8";
const MONTHS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"];

/** Drawdown from the running peak (in %, ≤ 0) for each share-price observation. */
export function underwaterSeries(prices: Array<number | null>): Array<number | null> {
  let peak = -Infinity;
  return prices.map((p) => {
    if (p === null || !Number.isFinite(p) || p <= 0) return null;
    peak = Math.max(peak, p);
    return (p / peak - 1) * 100;
  });
}

function UnderwaterChart({ dates, values }: { dates: string[]; values: Array<number | null> }) {
  const { t } = useLang();
  const pts = values.map((v, i) => ({ v, d: dates[i] })).filter((p): p is { v: number; d: string } => p.v !== null);
  if (pts.length < 2) return null;
  const W = 760;
  const H = 110;
  const PL = 48;
  const PR = 14;
  const PT = 8;
  const PB = 20;
  const minV = Math.min(-0.05, ...pts.map((p) => p.v));
  const sx = (i: number) => PL + ((W - PL - PR) * i) / (pts.length - 1);
  const sy = (v: number) => PT + ((H - PT - PB) * v) / minV;
  // numeric-policy: svg
  const line = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(p.v).toFixed(1)}`).join(" ");
  // numeric-policy: svg
  const area = `${line} L${sx(pts.length - 1).toFixed(1)},${sy(0).toFixed(1)} L${sx(0).toFixed(1)},${sy(0).toFixed(1)} Z`;
  const worst = pts.reduce((a, b) => (b.v < a.v ? b : a), pts[0]);
  const worstI = pts.indexOf(worst);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg dm-chart" role="img" aria-label={t("Underwater curve", "Кривая просадки")}>
      {[0, minV / 2, minV].map((v, i) => (
        <g key={i}>
          <line x1={PL} x2={W - PR} y1={sy(v)} y2={sy(v)} stroke={C_GRID} />
          <text x={PL - 6} y={sy(v) + 3} textAnchor="end" fill={C_AXIS} fontSize="10" fontFamily="monospace">
            {v === 0 ? "0%" : fmtPct(v, Math.abs(minV) < 1 ? 2 : 1, false)}
          </text>
        </g>
      ))}
      <path d={area} fill={C_BAD} opacity={0.18} />
      <path d={line} fill="none" stroke={C_BAD} strokeWidth={1.8} strokeLinejoin="round" />
      {worst.v < 0 && (
        <g>
          <circle cx={sx(worstI)} cy={sy(worst.v)} r={3.5} fill={C_BAD} />
          <text
            x={sx(worstI) > W * 0.7 ? sx(worstI) - 6 : sx(worstI) + 6}
            y={sy(worst.v) - 4}
            textAnchor={sx(worstI) > W * 0.7 ? "end" : "start"}
            fill={C_BAD}
            fontSize="10"
            fontFamily="monospace"
          >
            {fmtPct(worst.v, 2, false)} · {worst.d.slice(0, 10)}
          </text>
        </g>
      )}
      <text x={PL} y={H - 4} fill={C_AXIS} fontSize="10" fontFamily="monospace">
        {pts[0].d.slice(0, 10)}
      </text>
      <text x={W - PR} y={H - 4} textAnchor="end" fill={C_AXIS} fontSize="10" fontFamily="monospace">
        {pts[pts.length - 1].d.slice(0, 10)}
      </text>
    </svg>
  );
}

function SectionHead({ k, right }: { k: GlossaryKey; right?: ReactNode }) {
  const { g } = useLang();
  return (
    <div className="sd-section-head">
      <span className="dm-section-title" style={{ marginBottom: 0 }}>
        {g(k).label}
        <InfoTip text={g(k).tip} />
      </span>
      {right}
    </div>
  );
}

function HorizonGrid({ returns, apy }: { returns: HorizonMetrics; apy: HorizonMetrics }) {
  const { t } = useLang();
  const cols: Array<[keyof HorizonMetrics, string]> = [
    ["7d", t("7 days", "7 дней")],
    ["30d", t("30 days", "30 дней")],
    ["ytd", t("YTD", "С начала года")],
    ["all_time", t("All time", "Всё время")],
  ];
  return (
    <div className="sd-horizons">
      {cols.map(([k, label]) => (
        <div key={k} className="sd-horizon">
          <div className="dm-kpi-label">{label}</div>
          <div className={`dm-kpi-value ${signCls(returns[k])}`}>{fmtPct(returns[k], 2)}</div>
          <div className="dm-kpi-sub">APY {fmtPct(apy[k], 1)}</div>
        </div>
      ))}
    </div>
  );
}

function MonthlyGrid({ rows }: { rows: MonthlyReturnRow[] }) {
  const { t } = useLang();
  const all = rows.flatMap((r) => Object.values(r.months)).filter((v) => Number.isFinite(v));
  const maxAbs = Math.max(0.01, ...all.map((v) => Math.abs(v)));
  const monthNames = t("J F M A M J J A S O N D", "Я Ф М А М И И А С О Н Д").split(" ");
  return (
    <div className="table-wrap">
      <table className="sd-monthly">
        <thead>
          <tr>
            <th />
            {monthNames.map((m, i) => (
              <th key={i} className="num">
                {m}
              </th>
            ))}
            <th className="num">{t("Year", "Год")}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((yr) => (
            <tr key={yr.year}>
              <td className="mono">
                <strong>{yr.year}</strong>
              </td>
              {MONTHS.map((m) => {
                const v = yr.months[m];
                const alpha = v === undefined ? 0 : 0.12 + 0.5 * Math.min(1, Math.abs(v) / maxAbs);
                return (
                  <td
                    key={m}
                    className="num mono"
                    style={{
                      background: v === undefined ? undefined : v >= 0 ? `rgba(16,185,129,${alpha})` : `rgba(239,68,68,${alpha})`,
                    }}
                  >
                    {v === undefined ? <span className="muted">·</span> : fmtPctNum(v, 2)}
                    {v !== undefined && yr.partial_first_month === m ? "*" : ""}
                  </td>
                );
              })}
              <td className={`num mono ${signCls(yr.ytd)}`}>
                <strong>{fmtPct(yr.ytd, 2)}</strong>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ScoreBar({ k, value }: { k: GlossaryKey; value: number }) {
  const { g } = useLang();
  const v = Math.min(100, Math.max(0, value));
  const color = v >= 70 ? C_NET : v >= 45 ? "#f59e0b" : C_BAD;
  return (
    <Tip text={g(k).tip} className="sd-score" focusable={false}>
      <span className="sd-score-label">{g(k).label}</span>
      <span className="sd-score-track">
        <span style={{ width: `${v}%`, background: color }} />
      </span>
      <span className="mono sd-score-val">{fmtScore(v)}</span>
    </Tip>
  );
}

export function PnlWaterfall({ b }: { b: PnlBridge }) {
  const { t, g } = useLang();
  // Autopilot bundles fund-level mgmt/perf fees into entry_exit_fees_usd; show them as separate rows.
  const fundFees = Math.abs(num(b.mgmt_fee_usd) ?? 0) + Math.abs(num(b.perf_fee_usd) ?? 0);
  const rebalanceCost = num(b.rebalance_cost_usd);
  const feeRows: Array<{ label: string; v: number; kind: "out" }> =
    rebalanceCost !== null || fundFees > 0
      ? [
          { label: t("Rebalance costs", "Затраты на ребалансы"), v: -Math.abs(rebalanceCost ?? 0), kind: "out" },
          { label: t("Management / performance fees", "Комиссии за управление / успех"), v: -fundFees, kind: "out" },
        ]
      : [{ label: t("Entry / exit fees", "Комиссии входа / выхода"), v: -Math.abs(b.entry_exit_fees_usd), kind: "out" }];
  const rows: Array<{ label: string; v: number; kind: "in" | "out" | "sub" | "total" }> = [
    { label: t("Funding collected", "Собранный фандинг"), v: b.gross_funding_usd, kind: "in" },
    { label: t("Spread / pair price PnL", "Ценовой PnL спреда / пары"), v: b.gross_basis_or_pair_mtm_usd, kind: "in" },
    { label: t("Idle reserve yield (HLP, lending)", "Доход резервов (HLP, лендинг)"), v: b.idle_reserve_yield_usd, kind: "in" },
    { label: t("Gross income", "Валовый доход"), v: b.total_gross_income_usd, kind: "sub" },
    ...feeRows,
    { label: t("Slippage", "Проскальзывание"), v: -Math.abs(b.slippage_impact_usd), kind: "out" },
    { label: t("Net profit", "Чистая прибыль"), v: b.net_total_pnl_usd, kind: "total" },
  ];
  const maxAbs = Math.max(1e-9, ...rows.map((r) => Math.abs(r.v)));
  const ratio = num(b.cost_to_gross_alpha_ratio);
  // Backend returns a plain ratio (total costs / gross alpha): 6.0 means costs are 600% of gross income.
  const ratioPct = ratio === null ? null : ratio * 100;
  return (
    <div className="sd-waterfall">
      {rows.map((r) => (
        <div key={r.label} className={`sd-wf-row sd-wf-${r.kind}`}>
          <span className="sd-wf-label">{r.label}</span>
          <span className="sd-wf-track">
            <span
              className="sd-wf-bar"
              style={{
                width: `${(Math.abs(r.v) / maxAbs) * 50}%`,
                left: r.v >= 0 ? "50%" : `${50 - (Math.abs(r.v) / maxAbs) * 50}%`,
                background: r.v >= 0 ? (r.kind === "in" ? C_NET : C_GROSS) : C_BAD,
              }}
            />
          </span>
          <span className={`mono sd-wf-val ${signCls(r.v)}`}>
            {r.v >= 0 ? "+" : ""}
            {fmtUsd(r.v)}
          </span>
        </div>
      ))}
      {ratioPct !== null && (
        <div className="sd-wf-foot">
          {g("sdCostRatio").label}
          <InfoTip text={g("sdCostRatio").tip} />:{" "}
          <strong className={ratioPct > 70 ? "neg" : ratioPct > 30 ? "warn" : "pos"}>{fx(ratioPct, 0, "%")}</strong>
        </div>
      )}
    </div>
  );
}

const POSITION_COLUMNS: Array<{ keys: string[]; en: string; ru: string; kind?: "usd" | "pct" | "num" }> = [
  { keys: ["base_symbol", "coin", "pair", "symbol", "name", "sleeve"], en: "Asset", ru: "Актив" },
  { keys: ["direction", "side"], en: "Structure", ru: "Структура" },
  { keys: ["leg_notional_usd", "notional_usd", "allocation_usd", "perp_notional_usd", "notional_a_usd"], en: "Notional", ru: "Объём", kind: "usd" },
  { keys: ["live_spread_apr_pct", "live_funding_apr_pct", "apr_pct", "entry_spread_apr_pct"], en: "APR", ru: "APR", kind: "pct" },
  { keys: ["hours_held"], en: "Held, h", ru: "В сделке, ч", kind: "num" },
  { keys: ["net_pnl_usd", "unrealized_pnl_usd", "pnl_usd"], en: "Net PnL", ru: "Чистый PnL", kind: "usd" },
];

function pick(rec: Record<string, unknown>, keys: string[]): unknown {
  for (const k of keys) if (rec[k] !== undefined && rec[k] !== null && rec[k] !== "") return rec[k];
  return undefined;
}

export function PositionsTable({ rows }: { rows: Array<Record<string, unknown>> }) {
  const { lang, t } = useLang();
  const cols = POSITION_COLUMNS.filter((c) => rows.some((r) => pick(r, c.keys) !== undefined));
  if (rows.length === 0) {
    return <div className="dm-note">{t("No open positions right now.", "Сейчас открытых позиций нет.")}</div>;
  }
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c.en} className={c.kind ? "num" : undefined}>
                {lang === "ru" ? c.ru : c.en}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, 50).map((r, i) => (
            <tr key={i}>
              {cols.map((c) => {
                const v = pick(r, c.keys);
                const n = num(v);
                return (
                  <td key={c.en} className={c.kind ? `num ${c.kind !== "num" ? signCls(c.kind === "usd" && c.en !== "Notional" ? n : null) : ""}` : "mono"}>
                    {v === undefined
                      ? "—"
                      : c.kind === "usd"
                        ? fmtUsd(n, c.en === "Notional" ? 0 : 2)
                        : c.kind === "pct"
                          ? fmtPct(n, 1)
                          : c.kind === "num"
                            ? fx(n, 1)
                            : String(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function tierLabel(tier: string, t: (en: string, ru: string) => string): string {
  return tier === "Curated Core" ? t("Curated Core", "Ядро") : tier === "Sandbox" ? t("Sandbox", "Песочница") : t("Observation", "Наблюдение");
}

export function StrategyDetailModal({
  strategyId,
  initialTab = "performance",
  onClose,
}: {
  strategyId: string;
  initialTab?: ModalTab;
  onClose: () => void;
}) {
  const { lang, t, g } = useLang();
  const [tab, setTab] = useState<ModalTab>(initialTab);
  const [feeMode, setFeeMode] = useState<FeeMode>("net");
  const [data, setData] = useState<StrategyDetailPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const guide = getStrategyGuide(strategyId);

  useEffect(() => {
    setTab(initialTab);
  }, [strategyId, initialTab]);

  useEffect(() => {
    let alive = true;
    setData(null);
    setErr(null);
    fetch(`/api/v1/strategies/${encodeURIComponent(strategyId)}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<StrategyDetailPayload>;
      })
      .then((d) => {
        if (alive) setData(d);
      })
      .catch((e: unknown) => {
        if (alive) setErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      alive = false;
    };
  }, [strategyId]);

  const tabs: Array<[ModalTab, string]> = [
    ["performance", t("Performance", "Доходность")],
    ["about", t("How it works", "Описание")],
    ["risk", t("Risk", "Риски")],
    ["pnl", t("PnL breakdown", "Структура PnL")],
    ["positions", t("Positions", "Позиции")],
    ["terms", t("Terms & Updates", "Условия и лента")],
  ];

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
      else if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        const target = ev.target as HTMLElement | null;
        if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
        setTab((cur) => {
          const i = MODAL_TAB_ORDER.indexOf(cur);
          return MODAL_TAB_ORDER[(i + (ev.key === "ArrowRight" ? 1 : -1) + MODAL_TAB_ORDER.length) % MODAL_TAB_ORDER.length];
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    closeRef.current?.focus();
  }, []);

  const s: Partial<LeaderboardRow> = data?.summary ?? {};
  const net = feeMode === "net";
  const phase = data?.series?.[0]?.phase ?? (strategyId === "testnet_alo_live" ? "live" : "paper");

  const curve = useMemo(() => {
    const valid = (data?.series ?? []).filter((p) => p.net_share_price !== null || p.gross_share_price !== null);
    const netPct: number[] = [];
    const grossPct: number[] = [];
    let lastNet = 0;
    let lastGross = 0;
    for (const p of valid) {
      if (p.net_share_price !== null && Number.isFinite(p.net_share_price)) lastNet = (p.net_share_price - 1) * 100;
      if (p.gross_share_price !== null && Number.isFinite(p.gross_share_price)) lastGross = (p.gross_share_price - 1) * 100;
      netPct.push(lastNet);
      grossPct.push(lastGross);
    }
    return {
      dates: valid.map((p) => p.date),
      netPct,
      grossPct,
      underwater: underwaterSeries(valid.map((p) => (net ? p.net_share_price : p.gross_share_price))),
    };
  }, [data, net]);

  const ret = net ? s.net_returns : s.gross_returns;
  const apy = net ? s.net_apy : s.gross_apy;
  const sharpe = net ? s.sharpe_net : s.sharpe_gross;
  const sortino = net ? s.sortino_net : s.sortino_gross;
  const maxDd = net ? s.max_dd_net_pct : s.max_dd_gross_pct;
  const curDd = net ? (s.current_dd_net_pct ?? s.current_dd_gross_pct) : s.current_dd_gross_pct;
  const posDays = net ? (s.positive_days_net_pct ?? s.positive_days_pct) : s.positive_days_pct;
  const winStreak = net ? (s.longest_win_streak_net ?? s.longest_win_streak) : s.longest_win_streak;
  const lossStreak = net ? (s.longest_loss_streak_net ?? s.longest_loss_streak) : s.longest_loss_streak;
  const ddRec = net ? (s.dd_recovery_net_days !== undefined ? s.dd_recovery_net_days : s.dd_recovery_days) : s.dd_recovery_days;
  const underwaterDays = net ? (s.current_underwater_net_days ?? s.current_underwater_days) : s.current_underwater_days;
  const monthly = (net ? s.monthly_net : s.monthly_gross) ?? [];
  const daysTracked = s.days_tracked ?? s.elapsed_days ?? null;
  const ladder = data?.liquidity_ladder ?? null;
  const readiness = s.readiness;
  const cap = s.capacity;
  const neutral = s.neutrality_audit;

  return (
    <div className="dm-overlay" onClick={onClose}>
      <div className="card dm-card sd-card" role="dialog" aria-modal="true" aria-label={data?.name ?? strategyId} onClick={(e) => e.stopPropagation()}>
        <div className="dm-head">
          <div style={{ minWidth: 0 }}>
            <div className="dm-title">
              <h2 className="sd-title">{data?.name ?? strategyId}</h2>
            </div>
            <div className="dm-legs-row">
              <span className={`badge ${phase === "live" ? "badge-ok" : "badge-cyan"}`}>
                {phase === "live" ? t("On-Chain Live", "Ончейн Live") : t("Pre-Mainnet Paper", "Paper-контур")}
              </span>
              {readiness && (
                <Tip
                  focusable={false}
                  className={`badge badge-tip ${readiness.tier === "Curated Core" ? "badge-ok" : readiness.tier === "Sandbox" ? "badge-warn" : ""}`}
                  text={`${g("sdReadiness").tip}\n${t("Recommended Autopilot weight", "Рекомендуемый вес в Автопилоте")}: ${fx(readiness.recommended_cap_weight_pct, 0, "%")}`}
                >
                  {tierLabel(readiness.tier, t)} · {fmtScore(readiness.score_pct, 100)}
                </Tip>
              )}
              {s.fee_schedule && <span className="badge mono">{s.fee_schedule}</span>}
              {daysTracked !== null && (
                <span className="muted mono" style={{ fontSize: 12 }}>
                  {fx(daysTracked, 0)} {t("days of history", "дн. истории")}
                </span>
              )}
            </div>
            {guide && <p className="sd-tagline">{lang === "ru" ? guide.tagline.ru : guide.tagline.en}</p>}
          </div>
          <div className="dm-head-actions">
            <Tip text={g("sdFeeMode").tip} focusable={false} className="sd-feemode">
              <span className="dm-range" role="group" aria-label={g("sdFeeMode").label}>
                {(["net", "gross"] as FeeMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`btn btn-sm ${feeMode === m ? "tab-active" : ""}`}
                    aria-pressed={feeMode === m}
                    onClick={() => setFeeMode(m)}
                  >
                    {m === "net" ? t("Net", "Чистыми") : t("Gross", "Валовыми")}
                  </button>
                ))}
              </span>
            </Tip>
            <a className="btn btn-sm" href={`/api/v1/strategies/${encodeURIComponent(strategyId)}/export.csv`} download={`${strategyId}.csv`}>
              {t("Export CSV", "Экспорт CSV")}
            </a>
            <button ref={closeRef} type="button" className="btn btn-sm" onClick={onClose} aria-label={t("Close", "Закрыть")}>
              ✕
            </button>
          </div>
        </div>

        {err && <div className="error-box" style={{ marginTop: 12 }}>{err}</div>}
        {!data && !err && <div className="dm-skeleton" style={{ marginTop: 14 }}>{t("Loading…", "Загрузка…")}</div>}

        {data && (
          <>
            <div className="dm-kpis">
              <KpiCell k="sdEquity" value={fmtUsd(s.equity_usd ?? null, 0)} />
              <KpiCell k="sdReturn" cls={signCls(ret?.all_time)} value={fmtPct(ret?.all_time ?? null, 2)} sub={`30${t("d", "д")} ${fmtPct(ret?.["30d"] ?? null, 2)}`} />
              <KpiCell k="sdApy" cls={signCls(apy?.all_time)} value={fmtPct(apy?.all_time ?? null, 1)} sub={`30${t("d", "д")} ${fmtPct(apy?.["30d"] ?? null, 1)}`} />
              <KpiCell
                k="sdSharpe"
                cls={(num(sharpe) ?? 0) >= 1 ? "pos" : (num(sharpe) ?? 0) < 0 ? "neg" : ""}
                value={fx(sharpe ?? null, 2)}
                sub={`Sortino ${fx(sortino ?? null, 2)}`}
              />
              <KpiCell k="sdMaxDd" cls={(num(maxDd) ?? 0) > 5 ? "neg" : ""} value={maxDd !== undefined ? `−${fx(Math.abs(maxDd), 2, "%")}` : "—"} />
              <KpiCell k="sdCurDd" cls={(num(curDd) ?? 0) > 0.01 ? "warn" : "pos"} value={curDd !== undefined ? `−${fx(Math.abs(curDd), 2, "%")}` : "—"} />
              <KpiCell k="sdPosDays" value={posDays != null ? fx(posDays, 0, "%") : "—"} sub={winStreak !== undefined ? `▲${winStreak} / ▼${lossStreak ?? 0}` : undefined} />
              <KpiCell k="sdDays" cls={(num(daysTracked) ?? 0) < 30 ? "warn" : ""} value={fx(daysTracked, 0)} sub={s.observations ? `${s.observations} ${t("obs.", "набл.")}` : undefined} />
            </div>

            <div className="sd-tabs" role="tablist">
              {tabs.map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={tab === id}
                  className={`btn btn-sm ${tab === id ? "tab-active" : ""}`}
                  onClick={() => setTab(id)}
                >
                  {label}
                </button>
              ))}
              <span className="muted sd-tabs-hint">← →</span>
            </div>

            {tab === "performance" && (
              <div className="sd-pane">
                {curve.dates.length > 0 ? (
                  <>
                    <div className="dm-legend" style={{ marginBottom: 4 }}>
                      <span className="dm-legend-item">
                        <i style={{ background: C_NET }} /> {t("Net share price", "Чистая цена пая")}
                      </span>
                      <span className="dm-legend-item">
                        <i style={{ background: C_GROSS }} /> {t("Gross share price", "Валовая цена пая")}
                      </span>
                    </div>
                    <MultiSeriesChart
                      dates={curve.dates}
                      series={[
                        { id: "net", name: t("Net", "Чистая"), color: C_NET, values: curve.netPct },
                        { id: "gross", name: t("Gross", "Валовая"), color: C_GROSS, values: curve.grossPct },
                      ]}
                    />
                    <SectionHead k="sdUnderwater" />
                    <UnderwaterChart dates={curve.dates} values={curve.underwater} />
                  </>
                ) : (
                  <div className="dm-note">{t("No curve history yet.", "История кривой пока пуста.")}</div>
                )}
                {ret && apy && (
                  <>
                    <SectionHead k="sdHorizons" />
                    <HorizonGrid returns={ret} apy={apy} />
                  </>
                )}
                {monthly.length > 0 && (
                  <>
                    <SectionHead k="sdMonthly" />
                    <MonthlyGrid rows={monthly} />
                  </>
                )}
              </div>
            )}

            {tab === "about" && (
              <div className="sd-pane" data-testid="sd-about-pane">
                {guide ? (
                  <StrategyGuideBody guide={guide} />
                ) : (
                  <div className="dm-note">
                    {t(
                      "Plain-language description for this strategy is not yet available.",
                      "Подробное описание для этой стратегии пока не добавлено.",
                    )}
                  </div>
                )}
              </div>
            )}

            {tab === "risk" && (
              <div className="sd-pane sd-grid-2">
                <div>
                  {readiness ? (
                    <>
                      <SectionHead
                        k="sdReadiness"
                        right={
                          <span className="mono muted" style={{ fontSize: 12 }}>
                            {fmtScore(readiness.score_pct, 100)} · {tierLabel(readiness.tier, t)}
                          </span>
                        }
                      />
                      <div className="sd-scores">
                        <ScoreBar k="sdAxSharpe" value={readiness.axes.sharpe} />
                        <ScoreBar k="sdAxDrawdown" value={readiness.axes.drawdown} />
                        <ScoreBar k="sdAxNeutrality" value={readiness.axes.neutrality} />
                        <ScoreBar k="sdAxExecution" value={readiness.axes.execution} />
                        <ScoreBar k="sdAxPayback" value={readiness.axes.payback} />
                        <ScoreBar k="sdAxTrack" value={readiness.axes.track_record} />
                      </div>
                    </>
                  ) : (
                    <div className="dm-note">{t("Readiness score not computed yet.", "Оценка готовности ещё не рассчитана.")}</div>
                  )}
                  {cap && (
                    <>
                      <SectionHead k="sdCapacity" />
                      <div className="sd-meter">
                        <span style={{ width: `${Math.min(100, cap.utilization_pct)}%`, background: cap.utilization_pct >= 80 ? C_BAD : C_GROSS }} />
                      </div>
                      <div className="sd-meter-cap mono">
                        {fmtUsd(cap.allocated_usd, 0)} / {fmtUsd(cap.capacity_cap_usd, 0)} · {fx(cap.utilization_pct, 0, "%")}
                      </div>
                      {cap.bottleneck_note && <div className="section-sub">{cap.bottleneck_note}</div>}
                    </>
                  )}
                </div>
                <div>
                  <SectionHead k="sdRecovery" />
                  <div className="sd-facts">
                    <div>
                      <span className="muted">{g("sdMaxDd").label}</span>
                      <strong className="mono neg">{maxDd !== undefined ? `−${fx(Math.abs(maxDd), 2, "%")}` : "—"}</strong>
                    </div>
                    <div>
                      <span className="muted">{t("Longest recovery", "Самое долгое восстановление")}</span>
                      <strong className="mono">{ddRec == null ? t("not yet", "ещё не было") : `${fx(ddRec, 1)} ${t("d", "д")}`}</strong>
                    </div>
                    <div>
                      <span className="muted">{t("Current dip lasts", "Текущий провал длится")}</span>
                      <strong className="mono">{`${fx(underwaterDays ?? 0, 1)} ${t("d", "д")}`}</strong>
                    </div>
                    <div>
                      <span className="muted">{g("sdStreaks").label}</span>
                      <strong className="mono">
                        <span className="pos">▲{winStreak ?? 0}</span> / <span className="neg">▼{lossStreak ?? 0}</span>
                      </strong>
                    </div>
                    <div>
                      <span className="muted">Sortino</span>
                      <strong className="mono">{fx(sortino ?? null, 2)}</strong>
                    </div>
                    {data.mandate.max_dd_pct && (
                      <div>
                        <span className="muted">{t("Drawdown limit", "Лимит просадки")}</span>
                        <strong className="mono">{data.mandate.max_dd_pct}</strong>
                      </div>
                    )}
                  </div>
                  {neutral && (
                    <>
                      <SectionHead
                        k="sdNeutrality"
                        right={
                          <span className={`badge ${neutral.is_hedged_structure ? "badge-ok" : "badge-warn"}`}>
                            {neutral.is_hedged_structure ? t("Hedged", "Захеджирована") : t("Directional", "Направленная")}
                          </span>
                        }
                      />
                      <div className="sd-facts">
                        <Tip text={g("sdDirectional").tip} focusable={false} className="sd-fact">
                          <span className="muted">{g("sdDirectional").label}</span>
                          <strong className="mono">
                            {fmtUsd(neutral.max_net_directional_usd_24h, 0)} · {fx(neutral.max_net_directional_pct_nav, 1, "%")}
                          </strong>
                        </Tip>
                        <Tip text={g("sdBeta").tip} focusable={false} className="sd-fact">
                          <span className="muted">{g("sdBeta").label}</span>
                          <strong className={`mono ${Math.abs(num(neutral.realized_beta_btc) ?? 0) > 0.3 ? "warn" : ""}`}>
                            {fx(neutral.realized_beta_btc, 2)}
                          </strong>
                        </Tip>
                      </div>
                    </>
                  )}
                  {ladder && (
                    <>
                      <SectionHead k="sdLiquidity" />
                      <div className="sd-ladder" aria-hidden="true">
                        <span style={{ width: `${ladder.t0_instant_pct}%`, background: C_NET }} />
                        <span style={{ width: `${ladder.t1h_liquid_pct}%`, background: C_GROSS }} />
                        <span style={{ width: `${ladder.t4d_locked_pct}%`, background: "#f59e0b" }} />
                      </div>
                      <div className="dm-legend" style={{ marginTop: 6 }}>
                        <span className="dm-legend-item">
                          <i style={{ background: C_NET }} /> T+0 {fx(ladder.t0_instant_pct, 0, "%")}
                        </span>
                        <span className="dm-legend-item">
                          <i style={{ background: C_GROSS }} /> T+1{t("h", "ч")} {fx(ladder.t1h_liquid_pct, 0, "%")}
                        </span>
                        <span className="dm-legend-item">
                          <i style={{ background: "#f59e0b" }} /> T+4{t("d", "д")} {fx(ladder.t4d_locked_pct, 0, "%")}
                        </span>
                      </div>
                    </>
                  )}
                </div>
              </div>
            )}

            {tab === "pnl" && (
              <div className="sd-pane">
                <SectionHead k="sdPnlBridge" />
                {s.pnl_bridge ? (
                  <PnlWaterfall b={s.pnl_bridge} />
                ) : (
                  <div className="dm-note">{t("No PnL breakdown for this strategy yet.", "Для этой стратегии структура PnL пока не рассчитана.")}</div>
                )}
              </div>
            )}

            {tab === "positions" && (
              <div className="sd-pane">
                <SectionHead k="sdPositions" right={<span className="muted mono">{data.positions.length}</span>} />
                <PositionsTable rows={data.positions} />
              </div>
            )}

            {tab === "terms" && (
              <div className="sd-pane sd-grid-2">
                <div className="sd-facts">
                  <div>
                    <span className="muted">{t("Max leverage", "Макс. плечо")}</span>
                    <strong>{data.mandate.max_leverage ?? "—"}</strong>
                  </div>
                  <div>
                    <span className="muted">{t("Drawdown limit", "Лимит просадки")}</span>
                    <strong>{data.mandate.max_dd_pct ?? "—"}</strong>
                  </div>
                  <div>
                    <span className="muted">{t("Venue caps", "Лимиты площадок")}</span>
                    <strong>{data.mandate.venue_caps ?? "—"}</strong>
                  </div>
                  <div>
                    <span className="muted">{t("Redemption window", "Окно вывода")}</span>
                    <strong>{(lang === "ru" ? data.mandate.redemption_window_ru : data.mandate.redemption_window_en) ?? "—"}</strong>
                  </div>
                  <div>
                    <span className="muted">{t("Fee structure", "Комиссии")}</span>
                    <strong>{data.mandate.fee_structure ?? "—"}</strong>
                  </div>
                </div>
                <div>
                  <div className="dm-section-title">{t("Strategy updates", "Лента событий стратегии")}</div>
                  {data.updates.length === 0 ? (
                    <div className="dm-note">{t("No updates recorded yet.", "Событий пока нет.")}</div>
                  ) : (
                    <ul className="sd-feed">
                      {data.updates.map((u, idx) => (
                        <li key={`${u.ts_ms}-${idx}`}>
                          <span className="mono muted">{u.observed_at_utc}</span>
                          <span className="badge">{u.category}</span>
                          <span>{lang === "ru" ? u.title_ru : u.title_en}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
