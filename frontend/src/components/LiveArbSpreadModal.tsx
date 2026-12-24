import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiErrorMessage, apiFetch, ensureOk } from "../apiClient";
import { startVisiblePolling } from "../visibilityPolling";
import { fmtBps, fmtInt, fmtPct, fmtPriceUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type {
  LiveArbDepthPayload,
  LiveArbHistoryPayload,
  LiveArbLiveTick,
  LiveArbSpreadRow,
  PositionSpreadPayload,
} from "../types";
import {
  BpsValue,
  LegChip,
  RANGE_MS,
  SPREAD_POLL_MS,
  SpreadChart,
  buildModel,
  fmtTs,
  parseLegs,
  type RangeKey,
} from "./PositionSpreadModal";
import { FundingChart } from "./ScannerPairModal";

const DEPTH_CLIP_PRESETS = [5000, 10000, 25000, 50000] as const;

const C_GOOD = "#10b981";
const C_BAD = "#ef4444";
const C_AVG = "#e2e8f0";
const C_LIVE = "#38bdf8";
const C_GRID = "#1e293b";
const C_AXIS = "#94a3b8";

function gradeBadgeClass(grade: string | undefined): string {
  switch (grade?.toUpperCase()) {
    case "A":
      return "badge-grade-a";
    case "B":
      return "badge-grade-b";
    case "C":
      return "badge-grade-c";
    case "D":
      return "badge-grade-d";
    default:
      return "";
  }
}

function fmtCountdown(targetMs: number | null | undefined, t: (en: string, ru: string) => string): string {
  if (typeof targetMs !== "number" || !Number.isFinite(targetMs) || targetMs <= 0) return "";
  const diffMs = targetMs - Date.now();
  if (diffMs <= 0) return t("<1m", "<1м");
  const totalMin = Math.floor(diffMs / 60_000);
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  if (h > 0) return `${h}${t("h", "ч")} ${m}${t("m", "м")}`;
  return `${Math.max(1, m)}${t("m", "м")}`;
}

function resolveLegLabels(row: LiveArbSpreadRow): { legA: string; legAFull: string; legB: string } {
  const isCrossVenue = row.venue.includes(":");
  const [venueA, venueB] = isCrossVenue ? row.venue.split(":", 2) : ["hyperliquid", row.venue];
  const isHlLegA =
    !isCrossVenue &&
    (!row.leg_a_venue || row.leg_a_venue === "hyperliquid") &&
    (!row.leg_a_label || row.leg_a_label === "HL");
  const legA =
    row.leg_a_label ||
    (row.leg_a_venue && row.leg_a_venue !== "hyperliquid" ? row.leg_a_venue : null) ||
    (isCrossVenue ? venueA : "HL");
  const legAFull = isHlLegA ? "Hyperliquid" : legA;
  const legB = row.leg_b_label || (isCrossVenue ? row.leg_b_venue || venueB : row.venue_label);
  return { legA, legAFull, legB };
}

function describeRiskFlag(
  flag: string,
  row: LiveArbSpreadRow,
  t: (en: string, ru: string) => string,
): { label: string; tip: string; tone: "danger" | "warn" } {
  const { legA, legAFull, legB } = resolveLegLabels(row);
  switch (flag) {
    case "ADVERSE_BASIS":
      return {
        label: t("Adverse Basis", "Невыгодный базис"),
        tip: t(
          `Entry mark basis is ${fmtBps(row.favorable_basis_bps, 1, true)} — you start behind on price spread and need extra funding hours to break even.`,
          `Базис входа ${fmtBps(row.favorable_basis_bps, 1, true)} — вы входите с ценовым минусом и потребуются дополнительные часы фандинга до окупаемости.`,
        ),
        tone: "danger",
      };
    case "ORACLE_DECOUPLING":
      return {
        label: t("Oracle Decoupling", "Отрыв от оракула"),
        tip: t(
          `${legAFull} mark deviates ${fmtBps(row.hl_oracle_dev_bps ?? null, 1, true)} from oracle — elevated squeeze or snap-back risk.`,
          `Mark-цена ${legAFull} отклоняется на ${fmtBps(row.hl_oracle_dev_bps ?? null, 1, true)} от оракула — повышенный риск резкого отката.`,
        ),
        tone: "danger",
      };
    case "LOW_OI":
    case "THIN_OI":
      return {
        label: t("Low Open Interest", "Низкий Open Interest"),
        tip: t(
          `At least one leg has OI below $0.5M (${legA} ${row.hl_oi_m != null && !row.hl_oi_missing ? fmtUsd(row.hl_oi_m * 1e6) : "—"} / ${legB} ${row.venue_oi_m != null && !row.venue_oi_missing ? fmtUsd(row.venue_oi_m * 1e6) : "—"}) — harder to scale size safely.`,
          `Хотя бы на одной ноге OI ниже $0.5M (${legA} ${row.hl_oi_m != null && !row.hl_oi_missing ? fmtUsd(row.hl_oi_m * 1e6) : "—"} / ${legB} ${row.venue_oi_m != null && !row.venue_oi_missing ? fmtUsd(row.venue_oi_m * 1e6) : "—"}) — сложнее безопасно зайти крупным объёмом.`,
        ),
        tone: "warn",
      };
    case "INTERVAL_MISMATCH":
    case "FUNDING_CADENCE_MISMATCH":
      return {
        label: t("Funding Cadence Mismatch", "Разный цикл фандинга"),
        tip: t(
          `${legA} settles every ${row.hl_funding_interval_h ?? 1}h while ${legB} settles every ${row.venue_funding_interval_h ?? 8}h — headline APR can shift before the slower coupon lands.`,
          `${legA} начисляет фандинг каждые ${row.hl_funding_interval_h ?? 1}ч, а ${legB} — каждые ${row.venue_funding_interval_h ?? 8}ч: ставка может измениться до выплаты редкого купона.`,
        ),
        tone: "warn",
      };
    case "WIDE_BBO":
      return {
        label: t("Wide Bid-Ask Spread", "Широкий спред стакана"),
        tip: t(
          `Estimated half-spread slippage is ${fmtBps(row.est_bbo_slip_bps ?? null, 1)} — prefer passive maker orders or inspect the L2 simulator below.`,
          `Оценочное проскальзывание по BBO ${fmtBps(row.est_bbo_slip_bps ?? null, 1)} — лучше заходить лимитными ордерами и проверить симулятор L2 ниже.`,
        ),
        tone: "warn",
      };
    default:
      return {
        label: flag,
        tip: t("Risk flag reported by the live arbitrage scanner.", "Флаг риска от живого сканера арбитражных спредов."),
        tone: "warn",
      };
  }
}

function toSpreadPayload(d: LiveArbHistoryPayload): PositionSpreadPayload {
  const last = d.points[d.points.length - 1];
  return {
    strategy_id: "live_arb",
    symbol: d.coin,
    kind: "same_asset",
    direction: d.direction,
    opened_ms: null,
    observed_at_ms: d.observed_at_ms,
    interval: "1h",
    legs: d.legs.map((l) => ({
      side: l.side,
      venue: l.venue,
      symbol: l.symbol,
      entry_px: null,
      last_px: last ? (l.side === "long" ? last.long_px : last.short_px) : l.mark_px,
      has_history: l.has_history,
    })),
    points: d.points,
    entry_spread_bps: d.stats.basis_mean_bps,
    current_spread_bps: d.stats.basis_now_bps,
    spread_change_bps: null,
    entry_z: null,
    sources: d.sources,
    warnings: d.warnings,
  };
}

/** Compact live-session spread APR sparkline used when a venue does not expose public funding history. */
function LiveTicksChart({ ticks }: { ticks: LiveArbLiveTick[] }) {
  const { t } = useLang();
  const [hover, setHover] = useState<number | null>(null);
  const W = 760;
  const H = 136;
  const PL = 64;
  const PR = 14;
  const PT = 10;
  const PB = 22;

  const t0 = ticks[0].ts_ms;
  const t1 = Math.max(ticks[ticks.length - 1].ts_ms, t0 + 1);
  const vals = ticks.map((p) => p.spread_apr_pct);
  let lo = Math.min(0, ...vals);
  let hi = Math.max(0, ...vals);
  if (!(hi > lo)) hi = lo + 1;
  const pad = (hi - lo) * 0.1;
  lo -= pad;
  hi += pad;

  const sx = (ms: number) => PL + ((W - PL - PR) * (ms - t0)) / (t1 - t0);
  const sy = (v: number) => PT + (H - PT - PB) * (1 - (v - lo) / (hi - lo));
  // numeric-policy: SVG path coordinates, never shown as text.
  const path = ticks.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.ts_ms).toFixed(1)},${sy(p.spread_apr_pct).toFixed(1)}`).join(" ");

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    let best = 0;
    let bestD = Infinity;
    ticks.forEach((p, i) => {
      const d = Math.abs(sx(p.ts_ms) - x);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    setHover(best);
  };

  const hp = hover !== null ? ticks[hover] : null;
  const tipLeftPct = hp ? (sx(hp.ts_ms) / W) * 100 : 0;

  return (
    <div className="dm-chart-wrap">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart-svg dm-chart"
        role="img"
        aria-label={t("Live observed spread APR ticks", "Живые наблюдения спреда APR за сессию")}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        {[lo, (lo + hi) / 2, hi].map((v, i) => (
          <g key={i}>
            <line x1={PL} x2={W - PR} y1={sy(v)} y2={sy(v)} stroke={C_GRID} />
            <text x={PL - 6} y={sy(v) + 3} textAnchor="end" fill={C_AXIS} fontSize="10" fontFamily="monospace">
              {fmtPct(v, 1, true)}
            </text>
          </g>
        ))}
        <line x1={PL} x2={W - PR} y1={sy(0)} y2={sy(0)} stroke="#475569" />
        <path d={path} fill="none" stroke={C_LIVE} strokeWidth={2} strokeLinejoin="round" />
        {ticks.map((p, i) => (
          <circle
            key={`${p.ts_ms}-${i}`}
            cx={sx(p.ts_ms)}
            cy={sy(p.spread_apr_pct)}
            r={hover === i ? 4 : 2.2}
            fill={C_LIVE}
          />
        ))}
        {[t0, (t0 + t1) / 2, t1].map((ms, i) => (
          <text
            key={i}
            x={sx(ms)}
            y={H - 6}
            textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"}
            fill={C_AXIS}
            fontSize="10"
            fontFamily="monospace"
          >
            {fmtTs(ms, false)}
          </text>
        ))}
        {hp && <line x1={sx(hp.ts_ms)} x2={sx(hp.ts_ms)} y1={PT} y2={H - PB} stroke="#cbd5e1" opacity={0.5} pointerEvents="none" />}
      </svg>
      {hp && (
        <div
          className="dm-tooltip"
          style={{ left: `${tipLeftPct}%`, transform: tipLeftPct > 60 ? "translateX(calc(-100% - 12px))" : "translateX(12px)" }}
        >
          <div className="muted">{fmtTs(hp.ts_ms)} UTC</div>
          <div className={hp.spread_apr_pct >= 0 ? "pos" : "neg"}>
            {t("Spread APR", "Спред APR")} {fmtPct(hp.spread_apr_pct, 1)}
          </div>
          {hp.basis_bps !== null && (
            <div className="muted">
              {t("Basis", "Базис")} {fmtBps(hp.basis_bps, 1, true)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function LiveArbSpreadModal({
  row,
  onClose,
  onPrev,
  onNext,
  position,
}: {
  row: LiveArbSpreadRow;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  position?: { index: number; total: number };
}) {
  const { lang, t } = useLang();
  const [range, setRange] = useState<RangeKey>("7d");
  const [history, setHistory] = useState<LiveArbHistoryPayload | null>(null);
  const [histLoading, setHistLoading] = useState<boolean>(true);
  const [histError, setHistError] = useState<string | null>(null);

  const [depthClipUsd, setDepthClipUsd] = useState<number>(10000);
  const [depthData, setDepthData] = useState<LiveArbDepthPayload | null>(null);
  const [depthLoading, setDepthLoading] = useState<boolean>(false);
  const [depthError, setDepthError] = useState<string | null>(null);

  const closeRef = useRef<HTMLButtonElement>(null);
  const depthAbortRef = useRef<AbortController | null>(null);
  const depthSeqRef = useRef<number>(0);

  const isHlAnchored = !row.venue.includes(":");

  // Fetch 7-day price basis + realized funding spread history
  useEffect(() => {
    setHistory(null);
    setHistError(null);
    setHistLoading(true);
    let alive = true;
    let activeController: AbortController | null = null;

    const loadHistory = async () => {
      activeController?.abort();
      const ctrl = new AbortController();
      activeController = ctrl;
      try {
        const qs = new URLSearchParams({
          coin: row.coin,
          venue: row.venue,
          short_hl: String(row.short_hl),
        });
        const url = `/api/v1/live/arb-history?${qs.toString()}`;
        const res = await apiFetch(url, { signal: ctrl.signal });
        if (!alive || ctrl.signal.aborted) return;
        await ensureOk(res, url);
        const body = (await res.json()) as LiveArbHistoryPayload;
        if (!alive || ctrl.signal.aborted) return;
        setHistory(body);
        setHistError(null);
      } catch (err) {
        if (!alive || ctrl.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
          return;
        }
        setHistError(apiErrorMessage(err));
      } finally {
        if (alive && !ctrl.signal.aborted) {
          setHistLoading(false);
        }
      }
    };

    void loadHistory();
    const stopPolling = startVisiblePolling(() => void loadHistory(), SPREAD_POLL_MS);

    return () => {
      alive = false;
      activeController?.abort();
      stopPolling();
    };
  }, [row.coin, row.venue, row.short_hl]);

  // Fetch executable L2 orderbook depth simulator (HL-anchored pairs)
  const loadDepth = useCallback(
    async (clipUsd: number) => {
      if (!isHlAnchored) {
        depthAbortRef.current?.abort();
        setDepthData(null);
        setDepthError(null);
        setDepthLoading(false);
        return;
      }
      depthAbortRef.current?.abort();
      const ctrl = new AbortController();
      depthAbortRef.current = ctrl;
      const seq = ++depthSeqRef.current;
      setDepthLoading(true);
      setDepthError(null);
      try {
        const params = new URLSearchParams({
          coin: row.coin,
          venue: row.venue,
          clip_usd: String(clipUsd),
          short_hl: String(row.short_hl),
        });
        const url = `/api/v1/live/arb-depth?${params.toString()}`;
        const res = await apiFetch(url, { signal: ctrl.signal });
        if (ctrl.signal.aborted || seq !== depthSeqRef.current) return;
        await ensureOk(res, url);
        const body = (await res.json()) as LiveArbDepthPayload;
        if (ctrl.signal.aborted || seq !== depthSeqRef.current) return;
        setDepthData(body);
        setDepthError(null);
      } catch (err) {
        if (
          ctrl.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError") ||
          seq !== depthSeqRef.current
        ) {
          return;
        }
        setDepthError(apiErrorMessage(err));
      } finally {
        if (!ctrl.signal.aborted && seq === depthSeqRef.current) {
          setDepthLoading(false);
        }
      }
    },
    [isHlAnchored, row.coin, row.venue, row.short_hl],
  );

  useEffect(() => {
    setDepthData(null);
    void loadDepth(depthClipUsd);
    return () => {
      depthAbortRef.current?.abort();
    };
  }, [depthClipUsd, loadDepth]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.defaultPrevented) return;
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "Escape") {
        ev.stopPropagation();
        onClose();
      } else if (ev.key === "ArrowLeft" && onPrev) {
        ev.preventDefault();
        onPrev();
      } else if (ev.key === "ArrowRight" && onNext) {
        ev.preventDefault();
        onNext();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onPrev, onNext]);

  useEffect(() => {
    closeRef.current?.focus();
  }, []);

  const spreadPayload = useMemo(
    () => (history && history.points.length >= 2 ? toSpreadPayload(history) : null),
    [history],
  );
  const model = useMemo(
    () => (spreadPayload ? buildModel(spreadPayload, RANGE_MS[range]) : null),
    [spreadPayload, range],
  );
  const fundingInRange = useMemo(() => {
    if (!history) return [];
    const cutoff = history.observed_at_ms - RANGE_MS[range];
    return history.funding.filter((p) => p.ts_ms >= cutoff);
  }, [history, range]);

  const parsedLegs = parseLegs(row.direction);
  const stats = history?.stats;
  const effPayback = row.effective_breakeven_hours ?? row.breakeven_hours;
  const countdown = fmtCountdown(row.next_venue_funding_ms, t);
  const realized7d = stats?.realized_net_apr_7d_pct ?? null;
  const realized24h = stats?.realized_net_apr_24h_pct ?? null;
  const posShare = stats?.funding_positive_share_pct ?? null;
  const liveApr = row.spread_apr_pct;

  let verdict: { tone: "ok" | "warn" | "info"; text: string } | null = null;
  if (Number.isFinite(liveApr) && liveApr > 0 && realized7d !== null) {
    const ctx = t(
      `Live spread is ${fmtPct(liveApr, 1)}; over the last 7 days this pair realized ${fmtPct(realized7d, 1)}${posShare !== null ? ` (positive ${fx(posShare, 0)}% of hours)` : ""}.`,
      `Текущий спред ${fmtPct(liveApr, 1)}; за последние 7 дней пара фактически собирала ${fmtPct(realized7d, 1)}${posShare !== null ? ` (в плюсе ${fx(posShare, 0)}% часов)` : ""}.`,
    );
    if (realized7d < liveApr * 0.3) {
      verdict = {
        tone: "warn",
        text: `${ctx} ${t(
          "The current spread looks like a short-lived spike — verify payback and L2 slippage before entering.",
          "Текущий спред похож на кратковременный всплеск — проверьте окупаемость и L2 проскальзывание перед входом.",
        )}`,
      };
    } else if (realized7d >= liveApr * 0.6 && (posShare ?? 0) >= 65) {
      verdict = {
        tone: "ok",
        text: `${ctx} ${t(
          "Carry edge has been persistent across the week — backed by realized funding history.",
          "Преимущество по фандингу устойчиво в течение недели и подтверждается историей.",
        )}`,
      };
    } else {
      verdict = {
        tone: "info",
        text: `${ctx} ${t(
          "Yield has been intermittent — size conservatively and monitor funding cadence.",
          "Доходность периодически колеблется — ограничивайте размер и следите за циклом фандинга.",
        )}`,
      };
    }
  }

  const riskItems = (row.risk_flags ?? []).map((flag) => ({
    code: flag,
    ...describeRiskFlag(flag, row, t),
  }));

  const longLegLabel =
    history?.legs.find((l) => l.side === "long")?.symbol ??
    parsedLegs?.find((l) => l.side === "long")?.label ??
    "Long";
  const shortLegLabel =
    history?.legs.find((l) => l.side === "short")?.symbol ??
    parsedLegs?.find((l) => l.side === "short")?.label ??
    "Short";

  const { legA: hlLegLabel, legB: counterLabel } = resolveLegLabels(row);

  return (
    <div className="dm-overlay" data-testid="live-arb-spread-modal-overlay" onClick={onClose}>
      <div
        className="card dm-card"
        role="dialog"
        aria-modal="true"
        aria-label={`${row.coin} — ${row.venue_label} (${row.direction})`}
        data-testid="live-arb-spread-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="dm-head">
          <div style={{ minWidth: 0 }}>
            <div className="dm-title">
              <h2>{row.coin}</h2>
              <span className={`badge ${row.venue_type === "CEX" ? "badge-warn" : "badge-cyan"}`}>
                {row.venue_type}
              </span>
              <span className="badge">{row.venue_label}</span>
              {row.quality_grade && (
                <span
                  className={`badge ${gradeBadgeClass(row.quality_grade)}`}
                  title={
                    typeof row.quality_score === "number"
                      ? `${t("Quality score", "Оценка качества")}: ${fmtInt(row.quality_score)}/100`
                      : undefined
                  }
                >
                  {t("Grade", "Оценка")} {row.quality_grade}
                  {typeof row.quality_score === "number" ? ` · ${fmtInt(row.quality_score)}` : ""}
                </span>
              )}
              {typeof row.streak_ticks === "number" && row.streak_ticks >= 2 && (
                <span
                  className="badge badge-cyan"
                  title={t(`Stable for ${row.streak_ticks} consecutive scans`, `Стабилен ${row.streak_ticks} сканов подряд`)}
                >
                  🔥 {row.streak_ticks}
                </span>
              )}
            </div>
            <div className="dm-legs-row">
              {parsedLegs ? (
                parsedLegs.map((l) => <LegChip key={`${l.side}-${l.label}`} side={l.side} label={l.label} />)
              ) : (
                <span className="badge">{row.direction}</span>
              )}
              <span className="dm-leg-px muted mono">
                {hlLegLabel}: {fmtPriceUsd((row as LiveArbSpreadRow & { leg_a_mark_px?: number | null }).leg_a_mark_px ?? row.hl_mark_px)} ({fmtPct((row as LiveArbSpreadRow & { leg_a_apr_pct?: number | null }).leg_a_apr_pct ?? row.hl_apr_pct, 1)}) · {counterLabel}: {fmtPriceUsd(row.venue_mark_px)} ({fmtPct(row.venue_apr_pct, 1)})
              </span>
            </div>
          </div>

          <div className="dm-head-actions">
            {position && position.total > 1 && (
              <>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={onPrev}
                  aria-label={t("Previous row", "Предыдущая строка")}
                >
                  ‹
                </button>
                <span className="muted mono" style={{ fontSize: 12 }}>
                  {position.index + 1} / {position.total}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={onNext}
                  aria-label={t("Next row", "Следующая строка")}
                >
                  ›
                </button>
              </>
            )}
            <button
              ref={closeRef}
              type="button"
              className="btn btn-sm"
              onClick={onClose}
              aria-label={t("Close", "Закрыть")}
            >
              ✕
            </button>
          </div>
        </div>

        {/* Key Metrics Strip */}
        <div className="dm-kpis">
          <div className="dm-kpi">
            <div className="dm-kpi-label">{t("Gross Spread APR", "Валовый спред APR")}</div>
            <div className="dm-kpi-value pos">{fmtPct(row.spread_apr_pct, 1)}</div>
            <div className="dm-kpi-sub">
              {hlLegLabel} {fmtPct((row as LiveArbSpreadRow & { leg_a_apr_pct?: number | null }).leg_a_apr_pct ?? row.hl_apr_pct, 1)} · {counterLabel} {fmtPct(row.venue_apr_pct, 1)}
            </div>
          </div>

          <div className="dm-kpi">
            <div className="dm-kpi-label">{t("Realized 7d APR", "Факт за 7д APR")}</div>
            <div className={`dm-kpi-value ${signCls(realized7d, 1)}`}>
              {realized7d !== null ? fmtPct(realized7d, 1) : histLoading ? "…" : "—"}
            </div>
            <div className="dm-kpi-sub">
              {realized24h !== null
                ? `${t("24h", "24ч")}: ${fmtPct(realized24h, 1)}${posShare !== null ? ` · ${fx(posShare, 0)}% ${t("pos", "плюс")}` : ""}`
                : stats?.funding_hours
                  ? `${stats.funding_hours}${t("h", "ч")}`
                  : t("Live quote only", "Только живая ставка")}
            </div>
          </div>

          <div className="dm-kpi">
            <div className="dm-kpi-label">{t("Entry Basis", "Базис входа")}</div>
            <div className={`dm-kpi-value ${signCls(row.favorable_basis_bps, 1)}`}>
              <BpsValue v={row.favorable_basis_bps} />
            </div>
            <div className="dm-kpi-sub">
              {stats?.basis_mean_bps != null
                ? `${t("7d avg", "ср. 7д")} ${fmtBps(stats.basis_mean_bps, 1, true)} · σ ±${fx(stats.basis_std_bps ?? 0, 1)}`
                : row.est_bbo_slip_bps != null
                  ? `BBO ~${fmtBps(row.est_bbo_slip_bps, 1)}`
                  : `RT ${fmtBps(row.rt_cost_bps, 1)}`}
            </div>
          </div>

          <div className="dm-kpi">
            <div className="dm-kpi-label">{t("Effective Payback", "Окупаемость")}</div>
            <div className="dm-kpi-value">
              {effPayback !== null ? `~${fx(effPayback, 1, t("h", "ч"))}` : "—"}
            </div>
            <div className="dm-kpi-sub">
              {row.breakeven_hours !== null
                ? `${t("Fees", "Ком.")}: ~${fx(row.breakeven_hours, 1, t("h", "ч"))} · RT ${fmtBps(row.rt_cost_bps, 0)}`
                : `RT ${fmtBps(row.rt_cost_bps, 0)}`}
            </div>
          </div>

          <div className="dm-kpi">
            <div className="dm-kpi-label">{t("24h Vol & OI", "Объём 24ч и OI")}</div>
            <div className="dm-kpi-value">
              {row.hl_vol_m != null ? fmtUsd(row.hl_vol_m * 1e6) : "—"} / {row.venue_vol_m != null ? fmtUsd(row.venue_vol_m * 1e6) : "—"}
            </div>
            <div className="dm-kpi-sub">
              OI {row.hl_oi_m != null && !row.hl_oi_missing ? fmtUsd(row.hl_oi_m * 1e6) : "—"} / {row.venue_oi_m != null && !row.venue_oi_missing ? fmtUsd(row.venue_oi_m * 1e6) : "—"}
            </div>
          </div>

          <div className="dm-kpi">
            <div className="dm-kpi-label">{t("Funding Cadence", "Цикл фандинга")}</div>
            <div className="dm-kpi-value">
              {row.hl_funding_interval_h ?? 1}
              {t("h", "ч")} / {row.venue_funding_interval_h ?? 1}
              {t("h", "ч")}
            </div>
            <div className="dm-kpi-sub">
              {countdown
                ? `${t("Next", "След.")}: ${countdown}`
                : row.hl_oracle_dev_bps != null
                  ? `${t("Oracle Δ", "Оракул Δ")} ${fmtBps(row.hl_oracle_dev_bps, 1, true)}`
                  : "—"}
            </div>
          </div>
        </div>

        {verdict && <div className={`dm-verdict dm-verdict-${verdict.tone}`}>{verdict.text}</div>}

        {riskItems.length > 0 && (
          <div className="dm-reasons">
            <div className="dm-section-title">{t("Risk signals on this spread", "Сигналы риска по этому спреду")}</div>
            <ul>
              {riskItems.map((r) => (
                <li key={r.code}>
                  <span className={`badge ${r.tone === "danger" ? "badge-danger" : "badge-warn"}`}>{r.label}</span>
                  <span className="muted">{r.tip}</span>
                  <code className="dm-code">{r.code}</code>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Two-Leg Prices & Basis Spread Chart */}
        <div className="dm-toolbar">
          <div className="dm-legend">
            <strong>{t("Leg prices & basis spread (bps)", "Цены ног и базисный спред (bps)")}</strong>
            <span className="dm-legend-item">
              <i style={{ background: "#10b981" }} /> {longLegLabel}
            </span>
            <span className="dm-legend-item">
              <i className="dashed" style={{ borderColor: "#f87171" }} /> {shortLegLabel}
            </span>
          </div>
          <div className="dm-range" role="group" aria-label={t("Time range", "Период")}>
            {(["24h", "3d", "7d"] as RangeKey[]).map((r) => (
              <button
                key={r}
                type="button"
                className={`btn btn-sm ${range === r ? "tab-active" : ""}`}
                aria-pressed={range === r}
                onClick={() => setRange(r)}
              >
                {lang === "ru" ? r.replace("h", "ч").replace("d", "д") : r}
              </button>
            ))}
          </div>
        </div>

        {histError && <div className="error-box" style={{ marginBottom: 10 }}>{histError}</div>}
        {histLoading && !history && (
          <div className="dm-skeleton">
            {t("Loading 7-day price spread & funding history…", "Загружаем 7-дневную историю цен и спреда фандинга…")}
          </div>
        )}
        {spreadPayload && model && (
          <SpreadChart
            key={`spread-${row.coin}-${row.venue}-${row.short_hl ? "s" : "l"}`}
            data={spreadPayload}
            model={model}
            refLabel={t("avg 7d", "среднее 7д")}
            showFill={false}
          />
        )}
        {history && !model && (
          <div className="dm-note">
            {t(
              `No overlapping 1h price history available from ${row.venue_label} yet. Live mark basis is ${fmtBps(row.favorable_basis_bps, 1, true)}.`,
              `Для ${row.venue_label} пока недоступна общая 1ч история цен. Живой базис по mark-цене: ${fmtBps(row.favorable_basis_bps, 1, true)}.`,
            )}
          </div>
        )}

        {/* Hourly Realized Net Funding APR Chart */}
        {history && fundingInRange.length >= 2 && (
          <>
            <div className="dm-toolbar" style={{ marginTop: 14 }}>
              <div className="dm-legend">
                <strong>{t("Realized net funding spread (APR)", "Реализованный чистый спред фандинга (APR)")}</strong>
                <span className="dm-legend-item">
                  <i style={{ background: C_GOOD }} /> {t("earned", "получили")}
                </span>
                <span className="dm-legend-item">
                  <i style={{ background: C_BAD }} /> {t("paid", "заплатили")}
                </span>
                <span className="dm-legend-item">
                  <i style={{ background: C_AVG }} /> {t("24h avg", "среднее 24ч")}
                </span>
              </div>
            </div>
            <FundingChart
              key={`funding-${row.coin}-${row.venue}-${row.short_hl ? "s" : "l"}`}
              funding={fundingInRange} history={history?.funding}
              scanner={[]}
            />
          </>
        )}

        {/* Fallback live-session tick chart when a venue has no public funding history */}
        {history && fundingInRange.length < 2 && history.live_ticks.length >= 2 && (
          <>
            <div className="dm-toolbar" style={{ marginTop: 14 }}>
              <div className="dm-legend">
                <strong>{t("Live observed spread APR (current session)", "Живые наблюдения спреда APR (текущая сессия)")}</strong>
                <span className="dm-legend-item">
                  <i style={{ background: C_LIVE }} /> {t("live spread APR", "живой спред APR")}
                </span>
              </div>
            </div>
            <LiveTicksChart ticks={history.live_ticks} />
          </>
        )}

        {/* L2 Orderbook Depth Simulator */}
        <div className="dm-depth-section" data-testid="arb-depth-drawer">
          <div className="section-header" style={{ marginBottom: 10 }}>
            <div>
              <h3 className="section-title">
                {t(
                  `L2 Orderbook Depth Simulator: ${row.coin} (${row.direction})`,
                  `Симулятор глубины стакана L2: ${row.coin} (${row.direction})`,
                )}
              </h3>
              <div className="section-sub">
                {!isHlAnchored
                  ? t(
                      "L2 orderbook simulation is currently available for Hyperliquid-anchored spreads.",
                      "Симуляция глубины стакана L2 сейчас доступна для пар с ногой на Hyperliquid.",
                    )
                  : depthData
                    ? t(
                        `Observed ${depthData.observed_at_utc} · Book mid basis ${fmtBps(depthData.book_mid_basis_bps, 1, true)} · Maker RT ${fmtBps(depthData.maker_rt_bps, 1)} / Taker RT ${fmtBps(depthData.taker_rt_bps, 1)}`,
                        `Снимок ${depthData.observed_at_utc} · Базис по миду стакана ${fmtBps(depthData.book_mid_basis_bps, 1, true)} · Комиссии RT Maker ${fmtBps(depthData.maker_rt_bps, 1)} / Taker ${fmtBps(depthData.taker_rt_bps, 1)}`,
                      )
                    : t(
                        "Simulating fill across HL & venue orderbooks…",
                        "Симуляция исполнения по стаканам HL и площадки…",
                      )}
              </div>
            </div>
            {isHlAnchored && (
              <div className="controls">
                <div className="segmented" role="group" aria-label={t("Clip size USD", "Размер ордера USD")}>
                  {DEPTH_CLIP_PRESETS.map((clip) => (
                    <button
                      key={clip}
                      type="button"
                      className={`btn btn-sm ${depthClipUsd === clip ? "tab-active" : ""}`}
                      onClick={() => setDepthClipUsd(clip)}
                    >
                      ${clip / 1000}k
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {depthError && (
            <div className="error-box" role="alert" style={{ marginBottom: 10 }}>
              <strong>{t("Depth Simulator:", "Симулятор глубины:")}</strong> {depthError}
            </div>
          )}

          {isHlAnchored && depthLoading && !depthData && (
            <div className="muted">{t("Fetching live L2 orderbooks…", "Загрузка живых стаканов L2…")}</div>
          )}

          {isHlAnchored && depthData && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th className="num">{t("Clip Size", "Размер")}</th>
                    <th className="num">{t("Exec Basis", "Базис исп.")}</th>
                    <th className="num">{t("L2 Slippage", "Проскальзывание L2")}</th>
                    <th>{t("Fill Status", "Статус")}</th>
                    <th className="num">{t("Maker Payback", "Окуп. Maker")}</th>
                    <th className="num">{t("Taker Payback", "Окуп. Taker")}</th>
                  </tr>
                </thead>
                <tbody>
                  {depthData.clips.map((c) => (
                    <tr key={c.clip_usd} className={c.clip_usd === depthClipUsd ? "tr-selected" : ""}>
                      <td className="num mono">
                        <strong>${fmtInt(c.clip_usd / 1000)}k</strong>
                      </td>
                      <td className={`num ${signCls(c.exec_basis_bps, 1)}`}>{fmtBps(c.exec_basis_bps, 1, true)}</td>
                      <td className="num muted">{fmtBps(c.l2_slip_bps, 1, true)}</td>
                      <td>
                        <span className={`badge ${c.full_fill_ok ? "badge-ok" : "badge-danger"}`}>
                          {c.full_fill_ok ? t("Full Fill", "Полный филл") : t("Thin Book", "Тонкий стакан")}
                        </span>
                      </td>
                      <td className="num">
                        {c.net_payback_maker_h !== null ? `~${fx(c.net_payback_maker_h, 1, t("h", "ч"))}` : "—"}
                      </td>
                      <td className="num">
                        {c.net_payback_taker_h !== null ? `~${fx(c.net_payback_taker_h, 1, t("h", "ч"))}` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Footer: data sources & warnings */}
        {history && (
          <div className="dm-foot">
            <span>
              {t("Sources", "Источники")}: {history.sources.length > 0 ? history.sources.join(" · ") : "live_marks"}
            </span>
            {history.warnings.map((w) => (
              <span key={w} className="dm-warn">
                ⚠ {w}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
