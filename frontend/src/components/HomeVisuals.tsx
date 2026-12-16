import { TrendDownIcon } from "@phosphor-icons/react/dist/csr/TrendDown";
import { TrendUpIcon } from "@phosphor-icons/react/dist/csr/TrendUp";
import { useId } from "react";
import { fmtPct, fmtSignedUsd, fmtUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { AutopilotTickPoint, PaybackHistoryPoint } from "../types";

const HOUR = 3_600_000;
const DAY = 24 * HOUR;
const UP = "#10b981";
const DOWN = "#ef4444";

export type TimePoint = { ts: number; value: number };

/** Clean, time-ordered Autopilot equity points from `/overview.autopilot_equity_curve`. */
export function tickSeries(ticks: AutopilotTickPoint[] | null | undefined): TimePoint[] {
  return (ticks ?? [])
    .map((tk) => ({ ts: num(tk.tick_ms), value: num(tk.net_equity_usd) }))
    .filter((p): p is TimePoint => p.ts !== null && p.value !== null && p.ts > 0 && p.value > 0)
    .sort((a, b) => a.ts - b.ts);
}

/** Tiny trend line for KPI tiles; colour follows the series direction. */
export function MiniSpark({ values, label }: { values: number[]; label: string }) {
  if (values.length < 3) return null;
  const w = 96;
  const h = 32;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1e-9);
  const pts = values.map((v, i) => [
    2 + ((w - 6) * i) / (values.length - 1),
    h - 4 - ((h - 8) * (v - min)) / span,
  ]);
  const color = values[values.length - 1] >= values[0] ? UP : DOWN;
  const last = pts[pts.length - 1];
  return (
    <svg className="mini-spark" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label}>
      <polyline
        points={pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")}
        fill="none"
        stroke={color}
        strokeWidth="1.6"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx={last[0]} cy={last[1]} r="2.4" fill={color} />
    </svg>
  );
}

/** Signed percentage with a trend arrow; zero-noise values render without an arrow. */
export function TrendDelta({ pct, title }: { pct: number | null; title?: string }) {
  if (pct === null || !Number.isFinite(pct)) return null;
  const cls = signCls(pct);
  return (
    <span className={`trend-delta ${cls}`} title={title}>
      {cls === "pos" && <TrendUpIcon size={13} aria-hidden="true" />}
      {cls === "neg" && <TrendDownIcon size={13} aria-hidden="true" />}
      {fmtPct(pct, 2)}
    </span>
  );
}

function pickWindow(points: TimePoint[]): TimePoint[] {
  if (points.length < 2) return points;
  const end = points[points.length - 1].ts;
  for (const span of [DAY, 3 * DAY, 7 * DAY]) {
    const win = points.filter((p) => p.ts >= end - span);
    if (win.length >= 6) return win;
  }
  return points.slice(-60);
}

function axisTicks(start: number, end: number, lang: "en" | "ru"): Array<{ ts: number; label: string }> {
  const span = end - start;
  if (span <= 0) return [];
  if (span <= 36 * HOUR) {
    const stepH = Math.max(1, Math.ceil(span / HOUR / 7));
    const step = stepH * HOUR;
    const out: Array<{ ts: number; label: string }> = [];
    for (let ts = Math.ceil(start / step) * step; ts <= end; ts += step) {
      out.push({ ts, label: new Date(ts).toISOString().slice(11, 16) });
    }
    return out;
  }
  const stepD = Math.max(1, Math.ceil(span / DAY / 7));
  const step = stepD * DAY;
  const out: Array<{ ts: number; label: string }> = [];
  for (let ts = Math.ceil(start / step) * step; ts <= end; ts += step) {
    out.push({
      ts,
      label: new Date(ts).toLocaleDateString(lang, { day: "numeric", month: "short", timeZone: "UTC" }),
    });
  }
  return out;
}

/**
 * Autopilot fund equity over the most recent window with a UTC time axis.
 * Prefers intraday fund ticks; falls back to the daily payback history.
 */
export function FundEquityChart({
  ticks,
  history,
  paceUsd,
  equityUsd,
}: {
  ticks?: AutopilotTickPoint[] | null;
  history?: PaybackHistoryPoint[] | null;
  paceUsd?: number | null;
  equityUsd?: number | null;
}) {
  const { t, lang } = useLang();
  const gradId = useId();
  let points = pickWindow(tickSeries(ticks));
  if (points.length < 2) {
    points = (history ?? [])
      .map((p) => ({ ts: Date.parse(`${p.date}T00:00:00Z`), value: num(p.equity_usd) }))
      .filter((p): p is TimePoint => Number.isFinite(p.ts) && p.value !== null && p.value > 0)
      .slice(-40);
  }
  if (points.length < 2) return null;

  const w = 600;
  const h = 120;
  const padY = 10;
  const start = points[0].ts;
  const end = points[points.length - 1].ts;
  const tspan = Math.max(end - start, 1);
  const values = points.map((p) => p.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const vspan = Math.max(max - min, 1e-6);
  const x = (ts: number) => ((ts - start) / tspan) * w;
  const y = (v: number) => h - padY - ((h - padY * 2) * (v - min)) / vspan;
  const coords = points.map((p) => [x(p.ts), y(p.value)] as const);
  const line = coords.map(([cx, cy], i) => `${i ? "L" : "M"}${cx.toFixed(1)},${cy.toFixed(1)}`).join(" ");
  const area = `${line} L${w},${h} L0,${h} Z`;
  const up = values[values.length - 1] >= values[0];
  const color = up ? UP : DOWN;
  const base = y(values[0]);
  const last = coords[coords.length - 1];
  const ticksX = axisTicks(start, end, lang);

  return (
    <div className="fund-chart" data-testid="home-fund-chart">
      <div className="fund-chart-chip mono">
        {num(paceUsd) !== null && (
          <span className={signCls(paceUsd)}>
            {fmtSignedUsd(paceUsd, 0)}/{t("d", "д")}
          </span>
        )}
        <span>{fmtUsd(equityUsd ?? values[values.length - 1], 0)}</span>
      </div>
      <div className="fund-chart-plot">
        <svg
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={t("Autopilot fund equity, UTC", "Капитал Автопилот-фонда, UTC")}
        >
          <defs>
            <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor={color} stopOpacity="0.28" />
              <stop offset="100%" stopColor={color} stopOpacity="0" />
            </linearGradient>
          </defs>
          {[0.25, 0.5, 0.75].map((f) => (
            <line key={f} x1="0" x2={w} y1={h * f} y2={h * f} className="fund-chart-grid" />
          ))}
          {ticksX.map((tk) => (
            <line key={tk.ts} x1={x(tk.ts)} x2={x(tk.ts)} y1="0" y2={h} className="fund-chart-grid" />
          ))}
          <line x1="0" x2={w} y1={base} y2={base} className="fund-chart-base" />
          <path d={area} fill={`url(#${gradId})`} />
          <path
            d={line}
            fill="none"
            stroke={color}
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <span
          className="fund-chart-dot"
          style={{ left: `${(last[0] / w) * 100}%`, top: `${(last[1] / h) * 100}%`, background: color, color }}
          aria-hidden="true"
        />
      </div>
      <div className="fund-chart-axis mono" aria-hidden="true">
        {ticksX.map((tk) => (
          <span key={tk.ts} style={{ left: `${(x(tk.ts) / w) * 100}%` }}>
            {tk.label}
          </span>
        ))}
      </div>
    </div>
  );
}
