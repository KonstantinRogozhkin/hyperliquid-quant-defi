import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { GlossaryKey } from "../glossary";
import { fmtPct, fmtUsd, fx, groupThousands, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { PaybackOpenPositionRow, PositionSpreadPayload, PositionSpreadPoint } from "../types";
import { InfoTip, Tip } from "./Tooltip";

export type RangeKey = "24h" | "3d" | "7d" | "all";
export const SPREAD_POLL_MS = 60_000;
export const RANGE_MS: Record<RangeKey, number> = { "24h": 86_400_000, "3d": 3 * 86_400_000, "7d": 7 * 86_400_000, all: Infinity };

const C_LONG = "#10b981";
const C_SHORT = "#f87171";
const C_SPREAD = "#a78bfa";
const C_GOOD = "#10b981";
const C_BAD = "#ef4444";
const C_GRID = "#1e293b";
const C_AXIS = "#94a3b8";
const C_ENTRY = "#f59e0b";

/** Reserves (HLP / lending / idle USDC) have no legs and no spread to chart. */
export function isReserveDeal(d: PaybackOpenPositionRow): boolean {
  if (/reserve/i.test(d.direction)) return true;
  return d.strategy_id === "autopilot" && !d.symbol.endsWith("(CTA)");
}

export function isCtaDeal(d: PaybackOpenPositionRow): boolean {
  return d.strategy_id === "autopilot" && d.symbol.endsWith("(CTA)");
}

/** "Short lighter:158 / Long xyz:NATGAS" → [{side:"short",label:"lighter:158"}, {side:"long",label:"xyz:NATGAS"}] */
export function parseLegs(direction: string): Array<{ side: "long" | "short"; label: string }> | null {
  const parts = direction.split(" / ").map((p) => p.trim());
  if (parts.length !== 2) return null;
  const out: Array<{ side: "long" | "short"; label: string }> = [];
  for (const p of parts) {
    const m = /^(Long|Short)\s+(.+)$/i.exec(p);
    if (!m) return null;
    out.push({ side: m[1].toLowerCase() === "long" ? "long" : "short", label: m[2] });
  }
  return out;
}

export function LegChip({ side, label }: { side: "long" | "short"; label: string }) {
  return (
    <span className={`leg-chip leg-${side}`}>
      <span aria-hidden="true">{side === "long" ? "▲" : "▼"}</span> {side === "long" ? "Long" : "Short"}{" "}
      <span className="leg-chip-sym">{label}</span>
    </span>
  );
}

export function fmtPx(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1000) {
    const sign = v < 0 ? "-" : "";
    const [intPart, fracPart] = a.toFixed(1).split(".");
    return `${sign}${groupThousands(intPart)}.${fracPart}`;
  }
  if (a >= 10) return v.toFixed(3);
  if (a >= 1) return v.toFixed(4);
  return v.toPrecision(5);
}

export function fmtTs(ms: number, withDate = true): string {
  const d = new Date(ms);
  const pad = (n: number) => String(n).padStart(2, "0");
  const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  return withDate ? `${pad(d.getDate())}.${pad(d.getMonth() + 1)} ${hm}` : hm;
}

function fmtHeld(hours: number | null, lang: string): string {
  if (hours === null || !Number.isFinite(hours)) return "—";
  const d = Math.floor(hours / 24);
  const h = Math.round(hours - d * 24);
  if (lang === "ru") return d > 0 ? `${d}д ${h}ч` : `${h}ч`;
  return d > 0 ? `${d}d ${h}h` : `${h}h`;
}

export function fmtSignedBps(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return "—";
  const norm = Math.abs(v) < 0.05 ? 0 : v;
  return `${norm > 0 ? "+" : ""}${norm.toFixed(1)}`;
}

/** Time-aware EMA (half-life in hours) that skips gaps; smooths unsynchronised hourly closes of two venues. */
export function emaSeries(vals: Array<number | null>, ts: number[], halfLifeH = 3): Array<number | null> {
  let prev: number | null = null;
  let prevTs = 0;
  return vals.map((v, i) => {
    if (v === null) return prev;
    if (prev === null) {
      prev = v;
    } else {
      const dtH = Math.max(0, (ts[i] - prevTs) / 3_600_000);
      const alpha = 1 - Math.pow(0.5, dtH / halfLifeH);
      prev = prev + alpha * (v - prev);
    }
    prevTs = ts[i];
    return prev;
  });
}

function niceTicks(min: number, max: number, count = 4): number[] {
  if (!(max > min)) return [min];
  return Array.from({ length: count + 1 }, (_, i) => min + ((max - min) * i) / count);
}

function paddedDomain(vals: number[], padFrac = 0.08): [number, number] {
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  if (!(hi > lo)) {
    const pad = Math.abs(lo) * 0.001 || 1;
    return [lo - pad, hi + pad];
  }
  const pad = (hi - lo) * padFrac;
  return [lo - pad, hi + pad];
}

export function KpiCell({ k, value, cls, sub }: { k: GlossaryKey; value: ReactNode; cls?: string; sub?: ReactNode }) {
  const { g } = useLang();
  const entry = g(k);
  return (
    <div className="dm-kpi">
      <div className="dm-kpi-label">
        {entry.label}
        <InfoTip text={entry.tip} />
      </div>
      <div className={`dm-kpi-value ${cls ?? ""}`}>{value}</div>
      {sub && <div className="dm-kpi-sub">{sub}</div>}
    </div>
  );
}

export function BpsValue({ v }: { v: number | null }) {
  const { t } = useLang();
  return (
    <>
      {fmtSignedBps(v)}
      <span className="dm-unit">{t("bps", "б.п.")}</span>
    </>
  );
}

export interface ChartModel {
  pts: PositionSpreadPoint[];
  topLong: Array<number | null>;
  topShort: Array<number | null>;
  bottom: Array<number | null>;
  /** Smoothed spread (EMA) drawn bold on top of the thin raw hourly line; null when too few points. */
  bottomSmooth: Array<number | null> | null;
  bottomRef: number | null;
  /** +1: higher bottom value is good for us, -1: lower is good. */
  goodDir: 1 | -1;
  topUnit: "px" | "pct";
}

export function buildModel(data: PositionSpreadPayload, rangeMs: number): ChartModel {
  const cutoff = data.observed_at_ms - rangeMs;
  let pts = data.points.filter((p) => p.ts_ms >= cutoff);
  if (pts.length < 2) pts = data.points.slice(-2);
  const tsArr = pts.map((p) => p.ts_ms);
  const smooth = (vals: Array<number | null>) => (vals.filter((v) => v !== null).length >= 12 ? emaSeries(vals, tsArr) : null);
  const longLeg = data.legs.find((l) => l.side === "long");
  const shortLeg = data.legs.find((l) => l.side === "short");
  if (data.kind === "pair") {
    const el = longLeg?.entry_px ?? null;
    const es = shortLeg?.entry_px ?? null;
    return {
      pts,
      topLong: pts.map((p) => (p.long_px && el ? (p.long_px / el - 1) * 100 : null)),
      topShort: pts.map((p) => (p.short_px && es ? (p.short_px / es - 1) * 100 : null)),
      bottom: pts.map((p) => p.spread_bps),
      bottomSmooth: smooth(pts.map((p) => p.spread_bps)),
      bottomRef: 0,
      goodDir: 1,
      topUnit: "pct",
    };
  }
  if (data.kind === "single") {
    const leg = data.legs[0];
    const entry = leg?.entry_px ?? null;
    const series = pts.map((p) => p.long_px ?? p.short_px);
    return {
      pts,
      topLong: leg?.side === "long" ? series : pts.map(() => null),
      topShort: leg?.side === "short" ? series : pts.map(() => null),
      bottom: series,
      bottomSmooth: null,
      bottomRef: entry,
      goodDir: leg?.side === "short" ? -1 : 1,
      topUnit: "px",
    };
  }
  return {
    pts,
    topLong: pts.map((p) => p.long_px),
    topShort: pts.map((p) => p.short_px),
    bottom: pts.map((p) => p.spread_bps),
    bottomSmooth: smooth(pts.map((p) => p.spread_bps)),
    bottomRef: data.entry_spread_bps,
    goodDir: -1,
    topUnit: "px",
  };
}

export function SpreadChart({
  data,
  model,
  refLabel,
  showFill = true,
}: {
  data: PositionSpreadPayload;
  model: ChartModel;
  /** Label of the horizontal reference line on the spread panel (default: "entry"). */
  refLabel?: string;
  /** Colour the area between the spread and the reference line as favourable / unfavourable. */
  showFill?: boolean;
}) {
  const { t } = useLang();
  const wrapRef = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const single = data.kind === "single";

  const W = 760;
  const PL = 64;
  const PR = 14;
  const topH = single ? 240 : 190;
  const gap = 26;
  const botH = single ? 0 : 110;
  const axisH = 22;
  const H = topH + (single ? 0 : gap + botH) + axisH;

  const { pts } = model;
  const t0 = pts[0].ts_ms;
  const t1 = pts[pts.length - 1].ts_ms;
  const sx = (ms: number) => PL + ((W - PL - PR) * (ms - t0)) / Math.max(t1 - t0, 1);

  const topVals = [...model.topLong, ...model.topShort].filter((v): v is number => v !== null);
  if (single && model.bottomRef !== null) topVals.push(model.bottomRef);
  const [tMin, tMax] = paddedDomain(topVals.length ? topVals : [0, 1]);
  const syTop = (v: number) => 8 + (topH - 16) * (1 - (v - tMin) / (tMax - tMin));

  const botVals = model.bottom.filter((v): v is number => v !== null);
  if (model.bottomRef !== null) botVals.push(model.bottomRef);
  if (!single && data.kind === "same_asset") botVals.push(0);
  const [bMin, bMax] = paddedDomain(botVals.length ? botVals : [0, 1], 0.12);
  const botY0 = topH + gap;
  const syBot = (v: number) => botY0 + 6 + (botH - 12) * (1 - (v - bMin) / (bMax - bMin));

  const linePath = (vals: Array<number | null>, sy: (v: number) => number) => {
    let d = "";
    let pen = false;
    vals.forEach((v, i) => {
      if (v === null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${sx(pts[i].ts_ms).toFixed(1)},${sy(v).toFixed(1)} `;
      pen = true;
    });
    return d.trim();
  };

  // Shaded gap between the legs (top) — only meaningful when both legs share a price scale.
  const bandPath = (() => {
    if (single) return "";
    const idx = pts.map((_, i) => i).filter((i) => model.topLong[i] !== null && model.topShort[i] !== null);
    if (idx.length < 2) return "";
    const fwd = idx.map((i) => `${sx(pts[i].ts_ms).toFixed(1)},${syTop(model.topLong[i] as number).toFixed(1)}`);
    const back = [...idx].reverse().map((i) => `${sx(pts[i].ts_ms).toFixed(1)},${syTop(model.topShort[i] as number).toFixed(1)}`);
    return `M${fwd.join(" L")} L${back.join(" L")} Z`;
  })();

  // Favourable / unfavourable fill between the bottom series and its reference line.
  const refSeries = single ? model.topLong.map((v, i) => v ?? model.topShort[i]) : (model.bottomSmooth ?? model.bottom);
  const refSy = single ? syTop : syBot;
  const refY = model.bottomRef !== null ? refSy(model.bottomRef) : null;
  const areaPath = (() => {
    if (refY === null) return "";
    const idx = pts.map((_, i) => i).filter((i) => refSeries[i] !== null);
    if (idx.length < 2) return "";
    const line = idx.map((i) => `${sx(pts[i].ts_ms).toFixed(1)},${refSy(refSeries[i] as number).toFixed(1)}`);
    return `M${sx(pts[idx[0]].ts_ms).toFixed(1)},${refY.toFixed(1)} L${line.join(" L")} L${sx(pts[idx[idx.length - 1]].ts_ms).toFixed(1)},${refY.toFixed(1)} Z`;
  })();
  const areaTop = single ? 0 : botY0;
  const areaBottom = single ? topH : botY0 + botH;
  const upColor = model.goodDir === 1 ? C_GOOD : C_BAD;
  const downColor = model.goodDir === 1 ? C_BAD : C_GOOD;

  const xTicks = niceTicks(t0, t1, 4);
  const spanMs = t1 - t0;
  const entryX = data.opened_ms && data.opened_ms >= t0 && data.opened_ms <= t1 ? sx(data.opened_ms) : null;

  const fmtTop = (v: number) => (model.topUnit === "pct" ? `${v >= 0 ? "+" : ""}${v.toFixed(2)}%` : fmtPx(v));

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - svg.left) / svg.width) * W;
    let best = 0;
    let bestD = Infinity;
    pts.forEach((p, i) => {
      const dx = Math.abs(sx(p.ts_ms) - x);
      if (dx < bestD) {
        bestD = dx;
        best = i;
      }
    });
    setHover(best);
  };

  const hp = hover !== null ? pts[hover] : null;
  const hx = hp ? sx(hp.ts_ms) : 0;
  const tipLeftPct = hp ? (hx / W) * 100 : 0;
  const hoverBottom = hover !== null ? model.bottom[hover] : null;
  const hoverMove =
    hover !== null && hoverBottom !== null && model.bottomRef !== null && !single ? hoverBottom - model.bottomRef : null;

  return (
    <div className="dm-chart-wrap" ref={wrapRef}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart-svg dm-chart"
        role="img"
        aria-label={t("Leg prices and spread over time", "Цены ног и спред во времени")}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        <defs>
          {refY !== null && (
            <>
              <clipPath id="dm-clip-up">
                <rect x={PL} y={areaTop} width={W - PL - PR} height={Math.max(0, refY - areaTop)} />
              </clipPath>
              <clipPath id="dm-clip-down">
                <rect x={PL} y={refY} width={W - PL - PR} height={Math.max(0, areaBottom - refY)} />
              </clipPath>
            </>
          )}
        </defs>

        {/* top panel grid */}
        {niceTicks(tMin, tMax, 4).map((v, i) => (
          <g key={`tt-${i}`}>
            <line x1={PL} x2={W - PR} y1={syTop(v)} y2={syTop(v)} stroke={C_GRID} />
            <text x={PL - 6} y={syTop(v) + 3} textAnchor="end" fill={C_AXIS} fontSize="10" fontFamily="monospace">
              {fmtTop(v)}
            </text>
          </g>
        ))}
        {bandPath && <path d={bandPath} fill={C_SPREAD} opacity={0.12} />}
        {single && areaPath && (
          <>
            <path d={areaPath} fill={upColor} opacity={0.14} clipPath="url(#dm-clip-up)" />
            <path d={areaPath} fill={downColor} opacity={0.14} clipPath="url(#dm-clip-down)" />
          </>
        )}
        {single && refY !== null && (
          <g>
            <line x1={PL} x2={W - PR} y1={refY} y2={refY} stroke={C_ENTRY} strokeDasharray="4 4" />
            <text x={PL + 4} y={refY - 4} fill={C_ENTRY} fontSize="10" fontFamily="monospace">
              {t("entry", "вход")} {fmtPx(model.bottomRef)}
            </text>
          </g>
        )}
        <path d={linePath(model.topLong, syTop)} fill="none" stroke={C_LONG} strokeWidth={2.2} strokeLinejoin="round" strokeLinecap="round" />
        <path
          d={linePath(model.topShort, syTop)}
          fill="none"
          stroke={C_SHORT}
          strokeWidth={2.2}
          strokeDasharray="6 4"
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        {/* bottom panel: spread */}
        {!single && (
          <g>
            <text x={PL} y={botY0 - 8} fill={C_AXIS} fontSize="10" fontFamily="monospace">
              {data.kind === "pair" ? t("pair result, bps", "результат пары, б.п.") : t("spread, bps", "спред, б.п.")}
            </text>
            {niceTicks(bMin, bMax, 3).map((v, i) => (
              <g key={`bt-${i}`}>
                <line x1={PL} x2={W - PR} y1={syBot(v)} y2={syBot(v)} stroke={C_GRID} />
                <text x={PL - 6} y={syBot(v) + 3} textAnchor="end" fill={C_AXIS} fontSize="10" fontFamily="monospace">
                  {v.toFixed(Math.abs(bMax - bMin) < 5 ? 1 : 0)}
                </text>
              </g>
            ))}
            {data.kind === "same_asset" && bMin < 0 && bMax > 0 && (
              <line x1={PL} x2={W - PR} y1={syBot(0)} y2={syBot(0)} stroke="#475569" />
            )}
            {showFill && areaPath && (
              <>
                <path d={areaPath} fill={upColor} opacity={0.18} clipPath="url(#dm-clip-up)" />
                <path d={areaPath} fill={downColor} opacity={0.18} clipPath="url(#dm-clip-down)" />
              </>
            )}
            {refY !== null && (
              <g>
                <line x1={PL} x2={W - PR} y1={refY} y2={refY} stroke={C_ENTRY} strokeDasharray="4 4" />
                <text x={PL + 4} y={refY - 4} fill={C_ENTRY} fontSize="10" fontFamily="monospace">
                  {data.kind === "pair"
                    ? t("entry 0", "вход 0")
                    : `${refLabel ?? t("entry", "вход")} ${fmtSignedBps(model.bottomRef)}`}
                </text>
              </g>
            )}
            <path
              d={linePath(model.bottom, syBot)}
              fill="none"
              stroke={C_SPREAD}
              strokeWidth={model.bottomSmooth ? 1 : 2.2}
              opacity={model.bottomSmooth ? 0.45 : 1}
              strokeLinejoin="round"
            />
            {model.bottomSmooth && (
              <path d={linePath(model.bottomSmooth, syBot)} fill="none" stroke={C_SPREAD} strokeWidth={2.4} strokeLinejoin="round" strokeLinecap="round" />
            )}
            {(() => {
              const li = model.bottom.length - 1;
              const lv = (model.bottomSmooth ?? model.bottom)[li];
              return lv !== null ? <circle cx={sx(pts[li].ts_ms)} cy={syBot(lv)} r={4} fill={C_SPREAD} stroke="#0f172a" strokeWidth={2} /> : null;
            })()}
          </g>
        )}

        {/* entry marker */}
        {entryX !== null && (
          <g>
            <line x1={entryX} x2={entryX} y1={4} y2={H - axisH} stroke={C_ENTRY} strokeDasharray="2 4" opacity={0.8} />
            <text x={entryX + 4} y={14} fill={C_ENTRY} fontSize="10" fontFamily="monospace">
              {t("opened", "открыта")}
            </text>
          </g>
        )}

        {/* x axis */}
        {xTicks.map((ms, i) => (
          <text
            key={`xt-${i}`}
            x={sx(ms)}
            y={H - 6}
            textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
            fill={C_AXIS}
            fontSize="10"
            fontFamily="monospace"
          >
            {fmtTs(ms, spanMs > 20 * 3_600_000)}
          </text>
        ))}

        {/* hover crosshair */}
        {hp && (
          <g pointerEvents="none">
            <line x1={hx} x2={hx} y1={4} y2={H - axisH} stroke="#cbd5e1" opacity={0.5} />
            {model.topLong[hover as number] !== null && (
              <circle cx={hx} cy={syTop(model.topLong[hover as number] as number)} r={3.5} fill={C_LONG} />
            )}
            {model.topShort[hover as number] !== null && (
              <circle cx={hx} cy={syTop(model.topShort[hover as number] as number)} r={3.5} fill={C_SHORT} />
            )}
            {!single && hoverBottom !== null && <circle cx={hx} cy={syBot(hoverBottom)} r={3.5} fill={C_SPREAD} />}
          </g>
        )}
      </svg>
      {hp && (
        <div
          className="dm-tooltip"
          style={{
            left: `${tipLeftPct}%`,
            transform: tipLeftPct > 60 ? "translateX(calc(-100% - 12px))" : "translateX(12px)",
          }}
        >
          <div className="muted">{fmtTs(hp.ts_ms)}</div>
          {model.topLong[hover as number] !== null && (
            <div>
              <span style={{ color: C_LONG }}>▲ Long</span> {fmtTop(model.topLong[hover as number] as number)}
              {model.topUnit === "pct" && hp.long_px ? <span className="muted"> · {fmtPx(hp.long_px)}</span> : null}
            </div>
          )}
          {model.topShort[hover as number] !== null && (
            <div>
              <span style={{ color: C_SHORT }}>▼ Short</span> {fmtTop(model.topShort[hover as number] as number)}
              {model.topUnit === "pct" && hp.short_px ? <span className="muted"> · {fmtPx(hp.short_px)}</span> : null}
            </div>
          )}
          {!single && hoverBottom !== null && (
            <div>
              <span style={{ color: C_SPREAD }}>{t("Spread", "Спред")}</span> {fmtSignedBps(hoverBottom)} {t("bps", "б.п.")}
              {model.bottomSmooth && model.bottomSmooth[hover as number] !== null && (
                <span className="muted"> · EMA {fmtSignedBps(model.bottomSmooth[hover as number])}</span>
              )}
              {hoverMove !== null && (
                <span className={hoverMove * model.goodDir > 0.05 ? "pos" : hoverMove * model.goodDir < -0.05 ? "neg" : "muted"}>
                  {" "}
                  ({fmtSignedBps(hoverMove)} {refLabel ? t("vs avg", "к среднему") : t("vs entry", "к входу")})
                </span>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function PositionSpreadModal({
  deal,
  onClose,
  onPrev,
  onNext,
  position,
}: {
  deal: PaybackOpenPositionRow;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  position?: { index: number; total: number };
}) {
  const { lang, t, g } = useLang();
  const reserve = isReserveDeal(deal);
  const [data, setData] = useState<PositionSpreadPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [range, setRange] = useState<RangeKey>("all");
  const closeRef = useRef<HTMLButtonElement>(null);

  // Load on open and re-poll while open, so leg marks / spread KPIs keep pace with the overview refresh
  // (and a position closed and reopened under the same symbol picks up its new history).
  useEffect(() => {
    setData(null);
    setErr(null);
    if (reserve) return;
    let alive = true;
    const qs = new URLSearchParams({ strategy_id: deal.strategy_id, symbol: deal.symbol });
    const load = () =>
      fetch(`/api/v1/positions/spread-history?${qs.toString()}`)
        .then((r) => {
          if (r.status === 404) throw new Error("not_found");
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json() as Promise<PositionSpreadPayload>;
        })
        .then((d) => {
          if (!alive) return;
          setData(d);
          setErr(null);
        })
        .catch((e: unknown) => {
          if (alive) setErr(e instanceof Error ? e.message : String(e));
        });
    void load();
    const timer = window.setInterval(() => void load(), SPREAD_POLL_MS);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [deal.strategy_id, deal.symbol, reserve]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
      else if (ev.key === "ArrowLeft" && onPrev) onPrev();
      else if (ev.key === "ArrowRight" && onNext) onNext();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onPrev, onNext]);

  useEffect(() => {
    closeRef.current?.focus();
  }, []);

  const entryUnknown = data?.kind === "pair" && data.legs.some((l) => l.entry_px === null);
  const model = useMemo(
    () => (data && data.points.length >= 2 && !entryUnknown ? buildModel(data, RANGE_MS[range]) : null),
    [data, range, entryUnknown],
  );

  const legsFromRow = parseLegs(deal.direction);
  const strategyLabel = lang === "ru" ? deal.strategy_label_ru : deal.strategy_label_en;
  const spreadMove = data?.spread_change_bps ?? null;
  const moveGood = data?.kind === "pair" ? 1 : -1;
  const moveCls =
    spreadMove === null ? "" : spreadMove * moveGood > 0.05 ? "pos" : spreadMove * moveGood < -0.05 ? "neg" : "";
  // Same-asset: a narrowing spread (negative move) is basis profit; pair: a positive move is profit.
  const moveUsd = spreadMove !== null ? (moveGood * spreadMove * deal.notional_usd) / 1e4 : null;
  const paybackPct = Math.max(0, Math.min(100, num(deal.payback_pct) ?? 0));

  const topKey: GlossaryKey =
    data?.kind === "pair" ? "dmChartPricesPair" : data?.kind === "single" ? "dmSingleLeg" : "dmChartPrices";
  const botKey: GlossaryKey = data?.kind === "pair" ? "dmChartSpreadPair" : "dmChartSpread";

  return (
    <div className="dm-overlay" onClick={onClose}>
      <div
        className="card dm-card"
        role="dialog"
        aria-modal="true"
        aria-label={`${deal.symbol} — ${strategyLabel}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="dm-head">
          <div style={{ minWidth: 0 }}>
            <div className="dm-title">
              <h2>{deal.symbol}</h2>
              <span className="badge badge-cyan">{strategyLabel}</span>
              {reserve && <span className="badge badge-ok">{g("dmReserve").label}</span>}
              {isCtaDeal(deal) && <span className="badge badge-warn">CTA</span>}
            </div>
            <div className="dm-legs-row">
              {legsFromRow ? (
                legsFromRow.map((l) => <LegChip key={`${l.side}-${l.label}`} side={l.side} label={l.label} />)
              ) : (
                <span className="mono muted">{deal.direction}</span>
              )}
            </div>
          </div>
          <div className="dm-head-actions">
            {position && position.total > 1 && (
              <>
                <button type="button" className="btn btn-sm" onClick={onPrev} aria-label={t("Previous deal", "Предыдущая сделка")}>
                  ‹
                </button>
                <span className="muted mono" style={{ fontSize: 12 }}>
                  {position.index + 1} / {position.total}
                </span>
                <button type="button" className="btn btn-sm" onClick={onNext} aria-label={t("Next deal", "Следующая сделка")}>
                  ›
                </button>
              </>
            )}
            <button ref={closeRef} type="button" className="btn btn-sm" onClick={onClose} aria-label={t("Close", "Закрыть")}>
              ✕
            </button>
          </div>
        </div>

        <div className="dm-kpis">
          {!reserve && data?.kind === "pair" && (
            <KpiCell
              k="dmChartSpreadPair"
              cls={moveCls}
              value={<BpsValue v={spreadMove} />}
              sub={moveUsd !== null ? `≈ ${moveUsd >= 0 ? "+" : ""}${fmtUsd(moveUsd)}` : undefined}
            />
          )}
          {!reserve && data?.kind === "same_asset" && (
            <>
              <KpiCell k="dmSpreadNow" value={<BpsValue v={data?.current_spread_bps ?? null} />} />
              <KpiCell k="dmSpreadEntry" value={<BpsValue v={data?.entry_spread_bps ?? null} />} />
              <KpiCell
                k="dmSpreadMove"
                cls={moveCls}
                value={<BpsValue v={spreadMove} />}
                sub={moveUsd !== null ? `≈ ${moveUsd >= 0 ? "+" : ""}${fmtUsd(moveUsd)}` : undefined}
              />
            </>
          )}
          <KpiCell k="colDealNotional" value={fmtUsd(deal.notional_usd, 0)} />
          <KpiCell k="dmHeld" value={fmtHeld(deal.hours_held, lang)} />
          <KpiCell
            k="colDealCarryDay"
            cls={signCls(deal.carry_per_day_usd)}
            value={`${(num(deal.carry_per_day_usd) ?? 0) >= 0 ? "+" : ""}${fmtUsd(deal.carry_per_day_usd)}`}
            sub={`APR ${fmtPct(deal.live_apr_pct, 1)}`}
          />
          <KpiCell k="colDealNetPnl" cls={signCls(deal.net_pnl_usd)} value={fmtUsd(deal.net_pnl_usd)} />
          <KpiCell
            k="colDealPayback"
            value={fx(deal.payback_pct, 0, "%")}
            sub={
              <span className="dm-progress" aria-hidden="true">
                <span style={{ width: `${paybackPct}%`, background: paybackPct >= 100 ? C_GOOD : paybackPct >= 40 ? "#38bdf8" : C_ENTRY }} />
              </span>
            }
          />
          {data?.kind === "pair" && data.entry_z !== null && <KpiCell k="dmEntryZ" value={fx(data.entry_z, 2)} />}
        </div>

        {reserve ? (
          <div className="dm-note">
            <strong>{g("dmReserve").label}.</strong> {g("dmReserve").tip}
          </div>
        ) : (
          <>
            <div className="dm-toolbar">
              <div className="dm-legend">
                <Tip text={g(topKey).tip} className="th-tip" focusable={false}>
                  <strong>{g(topKey).label}</strong>
                </Tip>
                {data?.kind !== "single" || data?.legs[0]?.side === "long" ? (
                  <Tip text={g("dmLegLong").tip} className="dm-legend-item" focusable={false}>
                    <i style={{ background: C_LONG }} /> {data?.legs.find((l) => l.side === "long")?.symbol ?? "Long"}
                  </Tip>
                ) : null}
                {data?.kind !== "single" || data?.legs[0]?.side === "short" ? (
                  <Tip text={g("dmLegShort").tip} className="dm-legend-item" focusable={false}>
                    <i className="dashed" style={{ borderColor: C_SHORT }} /> {data?.legs.find((l) => l.side === "short")?.symbol ?? "Short"}
                  </Tip>
                ) : null}
                {data?.kind !== "single" && (
                  <Tip text={g(botKey).tip} className="dm-legend-item" focusable={false}>
                    <i style={{ background: C_SPREAD }} /> {g(botKey).label}
                    {model?.bottomSmooth ? <span className="muted"> · EMA 3h</span> : null}
                  </Tip>
                )}
              </div>
              <div className="dm-range" role="group" aria-label={t("Time range", "Период")}>
                {(["24h", "3d", "7d", "all"] as RangeKey[]).map((r) => (
                  <button
                    key={r}
                    type="button"
                    className={`btn btn-sm ${range === r ? "tab-active" : ""}`}
                    aria-pressed={range === r}
                    onClick={() => setRange(r)}
                  >
                    {r === "all" ? t("All", "Всё") : lang === "ru" ? r.replace("h", "ч").replace("d", "д") : r}
                  </button>
                ))}
              </div>
            </div>

            {err === "not_found" && (
              <div className="dm-note">
                {t(
                  "This position has just closed or is not tracked by a paper engine — no leg history to show.",
                  "Позиция только что закрылась или не ведётся paper-движком — истории ног нет.",
                )}
              </div>
            )}
            {err && err !== "not_found" && <div className="error-box">{err}</div>}
            {!data && !err && <div className="dm-skeleton">{t("Loading leg history…", "Загружаем историю ног…")}</div>}
            {data && model && <SpreadChart data={data} model={model} />}
            {data && entryUnknown && (
              <div className="dm-note">
                {t(
                  "The entry price of this pair is older than the available candle history, so its result since entry can't be shown honestly. Leg prices below are the latest engine marks.",
                  "Цена входа этой пары старше доступной истории свечей, поэтому честно показать результат с момента входа нельзя. Ниже — последние цены движка по ногам.",
                )}
              </div>
            )}
            {data && !model && !entryUnknown && (
              <div className="dm-note">
                {t("Not enough price points yet — the chart appears after the next hourly tick.", "Пока мало точек — график появится после следующего часового тика.")}
              </div>
            )}

            {data && data.legs.length > 0 && (
              <div className="dm-leg-cards">
                {data.legs.map((l) => {
                  const chg = l.entry_px && l.last_px ? (l.last_px / l.entry_px - 1) * 100 : null;
                  const legPnlSign = chg === null ? 0 : (l.side === "long" ? 1 : -1) * chg;
                  return (
                    <Tip key={`${l.side}-${l.symbol}`} text={g(l.side === "long" ? "dmLegLong" : "dmLegShort").tip} className="dm-leg-card" focusable={false}>
                      <LegChip side={l.side} label={l.symbol} />
                      <span className="muted">{l.venue}</span>
                      <span className="mono">
                        {fmtPx(l.entry_px)} → {fmtPx(l.last_px)}
                      </span>
                      <span className={`mono ${legPnlSign > 0.005 ? "pos" : legPnlSign < -0.005 ? "neg" : "muted"}`}>
                        {chg === null ? "—" : fmtPct(chg, 2)}
                      </span>
                    </Tip>
                  );
                })}
              </div>
            )}

            {data && (
              <div className="dm-foot">
                <span>
                  {g("dmSources").label}
                  <InfoTip text={g("dmSources").tip} />:{" "}
                  {data.sources.length ? data.sources.join(" · ") : "—"}
                </span>
                {data.entry_px_estimated && (
                  <span className="dm-warn">
                    ⓘ{" "}
                    {t(
                      "Entry price estimated from the opening-hour candle (the engine stores no entry mark for this leg).",
                      "Цена входа оценена по свече часа открытия (движок не хранит цену входа для этой ноги).",
                    )}
                  </span>
                )}
                {data.warnings.map((w) => (
                  <span key={w} className="dm-warn">
                    ⚠ {w}
                  </span>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
