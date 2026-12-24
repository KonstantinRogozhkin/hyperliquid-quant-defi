import { useMemo, useState, type MouseEvent as ReactMouseEvent } from "react";
import { fmtBps, fmtDuration, fmtGrouped, fmtPct, fmtUsd, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { CoinCalibration, OlsScatterPoint, PaybackForecastPoint, PaybackHistoryPoint } from "../types";

function svgMouseX(e: ReactMouseEvent<SVGSVGElement>, viewBoxWidth: number): number | null {
  const rect = e.currentTarget.getBoundingClientRect();
  if (!rect || rect.width <= 0) return null;
  return ((e.clientX - rect.left) / rect.width) * viewBoxWidth;
}

export interface SeriesLine {
  id: string;
  name: string;
  color: string;
  values: number[];
  dates?: string[];
}

export function parseDateMs(raw: string): number | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  const iso = /^\d{4}-\d{2}-\d{2}$/.test(trimmed) ? `${trimmed}T00:00:00Z` : trimmed.replace(/ UTC$/, "Z");
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : null;
}

/** Padding of the multi-series plot area inside the SVG viewBox. */
const MS_PL = 48;
const MS_PR = 18;
const MS_PT = 14;
const MS_PB = 26;

interface MultiSeriesGeometry {
  valid: SeriesLine[];
  minVal: number;
  maxVal: number;
  span: number;
  maxLen: number;
  /** Pre-scaled SVG coordinates per valid series (same index as `valid`). */
  xs: number[][];
  ys: number[][];
  polylines: string[];
  zeroY: number | null;
  firstDate: string;
  lastDate: string;
}

/**
 * Everything derived from the series alone (date parsing, scales, polyline strings). Memoized by the
 * chart so mouse moves only redo the cheap nearest-point lookup, not the regex/Date.parse work.
 */
function buildMultiSeriesGeometry(
  series: SeriesLine[],
  dates: string[],
  width: number,
  height: number,
): MultiSeriesGeometry | null {
  const valid = series.filter((s) => s.values.length >= 2);
  if (valid.length === 0) return null;

  const pl = MS_PL;
  const pr = MS_PR;
  const pt = MS_PT;
  const pb = MS_PB;

  const allVals = valid.flatMap((s) => s.values);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const isFlat = Math.abs(rawMax - rawMin) < 1e-6;
  const minVal = isFlat ? rawMin - 1.0 : rawMin;
  const maxVal = isFlat ? rawMax + 1.0 : rawMax;
  const span = Math.max(maxVal - minVal, 1e-4);
  const maxLen = Math.max(...valid.map((s) => s.values.length), 2);

  // Align multi-resolution series (4h strategy ticks vs 1d benchmarks) on true calendar timestamps
  // whenever per-series `dates` are present; fall back to index-based spacing otherwise.
  const parsedSeriesDates = valid.map((s) =>
    s.dates && s.dates.length === s.values.length ? s.dates.map(parseDateMs) : null,
  );
  const canUseTimeAxis = parsedSeriesDates.every(
    (arr) => arr !== null && arr.every((ms): ms is number => ms !== null),
  );
  let minTs = 0;
  let maxTs = 0;
  if (canUseTimeAxis) {
    const allTs = (parsedSeriesDates as number[][]).flat();
    minTs = Math.min(...allTs);
    maxTs = Math.max(...allTs);
  }
  const useTimeAxis = canUseTimeAxis && maxTs > minTs;

  const sx = (i: number, len: number) =>
    pl + ((width - pl - pr) * i) / Math.max(len - 1, 1);
  const sxTime = (ms: number) =>
    pl + ((width - pl - pr) * (ms - minTs)) / Math.max(maxTs - minTs, 1);
  const sy = (v: number) =>
    isFlat ? pt + (height - pt - pb) / 2 : height - pb - ((height - pt - pb) * (v - minVal)) / span;
  const zeroY = minVal <= 0 && maxVal >= 0 ? sy(0) : null;

  const xs: number[][] = [];
  const ys: number[][] = [];
  const polylines: string[] = [];
  for (let sIdx = 0; sIdx < valid.length; sIdx++) {
    const s = valid[sIdx];
    const tsArr = useTimeAxis ? (parsedSeriesDates[sIdx] as number[]) : null;
    const offset = maxLen - s.values.length;
    const sxArr = s.values.map((_, i) => (tsArr ? sxTime(tsArr[i]) : sx(i + offset, maxLen)));
    const syArr = s.values.map((v) => sy(v));
    xs.push(sxArr);
    ys.push(syArr);
    // numeric-policy: svg
    polylines.push(sxArr.map((x, i) => `${x.toFixed(1)},${syArr[i].toFixed(1)}`).join(" "));
  }

  const firstDate = useTimeAxis
    ? new Date(minTs).toISOString().slice(0, 10)
    : (dates[0]?.slice(0, 10) ?? "");
  const lastDate = useTimeAxis
    ? new Date(maxTs).toISOString().slice(0, 10)
    : (dates[dates.length - 1]?.slice(0, 10) ?? "");

  return { valid, minVal, maxVal, span, maxLen, xs, ys, polylines, zeroY, firstDate, lastDate };
}

export function MultiSeriesChart({
  label = "Multi-strategy cumulative performance chart",
  width = 760,
  series,
  dates,
  height = 210,
}: {
  label?: string;
  width?: number;
  series: SeriesLine[];
  dates: string[];
  height?: number;
}) {
  const { t } = useLang();
  const [hoverSvgX, setHoverSvgX] = useState<number | null>(null);
  const geom = useMemo(
    () => buildMultiSeriesGeometry(series, dates, width, height),
    [series, dates, width, height],
  );
  if (geom === null) {
    return (
      <div className="muted">
        {t(
          "Waiting for at least 2 observations across selected strategies...",
          "Ждём минимум 2 наблюдения по выбранным стратегиям...",
        )}
      </div>
    );
  }

  const pl = MS_PL;
  const pr = MS_PR;
  const pt = MS_PT;
  const pb = MS_PB;
  const { valid, maxVal, span, maxLen, xs, ys, polylines, zeroY, firstDate, lastDate } = geom;

  // Resolve nearest observation per series when hovering (scan of pre-scaled x coordinates only)
  const hoverSnapshot = (() => {
    if (hoverSvgX === null) return null;
    const clampedX = Math.min(width - pr, Math.max(pl, hoverSvgX));
    const entries: Array<{ id: string; name: string; color: string; value: number; x: number; y: number; dateLabel: string }> = [];
    for (let sIdx = 0; sIdx < valid.length; sIdx++) {
      const s = valid[sIdx];
      const sxArr = xs[sIdx];
      const offset = maxLen - s.values.length;
      let bestI = 0;
      let bestDist = Infinity;
      let bestX = pl;
      for (let i = 0; i < s.values.length; i++) {
        const px = sxArr[i];
        const d = Math.abs(px - clampedX);
        if (d < bestDist) {
          bestDist = d;
          bestI = i;
          bestX = px;
        }
      }
      const rawDate = s.dates?.[bestI] ?? dates[bestI + offset] ?? "";
      entries.push({
        id: s.id,
        name: s.name,
        color: s.color,
        value: s.values[bestI],
        x: bestX,
        y: ys[sIdx][bestI],
        dateLabel: rawDate ? rawDate.slice(0, 16).replace("T", " ") : `t=${bestI}`,
      });
    }
    if (entries.length === 0) return null;
    const primary = entries.reduce((best, cur) =>
      Math.abs(cur.x - clampedX) < Math.abs(best.x - clampedX) ? cur : best,
    );
    return {
      x: primary.x,
      dateLabel: primary.dateLabel,
      entries: [...entries].sort((a, b) => b.value - a.value),
    };
  })();

  return (
    <div className="chart-interactive-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart-svg chart-svg-hoverable"
        role="img"
        aria-label={label}
        onMouseMove={(e) => setHoverSvgX(svgMouseX(e, width))}
        onMouseLeave={() => setHoverSvgX(null)}
      >
        {(() => {
          const tickDigits = span < 0.04 ? 3 : span < 0.4 ? 2 : 1;
          const zeroEps = 0.5 * Math.pow(10, -tickDigits);
          return [0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
            const y = pt + (height - pt - pb) * frac;
            const rawTick = maxVal - span * frac;
            const v = Math.abs(rawTick) < zeroEps ? 0 : rawTick;
            return (
              <g key={idx}>
                <line x1={pl} y1={y} x2={width - pr} y2={y} stroke="#1e293b" strokeWidth="1" />
                <text x={4} y={y + 3} fill="#94a3b8" fontSize="10" fontFamily="monospace">
                  {fmtPct(v, tickDigits)}
                </text>
              </g>
            );
          });
        })()}
        {zeroY !== null && (
          <line x1={pl} y1={zeroY} x2={width - pr} y2={zeroY} stroke="#475569" strokeDasharray="4 4" strokeWidth="1" />
        )}
        {valid.map((s, sIdx) => {
          return (
            <polyline
              key={s.id}
              points={polylines[sIdx]}
              fill="none"
              stroke={s.color}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          );
        })}
        {hoverSnapshot && (
          <g data-testid="chart-crosshair">
            <line
              x1={hoverSnapshot.x}
              y1={pt}
              x2={hoverSnapshot.x}
              y2={height - pb}
              stroke="#94a3b8"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            {hoverSnapshot.entries.map((entry) => (
              <circle
                key={entry.id}
                cx={entry.x}
                cy={entry.y}
                r="4"
                fill={entry.color}
                stroke="#080c14"
                strokeWidth="1.5"
              />
            ))}
          </g>
        )}
        <text x={pl} y={height - 6} fill="#94a3b8" fontSize="10" fontFamily="monospace">
          {firstDate || `t=0`}
        </text>
        <text x={width - pr} y={height - 6} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
          {lastDate || `t=${maxLen - 1}`}
        </text>
      </svg>
      {hoverSnapshot && (
        <div className="chart-hover-readout" data-testid="chart-hover-readout">
          <span className="chart-hover-date mono">{hoverSnapshot.dateLabel}</span>
          <div className="chart-hover-items">
            {hoverSnapshot.entries.slice(0, 6).map((entry) => (
              <span key={entry.id} className="chart-hover-item mono">
                <span className="chart-hover-dot" style={{ background: entry.color }} aria-hidden="true" />
                <span>{entry.name}:</span>
                <strong className={signCls(entry.value)}>
                  {fmtPct(entry.value)}
                </strong>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Clip the OLS regression line `y = alphaDailyPct + beta * x` to `[-maxAbsX, maxAbsX] × [-maxAbsY, maxAbsY]`
 * using Liang-Barsky parametric intersection so the drawn segment preserves the exact slope `beta`
 * and intercept `(0, alphaDailyPct)` even when steep factor betas exit the top/bottom of the viewport.
 */
export function clipOlsLineToBox(
  alphaDailyPct: number,
  beta: number,
  maxAbsX: number,
  maxAbsY: number,
): { x1: number; y1: number; x2: number; y2: number } | null {
  const x0 = -maxAbsX;
  const dx = 2 * maxAbsX;
  const y0 = alphaDailyPct + beta * x0;
  const dy = beta * dx;

  if (Math.abs(dy) <= 1e-12) {
    if (Math.abs(y0) > maxAbsY) return null;
    return { x1: -maxAbsX, y1: y0, x2: maxAbsX, y2: y0 };
  }

  const t1 = (-maxAbsY - y0) / dy;
  const t2 = (maxAbsY - y0) / dy;
  const tMin = Math.max(0, Math.min(t1, t2));
  const tMax = Math.min(1, Math.max(t1, t2));
  if (tMin > tMax) return null;

  return {
    x1: x0 + tMin * dx,
    y1: y0 + tMin * dy,
    x2: x0 + tMax * dx,
    y2: y0 + tMax * dy,
  };
}

export function OlsScatterChart({
  points,
  beta,
  alphaAnnPct,
  factorName,
  strategyName,
}: {
  points: OlsScatterPoint[];
  beta: number | null;
  alphaAnnPct: number | null;
  factorName: string;
  strategyName: string;
}) {
  const { t } = useLang();
  const validPoints = points.filter(
    (p) => Number.isFinite(p.factor_ret_pct) && Number.isFinite(p.strat_ret_pct),
  );
  if (validPoints.length < 3 || beta === null || !Number.isFinite(beta)) {
    return (
      <div className="muted">
        {t(
          "Need at least 3 overlapping daily returns for OLS regression plot.",
          "Для графика регрессии OLS нужно минимум 3 общих дневных доходности.",
        )}
      </div>
    );
  }

  const width = 420;
  const height = 210;
  const pl = 46;
  const pr = 16;
  const pt = 14;
  const pb = 28;

  const xs = validPoints.map((p) => p.factor_ret_pct);
  const ys = validPoints.map((p) => p.strat_ret_pct);
  const maxAbsX = Math.max(Math.max(...xs.map(Math.abs)), 0.5);
  const maxAbsY = Math.max(Math.max(...ys.map(Math.abs)), 0.25);

  const sx = (x: number) => pl + ((width - pl - pr) * (x + maxAbsX)) / (2 * maxAbsX);
  const sy = (y: number) => height - pb - ((height - pt - pb) * (y + maxAbsY)) / (2 * maxAbsY);

  const alphaDailyPct = (alphaAnnPct ?? 0) / 365;
  const clipped = clipOlsLineToBox(alphaDailyPct, beta, maxAbsX, maxAbsY);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart-svg"
      role="img"
      aria-label={`OLS regression scatter ${strategyName} vs ${factorName}`}
    >
      <line x1={pl} y1={sy(0)} x2={width - pr} y2={sy(0)} stroke="#334155" strokeWidth="1" />
      <line x1={sx(0)} y1={pt} x2={sx(0)} y2={height - pb} stroke="#334155" strokeWidth="1" />
      {clipped && (
        <line
          data-testid="ols-regression-line"
          x1={sx(clipped.x1)}
          y1={sy(clipped.y1)}
          x2={sx(clipped.x2)}
          y2={sy(clipped.y2)}
          stroke="#f59e0b"
          strokeWidth="2"
        />
      )}
      {validPoints.map((p, idx) => (
        <circle key={idx} cx={sx(p.factor_ret_pct)} cy={sy(p.strat_ret_pct)} r="3.2" fill="#38bdf8" fillOpacity="0.8" />
      ))}
      <text x={pl} y={height - 6} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {factorName} {fmtPct(-maxAbsX, 1, false)}
      </text>
      <text x={width - pr} y={height - 6} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {fmtPct(maxAbsX, 1)}
      </text>
      <text x={4} y={pt + 8} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {fmtPct(maxAbsY, 2)}
      </text>
      <text x={4} y={height - pb} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {fmtPct(-maxAbsY, 2, false)}
      </text>
    </svg>
  );
}

export function EquityCurveChart({
  values,
  initialValue = null,
  totalTicks = null,
  stroke = "#10b981",
  height = 130,
}: {
  values: number[];
  initialValue?: number | null;
  totalTicks?: number | null;
  stroke?: string;
  height?: number;
}) {
  const { t, p } = useLang();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (values.length < 2) {
    return <div className="muted">{t("Waiting for at least 2 equity ticks...", "Ждём минимум 2 тика капитала...")}</div>;
  }
  const width = 540;
  const padX = 12;
  const padY = 14;
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const isFlat = Math.abs(maxVal - minVal) < 1e-9;
  const span = Math.max(maxVal - minVal, 1e-6);

  const coords = values.map((v, i) => {
    const x = padX + ((width - 2 * padX) * i) / (values.length - 1);
    const y = isFlat ? height / 2 : height - padY - ((height - 2 * padY) * (v - minVal)) / span;
    return [x, y] as const;
  });

  // numeric-policy: svg
  const polyline = coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const polygon = `${padX},${height - padY} ${polyline} ${width - padX},${height - padY}`;
  const first = values[0];
  const last = values[values.length - 1];
  const validTotalTicks =
    typeof totalTicks === "number" && Number.isFinite(totalTicks) && totalTicks > 0 ? Math.trunc(totalTicks) : null;
  const isTrailingSlice = validTotalTicks !== null && validTotalTicks > values.length;
  const base =
    !isTrailingSlice && typeof initialValue === "number" && Number.isFinite(initialValue) && initialValue > 0
      ? initialValue
      : first;
  const pct = base > 0 ? ((last - base) / base) * 100 : 0;
  const markerCoords = coords.length <= 48 ? coords : [coords[0], coords[coords.length - 1]];
  const tickSummary = isTrailingSlice
    ? `${values.length} / ${validTotalTicks} ${p(validTotalTicks, "tick", "ticks", "тик", "тика", "тиков")}`
    : `${values.length} ${p(values.length, "tick", "ticks", "тик", "тика", "тиков")}`;

  const hoveredPoint = hoverIdx !== null && hoverIdx >= 0 && hoverIdx < values.length ? { idx: hoverIdx, val: values[hoverIdx], coord: coords[hoverIdx] } : null;

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart-svg chart-svg-hoverable"
        role="img"
        aria-label="Equity curve"
        onMouseMove={(e) => {
          const mx = svgMouseX(e, width);
          if (mx === null) return;
          const frac = Math.min(1, Math.max(0, (mx - padX) / Math.max(width - 2 * padX, 1)));
          setHoverIdx(Math.round(frac * (values.length - 1)));
        }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        <polygon points={polygon} fill={stroke} fillOpacity="0.14" />
        <polyline points={polyline} fill="none" stroke={stroke} strokeWidth="2.4" strokeLinecap="round" />
        {markerCoords.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r="3" fill={stroke} />
        ))}
        {hoveredPoint && (
          <g data-testid="equity-hover-marker">
            <line
              x1={hoveredPoint.coord[0]}
              y1={padY}
              x2={hoveredPoint.coord[0]}
              y2={height - padY}
              stroke="#94a3b8"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <circle cx={hoveredPoint.coord[0]} cy={hoveredPoint.coord[1]} r="4.5" fill={stroke} stroke="#080c14" strokeWidth="1.5" />
          </g>
        )}
      </svg>
      <div className="section-header" style={{ marginTop: 6, marginBottom: 0 }}>
        {hoveredPoint ? (
          <span className="section-sub mono" data-testid="equity-hover-readout">
            {t("Tick", "Тик")} #{hoveredPoint.idx + 1} ·{" "}
            <strong style={{ color: "var(--text)" }}>
              {fmtUsd(hoveredPoint.val, 0)}
            </strong>{" "}
            ({fmtPct(base > 0 ? ((hoveredPoint.val - base) / base) * 100 : 0)})
          </span>
        ) : (
          <span className="section-sub mono">
            {t("Min", "Мин")} {fmtUsd(minVal, 0)} · {t("Max", "Макс")} {fmtUsd(maxVal, 0)}
          </span>
        )}
        <span className={`mono ${signCls(pct)}`}>
          {fmtPct(pct)} ({tickSummary})
        </span>
      </div>
    </div>
  );
}

export function KappaCalibrationChart({ cal }: { cal: CoinCalibration }) {
  const { t } = useLang();
  const curve = (cal.depth_curve ?? []).filter(
    (c) =>
      Number.isFinite(c.delta_bps) &&
      Number.isFinite(c.lambda_per_sec) &&
      Number.isFinite(c.fitted_lambda),
  );
  if (curve.length === 0) {
    return <div className="muted">{t("No calibration points yet.", "Точек калибровки пока нет.")}</div>;
  }
  const width = 420;
  const height = 165;
  const pl = 42;
  const pr = 14;
  const pt = 14;
  const pb = 26;
  const maxX = Math.max(...curve.map((c) => c.delta_bps), 1);
  const maxY = Math.max(...curve.flatMap((c) => [c.lambda_per_sec, c.fitted_lambda]), 1e-4);

  const sx = (x: number) => pl + ((width - pl - pr) * x) / maxX;
  const sy = (y: number) => height - pb - ((height - pt - pb) * y) / maxY;
  // numeric-policy: svg
  const fitPts = curve.map((c) => `${sx(c.delta_bps).toFixed(1)},${sy(c.fitted_lambda).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label={`${cal.coin} kappa curve`}>
      <line x1={pl} y1={height - pb} x2={width - pr} y2={height - pb} stroke="#334155" strokeWidth="1" />
      <line x1={pl} y1={pt} x2={pl} y2={height - pb} stroke="#334155" strokeWidth="1" />
      <polyline points={fitPts} fill="none" stroke="#38bdf8" strokeWidth="2.2" />
      {curve.map((c, idx) => (
        <circle key={idx} cx={sx(c.delta_bps)} cy={sy(c.lambda_per_sec)} r="3.6" fill="#10b981" />
      ))}
      <text x={pl} y={height - 6} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        0 bps
      </text>
      <text x={width - pr} y={height - 6} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {fmtBps(maxX, 1)}
      </text>
      <text x={4} y={pt + 8} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {fmtGrouped(maxY, 3)}
      </text>
    </svg>
  );
}

export function PaybackFanChart({
  history,
  forecast,
  startingCapitalUsd,
  etaDays,
  etaDateUtc,
  estExitCostUsd = 0,
  etaTargetDays = null,
}: {
  history: PaybackHistoryPoint[];
  forecast: PaybackForecastPoint[];
  startingCapitalUsd: number;
  etaDays: number | null;
  etaDateUtc: string | null;
  estExitCostUsd?: number;
  etaTargetDays?: number | null;
}) {
  const { t } = useLang();
  const [hoverSvgX, setHoverSvgX] = useState<number | null>(null);
  const histClean = history.filter((p) => Number.isFinite(p.equity_usd) && p.equity_usd > 0);
  const fcClean = forecast.filter(
    (p) =>
      Number.isFinite(p.current_pace_usd) &&
      Number.isFinite(p.target_mode_usd) &&
      Number.isFinite(p.conservative_usd),
  );
  if (histClean.length === 0 || fcClean.length < 2) {
    return (
      <div className="muted">
        {t("Awaiting capital trajectory observations...", "Ожидание точек траектории капитала...")}
      </div>
    );
  }

  const width = 820;
  const height = 240;
  const pl = 70;
  const pr = 22;
  const pt = 18;
  const pb = 30;
  const innerW = width - pl - pr;
  const innerH = height - pt - pb;

  // Split X axis cleanly: 36% realized history (left of Today), 64% forward 30d/90d fan (right of Today)
  const todayX = pl + innerW * 0.36;
  const maxDayOffset = Math.max(...fcClean.map((f) => f.day_offset), 1);

  const allVals = [
    startingCapitalUsd,
    ...histClean.map((h) => h.equity_usd),
    ...fcClean.flatMap((f) => [f.current_pace_usd, f.target_mode_usd, f.conservative_usd]),
  ];
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const pad = Math.max((rawMax - rawMin) * 0.12, startingCapitalUsd * 0.001, 1);
  const minVal = rawMin - pad;
  const maxVal = rawMax + pad;
  const span = Math.max(maxVal - minVal, 1e-6);

  const sy = (v: number) => pt + innerH - ((v - minVal) / span) * innerH;
  const sxHist = (idx: number) =>
    histClean.length <= 1 ? todayX : pl + ((todayX - pl) * idx) / (histClean.length - 1);
  const sxFc = (dayOffset: number) => todayX + ((width - pr - todayX) * dayOffset) / maxDayOffset;

  const startY = sy(startingCapitalUsd);
  // numeric-policy: svg
  const histPolyline = histClean.map((p, i) => `${sxHist(i).toFixed(1)},${sy(p.equity_usd).toFixed(1)}`).join(" ");
  // numeric-policy: svg
  const curPolyline = fcClean.map((p) => `${sxFc(p.day_offset).toFixed(1)},${sy(p.current_pace_usd).toFixed(1)}`).join(" ");
  // numeric-policy: svg
  const tgtPolyline = fcClean.map((p) => `${sxFc(p.day_offset).toFixed(1)},${sy(p.target_mode_usd).toFixed(1)}`).join(" ");
  // numeric-policy: svg
  const consPolyline = fcClean.map((p) => `${sxFc(p.day_offset).toFixed(1)},${sy(p.conservative_usd).toFixed(1)}`).join(" ");

  // Shaded cone between Target Working Mode and Conservative scenario
  const conePolygon = [
    // numeric-policy: svg
    ...fcClean.map((p) => `${sxFc(p.day_offset).toFixed(1)},${sy(p.target_mode_usd).toFixed(1)}`),
    // numeric-policy: svg
    ...[...fcClean].reverse().map((p) => `${sxFc(p.day_offset).toFixed(1)},${sy(p.conservative_usd).toFixed(1)}`),
  ].join(" ");

  const crossPointX =
    etaDays !== null && etaDays > 0 && etaDays <= maxDayOffset ? sxFc(etaDays) : null;
  const crossPointY = Math.min(
    height - pb - 4,
    Math.max(pt + 4, sy(startingCapitalUsd + (Number.isFinite(estExitCostUsd) ? Math.max(0, estExitCostUsd) : 0))),
  );
  const crossFlipLeft = crossPointX !== null && crossPointX > width - pr - 175;
  const targetCrossX =
    crossPointX === null && etaTargetDays !== null && etaTargetDays > 0 && etaTargetDays <= maxDayOffset
      ? sxFc(etaTargetDays)
      : null;
  const targetFlipLeft = targetCrossX !== null && targetCrossX > width - pr - 185;

  const fmtAxisUsd = (val: number) => fmtUsd(val, 0);

  const fanHover = (() => {
    if (hoverSvgX === null) return null;
    const cx = Math.min(width - pr, Math.max(pl, hoverSvgX));
    if (cx <= todayX && histClean.length > 0) {
      let bestI = 0;
      let bestDist = Infinity;
      for (let i = 0; i < histClean.length; i++) {
        const d = Math.abs(sxHist(i) - cx);
        if (d < bestDist) {
          bestDist = d;
          bestI = i;
        }
      }
      const ptObj = histClean[bestI];
      return {
        kind: "history" as const,
        x: sxHist(bestI),
        y: sy(ptObj.equity_usd),
        date: ptObj.date ?? "",
        equity: ptObj.equity_usd,
      };
    }
    let bestF = fcClean[0];
    let bestDist = Infinity;
    for (const f of fcClean) {
      const d = Math.abs(sxFc(f.day_offset) - cx);
      if (d < bestDist) {
        bestDist = d;
        bestF = f;
      }
    }
    return {
      kind: "forecast" as const,
      x: sxFc(bestF.day_offset),
      dayOffset: bestF.day_offset,
      date: bestF.date,
      current: bestF.current_pace_usd,
      target: bestF.target_mode_usd,
      conservative: bestF.conservative_usd,
    };
  })();

  return (
    <div className="chart-interactive-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart-svg chart-svg-hoverable"
        role="img"
        aria-label={t("Capital trajectory and forecast fan chart", "График кривой капитала и веера прогноза")}
        onMouseMove={(e) => setHoverSvgX(svgMouseX(e, width))}
        onMouseLeave={() => setHoverSvgX(null)}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
          const y = pt + innerH * frac;
          const v = maxVal - span * frac;
          return (
            <g key={idx}>
              <line x1={pl} y1={y} x2={width - pr} y2={y} stroke="#1e293b" strokeWidth="1" />
              <text x={pl - 6} y={y + 3} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
                {fmtAxisUsd(v)}
              </text>
            </g>
          );
        })}

        {/* Shaded scenario fan */}
        <polygon points={conePolygon} fill="#38bdf8" fillOpacity="0.08" />

        {/* Horizontal starting-capital breakeven baseline */}
        <line
          x1={pl}
          y1={startY}
          x2={width - pr}
          y2={startY}
          stroke="#94a3b8"
          strokeWidth="1.2"
          strokeDasharray="5 4"
        />
        <text x={pl + 6} y={Math.max(pt + 10, startY - 5)} fill="#cbd5e1" fontSize="10" fontFamily="monospace">
          {t("Start", "Старт")} {fmtAxisUsd(startingCapitalUsd)}
        </text>

        {/* Vertical Today divider */}
        <line x1={todayX} y1={pt} x2={todayX} y2={height - pb} stroke="#475569" strokeWidth="1.2" strokeDasharray="3 3" />
        <text x={todayX} y={pt - 4} textAnchor="middle" fill="#e2e8f0" fontSize="10" fontFamily="monospace">
          {t("Today", "Сегодня")}
        </text>

        {/* Realized equity curve */}
        <polyline points={histPolyline} fill="none" stroke="#e2e8f0" strokeWidth="2.5" strokeLinecap="round" />

        {/* 3 forward scenario rays */}
        <polyline points={tgtPolyline} fill="none" stroke="#10b981" strokeWidth="2.1" strokeDasharray="6 4" />
        <polyline points={curPolyline} fill="none" stroke="#38bdf8" strokeWidth="2.3" strokeDasharray="5 3" />
        <polyline points={consPolyline} fill="none" stroke="#f59e0b" strokeWidth="1.8" strokeDasharray="3 4" />

        {/* Today anchor dot */}
        <circle cx={todayX} cy={sy(histClean[histClean.length - 1].equity_usd)} r="4" fill="#38bdf8" />

        {/* Breakeven crossing callout dot when within forecast horizon */}
        {crossPointX !== null && (
          <g data-testid="payback-breakeven-marker">
            <circle cx={crossPointX} cy={crossPointY} r="5" fill="#10b981" stroke="#080c14" strokeWidth="1.5" />
            <text
              x={crossFlipLeft ? crossPointX - 8 : crossPointX + 8}
              y={Math.max(pt + 12, crossPointY - 7)}
              textAnchor={crossFlipLeft ? "end" : "start"}
              fill="#10b981"
              fontSize="10"
              fontFamily="monospace"
            >
              {t("Breakeven", "Выход в ноль")} ~{fmtDuration(etaDays)}
              {t("d", "д")}
              {etaDateUtc ? ` (${etaDateUtc.slice(5)})` : ""}
            </text>
          </g>
        )}

        {/* Beyond-horizon ETA note or target-mode crossing callout */}
        {crossPointX === null && etaDays !== null && etaDays > maxDayOffset && (
          <text
            x={width - pr - 6}
            y={Math.max(pt + 12, startY - 6)}
            textAnchor="end"
            fill="#f59e0b"
            fontSize="10"
            fontFamily="monospace"
          >
            {t("Breakeven", "Выход в ноль")} ~{fmtDuration(etaDays)}
            {t("d", "д")} (&gt;{maxDayOffset}
            {t("d", "д")})
          </text>
        )}
        {crossPointX === null && etaDays === null && targetCrossX !== null && (
          <g>
            <circle cx={targetCrossX} cy={crossPointY} r="4.2" fill="#10b981" fillOpacity="0.85" stroke="#080c14" strokeWidth="1.2" />
            <text
              x={targetFlipLeft ? targetCrossX - 8 : targetCrossX + 8}
              y={Math.max(pt + 12, crossPointY - 7)}
              textAnchor={targetFlipLeft ? "end" : "start"}
              fill="#10b981"
              fontSize="10"
              fontFamily="monospace"
            >
              {t("Target mode", "В рабочем режиме")} ~{fmtDuration(etaTargetDays)}
              {t("d", "д")}
            </text>
          </g>
        )}

        {fanHover && (
          <g data-testid="fan-crosshair">
            <line
              x1={fanHover.x}
              y1={pt}
              x2={fanHover.x}
              y2={height - pb}
              stroke="#94a3b8"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            {fanHover.kind === "history" ? (
              <circle cx={fanHover.x} cy={fanHover.y} r="4.5" fill="#e2e8f0" stroke="#080c14" strokeWidth="1.5" />
            ) : (
              <>
                <circle cx={fanHover.x} cy={sy(fanHover.target)} r="4" fill="#10b981" stroke="#080c14" strokeWidth="1.5" />
                <circle cx={fanHover.x} cy={sy(fanHover.current)} r="4" fill="#38bdf8" stroke="#080c14" strokeWidth="1.5" />
                <circle cx={fanHover.x} cy={sy(fanHover.conservative)} r="3.5" fill="#f59e0b" stroke="#080c14" strokeWidth="1.5" />
              </>
            )}
          </g>
        )}

        {/* X axis labels */}
        {histClean.length > 1 && (
          <text x={pl} y={height - 8} fill="#94a3b8" fontSize="10" fontFamily="monospace">
            {histClean[0].date}
          </text>
        )}
        <text x={todayX} y={height - 8} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">
          {histClean[histClean.length - 1].date}
        </text>
        <text x={width - pr} y={height - 8} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
          +{maxDayOffset}
          {t("d", "д")} ({fcClean[fcClean.length - 1].date})
        </text>
      </svg>

      {fanHover && (
        <div className="chart-hover-readout" data-testid="fan-hover-readout">
          {fanHover.kind === "history" ? (
            <>
              <span className="chart-hover-date mono">{fanHover.date || t("Fact", "Факт")}</span>
              <div className="chart-hover-items mono">
                <span className="chart-hover-item">
                  {t("Realized Equity:", "Факт капитала:")}{" "}
                  <strong>{fmtAxisUsd(fanHover.equity)}</strong> (
                  {fanHover.equity >= startingCapitalUsd ? "+" : ""}
                  {fmtAxisUsd(fanHover.equity - startingCapitalUsd)})
                </span>
              </div>
            </>
          ) : (
            <>
              <span className="chart-hover-date mono">
                +{fanHover.dayOffset}
                {t("d", "д")} · {fanHover.date}
              </span>
              <div className="chart-hover-items mono">
                <span className="chart-hover-item" style={{ color: "#10b981" }}>
                  {t("Target", "Рабочий")}: <strong>{fmtAxisUsd(fanHover.target)}</strong>
                </span>
                <span className="chart-hover-item" style={{ color: "#38bdf8" }}>
                  {t("Current", "Текущий")}: <strong>{fmtAxisUsd(fanHover.current)}</strong>
                </span>
                <span className="chart-hover-item" style={{ color: "#f59e0b" }}>
                  {t("Conservative", "Осторожный")}: <strong>{fmtAxisUsd(fanHover.conservative)}</strong>
                </span>
              </div>
            </>
          )}
        </div>
      )}

      <div className="filter-row" style={{ marginTop: 8, fontSize: 12 }}>
        <span className="mono" style={{ color: "#e2e8f0" }}>
          ━━ {t("Realized Fact", "Факт")}
        </span>
        <span className="mono" style={{ color: "#38bdf8" }}>
          ╌╌ {t("Current Pace", "Текущий темп")}
        </span>
        <span className="mono" style={{ color: "#10b981" }}>
          ╌╌ {t("Target Working Mode", "Рабочий режим")}
        </span>
        <span className="mono" style={{ color: "#f59e0b" }}>
          ·· {t("Conservative (½ rates + rotation)", "Осторожный (½ ставок + ротация)")}
        </span>
      </div>
    </div>
  );
}
