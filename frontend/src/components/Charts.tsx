import { useLang } from "../i18n";
import type { CoinCalibration, OlsScatterPoint } from "../types";

export interface SeriesLine {
  id: string;
  name: string;
  color: string;
  values: number[];
  dates?: string[];
}

function parseDateMs(raw: string): number | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  const iso = /^\d{4}-\d{2}-\d{2}$/.test(trimmed) ? `${trimmed}T00:00:00Z` : trimmed.replace(/ UTC$/, "Z");
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : null;
}

export function MultiSeriesChart({
  series,
  dates,
  height = 210,
}: {
  series: SeriesLine[];
  dates: string[];
  height?: number;
}) {
  const { t } = useLang();
  const valid = series.filter((s) => s.values.length >= 2);
  if (valid.length === 0) {
    return (
      <div className="muted">
        {t(
          "Waiting for at least 2 observations across selected strategies...",
          "Ждём минимум 2 наблюдения по выбранным стратегиям...",
        )}
      </div>
    );
  }

  const width = 760;
  const pl = 48;
  const pr = 18;
  const pt = 14;
  const pb = 26;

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

  const firstDate = useTimeAxis
    ? new Date(minTs).toISOString().slice(0, 10)
    : (dates[0]?.slice(0, 10) ?? "");
  const lastDate = useTimeAxis
    ? new Date(maxTs).toISOString().slice(0, 10)
    : (dates[dates.length - 1]?.slice(0, 10) ?? "");

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="chart-svg"
        role="img"
        aria-label="Multi-strategy cumulative performance chart"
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
                  {v >= 0 ? `+${v.toFixed(tickDigits)}%` : `${v.toFixed(tickDigits)}%`}
                </text>
              </g>
            );
          });
        })()}
        {zeroY !== null && (
          <line x1={pl} y1={zeroY} x2={width - pr} y2={zeroY} stroke="#475569" strokeDasharray="4 4" strokeWidth="1" />
        )}
        {valid.map((s, sIdx) => {
          const tsArr = useTimeAxis ? (parsedSeriesDates[sIdx] as number[]) : null;
          const offset = maxLen - s.values.length;
          const pts = s.values
            .map((v, i) => {
              const xCoord = tsArr ? sxTime(tsArr[i]) : sx(i + offset, maxLen);
              return `${xCoord.toFixed(1)},${sy(v).toFixed(1)}`;
            })
            .join(" ");
          return (
            <polyline
              key={s.id}
              points={pts}
              fill="none"
              stroke={s.color}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          );
        })}
        <text x={pl} y={height - 6} fill="#94a3b8" fontSize="10" fontFamily="monospace">
          {firstDate || `t=0`}
        </text>
        <text x={width - pr} y={height - 6} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
          {lastDate || `t=${maxLen - 1}`}
        </text>
      </svg>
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
        {factorName} -{maxAbsX.toFixed(1)}%
      </text>
      <text x={width - pr} y={height - 6} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
        +{maxAbsX.toFixed(1)}%
      </text>
      <text x={4} y={pt + 8} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        +{maxAbsY.toFixed(2)}%
      </text>
      <text x={4} y={height - pb} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        -{maxAbsY.toFixed(2)}%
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

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Equity curve">
        <polygon points={polygon} fill={stroke} fillOpacity="0.14" />
        <polyline points={polyline} fill="none" stroke={stroke} strokeWidth="2.4" strokeLinecap="round" />
        {markerCoords.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r="3" fill={stroke} />
        ))}
      </svg>
      <div className="section-header" style={{ marginTop: 6, marginBottom: 0 }}>
        <span className="section-sub mono">
          {t("Min", "Мин")} ${minVal.toLocaleString("en-US", { maximumFractionDigits: 2 })} · {t("Max", "Макс")} $
          {maxVal.toLocaleString("en-US", { maximumFractionDigits: 2 })}
        </span>
        {(() => {
          const normPct = Math.abs(pct) < 0.0005 ? 0 : pct;
          return (
            <span className={`mono ${normPct > 0 ? "pos" : normPct < 0 ? "neg" : ""}`}>
              {normPct >= 0 ? "+" : ""}
              {normPct.toFixed(3)}% ({tickSummary})
            </span>
          );
        })()}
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
        {maxX.toFixed(1)} bps
      </text>
      <text x={4} y={pt + 8} fill="#94a3b8" fontSize="10" fontFamily="monospace">
        {maxY.toFixed(3)}
      </text>
    </svg>
  );
}
