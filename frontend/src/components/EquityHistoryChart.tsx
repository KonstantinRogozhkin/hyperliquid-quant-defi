import { useId, useState } from "react";
import { fmtPct, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { HistoryPoint } from "../portfolioHistory";

const W = 600;
const H = 200;
const PAD = 12;
const UP = "#10b981";
const DOWN = "#ef4444";

export function shortDay(ts: number, lang: "en" | "ru"): string {
  return new Date(ts).toLocaleDateString(lang === "ru" ? "ru-RU" : "en-US", { day: "numeric", month: "short", timeZone: "UTC" });
}

/** Return since launch by day. `before` is drawn as a separate, dashed line left of the launch marker. */
export function EquityHistoryChart({
  live,
  before = [],
  beforeLabel,
  label,
  compact = false,
}: {
  live: HistoryPoint[];
  before?: HistoryPoint[];
  beforeLabel?: string;
  label: string;
  compact?: boolean;
}) {
  const { t, lang } = useLang();
  const gradId = useId();
  const [hover, setHover] = useState<number | null>(null);
  if (live.length < 2) {
    return <div className="eq-chart-empty muted">{t("Not enough history for a chart yet.", "Для графика пока мало истории.")}</div>;
  }
  const all = [...before, ...live];
  const start = all[0].ts;
  const span = Math.max(live[live.length - 1].ts - start, 1);
  const min = Math.min(...all.map((p) => p.pct));
  const max = Math.max(...all.map((p) => p.pct));
  const vspan = Math.max(max - min, 1e-6);
  const x = (ts: number) => ((ts - start) / span) * W;
  const y = (v: number) => H - PAD - ((H - PAD * 2) * (v - min)) / vspan;
  // numeric-policy: svg
  const path = (pts: HistoryPoint[]) => pts.map((p, i) => `${i ? "L" : "M"}${x(p.ts).toFixed(1)},${y(p.pct).toFixed(1)}`).join(" ");
  const last = live[live.length - 1];
  const color = last.pct >= 0 ? UP : DOWN;
  const launchX = x(live[0].ts);
  const linePath = path(live);
  const share = (v: number, of: number) => `${(v / of) * 100}%`;
  const active = hover === null ? null : all[hover];
  const activeBefore = hover !== null && hover < before.length;
  const axis = Array.from({ length: compact ? 4 : 6 }, (_, i, a = compact ? 4 : 6) => start + (span * (i + 0.5)) / a);

  return (
    <div className={`eq-chart${compact ? " is-compact" : ""}`} data-testid="equity-history-chart">
      {!compact && (
        <div className="eq-chart-legend">
          {before.length > 0 && (
            <span>
              <i className="is-before" aria-hidden="true" /> {beforeLabel}
            </span>
          )}
          <span>
            <i style={{ borderColor: color }} aria-hidden="true" /> {t("Live test on a demo account", "Реальный тест на демо-счёте")}
          </span>
        </div>
      )}
      <div
        className="eq-chart-plot"
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          if (box.width <= 0) return;
          const ts = start + ((e.clientX - box.left) / box.width) * span;
          let best = 0;
          all.forEach((p, i) => {
            if (Math.abs(p.ts - ts) < Math.abs(all[best].ts - ts)) best = i;
          });
          setHover(best);
        }}
      >
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={label}>
          <defs>
            <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor={color} stopOpacity="0.26" />
              <stop offset="100%" stopColor={color} stopOpacity="0" />
            </linearGradient>
          </defs>
          {before.length > 0 && <rect x="0" y="0" width={launchX} height={H} className="eq-chart-before" />}
          <line x1="0" x2={W} y1={y(0)} y2={y(0)} className="fund-chart-base" />
          <path d={`${linePath} L${W},${H} L${launchX},${H} Z`} fill={`url(#${gradId})`} />
          {before.length > 0 && <path d={path([...before, live[0]])} className="eq-chart-before-line" />}
          <path d={linePath} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
          {before.length > 0 && <line x1={launchX} x2={launchX} y1="0" y2={H} className="eq-chart-launch" />}
          {active && <line x1={x(active.ts)} x2={x(active.ts)} y1="0" y2={H} className="eq-chart-cursor" />}
        </svg>
        <span className="eq-chart-y is-max mono">{fmtPct(max)}</span>
        <span className="eq-chart-y is-min mono">{fmtPct(min)}</span>
        {before.length > 0 && (
          <span className={`eq-chart-launch-label${launchX > W * 0.7 ? " is-left" : ""}`} style={{ left: share(launchX, W) }} data-testid="equity-launch-marker">
            {t("Live test started", "Старт реального теста")} · {shortDay(live[0].ts, lang)}
          </span>
        )}
        <span
          className="fund-chart-dot"
          style={{ left: share(x((active ?? last).ts), W), top: share(y((active ?? last).pct), H), background: activeBefore ? "#94a3b8" : color, color }}
          aria-hidden="true"
        />
        {active && (
          <span className={`eq-chart-tip${x(active.ts) > W / 2 ? " is-left" : ""}`} style={{ left: share(x(active.ts), W) }}>
            <b className={signCls(active.pct)}>{fmtPct(active.pct)}</b> {shortDay(active.ts - 1, lang)}
            {before.length > 0 && <small>{activeBefore ? beforeLabel : t("Live test", "Реальный тест")}</small>}
          </span>
        )}
      </div>
      <div className="fund-chart-axis mono" aria-hidden="true">
        {axis.map((ts) => (
          <span key={ts} style={{ left: share(x(ts), W) }}>
            {shortDay(ts, lang)}
          </span>
        ))}
      </div>
    </div>
  );
}
