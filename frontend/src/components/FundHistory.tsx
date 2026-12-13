import { useState } from "react";
import { ArrowRightIcon } from "@phosphor-icons/react/dist/csr/ArrowRight";
import { fmtUsd } from "../helpers";
import { useLang } from "../i18n";
import type { PaybackHistoryPoint } from "../types";

export function FundHistory({ history, onAnalyze }: {
  history: PaybackHistoryPoint[];
  onAnalyze: () => void;
}) {
  const { t, lang } = useLang();
  const [days, setDays] = useState(0);
  const [cursor, setCursor] = useState<number | null>(null);
  const dates = new Intl.DateTimeFormat(lang, { day: "numeric", month: "short", timeZone: "UTC" });
  const series = history.map(({ date, equity_usd }) => ({ time: Date.parse(date), value: equity_usd }))
    .filter(({ time, value }) => Number.isFinite(time) && Number.isFinite(value))
    .sort((a, b) => a.time - b.time);
  const periods = [[7, t("Week", "Неделя")], [30, t("Month", "Месяц")], [0, t("All time", "Всё время")]] as const;
  const last = series[series.length - 1];
  const points = days ? series.filter(({ time }) => last.time - time < days * 86_400_000) : series;
  const first = points[0];
  const values = points.map((point) => point.value);
  const high = Math.max(...values);
  const low = Math.min(...values);
  const range = high - low || 1;
  const x = (time: number) => 1000 * (time - first.time) / Math.max(1, last.time - first.time);
  const y = (value: number) => 100 - 86 * (value - (low + high) / 2) / range * 2;
  const line = points.map(({ time, value }) => `${x(time)},${y(value)}`).join(" ");
  const selected = points[cursor ?? points.length - 1] ?? last;
  const ticks = points.length >= 5 ? [0, 0.25, 0.5, 0.75, 1] : [0, 1];
  return (
    <section className="fund-history">
      <div className="history-tools">
        <h2>{t("Equity history", "История капитала")}</h2>
        <div role="group" aria-label={t("Period", "Период")}>
          {periods.map(
            ([period, label]) => (
              <button key={period} aria-pressed={period === days}
                onClick={() => { setDays(period); setCursor(null); }}>{label}</button>
            ),
          )}
        </div>
        <button className="history-action" onClick={onAnalyze}>
          {t("Analyze result", "Разобрать результат")} <ArrowRightIcon size={19} />
        </button>
      </div>
      {points.length < 2 ? <p>{t("Waiting for daily history", "Ждём историю по дням")}</p> : (
        <>
          <div className="history-label">
            {t("Daily fund calculations", "Расчёты фонда по дням")}{cursor !== null && <> · {dates.format(selected.time)} · {fmtUsd(selected.value)}</>}
          </div>
          <div className="history-plot">
            <div className="history-scale">
              <span>{fmtUsd(high)}</span><span>{fmtUsd(low)}</span>
            </div>
            <div className="history-data" onPointerLeave={() => setCursor(null)}
              onPointerMove={(event) => {
                const box = event.currentTarget.getBoundingClientRect();
                const pos = 1000 * (event.clientX - box.left) / box.width;
                setCursor(points.reduce((best, point, i) =>
                  Math.abs(x(point.time) - pos) < Math.abs(x(points[best].time) - pos) ? i : best, 0));
              }}>
              <svg viewBox="0 0 1000 200" preserveAspectRatio="none" role="img"
                aria-label={t("Autopilot fund equity trend", "Динамика капитала Автопилот-фонда")}>
                {ticks.map((fraction) => (
                  <line key={fraction} x1={1000 * fraction} x2={1000 * fraction} y1="0" y2="200" stroke="#253347" />
                ))}
                {[0, 50, 100, 150, 200].map((row) =>
                  <line key={row} x1="0" x2="1000" y1={row} y2={row} stroke="#253347" />)}
                <polygon points={`0,200 ${line} 1000,200`} fill="currentColor" fillOpacity=".09" />
                <polyline points={line} fill="none" stroke="currentColor" strokeWidth="2.5" vectorEffect="non-scaling-stroke" />
                <line x1={x(selected.time)} x2={x(selected.time)} y1={y(selected.value)} y2="200" stroke="currentColor" strokeDasharray="4 4" />
              </svg>
              <span className="history-point" aria-hidden="true"
                style={{ left: `${x(selected.time) / 10}%`, top: `${y(selected.value) / 2}%` }} />
              <input type="range" min="0" max={points.length - 1} value={points.indexOf(selected)}
                aria-label={t("Fund calculation", "Расчёт фонда")}
                aria-valuetext={`${dates.format(selected.time)} · ${fmtUsd(selected.value)}`}
                onFocus={() => setCursor(points.indexOf(selected))} onBlur={() => setCursor(null)}
                onChange={(e) => setCursor(e.currentTarget.valueAsNumber)} />
              <div className="history-axis">
                {ticks.map((fraction) => (
                  <span key={fraction}>{dates.format(first.time + Math.round(
                    (last.time - first.time) * fraction / 86_400_000,
                  ) * 86_400_000)}</span>
                ))}
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
