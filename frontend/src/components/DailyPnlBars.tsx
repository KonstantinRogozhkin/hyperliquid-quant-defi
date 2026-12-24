import { useMemo } from "react";
import { fmtPct, fmtSignedUsd, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { DailyPnl } from "../portfolioHistory";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import { shortDay } from "./EquityHistoryChart";
import { GlossarySortTh } from "./SortTh";

const DAYS_SHOWN = 60;
const MAX_BAR_PX = 56;

const DAY_SORT_SPEC: Record<string, ColumnAccessor<DailyPnl>> = {
  day: { value: (d) => d.date, defaultDir: "desc" },
  pnl: (d) => d.usd,
  return: (d) => d.pct,
};

/** Net P&L of each UTC day as bars around zero, with the same figures in a table for reading and copying. */
export function DailyPnlBars({ days }: { days: DailyPnl[] }) {
  const { t, lang } = useLang();
  const shown = useMemo(() => days.slice(-DAYS_SHOWN), [days]);
  const reversed = useMemo(() => [...shown].reverse(), [shown]);
  const sort = useColumnSort(reversed, DAY_SORT_SPEC, { lang });
  if (days.length === 0) return <div className="muted">{t("No full days yet.", "Полных дней пока нет.")}</div>;
  const peak = Math.max(...shown.map((d) => Math.abs(d.usd)), 1e-9);
  const best = shown.reduce((a, b) => (b.usd > a.usd ? b : a));
  const worst = shown.reduce((a, b) => (b.usd < a.usd ? b : a));
  // A few days make a short chart rather than a few very wide bars.
  const width = { maxWidth: `${shown.length * MAX_BAR_PX}px` };
  const day = (date: string) => shortDay(Date.parse(`${date}T00:00:00Z`), lang);
  return (
    <div className="pnl-days" data-testid="daily-pnl">
      <div className="pnl-days-facts">
        <span>
          {t("Best day", "Лучший день")}: <b className={signCls(best.usd)}>{fmtSignedUsd(best.usd)}</b> · {day(best.date)}
        </span>
        <span>
          {t("Worst day", "Худший день")}: <b className={signCls(worst.usd)}>{fmtSignedUsd(worst.usd)}</b> · {day(worst.date)}
        </span>
      </div>
      <div className="pnl-days-bars" style={width} role="img" aria-label={t("Net P&L by day", "Чистый PnL по дням")}>
        {shown.map((d) => (
          <span key={d.date} className="pnl-day" title={`${day(d.date)}: ${fmtSignedUsd(d.usd)} (${fmtPct(d.pct)})`}>
            <i className={d.usd >= 0 ? "is-up" : "is-down"} style={{ height: `${(Math.abs(d.usd) / peak) * 50}%` }} />
          </span>
        ))}
      </div>
      <div className="pnl-days-axis mono" style={width} aria-hidden="true">
        <span>{day(shown[0].date)}</span>
        {shown.length > 1 && <span>{day(shown[shown.length - 1].date)}</span>}
      </div>
      <details>
        <summary>{t("Figures by day", "Цифры по дням")}</summary>
        <table className="pf-table">
          <thead>
            <tr>
              <GlossarySortTh label={t("Day, UTC", "День, UTC")} {...sort.thProps("day")} />
              <GlossarySortTh label="PnL" {...sort.thProps("pnl", true)} />
              <GlossarySortTh label={t("Return", "Доходность")} {...sort.thProps("return", true)} />
            </tr>
          </thead>
          <tbody>
            {sort.sorted.map((d) => (
              <tr key={d.date}>
                <td>{day(d.date)}</td>
                <td className={`num ${signCls(d.usd)}`}>{fmtSignedUsd(d.usd)}</td>
                <td className={`num ${signCls(d.pct)}`}>{fmtPct(d.pct)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
