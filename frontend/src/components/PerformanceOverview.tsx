import { useEffect, useState } from "react";
import { fmtPct, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { getStrategyGuide } from "../strategyGuides";
import type { AnalyticsCurve, LeaderboardRow } from "../types";
import { MultiSeriesChart } from "./Charts";

function fundHistory(curve: AnalyticsCurve | undefined, drawdown: boolean) {
  const dates: string[] = [];
  const values: number[] = [];
  const base = num(curve?.inception_share) ?? 1;
  let peak = base;
  curve?.net_shares?.forEach((share, i) => {
    if (!curve.dates[i] || !Number.isFinite(share) || base <= 0) return;
    peak = Math.max(peak, share);
    dates.push(curve.dates[i]);
    values.push((share / (drawdown ? peak : base) - 1) * 100);
  });
  return { dates, values };
}

export function PerformanceOverview({ rows, curve, onSelect }: {
  rows: LeaderboardRow[];
  curve?: AnalyticsCurve;
  onSelect: (id: string) => void;
}) {
  const { lang, t } = useLang();
  const [drawdown, setDrawdown] = useState(false);
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    if (!window.matchMedia) return;
    const screen = window.matchMedia("(max-width: 650px)");
    const resize = () => setNarrow(screen.matches);
    resize();
    screen.addEventListener("change", resize);
    return () => screen.removeEventListener("change", resize);
  }, []);
  const fund = rows.find((row) => row.id === "autopilot");
  const strategies = rows.filter((row) => !row.is_benchmark && row.id !== "autopilot");
  const history = fundHistory(curve, drawdown);
  const name = drawdown ? t("Drawdown", "Просадка") : t("Return", "Доходность");
  const week = t("7 days", "7 дней");
  const total = t("Since inception", "Со старта");
  const worst = t("Max drawdown", "Макс. просадка");

  return (
    <div className="stack performance-summary">
      <div className="fund-strip fund-result">
        <div><span>{total}</span><b className={signCls(fund?.net_returns.all_time)}>{fmtPct(fund?.net_returns.all_time)}</b></div>
        <div><span>{week}</span><b className={signCls(fund?.net_returns["7d"])}>{fmtPct(fund?.net_returns["7d"])}</b></div>
        <div><span>{t("Current drawdown", "Текущая просадка")}</span><b>{fmtPct(fund?.current_dd_net_pct, 2, false)}</b></div>
        <div><span>{worst}</span><b>{fmtPct(fund?.max_dd_net_pct, 2, false)}</b></div>
      </div>
      <section className="fund-history">
        <div className="history-tools">
          <h2>{t("Autopilot fund", "Автопилот-фонд")}</h2>
          <div role="group" aria-label={t("Chart metric", "Показатель графика")}>
            <button aria-pressed={!drawdown} onClick={() => setDrawdown(false)}>{t("Return", "Доходность")}</button>
            <button aria-pressed={drawdown} onClick={() => setDrawdown(true)}>{t("Drawdown", "Просадка")}</button>
          </div>
        </div>
        <p className="history-label">{drawdown
          ? t("Daily decline from the previous peak. Summary figures also include intraday moves.", "Снижение от пика по итогам дня. Сводка выше учитывает и колебания внутри дня.")
          : t("Change in share price since launch, after fees.", "Изменение стоимости пая со старта после комиссий.")}</p>
        {history.values.length > 1 ? (
          <MultiSeriesChart dates={history.dates} label={name} width={narrow ? 330 : 760} height={180}
            series={[{ ...history, name, id: "autopilot", color: drawdown ? "#ff8696" : "#72f5ce" }]} />
        ) : <p role="status">{t("Not enough fund history to plot yet.", "Для графика пока мало данных фонда.")}</p>}
      </section>
      <section className="catalog-list">
        <h2>{t("Strategies after fees", "Стратегии после комиссий")}</h2>
        <p>{t("Each strategy has its own start date. Select one to see details.",
          "У каждой стратегии своя дата старта. Выберите строку, чтобы посмотреть подробности.")}</p>
        <div className="catalog-line catalog-labels">
          <span>{t("Strategy", "Стратегия")}</span><span>{week}</span><span>{total}</span><span>{worst}</span>
        </div>
        {strategies.map((row) => (
          <button key={row.id} className="catalog-line catalog-entry" onClick={() => onSelect(row.id)}>
            <span><strong>{getStrategyGuide(row.id)?.title[lang] ?? row.name}</strong></span>
            <span className={signCls(row.net_returns["7d"])}><small className="mobile-label">{week}</small>{fmtPct(row.net_returns["7d"])}</span>
            <span className={signCls(row.net_returns.all_time)}><small className="mobile-label">{total}</small>{fmtPct(row.net_returns.all_time)}</span>
            <span><small className="mobile-label">{worst}</small>{fmtPct(row.max_dd_net_pct, 2, false)}</span>
            <i aria-hidden="true">›</i>
          </button>
        ))}
        {!strategies.length && <p role="status">{t("No strategy results yet.", "Пока нет результатов стратегий.")}</p>}
      </section>
    </div>
  );
}
