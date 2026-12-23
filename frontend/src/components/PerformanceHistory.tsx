import { useEffect, useMemo, useState } from "react";
import { apiJson } from "../apiClient";
import { fmtInt, fmtPct, fx } from "../helpers";
import { useLang } from "../i18n";
import {
  correlationGrid,
  curveId,
  dailyPnl,
  endAtLaunch,
  liveHistory,
  portfolioBeforeLaunch,
  type CurveLike,
  type WeightItem,
} from "../portfolioHistory";
import type { AnalyticsPayload } from "../types";
import { CorrelationTable } from "./CorrelationTable";
import { DailyPnlBars } from "./DailyPnlBars";
import { EquityHistoryChart, shortDay } from "./EquityHistoryChart";

interface Backtest extends CurveLike {
  sharpe: number | null;
  max_drawdown_pct: number;
  /** Day the drawdown limit closed the book for good; the line is flat after it. */
  stopped_on?: string | null;
}

interface BacktestFile {
  coins: number;
  strategies: Record<string, Backtest>;
}

/** Books whose position book depends on the day it was started, so one backtest is one of many possible paths. */
const START_DEPENDENT: ReadonlySet<string> = new Set(["xs_funding_shock_paper", "xs_funding_vr_paper"]);

const ANALYTICS_TTL_MS = 5 * 60_000;
let analyticsCache: { at: number; body: Promise<AnalyticsPayload> } | null = null;

function loadAnalytics(): Promise<AnalyticsPayload> {
  if (analyticsCache && Date.now() - analyticsCache.at < ANALYTICS_TTL_MS) return analyticsCache.body;
  const entry = { at: Date.now(), body: apiJson<AnalyticsPayload>("/api/v1/analytics") };
  entry.body.catch(() => {
    if (analyticsCache === entry) analyticsCache = null;
  });
  analyticsCache = entry;
  return entry.body;
}

type Loaded<V> = { status: "loading" | "failed"; value: null } | { status: "ready"; value: V };

function useLoaded<V>(load: () => Promise<V>, enabled: boolean): Loaded<V> {
  const [state, setState] = useState<Loaded<V>>({ status: "loading", value: null });
  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    load()
      .then((value) => alive && setState({ status: "ready", value }))
      .catch(() => alive && setState({ status: "failed", value: null }));
    return () => {
      alive = false;
    };
  }, [load, enabled]);
  return state;
}

const loadBacktests = () => import("../data/strategyBacktests.json").then((m) => m.default as unknown as BacktestFile);

/** One strategy: engine backtest on past prices, then its paper track record; and net P&L by day. */
export function StrategyHistory({
  strategyId,
  curve,
  capitalUsd,
  withBacktest = true,
}: {
  strategyId: string;
  curve: CurveLike;
  capitalUsd: number | null;
  /** The backtest is net of fees, so it is hidden next to a gross curve. */
  withBacktest?: boolean;
}) {
  const { t, lang } = useLang();
  const file = useLoaded(loadBacktests, true).value;
  const live = useMemo(() => liveHistory(curve), [curve]);
  const id = file ? curveId(strategyId, file.strategies) : null;
  const bt = id && file ? file.strategies[id] : null;
  const before = bt && withBacktest && live.length ? endAtLaunch(bt, live[0]) : [];
  return (
    <>
      <EquityHistoryChart live={live} before={before} beforeLabel={t("Backtest", "Бэктест")} label={t("Net return: backtest and live test", "Чистая доходность: бэктест и реальный тест")} />
      {file && withBacktest && (
        <p className="muted pf-note" data-testid="backtest-note">
          {bt && before.length > 0 ? (
            <>
              {t(
                `Backtest: ${fmtPct(bt.return_pct[bt.return_pct.length - 1])} over ${fmtInt(before.length - 1)} days, drawdown ${fmtPct(bt.max_drawdown_pct, 1, false)}, Sharpe ${fx(bt.sharpe, 1)}. Same code as the live test, on past Hyperliquid prices, after costs. 0% is the live start.`,
                `Бэктест: ${fmtPct(bt.return_pct[bt.return_pct.length - 1])} за ${fmtInt(before.length - 1)} дн, просадка ${fmtPct(bt.max_drawdown_pct, 1, false)}, Шарп ${fx(bt.sharpe, 1)}. Тот же код, что в реальном тесте, на прошлых ценах Hyperliquid, с издержками. 0% — старт реального теста.`,
              )}{" "}
              {t(
                `Only today's ${fmtInt(file.coins)} liquid coins are traded, which flatters the past; a slightly different list moves the result by several points.`,
                `Торгуются только ${fmtInt(file.coins)} ликвидных сегодня монет, это приукрашивает прошлое; чуть другой список сдвигает результат на несколько процентов.`,
              )}{" "}
              {bt.stopped_on && (
                <b>
                  {t(
                    `On ${shortDay(Date.parse(bt.stopped_on), lang)} the 12% drawdown limit stopped the book, the line is flat after that.`,
                    `${shortDay(Date.parse(bt.stopped_on), lang)} книгу остановил лимит просадки 12%, дальше линия плоская.`,
                  )}{" "}
                </b>
              )}
              {id &&
                START_DEPENDENT.has(id) &&
                t(
                  "Started on another day, this book would hold other positions: the backtest is one of many possible paths and does not confirm or refute the live result.",
                  "При другой дате старта у этой книги были бы другие позиции: бэктест показывает один из многих возможных путей и не подтверждает и не опровергает реальный результат.",
                )}
            </>
          ) : (
            t("No backtest for this strategy: only its live test is shown.", "Бэктеста у этой стратегии нет: показан только реальный тест.")
          )}
        </p>
      )}
      <h4 className="pf-subtitle">{t("P&L by day", "PnL по дням")}</h4>
      <DailyPnlBars days={dailyPnl(live, capitalUsd)} />
    </>
  );
}

/** A portfolio's equity: what today's weights would have earned before launch, then its own track record. */
export function PortfolioEquity({ curve, returnPct, weights }: { curve: CurveLike | null; returnPct: number | null; weights: WeightItem[] }) {
  const { t } = useLang();
  const analytics = useLoaded(loadAnalytics, true).value;
  const live = useMemo(() => liveHistory(curve, returnPct), [curve, returnPct]);
  const before = useMemo(() => portfolioBeforeLaunch(weights, analytics, live[0]), [weights, analytics, live]);
  return (
    <>
      <EquityHistoryChart
        live={live}
        before={before?.points}
        beforeLabel={t("Estimate before launch", "Расчёт до запуска")}
        label={t("Portfolio equity curve", "Кривая капитала портфеля")}
      />
      {before && (
        <p className="muted pf-note" data-testid="before-launch-note">
          {t(
            `Left of the marker the portfolio did not exist: this is today's weights times the real demo results of its strategies (${fmtPct(before.coveragePct, 0, false)} of capital, reserves at the average Tier-0 rate). The weights were chosen later, so the estimate flatters it.`,
            `Слева от отметки портфеля ещё не было: это сегодняшние веса × реальные результаты его стратегий на демо-счетах (${fmtPct(before.coveragePct, 0, false)} капитала, резервы по средней ставке Tier-0). Веса выбраны позже, поэтому расчёт приукрашивает результат.`,
          )}
        </p>
      )}
    </>
  );
}

/** Daily P&L and strategy correlations of a portfolio, as two cards. */
export function PortfolioDailyAndCorrelation({
  curve,
  returnPct,
  capitalUsd,
  weights,
}: {
  curve: CurveLike | null;
  returnPct: number | null;
  capitalUsd: number | null | undefined;
  weights: WeightItem[];
}) {
  const { t } = useLang();
  const analytics = useLoaded(loadAnalytics, true);
  const grid = useMemo(() => correlationGrid(weights.map((w) => w.name), analytics.value), [weights, analytics.value]);
  return (
    <>
      <section className="card" data-testid="portfolio-correlation">
        <h3 className="section-title">{t("How the strategies move together", "Взаимная корреляция стратегий")}</h3>
        {analytics.status === "ready" ? (
          <CorrelationTable grid={grid} />
        ) : (
          <div className="muted">
            {analytics.status === "failed" ? t("Correlations are unavailable right now.", "Корреляции сейчас недоступны.") : t("Loading…", "Загрузка…")}
          </div>
        )}
      </section>
      <section className="card" data-testid="portfolio-daily-pnl">
        <h3 className="section-title">{t("P&L by day", "PnL по дням")}</h3>
        <DailyPnlBars days={dailyPnl(liveHistory(curve, returnPct), capitalUsd)} />
      </section>
    </>
  );
}
