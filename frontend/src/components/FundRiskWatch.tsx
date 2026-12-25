import { CheckCircleIcon } from "@phosphor-icons/react/dist/csr/CheckCircle";
import { useEffect, useState } from "react";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { isRiskWatchUsable, riskWatchExpiryMs, type RiskWatchedFund } from "../riskWatch";
import type { AutopilotTickPoint, PaperRiskWatch, SystemHealthFlags } from "../types";
import { MiniSpark, TrendDelta, tickSeries } from "./HomeVisuals";
import { IssuerPegNotice, ReserveGuardNotice } from "./ReserveNotices";

const DAY = 86_400_000;

/** Re-exported for existing callers; the freshness rules live in the light `riskWatch` module. */
export { isRiskWatchUsable, riskWatchExpiryMs };

type WatchedFund = RiskWatchedFund & { starting_capital_usd?: number | null };

/**
 * Share of the active loss allowance still available: the remaining buffer against the full size of the limit
 * it runs to. A watch without that size falls back to the buffer plus the loss since the day's opening.
 */
export function lossBudgetLeft(watch: PaperRiskWatch): number | null {
  const buffer = num(watch.next_loss_buffer_usd);
  const est = num(watch.estimated_net_usd);
  if (buffer === null || est === null || buffer < 0) return null;
  const lostToday = Math.max(0, (num(watch.budget.opening_net_usd) ?? est) - est);
  const total = num(watch.next_loss_allowance_usd) ?? buffer + lostToday;
  return total > 0 ? Math.min(1, buffer / total) : 0;
}

/** Share of the loss allowance below which the fund is flagged as near its next risk limit. */
export const NEAR_LIMIT_SHARE = 0.25;

export function FundRiskWatch({ fund, watch, sleeveName, ticks, alerts }: {
  ticks?: AutopilotTickPoint[] | null;
  alerts?: SystemHealthFlags["active_alerts"] | null;
  fund: WatchedFund;
  watch?: PaperRiskWatch | null;
  sleeveName: (key: string) => string;
}) {
  const { t } = useLang();
  const [, refresh] = useState(0);
  // Expire a displayed estimate even if automatic data refresh has been paused.
  useEffect(() => {
    if (!watch || !isRiskWatchUsable(watch, fund, Date.now())) return;
    const timer = window.setTimeout(() => refresh((n) => n + 1), Math.max(0, riskWatchExpiryMs(watch) - Date.now()));
    return () => window.clearTimeout(timer);
  }, [watch, fund]);

  if (!watch && !fund.last_tick_ms) return null;
  if (!watch || !isRiskWatchUsable(watch, fund, Date.now())) {
    return (
      <div className="card fund-watch warn" role="status">
        {t("Demo fund · Waiting for a fresh risk check", "Демофонд · Ждём свежую оценку риска")}
        <IssuerPegNotice alerts={alerts} />
      </div>
    );
  }

  const { mode, daily_pnl_usd: pnl } = watch.budget;
  const received = num(watch.quotes_received);
  const required = num(watch.quotes_required);
  const complete = required !== null && received === required && required >= 0 && !watch.missing_books?.length;
  const defensive = mode === "defensive";
  const status = defensive ? t("Defensive mode", "Защитный режим")
    : mode === "freeze" ? t("Risk increases frozen", "Наращивание риска остановлено")
    : t("Normal mode", "Штатный режим");
  const moves = Object.entries(watch.since_tick_usd ?? {})
    .filter(([, value]) => num(value) !== null)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const utc = (ts: number) => new Date(ts).toISOString().slice(11, 16) + " UTC";
  const limit = (
    <>
      <span>{defensive ? t("Drawdown from peak", "Просадка от пика")
            : mode === "freeze" ? t("To defensive mode", "До защитного режима")
            : t("To next risk limit", "До ограничения риска")}</span>
      <b>{defensive ? fmtPct(watch.budget.drawdown_pct, 2, false)
            : complete ? fmtUsd(watch.next_loss_buffer_usd) : "—"}</b>
    </>
  );
  const healthy = mode === "normal" && complete && !watch.urgent && !watch.reserve_guard?.blocked;
  const opening = num(watch.budget.opening_net_usd);
  const dayPct = opening !== null && opening > 0 ? (pnl / opening) * 100 : null;
  const start = num(fund.starting_capital_usd);
  const sinceStartPct = start !== null && start > 0 ? ((watch.estimated_net_usd - start) / start) * 100 : null;
  const dayStart = watch.budget.day_utc * DAY;
  const fundTicks = tickSeries(ticks).filter((p) => p.ts <= watch.ts_ms);
  const daySeries = opening === null ? [] : [
    0,
    ...fundTicks.filter((p) => p.ts >= dayStart).map((p) => p.value - opening),
    pnl,
  ];
  const equitySeries = [
    ...fundTicks.filter((p) => p.ts >= watch.ts_ms - DAY).map((p) => p.value),
    watch.estimated_net_usd,
  ];
  const budgetLeft = lossBudgetLeft(watch);
  // A thin remaining buffer outranks an otherwise healthy state: never label it "Safe".
  const nearLimit = budgetLeft !== null && budgetLeft < NEAR_LIMIT_SHARE;
  return (
    <section className="card fund-watch" data-testid="fund-risk-watch">
      <div className="fund-watch-heading">
        <strong>{t("Demo fund — Intraday risk", "Демофонд — Риск за день")}</strong>
        <span className={`badge ${mode === "normal" && complete && !watch.urgent ? "badge-ok" : "badge-warn"}`}>
          {status}
        </span>
        {watch.urgent && <span className="warn">{t("Recalculation requested", "Запрошен пересчёт")}</span>}
        <span className="muted">{utc(watch.ts_ms)}</span>
      </div>
      <div className="fund-watch-values">
        <div className="fund-tile">
          <span>{t("Today’s P&L — estimate", "За сегодня — оценка")}</span>
          <div className="fund-tile-row">
            <b className={signCls(pnl)}>{fmtSignedUsd(pnl)}</b>
            <TrendDelta pct={dayPct} title={t("Versus the UTC day opening", "От начала дня UTC")} />
            <MiniSpark values={daySeries} label={t("Today’s P&L trend", "Динамика результата за сегодня")} />
          </div>
        </div>
        <div className="fund-tile">
          <span>{t("Estimated equity", "Оценка капитала")}</span>
          <div className="fund-tile-row">
            <b>{fmtUsd(watch.estimated_net_usd)}</b>
            <TrendDelta pct={sinceStartPct} title={t("Since launch", "С запуска")} />
            <MiniSpark values={equitySeries} label={t("Fund equity, last 24h", "Капитал фонда за 24 часа")} />
          </div>
        </div>
        <div className="fund-tile fund-tile-limit">
          {limit}
          {!defensive && complete && (
            <span className={`fund-tile-flag ${nearLimit ? "neg" : healthy ? "pos" : "warn"}`}>
              <i aria-hidden="true" />
              {nearLimit ? t("Near the limit", "Близко к лимиту")
                : healthy ? t("Safe", "Безопасно")
                : t("Watch", "Под наблюдением")}
            </span>
          )}
          {budgetLeft !== null && !defensive && complete && (
            <div
              className="fund-tile-meter"
              role="meter"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(budgetLeft * 100)}
              aria-label={t("Loss allowance left today", "Остаток допустимого убытка на сегодня")}
              title={t("Loss allowance left today", "Остаток допустимого убытка на сегодня")}
            >
              <span
                className={nearLimit ? "is-low" : budgetLeft < 0.5 ? "is-mid" : ""}
                style={{ width: `${Math.max(2, budgetLeft * 100)}%` }}
              />
            </div>
          )}
        </div>
        <div className="fund-tile">
          <span>{t("Fresh quotes — baskets & CTA", "Свежие цены — корзины и CTA")}</span>
          <div className="fund-tile-row">
            <b className={complete ? "" : "warn"}>
              {received === null || required === null ? "—" : `${fmtInt(received)} / ${fmtInt(required)}`}
            </b>
            <span className={`fund-tile-sync ${complete ? "pos" : "warn"}`}>
              {complete && <CheckCircleIcon size={18} weight="fill" aria-hidden="true" />}
              {complete ? t("In sync", "Синхронизировано") : t("Incomplete", "Неполные")}
            </span>
          </div>
        </div>
      </div>
      <ReserveGuardNotice guard={watch.reserve_guard} />
      <IssuerPegNotice alerts={alerts} />
      {!complete && (
        <div className="warn" role="status">
          {t("Incomplete data. Estimates may use previous prices or balances.",
            "Данные неполные. В оценке могут использоваться прежние цены или остатки.")}
        </div>
      )}
      <details>
        <summary>{t("Strategy changes since", "Вклад стратегий с расчёта в")} <small>{utc(watch.base_tick_ms)}</small></summary>
        <p className="muted">{t(
          "Daily P&L uses the last close before midnight UTC. These changes cover only the period since the fund update. Risk restrictions stay in effect until at least midnight UTC.",
          "Результат за день считаем от последнего расчёта до полуночи UTC. Ниже показаны только изменения после последнего расчёта фонда. Ограничения риска сохраняются как минимум до полуночи UTC.",
        )}</p>
        {moves.map(([key, value]) => (
          <div className="fund-watch-move" key={key}>
            <span>{sleeveName(key)}</span>
            <b className={signCls(value)}>{fmtSignedUsd(value)}</b>
          </div>
        ))}
      </details>
    </section>
  );
}
