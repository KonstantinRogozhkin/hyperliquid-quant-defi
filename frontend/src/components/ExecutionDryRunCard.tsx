import { fmtBps, fmtInt, fmtPct, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { DryRunShare, ExecutionDryRun } from "../types";

/** Below this many checks the share of maker fills is known only to about ±15 points. */
const ENOUGH_CHECKS = 40;

type T = (en: string, ru: string) => string;

function haltText(reason: string, t: T): string {
  switch (reason) {
    case "stop_file":
      return t("stopped by hand", "остановлена вручную");
    case "global_circuit_breaker":
      return t("the desk-wide protection tripped", "сработала общая защита");
    case "max_drawdown":
      return t("the drawdown limit was reached", "достигнут лимит просадки");
    case "venue_margin":
      return t("one venue lost half of its deposit", "на одной бирже потеряна половина залога");
    case "unhedged_leg":
      return t("one leg was left without a hedge", "одна нога осталась без хеджа");
    default:
      return t("reason not recorded", "причина не записана");
  }
}

function share(row: DryRunShare): string {
  return fmtPct(row.share_pct, 0, false);
}

function Sample({ row }: { row: DryRunShare }) {
  const { t } = useLang();
  const base = `${fmtInt(row.hits)} ${t("of", "из")} ${fmtInt(row.n)}`;
  if (!row.interval_95_pct) return <small>{base}</small>;
  const [low, high] = row.interval_95_pct;
  return (
    <small>
      {base}, <span className="sp-nowrap">{t("likely", "вероятно")} {fmtPct(low, 0, false)}–{fmtPct(high, 0, false)}</span>
    </small>
  );
}

/** How the strategy's paper orders would have filled at real size. The module behind it cannot send orders. */
export function ExecutionDryRunCard({ run }: { run: ExecutionDryRun | null | undefined }) {
  const { t, lang } = useLang();
  if (!run) return null;
  const lastRun = run.last_tick_ms > 0
    ? new Intl.DateTimeFormat(lang === "ru" ? "ru-RU" : "en-GB", {
      timeZone: "UTC", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
    }).format(run.last_tick_ms)
    : null;
  return (
    <section className="sp-card sp-dry-run" data-testid="execution-dry-run">
      <div>
        <h3 className="sp-card-title">{t("Execution check on live order books", "Проверка исполнения на живых стаканах")}</h3>
        <p className="sp-card-sub">
          {t(
            "Repeats this strategy's Hyperliquid + Bybit pairs at $150 per leg and watches whether limit orders would have filled. No orders are sent.",
            "Повторяет пары этой стратегии на Hyperliquid и Bybit по $150 на ногу и следит, исполнились бы лимитные ордера. Сами ордера не отправляются.",
          )}
        </p>
      </div>
      {run.halted && (
        <p className="sp-text"><em className="sp-warn-chip">{t("Check stopped", "Проверка остановлена")}</em> {haltText(run.halt_reason, t)}</p>
      )}
      {run.sessions === 0 ? (
        <div className="sp-empty">
          {t(
            "No checks yet: waiting for the strategy to open a pair on Bybit.",
            "Проверок ещё не было: ждём, когда стратегия откроет пару на Bybit.",
          )}
        </div>
      ) : (
        <>
          <div className="sp-kpis">
            <div className="sp-kpi">
              <span>{t("Both legs filled by limit orders", "Обе ноги лимитным ордером")}</span>
              <b>{share(run.both_legs_maker)}</b>
              <Sample row={run.both_legs_maker} />
            </div>
            <div className="sp-kpi">
              <span>{t("Missed entries", "Пропущенные входы")}</span>
              <b>{share(run.opens_missed)}</b>
              <Sample row={run.opens_missed} />
            </div>
            <div className="sp-kpi">
              <span>{t("Cost per entry or exit", "Издержки входа или выхода")}</span>
              <b>{fmtBps(run.mean_cost_bps)}</b>
              <small>
                {t("paper model", "в бумажной модели")} {fmtBps(run.mean_paper_cost_bps)}
                {run.mean_cost_minus_paper_bps !== null && (
                  <> (<span className={signCls(-run.mean_cost_minus_paper_bps, 1)}>{fmtBps(run.mean_cost_minus_paper_bps, 1, true)}</span>)</>
                )}
              </small>
            </div>
            <div className="sp-kpi">
              <span>{t("Pairs opened", "Открыто пар")}</span>
              <b>{fmtInt(run.pairs_opened)}</b>
              <small>{t("closed", "закрыто")} {fmtInt(run.pairs_closed)}, {t("open now", "сейчас в работе")} {fmtInt(run.open_pairs)}</small>
            </div>
          </div>
          <p className="sp-note">
            {t("Filled by limit order: Hyperliquid", "Исполнено лимитным ордером: Hyperliquid")} {share(run.maker_share_by_venue.hyperliquid)}, Bybit{" "}
            {share(run.maker_share_by_venue.bybit)}.{" "}
            {t(
              "An order counts only when the market went through its price, so the real share may be higher.",
              "Ордер засчитан, только если рынок прошёл через его цену, поэтому настоящая доля может быть выше.",
            )}{" "}
            {run.sessions < ENOUGH_CHECKS && t(
              `Too little data for conclusions: ${run.sessions} checks out of the ${ENOUGH_CHECKS} needed.`,
              `Для выводов данных мало: проверок ${run.sessions} из нужных ${ENOUGH_CHECKS}.`,
            )}
          </p>
        </>
      )}
      {lastRun && <p className="sp-note">{t("Last run", "Последний запуск")}: {lastRun} UTC</p>}
    </section>
  );
}
