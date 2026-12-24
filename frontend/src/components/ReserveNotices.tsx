import policy from "../fundPolicy.json";
import { fmtPriceUsd } from "../helpers";
import { useLang } from "../i18n";
import type { PaperRiskWatch, SystemHealthFlags } from "../types";

const NO_BUY = fmtPriceUsd(policy.guards.issuer_no_buy_below);
const STOP = fmtPriceUsd(policy.guards.issuer_stop_below);

/** Why reserve deposits and accrual are paused: one text per reason of `autopilot/reserve_guard.py`. */
export function ReserveGuardNotice({ guard }: { guard: PaperRiskWatch["reserve_guard"] }) {
  const { t } = useLang();
  if (!guard?.blocked) return null;
  const why: Readonly<Record<string, string>> = {
    peg_deviation: t("USDT0/USDC outside tolerance.", "Курс USDT0/USDC вышел за пределы допуска."),
    peg_unavailable: t("No fresh USDT0/USDC rate.", "Нет свежего курса USDT0/USDC."),
    confirm_recovery: t(
      "USDT0/USDC is back within tolerance, waiting for a second quote to confirm it.",
      "Курс USDT0/USDC вернулся в допуск, ждём вторую котировку для подтверждения.",
    ),
    protocol_data_stale: t(
      "The HyperEVM or Yield Stack scan is out of date.",
      "Данные скана HyperEVM или Yield Stack устарели.",
    ),
    // The scan reads the rate every few hours, so this can outlast a minute quote that is already fine.
    protocol_alert: t(
      "The last HyperEVM scan saw USDT0/USDC outside tolerance, waiting for the next scan.",
      "Последний скан HyperEVM показал курс USDT0/USDC вне допуска, ждём следующий скан.",
    ),
  };
  return (
    <div className="warn" role="status">
      {t("New reserve deposits and yield accrual paused.", "Новые вложения в резервы и начисление процентов приостановлены.")}{" "}
      {why[guard.reason] ?? t("Waiting for fresh confirmation.", "Ожидаем подтверждения по свежим данным.")}
    </div>
  );
}

/** The doctor's `YIELD_STACK_ISSUER_PEG` in words; its own English summary with the prices is the tooltip. */
export function IssuerPegNotice({ alerts }: { alerts?: SystemHealthFlags["active_alerts"] | null }) {
  const { t } = useLang();
  const alert = alerts?.find((a) => a.check_id === "YIELD_STACK_ISSUER_PEG");
  if (!alert) return null;
  const broken = alert.status === "CRIT";
  return (
    <div className={broken ? "neg" : "warn"} role="status" title={alert.summary}>
      {broken
        ? t(
            `A stablecoin behind a Yield Stack lot is below ${STOP}. After two such readings in a row the fund sells the lot at the quoted price.`,
            `Стейблкоин под лотом Yield Stack стоит меньше ${STOP}. После двух таких замеров подряд фонд продаёт лот по котировке.`,
          )
        : t(
            `The price of a stablecoin behind a Yield Stack lot is below ${NO_BUY}, unconfirmed or out of date. The fund does not add to that lot.`,
            `Цена стейблкоина под лотом Yield Stack ниже ${NO_BUY}, не подтверждена или устарела. Фонд не докупает такой лот.`,
          )}
    </div>
  );
}

/** Status of a Yield Stack lot marked down together with its issuer's stablecoin. */
export function StablecoinPriceBadge({ price }: { price: number }) {
  const { t } = useLang();
  const px = fmtPriceUsd(price);
  return (
    <span
      className={`badge ${price < policy.guards.issuer_stop_below ? "badge-danger" : "badge-warn"}`}
      title={t(
        "The lot is counted in its issuer's stablecoin, which is worth less than $1, so the lot is marked down with it.",
        "Лот считается в стейблкоине эмитента, а тот стоит дешевле $1, поэтому оценка лота снижена вслед за ним.",
      )}
    >
      {t(`Stablecoin at ${px}`, `Стейблкоин по ${px}`)}
    </span>
  );
}
