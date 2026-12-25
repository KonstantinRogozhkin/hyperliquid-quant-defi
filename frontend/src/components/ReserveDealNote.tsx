import policy from "../fundPolicy.json";
import type { DealRow } from "../fundDeals";
import type { GlossaryKey } from "../glossary";
import { fmtPriceUsd, fmtUsd } from "../helpers";
import { useLang } from "../i18n";

const NO_BUY = fmtPriceUsd(policy.guards.issuer_no_buy_below);
const STOP = fmtPriceUsd(policy.guards.issuer_stop_below);

const DAY_MS = 86_400_000;

/** What a reserve row is: a Yield Stack lot is a bond, an issuer token or hedged staking, not cash in HLP or lending. */
export function reserveKey(deal: DealRow): GlossaryKey {
  if (deal.strategy_id !== "hyperevm_yield_stack" || deal.symbol.startsWith("Tier-0")) return "dmReserve";
  if (/short hype/i.test(deal.symbol)) return "dmStackHedged";
  return deal.symbol.startsWith("Pendle PT-") ? "dmStackPt" : "dmStackFloating";
}

export function ReserveDealNote({ deal }: { deal: DealRow }) {
  const { lang, t, g } = useLang();
  const key = reserveKey(deal);
  const maturityMs = "maturity_ms" in deal ? deal.maturity_ms : null;
  // A lot keeps the days to maturity rounded to whole ones, so its time is up to half a day off. A PT matures at 00:00 UTC.
  const maturity = maturityMs
    ? new Date(Math.round(maturityMs / DAY_MS) * DAY_MS).toLocaleDateString(lang === "ru" ? "ru-RU" : "en-GB", {
        day: "numeric",
        month: "long",
        year: "numeric",
        timeZone: "UTC",
      })
    : null;
  const exitUsd = fmtUsd(deal.entry_plus_exit_cost_usd);
  return (
    <div className="dm-note">
      <strong>{g(key).label}.</strong> {g(key).tip}
      {key === "dmStackPt" &&
        t(
          ` ${maturity ? `Matures on ${maturity}. ` : ""}Selling it earlier costs about ${exitUsd} for the swap by the fund's estimate, plus the discount at which the market takes the issuer's staked stablecoin. Below ${NO_BUY} per stablecoin the fund buys no more, below ${STOP} twice in a row it sells the lot.`,
          ` ${maturity ? `Погашение: ${maturity} ` : ""}Продажа раньше срока обойдётся примерно в ${exitUsd} за сам обмен по оценке фонда, плюс скидка, с которой рынок берёт застейканный стейблкоин эмитента. Если стейблкоин стоит меньше ${NO_BUY}, фонд не докупает, а ниже ${STOP} дважды подряд продаёт лот.`,
        )}
      {(key === "dmStackFloating" || key === "dmStackHedged") &&
        t(` Leaving it costs about ${exitUsd} by the fund's estimate.`, ` Выход обойдётся примерно в ${exitUsd} по оценке фонда.`)}
    </div>
  );
}
