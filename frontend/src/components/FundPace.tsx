import { fmtPct, fmtSignedUsd, fmtUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { PaybackStrategyRow } from "../types";

const GOAL_APR = 20;

export function FundGoal({ row }: { row: PaybackStrategyRow }) {
  const { t } = useLang();
  const equity = num(row.net_equity_usd);
  const observed = num(row.observed_net_pnl_per_day_usd);
  if (equity == null || equity <= 0) return null;
  const daily = (equity * GOAL_APR) / 36_500;
  const day = t("d", "д");
  return (
    <span data-testid="fund-goal">
      {t("Demo fund target", "Цель демофонда")} {fmtPct(GOAL_APR, 0, false)} APR · {fmtUsd(daily)}/{day}
      {observed != null && (
        <> · {t("Average since start", "В среднем с запуска")} {fmtSignedUsd(observed)}/{day}
          {" · "}{observed >= daily ? t("Above target", "Сверх цели") : t("Shortfall", "Не хватает")}{" "}
          {fmtUsd(Math.abs(daily - observed))}/{day}</>
      )}
    </span>
  );
}

export function FundPace({ row }: { row?: PaybackStrategyRow | null }) {
  const { t } = useLang();
  const observed = row?.observed_net_pnl_per_day_usd;
  const day = t("d", "д");
  return (
    <>
      <div className="kpi-label">{t("Average net P&L since start", "Средний результат с запуска")}</div>
      <div className={`kpi-value ${signCls(observed)}`}>
        {observed == null ? "—" : `${fmtSignedUsd(observed)}/${day}`}
      </div>
      <div className="kpi-sub">
        {t("Estimated net carry", "Прогноз чистого кэрри")}{" "}
        {row ? `${fmtSignedUsd(row.net_carry_per_day_usd)}/${day} · ${fmtPct(row.current_net_apr_pct, 1)} APR` : "—"}
      </div>
      {row?.observed_net_apr_pct != null && (
        <div className="kpi-sub">{t("Since start, annualized", "С запуска в годовом выражении")} {fmtPct(row.observed_net_apr_pct)}</div>
      )}
      {row?.spot_net_carry_per_day_usd != null && row.spot_net_carry_per_day_usd !== row.net_carry_per_day_usd && (
        <div className="kpi-sub">
          {t("At spot rates", "По текущим ставкам")} {fmtSignedUsd(row.spot_net_carry_per_day_usd)}/{day}
        </div>
      )}
      {row?.largest_cex_dex_coin && row.net_carry_without_top_cex_dex_per_day_usd != null && (
        <div className="kpi-sub">
          {t("Estimate excluding", "Прогноз без")} {row.largest_cex_dex_coin} (CEX×DEX){" "}
          {fmtSignedUsd(row.net_carry_without_top_cex_dex_per_day_usd)}/{day}
        </div>
      )}
      {row?.strategy_id === "autopilot" && <div className="kpi-sub"><FundGoal row={row} /></div>}
      {row?.reference_tier0_apr_pct != null && (
        <div className="kpi-sub">{t("Current Tier-0 rate", "Ставка резерва сейчас")} {fmtPct(row.reference_tier0_apr_pct)} APR</div>
      )}
    </>
  );
}
