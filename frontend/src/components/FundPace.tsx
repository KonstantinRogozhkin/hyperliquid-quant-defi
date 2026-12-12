import { fmtPct, fmtSignedUsd, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { PaybackStrategyRow } from "../types";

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
      {row?.reference_tier0_apr_pct != null && (
        <div className="kpi-sub">{t("Current Tier-0 rate", "Ставка резерва сейчас")} {fmtPct(row.reference_tier0_apr_pct)} APR</div>
      )}
    </>
  );
}
