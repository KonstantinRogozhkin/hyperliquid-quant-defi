import type { ReactNode } from "react";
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

type PaceItem = { key: string; label?: string; value: ReactNode };

/**
 * Average realized pace since launch plus forward carry scenarios.
 * `layout="grid"` renders the Home PRO variant: a highlighted pace banner and a chip grid.
 */
export function FundPace({
  row,
  layout = "stack",
  extra,
}: {
  row?: PaybackStrategyRow | null;
  layout?: "stack" | "grid";
  extra?: ReactNode;
}) {
  const { t } = useLang();
  const observed = row?.observed_net_pnl_per_day_usd;
  const day = t("d", "д");
  const items: PaceItem[] = [
    {
      key: "carry",
      label: t("Estimated net carry", "Прогноз чистого кэрри"),
      value: row ? `${fmtSignedUsd(row.net_carry_per_day_usd)}/${day} · ${fmtPct(row.current_net_apr_pct, 1)} APR` : "—",
    },
  ];
  if (row?.observed_net_apr_pct != null) {
    const label = t("Since start, annualized", "С запуска в годовом выражении");
    items.push({ key: "observed-apr", label, value: fmtPct(row.observed_net_apr_pct) });
  }
  if (row?.spot_net_carry_per_day_usd != null && row.spot_net_carry_per_day_usd !== row.net_carry_per_day_usd) {
    items.push({
      key: "spot",
      label: t("At spot rates", "По текущим ставкам"),
      value: `${fmtSignedUsd(row.spot_net_carry_per_day_usd)}/${day}`,
    });
  }
  if (row?.largest_cex_dex_coin && row.net_carry_without_top_cex_dex_per_day_usd != null) {
    items.push({
      key: "ex-top",
      label: `${t("Estimate excluding", "Прогноз без")} ${row.largest_cex_dex_coin} (CEX×DEX)`,
      value: `${fmtSignedUsd(row.net_carry_without_top_cex_dex_per_day_usd)}/${day}`,
    });
  }
  const oneOff = num(row?.rebalance_one_off_cost_14d_usd);
  if (oneOff) {
    const label = t("One-off rebalances over 14 days, not in the estimate", "Разовые ребалансы за 14 дней, в прогноз не входят");
    items.push({ key: "one-off", label, value: fmtSignedUsd(-oneOff) });
  }
  if (row?.strategy_id === "autopilot") {
    items.push({ key: "goal", value: <FundGoal row={row} /> });
  }
  if (row?.reference_tier0_apr_pct != null) {
    const label = t("Current Tier-0 rate", "Ставка резерва сейчас");
    items.push({ key: "tier0", label, value: `${fmtPct(row.reference_tier0_apr_pct)} APR` });
  }

  const paceValue = observed == null ? "—" : `${fmtSignedUsd(observed)}/${day}`;

  if (layout === "grid") {
    return (
      <div className="fund-pace" data-testid="fund-pace">
        <div className={`fund-pace-banner ${signCls(observed) || "flat"}`}>
          <span>{t("Average net P&L since start", "Средний результат с запуска")}</span>
          <b className={signCls(observed)}>{paceValue}</b>
        </div>
        <div className="fund-pace-grid">
          {items.map((it) => (
            <div key={it.key} className="fund-pace-chip">
              {it.label && <span>{it.label}</span>}
              <b>{it.value}</b>
            </div>
          ))}
          {extra && <div className="fund-pace-chip">{extra}</div>}
        </div>
      </div>
    );
  }

  return (
    <>
      <div className="kpi-label">{t("Average net P&L since start", "Средний результат с запуска")}</div>
      <div className={`kpi-value ${signCls(observed)}`}>{paceValue}</div>
      {items.map((it) => (
        <div key={it.key} className="kpi-sub">
          {it.label ? <>{it.label} {it.value}</> : it.value}
        </div>
      ))}
      {extra}
    </>
  );
}
