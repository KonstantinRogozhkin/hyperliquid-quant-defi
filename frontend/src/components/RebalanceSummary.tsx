import { fmtPct, fmtSignedUsd, fmtUsd } from "../helpers";
import { useLang } from "../i18n";
import type { AutopilotState } from "../types";

export function RebalanceSummary({ risk }: { risk?: AutopilotState["risk_telemetry"] }) {
  const { t } = useLang();
  if (!risk) return null;

  const reasons: Record<string, string> = {
    payback_hurdle_failed: t("Skipped · insufficient payback", "Пропущен · план не окупается"),
    cooldown_active: t("Waiting for the next rebalance window", "Пауза между ребалансами"),
    hlp_lockup_active: t("HLP withdrawal locked", "Вывод из HLP заблокирован"),
    circuit_breaker_halted: t("Risk halt", "Остановлен системой риска"),
    nav_guard_triggered: t("NAV check failed", "Оценка активов не прошла проверку"),
    stale_prices_stop_only: t(
      "No fresh prices · only the broken stablecoin lot was sold",
      "Нет свежих цен · продан только лот со сломанным стейблкоином",
    ),
  };
  const reason = risk.rebalance_skip_reason;
  let status = reason ? (reasons[reason] ?? reason) : t("No rebalance", "Без ребаланса");
  if (risk.rebalanced_this_tick) {
    status = risk.rebalance_payback_ok === false
      ? t("Risk reduced · full plan failed payback", "Риск снижен · полный план не окупается")
      : t("Rebalanced", "Ребаланс выполнен");
  }

  function drift(value?: number, threshold?: number) {
    const measured = fmtPct(value, 2, false);
    if (threshold == null || threshold <= 0) return measured;
    return `${measured} / ${fmtPct(threshold, 2, false)}`;
  }

  return (
    <div className="section-sub">
      <strong>{status}</strong>
      {risk.rebalanced_this_tick && risk.tick_rebalance_cost_usd != null && (
        <> · {t("Actual cost", "Фактические затраты")} {fmtUsd(risk.tick_rebalance_cost_usd)}</>
      )}
      {risk.rebalanced_this_tick && !!risk.rebalance_derisk_donors?.length && (
        <div>{t("Risk reduction", "Сокращение позиций")} · {risk.rebalance_derisk_donors.join(", ")}</div>
      )}
      {risk.delta_expected_daily_net_carry_usd != null && (
        <div>
          {t("Full plan · projected change per day", "Полный план · прогноз изменения за день")} {fmtSignedUsd(risk.delta_expected_daily_net_carry_usd)}
          {risk.est_rebalance_cost_usd != null && (
            <> · {t("Estimated one-time cost", "Оценка разовых затрат")} {fmtUsd(risk.est_rebalance_cost_usd)}</>
          )}
        </div>
      )}
      <div>
        {t("Pre-trade drift", "Отклонение до сделки")}
        {risk.rebalance_deadband_pct != null && t(" / threshold", " / порог")}
        {" · "}{t("Max", "Максимум")} {drift(risk.pre_rebalance_max_drift_pct ?? risk.max_weight_drift_pct, risk.rebalance_deadband_pct)}
        {risk.pre_rebalance_l1_drift_pct != null && (
          <> · {t("Total (L1)", "Сумма (L1)")} {drift(risk.pre_rebalance_l1_drift_pct, risk.rebalance_l1_deadband_pct)}</>
        )}
      </div>
    </div>
  );
}
