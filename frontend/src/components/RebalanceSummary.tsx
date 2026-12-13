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
  };
  const reason = risk.rebalance_skip_reason;
  const status = risk.rebalanced_this_tick
    ? t("Rebalanced", "Ребаланс выполнен")
    : reason ? (reasons[reason] ?? reason) : t("No rebalance", "Без ребаланса");

  function drift(value?: number, threshold?: number) {
    const measured = fmtPct(value, 2, false);
    if (threshold == null || threshold <= 0) return measured;
    return `${measured} / ${fmtPct(threshold, 2, false)}`;
  }

  return (
    <div className="section-sub">
      <strong>{status}</strong>
      {risk.delta_expected_daily_net_carry_usd != null && (
        <> · {t("Projected change per day", "Прогноз изменения за день")} {fmtSignedUsd(risk.delta_expected_daily_net_carry_usd)}</>
      )}
      {risk.est_rebalance_cost_usd != null && (
        <> · {t("One-time cost", "Разовые затраты")} {fmtUsd(risk.est_rebalance_cost_usd)}</>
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
