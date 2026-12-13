import { fmtCostUsd, fmtSignedUsd, fmtUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { PaybackStrategyRow } from "../types";

export function FundSummary({ fund, timestamp }: {
  fund?: Partial<Pick<PaybackStrategyRow, "current_equity_usd" | "starting_capital_usd" | "est_exit_cost_usd">>;
  timestamp?: string | null;
}) {
  const { t } = useLang();
  const equity = num(fund?.current_equity_usd);
  const start = num(fund?.starting_capital_usd);
  const change = equity !== null && start !== null ? equity - start : null;
  const cost = num(fund?.est_exit_cost_usd);
  const afterExit = change !== null && cost !== null ? change - cost : null;
  return (
    <section className="desk-summary" data-testid="overview-payback-strip">
      <div className="desk-heading">
        <div>
          <h2>{t("Autopilot fund", "Автопилот-фонд")}</h2>
          <p>{t("Demo · Virtual capital, market prices", "Демофонд · Виртуальный капитал, рыночные цены")}</p>
        </div>
        {timestamp && <span>{t("Fund calculation", "Расчёт фонда")} · {timestamp}</span>}
      </div>
      {equity === null ? (
        <p role="status">{t("Waiting for fund data", "Ожидаем данные фонда")}</p>
      ) : (
        <div className="fund-strip fund-result">
          <div><span>{t("Fund value", "Капитал фонда")}</span><b>{fmtUsd(equity)}</b>
            <small>{t("Initial capital", "На старте")} {fmtUsd(start)}</small>
          </div>
          <div><span>{t("Since inception", "Со старта")}</span>
            <b className={signCls(change)}>{fmtSignedUsd(change)}</b>
            <small>{t("Before exit costs", "До расходов на выход")}</small>
          </div>
          <div><span>{t("Exit costs", "Расходы на выход")}</span>
            <b>{fmtCostUsd(cost)}</b>
            <small>{t("Estimated", "Оценка")}</small>
          </div>
          <div><span>{t("After exit costs", "Итог после выхода")}</span>
            <b className={signCls(afterExit)}>{fmtSignedUsd(afterExit)}</b>
            <small>{t("If closed at these prices", "Если закрыть по этим ценам")}</small>
          </div>
        </div>
      )}
    </section>
  );
}
