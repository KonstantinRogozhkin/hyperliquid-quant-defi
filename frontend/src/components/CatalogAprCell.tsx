import { fmtInt, fmtPct, fmtSignedUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { CatalogStrategyItem } from "../strategyCatalog";
import { lossPeriodLabel } from "./StrategyShowcaseParts";

/** Second line of the APR cell: what the figure above is (live rate, loss, forecast), then today's pace. */
function AprNote({ row }: { row: CatalogStrategyItem }) {
  const { t } = useLang();
  const forecast =
    row.forecastAprPct === null ? null : (
      <span className={signCls(row.forecastAprPct, 1)}>
        {t("est.", "прогноз")} {fmtPct(row.forecastAprPct, 1)}
      </span>
    );
  if (row.displayAprKind === "rate") return <span className="sc-sub-mono muted">{t("live rate", "ставка")}</span>;
  if (row.displayAprKind === "loss") {
    return (
      <>
        <span
          className="sc-sub-mono muted"
          title={t(
            "Net result since the start, not annualized: a loss has no annual rate",
            "Чистый результат с начала, не в годовых: убыток в годовые не пересчитывается",
          )}
        >
          {lossPeriodLabel(row.daysTracked, t)}
        </span>
        {forecast && <span className="sc-sub-mono">{forecast}</span>}
      </>
    );
  }
  if (
    row.displayAprKind === "realized" &&
    row.forecastAprPct !== null &&
    Math.abs(row.forecastAprPct - (row.displayAprPct ?? 0)) >= 1
  ) {
    return <span className="sc-sub-mono">{forecast}</span>;
  }
  if (row.displayAprKind === "realized" && row.isShortHistory && row.daysTracked !== null) {
    const days = fmtInt(row.daysTracked);
    return <span className="sc-sub-mono warn">{t(`${days}d history`, `за ${days}д`)}</span>;
  }
  if (row.displayAprKind === "forecast" || row.dailyCarryUsd !== null) {
    return (
      <span className="sc-sub-mono">
        {row.displayAprKind === "forecast" && <span className="muted">{t("est. pace", "прогноз")}</span>}
        {row.displayAprKind === "forecast" && row.dailyCarryUsd !== null && " · "}
        {row.dailyCarryUsd !== null && (
          <span className={signCls(row.dailyCarryUsd, 1)}>
            {fmtSignedUsd(row.dailyCarryUsd, 1)}/{t("d", "д")}
          </span>
        )}
      </span>
    );
  }
  if (row.tickPnlUsd !== null && Math.abs(row.tickPnlUsd) >= 0.05) {
    return (
      <span className={`sc-sub-mono ${signCls(row.tickPnlUsd, 2)}`}>
        {t("tick", "тик")} {fmtSignedUsd(row.tickPnlUsd, 1)}
      </span>
    );
  }
  if (row.daysTracked !== null && row.daysTracked < 14) {
    const days = fmtInt(row.daysTracked);
    return <span className="sc-sub-mono muted">{t(`${days}d history`, `история ${days}д`)}</span>;
  }
  return <span className="sc-sub-mono muted">—</span>;
}

/** APR column of the PRO strategy table. The target rate is annual, so it is not shown next to a period loss. */
export function CatalogAprCell({ row }: { row: CatalogStrategyItem }) {
  return (
    <td className="num">
      <div className="sc-cell-stack">
        {row.displayAprPct !== null ? (
          <div>
            <strong className={signCls(row.displayAprPct, 1)}>{fmtPct(row.displayAprPct, 1)}</strong>
            {row.targetAprPct !== null && row.displayAprKind !== "loss" && (
              <span className="muted" style={{ fontWeight: 400, fontSize: 11.5 }}>
                {" "}
                / {fx(row.targetAprPct, 0, "%")}
              </span>
            )}
          </div>
        ) : (
          <span className="muted">—</span>
        )}
        <AprNote row={row} />
      </div>
    </td>
  );
}
