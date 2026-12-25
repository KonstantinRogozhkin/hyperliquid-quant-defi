import { fmtCostUsd, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import { PnlOpenCell } from "./PnlOpenCell";

export interface PnlBoardTotals {
  actualWeightPct: number;
  allocationUsd: number;
  fundItdPnlUsd: number | null;
  /** Null until the closed trades of the chosen window are loaded. */
  closedCount: number | null;
  sampledClosedCount: number;
  wins: number;
  winRatePct: number | null;
  realizedNetPnlUsd: number | null;
  fundingPnlUsd: number | null;
  feesUsd: number | null;
  openCount: number;
  openNetPnlUsd: number | null;
  openTrimmedUsd: number;
  avgHoldHours: number | null;
}

interface Props {
  totals: PnlBoardTotals;
  rowCount: number;
  /** The fund's own ITD P&L; the visible rows leave out hidden sleeves, rebalance costs and fund fees. */
  fundItdPnlUsd: number | null;
  proMode: boolean;
}

/**
 * Totals of the P&L board. Every column sums the visible rows, except the ITD contribution: it closes on the
 * fund's P&L, with one line for what the table does not show, so a hidden loss never turns the total positive.
 */
export function PnlBoardFooter({ totals, rowCount, fundItdPnlUsd, proMode }: Props) {
  const { t } = useLang();
  const fundItd = fundItdPnlUsd ?? totals.fundItdPnlUsd;
  const outside =
    fundItdPnlUsd !== null && totals.fundItdPnlUsd !== null ? fundItdPnlUsd - totals.fundItdPnlUsd : null;
  return (
    <tfoot>
      {outside !== null && Math.abs(outside) >= 0.5 && (
        <tr className="muted" data-testid="pnl-outside-row">
          <td colSpan={2}>
            {t("Hidden sleeves, rebalance costs & fund fees", "Скрытые стратегии, ребалансы и комиссии фонда")}
          </td>
          <td className={`num ${signCls(outside)}`}>{fmtSignedUsd(outside)}</td>
          <td colSpan={proMode ? 6 : 5} />
        </tr>
      )}
      <tr className="pnl-totals-row">
        <td>
          <strong>{t("TOTAL", "ИТОГО")}</strong>{" "}
          <span className="muted">({rowCount})</span>
        </td>
        <td className="num">
          <strong>{fx(totals.actualWeightPct, 1, "%")}</strong>
          <span className="muted"> · {fmtUsd(totals.allocationUsd, 0)}</span>
        </td>
        <td className={`num ${signCls(fundItd)}`}>
          <strong>{fmtSignedUsd(fundItd)}</strong>
        </td>
        <td className="num">
          <strong>{totals.closedCount ?? "—"}</strong>
        </td>
        <td className="num">
          {totals.winRatePct !== null ? (
            <strong className={totals.winRatePct >= 50 ? "pos" : "warn"}>
              {fx(totals.winRatePct, 1, "%")} ({totals.wins}/{totals.sampledClosedCount})
            </strong>
          ) : (
            "—"
          )}
        </td>
        <td className={`num ${signCls(totals.realizedNetPnlUsd)}`}>
          <strong>{fmtSignedUsd(totals.realizedNetPnlUsd)}</strong>
        </td>
        <td className="num">
          <div className="pnl-dual-num">
            <span className={signCls(totals.fundingPnlUsd)}>
              {fmtSignedUsd(totals.fundingPnlUsd)}
            </span>
            <span className="muted">{totals.feesUsd !== null ? fmtCostUsd(totals.feesUsd) : "—"}</span>
          </div>
        </td>
        <td className="num">
          <PnlOpenCell count={totals.openCount} mtmUsd={totals.openNetPnlUsd} trimmedUsd={totals.openTrimmedUsd} />
        </td>
        {proMode && (
          <td className="num muted">
            {totals.avgHoldHours !== null ? fx(totals.avgHoldHours, 1, t("h", "ч")) : "—"}
          </td>
        )}
      </tr>
    </tfoot>
  );
}
