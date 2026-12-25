import { fmtSignedUsd, signCls } from "../helpers";
import { useLang } from "../i18n";

/**
 * Open positions of one strategy: how many, their live mark-to-market, and apart from it the result that
 * partial closes of the same positions have already booked.
 */
export function PnlOpenCell({ count, mtmUsd, trimmedUsd }: { count: number; mtmUsd: number | null; trimmedUsd: number }) {
  const { t } = useLang();
  if (count === 0) return <span className="muted">0</span>;
  return (
    <div className="pnl-dual-num">
      <strong>{count}</strong>
      <span className={signCls(mtmUsd)}>{fmtSignedUsd(mtmUsd)}</span>
      {fmtSignedUsd(trimmedUsd) !== "$0" && (
        <span className="muted" title={t("Already booked by partial closes, not open P&L", "Уже зафиксировано частичными закрытиями, это не открытый P&L")}>
          {t("trimmed", "част. закр.")} {fmtSignedUsd(trimmedUsd)}
        </span>
      )}
    </div>
  );
}
