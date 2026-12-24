import { normalizeTargetPhase } from "../forwardPaperPhase";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { ForwardPaperCandidate } from "../types";

export function PipelineOosRowDetail({
  candidate: c,
  colSpan,
}: {
  candidate: ForwardPaperCandidate;
  colSpan: number;
}) {
  const { t } = useLang();
  return (
    <tr className="pipe-oos-detail-row" data-testid="oos-row-passport">
      <td colSpan={colSpan} style={{ padding: "10px 12px" }}>
        <div className="pipe-oos-passport">
          <div className="pipe-oos-passport-grid">
            <div>
              <div className="pipe-oos-p-label">{t("Venues", "Биржи / фиды")}</div>
              <div className="pipe-oos-p-val">{(c.venues ?? []).length ? (c.venues ?? []).join(" · ") : "—"}</div>
            </div>
            <div>
              <div className="pipe-oos-p-label">{t("Pipeline route", "Слой портфеля")}</div>
              <div className="pipe-oos-p-val mono">{c.pipeline_route || "—"}</div>
            </div>
            <div>
              <div className="pipe-oos-p-label">{t("Paper NAV", "Бумажный NAV")}</div>
              <div className="pipe-oos-p-val mono">
                {fmtUsd(c.nav_usd)} ({t("Maker", "Maker")}: {fmtUsd(c.maker_nav_usd)})
              </div>
            </div>
            <div>
              <div className="pipe-oos-p-label">{t("Funding PnL / Fee drag", "Фандинг / комиссии")}</div>
              <div className="pipe-oos-p-val mono">
                <span className={signCls(c.funding_pnl_usd)}>{fmtSignedUsd(c.funding_pnl_usd)}</span>
                {" / "}
                {fmtPct(c.fee_drag_pct, 2, false)}
              </div>
            </div>
            <div>
              <div className="pipe-oos-p-label">{t("Rebalance cadence", "Ребалансировка")}</div>
              <div className="pipe-oos-p-val mono">
                {t("every", "раз в")} {fmtInt(c.rebalance_hours)}{t("h", "ч")} ·{" "}
                {c.next_rebalance_utc ? c.next_rebalance_utc.slice(5, 16).replace("T", " ") + " UTC" : "—"}
              </div>
            </div>
            <div>
              <div className="pipe-oos-p-label">{t("Target phase / Research Sh", "Фаза / Res. Sharpe")}</div>
              <div className="pipe-oos-p-val mono">
                {normalizeTargetPhase(c.target_phase)} · {c.research_sharpe == null ? "—" : fx(c.research_sharpe, 2)}
              </div>
            </div>
          </div>
          {(c.signal_version ?? 1) > 1 && (
            <div style={{ fontSize: 12, marginTop: 8 }} data-testid="oos-track-restarted">
              {t(
                "The signal was corrected, so this track counts from zero. The earlier result is archived and is not included here.",
                "Сигнал исправлен, поэтому отсчёт начат заново. Прежний результат хранится в архиве и здесь не учтён.",
              )}
            </div>
          )}
          <div className="muted" style={{ fontSize: 11, marginTop: 8, display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <span>
              <code>{c.candidate_id}</code> · {t("Family", "Семейство")}: {c.family || "—"}
            </span>
            <span>{t("0% capital · isolated outside PAP", "0% капитала · изолирована вне PAP")}</span>
          </div>
        </div>
      </td>
    </tr>
  );
}
