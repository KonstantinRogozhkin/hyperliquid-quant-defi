import { goal100DisplayState, normalizeTargetPhase } from "../forwardPaperPhase";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import {
  STATE_LABELS,
  candidateGroup,
  candidateGroupLabel,
  candidateTitle,
  divisionLabel,
  hasResult,
  stateNote,
  tierPill,
  venueName,
} from "../pipelineCandidateLabels";
import type { ForwardPaperCandidate } from "../types";
import { DetailFacts, DetailKpi, DetailModal } from "./DetailModal";

function shortUtc(ts: string | null | undefined): string {
  return ts ? `${ts.slice(5, 16).replace("T", " ")} UTC` : "—";
}

/** Everything the forward-paper tracker knows about one strategy outside the pool. */
export function PipelineCandidateModal({
  candidate: c,
  currentPhase,
  onClose,
}: {
  candidate: ForwardPaperCandidate;
  currentPhase: string | null;
  onClose: () => void;
}) {
  const { lang, t } = useLang();
  const state = goal100DisplayState(c, currentPhase);
  const note = stateNote(state, c, currentPhase, t);
  const tier = tierPill(c.tier);
  const known = hasResult(c);
  const hSuffix = t("h", "ч");

  return (
    <DetailModal
      title={candidateTitle(c, lang)}
      testId="pipeline-candidate-modal"
      onClose={onClose}
      badges={
        <>
          <span className="badge">
            <span className={`pipe-status-dot ${STATE_LABELS[state].dot}`} aria-hidden="true" />
            {STATE_LABELS[state][lang]}
          </span>
          <span className="badge badge-cyan">{candidateGroupLabel(candidateGroup(c), lang)}</span>
          {tier && <span className={`pipe-tier-pill ${tier.cls}`}>{tier.code}</span>}
          {c.division && <span className="badge">{divisionLabel(c.division, lang)}</span>}
          <span className="badge">{t("0% capital · outside PAP", "0% капитала · вне реестра PAP")}</span>
        </>
      }
    >
      {note && <div className="dm-verdict dm-verdict-info pipe-modal-note">{note}</div>}
      {(c.signal_version ?? 1) > 1 && (
        <div className="dm-verdict dm-verdict-warn pipe-modal-note" data-testid="oos-track-restarted">
          {t(
            "The signal was corrected, so this track counts from zero. The earlier result is archived and is not included here.",
            "Сигнал исправлен, поэтому отсчёт начат заново. Прежний результат хранится в архиве и здесь не учтён.",
          )}
        </div>
      )}

      <div className="dm-kpis">
        <DetailKpi
          label={t("Net return", "Доходность Net")}
          tip={t("Paper return after a 5 bps fee per trade.", "Бумажная доходность после комиссии 5 б.п. за сделку.")}
          value={known ? fmtPct(c.net_return_pct) : "—"}
          cls={known ? signCls(c.net_return_pct) : ""}
          sub={known ? fmtSignedUsd(c.nav_usd - c.initial_capital_usd) : undefined}
        />
        <DetailKpi
          label={t("With maker fee", "С комиссией Maker")}
          tip={t("The same trades with a 1.5 bps maker fee: a reference, not the result.", "Те же сделки с комиссией мейкера 1,5 б.п.: ориентир, а не результат.")}
          value={known ? fmtPct(c.maker_return_pct) : "—"}
          cls={known ? signCls(c.maker_return_pct) : ""}
        />
        <DetailKpi
          label={t("Max drawdown", "Макс. просадка")}
          tip={t("Largest fall from a peak on new data.", "Самое большое падение от пика на новых данных.")}
          value={known ? fmtPct(c.max_dd_pct, 2, false) : "—"}
        />
        <DetailKpi
          label={t("OOS Sharpe", "OOS Sharpe")}
          tip={t("Return per unit of risk on new data. Compare it with the research value below.", "Доходность на единицу риска на новых данных. Ниже для сравнения значение из исследования.")}
          value={c.ann_sharpe == null ? "—" : fx(c.ann_sharpe, 2)}
          sub={`${t("research", "исследование")} ${c.research_sharpe == null ? "—" : fx(c.research_sharpe, 2)}`}
        />
        <DetailKpi
          label={t("Correlation with PAP", "Корреляция с PAP")}
          tip={t("How closely the strategy moves with the model pool. Closer to zero is better.", "Насколько стратегия движется вместе с пулом моделей. Чем ближе к нулю, тем лучше.")}
          value={c.corr_with_pap == null ? "—" : fx(c.corr_with_pap, 2)}
        />
        <DetailKpi
          label={t("Cycles", "Циклы")}
          tip={t(
            "Rebalances with a trade or an open position, out of those needed for a conclusion. Empty ones do not count.",
            "Ребалансировки со сделкой или открытой позицией из нужных для вывода. Пустые не засчитываются.",
          )}
          value={`${fmtInt(c.traded_cycles)} / ${fmtInt(c.target_cycles)}`}
          sub={`${t("all", "всего")} ${fmtInt(c.rebalance_cycles)} · ${fx(c.live_hours, 0, hSuffix)}`}
          progressPct={c.target_cycles > 0 && c.traded_cycles != null ? (100 * c.traded_cycles) / c.target_cycles : undefined}
        />
        <DetailKpi
          label={t("Exposure", "Экспозиция")}
          tip={t("Sum of all positions as a share of the paper account.", "Сумма всех позиций в долях бумажного счёта.")}
          value={fmtPct(c.gross_exposure_pct, 2, false)}
          sub={`${fmtInt(c.active_positions)} ${t("positions", "поз.")}`}
        />
      </div>

      <div className="sd-grid-2">
        <DetailFacts
          title={t("Paper account", "Бумажный счёт")}
          rows={[
            [t("Paper NAV", "Бумажный NAV"), fmtUsd(c.nav_usd)],
            [t("NAV with maker fee", "NAV с комиссией Maker"), fmtUsd(c.maker_nav_usd)],
            [t("Starting capital", "Стартовый капитал"), fmtUsd(c.initial_capital_usd)],
            [t("Funding PnL", "Фандинг"), <span key="f" className={signCls(c.funding_pnl_usd)}>{fmtSignedUsd(c.funding_pnl_usd)}</span>],
            [t("Fee drag", "Потери на комиссиях"), fmtPct(c.fee_drag_pct, 2, false)],
          ]}
        />
        <DetailFacts
          title={t("How it trades", "Как торгует")}
          rows={[
            [t("Venues and feeds", "Биржи и фиды"), (c.venues ?? []).map(venueName).join(", ") || "—"],
            [t("Market phase", "Фаза рынка"), normalizeTargetPhase(c.target_phase)],
            [t("Rebalance", "Ребалансировка"), `${t("every", "раз в")} ${fmtInt(c.rebalance_hours)}${hSuffix}`],
            [t("Last / next", "Последняя / следующая"), `${shortUtc(c.last_rebalance_utc)} / ${shortUtc(c.next_rebalance_utc)}`],
            [t("Portfolio layer", "Слой портфеля"), c.pipeline_route || "—"],
            [t("Family", "Семейство"), c.family || "—"],
            ["ID", <code key="id">{c.candidate_id}</code>],
          ]}
        />
      </div>
    </DetailModal>
  );
}
