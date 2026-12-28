import { evidenceNote, gradeBadgeCls, gradeLabel, shownReadiness } from "../evidence";
import type { GlossaryKey } from "../glossary";
import { fmtPct, fmtScore, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { LeaderboardRow } from "../types";
import { Tip } from "./Tooltip";

type Summary = Partial<LeaderboardRow> | null | undefined;

const AXES = [
  ["sdAxSharpe", "sharpe"],
  ["sdAxDrawdown", "drawdown"],
  ["sdAxNeutrality", "neutrality"],
  ["sdAxExecution", "execution"],
  ["sdAxPayback", "payback"],
  ["sdAxTrack", "track_record"],
] as const;

function ScoreBar({ k, value }: { k: GlossaryKey; value: number }) {
  const { g } = useLang();
  const v = Math.min(100, Math.max(0, value));
  const color = v >= 70 ? "#10b981" : v >= 45 ? "#f59e0b" : "#ef4444";
  return (
    <Tip text={g(k).tip} className="sd-score" focusable={false}>
      <span className="sd-score-label">{g(k).label}</span>
      <span className="sd-score-track">
        <span style={{ width: `${v}%`, background: color }} />
      </span>
      <span className="mono sd-score-val">{fmtScore(v)}</span>
    </Tip>
  );
}

/** The six axes behind the shown score, and why the history limits them. */
export function ReadinessScores({ row }: { row: Summary }) {
  const { t } = useLang();
  const shown = shownReadiness(row);
  if (!shown) return null;
  const note = evidenceNote(row?.evidence, t);
  return (
    <>
      <div className="sd-scores">
        {AXES.map(([k, axis]) => (
          <ScoreBar key={k} k={k} value={shown.axes[axis]} />
        ))}
      </div>
      {note && <p className="sp-text muted">{note}</p>}
    </>
  );
}

/** "Not proven · 66/100" */
export function ReadinessText({ row }: { row: Summary }) {
  const { t } = useLang();
  const shown = shownReadiness(row);
  if (!shown) return null;
  return (
    <>
      {gradeLabel(shown.grade, t)} · {fmtScore(shown.scorePct, 100)}
    </>
  );
}

export function ReadinessBadge({ row }: { row: Summary }) {
  const { t, g } = useLang();
  const shown = shownReadiness(row);
  if (!shown) return <span className="muted">—</span>;
  const note = evidenceNote(row?.evidence, t);
  return (
    <Tip
      focusable={false}
      className={`badge badge-tip ${gradeBadgeCls(shown.grade)}`}
      text={note ? `${note}\n${g("sdReadiness").tip}` : g("sdReadiness").tip}
    >
      <ReadinessText row={row} />
    </Tip>
  );
}

/** The big number of a strategy page: the yearly rate, or the plain period return while a yearly rate would mislead. */
export function ReturnHeadline({ row, net }: { row: Summary; net: boolean }) {
  const { t } = useLang();
  const ev = row?.evidence;
  const apy = num((net ? row?.net_apy : row?.gross_apy)?.all_time);
  if (ev?.status !== "unproven") {
    return (
      <div>
        <b className={signCls(apy, 1)}>{apy === null ? "—" : `${fmtPct(apy, 2, false)} APY`}</b>
        <span>{net ? t("Net return, annualized", "Чистая доходность, годовых") : t("Gross return, annualized", "Валовая доходность, годовых")}</span>
      </div>
    );
  }
  const ret = num((net ? row?.net_returns : row?.gross_returns)?.all_time);
  const days = fx(ev.days, 0);
  return (
    <div>
      <b className={signCls(ret)}>{fmtPct(ret, 2)}</b>
      <span>{net ? t(`Net return over ${days} days`, `Чистая доходность за ${days} дн.`) : t(`Gross return over ${days} days`, `Валовая доходность за ${days} дн.`)}</span>
      <span title={evidenceNote(ev, t)}>
        {ret !== null && ret < 0
          ? t("Not annualized: a loss", "Не в годовых: убыток")
          : t("Not annualized: not proven yet", "Не в годовых: пока не доказано")}
      </span>
    </div>
  );
}

/** Sortino and the 95% lower bound under the Sharpe ratio. */
export function SharpeNote({ row, net }: { row: Summary; net: boolean }) {
  const { t } = useLang();
  const low = num(net ? row?.sharpe_net_low95 : row?.sharpe_gross_low95);
  return (
    <>
      <small>Sortino {fx((net ? row?.sortino_net : row?.sortino_gross) ?? null, 2)}</small>
      {low !== null && (
        <small title={t("With 95% confidence the true Sharpe is above this value", "С вероятностью 95% настоящий Sharpe выше этого значения")}>
          {t("Lower bound (95%)", "Нижняя граница (95%)")}: {fx(low, 1)}
        </small>
      )}
    </>
  );
}
