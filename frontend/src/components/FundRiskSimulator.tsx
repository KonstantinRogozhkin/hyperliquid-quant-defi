import { useState } from "react";
import { RISK_SCENARIOS, type BiText } from "../fundGuideData";
import {
  bookRows,
  CASH,
  isRiskOn,
  share,
  TIER0,
  weightsUnder,
  YIELD_STACK,
  type FundBook,
  type RiskScenarioId,
} from "../fundWikiModel";
import { useLang } from "../i18n";
import { humanSleeveName } from "../strategyGuideMeta";

interface Props {
  book: FundBook;
  /** Mode in force now; null without live data. */
  current: RiskScenarioId | null;
}

/** What each protection mode does to the shares the fund holds now. */
export function FundRiskSimulator({ book, current }: Props) {
  const { lang, t } = useLang();
  const [chosen, setChosen] = useState<RiskScenarioId | null>(null);
  const pick = (bi: BiText) => (lang === "ru" ? bi.ru : bi.en);

  const activeId = chosen ?? current ?? "normal";
  const scenario = RISK_SCENARIOS.find((s) => s.id === activeId) ?? RISK_SCENARIOS[0];
  const after = weightsUnder(scenario.id, book.actual);
  const rows = bookRows(book.actual).filter((row) => row.weight > 0 || row.id === TIER0);

  const effect = (id: string) => {
    if (id === TIER0 || id === CASH) return scenario.reserve;
    if (id === YIELD_STACK) return scenario.yieldStack;
    return isRiskOn(id) ? scenario.riskOn : scenario.other;
  };

  return (
    <section className="fw-section" id="fw-protection" aria-labelledby="fw-protection-heading">
      <h2 id="fw-protection-heading" className="fw-section-title">
        {t("What happens on a bad day", "Что будет в плохой день")}
      </h2>
      <p className="fw-section-sub">
        {t(
          "Pick a mode to see what it does to the fund's current shares.",
          "Выберите режим и посмотрите, что он сделает с текущими долями фонда.",
        )}
      </p>
      <div className="fw-pill-row" role="group" aria-label={t("Protection modes", "Режимы защиты")}>
        {RISK_SCENARIOS.map((item) => {
          const active = item.id === scenario.id;
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={active}
              data-testid={`fw-scenario-${item.id}`}
              className={`fw-filter-btn ${active ? `active tone-${item.tone}` : ""}`}
              onClick={() => setChosen(item.id)}
            >
              {pick(item.title)}
              {item.id === current && <span className="fw-now">{t("now", "сейчас")}</span>}
            </button>
          );
        })}
      </div>

      <div className="fw-sim-grid" data-testid="fw-sim-panel">
        <div className="fw-sim-table">
          {rows.map((row) => {
            const next = after[row.id] ?? 0;
            const state = effect(row.id);
            const changed = Math.abs(next - row.weight) > 0.0005;
            return (
              <div key={row.id} className="fw-sim-row" data-testid={`fw-sim-${row.id}`}>
                <strong>{row.id === CASH ? t("Uninvested cash", "Свободный кэш") : humanSleeveName(row.id, lang)}</strong>
                <span className="fw-sim-weight">
                  {changed ? `${share(row.weight)} → ${share(next)}` : share(row.weight)}
                </span>
                <span className={`fw-status ${state.tone}`}>{pick(state.text)}</span>
              </div>
            );
          })}
        </div>

        <div className="fw-sim-summary">
          <p>{pick(scenario.summary)}</p>
          <dl className="fw-kv">
            <div>
              <dt>{t("Turns on", "Включается")}</dt>
              <dd>{pick(scenario.trigger)}</dd>
            </div>
            <div>
              <dt>{t("Freed money goes to", "Куда уходят деньги")}</dt>
              <dd>{pick(scenario.cash)}</dd>
            </div>
            <div>
              <dt>{t("Turns off", "Выключается")}</dt>
              <dd>{pick(scenario.recovery)}</dd>
            </div>
          </dl>
        </div>
      </div>
    </section>
  );
}
