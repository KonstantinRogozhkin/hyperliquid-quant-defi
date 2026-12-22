import "../fundWiki.css";
import { cadenceTimeline, PROMOTION_CHECKS, RISK_SCENARIOS, WIKI_TERMS, type BiText } from "../fundGuideData";
import policy from "../fundPolicy.json";
import { fundBook, fundTickHours, livePolicyId, liveScenario } from "../fundWikiModel";
import { fmtInt, fmtUsd } from "../helpers";
import { useLang } from "../i18n";
import type { OverviewPayload, WorkspaceId } from "../types";
import { FundArchitectureDiagram } from "./FundArchitectureDiagram";
import { FundCapitalAnatomy } from "./FundCapitalAnatomy";
import { FundRiskSimulator } from "./FundRiskSimulator";

interface Props {
  data: OverviewPayload | null;
  onNavigate: (workspace: WorkspaceId, sub?: string) => void;
}

const SECTIONS: Array<{ id: string; label: BiText }> = [
  { id: "fw-capital", label: { en: "Money", ru: "Деньги" } },
  { id: "fw-decisions", label: { en: "Decisions", ru: "Решения" } },
  { id: "fw-protection", label: { en: "Protection", ru: "Защита" } },
  { id: "fw-selection", label: { en: "Selection", ru: "Отбор" } },
  { id: "fw-cadence", label: { en: "Schedule", ru: "Расписание" } },
  { id: "fw-terms", label: { en: "Terms", ru: "Термины" } },
];

const TONE_CLASS = { ok: "ok", warn: "warn", danger: "danger", info: "warn" } as const;

export function FundWikiWorkspace({ data, onNavigate }: Props) {
  const { lang, t } = useLang();
  const pick = (bi: BiText) => (lang === "ru" ? bi.ru : bi.en);

  const book = fundBook(data);
  const current = liveScenario(data);
  const mode = RISK_SCENARIOS.find((s) => s.id === current);
  const tickHours = fundTickHours(data);
  const liveId = livePolicyId(data);
  const nav = data?.autopilot?.net_equity_usd;

  const jump = (id: string) => {
    const smooth = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    document.getElementById(id)?.scrollIntoView?.({ behavior: smooth ? "smooth" : "auto", block: "start" });
  };

  return (
    <div className="fw-root" data-testid="fund-wiki-workspace">
      <header className="fw-hero">
        <h1>{t("How the fund works", "Как работает фонд")}</h1>
        <p className="fw-hero-sub">
          {t(
            "The fund splits paper capital between a yield core, market-neutral strategies and a reserve. On schedule it recalculates the shares, checks risk limits and moves money only if the gain covers the fees. Between decisions, separate checks watch stops, losses and the reserve.",
            "Фонд делит бумажный капитал между доходным ядром, рыночно-нейтральными стратегиями и резервом. По расписанию он пересчитывает доли, проверяет лимиты риска и переводит деньги, только если выгода покроет комиссии. Между решениями отдельные проверки следят за стопами, убытками и резервом.",
          )}
        </p>

        <dl className="fw-live-strip">
          <div>
            <dt>{t("Fund value", "Стоимость фонда")}</dt>
            <dd>{typeof nav === "number" && nav > 0 ? fmtUsd(nav) : "—"}</dd>
          </div>
          <div>
            <dt>{t("Policy", "Политика")}</dt>
            <dd>{policy.policy_label}</dd>
          </div>
          <div>
            <dt>{t("Protection mode", "Режим защиты")}</dt>
            <dd className={mode ? TONE_CLASS[mode.tone] : ""}>{mode ? pick(mode.title) : "—"}</dd>
          </div>
          <div>
            <dt>{t("Decides", "Принимает решение")}</dt>
            <dd>
              {tickHours === 1
                ? t("every hour", "каждый час")
                : tickHours
                  ? t(`every ${fmtInt(tickHours)} h`, `раз в ${fmtInt(tickHours)} ч`)
                  : "—"}
            </dd>
          </div>
        </dl>

        {liveId && liveId !== policy.policy_id && (
          <p className="fw-notice" role="status">
            {t(
              `The fund now runs policy ${liveId}, while the rules below describe ${policy.policy_id}. Live shares are current; limits may differ.`,
              `Фонд сейчас работает по политике ${liveId}, а правила ниже описывают ${policy.policy_id}. Доли актуальны, лимиты могут отличаться.`,
            )}
          </p>
        )}

        <nav className="fw-pill-row" aria-label={t("Page sections", "Разделы страницы")}>
          {SECTIONS.map((section) => (
            <button key={section.id} type="button" className="fw-filter-btn" onClick={() => jump(section.id)}>
              {pick(section.label)}
            </button>
          ))}
        </nav>
      </header>

      <FundCapitalAnatomy data={data} book={book} onNavigate={onNavigate} />
      <FundArchitectureDiagram data={data} onNavigate={onNavigate} />
      <FundRiskSimulator book={book} current={current} />

      <section className="fw-section" id="fw-selection" aria-labelledby="fw-gate-heading">
        <h2 id="fw-gate-heading" className="fw-section-title">
          {t("How a new policy replaces the current one", "Как новая политика сменяет текущую")}
        </h2>
        <p className="fw-section-sub">
          {t(
            "Candidates, including AI portfolios, run next to the fund on the same data and must pass all five checks. Even then the owner changes the policy by hand, through a reviewed PR.",
            "Кандидаты, включая AI-портфели, работают рядом с фондом на тех же данных и должны пройти все пять проверок. Даже после этого владелец меняет политику вручную, через PR с ревью.",
          )}
        </p>
        <ol className="fw-cards fw-gate">
          {PROMOTION_CHECKS.map((item) => (
            <li key={item.metric.en}>
              <span className="fw-card-metric">{pick(item.metric)}</span>
              <strong>{pick(item.title)}</strong>
              <span className="muted">{pick(item.detail)}</span>
            </li>
          ))}
        </ol>
        <div className="fw-pill-row">
          <button type="button" className="btn btn-sm" onClick={() => onNavigate("portfolios")}>
            {t("Compare portfolios", "Сравнить портфели")} →
          </button>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate("pipeline")}>
            {t("Strategy pipeline", "Конвейер стратегий")} →
          </button>
        </div>
      </section>

      <section className="fw-section" id="fw-cadence" aria-labelledby="fw-cadence-heading">
        <h2 id="fw-cadence-heading" className="fw-section-title">
          {t("What runs and how often", "Что и как часто работает")}
        </h2>
        <ul className="fw-cards fw-cadence">
          {cadenceTimeline(tickHours).map((step) => (
            <li key={step.title.en} style={{ borderTopColor: step.color }}>
              <span className="fw-card-metric" style={{ color: step.color }}>
                {pick(step.interval)}
              </span>
              <strong>{pick(step.title)}</strong>
              <span className="muted">{pick(step.detail)}</span>
              {step.link && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onNavigate(step.link!.workspace, step.link!.sub)}
                >
                  {pick(step.link.label)} →
                </button>
              )}
            </li>
          ))}
        </ul>
      </section>

      <section className="fw-section" id="fw-terms" aria-labelledby="fw-terms-heading">
        <h2 id="fw-terms-heading" className="fw-section-title">
          {t("Terms on this page", "Термины на этой странице")}
        </h2>
        <dl className="fw-terms">
          {WIKI_TERMS.map((item) => (
            <div key={item.term.en}>
              <dt>{pick(item.term)}</dt>
              <dd>{pick(item.text)}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
