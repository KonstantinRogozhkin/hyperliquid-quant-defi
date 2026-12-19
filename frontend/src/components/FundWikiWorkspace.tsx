import "../fundWiki.css";
import { CADENCE_TIMELINE, PROMOTION_CHECKS } from "../fundGuideData";
import { fmtUsd } from "../helpers";
import { useLang } from "../i18n";
import type { OverviewPayload, WorkspaceId } from "../types";
import { FundArchitectureDiagram } from "./FundArchitectureDiagram";
import { FundRiskSimulator } from "./FundRiskSimulator";

interface Props {
  data: OverviewPayload | null;
  onNavigate: (workspace: WorkspaceId, sub?: string) => void;
}

export function FundWikiWorkspace({ data, onNavigate }: Props) {
  const { lang, t } = useLang();
  const pick = (bi: { en: string; ru: string }) => (lang === "ru" ? bi.ru : bi.en);

  const navUsd = data?.autopilot?.net_equity_usd;
  const riskMode = (data?.autopilot_watch?.budget?.mode || "normal").toLowerCase();
  const cbSeverity = (data?.circuit_breaker?.severity || "ok").toLowerCase();

  const riskModeTone = riskMode === "defensive" ? "danger" : riskMode === "freeze" ? "warn" : "ok";
  const cbTone = cbSeverity === "halted" || cbSeverity === "halt" ? "danger" : cbSeverity === "degraded" ? "warn" : "ok";

  return (
    <div className="fw-root" data-testid="fund-wiki-workspace">
      <header className="fw-hero">
        <div className="fw-hero-top">
          <div>
            <div className="fw-eyebrow">
              {t("Platform Guide · Live Blueprint", "Справка платформы · Живая схема")}
            </div>
            <h1>{t("How the Fund Makes Decisions", "Как в фонде принимаются решения")}</h1>
            <p className="fw-hero-sub">
              {t(
                "Four decoupled layers: a Git-pinned capital policy (Autopilot · V3), a serialized decision tick with hard risk caps, 15s/1m real-time protection loops, and a zero-risk shadow lab gated by a 30-day statistical Promotion Gate.",
                "Четыре независимых уровня: политика капитала в Git (Автопилот · V3), последовательный тик с жёсткими лимитами риска, защита в реальном времени (15с / 1м) и теневая лаборатория с 30-дневным статистическим отбором.",
              )}
            </p>
          </div>
          <div className="fw-pill-row">
            <button type="button" className="btn btn-sm" onClick={() => onNavigate("portfolio", "summary")}>
              {t("Autopilot Fund", "Автопилот-фонд")} →
            </button>
            <button type="button" className="btn btn-sm" onClick={() => onNavigate("ai_arena")}>
              {t("AI Arena", "AI Арена")} →
            </button>
          </div>
        </div>

        <div className="fw-live-strip">
          <div className="fw-live-chip">
            <div className="fw-live-chip-label">{t("Active Policy", "Активная политика")}</div>
            <div className="fw-live-chip-val cyan">fixed_v3</div>
          </div>
          <div className="fw-live-chip">
            <div className="fw-live-chip-label">{t("Fund NAV (Paper)", "NAV фонда (Paper)")}</div>
            <div className="fw-live-chip-val ok">
              {typeof navUsd === "number" && navUsd > 0 ? fmtUsd(navUsd) : "$250\u202F000"}
            </div>
          </div>
          <div className="fw-live-chip">
            <div className="fw-live-chip-label">{t("Loss Budget Mode", "Режим Loss Budget")}</div>
            <div className={`fw-live-chip-val ${riskModeTone}`}>{riskMode.toUpperCase()}</div>
          </div>
          <div className="fw-live-chip">
            <div className="fw-live-chip-label">{t("Circuit Breaker", "Стоп-кран")}</div>
            <div className={`fw-live-chip-val ${cbTone}`}>{cbSeverity.toUpperCase()}</div>
          </div>
        </div>
      </header>

      <FundArchitectureDiagram data={data} onNavigate={onNavigate} />

      <FundRiskSimulator />

      <section className="fw-section" aria-labelledby="fw-gate-heading">
        <div className="fw-section-head">
          <div>
            <h2 id="fw-gate-heading" className="fw-section-title">
              {t("How a New Strategy or AI Replaces V3", "Как новая стратегия или AI сменяет V3")}
            </h2>
            <p className="fw-section-sub">
              {t(
                "No automatic self-modification. Every challenger (including Astra V3 Tilt ±10% and AI Arena models) must clear all 5 Promotion Gate checks on live data.",
                "Никакого автоматического переключения. Каждый кандидат (включая Astra V3 Tilt ±10% и модели AI Арены) должен пройти все 5 проверок Promotion Gate на живых данных.",
              )}
            </p>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate("portfolios")}>
            {t("Open Portfolio Compare", "Открыть сравнение")} →
          </button>
        </div>

        <div className="fw-gate-grid">
          {PROMOTION_CHECKS.map((item) => (
            <div key={item.metric} className="fw-gate-card">
              <div className="fw-gate-metric">{item.metric}</div>
              <div className="fw-gate-title">{pick(item.title)}</div>
              <div className="fw-gate-detail">{pick(item.detail)}</div>
            </div>
          ))}
        </div>

        <div className="fw-manual-note">
          <span>
            <strong>{t("Final step: ", "Финальный шаг: ")}</strong>
            {t(
              "Even when a challenger reaches ready=true, the fund owner switches autopilot.yaml explicitly via a reviewed Pull Request.",
              "Даже если кандидат получает статус ready, политику autopilot.yaml владелец фонда переключает вручную через Pull Request.",
            )}
          </span>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate("pipeline")}>
            {t("View Strategy Pipeline", "Открыть конвейер")} →
          </button>
        </div>
      </section>

      <section className="fw-section" aria-labelledby="fw-cadence-heading">
        <div className="fw-section-head">
          <div>
            <h2 id="fw-cadence-heading" className="fw-section-title">
              {t("System Heartbeat & Cadence", "Ритм работы платформы")}
            </h2>
            <p className="fw-section-sub">
              {t(
                "From 15-second stop checks to 30-day statistical promotion windows.",
                "От 15-секундной проверки стопов до 30-дневного окна статистического отбора.",
              )}
            </p>
          </div>
        </div>

        <div className="fw-cadence-grid">
          {CADENCE_TIMELINE.map((step) => (
            <div key={step.interval} className="fw-cadence-card">
              <span className="fw-cadence-badge" style={{ color: step.color, borderColor: step.color }}>
                {step.interval}
              </span>
              <div className="fw-cadence-title">{pick(step.title)}</div>
              <div className="fw-cadence-detail">{pick(step.detail)}</div>
              {step.link && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onNavigate(step.link!.workspace, step.link!.sub)}
                >
                  {pick(step.link.label)} →
                </button>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
