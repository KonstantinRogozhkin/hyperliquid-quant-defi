import { useEffect, useMemo, useState } from "react";
import { useLang } from "../i18n";
import type { PipelineStageId, StageSpec } from "../pipelineStages";

/** Seven stages of the pipeline; a click on a stage explains it and shows its thresholds. */
export function PipelineStagesPanel({
  stages,
  currentStageId,
  quarantined,
  proMode,
}: {
  stages: StageSpec[];
  currentStageId: PipelineStageId;
  quarantined: number;
  proMode: boolean;
}) {
  const { lang, t } = useLang();
  const [selectedStage, setSelectedStage] = useState<PipelineStageId | null>(null);
  const [showStageTech, setShowStageTech] = useState<boolean>(proMode);
  useEffect(() => {
    setShowStageTech(proMode);
  }, [proMode]);

  const mainStages = useMemo(() => stages.filter((s) => s.zone !== "safety"), [stages]);
  const safetyStage = stages.find((s) => s.id === "safety");
  const activeStageSpec = selectedStage ? stages.find((s) => s.id === selectedStage) ?? null : null;
  const handleStageClick = (id: PipelineStageId) => {
    setSelectedStage((prev) => (prev === id ? null : id));
    setShowStageTech(proMode);
  };

  return (
    <section className="card pipe-schematic-card" data-testid="pipeline-schematic">
      <div className="pipe-schematic-head">
        <div>
          <h3 className="section-title">
            {t("Path from Idea to Capital", "Путь стратегии от идеи до капитала")}
          </h3>
          <div className="section-sub">
            {t(
              "Click any step to read how it works and view its rules",
              "Нажмите на любой шаг, чтобы прочитать простым языком, что на нём происходит",
            )}
          </div>
        </div>
      </div>

      <div className="pipe-steps-strip" role="tablist" aria-label={t("Pipeline stages", "Этапы конвейера")}>
        {mainStages.map((stage) => {
          const isSelected = selectedStage === stage.id;
          const isLiveCurrent = currentStageId === stage.id;
          return (
            <button
              key={stage.id}
              type="button"
              role="tab"
              aria-selected={isSelected}
              data-testid={`pipeline-stage-${stage.id}`}
              className={[
                "pipe-step-card",
                `pipe-tone-${stage.tone}`,
                isSelected ? "pipe-node-selected" : "",
                isLiveCurrent ? "pipe-node-live" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onClick={() => handleStageClick(stage.id)}
            >
              <div className="pipe-step-top">
                <span className="pipe-step-num mono">{stage.stepNum}</span>
                {isLiveCurrent && (
                  <span className="pipe-node-here">{t("NOW", "СЕЙЧАС")}</span>
                )}
              </div>
              <div className="pipe-step-name">
                {lang === "ru" ? stage.titleRu : stage.titleEn}
              </div>
              <div className="pipe-step-status">{stage.statusText}</div>
            </button>
          );
        })}
      </div>

      {/* Quiet 1-line Auto-Protection Row (replaces red dashed SVG schematic & formula wall) */}
      <button
        type="button"
        data-testid="pipeline-stage-safety"
        aria-pressed={selectedStage === "safety"}
        className={`pipe-shield-row ${selectedStage === "safety" ? "pipe-shield-row-active" : ""}`}
        onClick={() => handleStageClick("safety")}
      >
        <span>
          🛡️{" "}
          <strong>
            {t("Auto-Protection:", "Авто-защита:")}
          </strong>{" "}
          <span className="muted">
            {t(
              "models that breach the quarantine rules receive zero weight",
              "вес модели обнуляется при срабатывании условий карантина",
            )}
          </span>
        </span>
        <span className={`badge ${quarantined > 0 ? "badge-warn" : "badge-ok"} mono`}>
          {safetyStage?.statusText}
        </span>
      </button>

      {/* On-Click Stage Explanation Card */}
      {activeStageSpec && (
        <div
          className={`pipe-inspector pipe-inspector-${activeStageSpec.tone}`}
          data-testid="pipeline-stage-inspector"
        >
          <div className="pipe-inspector-head">
            <div className="pipe-inspector-title-wrap">
              <span className="pipe-inspector-step mono">{activeStageSpec.stepNum}</span>
              <div>
                <h4 className="pipe-inspector-title">
                  {lang === "ru" ? activeStageSpec.titleRu : activeStageSpec.titleEn}
                </h4>
                <div className="pipe-inspector-sub">
                  {lang === "ru" ? activeStageSpec.summaryRu : activeStageSpec.summaryEn}
                </div>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setSelectedStage(null)}
            >
              {t("Close ✕", "Закрыть ✕")}
            </button>
          </div>

          <div className="pipe-outcomes">
            <div className="pipe-outcome pipe-outcome-pass">
              <span className="pipe-outcome-tag">{t("NEXT", "ДАЛЬШЕ")}</span>
              <span>{lang === "ru" ? activeStageSpec.passOutcomeRu : activeStageSpec.passOutcomeEn}</span>
            </div>
            <div className="pipe-outcome pipe-outcome-fail">
              <span className="pipe-outcome-tag">{t("IF FAILED", "ПРИ СБОЕ")}</span>
              <span>{lang === "ru" ? activeStageSpec.failOutcomeRu : activeStageSpec.failOutcomeEn}</span>
            </div>
          </div>

          <div style={{ marginTop: 10 }}>
            <button type="button" className="btn btn-sm" data-testid="pipeline-stage-tech-toggle" aria-expanded={showStageTech} onClick={() => setShowStageTech((v) => !v)}>
              {showStageTech ? t("Hide thresholds ▴", "Скрыть точные пороги ▴") : t("Details: exact thresholds ▾", "Подробнее: точные пороги ▾")}
            </button>
          </div>

          {showStageTech && (
            <div className="pipe-gates-grid" style={{ marginTop: 10, marginBottom: 0 }}>
              {activeStageSpec.gates.map((gate, i) => (
                <div key={`${activeStageSpec.id}-g-${i}`} className={`pipe-gate-card pipe-gate-${gate.state}`}>
                  <div className="pipe-gate-top">
                    <span className="pipe-gate-status" aria-hidden="true">
                      {gate.state === "pass" ? "✓" : gate.state === "warn" ? "!" : "◷"}
                    </span>
                    <span className="pipe-gate-name">
                      {lang === "ru" ? gate.labelRu : gate.labelEn}
                    </span>
                    {gate.liveValue && <span className="pipe-gate-val mono">{gate.liveValue}</span>}
                  </div>
                  <div className="pipe-gate-rule">
                    {lang === "ru" ? gate.ruleRu : gate.ruleEn}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
