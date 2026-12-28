import { useMemo, useState } from "react";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { PipelinePoolStats } from "../pipelineCounts";
import { buildReadinessRows, pipelineLimits } from "../pipelineReadiness";
import { buildPipelineStages, type PipelineStageId } from "../pipelineStages";
import type { AlphaPaperState, PaybackStrategyRow, PromotedAlphaPoolSummary, WorkspaceId } from "../types";
import { FundGoal } from "./FundPace";
import { PipelineDailyStatsTable } from "./PipelineDailyStatsTable";
import { PipelineIntegrityNotice } from "./PipelineIntegrityNotice";
import { PipelineModelTable } from "./PipelineModelTable";
import { PipelineStagesPanel } from "./PipelineStagesPanel";
import { PoolCounts } from "./PoolCounts";

type PoolPanel = "readiness" | "daily" | "stages";

/** Page 1 of the pipeline: state of the model pool and its table. Rules and statistics open on request, one at a time. */
export function PipelinePoolPage({
  pool,
  poolSleeve,
  fund,
  counts,
  proMode,
  onNavigate,
}: {
  pool: PromotedAlphaPoolSummary | null;
  poolSleeve: AlphaPaperState | null;
  fund?: PaybackStrategyRow;
  counts: PipelinePoolStats;
  proMode: boolean;
  onNavigate?: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { lang, t } = useLang();
  const [openPanel, setOpenPanel] = useState<PoolPanel | null>(null);
  const [selectedDate, setSelectedDate] = useState<string | null>(null);

  const grad = pool?.graduation ?? null;
  const models = pool?.models ?? [];
  const calibration = pool?.calibration ?? null;
  const fundContribution = pool?.fund_contribution ?? null;
  const limits = useMemo(() => pipelineLimits(pool), [pool]);
  const { sbCap, coreCap, sbHours, coreHours } = limits;
  const hSuffix = t("h", "ч");

  const readinessRows = useMemo(() => buildReadinessRows(grad, lang), [grad, lang]);
  const passedReadinessCount = readinessRows.filter((r) => r.passed).length;
  const stages = useMemo(
    () =>
      buildPipelineStages({
        pool,
        counts,
        limits,
        readinessPassed: passedReadinessCount,
        readinessTotal: readinessRows.length,
        t,
      }),
    [pool, counts, limits, passedReadinessCount, readinessRows.length, t],
  );
  const currentStageId: PipelineStageId =
    grad?.stage === "core" ? "core" : grad?.stage === "sandbox" ? "sandbox" : "shadow";

  const sleeveEq = num(pool?.sleeve_equity_usd) ?? num(poolSleeve?.equity_usd) ?? num(grad?.equity_usd);
  const sleeveRet = num(pool?.sleeve_total_return_pct) ?? num(poolSleeve?.total_return_pct);
  const capPct = num(grad?.cap_weight_pct) ?? 0;
  const actualApPct = num(grad?.autopilot_actual_weight_pct);
  const stageLabel =
    grad?.stage === "core" ? "Core" : grad?.stage === "sandbox" ? "Sandbox" : "Shadow";
  const stageToneCls =
    grad?.stage === "core" ? "pipe-pill-ok" : grad?.stage === "sandbox" ? "pipe-pill-cyan" : "pipe-pill-amber";
  const targetHours = grad?.stage === "shadow" ? sbHours : coreHours;
  const liveHours = num(grad?.sleeve_live_hours) ?? 0;
  const progressPct = grad?.gate_results && readinessRows.length
    ? (100 * passedReadinessCount) / readinessRows.length
    : (grad?.progress_pct ?? 0);
  const nextStageHuman =
    grad?.stage === "core"
      ? t("Max stage active", "Макс. уровень открыт")
      : grad?.stage === "sandbox"
        ? `Core (≤${fx(coreCap, 0, "%")})`
        : `Sandbox (≤${fx(sbCap, 0, "%")})`;

  const panelButtons: Array<{ id: PoolPanel; label: string }> = [
    {
      id: "readiness",
      label: t(
        `Conditions for ${nextStageHuman} (${fmtInt(passedReadinessCount)}/${fmtInt(readinessRows.length)})`,
        `Условия допуска (${fmtInt(passedReadinessCount)} из ${fmtInt(readinessRows.length)})`,
      ),
    },
    { id: "daily", label: t("Statistics by day", "Статистика по дням") },
    { id: "stages", label: t("How it works: stages 1–7", "Как работает: этапы 1–7") },
  ];

  return (
    <>
      <section className="card pipe-hero-clean">
        <div className="pipe-clean-header">
          <div className="pipe-clean-intro">
            <div className="pipe-hero-eyebrow">
              <span className={`pipe-live-pill ${stageToneCls}`} data-testid="pipeline-stage-pill">
                <span className="pipe-live-dot" aria-hidden="true" />
                {stageLabel} ({capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"})
              </span>
              <span className="pipe-quiet-count"><PoolCounts pool={pool} /></span>
            </div>

            <h2 className="pipe-clean-title">
              {t("Strategy Pipeline", "Конвейер стратегий")}
            </h2>
            <p className="pipe-clean-lead">
              {t(
                "The registry lists promoted models only. Stage limits apply to simulations. Demo fund allocations also depend on risk policy.",
                "В реестре видны модели, прошедшие отбор. Лимит этапа действует в симуляции. Долю в демофонде дополнительно ограничивает политика риска.",
              )}
            </p>
          </div>

          {/* Only 3 Essential Numbers */}
          <div className="pipe-kpi-trio" data-testid="pipeline-hero-metrics">
            <div className="pipe-kpi-box">
              <div className="pipe-kpi-label">{t("Demo fund allocation", "Доля в демофонде")}</div>
              <div className="pipe-kpi-val mono">
                {actualApPct === null ? "—" : fmtPct(actualApPct, 2, false)}
              </div>
              <div className="pipe-kpi-sub">
                {pool?.fund_policy_blocked
                  ? t("Risk policy excludes this pool", "Политика риска исключает пул")
                  : t("Actual allocation", "Фактическая доля")}
              </div>
            </div>

            <div className="pipe-kpi-box">
              <div className="pipe-kpi-label">{t("Paper Test Account", "Бумажный счёт теста")}</div>
              <div className="pipe-kpi-val mono">{sleeveEq !== null ? fmtUsd(sleeveEq) : "—"}</div>
              <div className="pipe-kpi-sub">
                <span className={signCls(sleeveRet)}>{sleeveRet !== null ? fmtPct(sleeveRet, 2) : "—"}</span>
                {" · "}
                {t("since start", "с начала теста")}
              </div>
            </div>

            <div className="pipe-kpi-box">
              <div className="pipe-kpi-label">{t("Observation period", "Время наблюдения")}</div>
              <div className="pipe-kpi-val mono">
                {fx(liveHours, 0, hSuffix)} / {fx(targetHours, 0, hSuffix)}
              </div>
              <div className="pipe-kpi-sub">
                {grad?.gate_results && t("Checks passed ", "Проверки пройдены на ")}
                {fx(progressPct, 0, "%")} · {nextStageHuman}
              </div>
              <div className="pipe-kpi-bar" aria-hidden="true">
                <div className="pipe-kpi-bar-fill" style={{ width: `${Math.min(100, Math.max(0, progressPct))}%` }} />
              </div>
            </div>
          </div>
        </div>

        <div className="pipe-meta-grid">
          {fund && <div className="pipe-clean-lead"><FundGoal row={fund} /></div>}
          {fundContribution && (
            <div className="pipe-clean-lead" data-testid="pipeline-fund-contribution">
              {t("Contribution to the fund since inception", "Вклад в демофонд с начала")}:{" "}
              <strong className={signCls(fundContribution.cum_pnl_usd)}>
                {fundContribution.cum_pnl_usd != null ? fmtSignedUsd(fundContribution.cum_pnl_usd) : "—"}
              </strong>
              {" · "}{t("allocation", "доля")} {fmtPct(fundContribution.actual_weight_pct ?? 0, 2, false)}
            </div>
          )}
        </div>
        {calibration && calibration.models > 0 && (
          <div
            className={`pipe-clean-lead ${calibration.research_predicts_live ? "" : "pipe-calibration-warn"}`}
            data-testid="pipeline-calibration"
          >
            <strong>{t("Research → live", "Исследование → жизнь")}:</strong>{" "}
            {t(
              `${fmtInt(calibration.models)} models with ${fx(calibration.min_live_hours, 0, "h")}+ live`,
              `${fmtInt(calibration.models)} моделей с ${fx(calibration.min_live_hours, 0, " ч")}+ в тесте`,
            )}
            {" · "}
            {t("average", "в среднем")}{" "}
            <span className={signCls(calibration.mean_live_return_pct)}>
              {calibration.mean_live_return_pct != null ? fmtPct(calibration.mean_live_return_pct, 2) : "—"}
            </span>
            {" · "}
            {t("in profit", "в плюсе")} {fmtInt(calibration.positive_live_models)} {t("of", "из")}{" "}
            {fmtInt(calibration.models)}
            {" · "}
            {t("research Sharpe vs live return", "связь исследовательского Sharpe с жизнью")}{" "}
            <span className="mono">
              ρ {calibration.corr_oou_sharpe_vs_live != null ? fx(calibration.corr_oou_sharpe_vs_live, 2) : "—"}
            </span>
            {". "}
            {calibration.research_predicts_live
              ? t("Research ranks models the way live trading does.", "Исследование ранжирует модели так же, как рынок.")
              : t(
                  "Research metrics do not predict live results yet, so tiers follow live evidence only.",
                  "Исследовательские метрики пока не предсказывают живой результат, поэтому уровни выдаются только по живой статистике.",
                )}
          </div>
        )}
        {counts.firstDayMeasured > 0 && (
          <div className="pipe-clean-lead" data-testid="pipeline-forward-outcomes">
            {t("First day on new data", "Первые сутки на новых данных")} ·{" "}
            <strong className={counts.firstDayLosses ? "neg" : ""}>
              {fmtInt(counts.firstDayLosses)} {t("of", "из")} {fmtInt(counts.firstDayMeasured)}
            </strong>{" "}
            {t(
              "active signals with data lost money. The first check allows a loss smaller than 2.5%.",
              "активных моделей с данными дали убыток. Первая проверка допускает потерю менее 2,5%.",
            )}
          </div>
        )}
        {pool?.evaluation_ms != null && (
          <div className="pipe-quiet-count">
            {t("Pool evaluation", "Расчёт пула")} {fx(pool.evaluation_ms / 1000, 2, t("s", "с"))}
            {" · "}{t("Deferred", "Отложено")} {fmtInt(pool.deferred_models ?? 0)}
          </div>
        )}
        <PipelineIntegrityNotice errors={pool?.integrity_errors} activeRegistryModels={counts.shadow + counts.sandbox + counts.core} />

        <div className="pipe-clean-actions">
          <div className="pipe-nav-links">
            {panelButtons.map(({ id, label }) => (
              <button
                key={id}
                type="button"
                className={`btn btn-sm ${openPanel === id ? "tab-active" : ""}`}
                data-testid={`pipeline-toggle-${id}`}
                aria-expanded={openPanel === id}
                onClick={() => setOpenPanel((prev) => (prev === id ? null : id))}
              >
                {label} {openPanel === id ? "▴" : "▾"}
              </button>
            ))}
          </div>

          {onNavigate && (
            <div className="pipe-nav-links">
              <button type="button" className="btn btn-sm" onClick={() => onNavigate("lab", "lab")}>
                {t("Open R&D Pool Table →", "Таблица пула в R&D →")}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => onNavigate("portfolio", "summary")}
              >
                {t("Autopilot Fund →", "Автопилот-фонд →")}
              </button>
            </div>
          )}
        </div>

        {openPanel === "readiness" && (
          <div className="pipe-disclosure-drawer" data-testid="pipeline-capital-vault">
            <div className="pipe-disclosure-summary">
              <strong>
                {t("3-Stage Capital Protection", "3-ступенчатая защита капитала")}:
              </strong>{" "}
              {t(
                `Shadow (0% fund risk) → Sandbox (after ${fx(sbHours, 0, hSuffix)}, up to ${fx(sbCap, 0, "%")}) → Core (after ${fx(coreHours, 0, hSuffix)}, up to ${fx(coreCap, 0, "%")}).`,
                `Shadow (0% риска) → Sandbox (после ${fx(sbHours, 0, hSuffix)}, до ${fx(sbCap, 0, "%")}) → Core (после ${fx(coreHours, 0, hSuffix)}, до ${fx(coreCap, 0, "%")}).`,
              )}
            </div>

            <div className="pipe-readiness-compact" data-testid="pipeline-readiness-checklist">
              {readinessRows.map((row) => (
                <div
                  key={row.id}
                  className={`pipe-ready-item ${row.passed ? "pipe-ready-pass" : "pipe-ready-wait"}`}
                >
                  <span className="pipe-ready-dot" aria-hidden="true">
                    {row.passed ? "✓" : "◷"}
                  </span>
                  <span className="pipe-ready-label">
                    {lang === "ru" ? row.labelRu : row.labelEn}
                    {proMode && row.code && <code className="pipe-ready-code">{row.code}</code>}
                  </span>
                  <span className="pipe-ready-nums mono">
                    <strong>{row.currentText}</strong>
                    <span className="muted"> / {row.targetText}</span>
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {openPanel === "stages" && (
        <PipelineStagesPanel stages={stages} currentStageId={currentStageId} quarantined={counts.quarantined} proMode={proMode} />
      )}
      {openPanel === "daily" && (
        <PipelineDailyStatsTable models={models} selectedDate={selectedDate} onSelectDate={setSelectedDate} />
      )}

      <PipelineModelTable
        models={models}
        counts={counts}
        proMode={proMode}
        selectedDate={selectedDate}
        onClearDate={() => setSelectedDate(null)}
        limits={limits}
      />
    </>
  );
}
