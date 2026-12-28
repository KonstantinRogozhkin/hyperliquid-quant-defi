import { fmtBeta, fmtPct, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import { extractCohortDateUtc } from "../pipelineDailyStats";
import { directionLabel, humanizeModelName, modelStatus, oosStageShort } from "../pipelineModelLabels";
import { stageVerificationTip } from "../pipelineModelTable";
import type { PipelineLimits } from "../pipelineReadiness";
import { formatQuarantineReason } from "../pipelineReasonLabels";
import type { PromotedAlphaPoolModel } from "../types";
import { DetailFacts, DetailKpi, DetailModal } from "./DetailModal";
import { Tip } from "./Tooltip";

export function tierBadgeClass(m: PromotedAlphaPoolModel): string {
  if (m.quarantined) return "badge-warn";
  if (m.effective_tier === "core") return "badge-ok";
  if (m.effective_tier === "sandbox") return "badge-cyan";
  return "";
}

/** Everything known about one model of the pool: live result, evidence, admission checks and identity. */
export function PipelineModelModal({
  model,
  proMode,
  limits,
  onClose,
}: {
  model: PromotedAlphaPoolModel;
  proMode: boolean;
  limits: PipelineLimits;
  onClose: () => void;
}) {
  const { lang, t } = useLang();
  const hSuffix = t("h", "ч");
  const live = model.live_hours > 0;
  const observed = model.status !== "retired" && !model.capacity_excluded;
  // A Shadow model works towards Sandbox, a model already there towards Core.
  const toCore = model.effective_tier === "sandbox" || model.effective_tier === "core";
  const nextTier = toCore ? "Core" : "Sandbox";
  const targetHours = toCore ? limits.modelCoreHours : limits.modelSbHours;
  const targetTstat = toCore ? limits.coreMinTstat : limits.sandboxMinTstat;

  return (
    <DetailModal
      title={humanizeModelName(model.name)}
      testId="pipeline-model-modal"
      onClose={onClose}
      badges={
        <>
          <span className={`badge ${tierBadgeClass(model)}`}>{modelStatus(model, lang)}</span>
          <span className="badge badge-cyan">{directionLabel(model.direction, lang)}</span>
          {model.pinned && <span className="badge badge-ok">{t("Pinned", "Закреплена")}</span>}
          <Tip text={stageVerificationTip(model.stage_verified, lang)} focusable={false}>
            <span className="badge">{oosStageShort(model.stage_verified, lang)}</span>
          </Tip>
        </>
      }
    >
      {model.quarantined && model.quarantine_reason && (
        <div className="dm-verdict dm-verdict-warn pipe-modal-note">
          <strong>{t("Quarantine trigger:", "Причина карантина:")}</strong>{" "}
          {formatQuarantineReason(model.quarantine_reason, lang)}
          {proMode && <> <code className="dm-code">{model.quarantine_reason}</code></>}
        </div>
      )}
      {model.status === "retired" && (
        <div className="dm-verdict dm-verdict-info pipe-modal-note">
          {t("The model is retired and no longer tested.", "Модель снята из пула и больше не проверяется.")}
        </div>
      )}
      {model.status !== "retired" && model.capacity_excluded && (
        <div className="dm-verdict dm-verdict-info pipe-modal-note">
          {t("The model waits for a free slot in the pool.", "Модель ждёт свободного места в пуле.")}
        </div>
      )}

      <div className="dm-kpis">
        <DetailKpi
          label={t("Live return", "Доходность в тесте")}
          tip={t("Paper-trading return since the model entered the pool.", "Доходность на бумажном счёте с момента попадания в пул.")}
          value={live ? fmtPct(model.live_total_return_pct, 2) : "—"}
          cls={live ? signCls(model.live_total_return_pct) : ""}
          sub={
            model.forward_1d_return_pct != null
              ? `${t("First day", "Первые сутки")} ${fmtPct(model.forward_1d_return_pct)}`
              : undefined
          }
        />
        <DetailKpi
          label={t("Max drawdown", "Макс. просадка")}
          tip={t("Largest fall from a peak during the live test.", "Самое большое падение от пика за время проверки.")}
          value={live ? fmtPct(model.live_max_dd_pct, 2, false) : "—"}
          sub={`${t("quarantine at", "карантин при")} -${fx(limits.quarantineMaxDd, 1, "%")}`}
        />
        <DetailKpi
          label={t("Time tested", "Время проверки")}
          tip={t(`Hours of live observation against the ${nextTier} requirement.`, `Часы живого наблюдения относительно порога ${nextTier}.`)}
          value={observed ? `${fx(model.live_hours, 0, hSuffix)} / ${fx(targetHours, 0, hSuffix)}` : "—"}
          progressPct={observed && targetHours > 0 ? (100 * model.live_hours) / targetHours : undefined}
        />
        <DetailKpi
          testId="pipeline-modal-tstat"
          label={t("Evidence (t)", "Доказанность (t)")}
          tip={t("t-statistic of the live return: how far the profit is from pure luck.", "t-статистика живой доходности: насколько прибыль отличается от случайности.")}
          value={model.live_tstat != null ? fx(model.live_tstat, 2) : "—"}
          sub={t(`${nextTier} needs ≥${fx(targetTstat, 1)}`, `для ${nextTier} нужно ≥${fx(targetTstat, 1)}`)}
        />
        <DetailKpi
          label={t("Live Sharpe", "Sharpe в тесте")}
          tip={t("Annualised return per unit of risk in the live test.", "Годовая доходность на единицу риска в живой проверке.")}
          value={model.live_sharpe != null ? fx(model.live_sharpe, 2) : "—"}
        />
        <DetailKpi
          label={t("Share in pool", "Доля в пуле")}
          tip={t("Weight of the model inside the pool, not inside the fund.", "Вес модели внутри пула, а не внутри фонда.")}
          value={model.ensemble_share > 0 ? fmtPct(model.ensemble_share * 100, 1, false) : "0%"}
          sub={model.active_signal ? t("signal is active", "сигнал активен") : t("no signal now", "сейчас без сигнала")}
        />
      </div>

      <div className="sd-grid-2">
        <DetailFacts
          title={t("Research before admission", "Проверка до допуска")}
          rows={[
            [t("Passed check", "Пройденная проверка"), oosStageShort(model.stage_verified, lang)],
            [t("Sharpe with 1h delay (T0)", "Sharpe с задержкой 1ч (T0)"), fx(model.t0_lag1h_sharpe, 2)],
            [t("Sharpe on unseen coins (OOU)", "Sharpe на новых монетах (OOU)"), fx(model.oou_stressed_sharpe, 2)],
            [t("Difference from other models", "Отличие от других моделей"), model.novelty_deg != null ? `${fx(model.novelty_deg, 0)}°` : "—"],
          ]}
        />
        <DetailFacts
          title={t("About the model", "О модели")}
          rows={[
            [t("Added (UTC)", "Добавлена (UTC)"), extractCohortDateUtc(model.promoted_at_utc)],
            [t("Correlation with BTC", "Корреляция с BTC"), model.live_btc_corr != null ? fmtBeta(model.live_btc_corr) : "—"],
            [t("Internal name", "Внутреннее имя"), <code key="name">{model.name}</code>],
            ["ID", <code key="id">{model.public_id}</code>],
            ...(model.code_sha256 ? [["SHA", <code key="sha">{model.code_sha256}</code>] as const] : []),
          ]}
        />
      </div>
    </DetailModal>
  );
}
