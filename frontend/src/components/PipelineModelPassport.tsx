import { useEffect, useState } from "react";
import { fmtBeta, fmtPct, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import { directionLabel, humanizeModelName, modelStatus, oosStageShort } from "../pipelineModelLabels";
import { stageVerificationTip } from "../pipelineModelTable";
import { formatQuarantineReason } from "../pipelineReasonLabels";
import type { PromotedAlphaPoolModel } from "../types";
import { Tip } from "./Tooltip";

export function tierBadgeClass(m: PromotedAlphaPoolModel): string {
  if (m.quarantined) return "badge-warn";
  if (m.effective_tier === "core") return "badge-ok";
  if (m.effective_tier === "sandbox") return "badge-cyan";
  return "";
}

export function PipelineModelPassport({
  model,
  proMode,
  modelSbHours,
  sandboxMinTstat,
  coreMinTstat,
  quarantineMaxDd,
  onClose,
}: {
  model: PromotedAlphaPoolModel;
  proMode: boolean;
  modelSbHours: number;
  sandboxMinTstat: number;
  coreMinTstat: number;
  quarantineMaxDd: number;
  onClose: () => void;
}) {
  const { lang, t } = useLang();
  const hSuffix = t("h", "ч");
  const [showTech, setShowTech] = useState(proMode);
  useEffect(() => {
    setShowTech(proMode);
  }, [proMode]);

  return (
    <aside className="pipe-passport-inline" data-testid="pipeline-model-passport">
      <div className="pipe-passport-head">
        <div>
          <div className="pipe-passport-tags" style={{ marginBottom: 4 }}>
            <span className="badge badge-cyan">{directionLabel(model.direction, lang)}</span>
            {model.pinned && (
              <span className="badge badge-ok" data-testid="pipeline-passport-pinned">
                {t("Pinned", "Закреплена")}
              </span>
            )}
            <span className={`badge ${tierBadgeClass(model)}`}>{modelStatus(model, lang)}</span>
            <Tip text={stageVerificationTip(model.stage_verified, lang)} focusable={false}>
              <span className="badge">{oosStageShort(model.stage_verified, lang)}</span>
            </Tip>
            {model.forward_1d_return_pct != null && (
              <span className={signCls(model.forward_1d_return_pct)}>
                {t("First day", "Первые сутки")} {fmtPct(model.forward_1d_return_pct)}
              </span>
            )}
          </div>
          <h4 className="pipe-passport-name">
            {humanizeModelName(model.name)}{" "}
            <span className="mono muted" style={{ fontWeight: 400, fontSize: 12 }}>
              ({model.name})
            </span>
          </h4>
        </div>
        <button type="button" className="btn btn-sm" onClick={onClose}>
          {t("Close ✕", "Закрыть ✕")}
        </button>
      </div>

      {model.quarantined && model.quarantine_reason && (
        <div className="pipe-passport-alert">
          <strong>{t("Quarantine trigger:", "Причина карантина:")}</strong>{" "}
          <span>{formatQuarantineReason(model.quarantine_reason, lang)}</span>
          {proMode && (
            <>
              {" "}
              <code className="mono">({model.quarantine_reason})</code>
            </>
          )}
        </div>
      )}

      <div className="pipe-passport-summary-grid">
        <div className="pipe-pcell">
          <Tip
            text={t(
              "Cumulative paper-trading return accumulated after promotion.",
              "Накопленная доходность на бумажном счёте с момента попадания в пул.",
            )}
            focusable={false}
          >
            <span className="pipe-pcell-k">{t("Live Return", "Доходность в тесте")}</span>
          </Tip>
          <span className={`pipe-pcell-v mono ${model.live_hours > 0 ? signCls(model.live_total_return_pct) : "muted"}`}>
            {model.live_hours > 0 ? fmtPct(model.live_total_return_pct, 2) : "—"}
          </span>
        </div>

        <div className="pipe-pcell">
          <Tip
            text={t(
              `Worst peak-to-trough drop during live verification. Auto-quarantine triggers at -${fx(quarantineMaxDd, 1, "%")}.`,
              `Максимальная просадка от пика во время проверки. Авто-карантин при -${fx(quarantineMaxDd, 1, "%")}.`,
            )}
            focusable={false}
          >
            <span className="pipe-pcell-k">{t("Max Drawdown", "Макс. просадка")}</span>
          </Tip>
          <span className="pipe-pcell-v mono">
            {model.live_hours > 0 ? fmtPct(model.live_max_dd_pct, 2, false) : "—"}
          </span>
        </div>

        <div className="pipe-pcell">
          <Tip
            text={t(
              "Live hourly observations collected toward the Sandbox evidence requirement.",
              "Количество живых часовых наблюдений относительно порога Sandbox.",
            )}
            focusable={false}
          >
            <span className="pipe-pcell-k">{t("Time Tested", "Время проверки")}</span>
          </Tip>
          <span className="pipe-pcell-v mono">
            {fx(model.live_hours, 0, hSuffix)} / {fx(modelSbHours, 0, hSuffix)}
          </span>
        </div>

        <div className="pipe-pcell">
          <Tip
            text={t(
              `One-sided t-statistic of live returns. Sandbox requires ≥${fx(sandboxMinTstat, 1)}, Core requires ≥${fx(coreMinTstat, 1)}.`,
              `Односторонняя t-статистика живой доходности. Для Sandbox нужно ≥${fx(sandboxMinTstat, 1)}, для Core ≥${fx(coreMinTstat, 1)}.`,
            )}
            focusable={false}
          >
            <span className="pipe-pcell-k">{t("Evidence (t)", "Доказанность (t)")}</span>
          </Tip>
          <span className="pipe-pcell-v mono" data-testid="pipeline-passport-tstat">
            {model.live_tstat != null ? fx(model.live_tstat, 2) : "—"}
            <span className="muted"> / ≥{fx(sandboxMinTstat, 1)}</span>
          </span>
        </div>

        <div className="pipe-pcell">
          <Tip
            text={t(
              "Current internal weight inside the promoted alpha pool ensemble.",
              "Текущая доля модели внутри ансамбля пула альф.",
            )}
            focusable={false}
          >
            <span className="pipe-pcell-k">{t("Share in Pool", "Доля в пуле")}</span>
          </Tip>
          <span className="pipe-pcell-v mono">
            {model.ensemble_share > 0 ? fmtPct(model.ensemble_share * 100, 1, false) : "0%"}
          </span>
        </div>
      </div>

      <div style={{ marginTop: 10 }}>
        <button
          type="button"
          className="btn btn-sm"
          data-testid="pipeline-passport-tech-toggle"
          aria-expanded={showTech}
          onClick={() => setShowTech((v) => !v)}
        >
          {showTech
            ? t("Hide technical metrics ▴", "Скрыть технические метрики ▴")
            : t("Details: technical metrics ▾", "Подробнее: технические метрики ▾")}
        </button>
      </div>

      {showTech && (
        <div className="pipe-passport-pro mono">
          <span>ID: {model.public_id}</span>
          <span>T0 Sharpe: {fx(model.t0_lag1h_sharpe, 2)}</span>
          <span>OOU Sharpe: {fx(model.oou_stressed_sharpe, 2)}</span>
          <span>
            {t("Novelty", "Новизна")}:{" "}
            {model.novelty_deg != null ? `${fx(model.novelty_deg, 0)}°` : "—"}
          </span>
          <span>BTC ρ: {model.live_btc_corr != null ? fmtBeta(model.live_btc_corr) : "—"}</span>
          {model.code_sha256 && <span>SHA: {model.code_sha256}</span>}
        </div>
      )}
    </aside>
  );
}
