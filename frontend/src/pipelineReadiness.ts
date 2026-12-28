import { fmtInt, fmtPct, fmtUsd, fx, num } from "./helpers";
import type { PromotedAlphaPoolGraduation, PromotedAlphaPoolSummary } from "./types";

/** Thresholds of the pool (stage caps and hours) and of a single model inside it (hours, t-stat, quarantine). */
export interface PipelineLimits {
  sbCap: number;
  coreCap: number;
  sbHours: number;
  coreHours: number;
  modelSbHours: number;
  modelCoreHours: number;
  sandboxMinTstat: number;
  coreMinTstat: number;
  quarantineMaxDd: number;
  quarantineMaxBtcCorr: number;
}

export function pipelineLimits(pool: PromotedAlphaPoolSummary | null): PipelineLimits {
  const sandbox = pool?.graduation?.sandbox_thresholds;
  const core = pool?.graduation?.core_thresholds;
  const evidence = pool?.evidence_thresholds;
  return {
    sbCap: sandbox?.cap_weight_pct ?? 6,
    coreCap: core?.cap_weight_pct ?? 15,
    sbHours: sandbox?.min_hours ?? 168,
    coreHours: core?.min_hours ?? 336,
    modelSbHours: evidence?.sandbox_min_hours ?? 168,
    modelCoreHours: evidence?.core_min_hours ?? 336,
    sandboxMinTstat: evidence?.sandbox_min_tstat ?? 1,
    coreMinTstat: evidence?.core_min_tstat ?? 2.9,
    quarantineMaxDd: pool?.policy?.quarantine_max_dd_pct ?? 6,
    quarantineMaxBtcCorr: pool?.policy?.quarantine_max_abs_btc_corr ?? 0.5,
  };
}

interface ReadinessRow {
  id: string;
  labelEn: string;
  labelRu: string;
  currentText: string;
  targetText: string;
  passed: boolean;
  code?: string;
}

/** Admission is decided by the worker. Local comparisons support older API snapshots only. */
export function buildReadinessRows(grad: PromotedAlphaPoolGraduation | null, lang: "en" | "ru"): ReadinessRow[] {
  if (!grad) return [];
  const core = grad.next_stage === "core" || grad.stage === "core";
  const req = core ? grad.core_thresholds : grad.sandbox_thresholds;
  if (!req) return [];
  const results = grad.gate_results;
  const rows: ReadinessRow[] = [];
  function add(
    id: string, labelEn: string, labelRu: string, currentText: string, targetText: string,
    legacyPass: boolean, reason: RegExp,
  ) {
    const code = grad?.blocking_reasons?.find((item) => reason.test(item));
    const passed = results ? results[id] === true : legacyPass && !code;
    rows.push({ id, labelEn, labelRu, currentText, targetText, passed, code });
  }

  const hr = lang === "ru" ? "ч" : "h";
  const hours = num(grad.sleeve_live_hours);
  const count = core ? grad.core_active_models : grad.sandbox_or_core_active_models;
  const start = num(grad.starting_capital_usd);
  const floor = start == null ? null : Math.max(start, num(grad.epoch_start_equity_usd) ?? 0);
  const equity = num(grad.equity_usd);
  const sharpe = num(grad.sleeve_sharpe);
  const tstat = num(grad.sleeve_tstat);
  const dd = num(grad.trailing_dd_pct);
  const beta = num(grad.net_btc_beta);
  const obs = num(grad.obs_count);
  const share = num(grad.max_model_share);
  const baseLimit = num(grad.max_single_model_share);
  const limit = num(grad.effective_model_share_limit) ?? baseLimit;

  add("live_hours", "Live track record", "Время наблюдения", hours == null ? "—" : fx(hours, 0, hr),
    fx(req.min_hours, 0, hr), hours != null && hours >= req.min_hours, /^live_hours/);
  add("clean_obs", "Valid observations", "Наблюдения без пропусков", obs == null ? "—" : fmtInt(obs),
    req.min_observations == null ? "—" : fmtInt(req.min_observations), false, /^clean_obs/);
  add("tier_models", core ? "Core models" : "Sandbox + Core", core ? "Модели Core" : "Sandbox + Core",
    fmtInt(count), fmtInt(req.min_models), count >= req.min_models, /^(sandbox|core)_models/);
  add("active_models", "Active signals", "Активные сигналы", fmtInt(grad.active_models),
    fmtInt(req.min_active_models), grad.active_models >= req.min_active_models, /^active_models/);
  add("positions", "Open positions", "Открытые позиции", fmtInt(grad.positions_count), ">0",
    grad.positions_count > 0, /^no_open_positions/);
  add("equity", "Paper account in profit", "Бумажный счёт в плюсе", equity == null ? "—" : fmtUsd(equity),
    floor == null ? "—" : `>${fmtUsd(floor)}`, equity != null && floor != null && equity > floor,
    /^(equity_|missing_sleeve_equity)/);
  add("sharpe", "Return stability (Sharpe)", "Стабильность дохода (Sharpe)", sharpe == null ? "—" : fx(sharpe, 2),
    `≥${fx(req.min_sharpe, 2)}`, sharpe != null && sharpe >= req.min_sharpe, /^sharpe/);
  if (req.min_tstat != null || results?.evidence != null) {
    const minT = req.min_tstat ?? 0;
    add("evidence", "Evidence of profit (t-statistic)", "Доказанность прибыли (t-статистика)",
      tstat == null ? "—" : fx(tstat, 2), `≥${fx(minT, 1)}`, tstat != null && tstat >= minT, /^tstat/);
  }
  add("drawdown", "Maximum drawdown", "Максимальная просадка", dd == null ? "—" : fmtPct(Math.abs(dd), 2, false),
    `<${fmtPct(req.max_dd_pct, 2, false)}`, dd != null && Math.abs(dd) < req.max_dd_pct, /^(dd|trailing_dd)/);
  add("btc_beta", "Absolute BTC beta", "Модуль беты к BTC", beta == null ? "—" : (Math.abs(beta) < 0.01 ? "0" : fx(Math.abs(beta), 2)),
    `≤${fx(req.max_abs_btc_beta, 2)}`, beta != null && Math.abs(beta) <= req.max_abs_btc_beta, /^btc_beta/);
  if (results?.concentration != null) {
    // Two or three models cannot fit under the usual limit, so the gate lets them split the pool equally.
    const usual = limit != null && baseLimit != null && limit > baseLimit + 1e-6 ? fmtPct(100 * baseLimit, 2, false) : null;
    const noteEn = usual ? ` (2–3 models split equally, usually ≤${usual})` : "";
    const noteRu = usual ? ` (2–3 модели делят поровну, обычно ≤${usual})` : "";
    const shadowUnisolated = (grad.blocking_reasons?.includes("shadow_models_unisolated") ?? false) && results.concentration !== true;
    add(
      "concentration",
      shadowUnisolated ? "Largest model share (Shadow unisolated)" : `Largest model share${noteEn}`,
      shadowUnisolated ? "Макс. доля модели (Shadow не изолирован)" : `Макс. доля модели${noteRu}`,
      share == null ? "—" : fmtPct(100 * share, 2, false),
      limit == null ? "—" : `≤${fmtPct(100 * limit, 2, false)}`,
      false,
      /^(invalid_model_allocation|shadow_models_unisolated)/,
    );
  }
  add("integrity", "Data integrity and freshness", "Целостность и свежесть данных",
    results?.integrity ? "✓" : "—", "✓", false, /^integrity_errors/);
  if (results?.disabled != null) {
    add("disabled", "Promotion enabled", "Допуск включён", "—", "✓", false, /^graduation_disabled/);
  }
  return rows;
}
