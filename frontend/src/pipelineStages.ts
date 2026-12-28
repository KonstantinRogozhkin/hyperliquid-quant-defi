import { fmtInt, fmtPct, fx } from "./helpers";
import type { PipelinePoolStats } from "./pipelineCounts";
import { splitIntegrityErrors } from "./pipelineDailyStats";
import type { PipelineLimits } from "./pipelineReadiness";
import type { PromotedAlphaPoolSummary } from "./types";

export type PipelineStageId =
  | "discovery"
  | "t0_novelty"
  | "oos_ladder"
  | "ci_airlock"
  | "shadow"
  | "sandbox"
  | "core"
  | "safety";

interface StageGateItem {
  labelEn: string;
  labelRu: string;
  ruleEn: string;
  ruleRu: string;
  liveValue?: string;
  state: "spec" | "pass" | "pending" | "warn";
}

export interface StageSpec {
  id: PipelineStageId;
  stepNum: string;
  zone: "research" | "airlock" | "capital" | "safety";
  tone: "indigo" | "cyan" | "sky" | "violet" | "amber" | "teal" | "emerald" | "red";
  titleEn: string;
  titleRu: string;
  statusText: string;
  summaryEn: string;
  summaryRu: string;
  passOutcomeEn: string;
  passOutcomeRu: string;
  failOutcomeEn: string;
  failOutcomeRu: string;
  gates: StageGateItem[];
}

/** The path of a model from an idea to fund capital: seven stages plus the quarantine loop, with live pool values. */
export function buildPipelineStages({
  pool,
  counts,
  limits,
  readinessPassed,
  readinessTotal,
  t,
}: {
  pool: PromotedAlphaPoolSummary | null;
  counts: PipelinePoolStats;
  limits: PipelineLimits;
  readinessPassed: number;
  readinessTotal: number;
  t: (en: string, ru: string) => string;
}): StageSpec[] {
  const grad = pool?.graduation ?? null;
  const risk = pool?.policy;
  const evidence = pool?.evidence_thresholds ?? null;
  const sbReq = grad?.sandbox_thresholds;
  const coreReq = grad?.core_thresholds;
  const capacity = pool?.policy?.max_active_models ?? 25;
  const trials = Math.min(capacity, pool?.policy?.max_ensemble_models ?? capacity);
  const { sbCap, coreCap, sbHours, modelSbHours, modelCoreHours } = limits;
  const hSuffix = t("h", "ч");
  const { pendingTickOnly, blockingErrors } = splitIntegrityErrors(pool?.integrity_errors);
  const integrityOk = pool != null && blockingErrors.length === 0 && !pendingTickOnly;
  const occupied = counts.shadow + counts.sandbox + counts.core;
  return [
    {
      id: "discovery",
      stepNum: "1",
      zone: "research",
      tone: "indigo",
      titleEn: "Idea Generation",
      titleRu: "Поиск идей",
      statusText: t(`${counts.directionsCount} families`, `${counts.directionsCount} направлений`),
      summaryEn:
        "Autonomous search generates market-neutral long/short ideas on Hyperliquid hourly data without looking ahead.",
      summaryRu:
        "Система ищет рыночно-нейтральные идеи (покупка сильных против продажи слабых монет) строго по прошлым часовым данным.",
      passOutcomeEn: "Candidate moves to stress & duplicate testing.",
      passOutcomeRu: "Идея переходит на стресс-тест комиссиями и задержкой.",
      failOutcomeEn: "Weak or biased drafts are discarded immediately.",
      failOutcomeRu: "Слабые идеи отбрасываются сразу.",
      gates: [
        {
          labelEn: "Model families in the pool",
          labelRu: "Направления в пуле",
          ruleEn: "The research queue is tracked separately in ResearchLAB Compute.",
          ruleRu: "Очередь поиска отслеживается отдельно в ResearchLAB Compute.",
          liveValue: fmtInt(counts.directionsCount),
          state: "spec",
        },
        {
          labelEn: "Market-Neutral Basket",
          labelRu: "Нейтральная корзина",
          ruleEn: "Balanced long/short exposure · ≤12% per coin",
          ruleRu: "Сбалансированный лонг и шорт · не более 12% на монету",
          state: "spec",
        },
      ],
    },
    {
      id: "t0_novelty",
      stepNum: "2",
      zone: "research",
      tone: "cyan",
      titleEn: "Stress & Novelty",
      titleRu: "Стресс-тест",
      statusText: t("No clones", "Отсев клонов"),
      summaryEn:
        "Tests each candidate against delayed execution, doubled fees, unseen coins, and rejects duplicates of existing models.",
      summaryRu:
        "Проверяем, выживает ли стратегия при задержке входа, повышенных комиссиях и на новых монетах, а дубликаты отсеиваем.",
      passOutcomeEn: "Strategy is locked for real-time market verification.",
      passOutcomeRu: "Модель отправляется на проверку реальным рынком.",
      failOutcomeEn: "Overfit models and clones never enter the pool.",
      failOutcomeRu: "Переобученные модели и копии в пул не попадают.",
      gates: [
        {
          labelEn: "Delay & Fee Stress",
          labelRu: "Стресс задержкой и комиссией",
          ruleEn: "Lag +1h/+2h · 10 bps fees · split-period stability",
          ruleRu: "Задержка входа +1ч/+2ч · комиссия 10 bps · стабильность на разных периодах",
          state: "spec",
        },
        {
          labelEn: "Unseen Coins & Uniqueness",
          labelRu: "Новые монеты и уникальность",
          ruleEn: "Out-of-universe generalization · novelty angle ≥45°",
          ruleRu: "Работа на новых монетах · отличие от других моделей (угол ≥45°)",
          state: "spec",
        },
      ],
    },
    {
      id: "oos_ladder",
      stepNum: "3",
      zone: "research",
      tone: "sky",
      titleEn: "Real-Time OOS Hold",
      titleRu: "Проверка рынком",
      statusText: `${fmtInt(counts.oos1d)} ${t("passed", "прошли")}`,
      summaryEn:
        "After code freeze, the strategy is judged only on genuinely new future market hours: 1 day, then 7 days, then 14 days.",
      summaryRu:
        "Код модели замораживается, и она сдаёт экзамен на реальных новых данных рынка: через 1 день, 7 дней и 14 дней.",
      passOutcomeEn: "After the one-day check, admission depends on the next sync and available slots.",
      passOutcomeRu: "После суточной проверки для входа в Shadow нужны синхронизация и свободное место.",
      failOutcomeEn: "Model is automatically retired on the next daily sync.",
      failOutcomeRu: "Модель автоматически списывается при следующем обновлении.",
      gates: [
        {
          labelEn: "Checkpoint 1d (Fail-Closed)",
          labelRu: "Экзамен 1 день",
          ruleEn: "≥18h live bars · Return > -2.5% · DD > -4%",
          ruleRu: "Минимум 18 новых часов · Доходность > -2.5% · Просадка < 4%",
          liveValue: `${fmtInt(counts.oos1d)} ${t("passed", "прошли")}`,
          state: counts.oos1d > 0 ? "pass" : "pending",
        },
        {
          labelEn: "Checkpoint 7d (144h OOS)",
          labelRu: "Экзамен 7 дней (≥144ч OOS)",
          ruleEn: "Low correlation with pool (≤0.50) · positive Sharpe",
          ruleRu: "Низкое пересечение с пулом (≤0.50) и стабильный плюс",
          liveValue: `${fmtInt(counts.oos7d)} ${t("passed", "прошли")}`,
          state: counts.oos7d > 0 ? "pass" : "pending",
        },
        {
          labelEn: "Checkpoint 14d (288h OOS)",
          labelRu: "Экзамен 14 дней (≥288ч OOS)",
          ruleEn: "Two full weeks of out-of-sample durability",
          ruleRu: "Две недели стабильной работы на новом рынке",
          liveValue: `${fmtInt(counts.oos14d)} ${t("passed", "прошли")}`,
          state: counts.oos14d > 0 ? "pass" : "pending",
        },
        {
          labelEn: "Admitted on Backtests",
          labelRu: "Допущены по истории",
          ruleEn: "Passed 90–833 days of past data; no forward checkpoint yet",
          ruleRu: "Прошли проверку на 90–833 днях прошлых данных; форвард-экзамен ещё не сдан",
          liveValue: fmtInt(counts.backtestOnly),
          state: "spec",
        },
      ],
    },
    {
      id: "ci_airlock",
      stepNum: "4",
      zone: "airlock",
      tone: "violet",
      titleEn: "Security Airlock",
      titleRu: "Защита кода",
      statusText: integrityOk ? t("Verified", "Проверено") : pendingTickOnly ? t("Pending tick", "Ждёт тик") : t("Check!", "Ошибка!"),
      summaryEn: `Models run in an isolated sandbox without access to the internet, files, or wallet keys, capped at ${fmtInt(capacity)} best strategies.`,
      summaryRu: `Модели запускаются в закрытой песочнице без доступа к сети и ключам кошелька. В пуле не более ${fmtInt(capacity)} лучших стратегий.`,
      passOutcomeEn: "Verified bundle starts trading on the Shadow paper account.",
      passOutcomeRu: "Проверенный код запускается на бумажном счёте Shadow.",
      failOutcomeEn: "Release is blocked; live fund remains untouched.",
      failOutcomeRu: "Выпуск блокируется, рабочий пул остаётся нетронутым.",
      gates: [
        {
          labelEn: "Code Hash Verification",
          labelRu: "Проверка целостности кода",
          ruleEn: "Every file hash verified before execution",
          ruleRu: "Контрольная сумма каждого файла сверяется перед запуском",
          liveValue: integrityOk ? t("OK", "Норма") : pendingTickOnly ? t("Pending tick", "Ждёт тик") : `${fmtInt(blockingErrors.length)}`,
          state: integrityOk ? "pass" : pendingTickOnly ? "pending" : "warn",
        },
        {
          labelEn: "Active slots",
          labelRu: "Занято мест в пуле",
          ruleEn: "Quarantined models evicted first; live leaders protected",
          ruleRu: "Слабые модели уходят первыми, рабочие лидеры защищены",
          liveValue: `${fmtInt(occupied)} / ${fmtInt(capacity)}`,
          state: occupied <= capacity ? "pass" : "warn",
        },
      ],
    },
    {
      id: "shadow",
      stepNum: "5",
      zone: "capital",
      tone: "amber",
      titleEn: "Shadow Stage",
      titleRu: "Shadow · 0%",
      statusText: `${fmtInt(counts.shadow)} ${t("models", "моделей")}`,
      summaryEn:
        "Models run hourly on a paper account. The fund has no allocation to the pool during Shadow.",
      summaryRu:
        "Модели каждый час проходят проверку на бумажном счёте. В режиме Shadow доля пула в демофонде равна нулю.",
      passOutcomeEn: "Sandbox requires all pool checks to pass.",
      passOutcomeRu: "Для перехода в Sandbox нужны все проверки пула.",
      failOutcomeEn: "The pool stays in Shadow.",
      failOutcomeRu: "Пул остаётся в Shadow.",
      gates: [
        {
          labelEn: "Zero Fund Risk",
          labelRu: "Риск для фонда",
          ruleEn: "Fund allocation locked at 0% during Shadow",
          ruleRu: "Доля реального капитала жёстко равна 0%",
          liveValue: "0%",
          state: "pass",
        },
        {
          labelEn: `${fx(sbHours, 0, "h")} Live Proof`,
          labelRu: `Накопление ${fx(sbHours, 0, " ч")}`,
          ruleEn: `${fmtInt(readinessPassed)} of ${fmtInt(readinessTotal)} conditions met`,
          ruleRu: `Выполнено ${fmtInt(readinessPassed)} из ${fmtInt(readinessTotal)} условий`,
          liveValue: `${fx(grad?.sleeve_live_hours ?? 0, 0, hSuffix)} / ${fx(sbHours, 0, hSuffix)}`,
          state: (grad?.stage ?? "shadow") !== "shadow" ? "pass" : "pending",
        },
      ],
    },
    {
      id: "sandbox",
      stepNum: "6",
      zone: "capital",
      tone: "teal",
      titleEn: "Sandbox Stage",
      titleRu: `Sandbox · до ${fx(sbCap, 0, "%")}`,
      statusText: `${fmtInt(counts.sandbox)} ${t("models", "моделей")}`,
      summaryEn: `The model limit is ${fx(sbCap, 0, "%")} of the demo fund. Its risk policy may keep allocation at zero.`,
      summaryRu: `Лимит этапа составляет ${fx(sbCap, 0, "%")} демофонда. Политика риска может оставить долю нулевой.`,
      passOutcomeEn: "Core requires all additional checks to pass.",
      passOutcomeRu: "Для Core нужно пройти все дополнительные проверки.",
      failOutcomeEn: "The limit returns to zero on a failed Sandbox check.",
      failOutcomeRu: "При нарушении условия Sandbox лимит возвращается к нулю.",
      gates: [
        {
          labelEn: `Proven Models (${fx(modelSbHours, 0, "h")}+)`,
          labelRu: `Подтверждённые модели (${fx(modelSbHours, 0, "ч")}+)`,
          ruleEn: `At least ${fmtInt(sbReq?.min_models ?? 2)} models with live t ≥${fx(evidence?.sandbox_min_tstat ?? 1, 1)}`,
          ruleRu: `Минимум ${fmtInt(sbReq?.min_models ?? 2)} модели с доказанным плюсом (t ≥${fx(evidence?.sandbox_min_tstat ?? 1, 1)})`,
          liveValue: `${fmtInt(grad?.sandbox_or_core_active_models ?? 0)} / ${fmtInt(sbReq?.min_models ?? 2)}`,
          state: (grad?.sandbox_or_core_active_models ?? 0) >= (sbReq?.min_models ?? 2) ? "pass" : "pending",
        },
        {
          labelEn: "Drawdown Limit",
          labelRu: "Лимит просадки пула",
          ruleEn: `Drawdown <${fx(sbReq?.max_dd_pct ?? 4, 1, "%")} · positive equity`,
          ruleRu: `Просадка ниже ${fx(sbReq?.max_dd_pct ?? 4, 1, "%")} и общий плюс`,
          liveValue: grad?.trailing_dd_pct == null ? "—" : fmtPct(-grad.trailing_dd_pct, 2),
          state: (grad?.stage ?? "shadow") !== "shadow" ? "pass" : "pending",
        },
      ],
    },
    {
      id: "core",
      stepNum: "7",
      zone: "capital",
      tone: "emerald",
      titleEn: "Core Production",
      titleRu: `Core · до ${fx(coreCap, 0, "%")}`,
      statusText: `${fmtInt(counts.core)} ${t("models", "моделей")}`,
      summaryEn: `The Core limit is ${fx(coreCap, 0, "%")} of the demo fund, subject to its risk policy.`,
      summaryRu: `Лимит Core составляет ${fx(coreCap, 0, "%")} демофонда с учётом ограничений по риску.`,
      passOutcomeEn: "The pool keeps its research tier while all checks pass.",
      passOutcomeRu: "Пул сохраняет уровень при выполнении всех условий.",
      failOutcomeEn: "The next evaluation can lower the limit.",
      failOutcomeRu: "Следующая проверка может снизить лимит.",
      gates: [
        {
          labelEn: `Core Models (${fx(modelCoreHours, 0, "h")}+)`,
          labelRu: `Модели с историей ${fx(modelCoreHours / 24, 0)}+ дней`,
          ruleEn: `At least ${fmtInt(coreReq?.min_models ?? 3)} models with live t ≥${fx(evidence?.core_min_tstat ?? 2.9, 1)} (corrected for ${fmtInt(trials)} models tested at once)`,
          ruleRu: `Минимум ${fmtInt(coreReq?.min_models ?? 3)} модели с t ≥${fx(evidence?.core_min_tstat ?? 2.9, 1)} (с поправкой на ${fmtInt(trials)} моделей одновременно)`,
          liveValue: `${fmtInt(grad?.core_active_models ?? 0)} / ${fmtInt(coreReq?.min_models ?? 3)}`,
          state: (grad?.core_active_models ?? 0) >= (coreReq?.min_models ?? 3) ? "pass" : "pending",
        },
      ],
    },
    {
      id: "safety",
      stepNum: "🛡️",
      zone: "safety",
      tone: "red",
      titleEn: "Auto-Quarantine & Demotion Loop",
      titleRu: "Автоматическая защита и карантин",
      statusText:
        counts.quarantined > 0
          ? `${fmtInt(counts.quarantined)} ${t("quarantined", "в карантине")}`
          : t("None quarantined", "Нет моделей в карантине"),
      summaryEn:
        "The hourly check uses drawdown, BTC correlation, Sharpe and consecutive execution errors.",
      summaryRu:
        "Часовая проверка учитывает просадку, корреляцию с BTC, Sharpe и повторные ошибки расчёта.",
      passOutcomeEn: "Healthy models keep running.",
      passOutcomeRu: "Модели в пределах лимитов продолжают работу.",
      failOutcomeEn: "Quarantined models receive zero weight.",
      failOutcomeRu: "Вес модели в карантине равен нулю.",
      gates: [
        {
          labelEn: `Live Max DD ≥ ${fx(risk?.quarantine_max_dd_pct ?? 6, 1, "%")}`,
          labelRu: `Просадка модели ≥ ${fx(risk?.quarantine_max_dd_pct ?? 6, 1, "%")}`,
          ruleEn: `Drawdown and BTC checks start after ${fx(risk?.quarantine_min_hours_dd ?? 72, 0, "h")}`,
          ruleRu: `Проверка просадки и связи с BTC после ${fx(risk?.quarantine_min_hours_dd ?? 72, 0, "ч")}`,
          liveValue: `${fmtInt(counts.quarantined)} ${t("triggered", "сработало")}`,
          state: counts.quarantined > 0 ? "warn" : "pass",
        },
        {
          labelEn: "Rolling Sharpe",
          labelRu: "Скользящий Sharpe",
          ruleEn: `Below ${fx(risk?.quarantine_min_rolling_sharpe ?? -0.5, 2)} after ${fx(risk?.quarantine_min_hours_sharpe ?? 168, 0, "h")}`,
          ruleRu: `Ниже ${fx(risk?.quarantine_min_rolling_sharpe ?? -0.5, 2)} после ${fx(risk?.quarantine_min_hours_sharpe ?? 168, 0, "ч")}`,
          state: "spec",
        },
      ],
    },
  ];
}
