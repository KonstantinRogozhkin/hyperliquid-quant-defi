import { PoolCounts } from "./PoolCounts";
import { useEffect, useMemo, useState } from "react";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { buildReadinessRows } from "../pipelineReadiness";
import { countVerificationStages } from "../pipelineModelLabels";
import { splitIntegrityErrors } from "../pipelineDailyStats";
import { FundGoal } from "./FundPace";
import { PipelineDailyStatsTable } from "./PipelineDailyStatsTable";
import { PipelineIntegrityNotice } from "./PipelineIntegrityNotice";
import { PipelineForwardPaperCard } from "./PipelineForwardPaperCard";
import { PipelineModelTable } from "./PipelineModelTable";
import { PipelineQuickNav, type PipelineViewTab } from "./PipelineQuickNav";
import { useLang } from "../i18n";
import type { OverviewPayload, WorkspaceId } from "../types";

type PipelineStageId =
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

interface StageSpec {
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

export function StrategyPipelineWorkspace({
  data,
  proMode,
  onNavigate,
}: {
  data: OverviewPayload | null;
  proMode: boolean;
  onNavigate?: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { lang, t } = useLang();
  const pool = data?.promoted_alpha_pool_summary ?? null;
  const poolSleeve = data?.promoted_alpha_pool_paper ?? null;
  const grad = pool?.graduation ?? null;
  const models = pool?.models ?? [];
  const fund = data?.payback?.strategies?.find((row) => row.strategy_id === "autopilot");
  const capacity = pool?.policy?.max_active_models ?? 25;
  const trials = Math.min(capacity, pool?.policy?.max_ensemble_models ?? capacity);
  const risk = pool?.policy;
  const evidence = pool?.evidence_thresholds ?? null;
  const calibration = pool?.calibration ?? null;
  const fundContribution = pool?.fund_contribution ?? null;

  const currentStageId: PipelineStageId =
    grad?.stage === "core" ? "core" : grad?.stage === "sandbox" ? "sandbox" : "shadow";

  // Closed by default: details open ONLY when the user clicks a stage, readiness drawer, or model
  const [activeView, setActiveView] = useState<PipelineViewTab>("all");
  const [selectedStage, setSelectedStage] = useState<PipelineStageId | null>(null);
  const [showStageTech, setShowStageTech] = useState<boolean>(proMode);
  useEffect(() => {
    setShowStageTech(proMode);
  }, [proMode]);
  const [showReadinessDetails, setShowReadinessDetails] = useState<boolean>(false);
  const [selectedDate, setSelectedDate] = useState<string | null>(null);

  const counts = useMemo(() => {
    let waiting = 0;
    let shadow = 0;
    let sandbox = 0;
    let core = 0;
    let quarantined = 0;
    let firstDayMeasured = 0;
    let firstDayLosses = 0;
    const dirs = new Set<string>();

    for (const m of models) {
      if (m.status === "retired") {
        continue;
      }
      if (m.capacity_excluded) {
        waiting += 1;
      } else if (m.quarantined) {
        quarantined += 1;
      } else if (m.effective_tier === "core") {
        core += 1;
      } else if (m.effective_tier === "sandbox") {
        sandbox += 1;
      } else {
        shadow += 1;
      }
      if (m.active_signal) {
        const day = num(m.forward_1d_return_pct);
        if (day != null) {
          firstDayMeasured += 1;
          if (day < 0) firstDayLosses += 1;
        }
      }
      if (m.direction) dirs.add(m.direction);
    }

    return {
      waiting,
      total: pool?.total_models ?? models.length,
      retired: pool?.retired_models ?? models.filter((m) => m.status === "retired").length,
      firstDayMeasured,
      firstDayLosses,
      shadow,
      sandbox,
      core,
      quarantined,
      ...countVerificationStages(models),
      directionsCount: dirs.size,
    };
  }, [models, pool]);

  const sbReq = grad?.sandbox_thresholds;
  const coreReq = grad?.core_thresholds;
  const sbCap = sbReq?.cap_weight_pct ?? 6;
  const coreCap = coreReq?.cap_weight_pct ?? 15;
  const sbHours = sbReq?.min_hours ?? 168;
  const coreHours = coreReq?.min_hours ?? 336;
  // Per-model tiers (Shadow -> Sandbox -> Core inside the pool) have their own evidence thresholds.
  const modelSbHours = evidence?.sandbox_min_hours ?? 168;
  const modelCoreHours = evidence?.core_min_hours ?? 336;
  const hSuffix = t("h", "ч");

  const readinessRows = useMemo(() => buildReadinessRows(grad, lang), [grad, lang]);
  const passedReadinessCount = useMemo(
    () => readinessRows.filter((r) => r.passed).length,
    [readinessRows],
  );

  const stages = useMemo<StageSpec[]>(() => {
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
            ruleEn: `${fmtInt(passedReadinessCount)} of ${fmtInt(readinessRows.length)} conditions met`,
            ruleRu: `Выполнено ${fmtInt(passedReadinessCount)} из ${fmtInt(readinessRows.length)} условий`,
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
  }, [
    capacity,
    trials,
    risk,
    counts,
    coreCap,
    coreHours,
    coreReq,
    evidence,
    grad,
    hSuffix,
    modelCoreHours,
    modelSbHours,
    passedReadinessCount,
    pool,
    readinessRows.length,
    sbCap,
    sbHours,
    sbReq,
    t,
  ]);

  const mainStages = useMemo(() => stages.filter((s) => s.zone !== "safety"), [stages]);
  const safetyStage = useMemo(() => stages.find((s) => s.id === "safety")!, [stages]);
  const activeStageSpec = useMemo(
    () => (selectedStage ? stages.find((s) => s.id === selectedStage) ?? null : null),
    [selectedStage, stages],
  );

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

  const fpCands = data?.forward_paper_summary?.candidates ?? [];
  const sa2List = fpCands.filter((c) => c.group === "super_alpha_2");
  const sa2Trk = sa2List.filter((c) => c.status === "tracking" || c.status === "gate_ready").length;
  const oosTrk = fpCands.filter((c) => c.status === "tracking" || c.status === "gate_ready").length;
  const showPap = activeView === "all" || activeView === "pap_pool";
  const showOos = activeView === "all" || activeView === "super_alpha_2" || activeView === "oos_pool";
  const showSch = activeView === "all" || activeView === "how_it_works";
  const handleStageClick = (id: PipelineStageId) => { setSelectedStage((prev) => (prev === id ? null : id)); setShowStageTech(proMode); };

  return (
    <div className="stack pipe-page pipe-page-clean" data-testid="strategy-pipeline-workspace">
      <PipelineQuickNav activeView={activeView} onChangeView={setActiveView} sa2Count={sa2List.length} sa2Tracking={sa2Trk} oosCount={fpCands.length} oosTracking={oosTrk} papActive={counts.shadow + counts.sandbox + counts.core} papTotal={counts.total} papStageLabel={`${stageLabel} (${capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"})`} />
      {showOos && <PipelineForwardPaperCard summary={data?.forward_paper_summary ?? null} uwFeedSummary={data?.uw_feed_summary ?? null} initialGroupFilter={activeView === "super_alpha_2" ? "super_alpha_2" : "ALL"} viewKey={activeView} />}
      {showPap && (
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
          <button
            type="button"
            className={`btn btn-sm ${showReadinessDetails ? "tab-active" : ""}`}
            data-testid="pipeline-toggle-readiness"
            aria-expanded={showReadinessDetails}
            onClick={() => setShowReadinessDetails((v) => !v)}
          >
            {showReadinessDetails
              ? t("Hide graduation checklist ▴", "Скрыть условия допуска ▴")
              : t(
                  `Details: conditions for ${nextStageHuman} (${fmtInt(passedReadinessCount)}/${fmtInt(readinessRows.length)}) ▾`,
                  `Подробнее: условия допуска (${fmtInt(passedReadinessCount)} из ${fmtInt(readinessRows.length)}) ▾`,
                )}
          </button>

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

        {/* Progressive Disclosure: 7 Readiness Conditions & Capital Protection Rules */}
        {showReadinessDetails && (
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
      )}
      {showSch && (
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
          <span className={`badge ${counts.quarantined > 0 ? "badge-warn" : "badge-ok"} mono`}>
            {safetyStage.statusText}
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
      )}
      {showPap && (
        <>
          <PipelineDailyStatsTable models={models} selectedDate={selectedDate} onSelectDate={setSelectedDate} />
          <PipelineModelTable models={models} counts={counts} proMode={proMode} selectedDate={selectedDate} onClearDate={() => setSelectedDate(null)} sbHours={sbHours} coreHours={coreHours} modelSbHours={modelSbHours} modelCoreHours={modelCoreHours} evidence={evidence} risk={risk} />
        </>
      )}
    </div>
  );
}
