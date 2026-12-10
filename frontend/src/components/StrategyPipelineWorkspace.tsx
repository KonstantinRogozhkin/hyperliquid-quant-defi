import { type CSSProperties, useMemo, useState } from "react";
import { fmtBeta, fmtInt, fmtPct, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type {
  OverviewPayload,
  PromotedAlphaPoolGraduation,
  PromotedAlphaPoolModel,
  WorkspaceId,
} from "../types";

type PipelineStageId =
  | "discovery"
  | "t0_novelty"
  | "oos_ladder"
  | "ci_airlock"
  | "shadow"
  | "sandbox"
  | "core"
  | "safety";

type TierFilter = "all" | "shadow" | "sandbox" | "core" | "quarantined";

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
  shortEn: string;
  shortRu: string;
  capBadgeEn: string;
  capBadgeRu: string;
  liveChip: string;
  simpleDescEn: string;
  simpleDescRu: string;
  proDescEn: string;
  proDescRu: string;
  passOutcomeEn: string;
  passOutcomeRu: string;
  failOutcomeEn: string;
  failOutcomeRu: string;
  gates: StageGateItem[];
}

interface ReadinessRow {
  id: string;
  labelEn: string;
  labelRu: string;
  currentText: string;
  targetText: string;
  progressPct: number;
  passed: boolean;
  code?: string;
}

const DIRECTION_LABELS: Record<string, { en: string; ru: string }> = {
  residual_momentum: { en: "Residual Momentum", ru: "Остаточный импульс" },
  xs_reversal: { en: "Cross-Sectional Reversal", ru: "Кросс-секц. возврат" },
  funding_shock: { en: "Funding Shock", ru: "Шок фандинга" },
  oi_imbalance: { en: "OI Imbalance", ru: "Дисбаланс OI" },
  intraday_structure: { en: "Intraday Structure", ru: "Внутридневная структура" },
  vol_regime: { en: "Volatility Regime", ru: "Режим волатильности" },
};

function directionLabel(dir: string, lang: "en" | "ru"): string {
  const known = DIRECTION_LABELS[dir];
  if (known) return lang === "ru" ? known.ru : known.en;
  return dir.replace(/_/g, " ");
}

function oosStageRank(stageVerified: string): number {
  if (stageVerified === "forward_14d_passed") return 3;
  if (stageVerified === "forward_7d_passed") return 2;
  if (stageVerified === "forward_1d_passed") return 1;
  return 0;
}

function oosStageShort(stageVerified: string, lang: "en" | "ru"): string {
  if (stageVerified === "forward_14d_passed") return lang === "ru" ? "OOS 14д ✓" : "OOS 14d ✓";
  if (stageVerified === "forward_7d_passed") return lang === "ru" ? "OOS 7д ✓" : "OOS 7d ✓";
  if (stageVerified === "forward_1d_passed") return lang === "ru" ? "OOS 1д ✓" : "OOS 1d ✓";
  return stageVerified || "—";
}

function tierBadgeLabel(tier: string, quarantined: boolean, lang: "en" | "ru"): string {
  if (quarantined) return lang === "ru" ? "Карантин" : "Quarantine";
  if (tier === "core") return "Core";
  if (tier === "sandbox") return "Sandbox";
  return "Shadow";
}

function clampPct(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(100, v));
}

function StageIcon({ id }: { id: PipelineStageId }) {
  switch (id) {
    case "discovery":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <circle cx="6" cy="12" r="2.2" />
          <circle cx="18" cy="6" r="2.2" />
          <circle cx="18" cy="18" r="2.2" />
          <path d="M8.1 11.1L15.9 7M8.1 12.9L15.9 17" />
        </svg>
      );
    case "t0_novelty":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <path d="M4 19h16M5 19L19 5" />
          <path d="M11 19a8 8 0 0 0-2.3-5.7" />
          <circle cx="15" cy="9" r="1.5" />
        </svg>
      );
    case "oos_ladder":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <path d="M4 17h4v-4h5V9h4V5h3" />
          <circle cx="8" cy="13" r="1.3" />
          <circle cx="13" cy="9" r="1.3" />
          <circle cx="17" cy="5" r="1.3" />
        </svg>
      );
    case "ci_airlock":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <path d="M12 3l7 3v5c0 4.6-3 8.4-7 10-4-1.6-7-5.4-7-10V6l7-3z" />
          <path d="M9.5 12l1.8 1.8 3.6-3.8" />
        </svg>
      );
    case "shadow":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6z" />
          <circle cx="12" cy="12" r="2.7" />
        </svg>
      );
    case "sandbox":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <path d="M9 3h6M10 3v5.2L5.5 17a2.2 2.2 0 0 0 1.9 3.3h9.2a2.2 2.2 0 0 0 1.9-3.3L14 8.2V3" />
          <path d="M7.5 15h9" />
        </svg>
      );
    case "core":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <polygon points="12,3 20,7.5 20,16.5 12,21 4,16.5 4,7.5" />
          <circle cx="12" cy="12" r="2.5" />
        </svg>
      );
    case "safety":
      return (
        <svg viewBox="0 0 24 24" className="pipe-node-svg" aria-hidden="true">
          <path d="M12 3l8 14H4L12 3z" />
          <path d="M12 9v4M12 16h.01" />
        </svg>
      );
  }
}

function CapitalVaultDial({
  stage,
  capWeightPct,
  actualWeightPct,
  progressPct,
  sandboxCapPct,
  coreCapPct,
  lang,
}: {
  stage: string;
  capWeightPct: number;
  actualWeightPct: number | null;
  progressPct: number;
  sandboxCapPct: number;
  coreCapPct: number;
  lang: "en" | "ru";
}) {
  // Semi-circular arc from 180deg (left) to 0deg (right), radius 86 centered at (120, 110)
  const radius = 86;
  const cx = 120;
  const cy = 110;
  const arcLen = Math.PI * radius; // ~270.18
  // Position on the 0 -> Sandbox -> Core track:
  // Shadow spans [0..50%], Sandbox spans [50..100%], Core sits at 100%
  const overallFraction =
    stage === "core"
      ? 1
      : stage === "sandbox"
        ? 0.5 + clampPct(progressPct) / 200
        : clampPct(progressPct) / 200;
  const dashOffset = arcLen * (1 - overallFraction);
  const angleRad = Math.PI * (1 - overallFraction);
  const knobX = cx + radius * Math.cos(angleRad);
  const knobY = cy - radius * Math.sin(angleRad);

  const strokeColor =
    stage === "core" ? "var(--green)" : stage === "sandbox" ? "var(--cyan)" : "var(--amber)";
  const stageName =
    stage === "core" ? "CORE" : stage === "sandbox" ? "SANDBOX" : "SHADOW";

  return (
    <div className="pipe-dial-wrap">
      <svg
        viewBox="0 0 240 138"
        className="pipe-dial-svg"
        role="img"
        aria-label={
          lang === "ru"
            ? `Шкала допуска капитала: текущий этап ${stageName}, лимит ${fx(capWeightPct, 0, "%")}`
            : `Capital graduation gauge: current stage ${stageName}, cap ${fx(capWeightPct, 0, "%")}`
        }
      >
        <defs>
          <linearGradient id="pipeDialGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#f59e0b" />
            <stop offset="52%" stopColor="#38bdf8" />
            <stop offset="100%" stopColor="#10b981" />
          </linearGradient>
        </defs>
        {/* Background track */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="rgba(148, 163, 184, 0.16)"
          strokeWidth="12"
          strokeLinecap="round"
        />
        {/* Tick dividers for 0% / 6% / 15% */}
        <circle cx={cx - radius} cy={cy} r="3.5" fill="#f59e0b" />
        <circle cx={cx} cy={cy - radius} r="3.5" fill="#38bdf8" />
        <circle cx={cx + radius} cy={cy} r="3.5" fill="#10b981" />
        {/* Active progress arc */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="url(#pipeDialGrad)"
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={arcLen}
          strokeDashoffset={dashOffset}
          className="pipe-dial-arc"
        />
        {/* Live beacon knob */}
        <circle cx={knobX} cy={knobY} r="9" fill={strokeColor} opacity="0.22" className="pipe-dial-halo" />
        <circle cx={knobX} cy={knobY} r="4.8" fill={strokeColor} stroke="#080c14" strokeWidth="2" />

        {/* Stage tick labels */}
        <text x="16" y="130" className="pipe-dial-tick" textAnchor="start">
          0%
        </text>
        <text x={cx} y="15" className="pipe-dial-tick pipe-dial-tick-mid" textAnchor="middle">
          ≤{fx(sandboxCapPct, 0, "%")}
        </text>
        <text x="224" y="130" className="pipe-dial-tick pipe-dial-tick-core" textAnchor="end">
          ≤{fx(coreCapPct, 0, "%")}
        </text>

        {/* Center telemetry readout */}
        <text x={cx} y="76" className="pipe-dial-stage" textAnchor="middle" fill={strokeColor}>
          {stageName}
        </text>
        <text x={cx} y="102" className="pipe-dial-cap" textAnchor="middle">
          {capWeightPct > 0 ? `≤${fx(capWeightPct, 0, "%")}` : "0%"}
        </text>
        <text x={cx} y="121" className="pipe-dial-sub" textAnchor="middle">
          {actualWeightPct !== null && actualWeightPct >= 0.05
            ? `${lang === "ru" ? "Автопилот" : "Autopilot"}: ${fx(actualWeightPct, 1, "%")}`
            : lang === "ru"
              ? "0% денег фонда в риске"
              : "0% fund capital at risk"}
        </text>
      </svg>
    </div>
  );
}

function buildReadinessRows(
  grad: PromotedAlphaPoolGraduation | null | undefined,
  lang: "en" | "ru",
): ReadinessRow[] {
  const hUnit = lang === "ru" ? "ч" : "h";
  const stage = grad?.stage ?? "shadow";
  const targetingCore = stage === "sandbox" || stage === "core";
  const req = targetingCore ? grad?.core_thresholds : grad?.sandbox_thresholds;
  const minHours = req?.min_hours ?? (targetingCore ? 168 : 48);
  const minModels = req?.min_models ?? (targetingCore ? 3 : 2);
  const minActive = req?.min_active_models ?? 3;
  const minSharpe = req?.min_sharpe ?? (targetingCore ? 1.0 : 0.5);
  const maxDd = req?.max_dd_pct ?? (targetingCore ? 3.5 : 4.0);
  const maxBeta = req?.max_abs_btc_beta ?? (targetingCore ? 0.15 : 0.2);

  const blockers = new Set(grad?.blocking_reasons ?? []);
  const hasBlockerPrefix = (prefix: string) =>
    Array.from(blockers).some((b) => b === prefix || b.startsWith(`${prefix}:`));

  const liveH = num(grad?.sleeve_live_hours) ?? 0;
  const tierReady = targetingCore
    ? (grad?.core_active_models ?? 0)
    : (grad?.sandbox_or_core_active_models ?? 0);
  const activeCount = grad?.active_models ?? 0;
  const eq = num(grad?.equity_usd);
  const startEq = num(grad?.starting_capital_usd) ?? 50_000;
  const sharpe = num(grad?.sleeve_sharpe);
  const dd = num(grad?.trailing_dd_pct);
  const beta = num(grad?.net_btc_beta);

  const equityPassed = !hasBlockerPrefix("equity_not_above_start") && eq !== null && eq > startEq;
  const hoursPassed = !hasBlockerPrefix("live_hours") && !hasBlockerPrefix("clean_obs") && liveH >= minHours;
  const tierModelsPassed =
    !hasBlockerPrefix("sandbox_models") && !hasBlockerPrefix("core_models") && tierReady >= minModels;
  const activePassed = !hasBlockerPrefix("active_models") && activeCount >= minActive;
  const sharpePassed =
    !hasBlockerPrefix("sharpe_unavailable") && !hasBlockerPrefix("sharpe") && sharpe !== null && sharpe >= minSharpe;
  const ddPassed = !hasBlockerPrefix("trailing_dd") && (dd === null || dd <= maxDd);
  const betaPassed = !hasBlockerPrefix("btc_beta") && (beta === null || Math.abs(beta) <= maxBeta);

  return [
    {
      id: "live_hours",
      labelEn: targetingCore ? "Live proof window (7d)" : "Live proof window (48h)",
      labelRu: targetingCore ? "Живая история пула (7 суток)" : "Живая история пула (48 часов)",
      currentText: fx(liveH, 0, hUnit),
      targetText: `≥${fx(minHours, 0, hUnit)}`,
      progressPct: clampPct((liveH / Math.max(1, minHours)) * 100),
      passed: hoursPassed,
      code: Array.from(blockers).find((b) => b.startsWith("live_hours") || b.startsWith("clean_obs")),
    },
    {
      id: "tier_models",
      labelEn: targetingCore ? "Core-proven models (168h+)" : "Sandbox-proven models (48h+)",
      labelRu: targetingCore ? "Подтверждённые модели Core (168ч+)" : "Подтверждённые модели Sandbox (48ч+)",
      currentText: `${fmtInt(tierReady)}`,
      targetText: `≥${fmtInt(minModels)}`,
      progressPct: clampPct((tierReady / Math.max(1, minModels)) * 100),
      passed: tierModelsPassed,
      code: Array.from(blockers).find((b) => b.startsWith("sandbox_models") || b.startsWith("core_models")),
    },
    {
      id: "active_models",
      labelEn: "Active orthogonal models",
      labelRu: "Активных ортогональных моделей",
      currentText: `${fmtInt(activeCount)}`,
      targetText: `≥${fmtInt(minActive)}`,
      progressPct: clampPct((activeCount / Math.max(1, minActive)) * 100),
      passed: activePassed,
      code: Array.from(blockers).find((b) => b.startsWith("active_models")),
    },
    {
      id: "equity",
      labelEn: "Positive live paper equity",
      labelRu: "Положительная прибыль бумажного пула",
      currentText: eq !== null ? fmtUsd(eq) : "—",
      targetText: `>${fmtUsd(startEq)}`,
      progressPct: eq !== null && startEq > 0 ? clampPct((eq / startEq) * 100) : 0,
      passed: equityPassed,
      code: hasBlockerPrefix("equity_not_above_start") ? "equity_not_above_start" : undefined,
    },
    {
      id: "sharpe",
      labelEn: "Live rolling Sharpe",
      labelRu: "Живой Sharpe пула",
      currentText: sharpe !== null ? fx(sharpe, 2) : lang === "ru" ? "копится" : "accumulating",
      targetText: `≥${fx(minSharpe, 1)}`,
      progressPct: sharpe !== null ? clampPct((sharpe / Math.max(0.1, minSharpe)) * 100) : 0,
      passed: sharpePassed,
      code: Array.from(blockers).find((b) => b.startsWith("sharpe")),
    },
    {
      id: "drawdown",
      labelEn: "Trailing drawdown guard",
      labelRu: "Защита по просадке (DD)",
      currentText: dd !== null ? fmtPct(-Math.abs(dd), 2) : "0%",
      targetText: `≤${fx(maxDd, 1, "%")}`,
      progressPct: dd !== null ? clampPct(100 - (dd / Math.max(0.1, maxDd)) * 100) : 100,
      passed: ddPassed,
      code: Array.from(blockers).find((b) => b.startsWith("trailing_dd")),
    },
    {
      id: "btc_beta",
      labelEn: "BTC market neutrality",
      labelRu: "Нейтральность к BTC (|β|)",
      currentText: `β ${fmtBeta(beta)}`,
      targetText: `≤${fx(maxBeta, 2)}`,
      progressPct: beta !== null ? clampPct(100 - (Math.abs(beta) / Math.max(0.01, maxBeta)) * 100) : 100,
      passed: betaPassed,
      code: Array.from(blockers).find((b) => b.startsWith("btc_beta")),
    },
  ];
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

  const currentStageId: PipelineStageId =
    grad?.stage === "core" ? "core" : grad?.stage === "sandbox" ? "sandbox" : "shadow";

  const [selectedStageOverride, setSelectedStage] = useState<PipelineStageId | null>(null);
  const selectedStage: PipelineStageId = selectedStageOverride ?? currentStageId;
  const [tierFilter, setTierFilter] = useState<TierFilter>("all");
  const [directionFilter, setDirectionFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);

  const counts = useMemo(() => {
    let shadow = 0;
    let sandbox = 0;
    let core = 0;
    let quarantined = 0;
    let activeSignals = 0;
    let oos1d = 0;
    let oos7d = 0;
    let oos14d = 0;
    const dirs: Record<string, number> = {};

    for (const m of models) {
      if (m.quarantined) {
        quarantined += 1;
      } else if (m.effective_tier === "core") {
        core += 1;
      } else if (m.effective_tier === "sandbox") {
        sandbox += 1;
      } else {
        shadow += 1;
      }
      if (m.active_signal) activeSignals += 1;
      const rank = oosStageRank(m.stage_verified);
      if (rank >= 1) oos1d += 1;
      if (rank >= 2) oos7d += 1;
      if (rank >= 3) oos14d += 1;
      const dKey = m.direction || "other";
      dirs[dKey] = (dirs[dKey] ?? 0) + 1;
    }

    return {
      total: pool?.total_models ?? models.length,
      active: pool?.active_models ?? activeSignals,
      capitalEligible: pool?.capital_eligible_models ?? activeSignals,
      shadow,
      sandbox,
      core,
      quarantined,
      oos1d,
      oos7d,
      oos14d,
      directions: Object.entries(dirs).sort((a, b) => b[1] - a[1]),
    };
  }, [models, pool]);

  const sbReq = grad?.sandbox_thresholds;
  const coreReq = grad?.core_thresholds;
  const sbCap = sbReq?.cap_weight_pct ?? 6;
  const coreCap = coreReq?.cap_weight_pct ?? 15;
  const sbHours = sbReq?.min_hours ?? 48;
  const coreHours = coreReq?.min_hours ?? 168;
  const hSuffix = t("h", "ч");

  const readinessRows = useMemo(() => buildReadinessRows(grad, lang), [grad, lang]);

  const stages = useMemo<StageSpec[]>(() => {
    const passedToNextCount = readinessRows.filter((r) => r.passed).length;
    const shadowIsolated =
      Boolean(pool?.shadow_isolated_from_capital) || (grad?.stage ?? "shadow") === "shadow";
    const integrityOk = (pool?.integrity_errors?.length ?? 0) === 0;

    return [
      {
        id: "discovery",
        stepNum: "01",
        zone: "research",
        tone: "indigo",
        titleEn: "Idea Generation",
        titleRu: "Генерация идей",
        shortEn: "6 alpha families · 8 features",
        shortRu: "6 семейств · 8 признаков",
        capBadgeEn: "0% · Research",
        capBadgeRu: "0% · Поиск",
        liveChip: t(`${counts.directions.length}/6 active`, `${counts.directions.length}/6 в пуле`),
        simpleDescEn:
          "Autonomous research agents continuously explore 6 independent market-neutral families on Hyperliquid hourly data using only strictly past-known inputs.",
        simpleDescRu:
          "Автономная сеть поиска непрерывно генерирует рыночно-нейтральные гипотезы по 6 независимым направлениям на часовых данных Hyperliquid — строго без заглядывания в будущее.",
        proDescEn:
          "6 rotating directions (residual momentum, XS reversal, funding shock, OI imbalance, intraday structure, volatility regime) over 8 strictly causal HyperCore features with zero look-ahead.",
        proDescRu:
          "Ротация по 6 направлениям (residual momentum, XS reversal, funding shock, OI imbalance, intraday structure, vol regime) на 8 строго каузальных признаках HyperCore без доступа к будущим барам.",
        passOutcomeEn: "Candidate source enters T0 stress & orthogonality filter.",
        passOutcomeRu: "Кандидат переходит в жёсткий стресс-тест T0 и проверку новизны.",
        failOutcomeEn: "Empty or non-causal drafts are discarded immediately before storage.",
        failOutcomeRu: "Пустые или нарушающие причинность черновики отбрасываются сразу.",
        gates: [
          {
            labelEn: "6 Orthogonal Directions",
            labelRu: "6 независимых направлений",
            ruleEn: "Momentum, reversal, funding, OI, intraday, volatility",
            ruleRu: "Импульс, возврат, фандинг, OI, структура дня, волатильность",
            liveValue: `${fmtInt(counts.directions.length || 6)} / 6`,
            state: "spec",
          },
          {
            labelEn: "Strictly Causal Feature Matrix",
            labelRu: "Строго каузальная матрица признаков",
            ruleEn: "8 HyperCore hourly features · zero future leakage",
            ruleRu: "8 часовых признаков HyperCore · ноль утечки будущего",
            state: "pass",
          },
          {
            labelEn: "Market-Neutral Constraint",
            labelRu: "Рыночная нейтральность",
            ruleEn: "Dollar-neutral long/short basket · <=12% per coin",
            ruleRu: "Доллар-нейтральная корзина long/short · ≤12% на монету",
            state: "pass",
          },
        ],
      },
      {
        id: "t0_novelty",
        stepNum: "02",
        zone: "research",
        tone: "cyan",
        titleEn: "T0 Stress & Novelty",
        titleRu: "T0-стресс и новизна",
        shortEn: "Lag+1h/2h · OOU · ≥45°",
        shortRu: "Лаг+1ч/2ч · OOU · ≥45°",
        capBadgeEn: "0% · Filter",
        capBadgeRu: "0% · Фильтр",
        liveChip: t("≥45° angle", "угол ≥45°"),
        simpleDescEn:
          "Every candidate is stress-tested against delayed fills, higher trading fees, unseen coins, and compared against all existing models so duplicates never enter the pool.",
        simpleDescRu:
          "Каждый кандидат проходит стресс-тест задержкой исполнения, повышенной комиссией, проверкой на невидимых ранее монетах и фильтром новизны — дубликаты в пул не попадают.",
        proDescEn:
          "Deep T0 recheck enforces H1/H2 stability, 10 bps cost stress, +1h/+2h execution lag, leave-one-coin-out (LOCO), out-of-universe (OOU) generalization, and AlphaNova angular novelty >=45° with residual Sharpe >=0.35.",
        proDescRu:
          "Глубокий T0-recheck проверяет устойчивость H1/H2, стресс-комиссию 10 bps, задержку входа Lag+1ч/+2ч, LOCO, перенос на новые монеты (OOU) и угловую новизну AlphaNova ≥45° с остаточным Sharpe ≥0.35.",
        passOutcomeEn: "Model is locked with immutable submission timestamp for real-time OOS hold.",
        passOutcomeRu: "Модель фиксируется с меткой времени и уходит на реальный OOS-холд в будущее.",
        failOutcomeEn: "Overfit or redundant clone is permanently rejected.",
        failOutcomeRu: "Переобученные модели и клоны существующих альф сразу отклоняются.",
        gates: [
          {
            labelEn: "Execution & Fee Stress",
            labelRu: "Стресс задержкой и комиссией",
            ruleEn: "Lag+1h / Lag+2h · 10 bps fees · H1/H2 split stability",
            ruleRu: "Lag+1ч / Lag+2ч · комиссия 10 bps · стабильность H1/H2",
            state: "spec",
          },
          {
            labelEn: "Out-of-Universe (OOU)",
            labelRu: "Проверка на новых монетах (OOU)",
            ruleEn: "Must generalize on coins never seen during research",
            ruleRu: "Должна работать на монетах вне обучающей выборки",
            state: "spec",
          },
          {
            labelEn: "AlphaNova Orthogonality",
            labelRu: "Ортогональность AlphaNova",
            ruleEn: "Novelty angle ≥45° · residual Sharpe ≥0.35",
            ruleRu: "Угол новизны ≥45° · остаточный Sharpe ≥0.35",
            state: "spec",
          },
        ],
      },
      {
        id: "oos_ladder",
        stepNum: "03",
        zone: "research",
        tone: "sky",
        titleEn: "Real-Time OOS Hold",
        titleRu: "OOS-выдержка 1д→14д",
        shortEn: "1d guard → 7d → 14d",
        shortRu: "1д гейт → 7д → 14д",
        capBadgeEn: "0% · Forward",
        capBadgeRu: "0% · Форвард",
        liveChip: `${fmtInt(counts.oos1d)} ${t("1d✓", "1д✓")} · ${fmtInt(counts.oos7d)} ${t("7d✓", "7д✓")}`,
        simpleDescEn:
          "After submission, each strategy waits for genuinely new market hours to unfold: 1 day fail-closed sanity check, then full 7-day and 14-day out-of-sample audits.",
        simpleDescRu:
          "После фиксации стратегия ждёт реальные будущие часы рынка: суточная fail-closed проверка без срывов, затем полноценный независимый экзамен на 7-м и 14-м днях.",
        proDescEn:
          "Strictly causal forward windows (+1 closed bar buffer past end): 1d fail-closed sanity (anti-leakage, slice neutrality, >=18h, return >-2.5%, DD >-4%), then 7d (144h) & 14d (288h) forward judge with provenance timestamp and leave-one-out peer ensemble correlation <=0.50.",
        proDescRu:
          "Строго будущие окна (+1 закрытый бар после окончания): 1д fail-closed (анти-ликедж, срезовая нейтральность, ≥18ч, дох. >-2.5%, DD >-4%), далее 7д (144ч) и 14д (288ч) с проверкой provenance и корреляции с ансамблем пула ≤0.50.",
        passOutcomeEn: "1d pass stages candidate for daily Shadow sync; 7d & 14d unlock long-term retention.",
        passOutcomeRu: "После 1д модель допускается в Shadow-пул; 7д и 14д подтверждают долгосрочную выживаемость.",
        failOutcomeEn: "Immediate verdict rejection + automatic retirement from registry on next sync.",
        failOutcomeRu: "Мгновенное отклонение и автоматический вывод модели из реестра при следующей синхронизации.",
        gates: [
          {
            labelEn: "Checkpoint 1d (Fail-Closed)",
            labelRu: "Чекпоинт 1д (Fail-Closed)",
            ruleEn: "≥18h · causal & neutral slice · Ret > -2.5% · DD > -4%",
            ruleRu: "≥18ч · каузальность и нейтральность среза · Дох. > -2.5% · DD > -4%",
            liveValue: `${fmtInt(counts.oos1d)} ${t("passed", "прошли")}`,
            state: counts.oos1d > 0 ? "pass" : "pending",
          },
          {
            labelEn: "Checkpoint 7d (144h OOS)",
            labelRu: "Чекпоинт 7д (144ч OOS)",
            ruleEn: "Provenance timestamp · peer ensemble corr ≤0.50 · Sharpe gate",
            ruleRu: "Проверка provenance · корр. с пулом ≤0.50 · строгий Sharpe-судья",
            liveValue: `${fmtInt(counts.oos7d)} ${t("passed", "прошли")}`,
            state: counts.oos7d > 0 ? "pass" : "pending",
          },
          {
            labelEn: "Checkpoint 14d (288h OOS)",
            labelRu: "Чекпоинт 14д (288ч OOS)",
            ruleEn: "Full 2-week forward durability · permanent archive acceptance",
            ruleRu: "Двухнедельная устойчивость на новом рынке · финальный акцепт",
            liveValue: `${fmtInt(counts.oos14d)} ${t("passed", "прошли")}`,
            state: counts.oos14d > 0 ? "pass" : "pending",
          },
        ],
      },
      {
        id: "ci_airlock",
        stepNum: "04",
        zone: "airlock",
        tone: "violet",
        titleEn: "CI + SHA256 Airlock",
        titleRu: "Шлюз CI + SHA256",
        shortEn: "AST · Sandbox · Cap 25",
        shortRu: "AST · Песочница · Лимит 25",
        capBadgeEn: "Security Gate",
        capBadgeRu: "Шлюз безопасности",
        liveChip: integrityOk
          ? `${fmtInt(counts.total)}/25 SHA✓`
          : `${fmtInt(pool?.integrity_errors?.length ?? 0)} err`,
        simpleDescEn:
          "No strategy can enter production directly. Verified bundles arrive via automated Pull Requests, pass code security checks and full CI, and never displace proven live winners.",
        simpleDescRu:
          "Ни одна стратегия не попадает на прод напрямую. Код проходит через автоматический Pull Request, проверку целостности SHA256, защищённую песочницу и полный CI — без права вытеснить проверенных живых лидеров.",
        proDescEn:
          "Isolated git worktree PR into protected main (tests + frontend CI), SHA256 source integrity lock, AST allowlist + pickle-free secret-free subprocess isolation, and live-aware cap=25 eviction (quarantined first, live Sandbox/Core & 48h+ winners protected).",
        proDescRu:
          "Изолированный PR в защищённый main (обязательный CI), фиксация хэша SHA256, AST-белый список, запуск в подпроцессе без секретов и live-aware лимит 25 моделей (карантин вытесняется первым, живые Sandbox/Core защищены).",
        passOutcomeEn: "Immutable Docker SHA built and rolled out to production; model starts at Shadow (0%).",
        passOutcomeRu: "Собирается неизменяемый Docker-образ по SHA и выкатывается на прод; модель стартует в Shadow (0%).",
        failOutcomeEn: "PR is blocked from merge; production pool remains completely untouched.",
        failOutcomeRu: "PR блокируется до исправления; боевой пул остаётся полностью нетронутым.",
        gates: [
          {
            labelEn: "SHA256 Bundle Integrity",
            labelRu: "Целостность кода SHA256",
            ruleEn: "Every strategy file verified against registry hash before run",
            ruleRu: "Хэш каждого файла сверяется с реестром перед каждым запуском",
            liveValue: integrityOk ? t("0 errors", "0 ошибок") : `${fmtInt(pool?.integrity_errors?.length ?? 0)}`,
            state: integrityOk ? "pass" : "warn",
          },
          {
            labelEn: "Zero-Secret AST Sandbox",
            labelRu: "Изолированная AST-песочница",
            ruleEn: "No network, no filesystem writes, no pickle, no wallet keys",
            ruleRu: "Без сети, записи на диск, pickle и ключей кошелька",
            state: "pass",
          },
          {
            labelEn: "Live-Aware Pool Cap (25)",
            labelRu: "Лимит пула 25 с защитой лидеров",
            ruleEn: "Quarantined evicted first; live Sandbox/Core models protected",
            ruleRu: "Карантин уходит первым; живые Sandbox/Core защищены от вытеснения",
            liveValue: `${fmtInt(counts.total)} / 25`,
            state: "pass",
          },
        ],
      },
      {
        id: "shadow",
        stepNum: "05",
        zone: "capital",
        tone: "amber",
        titleEn: "Shadow Stage",
        titleRu: "Этап Shadow",
        shortEn: "0% fund capital · Paper live",
        shortRu: "0% капитала · Живой полигон",
        capBadgeEn: "0% Capital",
        capBadgeRu: "0% капитала",
        liveChip: `${fmtInt(counts.shadow)} ${t("models", "мод.")}`,
        simpleDescEn:
          "Every newly admitted model starts here with 0% of fund money. It generates real hourly signals on live prices while building its 48-hour live track record completely risk-free.",
        simpleDescRu:
          "Каждая новая модель начинает здесь с 0% капитала фонда. Она каждый час считает реальные позиции на живом рынке и копит 48-часовую историю без малейшего риска для денег фонда.",
        proDescEn:
          "Hourly :12 worker runs all active models on live HyperCore bars with per-model paper attribution. Once >=2 graduated Sandbox/Core models exist, new Shadow models stay strictly isolated (ensemble_share = 0.0) so they never dilute funded signals.",
        proDescRu:
          "Ежечасный воркер (:12) считает живой paper PnL по каждой модели. Как только в пуле ≥2 подтверждённые модели Sandbox/Core, новые Shadow-модели строго изолируются (ensemble_share = 0.0) и не размывают боевой ансамбль.",
        passOutcomeEn: `After ${fx(sbHours, 0, hSuffix)}+ profitable live hours and ≥${fmtInt(sbReq?.min_models ?? 2)} qualifying models → unlocks Sandbox (≤${fx(sbCap, 0, "%")}).`,
        passOutcomeRu: `После ${fx(sbHours, 0, hSuffix)}+ стабильных прибыльных часов и ≥${fmtInt(sbReq?.min_models ?? 2)} подтверждённых моделей → переход в Sandbox (до ${fx(sbCap, 0, "%")}).`,
        failOutcomeEn: "Stays locked at 0% capital; any model breaching DD/BTC/Sharpe limits goes to Quarantine.",
        failOutcomeRu: "Остаётся на 0% капитала; при нарушении лимитов DD/BTC/Sharpe модель уходит в карантин.",
        gates: [
          {
            labelEn: "Zero Fund Capital Risk",
            labelRu: "Нулевой риск для капитала фонда",
            ruleEn: "Autopilot allocation hard-locked at 0% during Shadow",
            ruleRu: "Доля в Автопилот-фонде жёстко зафиксирована на 0%",
            liveValue: shadowIsolated ? t("Isolated 0%", "Изолировано 0%") : "0%",
            state: "pass",
          },
          {
            labelEn: "Live Hourly Execution",
            labelRu: "Ежечасная живая атрибуция",
            ruleEn: "Individual return, DD, Sharpe & BTC correlation per model",
            ruleRu: "Отдельный PnL, DD, Sharpe и BTC-корреляция по каждой модели",
            liveValue: `${fmtInt(counts.active)}/${fmtInt(counts.total)} ${t("active", "акт.")}`,
            state: counts.active > 0 ? "pass" : "pending",
          },
          {
            labelEn: `Progress to Sandbox (${fx(sbHours, 0, hSuffix)})`,
            labelRu: `Прогресс к Sandbox (${fx(sbHours, 0, hSuffix)})`,
            ruleEn: `${fmtInt(passedToNextCount)}/${fmtInt(readinessRows.length)} graduation gates currently green`,
            ruleRu: `Выполнено ${fmtInt(passedToNextCount)} из ${fmtInt(readinessRows.length)} условий допуска`,
            liveValue: `${fx(grad?.sleeve_live_hours ?? 0, 0, hSuffix)} / ${fx(sbHours, 0, hSuffix)}`,
            state: (grad?.stage ?? "shadow") !== "shadow" ? "pass" : "pending",
          },
        ],
      },
      {
        id: "sandbox",
        stepNum: "06",
        zone: "capital",
        tone: "teal",
        titleEn: "Sandbox Stage",
        titleRu: "Этап Sandbox",
        shortEn: `${fx(sbHours, 0, hSuffix)}+ proof · Up to ${fx(sbCap, 0, "%")}`,
        shortRu: `${fx(sbHours, 0, hSuffix)}+ лайва · До ${fx(sbCap, 0, "%")}`,
        capBadgeEn: `≤${fx(sbCap, 0, "%")} Capital`,
        capBadgeRu: `До ${fx(sbCap, 0, "%")} фонда`,
        liveChip: `${fmtInt(counts.sandbox)} ${t("models", "мод.")}`,
        simpleDescEn:
          "After 2 full days of proven live stability and positive equity, Autopilot opens a bounded starter allocation of up to 6% of the fund — while new Shadow models remain isolated at 0%.",
        simpleDescRu:
          "После 2 суток стабильной живой прибыли и подтверждённой нейтральности Автопилот открывает стартовый лимит до 6% фонда. Новые Shadow-модели при этом по-прежнему изолированы на 0%.",
        proDescEn:
          `Requires >=${fmtInt(sbReq?.min_models ?? 2)} live Sandbox-proven models (each >=${fx(sbHours, 0, hSuffix)}, Sharpe >=${fx(sbReq?.min_sharpe ?? 0.5, 1)}, DD <=5%, |BTC corr| <=0.20) plus sleeve >=${fx(sbHours, 0, hSuffix)}, equity > start, Sharpe >=${fx(sbReq?.min_sharpe ?? 0.5, 1)}, DD <=${fx(sbReq?.max_dd_pct ?? 4, 1, "%")}, |β| <=${fx(sbReq?.max_abs_btc_beta ?? 0.2, 2)}.`,
        proDescRu:
          `Требует ≥${fmtInt(sbReq?.min_models ?? 2)} живых моделей Sandbox (каждая ≥${fx(sbHours, 0, hSuffix)}, Sharpe ≥${fx(sbReq?.min_sharpe ?? 0.5, 1)}, DD ≤5%, |BTC corr| ≤0.20) и по пулу: ≥${fx(sbHours, 0, hSuffix)}, прибыль > 0, Sharpe ≥${fx(sbReq?.min_sharpe ?? 0.5, 1)}, DD ≤${fx(sbReq?.max_dd_pct ?? 4, 1, "%")}, |β| ≤${fx(sbReq?.max_abs_btc_beta ?? 0.2, 2)}.`,
        passOutcomeEn: `After ${fx(coreHours, 0, hSuffix)} (7d) flawless live run with ≥${fmtInt(coreReq?.min_models ?? 3)} Core models → unlocks Core (≤${fx(coreCap, 0, "%")}).`,
        passOutcomeRu: `После ${fx(coreHours, 0, hSuffix)} (недели) безупречной работы и ≥${fmtInt(coreReq?.min_models ?? 3)} моделей Core → переход в Core (до ${fx(coreCap, 0, "%")}).`,
        failOutcomeEn: `If drawdown exceeds ${fx(sbReq?.max_dd_pct ?? 4, 1, "%")} or beta breaches ${fx(sbReq?.max_abs_btc_beta ?? 0.2, 2)}, cap drops immediately back to 0% (Shadow).`,
        failOutcomeRu: `При просадке свыше ${fx(sbReq?.max_dd_pct ?? 4, 1, "%")} или нарушении нейтральности лимит автоматически сбрасывается до 0% (Shadow).`,
        gates: [
          {
            labelEn: "Model Live Proof",
            labelRu: "Подтверждённые модели",
            ruleEn: `≥${fmtInt(sbReq?.min_models ?? 2)} models with ${fx(sbHours, 0, hSuffix)}+ live & Sharpe ≥${fx(sbReq?.min_sharpe ?? 0.5, 1)}`,
            ruleRu: `≥${fmtInt(sbReq?.min_models ?? 2)} моделей с ${fx(sbHours, 0, hSuffix)}+ лайва и Sharpe ≥${fx(sbReq?.min_sharpe ?? 0.5, 1)}`,
            liveValue: `${fmtInt(grad?.sandbox_or_core_active_models ?? 0)} / ${fmtInt(sbReq?.min_models ?? 2)}`,
            state: (grad?.sandbox_or_core_active_models ?? 0) >= (sbReq?.min_models ?? 2) ? "pass" : "pending",
          },
          {
            labelEn: "Sleeve Risk Envelope",
            labelRu: "Контур риска пула",
            ruleEn: `DD ≤${fx(sbReq?.max_dd_pct ?? 4, 1, "%")} · |BTC β| ≤${fx(sbReq?.max_abs_btc_beta ?? 0.2, 2)} · Equity > start`,
            ruleRu: `DD ≤${fx(sbReq?.max_dd_pct ?? 4, 1, "%")} · |BTC β| ≤${fx(sbReq?.max_abs_btc_beta ?? 0.2, 2)} · Прибыль > 0`,
            liveValue: `DD ${fmtPct(-(num(grad?.trailing_dd_pct) ?? 0), 2)} · β ${fmtBeta(grad?.net_btc_beta)}`,
            state: (grad?.stage ?? "shadow") !== "shadow" ? "pass" : "pending",
          },
          {
            labelEn: "Autopilot Capital Cap",
            labelRu: "Лимит капитала Автопилота",
            ruleEn: `Capped at ≤${fx(sbCap, 0, "%")} of fund equity · Shadow models stay at 0%`,
            ruleRu: `Максимум ${fx(sbCap, 0, "%")} фонда · новые Shadow-модели строго 0%`,
            liveValue: `≤${fx(sbCap, 0, "%")}`,
            state: grad?.stage === "sandbox" || grad?.stage === "core" ? "pass" : "spec",
          },
        ],
      },
      {
        id: "core",
        stepNum: "07",
        zone: "capital",
        tone: "emerald",
        titleEn: "Core Production",
        titleRu: "Этап Core (Прод)",
        shortEn: `${fx(coreHours, 0, hSuffix)}+ proof · Up to ${fx(coreCap, 0, "%")}`,
        shortRu: `${fx(coreHours, 0, hSuffix)}+ лайва · До ${fx(coreCap, 0, "%")}`,
        capBadgeEn: `≤${fx(coreCap, 0, "%")} Capital`,
        capBadgeRu: `До ${fx(coreCap, 0, "%")} фонда`,
        liveChip: `${fmtInt(counts.core)} ${t("models", "мод.")}`,
        simpleDescEn:
          "Full production status: earned only after a full week (168h) of high-Sharpe, low-drawdown, BTC-neutral live operation across at least 3 Core-proven models.",
        simpleDescRu:
          "Полный боевой статус: открывается только после недели (168ч) безупречной живой работы с высоким Sharpe, малой просадкой и строгой BTC-нейтральностью минимум на 3 моделях Core.",
        proDescEn:
          `Requires >=${fmtInt(coreReq?.min_models ?? 3)} Core-proven models (each >=${fx(coreHours, 0, hSuffix)}, Sharpe >=${fx(coreReq?.min_sharpe ?? 1, 1)}, DD <=4%, |BTC corr| <=0.15) plus sleeve >=${fx(coreHours, 0, hSuffix)}, Sharpe >=${fx(coreReq?.min_sharpe ?? 1, 1)}, DD <=${fx(coreReq?.max_dd_pct ?? 3.5, 1, "%")}, |β| <=${fx(coreReq?.max_abs_btc_beta ?? 0.15, 2)}.`,
        proDescRu:
          `Требует ≥${fmtInt(coreReq?.min_models ?? 3)} живых моделей Core (каждая ≥${fx(coreHours, 0, hSuffix)}, Sharpe ≥${fx(coreReq?.min_sharpe ?? 1, 1)}, DD ≤4%, |BTC corr| ≤0.15) и по пулу: ≥${fx(coreHours, 0, hSuffix)}, Sharpe ≥${fx(coreReq?.min_sharpe ?? 1, 1)}, DD ≤${fx(coreReq?.max_dd_pct ?? 3.5, 1, "%")}, |β| ≤${fx(coreReq?.max_abs_btc_beta ?? 0.15, 2)}.`,
        passOutcomeEn: `Eligible for up to ${fx(coreCap, 0, "%")} Autopilot fund weight with continuous hourly risk monitoring.`,
        passOutcomeRu: `Допущено до ${fx(coreCap, 0, "%")} капитала Автопилот-фонда под непрерывным часовым риск-контролем.`,
        failOutcomeEn: `Any drawdown >${fx(coreReq?.max_dd_pct ?? 3.5, 1, "%")} or model degradation automatically steps limit down to Sandbox (≤${fx(sbCap, 0, "%")}) or Shadow (0%).`,
        failOutcomeRu: `Любая просадка >${fx(coreReq?.max_dd_pct ?? 3.5, 1, "%")} или деградация моделей автоматически снижает лимит обратно в Sandbox (≤${fx(sbCap, 0, "%")}) или Shadow (0%).`,
        gates: [
          {
            labelEn: "Core Model Quorum",
            labelRu: "Кворум моделей Core",
            ruleEn: `≥${fmtInt(coreReq?.min_models ?? 3)} models with ${fx(coreHours, 0, hSuffix)}+ live & Sharpe ≥${fx(coreReq?.min_sharpe ?? 1, 1)}`,
            ruleRu: `≥${fmtInt(coreReq?.min_models ?? 3)} моделей с ${fx(coreHours, 0, hSuffix)}+ лайва и Sharpe ≥${fx(coreReq?.min_sharpe ?? 1, 1)}`,
            liveValue: `${fmtInt(grad?.core_active_models ?? 0)} / ${fmtInt(coreReq?.min_models ?? 3)}`,
            state: (grad?.core_active_models ?? 0) >= (coreReq?.min_models ?? 3) ? "pass" : "pending",
          },
          {
            labelEn: "Tight Core Risk Limits",
            labelRu: "Жёсткие риск-рамки Core",
            ruleEn: `DD ≤${fx(coreReq?.max_dd_pct ?? 3.5, 1, "%")} · |BTC β| ≤${fx(coreReq?.max_abs_btc_beta ?? 0.15, 2)} · Sharpe ≥${fx(coreReq?.min_sharpe ?? 1, 1)}`,
            ruleRu: `DD ≤${fx(coreReq?.max_dd_pct ?? 3.5, 1, "%")} · |BTC β| ≤${fx(coreReq?.max_abs_btc_beta ?? 0.15, 2)} · Sharpe ≥${fx(coreReq?.min_sharpe ?? 1, 1)}`,
            state: grad?.stage === "core" ? "pass" : "spec",
          },
          {
            labelEn: "Full Production Cap",
            labelRu: "Боевой лимит фонда",
            ruleEn: `Up to ${fx(coreCap, 0, "%")} Autopilot capital · single model ≤25% of pool`,
            ruleRu: `До ${fx(coreCap, 0, "%")} капитала фонда · на 1 модель ≤25% пула`,
            liveValue: `≤${fx(coreCap, 0, "%")}`,
            state: grad?.stage === "core" ? "pass" : "spec",
          },
        ],
      },
      {
        id: "safety",
        stepNum: "🛡️",
        zone: "safety",
        tone: "red",
        titleEn: "Auto-Quarantine & Demotion Loop",
        titleRu: "Контур авто-карантина и снижения лимита",
        shortEn: "DD > 6% · |BTC| > 0.28 · Step-down",
        shortRu: "DD > 6% · |BTC| > 0.28 · Авто-сброс",
        capBadgeEn: "Instant 0%",
        capBadgeRu: "Мгновенно 0%",
        liveChip: `${fmtInt(counts.quarantined)} ${t("quar", "карант.")}`,
        simpleDescEn:
          "Every hour, every live model and the whole sleeve are audited automatically. Any broken model is isolated to 0% weight; if the pool draws down, Autopilot steps the capital limit down immediately.",
        simpleDescRu:
          "Каждый час проверяются и каждая отдельная модель, и весь пул целиком. Сломавшаяся стратегия мгновенно уходит в карантин (0%), а при просадке пула Автопилот автоматически снижает лимит капитала.",
        proDescEn:
          "Per-model triggers: live DD >=6% (after 72h), rolling Sharpe <-0.5 (after 168h), or |BTC corr| >0.28 (after 72h). Quarantined models get 0% weight and are first in line for eviction when cap=25 is reached. Sleeve breaches immediately demote Core -> Sandbox -> Shadow.",
        proDescRu:
          "Триггеры по модели: live DD ≥6% (после 72ч), rolling Sharpe <-0.5 (после 168ч) или |BTC corr| >0.28 (после 72ч). Карантинные модели получают 0% веса и вытесняются первыми при лимите 25. Просадка пула мгновенно понижает Core → Sandbox → Shadow.",
        passOutcomeEn: "Healthy models stay active and compound inside the netted basket.",
        passOutcomeRu: "Здоровые модели продолжают работать внутри неттированной корзины.",
        failOutcomeEn: "Instant weight zeroing (0%), quarantine flag, and first-priority eviction on next daily sync.",
        failOutcomeRu: "Мгновенное обнуление веса (0%), флаг карантина и первоочередное вытеснение на следующем дневном синке.",
        gates: [
          {
            labelEn: "Per-Model Drawdown Kill",
            labelRu: "Стоп по просадке модели",
            ruleEn: "Live Max DD ≥ 6% (after 72h) → Quarantine (0%)",
            ruleRu: "Живая просадка ≥ 6% (после 72ч) → Карантин (0%)",
            liveValue: `${fmtInt(counts.quarantined)} ${t("triggered", "сработало")}`,
            state: counts.quarantined > 0 ? "warn" : "pass",
          },
          {
            labelEn: "BTC Correlation Drift",
            labelRu: "Потеря нейтральности к BTC",
            ruleEn: "|Live BTC corr| > 0.28 (after 72h) → Quarantine (0%)",
            ruleRu: "|Живая корр. BTC| > 0.28 (после 72ч) → Карантин (0%)",
            state: "pass",
          },
          {
            labelEn: "Rolling Sharpe Decay & Step-Down",
            labelRu: "Деградация Sharpe и сброс ступени",
            ruleEn: "Model Sharpe < -0.5 (168h+) · Sleeve breach drops 15%→6%→0%",
            ruleRu: "Sharpe модели < -0.5 (168ч+) · просадка пула снижает 15%→6%→0%",
            state: "pass",
          },
        ],
      },
    ];
  }, [counts, coreCap, coreHours, coreReq, grad, hSuffix, pool, readinessRows, sbCap, sbHours, sbReq, t]);

  const activeStageSpec = useMemo(
    () => stages.find((s) => s.id === selectedStage) ?? stages[4],
    [selectedStage, stages],
  );

  const mainStages = useMemo(() => stages.filter((s) => s.zone !== "safety"), [stages]);
  const safetyStage = useMemo(() => stages.find((s) => s.id === "safety")!, [stages]);

  const filteredModels = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return models
      .filter((m) => {
        if (tierFilter === "quarantined" && !m.quarantined) return false;
        if (tierFilter === "core" && (m.quarantined || m.effective_tier !== "core")) return false;
        if (tierFilter === "sandbox" && (m.quarantined || m.effective_tier !== "sandbox")) return false;
        if (tierFilter === "shadow" && (m.quarantined || m.effective_tier === "core" || m.effective_tier === "sandbox")) {
          return false;
        }
        if (directionFilter !== "all" && m.direction !== directionFilter) return false;
        if (q) {
          const hay = `${m.name} ${m.public_id} ${m.direction} ${m.stage_verified}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => {
        const tierOrder = (m: PromotedAlphaPoolModel) =>
          m.quarantined ? 0 : m.effective_tier === "core" ? 3 : m.effective_tier === "sandbox" ? 2 : 1;
        const dTier = tierOrder(b) - tierOrder(a);
        if (dTier !== 0) return dTier;
        const dHours = (b.live_hours ?? 0) - (a.live_hours ?? 0);
        if (dHours !== 0) return dHours;
        return (b.oou_stressed_sharpe ?? -99) - (a.oou_stressed_sharpe ?? -99);
      });
  }, [directionFilter, models, searchQuery, tierFilter]);

  const inspectedModel = useMemo<PromotedAlphaPoolModel | null>(() => {
    if (!models.length) return null;
    if (selectedModelId) {
      const found = models.find((m) => m.public_id === selectedModelId);
      if (found) return found;
    }
    return filteredModels[0] ?? models[0] ?? null;
  }, [filteredModels, models, selectedModelId]);

  const sleeveEq = num(pool?.sleeve_equity_usd) ?? num(poolSleeve?.equity_usd) ?? num(grad?.equity_usd);
  const sleeveRet =
    num(pool?.sleeve_total_return_pct) ?? num(poolSleeve?.total_return_pct);
  const capPct = num(grad?.cap_weight_pct) ?? 0;
  const actualApPct = num(grad?.autopilot_actual_weight_pct);
  const stageLabel =
    grad?.stage === "core" ? "Core" : grad?.stage === "sandbox" ? "Sandbox" : "Shadow";
  const stageToneCls =
    grad?.stage === "core" ? "pipe-pill-ok" : grad?.stage === "sandbox" ? "pipe-pill-cyan" : "pipe-pill-amber";
  const isPendingTick = pool?.source === "registry_synced_pending_tick";
  const shadowIsolatedNow =
    Boolean(pool?.shadow_isolated_from_capital) || (grad?.stage ?? "shadow") === "shadow";

  const nextTargetLabel =
    grad?.next_stage === "core"
      ? `Core (≤${fx(coreCap, 0, "%")})`
      : grad?.next_stage === "sandbox"
        ? `Sandbox (≤${fx(sbCap, 0, "%")})`
        : t("Core active (max stage)", "Core активен (макс. этап)");

  return (
    <div className="stack pipe-page" data-testid="strategy-pipeline-workspace">
      {/* 1. Foundry Hero Banner */}
      <section className="card pipe-hero">
        <div className="pipe-hero-top">
          <div className="pipe-hero-copy">
            <div className="pipe-hero-eyebrow">
              <span className={`pipe-live-pill ${stageToneCls}`} data-testid="pipeline-stage-pill">
                <span className="pipe-live-dot" aria-hidden="true" />
                {t("Live Capital Stage", "Текущий этап капитала")}: {stageLabel} (
                {capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"})
              </span>
              <span className="pipe-sync-pill mono">
                {isPendingTick
                  ? t("Registry synced · awaiting :12 tick", "Реестр обновлён · ждём тик :12")
                  : pool?.last_replenished_date_utc
                    ? `${t("Synced", "Синк")}: ${pool.last_replenished_date_utc}`
                    : t("Autonomous 0→Prod Pipeline", "Автономный конвейер 0→Прод")}
              </span>
            </div>
            <h2 className="pipe-hero-title">
              {t(
                "Strategy Pipeline: From 0 → Live Fund Capital",
                "Конвейер стратегий: от идеи 0 → до реального капитала",
              )}
            </h2>
            <p className="pipe-hero-lead">
              {t(
                "Every candidate must survive stress tests, orthogonality checks, progressive real-time OOS holds (1d → 7d → 14d), and a 3-stage capital vault (0% → 6% → 15%) before touching fund capital.",
                "Каждая стратегия проходит стресс-тесты, фильтр новизны, реальную OOS-выдержку (1д → 7д → 14д), защитный CI-шлюз и 3-ступенчатый допуск капитала (0% → 6% → 15%) — с авто-карантином при сбое.",
              )}
            </p>
            <div className="pipe-hero-actions">
              {onNavigate && (
                <>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onNavigate("lab", "lab")}
                  >
                    {t("🧬 Open R&D Pool Table →", "🧬 Таблица пула в R&D →")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onNavigate("portfolio", "summary")}
                  >
                    {t("💼 Autopilot Fund →", "💼 Автопилот-фонд →")}
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="pipe-hero-metrics" data-testid="pipeline-hero-metrics">
            <div className="pipe-metric-tile">
              <div className="pipe-metric-label">{t("Models in Registry", "Моделей в пуле")}</div>
              <div className="pipe-metric-value mono">
                {fmtInt(counts.total)}
                <span className="pipe-metric-denom">/25</span>
              </div>
              <div className="pipe-metric-sub mono">
                {fmtInt(counts.active)} {t("live", "в работе")} · {fmtInt(counts.quarantined)}{" "}
                {t("quar", "карант.")}
              </div>
            </div>

            <div className="pipe-metric-tile">
              <div className="pipe-metric-label">{t("Capital Cap", "Лимит капитала")}</div>
              <div className={`pipe-metric-value mono ${capPct > 0 ? "pos" : "pipe-val-amber"}`}>
                {capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"}
              </div>
              <div className="pipe-metric-sub mono">
                {actualApPct !== null && actualApPct >= 0.05
                  ? `${t("Autopilot", "Фонд")}: ${fx(actualApPct, 1, "%")}`
                  : t("0% fund money at risk", "0% денег фонда в риске")}
              </div>
            </div>

            <div className="pipe-metric-tile">
              <div className="pipe-metric-label">{t("Next Stage Progress", "До след. ступени")}</div>
              <div className="pipe-metric-value mono">{fx(grad?.progress_pct ?? 0, 1, "%")}</div>
              <div className="pipe-metric-sub mono">
                {fx(grad?.sleeve_live_hours ?? 0, 0, hSuffix)} /{" "}
                {fx(grad?.stage === "sandbox" ? coreHours : sbHours, 0, hSuffix)}
              </div>
            </div>

            <div className="pipe-metric-tile">
              <div className="pipe-metric-label">{t("Paper Sleeve Equity", "Бумажный счёт пула")}</div>
              <div className="pipe-metric-value mono">{fmtUsd(sleeveEq)}</div>
              <div className="pipe-metric-sub mono">
                <span className={signCls(sleeveRet)}>{fmtPct(sleeveRet, 2)}</span>
                {" · "}β {fmtBeta(grad?.net_btc_beta)} · {t("net", "нетт.")}{" "}
                {fx(pool?.internal_netting_pct ?? 0, 0, "%")}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 2. SIGNATURE: Interactive 7-Stage 0 -> Prod Pipeline Schematic */}
      <section className="card pipe-schematic-card" data-testid="pipeline-schematic">
        <div className="pipe-schematic-head">
          <div>
            <h3 className="section-title">
              {t("0 → Production Conveyor Map", "Визуальная карта конвейера 0 → Прод")}
            </h3>
            <div className="section-sub">
              {t(
                "Click any stage to inspect its exact filters, thresholds, live status, and fail-closed behavior",
                "Нажмите на любой этап, чтобы увидеть его фильтры, пороги, живой статус и реакцию на сбой",
              )}
            </div>
          </div>
          <div className="pipe-zone-legend">
            <span className="pipe-zone-tag pipe-zone-research">
              <span className="pipe-zone-dot" /> {t("01–04 Research & Airlock", "01–04 Отбор и шлюз")}
            </span>
            <span className="pipe-zone-tag pipe-zone-capital">
              <span className="pipe-zone-dot" /> {t("05–07 Live Capital Vault", "05–07 Защита капитала")}
            </span>
            <span className="pipe-zone-tag pipe-zone-safety">
              <span className="pipe-zone-dot" /> {t("Auto-Quarantine Loop", "Контур авто-карантина")}
            </span>
          </div>
        </div>

        {/* 7-Stage Interactive Conveyor Track */}
        <div className="pipe-track" role="tablist" aria-label={t("Pipeline stages", "Этапы конвейера")}>
          {mainStages.map((stage, idx) => {
            const isSelected = selectedStage === stage.id;
            const isLiveCurrent = currentStageId === stage.id;
            const isAirlock = stage.id === "ci_airlock";
            const stageFill =
              stage.id === "shadow" && grad?.stage === "shadow"
                ? clampPct(grad.progress_pct)
                : stage.id === "sandbox" && grad?.stage === "sandbox"
                  ? clampPct(grad.progress_pct)
                  : stage.id === "core" && grad?.stage === "core"
                    ? 100
                    : stage.zone === "research" || stage.zone === "airlock"
                      ? 100
                      : stage.id === "shadow" && grad?.stage !== "shadow"
                        ? 100
                        : 0;

            return (
              <div key={stage.id} className="pipe-track-cell">
                {idx > 0 && (
                  <div
                    className={`pipe-conduit ${isAirlock ? "pipe-conduit-airlock" : ""} ${
                      stage.zone === "capital" ? "pipe-conduit-capital" : ""
                    }`}
                    aria-hidden="true"
                  >
                    <svg viewBox="0 0 36 24" className="pipe-conduit-svg">
                      <line x1="2" y1="12" x2="28" y2="12" className="pipe-conduit-base" />
                      <line
                        x1="2"
                        y1="12"
                        x2="28"
                        y2="12"
                        className="pipe-conduit-pulse"
                        style={{ "--pipe-delay": `${idx * 0.25}s` } as CSSProperties}
                      />
                      <polyline points="24,7 30,12 24,17" className="pipe-conduit-arrow" />
                    </svg>
                  </div>
                )}

                <button
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  data-testid={`pipeline-stage-${stage.id}`}
                  className={[
                    "pipe-node",
                    `pipe-tone-${stage.tone}`,
                    isSelected ? "pipe-node-selected" : "",
                    isLiveCurrent ? "pipe-node-live" : "",
                    isAirlock ? "pipe-node-airlock" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={() => setSelectedStage(stage.id)}
                >
                  <div className="pipe-node-top">
                    <span className="pipe-node-step mono">{stage.stepNum}</span>
                    <span className="pipe-node-icon">
                      <StageIcon id={stage.id} />
                    </span>
                    {isLiveCurrent && (
                      <span className="pipe-node-here" title={t("Current live stage", "Текущий этап на проде")}>
                        LIVE
                      </span>
                    )}
                  </div>

                  <div className="pipe-node-title">
                    {lang === "ru" ? stage.titleRu : stage.titleEn}
                  </div>
                  <div className="pipe-node-short mono">
                    {lang === "ru" ? stage.shortRu : stage.shortEn}
                  </div>

                  <div className="pipe-node-foot">
                    <span className="pipe-node-cap mono">
                      {lang === "ru" ? stage.capBadgeRu : stage.capBadgeEn}
                    </span>
                    <span className="pipe-node-livechip mono">{stage.liveChip}</span>
                  </div>

                  <div className="pipe-node-bar" aria-hidden="true">
                    <div className="pipe-node-bar-fill" style={{ width: `${stageFill}%` }} />
                  </div>
                </button>
              </div>
            );
          })}
        </div>

        {/* Safety & Auto-Quarantine Return Feedback Track */}
        <div className="pipe-safety-wrap">
          <div className="pipe-safety-rail" aria-hidden="true">
            <svg viewBox="0 0 800 32" preserveAspectRatio="none" className="pipe-safety-svg">
              <path
                d="M 740 2 L 740 18 Q 740 26 730 26 L 68 26 Q 58 26 58 18 L 58 6"
                fill="none"
                className="pipe-safety-path"
              />
              <polyline points="52,12 58,4 64,12" fill="none" className="pipe-safety-arrow" />
            </svg>
          </div>
          <button
            type="button"
            data-testid="pipeline-stage-safety"
            aria-pressed={selectedStage === "safety"}
            className={`pipe-safety-bar ${selectedStage === "safety" ? "pipe-safety-bar-selected" : ""}`}
            onClick={() => setSelectedStage("safety")}
          >
            <span className="pipe-safety-icon">
              <StageIcon id="safety" />
            </span>
            <span className="pipe-safety-copy">
              <strong>{lang === "ru" ? safetyStage.titleRu : safetyStage.titleEn}:</strong>{" "}
              <span className="muted">
                {t(
                  "Model DD ≥6% / |BTC corr| >0.28 / Sharpe <-0.5 → instant 0% quarantine · Sleeve breach steps 15% → 6% → 0%",
                  "DD модели ≥6% / |BTC corr| >0.28 / Sharpe <-0.5 → мгновенный карантин 0% · Просадка пула снижает лимит 15% → 6% → 0%",
                )}
              </span>
            </span>
            <span
              className={`badge ${counts.quarantined > 0 ? "badge-warn" : "badge-ok"} mono`}
              style={{ flexShrink: 0 }}
            >
              {counts.quarantined > 0
                ? `${fmtInt(counts.quarantined)} ${t("quarantined", "в карантине")}`
                : t("0 quarantined · clean", "0 в карантине · норма")}
            </span>
          </button>
        </div>

        {/* Selected Stage Blueprint Inspector */}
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
                  {proMode
                    ? lang === "ru"
                      ? activeStageSpec.proDescRu
                      : activeStageSpec.proDescEn
                    : lang === "ru"
                      ? activeStageSpec.simpleDescRu
                      : activeStageSpec.simpleDescEn}
                </div>
              </div>
            </div>
            <div className="pipe-inspector-badges">
              <span className="pipe-inspector-cap mono">
                {lang === "ru" ? activeStageSpec.capBadgeRu : activeStageSpec.capBadgeEn}
              </span>
              <span className="pipe-inspector-live mono">{activeStageSpec.liveChip}</span>
            </div>
          </div>

          <div className="pipe-gates-grid">
            {activeStageSpec.gates.map((gate, i) => (
              <div key={`${activeStageSpec.id}-g-${i}`} className={`pipe-gate-card pipe-gate-${gate.state}`}>
                <div className="pipe-gate-top">
                  <span className="pipe-gate-status" aria-hidden="true">
                    {gate.state === "pass" ? "✓" : gate.state === "warn" ? "!" : gate.state === "pending" ? "◷" : "◆"}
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

          <div className="pipe-outcomes">
            <div className="pipe-outcome pipe-outcome-pass">
              <span className="pipe-outcome-tag">{t("IF PASSED", "ЕСЛИ ПРОЙДЕН")}</span>
              <span>{lang === "ru" ? activeStageSpec.passOutcomeRu : activeStageSpec.passOutcomeEn}</span>
            </div>
            <div className="pipe-outcome pipe-outcome-fail">
              <span className="pipe-outcome-tag">{t("IF FAILED", "ПРИ СБОЕ")}</span>
              <span>{lang === "ru" ? activeStageSpec.failOutcomeRu : activeStageSpec.failOutcomeEn}</span>
            </div>
          </div>
        </div>
      </section>

      {/* 3. 3-Stage Capital Protection Vault & Live Blocker Checklist */}
      <div className="pipe-vault-grid">
        <section className="card pipe-vault-card" data-testid="pipeline-capital-vault">
          <div className="section-header" style={{ marginBottom: 8 }}>
            <div>
              <h3 className="section-title">
                {t("3-Stage Capital Protection Vault", "3-ступенчатая защита капитала")}
              </h3>
              <div className="section-sub">
                {t(
                  "Fail-closed Autopilot weight limits — zero capital exposure until live proof completes",
                  "Жёсткие лимиты Автопилота — деньги фонда закрыты, пока модели не докажут прибыль вживую",
                )}
              </div>
            </div>
            <span className={`badge ${grad?.stage === "core" ? "badge-ok" : grad?.stage === "sandbox" ? "badge-cyan" : "badge-warn"}`}>
              {stageLabel} · {capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"}
            </span>
          </div>

          <CapitalVaultDial
            stage={grad?.stage ?? "shadow"}
            capWeightPct={capPct}
            actualWeightPct={actualApPct}
            progressPct={grad?.progress_pct ?? 0}
            sandboxCapPct={sbCap}
            coreCapPct={coreCap}
            lang={lang}
          />

          <div className="pipe-invariants">
            <div className="pipe-invariant">
              <div className="pipe-invariant-k">{t("Shadow Isolation Shield", "Щит изоляции Shadow")}</div>
              <div className="pipe-invariant-v mono pos">
                {shadowIsolatedNow
                  ? t("ON · New models = 0%", "ВКЛ · Новые модели = 0%")
                  : t("Active on graduation", "Включится при Sandbox")}
              </div>
              <div className="pipe-invariant-s">
                {t(
                  "New 0-hour models cannot touch funded Sandbox/Core capital until they earn their own 48h live proof.",
                  "Новые модели не могут задеть капитал Sandbox/Core, пока сами не пройдут 48ч живой проверки.",
                )}
              </div>
            </div>

            <div className="pipe-invariant">
              <div className="pipe-invariant-k">{t("Netting & Concentration", "Неттинг и лимиты")}</div>
              <div className="pipe-invariant-v mono">
                {t("Netting", "Неттинг")} {fx(pool?.internal_netting_pct ?? 0, 1, "%")} · ≤25%/{t("model", "мод.")}
              </div>
              <div className="pipe-invariant-s">
                {t(
                  "Opposing signals cancel internally before execution; single coin capped at ≤12%.",
                  "Встречные сигналы схлопываются внутри корзины до биржи; на одну монету не более 12%.",
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="card pipe-readiness-card" data-testid="pipeline-readiness-checklist">
          <div className="section-header" style={{ marginBottom: 10 }}>
            <div>
              <h3 className="section-title">
                {t(`Live Gates to Unlock ${nextTargetLabel}`, `Живые условия для открытия ${nextTargetLabel}`)}
              </h3>
              <div className="section-sub">
                {t(
                  "Every single condition must turn green simultaneously — no manual overrides",
                  "Все условия должны стать зелёными одновременно — обход через офлайн-метки заблокирован",
                )}
              </div>
            </div>
            <span className="badge badge-cyan mono">
              {fmtInt(readinessRows.filter((r) => r.passed).length)}/{fmtInt(readinessRows.length)}{" "}
              {t("ready", "готово")}
            </span>
          </div>

          <div className="pipe-readiness-list">
            {readinessRows.map((row) => (
              <div
                key={row.id}
                className={`pipe-ready-row ${row.passed ? "pipe-ready-pass" : "pipe-ready-wait"}`}
              >
                <div className="pipe-ready-head">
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
                <div className="pipe-ready-bar" aria-hidden="true">
                  <div
                    className="pipe-ready-bar-fill"
                    style={{ width: `${row.passed ? 100 : Math.max(4, row.progressPct)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* 4. Live Strategy Journey Tracker (All 25 Models) */}
      <section className="card pipe-roster-card" data-testid="pipeline-model-roster">
        <div className="pipe-roster-head">
          <div>
            <h3 className="section-title">
              {t("Live Models on the Conveyor", "Живые стратегии на конвейере")} ({fmtInt(filteredModels.length)}/
              {fmtInt(counts.total)})
            </h3>
            <div className="section-sub">
              {t(
                "Select any strategy to inspect its full passport from T0 & OOS verification to live paper PnL and quarantine margins",
                "Выберите любую стратегию, чтобы открыть её паспорт: от T0 и OOS-проверок до живого PnL и запаса до карантина",
              )}
            </div>
          </div>
          <input
            type="search"
            className="input pipe-search"
            aria-label={t("Filter models by name or ID", "Поиск модели по имени или ID")}
            placeholder={t("Search model or ID…", "Поиск модели или ID…")}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>

        {/* Tier + Direction filters */}
        <div className="pipe-filters">
          <div className="pipe-filter-group" role="group" aria-label={t("Filter by tier", "Фильтр по ступени")}>
            {(
              [
                ["all", t("All", "Все"), counts.total],
                ["shadow", "Shadow", counts.shadow],
                ["sandbox", "Sandbox", counts.sandbox],
                ["core", "Core", counts.core],
                ["quarantined", t("Quarantine", "Карантин"), counts.quarantined],
              ] as const
            ).map(([key, label, cnt]) => (
              <button
                key={key}
                type="button"
                className={`pipe-chip ${tierFilter === key ? "pipe-chip-active" : ""}`}
                aria-pressed={tierFilter === key}
                onClick={() => setTierFilter(key)}
              >
                <span>{label}</span>
                <span className="pipe-chip-cnt mono">{fmtInt(cnt)}</span>
              </button>
            ))}
          </div>

          {counts.directions.length > 1 && (
            <div className="pipe-filter-group" role="group" aria-label={t("Filter by direction", "Фильтр по направлению")}>
              <button
                type="button"
                className={`pipe-chip pipe-chip-quiet ${directionFilter === "all" ? "pipe-chip-active" : ""}`}
                onClick={() => setDirectionFilter("all")}
              >
                {t("All directions", "Все направления")}
              </button>
              {counts.directions.map(([dir, cnt]) => (
                <button
                  key={dir}
                  type="button"
                  className={`pipe-chip pipe-chip-quiet ${directionFilter === dir ? "pipe-chip-active" : ""}`}
                  onClick={() => setDirectionFilter(dir)}
                >
                  <span>{directionLabel(dir, lang)}</span>
                  <span className="pipe-chip-cnt mono">{fmtInt(cnt)}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="pipe-roster-split">
          {/* Left: Model Journey List */}
          <div className="pipe-model-list" role="listbox" aria-label={t("Pipeline strategies", "Стратегии конвейера")}>
            {filteredModels.map((m) => {
              const isSelected = inspectedModel?.public_id === m.public_id;
              const liveH = num(m.live_hours) ?? 0;
              const targetH = m.effective_tier === "sandbox" ? coreHours : sbHours;
              const hPct = m.effective_tier === "core" ? 100 : clampPct((liveH / Math.max(1, targetH)) * 100);
              const tierCls = m.quarantined
                ? "badge-warn"
                : m.effective_tier === "core"
                  ? "badge-ok"
                  : m.effective_tier === "sandbox"
                    ? "badge-cyan"
                    : "";

              return (
                <button
                  key={m.public_id}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  data-testid={`pipeline-model-row-${m.public_id}`}
                  className={`pipe-model-row ${isSelected ? "pipe-model-row-selected" : ""}`}
                  onClick={() => setSelectedModelId(m.public_id)}
                >
                  <div className="pipe-model-main">
                    <div className="pipe-model-title-line">
                      <span
                        className={`pipe-model-signal-dot ${
                          m.quarantined
                            ? "dot-red"
                            : m.active_signal
                              ? "dot-green"
                              : "dot-muted"
                        }`}
                        title={
                          m.quarantined
                            ? t("Quarantined", "В карантине")
                            : m.active_signal
                              ? t("Contributing live signal", "Активный сигнал")
                              : t("Awaiting next hourly :12 tick", "Ждёт часового тика :12")
                        }
                      />
                      <span className="pipe-model-name mono">{m.name}</span>
                    </div>
                    <div className="pipe-model-meta">
                      <span className="mono muted">{m.public_id}</span>
                      <span>·</span>
                      <span>{directionLabel(m.direction, lang)}</span>
                      <span>·</span>
                      <span className="mono">{oosStageShort(m.stage_verified, lang)}</span>
                    </div>
                  </div>

                  {/* Mini 4-step journey dots */}
                  <div className="pipe-mini-steps" aria-hidden="true">
                    <span className="pipe-mstep done" title="T0 + OOS" />
                    <span
                      className={`pipe-mstep ${
                        m.quarantined ? "quar" : m.effective_tier === "shadow" ? "curr" : "done"
                      }`}
                      title="Shadow"
                    />
                    <span
                      className={`pipe-mstep ${
                        m.effective_tier === "core" ? "done" : m.effective_tier === "sandbox" ? "curr" : ""
                      }`}
                      title="Sandbox"
                    />
                    <span className={`pipe-mstep ${m.effective_tier === "core" ? "done" : ""}`} title="Core" />
                  </div>

                  <div className="pipe-model-progress">
                    <div className="pipe-model-progress-lbl mono">
                      <span>{fx(liveH, 0, hSuffix)}</span>
                      <span className="muted">/{fx(targetH, 0, hSuffix)}</span>
                    </div>
                    <div className="pipe-model-bar">
                      <div className="pipe-model-bar-fill" style={{ width: `${Math.max(liveH > 0 ? 6 : 0, hPct)}%` }} />
                    </div>
                  </div>

                  <div className="pipe-model-nums mono">
                    <span className={liveH > 0 ? signCls(m.live_total_return_pct) : "muted"}>
                      {liveH > 0 ? fmtPct(m.live_total_return_pct, 2) : "—"}
                    </span>
                    <span className="muted" style={{ fontSize: 11 }}>
                      OOU {fx(m.oou_stressed_sharpe, 2)}
                    </span>
                  </div>

                  <span className={`badge ${tierCls} mono`}>
                    {tierBadgeLabel(m.effective_tier, m.quarantined, lang)}
                  </span>
                </button>
              );
            })}

            {filteredModels.length === 0 && (
              <div className="pipe-empty muted">
                {models.length === 0
                  ? t(
                      "No promoted models in registry yet — awaiting first daily sync.",
                      "В реестре пока нет промоутированных моделей — ожидается первый дневной синк.",
                    )
                  : t(
                      "No strategies match the selected filter.",
                      "По выбранным фильтрам стратегии не найдены.",
                    )}
              </div>
            )}
          </div>

          {/* Right: Live Strategy Journey Passport */}
          {inspectedModel && (
            <aside className="pipe-passport" data-testid="pipeline-model-passport">
              <div className="pipe-passport-eyebrow mono">
                {t("STRATEGY PASSPORT", "ПАСПОРТ СТРАТЕГИИ")} · {inspectedModel.public_id}
              </div>
              <h4 className="pipe-passport-name mono">{inspectedModel.name}</h4>
              <div className="pipe-passport-tags">
                <span className="badge badge-cyan">{directionLabel(inspectedModel.direction, lang)}</span>
                <span
                  className={`badge ${
                    inspectedModel.quarantined
                      ? "badge-warn"
                      : inspectedModel.effective_tier === "core"
                        ? "badge-ok"
                        : inspectedModel.effective_tier === "sandbox"
                          ? "badge-cyan"
                          : ""
                  }`}
                >
                  {tierBadgeLabel(inspectedModel.effective_tier, inspectedModel.quarantined, lang)}
                </span>
                <span className="badge">{oosStageShort(inspectedModel.stage_verified, lang)}</span>
              </div>

              {inspectedModel.quarantined && inspectedModel.quarantine_reason && (
                <div className="pipe-passport-alert">
                  <strong>{t("Quarantine trigger:", "Причина карантина:")}</strong>{" "}
                  <span className="mono">{inspectedModel.quarantine_reason}</span>
                </div>
              )}

              {/* Passport Stage Stepper */}
              <div className="pipe-passport-stepper">
                {[
                  { label: "T0", done: true },
                  { label: t("1d", "1д"), done: oosStageRank(inspectedModel.stage_verified) >= 1 },
                  { label: t("7d", "7д"), done: oosStageRank(inspectedModel.stage_verified) >= 2 },
                  { label: t("14d", "14д"), done: oosStageRank(inspectedModel.stage_verified) >= 3 },
                  {
                    label: "Shadow",
                    done: !inspectedModel.quarantined && inspectedModel.effective_tier !== "shadow",
                    curr: !inspectedModel.quarantined && inspectedModel.effective_tier === "shadow",
                  },
                  {
                    label: "Sandbox",
                    done: !inspectedModel.quarantined && inspectedModel.effective_tier === "core",
                    curr: !inspectedModel.quarantined && inspectedModel.effective_tier === "sandbox",
                  },
                  {
                    label: "Core",
                    done: !inspectedModel.quarantined && inspectedModel.effective_tier === "core",
                  },
                ].map((st) => (
                  <div
                    key={st.label}
                    className={`pipe-pstep ${st.done ? "pipe-pstep-done" : st.curr ? "pipe-pstep-curr" : ""}`}
                  >
                    <span className="pipe-pstep-dot" />
                    <span className="pipe-pstep-lbl mono">{st.label}</span>
                  </div>
                ))}
              </div>

              {/* Passport Metrics Grid */}
              <div className="pipe-passport-grid">
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("T0 Lag+1h Sharpe", "T0 Lag+1ч Sharpe")}</span>
                  <span className="pipe-pcell-v mono">{fx(inspectedModel.t0_lag1h_sharpe, 2)}</span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("OOU Sharpe", "OOU Sharpe")}</span>
                  <span className="pipe-pcell-v mono">{fx(inspectedModel.oou_stressed_sharpe, 2)}</span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("Novelty Angle", "Угол новизны")}</span>
                  <span className="pipe-pcell-v mono">
                    {inspectedModel.novelty_deg != null ? `${fx(inspectedModel.novelty_deg, 1)}°` : "—"}
                  </span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("Ensemble Share", "Доля в ансамбле")}</span>
                  <span className="pipe-pcell-v mono">
                    {inspectedModel.ensemble_share > 0 ? fmtPct(inspectedModel.ensemble_share * 100, 1, false) : "0%"}
                  </span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("Live Hours", "Живые часы")}</span>
                  <span className="pipe-pcell-v mono">
                    {fx(inspectedModel.live_hours, 0, hSuffix)} / {fx(sbHours, 0, hSuffix)}
                  </span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("Live Return", "Живая дох.")}</span>
                  <span
                    className={`pipe-pcell-v mono ${
                      inspectedModel.live_hours > 0 ? signCls(inspectedModel.live_total_return_pct) : "muted"
                    }`}
                  >
                    {inspectedModel.live_hours > 0 ? fmtPct(inspectedModel.live_total_return_pct, 2) : "—"}
                  </span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("Live DD (limit -6%)", "Живой DD (лимит -6%)")}</span>
                  <span className="pipe-pcell-v mono">
                    {inspectedModel.live_hours > 0 ? fmtPct(inspectedModel.live_max_dd_pct, 2) : "—"}
                  </span>
                </div>
                <div className="pipe-pcell">
                  <span className="pipe-pcell-k">{t("Live BTC Corr (≤0.28)", "BTC корр. (≤0.28)")}</span>
                  <span className="pipe-pcell-v mono">
                    {inspectedModel.live_btc_corr != null ? fmtBeta(inspectedModel.live_btc_corr) : "—"}
                  </span>
                </div>
              </div>

              {proMode && (
                <div className="pipe-passport-pro mono">
                  {inspectedModel.code_sha256 && <span>SHA: {inspectedModel.code_sha256}</span>}
                  {inspectedModel.promoted_at_utc && (
                    <span>
                      {t("Promoted", "Добавлена")}: {inspectedModel.promoted_at_utc}
                    </span>
                  )}
                  <span>
                    {t("Live Sharpe", "Живой Sharpe")}:{" "}
                    {inspectedModel.live_sharpe != null ? fx(inspectedModel.live_sharpe, 2) : "—"}
                  </span>
                </div>
              )}
            </aside>
          )}
        </div>
      </section>
    </div>
  );
}
