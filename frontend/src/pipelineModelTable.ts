import { num } from "./helpers";
import { extractCohortDateUtc } from "./pipelineDailyStats";
import { directionLabel, humanizeModelName, oosStageRank, oosStageShort } from "./pipelineModelLabels";
import type { PromotedAlphaPoolModel } from "./types";

export type TierFilter = "all" | "shadow" | "sandbox" | "core" | "quarantined" | "retired" | "waiting";
export type PnlFilter = "all" | "positive" | "negative";
export type SortDir = "asc" | "desc";

export type PipelineSortKey =
  | "smart"
  | "name"
  | "direction"
  | "live_hours"
  | "live_return"
  | "max_dd"
  | "tstat"
  | "share"
  | "oos"
  | "oou_sharpe"
  | "btc_corr"
  | "date"
  | "status";

export interface PipelineModelFilters {
  tier: TierFilter;
  selectedDate: string | null;
  direction: string;
  oosStage: string;
  pinnedOnly: boolean;
  activeSignalOnly: boolean;
  pnlFilter: PnlFilter;
  searchQuery: string;
}

export interface FilterOption {
  value: string;
  label: string;
  count: number;
}

export const SORT_LABELS: Record<PipelineSortKey, { en: string; ru: string }> = {
  smart: { en: "Default", ru: "По умолчанию" },
  name: { en: "Model", ru: "Модель" },
  direction: { en: "Family", ru: "Направление" },
  live_hours: { en: "Live Proof", ru: "Проверка" },
  live_return: { en: "Return", ru: "Доходность" },
  max_dd: { en: "Max DD", ru: "Просадка" },
  tstat: { en: "Evidence (t)", ru: "t-стат." },
  share: { en: "Share", ru: "Доля" },
  oos: { en: "OOS", ru: "OOS" },
  oou_sharpe: { en: "OOU Sharpe", ru: "OOU Sharpe" },
  btc_corr: { en: "BTC ρ", ru: "BTC ρ" },
  date: { en: "Added", ru: "Дата" },
  status: { en: "Status", ru: "Статус" },
};

export function defaultSortDir(key: PipelineSortKey): SortDir {
  return key === "name" || key === "direction" ? "asc" : "desc";
}

export function modelStatusRank(m: PromotedAlphaPoolModel): number {
  if (m.status === "retired") return -1;
  if (m.capacity_excluded) return 0;
  if (m.quarantined) return 1;
  if (m.effective_tier === "core") return 4;
  if (m.effective_tier === "sandbox") return 3;
  return 2;
}

export function buildDirectionOptions(
  models: readonly PromotedAlphaPoolModel[],
  lang: "en" | "ru",
): FilterOption[] {
  const counts = new Map<string, number>();
  for (const m of models) {
    if (!m.direction) continue;
    counts.set(m.direction, (counts.get(m.direction) ?? 0) + 1);
  }
  const locale = lang === "ru" ? "ru" : "en";
  return Array.from(counts.entries())
    .map(([value, count]) => ({
      value,
      label: directionLabel(value, lang),
      count,
    }))
    .sort((a, b) => {
      if (b.count !== a.count) return b.count - a.count;
      return a.label.localeCompare(b.label, locale);
    });
}

export function buildOosStageOptions(
  models: readonly PromotedAlphaPoolModel[],
  lang: "en" | "ru",
): FilterOption[] {
  const counts = new Map<string, number>();
  for (const m of models) {
    if (!m.stage_verified) continue;
    counts.set(m.stage_verified, (counts.get(m.stage_verified) ?? 0) + 1);
  }
  return Array.from(counts.entries())
    .map(([value, count]) => ({
      value,
      label: oosStageShort(value, lang),
      count,
    }))
    .sort((a, b) => {
      const dRank = oosStageRank(b.value) - oosStageRank(a.value);
      if (dRank !== 0) return dRank;
      return b.count - a.count;
    });
}

export function filterPipelineModels(
  models: readonly PromotedAlphaPoolModel[],
  filters: PipelineModelFilters,
): PromotedAlphaPoolModel[] {
  const q = filters.searchQuery.trim().toLowerCase();
  return models.filter((m) => {
    if (filters.selectedDate && extractCohortDateUtc(m.promoted_at_utc) !== filters.selectedDate) return false;
    if (filters.tier === "waiting" && !m.capacity_excluded) return false;
    if (m.capacity_excluded && filters.tier !== "waiting" && filters.tier !== "all") return false;
    if (filters.tier === "retired" && m.status !== "retired") return false;
    if (m.status === "retired" && filters.tier !== "retired" && filters.tier !== "all") return false;
    if (filters.tier === "quarantined" && !m.quarantined) return false;
    if (filters.tier === "core" && (m.quarantined || m.effective_tier !== "core")) return false;
    if (filters.tier === "sandbox" && (m.quarantined || m.effective_tier !== "sandbox")) return false;
    if (
      filters.tier === "shadow" &&
      (m.quarantined || m.effective_tier === "core" || m.effective_tier === "sandbox")
    ) {
      return false;
    }
    if (filters.direction !== "all" && m.direction !== filters.direction) return false;
    if (filters.oosStage !== "all" && m.stage_verified !== filters.oosStage) return false;
    if (filters.pinnedOnly && !m.pinned) return false;
    if (filters.activeSignalOnly && !m.active_signal) return false;
    if (filters.pnlFilter === "positive") {
      if ((num(m.live_hours) ?? 0) <= 0 || (num(m.live_total_return_pct) ?? 0) <= 0) return false;
    } else if (filters.pnlFilter === "negative") {
      if ((num(m.live_hours) ?? 0) <= 0 || (num(m.live_total_return_pct) ?? 0) >= 0) return false;
    }
    if (q) {
      const hay = [
        m.name,
        humanizeModelName(m.name),
        m.public_id,
        m.direction,
        directionLabel(m.direction, "en"),
        directionLabel(m.direction, "ru"),
        m.stage_verified,
        extractCohortDateUtc(m.promoted_at_utc),
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function getNumericSortValue(m: PromotedAlphaPoolModel, key: PipelineSortKey): number | null {
  const liveH = num(m.live_hours) ?? 0;
  switch (key) {
    case "live_hours":
      if (m.status === "retired" || m.capacity_excluded) return null;
      return liveH;
    case "live_return":
      return liveH > 0 ? num(m.live_total_return_pct) : null;
    case "max_dd":
      return liveH > 0 ? num(m.live_max_dd_pct) : null;
    case "tstat":
      return num(m.live_tstat);
    case "share":
      return num(m.ensemble_share);
    case "oos":
      return oosStageRank(m.stage_verified);
    case "oou_sharpe":
      return num(m.oou_stressed_sharpe);
    case "btc_corr":
      return num(m.live_btc_corr);
    case "status":
      return modelStatusRank(m);
    default:
      return null;
  }
}

export function sortPipelineModels(
  models: readonly PromotedAlphaPoolModel[],
  sortKey: PipelineSortKey,
  sortDir: SortDir,
  lang: "en" | "ru",
): PromotedAlphaPoolModel[] {
  const locale = lang === "ru" ? "ru" : "en";
  const mult = sortDir === "asc" ? 1 : -1;

  return [...models].sort((a, b) => {
    if (sortKey === "smart") {
      const dStatus = modelStatusRank(b) - modelStatusRank(a);
      if (dStatus !== 0) return dStatus;
      const dHours = (num(b.live_hours) ?? 0) - (num(a.live_hours) ?? 0);
      if (dHours !== 0) return dHours;
      const dRet = (num(b.live_total_return_pct) ?? -Infinity) - (num(a.live_total_return_pct) ?? -Infinity);
      if (dRet !== 0) return dRet;
      return a.name.localeCompare(b.name, locale);
    }

    if (sortKey === "name") {
      return mult * humanizeModelName(a.name).localeCompare(humanizeModelName(b.name), locale);
    }

    if (sortKey === "direction") {
      const cmp = directionLabel(a.direction, lang).localeCompare(directionLabel(b.direction, lang), locale);
      if (cmp !== 0) return mult * cmp;
      return humanizeModelName(a.name).localeCompare(humanizeModelName(b.name), locale);
    }

    if (sortKey === "date") {
      const da = extractCohortDateUtc(a.promoted_at_utc);
      const db = extractCohortDateUtc(b.promoted_at_utc);
      const aEmpty = da === "—";
      const bEmpty = db === "—";
      if (aEmpty && bEmpty) return 0;
      if (aEmpty) return 1;
      if (bEmpty) return -1;
      const cmp = da.localeCompare(db);
      if (cmp !== 0) return mult * cmp;
      return humanizeModelName(a.name).localeCompare(humanizeModelName(b.name), locale);
    }

    const va = getNumericSortValue(a, sortKey);
    const vb = getNumericSortValue(b, sortKey);
    if (va === null && vb === null) {
      return humanizeModelName(a.name).localeCompare(humanizeModelName(b.name), locale);
    }
    if (va === null) return 1;
    if (vb === null) return -1;
    if (va !== vb) return mult * (va - vb);
    return humanizeModelName(a.name).localeCompare(humanizeModelName(b.name), locale);
  });
}

export function stageVerificationTip(stageVerified: string, lang: "en" | "ru"): string {
  const isRu = lang === "ru";
  switch (stageVerified) {
    case "multi_era_833d_hl_oou_passed":
      return isRu
        ? "Прошла мульти-эпохальную проверку 833 дня на Hyperliquid и внешних данных (OOU)."
        : "Passed 833-day multi-era verification on Hyperliquid and out-of-universe (OOU) data.";
    case "multi_era_540d_oou_passed":
      return isRu
        ? "Прошла проверку 540 дней на внешних монетах (OOU) вне обучающей выборки."
        : "Passed 540-day multi-era verification on unseen out-of-universe (OOU) coins.";
    case "multi_era_540d_liq5m_passed":
      return isRu
        ? "Прошла проверку 540 дней на ликвидной вселенной ($5M+ объёма)."
        : "Passed 540-day verification on the liquid universe ($5M+ volume).";
    case "forward_14d_passed":
      return isRu
        ? "Прошла 14-дневный экзамен на новых рыночных данных после заморозки кода."
        : "Passed the 14-day live out-of-sample hold after code freeze.";
    case "forward_7d_passed":
      return isRu
        ? "Прошла 7-дневный экзамен на новых данных (низкая корреляция с пулом и плюс)."
        : "Passed the 7-day live out-of-sample hold (low pool correlation and positive return).";
    case "forward_1d_passed":
      return isRu
        ? "Прошла суточный экзамен (fail-closed): ≥18 новых часов, доходность > -2.5%, просадка > -4%."
        : "Passed the 1-day fail-closed hold: ≥18 live hours, return > -2.5%, drawdown > -4%.";
    default:
      return stageVerified
        ? isRu
          ? `Этап проверки: ${stageVerified}`
          : `Verification stage: ${stageVerified}`
        : "—";
  }
}
