import { normalizeTargetPhase, type Goal100DisplayState } from "./forwardPaperPhase";
import type { ForwardPaperCandidate } from "./types";

type Lang = "en" | "ru";

export const DIVISION_LABELS: Record<string, { en: string; ru: string }> = {
  crypto_perp_onchain: { en: "Crypto Perp", ru: "Крипто Perp" },
  tradfi_equities_pairs: { en: "TradFi Pairs", ru: "Пары акций" },
  uw_hip3_equities: { en: "UW / HIP-3", ru: "UW / HIP-3" },
  phase_vol_regime: { en: "Phase / Vol", ru: "Фазы / Вола" },
  macro_commod_fx_rates: { en: "Macro / FX", ru: "Макро / FX" },
  cross_market_etf_ml: { en: "Cross-Market", ru: "Кросс-маркет" },
};

const VENUES: Record<string, { tag: string; name: string }> = {
  coinbase: { tag: "CB", name: "Coinbase" },
  kraken: { tag: "KR", name: "Kraken" },
  upbit: { tag: "UP", name: "Upbit" },
  bitfinex: { tag: "BF", name: "Bitfinex" },
  unusual_whales: { tag: "UW", name: "Unusual Whales" },
  uw_skew: { tag: "UW skew", name: "Unusual Whales (skew)" },
  hyperliquid: { tag: "HL", name: "Hyperliquid" },
  deribit: { tag: "DRB", name: "Deribit" },
  binance: { tag: "BN", name: "Binance" },
  bybit: { tag: "BB", name: "Bybit" },
  hip3: { tag: "HIP3", name: "HIP-3" },
  yahoo: { tag: "YF", name: "Yahoo Finance" },
  defillama: { tag: "DL", name: "DefiLlama" },
  hl_ext: { tag: "HL150", name: "Hyperliquid (HL150)" },
};

export function venueTag(v: string): string {
  return VENUES[v]?.tag ?? v.toUpperCase().slice(0, 3);
}

export function venueName(v: string): string {
  return VENUES[v]?.name ?? v;
}

export type CandidateGroup = "super_alpha_2" | "goal_100" | "base";

/** Super-Alpha 2.0, Goal-100, or the earlier base set (Colab champions and the alpha hunt). */
export function candidateGroup(c: Pick<ForwardPaperCandidate, "group">): CandidateGroup {
  return c.group === "super_alpha_2" || c.group === "goal_100" ? c.group : "base";
}

export function candidateGroupLabel(group: CandidateGroup, lang: Lang): string {
  if (group === "super_alpha_2") return "Super-Alpha 2.0";
  if (group === "goal_100") return "Goal-100";
  return lang === "ru" ? "Базовые" : "Base set";
}

export function candidateTitle(c: ForwardPaperCandidate, lang: Lang): string {
  return (lang === "ru" ? c.label_ru : c.label_en) || c.candidate_id;
}

export function divisionLabel(division: string | null | undefined, lang: Lang): string {
  if (!division) return "—";
  return DIVISION_LABELS[division]?.[lang] ?? division;
}

const TIER_PILLS: Record<string, { code: string; cls: string }> = {
  T0_SUPER_CORE: { code: "T0", cls: "pipe-tier-t0" },
  T1_HIGH_OCTANE: { code: "T1★", cls: "pipe-tier-t1s" },
  T1_CORE: { code: "T1", cls: "pipe-tier-t1" },
  T2_UPGRADE: { code: "T2★", cls: "pipe-tier-t2" },
  T2_DIVERSIFIER: { code: "T2", cls: "pipe-tier-t2" },
};

/** `null` for strategies the research did not tier (the base set). */
export function tierPill(tier: string | null | undefined): { code: string; cls: string } | null {
  if (!tier) return null;
  return TIER_PILLS[tier] ?? { code: tier, cls: "pipe-tier-t2" };
}

export const STATE_LABELS: Record<Goal100DisplayState, { en: string; ru: string; dot: string }> = {
  gate_ready: { en: "Gate", ru: "Готов", dot: "pipe-dot-gate" },
  active: { en: "Active", ru: "Активна", dot: "pipe-dot-active" },
  phase_wait: { en: "Phase wait", ru: "Ожид. фазы", dot: "pipe-dot-phase" },
  flat: { en: "No signal", ru: "Вне позиции", dot: "pipe-dot-flat" },
  pending: { en: "Pending", ru: "Ждёт тик", dot: "pipe-dot-pend" },
};

/** Before the first worker tick the tracker reports zeros, which are not results yet. */
export function hasResult(c: Pick<ForwardPaperCandidate, "status">): boolean {
  return c.status !== "pending";
}

/** What the state means in a sentence, or `null` when the numbers speak for themselves. */
export function stateNote(
  state: Goal100DisplayState,
  c: Pick<ForwardPaperCandidate, "target_phase">,
  currentPhase: string | null | undefined,
  t: (en: string, ru: string) => string,
): string | null {
  if (state === "pending") {
    return t("Awaiting the first worker tick: no results yet.", "Ожидает первого тика воркера: результатов ещё нет.");
  }
  if (state === "gate_ready") {
    return t("The observation goals are met: ready for an admission review.", "Цели наблюдения выполнены: готова к проверке на допуск.");
  }
  if (state === "phase_wait") {
    const target = normalizeTargetPhase(c.target_phase);
    const now = normalizeTargetPhase(currentPhase);
    return t(
      `Trades only in market phase ${target}. It is ${now} now, so there are no positions.`,
      `Торгует только в фазе рынка ${target}. Сейчас ${now}, поэтому позиций нет.`,
    );
  }
  return null;
}
