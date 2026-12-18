import type { PromotedAlphaPoolModel } from "./types";

export const DIRECTION_LABELS: Record<string, { en: string; ru: string }> = {
  basis_microstructure: { en: "Basis Microstructure", ru: "Микроструктура базиса" },
  residual_momentum: { en: "Residual Momentum", ru: "Остаточный импульс" },
  xs_reversal: { en: "Price Reversal", ru: "Возврат цены" },
  funding_shock: { en: "Funding Shock", ru: "Шок фандинга" },
  oi_imbalance: { en: "Open Interest", ru: "Баланс позиций" },
  intraday_structure: { en: "Intraday Flow", ru: "Дневной поток" },
  vol_regime: { en: "Volatility", ru: "Волатильность" },
  whale_ats_flow: { en: "Whale Trade Size (ATS)", ru: "Средний чек китов (ATS)" },
  downside_convexity: { en: "Downside Beta Premium", ru: "Премия беты падения" },
  signed_jump_semivar: { en: "Signed Jump Semivariance", ru: "Семивариация скачков" },
  range_expansion: { en: "Range Expansion (3d/21d)", ru: "Расширение диапазона (3д/21д)" },
  low_tail_kurtosis: { en: "Low Tail Kurtosis (21d)", ru: "Низкий эксцесс хвостов (21д)" },
  funding_carry_vol: { en: "Funding Carry / Vol (7d)", ru: "Кэрри фандинга / вол. (7д)" },
};

export function directionLabel(dir: string, lang: "en" | "ru"): string {
  const known = DIRECTION_LABELS[dir];
  if (known) return lang === "ru" ? known.ru : known.en;
  return dir.replace(/_/g, " ");
}

export function humanizeModelName(raw: string): string {
  if (!raw) return "—";
  return raw
    .replace(/_/g, " ")
    .replace(/\b([a-z])/g, (m) => m.toUpperCase())
    .replace(/\bV(\d+)\b/g, "v$1");
}

export function oosStageRank(stageVerified: string): number {
  if (
    stageVerified === "multi_era_833d_hl_oou_passed" ||
    stageVerified === "multi_era_540d_oou_passed" ||
    stageVerified === "multi_era_540d_liq5m_passed"
  ) {
    return 4;
  }
  if (stageVerified === "forward_14d_passed") return 3;
  if (stageVerified === "forward_7d_passed") return 2;
  if (stageVerified === "forward_1d_passed") return 1;
  return 0;
}

export function oosStageShort(stageVerified: string, lang: "en" | "ru"): string {
  if (stageVerified === "multi_era_833d_hl_oou_passed") return lang === "ru" ? "833д HL+OOU ✓" : "833d HL+OOU ✓";
  if (stageVerified === "multi_era_540d_oou_passed") return lang === "ru" ? "540д OOU ✓" : "540d OOU ✓";
  if (stageVerified === "multi_era_540d_liq5m_passed") return lang === "ru" ? "540д LIQ5M ✓" : "540d LIQ5M ✓";
  if (stageVerified === "forward_14d_passed") return lang === "ru" ? "14 дней ✓" : "14d check ✓";
  if (stageVerified === "forward_7d_passed") return lang === "ru" ? "7 дней ✓" : "7d check ✓";
  if (stageVerified === "forward_1d_passed") return lang === "ru" ? "1 день ✓" : "1d check ✓";
  return stageVerified || "—";
}

export function modelStatus(model: PromotedAlphaPoolModel, lang: "en" | "ru"): string {
  if (model.status === "retired") return lang === "ru" ? "Снята" : "Retired";
  if (model.capacity_excluded) return lang === "ru" ? "Ждёт места" : "Waiting for a slot";
  const { effective_tier: tier, quarantined } = model;
  if (quarantined) return lang === "ru" ? "Карантин" : "Quarantine";
  if (tier === "core") return "Core";
  if (tier === "sandbox") return "Sandbox";
  return "Shadow";
}
