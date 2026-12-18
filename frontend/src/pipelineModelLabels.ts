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
  candle_micro: { en: "Wick Rejection Flow", ru: "Давление теней свечей" },
  liquidity_micro: { en: "Vol-Neutral Amihud", ru: "Амихуд (нейтр. к вол.)" },
  pair_vol_defi: { en: "Pair Vol Expand (DeFi)", ru: "Пара: вол-спред DeFi" },
  pair_vol_meme: { en: "Pair Vol Expand (Meme)", ru: "Пара: вол-спред Meme" },
  pair_vol_ai: { en: "Pair Vol Expand (AI)", ru: "Пара: вол-спред AI" },
  pair_vol_l1: { en: "Pair Vol Expand (L1)", ru: "Пара: вол-спред L1" },
  pair_vol_privacy_pow: { en: "Pair Vol Expand (PoW)", ru: "Пара: вол-спред PoW" },
  pair_carry_ai: { en: "Pair Funding Carry (AI)", ru: "Пара: кэрри AI" },
  pair_carry_meme: { en: "Pair Funding Carry (Meme)", ru: "Пара: кэрри Meme" },
  pair_carry_defi: { en: "Pair Funding Carry (DeFi)", ru: "Пара: кэрри DeFi" },
  pair_carry_l1: { en: "Pair Funding Carry (L1)", ru: "Пара: кэрри L1" },
  pair_carry_privacy_pow: { en: "Pair Funding Carry (PoW)", ru: "Пара: кэрри PoW" },
  pair_trend_defi: { en: "Pair Trend (DeFi)", ru: "Пара: тренд DeFi" },
  pair_trend_meme: { en: "Pair Trend (Meme)", ru: "Пара: тренд Meme" },
  pair_trend_l1: { en: "Pair Trend (L1)", ru: "Пара: тренд L1" },
  pair_trend_ai: { en: "Pair Trend (AI)", ru: "Пара: тренд AI" },
  pair_trend_privacy_pow: { en: "Pair Trend (PoW)", ru: "Пара: тренд PoW" },
  pair_mr_defi: { en: "Pair Mean-Rev (DeFi)", ru: "Пара: возврат DeFi" },
  pair_mr_meme: { en: "Pair Mean-Rev (Meme)", ru: "Пара: возврат Meme" },
  pair_mr_l1: { en: "Pair Mean-Rev (L1)", ru: "Пара: возврат L1" },
  pair_mr_ai: { en: "Pair Mean-Rev (AI)", ru: "Пара: возврат AI" },
  pair_mr_privacy_pow: { en: "Pair Mean-Rev (PoW)", ru: "Пара: возврат PoW" },
  sector_rv_trend: { en: "Sector RV Trend", ru: "Секторный RV тренд" },
  sector_rv_carry: { en: "Sector RV Carry", ru: "Секторный RV кэрри" },
  sector_rv_mr: { en: "Sector RV Mean-Rev", ru: "Секторный RV возврат" },
  cluster_spread_carry: { en: "Cluster Carry Spread", ru: "Кластерный спред кэрри" },
  cluster_spread_trend: { en: "Cluster Trend Spread", ru: "Кластерный спред тренд" },
  cluster_spread_mr: { en: "Cluster Mean-Rev Spread", ru: "Кластерный спред возврат" },
  ret_leads_ats_ex_sj: { en: "XS Lead + ATS (No Jump)", ru: "Кросс-секц. лидеры + ATS" },
  settle_ntl_up: { en: "Settlement Flow Upside", ru: "Поток расчётного фандинга" },
  pca_dntl_ex_lka: { en: "Residual PCA Flow", ru: "Остаточный PCA-поток" },
  butterfly_vol: { en: "Butterfly Vol Spread", ru: "Бабочка волатильности" },
  butterfly_trend: { en: "Butterfly Trend Spread", ru: "Трендовая бабочка" },
  cluster_vol: { en: "Cluster Vol Spread", ru: "Кластерный спред вол." },
  cluster_flow: { en: "Cluster Flow Spread", ru: "Кластерный спред потока" },
  sector_rv_vol: { en: "Sector RV Vol Spread", ru: "Секторный RV вол-спред" },
  fv_pair_flow_ntl_mom: { en: "Pair Dollar Flow Mom", ru: "Пара: импульс оборота" },
  fv_pair_flow_ntl_fade: { en: "Pair Dollar Flow Fade", ru: "Пара: возврат оборота" },
  fv_pair_pk_pk_exp_mom: { en: "Pair Parkinson Exp Mom", ru: "Пара: импульс Паркинсона" },
  fv_pair_vol_exp_mom: { en: "Pair Vol Expand Mom", ru: "Пара: импульс вол." },
  fv_pair_amihud_amihud_improve: { en: "Pair Amihud Improve", ru: "Пара: улучшение Амихуда" },
  fv_pair_amihud_amihud_illiq: { en: "Pair Illiquidity Spread", ru: "Пара: спред неликвидности" },
  fv_pair_amihud_amihud_liq: { en: "Pair Liquidity Spread", ru: "Пара: спред ликвидности" },
  fv_pair_pkeff_pkeff_lo: { en: "Pair Low PK Efficiency", ru: "Пара: низкая эфф. PK" },
  fv_pair_pkeff_pkeff_hi: { en: "Pair High PK Efficiency", ru: "Пара: высокая эфф. PK" },
  fv_pair_carry: { en: "Pair Funding Carry", ru: "Пара: кэрри фандинга" },
  fv_pair_wick_wk_dm_upper: { en: "Pair Demeaned Wick", ru: "Пара: демин. давление теней" },
  fv_pair_wick_wk_upper_long: { en: "Pair Upper Wick Flow", ru: "Пара: верхние тени свечей" },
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
