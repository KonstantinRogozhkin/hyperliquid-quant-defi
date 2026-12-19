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
  btc_beta_rotation_2f: { en: "XS 2F BTC-Beta Rotation", ru: "XS 2F ротация беты BTC" },
  drawdown_recovery_velocity: { en: "XS Drawdown Recovery", ru: "XS скорость восстановления" },
  funding_regime_persistence: { en: "XS Funding Persistence", ru: "XS устойчивость фандинга" },
  idio2f_fip_path_smoothness: { en: "XS 2F Idio Path Smooth", ru: "XS 2F плавность тренда" },
  idio2f_serial_mean_reversion: { en: "XS 2F Idio Mean-Rev", ru: "XS 2F идио-возврат" },
  vol_clustering_decay_ex_kurt: { en: "XS Vol-Cluster Decay", ru: "XS затухание класт. вол." },
  w2_bask_ai_vs_pow: { en: "Basket AI vs PoW", ru: "Корзина AI / PoW" },
  w2_bask_defi_vs_ai: { en: "Basket DeFi vs AI", ru: "Корзина DeFi / AI" },
  w2_bask_dino_vs_newgen: { en: "Basket Legacy vs NewGen", ru: "Корзина Legacy / NewGen" },
  w2_bask_high_vs_low_beta: { en: "Basket Hi- vs Lo-Beta", ru: "Корзина выс./низ. бета" },
  w2_bask_l1_vs_defi: { en: "Basket L1 vs DeFi", ru: "Корзина L1 / DeFi" },
  w2_bask_large_vs_mid: { en: "Basket Large vs Mid Cap", ru: "Корзина крупные / средние" },
  w2_bask_pay_vs_smart: { en: "Basket Pay vs Smart-L1", ru: "Корзина платёжн. / смарт-L1" },
  w2_bask_privacy_vs_defi: { en: "Basket Privacy vs DeFi", ru: "Корзина Privacy / DeFi" },
  w2_bask_privacy_vs_meme: { en: "Basket Privacy vs Meme", ru: "Корзина Privacy / Meme" },
  w2_mfb_residual_2f: { en: "2F Causal Residual", ru: "2F каузальный резидуал" },
  w2_mfb_residual_3f: { en: "3F Causal Residual", ru: "3F каузальный резидуал" },
  w2_pair_m1_gk_rs_vol_ts: { en: "Pair GK/RS Vol Spread", ru: "Пара: вол. GK/RS" },
  w2_pair_m3_clv_vpt_flow: { en: "Pair Dollar Flow / VPT", ru: "Пара: долларовый поток / VPT" },
  w2_pair_m4_semivar_asym: { en: "Pair Semivar Asymmetry", ru: "Пара: асимметрия семивар." },
  w2_pair_m5_fund_mom_vol: { en: "Pair Funding Mom/Vol", ru: "Пара: импульс/вол. фандинга" },
  w2_pair_m6_lead_lag_spill: { en: "Pair Lead-Lag Spillover", ru: "Пара: lead-lag переток" },
  pca_eigen_residual_mr: { en: "XS Top-3 PCA Eigen Resid", ru: "XS резидуал топ-3 PCA" },
  calendar_weekend_flow: { en: "XS Weekday/Weekend Flow", ru: "XS будни/выходные поток" },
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
  if (stageVerified === "hl_90d_oou43_bybit85_passed") return 3;
  if (stageVerified === "forward_14d_passed") return 3;
  if (stageVerified === "forward_7d_passed") return 2;
  if (stageVerified === "forward_1d_passed") return 1;
  return 0;
}

export function oosStageShort(stageVerified: string, lang: "en" | "ru"): string {
  if (stageVerified === "multi_era_833d_hl_oou_passed") return lang === "ru" ? "833д HL+OOU ✓" : "833d HL+OOU ✓";
  if (stageVerified === "multi_era_540d_oou_passed") return lang === "ru" ? "540д OOU ✓" : "540d OOU ✓";
  if (stageVerified === "multi_era_540d_liq5m_passed") return lang === "ru" ? "540д LIQ5M ✓" : "540d LIQ5M ✓";
  if (stageVerified === "hl_90d_oou43_bybit85_passed") return lang === "ru" ? "90д HL+OOU+Bybit ✓" : "90d HL+OOU+Bybit ✓";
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
