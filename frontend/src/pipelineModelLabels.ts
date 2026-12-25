import { num } from "./helpers";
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
  w3_bask_defi_vs_interop: { en: "Basket DeFi vs Interop (Amihud)", ru: "Корзина DeFi / Interop (Амихуд)" },
  w3_tri_interop_defi_rspk: { en: "Butterfly ZRO / AAVE+UNI (RS/PK)", ru: "Бабочка ZRO / AAVE+UNI (RS/PK)" },
  w3_tri_payments_wick: { en: "Butterfly XRP / LTC+ALGO (Wick)", ru: "Бабочка XRP / LTC+ALGO (Тени)" },
  w3_bask_defi_vs_newgen: { en: "Basket DeFi vs NewGen (PK Eff)", ru: "Корзина DeFi / NewGen (PK эфф.)" },
  w3_mfb2f_bnb_avax_bvc: { en: "2F MFB BNB+AVAX (BVC Flow)", ru: "2F MFB BNB+AVAX (поток BVC)" },
  w3_bask_altl1_vs_oracle: { en: "Basket Alt-L1 vs Oracle (GK/CC)", ru: "Корзина Alt-L1 / Oracle (GK/CC)" },
  w3_bask_altl1_vs_newgen: { en: "Basket Alt-L1 vs NewGen (Carry)", ru: "Корзина Alt-L1 / NewGen (кэрри)" },
  w3_mfb3f_zro_semivol: { en: "3F MFB ZRO (Downside Semivol)", ru: "3F MFB ZRO (семивол. падения)" },
  upwick_premium_rejection: { en: "XS Upper-Wick × Premium", ru: "XS верхние тени × премиум" },
  whale_basis_absorption: { en: "XS Whale ATS × Basis", ru: "XS чек китов × базис" },
  multi_horizon_trend_coherence: { en: "XS Multi-Horizon Coherence", ru: "XS когерентность трендов" },
  post_cex_settlement_drift: { en: "XS Post-CEX-Settle Drift", ru: "XS дрейф после CEX-сеттлм." },
  topo_2f_idio_r2_shift: { en: "XS 2F Idio R² Shift", ru: "XS сдвиг идио-R² (2F)" },
  eu_london_session_drift: { en: "XS EU/London Session Drift", ru: "XS дрейф EU/Лондон сессии" },
  abs_resid_trade_activity_cpl: { en: "XS Vol × Trade Activity", ru: "XS вол. × число сделок" },
  topo_cross_asset_lag1_inflow: { en: "XS Lag-1 Graph Inflow", ru: "XS приток графа (лаг 1ч)" },
  funding_clamp_breakout_decay: { en: "XS Funding Clamp Decay", ru: "XS затух. пробоя клэмпа" },
  range_shock_granger_leadlag: { en: "XS Range→Shock Granger", ru: "XS Грейнджер диапазон→шок" },
  donchian_breakout_exhaustion: { en: "XS Donchian Exhaustion", ru: "XS истощение Дончиана" },
  return_sign_flip_runs: { en: "XS Sign-Flip Runs", ru: "XS плавность смены знака" },
  w4_bask_enauni_hypesui_idvr: { en: "Basket ENA+UNI / HYPE+SUI (IdioVR)", ru: "Корзина ENA+UNI / HYPE+SUI (IdioVR)" },
  w4_tri_wld_monxpl_rsvov: { en: "Butterfly WLD / MON+XPL (RS VoV)", ru: "Бабочка WLD / MON+XPL (RS VoV)" },
  w4_bask_meme_enauni_hcl: { en: "Basket Meme / ENA+UNI (H-C/C-L)", ru: "Корзина Meme / ENA+UNI (H-C/C-L)" },
  w4_tri_xpl_enaaave_s8h: { en: "Butterfly XPL / ENA+AAVE (8h Settle)", ru: "Бабочка XPL / ENA+AAVE (8ч сеттлм.)" },
  w4_tri_hype_solavax_euas: { en: "Butterfly HYPE / SOL+AVAX (EU-AS)", ru: "Бабочка HYPE / SOL+AVAX (EU-AS)" },
  w4_bask_pow_monxpl_bowley: { en: "Basket PoW / MON+XPL (Bowley)", ru: "Корзина PoW / MON+XPL (Bowley)" },
  w4_tri_xmr_aavelink_euus: { en: "Butterfly XMR / AAVE+LINK (EU-US)", ru: "Бабочка XMR / AAVE+LINK (EU-US)" },
  w4_bask_monstrk_hypesui_cmf: { en: "Basket MON+STRK / HYPE+SUI (CMF)", ru: "Корзина MON+STRK / HYPE+SUI (CMF)" },
  w4_mfb2f_enauni_vwap: { en: "2F MFB ENA+UNI (VWAP Anchor)", ru: "2F MFB ENA+UNI (якорь VWAP)" },
  w4_mfb3f_suinear_whalecv: { en: "3F MFB SUI+NEAR (Whale CV)", ru: "3F MFB SUI+NEAR (CV китов)" },
  w4_dprem_wick_asym: { en: "XS ΔPremium × Wick Asymmetry", ru: "XS Δпремиум × асимметрия теней" },
  w4_drate_candle_body: { en: "XS ΔFunding × Candle Body", ru: "XS Δфандинг × тело свечи" },
  w4_dprem_lag1_body: { en: "XS Lag-1 ΔPremium × Body", ru: "XS лаг-1 Δпремиум × тело свечи" },
  w4_dprem_lag1_range: { en: "XS Lag-1 ΔPremium × Range", ru: "XS лаг-1 Δпремиум × диапазон" },
  w4_kaufman_resid_eff: { en: "XS Kaufman Resid Efficiency", ru: "XS эффективность пути Кауфмана" },
  w4_funding_return_elast: { en: "XS 6h Funding-Return Elast.", ru: "XS 6ч эластичность фандинг-доходн." },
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

/** The 1-day forward exam, as the stage card and the model passport state it. */
const DAY_EXAM = { minHours: 18, minReturnPct: -2.5, maxDrawdownPct: 4 };

/** Days of the live forward hold the registry marks as passed; historical backtests (`hl_90d_*`, `multi_era_*`) are not one. */
export function forwardHoldDays(stageVerified: string): number {
  const days = /^forward_(\d+)d_passed$/.exec(stageVerified)?.[1];
  return days ? Number(days) : 0;
}

/**
 * Passed the 1-day forward exam. The registry writes a model's stage once, when it is admitted, so a model
 * admitted on a backtest is judged by its own hours in the pool.
 */
export function passedForwardDay(m: PromotedAlphaPoolModel): boolean {
  if (forwardHoldDays(m.stage_verified) >= 1) return true;
  return (
    (num(m.live_hours) ?? 0) >= DAY_EXAM.minHours &&
    (num(m.live_total_return_pct) ?? -Infinity) > DAY_EXAM.minReturnPct &&
    Math.abs(num(m.live_max_dd_pct) ?? Infinity) < DAY_EXAM.maxDrawdownPct
  );
}

export interface VerificationCounts {
  oos1d: number;
  oos7d: number;
  oos14d: number;
  /** Models admitted on a historical backtest, with no forward checkpoint passed yet. */
  backtestOnly: number;
}

export function countVerificationStages(models: readonly PromotedAlphaPoolModel[]): VerificationCounts {
  const counts: VerificationCounts = { oos1d: 0, oos7d: 0, oos14d: 0, backtestOnly: 0 };
  for (const m of models) {
    if (m.status === "retired") continue;
    const days = forwardHoldDays(m.stage_verified);
    const passedDay = passedForwardDay(m);
    if (passedDay) counts.oos1d += 1;
    if (days >= 7) counts.oos7d += 1;
    if (days >= 14) counts.oos14d += 1;
    if (!passedDay && oosStageRank(m.stage_verified) > 0) counts.backtestOnly += 1;
  }
  return counts;
}

/** Sort order of the verification column; not a count of forward checkpoints (see `forwardHoldDays`). */
export function oosStageRank(stageVerified: string): number {
  if (
    stageVerified === "multi_era_833d_hl_oou_passed" ||
    stageVerified === "multi_era_540d_oou_passed" ||
    stageVerified === "multi_era_540d_liq5m_passed"
  ) {
    return 4;
  }
  if (stageVerified === "hl_90d_oou43_bybit85_passed") return 3;
  if (stageVerified === "hl_90d_bybit85_passed") return 3;
  if (stageVerified === "hl_90d_oou43_passed") return 3;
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
  if (stageVerified === "hl_90d_bybit85_passed") return lang === "ru" ? "90д HL+Bybit ✓" : "90d HL+Bybit ✓";
  if (stageVerified === "hl_90d_oou43_passed") return lang === "ru" ? "90д HL+OOU ✓" : "90d HL+OOU ✓";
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
