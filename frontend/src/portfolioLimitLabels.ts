/** Names and units of a portfolio's limits, as `/api/v1/portfolios/{id}` lists them. */
import { fmtGrouped, fmtInt, fmtPct, fmtUsd, fx } from "./helpers";
import type { PortfolioRebalanceRecord } from "./types";

type Translate = (en: string, ru: string) => string;

/** `frac` is a share of capital (0.05 = 5%), `pct` is already in percent, `num` is a plain number or a name. */
export type LimitKind = "frac" | "pct" | "days" | "hours" | "usd" | "mult" | "num" | "bool";
export const LIMIT_LABELS: Record<string, { en: string; ru: string; kind: LimitKind }> = {
  freeze_loss: { en: "Daily loss that freezes new risk", ru: "Дневной убыток, при котором риск не наращивается", kind: "frac" },
  defensive_loss: { en: "Daily loss that turns on defensive mode", ru: "Дневной убыток для защитного режима", kind: "frac" },
  defensive_drawdown: { en: "Drawdown that turns on defensive mode", ru: "Просадка для защитного режима", kind: "frac" },
  net_delta_cap: { en: "Net directional exposure cap", ru: "Лимит чистой направленной позиции", kind: "frac" },
  coin_cap: { en: "Per-coin exposure cap", ru: "Лимит на одну монету", kind: "frac" },
  coin_risk_cap: { en: "Per-coin cap on weight × daily volatility", ru: "Лимит на монету: вес × дневная волатильность", kind: "frac" },
  xs_cap: { en: "Cross-sectional baskets cap", ru: "Лимит XS-корзин", kind: "frac" },
  cta_cap: { en: "CTA sleeve cap", ru: "Лимит рукава CTA", kind: "frac" },
  sleeve_dd_scale: { en: "Sleeve drawdown scaling", ru: "Масштаб просадки рукава", kind: "mult" },
  active_budget: { en: "Active budget", ru: "Активный бюджет", kind: "frac" },
  max_sleeve_weight: { en: "Max sleeve weight", ru: "Макс. доля рукава", kind: "frac" },
  incubation_weight: { en: "Incubation weight", ru: "Доля на инкубации", kind: "frac" },
  min_history_days: { en: "Min history before weighting", ru: "Мин. история до получения веса", kind: "days" },
  lookback_days: { en: "Lookback window", ru: "Окно оценки", kind: "days" },
  mean_shrink_days: { en: "Mean shrinkage horizon", ru: "Горизонт сжатия средней", kind: "days" },
  override_config_caps: { en: "Policy caps override the config", ru: "Лимиты политики важнее конфига", kind: "bool" },
  limit_holdings_vol: { en: "Volatility target checks the coins held now", ru: "Цель по волатильности сверяется с текущими монетами", kind: "bool" },
  coin_cap_headroom: { en: "Share of the coin and XS caps in use", ru: "Используемая доля лимитов на монету и XS", kind: "frac" },
  portable_alpha_overlay_cap: { en: "Overlay above the fund's capital", ru: "Оверлей сверх капитала фонда", kind: "frac" },
  reserve_floor: { en: "Reserve floor", ru: "Минимум в резерве", kind: "frac" },
  target_ann_vol_pct: { en: "Target volatility a year", ru: "Цель по годовой волатильности", kind: "pct" },
  vol_floor_pct: { en: "Lowest sleeve volatility assumed", ru: "Минимальная волатильность рукава в расчёте", kind: "pct" },
  min_vol_scale: { en: "Deepest cut by the volatility target", ru: "Предел сокращения по цели волатильности", kind: "mult" },
  sharpe_blend: { en: "Share of the Sharpe signal in weights", ru: "Доля сигнала Шарпа в весах", kind: "frac" },
  max_rebalance_payback_days: { en: "Rebalance must pay back within", ru: "Ребаланс должен окупиться за", kind: "days" },
  min_rebalance_gain_to_cost_ratio: { en: "Min rebalance gain to cost", ru: "Мин. выгода ребаланса к его цене", kind: "mult" },
  target_weight_ewma_alpha: { en: "Step towards the new weights", ru: "Шаг к новым весам", kind: "frac" },
  enable_regime_shift_guard: { en: "Regime-shift guard", ru: "Защита при смене режима", kind: "bool" },
  enable_xs_payback_alignment: { en: "XS payback uses the allocator's own history", ru: "Окупаемость XS считается по истории аллокатора", kind: "bool" },
  freeze_allows_carry_swaps: { en: "Carry may replace risk during a freeze", ru: "Кэри может заменять риск при заморозке", kind: "bool" },
  enable_dvol_vrp_filter: { en: "Implied-volatility premium filter", ru: "Фильтр по премии волатильности", kind: "bool" },
  dvol_vrp_threshold_pct: { en: "Volatility premium threshold", ru: "Порог премии волатильности", kind: "pct" },
  dvol_vrp_negative_scale: { en: "Risk scale below that threshold", ru: "Масштаб риска ниже этого порога", kind: "mult" },
  enable_cboe_skew_filter: { en: "Cboe SKEW tail-risk filter", ru: "Фильтр хвостового риска Cboe SKEW", kind: "bool" },
  cboe_skew_threshold: { en: "Cboe SKEW trigger threshold", ru: "Порог срабатывания Cboe SKEW", kind: "num" },
  cboe_skew_high_scale: { en: "Risk scale above SKEW threshold", ru: "Масштаб риска выше порога SKEW", kind: "mult" },
  enable_finzdata_macro_filter: { en: "FinzData macro stress filter", ru: "Фильтр макро-стресса FinzData", kind: "bool" },
  finzdata_stress_prob_threshold: { en: "FinzData stress probability threshold", ru: "Порог вероятности стресса FinzData", kind: "num" },
  finzdata_risk_off_threshold: { en: "FinzData risk-off scorecard threshold", ru: "Порог риск-офф шкалы FinzData", kind: "num" },
  finzdata_macro_stressed_scale: { en: "Risk scale under FinzData stress", ru: "Масштаб риска при стрессе FinzData", kind: "mult" },
  allow_shadow_sleeves: { en: "Shadow sleeves allowed", ru: "Теневые рукава разрешены", kind: "bool" },
  own_sleeve_caps: { en: "Only its own cap limits a sleeve", ru: "Рукава ограничены только собственным лимитом портфеля", kind: "bool" },
  allocator: { en: "Allocator", ru: "Аллокатор", kind: "num" },
  min_evidence_days: { en: "Min days of results", ru: "Мин. дней результатов", kind: "days" },
  min_t_stat: { en: "Min t-statistic for a full weight", ru: "Мин. t-статистика для полного веса", kind: "num" },
  evidence_full_t: { en: "t-statistic of the excess for a full weight", ru: "t-статистика превышения над резервом для полного веса", kind: "num" },
  micro_alpha_unproven_cap_weight: { en: "Micro-Alpha cap until it is proven", ru: "Лимит Micro-Alpha, пока она не доказана", kind: "frac" },
  max_loss_t_stat: { en: "t-statistic that closes a sleeve", ru: "t-статистика, при которой рукав закрывается", kind: "num" },
  max_incubation_total: { en: "Total incubation weight", ru: "Суммарная доля на инкубации", kind: "frac" },
  strategy_kind: { en: "AI strategy type", ru: "Тип ИИ-стратегии", kind: "num" },
  model_id: { en: "AI model", ru: "ИИ-модель", kind: "num" },
  cadence_hours: { en: "AI decides every", ru: "ИИ решает каждые", kind: "hours" },
  decision_ttl_hours: { en: "AI decision stays valid for", ru: "Решение ИИ действует", kind: "hours" },
  bounded_tilt_max: { en: "Max AI shift from the formula weights", ru: "Макс. отклонение ИИ от весов формулы", kind: "frac" },
  champion_min_days: { en: "Champion: min history", ru: "Чемпион: мин. история", kind: "days" },
  champion_max_drawdown_pct: { en: "Champion: max drawdown", ru: "Чемпион: макс. просадка", kind: "pct" },
  champion_hysteresis_usd: { en: "Champion: lead needed to switch", ru: "Чемпион: отрыв для смены", kind: "usd" },
  champion_cooldown_hours: { en: "Champion: pause between switches", ru: "Чемпион: пауза между сменами", kind: "hours" },
  champion_confirm_ticks: { en: "Champion: ticks to confirm", ru: "Чемпион: тиков для подтверждения", kind: "num" },
  cta_below_reserve_exit: { en: "CTA exits below the reserve", ru: "CTA выходит ниже резерва", kind: "bool" },
};
/** Reasons of a rebalance that a risk rule or a band of its own started, as `rebalances.parquet` names them. */
export const RISK_REASON_LABELS: Record<string, { en: string; ru: string }> = {
  paper_risk_budget: { en: "Risk limit", ru: "Лимит риска" },
  drawdown_brake: { en: "Strategy drawdown, weight halved", ru: "Просадка стратегии, вес вдвое меньше" },
  volatility_target: { en: "XS volatility above target", ru: "Волатильность XS выше цели" },
  sleeve_removed: { en: "Strategy removed from the portfolio", ru: "Стратегия исключена из портфеля" },
  evidence_weight: { en: "Weight above what the track proves", ru: "Вес больше, чем доказывает история" },
  reserve_to_alpha_drift: { en: "Idle reserve put to work", ru: "Свободный резерв вложен в стратегии" },
};

const BROKEN_LIMIT_LABELS: Record<string, { en: string; ru: string }> = {
  loss_budget: { en: "daily loss or drop from the peak", ru: "убыток за день или падение от пика" },
  coin_cap: { en: "one coin", ru: "одна монета" },
  xs_cap: { en: "all XS baskets", ru: "все XS-корзины" },
  cta_cap: { en: "Crisis CTA", ru: "Crisis CTA" },
  net_delta_cap: { en: "net delta", ru: "нетто-дельта" },
  closed_sleeve: { en: "strategy closed for this portfolio", ru: "стратегия закрыта для портфеля" },
};

/** Which limit a risk cut hit: "STRK 0.8% / 0.73%". Empty for other rebalances and for old rows. */
export function brokenLimitText(r: PortfolioRebalanceRecord, lang: "en" | "ru"): string {
  if (!r.risk_limit) return "";
  const name = r.risk_coin || (BROKEN_LIMIT_LABELS[r.risk_limit]?.[lang] ?? r.risk_limit.replace(/_/g, " "));
  if (r.risk_value_pct == null || r.risk_limit_pct == null) return name;
  return `${name} ${fmtPct(r.risk_value_pct, 2, false)} / ${fmtPct(r.risk_limit_pct, 2, false)}`;
}

/** Limits that 0 switches off (`risk_budget.py`); for every other limit 0 is the tightest setting. */
const ZERO_IS_OFF = new Set(["net_delta_cap", "coin_risk_cap"]);
/** Keys that name the policy rather than limit it. */
export const LIMIT_META_KEYS = new Set(["name", "method", "portfolio_id"]);

function limitValue(value: number | boolean | string, kind: LimitKind | null, t: Translate): string {
  if (typeof value === "boolean") return value ? t("yes", "да") : t("no", "нет");
  if (typeof value === "string") return value;
  if (kind === "frac") return fmtPct(value * 100, 2, false);
  if (kind === "days") return fmtInt(value, t(" d", " дн"));
  if (kind === "pct") return fmtPct(value, 2, false);
  if (kind === "hours") return fmtInt(value, t(" h", " ч"));
  if (kind === "usd") return fmtUsd(value);
  if (kind === "mult") return `×${fx(value, 2)}`;
  return fmtGrouped(value);
}

export function limitRows(limits: Record<string, number | boolean | string> | null | undefined, lang: "en" | "ru", t: Translate) {
  if (!limits) return [];
  return Object.entries(limits)
    .filter(([key]) => !LIMIT_META_KEYS.has(key))
    .map(([key, value]) => {
      const meta = LIMIT_LABELS[key];
      return {
        key,
        label: meta ? (lang === "ru" ? meta.ru : meta.en) : key.replace(/_/g, " "),
        value: value === 0 && ZERO_IS_OFF.has(key) ? t("off", "выключен") : limitValue(value, meta?.kind ?? null, t),
        known: Boolean(meta),
      };
    })
    .sort((a, b) => Number(b.known) - Number(a.known));
}
