/** Names and units of a portfolio's limits, as `/api/v1/portfolios/{id}` lists them. */
export type LimitKind = "frac" | "days" | "mult" | "bool";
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
  cta_below_reserve_exit: { en: "CTA exits below the reserve", ru: "CTA выходит ниже резерва", kind: "bool" },
};
/** Keys that name the policy rather than limit it. */
export const LIMIT_META_KEYS = new Set(["name", "method"]);
