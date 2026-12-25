/** Why the Portable Alpha overlay holds nothing now (`reason` in `autopilot/portable_alpha.py`). */
const REASONS: Record<string, { en: string; ru: string }> = {
  disabled: { en: "Off", ru: "Выключен" },
  zero_cap: { en: "Off", ru: "Выключен" },
  circuit_breaker_halted: { en: "Paused · circuit breaker", ru: "Пауза · стоп-кран" },
  no_eligible_sleeves: { en: "Paused · no suitable strategies", ru: "Пауза · нет подходящих стратегий" },
  zero_raw_overlay: { en: "Paused · nothing to add", ru: "Пауза · нечего добавлять" },
  dd_brake_halted: { en: "Paused · fund drawdown", ru: "Пауза · просадка фонда" },
  vol_cap_halted: { en: "Paused · volatility limit", ru: "Пауза · лимит волатильности" },
  mmr_guard_halted: { en: "Paused · margin guard", ru: "Пауза · защита маржи" },
};

export function overlayPauseLabel(reason: string | null, lang: "en" | "ru"): string {
  const known = REASONS[reason ?? ""];
  if (known) return known[lang];
  return `${lang === "ru" ? "Пауза" : "Paused"}${reason ? ` · ${reason.replace(/_/g, " ")}` : ""}`;
}
