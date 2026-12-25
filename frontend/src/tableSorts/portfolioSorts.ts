import { fmtPct } from "../helpers";
import type { ColumnAccessor } from "../tableSort";
import type { AutopilotTrialProfile } from "../types";

export const TRIAL_PROFILE_TEXT: Record<string, { en: string; ru: string }> = {
  A: { en: "Model without risk limits", ru: "Модель без лимитов риска" },
  B: { en: "Base limits (control)", ru: "Базовые лимиты (контроль)" },
  C: { en: "Tighter limits", ru: "Ужесточённые лимиты" },
  D: { en: "Weights by proven excess", ru: "Веса по доказанному доходу" },
  E: { en: "Coin limit 1.5%", ru: "Лимит на монету 1,5%" },
  F: { en: "Doubled risk budget", ru: "Удвоенный риск" },
  N: { en: "Doubled risk, no market direction", ru: "Удвоенный риск без ставки на рынок" },
};

export function trialCapsLine(p: AutopilotTrialProfile, t: (en: string, ru: string) => string): string | null {
  const caps = p.caps;
  if (!caps) return null;
  const pct = (v: number | null) => (v === null ? "—" : fmtPct(v * 100, 2, false));
  return `CTA ${pct(caps.cta_cap)} · XS ${pct(caps.xs_cap)} · ${t("coin", "монета")} ${pct(caps.coin_cap)}`;
}

export function buildTrialSortSpec(
  text: (key: string) => string,
): Record<string, ColumnAccessor<[string, AutopilotTrialProfile]>> {
  return {
    profile: { value: ([k]) => `${k} ${text(k)}`, defaultDir: "asc" },
    pnl: ([, p]) => p.net_pnl_usd,
    excess: ([, p]) => p.excess_usd,
    dd: ([, p]) => p.max_drawdown_pct,
    trend: ([, p]) => (p.cum_daily_excess_usd.length ? p.cum_daily_excess_usd[p.cum_daily_excess_usd.length - 1] : null),
    evidence: ([, p]) => (!p.coverage ? 0 : p.evidence_sufficient ? 2 : 1),
  };
}
