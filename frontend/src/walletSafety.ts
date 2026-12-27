import { num } from "./helpers";
import { minLiqBufferPct, ruPlural } from "./homeAccount";
import type { LiveAccountPayload } from "./types";

type Translate = (en: string, ru: string) => string;

/** Sections of the account reply without which positions or their prices are missing. */
const POSITION_SECTIONS = ["perp_meta", "hip3"];

/** Whether the reply covers every perp position with a price. A section that failed leaves its positions out silently. */
export function positionsComplete(account: LiveAccountPayload): boolean {
  if (account.degraded_sections?.some((s) => POSITION_SECTIONS.includes(s)) || (account.hip3_dexes_skipped ?? 0) > 0) return false;
  return (account.positions ?? []).every((p) => (num(p.mark_px) ?? 0) > 0);
}

export function positionsLabel(account: LiveAccountPayload, t: Translate): string {
  const n = num(account.summary.open_positions_count) ?? account.positions?.length ?? 0;
  if (positionsComplete(account)) return n === 0 ? t("None", "Нет") : t(`Active (${n})`, `Активны (${n})`);
  return n === 0
    ? t("Incomplete data", "Данные неполные")
    : t(`At least ${n}, data incomplete`, `Не меньше ${n} ${ruPlural(n, "позиции", "позиций", "позиций")}, данные неполные`);
}

/** A known risk is shown whatever else is missing; "safe" is said only when nothing is. */
export function walletSafety(account: LiveAccountPayload, t: Translate): { cls: string; text: string } {
  const buffer = minLiqBufferPct(account);
  if (buffer !== null && buffer < 10) return { cls: "neg", text: t("Close to liquidation", "Близко к ликвидации") };
  if (buffer !== null && buffer < 20) return { cls: "warn", text: t("Watch", "Под наблюдением") };
  if (!positionsComplete(account)) return { cls: "warn", text: t("Unknown: incomplete data", "Неизвестно: данные неполные") };
  return { cls: buffer === null ? "" : "pos", text: t("Safe", "Безопасно") };
}
