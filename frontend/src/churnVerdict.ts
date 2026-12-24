import type { PaybackChurnRow } from "./types";

type Verdict = "healthy_carry" | "watch_carry" | "fee_churn_warning" | "thin_book_outlier" | "idle_cash" | "non_carry_sleeve";

/** Every verdict `_classify_carry_churn_verdict` and its callers in `hl_payback.py` return. */
const VERDICTS: Record<Verdict, { cls: string; en: string; ru: string }> = {
  healthy_carry: { cls: "badge-ok", en: "Carry > Fees", ru: "Кэри > комиссий" },
  // Fees take 50-100% of the carry: still positive, unlike `fee_churn_warning`.
  watch_carry: { cls: "badge-warn", en: "Watch: Fees Near Carry", ru: "Зона наблюдения: комиссии близко к кэри" },
  fee_churn_warning: { cls: "badge-danger", en: "Fee Churn > Carry", ru: "Комиссии > кэри" },
  thin_book_outlier: { cls: "badge-danger", en: "Thin-Book Outlier", ru: "Прострел тонкого стакана" },
  idle_cash: { cls: "badge-warn", en: "Idle in Cash", ru: "Ждёт входа в кэше" },
  // Pairs, market making and price baskets do not live on funding, so the ratio says nothing about them.
  non_carry_sleeve: { cls: "badge-cyan", en: "Not a Carry Sleeve", ru: "Не кэри-рукав" },
};

export function churnVerdictBadge(verdict: PaybackChurnRow["verdict"], lang: "en" | "ru"): { cls: string; text: string } {
  const known = VERDICTS[verdict as Verdict];
  return known ? { cls: known.cls, text: known[lang] } : { cls: "badge-cyan", text: verdict };
}
