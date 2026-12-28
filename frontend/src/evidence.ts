/** Readiness as the UI shows it: the plain score discounted for a short or lucky history (`evidence`). */

import { fx } from "./helpers";
import type { HorizonMetrics, LeaderboardRow, ReturnEvidence, StrategyReadinessSummary } from "./types";

type Scored = Pick<LeaderboardRow, "readiness" | "evidence">;
type Translate = (en: string, ru: string) => string;

export interface ShownReadiness {
  scorePct: number;
  axes: StrategyReadinessSummary["axes"];
  /** The tier of a proven strategy, otherwise the evidence status. */
  grade: string;
}

/** Rows without `evidence` (the fund itself, an older backend) keep the plain readiness score. */
export function shownReadiness(row: Scored | null | undefined): ShownReadiness | null {
  const rd = row?.readiness;
  if (!rd) return null;
  const ev = row?.evidence;
  if (!ev) return { scorePct: rd.score_pct, axes: rd.axes, grade: rd.tier };
  return { scorePct: ev.score_pct, axes: ev.axes, grade: ev.status === "proven" ? rd.tier : ev.status };
}

export function gradeLabel(grade: string | null, t: Translate): string {
  switch (grade) {
    case null:
      return "";
    case "unproven":
      return t("Not proven", "Не доказано");
    case "early":
      return t("Early data", "Ранние данные");
    case "Curated Core":
      return t("Curated Core", "Ядро");
    case "Sandbox":
      return t("Sandbox", "Песочница");
    default:
      return t("Observation", "Наблюдение");
  }
}

export function gradeBadgeCls(grade: string): string {
  if (grade === "Curated Core") return "badge-ok";
  return grade === "Observation" ? "" : "badge-warn";
}

/** Why the grade is what it is, in one or two sentences. Empty for a proven strategy. */
export function evidenceNote(ev: ReturnEvidence | undefined, t: Translate): string {
  if (!ev || ev.status === "proven") return "";
  const days = fx(ev.days, 0);
  const need = fx(ev.min_days, 0);
  if (ev.sharpe_low95 === null) {
    return t(`${days} days of history: too few to judge.`, `История ${days} дн.: судить рано.`);
  }
  const low = fx(ev.sharpe_low95, 1);
  if (ev.status === "early") {
    return t(
      `Sharpe is above ${low} with 95% confidence, but the history is only ${days} of ${need} days.`,
      `Sharpe с вероятностью 95% выше ${low}, но истории пока ${days} дн. из ${need}.`,
    );
  }
  return t(
    `With 95% confidence we can only say that Sharpe is above ${low}: the result cannot be told from luck yet.`,
    `С вероятностью 95% можно сказать лишь, что Sharpe выше ${low}: результат пока не отличить от случайного.`,
  );
}

/** A yearly rate is shown only for a result that is more than luck. */
export function shownApy(row: Pick<LeaderboardRow, "evidence">, apy: HorizonMetrics): HorizonMetrics {
  if (row.evidence?.status !== "unproven") return apy;
  return { "7d": null, "30d": null, ytd: null, all_time: null };
}
