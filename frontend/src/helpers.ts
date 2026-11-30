import type { Lang } from "./i18n";
import type { SettlementStat } from "./types";

/** Per-refresh-cycle fetch timeout for the API calls. */
export const FETCH_TIMEOUT_MS = 25_000;

/** Same threshold as the backend `hl_worker_up` metric (heartbeat <= 300 s). */
export const WORKER_STALE_AFTER_S = 300;

export function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function fx(v: unknown, digits = 2, suffix = ""): string {
  const n = num(v);
  if (n === null) return "—";
  const norm = Math.abs(n) < 0.5 * Math.pow(10, -digits) ? 0 : n;
  return `${norm.toFixed(digits)}${suffix}`;
}

export function fmtUsd(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "—";
  const abs = Math.abs(n);
  const sign = n < 0 && abs >= 0.5 * Math.pow(10, -digits) ? "-" : "";
  if (abs >= 1_000_000_000) return `${sign}$${(abs / 1_000_000_000).toFixed(2)}B`;
  if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
  return `${sign}$${abs.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
}

export function fmtPct(v: unknown, digits = 2, signed = true): string {
  const n = num(v);
  if (n === null) return "—";
  const norm = Math.abs(n) < 0.5 * Math.pow(10, -digits) ? 0 : n;
  return `${signed && norm >= 0 ? "+" : ""}${norm.toFixed(digits)}%`;
}

export function fmtBps(v: unknown, digits = 1, signed = false): string {
  const n = num(v);
  if (n === null) return "—";
  const norm = Math.abs(n) < 0.5 * Math.pow(10, -digits) ? 0 : n;
  return `${signed && norm >= 0 ? "+" : ""}${norm.toFixed(digits)} bps`;
}

/** Sign colour class; values that round to zero at `digits` (as displayed) are neutral. */
export function signCls(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "";
  if (Math.abs(n) < 0.5 * Math.pow(10, -digits)) return "";
  return n > 0 ? "pos" : n < 0 ? "neg" : "";
}

/** Parse backend UTC stamps: "YYYY-MM-DD HH:MM[:SS] UTC" (worker/API) or ISO-8601. */
export function parseUtcTs(v: unknown): number | null {
  if (typeof v !== "string") return null;
  const raw = v.trim();
  const m = /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(UTC|Z|[+-]\d{2}:?\d{2})?$/i.exec(raw);
  if (!m) return null;
  const time = m[2].length === 5 ? `${m[2]}:00` : m[2];
  const tz = !m[3] || /^(utc|z)$/i.test(m[3]) ? "Z" : m[3];
  const ms = Date.parse(`${m[1]}T${time}${tz}`);
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Worker liveness: "online" only when the heartbeat is <= 300 s old relative to the API snapshot time
 * (server clock, falls back to the browser clock); "stale" otherwise; "external" when no worker reports.
 */
export function workerLiveness(
  heartbeatUtc: unknown,
  referenceUtc: unknown,
  nowMs: number = Date.now(),
): "online" | "stale" | "external" {
  if (heartbeatUtc === undefined) return "external";
  const hb = parseUtcTs(heartbeatUtc);
  if (hb === null) return "stale";
  const ref = parseUtcTs(referenceUtc) ?? nowMs;
  const ageS = Math.max(0, (ref - hb) / 1000);
  return ageS <= WORKER_STALE_AFTER_S ? "online" : "stale";
}

export function shortSha(sha?: string | null): string {
  if (!sha) return "dev";
  return sha.length > 8 ? sha.slice(0, 8) : sha;
}

const CASCADE_BIAS_LABELS: Record<string, Record<Lang, string>> = {
  downside_cascade: { en: "Downside Cascade (longs)", ru: "Каскад вниз (лонги)" },
  upside_squeeze: { en: "Upside Squeeze (shorts)", ru: "Сквиз вверх (шорты)" },
  balanced: { en: "Balanced", ru: "Сбалансировано" },
  LONG_SQUEEZE: { en: "LONG_SQUEEZE", ru: "Лонг-сквиз" },
  SHORT_SQUEEZE: { en: "SHORT_SQUEEZE", ru: "Шорт-сквиз" },
  NEUTRAL: { en: "Balanced", ru: "Сбалансировано" },
};

export function cascadeBiasLabel(bias: unknown, lang: Lang): string {
  if (bias === null || bias === undefined || bias === "") return "—";
  const key = String(bias);
  return CASCADE_BIAS_LABELS[key]?.[lang] ?? key;
}

export function normalizeSplitLabel(split: unknown): { label: string; isOos: boolean } {
  const sp = String(split ?? "").trim().toUpperCase();
  if (sp === "OOS" || sp === "HOLDOUT") return { label: "OOS", isOos: true };
  if (sp === "IS" || sp === "DEV") return { label: "IS", isOos: false };
  return { label: sp || "—", isOos: false };
}

export function settlementDisplayTStat(r: SettlementStat): number | null {
  const hasNetClust = "net_t_stat_clustered" in r && r.net_t_stat_clustered !== undefined;
  if (hasNetClust) return num(r.net_t_stat_clustered);
  const gross = num(r.mean_gross_bps);
  const netMaker = num(r.net_maker_bps);
  const hasGrossClust = "t_stat_clustered" in r && r.t_stat_clustered !== undefined;
  if (hasGrossClust) {
    const grossCl = num(r.t_stat_clustered);
    if (grossCl !== null && gross !== null && netMaker !== null && Math.abs(gross) > 1e-9 && Math.abs(grossCl) > 1e-9) {
      const seCl = Math.abs(gross / grossCl);
      return seCl > 1e-12 ? netMaker / seCl : null;
    }
    return null;
  }
  if ("net_t_stat" in r && r.net_t_stat !== undefined) {
    return num(r.net_t_stat);
  }
  const grossT = num(r.t_stat);
  if (grossT !== null && gross !== null && netMaker !== null && Math.abs(gross) > 1e-9 && Math.abs(grossT) > 1e-9) {
    const se = Math.abs(gross / grossT);
    return se > 1e-12 ? netMaker / se : null;
  }
  return null;
}

export function settlementEffectiveTStat(r: SettlementStat): number {
  const clusterCount = num(r.clusters) ?? num(r.n_clusters);
  if (clusterCount !== null && clusterCount < 2) return -Infinity;
  const gross = num(r.mean_gross_bps);
  const netMaker = num(r.net_maker_bps);
  const deriveUnclusteredNetT = (): number | null => {
    if ("net_t_stat" in r && r.net_t_stat !== undefined) return num(r.net_t_stat);
    const grossT = num(r.t_stat);
    if (grossT !== null && gross !== null && netMaker !== null && Math.abs(gross) > 1e-9 && Math.abs(grossT) > 1e-9) {
      const se = Math.abs(gross / grossT);
      return se > 1e-12 ? netMaker / se : null;
    }
    return null;
  };
  const hasNetClustered = "net_t_stat_clustered" in r && r.net_t_stat_clustered !== undefined;
  const hasGrossClustered = "t_stat_clustered" in r && r.t_stat_clustered !== undefined;
  let clT: number | null = null;
  if (hasNetClustered) {
    clT = num(r.net_t_stat_clustered);
  } else if (hasGrossClustered) {
    const grossCl = num(r.t_stat_clustered);
    if (grossCl !== null && gross !== null && netMaker !== null && Math.abs(gross) > 1e-9 && Math.abs(grossCl) > 1e-9) {
      const seCl = Math.abs(gross / grossCl);
      clT = seCl > 1e-12 ? netMaker / seCl : null;
    }
  } else {
    return deriveUnclusteredNetT() ?? -Infinity;
  }
  const unclT = deriveUnclusteredNetT();
  if (clT === null) return -Infinity;
  return unclT !== null ? Math.min(clT, unclT) : clT;
}

export function settlementExTop1Bps(r: SettlementStat): number | null {
  const rec = r as unknown as Record<string, unknown>;
  const directBps = num(rec.ex_top1_bps) ?? num(rec.ex_top1_net_bps);
  if (directBps !== null) return directBps;
  const exGross = num(r.ex_top1_gross_bps);
  if (exGross !== null) {
    const gross = num(r.mean_gross_bps);
    const netMaker = num(r.net_maker_bps);
    const makerRt =
      num(rec.maker_rt_bps) ?? (gross !== null && netMaker !== null ? gross - netMaker : 3.0);
    return exGross - makerRt;
  }
  return null;
}
