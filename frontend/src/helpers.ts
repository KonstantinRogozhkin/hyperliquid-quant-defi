import type { Lang } from "./i18n";
import type { SettlementStat } from "./types";

/** Per-refresh-cycle fetch timeout for the API calls. */
export const FETCH_TIMEOUT_MS = 25_000;

/** Same threshold as the backend `hl_worker_up` metric (heartbeat <= 300 s). */
export const WORKER_STALE_AFTER_S = 300;

export function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Narrow no-break space (U+202F): SI/ISO thousands separator; rendered at 0.20em via @font-face "HLThinSep". */
export const THOUSANDS_SEP = "\u202F";

/** Format an integer string with narrow no-break space thousands grouping (no commas: "250567" -> "250\u202F567"). */
export function groupThousands(intStr: string): string {
  return intStr.replace(/\B(?=(\d{3})+(?!\d))/g, THOUSANDS_SEP);
}

/** Format an integer count/block/throughput with space grouping and no commas (e.g. 250567 -> "250 567"). */
export function fmtInt(v: unknown, suffix = ""): string {
  const n = num(v);
  if (n === null) return "—";
  const rounded = Math.round(n);
  const sign = rounded < 0 ? "-" : "";
  return `${sign}${groupThousands(String(Math.abs(rounded)))}${suffix}`;
}

/**
 * Format a quantity or decimal number with space thousands grouping and trimmed trailing zeros.
 * `signed` prefixes positive values with "+" (values that snap to "0" stay unsigned).
 */
export function fmtGrouped(v: unknown, maxDigits = 4, signed = false): string {
  const n = num(v);
  if (n === null) return "—";
  const effDigits = Math.max(0, maxDigits);
  const abs = Math.abs(n);
  const threshold = effDigits > 0 ? 0.5 * Math.pow(10, -effDigits) : 0.5;
  if (abs < threshold) return "0";
  const sign = n < 0 ? "-" : signed ? "+" : "";
  const trimmed = trimZeros(abs.toFixed(effDigits));
  const [intPart, fracPart] = trimmed.split(".");
  return fracPart ? `${sign}${groupThousands(intPart)}.${fracPart}` : `${sign}${groupThousands(intPart)}`;
}

/**
 * Format a duration (hours, days, seconds) with up to `digits` decimals, trailing `.0` stripped and
 * U+202F grouping; `unit` is appended verbatim: (18.04, "h") -> "18h", (2.25, " d") -> "2.3 d", 1234 -> "1 234".
 */
export function fmtDuration(v: unknown, unit = "", digits = 1): string {
  const n = num(v);
  if (n === null) return "—";
  return `${fmtGrouped(n, digits)}${unit}`;
}

/** Format a leverage multiple with at most 2 decimals and no trailing zeros: 1.35 -> "1.35x", 2 -> "2x". */
export function fmtLeverage(v: unknown): string {
  const n = num(v);
  if (n === null) return "—";
  return `${fmtGrouped(n, 2)}x`;
}

/** Format a 0..100-style score as a whole number, optionally out of `outOf`: (72.6, 100) -> "73/100". */
export function fmtScore(v: unknown, outOf?: number): string {
  const n = num(v);
  if (n === null) return "—";
  const s = fmtInt(n);
  return outOf === undefined ? s : `${s}/${fmtInt(outOf)}`;
}

/** Strip insignificant trailing decimal zeros while preserving scientific-notation exponents. */
function trimZeros(formatted: string): string {
  const expIdx = formatted.search(/[eE]/);
  if (expIdx >= 0) {
    const mantissa = formatted.slice(0, expIdx);
    const exp = formatted.slice(expIdx);
    return `${mantissa.includes(".") ? mantissa.replace(/\.?0+$/, "") : mantissa}${exp}`;
  }
  if (!formatted.includes(".")) return formatted;
  return formatted.replace(/\.?0+$/, "");
}

/**
 * Company Zero-Noise Numeric Display Policy:
 * - Never display micro-noise (e.g. 0.000001%, +0.00%, -$0.001) or pointless pennies on >= $1 amounts.
 * - Snap sub-threshold values cleanly to unsigned "0" with neutral styling.
 * - Strip trailing zeros (37.0% -> 37%, $52.00M -> $52M, 18.0h -> 18h).
 * - Adapt precision to magnitude so users read the essence at a glance.
 */

export function fx(v: unknown, digits = 2, suffix = ""): string {
  const n = num(v);
  if (n === null) return "—";
  if (suffix === "%") {
    return fmtPct(n, digits, false);
  }
  const effDigits = Math.max(0, digits);
  const abs = Math.abs(n);
  const threshold = Math.max(0.5 * Math.pow(10, -effDigits), effDigits > 0 ? 1e-4 : 0.5);
  const norm = abs < threshold ? 0 : n;
  return `${trimZeros(norm.toFixed(effDigits))}${suffix}`;
}

export function fmtUsd(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "—";
  const abs = Math.abs(n);
  // Zero-noise floor: < $0.50 in whole-dollar mode or < $0.05 in sub-dollar mode -> "$0"
  const zeroFloor = digits <= 0 ? 0.5 : 0.05;
  if (abs < zeroFloor) return "$0";
  const sign = n < 0 ? "-" : "";
  // Units are picked by the value after rounding: $999 999.6 is "$1M" and $999.95M is "$1B"
  if (abs >= 999_950_000) {
    const d = abs >= 10_000_000_000 ? 1 : 2;
    return `${sign}$${trimZeros((abs / 1_000_000_000).toFixed(d))}B`;
  }
  if (Math.round(abs) >= 1_000_000) {
    const d = abs >= 10_000_000 ? 1 : 2;
    return `${sign}$${trimZeros((abs / 1_000_000).toFixed(d))}M`;
  }
  // No pennies on dollar amounts >= $1: show crisp whole dollars with space grouping ($92 779, $70, -$5)
  if (abs >= 1 || digits <= 0) {
    const rounded = Math.round(abs);
    if (rounded === 0) return "$0";
    return `${sign}$${groupThousands(String(rounded))}`;
  }
  // Sub-dollar real fees / micro fills ($0.05 .. $0.99): up to 2 clean decimals without trailing zero
  const maxD = Math.min(2, Math.max(1, digits));
  const roundedSub = Number(abs.toFixed(maxD));
  if (roundedSub >= 1) {
    return `${sign}$1`;
  }
  return `${sign}$${trimZeros(roundedSub.toFixed(maxD))}`;
}

export function fmtSignedUsd(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "—";
  const formatted = fmtUsd(n, digits);
  if (formatted === "$0" || formatted === "—") return formatted;
  return n > 0 ? `+${formatted}` : formatted;
}

export function fmtCostUsd(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "—";
  const abs = Math.abs(n);
  const formatted = fmtUsd(-abs, digits);
  return formatted === "$0" ? "$0" : formatted;
}

export function fmtPct(v: unknown, digits = 2, signed = true): string {
  const n = num(v);
  if (n === null) return "—";
  const abs = Math.abs(n);
  // Zero-noise floor: anything below 0.01% (1 bp) or below requested rounding resolution -> unsigned "0%"
  const reqDigits = Math.max(0, digits);
  const absEffDigits = abs >= 20 ? 0 : abs >= 1 ? Math.min(reqDigits, 1) : Math.min(reqDigits, 2);
  const noiseFloor = Math.max(0.01, 0.5 * Math.pow(10, -absEffDigits));
  if (abs < noiseFloor) return "0%";
  const rounded = Number(n.toFixed(absEffDigits));
  if (Math.abs(rounded) < 0.01) return "0%";
  const prefix = signed && rounded > 0 ? "+" : "";
  return `${prefix}${trimZeros(rounded.toFixed(absEffDigits))}%`;
}

/**
 * Percent value without the `%` sign, for dense grids whose header carries the unit; same Zero-Noise
 * rules as :func:`fmtPct` (+1.23 -> "+1.2", 0.004 -> "0", 25.4 -> "+25").
 */
export function fmtPctNum(v: unknown, digits = 2, signed = true): string {
  const s = fmtPct(v, digits, signed);
  return s.endsWith("%") ? s.slice(0, -1) : s;
}

export function fmtBps(v: unknown, digits = 1, signed = false): string {
  const n = num(v);
  if (n === null) return "—";
  const abs = Math.abs(n);
  const effDigits = abs >= 10 ? 0 : Math.min(1, Math.max(0, digits));
  const noiseFloor = Math.max(0.1, 0.5 * Math.pow(10, -effDigits));
  if (abs < noiseFloor) return "0 bps";
  const rounded = Number(n.toFixed(effDigits));
  if (Math.abs(rounded) < 0.1) return "0 bps";
  const prefix = signed && rounded > 0 ? "+" : "";
  return `${prefix}${trimZeros(rounded.toFixed(effDigits))} bps`;
}

/** Format market-neutral beta without 4-decimal noise (|beta| < 0.01 -> "0"). */
export function fmtBeta(v: unknown): string {
  const n = num(v);
  if (n === null) return "—";
  if (Math.abs(n) < 0.01) return "0";
  const rounded = Number(n.toFixed(2));
  if (Math.abs(rounded) < 0.01) return "0";
  return `${rounded > 0 ? "+" : ""}${trimZeros(rounded.toFixed(2))}`;
}

/** Format unit asset prices with clean significant figures (no trailing-zero padding or commas). */
export function fmtPx(v: unknown): string {
  const n = num(v);
  if (n === null || n <= 0) return "—";
  if (n >= 10) {
    const trimmed = trimZeros(n.toFixed(2));
    const [intPart, fracPart] = trimmed.split(".");
    return fracPart ? `${groupThousands(intPart)}.${fracPart}` : groupThousands(intPart);
  }
  if (n >= 1) return trimZeros(n.toFixed(3));
  if (n >= 0.1) return trimZeros(n.toFixed(4));
  // toPrecision switches to an exponent below 1e-6, where real token prices still live; dust below 1e-9 keeps it
  if (n >= 1e-9 && n < 1e-6) return trimZeros(n.toFixed(3 - Math.floor(Math.log10(n))));
  return trimZeros(n.toPrecision(4));
}

/** Format unit asset or NAV share prices prefixed with `$` using :func:`fmtPx`. */
export function fmtPriceUsd(v: unknown): string {
  const px = fmtPx(v);
  return px === "—" ? "—" : `$${px}`;
}

/** Sign colour class; values that snap to zero under the Zero-Noise Policy are neutral. */
export function signCls(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "";
  const abs = Math.abs(n);
  const threshold = Math.max(0.01, 0.5 * Math.pow(10, -Math.max(0, digits)));
  if (abs < threshold) return "";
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

const NY_SESSION_LABELS: Record<string, Record<Lang, string>> = {
  NY_REGULAR: { en: "regular session", ru: "основная сессия" },
  US_PREMARKET: { en: "pre-market", ru: "премаркет" },
  US_AFTERHOURS: { en: "after hours", ru: "постмаркет" },
  US_OVERNIGHT: { en: "overnight session", ru: "ночная сессия" },
  US_MAINTENANCE: { en: "maintenance break", ru: "технический перерыв" },
  US_WEEKEND: { en: "closed for the weekend", ru: "закрыта, выходные" },
};
const NY_HOLIDAY: Record<Lang, string> = { en: "closed for a holiday", ru: "закрыта, праздник" };
const NY_CLOCK = new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", weekday: "short", hour: "numeric", hourCycle: "h23" });

/**
 * US stock session in words. The backend gives exchange holidays the weekend code, so the New York clock tells one
 * from the other: the weekend runs from Friday 20:00 to Sunday 21:00. `at` (UTC text or epoch ms) is the moment the
 * code itself was recorded: with a later clock an old weekend code would read as a holiday.
 */
export function nySessionLabel(code: string, at: unknown, lang: Lang): string {
  const ts = num(at) ?? parseUtcTs(at);
  if (code === "US_WEEKEND" && ts !== null) {
    const parts = Object.fromEntries(NY_CLOCK.formatToParts(ts).map((p) => [p.type, p.value]));
    const hour = Number(parts.hour);
    const weekend = parts.weekday === "Sat" || (parts.weekday === "Sun" && hour < 21) || (parts.weekday === "Fri" && hour >= 20);
    if (!weekend) return NY_HOLIDAY[lang];
  }
  return NY_SESSION_LABELS[code]?.[lang] ?? code;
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
