const DAY_MS = 86_400_000;

/** The part of a daily return curve that belongs to the Arena's current period, restarted from 0%. */
export function curveSince(
  points: Array<{ d: string; v: number }>,
  resetMs: number | undefined,
): Array<{ d: string; v: number }> {
  if (!resetMs) return points;
  // The curve has one close a day (at its midnight end), so the base is the close nearest to the reset: at
  // most half a day is attributed to the wrong side, while the table next to the chart counts from the tick.
  const nearestClose = Math.round(resetMs / DAY_MS) * DAY_MS;
  const day = new Date(nearestClose - DAY_MS).toISOString().slice(0, 10);
  const kept = points.filter((p) => p.d.slice(0, 10) >= day);
  if (kept.length === 0) return [];
  const base = 1 + kept[0].v / 100;
  return base > 0 ? kept.map((p) => ({ d: p.d, v: ((1 + p.v / 100) / base - 1) * 100 })) : kept;
}

export function resetLabel(resetMs: number, lang: "en" | "ru"): string {
  return new Date(resetMs).toLocaleDateString(lang === "ru" ? "ru-RU" : "en-GB", {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  });
}
