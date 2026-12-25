/**
 * Data of the live cross-exchange spreads scanner: the request with its server-side filters, and the pair the open
 * modal follows from one poll to the next.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { apiErrorMessage, apiFetch, ensureOk } from "./apiClient";
import type { LiveArbSpreadRow, LiveArbSpreadsPayload } from "./types";

/** The most pairs the API returns, highest APR first. */
const API_ROW_LIMIT = 500;
const TYPING_DELAY_MS = 400;

export interface ArbFilters {
  scope: "hl" | "all";
  coin: string;
  venue: string;
  minSpreadApr: number;
  minVolUsd: number;
}

/**
 * Query of `/api/v1/live/arb-spreads`. Pairs with a Hyperliquid leg that have a spread of a few percent fit into the
 * row limit, so their filters stay in the browser. All pairs of all venues do not, nor do Hyperliquid pairs without a
 * minimum spread (about 470 of 500 rows on 25 December 2026): there the API has to filter before it cuts.
 */
export function arbSpreadsQuery({ scope, coin, venue, minSpreadApr, minVolUsd }: ArbFilters): string {
  const params = new URLSearchParams({ limit: String(API_ROW_LIMIT) });
  if (scope === "all") params.set("include_cross_venue", "true");
  if (scope === "all" || minSpreadApr <= 0) {
    params.set("min_spread_apr_pct", String(minSpreadApr));
    if (coin.trim()) params.set("coin", coin.trim());
    if (venue !== "ALL") params.set("venue", venue);
    if (minVolUsd > 0) params.set("min_day_vol_usd", String(minVolUsd));
  }
  return params.toString();
}

/** How many pairs passed on the server when its row limit hid some that the filters would show, otherwise `null`. */
export function cutOffTotal(spreads: LiveArbSpreadsPayload | null, minSpreadApr: number): number | null {
  const rows = spreads?.rows ?? [];
  if (!spreads || rows.length === 0 || !(spreads.total_candidates > rows.length)) return null;
  return rows[rows.length - 1].spread_apr_pct >= Math.max(minSpreadApr, 0.01) ? spreads.total_candidates : null;
}

export function useLiveArbSpreads(enabled: boolean, filters: ArbFilters) {
  const [spreads, setSpreads] = useState<LiveArbSpreadsPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);
  const [answeredQuery, setAnsweredQuery] = useState<string | null>(null);
  const [typedCoin, setTypedCoin] = useState(filters.coin);
  const seqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const id = window.setTimeout(() => setTypedCoin(filters.coin), TYPING_DELAY_MS);
    return () => window.clearTimeout(id);
  }, [filters.coin]);
  const query = arbSpreadsQuery({ ...filters, coin: typedCoin });

  useEffect(() => () => abortRef.current?.abort(), []);

  const load = useCallback(
    async (force = false) => {
      if (!enabled) return;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = ++seqRef.current;
      const superseded = () => controller.signal.aborted || seq !== seqRef.current;
      setLoading(true);
      try {
        const url = `/api/v1/live/arb-spreads?${query}${force ? "&force=true" : ""}`;
        const res = await apiFetch(url, { signal: controller.signal });
        if (superseded()) return;
        await ensureOk(res, url);
        const body = (await res.json()) as LiveArbSpreadsPayload;
        if (superseded()) return;
        setSpreads(body);
        setAnsweredQuery(query);
        setError(null);
      } catch (err) {
        if (!superseded()) setError(apiErrorMessage(err));
      } finally {
        if (!superseded()) setLoading(false);
      }
    },
    [enabled, query],
  );

  return {
    spreads,
    loading,
    error,
    load,
    /** The rows on screen still answer the previous filters. */
    pending: answeredQuery !== arbSpreadsQuery(filters),
  };
}

export function samePair(a: LiveArbSpreadRow, b: LiveArbSpreadRow): boolean {
  return a.coin === b.coin && a.venue === b.venue && a.short_hl === b.short_hl;
}

/** The followed pair is not in the latest scan: when it was last seen, and the same pair with its legs swapped. */
export interface GonePair {
  seenAtUtc: string | null;
  reversed: LiveArbSpreadRow | null;
}

/** Latest known row of `selected`. A pair that left the scan keeps its last figures together with a `gone` mark. */
export function useFollowedPair(
  selected: LiveArbSpreadRow | null,
  spreads: LiveArbSpreadsPayload | null,
): { row: LiveArbSpreadRow | null; gone: GonePair | null } {
  const [seen, setSeen] = useState<{ row: LiveArbSpreadRow; atUtc: string } | null>(null);
  const rows = spreads?.rows ?? [];
  const fresh = selected ? rows.find((r) => samePair(r, selected)) : undefined;
  const atUtc = spreads?.observed_at_utc ?? "";
  useEffect(() => {
    if (fresh) setSeen({ row: fresh, atUtc });
  }, [fresh, atUtc]);
  if (!selected || fresh) return { row: fresh ?? null, gone: null };
  const last = seen && samePair(seen.row, selected) ? seen : null;
  return {
    row: last?.row ?? selected,
    gone: {
      seenAtUtc: last?.atUtc || null,
      reversed: rows.find((r) => r.coin === selected.coin && r.venue === selected.venue) ?? null,
    },
  };
}
