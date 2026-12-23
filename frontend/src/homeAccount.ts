import { useEffect, useState } from "react";
import { apiJson } from "./apiClient";
import { startVisiblePolling } from "./visibilityPolling";
import { num } from "./helpers";
import type { LiveAccountPayload } from "./types";

type AccountState =
  | { status: "loading" }
  | { status: "error" }
  | { status: "ok"; account: LiveAccountPayload };

export function shortWallet(addr: string): string {
  return addr.length >= 12 ? `${addr.slice(0, 6)}...${addr.slice(-4)}` : addr;
}

export function ruPlural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

/** Smallest distance between mark and liquidation price across open perp positions, in %. */
export function minLiqBufferPct(account: LiveAccountPayload): number | null {
  let min: number | null = null;
  for (const pos of account.positions ?? []) {
    const mark = num(pos.mark_px);
    const liq = num(pos.liquidation_px);
    if (mark === null || liq === null || mark <= 0 || liq <= 0) continue;
    const pct = (Math.abs(mark - liq) / mark) * 100;
    min = min === null ? pct : Math.min(min, pct);
  }
  return min;
}

/** How often Home re-reads the signed-in account (the backend caches Hyperliquid reads for a few seconds). */
export const HOME_ACCOUNT_REFRESH_MS = 60_000;

/**
 * Read-only account snapshot for the Home wallet card, refreshed while mounted. A failed refresh drops
 * the previous snapshot so old positions or liquidation estimates are never shown as current.
 */
export function useHomeAccount(address: string | null): AccountState | null {
  const [state, setState] = useState<AccountState | null>(null);
  useEffect(() => {
    if (!address) {
      setState(null);
      return;
    }
    let controller: AbortController | null = null;
    const qs = new URLSearchParams({ network: "mainnet", address });
    const load = () => {
      controller?.abort();
      const current = new AbortController();
      controller = current;
      apiJson<LiveAccountPayload>(`/api/v1/live/account?${qs.toString()}`, { signal: current.signal })
        .then((account) => {
          if (!account?.summary) throw new Error("empty account payload");
          if (!current.signal.aborted) setState({ status: "ok", account });
        })
        .catch(() => {
          if (!current.signal.aborted) setState({ status: "error" });
        });
    };
    setState({ status: "loading" });
    load();
    // Paused while the tab is hidden: each tick fans out to Hyperliquid through the backend.
    const stopPolling = startVisiblePolling(load, HOME_ACCOUNT_REFRESH_MS);
    return () => {
      stopPolling();
      controller?.abort();
    };
  }, [address]);
  return state;
}
