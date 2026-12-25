/** Positions the command palette (Cmd+K) finds: the fund's own, then those of the separate strategy accounts. */

import { dealKey, fundDeals, modalDeal, type DealRow } from "./fundDeals";
import { fmtPct, fmtSignedUsd, fmtUsd, num } from "./helpers";
import type { OverviewPayload } from "./types";

const FUND_ID = "autopilot";

export interface PaletteDeal {
  id: string;
  /** `deal`: held by the fund, in fund dollars. `book`: held by a strategy account, in that account's dollars. */
  group: "deal" | "book";
  title: string;
  subtitle: string;
  meta: string;
  keywords: string;
  deal: DealRow;
}

function describe(d: DealRow, group: PaletteDeal["group"], lang: "en" | "ru"): PaletteDeal {
  const meta = [
    num(d.live_apr_pct) !== null && `${fmtPct(d.live_apr_pct, 1)} APR`,
    num(d.net_pnl_usd) !== null && fmtSignedUsd(d.net_pnl_usd),
  ];
  return {
    id: `${group}-${dealKey(d)}`,
    group,
    title: `${d.symbol} · ${lang === "ru" ? d.strategy_label_ru : d.strategy_label_en}`,
    subtitle: `${d.direction} · ${fmtUsd(d.notional_usd, 0)}`,
    meta: meta.filter(Boolean).join(" · "),
    keywords: `${d.symbol} ${d.strategy_id} ${d.strategy_label_en} ${d.strategy_label_ru} ${d.direction} deal position сделка позиция`,
    deal: d,
  };
}

export function paletteDeals(data: OverviewPayload | null, lang: "en" | "ru"): PaletteDeal[] {
  const fund = fundDeals(data, null);
  const accountRows = data?.payback?.open_positions ?? [];
  // An older backend lists only the fund's reserves and trend legs, under the fund's own id.
  const held = fund.inFundDollars ? fund.rows : accountRows.filter((d) => d.strategy_id === FUND_ID);
  // A position the fund holds a share of is listed once, at the fund's size.
  const heldKeys = new Set(held.map((d) => dealKey(modalDeal(d) ?? d)));
  const accounts = accountRows.filter((d) => d.strategy_id !== FUND_ID && !heldKeys.has(dealKey(d)));
  return [...held.map((d) => describe(d, "deal", lang)), ...accounts.map((d) => describe(d, "book", lang))];
}
