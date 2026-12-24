/**
 * Rows of the deals table on the fund page.
 *
 * `payback.fund_positions` lists what the fund itself holds, in fund dollars. An older backend only sends
 * `payback.open_positions`: positions of the separate strategy accounts in their own dollars, without the
 * cross-sectional books and the Yield Stack. Those rows cannot be summed into a fund total.
 */

import { isCtaDeal, isReserveDeal } from "./components/dealKinds";
import { getStrategyGuideMeta } from "./strategyGuideMeta";
import type { FundPositionRow, OverviewPayload, PaybackOpenPositionRow } from "./types";

export type DealRow = PaybackOpenPositionRow | FundPositionRow;
export type DealCategory = FundPositionRow["category"];

const EXPERIMENTAL_DEAL_STRATEGIES = new Set([
  "metamodel_paper",
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);

/** Fund sleeve -> account id under which `/api/v1/positions/spread-history` charts its positions. */
const HISTORY_IDS: Readonly<Record<string, string>> = {
  hip3_paper: "hip3_paper",
  cex_dex_paper: "cex_dex_paper",
  cross_dex: "cross_dex_paper",
  stat_arb_paper: "stat_arb_paper",
  spot_perp: "spot_perp_paper",
  crisis_cta: "autopilot",
};

export function isFundRow(d: DealRow): d is FundPositionRow {
  return "fund_scale" in d;
}

export function dealCategory(d: DealRow): DealCategory {
  if (isFundRow(d)) return d.category;
  return isReserveDeal(d) ? "reserve" : isCtaDeal(d) ? "cta" : "spread";
}

export function dealKey(d: DealRow): string {
  return `${d.strategy_id}|${d.symbol}`;
}

/** The row as the position modal takes it, or `null` where there is no history to chart (e.g. basket legs). */
export function modalDeal(d: DealRow): DealRow | null {
  if (!isFundRow(d) || d.category === "reserve") return d;
  const strategyId = HISTORY_IDS[d.strategy_id];
  return strategyId ? { ...d, strategy_id: strategyId } : null;
}

export function matchesSleeveDeal(sleeveName: string, deal: DealRow): boolean {
  if (sleeveName === deal.strategy_id) return true;
  if (isFundRow(deal)) return false;
  if (sleeveName === "crisis_cta") return isCtaDeal(deal);
  if (sleeveName === "hlp_savings_reserve" || sleeveName === "tier0_lending_reserve") {
    if (!isReserveDeal(deal)) return false;
    const isHlp = /hlp/i.test(`${deal.symbol} ${deal.direction} ${deal.strategy_label_en} ${deal.strategy_label_ru}`);
    return isHlp === (sleeveName === "hlp_savings_reserve");
  }
  return matchesSleeveSelection(sleeveName, deal.strategy_id);
}

export function matchesSleeveSelection(sleeveName: string, selectedFilter: string): boolean {
  if (sleeveName === selectedFilter) return true;
  const g1 = getStrategyGuideMeta(sleeveName);
  const g2 = getStrategyGuideMeta(selectedFilter);
  return Boolean(g1 && g2 && g1.id === g2.id);
}

export function isExpDeal(d: PaybackOpenPositionRow, data?: OverviewPayload | null): boolean {
  if (data?.autopilot?.sleeves) {
    const aliases =
      d.strategy_id === "metamodel_paper"
        ? ["metamodel_paper", "metamodel"]
        : d.strategy_id === "mm_paper_queue"
          ? ["mm_paper_queue", "mm_as_sleeve"]
          : [d.strategy_id];
    if (
      data.autopilot.sleeves.some(
        (sl) =>
          aliases.includes(sl.name) &&
          ((sl.allocation_usd ?? 0) > 1 || (sl.actual_weight_pct ?? 0) > 0.01 || (sl.target_weight_pct ?? 0) > 0.01),
      )
    ) {
      return false;
    }
  }
  if (typeof d.is_experimental === "boolean") return d.is_experimental;
  return EXPERIMENTAL_DEAL_STRATEGIES.has(d.strategy_id);
}

export interface FundDeals {
  rows: DealRow[];
  /** True when the rows are the fund's own positions in fund dollars, so totals mean something. */
  inFundDollars: boolean;
  /** Positions without reserves. On an older backend this is the fund's own count, not the number of rows. */
  dealCount: number | null;
}

export function fundDeals(data: OverviewPayload | null, fundOpenCount: number | null): FundDeals {
  const held = data?.payback?.fund_positions;
  if (Array.isArray(held)) {
    return { rows: held, inFundDollars: true, dealCount: held.filter((d) => d.category !== "reserve").length };
  }
  const rows = (data?.payback?.open_positions ?? []).filter((d) => !isExpDeal(d, data));
  return { rows, inFundDollars: false, dealCount: fundOpenCount };
}
