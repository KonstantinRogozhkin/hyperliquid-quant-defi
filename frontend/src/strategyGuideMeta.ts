/**
 * Lightweight identity data (id, aliases, title, detail-modal flag) for every strategy guide.
 *
 * Kept separate from the long plain-language texts in `strategyGuides.ts` so first-screen code
 * (Home, the Live PnL board) can show engine names without pulling the ~95 KB guide chunk into the
 * initial page load. `strategyGuides.ts` builds each full guide from this list, so ids, aliases and
 * titles have a single source and cannot drift.
 */

export interface LocalizedText {
  en: string;
  ru: string;
}

export interface StrategyGuideMeta {
  /** Canonical ID matching backend STRATEGY_NAMES (or Autopilot reserve sleeve key). */
  id: string;
  /** Alternate strategy IDs (payback / autopilot aliases) that resolve to this guide. */
  aliases?: readonly string[];
  /** Whether `/api/v1/strategies/{id}` detail modal exists for this entry. */
  hasDetailModal: boolean;
  title: LocalizedText;
}

export const STRATEGY_GUIDE_META = [
  {
    id: "autopilot",
    hasDetailModal: true,
    title: {
      en: "Capital Autopilot (Master Portfolio)",
      ru: "Автопилот капитала (Главный портфель)",
    },
  },
  {
    id: "stat_arb_paper",
    hasDetailModal: true,
    title: {
      en: "Stat-Arb Pairs (Mean-Reversion)",
      ru: "Стат-арбитраж пар (возврат к среднему)",
    },
  },
  {
    id: "spot_perp",
    aliases: ["spot_perp_paper"],
    hasDetailModal: true,
    title: {
      en: "Spot + Perp Cash-and-Carry (HyperCore)",
      ru: "Спот + Перп на Hyperliquid (Cash-and-Carry)",
    },
  },
  {
    id: "cex_dex_paper",
    hasDetailModal: true,
    title: {
      en: "CEX × DEX Multi-Venue Funding Carry",
      ru: "Арбитраж фандинга CEX × DEX (Hyperliquid × 9 бирж)",
    },
  },
  {
    id: "cross_dex",
    aliases: ["cross_dex_paper"],
    hasDetailModal: true,
    title: {
      en: "Cross-DEX Funding Arbitrage",
      ru: "Кросс-DEX арбитраж фандинга",
    },
  },
  {
    id: "hip3_paper",
    hasDetailModal: true,
    title: {
      en: "HIP-3 Cross-Builder RWA & Equities",
      ru: "HIP-3 межплощадочный арбитраж (акции и RWA)",
    },
  },
  {
    id: "xsec_alpha_paper",
    hasDetailModal: true,
    title: {
      en: "Cross-Sectional 24h Reversal (HyperCore)",
      ru: "Кросс-секционный откат 24ч (24h Reversal)",
    },
  },
  {
    id: "xs_funding_shock_paper",
    hasDetailModal: true,
    title: {
      en: "Cross-Sectional Funding-Shock Dispersion",
      ru: "Кросс-секционный шок фандинга (Funding-Shock)",
    },
  },
  {
    id: "xs_session_vol_paper",
    hasDetailModal: true,
    title: {
      en: "Cross-Sectional US-Session + Volume Surge",
      ru: "Кросс-секционная US-сессия + всплеск объёма",
    },
  },
  {
    id: "xs_clv_pressure_paper",
    hasDetailModal: true,
    title: {
      en: "Cross-Sectional CLV-14 Bar-Pressure",
      ru: "Кросс-секционное давление свечей (CLV-14)",
    },
  },
  {
    id: "xs_funding_vr_paper",
    hasDetailModal: true,
    title: {
      en: "Cross-Sectional Funding-Vol + Variance-Ratio",
      ru: "Кросс-секционный Funding-Vol + Variance-Ratio",
    },
  },
  {
    id: "boros_paper",
    hasDetailModal: true,
    title: {
      en: "Pendle Boros Fixed-Rate Funding Locks",
      ru: "Pendle Boros: фиксация ставки фандинга",
    },
  },
  {
    id: "micro_alpha_paper",
    hasDetailModal: true,
    title: {
      en: "Micro-Alpha (:00 Funding Settlement & Events)",
      ru: "Микро-альфа на расчётах фандинга (:00)",
    },
  },
  {
    id: "crisis_cta",
    hasDetailModal: true,
    title: {
      en: "Crisis-Alpha CTA (Trend Airbag)",
      ru: "Кризисная трендовая защита (Crisis-Alpha CTA)",
    },
  },
  {
    id: "nmr_hedge_paper",
    aliases: ["nmr_hedge"],
    hasDetailModal: true,
    title: {
      en: "Counter-NMR Hedge (Bybit UTA + HL Bear CTA)",
      ru: "Хедж Counter-NMR (Bybit UTA + HL Bear CTA)",
    },
  },
  {
    id: "nmr_hedge_v3_paper",
    hasDetailModal: true,
    title: {
      en: "Counter-NMR V3 (Margin Reserve)",
      ru: "Counter-NMR V3 (с резервом маржи)",
    },
  },
  {
    id: "nmr_hedge_v3_grid_paper",
    hasDetailModal: true,
    title: {
      en: "Counter-NMR V3 Grid (Two Price Grids)",
      ru: "Counter-NMR V3 Grid (две ценовые сетки)",
    },
  },
  {
    id: "hyperevm_yield_stack",
    hasDetailModal: false,
    title: {
      en: "Yield Stack (Pendle PT & stablecoins)",
      ru: "Yield Stack (Pendle PT и стейблкоины)",
    },
  },
  {
    id: "tier0_lending_reserve",
    hasDetailModal: false,
    title: {
      en: "Tier-0 Instant Liquidity Lending Reserve",
      ru: "Tier-0 ликвидный резерв (лендинг T+0)",
    },
  },
  {
    id: "hlp_savings_reserve",
    hasDetailModal: false,
    title: {
      en: "HLP Community Vault Reserve",
      ru: "Резерв в хранилище HLP (Hyperliquid)",
    },
  },
  {
    id: "mm_paper_queue",
    aliases: ["mm_as_sleeve"],
    hasDetailModal: true,
    title: {
      en: "Market Making Queue Simulator (AS + T-KAN)",
      ru: "Маркет-мейкинг в стакане (Avellaneda–Stoikov + T-KAN)",
    },
  },
  {
    id: "metamodel",
    aliases: ["metamodel_paper"],
    hasDetailModal: true,
    title: {
      en: "6-Family Metamodel (Observation Archive)",
      ru: "6-семейная Метамодель (наблюдение / R&D)",
    },
  },
  {
    id: "testnet_alo_live",
    hasDetailModal: true,
    title: {
      en: "Live Testnet ALO Execution Testbed",
      ru: "Боевой полигон исполнения (Testnet ALO)",
    },
  },
  {
    id: "listing_short_paper",
    hasDetailModal: true,
    title: {
      en: "New-Listing Short (BTC-Beta Hedged)",
      ru: "Шорт новых листингов (с хеджем BTC)",
    },
  },
  {
    id: "promoted_alpha_pool_paper",
    aliases: ["promoted_alpha_pool"],
    hasDetailModal: true,
    title: {
      en: "Promoted Neutral Alpha Pool (Daily Auto-Sync)",
      ru: "Пул отобранных нейтральных альф (ежедневное пополнение)",
    },
  },
] as const satisfies readonly StrategyGuideMeta[];

export type StrategyGuideId = (typeof STRATEGY_GUIDE_META)[number]["id"];

const META_LOOKUP: ReadonlyMap<string, StrategyGuideMeta> = (() => {
  const map = new Map<string, StrategyGuideMeta>();
  for (const meta of STRATEGY_GUIDE_META as readonly StrategyGuideMeta[]) {
    map.set(meta.id, meta);
    for (const alias of meta.aliases ?? []) {
      map.set(alias, meta);
    }
  }
  return map;
})();

/** Resolves a canonical strategy id or alias to its guide identity (no long texts). */
export function getStrategyGuideMeta(rawId: string | null | undefined): StrategyGuideMeta | undefined {
  if (!rawId) return undefined;
  return META_LOOKUP.get(rawId);
}

/** Names of the shadow books of V4 and V5: they have no guide, but portfolios list them as sleeves. */
const SHADOW_BOOK_NAMES: Readonly<Record<string, { en: string; ru: string }>> = {
  options_vrp_paper: { en: "BTC/ETH option selling", ru: "Продажа опционов BTC/ETH" },
  hip3_tradfi_mm_paper: { en: "Stock perp market making", ru: "Маркет-мейкинг перпов акций" },
  hip3_equity_rv_paper: { en: "Stock perps relative value", ru: "Перекосы цен перпов акций" },
  cex_dex_basis_paper: { en: "CEX×DEX basis reversion", ru: "Возврат базиса CEX×DEX" },
  crowding_fade_paper: { en: "Trading against the crowd", ru: "Сделки против толпы" },
  hlp_flow_liq_paper: { en: "HLP flow and liquidations", ru: "Потоки HLP и ликвидации" },
};

/** Short display name for a fund sleeve: guide title without its parenthetical explanation, or a cleaned raw id. */
export function humanSleeveName(rawName: string, lang: "en" | "ru"): string {
  const guide = getStrategyGuideMeta(rawName);
  if (guide) {
    const full = lang === "ru" ? guide.title.ru : guide.title.en;
    // Strip long parenthetical explanations so legend chips stay crisp
    return full.replace(/\s*\([^)]*\)\s*/g, "").trim();
  }
  return SHADOW_BOOK_NAMES[rawName]?.[lang] ?? rawName.replace(/_paper$/, "").replace(/_/g, " ");
}
