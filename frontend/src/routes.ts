import type { WorkspaceId } from "./types";

export type FundSubView = "summary" | "pnl" | "payback";
export type MarketSubView = "spreads" | "yield" | "signals";
export type StrategiesCatalogSubView = "showcase" | "table" | "guide";
export type LabSubView = "execution" | "lab";
/** Pages of the strategy pipeline: the model pool and the out-of-sample tracker. */
export type PipelinePage = "pool" | "oos";

export interface DeskRoute {
  workspace: WorkspaceId;
  sub?: string;
}

/** Strategy pages live under the catalog: route `{ workspace: "strategies", sub: "strategy:<id>" }` ↔ `/strategies/<id>`. */
export const STRATEGY_SUB_PREFIX = "strategy:";
const STRATEGY_ID_RE = /^[a-z0-9_]{1,64}$/;

export function strategyPageId(route: DeskRoute): string | null {
  if (route.workspace !== "strategies" || !route.sub?.startsWith(STRATEGY_SUB_PREFIX)) return null;
  const id = route.sub.slice(STRATEGY_SUB_PREFIX.length);
  return STRATEGY_ID_RE.test(id) ? id : null;
}

/** Fund portfolio pages live under the compare page: `{ workspace: "portfolios", sub: "pf:<id>" }` ↔ `/portfolio/<id>`. */
export const PORTFOLIO_SUB_PREFIX = "pf:";
/** Fund portfolios only: the live fund `autopilot` and its virtual copies `pf_<id>`. */
const PORTFOLIO_ID_RE = /^(autopilot|pf_[a-z0-9_]{1,60})$/;

export function portfolioPageId(route: DeskRoute): string | null {
  if (route.workspace !== "portfolios" || !route.sub?.startsWith(PORTFOLIO_SUB_PREFIX)) return null;
  const id = route.sub.slice(PORTFOLIO_SUB_PREFIX.length);
  return PORTFOLIO_ID_RE.test(id) ? id : null;
}

export function isFundPortfolioId(id: string): boolean {
  return PORTFOLIO_ID_RE.test(id);
}

export function routeToPath(route: DeskRoute): string {
  switch (route.workspace) {
    case "home":
      return "/";
    case "wallet":
      return "/portfolio/wallet";
    case "portfolios":
      if (portfolioPageId(route)) return `/portfolio/${portfolioPageId(route)}`;
      return "/portfolio/compare";
    case "ai_arena":
      return "/ai-arena";
    case "wiki":
      return "/wiki";
    case "portfolio":
      if (route.sub === "payback") return "/portfolio/fund/payback";
      if (route.sub === "pnl") return "/portfolio/fund/pnl";
      return "/portfolio/fund";
    case "radar":
      if (route.sub === "yield") return "/markets/yield";
      if (route.sub === "signals") return "/markets/signals";
      return "/markets/spreads";
    case "strategies":
      if (strategyPageId(route)) return `/strategies/${strategyPageId(route)}`;
      if (route.sub === "guide") return "/strategies/guide";
      if (route.sub === "table") return "/strategies/table";
      return "/strategies";
    case "pipeline":
      return route.sub === "oos" ? "/strategies/pipeline/oos" : "/strategies/pipeline";
    case "analytics":
      return "/analytics";
    case "lab":
      return route.sub === "lab" ? "/lab/research" : "/lab";
    case "activity":
      return "/ops/activity";
    case "changelog":
      return "/whats-new";
    case "api":
      return "/ops/api";
    case "system":
      return "/ops/system";
    default:
      return "/";
  }
}

export function pathToRoute(pathname: string): DeskRoute {
  const clean = pathname.replace(/\/+$/, "") || "/";
  switch (clean) {
    case "/":
    case "/home":
    case "/overview":
      return { workspace: "home" };
    case "/portfolio/wallet":
    case "/wallet":
      return { workspace: "wallet" };
    case "/portfolio/compare":
    case "/portfolios":
    case "/compare":
      return { workspace: "portfolios" };
    case "/ai-arena":
    case "/portfolio/ai-arena":
    case "/arena":
      return { workspace: "ai_arena" };
    case "/wiki":
    case "/guide":
    case "/how-it-works":
    case "/help":
    case "/ops/wiki":
      return { workspace: "wiki" };
    case "/portfolio":
    case "/portfolio/fund":
    case "/fund":
      return { workspace: "portfolio", sub: "summary" };
    case "/portfolio/fund/pnl":
    case "/portfolio/pnl":
    case "/pnl":
      return { workspace: "portfolio", sub: "pnl" };
    case "/portfolio/fund/payback":
    case "/portfolio/payback":
    case "/payback":
      return { workspace: "portfolio", sub: "payback" };
    case "/markets":
    case "/markets/spreads":
    case "/radar":
      return { workspace: "radar", sub: "spreads" };
    case "/markets/yield":
      return { workspace: "radar", sub: "yield" };
    case "/markets/signals":
      return { workspace: "radar", sub: "signals" };
    case "/strategies":
    case "/strategies/catalog":
      return { workspace: "strategies", sub: "showcase" };
    case "/strategies/guide":
      return { workspace: "strategies", sub: "guide" };
    case "/strategies/table":
      return { workspace: "strategies", sub: "table" };
    case "/strategies/pipeline":
    case "/pipeline":
    case "/lab/pipeline":
      return { workspace: "pipeline" };
    case "/strategies/pipeline/oos":
    case "/pipeline/oos":
      return { workspace: "pipeline", sub: "oos" };
    case "/analytics":
    case "/strategies/analytics":
      return { workspace: "analytics" };
    case "/lab":
    case "/lab/testnet":
    case "/strategies/execution":
      return { workspace: "lab", sub: "execution" };
    case "/lab/research":
    case "/strategies/lab":
      return { workspace: "lab", sub: "lab" };
    case "/ops/activity":
    case "/activity":
      return { workspace: "activity" };
    case "/whats-new":
    case "/changelog":
    case "/ops/changelog":
      return { workspace: "changelog" };
    case "/ops/api":
    case "/api":
      return { workspace: "api" };
    case "/ops/system":
    case "/system":
      return { workspace: "system" };
    default: {
      const pf = /^\/portfolio\/([a-z0-9_]{1,64})$/.exec(clean);
      if (pf && isFundPortfolioId(pf[1])) {
        return { workspace: "portfolios", sub: `${PORTFOLIO_SUB_PREFIX}${pf[1]}` };
      }
      const m = /^\/strategies\/([a-z0-9_]{1,64})$/.exec(clean);
      if (m && !["catalog", "guide", "table", "pipeline", "analytics", "execution", "lab"].includes(m[1])) {
        return { workspace: "strategies", sub: `${STRATEGY_SUB_PREFIX}${m[1]}` };
      }
      return { workspace: "home" };
    }
  }
}

export function readCurrentRoute(): DeskRoute {
  if (typeof window === "undefined") return { workspace: "home" };
  return pathToRoute(window.location.pathname || "/");
}

export function pushRoutePath(route: DeskRoute, replace = false): void {
  if (typeof window === "undefined") return;
  const nextPath = routeToPath(route);
  if (window.location.pathname === nextPath) return;
  try {
    if (replace) {
      window.history.replaceState(null, "", nextPath);
    } else {
      window.history.pushState(null, "", nextPath);
    }
  } catch {
    // Non-fatal in restricted browser / test contexts
  }
}
