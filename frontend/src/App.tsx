import { BookOpenIcon } from "@phosphor-icons/react/dist/csr/BookOpen";
import { BriefcaseIcon } from "@phosphor-icons/react/dist/csr/Briefcase";
import { ChartLineUpIcon } from "@phosphor-icons/react/dist/csr/ChartLineUp";
import { ChartBarIcon } from "@phosphor-icons/react/dist/csr/ChartBar";
import { RobotIcon } from "@phosphor-icons/react/dist/csr/Robot";
import { ClockCounterClockwiseIcon } from "@phosphor-icons/react/dist/csr/ClockCounterClockwise";
import { CodeIcon } from "@phosphor-icons/react/dist/csr/Code";
import { FileTextIcon } from "@phosphor-icons/react/dist/csr/FileText";
import { FlaskIcon } from "@phosphor-icons/react/dist/csr/Flask";
import { FlowArrowIcon } from "@phosphor-icons/react/dist/csr/FlowArrow";
import { GearIcon } from "@phosphor-icons/react/dist/csr/Gear";
import { PulseIcon } from "@phosphor-icons/react/dist/csr/Pulse";
import { RadioButtonIcon } from "@phosphor-icons/react/dist/csr/RadioButton";
import { SparkleIcon } from "@phosphor-icons/react/dist/csr/Sparkle";
import { SquaresFourIcon } from "@phosphor-icons/react/dist/csr/SquaresFour";
import { WarningIcon } from "@phosphor-icons/react/dist/csr/Warning";
import { HouseIcon } from "@phosphor-icons/react/dist/csr/House";
import { UserIcon } from "@phosphor-icons/react/dist/csr/User";
import { WalletIcon } from "@phosphor-icons/react/dist/csr/Wallet";
import "./overview.css";
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { LATEST_CHANGELOG_ID } from "./changelogMeta";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { HomeWorkspace } from "./components/HomeWorkspace";
import {
  formatCircuitBreakerReasons,
  isHardCircuitBreakerHalt,
  NotificationCenter,
} from "./components/NotificationCenter";
import { Tip } from "./components/Tooltip";
import {
  overviewScopeFor,
  overviewUrl,
  workspaceNeedsAnalytics,
  type OverviewScope,
} from "./dataScope";
import { apiFetch, type ApiRequestInit } from "./apiClient";
import { consumeEarlyOverviewFetch } from "./earlyOverview";
import { breakerScope } from "./fundBreaker";
import { FETCH_TIMEOUT_MS, shortSha, workerLiveness } from "./helpers";
import { LangProvider, LangToggle, useLang } from "./i18n";
import { getStrategyGuideMeta } from "./strategyGuideMeta";
import { getStrategyGuide } from "./strategyGuides";
import {
  PORTFOLIO_SUB_PREFIX,
  portfolioPageId,
  pushRoutePath,
  readCurrentRoute,
  STRATEGY_SUB_PREFIX,
  strategyPageId,
  type DeskRoute,
  type FundSubView,
  type LabSubView,
  type MarketSubView,
  isFundPortfolioId,
  type StrategiesCatalogSubView,
} from "./routes";
import type { AnalyticsPayload, BuildInfo, OverviewPayload, WorkspaceId } from "./types";
import { useWalletSession, WalletSessionProvider } from "./walletSession";
import { startVisiblePolling } from "./visibilityPolling";
import { detectInitialUiMode, UI_FEATURES, UI_MODE_STORAGE_KEY, type UiMode } from "./uiMode";

const ActivityWorkspace = lazy(() =>
  import("./components/ActivityWorkspace").then((m) => ({ default: m.ActivityWorkspace })),
);
const AnalyticsRiskTab = lazy(() =>
  import("./components/AnalyticsRiskTab").then((m) => ({ default: m.AnalyticsRiskTab })),
);
const ApiWorkspace = lazy(() =>
  import("./components/ApiWorkspace").then((m) => ({ default: m.ApiWorkspace })),
);
const ChangelogWorkspace = lazy(() =>
  import("./components/ChangelogWorkspace").then((m) => ({ default: m.ChangelogWorkspace })),
);
const FundWikiWorkspace = lazy(() =>
  import("./components/FundWikiWorkspace").then((m) => ({ default: m.FundWikiWorkspace })),
);
const LiveAccountTab = lazy(() =>
  import("./components/LiveAccountTab").then((m) => ({ default: m.LiveAccountTab })),
);
const MarketRadarWorkspace = lazy(() =>
  import("./components/MarketRadarWorkspace").then((m) => ({ default: m.MarketRadarWorkspace })),
);
const PortfoliosWorkspace = lazy(() =>
  import("./components/PortfoliosWorkspace").then((m) => ({ default: m.PortfoliosWorkspace })),
);
const AiArenaWorkspace = lazy(() =>
  import("./components/AiArenaWorkspace").then((m) => ({ default: m.AiArenaWorkspace })),
);
const PortfolioWorkspace = lazy(() =>
  import("./components/PortfolioWorkspace").then((m) => ({ default: m.PortfolioWorkspace })),
);
const PortfolioPage = lazy(() =>
  import("./components/PortfolioPage").then((m) => ({ default: m.PortfolioPage })),
);
const StrategyPage = lazy(() =>
  import("./components/StrategyPage").then((m) => ({ default: m.StrategyPage })),
);
const StrategiesWorkspace = lazy(() =>
  import("./components/StrategiesWorkspace").then((m) => ({ default: m.StrategiesWorkspace })),
);
const StrategyPipelineWorkspace = lazy(() =>
  import("./components/StrategyPipelineWorkspace").then((m) => ({ default: m.StrategyPipelineWorkspace })),
);
const StrategyDetailModal = lazy(() =>
  import("./components/StrategyDetailModal").then((m) => ({ default: m.StrategyDetailModal })),
);
const PortfolioDetailModal = lazy(() =>
  import("./components/PortfolioDetailModal").then((m) => ({ default: m.PortfolioDetailModal })),
);
const SystemWorkspace = lazy(() =>
  import("./components/SystemWorkspace").then((m) => ({ default: m.SystemWorkspace })),
);
const CommandPalette = lazy(() =>
  import("./components/CommandPalette").then((m) => ({ default: m.CommandPalette })),
);

export {
  FETCH_TIMEOUT_MS,
  WORKER_STALE_AFTER_S,
  fmtBeta,
  fmtBps,
  fmtCostUsd,
  fmtPct,
  fmtPriceUsd,
  fmtPx,
  fmtSignedUsd,
  fmtUsd,
  fx,
  parseUtcTs,
  settlementDisplayTStat,
  settlementEffectiveTStat,
  signCls,
  workerLiveness,
} from "./helpers";

export type { WorkspaceId } from "./types";

const SIDEBAR_COLLAPSED_KEY = "hl_desk_sidebar_collapsed";
const CHANGELOG_SEEN_KEY = "hl_desk_last_seen_changelog_id";

/** True when two `/build-info.json` payloads describe the same frontend build (field-by-field). */
export function sameBuildInfo(a: BuildInfo | null, b: BuildInfo | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  const ka = Object.keys(a) as Array<keyof BuildInfo>;
  const kb = Object.keys(b) as Array<keyof BuildInfo>;
  return ka.length === kb.length && ka.every((k) => a[k] === b[k]);
}

function detectHasUnseenChangelog(): boolean {
  if (!LATEST_CHANGELOG_ID) return false;
  try {
    return window.localStorage.getItem(CHANGELOG_SEEN_KEY) !== LATEST_CHANGELOG_ID;
  } catch {
    return true;
  }
}

function detectInitialSidebarCollapsed(): boolean {
  try {
    return window.localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1";
  } catch {
    return false;
  }
}

interface NavItemDef {
  id: WorkspaceId;
  icon: React.ReactNode;
  en: string;
  ru: string;
  badge?: string;
  defaultSub?: string;
}

interface NavGroupDef {
  key: string;
  en: string;
  ru: string;
  quiet?: boolean;
  items: NavItemDef[];
}

const NAV_GROUPS: NavGroupDef[] = [
  {
    key: "overview",
    en: "",
    ru: "",
    items: [{ id: "home", icon: <HouseIcon size={18} />, en: "Overview", ru: "Главная" }],
  },
  {
    key: "portfolio",
    en: "Portfolio",
    ru: "Портфель",
    items: [
      { id: "portfolio", icon: <RadioButtonIcon size={18} />, en: "Autopilot Fund", ru: "Автопилот-фонд", defaultSub: "summary" },
      { id: "portfolios", icon: <ChartBarIcon size={18} />, en: "Compare portfolios", ru: "Сравнение портфелей" },
      { id: "ai_arena", icon: <RobotIcon size={18} />, en: "AI Arena", ru: "AI Арена" },
      { id: "wallet", icon: <WalletIcon size={18} />, en: "My Wallet", ru: "Мой кошелёк" },
    ],
  },
  {
    key: "markets",
    en: "Markets",
    ru: "Рынок",
    items: [{ id: "radar", icon: <PulseIcon size={18} />, en: "Market Radar", ru: "Сканер рынка", defaultSub: "spreads" }],
  },
  {
    key: "strategies",
    en: "Strategies",
    ru: "Стратегии",
    items: [
      { id: "strategies", icon: <SquaresFourIcon size={18} />, en: "Strategy Catalog", ru: "Каталог стратегий", defaultSub: "showcase" },
      { id: "pipeline", icon: <FlowArrowIcon size={18} />, en: "Strategy Pipeline", ru: "Конвейер стратегий" },
      { id: "analytics", icon: <WarningIcon size={18} />, en: "Performance & Risk", ru: "Доходность и риски" },
      { id: "lab", icon: <FlaskIcon size={18} />, en: "Testnet & R&D", ru: "Полигон и R&D", defaultSub: "execution" },
    ],
  },
  {
    key: "ops",
    en: "Tools",
    ru: "Инструменты",
    quiet: true,
    items: [
      { id: "wiki", icon: <BookOpenIcon size={18} />, en: "How It Works", ru: "Как всё работает" },
      { id: "changelog", icon: <SparkleIcon size={18} />, en: "What's New", ru: "Что нового" },
      { id: "activity", icon: <FileTextIcon size={18} />, en: "Activity Log", ru: "Лог работы" },
      { id: "api", icon: <CodeIcon size={18} />, en: "Read-Only API", ru: "API и токены" },
      { id: "system", icon: <GearIcon size={18} />, en: "System", ru: "Система" },
    ],
  },
];

type SimpleNavItem = { id: WorkspaceId; sub?: string; icon: React.ReactNode; en: string; ru: string };

/** Simple mode (client portal) navigation: a short, plain-language list; everything else lives in PRO. */
const SIMPLE_NAV: SimpleNavItem[] = [
  { id: "home", icon: <HouseIcon size={18} />, en: "Home", ru: "Главная" },
  { id: "portfolio", sub: "summary", icon: <BriefcaseIcon size={18} />, en: "My investments", ru: "Мои инвестиции" },
  { id: "analytics", icon: <ChartLineUpIcon size={18} />, en: "Returns", ru: "Доходность" },
  { id: "wallet", icon: <WalletIcon size={18} />, en: "Wallet", ru: "Кошелёк" },
  { id: "portfolio", sub: "pnl", icon: <ClockCounterClockwiseIcon size={18} />, en: "Trade history", ru: "История операций" },
];

/** Every other desk section stays one click away under "More", with its usual name. */
const SIMPLE_MORE_NAV: SimpleNavItem[] = NAV_GROUPS.flatMap((group) => group.items)
  .filter((item) => !SIMPLE_NAV.some((main) => main.id === item.id))
  .map((item) => ({ id: item.id, sub: item.defaultSub, icon: item.icon, en: item.en, ru: item.ru }));

const ROUTE_TITLES: Record<WorkspaceId, { en: string; ru: string; groupEn?: string; groupRu?: string }> = {
  home: { en: "Overview", ru: "Главная" },
  portfolio: { en: "Autopilot Fund", ru: "Автопилот-фонд", groupEn: "Portfolio", groupRu: "Портфель" },
  portfolios: { en: "Compare portfolios", ru: "Сравнение портфелей", groupEn: "Portfolio", groupRu: "Портфель" },
  ai_arena: { en: "AI Arena", ru: "AI Арена", groupEn: "Portfolio", groupRu: "Портфель" },
  wallet: { en: "My Wallet", ru: "Мой кошелёк", groupEn: "Portfolio", groupRu: "Портфель" },
  radar: { en: "Market Radar", ru: "Сканер рынка", groupEn: "Markets", groupRu: "Рынок" },
  strategies: { en: "Strategy Catalog", ru: "Каталог стратегий", groupEn: "Strategies", groupRu: "Стратегии" },
  pipeline: { en: "Strategy Pipeline", ru: "Конвейер стратегий", groupEn: "Strategies", groupRu: "Стратегии" },
  analytics: { en: "Performance & Risk", ru: "Доходность и риски", groupEn: "Strategies", groupRu: "Стратегии" },
  lab: { en: "Testnet & R&D", ru: "Полигон и R&D", groupEn: "Strategies", groupRu: "Стратегии" },
  wiki: { en: "How It Works", ru: "Как всё работает", groupEn: "Tools", groupRu: "Инструменты" },
  changelog: { en: "What's New", ru: "Что нового", groupEn: "Tools", groupRu: "Инструменты" },
  activity: { en: "Activity Log", ru: "Лог работы", groupEn: "Tools", groupRu: "Инструменты" },
  api: { en: "Read-Only API", ru: "API и токены", groupEn: "Tools", groupRu: "Инструменты" },
  system: { en: "System", ru: "Система", groupEn: "Tools", groupRu: "Инструменты" },
};

function formatCompactUpdatedUtc(ts: string | null | undefined): string {
  if (!ts) return "";
  const m = ts.match(/(\d{2}:\d{2})(?::\d{2})?\s*(?:Z|UTC)?/i);
  return m ? `${m[1]} UTC` : ts;
}

function shortWallet(addr: string | null | undefined): string {
  if (!addr) return "";
  return addr.length >= 12 ? `${addr.slice(0, 6)}...${addr.slice(-4)}` : addr;
}

export default function App() {
  return (
    <LangProvider>
      <WalletSessionProvider>
        <Desk />
      </WalletSessionProvider>
    </LangProvider>
  );
}

function Desk() {
  const { lang, t, g } = useLang();
  const [route, setRoute] = useState<DeskRoute>(readCurrentRoute);
  const [mobileNavOpen, setMobileNavOpen] = useState<boolean>(false);
  const [sidebarCollapsed, setSidebarCollapsedState] = useState<boolean>(detectInitialSidebarCollapsed);
  const [hasUnseenChangelog, setHasUnseenChangelog] = useState<boolean>(detectHasUnseenChangelog);
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [quickStrategyId, setQuickStrategyId] = useState<string | null>(null);
  const [quickPortfolioId, setQuickPortfolioId] = useState<string | null>(null);
  const [pendingDealKey, setPendingDealKey] = useState<string | null>(null);
  const [uiMode, setUiModeState] = useState<UiMode>(detectInitialUiMode);
  // One shared MetaMask SIWE session (HttpOnly cookie, 14d TTL): the provider restores it on page load so the
  // header wallet pill and every workspace see the signed-in wallet without re-signing.
  const { session: walletSession } = useWalletSession();

  const [data, setData] = useState<OverviewPayload | null>(null);
  // Which `/api/v1/overview` slice `data` holds: Home fetches a `?include=` subset, every other workspace the full doc.
  const [dataScope, setDataScope] = useState<OverviewScope | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsPayload | null>(null);
  const [analyticsError, setAnalyticsError] = useState<string | null>(null);
  const [feBuild, setFeBuild] = useState<BuildInfo | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshSec, setRefreshSec] = useState<number>(60);

  const reqSeqRef = useRef<number>(0);
  const abortRef = useRef<AbortController | null>(null);
  const langRef = useRef(lang);
  langRef.current = lang;
  // In-memory ETag + body refs so polling sends If-None-Match and reuses cached JSON on HTTP 304
  // without persisting API responses to browser HTTP cache (preserves Cache-Control: no-store).
  // Kept per overview scope: the Home subset and the full doc have different ETags and bodies.
  const overviewCacheRef = useRef<Record<OverviewScope, { etag: string; body: OverviewPayload } | null>>({
    home: null,
    pipeline: null,
    full: null,
  });
  const analyticsEtagRef = useRef<string | null>(null);
  const analyticsBodyRef = useRef<AnalyticsPayload | null>(null);

  const workspace = route.workspace;
  const overviewScope = overviewScopeFor(workspace);
  const needAnalytics = workspaceNeedsAnalytics(workspace);
  // Read by the stable `loadAll` (polling, refresh button, visibility) so it always fetches what the current
  // workspace needs: `/api/v1/analytics` only for workspaces that render it.
  const overviewScopeRef = useRef(overviewScope);
  overviewScopeRef.current = overviewScope;
  const needAnalyticsRef = useRef(needAnalytics);
  needAnalyticsRef.current = needAnalytics;

  const navigate = useCallback((ws: WorkspaceId, sub?: string) => {
    const next: DeskRoute = { workspace: ws, sub };
    setRoute(next);
    setMobileNavOpen(false);
    pushRoutePath(next);
  }, []);

  /** The quick card of a strategy. Reserves have no card in the API: their own page opens instead. */
  const openStrategy = useCallback((id: string) => {
    const meta = getStrategyGuideMeta(id);
    if (!meta || meta.hasDetailModal) return setQuickStrategyId(id);
    setQuickPortfolioId(null);
    navigate("strategies", `${STRATEGY_SUB_PREFIX}${meta.id}`);
  }, [navigate]);

  useEffect(() => {
    const onPopState = () => {
      setRoute(readCurrentRoute());
      setMobileNavOpen(false);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setQuickStrategyId(null);
        setQuickPortfolioId(null);
        setMobileNavOpen(false);
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const setUiMode = useCallback((next: UiMode) => {
    setUiModeState(next);
    try {
      window.localStorage.setItem(UI_MODE_STORAGE_KEY, next);
    } catch {
      // Non-persistent preference is fine
    }
  }, []);

  const toggleSidebarCollapsed = useCallback(() => {
    setSidebarCollapsedState((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(SIDEBAR_COLLAPSED_KEY, next ? "1" : "0");
      } catch {
        // Non-persistent preference is fine
      }
      return next;
    });
  }, []);

  const loadAll = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const { signal } = controller;
    const seq = ++reqSeqRef.current;
    let timedOut = false;
    const timeoutId = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, FETCH_TIMEOUT_MS);

    const scope = overviewScopeRef.current;
    const wantAnalytics = needAnalyticsRef.current;
    const ovUrl = overviewUrl(scope);
    const ovCached = overviewCacheRef.current[scope];
    const ovFetchInit: ApiRequestInit = { signal };
    if (ovCached) {
      ovFetchInit.headers = { "If-None-Match": ovCached.etag };
    }
    const anFetchInit: ApiRequestInit = { signal };
    if (analyticsEtagRef.current && analyticsBodyRef.current) {
      anFetchInit.headers = { "If-None-Match": analyticsEtagRef.current };
    }

    const earlyOv = !ovCached ? consumeEarlyOverviewFetch(signal, ovUrl) : null;
    const ovPromise = (earlyOv ?? apiFetch(ovUrl, ovFetchInit))
      .then(async (ovRes) => {
        if (seq !== reqSeqRef.current || signal.aborted) return;
        let ovJson: OverviewPayload;
        if (ovRes.status === 304 && ovCached) {
          const nextTag = ovRes.headers?.get?.("etag");
          if (nextTag) overviewCacheRef.current[scope] = { etag: nextTag, body: ovCached.body };
          ovJson = ovCached.body;
        } else {
          if (!ovRes.ok) {
            throw new Error(
              langRef.current === "ru"
                ? `Бэкенд /api/v1/overview вернул HTTP ${ovRes.status}`
                : `Backend /api/v1/overview returned HTTP ${ovRes.status}`,
            );
          }
          ovJson = (await ovRes.json()) as OverviewPayload;
          const nextTag = ovRes.headers?.get?.("etag");
          if (nextTag) {
            overviewCacheRef.current[scope] = { etag: nextTag, body: ovJson };
          }
        }
        if (seq !== reqSeqRef.current || signal.aborted) return;
        setData(ovJson);
        setDataScope(scope);
        setError(null);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (timedOut && seq === reqSeqRef.current) {
          setError(
            langRef.current === "ru"
              ? `Превышено время ожидания ответа (${FETCH_TIMEOUT_MS / 1000} с)`
              : `Request timed out after ${FETCH_TIMEOUT_MS / 1000} s`,
          );
          setLoading(false);
          return;
        }
        if (signal.aborted || (err instanceof DOMException && err.name === "AbortError") || seq !== reqSeqRef.current) {
          return;
        }
        setError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });

    const fePromise = apiFetch("/build-info.json", { signal })
      .then(async (feRes) => {
        if (!feRes || !feRes.ok || seq !== reqSeqRef.current || signal.aborted) return;
        const feJson = (await feRes.json()) as BuildInfo;
        // Keep the previous object when the build is unchanged: on 304 poll cycles this is the only state
        // update left, and a fresh-but-identical object would re-render the whole desk every minute.
        if (seq === reqSeqRef.current && !signal.aborted) {
          setFeBuild((prev) => (sameBuildInfo(prev, feJson) ? prev : feJson));
        }
      })
      .catch(() => {
        // non-fatal
      });

    const fetchAnalytics = () =>
      apiFetch("/api/v1/analytics", anFetchInit)
        .then(async (res) => {
          if (res.status === 304 && analyticsBodyRef.current) {
            const nextTag = res.headers?.get?.("etag");
            if (nextTag) analyticsEtagRef.current = nextTag;
            return { ok: true as const, body: analyticsBodyRef.current };
          }
          if (!res.ok) {
            return {
              ok: false as const,
              msg:
                langRef.current === "ru"
                  ? `Бэкенд /api/v1/analytics вернул HTTP ${res.status}`
                  : `Backend /api/v1/analytics returned HTTP ${res.status}`,
            };
          }
          const parsedAn = (await res.json()) as AnalyticsPayload;
          const nextTag = res.headers?.get?.("etag");
          if (nextTag) {
            analyticsEtagRef.current = nextTag;
            analyticsBodyRef.current = parsedAn;
          }
          return { ok: true as const, body: parsedAn };
        })
        .catch((e: unknown) => {
          if (timedOut) {
            return {
              ok: false as const,
              msg:
                langRef.current === "ru"
                  ? `Превышено время ожидания ответа (${FETCH_TIMEOUT_MS / 1000} с)`
                  : `Request timed out after ${FETCH_TIMEOUT_MS / 1000} s`,
            };
          }
          if (signal.aborted || (e instanceof DOMException && e.name === "AbortError")) {
            return { ok: false as const, aborted: true as const, msg: "" };
          }
          return {
            ok: false as const,
            msg: e instanceof Error ? e.message : String(e),
          };
        })
        .then((anOutcome) => {
          if (seq !== reqSeqRef.current || (signal.aborted && !timedOut)) return;
          if (anOutcome.ok) {
            setAnalytics(anOutcome.body);
            setAnalyticsError(null);
          } else if (!("aborted" in anOutcome && anOutcome.aborted)) {
            setAnalyticsError(anOutcome.msg);
          }
        });

    // Workspaces that never render analytics skip the heavy `/api/v1/analytics` request entirely; the last
    // payload stays in state and is refreshed as soon as an analytics workspace is opened (see effect below).
    const anPromise = wantAnalytics ? fetchAnalytics() : Promise.resolve();

    try {
      await Promise.allSettled([ovPromise, fePromise, anPromise]);
    } finally {
      window.clearTimeout(timeoutId);
      if ((timedOut || !signal.aborted) && seq === reqSeqRef.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadAll();
    return () => {
      abortRef.current?.abort();
    };
  }, [loadAll]);

  useEffect(() => {
    if (refreshSec <= 0) return;
    return startVisiblePolling(() => void loadAll(), refreshSec * 1000, { refreshOnVisible: true });
  }, [refreshSec, loadAll]);

  // Navigating to a workspace that needs more than the last load fetched (full overview after Home, or
  // analytics after a non-analytics workspace) refreshes immediately instead of waiting for the next poll.
  const prevNeedsRef = useRef({ scope: overviewScope, analytics: needAnalytics });
  useEffect(() => {
    const prev = prevNeedsRef.current;
    prevNeedsRef.current = { scope: overviewScope, analytics: needAnalytics };
    const grew = (prev.scope !== overviewScope && prev.scope !== "full") || (needAnalytics && !prev.analytics);
    if (grew) void loadAll();
  }, [overviewScope, needAnalytics, loadAll]);

  // A full snapshot covers all routes. Partial payloads are only valid for the requesting route.
  const viewData = overviewScope === dataScope || dataScope === "full" ? data : null;
  const awaitingFullOverview = data !== null && viewData === null && !error;

  const beSha = data?.build_info?.sha ?? "dev";
  const feSha = feBuild?.sha ?? "dev";
  const shaAligned = (feSha === "dev" && beSha === "dev") || (feSha !== "dev" && beSha === feSha);
  const anyAlert = Boolean(data?.onchain_events?.any_alert);
  const regimeKnown = data !== null && error === null;
  const proMode = uiMode === "pro";
  const overview = !proMode && ["home", "portfolio", "strategies", "radar", "analytics", "wallet"].includes(workspace);

  // After a failed refresh `data` is an old snapshot: its heartbeat is only fresh relative to itself.
  const workerState =
    data === null || error !== null
      ? "unknown"
      : data.worker_status
        ? workerLiveness(data.worker_status.heartbeat_utc ?? null, data.generated_at_utc)
        : "external";
  const systemStatus =
    workerState === "stale"
      ? { color: "var(--amber)", text: t("Worker Stale", "Воркер устарел") }
      : workerState !== "unknown"
        ? { color: "var(--green)", text: overview ? t("System running smoothly", "Система работает стабильно") : t("System Online", "Система в норме") }
        : error !== null
          ? { color: "var(--amber)", text: t("API is not responding", "API не отвечает") }
          : { color: "var(--muted)", text: t("Loading status", "Загрузка статуса") };

  const currentMeta = ROUTE_TITLES[workspace] ?? ROUTE_TITLES.home;

  const fundSub: FundSubView =
    route.sub === "payback" ? "payback" : route.sub === "pnl" ? "pnl" : "summary";
  const marketSub: MarketSubView =
    route.sub === "yield" || route.sub === "signals" ? route.sub : "spreads";
  const strategyId = strategyPageId(route);
  const strategyGuide = strategyId ? getStrategyGuide(strategyId) : undefined;
  const strategyName = strategyId
    ? (strategyGuide
        ? (lang === "ru" ? strategyGuide.title.ru : strategyGuide.title.en).replace(/\s*\([^)]*\)\s*/g, "").trim()
        : strategyId)
    : null;
  const portfolioId = portfolioPageId(route);
  const pageCrumb =
    strategyName ?? (portfolioId === "autopilot" ? (lang === "ru" ? ROUTE_TITLES.portfolio.ru : ROUTE_TITLES.portfolio.en) : portfolioId);
  const catalogSub: StrategiesCatalogSubView =
    route.sub === "guide" || route.sub === "table" ? route.sub : "showcase";
  const labSub: LabSubView = route.sub === "lab" ? "lab" : "execution";

  useEffect(() => {
    if (workspace !== "changelog" || !LATEST_CHANGELOG_ID) return;
    setHasUnseenChangelog(false);
    try {
      window.localStorage.setItem(CHANGELOG_SEEN_KEY, LATEST_CHANGELOG_ID);
    } catch {
      // Non-persistent preference is fine
    }
  }, [workspace]);

  const bypassLoadingGate =
    workspace === "wallet" ||
    workspace === "portfolios" ||
    workspace === "ai_arena" ||
    workspace === "radar" ||
    workspace === "api" ||
    workspace === "activity" ||
    workspace === "wiki" ||
    workspace === "changelog";

  const moreButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!overview || !mobileNavOpen) return;
    const trigger = moreButton.current;
    document.querySelector<HTMLButtonElement>("#desk-menu .sidebar-close-btn")?.focus();
    const close = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMobileNavOpen(false);
    };
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("keydown", close);
      trigger?.focus();
    };
  }, [overview, mobileNavOpen]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(max-width: 960px)");
    const onChange = () => setMobileNavOpen(false);
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    mq.addListener(onChange);
    return () => mq.removeListener(onChange);
  }, []);

  const modeToggle = UI_FEATURES.simpleMode && (
    <div className="segmented" role="group" aria-label={t("Interface detail mode", "Режим детализации")}>
      <button
        type="button"
        className={`btn btn-sm ${uiMode === "simple" ? "tab-active" : ""}`}
        aria-pressed={uiMode === "simple"}
        onClick={() => setUiMode("simple")}
      >
        {t("Simple", "Простой")}
      </button>
      <button
        type="button"
        className={`btn btn-sm ${uiMode === "pro" ? "tab-active" : ""}`}
        aria-pressed={uiMode === "pro"}
        onClick={() => { setMobileNavOpen(false); setUiMode("pro"); }}
      >
        PRO
      </button>
      </div>
  );

  const cmdkButton = (
    <button
      type="button"
      className="btn btn-sm cmdk-trigger"
      data-testid="cmdk-trigger"
      aria-label={t("Quick search (Cmd+K)", "Быстрый поиск (Cmd+K)")}
      title={t("Quick search (Cmd+K)", "Быстрый поиск (Cmd+K)")}
      onClick={() => { setMobileNavOpen(false); setPaletteOpen(true); }}
    >
      <span aria-hidden="true">🔍</span>
      <kbd className="cmdk-kbd">⌘K</kbd>
    </button>
  );
  // One header for both modes: identical controls in identical order so switching Simple/PRO never shifts them.
  const alertsPill = (
  <Tip
    text={g("pillAlerts").tip}
    className={`pill ${anyAlert ? "pill-warn" : regimeKnown ? "pill-ok pill-quiet-ok" : "pill-info"}`}
  >
    <button
      type="button"
      className="pill-inner-btn"
      onClick={() => navigate("radar", "signals")}
    >
      {anyAlert
        ? t("⚡ On-Chain Alerts Active", "⚡ Активны on-chain алерты")
        : regimeKnown
          ? t("● Calm Regime", "● Спокойный режим")
          : t("Regime: no data", "Режим: нет данных")}
    </button>
  </Tip>
  );

  return (
    <div className={overview ? "desk-layout overview" : "desk-layout"}>
      {mobileNavOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={() => setMobileNavOpen(false)}
        />
      )}

      {/* Left Sidebar Navigation */}
      <aside
        id="desk-menu"
        className={`desk-sidebar ${mobileNavOpen ? "desk-sidebar-open" : ""} ${sidebarCollapsed && !overview ? "desk-sidebar-collapsed" : ""}`}
        aria-label={t("Sidebar", "Боковое меню")}
      >
        <div className="sidebar-brand">
          <button
            type="button"
            className="sidebar-brand-btn"
            onClick={() => navigate("home")}
            title="Hyperliquid Quant DeFi · Live Desk"
          >
            <h1 className="sidebar-brand-title">
              Hyperliquid Quant DeFi<span className="sidebar-brand-suffix"> · Live Desk</span>
            </h1>
            <span className="sidebar-brand-sub">{overview ? t("Client portal", "Личный кабинет") : "Live Desk"}</span>
            <span className="sidebar-brand-mini mono" aria-hidden="true">
              HL
            </span>
          </button>
          <div className="sidebar-brand-meta">
            <button
              type="button"
              className="sidebar-status-btn"
              onClick={() => navigate("system")}
              style={{ color: systemStatus.color }}
              data-state={workerState}
              title={systemStatus.text}
            >
              ● {systemStatus.text}
            </button>
            <button
              type="button"
              className="btn btn-sm sidebar-collapse-btn"
              data-testid="sidebar-collapse-btn"
              aria-label={sidebarCollapsed ? t("Expand sidebar", "Развернуть меню") : t("Collapse sidebar", "Свернуть меню")}
              aria-pressed={sidebarCollapsed}
              title={sidebarCollapsed ? t("Expand sidebar", "Развернуть меню") : t("Collapse sidebar", "Свернуть меню")}
              onClick={toggleSidebarCollapsed}
            >
              {sidebarCollapsed ? "»" : "«"}
            </button>
            <button
              type="button"
              className="btn btn-sm sidebar-close-btn"
              aria-label={t("Close menu", "Закрыть меню")}
              onClick={() => setMobileNavOpen(false)}
            >
              ✕
            </button>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label={t("Dashboard sections", "Разделы дашборда")}>
          {overview ? (
            <>
              {[SIMPLE_NAV, SIMPLE_MORE_NAV].map((items, groupIdx) => (
                <div key={groupIdx} className={`sidebar-group ${groupIdx ? "sidebar-group-quiet" : ""}`}>
                  {groupIdx > 0 && <div className="sidebar-group-title">{t("More", "Ещё")}</div>}
                  {items.map((item) => {
                    const isActive =
                      workspace === item.id &&
                      (item.id !== "portfolio" || (item.sub === "pnl") === (fundSub === "pnl"));
                    return (
                      <button
                        key={`${item.id}-${item.sub ?? ""}`}
                        type="button"
                        aria-current={isActive ? "page" : undefined}
                        className={`sidebar-item ${isActive ? "sidebar-item-active" : ""}`}
                        onClick={() => navigate(item.id, item.sub)}
                      >
                        <span className="sidebar-item-label">
                          <span className="sidebar-item-icon" aria-hidden="true">{item.icon}</span>
                          <span className="sidebar-item-text">{lang === "ru" ? item.ru : item.en}</span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              ))}
            </>
          ) : NAV_GROUPS.map((group) => (
            <div
              key={group.key}
              className={`sidebar-group ${group.quiet ? "sidebar-group-quiet" : ""}`}
            >
              {(group.en || group.ru) && (
                <div className="sidebar-group-title">{lang === "ru" ? group.ru : group.en}</div>
              )}
              {group.items.map((item) => {
                const isActive = workspace === item.id;
                const badgeText =
                  item.id === "wallet" && walletSession?.authenticated
                    ? "Real"
                    : item.id === "radar" && anyAlert
                      ? "⚡"
                      : item.id === "changelog" && hasUnseenChangelog
                        ? "NEW"
                        : item.badge;
                const itemLabel = lang === "ru" ? item.ru : item.en;
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-current={isActive ? "page" : undefined}
                    title={sidebarCollapsed ? itemLabel : undefined}
                    className={`sidebar-item ${isActive ? "sidebar-item-active" : ""}`}
                    onClick={() => navigate(item.id, item.defaultSub)}
                  >
                    <span className="sidebar-item-label">
                      <span className="sidebar-item-icon" aria-hidden="true">
                        {item.icon}
                      </span>
                      <span className="sidebar-item-text">{itemLabel}</span>
                    </span>
                    {badgeText && (
                      <span
                        className={`sidebar-badge ${
                          item.id === "lab" || (item.id === "radar" && anyAlert)
                            ? "sidebar-badge-warn"
                            : item.id === "wallet"
                              ? "sidebar-badge-ok"
                              : item.id === "changelog"
                                ? "sidebar-badge-new"
                                : ""
                        }`}
                      >
                        {badgeText}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>
        <button type="button" className="sidebar-client" onClick={() => navigate("wallet")}>
          <span className="sidebar-client-avatar" aria-hidden="true"><UserIcon size={18} /></span>
          <span className="sidebar-client-text">
            <small>{t("Client", "Клиент")}</small>
            <b>
              {walletSession?.authenticated && walletSession.address
                ? shortWallet(walletSession.address)
                : t("Wallet not connected", "Кошелёк не подключён")}
            </b>
          </span>
        </button>
      </aside>

      {/* Main Content Area */}
      <div className="desk-main" inert={overview && mobileNavOpen}>
        <header className="topbar desk-topbar">
          <div className="topbar-left">
            <button
              ref={moreButton}
              type="button"
              aria-controls="desk-menu"
              className="btn btn-sm mobile-menu-btn"
              aria-label={t("Open navigation menu", "Открыть меню навигации")}
              aria-expanded={mobileNavOpen}
              onClick={() => setMobileNavOpen((v) => !v)}
            >
              ☰
            </button>
            <div className="topbar-breadcrumb">
              {workspace === "home" ? (
                <strong>{lang === "ru" ? ROUTE_TITLES.home.ru : ROUTE_TITLES.home.en}</strong>
              ) : (
                <button type="button" className="topbar-crumb-home" onClick={() => navigate("home")}>
                  {lang === "ru" ? ROUTE_TITLES.home.ru : ROUTE_TITLES.home.en}
                </button>
              )}
              {workspace !== "home" &&
                (pageCrumb
                  ? [lang === "ru" ? currentMeta.ru : currentMeta.en, pageCrumb]
                  : [lang === "ru" ? currentMeta.groupRu : currentMeta.groupEn, lang === "ru" ? currentMeta.ru : currentMeta.en])
                  .filter(Boolean)
                  .map((crumb, idx, all) => (
                    <span key={crumb} className={`topbar-crumb${idx === all.length - 1 ? " is-page" : ""}`}>
                      <span aria-hidden="true">•</span> {crumb}
                    </span>
                  ))}
              <span className="topbar-crumb">
                <span aria-hidden="true">•</span>{" "}
                {data ? (
                  <><span className="sr-only">{t("Updated:", "Обновлено:")} </span>{formatCompactUpdatedUtc(data.generated_at_utc)}</>
                ) : t("Connecting…", "Подключение…")}
              </span>
            </div>
          </div>

          <div className="controls topbar-controls-clean">
            {modeToggle}
            <LangToggle />
            {alertsPill}
            <Tip
              text={`${g("pillSha").tip} (FE ${feSha} / BE ${beSha})`}
              className={`pill ${shaAligned ? "pill-info pill-quiet-sha" : "pill-warn"}`}
            >
              FE {shortSha(feSha)} · BE {shortSha(beSha)}
            </Tip>
            {cmdkButton}
            <button
              type="button"
              className="btn btn-sm btn-icon-compact"
              aria-label={t("Refresh", "Обновить")}
              title={t("Refresh", "Обновить")}
              onClick={() => void loadAll()}
            >
              ↻
            </button>

            <NotificationCenter
              data={data}
              analyticsError={analyticsError}
              feBuild={feBuild}
              shaAligned={shaAligned}
              workerState={workerState}
              overviewError={error}
              onNavigate={(ws) => navigate(ws)}
            />
          </div>
        </header>

        <main className="desk-content">
          {isHardCircuitBreakerHalt(data?.circuit_breaker) && data?.circuit_breaker && (
            <div className="error-box" role="alert">
              <strong>
                {t(
                  `Global Circuit Breaker (${data.circuit_breaker.severity.toUpperCase()}):`,
                  `Глобальный стоп-кран (${data.circuit_breaker.severity.toUpperCase()}):`,
                )}
              </strong>{" "}
              {breakerScope(data.circuit_breaker)[lang]}{" "}
              {t("Testnet stays halted until manual operator acknowledgment.", "Testnet стоит до ручного сброса оператором.")}{" "}
              {formatCircuitBreakerReasons(data.circuit_breaker.reasons)}
            </div>
          )}

          {error && (
            <div className="error-box" role="alert">
              <strong>{t("Backend unreachable:", "Бэкенд недоступен:")}</strong> {error}
            </div>
          )}

          {((loading && !data) || awaitingFullOverview) && !bypassLoadingGate ? (
            <div className="boot-skeleton" role="status" aria-live="polite" data-testid="boot-skeleton">
              <div className="boot-skeleton-bar muted">
                <span className="boot-skeleton-dot" aria-hidden="true" />
                {t("Loading Hyperliquid live desk telemetry...", "Загрузка телеметрии Hyperliquid live desk...")}
              </div>
              <div className="boot-skeleton-kpis" aria-hidden="true">
                <div className="card boot-skel-card">
                  <div className="boot-skel-line short" />
                  <div className="boot-skel-line big" />
                  <div className="boot-skel-line mid" />
                </div>
                <div className="card boot-skel-card">
                  <div className="boot-skel-line short" />
                  <div className="boot-skel-line big" />
                  <div className="boot-skel-line mid" />
                </div>
                <div className="card boot-skel-card">
                  <div className="boot-skel-line short" />
                  <div className="boot-skel-line big" />
                  <div className="boot-skel-line mid" />
                </div>
                <div className="card boot-skel-card">
                  <div className="boot-skel-line short" />
                  <div className="boot-skel-line big" />
                  <div className="boot-skel-line mid" />
                </div>
              </div>
              <div className="card boot-skel-panel" aria-hidden="true">
                <div className="boot-skel-line mid" />
                <div className="boot-skel-chart" />
              </div>
            </div>
          ) : (
            // Scoped guard: a crash (or a chunk missing after a deploy) in one workspace keeps the sidebar and
            // topbar alive; navigating elsewhere clears it.
            <ErrorBoundary
              scope="section"
              lang={lang}
              resetKeys={[route.workspace, route.sub]}
              onHome={() => navigate("home")}
            >
              <Suspense fallback={<div className="card muted">{t("Loading section...", "Загрузка раздела...")}</div>}>
                {workspace === "home" && (
                  <HomeWorkspace
                    data={data}
                    analytics={analytics}
                    proMode={proMode}
                    walletSession={walletSession}
                    onNavigate={navigate}
                    onOpenStrategy={openStrategy}
                    onOpenPortfolio={(id) => (isFundPortfolioId(id) ? setQuickPortfolioId(id) : openStrategy(id))}
                  />
                )}

                {workspace === "wallet" && (
                  <div className="stack" data-testid="wallet-workspace">
                    <section className="card" style={{ padding: "12px 16px" }}>
                      <div
                        style={{
                          display: "flex",
                          flexWrap: "wrap",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 12,
                        }}
                      >
                        <div>
                          <h2 className="section-title">
                            {t("My Hyperliquid Wallet (Read-Only SIWE)", "Мой кошелёк Hyperliquid (Только чтение SIWE)")}
                          </h2>
                          <div className="section-sub">
                            {t(
                              "Your personal Mainnet / Testnet account — separate from the $250k demo fund",
                              "Ваш личный счёт Mainnet / Testnet — полностью отделён от демо-фонда $250k",
                            )}
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => navigate("portfolio", "summary")}
                        >
                          {t("🧪 Autopilot Fund ($250k) →", "🧪 Автопилот-фонд ($250k) →")}
                        </button>
                      </div>
                    </section>
                    <LiveAccountTab viewMode="wallet" proMode={proMode} />
                  </div>
                )}

                {workspace === "portfolio" && (
                  <PortfolioWorkspace
                    data={viewData}
                    analytics={analytics}
                    proMode={proMode}
                    accountScope="demo"
                    standaloneFundMode
                    demoSubTab={fundSub}
                    onDemoSubTabChange={(next) => navigate("portfolio", next)}
                    initialDealKey={pendingDealKey}
                    onInitialDealConsumed={() => setPendingDealKey(null)}
                    onAccountScopeChange={(next) => navigate(next === "real" ? "wallet" : "portfolio")}
                    onNavigateRadar={() => navigate("radar", "spreads")}
                    onNavigateStrategies={() => navigate("strategies", "showcase")}
                    onOpenStrategy={openStrategy}
                  />
                )}

                {workspace === "portfolios" && portfolioId && (
                  <PortfolioPage
                    portfolioId={portfolioId}
                    onBack={() => navigate("portfolios")}
                    onOpenStrategy={openStrategy}
                  />
                )}

                {workspace === "portfolios" && !portfolioId && (
                  <PortfoliosWorkspace
                    onOpenStrategy={openStrategy}
                    onOpenPortfolio={(id) => navigate("portfolios", `${PORTFOLIO_SUB_PREFIX}${id}`)}
                    onOpenArena={() => navigate("ai_arena")}
                  />
                )}

                {workspace === "ai_arena" && (
                  <AiArenaWorkspace
                    onOpenPortfolio={(id) => navigate("portfolios", `${PORTFOLIO_SUB_PREFIX}${id}`)}
                    onOpenCompare={() => navigate("portfolios")}
                  />
                )}

                {workspace === "radar" && (
                  <MarketRadarWorkspace
                    data={viewData}
                    proMode={proMode}
                    activeView={marketSub}
                    onViewChange={(next) => navigate("radar", next)}
                  />
                )}

                {workspace === "strategies" && strategyId && (
                  <StrategyPage
                    strategyId={strategyId}
                    data={viewData}
                    analytics={analytics}
                    onBack={() => navigate("strategies", "showcase")}
                    onNavigateFund={() => navigate("portfolio", "summary")}
                  />
                )}

                {workspace === "strategies" && !strategyId && (
                  <StrategiesWorkspace
                    data={viewData}
                    analytics={analytics}
                    analyticsError={analyticsError}
                    proMode={proMode}
                    section="catalog"
                    activeSubView={catalogSub}
                    onSubViewChange={(next) =>
                      navigate("strategies", next === "guide" || next === "table" ? next : "showcase")
                    }
                    onNavigateFund={() => navigate("portfolio", "summary")}
                    onOpenStrategyPage={(id) => navigate("strategies", `${STRATEGY_SUB_PREFIX}${id}`)}
                    onNavigateAnalytics={() => navigate("analytics")}
                    onNavigateLab={() => navigate("lab", "execution")}
                    onNavigatePipeline={() => navigate("pipeline")}
                  />
                )}

                {workspace === "pipeline" && (
                  <StrategyPipelineWorkspace
                    data={viewData}
                    proMode={proMode}
                    onNavigate={navigate}
                  />
                )}

                {workspace === "analytics" && (
                  <div className="stack" data-testid="analytics-workspace">
                    <AnalyticsRiskTab
                      simple={!proMode}
                      analytics={analytics}
                      overview={viewData}
                      analyticsError={analyticsError}
                    />
                  </div>
                )}

                {workspace === "lab" && (
                  <StrategiesWorkspace
                    data={viewData}
                    analytics={analytics}
                    analyticsError={analyticsError}
                    proMode={proMode}
                    section="lab"
                    activeSubView={labSub}
                    onSubViewChange={(next) =>
                      navigate("lab", next === "lab" ? "lab" : "execution")
                    }
                    onNavigatePipeline={() => navigate("pipeline")}
                  />
                )}

                {workspace === "wiki" && <FundWikiWorkspace data={data} onNavigate={navigate} />}

                {workspace === "changelog" && (
                  <ChangelogWorkspace data={viewData} feBuild={feBuild} onNavigate={navigate} />
                )}

                {workspace === "activity" && <ActivityWorkspace />}

                {workspace === "api" && (
                  <ApiWorkspace />
                )}

                {workspace === "system" && (
                  <SystemWorkspace
                    data={viewData}
                    feBuild={feBuild}
                    refreshSec={refreshSec}
                    onRefreshSecChange={setRefreshSec}
                    onManualRefresh={() => void loadAll()}
                  />
                )}
              </Suspense>
            </ErrorBoundary>
          )}
        </main>
      </div>

      {paletteOpen && (
        <ErrorBoundary scope="modal" lang={lang} onClose={() => setPaletteOpen(false)}>
          <Suspense fallback={null}>
            <CommandPalette
              open={paletteOpen}
              onClose={() => setPaletteOpen(false)}
              data={data}
              proMode={proMode}
              onTogglePro={UI_FEATURES.simpleMode ? () => setUiMode(proMode ? "simple" : "pro") : undefined}
              onRefresh={() => void loadAll()}
              onNavigate={navigate}
              onSelectDeal={(deal) => {
                setPendingDealKey(`${deal.strategy_id}|${deal.symbol}`);
                navigate("portfolio", "summary");
              }}
              onSelectStrategy={openStrategy}
            />
          </Suspense>
        </ErrorBoundary>
      )}

      {quickPortfolioId && (
        <ErrorBoundary scope="modal" lang={lang} resetKeys={[quickPortfolioId]} onClose={() => setQuickPortfolioId(null)}>
          <Suspense fallback={null}>
            <PortfolioDetailModal
              portfolioId={quickPortfolioId}
              covered={quickStrategyId !== null}
              onClose={() => setQuickPortfolioId(null)}
              onOpenPage={() => {
                setQuickPortfolioId(null);
                navigate("portfolios", `${PORTFOLIO_SUB_PREFIX}${quickPortfolioId}`);
              }}
              onOpenStrategy={openStrategy}
            />
          </Suspense>
        </ErrorBoundary>
      )}

      {quickStrategyId && (
        <ErrorBoundary
          scope="modal"
          lang={lang}
          resetKeys={[quickStrategyId]}
          onClose={() => setQuickStrategyId(null)}
        >
          <Suspense fallback={null}>
            <StrategyDetailModal
              strategyId={quickStrategyId}
              onClose={() => setQuickStrategyId(null)}
            />
          </Suspense>
        </ErrorBoundary>
      )}
    </div>
  );
}
