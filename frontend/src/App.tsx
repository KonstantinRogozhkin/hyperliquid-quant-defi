import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { LATEST_CHANGELOG_ID } from "./changelogMeta";
import { HomeWorkspace } from "./components/HomeWorkspace";
import {
  formatCircuitBreakerReasons,
  isHardCircuitBreakerHalt,
  NotificationCenter,
} from "./components/NotificationCenter";
import { Tip } from "./components/Tooltip";
import { consumeEarlyOverviewFetch } from "./earlyOverview";
import { FETCH_TIMEOUT_MS, shortSha, workerLiveness } from "./helpers";
import { LangProvider, LangToggle, useLang } from "./i18n";
import {
  pushRoutePath,
  readCurrentRoute,
  routeToPath,
  type DeskRoute,
  type FundSubView,
  type LabSubView,
  type MarketSubView,
  type StrategiesCatalogSubView,
} from "./routes";
import type { AnalyticsPayload, AuthSessionPayload, BuildInfo, OverviewPayload, WorkspaceId } from "./types";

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
const LiveAccountTab = lazy(() =>
  import("./components/LiveAccountTab").then((m) => ({ default: m.LiveAccountTab })),
);
const MarketRadarWorkspace = lazy(() =>
  import("./components/MarketRadarWorkspace").then((m) => ({ default: m.MarketRadarWorkspace })),
);
const PortfolioWorkspace = lazy(() =>
  import("./components/PortfolioWorkspace").then((m) => ({ default: m.PortfolioWorkspace })),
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
export type UiMode = "simple" | "pro";

const UI_MODE_STORAGE_KEY = "hl_desk_ui_mode";
const SIDEBAR_COLLAPSED_KEY = "hl_desk_sidebar_collapsed";
const CHANGELOG_SEEN_KEY = "hl_desk_last_seen_changelog_id";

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
  icon: string;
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
    items: [{ id: "home", icon: "🏠", en: "Overview", ru: "Главная" }],
  },
  {
    key: "portfolio",
    en: "Portfolio",
    ru: "Портфель",
    items: [
      { id: "portfolio", icon: "💼", en: "Autopilot Fund", ru: "Автопилот-фонд", badge: "$250k", defaultSub: "summary" },
      { id: "wallet", icon: "🦊", en: "My Wallet", ru: "Мой кошелёк" },
    ],
  },
  {
    key: "markets",
    en: "Markets",
    ru: "Рынок",
    items: [{ id: "radar", icon: "⚡", en: "Market Radar", ru: "Сканер рынка", defaultSub: "spreads" }],
  },
  {
    key: "strategies",
    en: "Strategies",
    ru: "Стратегии",
    items: [
      { id: "strategies", icon: "🤖", en: "Strategy Catalog", ru: "Каталог стратегий", defaultSub: "showcase" },
      { id: "pipeline", icon: "🧬", en: "Strategy Pipeline", ru: "Конвейер 0→Прод", badge: "0→15%" },
      { id: "analytics", icon: "📊", en: "Performance & Risk", ru: "Доходность и риски" },
      { id: "lab", icon: "🧪", en: "Testnet & R&D", ru: "Полигон и R&D", badge: "0%", defaultSub: "execution" },
    ],
  },
  {
    key: "ops",
    en: "Tools",
    ru: "Инструменты",
    quiet: true,
    items: [
      { id: "changelog", icon: "✨", en: "What's New", ru: "Что нового" },
      { id: "activity", icon: "📜", en: "Activity Log", ru: "Лог работы" },
      { id: "api", icon: "🔌", en: "Read-Only API", ru: "API и токены" },
      { id: "system", icon: "⚙️", en: "System", ru: "Система" },
    ],
  },
];

const ROUTE_TITLES: Record<WorkspaceId, { en: string; ru: string; groupEn?: string; groupRu?: string }> = {
  home: { en: "Overview", ru: "Главная" },
  portfolio: { en: "Autopilot Fund ($250k)", ru: "Автопилот-фонд ($250k)", groupEn: "Portfolio", groupRu: "Портфель" },
  wallet: { en: "My Wallet (MetaMask)", ru: "Мой кошелёк (MetaMask)", groupEn: "Portfolio", groupRu: "Портфель" },
  radar: { en: "Market Radar & Signals", ru: "Сканер рынка и сигналы", groupEn: "Markets", groupRu: "Рынок" },
  strategies: { en: "Strategy Catalog & Guide", ru: "Каталог стратегий и гайд", groupEn: "Strategies", groupRu: "Стратегии" },
  pipeline: { en: "Strategy Pipeline (0 → Prod)", ru: "Конвейер стратегий (0 → Прод)", groupEn: "Strategies", groupRu: "Стратегии" },
  analytics: { en: "Performance & Risk", ru: "Доходность и риски", groupEn: "Strategies", groupRu: "Стратегии" },
  lab: { en: "Testnet & R&D Sandbox", ru: "Полигон Testnet и R&D", groupEn: "Strategies", groupRu: "Стратегии" },
  changelog: { en: "What's New · Changelog", ru: "Что нового · Чейнджлог", groupEn: "Tools", groupRu: "Инструменты" },
  activity: { en: "Activity Log", ru: "Лог работы", groupEn: "Tools", groupRu: "Инструменты" },
  api: { en: "Read-Only API", ru: "API и токены", groupEn: "Tools", groupRu: "Инструменты" },
  system: { en: "System Health & Jobs", ru: "Система и задачи", groupEn: "Tools", groupRu: "Инструменты" },
};

function detectInitialUiMode(): UiMode {
  try {
    const saved = window.localStorage.getItem(UI_MODE_STORAGE_KEY);
    if (saved === "simple" || saved === "pro") return saved;
  } catch {
    // Fall back to simple mode
  }
  return "simple";
}

function shortWallet(addr: string | null | undefined): string {
  if (!addr) return "";
  return addr.length >= 12 ? `${addr.slice(0, 6)}...${addr.slice(-4)}` : addr;
}

export default function App() {
  return (
    <LangProvider>
      <Desk />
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
  const [pendingDealKey, setPendingDealKey] = useState<string | null>(null);
  const [uiMode, setUiModeState] = useState<UiMode>(detectInitialUiMode);
  const [walletSession, setWalletSession] = useState<AuthSessionPayload | null>(null);

  const [data, setData] = useState<OverviewPayload | null>(null);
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
  const overviewEtagRef = useRef<string | null>(null);
  const overviewBodyRef = useRef<OverviewPayload | null>(null);
  const analyticsEtagRef = useRef<string | null>(null);
  const analyticsBodyRef = useRef<AnalyticsPayload | null>(null);

  const workspace = route.workspace;

  const navigate = useCallback((ws: WorkspaceId, sub?: string) => {
    const next: DeskRoute = { workspace: ws, sub };
    setRoute(next);
    setMobileNavOpen(false);
    pushRoutePath(next);
  }, []);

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

  // Restore the MetaMask SIWE session (HttpOnly cookie, 14d TTL) on page load so the header wallet
  // pill and all workspaces see the signed-in wallet without re-signing.
  useEffect(() => {
    let active = true;
    void fetch("/api/v1/auth/session", { cache: "no-store", credentials: "same-origin" })
      .then((res) => (res.ok ? (res.json() as Promise<AuthSessionPayload>) : null))
      .then((doc) => {
        if (active && doc) setWalletSession((prev) => prev ?? doc);
      })
      .catch(() => {
        // Stay signed-out on network errors
      });
    return () => {
      active = false;
    };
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

    const ovFetchInit: RequestInit = { cache: "no-store", signal };
    if (overviewEtagRef.current && overviewBodyRef.current) {
      ovFetchInit.headers = { "If-None-Match": overviewEtagRef.current };
    }
    const anFetchInit: RequestInit = { cache: "no-store", signal };
    if (analyticsEtagRef.current && analyticsBodyRef.current) {
      anFetchInit.headers = { "If-None-Match": analyticsEtagRef.current };
    }

    const earlyOv = !overviewEtagRef.current ? consumeEarlyOverviewFetch(signal) : null;
    const ovPromise = (earlyOv ?? fetch("/api/v1/overview", ovFetchInit))
      .then(async (ovRes) => {
        if (seq !== reqSeqRef.current || signal.aborted) return;
        let ovJson: OverviewPayload;
        if (ovRes.status === 304 && overviewBodyRef.current) {
          const nextTag = ovRes.headers?.get?.("etag");
          if (nextTag) overviewEtagRef.current = nextTag;
          ovJson = overviewBodyRef.current;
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
            overviewEtagRef.current = nextTag;
            overviewBodyRef.current = ovJson;
          }
        }
        if (seq !== reqSeqRef.current || signal.aborted) return;
        setData(ovJson);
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

    const fePromise = fetch("/build-info.json", { cache: "no-store", signal })
      .then(async (feRes) => {
        if (!feRes || !feRes.ok || seq !== reqSeqRef.current || signal.aborted) return;
        const feJson = (await feRes.json()) as BuildInfo;
        if (seq === reqSeqRef.current && !signal.aborted) setFeBuild(feJson);
      })
      .catch(() => {
        // non-fatal
      });

    const anPromise = fetch("/api/v1/analytics", anFetchInit)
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
    const id = window.setInterval(() => {
      if (document.visibilityState === "hidden") return;
      void loadAll();
    }, refreshSec * 1000);
    const onVisibility = () => {
      if (document.visibilityState === "visible") void loadAll();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [refreshSec, loadAll]);

  const beSha = data?.build_info?.sha ?? "dev";
  const feSha = feBuild?.sha ?? "dev";
  const shaAligned = (feSha === "dev" && beSha === "dev") || (feSha !== "dev" && beSha === feSha);
  const anyAlert = Boolean(data?.onchain_events?.any_alert);
  const proMode = uiMode === "pro";

  const workerState = data?.worker_status
    ? workerLiveness(data.worker_status.heartbeat_utc ?? null, data.generated_at_utc)
    : "external";

  const currentMeta = ROUTE_TITLES[workspace] ?? ROUTE_TITLES.home;
  const currentPath = routeToPath(route);

  const fundSub: FundSubView =
    route.sub === "payback" ? "payback" : route.sub === "pnl" ? "pnl" : "summary";
  const marketSub: MarketSubView =
    route.sub === "yield" || route.sub === "signals" ? route.sub : "spreads";
  const catalogSub: StrategiesCatalogSubView = route.sub === "guide" ? "guide" : "showcase";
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
    workspace === "radar" ||
    workspace === "api" ||
    workspace === "activity" ||
    workspace === "changelog";

  return (
    <div className="desk-layout">
      {mobileNavOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={() => setMobileNavOpen(false)}
        />
      )}

      {/* Left Sidebar Navigation */}
      <aside
        className={`desk-sidebar ${mobileNavOpen ? "desk-sidebar-open" : ""} ${sidebarCollapsed ? "desk-sidebar-collapsed" : ""}`}
        aria-label={t("Sidebar", "Боковое меню")}
      >
        <div className="sidebar-brand">
          <button
            type="button"
            className="sidebar-brand-btn"
            onClick={() => navigate("home")}
            title="Hyperliquid Quant DeFi · Live Desk"
          >
            <h1 className="sidebar-brand-title">Hyperliquid Quant DeFi · Live Desk</h1>
            <span className="sidebar-brand-mini mono" aria-hidden="true">
              HL
            </span>
          </button>
          <div className="sidebar-brand-meta">
            <button
              type="button"
              className="sidebar-status-btn"
              onClick={() => navigate("system")}
              style={{ color: workerState === "stale" ? "var(--amber)" : "var(--green)" }}
              title={workerState === "stale" ? t("Worker Stale", "Воркер устарел") : t("System Online", "Система в норме")}
            >
              {workerState === "stale"
                ? t("● Worker Stale", "● Воркер устарел")
                : t("● System Online", "● Система в норме")}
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
          {NAV_GROUPS.map((group) => (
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
                      : item.id === "pipeline" && (data?.promoted_alpha_pool_summary?.total_models ?? 0) > 0
                        ? String(data?.promoted_alpha_pool_summary?.total_models)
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

        <div className="sidebar-footer">
          <span className="mono muted" style={{ fontSize: 11 }}>
            {currentPath}
          </span>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="desk-main">
        <header className="topbar desk-topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="btn btn-sm mobile-menu-btn"
              aria-label={t("Open navigation menu", "Открыть меню навигации")}
              aria-expanded={mobileNavOpen}
              onClick={() => setMobileNavOpen((v) => !v)}
            >
              ☰
            </button>
            <div>
              <div className="topbar-breadcrumb">
                {(currentMeta.groupEn || currentMeta.groupRu) && (
                  <>
                    <span className="muted">
                      {lang === "ru" ? currentMeta.groupRu : currentMeta.groupEn}
                    </span>
                    <span className="muted"> / </span>
                  </>
                )}
                <strong>{lang === "ru" ? currentMeta.ru : currentMeta.en}</strong>
              </div>
              <div className="brand-sub">
                {data
                  ? `${t("Updated", "Обновлено")}: ${data.generated_at_utc}`
                  : t("Connecting to backend API...", "Подключение к API бэкенда...")}
                {proMode && data?.frontier_history?.ny_session ? ` · NY: ${data.frontier_history.ny_session}` : ""}
              </div>
            </div>
          </div>

          <div className="controls">
            <button
              type="button"
              className="btn btn-sm cmdk-trigger"
              data-testid="cmdk-trigger"
              aria-label={t("Quick search (Cmd+K)", "Быстрый поиск (Cmd+K)")}
              onClick={() => setPaletteOpen(true)}
            >
              <span>🔍 {t("Search…", "Поиск…")}</span>
              <kbd className="cmdk-kbd">⌘K</kbd>
            </button>

            {/* Simple vs PRO toggle */}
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
                onClick={() => setUiMode("pro")}
              >
                PRO
              </button>
            </div>

            <LangToggle />

            <Tip text={g("pillAlerts").tip} className={`pill ${anyAlert ? "pill-warn" : "pill-ok"}`}>
              <button
                type="button"
                className="pill-inner-btn"
                onClick={() => navigate("radar", "signals")}
              >
                {anyAlert
                  ? t("⚡ On-Chain Alerts Active", "⚡ Активны on-chain алерты")
                  : t("● Calm Regime", "● Спокойный режим")}
              </button>
            </Tip>

            {(!shaAligned || proMode) && (
              <Tip
                text={`${g("pillSha").tip} (FE ${feSha} / BE ${beSha})`}
                className={`pill ${shaAligned ? "pill-info" : "pill-warn"}`}
              >
                FE {shortSha(feSha)} · BE {shortSha(beSha)}
              </Tip>
            )}

            <button
              type="button"
              className={`btn btn-sm ${workspace === "wallet" ? "tab-active" : ""}`}
              onClick={() => navigate("wallet")}
            >
              {walletSession?.authenticated && walletSession.address
                ? `🦊 ${shortWallet(walletSession.address)}`
                : t("🦊 Wallet", "🦊 Кошелёк")}
            </button>

            <button type="button" className="btn btn-sm" onClick={() => void loadAll()}>
              {t("Refresh", "Обновить")}
            </button>

            <NotificationCenter
              data={data}
              analyticsError={analyticsError}
              feBuild={feBuild}
              shaAligned={shaAligned}
              workerState={workerState}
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
              {t(
                "New risk-increasing entries are halted until manual operator acknowledgment (reduce-only exits remain active).",
                "Новые рисковые входы остановлены до ручного сброса оператором (закрытие позиций reduce-only продолжает работать).",
              )}{" "}
              {formatCircuitBreakerReasons(data.circuit_breaker.reasons)}
            </div>
          )}

          {error && (
            <div className="error-box" role="alert">
              <strong>{t("Backend unreachable:", "Бэкенд недоступен:")}</strong> {error}
            </div>
          )}

          {loading && !data && !bypassLoadingGate ? (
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
            <Suspense fallback={<div className="card muted">{t("Loading section...", "Загрузка раздела...")}</div>}>
              {workspace === "home" && (
                <HomeWorkspace
                  data={data}
                  analytics={analytics}
                  proMode={proMode}
                  walletSession={walletSession}
                  onNavigate={navigate}
                  onOpenStrategy={(id) => setQuickStrategyId(id)}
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
                  <LiveAccountTab viewMode="wallet" proMode={proMode} onSessionChange={setWalletSession} />
                </div>
              )}

              {workspace === "portfolio" && (
                <PortfolioWorkspace
                  data={data}
                  analytics={analytics}
                  proMode={proMode}
                  accountScope="demo"
                  standaloneFundMode
                  demoSubTab={fundSub}
                  onDemoSubTabChange={(next) => navigate("portfolio", next)}
                  initialDealKey={pendingDealKey}
                  onInitialDealConsumed={() => setPendingDealKey(null)}
                  onAccountScopeChange={(next) => navigate(next === "real" ? "wallet" : "portfolio")}
                  onSessionChange={setWalletSession}
                  onNavigateRadar={() => navigate("radar", "spreads")}
                  onNavigateStrategies={() => navigate("strategies", "showcase")}
                  onOpenStrategy={(id) => setQuickStrategyId(id)}
                />
              )}

              {workspace === "radar" && (
                <MarketRadarWorkspace
                  data={data}
                  proMode={proMode}
                  activeView={marketSub}
                  onViewChange={(next) => navigate("radar", next)}
                />
              )}

              {workspace === "strategies" && (
                <StrategiesWorkspace
                  data={data}
                  analytics={analytics}
                  analyticsError={analyticsError}
                  proMode={proMode}
                  section="catalog"
                  activeSubView={catalogSub}
                  onSubViewChange={(next) =>
                    navigate("strategies", next === "guide" ? "guide" : "showcase")
                  }
                  onNavigateAnalytics={() => navigate("analytics")}
                  onNavigateLab={() => navigate("lab", "execution")}
                  onNavigatePipeline={() => navigate("pipeline")}
                />
              )}

              {workspace === "pipeline" && (
                <StrategyPipelineWorkspace
                  data={data}
                  proMode={proMode}
                  onNavigate={navigate}
                />
              )}

              {workspace === "analytics" && (
                <div className="stack" data-testid="analytics-workspace">
                  <AnalyticsRiskTab
                    analytics={analytics}
                    overview={data}
                    analyticsError={analyticsError}
                  />
                </div>
              )}

              {workspace === "lab" && (
                <StrategiesWorkspace
                  data={data}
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

              {workspace === "changelog" && (
                <ChangelogWorkspace data={data} feBuild={feBuild} onNavigate={navigate} />
              )}

              {workspace === "activity" && <ActivityWorkspace />}

              {workspace === "api" && (
                <ApiWorkspace walletSession={walletSession} onSessionChange={setWalletSession} />
              )}

              {workspace === "system" && (
                <SystemWorkspace
                  data={data}
                  feBuild={feBuild}
                  refreshSec={refreshSec}
                  onRefreshSecChange={setRefreshSec}
                  onManualRefresh={() => void loadAll()}
                />
              )}
            </Suspense>
          )}
        </main>
      </div>

      {paletteOpen && (
        <Suspense fallback={null}>
          <CommandPalette
            open={paletteOpen}
            onClose={() => setPaletteOpen(false)}
            data={data}
            proMode={proMode}
            onTogglePro={() => setUiMode(proMode ? "simple" : "pro")}
            onRefresh={() => void loadAll()}
            onNavigate={navigate}
            onSelectDeal={(deal) => {
              setPendingDealKey(`${deal.strategy_id}|${deal.symbol}`);
              navigate("portfolio", "summary");
            }}
            onSelectStrategy={(strategyId) => setQuickStrategyId(strategyId)}
          />
        </Suspense>
      )}

      {quickStrategyId && (
        <Suspense fallback={null}>
          <StrategyDetailModal
            strategyId={quickStrategyId}
            onClose={() => setQuickStrategyId(null)}
          />
        </Suspense>
      )}
    </div>
  );
}
