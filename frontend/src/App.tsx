import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import {
  formatCircuitBreakerReasons,
  isHardCircuitBreakerHalt,
  NotificationCenter,
} from "./components/NotificationCenter";
import { PortfolioWorkspace, type AccountScope } from "./components/PortfolioWorkspace";
import { Tip } from "./components/Tooltip";

const ActivityWorkspace = lazy(() =>
  import("./components/ActivityWorkspace").then((m) => ({ default: m.ActivityWorkspace })),
);
const ApiWorkspace = lazy(() =>
  import("./components/ApiWorkspace").then((m) => ({ default: m.ApiWorkspace })),
);
const MarketRadarWorkspace = lazy(() =>
  import("./components/MarketRadarWorkspace").then((m) => ({ default: m.MarketRadarWorkspace })),
);
const StrategiesWorkspace = lazy(() =>
  import("./components/StrategiesWorkspace").then((m) => ({ default: m.StrategiesWorkspace })),
);
const SystemWorkspace = lazy(() =>
  import("./components/SystemWorkspace").then((m) => ({ default: m.SystemWorkspace })),
);
import { FETCH_TIMEOUT_MS, shortSha, workerLiveness } from "./helpers";
import { LangProvider, LangToggle, useLang } from "./i18n";
import type { AnalyticsPayload, AuthSessionPayload, BuildInfo, OverviewPayload, WorkspaceId } from "./types";

export {
  FETCH_TIMEOUT_MS,
  WORKER_STALE_AFTER_S,
  fmtBps,
  fmtPct,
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

const WORKSPACES: Array<{ id: WorkspaceId; en: string; ru: string }> = [
  { id: "portfolio", en: "💼 Portfolio", ru: "💼 Портфель" },
  { id: "radar", en: "⚡ Market Radar", ru: "⚡ Сканер рынка" },
  { id: "strategies", en: "🤖 Strategies", ru: "🤖 Стратегии" },
  { id: "activity", en: "📜 Activity Log", ru: "📜 Лог работы" },
  { id: "api", en: "🔌 API", ru: "🔌 API" },
  { id: "system", en: "⚙️ System", ru: "⚙️ Система" },
];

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
  const [workspace, setWorkspace] = useState<WorkspaceId>("portfolio");
  const [accountScope, setAccountScope] = useState<AccountScope>("demo");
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

  const setUiMode = useCallback((next: UiMode) => {
    setUiModeState(next);
    try {
      window.localStorage.setItem(UI_MODE_STORAGE_KEY, next);
    } catch {
      // Non-persistent preference is fine
    }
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

    const ovPromise = fetch("/api/v1/overview", ovFetchInit)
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

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Hyperliquid Quant DeFi · Live Desk</h1>
          <div className="brand-sub">
            {data
              ? `${t("Updated", "Обновлено")}: ${data.generated_at_utc}`
              : t("Connecting to backend API...", "Подключение к API бэкенда...")}
            {proMode && data?.frontier_history?.ny_session ? ` · NY: ${data.frontier_history.ny_session}` : ""}
            {" · "}
            <button
              type="button"
              onClick={() => setWorkspace("system")}
              style={{
                background: "none",
                border: "none",
                padding: 0,
                color: workerState === "stale" ? "var(--amber)" : "var(--green)",
                cursor: "pointer",
                fontSize: "inherit",
                fontFamily: "inherit",
              }}
            >
              {workerState === "stale"
                ? t("● Worker Stale", "● Воркер устарел")
                : t("● System Online", "● Система в норме")}
            </button>
          </div>
        </div>

        <div className="controls">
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
            {anyAlert
              ? t("⚡ On-Chain Alerts Active", "⚡ Активны on-chain алерты")
              : t("● Calm Regime", "● Спокойный режим")}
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
            className={`btn btn-sm ${workspace === "portfolio" && accountScope === "real" ? "tab-active" : ""}`}
            onClick={() => {
              setWorkspace("portfolio");
              setAccountScope("real");
            }}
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
            onNavigate={setWorkspace}
          />
        </div>
      </header>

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

      <div className="tabs" role="tablist" aria-label={t("Dashboard sections", "Разделы дашборда")}>
        {WORKSPACES.map((ws) => (
          <button
            key={ws.id}
            type="button"
            role="tab"
            aria-selected={workspace === ws.id}
            className={`tab ${workspace === ws.id ? "tab-active" : ""}`}
            onClick={() => setWorkspace(ws.id)}
          >
            {lang === "ru" ? ws.ru : ws.en}
          </button>
        ))}
      </div>

      {loading && !data && !(workspace === "portfolio" && accountScope === "real") && workspace !== "radar" && workspace !== "api" && workspace !== "activity" ? (
        <div className="card muted">
          {t("Loading Hyperliquid live desk telemetry...", "Загрузка телеметрии Hyperliquid live desk...")}
        </div>
      ) : (
        <>
        <Suspense fallback={<div className="card muted">{t("Loading section...", "Загрузка раздела...")}</div>}>
          {workspace === "portfolio" && (
            <PortfolioWorkspace
              data={data}
              proMode={proMode}
              accountScope={accountScope}
              onAccountScopeChange={setAccountScope}
              onSessionChange={setWalletSession}
              onNavigateRadar={() => setWorkspace("radar")}
              onNavigateStrategies={() => setWorkspace("strategies")}
            />
          )}

          {workspace === "radar" && <MarketRadarWorkspace data={data} proMode={proMode} />}

          {workspace === "strategies" && (
            <StrategiesWorkspace
              data={data}
              analytics={analytics}
              analyticsError={analyticsError}
              proMode={proMode}
            />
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
        </>
      )}
    </div>
  );
}
