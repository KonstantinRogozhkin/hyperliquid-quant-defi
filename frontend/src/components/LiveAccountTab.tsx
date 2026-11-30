import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLang } from "../i18n";
import type {
  AuthSessionPayload,
  LiveAccountPayload,
  LiveArbSpreadRow,
  LiveArbSpreadsPayload,
} from "../types";

interface Eip1193Provider {
  request: (args: { method: string; params?: unknown[] }) => Promise<unknown>;
  on?: (event: string, listener: (...args: unknown[]) => void) => void;
  removeListener?: (event: string, listener: (...args: unknown[]) => void) => void;
}

declare global {
  interface Window {
    ethereum?: Eip1193Provider;
  }
}

export type LiveViewMode = "full" | "wallet" | "spreads";
type WalletSubTab = "positions" | "orders" | "balances" | "fills";

function utf8ToHex(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let out = "0x";
  for (const b of bytes) {
    out += b.toString(16).padStart(2, "0");
  }
  return out;
}

function shortAddr(addr: string | null | undefined): string {
  if (!addr) return "—";
  const s = addr.trim();
  return s.length >= 12 ? `${s.slice(0, 6)}...${s.slice(-4)}` : s;
}

function fmtUsd(v: number | null | undefined, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  const sign = v < 0 && abs >= 0.5 * Math.pow(10, -digits) ? "-" : "";
  if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
  return `${sign}$${abs.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtSignedUsd(v: number | null | undefined, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs < 0.5 * Math.pow(10, -digits)) return `$0.${"0".repeat(digits)}`;
  const sign = v > 0 ? "+" : "-";
  return `${sign}$${abs.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtPx(v: number | null | undefined): string {
  if (typeof v !== "number" || !Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1000) return v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (v >= 1) return v.toFixed(4);
  if (v >= 0.01) return v.toFixed(5);
  return v.toPrecision(4);
}

function fmtPct(v: number | null | undefined, digits = 2, signed = true): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const norm = Math.abs(v) < 0.5 * Math.pow(10, -digits) ? 0 : v;
  return `${signed && norm >= 0 ? "+" : ""}${norm.toFixed(digits)}%`;
}

function fmtBps(v: number | null | undefined, digits = 1): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const norm = Math.abs(v) < 0.5 * Math.pow(10, -digits) ? 0 : v;
  return `${norm >= 0 ? "+" : ""}${norm.toFixed(digits)} bps`;
}

function signCls(v: number | null | undefined, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "";
  if (Math.abs(v) < 0.5 * Math.pow(10, -digits)) return "";
  return v > 0 ? "pos" : v < 0 ? "neg" : "";
}

function liqBufferPct(markPx: number | null, liqPx: number | null): number | null {
  if (!markPx || !liqPx || markPx <= 0 || liqPx <= 0) return null;
  return (Math.abs(markPx - liqPx) / markPx) * 100;
}

function buildSiweMessage(params: {
  domain: string;
  address: string;
  uri: string;
  chainId: number;
  nonce: string;
  issuedAt: string;
  expirationTime: string;
}): string {
  return [
    `${params.domain} wants you to sign in with your Ethereum account:`,
    params.address,
    "",
    "Sign in to Hyperliquid Quant DeFi Live Desk (read-only portfolio session, zero gas).",
    "",
    `URI: ${params.uri}`,
    "Version: 1",
    `Chain ID: ${params.chainId}`,
    `Nonce: ${params.nonce}`,
    `Issued At: ${params.issuedAt}`,
    `Expiration Time: ${params.expirationTime}`,
  ].join("\n");
}

export function LiveAccountTab({
  viewMode = "full",
  proMode = true,
  onSessionChange,
}: {
  viewMode?: LiveViewMode;
  proMode?: boolean;
  onSessionChange?: (session: AuthSessionPayload | null) => void;
} = {}) {
  const { t } = useLang();
  const showWallet = viewMode === "full" || viewMode === "wallet";
  const showSpreads = viewMode === "full" || viewMode === "spreads";

  const [session, setSession] = useState<AuthSessionPayload | null>(null);
  const [sessionLoading, setSessionLoading] = useState<boolean>(showWallet);
  const [authBusy, setAuthBusy] = useState<boolean>(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [walletChangedAddr, setWalletChangedAddr] = useState<string | null>(null);

  const [network, setNetwork] = useState<"mainnet" | "testnet">("mainnet");
  const [selectedAddress, setSelectedAddress] = useState<string>("");
  const [pollSec, setPollSec] = useState<number>(4);
  const [walletSubTab, setWalletSubTab] = useState<WalletSubTab>("positions");

  const [account, setAccount] = useState<LiveAccountPayload | null>(null);
  const [accountLoading, setAccountLoading] = useState<boolean>(false);
  const [accountError, setAccountError] = useState<string | null>(null);

  const [spreads, setSpreads] = useState<LiveArbSpreadsPayload | null>(null);
  const [spreadsLoading, setSpreadsLoading] = useState<boolean>(showSpreads);
  const [spreadsError, setSpreadsError] = useState<string | null>(null);

  const [venueTypeFilter, setVenueTypeFilter] = useState<"ALL" | "CEX" | "DEX">("ALL");
  const [venueFilter, setVenueFilter] = useState<string>("ALL");
  const [coinFilter, setCoinFilter] = useState<string>("");
  const [minSpreadApr, setMinSpreadApr] = useState<number>(10);

  const mountedRef = useRef<boolean>(true);
  const accountReqSeqRef = useRef<number>(0);
  const accountAbortRef = useRef<AbortController | null>(null);
  const spreadsReqSeqRef = useRef<number>(0);
  const spreadsAbortRef = useRef<AbortController | null>(null);
  const onSessionChangeRef = useRef(onSessionChange);
  onSessionChangeRef.current = onSessionChange;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      accountAbortRef.current?.abort();
      spreadsAbortRef.current?.abort();
    };
  }, []);

  const loadSession = useCallback(async () => {
    if (!showWallet) return;
    try {
      const res = await fetch("/api/v1/auth/session", { cache: "no-store", credentials: "same-origin" });
      if (!res.ok) return;
      const body = (await res.json()) as AuthSessionPayload;
      if (!mountedRef.current) return;
      setSession(body);
      onSessionChangeRef.current?.(body);
      if (body.authenticated && body.address) {
        setSelectedAddress((prev) => prev || body.address || "");
      }
    } catch {
      // Non-fatal on initial probe
    } finally {
      if (mountedRef.current) setSessionLoading(false);
    }
  }, [showWallet]);

  const loadAccount = useCallback(
    async (opts?: { force?: boolean; addrOverride?: string; netOverride?: "mainnet" | "testnet" }) => {
      if (!showWallet || !session?.authenticated) return;
      const addr = (opts?.addrOverride ?? selectedAddress) || session.address || "";
      const net = opts?.netOverride ?? network;
      if (!addr) return;

      accountAbortRef.current?.abort();
      const controller = new AbortController();
      accountAbortRef.current = controller;
      const seq = ++accountReqSeqRef.current;
      setAccountLoading(true);

      try {
        const qs = new URLSearchParams({
          network: net,
          address: addr,
        });
        if (opts?.force) qs.set("force", "true");
        const res = await fetch(`/api/v1/live/account?${qs.toString()}`, {
          cache: "no-store",
          credentials: "same-origin",
          signal: controller.signal,
        });
        if (!mountedRef.current || controller.signal.aborted || seq !== accountReqSeqRef.current) {
          return;
        }
        if (res.status === 401) {
          setSession((prev) => {
            const next = prev ? { ...prev, authenticated: false, address: null } : null;
            onSessionChangeRef.current?.(next);
            return next;
          });
          setAccount(null);
          return;
        }
        if (!res.ok) {
          const errJson = (await res.json().catch(() => null)) as { detail?: string } | null;
          throw new Error(errJson?.detail || `HTTP ${res.status}`);
        }
        const body = (await res.json()) as LiveAccountPayload;
        if (!mountedRef.current || controller.signal.aborted || seq !== accountReqSeqRef.current) {
          return;
        }
        setAccount(body);
        setAccountError(null);
      } catch (err) {
        if (
          !mountedRef.current ||
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError") ||
          seq !== accountReqSeqRef.current
        ) {
          return;
        }
        setAccountError(err instanceof Error ? err.message : String(err));
      } finally {
        if (mountedRef.current && !controller.signal.aborted && seq === accountReqSeqRef.current) {
          setAccountLoading(false);
        }
      }
    },
    [showWallet, session?.authenticated, session?.address, selectedAddress, network],
  );

  const loadSpreads = useCallback(
    async (force = false) => {
      if (!showSpreads) return;
      spreadsAbortRef.current?.abort();
      const controller = new AbortController();
      spreadsAbortRef.current = controller;
      const seq = ++spreadsReqSeqRef.current;
      setSpreadsLoading(true);
      try {
        const qs = force ? "?limit=100&force=true" : "?limit=100";
        const res = await fetch(`/api/v1/live/arb-spreads${qs}`, {
          cache: "no-store",
          signal: controller.signal,
        });
        if (!mountedRef.current || controller.signal.aborted || seq !== spreadsReqSeqRef.current) {
          return;
        }
        if (!res.ok) {
          const errJson = (await res.json().catch(() => null)) as { detail?: string } | null;
          throw new Error(errJson?.detail || `HTTP ${res.status}`);
        }
        const body = (await res.json()) as LiveArbSpreadsPayload;
        if (!mountedRef.current || controller.signal.aborted || seq !== spreadsReqSeqRef.current) {
          return;
        }
        setSpreads(body);
        setSpreadsError(null);
      } catch (err) {
        if (
          !mountedRef.current ||
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError") ||
          seq !== spreadsReqSeqRef.current
        ) {
          return;
        }
        setSpreadsError(err instanceof Error ? err.message : String(err));
      } finally {
        if (mountedRef.current && !controller.signal.aborted && seq === spreadsReqSeqRef.current) {
          setSpreadsLoading(false);
        }
      }
    },
    [showSpreads],
  );

  useEffect(() => {
    if (showWallet) void loadSession();
    if (showSpreads) void loadSpreads(false);
  }, [showWallet, showSpreads, loadSession, loadSpreads]);

  useEffect(() => {
    if (showWallet && session?.authenticated && (selectedAddress || session.address)) {
      void loadAccount();
    }
  }, [showWallet, session?.authenticated, session?.address, selectedAddress, network, loadAccount]);

  useEffect(() => {
    if (pollSec <= 0) return;
    const id = window.setInterval(() => {
      if (document.visibilityState === "hidden") return;
      if (showSpreads) void loadSpreads(false);
      if (showWallet && session?.authenticated) {
        void loadAccount();
      }
    }, pollSec * 1000);
    const onVis = () => {
      if (document.visibilityState === "visible") {
        if (showSpreads) void loadSpreads(false);
        if (showWallet && session?.authenticated) void loadAccount();
      }
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [pollSec, showWallet, showSpreads, session?.authenticated, loadSpreads, loadAccount]);

  useEffect(() => {
    if (!showWallet) return;
    const eth = window.ethereum;
    if (!eth?.on) return;
    const handleAccountsChanged = (accs: unknown) => {
      if (!Array.isArray(accs) || typeof accs[0] !== "string") return;
      const next = accs[0];
      if (session?.authenticated && session.address && next.toLowerCase() !== session.address.toLowerCase()) {
        setWalletChangedAddr(next);
      } else {
        setWalletChangedAddr(null);
      }
    };
    eth.on("accountsChanged", handleAccountsChanged);
    return () => {
      eth.removeListener?.("accountsChanged", handleAccountsChanged);
    };
  }, [showWallet, session?.authenticated, session?.address]);

  const handleConnectAndSign = useCallback(async () => {
    setAuthError(null);
    const eth = window.ethereum;
    if (!eth?.request) {
      setAuthError(
        t(
          "No EIP-1193 wallet detected. Open this page in a browser with MetaMask, Rabby, or Phantom.",
          "Кошелёк MetaMask / Rabby не обнаружен. Откройте страницу в браузере с установленным EVM-кошельком.",
        ),
      );
      return;
    }

    setAuthBusy(true);
    try {
      const accounts = (await eth.request({ method: "eth_requestAccounts" })) as string[];
      const addr = Array.isArray(accounts) && accounts[0] ? accounts[0].trim() : "";
      if (!addr) {
        throw new Error(t("Wallet returned no active account", "Кошелёк не вернул активный адрес"));
      }

      let chainId = 1;
      try {
        const rawChain = await eth.request({ method: "eth_chainId" });
        if (typeof rawChain === "string") {
          const parsed = Number.parseInt(rawChain, 16);
          if (Number.isFinite(parsed) && parsed > 0) chainId = parsed;
        } else if (typeof rawChain === "number" && rawChain > 0) {
          chainId = rawChain;
        }
      } catch {
        chainId = 1;
      }

      const nonceRes = await fetch(`/api/v1/auth/nonce?chain_id=${chainId}`, {
        cache: "no-store",
        credentials: "same-origin",
      });
      if (!nonceRes.ok) {
        throw new Error(t("Failed to obtain SIWE nonce from backend", "Не удалось получить одноразовый nonce с сервера"));
      }
      const nonceData = (await nonceRes.json()) as {
        nonce: string;
        domain: string;
        uri: string;
        chain_id: number;
        issued_at: string;
        expiration_time: string;
      };

      const isLocalDev =
        window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
      const safeDomain = isLocalDev ? nonceData.domain || window.location.host : window.location.host;
      const safeUri = isLocalDev ? nonceData.uri || window.location.origin : window.location.origin;

      const message = buildSiweMessage({
        domain: safeDomain,
        address: addr,
        uri: safeUri,
        chainId: nonceData.chain_id || chainId,
        nonce: nonceData.nonce,
        issuedAt: nonceData.issued_at,
        expirationTime: nonceData.expiration_time,
      });

      let signature: string;
      try {
        signature = (await eth.request({
          method: "personal_sign",
          params: [utf8ToHex(message), addr],
        })) as string;
      } catch (signErr) {
        const code = (signErr as { code?: number })?.code;
        if (code === 4001) {
          throw new Error(t("Signature request rejected in wallet", "Подпись отклонена в кошельке"));
        }
        if (code !== -32602 && code !== -32603) {
          throw signErr;
        }
        signature = (await eth.request({
          method: "personal_sign",
          params: [message, addr],
        })) as string;
      }

      const verifyRes = await fetch("/api/v1/auth/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ address: addr, message, signature }),
      });
      if (!verifyRes.ok) {
        const errBody = (await verifyRes.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(errBody?.detail || `HTTP ${verifyRes.status}`);
      }

      const verifiedSession = (await verifyRes.json()) as AuthSessionPayload;
      if (!mountedRef.current) return;
      setSession(verifiedSession);
      onSessionChangeRef.current?.(verifiedSession);
      setSelectedAddress(verifiedSession.address || addr);
      setNetwork("mainnet");
      setWalletChangedAddr(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setAuthError(err instanceof Error ? err.message : String(err));
    } finally {
      if (mountedRef.current) setAuthBusy(false);
    }
  }, [t]);

  const handleLogout = useCallback(async () => {
    try {
      await fetch("/api/v1/auth/logout", { method: "POST", credentials: "same-origin" });
    } finally {
      if (mountedRef.current) {
        setSession((prev) => {
          const next = prev
            ? { ...prev, authenticated: false, address: null, is_admin: false, available_accounts: [] }
            : null;
          onSessionChangeRef.current?.(next);
          return next;
        });
        setAccount(null);
        setSelectedAddress("");
        setWalletChangedAddr(null);
      }
    }
  }, []);

  const filteredSpreads = useMemo((): LiveArbSpreadRow[] => {
    const rows = Array.isArray(spreads?.rows) ? spreads.rows : [];
    const q = coinFilter.trim().toUpperCase();
    return rows.filter((r) => {
      if (venueTypeFilter !== "ALL" && r.venue_type !== venueTypeFilter) return false;
      if (venueFilter !== "ALL" && r.venue !== venueFilter) return false;
      if (r.spread_apr_pct < minSpreadApr) return false;
      if (q && !r.coin.toUpperCase().includes(q)) return false;
      return true;
    });
  }, [spreads, venueTypeFilter, venueFilter, coinFilter, minSpreadApr]);

  const availableAccounts = session?.available_accounts ?? [];
  const summary = account?.summary;

  const pollControls = (
    <div className="controls">
      <span className={`pill ${pollSec > 0 ? "pill-ok" : "pill-warn"}`}>
        {pollSec > 0 ? t(`● LIVE ${pollSec}s`, `● LIVE ${pollSec}с`) : t("⏸ Paused", "⏸ Пауза")}
      </span>
      <select
        className="select"
        aria-label={t("Live poll interval", "Интервал живого опроса")}
        value={pollSec}
        onChange={(e) => setPollSec(Number(e.target.value))}
      >
        <option value={4}>{t("Auto 4s", "Авто 4с")}</option>
        <option value={10}>{t("Auto 10s", "Авто 10с")}</option>
        <option value={0}>{t("Paused", "Пауза")}</option>
      </select>
      <button
        type="button"
        className="btn"
        onClick={() => {
          if (showSpreads) void loadSpreads(true);
          if (showWallet && session?.authenticated) void loadAccount({ force: true });
        }}
      >
        {t("Refresh Now", "Обновить сейчас")}
      </button>
    </div>
  );

  return (
    <div className="stack" data-testid="live-account-tab">
      {showWallet && (
        <>
          <section className="card">
            <div className="section-header">
              <div>
                <h2 className="section-title">
                  {t(
                    "Hyperliquid Live Account (MetaMask / Rabby)",
                    "Реальный кошелёк Hyperliquid (MetaMask / Rabby)",
                  )}
                </h2>
                <div className="section-sub">
                  {session?.authenticated
                    ? t(
                        `Live updates every ${pollSec || "manual"}s · 0 load when tab is closed`,
                        `Живое обновление (${pollSec ? `${pollSec}с` : "вручную"}) · 0 нагрузки при закрытой вкладке`,
                      )
                    : t(
                        "Free signature login (zero gas, no private keys, read-only portfolio access)",
                        "Бесплатный вход по подписи сообщения (0 газа, без приватных ключей, только чтение счёта)",
                      )}
                </div>
              </div>

              {pollControls}
            </div>

            {authError && (
              <div className="error-box" role="alert" style={{ marginBottom: 12 }}>
                <strong>{t("Wallet Auth:", "Авторизация кошелька:")}</strong> {authError}
              </div>
            )}

            {walletChangedAddr && (
              <div className="alert-banner" style={{ marginBottom: 12, padding: "10px 14px" }}>
                <span>
                  {t(
                    `Wallet switched in browser to ${shortAddr(walletChangedAddr)}. `,
                    `Аккаунт в кошельке переключён на ${shortAddr(walletChangedAddr)}. `,
                  )}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ marginLeft: 8 }}
                  onClick={() => void handleConnectAndSign()}
                >
                  {t("Sign in with new wallet", "Войти под новым кошельком")}
                </button>
              </div>
            )}

            {sessionLoading ? (
              <div className="muted">{t("Checking wallet session...", "Проверка сессии кошелька...")}</div>
            ) : !session?.authenticated ? (
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                }}
              >
                <div className="muted" style={{ maxWidth: 740, fontSize: 13 }}>
                  {session?.admin_lock_enabled
                    ? t(
                        "Connect an authorized wallet from HL_ADMIN_WALLETS to view live Hyperliquid Mainnet/Testnet balances, open positions, orders, Spot, and HLP shares.",
                        "Подключите разрешённый кошелёк из HL_ADMIN_WALLETS для просмотра реальных балансов Hyperliquid Mainnet/Testnet, позиций, ордеров, Spot и HLP.",
                      )
                    : t(
                        "Connect MetaMask, Rabby, or any EIP-1193 wallet and sign a free message to view your live Hyperliquid balances, open positions, active orders, Spot, and HLP shares.",
                        "Подключите MetaMask, Rabby или любой EVM-кошелёк и подпишите бесплатное сообщение, чтобы сразу видеть свои реальные балансы Hyperliquid, позиции, ордера, Spot и HLP.",
                      )}
                </div>
                <button
                  type="button"
                  className="btn tab-active"
                  disabled={authBusy}
                  onClick={() => void handleConnectAndSign()}
                  data-testid="connect-wallet-btn"
                >
                  {authBusy
                    ? t("Waiting for wallet signature...", "Ожидание подписи в кошельке...")
                    : t("Connect Wallet & Sign", "Подключить MetaMask и войти")}
                </button>
              </div>
            ) : (
              <div className="controls" style={{ justifyContent: "space-between" }}>
                <div className="controls">
                  <span className="pill pill-info" title={session.address || ""}>
                    {shortAddr(session.address)}
                  </span>
                  <span className={`badge ${session.is_admin ? "badge-ok" : "badge-cyan"}`}>
                    {session.is_admin ? t("Admin Access", "Админ-доступ") : t("Verified Wallet", "Подтверждённый адрес")}
                  </span>

                  <div className="segmented" role="group" aria-label={t("Hyperliquid network", "Сеть Hyperliquid")}>
                    {(["mainnet", "testnet"] as const).map((net) => (
                      <button
                        key={net}
                        type="button"
                        className={`btn btn-sm ${network === net ? "tab-active" : ""}`}
                        onClick={() => {
                          if (net !== network) {
                            setAccount(null);
                            setAccountError(null);
                            setNetwork(net);
                          }
                        }}
                      >
                        {net === "mainnet" ? "Mainnet" : "Testnet"}
                      </button>
                    ))}
                  </div>

                  {availableAccounts.length > 1 && (
                    <select
                      className="select"
                      aria-label={t("Tracked wallet", "Выбор кошелька")}
                      value={selectedAddress}
                      onChange={(e) => {
                        const nextAddr = e.target.value;
                        setAccount(null);
                        setAccountError(null);
                        setSelectedAddress(nextAddr);
                        const meta = availableAccounts.find((a) => a.address.toLowerCase() === nextAddr.toLowerCase());
                        if (meta?.default_network === "testnet" || meta?.default_network === "mainnet") {
                          setNetwork(meta.default_network);
                        }
                      }}
                    >
                      {availableAccounts.map((acc) => (
                        <option key={acc.address} value={acc.address}>
                          {acc.label} ({shortAddr(acc.address)})
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                <div className="controls">
                  {account && (
                    <span className="muted mono" style={{ fontSize: 12 }}>
                      {account.observed_at_utc}
                      {account.cache_hit ? ` (${t("cached", "кэш")} ${account.cache_age_s.toFixed(1)}s)` : ""}
                    </span>
                  )}
                  <button type="button" className="btn btn-sm" onClick={() => void handleLogout()}>
                    {t("Sign Out", "Выйти")}
                  </button>
                </div>
              </div>
            )}
          </section>

          {session?.authenticated && (
            <>
              {accountError && (
                <div className="error-box" role="alert">
                  <strong>{t("Hyperliquid Live API:", "Ошибка чтения Hyperliquid:")}</strong> {accountError}
                </div>
              )}

              {accountLoading && !account && (
                <div className="card muted">
                  {t(
                    "Fetching live Hyperliquid clearinghouse & spot state...",
                    "Загрузка живых балансов и позиций с Hyperliquid...",
                  )}
                </div>
              )}

              {account && summary && (
                <>
                  {account.degraded_sections && account.degraded_sections.length > 0 && (
                    <div className="alert-banner" role="status" style={{ padding: "10px 14px" }}>
                      <strong>{t("Partial Hyperliquid feed:", "Частичный ответ Hyperliquid:")}</strong>{" "}
                      {t(
                        `Temporarily unavailable sections (${account.degraded_sections.join(", ")}); affected totals are shown as —.`,
                        `Временно недоступны секции (${account.degraded_sections.join(", ")}); зависимые суммы показаны как —.`,
                      )}
                    </div>
                  )}

                  <div className="kpi-grid">
                    <div className="card">
                      <div className="kpi-label">{t("Total Net Worth", "Чистый капитал (Net Worth)")}</div>
                      <div className="kpi-value">{fmtUsd(summary.total_net_worth_usd)}</div>
                      <div className="kpi-sub">
                        <span className="badge badge-cyan" style={{ marginRight: 6 }}>
                          {account.is_unified_account ? "Unified" : "Standard"}
                        </span>
                        {account.network.toUpperCase()} · {shortAddr(account.account_address)}
                      </div>
                    </div>

                    <div className="card">
                      <div className="kpi-label">{t("Perp Equity & PnL", "Фьючерсный капитал и PnL")}</div>
                      <div className="kpi-value">{fmtUsd(summary.perp_equity_usd)}</div>
                      <div className={`kpi-sub ${signCls(summary.unrealized_pnl_usd)}`}>
                        {t("Open PnL", "Текущий PnL")}: {fmtSignedUsd(summary.unrealized_pnl_usd)}
                      </div>
                    </div>

                    <div className="card">
                      <div className="kpi-label">{t("Free Margin & Leverage", "Свободно и плечо")}</div>
                      <div className="kpi-value">{fmtUsd(summary.free_margin_usd)}</div>
                      <div className="kpi-sub">
                        {t("Leverage", "Плечо")} {summary.gross_leverage.toFixed(2)}x ·{" "}
                        {t("Used", "В марже")}: {fmtUsd(summary.margin_used_usd)}
                      </div>
                    </div>

                    <div className="card">
                      <div className="kpi-label">{t("Spot & Vaults (HLP)", "Spot и хранилища (HLP)")}</div>
                      <div className="kpi-value">
                        {(() => {
                          const spotPart = account.is_unified_account ? summary.spot_non_usdc_usd : summary.spot_total_usd;
                          return spotPart !== null && summary.vaults_equity_usd !== null
                            ? fmtUsd(spotPart + summary.vaults_equity_usd)
                            : "—";
                        })()}
                      </div>
                      <div className="kpi-sub">
                        Spot:{" "}
                        {fmtUsd(account.is_unified_account ? summary.spot_non_usdc_usd : summary.spot_total_usd)} ·
                        Vaults: {fmtUsd(summary.vaults_equity_usd)}
                      </div>
                    </div>

                    {proMode && (
                      <div className="card">
                        <div className="kpi-label">{t("Active Exposure", "Позиции и ордера")}</div>
                        <div className="kpi-value">
                          {summary.open_positions_count} / {summary.open_orders_count ?? "—"}
                        </div>
                        <div className="kpi-sub">
                          {t("Gross Notional", "Номинал")}: {fmtUsd(summary.gross_notional_usd)} · Δ{" "}
                          {fmtSignedUsd(summary.net_delta_usd, 0)}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Clean tabbed wallet details in wallet viewMode, or full expanded in legacy full mode */}
                  {viewMode === "wallet" ? (
                    <section className="card">
                      <div className="subtabs" role="group" aria-label={t("Account details", "Детали счёта")}>
                        {(
                          [
                            ["positions", `${t("Positions", "Открытые позиции")} (${account.positions.length})`],
                            ["orders", `${t("Active Orders", "Активные ордера")} (${account.open_orders.length})`],
                            [
                              "balances",
                              `${t("Spot & HLP", "Spot и HLP")} (${account.spot_balances.length + account.vaults.length + account.subaccounts.length})`,
                            ],
                            ["fills", `${t("Trade History", "История сделок")} (${account.recent_fills.length})`],
                          ] as Array<[WalletSubTab, string]>
                        ).map(([id, label]) => (
                          <button
                            key={id}
                            type="button"
                            className={`subtab ${walletSubTab === id ? "subtab-active" : ""}`}
                            onClick={() => setWalletSubTab(id)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>

                      {walletSubTab === "positions" && (
                        <>
                          {account.positions.length === 0 ? (
                            <div className="muted">
                              {t(
                                "No open perpetual positions on this account.",
                                "На этом счёте сейчас нет открытых фьючерсных позиций.",
                              )}
                            </div>
                          ) : (
                            <div className="table-wrap">
                              <table>
                                <thead>
                                  <tr>
                                    <th>{t("Asset", "Актив")}</th>
                                    <th>{t("Direction", "Направление")}</th>
                                    <th className="num">{t("Notional", "Объём")}</th>
                                    <th className="num">{t("Entry → Current", "Вход → Текущая")}</th>
                                    <th className="num">{t("Liquidation Safety", "Запас до ликв.")}</th>
                                    <th className="num">{t("Funding Rate", "Ставка фандинга")}</th>
                                    <th className="num">{t("Profit (PnL)", "Прибыль (PnL)")}</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {account.positions.map((pos) => {
                                    const bufPct = liqBufferPct(pos.mark_px, pos.liquidation_px);
                                    return (
                                      <tr key={pos.coin}>
                                        <td className="mono">
                                          <strong>{pos.coin}</strong>{" "}
                                          {proMode && (
                                            <span className="badge">
                                              {pos.leverage_type === "isolated" ? "ISO" : "CROSS"} {pos.leverage_value}x
                                            </span>
                                          )}
                                        </td>
                                        <td>
                                          <span className={`badge ${pos.side === "LONG" ? "badge-ok" : "badge-danger"}`}>
                                            {pos.side === "LONG" ? t("LONG", "ЛОНГ") : t("SHORT", "ШОРТ")}
                                          </span>
                                        </td>
                                        <td className="num">{fmtUsd(pos.position_value_usd)}</td>
                                        <td className="num">
                                          {fmtPx(pos.entry_px)} → {fmtPx(pos.mark_px)}
                                        </td>
                                        <td className={`num ${bufPct !== null && bufPct < 15 ? "warn" : "pos"}`}>
                                          {pos.liquidation_px
                                            ? `${bufPct !== null ? `${bufPct.toFixed(0)}% ` : ""}(${fmtPx(pos.liquidation_px)})`
                                            : t("Safe", "Без ликв.")}
                                        </td>
                                        <td className={`num ${signCls(pos.funding_apr_pct)}`}>
                                          {fmtPct(pos.funding_apr_pct, 1)}
                                        </td>
                                        <td className={`num ${signCls(pos.unrealized_pnl_usd)}`}>
                                          {fmtSignedUsd(pos.unrealized_pnl_usd)}
                                          {pos.roe_pct !== null ? ` (${fmtPct(pos.roe_pct, 1)})` : ""}
                                        </td>
                                      </tr>
                                    );
                                  })}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </>
                      )}

                      {walletSubTab === "orders" && (
                        <>
                          {account.open_orders.length === 0 ? (
                            <div className="muted">
                              {t("No active resting orders on the book.", "Нет активных заявок в стакане.")}
                            </div>
                          ) : (
                            <div className="table-wrap">
                              <table>
                                <thead>
                                  <tr>
                                    <th>{t("Coin", "Монета")}</th>
                                    <th>{t("Side", "Сторона")}</th>
                                    <th>{t("Type", "Тип")}</th>
                                    <th className="num">{t("Limit Px", "Цена")}</th>
                                    <th className="num">{t("Size", "Размер")}</th>
                                    <th className="num">{t("Notional", "Сумма")}</th>
                                    <th>{t("Placed UTC", "Время UTC")}</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {account.open_orders.map((oo, idx) => (
                                    <tr key={String(oo.oid ?? idx)}>
                                      <td className="mono">
                                        <strong>{oo.coin}</strong>
                                      </td>
                                      <td>
                                        <span className={`badge ${oo.side === "BUY" ? "badge-ok" : "badge-danger"}`}>
                                          {oo.side}
                                        </span>
                                      </td>
                                      <td>
                                        <span className="badge">{oo.order_type}</span>
                                        {oo.is_alo && (
                                          <span className="badge badge-cyan" style={{ marginLeft: 4 }}>
                                            ALO
                                          </span>
                                        )}
                                        {oo.reduce_only && (
                                          <span className="badge badge-warn" style={{ marginLeft: 4 }}>
                                            Reduce-Only
                                          </span>
                                        )}
                                      </td>
                                      <td className="num">{fmtPx(oo.limit_px)}</td>
                                      <td className="num">
                                        {oo.sz} <span className="muted">/ {oo.orig_sz}</span>
                                      </td>
                                      <td className="num">{fmtUsd(oo.notional_usd)}</td>
                                      <td className="mono muted">{oo.timestamp_utc ?? "—"}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </>
                      )}

                      {walletSubTab === "balances" && (
                        <>
                          {account.spot_balances.length === 0 &&
                          account.vaults.length === 0 &&
                          account.subaccounts.length === 0 ? (
                            <div className="muted">
                              {t(
                                "No Spot tokens, vault shares, or subaccounts.",
                                "Нет токенов на Spot, долей в хранилищах или субаккаунтов.",
                              )}
                            </div>
                          ) : (
                            <div className="table-wrap">
                              <table>
                                <thead>
                                  <tr>
                                    <th>{t("Asset / Vault", "Актив / Хранилище")}</th>
                                    <th className="num">{t("Balance", "Баланс")}</th>
                                    <th className="num">{t("Locked", "Заблокировано")}</th>
                                    <th className="num">{t("Value USD", "Оценка USD")}</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {account.spot_balances.map((b) => (
                                    <tr key={`spot-${b.coin}`}>
                                      <td className="mono">
                                        <strong>{b.coin}</strong> <span className="badge">SPOT</span>
                                      </td>
                                      <td className="num">
                                        {b.total.toLocaleString("en-US", { maximumFractionDigits: 4 })}
                                      </td>
                                      <td className="num muted">
                                        {b.hold.toLocaleString("en-US", { maximumFractionDigits: 4 })}
                                      </td>
                                      <td className="num">{fmtUsd(b.value_usd)}</td>
                                    </tr>
                                  ))}
                                  {account.vaults.map((v) => (
                                    <tr key={`vault-${v.vault_address}`}>
                                      <td className="mono">
                                        <strong>{v.name}</strong>{" "}
                                        <span className={`badge ${v.is_hlp ? "badge-ok" : "badge-cyan"}`}>VAULT</span>
                                      </td>
                                      <td className="num">—</td>
                                      <td className="num muted">—</td>
                                      <td className="num">{fmtUsd(v.equity_usd)}</td>
                                    </tr>
                                  ))}
                                  {account.subaccounts.map((sa) => (
                                    <tr key={`sub-${sa.address}`}>
                                      <td className="mono">
                                        <strong>{sa.name}</strong>{" "}
                                        <span className="badge">SUB ({shortAddr(sa.address)})</span>
                                      </td>
                                      <td className="num">—</td>
                                      <td className="num muted">—</td>
                                      <td className="num">{fmtUsd(sa.equity_usd)}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </>
                      )}

                      {walletSubTab === "fills" && (
                        <>
                          {account.recent_fills.length === 0 ? (
                            <div className="muted">{t("No recent fills.", "Сделок пока нет.")}</div>
                          ) : (
                            <div className="table-wrap">
                              <table>
                                <thead>
                                  <tr>
                                    <th>{t("Coin", "Монета")}</th>
                                    <th>{t("Side", "Сторона")}</th>
                                    <th className="num">{t("Px", "Цена")}</th>
                                    <th className="num">{t("Notional", "Объём")}</th>
                                    <th className="num">{t("Fee", "Комиссия")}</th>
                                    <th className="num">{t("Closed PnL", "PnL")}</th>
                                    <th>{t("UTC", "Время")}</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {account.recent_fills.map((fl, idx) => (
                                    <tr key={String(fl.tid ?? idx)}>
                                      <td className="mono">
                                        <strong>{fl.coin}</strong>{" "}
                                        <span className={`badge ${fl.is_maker ? "badge-cyan" : ""}`}>
                                          {fl.is_maker ? "Maker" : "Taker"}
                                        </span>
                                      </td>
                                      <td>
                                        <span className={`badge ${fl.side === "BUY" ? "badge-ok" : "badge-danger"}`}>
                                          {fl.dir || fl.side}
                                        </span>
                                      </td>
                                      <td className="num">{fmtPx(fl.px)}</td>
                                      <td className="num">{fmtUsd(fl.notional_usd)}</td>
                                      <td className="num muted">
                                        {fl.fee_usd !== null
                                          ? fmtUsd(fl.fee_usd, 3)
                                          : `${(fl.fee_raw ?? 0).toFixed(4)} ${fl.fee_token}`}
                                      </td>
                                      <td className={`num ${signCls(fl.closed_pnl_usd, 3)}`}>
                                        {fmtSignedUsd(fl.closed_pnl_usd, 3)}
                                      </td>
                                      <td className="mono muted">{fl.time_utc?.slice(11, 19) ?? "—"}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </>
                      )}
                    </section>
                  ) : (
                    <>
                      {/* Legacy full view used by standalone LiveAccountTab tests */}
                      <section className="card">
                        <h3 className="section-title" style={{ marginBottom: 10 }}>
                          {t("Open Perpetual Positions", "Открытые фьючерсные позиции")} ({account.positions.length})
                        </h3>
                        {account.positions.length === 0 ? (
                          <div className="muted">
                            {t("No open perpetual positions on this account.", "Нет открытых фьючерсных позиций.")}
                          </div>
                        ) : (
                          <div className="table-wrap">
                            <table>
                              <thead>
                                <tr>
                                  <th>{t("Coin", "Монета")}</th>
                                  <th>{t("Side", "Сторона")}</th>
                                  <th className="num">{t("Notional", "Номинал")}</th>
                                  <th className="num">{t("Entry Px", "Вход")}</th>
                                  <th className="num">{t("Mark / Oracle", "Mark / Oracle")}</th>
                                  <th className="num">{t("uPnL (ROE)", "uPnL (ROE)")}</th>
                                </tr>
                              </thead>
                              <tbody>
                                {account.positions.map((pos) => (
                                  <tr key={pos.coin}>
                                    <td className="mono">
                                      <strong>{pos.coin}</strong>
                                    </td>
                                    <td>
                                      <span className={`badge ${pos.side === "LONG" ? "badge-ok" : "badge-danger"}`}>
                                        {pos.side}
                                      </span>
                                    </td>
                                    <td className="num">{fmtUsd(pos.position_value_usd)}</td>
                                    <td className="num">{fmtPx(pos.entry_px)}</td>
                                    <td className="num">
                                      {fmtPx(pos.mark_px)} / {fmtPx(pos.oracle_px)}
                                    </td>
                                    <td className={`num ${signCls(pos.unrealized_pnl_usd)}`}>
                                      {fmtSignedUsd(pos.unrealized_pnl_usd)}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </section>

                      <section className="card">
                        <h3 className="section-title" style={{ marginBottom: 10 }}>
                          {t("Resting Open Orders", "Активные ордера")} ({account.open_orders.length})
                        </h3>
                        {account.open_orders.map((oo, idx) => (
                          <div key={String(oo.oid ?? idx)} className="mono" style={{ fontSize: 13 }}>
                            <strong>{oo.coin}</strong> · {oo.side} · {fmtPx(oo.limit_px)}{" "}
                            {oo.is_alo && <span className="badge badge-cyan">ALO</span>}{" "}
                            {oo.reduce_only && <span className="badge badge-warn">Reduce-Only</span>}
                          </div>
                        ))}
                      </section>

                      <section className="card">
                        <h3 className="section-title" style={{ marginBottom: 10 }}>
                          {t("Spot & Vaults", "Spot и хранилища")}
                        </h3>
                        {account.vaults.map((v) => (
                          <div key={v.vault_address} className="mono" style={{ fontSize: 13 }}>
                            <strong>{v.name}</strong>: {fmtUsd(v.equity_usd)}
                          </div>
                        ))}
                      </section>
                    </>
                  )}
                </>
              )}
            </>
          )}
        </>
      )}

      {showSpreads && (
        <section className="card" data-testid="live-arb-spreads-section">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                {t(
                  "Live Cross-Exchange Arbitrage Spreads (8 Exchanges)",
                  "Живые межбиржевые арбитражные спреды (8 бирж)",
                )}
              </h2>
              <div className="section-sub">
                {spreads
                  ? (() => {
                      const venuesOk = Array.isArray(spreads.venues_ok) ? spreads.venues_ok : [];
                      return t(
                        `Updated ${spreads.observed_at_utc ?? "—"} · ${venuesOk.length} live feeds (${venuesOk.join(", ")})`,
                        `Обновлено ${spreads.observed_at_utc ?? "—"} · активных бирж: ${venuesOk.length} (${venuesOk.join(", ")})`,
                      );
                    })()
                  : t(
                      "Fetching live quotes from Hyperliquid, CEX, and Perp-DEX venues...",
                      "Запрос живых котировок и фандинга с бирж...",
                    )}
              </div>
            </div>

            {viewMode === "spreads" && pollControls}
          </div>

          <div className="controls" style={{ marginBottom: 12 }}>
            <div className="segmented" role="group" aria-label={t("Venue type", "Тип биржи")}>
              {(["ALL", "CEX", "DEX"] as const).map((vt) => (
                <button
                  key={vt}
                  type="button"
                  className={`btn btn-sm ${venueTypeFilter === vt ? "tab-active" : ""}`}
                  onClick={() => setVenueTypeFilter(vt)}
                >
                  {vt === "ALL" ? t("All", "Все") : vt}
                </button>
              ))}
            </div>

            <select
              className="select"
              aria-label={t("Counter venue", "Встречная биржа")}
              value={venueFilter}
              onChange={(e) => setVenueFilter(e.target.value)}
            >
              <option value="ALL">{t("All Venues", "Все площадки")}</option>
              <option value="binance">Binance</option>
              <option value="bybit">Bybit</option>
              <option value="okx">OKX</option>
              <option value="lighter">Lighter</option>
              <option value="extended">Extended</option>
              <option value="dydx">dYdX v4</option>
              <option value="paradex">Paradex</option>
            </select>

            <select
              className="select"
              aria-label={t("Minimum spread APR", "Мин. спред APR")}
              value={minSpreadApr}
              onChange={(e) => setMinSpreadApr(Number(e.target.value))}
            >
              <option value={0}>{t("Min 0% APR", "От 0% APR")}</option>
              <option value={10}>{t("Min 10% APR", "От 10% APR")}</option>
              <option value={25}>{t("Min 25% APR", "От 25% APR")}</option>
              <option value={50}>{t("Min 50% APR", "От 50% APR")}</option>
            </select>

            <input
              type="search"
              className="input"
              style={{ minWidth: 140 }}
              placeholder={t("Filter coin...", "Поиск монеты...")}
              value={coinFilter}
              onChange={(e) => setCoinFilter(e.target.value)}
            />
          </div>

          {spreadsError && (
            <div className="error-box" role="alert" style={{ marginBottom: 12 }}>
              <strong>{t("Live Spreads:", "Живые спреды:")}</strong> {spreadsError}
            </div>
          )}

          {spreadsLoading && !spreads ? (
            <div className="muted">
              {t(
                "Loading live funding & basis spreads across 8 venues...",
                "Загрузка живых спредов фандинга и базиса по 8 биржам...",
              )}
            </div>
          ) : filteredSpreads.length === 0 ? (
            <div className="muted">
              {t("No cross-exchange pairs match current filters.", "Нет межбиржевых пар под выбранные фильтры.")}
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{t("Coin", "Монета")}</th>
                    <th>{t("Venue", "Площадка")}</th>
                    <th>{t("Strategy Action", "Что делать")}</th>
                    {proMode && <th className="num">{t("HL Mark", "HL Mark")}</th>}
                    {proMode && <th className="num">{t("Venue Mark", "Mark биржи")}</th>}
                    {proMode && <th className="num">{t("Entry Basis", "Базис входа")}</th>}
                    {proMode && <th className="num">{t("HL APR", "HL APR")}</th>}
                    {proMode && <th className="num">{t("Venue APR", "APR биржи")}</th>}
                    <th className="num">{t("Gross Spread APR", "Валовый спред APR")}</th>
                    <th className="num">{t("Fee Payback", "Окупаемость")}</th>
                    <th className="num">{t("24h Liquidity", "Объём 24ч")}</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSpreads.slice(0, 60).map((row) => (
                    <tr key={`${row.coin}-${row.venue}`}>
                      <td className="mono">
                        <strong>{row.coin}</strong>
                      </td>
                      <td>
                        <span className={`badge ${row.venue_type === "CEX" ? "badge-warn" : "badge-cyan"}`}>
                          {row.venue_type}
                        </span>{" "}
                        {row.venue_label}
                      </td>
                      <td className="mono">{row.direction}</td>
                      {proMode && <td className="num">{fmtPx(row.hl_mark_px)}</td>}
                      {proMode && <td className="num">{fmtPx(row.venue_mark_px)}</td>}
                      {proMode && (
                        <td className={`num ${signCls(row.favorable_basis_bps, 1)}`}>
                          {fmtBps(row.favorable_basis_bps)}
                        </td>
                      )}
                      {proMode && (
                        <td className={`num ${signCls(row.hl_apr_pct, 1)}`}>{fmtPct(row.hl_apr_pct, 1)}</td>
                      )}
                      {proMode && (
                        <td className={`num ${signCls(row.venue_apr_pct, 1)}`}>{fmtPct(row.venue_apr_pct, 1)}</td>
                      )}
                      <td className="num pos">
                        <strong>{fmtPct(row.spread_apr_pct, 1)}</strong>
                      </td>
                      <td className="num">
                        {row.breakeven_hours !== null ? `~${row.breakeven_hours.toFixed(1)}h` : "—"}
                      </td>
                      <td className="num muted">
                        ${row.hl_vol_m.toFixed(1)}M / ${row.venue_vol_m.toFixed(1)}M
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
