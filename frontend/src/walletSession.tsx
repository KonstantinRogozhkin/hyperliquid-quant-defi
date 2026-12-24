import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError, apiFetch, apiJson } from "./apiClient";
import { useLang } from "./i18n";
import { getEthereumProvider, SIWE_PROFILES, type SiweNoncePayload, type SiweProfileId, buildSiweMessage } from "./siwe";
import type { AuthSessionPayload } from "./types";

type Translate = (en: string, ru: string) => string;
type SessionUpdate = AuthSessionPayload | null | ((prev: AuthSessionPayload | null) => AuthSessionPayload | null);

interface WalletSessionStore {
  session: AuthSessionPayload | null;
  /** At least one `/auth/session` probe has settled, or the session was set by sign-in / logout. */
  resolved: boolean;
  busy: boolean;
  refresh: () => Promise<AuthSessionPayload | null>;
  ensureLoaded: () => void;
  signIn: (profile: SiweProfileId, t: Translate) => Promise<AuthSessionPayload>;
  /** `POST /api/v1/auth/logout` (network errors ignored), then mark the session signed out; false on an HTTP error. */
  logout: () => Promise<boolean>;
  expire: () => void;
  setSession: (next: SessionUpdate) => void;
}

/** Public API of `useWalletSession()`. */
export interface WalletSession {
  /** Current SIWE session (`null` until the first `/api/v1/auth/session` probe answers). */
  session: AuthSessionPayload | null;
  /** True while the session is still unknown (no probe has settled yet). */
  loading: boolean;
  /** True while a sign-in (wallet prompt, nonce, signature, verify) is in flight. */
  busy: boolean;
  /** Re-read `/api/v1/auth/session`. Errors and non-2xx keep the current session. */
  refresh: () => Promise<AuthSessionPayload | null>;
  /** Probe the session once if it is still unknown and no probe is in flight. */
  ensureLoaded: () => void;
  /** Wallet prompt -> nonce -> `personal_sign` of the SIWE text -> verify. Rejects with a localised `Error`. */
  signIn: (profile: SiweProfileId) => Promise<AuthSessionPayload>;
  /** `POST /api/v1/auth/logout`, then mark the session signed out; rejects when the server refused to end it. */
  logout: () => Promise<void>;
  /** Mark the session signed out after a `401` from a session-gated endpoint (no network call). */
  expire: () => void;
  /** Replace the session from outside (e.g. a session handed in by a parent component). */
  setSession: (next: SessionUpdate) => void;
}

function signedOut(prev: AuthSessionPayload | null): AuthSessionPayload {
  return {
    ...(prev ?? {}),
    authenticated: false,
    address: null,
    is_admin: false,
    admin_lock_enabled: Boolean(prev?.admin_lock_enabled),
    expires_at_utc: null,
    available_accounts: [],
  };
}

function useWalletSessionStore({ autoProbe }: { autoProbe: boolean }): WalletSessionStore {
  const [session, setSessionState] = useState<AuthSessionPayload | null>(null);
  const [resolved, setResolved] = useState(false);
  const [busy, setBusy] = useState(false);
  const sessionRef = useRef<AuthSessionPayload | null>(null);
  // Bumped by every local change (sign-in, logout, 401, external set): a probe that started earlier must not
  // overwrite the newer state when its answer arrives late.
  const epochRef = useRef(0);
  const inflightRef = useRef<Promise<AuthSessionPayload | null> | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const commit = useCallback((next: SessionUpdate) => {
    epochRef.current += 1;
    const value = typeof next === "function" ? next(sessionRef.current) : next;
    sessionRef.current = value;
    if (!mountedRef.current) return;
    setSessionState(value);
    setResolved(true);
  }, []);

  const refresh = useCallback(() => {
    const epoch = epochRef.current;
    const probe = apiJson<AuthSessionPayload>("/api/v1/auth/session")
      .then((doc) => {
        if (epoch === epochRef.current && mountedRef.current) {
          sessionRef.current = doc;
          setSessionState(doc);
        }
        return doc;
      })
      .catch(() => null) // Stay as-is (signed out on first load) on network errors and non-2xx.
      .finally(() => {
        if (inflightRef.current === probe) inflightRef.current = null;
        if (mountedRef.current) setResolved(true);
      });
    inflightRef.current = probe;
    return probe;
  }, []);

  const ensureLoaded = useCallback(() => {
    if (sessionRef.current === null && inflightRef.current === null) void refresh();
  }, [refresh]);

  useEffect(() => {
    if (autoProbe) void refresh();
  }, [autoProbe, refresh]);

  const signIn = useCallback(
    async (profileId: SiweProfileId, t: Translate): Promise<AuthSessionPayload> => {
      const profile = SIWE_PROFILES[profileId];
      const provider = getEthereumProvider();
      if (!provider) throw new Error(profile.errors.noProvider(t));
      setBusy(true);
      try {
        const accounts = await provider.request({ method: "eth_requestAccounts" });
        const address = profile.pickAccount(accounts);
        if (!address) throw new Error(profile.errors.noAccount(t));
        const chainId = await profile.readChainId(provider);

        let nonce: SiweNoncePayload;
        try {
          nonce = await apiJson<SiweNoncePayload>(`/api/v1/auth/nonce?chain_id=${chainId}`);
        } catch (err) {
          if (err instanceof ApiError) throw new Error(profile.errors.nonceFailed(t, err.status));
          throw err;
        }

        const { domain, uri } = profile.messageOrigin(nonce);
        const message = buildSiweMessage({
          statement: profile.statement,
          domain,
          address,
          uri,
          chainId: nonce.chain_id || chainId,
          nonce: nonce.nonce,
          issuedAt: nonce.issued_at,
          expirationTime: nonce.expiration_time,
        });
        const signature = await profile.sign(provider, message, address, t);

        let verified: AuthSessionPayload;
        try {
          verified = await apiJson<AuthSessionPayload>("/api/v1/auth/verify", {
            method: "POST",
            json: { address, message, signature },
          });
        } catch (err) {
          if (err instanceof ApiError) throw new Error(err.detail || profile.errors.verifyFailed(t, err.status));
          throw err;
        }
        commit(verified);
        return verified;
      } finally {
        if (mountedRef.current) setBusy(false);
      }
    },
    [commit],
  );

  const logout = useCallback(async () => {
    let res: Response | null = null;
    try {
      res = await apiFetch("/api/v1/auth/logout", { method: "POST" });
    } catch {
      // Offline: the local session is cleared either way.
    }
    // The cookies are HttpOnly, only the server's answer removes them: after an HTTP error the wallet is still in.
    if (res && !res.ok) return false;
    epochRef.current += 1;
    commit(signedOut);
    return true;
  }, [commit]);

  const expire = useCallback(() => {
    commit((prev) => (prev ? { ...prev, authenticated: false, address: null } : null));
  }, [commit]);

  return useMemo(
    () => ({ session, resolved, busy, refresh, ensureLoaded, signIn, logout, expire, setSession: commit }),
    [session, resolved, busy, refresh, ensureLoaded, signIn, logout, expire, commit],
  );
}

const WalletSessionContext = createContext<WalletSessionStore | null>(null);

/** One SIWE session for the whole desk. Probes `/api/v1/auth/session` once on mount (HttpOnly cookie, 14d TTL). */
export function WalletSessionProvider({ children }: { children: ReactNode }) {
  const store = useWalletSessionStore({ autoProbe: true });
  return <WalletSessionContext.Provider value={store}>{children}</WalletSessionContext.Provider>;
}

/**
 * The shared wallet session. Inside `WalletSessionProvider` every caller sees the same session; outside it
 * (isolated component tests, standalone embedding) the component gets its own store that does not probe until
 * asked (`refresh` / `ensureLoaded`).
 */
export function useWalletSession(): WalletSession {
  const shared = useContext(WalletSessionContext);
  const local = useWalletSessionStore({ autoProbe: false });
  const store = shared ?? local;
  const { t } = useLang();
  const { signIn: storeSignIn, logout: storeLogout } = store;
  const signIn = useCallback((profile: SiweProfileId) => storeSignIn(profile, t), [storeSignIn, t]);
  const logout = useCallback(async () => {
    if (await storeLogout()) return;
    throw new Error(t("Sign-out failed: the wallet is still signed in. Try again.", "Выйти не удалось: кошелёк ещё в сессии. Повторите попытку."));
  }, [storeLogout, t]);
  return useMemo(
    () => ({
      session: store.session,
      loading: !store.resolved,
      busy: store.busy,
      refresh: store.refresh,
      ensureLoaded: store.ensureLoaded,
      signIn,
      logout,
      expire: store.expire,
      setSession: store.setSession,
    }),
    [store, signIn, logout],
  );
}
