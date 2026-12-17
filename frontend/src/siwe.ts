/**
 * MetaMask SIWE (EIP-4361 text, EIP-191 `personal_sign`) for the read-only wallet session.
 *
 * Security boundary (see SECURITY.md / docs/threat-model.md): the only thing the desk ever asks a wallet to sign
 * is the SIWE login text below. It never requests signatures of Hyperliquid L1 actions, transactions or typed
 * data. The backend (`/api/v1/auth/verify`) re-checks the domain, URI, chain id, nonce and expiry.
 *
 * Two sign-in entry points exist and each keeps its exact pre-existing behaviour, captured as a profile:
 * - `live_account` (My Wallet / Live Account tab);
 * - `api_token` (API workspace, read-only token minting).
 * They differ in the statement line, how the signed domain/URI are chosen, chain-id parsing, the
 * `personal_sign` payload encoding and the error texts. Do not merge them without a security review.
 */

export interface Eip1193Provider {
  request: (args: { method: string; params?: unknown[] }) => Promise<unknown>;
  on?: (event: string, listener: (...args: unknown[]) => void) => void;
  removeListener?: (event: string, listener: (...args: unknown[]) => void) => void;
}

declare global {
  interface Window {
    ethereum?: Eip1193Provider;
  }
}

/** `GET /api/v1/auth/nonce` response. */
export interface SiweNoncePayload {
  nonce: string;
  domain: string;
  uri: string;
  chain_id: number;
  issued_at: string;
  expiration_time: string;
}

export type SiweProfileId = "live_account" | "api_token";

type T = (en: string, ru: string) => string;

export interface SiweProfile {
  /** Human-readable statement line of the SIWE message. */
  statement: string;
  /** Chain id to request the nonce for. */
  readChainId: (provider: Eip1193Provider) => Promise<number>;
  /** Normalise the first account returned by `eth_requestAccounts`. */
  pickAccount: (accounts: unknown) => string;
  /** Domain and URI written into the signed message. */
  messageOrigin: (nonce: SiweNoncePayload) => { domain: string; uri: string };
  /** Ask the wallet for the `personal_sign` signature of `message`. */
  sign: (provider: Eip1193Provider, message: string, address: string, t: T) => Promise<string>;
  errors: {
    noProvider: (t: T) => string;
    noAccount: (t: T) => string;
    nonceFailed: (t: T, status: number) => string;
    /** Used when `/auth/verify` fails without a `detail`. */
    verifyFailed: (t: T, status: number) => string;
  };
}

export function utf8ToHex(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let out = "0x";
  for (const b of bytes) {
    out += b.toString(16).padStart(2, "0");
  }
  return out;
}

export function buildSiweMessage(params: {
  statement: string;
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
    params.statement,
    "",
    `URI: ${params.uri}`,
    "Version: 1",
    `Chain ID: ${params.chainId}`,
    `Nonce: ${params.nonce}`,
    `Issued At: ${params.issuedAt}`,
    `Expiration Time: ${params.expirationTime}`,
  ].join("\n");
}

/** API workspace chain-id parsing: hex (`0x…`) or decimal string, or a positive number; else mainnet (1). */
export function parseChainId(raw: unknown): number {
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) return Math.floor(raw);
  if (typeof raw === "string") {
    const s = raw.trim();
    const parsed = s.startsWith("0x") ? Number.parseInt(s, 16) : Number.parseInt(s, 10);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return 1;
}

export function getEthereumProvider(): Eip1193Provider | null {
  if (typeof window === "undefined") return null;
  const eth = window.ethereum;
  return eth && typeof eth.request === "function" ? eth : null;
}

const LIVE_ACCOUNT_PROFILE: SiweProfile = {
  statement: "Sign in to Hyperliquid Quant DeFi Live Desk (read-only portfolio session, zero gas).",
  readChainId: async (provider) => {
    let chainId = 1;
    try {
      const rawChain = await provider.request({ method: "eth_chainId" });
      if (typeof rawChain === "string") {
        const parsed = Number.parseInt(rawChain, 16);
        if (Number.isFinite(parsed) && parsed > 0) chainId = parsed;
      } else if (typeof rawChain === "number" && rawChain > 0) {
        chainId = rawChain;
      }
    } catch {
      chainId = 1;
    }
    return chainId;
  },
  pickAccount: (accounts) => (Array.isArray(accounts) && accounts[0] ? String(accounts[0]).trim() : ""),
  messageOrigin: (nonce) => {
    // Outside local dev the signed domain/URI always come from the page itself, never from the server reply.
    const isLocalDev = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
    return {
      domain: isLocalDev ? nonce.domain || window.location.host : window.location.host,
      uri: isLocalDev ? nonce.uri || window.location.origin : window.location.origin,
    };
  },
  sign: async (provider, message, address, t) => {
    try {
      return (await provider.request({
        method: "personal_sign",
        params: [utf8ToHex(message), address],
      })) as string;
    } catch (signErr) {
      const code = (signErr as { code?: number })?.code;
      if (code === 4001) {
        throw new Error(t("Signature request rejected in wallet", "Подпись отклонена в кошельке"));
      }
      if (code !== -32602 && code !== -32603) {
        throw signErr;
      }
      // Some wallets reject hex payloads: retry with the same text as a plain string.
      return (await provider.request({
        method: "personal_sign",
        params: [message, address],
      })) as string;
    }
  },
  errors: {
    noProvider: (t) =>
      t(
        "No EIP-1193 wallet detected. Open this page in a browser with MetaMask, Rabby, or Phantom.",
        "Кошелёк MetaMask / Rabby не обнаружен. Откройте страницу в браузере с установленным EVM-кошельком.",
      ),
    noAccount: (t) => t("Wallet returned no active account", "Кошелёк не вернул активный адрес"),
    nonceFailed: (t) =>
      t("Failed to obtain SIWE nonce from backend", "Не удалось получить одноразовый nonce с сервера"),
    verifyFailed: (_t, status) => `HTTP ${status}`,
  },
};

const API_TOKEN_PROFILE: SiweProfile = {
  statement: "Sign in to Hyperliquid Quant DeFi Live Desk (read-only API token & portfolio stats, zero gas).",
  readChainId: async (provider) => parseChainId(await provider.request({ method: "eth_chainId" })),
  pickAccount: (accounts) => (Array.isArray(accounts) && accounts[0] ? String(accounts[0]) : ""),
  messageOrigin: (nonce) => ({ domain: nonce.domain, uri: nonce.uri }),
  sign: async (provider, message, address) =>
    (await provider.request({
      method: "personal_sign",
      params: [message, address],
    })) as string,
  errors: {
    noProvider: (t) =>
      t(
        "MetaMask / EIP-1193 wallet extension not detected in this browser.",
        "Расширение MetaMask / EIP-1193 не найдено в этом браузере.",
      ),
    noAccount: (t) => t("No wallet account returned by MetaMask.", "MetaMask не вернул адрес кошелька."),
    nonceFailed: (t, status) =>
      t(`Failed to obtain SIWE nonce (HTTP ${status})`, `Не удалось получить SIWE nonce (HTTP ${status})`),
    verifyFailed: (t, status) =>
      t(`SIWE verification failed (HTTP ${status})`, `Ошибка проверки SIWE (HTTP ${status})`),
  },
};

export const SIWE_PROFILES: Record<SiweProfileId, SiweProfile> = {
  live_account: LIVE_ACCOUNT_PROFILE,
  api_token: API_TOKEN_PROFILE,
};
