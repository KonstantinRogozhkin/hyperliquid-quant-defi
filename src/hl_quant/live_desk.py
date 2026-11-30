"""On-demand SIWE wallet authentication and cached live Hyperliquid + cross-venue telemetry.

Implements the zero-idle-load ("Golden Middle") live desk backend:
1. **EIP-4361 SIWE (`personal_sign`) Wallet Auth**:
   - ``GET /api/v1/auth/nonce`` issues single-use, domain-bound nonces (5m TTL).
   - ``POST /api/v1/auth/verify`` recovers the EIP-191 signer via ``eth_account``, enforces
     ``HL_ADMIN_WALLETS`` when configured, and sets an ``HttpOnly; SameSite=Strict`` HMAC cookie.
   - Zero database, zero gas, zero frontend Web3 dependencies (native EIP-1193 ``window.ethereum``).
2. **Live Hyperliquid Account Snapshot (`3–5s` TTL cache, zero background polling)**:
   - Reads ``clearinghouseState``, ``spotClearinghouseState``, ``frontendOpenOrders``,
     ``userFills``, ``userVaultEquities``, ``subAccounts``, and ``userAbstraction`` concurrently
     on Mainnet or Testnet, with Unified vs Standard account equity deduplication.
3. **Live Cross-Exchange Arbitrage Spreads (`4–5s` TTL cache, zero background polling)**:
   - Concurrent public mark/funding snapshots across Hyperliquid vs Binance, Bybit, OKX,
     Lighter, Extended, dYdX v4, and Paradex.
"""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Callable

from eth_account import Account
from eth_account.messages import encode_defunct
from eth_utils import to_checksum_address
import httpx

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds

logger = logging.getLogger(__name__)

HL_MAINNET_INFO_URL = "https://api.hyperliquid.xyz/info"
HL_TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"
HLP_VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"

SESSION_COOKIE_NAME = "hl_desk_session"
DEFAULT_SESSION_TTL_S = 14 * 86_400  # 14 days
NONCE_TTL_S = 300.0  # 5 minutes
MAX_ACTIVE_NONCES = 512

_EVM_ADDR_EXACT_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_USD_STABLES: frozenset[str] = frozenset({"USDC", "USDH", "USDE", "USDT", "USDT0"})

VENUE_LABELS: dict[str, str] = {
    "binance": "Binance",
    "bybit": "Bybit",
    "okx": "OKX",
    "lighter": "Lighter",
    "extended": "Extended",
    "dydx": "dYdX v4",
    "paradex": "Paradex",
}

VENUE_TYPES: dict[str, str] = {
    "binance": "CEX",
    "bybit": "CEX",
    "okx": "CEX",
    "lighter": "DEX",
    "extended": "DEX",
    "dydx": "DEX",
    "paradex": "DEX",
}

# Round-trip two-leg cost assumption (bps): HL passive ALO (1.5 bps) + counter-venue taker + rebalance drag
LIVE_ARB_RT_COST_BPS: dict[str, float] = {
    "binance": 14.0,
    "bybit": 14.0,
    "okx": 14.0,
    "lighter": 9.0,
    "extended": 13.0,
    "paradex": 15.0,
    "dydx": 15.0,
}


class AuthError(Exception):
    """Structured authentication or authorization failure."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = str(detail)


@dataclass(frozen=True, slots=True)
class NonceRecord:
    nonce: str
    domain: str
    issued_at_s: float
    expires_at_s: float


@dataclass(frozen=True, slots=True)
class SessionClaims:
    address: str  # EIP-55 checksum address
    issued_at_s: int
    expires_at_s: int
    is_admin: bool
    admin_lock_enabled: bool


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(v: object) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _fmt_utc_sec(ts_s: float) -> str:
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _fmt_iso_z(ts_s: float) -> str:
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_ts(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z") or s.endswith("z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def normalize_evm_address(raw: str | None) -> str | None:
    """Validate and convert a 42-char ``0x...`` hex string into an EIP-55 checksum address."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not _EVM_ADDR_EXACT_RE.match(s):
        return None
    try:
        return str(to_checksum_address(s))
    except Exception:
        return None


def parse_wallet_env_list(raw: str | None) -> list[str]:
    """Parse comma- or whitespace-separated EVM addresses into deduplicated checksum strings."""
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in re.split(r"[,\s]+", raw.strip()):
        norm = normalize_evm_address(part)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            out.append(norm)
    return out


def get_admin_wallets() -> list[str]:
    return parse_wallet_env_list(os.environ.get("HL_ADMIN_WALLETS"))


def get_mainnet_watch_wallets() -> list[str]:
    return parse_wallet_env_list(os.environ.get("HL_MAINNET_WATCH_ADDRESSES"))


def live_cache_ttl_s() -> float:
    raw = os.environ.get("HL_LIVE_CACHE_TTL_S", "").strip()
    if not raw:
        return 4.0
    try:
        val = float(raw)
    except ValueError:
        return 4.0
    if not math.isfinite(val):
        return 4.0
    return min(max(val, 1.0), 30.0)


def parse_siwe_message(message: str) -> dict[str, str]:
    """Parse an EIP-4361 Sign-In with Ethereum plaintext message."""
    if not isinstance(message, str) or len(message) > 4096:
        raise AuthError(400, "Invalid SIWE message length")
    lines = [ln.rstrip("\r") for ln in message.split("\n")]
    if len(lines) < 6:
        raise AuthError(400, "Malformed SIWE message")

    suffix = " wants you to sign in with your Ethereum account:"
    if not lines[0].endswith(suffix):
        raise AuthError(400, "Invalid SIWE header line")
    domain = lines[0][: -len(suffix)].strip()
    if not domain:
        raise AuthError(400, "Missing SIWE domain")

    address = normalize_evm_address(lines[1].strip())
    if not address:
        raise AuthError(400, "Invalid Ethereum address in SIWE message")

    fields: dict[str, str] = {"domain": domain, "address": address}
    for ln in lines[2:]:
        if ":" not in ln:
            continue
        k, _, v = ln.partition(":")
        key = k.strip().lower()
        val = v.strip()
        if key in {"uri", "version", "chain id", "nonce", "issued at", "expiration time", "not before"} and key not in fields:
            fields[key] = val

    if fields.get("version") != "1":
        raise AuthError(400, "Unsupported SIWE version")
    if not fields.get("nonce"):
        raise AuthError(400, "Missing SIWE nonce")
    if not fields.get("issued at"):
        raise AuthError(400, "Missing SIWE Issued At")
    return fields


class SiweAuthManager:
    """Stateless HMAC session & nonce signer + bounded single-use replay guard."""

    def __init__(self, *, secret: str | None = None, session_ttl_s: int = DEFAULT_SESSION_TTL_S) -> None:
        self._explicit_secret = secret
        self._ephemeral_secret = secrets.token_bytes(32)
        self._session_ttl_s = max(60, int(session_ttl_s))
        self._lock = threading.Lock()
        self._nonces: dict[str, NonceRecord] = {}
        self._used_nonces: dict[str, float] = {}

    def _signing_key(self) -> bytes:
        if self._explicit_secret:
            return self._explicit_secret.encode("utf-8")
        env_sec = os.environ.get("HL_AUTH_SECRET", "").strip()
        if env_sec:
            return env_sec.encode("utf-8")
        return self._ephemeral_secret

    def _sign_stateless_nonce(self, rand_hex: str, exp_hex: str, clean_domain: str) -> str:
        msg = f"siwe-nonce:v1:{rand_hex}:{exp_hex}:{clean_domain}".encode("utf-8")
        return hmac.new(self._signing_key(), msg, hashlib.sha256).hexdigest()[:24]

    def issue_nonce(
        self,
        *,
        domain: str,
        uri: str,
        chain_id: int = 1,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        now = float(now_s if now_s is not None else time.time())
        clean_domain = (domain or "localhost").strip().lower()
        exp = int(now + NONCE_TTL_S)
        rand_hex = secrets.token_hex(8)  # 16 hex chars
        exp_hex = f"{exp:010x}"  # 10 hex chars
        mac_hex = self._sign_stateless_nonce(rand_hex, exp_hex, clean_domain)  # 24 hex chars
        # Pure alphanumeric 50-char hex nonce: stateless so unauthenticated GET floods never evict pending logins!
        nonce = f"{rand_hex}{exp_hex}{mac_hex}"

        return {
            "nonce": nonce,
            "domain": domain.strip() or "localhost",
            "uri": uri.strip() or f"https://{clean_domain}",
            "chain_id": int(chain_id),
            "version": "1",
            "issued_at": _fmt_iso_z(now),
            "expiration_time": _fmt_iso_z(float(exp)),
        }

    def verify_siwe_and_mint_session(
        self,
        *,
        address: str,
        message: str,
        signature: str,
        expected_domain: str,
        now_s: float | None = None,
    ) -> tuple[SessionClaims, str, int]:
        now = float(now_s if now_s is not None else time.time())
        claimed = normalize_evm_address(address)
        if not claimed:
            raise AuthError(400, "Invalid wallet address")
        if not isinstance(signature, str) or not signature.strip():
            raise AuthError(400, "Missing wallet signature")

        parsed = parse_siwe_message(message)
        if parsed["address"].lower() != claimed.lower():
            raise AuthError(400, "SIWE address mismatch")

        clean_expected = (expected_domain or "").strip().lower()
        msg_domain = parsed["domain"].lower()
        if clean_expected and msg_domain != clean_expected:
            raise AuthError(401, "SIWE domain mismatch")

        uri_raw = parsed.get("uri", "").strip()
        if uri_raw and clean_expected:
            uri_host = uri_raw.split("://", 1)[-1].split("/", 1)[0].strip().lower()
            if uri_host and uri_host != clean_expected:
                raise AuthError(401, "SIWE URI host mismatch")

        issued_ts = _parse_iso_ts(parsed["issued at"])
        if issued_ts is None or issued_ts > now + 300 or issued_ts < now - NONCE_TTL_S - 300:
            raise AuthError(401, "Invalid SIWE Issued At timestamp")

        nbf_raw = parsed.get("not before")
        if nbf_raw:
            nbf_ts = _parse_iso_ts(nbf_raw)
            if nbf_ts is None or nbf_ts > now + 5:
                raise AuthError(401, "SIWE message is not yet valid")

        exp_raw = parsed.get("expiration time")
        if exp_raw:
            exp_ts = _parse_iso_ts(exp_raw)
            if exp_ts is None or exp_ts <= now:
                raise AuthError(401, "SIWE message has expired")

        nonce = parsed["nonce"]
        nonce_exp_s = 0.0
        nonce_domain_for_check = clean_expected or msg_domain
        if len(nonce) == 50 and all(c in "0123456789abcdef" for c in nonce):
            rand_h, exp_h, mac_h = nonce[:16], nonce[16:26], nonce[26:50]
            expected_mac = self._sign_stateless_nonce(rand_h, exp_h, nonce_domain_for_check)
            if not hmac.compare_digest(mac_h.encode("ascii"), expected_mac.encode("ascii")):
                raise AuthError(401, "Invalid or forged SIWE nonce")
            nonce_exp_s = float(int(exp_h, 16))
            if nonce_exp_s <= now:
                raise AuthError(401, "Invalid or expired SIWE nonce")
        else:
            with self._lock:
                nonce_rec = self._nonces.pop(nonce, None)
            if nonce_rec is None or nonce_rec.expires_at_s <= now:
                raise AuthError(401, "Invalid or expired SIWE nonce")
            if clean_expected and nonce_rec.domain != clean_expected:
                raise AuthError(401, "Nonce domain mismatch")
            nonce_exp_s = nonce_rec.expires_at_s

        try:
            recovered_raw = Account.recover_message(encode_defunct(text=message), signature=signature.strip())
        except Exception as exc:
            raise AuthError(401, "Invalid cryptographic wallet signature") from exc

        recovered = normalize_evm_address(recovered_raw)
        if not recovered or recovered.lower() != claimed.lower():
            raise AuthError(401, "Signature does not match claimed wallet address")

        with self._lock:
            expired_used = [k for k, exp_v in self._used_nonces.items() if exp_v <= now]
            for k in expired_used:
                self._used_nonces.pop(k, None)
            if nonce in self._used_nonces:
                raise AuthError(401, "SIWE nonce has already been used")
            while len(self._used_nonces) >= max(MAX_ACTIVE_NONCES, 4096):
                oldest_u = next(iter(self._used_nonces))
                self._used_nonces.pop(oldest_u, None)
            self._used_nonces[nonce] = nonce_exp_s

        admin_wallets = get_admin_wallets()
        admin_set = {w.lower() for w in admin_wallets}
        if admin_set and recovered.lower() not in admin_set:
            raise AuthError(403, "Wallet is not authorized in HL_ADMIN_WALLETS")

        is_admin = bool(admin_set and recovered.lower() in admin_set)
        iat = int(now)
        exp = iat + self._session_ttl_s
        claims = SessionClaims(
            address=recovered,
            issued_at_s=iat,
            expires_at_s=exp,
            is_admin=is_admin,
            admin_lock_enabled=bool(admin_set),
        )
        token = self._encode_token(claims)
        return claims, token, self._session_ttl_s

    def _encode_token(self, claims: SessionClaims) -> str:
        raw_json = json.dumps(
            {"v": 1, "addr": claims.address, "iat": claims.issued_at_s, "exp": claims.expires_at_s},
            separators=(",", ":"),
        ).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw_json).decode("ascii").rstrip("=")
        sig = hmac.new(self._signing_key(), b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_session_token(self, token: str | None, *, now_s: float | None = None) -> SessionClaims | None:
        if not token or not isinstance(token, str) or "." not in token or len(token) > 1024:
            return None
        b64, _, supplied_sig = token.partition(".")
        if not b64 or not supplied_sig:
            return None
        try:
            b64_bytes = b64.encode("ascii")
            supplied_sig_bytes = supplied_sig.encode("ascii")
        except UnicodeEncodeError:
            return None
        expected_sig_bytes = hmac.new(self._signing_key(), b64_bytes, hashlib.sha256).hexdigest().encode("ascii")
        if not hmac.compare_digest(supplied_sig_bytes, expected_sig_bytes):
            return None
        pad = "=" * (-len(b64) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(b64_bytes + pad.encode("ascii")).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict) or payload.get("v") != 1:
            return None
        addr = normalize_evm_address(payload.get("addr"))
        exp = int(payload.get("exp") or 0)
        iat = int(payload.get("iat") or 0)
        now = float(now_s if now_s is not None else time.time())
        if not addr or exp <= now:
            return None

        admin_wallets = get_admin_wallets()
        admin_set = {w.lower() for w in admin_wallets}
        if admin_set and addr.lower() not in admin_set:
            return None

        return SessionClaims(
            address=addr,
            issued_at_s=iat,
            expires_at_s=exp,
            is_admin=bool(admin_set and addr.lower() in admin_set),
            admin_lock_enabled=bool(admin_set),
        )


def discover_desk_testnet_wallet(data_root: Path) -> str | None:
    """Resolve unmasked Testnet executor address from env or shared ``attribution.json``."""
    env_addr = normalize_evm_address(os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS"))
    if env_addr and env_addr != "0x0000000000000000000000000000000000000000":
        return env_addr
    attr_path = data_root / "hl_testnet_attribution" / "attribution.json"
    if attr_path.is_file():
        try:
            doc = json.loads(attr_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                cand = normalize_evm_address(doc.get("account_address"))
                if cand and cand != "0x0000000000000000000000000000000000000000":
                    return cand
        except Exception:
            pass
    return None


def list_authorized_accounts(claims: SessionClaims, data_root: Path) -> list[dict[str, str]]:
    """Return selectable Hyperliquid accounts permitted for the active wallet session."""
    accounts: list[dict[str, str]] = [
        {
            "address": claims.address,
            "label": "Connected Wallet",
            "default_network": "mainnet",
            "source": "connected_wallet",
        }
    ]
    seen = {claims.address.lower()}
    if not claims.is_admin:
        return accounts

    for idx, watch_addr in enumerate(get_mainnet_watch_wallets(), start=1):
        if watch_addr.lower() not in seen:
            seen.add(watch_addr.lower())
            accounts.append(
                {
                    "address": watch_addr,
                    "label": f"Mainnet Watch #{idx}",
                    "default_network": "mainnet",
                    "source": "mainnet_watch",
                }
            )

    tn_addr = discover_desk_testnet_wallet(data_root)
    if tn_addr and tn_addr.lower() not in seen:
        seen.add(tn_addr.lower())
        accounts.append(
            {
                "address": tn_addr,
                "label": "Desk Testnet Executor",
                "default_network": "testnet",
                "source": "desk_testnet",
            }
        )
    return accounts


def can_access_address(claims: SessionClaims, target_address: str) -> bool:
    """Admins can inspect any valid address; self-wallet sessions can inspect only their own wallet."""
    norm = normalize_evm_address(target_address)
    if not norm:
        return False
    if claims.is_admin:
        return True
    return norm.lower() == claims.address.lower()


def _parse_perp_meta_ctxs(payload: Any) -> dict[str, dict[str, float]]:
    if not (isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], dict)):
        return {}
    universe = payload[0].get("universe") or []
    ctxs = payload[1] or []
    out: dict[str, dict[str, float]] = {}
    for u, ctx in zip(universe, ctxs, strict=False):
        if not (isinstance(u, dict) and isinstance(ctx, dict)):
            continue
        coin = str(u.get("name") or "").strip()
        if not coin:
            continue
        mark = _f(ctx.get("markPx"))
        oracle = _f(ctx.get("oraclePx"))
        funding_h = _f(ctx.get("funding"))
        out[coin] = {
            "mark_px": mark,
            "oracle_px": oracle,
            "funding_apr_pct": funding_h * 8760.0 * 100.0,
            "day_vol_usd": _f(ctx.get("dayNtlVlm")),
            "oi_usd": _f(ctx.get("openInterest")) * (mark if mark > 0 else oracle),
        }
    return out


def _parse_spot_px_map(payload: Any) -> dict[str, float]:
    out: dict[str, float] = {s: 1.0 for s in _USD_STABLES}
    if not (isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], dict)):
        return out
    tokens = payload[0].get("tokens") or []
    u_pairs = payload[0].get("universe") or []
    s_ctxs = payload[1] or []
    tok_idx_to_name = {
        int(t["index"]): str(t.get("name") or "").strip()
        for t in tokens
        if isinstance(t, dict) and t.get("index") is not None
    }
    for pair_u, s_ctx in zip(u_pairs, s_ctxs, strict=False):
        if not (isinstance(pair_u, dict) and isinstance(s_ctx, dict)):
            continue
        p_toks = pair_u.get("tokens") or []
        if len(p_toks) == 2 and int(p_toks[1]) == 0:
            b_name = tok_idx_to_name.get(int(p_toks[0]), "")
            m_px = _f(s_ctx.get("midPx")) or _f(s_ctx.get("markPx"))
            if b_name and m_px > 0:
                out[b_name] = m_px
    return out


class LiveDeskService:
    """Thread-safe on-demand fetcher with short TTL caching (zero background polling when idle)."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        pool_workers: int = 10,
        arb_deadline_s: float = 4.5,
    ) -> None:
        self._injected_client = http_client
        self._shared_client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._arb_deadline_s = max(0.2, float(arb_deadline_s))
        self._inflight_lock = threading.RLock()
        self._inflight_venues: dict[str, Future[dict[str, cds.DexMarketQuote]]] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(4, pool_workers), thread_name_prefix="hl-live-desk")

    def _client(self) -> httpx.Client:
        if self._injected_client is not None:
            return self._injected_client
        with self._client_lock:
            if self._shared_client is None:
                self._shared_client = httpx.Client(
                    timeout=httpx.Timeout(6.5, connect=3.5),
                    limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
                )
            return self._shared_client

    def _cache_get(self, key: str, ttl_s: float, now_mono: float) -> tuple[bool, Any, float]:
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is None:
                return False, None, 0.0
            age = max(0.0, now_mono - hit[0])
            if age <= ttl_s:
                return True, hit[1], age
            return False, None, age

    def _cache_put(self, key: str, value: Any, now_mono: float) -> None:
        with self._cache_lock:
            if len(self._cache) >= 128 and key not in self._cache:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                self._cache.pop(oldest_key, None)
            self._cache[key] = (now_mono, value)

    def _post_hl_info(self, info_url: str, body: dict[str, Any]) -> Any:
        resp = self._client().post(info_url, json=body)
        resp.raise_for_status()
        return resp.json()

    def _get_perp_meta(self, network: str, info_url: str, ttl_s: float, now_mono: float) -> dict[str, dict[str, float]]:
        cache_key = f"perp_meta:{network}"
        ok, cached, _ = self._cache_get(cache_key, ttl_s, now_mono)
        if ok and isinstance(cached, dict):
            return cached
        raw = self._post_hl_info(info_url, {"type": "metaAndAssetCtxs"})
        parsed = _parse_perp_meta_ctxs(raw)
        self._cache_put(cache_key, parsed, now_mono)
        return parsed

    def _get_spot_px_map(self, network: str, info_url: str, ttl_s: float, now_mono: float) -> dict[str, float]:
        cache_key = f"spot_meta:{network}"
        ok, cached, _ = self._cache_get(cache_key, max(ttl_s, 15.0), now_mono)
        if ok and isinstance(cached, dict):
            return cached
        raw = self._post_hl_info(info_url, {"type": "spotMetaAndAssetCtxs"})
        parsed = _parse_spot_px_map(raw)
        self._cache_put(cache_key, parsed, now_mono)
        return parsed

    def get_live_account(
        self,
        address: str,
        *,
        network: str = "mainnet",
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch live Hyperliquid Perp + Spot + Vaults + Open Orders + Recent Fills with 3–5s TTL cache."""
        norm_addr = normalize_evm_address(address)
        if not norm_addr:
            raise ValueError("Invalid Ethereum address")
        net = (network or "mainnet").strip().lower()
        if net not in {"mainnet", "testnet"}:
            raise ValueError(f"Unsupported network: {network}")

        ttl_s = live_cache_ttl_s()
        eff_ttl = min(1.5, ttl_s) if force else ttl_s
        now_mono = time.monotonic()
        cache_key = f"acct:{net}:{norm_addr.lower()}"
        ok, cached, age_s = self._cache_get(cache_key, eff_ttl, now_mono)
        if ok and isinstance(cached, dict):
            return {**cached, "cache_hit": True, "cache_age_s": round(age_s, 2), "cache_ttl_s": ttl_s}

        info_url = HL_MAINNET_INFO_URL if net == "mainnet" else HL_TESTNET_INFO_URL
        wall_now = float(now_s if now_s is not None else time.time())
        degraded_lock = threading.Lock()
        degraded_sections: list[str] = []

        def _mark_degraded(section: str) -> None:
            with degraded_lock:
                if section not in degraded_sections:
                    degraded_sections.append(section)

        def _tracked_info(section: str, payload: dict[str, Any], default: Any) -> Any:
            try:
                return self._post_hl_info(info_url, payload)
            except Exception as exc:
                logger.warning("live_desk section %s failed: %s", section, type(exc).__name__)
                _mark_degraded(section)
                return default

        def _best_effort_info(payload: dict[str, Any], default: Any) -> Any:
            try:
                return self._post_hl_info(info_url, payload)
            except Exception:
                return default

        # clearinghouseState and spotClearinghouseState are both equity-critical (especially on Unified Accounts).
        fut_ch = self._pool.submit(self._post_hl_info, info_url, {"type": "clearinghouseState", "user": norm_addr})
        fut_spot = self._pool.submit(
            self._post_hl_info, info_url, {"type": "spotClearinghouseState", "user": norm_addr}
        )
        fut_oo = self._pool.submit(_tracked_info, "open_orders", {"type": "frontendOpenOrders", "user": norm_addr}, None)
        fut_fills = self._pool.submit(_tracked_info, "recent_fills", {"type": "userFills", "user": norm_addr}, None)
        fut_vaults = self._pool.submit(_tracked_info, "vaults", {"type": "userVaultEquities", "user": norm_addr}, None)
        fut_subs = self._pool.submit(_tracked_info, "subaccounts", {"type": "subAccounts", "user": norm_addr}, None)
        fut_abs = self._pool.submit(_best_effort_info, {"type": "userAbstraction", "user": norm_addr}, "")
        fut_meta = self._pool.submit(self._get_perp_meta, net, info_url, ttl_s, now_mono)

        ch = fut_ch.result()
        if not isinstance(ch, dict):
            raise RuntimeError("Invalid clearinghouseState response")
        spot_raw = fut_spot.result()
        if not isinstance(spot_raw, dict):
            raise RuntimeError("Invalid spotClearinghouseState response")
        oo_raw = fut_oo.result()
        fills_raw = fut_fills.result()
        vaults_raw = fut_vaults.result()
        subs_raw = fut_subs.result()
        abs_raw = fut_abs.result()
        perp_meta: dict[str, dict[str, float]] = {}
        try:
            perp_meta = fut_meta.result() or {}
        except Exception:
            _mark_degraded("perp_meta")
            perp_meta = {}

        margin = ch.get("marginSummary") or ch.get("crossMarginSummary") or {}
        perps_eq = _f(margin.get("accountValue"))
        used_margin = _f(margin.get("totalMarginUsed"))
        total_ntl_pos = _f(margin.get("totalNtlPos"))
        withdrawable = _f(ch.get("withdrawable"))
        maint_margin = _f(ch.get("crossMaintenanceMarginUsed"))

        # Parse open Perp positions
        positions: list[dict[str, Any]] = []
        total_upnl = 0.0
        gross_ntl_calc = 0.0
        net_delta_usd = 0.0
        for item in ch.get("assetPositions") or []:
            pos = item.get("position") if isinstance(item, dict) else None
            if not isinstance(pos, dict):
                continue
            coin = str(pos.get("coin") or "").strip()
            szi = _f(pos.get("szi"))
            if not coin or abs(szi) <= 1e-12:
                continue
            entry_px = _opt_f(pos.get("entryPx"))
            ctx = perp_meta.get(coin, {})
            mark_px = _opt_f(ctx.get("mark_px"))
            oracle_px = _opt_f(ctx.get("oracle_px"))
            pos_val = abs(_f(pos.get("positionValue")))
            if pos_val <= 0 and mark_px and mark_px > 0:
                pos_val = abs(szi) * mark_px
            elif pos_val <= 0 and entry_px and entry_px > 0:
                pos_val = abs(szi) * entry_px
            if (mark_px is None or mark_px <= 0) and pos_val > 0 and abs(szi) > 0:
                mark_px = pos_val / abs(szi)

            upnl = _f(pos.get("unrealizedPnl"))
            roe_raw = _opt_f(pos.get("returnOnEquity"))
            lev_obj = pos.get("leverage") if isinstance(pos.get("leverage"), dict) else {}
            lev_type = str(lev_obj.get("type") or "cross")
            lev_val = _f(lev_obj.get("value"), 1.0)
            cum_fund = pos.get("cumFunding") if isinstance(pos.get("cumFunding"), dict) else {}

            total_upnl += upnl
            gross_ntl_calc += pos_val
            net_delta_usd += math.copysign(pos_val, szi)

            positions.append(
                {
                    "coin": coin,
                    "side": "LONG" if szi > 0 else "SHORT",
                    "szi": szi,
                    "entry_px": entry_px,
                    "mark_px": mark_px,
                    "oracle_px": oracle_px,
                    "liquidation_px": _opt_f(pos.get("liquidationPx")),
                    "position_value_usd": round(pos_val, 2),
                    "margin_used_usd": round(_f(pos.get("marginUsed")), 2),
                    "leverage_type": lev_type,
                    "leverage_value": round(lev_val, 2),
                    "unrealized_pnl_usd": round(upnl, 2),
                    "roe_pct": round(roe_raw * 100.0, 2) if roe_raw is not None else None,
                    "funding_apr_pct": round(_f(ctx.get("funding_apr_pct")), 2) if coin in perp_meta else None,
                    "cum_funding_since_open_usd": round(-_f(cum_fund.get("sinceOpen")), 2),
                    "cum_funding_all_time_usd": round(-_f(cum_fund.get("allTime")), 2),
                }
            )
        positions.sort(key=lambda r: (-abs(float(r["position_value_usd"])), str(r["coin"])))
        effective_gross_ntl = max(total_ntl_pos, gross_ntl_calc)

        # Parse Spot balances + Unified Account deduplication
        raw_balances = spot_raw.get("balances") or []
        has_non_usd_balance = any(
            isinstance(b, dict)
            and str(b.get("coin") or "").strip() not in ("", *_USD_STABLES)
            and _f(b.get("total")) > 1e-12
            for b in raw_balances
        )
        has_non_usd_fill_fee = isinstance(fills_raw, list) and any(
            isinstance(fl, dict)
            and str(fl.get("feeToken") or "USDC").strip().upper() not in ("", *_USD_STABLES)
            and abs(_f(fl.get("fee"))) > 1e-12
            for fl in fills_raw[:25]
        )
        spot_px_map: dict[str, float] = {s: 1.0 for s in _USD_STABLES}
        spot_px_failed = False
        if has_non_usd_balance or has_non_usd_fill_fee:
            try:
                spot_px_map = self._get_spot_px_map(net, info_url, ttl_s, now_mono)
            except Exception:
                _mark_degraded("spot_prices")
                if has_non_usd_balance:
                    spot_px_failed = True

        spot_balances: list[dict[str, Any]] = []
        spot_usdc_total = 0.0
        spot_usdc_hold = 0.0
        non_usdc_spot_usd = 0.0
        unpriced_spot_token = False
        for bal in raw_balances:
            if not isinstance(bal, dict):
                continue
            c_name = str(bal.get("coin") or "").strip()
            tot = _f(bal.get("total"))
            hold = _f(bal.get("hold"))
            if not c_name or tot <= 1e-12:
                continue
            px = 1.0 if c_name.upper() in _USD_STABLES else _f(spot_px_map.get(c_name))
            if px <= 0 and c_name in perp_meta:
                px = _f(perp_meta[c_name].get("mark_px"))
            val_usd = tot * px if px > 0 else None
            if c_name == "USDC":
                spot_usdc_total = tot
                spot_usdc_hold = hold
            elif val_usd is not None:
                non_usdc_spot_usd += val_usd
            else:
                unpriced_spot_token = True
            spot_balances.append(
                {
                    "coin": c_name,
                    "total": tot,
                    "hold": hold,
                    "available": max(0.0, tot - hold),
                    "mid_px_usd": px if px > 0 else None,
                    "value_usd": round(val_usd, 2) if val_usd is not None else None,
                    "entry_ntl_usd": _opt_f(bal.get("entryNtl")),
                }
            )
        spot_balances.sort(key=lambda r: (-(r["value_usd"] or 0.0), str(r["coin"])))

        abstraction = abs_raw.strip() if isinstance(abs_raw, str) else ""
        if abstraction:
            is_unified = abstraction in {"unifiedAccount", "portfolioMargin"}
        else:
            is_unified = withdrawable <= 0.0 and (
                (perps_eq <= 0.0 and (spot_usdc_hold > 0.0 or bool(positions)))
                or (spot_usdc_hold > 0.0 and perps_eq > 0.0 and spot_usdc_hold >= 0.9 * perps_eq)
            )

        # Parse Vaults (incl. HLP)
        vaults_failed = vaults_raw is None
        vaults: list[dict[str, Any]] = []
        vaults_total_usd = 0.0
        if isinstance(vaults_raw, list):
            for v in vaults_raw:
                if not isinstance(v, dict):
                    continue
                v_addr = str(v.get("vaultAddress") or "").strip()
                v_eq = _f(v.get("equity"))
                if not v_addr or v_eq <= 0.005:
                    continue
                vaults_total_usd += v_eq
                is_hlp = v_addr.lower() == HLP_VAULT_ADDRESS
                vaults.append(
                    {
                        "vault_address": v_addr,
                        "name": "HLP Vault" if is_hlp else f"Vault {v_addr[:6]}...{v_addr[-4:]}",
                        "is_hlp": is_hlp,
                        "equity_usd": round(v_eq, 2),
                        "locked_until_ms": int(v["lockedUntilTimestamp"]) if v.get("lockedUntilTimestamp") else None,
                    }
                )

        # Parse Subaccounts
        subaccounts: list[dict[str, Any]] = []
        if isinstance(subs_raw, list):
            for sa in subs_raw:
                if not isinstance(sa, dict):
                    continue
                sa_addr = str(sa.get("subAccountUser") or "").strip()
                sa_ch = sa.get("clearinghouseState") if isinstance(sa.get("clearinghouseState"), dict) else {}
                sa_ms = sa_ch.get("marginSummary") if isinstance(sa_ch.get("marginSummary"), dict) else {}
                sa_eq = _f(sa_ms.get("accountValue"))
                if sa_addr:
                    subaccounts.append(
                        {
                            "name": str(sa.get("name") or f"Sub {sa_addr[:6]}"),
                            "address": sa_addr,
                            "equity_usd": round(sa_eq, 2),
                        }
                    )

        spot_incomplete = spot_px_failed or unpriced_spot_token
        if is_unified:
            effective_perp_eq: float | None = (
                None if spot_incomplete else max(perps_eq, spot_usdc_total) + non_usdc_spot_usd
            )
            free_margin_usd = max(0.0, spot_usdc_total - spot_usdc_hold)
            spot_total_usd: float | None = None if spot_incomplete else spot_usdc_total + non_usdc_spot_usd
            total_net_worth_usd: float | None = (
                None
                if (effective_perp_eq is None or vaults_failed)
                else effective_perp_eq + vaults_total_usd
            )
        else:
            effective_perp_eq = perps_eq
            free_margin_usd = withdrawable if withdrawable > 0 else max(0.0, perps_eq - used_margin)
            spot_total_usd = None if spot_incomplete else spot_usdc_total + non_usdc_spot_usd
            total_net_worth_usd = (
                None
                if (spot_total_usd is None or vaults_failed)
                else perps_eq + spot_total_usd + vaults_total_usd
            )

        gross_leverage = (
            (effective_gross_ntl / effective_perp_eq)
            if (effective_perp_eq is not None and effective_perp_eq > 0.01)
            else 0.0
        )

        # Parse Resting Open Orders
        oo_failed = oo_raw is None
        open_orders: list[dict[str, Any]] = []
        if isinstance(oo_raw, list):
            for oo in oo_raw:
                if not isinstance(oo, dict):
                    continue
                coin = str(oo.get("coin") or "").strip()
                side_raw = str(oo.get("side") or "").upper()
                px = _f(oo.get("limitPx"))
                sz = _f(oo.get("sz"))
                orig_sz = _f(oo.get("origSz"), sz)
                tif = str(oo.get("tif") or "")
                otype = str(oo.get("orderType") or "Limit")
                ts_ms = int(oo.get("timestamp") or 0)
                open_orders.append(
                    {
                        "oid": oo.get("oid"),
                        "coin": coin,
                        "side": "BUY" if side_raw == "B" else "SELL" if side_raw == "A" else side_raw,
                        "limit_px": px,
                        "sz": sz,
                        "orig_sz": orig_sz,
                        "filled_sz": max(0.0, orig_sz - sz),
                        "notional_usd": round(px * sz, 2),
                        "order_type": otype,
                        "tif": tif,
                        "is_alo": tif.lower() == "alo" or "post only" in otype.lower(),
                        "reduce_only": bool(oo.get("reduceOnly")),
                        "is_trigger": bool(oo.get("isTrigger")),
                        "timestamp_ms": ts_ms,
                        "timestamp_utc": _fmt_utc_sec(ts_ms / 1000.0) if ts_ms > 0 else None,
                    }
                )
        open_orders.sort(key=lambda r: -int(r["timestamp_ms"] or 0))

        # Parse Latest Fills (top 25 newest), converting non-USD feeToken quantities to USD when priced
        recent_fills: list[dict[str, Any]] = []
        if isinstance(fills_raw, list):
            sorted_fills = sorted(
                (f for f in fills_raw if isinstance(f, dict)),
                key=lambda x: int(x.get("time") or 0),
                reverse=True,
            )[:25]
            for fl in sorted_fills:
                px = _f(fl.get("px"))
                sz = _f(fl.get("sz"))
                t_ms = int(fl.get("time") or 0)
                side_raw = str(fl.get("side") or "").upper()
                crossed = bool(fl.get("crossed"))
                coin_str = str(fl.get("coin") or "").strip()
                fee_raw = _f(fl.get("fee"))
                fee_token = str(fl.get("feeToken") or "USDC").strip() or "USDC"
                if fee_token.upper() in _USD_STABLES:
                    fee_px: float | None = 1.0
                elif fee_token in spot_px_map and spot_px_map[fee_token] > 0:
                    fee_px = spot_px_map[fee_token]
                elif fee_token in perp_meta and _f(perp_meta[fee_token].get("mark_px")) > 0:
                    fee_px = _f(perp_meta[fee_token].get("mark_px"))
                elif fee_token == coin_str and px > 0:
                    fee_px = px
                else:
                    fee_px = None
                fee_usd = round(fee_raw * fee_px, 4) if fee_px is not None else None
                recent_fills.append(
                    {
                        "tid": fl.get("tid"),
                        "oid": fl.get("oid"),
                        "coin": coin_str,
                        "dir": str(fl.get("dir") or ""),
                        "side": "BUY" if side_raw == "B" else "SELL" if side_raw == "A" else side_raw,
                        "px": px,
                        "sz": sz,
                        "notional_usd": round(px * sz, 2),
                        "fee_raw": round(fee_raw, 6),
                        "fee_usd": fee_usd,
                        "fee_token": fee_token,
                        "closed_pnl_usd": round(_f(fl.get("closedPnl")), 4),
                        "is_maker": not crossed,
                        "time_ms": t_ms,
                        "time_utc": _fmt_utc_sec(t_ms / 1000.0) if t_ms > 0 else None,
                    }
                )

        result: dict[str, Any] = {
            "observed_at_utc": _fmt_utc_sec(wall_now),
            "observed_at_ms": int(wall_now * 1000),
            "network": net,
            "account_address": norm_addr,
            "account_mode": abstraction or ("unifiedAccount" if is_unified else "standard"),
            "is_unified_account": is_unified,
            "degraded_sections": list(degraded_sections),
            "cache_hit": False,
            "cache_age_s": 0.0,
            "cache_ttl_s": ttl_s,
            "summary": {
                "total_net_worth_usd": round(total_net_worth_usd, 2) if total_net_worth_usd is not None else None,
                "perp_equity_usd": round(effective_perp_eq, 2) if effective_perp_eq is not None else None,
                "raw_perp_account_value_usd": round(perps_eq, 2),
                "free_margin_usd": round(free_margin_usd, 2),
                "withdrawable_usd": round(withdrawable, 2),
                "margin_used_usd": round(used_margin, 2),
                "maintenance_margin_usd": round(maint_margin, 2),
                "gross_notional_usd": round(effective_gross_ntl, 2),
                "net_delta_usd": round(net_delta_usd, 2),
                "gross_leverage": round(gross_leverage, 3),
                "unrealized_pnl_usd": round(total_upnl, 2),
                "spot_total_usd": round(spot_total_usd, 2) if spot_total_usd is not None else None,
                "spot_non_usdc_usd": None if spot_incomplete else round(non_usdc_spot_usd, 2),
                "vaults_equity_usd": None if vaults_failed else round(vaults_total_usd, 2),
                "open_positions_count": len(positions),
                "open_orders_count": None if oo_failed else len(open_orders),
            },
            "positions": positions,
            "open_orders": open_orders,
            "spot_balances": spot_balances,
            "vaults": vaults,
            "subaccounts": subaccounts,
            "recent_fills": recent_fills,
        }
        if not degraded_sections:
            self._cache_put(cache_key, result, now_mono)
        return result

    def get_live_arb_spreads(
        self,
        *,
        min_day_vol_usd: float = 250_000.0,
        limit: int = 80,
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch live Hyperliquid vs CEX + 5-DEX funding & basis spreads (cached 4–5s under single universe key)."""
        ttl_s = max(4.0, live_cache_ttl_s())
        eff_ttl = min(2.0, ttl_s) if force else ttl_s
        now_mono = time.monotonic()
        vol_floor = max(0.0, float(min_day_vol_usd))
        lim_n = max(1, int(limit))
        cache_key = "arb_spreads:all"

        def _filter_and_slice(all_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
            filtered = [
                {k: v for k, v in r.items() if not k.startswith("_")}
                for r in all_rows
                if float(r.get("_hl_vol_usd", 0.0)) >= vol_floor
                and (float(r.get("_venue_vol_usd", 0.0)) <= 0.0 or float(r.get("_venue_vol_usd", 0.0)) >= vol_floor * 0.4)
            ]
            return filtered[:lim_n], len(filtered)

        ok, cached, age_s = self._cache_get(cache_key, eff_ttl, now_mono)
        if ok and isinstance(cached, dict):
            rows_sliced, tot_cands = _filter_and_slice(list(cached.get("_all_rows") or []))
            return {
                "observed_at_utc": cached["observed_at_utc"],
                "observed_at_ms": cached["observed_at_ms"],
                "cache_hit": True,
                "cache_age_s": round(age_s, 2),
                "cache_ttl_s": ttl_s,
                "hl_markets_count": cached["hl_markets_count"],
                "venues_ok": cached["venues_ok"],
                "venues_failed": cached["venues_failed"],
                "total_candidates": tot_cands,
                "rows": rows_sliced,
                "count": len(rows_sliced),
            }

        wall_now = float(now_s if now_s is not None else time.time())
        client = self._client()

        venue_fetchers: dict[str, Callable[[httpx.Client], dict[str, cds.DexMarketQuote]]] = {
            "hyperliquid": cds.fetch_hyperliquid_quotes,
            "binance": cex.fetch_binance_live_quotes,
            "bybit": cex.fetch_bybit_live_quotes,
            "okx": lambda c: cex.fetch_okx_live_quotes(c, max_funding_requests=6),
            "lighter": cds.fetch_lighter_quotes,
            "extended": cds.fetch_extended_quotes,
            "dydx": cds.fetch_dydx_quotes,
            "paradex": cds.fetch_paradex_quotes,
        }

        quotes_by_venue: dict[str, dict[str, cds.DexMarketQuote]] = {}
        venues_ok: list[str] = []
        venues_failed: dict[str, str] = {}

        # Deduplicate per-venue in-flight futures so stalled upstream venues cannot pile up across polls.
        future_map: dict[Future[dict[str, cds.DexMarketQuote]], str] = {}
        with self._inflight_lock:
            for v_name, fn in venue_fetchers.items():
                existing = self._inflight_venues.get(v_name)
                if existing is not None and not existing.done():
                    future_map[existing] = v_name
                    continue
                fut = self._pool.submit(fn, client)
                self._inflight_venues[v_name] = fut

                def _cleanup_done(done_fut: Future[dict[str, cds.DexMarketQuote]], name: str = v_name) -> None:
                    with self._inflight_lock:
                        if self._inflight_venues.get(name) is done_fut:
                            self._inflight_venues.pop(name, None)

                fut.add_done_callback(_cleanup_done)
                future_map[fut] = v_name

        done_futs, not_done_futs = wait(future_map.keys(), timeout=self._arb_deadline_s)
        for fut in done_futs:
            v_name = future_map[fut]
            try:
                q_map = fut.result()
                quotes_by_venue[v_name] = q_map or {}
                if q_map:
                    venues_ok.append(v_name)
                else:
                    venues_failed[v_name] = "empty_response"
            except Exception as exc:
                quotes_by_venue[v_name] = {}
                venues_failed[v_name] = type(exc).__name__

        for fut in not_done_futs:
            v_name = future_map[fut]
            quotes_by_venue[v_name] = {}
            venues_failed[v_name] = "TimeoutError"

        hl_quotes = quotes_by_venue.get("hyperliquid") or {}
        all_rows: list[dict[str, Any]] = []

        for venue in ("binance", "bybit", "okx", "lighter", "extended", "dydx", "paradex"):
            other_quotes = quotes_by_venue.get(venue) or {}
            if not other_quotes or not hl_quotes:
                continue
            rt_cost_bps = LIVE_ARB_RT_COST_BPS.get(venue, 14.0)
            v_label = VENUE_LABELS.get(venue, venue)
            v_type = VENUE_TYPES.get(venue, "DEX")

            for coin in set(hl_quotes.keys()) & set(other_quotes.keys()):
                h = hl_quotes[coin]
                o = other_quotes[coin]
                if h.mark_px <= 0 or o.mark_px <= 0:
                    continue
                # Guard against symbol collisions (e.g. different tokens sharing a ticker)
                if abs(math.log(h.mark_px / o.mark_px)) > 0.05:
                    continue

                diff_apr = h.funding_apr_pct - o.funding_apr_pct
                abs_apr = abs(diff_apr)
                short_hl = diff_apr >= 0.0
                if short_hl:
                    direction = f"Short HL / Long {v_label}"
                    favorable_basis_bps = (h.mark_px - o.mark_px) / o.mark_px * 1e4
                else:
                    direction = f"Long HL / Short {v_label}"
                    favorable_basis_bps = (o.mark_px - h.mark_px) / h.mark_px * 1e4

                hourly_spread_bps = abs(h.funding_rate_h - o.funding_rate_h) * 1e4
                be_h = (rt_cost_bps / hourly_spread_bps) if hourly_spread_bps > 1e-9 else None

                all_rows.append(
                    {
                        "coin": coin,
                        "venue": venue,
                        "venue_label": v_label,
                        "venue_type": v_type,
                        "direction": direction,
                        "short_hl": short_hl,
                        "hl_mark_px": h.mark_px,
                        "venue_mark_px": o.mark_px,
                        "favorable_basis_bps": round(favorable_basis_bps, 2),
                        "hl_apr_pct": round(h.funding_apr_pct, 2),
                        "venue_apr_pct": round(o.funding_apr_pct, 2),
                        "spread_apr_pct": round(abs_apr, 2),
                        "rt_cost_bps": rt_cost_bps,
                        "breakeven_hours": round(be_h, 1) if (be_h is not None and be_h < 9999.0) else None,
                        "hl_vol_m": round(h.day_vol_usd / 1e6, 2),
                        "venue_vol_m": round(o.day_vol_usd / 1e6, 2),
                        "hl_oi_m": round(h.oi_usd / 1e6, 2),
                        "venue_oi_m": round(o.oi_usd / 1e6, 2),
                        "_hl_vol_usd": float(h.day_vol_usd),
                        "_venue_vol_usd": float(o.day_vol_usd),
                    }
                )

        all_rows.sort(key=lambda r: (-float(r["spread_apr_pct"]), -float(r["favorable_basis_bps"])))
        cache_payload: dict[str, Any] = {
            "observed_at_utc": _fmt_utc_sec(wall_now),
            "observed_at_ms": int(wall_now * 1000),
            "hl_markets_count": len(hl_quotes),
            "venues_ok": sorted(venues_ok),
            "venues_failed": venues_failed,
            "_all_rows": all_rows,
        }
        if hl_quotes:
            self._cache_put(cache_key, cache_payload, now_mono)
        sliced, tot_cands = _filter_and_slice(all_rows)
        return {
            "observed_at_utc": cache_payload["observed_at_utc"],
            "observed_at_ms": cache_payload["observed_at_ms"],
            "cache_hit": False,
            "cache_age_s": 0.0,
            "cache_ttl_s": ttl_s,
            "hl_markets_count": cache_payload["hl_markets_count"],
            "venues_ok": cache_payload["venues_ok"],
            "venues_failed": cache_payload["venues_failed"],
            "total_candidates": tot_cands,
            "rows": sliced,
            "count": len(sliced),
        }
