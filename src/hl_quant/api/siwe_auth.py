"""EIP-4361 SIWE wallet authentication, HMAC sessions, read-only API tokens and account authorization.

Moved verbatim from ``hl_quant.live_desk`` (which stays a re-export facade):

- ``GET /api/v1/auth/nonce`` issues single-use, domain-bound stateless HMAC nonces (5m TTL).
- ``POST /api/v1/auth/verify`` recovers the EIP-191 signer via ``eth_account``, enforces
  ``HL_ADMIN_WALLETS`` when configured, rejects replays (bounded ``_used_nonces``, 429 on saturation) and
  mints an ``HttpOnly; SameSite=Strict`` HMAC session cookie.
- ``hlro_`` read-only API bearer tokens (domain-separated HMAC, ``jti`` revocation list).
- IDOR guard :func:`can_access_address` and the selectable account list of a session.

Security invariants: ``SECURITY.md`` section 3 and ``docs/threat-model.md`` T3.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlparse

from eth_account import Account
from eth_account.messages import encode_defunct
from eth_utils.address import to_checksum_address

# Log records keep the historical ``hl_quant.live_desk`` logger name (operators' log filters).
logger = logging.getLogger("hl_quant.live_desk")

SESSION_COOKIE_NAME = "hl_desk_session"
# HttpOnly cookie that keeps the last minted read-only API token so the signed-in wallet can view it again
# after a page reload without persisting it in JS-readable browser storage (SECURITY.md: no localStorage).
API_TOKEN_COOKIE_NAME = "hl_desk_api_token"
API_TOKEN_COOKIE_PATH = "/api/v1/auth"
DEFAULT_SESSION_TTL_S = 14 * 86_400  # 14 days
API_TOKEN_PREFIX = "hlro_"
DEFAULT_API_TOKEN_TTL_DAYS = 30
MAX_API_TOKEN_TTL_DAYS = 90
API_TOKEN_SCOPE = "stats:read"
NONCE_TTL_S = 300.0  # 5 minutes
MAX_ACTIVE_NONCES = 512

_EVM_ADDR_EXACT_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")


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


@dataclass(frozen=True, slots=True)
class ApiTokenClaims:
    address: str  # EIP-55 checksum address
    scope: str
    issued_at_s: int
    expires_at_s: int
    jti: str
    is_admin: bool
    admin_lock_enabled: bool


def extract_bearer_token(auth_header: str | None) -> str | None:
    """Extract bearer token from an HTTP ``Authorization`` header."""
    if not auth_header or not isinstance(auth_header, str):
        return None
    scheme, _, token = auth_header.strip().partition(" ")
    if scheme.lower() != "bearer":
        return None
    cleaned = token.strip()
    return cleaned or None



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


# Stands for "a list nobody can read": no checksummed address equals it, so it admits no wallet.
_NOBODY = "unreadable:HL_ADMIN_WALLETS"
_reported_admin_lists: set[str] = set()


def get_admin_wallets() -> list[str]:
    """The sign-in allowlist. Empty only when the variable is unset or blank (every wallet then sees its own account).

    A value that is set but holds no valid address admits nobody: a typo must not turn the closed mode into the open one.
    """
    raw = (os.environ.get("HL_ADMIN_WALLETS") or "").strip()
    wallets = parse_wallet_env_list(raw)
    entries = [part for part in re.split(r"[,\s]+", raw) if part]
    unreadable = sum(1 for part in entries if normalize_evm_address(part) is None)
    if raw and (unreadable or not wallets) and raw not in _reported_admin_lists:
        _reported_admin_lists.add(raw)
        logger.error(
            "HL_ADMIN_WALLETS: %d of %d entries are not 0x addresses and admit nobody%s",
            unreadable, len(entries), "" if wallets else "; every sign-in is refused until it is fixed",
        )
    return wallets or ([_NOBODY] if raw else [])


def get_mainnet_watch_wallets() -> list[str]:
    return parse_wallet_env_list(os.environ.get("HL_MAINNET_WATCH_ADDRESSES"))


def get_revoked_api_token_jtis() -> frozenset[str]:
    """Parse comma-separated revoked API token ``jti`` values from ``HL_REVOKED_API_TOKEN_JTIS``."""
    raw = os.environ.get("HL_REVOKED_API_TOKEN_JTIS", "")
    if not raw.strip():
        return frozenset()
    return frozenset(part.strip() for part in raw.split(",") if part.strip())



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
    if not re.fullmatch(r"[0-9]{1,20}", fields.get("chain id", "")):
        raise AuthError(400, "Missing or invalid SIWE Chain ID")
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
        self._warned_ephemeral = False

    def _signing_key(self) -> bytes:
        if self._explicit_secret:
            return self._explicit_secret.encode("utf-8")
        env_sec = os.environ.get("HL_AUTH_SECRET", "").strip()
        if env_sec:
            return env_sec.encode("utf-8")
        if not self._warned_ephemeral:
            self._warned_ephemeral = True
            logger.warning(
                "HL_AUTH_SECRET is unset: using an ephemeral per-process SIWE key, so wallet sessions and "
                "read-only API tokens are invalidated on every backend restart/redeploy. "
                "Set HL_AUTH_SECRET (openssl rand -hex 32) to keep them across restarts."
            )
        return self._ephemeral_secret

    def _sign_stateless_nonce(self, rand_hex: str, exp_hex: str, clean_domain: str, chain_id: int) -> str:
        msg = f"siwe-nonce:v2:{rand_hex}:{exp_hex}:{int(chain_id)}:{clean_domain}".encode("utf-8")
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
        mac_hex = self._sign_stateless_nonce(rand_hex, exp_hex, clean_domain, chain_id)  # 24 hex chars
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
        if not uri_raw:
            raise AuthError(400, "Missing SIWE URI")
        try:
            parsed_uri = urlparse(uri_raw)
        except ValueError as exc:
            raise AuthError(401, "Invalid SIWE URI") from exc
        if parsed_uri.scheme.lower() not in {"http", "https"} or not parsed_uri.netloc:
            raise AuthError(401, "Invalid SIWE URI")
        if clean_expected and parsed_uri.netloc.lower() != clean_expected:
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
            expected_mac = self._sign_stateless_nonce(rand_h, exp_h, nonce_domain_for_check, int(parsed["chain id"]))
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

        admin_wallets = get_admin_wallets()
        admin_set = {w.lower() for w in admin_wallets}
        if admin_set and recovered.lower() not in admin_set:
            raise AuthError(403, "Wallet is not authorized in HL_ADMIN_WALLETS")

        with self._lock:
            expired_used = [k for k, exp_v in self._used_nonces.items() if exp_v <= now]
            for k in expired_used:
                self._used_nonces.pop(k, None)
            if nonce in self._used_nonces:
                raise AuthError(401, "SIWE nonce has already been used")
            if len(self._used_nonces) >= max(MAX_ACTIVE_NONCES, 4096):
                raise AuthError(429, "SIWE verification replay cache saturated; retry after nonce expiry")
            self._used_nonces[nonce] = nonce_exp_s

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

    def mint_api_token(
        self,
        claims: SessionClaims,
        *,
        ttl_days: int = DEFAULT_API_TOKEN_TTL_DAYS,
        now_s: float | None = None,
    ) -> tuple[ApiTokenClaims, str]:
        """Mint a domain-separated, stateless read-only API bearer token for an authenticated SIWE session."""
        now = float(now_s if now_s is not None else time.time())
        clamped_days = max(1, min(int(ttl_days), MAX_API_TOKEN_TTL_DAYS))
        iat = int(now)
        exp = iat + clamped_days * 86_400
        jti = secrets.token_hex(8)
        raw_json = json.dumps(
            {
                "v": 1,
                "typ": "ro_api",
                "scope": API_TOKEN_SCOPE,
                "addr": claims.address,
                "iat": iat,
                "exp": exp,
                "jti": jti,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw_json).decode("ascii").rstrip("=")
        sig = hmac.new(self._signing_key(), b"ro-api-v1:" + b64.encode("ascii"), hashlib.sha256).hexdigest()
        api_claims = ApiTokenClaims(
            address=claims.address,
            scope=API_TOKEN_SCOPE,
            issued_at_s=iat,
            expires_at_s=exp,
            jti=jti,
            is_admin=claims.is_admin,
            admin_lock_enabled=claims.admin_lock_enabled,
        )
        return api_claims, f"{API_TOKEN_PREFIX}{b64}.{sig}"

    def verify_api_token(self, token: str | None, *, now_s: float | None = None) -> ApiTokenClaims | None:
        """Verify a read-only ``hlro_`` API bearer token and enforce ``HL_ADMIN_WALLETS``."""
        if (
            not token
            or not isinstance(token, str)
            or not token.startswith(API_TOKEN_PREFIX)
            or len(token) > 1024
        ):
            return None
        body = token[len(API_TOKEN_PREFIX) :]
        if "." not in body:
            return None
        b64, _, supplied_sig = body.partition(".")
        if not b64 or not supplied_sig:
            return None
        try:
            b64_bytes = b64.encode("ascii")
            supplied_sig_bytes = supplied_sig.encode("ascii")
        except UnicodeEncodeError:
            return None
        expected_sig_bytes = (
            hmac.new(self._signing_key(), b"ro-api-v1:" + b64_bytes, hashlib.sha256)
            .hexdigest()
            .encode("ascii")
        )
        if not hmac.compare_digest(supplied_sig_bytes, expected_sig_bytes):
            return None
        pad = "=" * (-len(b64) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(b64_bytes + pad.encode("ascii")).decode("utf-8"))
        except Exception:
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("v") != 1
            or payload.get("typ") != "ro_api"
            or payload.get("scope") != API_TOKEN_SCOPE
        ):
            return None
        addr = normalize_evm_address(payload.get("addr"))
        exp = int(payload.get("exp") or 0)
        iat = int(payload.get("iat") or 0)
        jti = str(payload.get("jti") or "")
        now = float(now_s if now_s is not None else time.time())
        if not addr or not jti or exp <= now:
            return None
        if jti in get_revoked_api_token_jtis():
            return None

        admin_wallets = get_admin_wallets()
        admin_set = {w.lower() for w in admin_wallets}
        if admin_set and addr.lower() not in admin_set:
            return None

        return ApiTokenClaims(
            address=addr,
            scope=API_TOKEN_SCOPE,
            issued_at_s=iat,
            expires_at_s=exp,
            jti=jti,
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


__all__ = [
    "API_TOKEN_COOKIE_NAME",
    "API_TOKEN_COOKIE_PATH",
    "API_TOKEN_PREFIX",
    "API_TOKEN_SCOPE",
    "DEFAULT_API_TOKEN_TTL_DAYS",
    "DEFAULT_SESSION_TTL_S",
    "MAX_ACTIVE_NONCES",
    "MAX_API_TOKEN_TTL_DAYS",
    "NONCE_TTL_S",
    "SESSION_COOKIE_NAME",
    "ApiTokenClaims",
    "AuthError",
    "NonceRecord",
    "SessionClaims",
    "SiweAuthManager",
    "can_access_address",
    "discover_desk_testnet_wallet",
    "extract_bearer_token",
    "get_admin_wallets",
    "get_mainnet_watch_wallets",
    "get_revoked_api_token_jtis",
    "list_authorized_accounts",
    "normalize_evm_address",
    "parse_siwe_message",
    "parse_wallet_env_list",
]
