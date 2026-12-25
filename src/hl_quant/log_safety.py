"""Secret-safe exception summaries for ``logger.warning`` calls on best-effort paths.

Exceptions raised by exchange SDKs, HTTP clients, or file loaders can echo request
payloads, URLs, or file contents. Logging them verbatim would bypass the output-redaction
invariant from ``SECURITY.md`` (no raw exception text in logs without redaction), so every
swallowed-and-logged exception goes through :func:`safe_exc_summary` first.
"""

from __future__ import annotations

import re

_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_SK_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-[A-Za-z0-9_-]*-)?[A-Za-z0-9_-]{20,}\b")
_AIZA_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_UW_KEY_RE = re.compile(r"(?i)\bUW_API_KEY\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{4,}['\"]?")
_HLRO_TOKEN_RE = re.compile(r"\bhlro_[A-Za-z0-9._-]{8,}")
_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")

DEFAULT_MAX_LEN = 200


def redact_secrets(text: str) -> str:
    """Redact every key and token this project uses. One list for the logs and for the API payloads."""
    s = text
    if "bot" in s:
        s = _BOT_TOKEN_RE.sub("bot[REDACTED]", s)
    if len(s) >= 64:
        s = _HEX64_RE.sub("0x[REDACTED_KEY]", s)
    if "sk-" in s:
        s = _SK_KEY_RE.sub("sk-[REDACTED]", s)
    if "AIza" in s:
        s = _AIZA_KEY_RE.sub("AIza[REDACTED]", s)
    if "hlro_" in s:
        s = _HLRO_TOKEN_RE.sub("hlro_[REDACTED]", s)
    s_low = s.lower()
    if "bearer" in s_low:
        s = _BEARER_RE.sub("Bearer [REDACTED]", s)
    if "uw_api_key" in s_low:
        s = _UW_KEY_RE.sub("UW_API_KEY=[REDACTED]", s)
    return s


def redact_log_text(text: str) -> str:
    """:func:`redact_secrets`, and mask 40-hex EVM addresses."""
    return _EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", redact_secrets(text))


def safe_exc_summary(exc: BaseException, *, max_len: int = DEFAULT_MAX_LEN) -> str:
    """Return ``"<ExcType>: <redacted, truncated message>"`` for log lines (never a traceback)."""
    name = type(exc).__name__
    try:
        msg = str(exc)
    except Exception:  # intentional: a broken __str__ must not break the caller's fallback path
        msg = ""
    msg = " ".join(redact_log_text(msg).split())
    if len(msg) > max_len:
        msg = msg[: max(0, max_len - 3)] + "..."
    return f"{name}: {msg}" if msg else name
