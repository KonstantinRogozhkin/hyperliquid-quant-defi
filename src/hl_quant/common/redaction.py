"""Redaction of keys and tokens in text that leaves the process: log lines, job errors and API payloads."""

from __future__ import annotations

import re

_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_SK_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-[A-Za-z0-9_-]*-)?[A-Za-z0-9_-]{20,}\b")
_AIZA_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_UW_KEY_RE = re.compile(r"(?i)\bUW_API_KEY\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{4,}['\"]?")
_FINZDATA_KEY_RE = re.compile(r"(?i)\bFINZDATA_API_KEY\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{4,}['\"]?")
_FZ_TOKEN_RE = re.compile(r"\bfz_[A-Za-z0-9._-]{8,}")
_HLRO_TOKEN_RE = re.compile(r"\bhlro_[A-Za-z0-9._-]{8,}")
_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")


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
    if "fz_" in s:
        s = _FZ_TOKEN_RE.sub("fz_[REDACTED]", s)
    s_low = s.lower()
    if "bearer" in s_low:
        s = _BEARER_RE.sub("Bearer [REDACTED]", s)
    if "uw_api_key" in s_low:
        s = _UW_KEY_RE.sub("UW_API_KEY=[REDACTED]", s)
    if "finzdata_api_key" in s_low:
        s = _FINZDATA_KEY_RE.sub("FINZDATA_API_KEY=[REDACTED]", s)
    return s


def redact_log_text(text: str) -> str:
    """:func:`redact_secrets`, and mask 40-hex EVM addresses."""
    return _EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", redact_secrets(text))
