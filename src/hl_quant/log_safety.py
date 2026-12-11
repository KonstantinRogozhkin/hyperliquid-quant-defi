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
_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")

DEFAULT_MAX_LEN = 200


def redact_log_text(text: str) -> str:
    """Redact Telegram bot tokens and 64-hex keys, and mask 40-hex EVM addresses."""
    s = _BOT_TOKEN_RE.sub("bot[REDACTED]", text)
    s = _HEX64_RE.sub("0x[REDACTED_KEY]", s)
    return _EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", s)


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
