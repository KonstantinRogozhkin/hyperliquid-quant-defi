"""Secret-safe exception summaries for ``logger.warning`` calls on best-effort paths.

Exceptions raised by exchange SDKs, HTTP clients, or file loaders can echo request
payloads, URLs, or file contents. Logging them verbatim would bypass the output-redaction
invariant from ``SECURITY.md`` (no raw exception text in logs without redaction), so every
swallowed-and-logged exception goes through :func:`safe_exc_summary` first.
"""

from __future__ import annotations

from hl_quant.common.redaction import redact_log_text as redact_log_text

DEFAULT_MAX_LEN = 200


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
