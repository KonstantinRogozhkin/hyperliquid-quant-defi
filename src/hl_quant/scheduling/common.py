"""Shared helpers of the worker scheduler: repository root, stderr redaction and env parsing."""

from __future__ import annotations

from pathlib import Path
import re
from hl_quant.common.env import env_bool, env_float
from hl_quant.common.redaction import redact_log_text


ROOT_DIR = Path(__file__).resolve().parents[3]


_WORKER_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_WORKER_BEARER_TOKEN_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE)
_WORKER_UW_KEY_RE = re.compile(r"(UW_API_KEY|UNUSUAL_WHALES_API_TOKEN)=\S+")
_WORKER_FINZDATA_KEY_RE = re.compile(r"(?:FINZDATA_API_KEY=\S+|\bfz_[A-Za-z0-9._-]{8,})")
_WORKER_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_WORKER_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")


def _redact_worker_error(raw: str) -> str:
    s = _WORKER_BOT_TOKEN_RE.sub("bot[REDACTED]", raw)
    s = _WORKER_BEARER_TOKEN_RE.sub("Bearer [REDACTED]", s)
    s = _WORKER_UW_KEY_RE.sub(r"\1=[REDACTED]", s)
    s = _WORKER_FINZDATA_KEY_RE.sub("FINZDATA_API_KEY=[REDACTED]", s)
    s = _WORKER_HEX64_RE.sub("0x[REDACTED_KEY]", s)
    s = _WORKER_EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", s)
    return redact_log_text(s)


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_BOX_BORDER_ONLY_RE = re.compile(r"^[\s─━═╭╮╰╯┌┐└┘┏┓┗┛╔╗╚╝+\-=_*│┃║]+$")
_ERROR_LINE_RE = re.compile(r"(Error:|Exception:|BadParameter|Invalid|No such option|Missing|UsageError|Traceback)")


def _extract_meaningful_stderr(raw_err: str, max_len: int = 240) -> str:
    """Strip ANSI escapes and Rich/Typer box borders so last_error shows the real failure."""
    cleaned: list[str] = []
    for raw_line in _ANSI_ESCAPE_RE.sub("", raw_err).splitlines():
        line = raw_line.strip().strip("│┃║").strip()
        if not line or _BOX_BORDER_ONLY_RE.match(line):
            continue
        cleaned.append(line)
    if not cleaned:
        return ""
    for line in reversed(cleaned):
        if _ERROR_LINE_RE.search(line):
            return _redact_worker_error(line)[:max_len]
    summary = " | ".join(cleaned[-2:]) if len(cleaned) >= 2 else cleaned[-1]
    return _redact_worker_error(summary)[:max_len]


def _env_float(name: str, default: float) -> float:
    """Scheduler float knob: :func:`hl_quant.common.env.env_float` (unparsable/non-finite -> default)."""
    return env_float(name, default)


def _env_flag(name: str, default: bool = False) -> bool:
    """Scheduler boolean knob: canonical :func:`hl_quant.common.env.env_bool`.

    Execution gates (``HL_ENABLE_TESTNET_EXECUTION``, ``HL_MM_TESTNET_LIVE``,
    ``HL_TESTNET_TWO_LEG_SEQUENTIAL``), stop/exit/pause risk toggles and ``HL_TELEGRAM_ENABLED``
    keep the legacy strict parsing (:func:`hl_quant.common.env.env_bool_strict`) instead.
    """
    return env_bool(name, default)
