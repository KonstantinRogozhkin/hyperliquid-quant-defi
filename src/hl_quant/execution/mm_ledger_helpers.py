"""Pure helpers for Hyperliquid Testnet MM ledger equity, abstraction, and halt checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable

import httpx

from hl_quant.common.num import opt_finite_float


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def account_equity_usd_by_mode(
    perp_state: dict[str, Any],
    spot_state: dict[str, Any] | None,
    *,
    account_mode: str | None = None,
    user_abstraction: str | None = None,
) -> float:
    """Account equity USD: avoid double-counting perp accountValue on Unified / Portfolio Margin accounts."""
    mode = str(user_abstraction if user_abstraction is not None else (account_mode or "")).strip()
    spot_usdc = 0.0
    for bal in (spot_state or {}).get("balances") or []:
        if isinstance(bal, dict) and str(bal.get("coin") or "").upper() == "USDC":
            spot_usdc += _f(bal.get("total"))
    if mode in {"unifiedAccount", "portfolioMargin"}:
        return spot_usdc
    margin = perp_state.get("marginSummary") if isinstance(perp_state, dict) else None
    return _f((margin or {}).get("accountValue")) + spot_usdc


def checked_account_equity_usd(
    perp_state: dict[str, Any], spot_state: Any, *, user_abstraction: str | None, net_flows_usd: float
) -> float:
    """Account equity from a readable ``spot_state``; raises ``RuntimeError`` when the reply cannot be booked.

    The exchange may answer HTTP 200 with ``null`` or an error object. Read as "no balance" it books a 100% loss and
    latches the drawdown halt. A unified account holds its whole equity in this reply, so a funded one must list USDC.
    """
    balances = spot_state.get("balances") if isinstance(spot_state, dict) else None
    if not isinstance(balances, list):
        raise RuntimeError("spotClearinghouseState unavailable for MM sub-account")
    usdc = [b for b in balances if isinstance(b, dict) and str(b.get("coin") or "").upper() == "USDC"]
    unified = str(user_abstraction or "").strip() in {"unifiedAccount", "portfolioMargin"}
    if any(opt_finite_float(b.get("total")) is None for b in usdc) or (unified and not usdc and net_flows_usd > 0.0):
        raise RuntimeError("spotClearinghouseState carries no USDC balance for MM sub-account")
    return account_equity_usd_by_mode(perp_state, spot_state, user_abstraction=user_abstraction)


CORRUPT_LEDGER = "corrupt_mm_ledger_state"


def _load_latch(path: Path) -> dict[str, Any] | None:
    """The ledger document, or ``None`` when it cannot be read or carries no boolean ``halted``."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("halted"), bool) else None


def read_ledger_halted(path: Path) -> tuple[bool, str]:
    """Fail-closed read of ``halted`` / ``halt_reason`` from an MM testnet ``ledger.json`` file."""
    if not path.is_file():
        return False, ""
    doc = _load_latch(path)
    if doc is None:
        return True, CORRUPT_LEDGER
    return doc["halted"], str(doc.get("halt_reason") or "")


def read_latch_for_update(path: Path, *, now_ms: int) -> tuple[bool, str]:
    """:func:`read_ledger_halted` for the writer about to replace the file.

    An unreadable ledger may have held a drawdown halt. The update rebuilds the file from the exchange, so the
    halt must go into the new file (only ``reset_halt`` clears it) and the unreadable one is kept for the operator.
    """
    if path.is_file() and _load_latch(path) is None:
        shutil.copy2(path, path.with_name(f"{path.name}.corrupt.{int(now_ms)}"))
    return read_ledger_halted(path)


def fetch_user_abstraction(
    query: Callable[[dict[str, Any]], Any],
    address: str,
    *,
    override: str | None = None,
) -> str:
    """Resolve account abstraction mode via ``userAbstraction`` info query, tolerating 400/404/422."""
    abstraction = str(override or "").strip()
    if abstraction:
        return abstraction
    try:
        ua_val = query({"type": "userAbstraction", "user": address})
        return ua_val.strip() if isinstance(ua_val, str) else ""
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in {400, 404, 422}:
            raise
        return ""
    except ValueError:
        return ""
