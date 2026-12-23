"""Pure helpers for Hyperliquid Testnet MM ledger equity, abstraction, and halt checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import httpx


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


def read_ledger_halted(path: Path) -> tuple[bool, str]:
    """Fail-closed read of ``halted`` / ``halt_reason`` from an MM testnet ``ledger.json`` file."""
    if not path.is_file():
        return False, ""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True, "corrupt_mm_ledger_state"
    if not isinstance(doc, dict) or not isinstance(doc.get("halted"), bool):
        return True, "corrupt_mm_ledger_state"
    return doc["halted"], str(doc.get("halt_reason") or "")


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
