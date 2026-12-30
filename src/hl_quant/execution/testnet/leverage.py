"""Margin mode and leverage of a coin, set before the first entry."""

from __future__ import annotations

import logging
from typing import Any

from hl_quant.execution.contracts import ExchangeAdapter
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.violations import AccountSnapshot, AssetSpec, RiskLimits

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


def leverage_update_ok(upd: Any) -> bool:
    """True when a ``set_leverage`` adapter result reports success (top-level or SDK ``response``)."""
    if not isinstance(upd, dict) or upd.get("error"):
        return False
    resp = upd.get("response")
    return upd.get("status") == "ok" or (isinstance(resp, dict) and resp.get("status") == "ok")


def _entry_leverage_set(adapter: ExchangeAdapter, account: AccountSnapshot, spec: AssetSpec, limits: RiskLimits) -> bool:
    """Set the margin mode and leverage of a coin the rebalance did not plan: a new position gets the exchange default."""
    is_cross = not spec.only_isolated
    leverage = max(1, min(spec.max_leverage, limits.default_cross_leverage if is_cross else limits.default_isolated_leverage))
    if account.position_leverage.get(spec.coin) == ("cross" if is_cross else "isolated", leverage):
        return True
    try:
        return leverage_update_ok(adapter.set_leverage(spec.coin, leverage, is_cross=is_cross))
    except Exception as exc:
        # Intentional broad catch: whatever failed, the caller tries the next coin instead of an unknown leverage.
        _logger.warning("fallback_hedge_leverage_failed coin=%s: %s", spec.coin, safe_exc_summary(exc))
        return False
