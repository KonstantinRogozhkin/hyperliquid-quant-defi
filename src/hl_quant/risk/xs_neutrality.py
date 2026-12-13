"""Cross-sectional constraints carried from the paper signal to Testnet positions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.common.num import opt_finite_float
from hl_quant.portfolio.neutrality import Neutrality
from hl_quant.risk.violations import AccountSnapshot, PlannedOrder, effective_perp_equity_usd


def load_constraints(paths: list[Path]) -> Neutrality | None:
    """Enforce each contributing model's basis, including conflicting beta estimates."""
    limits: dict[str, float] = {}
    loadings: dict[str, dict[str, float]] = {}
    states = [read_json_safe(p) or {} for p in paths]
    for i, state in enumerate(states):
        metadata = state.get("post_fill_neutrality") or {}
        for key, raw in (metadata.get("limits") or {}).items():
            value = opt_finite_float(raw)
            if key == "dollar":
                limits[key] = min(limits.get(key, 1.0), max(0.0, value or 0.0))
                continue
            name = f"{key}:{i}"
            limits[name] = max(0.0, value or 0.0)
            mapping: dict[str, float] = {}
            for source in [*states, state]:
                for coin, pos in (source.get("positions") or {}).items():
                    coefficient = opt_finite_float(pos.get(key))
                    if coefficient is not None:
                        mapping[coin] = coefficient
            loadings[name] = mapping
    return Neutrality(limits, loadings) if limits else None


def check_account(
    guard: Neutrality,
    account: AccountSnapshot,
    bbo: dict[str, tuple[float, float, int]],
    foreign: set[str],
    orders: list[PlannedOrder] | None = None,
) -> dict[str, Any]:
    """Use actual sizes for both partial and complete fills, including unquoted positions."""
    quantities = dict(account.positions_sz)
    for order in orders or ():
        current = quantities.get(order.coin, 0.0)
        change = order.sz if order.side == "buy" else -order.sz
        if order.reduce_only:
            if change * current >= 0:
                continue
            change = math.copysign(min(abs(change), abs(current)), change)
        quantities[order.coin] = current + change
    signed = {}
    for coin, qty in quantities.items():
        if coin in foreign or abs(qty) < 1e-12:
            continue
        quote = bbo.get(coin)
        mark = (quote[0] + quote[1]) / 2 if quote else 0.0
        if mark <= 0 and (held := account.positions_sz.get(coin)):
            mark = abs(account.position_notional_usd.get(coin, 0.0) / held)
        signed[coin] = qty * mark if mark > 0 else math.nan
    return guard.check(signed, effective_perp_equity_usd(account))
