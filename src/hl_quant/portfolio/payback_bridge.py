"""Realized cumulative P&L attribution helpers for Autopilot payback cards."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hl_quant.common.num import as_float
from hl_quant.domain.strategy_registry import strategy_ids_by_engine

_RESERVE_SLEEVES = frozenset(
    {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
    }
)


def is_realized_carry_sleeve(sleeve_name: str) -> bool:
    """Return True for delta-neutral carry sleeves whose realized PnL belongs in earned carry."""
    return sleeve_name in strategy_ids_by_engine("carry")


def resolve_hlp_reserve_earned_usd(
    autopilot: Mapping[str, Any] | None,
    sleeve_cum_pnl: Mapping[str, Any],
    fallback_earned_usd: float,
) -> float:
    """Prefer realized HLP savings yield from the Autopilot ledger over linear extrapolation."""
    if isinstance(autopilot, Mapping) and "cum_hlp_savings_yield_usd" in autopilot:
        return max(0.0, as_float(autopilot.get("cum_hlp_savings_yield_usd"), 0.0))
    if "hlp_savings_reserve" in sleeve_cum_pnl:
        return max(0.0, as_float(sleeve_cum_pnl.get("hlp_savings_reserve"), 0.0))
    return fallback_earned_usd


def attribute_active_sleeve_pnl(
    s_name: str,
    *,
    sleeve_cum_pnl: Mapping[str, Any],
    attributed: set[str],
    alpha_by_sleeve: dict[str, float],
    sleeve_alpha_price_pnl: Mapping[str, float],
    b_carry: float,
    b_costs: float,
    b_open_c: float,
    live_ratio: float,
    hist_overlap: float,
) -> tuple[float, float, float]:
    """Return ``(earned_carry_delta, alpha_price_pnl_delta, sunk_fees_delta)`` for an active sleeve."""
    if s_name in sleeve_cum_pnl:
        realized = as_float(sleeve_cum_pnl.get(s_name), 0.0)
        attributed.add(s_name)
        if is_realized_carry_sleeve(s_name):
            return realized, 0.0, 0.0
        alpha_by_sleeve[s_name] = round(alpha_by_sleeve.get(s_name, 0.0) + realized, 2)
        return 0.0, realized, 0.0
    alpha_delta = 0.0
    if s_name in sleeve_alpha_price_pnl:
        alpha_delta = float(sleeve_alpha_price_pnl[s_name]) * live_ratio * hist_overlap
        alpha_by_sleeve[s_name] = round(alpha_by_sleeve.get(s_name, 0.0) + alpha_delta, 2)
    carry_delta = b_carry * live_ratio * hist_overlap
    sunk_delta = max(b_open_c * live_ratio, b_costs * live_ratio * hist_overlap)
    return carry_delta, alpha_delta, sunk_delta


def attribute_remaining_autopilot_pnl(
    autopilot: Mapping[str, Any] | None,
    sleeve_cum_pnl: Mapping[str, Any],
    attributed: set[str],
    alpha_by_sleeve: dict[str, float],
) -> tuple[float, float]:
    """Attribute realized cumulative PnL from sleeves currently at 0% weight.

    Returns ``(extra_earned_carry_usd, extra_alpha_price_pnl_usd)``.
    """
    extra_carry = 0.0
    extra_alpha = 0.0
    ap = autopilot if isinstance(autopilot, Mapping) else {}
    for reserve_key, cum_key in (
        ("tier0_lending_reserve", "cum_tier0_lending_yield_usd"),
        ("hlp_savings_reserve", "cum_hlp_savings_yield_usd"),
    ):
        if reserve_key not in attributed and cum_key in ap:
            extra_carry += max(0.0, as_float(ap.get(cum_key), 0.0))
            attributed.add(reserve_key)
    carry_ids = strategy_ids_by_engine("carry")
    for rem_s, rem_v in sorted(sleeve_cum_pnl.items()):
        if rem_s in attributed:
            continue
        rem_pnl = as_float(rem_v, 0.0)
        if abs(rem_pnl) <= 1e-6:
            continue
        if rem_s in carry_ids or rem_s in _RESERVE_SLEEVES:
            extra_carry += rem_pnl
        else:
            extra_alpha += rem_pnl
            alpha_by_sleeve[rem_s] = round(alpha_by_sleeve.get(rem_s, 0.0) + rem_pnl, 2)
    return extra_carry, extra_alpha
