"""Swap of a floating funding leg into a Pendle Boros fixed rate: one rule for a new pair and for a held one."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from hl_quant import hl_boros_fixed_funding as boros
from hl_quant.alpha.carry.spot_perp.models import SpotPerpPaperConfig
from hl_quant.apps.spot_perp.context import SpotTick
from hl_quant.common.num import as_float, as_int


@dataclass(frozen=True, slots=True)
class BorosLock:
    apr_pct: float  # coupon after the Boros fee
    maturity_ms: int
    margin_usd: float


def quote_boros_lock(
    bid: Mapping[str, Any],
    *,
    live_apr_pct: float,
    ewma_24h_apr_pct: float,
    perp_notional_usd: float,
    locked_capital_usd: float,
    collateral_apr_pct: float,
    tier0_apr_pct: float,
    cfg: SpotPerpPaperConfig,
    now_ms: int,
) -> BorosLock | None:
    """The lock on offer, or ``None`` when the pair should keep its floating rate.

    A lock runs for weeks and switches the funding exits off, so the fixed rate has to beat both what the pair earned
    over the last day and what it earns now: one low reading inside an hour is no reason to give up the floating rate.
    """
    maturity_ms = int(bid.get("maturity_ms") or 0)
    if maturity_ms > now_ms:
        days = (maturity_ms - now_ms) / 86_400_000.0
    else:
        days = max(7.0, as_float(bid.get("days_to_maturity"), 28.0))
        maturity_ms = now_ms + int(days * 86_400_000)
    if days < 7.0:
        return None
    margin_share = max(0.0, cfg.boros_margin_share)
    coupon = as_float(bid.get("fixed_bid_apr_pct")) - (cfg.boros_fee_drag_bps / 100.0) * (365.0 / days)
    # The coupon is net of the Boros fee already, and the perp leg does not trade when its rate is swapped.
    edge = (
        boros.compute_boros_ttm_lock_hurdle_apr(
            days, base_edge_apr_pct=cfg.boros_lock_min_edge_apr_pct, perp_rt_cost_bps=0.0, boros_fee_bps=0.0
        )
        if cfg.use_dynamic_boros_ttm_hurdle
        else cfg.boros_lock_min_edge_apr_pct
    )
    # The extra Boros margin is charged for the comparison only: the coupon itself is paid in full.
    if coupon / (1.0 + margin_share) - max(live_apr_pct, ewma_24h_apr_pct) < edge:
        return None
    margin_usd = round(perp_notional_usd * cfg.boros_margin_share, 2)
    if cfg.use_24h_ewma_roe_hurdle and cfg.require_capital_adjusted_hurdle:
        # The trade costs are sunk by now; what is left of the book's hurdle is the reserve rate and its buffer.
        roe = (coupon + collateral_apr_pct) * perp_notional_usd / max(locked_capital_usd + margin_usd, 1.0)
        if roe < tier0_apr_pct + cfg.locked_roe_buffer_apr_pct:
            return None
    return BorosLock(apr_pct=round(coupon, 2), maturity_ms=maturity_ms, margin_usd=margin_usd)


def floating_start_ms(pos: Mapping[str, Any], *, start_ms: int, now_ms: int, cfg: SpotPerpPaperConfig) -> int:
    """When the pair starts to earn the floating rate in ``(start_ms, now_ms]``: at the maturity of a lock inside it.

    Hyperliquid stamps a ``:00`` settlement a moment after the hour, and the one at maturity belongs to the lock.
    """
    maturity_ms = as_int(pos.get("boros_maturity_ms"), 0)
    if (
        cfg.enable_boros_fixed_lock
        and pos.get("rate_mode") == "boros_fixed"
        and as_float(pos.get("boros_locked_apr_pct")) > 0.0
        and 0 < start_ms < maturity_ms <= now_ms
    ):
        return min(now_ms, maturity_ms + 60_000)
    return start_ms


def rate_mode_row(tick: SpotTick, base: str, pos: dict[str, Any], action: str) -> dict[str, Any]:
    """Journal row of a switch between the floating funding and a Boros fixed rate (no perp or spot trade)."""
    maturity = datetime.fromtimestamp(as_int(pos.get("boros_maturity_ms"), 0) / 1000.0, tz=timezone.utc)
    return {
        "tick_ms": tick.ts_ms,
        "observed_at_utc": tick.obs_utc,
        "action": action,
        "base_symbol": base,
        "spot_pair": pos.get("spot_pair"),
        "notional_usd": round(as_float(pos.get("perp_notional_usd"), 0.0), 2),
        "margin_locked_usd": round(as_float(pos.get("boros_margin_usd"), 0.0), 2),
        "funding_apr_pct": as_float(pos.get("boros_locked_apr_pct"), 0.0),
        "cost_usd": 0.0,
        "reason": f"boros_fixed_until_{maturity:%Y-%m-%d}",
    }
