"""Conservative Pendle PT looping (2.0x, 50% LTV) calculator for Yield Stack."""

from __future__ import annotations

from typing import Any

MIN_PT_LOOP_LIQUIDITY_USD = 2_000_000.0
MIN_PT_LOOP_DAYS = 20.0
PT_LOOP_LEVERAGE = 2.0
PT_LOOP_LIQ_BUFFER_PCT = 35.9
PT_LOOP_FRICTION_PCT = 0.30
PT_LOOP_MAX_BORROW_APR_PCT = 9.5
PT_LOOP_MIN_SPREAD_OVER_BORROW_PCT = 2.0
PT_LOOP_MIN_UPLIFT_PCT = 1.5
PT_LOOP_FLOOR_BORROW_APR_PCT = 4.5


def estimate_stable_borrow_apr_pct(
    *,
    hyperlend_usdc_apy_pct: float,
    morpho_feusd_apy_pct: float,
    hyperlend_usdc_utilization_pct: float,
) -> float:
    """Derive conservative stable borrow APR (%) from live supply APY and pool utilization."""
    max_supply = max(0.0, float(morpho_feusd_apy_pct), float(hyperlend_usdc_apy_pct))
    if max_supply <= 0.0:
        return max(PT_LOOP_FLOOR_BORROW_APR_PCT, 5.0)
    util = max(0.75, min(0.95, float(hyperlend_usdc_utilization_pct or 0.0) / 100.0))
    return max(PT_LOOP_FLOOR_BORROW_APR_PCT, max_supply / util)


def build_pendle_pt_loop_row_kwargs(
    *,
    pt_sym: str,
    pt_chain: str,
    pt_group: str,
    pt_days: float,
    pt_liq: float,
    pt_implied: float,
    pt_drag: float,
    hyperlend_usdc_apy_pct: float,
    morpho_feusd_apy_pct: float,
    hyperlend_usdc_utilization_pct: float,
    hlp_apr_pct: float,
) -> dict[str, Any] | None:
    """Return kwargs for ``YieldStackStrategyRow`` for a 2.0x Pendle PT loop, or ``None`` if ineligible."""
    if pt_liq < MIN_PT_LOOP_LIQUIDITY_USD or pt_days < MIN_PT_LOOP_DAYS or pt_implied <= 0.0:
        return None
    borrow_apr = estimate_stable_borrow_apr_pct(
        hyperlend_usdc_apy_pct=hyperlend_usdc_apy_pct,
        morpho_feusd_apy_pct=morpho_feusd_apy_pct,
        hyperlend_usdc_utilization_pct=hyperlend_usdc_utilization_pct,
    )
    unlev_net = max(0.0, float(pt_implied) - max(0.0, float(pt_drag)))
    loop_net = unlev_net * PT_LOOP_LEVERAGE - borrow_apr - PT_LOOP_FRICTION_PCT
    blocked = (
        borrow_apr > PT_LOOP_MAX_BORROW_APR_PCT
        or (unlev_net - borrow_apr) < PT_LOOP_MIN_SPREAD_OVER_BORROW_PCT
        or loop_net <= unlev_net + PT_LOOP_MIN_UPLIFT_PCT
    )
    clamped_net = round(max(0.0, loop_net), 2)
    if blocked:
        rate_type = "Blocked (Neg-Carry PT Loop)"
        risks = (
            f"PT LOOP BLOCKED (borrow {borrow_apr:.2f}% / net {loop_net:.2f}% vs unlev {unlev_net:.2f}%); "
            f"ликв. ${pt_liq / 1e6:.2f}M, не лупить!"
        )
    else:
        rate_type = "Fixed (Pendle PT Loop)"
        risks = (
            f"2x loop (50% LTV, borrow ~{borrow_apr:.2f}%, буфер {PT_LOOP_LIQ_BUFFER_PCT:.1f}%, "
            f"лимит borrow <= {PT_LOOP_MAX_BORROW_APR_PCT:.1f}%), ликв. ${pt_liq / 1e6:.2f}M, MTM при раннем выходе"
        )
    return {
        "name": f"Pendle {pt_sym} Loop 2x ({pt_chain}, {pt_days:.0f}d)",
        "rate_type": rate_type,
        "gross_stacked_apr_pct": round(float(pt_implied) * PT_LOOP_LEVERAGE, 2),
        "capital_efficiency_pct": 100.0,
        "net_deposit_apr_pct": clamped_net,
        "spread_vs_hlp_pct": round(clamped_net - float(hlp_apr_pct), 2),
        "perp_leverage": PT_LOOP_LEVERAGE,
        "liq_buffer_pct": PT_LOOP_LIQ_BUFFER_PCT,
        "key_risks": risks,
        "allocatable": not blocked,
        "issuer_group": pt_group,
        "chain": pt_chain,
        "liquidity_usd": round(float(pt_liq), 2),
    }
