"""Conservative Pendle PT looping (2.5x, 60% LTV) calculator for Yield Stack."""

from __future__ import annotations

from typing import Any

MIN_PT_LOOP_LIQUIDITY_USD = 2_000_000.0
MIN_PT_LOOP_DAYS = 20.0
PT_LOOP_LEVERAGE = 2.5
PT_LOOP_LIQ_BUFFER_PCT = 30.2
PT_LOOP_FRICTION_PCT = 0.40
PT_LOOP_MAX_BORROW_APR_PCT = 9.5
PT_LOOP_MIN_SPREAD_OVER_BORROW_PCT = 2.0
PT_LOOP_MIN_UPLIFT_PCT = 1.5
PT_LOOP_FLOOR_BORROW_APR_PCT = 4.5
LIMUSD_LOOP_LEVERAGE = 2.0
LIMUSD_LOOP_LIQ_BUFFER_PCT = 35.0
LIMUSD_LOOP_FRICTION_PCT = 0.35


def estimate_stable_borrow_apr_pct(
    *,
    hyperlend_usdc_apy_pct: float,
    morpho_feusd_apy_pct: float,
    hyperlend_usdc_utilization_pct: float | None,
    pt_chain: str = "",
    eth_fluid_lite_usdc_apy_pct: float = 0.0,
    arb_morpho_gtusdgp_apy_pct: float = 0.0,
) -> float:
    """Derive conservative chain-matched stable borrow APR (%) from live supply APY and util."""
    chain_lc = pt_chain.strip().lower()
    if chain_lc == "ethereum" and eth_fluid_lite_usdc_apy_pct > 0.0:
        return max(PT_LOOP_FLOOR_BORROW_APR_PCT, float(eth_fluid_lite_usdc_apy_pct) / 0.85)
    if chain_lc == "arbitrum" and arb_morpho_gtusdgp_apy_pct > 0.0:
        return max(PT_LOOP_FLOOR_BORROW_APR_PCT, float(arb_morpho_gtusdgp_apy_pct) / 0.85)
    supplies = [v for v in (float(hyperlend_usdc_apy_pct), float(morpho_feusd_apy_pct)) if v > 0.0]
    if not supplies:
        return max(PT_LOOP_FLOOR_BORROW_APR_PCT, 5.0)
    ref_supply = min(supplies) if chain_lc == "hyperevm" else max(supplies)
    util = max(0.75, min(0.95, float(hyperlend_usdc_utilization_pct or 0.0) / 100.0))
    return max(PT_LOOP_FLOOR_BORROW_APR_PCT, ref_supply / util)


def build_limusd_loop_row_kwargs(
    *,
    liminal_limusd_apy_pct: float,
    limusd_borrow_apr_pct: float,
    hlp_apr_pct: float,
    liquidity_usd: float = 0.0,
    borrow_pool_unavailable: bool = False,
) -> dict[str, Any] | None:
    """Return kwargs for a 2.0x LIMUSD loop row, or ``None`` when supply or borrow is not quoted.

    A loop that does not pay (or whose loan pool is unusable) stays in the snapshot as a blocked row at its real,
    possibly negative, net APR: that is what a loop already held earns.
    """
    if liminal_limusd_apy_pct == 0.0 or limusd_borrow_apr_pct <= 0.0:
        return None
    loop_net = liminal_limusd_apy_pct * LIMUSD_LOOP_LEVERAGE - limusd_borrow_apr_pct - LIMUSD_LOOP_FRICTION_PCT
    neg_carry_blocked = (
        (liminal_limusd_apy_pct - limusd_borrow_apr_pct) < PT_LOOP_MIN_SPREAD_OVER_BORROW_PCT
        or limusd_borrow_apr_pct > PT_LOOP_MAX_BORROW_APR_PCT
        or loop_net <= liminal_limusd_apy_pct + PT_LOOP_MIN_UPLIFT_PCT
    )
    blocked = neg_carry_blocked or borrow_pool_unavailable
    net = round(loop_net, 2)
    if neg_carry_blocked:
        rate_type = "Blocked (Neg-Carry LIMUSD Loop)"
    elif borrow_pool_unavailable:
        rate_type = "Blocked (Borrow Unavailable)"
    else:
        rate_type = "Variable (LIMUSD Loop)"
    return {
        "name": "Liminal Basis (LIMUSD) Loop 2x (HyperEVM)",
        "rate_type": rate_type,
        "gross_stacked_apr_pct": round(float(liminal_limusd_apy_pct) * LIMUSD_LOOP_LEVERAGE, 2),
        "capital_efficiency_pct": 100.0,
        "net_deposit_apr_pct": net,
        "spread_vs_hlp_pct": round(net - float(hlp_apr_pct), 2),
        "perp_leverage": LIMUSD_LOOP_LEVERAGE,
        "liq_buffer_pct": LIMUSD_LOOP_LIQ_BUFFER_PCT,
        "key_risks": (
            f"LIMUSD LOOP BLOCKED (borrow {limusd_borrow_apr_pct:.2f}% / net {loop_net:.2f}% vs unlev "
            f"{liminal_limusd_apy_pct:.2f}%); не лупить!"
            if blocked
            else f"2x LIMUSD loop (borrow ~{limusd_borrow_apr_pct:.2f}%, буфер {LIMUSD_LOOP_LIQ_BUFFER_PCT:.1f}%), "
            f"лимит borrow <= {PT_LOOP_MAX_BORROW_APR_PCT:.1f}%"
        ),
        "allocatable": not blocked,
        "issuer_group": "liminal",
        "chain": "HyperEVM",
        "borrow_apr_pct": round(float(limusd_borrow_apr_pct), 4),
        "liquidity_usd": round(float(liquidity_usd), 2),
    }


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
    hyperlend_usdc_utilization_pct: float | None,
    hlp_apr_pct: float,
    eth_fluid_lite_usdc_apy_pct: float = 0.0,
    arb_morpho_gtusdgp_apy_pct: float = 0.0,
    verified_borrow_apr_pct: float | None = None,
    verified_borrow_available_usd: float | None = None,
    min_verified_borrow_available_usd: float = 100_000.0,
) -> dict[str, Any] | None:
    """Return kwargs for ``YieldStackStrategyRow`` for a 2.5x Pendle PT loop, or ``None`` if ineligible.

    Until a real PT-specific borrow market and its available liquidity are verified
    (``verified_borrow_apr_pct`` > 0 and liquidity >= ``min_verified_borrow_available_usd``),
    the loop stays blocked (``allocatable=False``, ``rate_type="Blocked (Unverified PT Borrow)"``)
    and the synthetic cross-chain borrow proxy is kept strictly for diagnostics.
    """
    if pt_liq < MIN_PT_LOOP_LIQUIDITY_USD or pt_days < MIN_PT_LOOP_DAYS or pt_implied <= 0.0:
        return None
    borrow_verified = (
        verified_borrow_apr_pct is not None
        and float(verified_borrow_apr_pct) > 0.0
        and (
            verified_borrow_available_usd is None
            or float(verified_borrow_available_usd) >= float(min_verified_borrow_available_usd)
        )
    )
    if borrow_verified:
        borrow_apr = float(verified_borrow_apr_pct)  # type: ignore[arg-type]
    else:
        borrow_apr = estimate_stable_borrow_apr_pct(
            hyperlend_usdc_apy_pct=hyperlend_usdc_apy_pct,
            morpho_feusd_apy_pct=morpho_feusd_apy_pct,
            hyperlend_usdc_utilization_pct=hyperlend_usdc_utilization_pct,
            pt_chain=pt_chain,
            eth_fluid_lite_usdc_apy_pct=eth_fluid_lite_usdc_apy_pct,
            arb_morpho_gtusdgp_apy_pct=arb_morpho_gtusdgp_apy_pct,
        )
    unlev_net = max(0.0, float(pt_implied) - max(0.0, float(pt_drag)))
    loop_net = unlev_net * PT_LOOP_LEVERAGE - borrow_apr * (PT_LOOP_LEVERAGE - 1.0) - PT_LOOP_FRICTION_PCT
    neg_carry_blocked = (
        borrow_apr > PT_LOOP_MAX_BORROW_APR_PCT
        or (unlev_net - borrow_apr) < PT_LOOP_MIN_SPREAD_OVER_BORROW_PCT
        or loop_net <= unlev_net + PT_LOOP_MIN_UPLIFT_PCT
    )
    blocked = (not borrow_verified) or neg_carry_blocked
    clamped_net = round(max(0.0, loop_net), 2)
    if not borrow_verified:
        rate_type = "Blocked (Unverified PT Borrow)"
        risks = (
            f"PT LOOP BLOCKED: рынок займа и свободная ликвидность не подтверждены "
            f"(прокси-ставка {borrow_apr:.2f}%, расчёт {loop_net:.2f}% vs unlev {unlev_net:.2f}%); "
            f"держим PT без плеча!"
        )
    elif neg_carry_blocked:
        rate_type = "Blocked (Neg-Carry PT Loop)"
        risks = (
            f"PT LOOP BLOCKED (borrow {borrow_apr:.2f}% / net {loop_net:.2f}% vs unlev {unlev_net:.2f}%); "
            f"ликв. ${pt_liq / 1e6:.2f}M, не лупить!"
        )
    else:
        rate_type = "Fixed (Pendle PT Loop)"
        risks = (
            f"2.5x loop (60% LTV, borrow ~{borrow_apr:.2f}%, буфер {PT_LOOP_LIQ_BUFFER_PCT:.1f}%, "
            f"лимит borrow <= {PT_LOOP_MAX_BORROW_APR_PCT:.1f}%), ликв. ${pt_liq / 1e6:.2f}M, MTM при раннем выходе"
        )
    return {
        "name": f"Pendle {pt_sym} Loop 2.5x ({pt_chain}, {pt_days:.0f}d)",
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
        "borrow_apr_pct": round(borrow_apr, 4),
        "liquidity_usd": round(float(pt_liq), 2),
    }
