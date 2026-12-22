"""Tests for conservative 2.0x Pendle PT looping in Yield Stack."""

from __future__ import annotations

import pytest

from hl_quant.hl_hyperevm_yield_stack import HyperEvmYieldInputs, build_hyperevm_yield_strategies
from hl_quant.portfolio.pt_loop import build_pendle_pt_loop_row_kwargs
from hl_quant.portfolio.yield_stack_mix import parse_instrument_quote


def test_pendle_pt_loop_2x_generates_lifted_fixed_lot() -> None:
    kwargs = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=96.0,
        pt_liq=2_500_000.0,
        pt_implied=13.27,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.01,
        morpho_feusd_apy_pct=4.80,
        hyperlend_usdc_utilization_pct=89.75,
        hlp_apr_pct=3.67,
        verified_borrow_apr_pct=4.80 / 0.8975,
        verified_borrow_available_usd=500_000.0,
    )
    assert kwargs is not None
    assert kwargs["allocatable"] is True
    assert kwargs["rate_type"] == "Fixed (Pendle PT Loop)"
    assert kwargs["perp_leverage"] == 2.5
    assert kwargs["liq_buffer_pct"] == 30.2
    assert kwargs["issuer_group"] == "axis"
    # unlev = 12.87, borrow = 4.80 / 0.8975 = 5.348%, net = 12.87*2.5 - 5.348*1.5 - 0.40 = 23.75%
    assert kwargs["net_deposit_apr_pct"] == pytest.approx(23.75, abs=0.05)

    quote = parse_instrument_quote(kwargs, "axis")
    assert quote.fixed is True
    assert quote.days_to_maturity == 96.0
    assert quote.group == "axis"


def test_pendle_pt_loop_allows_live_6_58_borrow_with_positive_spread() -> None:
    kwargs = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=96.0,
        pt_liq=2_270_000.0,
        pt_implied=13.27,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.01,
        morpho_feusd_apy_pct=5.91,
        hyperlend_usdc_utilization_pct=89.75,  # 5.91 / 0.8975 = 6.58% <= 9.5% and spread +6.29% >= 2.0%
        hlp_apr_pct=3.67,
        verified_borrow_apr_pct=5.91 / 0.8975,
        verified_borrow_available_usd=500_000.0,
    )
    assert kwargs is not None
    assert kwargs["allocatable"] is True
    assert kwargs["rate_type"] == "Fixed (Pendle PT Loop)"
    assert kwargs["net_deposit_apr_pct"] > 18.0


def test_pendle_pt_loop_blocks_when_borrow_exceeds_9_5_or_spread_too_thin() -> None:
    high_borrow = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=90.0,
        pt_liq=3_000_000.0,
        pt_implied=13.27,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.0,
        morpho_feusd_apy_pct=8.5,
        hyperlend_usdc_utilization_pct=85.0,  # 8.5 / 0.85 = 10.0% > 9.5%
        hlp_apr_pct=3.67,
        verified_borrow_apr_pct=10.0,
        verified_borrow_available_usd=500_000.0,
    )
    assert high_borrow is not None
    assert high_borrow["allocatable"] is False
    assert high_borrow["rate_type"] == "Blocked (Neg-Carry PT Loop)"

    thin_spread = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-thin",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=90.0,
        pt_liq=3_000_000.0,
        pt_implied=8.0,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.0,
        morpho_feusd_apy_pct=5.9,
        hyperlend_usdc_utilization_pct=89.0,  # borrow ~6.63%, spread ~0.97% < 2.0%
        hlp_apr_pct=3.67,
        verified_borrow_apr_pct=5.9 / 0.89,
        verified_borrow_available_usd=500_000.0,
    )
    assert thin_spread is not None
    assert thin_spread["allocatable"] is False
    assert thin_spread["rate_type"] == "Blocked (Neg-Carry PT Loop)"


def test_pendle_pt_loop_skips_illiquid_or_short_maturity() -> None:
    low_liq = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-tiny",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=60.0,
        pt_liq=1_500_000.0,
        pt_implied=14.0,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.0,
        morpho_feusd_apy_pct=4.0,
        hyperlend_usdc_utilization_pct=85.0,
        hlp_apr_pct=3.67,
    )
    short_dte = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-short",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=19.0,
        pt_liq=5_000_000.0,
        pt_implied=14.0,
        pt_drag=0.40,
        hyperlend_usdc_apy_pct=4.0,
        morpho_feusd_apy_pct=4.0,
        hyperlend_usdc_utilization_pct=85.0,
        hlp_apr_pct=3.67,
    )
    assert low_liq is None
    assert short_dte is None


def test_compute_yield_stack_strategies_includes_pt_loop_row() -> None:
    inp = HyperEvmYieldInputs(
        observed_at_ms=1_797_628_801_204,
        hype_mark_px=65.0,
        hype_funding_apr_pct=10.0,
        boros_hype_market_name="HYPE",
        boros_hype_fixed_bid_apr_pct=8.0,
        boros_hype_days_to_maturity=40.0,
        khype_apy_pct=1.9,
        khype_tvl_usd=500_000_000.0,
        sthype_apy_pct=1.85,
        sthype_tvl_usd=140_000_000.0,
        morpho_feusd_apy_pct=4.6,
        morpho_feusd_tvl_usd=12_000_000.0,
        hyperlend_khype_tvl_usd=160_000_000.0,
        felix_whype_tvl_usd=11_000_000.0,
        liminal_xhype_apy_pct=7.5,
        hlp_apr_pct=3.67,
        hlp_tvl_usd=135_000_000.0,
        hyperlend_usdc_apy_pct=4.0,
        hyperlend_usdc_utilization_pct=88.0,
        pendle_feed_ok=True,
        pendle_pt_markets=(
            {
                "symbol": "PT-sUSDx",
                "chain": "Ethereum",
                "issuer_group": "axis",
                "days_to_maturity": 96.0,
                "liquidity_usd": 2_270_000.0,
                "implied_apy_pct": 13.27,
                "bridge_roll_drag_pct": 0.40,
                "is_hype_lst": False,
            },
        ),
    )
    rows = build_hyperevm_yield_strategies(inp)
    names = [r.name for r in rows]
    assert "Pendle PT-sUSDx (Ethereum, 96d)" in names
    assert "Pendle PT-sUSDx Loop 2.5x (Ethereum, 96d)" in names
    loop_row = next(r for r in rows if "Loop 2.5x" in r.name)
    # No verified PT-specific borrow market/liquidity is wired yet -> must stay blocked.
    assert loop_row.allocatable is False
    assert loop_row.rate_type == "Blocked (Unverified PT Borrow)"
