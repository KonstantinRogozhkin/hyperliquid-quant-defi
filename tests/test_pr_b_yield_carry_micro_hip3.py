"""Focused regression tests for PR-B: Yield Stack loops, CEXxDEX, micro-alpha, and HIP-3 unlock."""

from __future__ import annotations

import pytest

from hl_quant.domain.instruments import PRE_IPO_BASES
from hl_quant.portfolio.pt_loop import (
    PT_LOOP_LEVERAGE,
    build_limusd_loop_row_kwargs,
    build_pendle_pt_loop_row_kwargs,
    estimate_stable_borrow_apr_pct,
)


def test_chain_matched_pt_borrow_uses_ethereum_rate_not_hyperevm_spike() -> None:
    eth_b = estimate_stable_borrow_apr_pct(
        hyperlend_usdc_apy_pct=8.5,
        morpho_feusd_apy_pct=8.8,
        hyperlend_usdc_utilization_pct=80.0,
        pt_chain="Ethereum",
        eth_fluid_lite_usdc_apy_pct=4.5,
    )
    assert eth_b == pytest.approx(4.5 / 0.85, abs=0.01)
    assert eth_b < 6.0


def test_pendle_pt_loop_25x_and_limusd_loop_2x() -> None:
    assert PT_LOOP_LEVERAGE == 2.5
    pt_row = build_pendle_pt_loop_row_kwargs(
        pt_sym="PT-sUSDx",
        pt_chain="Ethereum",
        pt_group="axis",
        pt_days=90.0,
        pt_liq=5_000_000.0,
        pt_implied=13.0,
        pt_drag=0.4,
        hyperlend_usdc_apy_pct=9.0,
        morpho_feusd_apy_pct=9.0,
        hyperlend_usdc_utilization_pct=80.0,
        hlp_apr_pct=3.7,
        eth_fluid_lite_usdc_apy_pct=4.5,
        verified_borrow_apr_pct=4.5 / 0.85,
        verified_borrow_available_usd=500_000.0,
    )
    assert pt_row is not None and pt_row["allocatable"] is True and pt_row["perp_leverage"] == 2.5
    assert pt_row["net_deposit_apr_pct"] > 22.0

    lim_row = build_limusd_loop_row_kwargs(
        liminal_limusd_apy_pct=13.5,
        limusd_borrow_apr_pct=6.0,
        hlp_apr_pct=3.7,
        liquidity_usd=10_000_000.0,
    )
    assert lim_row is not None and lim_row["allocatable"] is True
    assert lim_row["net_deposit_apr_pct"] == pytest.approx(20.65, abs=0.05)

    # A loop that does not pay is quoted as blocked: its real APR still marks a loop already held.
    blocked = build_limusd_loop_row_kwargs(liminal_limusd_apy_pct=6.5, limusd_borrow_apr_pct=6.0, hlp_apr_pct=3.7)
    assert blocked is not None and blocked["allocatable"] is False and blocked["rate_type"].startswith("Blocked")
    assert blocked["net_deposit_apr_pct"] == pytest.approx(6.65) and blocked["borrow_apr_pct"] == 6.0
    assert build_limusd_loop_row_kwargs(liminal_limusd_apy_pct=6.5, limusd_borrow_apr_pct=0.0, hlp_apr_pct=3.7) is None


def test_oai_aliases_in_pre_ipo_bases() -> None:
    assert "OAI" in PRE_IPO_BASES and "OPENAI" in PRE_IPO_BASES
