"""Contracts at the boundaries between model, pricing and execution."""

import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.tick_inputs import (
    _ACCELERATED_SLEEVES,
    _ALPHA_SLEEVES,
    _READINESS_SLEEVES,
    _TRADING_SLEEVES,
)


def test_registry_preserves_original_rebalance_order_and_readiness_aliases():
    # A new registry member must not silently change the baskets or summation order.
    alpha = (
        "spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "stat_arb_paper", "hip3_paper",
        "boros_paper", "micro_alpha_paper", "xsec_alpha_paper", "xs_funding_shock_paper",
        "xs_session_vol_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper",
        "promoted_alpha_pool_paper", "mm_as_sleeve", "metamodel_paper",
    )
    assert _ALPHA_SLEEVES == alpha
    assert _TRADING_SLEEVES == (*alpha, "crisis_cta")
    assert _ACCELERATED_SLEEVES == {
        "cross_dex_paper", "stat_arb_paper", "micro_alpha_paper", "xsec_alpha_paper",
        "xs_funding_shock_paper", "xs_session_vol_paper", "xs_clv_pressure_paper",
        "xs_funding_vr_paper", "promoted_alpha_pool_paper",
    }
    assert _READINESS_SLEEVES == {
        **{key: key for key in alpha[2:-2]},
        "spot_perp": "spot_perp_paper", "cross_dex": "cross_dex_paper", "metamodel": "metamodel_paper",
    }


def test_netting_only_credits_participating_trades_at_their_deployed_fraction():
    model = RebalanceCosts(
        AutopilotConfig(use_sleeve_maker_rebalance_costs=False, rebalance_cost_bps=10, min_rebalance_cost_deployed_frac=0),
        {"a": {"deployed_frac": 0.5}, "b": {"deployed_frac": 1.0}}, 100_000,
    )
    # Only half of the 20% rotation in a is deployed. Gross flow offsets 30% of this cost.
    savings = model.netting_savings(
        naive_cost_usd=15,
        act_w={"a": 0.1, "b": 0.3}, tgt_w={"a": 0.3, "b": 0.1},
        netting_doc={
            "estimated_fee_savings_usd": 100, "gross_flow_notional_usd": 10000,
            "netted_offset_usd": 3000, "participating_sleeves": ["a"],
        },
    )
    assert savings == pytest.approx(1.5)
