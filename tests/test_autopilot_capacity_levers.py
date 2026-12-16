"""Yield Stack issuer capacity and the CEXxDEX floor, as tuned on 2026-12-16."""

from __future__ import annotations

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap

# Live issuer groups on 2026-12-16 (best pool APR per group), Tier-0 at 7.31%.
T0_INFO = {
    "apr_pct": 7.31,
    "yield_stack_apr_pct": 10.35,
    "yield_stack_protocol_aprs": {
        "axis": 13.64,
        "tori": 11.15,
        "usdai": 11.02,
        "liminal": 10.18,
        "infinifi": 7.61,
        "ethena": 4.5,
    },
}


def test_stack_capacity_counts_credit_issuer_at_its_own_cap():
    """usdai holds 5%, so five 10% issuers place 45%, not 50% booked at the Tier-0 rate."""
    cfg = ap.AutopilotConfig(max_yield_stack_weight=0.50, max_single_protocol_yield_stack_weight=0.10)
    cap = _effective_yield_stack_cap(cfg, T0_INFO)
    assert cap == pytest.approx(0.45)
    apr, weights = _compute_yield_stack_blended_apr(cfg, T0_INFO, cap)
    assert sum(weights.values()) == pytest.approx(cap)
    assert weights["usdai"] == pytest.approx(0.05)
    assert "ethena" not in weights  # below Tier-0
    assert apr > 10.35  # no Tier-0 filler diluting the stack rate any more


def test_fifteen_percent_issuer_cap_fills_the_stack_with_higher_yield():
    cfg = ap.AutopilotConfig(max_yield_stack_weight=0.50, max_single_protocol_yield_stack_weight=0.15)
    cap = _effective_yield_stack_cap(cfg, T0_INFO)
    assert cap == pytest.approx(0.50)
    apr, weights = _compute_yield_stack_blended_apr(cfg, T0_INFO, cap)
    assert max(weights.values()) <= 0.15 + 1e-9
    assert weights["usdai"] <= 0.05 + 1e-9
    assert sum(weights.values()) == pytest.approx(0.50)
    assert apr == pytest.approx(11.5, abs=0.3)


def _cex_dex_book() -> dict[str, dict]:
    # One open pair: 14.6% of the sleeve deployed, as in production on 2026-12-16.
    return {
        "cex_dex_paper": {
            "active": True,
            "deployed_frac": 0.146,
            "positions_count": 1,
            "apr_pct": 8.48,
            "equity_usd": 100_690.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.2,
            "returns": [0.0003] * 24,
        },
        "hyperevm_yield_stack": {"active": True, "apr_pct": 10.35, "deployed_frac": 1.0, "returns": []},
    }


@pytest.mark.parametrize("ignore", [True, False])
def test_cex_dex_floor_does_not_follow_momentary_slot_usage(ignore: bool):
    cfg = ap.AutopilotConfig(
        sweep_all_idle_cash=True,
        enable_idle_sleeve_lending_sweep=True,
        enable_dynamic_idle_floor_release=True,
        min_healthy_cex_dex_weight=0.04,
        cex_dex_floor_ignores_deployment=ignore,
    )
    weight = ap.compute_autopilot_target_weights(_cex_dex_book(), cta_active=False, cfg=cfg)["cex_dex_paper"]
    if ignore:
        assert weight >= 0.04 - 1e-9
    else:
        # The old rule scaled the floor to the 14.6% deployment (about 1.2% NAV in production).
        assert weight < 0.04
