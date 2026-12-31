"""Registry ``engine`` attribute and the strategy sets derived from it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant.autopilot.config import _EVENT_ALPHA_SLEEVES, _XSEC_ALPHA_SLEEVES
from hl_quant.diagnostics.doctor import _DIRECTIONAL_OR_RV_SLEEVES, _MARKET_NEUTRAL_SLEEVES
from hl_quant.diagnostics.telemetry.lookthrough import (
    CARRY_EXCESS_ROE_SLEEVES,
    _CARRY_STRESS_SLEEVES,
    _DISPERSION_STRESS_SLEEVES,
)
from hl_quant.domain.strategy_registry import StrategyRegistry, StrategySpec, engine_of
from hl_quant import hl_analytics_risk as ar
from hl_quant.portfolio.projection import XS_MOMENTUM_CLUSTER_SLEEVES
from tests.invariants.registry_golden import recorded

_XS = (
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
)


def test_engine_is_required_and_validated() -> None:
    with pytest.raises(ValueError, match="engine must be one of"):
        StrategyRegistry([StrategySpec(id="x_paper", artifact_dir="hl_x_paper")])
    with pytest.raises(ValueError, match="engine must be one of"):
        StrategyRegistry([StrategySpec(id="x_paper", engine="nope", artifact_dir="hl_x_paper")])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires artifact_dir"):
        StrategyRegistry([StrategySpec(id="x_paper", engine="xsec")])


def test_engine_lookup_accepts_canonical_alias_and_analytics_ids() -> None:
    assert engine_of("promoted_alpha_pool_paper") == "xsec"
    assert engine_of("spot_perp") == "carry"  # analytics id
    assert engine_of("mm_paper_queue") == "mm"
    assert engine_of("unknown_sleeve") is None


def test_unchanged_derived_sets_match_their_former_literals() -> None:
    xsec = (*_XS, "promoted_alpha_pool_paper")
    assert recorded(_XSEC_ALPHA_SLEEVES) == frozenset(xsec)
    assert recorded(XS_MOMENTUM_CLUSTER_SLEEVES) == xsec
    assert recorded(_EVENT_ALPHA_SLEEVES) == frozenset({"stat_arb_paper", "micro_alpha_paper", *xsec})
    assert recorded(_DIRECTIONAL_OR_RV_SLEEVES) == frozenset({"stat_arb_paper", "listing_short_paper", *xsec})
    carry = ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper")
    assert recorded(_CARRY_STRESS_SLEEVES) == carry
    assert recorded(CARRY_EXCESS_ROE_SLEEVES) == carry


def test_promoted_pool_joins_neutrality_and_dispersion_audits() -> None:
    # Legacy order kept; the promoted pool (xsec engine) is appended.
    assert recorded(_MARKET_NEUTRAL_SLEEVES)[-1] == "promoted_alpha_pool_paper"
    assert _MARKET_NEUTRAL_SLEEVES[:4] == ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper")
    assert "listing_short_paper" not in _MARKET_NEUTRAL_SLEEVES
    assert recorded(_DISPERSION_STRESS_SLEEVES) == (*_XS, "stat_arb_paper", "listing_short_paper", "promoted_alpha_pool_paper")


def test_readiness_payback_reads_promoted_pool_price_pnl(tmp_path: Path) -> None:
    """The promoted pool used to have no state.json in readiness and fell to funding/costs (payback 0)."""
    folder = tmp_path / "hl_promoted_alpha_pool_paper"
    folder.mkdir()
    folder.joinpath("state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_580.0,
                "cum_funding_usd": 34.0,
                "cum_price_pnl_usd": 596.0,
                "cum_costs_usd": 50.0,
            }
        ),
        encoding="utf-8",
    )
    rd, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {"id": "promoted_alpha_pool_paper", "days_tracked": 4, "sharpe_net": 2.0, "max_dd_net_pct": 1.0, "share_price_net": 1.0116},
    )
    explain = rd["axes_explain"]["payback"]
    assert explain["formula"] == "promoted_alpha_pool_gross_gain_over_costs"
    assert rd["axes"]["payback"] > 0.0
    assert "payback_zero" not in rd["binding_constraints"]
