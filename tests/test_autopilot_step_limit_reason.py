"""Regression: on an executed rebalance, a sleeve held above target by a per-rebalance step limit
must name that limit in ``weight_constraints_active[].clamp_reason`` instead of the
``deadband_or_step_constraint`` fallback (prod 2026-12-11 20:40 UTC: cex_dex 15.85% -> 9.85% vs
4.60% target under ``max_rebalance_step_weight=0.06``)."""

from __future__ import annotations

import pytest

from hl_quant.autopilot.tick import _rebalance_step_limit_reason


def _reason(sleeve: str = "cex_dex_paper", *, pre: float, tgt: float, unwind: float = 1.0, step: float = 0.0) -> str | None:
    return _rebalance_step_limit_reason(
        sleeve,
        pre_rebal_weight=pre,
        target_weight=tgt,
        max_single_step_unwind_frac=unwind,
        max_rebalance_step_weight=step,
    )


def test_prod_symmetric_step_clamp_is_named() -> None:
    assert _reason(pre=0.1585, tgt=0.0460, step=0.06) == "max_rebalance_step_6pct"


def test_decrease_within_step_cap_has_no_step_reason() -> None:
    assert _reason(pre=0.0985, tgt=0.0460, step=0.06) is None


def test_no_limits_configured_returns_none() -> None:
    assert _reason(pre=0.1585, tgt=0.0460) is None


@pytest.mark.parametrize("sleeve", ["tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"])
def test_step_clamp_exempt_reserves_are_not_blamed(sleeve: str) -> None:
    assert _reason(sleeve, pre=0.30, tgt=0.10, step=0.06) is None


def test_unwind_cap_alone_keeps_legacy_label() -> None:
    assert _reason(pre=0.20, tgt=0.05, unwind=0.70) == "max_single_step_unwind_70pct"


def test_binding_limit_wins_when_both_configured() -> None:
    # Excess 0.15: unwind 70% allows 0.105, step allows 0.06 -> the step clamp binds.
    assert _reason(pre=0.20, tgt=0.05, unwind=0.70, step=0.06) == "max_rebalance_step_6pct"
    # Excess 0.07: unwind 50% allows 0.035, step allows 0.06 -> the unwind cap binds.
    assert _reason(pre=0.12, tgt=0.05, unwind=0.50, step=0.06) == "max_single_step_unwind_50pct"
