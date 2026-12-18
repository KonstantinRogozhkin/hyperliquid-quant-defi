"""A fixed-target profile keeps its sleeves out of the bleeding scale-up clamp (funding-shock stuck at 0.52%)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.sleeve_quality import _clamp_bleeding_sleeve_increases

FS = "xs_funding_shock_paper"
# Prod tick 2026-12-18 17:40 UTC: 4% fixed target halved by the drawdown brake to 2%, sleeve book
# underwater (55,195 < 98% of the 57,397 baseline), held at 0.52% from before portfolio V1.
SLEEVES = {
    FS: {"trailing_dd_pct": 5.15, "equity_usd": 55_195.0, "epoch_start_equity_usd": 57_397.0},
    "xsec_alpha_paper": {"trailing_dd_pct": 5.15, "equity_usd": 55_195.0, "epoch_start_equity_usd": 57_397.0},
}
TARGETS = {FS: 0.02, "xsec_alpha_paper": 0.02, "hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.51}
ACTUAL = {FS: 0.0052, "xsec_alpha_paper": 0.0052, "hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.5396}


def _cfg(**kw: object) -> AutopilotConfig:
    return replace(AutopilotConfig(), sleeve_dd_warn_pct=4.0, sleeve_dd_stop_pct=8.0, max_yield_stack_weight=0.45, **kw)


def test_model_sleeve_still_blocked_from_scaling_up_while_underwater() -> None:
    out, blocked = _clamp_bleeding_sleeve_increases(dict(TARGETS), ACTUAL, SLEEVES, cfg=_cfg())
    assert out[FS] == pytest.approx(0.0052)
    assert blocked[FS]["blocked_delta_w"] == pytest.approx(0.0148)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-4)


def test_fixed_profile_sleeve_reaches_its_braked_target() -> None:
    cfg = _cfg(fixed_sleeve_caps=((FS, 0.04),))
    out, blocked = _clamp_bleeding_sleeve_increases(dict(TARGETS), ACTUAL, SLEEVES, cfg=cfg)
    assert out[FS] == pytest.approx(0.02)
    assert FS not in blocked
    # A sleeve outside the fixed profile keeps the guard.
    assert out["xsec_alpha_paper"] == pytest.approx(0.0052)
    assert "xsec_alpha_paper" in blocked
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-4)
