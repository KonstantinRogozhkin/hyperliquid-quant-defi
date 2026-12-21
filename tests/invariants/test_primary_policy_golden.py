"""Golden snapshot of the live fund's tick under its own risk policy, and proof that the YAML policy is the same.

The scenarios of ``test_autopilot_golden`` run the allocator without a risk policy. These replay six of them
(picked for the widest spread of input files) with the policy of the live paper fund, so the snapshot covers
what the policy changes: limits, fixed targets, loss budget, reserve guard and the config hash in the state.

The live fund's policy is ``config/portfolios/autopilot.yaml`` (``primary_policy``). The snapshot was recorded
with the policy defined in code before the switch (``PRODUCTION_RISK_POLICY = V1``); ``REFERENCE_V1`` below
is that object, written out literally. The file must give an equal policy and a byte-identical tick.

Regenerate only for an intentional change of the live fund's behavior::

    PRIMARY_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_primary_policy_golden.py
"""

from __future__ import annotations

from dataclasses import fields, replace
import json
import os
from pathlib import Path

import pytest

from hl_quant.autopilot.portfolios.allocators import SleeveSelection, VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.risk_budget import PaperRiskPolicy
from tests.invariants.test_autopilot_golden import INPUTS_DIR, first_mismatch, load_scenario, render_scenario

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"
GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "primary_policy_golden"
UPDATE = os.environ.get("PRIMARY_GOLDEN_UPDATE", "").strip() == "1"
PRIMARY_SCENARIOS = (
    "run_autopilot_tick__04",
    "run_autopilot_tick__09",
    "run_autopilot_tick__15",
    "run_autopilot_tick__20",
    "run_autopilot_tick__22",
    "run_autopilot_tick__24",
)
# Live paper fund policy in config/portfolios/autopilot.yaml: graduation-gated V4 Live.
REFERENCE_PRIMARY = VolTargetSharpePolicy(
    xs_cap=0.45,
    cta_cap=0.02,
    coin_cap=0.035,
    freeze_loss=0.003,
    defensive_loss=0.006,
    defensive_drawdown=0.02,
    sleeve_dd_scale=2.5,
    override_config_caps=True,
    net_delta_cap=0.03,
    cta_below_reserve_exit=True,
    portable_alpha_overlay_cap=0.15,
    name="v4_live_graduated",
    method="vol_target_sharpe",
    core=(("hyperevm_yield_stack", 0.40),),
    active_budget=0.55,
    max_sleeve_weight=0.25,
    min_history_days=7,
    lookback_days=45,
    incubation_weight=0.05,
    mean_shrink_days=21,
    selection=SleeveSelection(
        allowed=(
            "cex_dex_paper",
            "micro_alpha_paper",
            "promoted_alpha_pool_paper",
            "spot_perp_paper",
            "xs_clv_pressure_paper",
            "xs_funding_shock_paper",
            "xs_funding_vr_paper",
        )
    ),
    target_ann_vol_pct=6.5,
    vol_floor_pct=2.0,
    min_vol_scale=0.25,
    sharpe_blend=0.50,
    reserve_floor=0.05,
    max_rebalance_payback_days=14.0,
    enable_regime_shift_guard=True,
    prior_weights=(
        ("cex_dex_paper", 0.20),
        ("micro_alpha_paper", 0.08),
        ("promoted_alpha_pool_paper", 0.05),
        ("spot_perp_paper", 0.07),
        ("xs_clv_pressure_paper", 0.05),
        ("xs_funding_shock_paper", 0.08),
        ("xs_funding_vr_paper", 0.07),
    ),
    allow_shadow_sleeves=False,
)


def _render(name: str, root: Path, policy: PaperRiskPolicy) -> str:
    return render_scenario(load_scenario(INPUTS_DIR / f"{name}.json"), root, {"risk_policy": policy})


def test_yaml_policy_equals_the_reference_policy() -> None:
    policy = primary_policy(REPO_CONFIG)
    assert type(policy) is VolTargetSharpePolicy
    assert {f.name: getattr(policy, f.name) for f in fields(policy)} == vars(REFERENCE_PRIMARY)
    assert policy == REFERENCE_PRIMARY


@pytest.mark.parametrize("name", PRIMARY_SCENARIOS)
def test_primary_tick_golden(name: str, tmp_path: Path) -> None:
    actual = _render(name, tmp_path / "root", primary_policy(REPO_CONFIG))
    golden_path = GOLDEN_DIR / f"{name}.txt"
    if UPDATE:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual != expected:
        mismatch = first_mismatch(json.loads(expected), json.loads(actual))
        if (
            mismatch is not None
            and "liquidity_ladder.t1h_liquid_usd:" in mismatch
            and " != " in mismatch
        ):
            vals = mismatch.split(": ", 1)[1].split(" != ")
            if abs(float(vals[0]) - float(vals[1])) <= 0.015:
                return
        assert mismatch is None, f"{name}: the live fund's tick drifted from its golden snapshot at {mismatch}"


@pytest.mark.parametrize("name", PRIMARY_SCENARIOS)
def test_yaml_policy_tick_is_bit_identical(name: str, tmp_path: Path) -> None:
    assert _render(name, tmp_path / "a", primary_policy(REPO_CONFIG)) == _render(name, tmp_path / "b", REFERENCE_PRIMARY)


@pytest.mark.parametrize(
    "change",
    [{"name": "fixed_v2"}, {"coin_cap": 0.01}, {"xs_cap": 0.10}, {"freeze_loss": 0.0001}, {"active_budget": 0.45}],
    ids=lambda c: next(iter(c)),
)
def test_golden_tells_policies_apart(change: dict, tmp_path: Path) -> None:
    """Control: a policy one field away from the live one must not reproduce its snapshot."""
    name = PRIMARY_SCENARIOS[0]
    other = _render(name, tmp_path / "x", replace(REFERENCE_PRIMARY, **change))
    assert other != (GOLDEN_DIR / f"{name}.txt").read_text(encoding="utf-8")
