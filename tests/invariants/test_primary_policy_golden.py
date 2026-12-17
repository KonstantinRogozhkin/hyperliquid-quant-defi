"""Golden snapshot of the live fund's tick under its own risk policy, and proof that the YAML policy is the same.

The scenarios of ``test_autopilot_golden`` run the allocator without a risk policy. These replay six of them
(picked for the widest spread of input files) with the policy of the live paper fund, so the snapshot covers
what the policy changes: limits, fixed targets, loss budget, reserve guard and the config hash in the state.

``config/portfolios/autopilot.yaml`` spells the same policy out (allocator, targets in order, every limit);
parsed with ``build_policy`` it must give an equal policy object and a byte-identical tick.

Regenerate only for an intentional change of the live fund's behavior::

    PRIMARY_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_primary_policy_golden.py
"""

from __future__ import annotations

from dataclasses import fields, replace
import json
import os
from pathlib import Path

import pytest
import yaml

from hl_quant.autopilot.portfolios.spec import build_policy
from hl_quant.autopilot.risk_budget import PRODUCTION_RISK_POLICY, PaperRiskPolicy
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


def yaml_policy() -> PaperRiskPolicy:
    """The policy written in the live fund's portfolio file."""
    doc = yaml.safe_load((REPO_CONFIG / "portfolios" / "autopilot.yaml").read_text(encoding="utf-8"))
    _, policy = build_policy(doc, "autopilot.yaml")
    return policy


def _render(name: str, root: Path, policy: PaperRiskPolicy) -> str:
    return render_scenario(load_scenario(INPUTS_DIR / f"{name}.json"), root, {"risk_policy": policy})


def test_yaml_policy_equals_production_policy() -> None:
    policy = yaml_policy()
    assert type(policy) is type(PRODUCTION_RISK_POLICY)
    # Field by field, the targets' order included: vars() of the policy goes into the fund's config hash.
    assert {f.name: getattr(policy, f.name) for f in fields(policy)} == vars(PRODUCTION_RISK_POLICY)
    assert policy == PRODUCTION_RISK_POLICY


@pytest.mark.parametrize("name", PRIMARY_SCENARIOS)
def test_primary_tick_golden(name: str, tmp_path: Path) -> None:
    actual = _render(name, tmp_path / "root", PRODUCTION_RISK_POLICY)
    golden_path = GOLDEN_DIR / f"{name}.txt"
    if UPDATE:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual != expected:
        mismatch = first_mismatch(json.loads(expected), json.loads(actual))
        assert mismatch is None, f"{name}: the live fund's tick drifted from its golden snapshot at {mismatch}"


@pytest.mark.parametrize("name", PRIMARY_SCENARIOS)
def test_yaml_policy_tick_is_bit_identical(name: str, tmp_path: Path) -> None:
    assert _render(name, tmp_path / "a", yaml_policy()) == _render(name, tmp_path / "b", PRODUCTION_RISK_POLICY)


@pytest.mark.parametrize(
    "change",
    [{"name": "fixed_v2"}, {"coin_cap": 0.01}, {"xs_cap": 0.10}, {"freeze_loss": 0.0001}, {"targets": "sorted"}],
    ids=lambda c: next(iter(c)),
)
def test_golden_tells_policies_apart(change: dict, tmp_path: Path) -> None:
    """Control: a policy one field away from the live one must not reproduce its snapshot."""
    if change.get("targets") == "sorted":
        change = {"targets": tuple(sorted(PRODUCTION_RISK_POLICY.targets))}
    name = PRIMARY_SCENARIOS[0]
    other = _render(name, tmp_path / "x", replace(PRODUCTION_RISK_POLICY, **change))
    assert other != (GOLDEN_DIR / f"{name}.txt").read_text(encoding="utf-8")
