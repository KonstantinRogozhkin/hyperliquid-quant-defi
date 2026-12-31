"""Readers that asked a document for a key its writer never had (audit of 2026-12-30).

A test that writes the document by hand only proves that the reader understands the test. Here every document comes
from its writer: the paper ticks are replayed from their recorded inputs (``tests/invariants/carry_golden.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.autopilot.ai_council.packet import build_fund_state_packet
from hl_quant.autopilot.ai_council.validator import hold_weights, validate_allocation
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import RESERVE, PaperRiskPolicy
from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics
from tests.invariants import test_autopilot_golden as fund_golden
from tests.invariants.carry_golden import INPUTS_DIR, load_scenario, render_scenario


def _book(scenario: str, root: Path, rel: str) -> dict[str, Any]:
    """The document a real paper tick leaves at ``root / rel``."""
    render_scenario(load_scenario(INPUTS_DIR / f"{scenario}.json"), root)
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _fund(scenario: str, root: Path) -> dict[str, Any]:
    """The state a real fund tick publishes, under the live fund's risk policy."""
    recorded = fund_golden.load_scenario(fund_golden.INPUTS_DIR / f"{scenario}.json")
    doc = json.loads(fund_golden.render_scenario(recorded, root, {"risk_policy": PaperRiskPolicy()}))
    return doc["result"]["state"]


def test_stat_arb_beta_reaches_the_fund_beta(tmp_path: Path) -> None:
    """Without a measured beta the fund look-through takes the one the book computed for its open pairs."""
    book = _book("run_stat_arb_paper_tick__10", tmp_path, "paper/hl_stat_arb_paper/state.json")
    assert book["positions"] and book["ex_ante_beta_btc"] != 0.0
    fund = {
        "gross_equity_usd": 100_000.0,
        "sleeves": [{"name": "stat_arb_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 50.0}],
    }
    metrics = _compute_lookthrough_metrics(tmp_path / "paper", ap_st=fund, overview=None, analytics=None)
    assert metrics["net_btc_beta"] == pytest.approx(0.5 * book["ex_ante_beta_btc"], abs=1e-4)


def test_council_sees_the_hlp_lockup_of_the_fund(tmp_path: Path) -> None:
    state = _fund("run_autopilot_tick__06", tmp_path)
    hlp = "hlp_savings_reserve"
    assert state["risk_telemetry"]["hlp_lockup_active"] and state["actual_weights"][hlp] > 0.0
    packet = build_fund_state_packet(sleeves={}, state=state, cfg=AutopilotConfig(), ts_ms=state["last_tick_ms"])
    row = next(r for r in packet.sleeves if r.sleeve_id == hlp)
    assert row.lockup_hours_remaining == state["risk_telemetry"]["hlp_lockup_remaining_hours"] == 86.0
    # A model may not sell what the vault does not pay out yet.
    held = hold_weights(packet)
    sold = {**held, hlp: 0.0, RESERVE: held[RESERVE] + held[hlp]}
    assert any(v.startswith(f"lockup_violation:{hlp}") for v in validate_allocation(sold, packet, check_step_limit=False).violations)
    assert not any(v.startswith("lockup_violation") for v in validate_allocation(held, packet).violations)
