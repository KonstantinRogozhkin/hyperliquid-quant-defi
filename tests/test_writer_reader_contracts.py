"""Readers that asked a document for a key its writer never had (audit of 2026-12-30).

A test that writes the document by hand only proves that the reader understands the test. Here every document comes
from its writer: the paper ticks are replayed from their recorded inputs (``tests/invariants/carry_golden.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics
from tests.invariants.carry_golden import INPUTS_DIR, load_scenario, render_scenario


def _book(scenario: str, root: Path, rel: str) -> dict[str, Any]:
    """The document a real paper tick leaves at ``root / rel``."""
    render_scenario(load_scenario(INPUTS_DIR / f"{scenario}.json"), root)
    return json.loads((root / rel).read_text(encoding="utf-8"))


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
