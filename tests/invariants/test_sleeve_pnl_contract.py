"""Invariant: every registered paper sleeve's P&L bridge reconciles with its equity.

The bridge used to dispatch on hard-coded strategy ids, so a sleeve running an existing engine
under a new id (the promoted alpha pool runs the xsec engine) fell into the carry branch and
reported 0 price P&L: components summed to -$6.6 against a +$580 net. Here every registry spec
with a paper-sleeve engine gets a ``state.json`` shaped like its engine's writer output, and its
bridge must reconcile. Registering a new sleeve is enough to put it under this check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.domain.sleeve_pnl import IO_READ_ENGINES, PNL_READER_ENGINES, read_sleeve_pnl
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY, StrategySpec
from hl_quant.hl_analytics_risk import _compute_row_pnl_bridge

START = 50_000.0
FUNDING = 40.0
PRICE = 300.0
COSTS = 25.0

# Writer-shaped ledgers per engine: (state keys, true price P&L). Equity is START + FUNDING + PRICE - COSTS.
_ENGINE_LEDGERS: dict[str, dict[str, Any]] = {
    "carry": {"cum_funding_usd": FUNDING, "cum_basis_mtm_usd": PRICE, "cum_costs_usd": COSTS},
    "fixed_rate": {"cum_funding_usd": FUNDING, "cum_mtm_usd": PRICE, "cum_costs_usd": COSTS},
    # stat-arb's cum_pair_pnl_usd already includes the pair's funding
    "pairs": {"cum_funding_usd": FUNDING, "cum_pair_pnl_usd": PRICE + FUNDING, "cum_costs_usd": COSTS},
    # micro-alpha's cum_funding_usd already includes settlement capture and hedge P&L
    "event": {
        "cum_funding_usd": FUNDING + 10.0,
        "cum_settlement_capture_usd": FUNDING,
        "cum_hedge_pnl_usd": 10.0,
        "cum_bounce_pnl_usd": PRICE - 10.0,
        "cum_costs_usd": COSTS,
    },
    "xsec": {"cum_funding_usd": FUNDING, "cum_price_pnl_usd": PRICE, "cum_costs_usd": COSTS},
    "listing": {"summary": {"funding_pnl_usd": FUNDING, "realized_pnl_usd": PRICE, "unrealized_pnl_usd": 0.0, "costs_usd": COSTS}},
}


def _paper_sleeves() -> list[StrategySpec]:
    return [spec for spec in STRATEGY_REGISTRY if spec.engine in PAPER_SLEEVE_ENGINES]


def test_every_paper_engine_has_a_reader_and_a_ledger_fixture() -> None:
    engines = {spec.engine for spec in _paper_sleeves()}
    assert engines <= PNL_READER_ENGINES | IO_READ_ENGINES, "paper engine without a state.json P&L reader"
    assert engines <= set(_ENGINE_LEDGERS), "add a writer-shaped ledger fixture for the new engine"


@pytest.mark.parametrize("spec", _paper_sleeves(), ids=lambda s: s.id)
def test_pnl_bridge_reconciles_for_every_paper_sleeve(tmp_path: Path, spec: StrategySpec) -> None:
    assert spec.engine is not None and spec.analytics_id is not None and spec.artifact_dir is not None
    equity = START + FUNDING + PRICE - COSTS
    state = {"starting_capital_usd": START, "equity_usd": equity, **_ENGINE_LEDGERS[spec.engine]}
    (tmp_path / spec.artifact_dir).mkdir(parents=True)
    (tmp_path / spec.artifact_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    bridge = _compute_row_pnl_bridge(
        tmp_path, spec.analytics_id, {"equity_usd": equity}, tier0_apr=0.0, parquet_cache={}
    )

    assert bridge["net_total_pnl_usd"] == pytest.approx(equity - START)
    assert bridge["gross_funding_usd"] + bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(FUNDING + PRICE)
    assert bridge["total_gross_income_usd"] + bridge["total_execution_costs_usd"] == pytest.approx(
        bridge["net_total_pnl_usd"]
    )


def test_unknown_engine_fails_loudly() -> None:
    with pytest.raises(ValueError, match="no state.json P&L reader"):
        read_sleeve_pnl("metamodel", {})


def test_xsec_ledger_without_price_key_is_residual() -> None:
    pnl = read_sleeve_pnl("xsec", {"cum_funding_usd": 5.0, "cum_costs_usd": 2.0})
    assert pnl.price_usd is None
    assert pnl.costs_usd == pytest.approx(2.0)
