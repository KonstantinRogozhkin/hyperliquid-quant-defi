"""Regressions: promoted_alpha_pool_paper P&L bridge, its INV-06 classification, Autopilot cost ratio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.hl_analytics_risk import _compute_row_pnl_bridge


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_promoted_pool_bridge_reads_xsec_engine_price_pnl(tmp_path: Path) -> None:
    """promoted_alpha_pool_paper runs the xsec engine: its bridge must use cum_price_pnl_usd, not 0."""
    _write_json(
        tmp_path / "hl_promoted_alpha_pool_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_580.0,
            "cum_funding_usd": 34.0,
            "cum_price_pnl_usd": 596.0,
            "cum_costs_usd": 50.0,
        },
    )
    bridge = _compute_row_pnl_bridge(
        tmp_path, "promoted_alpha_pool_paper", {"equity_usd": 50_580.0}, tier0_apr=0.0, parquet_cache={}
    )
    assert bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(596.0)
    assert bridge["net_total_pnl_usd"] == pytest.approx(580.0)
    assert bridge["total_gross_income_usd"] + bridge["total_execution_costs_usd"] == pytest.approx(
        bridge["net_total_pnl_usd"]
    )
    assert bridge["cost_to_gross_alpha_ratio"] == pytest.approx(round(50.0 / 630.0, 2))


def test_autopilot_cost_ratio_excludes_fund_fees(tmp_path: Path) -> None:
    """Mgmt/perf fees stay in the waterfall but not in the trading cost-to-alpha ratio."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 252_000.0,
            "net_equity_usd": 251_600.0,
            "cum_rebalance_cost_usd": 120.5,
            "cum_mgmt_fee_usd": 150.25,
            "cum_perf_fee_usd": 80.0,
            "accrued_perf_fee_usd": 49.25,
            "cum_tier0_lending_yield_usd": 400.0,
            "cum_hlp_savings_yield_usd": 100.0,
            "cta_state": {"cum_pnl_usd": 200.0},
        },
    )
    bridge = _compute_row_pnl_bridge(tmp_path, "autopilot", {}, tier0_apr=4.5)
    # Waterfall contract unchanged: entry_exit_fees bundles rebalance + mgmt + perf.
    assert bridge["entry_exit_fees_usd"] == -400.0
    gross_alpha = bridge["gross_funding_usd"] + bridge["gross_basis_or_pair_mtm_usd"]
    assert gross_alpha == pytest.approx(1620.5)
    assert bridge["cost_to_gross_alpha_ratio"] == pytest.approx(round(120.5 / 1620.5, 2))


def test_inv06_promoted_pool_low_cost_down_day_is_soft_warning(tmp_path: Path) -> None:
    """A zero-churn, low-cost losing day of the neutral promoted pool is directional noise, not cost burn."""
    now_ms = 1_796_050_000_000
    _write_parquet(
        tmp_path / "hl_promoted_alpha_pool_paper" / "trades.parquet",
        [
            {
                "action": "CLOSE",
                "ts_ms": now_ms - (i + 1) * 3_600_000,
                "coin": f"ALT{i}",
                "notional_usd": 5_000.0,
                "hours_held": 18.0,
                "round_trip_cost_usd": 5.0,
                "funding_pnl_usd": 0.5,
                "basis_pnl_usd": -25.0,
                "final_net_pnl_usd": -29.5,
                "exit_reason": "signal_flip",
            }
            for i in range(6)
        ],
    )
    invs, _, _ = evaluate_system_invariants(tmp_path, window="24h", now_ms=now_ms)
    inv06 = next(x for x in invs if x["id"] == "INV-06")
    offenders = {o["strategy_id"]: o for o in inv06["evidence"]["offenders"]}
    assert offenders["promoted_alpha_pool_paper"]["soft_warning"] is True
    assert inv06["severity"] == "warning"
