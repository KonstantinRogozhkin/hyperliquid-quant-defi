"""What rounds to zero is shown as an unsigned zero (AGENTS.md, Numeric Display Policy)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from hl_quant.common.num import round_shown, signed_shown
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload
from hl_quant.diagnostics.telemetry.risk_stress import build_risk_stress_payload

NOW_MS = 1_798_500_000_000


def _negative_zeros(node: Any, path: str = "$") -> list[str]:
    if isinstance(node, dict):
        return [hit for key, value in node.items() for hit in _negative_zeros(value, f"{path}.{key}")]
    if isinstance(node, (list, tuple)):
        return [hit for i, value in enumerate(node) for hit in _negative_zeros(value, f"{path}[{i}]")]
    return [path] if isinstance(node, float) and node == 0.0 and math.copysign(1.0, node) < 0.0 else []


def _doctor(root: Path, unattributed: float, *trades: dict[str, Any]) -> dict[str, dict[str, Any]]:
    invariants, _, _ = evaluate_system_invariants(
        root,
        window="24h",
        overview={"autopilot": {"gross_equity_usd": 250_000.0, "last_tick_ms": NOW_MS}},
        trades_payload={"trades": list(trades)},
        autopilot_attr={"unattributed_pnl_usd": unattributed, "sleeves": [], "rebalances": []},
        now_ms=NOW_MS,
    )
    return {inv["id"]: inv for inv in invariants}


def test_helpers_drop_only_the_sign_of_zero() -> None:
    assert [str(round_shown(v, 2)) for v in (-0.001, 0.001, -0.0, -0.006, 1.234)] == ["0.0", "0.0", "0.0", "-0.01", "1.23"]
    assert [signed_shown(v, 2) for v in (-0.001, 0.001, -0.006, 1.234, -7.0)] == ["0.00", "0.00", "-0.01", "+1.23", "-7.00"]


@pytest.mark.parametrize(("drift", "shown"), [(-0.001, "$0.00"), (0.0, "$0.00"), (-0.02, "$-0.02"), (3.0, "$+3.00")])
def test_inv01_names_a_reconciled_fund_without_a_signed_zero(tmp_path: Path, drift: float, shown: str) -> None:
    inv01 = _doctor(tmp_path, drift)["INV-01"]
    assert inv01["message"] == f"Autopilot accounting reconciled within ±$5.00 (unattributed {shown})"
    assert _negative_zeros(inv01) == []


def test_inv07_shows_a_trade_on_the_hour_without_a_signed_zero(tmp_path: Path) -> None:
    trade = {
        "status": "closed",
        "strategy_id": "micro_alpha_paper",
        "pair": "ETH",
        "closed_at_ms": NOW_MS - 1_000,
        "event_timing": {"opened_lag_sec": -0.02},
    }
    inv07 = _doctor(tmp_path, 0.0, trade)["INV-07"]
    assert inv07["message"].endswith("(worst lag 0.0s)")
    assert inv07["evidence"]["offending_trades"] == [{"pair": "ETH", "opened_lag_sec": -0.02}]  # the lag itself is kept
    assert _negative_zeros(inv07) == []


def test_fund_reports_have_no_signed_zero(tmp_path: Path) -> None:
    """A reconciled fund without reserves and books: every loss of the stress scenarios is a zero."""
    state = {
        "starting_capital_usd": 100_000.0,
        "gross_equity_usd": 100_000.0,
        "net_equity_usd": 100_000.0,
        "last_tick_ms": NOW_MS,
        "sleeve_allocations_usd": {"xs_funding_vr_paper": 100_000.0},
        "sleeve_cum_pnl_usd": {"xs_funding_vr_paper": 0.001},
        "actual_weights": {"xs_funding_vr_paper": 1.0},
    }
    path = tmp_path / "hl_autopilot" / "state.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(state), encoding="utf-8")

    attribution = build_autopilot_attribution_payload(tmp_path, window="itd", now_ms=NOW_MS)
    stress = build_risk_stress_payload(tmp_path)

    assert attribution["unattributed_pnl_usd"] == 0.0
    assert {s["portfolio_pnl_usd"] for s in stress["scenarios"]} == {0.0}
    assert _negative_zeros(attribution) == _negative_zeros(stress) == []
