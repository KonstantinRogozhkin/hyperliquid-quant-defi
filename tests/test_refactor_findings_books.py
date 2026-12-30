"""Defects of the executor and of the paper books that the 2026-12-30 refactoring kept as they were."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.invariants.executor_replay import run_spec

# --------------------------------------------------------------------------- cycle: stranded leg, sibling orders


def _stranded_leg_spec(sibling_orders: list[dict[str, Any]]) -> dict[str, Any]:
    """A short ETH is held, its new hedge BTC may not be opened, and no order of the cycle survives the filters."""
    return {
        "account": {"equity_usd": 10_000.0, "free_margin_usd": 8_000.0, "positions": {"ETH": -0.5}},
        "targets": {"BTC": 0.15, "ETH": -0.15},
        "book": {"BTC": [99_995.0, 100_005.0, 0], "ETH": [2_499.5, 2_500.5, 0]},
        "cycle": {
            "blocked_entry_coins": ["BTC", "ETH"],
            "sleeve_id": "xs",
            "sibling_open_orders_by_subaccount": {"mm": sibling_orders},
        },
    }


def test_stranded_leg_is_unwound_when_a_sibling_subaccount_has_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    far = [{"coin": "SOL", "side": "B", "limitPx": "149.0", "sz": "1"}]
    out = run_spec(_stranded_leg_spec(far), tmp_path / "root", monkeypatch)
    assert "raised" not in out["cycle"], out["cycle"]
    orders = [o["order"] for o in out["cycle"]["orders"]]
    assert orders and all(o["coin"] == "ETH" and o["side"] == "buy" and o["reduce_only"] for o in orders)
    assert any("audit" in name for name in out["files"]), "the cycle left no audit record"


def test_stranded_leg_unwind_still_yields_to_a_crossing_sibling_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    crossing = [{"coin": "ETH", "side": "A", "limitPx": "2499.0", "sz": "1"}]
    out = run_spec(_stranded_leg_spec(crossing), tmp_path / "root", monkeypatch)
    assert "raised" not in out["cycle"], out["cycle"]
    assert out["cycle"]["orders"] == []
