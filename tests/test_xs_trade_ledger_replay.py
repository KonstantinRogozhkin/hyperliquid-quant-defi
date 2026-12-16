"""The XS paper trade log must replay to the positions held in state.json."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_xs_funding_shock_paper as xsfs
from hl_quant.apps.xsec.ledger_replay import (
    LEGACY_REPAIR_TAG,
    reconcile_positions,
    repair_legacy_resize_rows,
    replay_positions,
)
from tests.synthetic_xs import make_synthetic_market

T0 = 1_796_256_000_000
HOUR_MS = 3_600_000


@pytest.fixture(scope="module")
def shock_ledger(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Twelve hourly shock-sleeve rebalances with swinging marks: opens, adds, trims, stops, flips."""
    state_dir = tmp_path_factory.mktemp("ledger") / "hl_xs_funding_shock_paper"
    cfg = xsfs.default_xs_funding_shock_config()
    for i in range(12):
        ts = T0 + i * HOUR_MS
        ctxs, candles, funding = make_synthetic_market(ts, seed_offset=i * 7)
        for k, coin in enumerate(sorted(ctxs)):
            if coin != "BTC":
                ctxs[coin]["mark_px"] *= 1.0 + 0.03 * math.sin(i * 0.9 + k)
        xsfs.run_xs_funding_shock_paper_tick(
            state_dir=state_dir,
            cfg=cfg,
            now_ms=ts,
            live_ctxs=ctxs,
            candles_by_coin=candles,
            funding_by_coin=funding,
            force_rebalance=True,
        )
    rows = [{str(k): v for k, v in r.items()} for r in pd.read_parquet(state_dir / "trades.parquet").to_dict("records")]
    state = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    return rows, state


def test_shock_ledger_exercises_every_position_change(shock_ledger: tuple[list[dict[str, Any]], dict[str, Any]]) -> None:
    rows, state = shock_ledger
    actions = {r["action"] for r in rows}
    reasons = {r["exit_reason"] for r in rows}
    assert {"OPEN", "REBALANCE", "PARTIAL_CLOSE", "CLOSE"} <= actions
    assert {"per_coin_stop_loss", "per_coin_soft_trim", "signal_flip", "signal_flip_open"} <= reasons
    assert state["positions"]


def test_trade_log_replays_to_held_positions(shock_ledger: tuple[list[dict[str, Any]], dict[str, Any]]) -> None:
    rows, state = shock_ledger
    assert reconcile_positions(rows, state["positions"]) == []
    # Without the explicit quantities, action/side/notional/price alone must also reconcile.
    bare = [{k: v for k, v in r.items() if k not in {"qty_delta", "qty_after"}} for r in rows]
    assert reconcile_positions(bare, state["positions"]) == []


def test_explicit_qty_fields_match_position_after_each_fill(
    shock_ledger: tuple[list[dict[str, Any]], dict[str, Any]],
) -> None:
    rows, state = shock_ledger
    held: dict[str, float] = {}
    for row in sorted(rows, key=lambda r: r["ts_ms"]):
        held[row["coin"]] = held.get(row["coin"], 0.0) + row["qty_delta"]
        assert held[row["coin"]] == pytest.approx(row["qty_after"], rel=1e-9, abs=1e-12)
        side_sign = 1.0 if row["side"] == "long" else -1.0
        grows = row["action"] in {"OPEN", "REBALANCE"}
        assert math.copysign(1.0, row["qty_delta"]) == (side_sign if grows else -side_sign)
        assert abs(row["qty_delta"]) * row["price"] == pytest.approx(row["notional_usd"], abs=0.01)
        if row["action"] == "CLOSE":
            # A resize delta is new - old, and q0 + (q1 - q0) need not equal q1 in floating point, so
            # the summed deltas can miss the held qty by a few ulps. CLOSE removes the whole leg
            # (qty_after == 0), so the remaining sum must be float noise; reset it like the replay does.
            assert row["qty_after"] == 0.0
            assert held.pop(row["coin"]) == pytest.approx(0.0, abs=1e-9)
    assert held == pytest.approx({c: p["qty"] for c, p in state["positions"].items()})


def _as_legacy(row: dict[str, Any], *, keep_fee_split: bool) -> dict[str, Any]:
    """Shape a row the way builds before c159816 wrote it: every resize is REBALANCE."""
    out = {k: v for k, v in row.items() if k not in {"qty_delta", "qty_after", "is_trim"}}
    if row["action"] in {"PARTIAL_CLOSE", "REBALANCE"}:
        out["action"] = "REBALANCE"
        out["is_trim"] = None
        if not keep_fee_split:
            for key in ("entry_fee_usd", "entry_slippage_usd", "exit_fee_usd", "exit_slippage_usd"):
                out[key] = None
    return out


def test_legacy_trims_written_as_rebalance_break_replay_until_repaired(
    shock_ledger: tuple[list[dict[str, Any]], dict[str, Any]],
) -> None:
    rows, state = shock_ledger
    positions = state["positions"]
    trims = [r for r in rows if r["action"] == "PARTIAL_CLOSE"]

    # Fee split present: the replay tells trims from adds on its own.
    with_fees = [_as_legacy(r, keep_fee_split=True) for r in rows]
    assert reconcile_positions(with_fees, positions) == []

    # No fee split (the earliest builds): reading every REBALANCE as an add overstates positions.
    bare = [_as_legacy(r, keep_fee_split=False) for r in rows]
    assert reconcile_positions(bare, positions) != []

    fixed, report = repair_legacy_resize_rows(bare, positions)
    assert report.unresolved == []
    assert reconcile_positions(fixed, positions) == []
    assert sum(1 for r in fixed if r.get("ledger_repair") == LEGACY_REPAIR_TAG and r["action"] == "PARTIAL_CLOSE") == len(
        trims
    )
    # Costs are untouched by the relabel.
    assert sum(r["cost_usd"] for r in fixed) == pytest.approx(sum(r["cost_usd"] for r in rows))
    # Repair is idempotent.
    again, report2 = repair_legacy_resize_rows(fixed, positions)
    assert report2.inferred == 0 and report2.relabelled_by_fees == 0
    assert [r["action"] for r in again] == [r["action"] for r in fixed]


def test_repair_leaves_ambiguous_segments_unresolved() -> None:
    """Two equal legacy resizes (+x then -x, or -x then +x) end at the same quantity: do not guess."""
    base = {"coin": "ZEC", "side": "short", "price": 100.0, "cost_usd": 0.01, "is_trim": None}
    rows = [
        {**base, "ts_ms": 1, "action": "OPEN", "notional_usd": 1000.0},
        {**base, "ts_ms": 2, "action": "REBALANCE", "notional_usd": 200.0},
        {**base, "ts_ms": 3, "action": "REBALANCE", "notional_usd": 200.0},
    ]
    positions = {"ZEC": {"qty": -10.0, "last_mark_px": 100.0}}
    fixed, report = repair_legacy_resize_rows(rows, positions)
    assert report.inferred == 0
    assert report.unresolved and report.unresolved[0]["reason"] == "multiple_fits"
    assert [r["action"] for r in fixed] == ["OPEN", "REBALANCE", "REBALANCE"]


def test_flip_replays_close_then_open_in_the_same_tick() -> None:
    rows = [
        {"ts_ms": 1, "coin": "SOL", "action": "OPEN", "side": "long", "notional_usd": 500.0, "price": 50.0},
        {"ts_ms": 2, "coin": "SOL", "action": "CLOSE", "side": "long", "notional_usd": 520.0, "price": 52.0},
        {"ts_ms": 2, "coin": "SOL", "action": "OPEN", "side": "short", "notional_usd": 260.0, "price": 52.0},
    ]
    assert replay_positions(rows) == pytest.approx({"SOL": -5.0})


def test_rounding_bound_uses_each_fills_price() -> None:
    """Codex #276: 10.004 units opened at $1 ($10.00), 0.002 trimmed at $10 ($0.02), 10.002 held.

    The open row alone hides up to 0.01 units, so add and trim both fit: leave the row unresolved.
    """
    base = {"coin": "XYZ", "side": "long", "cost_usd": 0.0, "is_trim": None}
    rows = [
        {**base, "ts_ms": 1, "action": "OPEN", "notional_usd": 10.00, "price": 1.0},
        {**base, "ts_ms": 2, "action": "REBALANCE", "notional_usd": 0.02, "price": 10.0},
    ]
    positions = {"XYZ": {"qty": 10.002, "last_mark_px": 10.0}}
    fixed, report = repair_legacy_resize_rows(rows, positions)
    assert report.inferred == 0
    assert report.unresolved == [{"coin": "XYZ", "ts_ms": [2], "reason": "multiple_fits"}]
    assert [r["action"] for r in fixed] == ["OPEN", "REBALANCE"]
    assert "ledger_repair" not in fixed[1]

    # Reconciliation uses the same per-price bound: 0.01 units from the $1 open, 0.001 from the $10 resize.
    assert reconcile_positions(rows, {"XYZ": {"qty": 10.0095}}) == []
    (miss,) = reconcile_positions(rows, {"XYZ": {"qty": 10.02}})
    assert miss.coin == "XYZ" and miss.tolerance_qty == pytest.approx(0.011)


def test_close_constraint_uses_closing_price_and_explicit_qty() -> None:
    """A $0.01-rounded close at $100 hides 0.0001 units; a close with qty_delta hides nothing."""
    base = {"coin": "ABC", "side": "short", "cost_usd": 0.0, "is_trim": None}
    rows = [
        {**base, "ts_ms": 1, "action": "OPEN", "notional_usd": 1000.0, "price": 100.0},
        {**base, "ts_ms": 2, "action": "REBALANCE", "notional_usd": 300.0, "price": 100.0},
        {**base, "ts_ms": 3, "action": "CLOSE", "notional_usd": 700.0, "price": 100.0, "qty_delta": 7.0},
    ]
    fixed, report = repair_legacy_resize_rows(rows, {})
    assert report.unresolved == [] and report.inferred == 1
    assert fixed[1]["action"] == "PARTIAL_CLOSE" and fixed[1]["is_trim"] is True
