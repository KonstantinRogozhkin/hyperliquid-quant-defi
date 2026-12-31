"""What the Testnet executor must never send, asserted by meaning.

``test_executor_golden.py`` pins the exact calls of the same replay, but a snapshot is rewritten with every
intended change. These name the rule, so an update of the snapshots cannot take a protection with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_testnet_executor as ex
from tests.invariants.executor_replay import MIDS, T0_MS, run_spec
from tests.invariants.executor_scenarios import _spec

PAIRS = [{"BTC": 0.1, "SOL": -0.1}, {"ETH": 0.1, "HYPE": -0.1}]
TWO_PAIRS = {coin: weight for pair in PAIRS for coin, weight in pair.items()}


def _orders(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Every order the executor sent, whatever the exchange answered."""
    return [order for call in doc["calls"] if call[0] == "place_bulk_alo_orders" for order in call[1]]


@pytest.fixture
def replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    runs = iter(range(100))
    return lambda **over: run_spec(_spec(**over), tmp_path / f"run{next(runs)}", monkeypatch)


# --------------------------------------------------------------------------- the kill-switch


def test_a_kill_switch_only_shrinks_the_book(replay: Any) -> None:
    doc = replay(targets={"BTC": 0.45, "SOL": -0.45, "ETH": 0.45, "HYPE": -0.45}, account={"positions": {"BTC": 0.06, "SOL": -40.0, "ETH": 2.0}})
    assert doc["cycle"]["derisk_mode"] == "reduce_only" and _orders(doc)
    assert all(order["reduce_only"] for order in _orders(doc))


def test_derisk_leaves_room_for_positions_it_may_not_trade(replay: Any) -> None:
    """ETH belongs to another engine and holds 0.5x: the coins the executor trades must fit in the rest of 1.5x."""
    held = {"BTC": 0.06, "SOL": -40.0, "ETH": 2.0}
    doc = replay(targets={"BTC": 0.6, "SOL": -0.6}, account={"positions": held}, cycle={"foreign_coins": ["ETH"]}, limits={"max_single_coin_weight": 0.7})
    assert any(v.startswith("gross_leverage") for v in doc["cycle"]["violations"])
    left = {coin: abs(size) * MIDS[coin] for coin, size in held.items()}
    for order in _orders(doc):
        assert order["coin"] != "ETH" and order["reduce_only"]
        left[order["coin"]] -= order["sz"] * MIDS[order["coin"]]
    assert sum(left.values()) <= 1.5 * 0.95 * 10_000.0 * 1.005


def test_a_drawdown_on_a_stale_book_sends_nothing(replay: Any) -> None:
    account = {"equity_usd": 9_000.0, "positions": {"BTC": 0.008, "SOL": -5.33}}
    fresh = replay(account=account)
    assert fresh["cycle"]["derisk_mode"] == "flatten" and len(_orders(fresh)) >= 2
    old = {coin: [px * 0.9999, px * 1.0001, 3_600_000] for coin, px in MIDS.items()}
    stale = replay(account=account, book=old)
    reasons = " ".join(stale["cycle"]["violations"])
    assert "drawdown_limit" in reasons and "stale_feed" in reasons
    assert stale["cycle"]["derisk_mode"] == "none" and _orders(stale) == []


# --------------------------------------------------------------------------- old orders that may still rest


def test_a_coin_whose_cancel_failed_is_not_entered_or_chased(replay: Any) -> None:
    resting = {"coin": "BTC", "oid": 5, "side": "B", "limitPx": "99000", "sz": "0.01", "reduceOnly": False}
    doc = replay(account={"positions": {"BTC": 0.03}, "open_orders": [resting]}, venue={"cancel": ["raise"]})
    assert doc["cycle"]["cancel_failed_coins"] == ["BTC"]
    assert not [o for o in _orders(doc) if o["coin"] == "BTC" and not o["reduce_only"]]
    # The leg chase reads this list and must not buy the coin either.
    assert "BTC" in doc["cycle"]["entry_blocked_coins"]


@pytest.mark.parametrize(("resting_sz", "closes"), [("0.003", True), ("0.008", False)])
def test_a_flatten_never_closes_more_than_is_held(replay: Any, resting_sz: str, closes: bool) -> None:
    """The old reduce-only order may still fill: once it covers the position, a second close would open the other side."""
    resting = {"coin": "BTC", "oid": 5, "side": "A", "limitPx": "100500", "sz": resting_sz, "reduceOnly": True}
    doc = replay(
        targets={}, account={"equity_usd": 9_000.0, "positions": {"BTC": 0.008}, "open_orders": [resting]}, venue={"cancel": ["raise"]},
    )
    assert doc["cycle"]["derisk_mode"] == "flatten" and doc["cycle"]["cancel_failed_coins"] == ["BTC"]
    assert bool(_orders(doc)) is closes


# --------------------------------------------------------------------------- between two pairs of one cycle


@pytest.mark.parametrize(
    ("venue", "reason"),
    [({"breaker_at": 1}, "global_circuit_breaker"), ({"account_at": {"2": {"equity_usd": 9_200.0}}}, "drawdown_limit")],
    ids=["breaker", "drawdown"],
)
def test_a_halt_after_the_first_pair_keeps_the_second_out(replay: Any, venue: dict[str, Any], reason: str) -> None:
    assert {o["coin"] for o in _orders(replay(targets=TWO_PAIRS, cycle={"pair_groups": PAIRS}))} == set(TWO_PAIRS)
    doc = replay(targets=TWO_PAIRS, cycle={"pair_groups": PAIRS}, venue=venue)
    assert {o["coin"] for o in _orders(doc)} == {"BTC", "SOL"}
    (skipped,) = [e for e in doc["cycle"]["two_leg_sequential"]["events"] if e["unit"] == "ETH/HYPE"]
    assert skipped["reasons"][0].startswith(reason)


# --------------------------------------------------------------------------- the funding settlement


def test_the_settlement_minute_takes_exits_but_no_entries(replay: Any) -> None:
    at_settlement = T0_MS - T0_MS % 3_600_000 + 3_600_000 - 10_000
    book: dict[str, Any] = {"targets": {"BTC": 0.08, "SOL": -0.08}, "account": {"positions": {"BTC": 0.02}}, "limits": {"block_settlement_alo_blackout": True}}
    assert {(o["coin"], o["reduce_only"]) for o in _orders(replay(**book))} == {("BTC", True), ("SOL", False)}
    assert {(o["coin"], o["reduce_only"]) for o in _orders(replay(**book, now_ms=at_settlement))} == {("BTC", True)}


# --------------------------------------------------------------------------- a pair with one leg filled


@pytest.mark.parametrize("filled", ["BTC", "SOL"])
def test_a_naked_leg_is_chased_whichever_side_it_is_on(filled: str) -> None:
    ctrl = ex.PairExecutionController.from_pair_groups([{"BTC": 0.1, "SOL": -0.1}], equity_usd=10_000.0, opened_ms=T0_MS)
    positions = {"BTC": 1_000.0 if filled == "BTC" else 200.0, "SOL": -1_000.0 if filled == "SOL" else -200.0}
    (row,) = ctrl.evaluate_pair_states(T0_MS, positions)
    assert row["action"] == "chase_second_leg"
    assert row["chase_coin"] == ("SOL" if filled == "BTC" else "BTC")
