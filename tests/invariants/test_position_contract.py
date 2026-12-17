"""Invariant: every book's open positions map through one explicit schema (``domain/positions``).

Readers used to guess each field through alias lists, so a new book whose writer named a field
differently was read with another book's keys. Every registry strategy shown on a page now needs
a :class:`PositionSchema`, and every paper sleeve's writer-shaped state (the golden fixture in
``tests/fixtures/position_contract/books.json``) must map to snapshots with a label and a
notional. Registering a new sleeve is enough to put it under this check.
"""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.domain.positions import (
    PositionSchema,
    has_position_schema,
    position_rows,
    position_schema,
    read_positions,
    snapshot_rows,
)
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY, StrategySpec
from hl_quant.hl_strategy_updates import read_strategy_positions

BOOKS = Path(__file__).resolve().parents[1] / "fixtures" / "position_contract" / "books.json"


def _books() -> dict[str, Any]:
    return json.loads(BOOKS.read_text(encoding="utf-8"))


def _paper_sleeves() -> list[StrategySpec]:
    return [spec for spec in STRATEGY_REGISTRY if spec.engine in PAPER_SLEEVE_ENGINES]


def _page_ids() -> list[str]:
    return [spec.analytics_id for spec in STRATEGY_REGISTRY if spec.analytics_id]


@pytest.mark.parametrize("pid", _page_ids())
def test_every_strategy_on_a_page_has_a_position_schema(pid: str) -> None:
    assert has_position_schema(pid), f"{pid}: add a PositionSchema naming its writer's keys"


def test_a_book_without_a_schema_fails_loudly() -> None:
    with pytest.raises(ValueError, match="no position schema"):
        snapshot_rows("combiner", [{"coin": "BTC"}])
    assert not has_position_schema("not_a_book")
    # A missing source document is an empty book, not an error.
    assert read_positions("xs_funding_vr_paper", None) == []


@pytest.mark.parametrize("spec", _paper_sleeves(), ids=lambda s: s.id)
def test_every_paper_sleeve_maps_to_labelled_sized_positions(spec: StrategySpec) -> None:
    files = _books()["files"]
    state = files.get(f"{spec.artifact_dir}/state.json")
    assert isinstance(state, dict), f"{spec.id}: add a writer-shaped state.json to {BOOKS.name}"
    snapshots = read_positions(spec.id, state)
    assert snapshots, f"{spec.id}: the fixture state has no open positions"
    for snap in snapshots:
        assert snap.label, f"{spec.id}: position without a label"
        assert snap.notional_usd is not None and snap.notional_usd >= 0.0, f"{spec.id}: {snap.label} has no notional"
    # The analytics id resolves to the same schema as the canonical id.
    assert spec.analytics_id is not None
    assert position_schema(spec.analytics_id) == position_schema(spec.id)


def _schema_keys(schema: PositionSchema) -> set[str]:
    keys: set[str] = set(schema.coins)
    for f in fields(PositionSchema):
        value = getattr(schema, f.name)
        if isinstance(value, str):
            keys.add(value)
    return keys


def test_schemas_name_keys_their_writers_actually_write(tmp_path: Path) -> None:
    """Every key a schema reads exists in some fixture row of that book (no stale or misspelled key)."""
    doc = _books()
    for rel, body in doc["files"].items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
    for pid in _page_ids():
        rows, _state, _ladder = read_strategy_positions(tmp_path, pid)
        seen: set[str] = set()
        for row in rows:
            if isinstance(row, dict):
                seen |= set(row)
        missing = _schema_keys(position_schema(pid)) - seen
        assert not missing, f"{pid}: schema keys never written in the fixture: {sorted(missing)}"


def test_rows_come_from_where_each_writer_keeps_them() -> None:
    files = _books()["files"]
    fund = files["hl_autopilot/state.json"]
    assert len(position_rows("autopilot", fund)) == len(fund["sleeves"])
    cta = position_rows("crisis_cta", fund)
    assert {row["coin"] for row in cta} >= set(fund["cta_state"]["positions_qty"]) - {"XRP"}  # XRP is flat
    micro = position_rows("micro_alpha_paper", files["hl_micro_alpha_paper/state.json"])
    assert {row["key"] for row in micro} == {"WIF", "POPCAT", "TRUMP:settlement_00"}
    mm = position_rows("mm_paper_queue", files["hl_mm_paper_queue/summary.json"])
    assert all(row["key"] == row["coin"] for row in mm)
    testnet = read_positions("testnet_alo_live", files["hl_testnet_risk/latest.json"])
    assert [(s.label, s.qty) for s in testnet] == [("BTC", 0.002), ("ETH", -0.05)]
    listing = read_positions("listing_short_paper", files["hl_listing_short_paper/state.json"])
    assert listing[0].qty is not None and listing[0].qty < 0.0  # a short
    pairs = read_positions("stat_arb_paper", files["hl_stat_arb_paper/state.json"])
    assert pairs[0].coins == ("ETH", "SOL")
