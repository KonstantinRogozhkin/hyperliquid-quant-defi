"""INV-11 covers every paper sleeve, and ``promoted_alpha_pool`` resolves to its canonical id."""

from __future__ import annotations

import json
from pathlib import Path
import time

from hl_quant.diagnostics.doctor import _ALL_PAPER_SLEEVE_FOLDERS, evaluate_system_invariants
from hl_quant.diagnostics.standards import canonical_strategy_id
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY


def _write_state(root: Path, folder: str, doc: dict) -> None:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(doc), encoding="utf-8")


def _inv11(root: Path) -> dict:
    invs, _, _ = evaluate_system_invariants(root, now_ms=int(time.time() * 1000))
    return next(x for x in invs if x["id"] == "INV-11")


def test_inv11_sleeve_list_includes_listing_short_and_promoted_pool() -> None:
    sids = {sid for sid, _ in _ALL_PAPER_SLEEVE_FOLDERS}
    assert {"listing_short_paper", "promoted_alpha_pool_paper"} <= sids
    for sid, folder in _ALL_PAPER_SLEEVE_FOLDERS:
        spec = STRATEGY_REGISTRY.get(sid)
        assert spec is not None, sid
        assert spec.artifact_dir == folder, sid


def test_inv11_counts_notional_only_positions_as_deployed(tmp_path: Path) -> None:
    # listing_short_paper positions carry notional but no margin fields: 9k of 10k is deployed.
    _write_state(
        tmp_path,
        "hl_listing_short_paper",
        {"equity_usd": 10_000.0, "positions": {"NEWCOIN": {"notional_usd": 9_000.0, "size": 100.0}}},
    )
    inv = _inv11(tmp_path)
    assert inv["status"] == "PASS", inv
    assert inv["metric_value"] < 20.0


def test_inv11_flags_idle_cash_in_promoted_pool(tmp_path: Path) -> None:
    _write_state(tmp_path, "hl_promoted_alpha_pool_paper", {"equity_usd": 10_000.0, "positions": {}})
    inv = _inv11(tmp_path)
    assert inv["status"] == "WARN", inv
    flagged = {row["strategy_id"] for row in inv["evidence"]["sleeves"]}
    assert "promoted_alpha_pool_paper" in flagged


def test_promoted_alpha_pool_alias_resolves_to_canonical_id() -> None:
    assert canonical_strategy_id("promoted_alpha_pool") == "promoted_alpha_pool_paper"
    assert canonical_strategy_id("promoted_alpha_pool_paper") == "promoted_alpha_pool_paper"
