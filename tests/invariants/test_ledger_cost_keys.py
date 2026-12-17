"""Invariant: every paper writer keeps cumulative costs under the canonical ledger keys.

A sleeve's ``state.json`` keeps its cumulative execution cost under ``SLEEVE_COSTS_KEY``
(``cum_costs_usd``) and each open position under ``POSITION_COST_KEY`` (``cum_cost_usd``). The
listing sleeve used ``costs_usd`` for both; readers still accept that for files already on disk,
but no writer may emit a legacy key again.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_listing_short_paper as lsp
from hl_quant import paper_tracker
from hl_quant.apps.cex_dex import state as cex_dex_state
from hl_quant.apps.spot_perp import state as spot_perp_state
from hl_quant.apps.xsec import state as xsec_state
from hl_quant.domain.sleeve_pnl import (
    LEGACY_POSITION_COST_KEYS,
    LEGACY_SLEEVE_COSTS_KEYS,
    POSITION_COST_KEY,
    SLEEVE_COSTS_KEY,
    sleeve_cost_magnitude_usd,
)
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY, StrategySpec
from hl_quant import hl_boros_paper, hl_cross_dex_paper, hl_hip3_paper, hl_micro_alpha_paper, hl_stat_arb_paper

PKG_ROOT = Path(__file__).resolve().parents[2] / "src" / "hl_quant"

# Fresh-state initializer of each writer: by strategy where an engine's sleeves use different code.
_INIT_BY_STRATEGY: dict[str, Callable[[Path], dict[str, Any]]] = {
    "spot_perp_paper": lambda p: spot_perp_state._load_or_init_state(p, spot_perp_state.SpotPerpPaperConfig()),
    "cross_dex_paper": lambda p: hl_cross_dex_paper._load_or_init_state(p, hl_cross_dex_paper.CrossDexPaperConfig()),
    "cex_dex_paper": lambda p: cex_dex_state._load_or_init_state(p, cex_dex_state.CexDexPaperConfig()),
    "hip3_paper": lambda p: hl_hip3_paper._load_or_init_state(p, hl_hip3_paper.Hip3PaperConfig()),
    "metamodel": lambda p: paper_tracker._load_or_init_paper_state(p, 100_000.0),
}
_INIT_BY_ENGINE: dict[str, Callable[[Path], dict[str, Any]]] = {
    "pairs": lambda p: hl_stat_arb_paper._load_or_init_state(p, hl_stat_arb_paper.StatArbPaperConfig()),
    "fixed_rate": lambda p: hl_boros_paper._load_or_init_state(p, hl_boros_paper.BorosPaperConfig()),
    "event": lambda p: hl_micro_alpha_paper._load_or_init_state(p, hl_micro_alpha_paper.MicroAlphaPaperConfig()),
    "xsec": lambda p: xsec_state._load_or_init_state(p, xsec_state.XSecAlphaConfig()),
    "listing": lambda p: lsp._load_state(p, lsp.ListingShortConfig()),
}


def _writers() -> list[StrategySpec]:
    return [s for s in STRATEGY_REGISTRY if s.engine in PAPER_SLEEVE_ENGINES or s.engine == "metamodel"]


@pytest.mark.parametrize("spec", _writers(), ids=lambda s: s.id)
def test_fresh_sleeve_ledger_uses_the_canonical_cost_key(tmp_path: Path, spec: StrategySpec) -> None:
    init = _INIT_BY_STRATEGY.get(spec.id) or _INIT_BY_ENGINE.get(str(spec.engine))
    assert init is not None, f"{spec.id}: add its state initializer to this invariant"
    state = init(tmp_path / "state.json")
    assert SLEEVE_COSTS_KEY in state
    assert not set(LEGACY_SLEEVE_COSTS_KEYS) & set(state), f"{spec.id} writes a legacy sleeve cost key"


def test_listing_ledger_saved_before_the_contract_loads_onto_canonical_keys(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    legacy_pos = {"coin": "MEGA", "entry_ms": 1, "entry_px": 0.5, "size": 100.0, "notional_usd": 50.0,
                  "btc_entry_px": 60_000.0, "btc_size": 0.0008, "day0_ms": 0, "first_days_volume_usd": 1e6,
                  "costs_usd": 0.12}
    path.write_text(json.dumps({"starting_capital_usd": 10_000.0, "costs_usd": 3.2, "positions": {"MEGA": legacy_pos}}),
                    encoding="utf-8")
    state = lsp._load_state(path, lsp.ListingShortConfig())
    assert state[SLEEVE_COSTS_KEY] == 3.2 and "costs_usd" not in state
    pos = lsp._position_from_dict(state["positions"]["MEGA"])
    saved = asdict(pos)
    assert saved[POSITION_COST_KEY] == 0.12
    assert not set(LEGACY_POSITION_COST_KEYS) & set(saved)
    # Readers still accept a legacy ledger that was never re-saved.
    assert sleeve_cost_magnitude_usd("listing", {"costs_usd": 3.2}) == 3.2
    assert sleeve_cost_magnitude_usd("listing", {SLEEVE_COSTS_KEY: 3.2}) == 3.2


# Variable names the writers use for a sleeve ledger and for one open position.
_SLEEVE_VARS = frozenset({"state", "st"})
_POSITION_VARS = frozenset({"pos", "c_pos", "cur_pos", "new_pos", "position", "sp", "ssp"})


def _legacy_stores(path: Path) -> list[str]:
    out: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)):
                continue
            key = target.slice.value if isinstance(target.slice, ast.Constant) else None
            name = target.value.id
            where = f"{path.relative_to(PKG_ROOT)}:{target.lineno} {name}[{key!r}]"
            if name in _SLEEVE_VARS and key in LEGACY_SLEEVE_COSTS_KEYS:
                out.append(where)
            if name in _POSITION_VARS and key in (*LEGACY_POSITION_COST_KEYS, SLEEVE_COSTS_KEY):
                out.append(where)
    return out


def test_no_writer_stores_a_legacy_cost_key() -> None:
    found = [hit for path in sorted(PKG_ROOT.rglob("*.py")) for hit in _legacy_stores(path)]
    assert not found, "legacy ledger cost keys written:\n" + "\n".join(found)
