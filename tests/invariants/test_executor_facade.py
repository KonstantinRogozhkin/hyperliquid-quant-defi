"""``hl_quant.hl_testnet_executor`` keeps re-exporting, and forwarding patches to, the code that moved out of it."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from hl_quant import hl_testnet_executor as facade
from hl_quant.execution import contracts, mm_session
from hl_quant.risk import violations

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "src" / "hl_quant" / "execution"


def _modules() -> dict[Path, ModuleType]:
    """Modules that hold code of the former monolith."""
    paths = [PKG_DIR / "adapters" / "dry_run.py", PKG_DIR / "adapters" / "hl_testnet_sdk.py", *sorted((PKG_DIR / "testnet").rglob("*.py"))]
    out: dict[Path, ModuleType] = {}
    for path in paths:
        if path.stem not in ("__init__", "parse"):
            out[path] = importlib.import_module("hl_quant." + ".".join(path.relative_to(PKG_DIR.parent).with_suffix("").parts))
    return out


def _definitions(path: Path) -> list[str]:
    out: list[str] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.append(node.name)
        elif isinstance(node, ast.Assign):
            out.extend(t.id for t in node.targets if isinstance(t, ast.Name))
    return [n for n in out if n != "_logger"]


def test_shared_contracts_are_the_same_objects() -> None:
    names = [*_definitions(PKG_DIR / "contracts.py"), "AccountSnapshot", "AssetSpec", "PlannedOrder", "round_hl_price", "round_hl_size"]
    for name in [*names, "extract_hl_order_statuses", "safe_int"]:
        assert getattr(facade, name) is getattr(contracts, name), name
    assert facade.RiskLimits is violations.RiskLimits


def test_facade_reexports_every_moved_definition() -> None:
    seen: set[str] = set()
    for path, mod in _modules().items():
        for name in _definitions(path):
            assert name not in seen, f"{name} is defined in more than one module"
            seen.add(name)
            assert getattr(facade, name) is getattr(mod, name), f"facade {name} is not {mod.__name__}.{name}"
    assert {"fetch_testnet_account", "plan_rebalance_orders", "PairExecutionController", "HyperliquidTestnetSDKAdapter"} <= seen


def test_every_implementation_module_receives_patches() -> None:
    assert set(facade._IMPLEMENTATION_MODULES) == set(_modules().values())


def test_patch_on_the_facade_reaches_the_code_and_is_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.execution.testnet import info, planner

    original = facade.is_funding_settlement_blackout
    with patch.object(facade, "is_funding_settlement_blackout", return_value=True) as stub:
        assert planner.is_funding_settlement_blackout is stub
        assert violations.is_funding_settlement_blackout is original  # only the executor's own code is rebound
    assert facade.is_funding_settlement_blackout is planner.is_funding_settlement_blackout is original

    reader = facade.fetch_testnet_book_tops
    with monkeypatch.context() as mp:
        mp.setattr("hl_quant.hl_testnet_executor.fetch_testnet_book_tops", lambda *_a, **_k: {"BTC": (1.0, 2.0, 3)})
        assert facade.fetch_testnet_bbo(None, ["BTC"]) == {"BTC": (1.0, 2.0, 3)}  # type: ignore[arg-type]
        assert mm_session.fetch_testnet_book_tops is reader  # another module keeps its own binding, as before
    assert info.fetch_testnet_book_tops is facade.fetch_testnet_book_tops is reader
