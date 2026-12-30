"""``hl_quant.hl_mm_avellaneda_stoikov`` keeps re-exporting everything that moved to ``hl_quant.apps.mm_as``."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from hl_quant import hl_mm_avellaneda_stoikov as facade

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "src" / "hl_quant" / "apps" / "mm_as"


def _names(tree: ast.Module) -> list[str]:
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.append(node.name)
        elif isinstance(node, ast.Assign):
            out.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.append(node.target.id)
    return [n for n in out if n != "logger"]


def test_facade_reexports_every_package_definition() -> None:
    seen: set[str] = set()
    for path in sorted(PKG_DIR.glob("*.py")):
        if path.stem == "__init__":
            continue
        mod = importlib.import_module(f"hl_quant.apps.mm_as.{path.stem}")
        for name in _names(ast.parse(path.read_text(encoding="utf-8"))):
            assert name not in seen, f"{name} is defined in more than one mm_as module"
            seen.add(name)
            assert getattr(facade, name) is getattr(mod, name), f"facade {name} is not mm_as.{path.stem}.{name}"
    assert "compute_passive_execution_quote" in seen


def test_package_never_places_orders_nor_imports_the_facade() -> None:
    """Order-placing sessions stay in the root module: the package has no signing or submission calls."""
    forbidden_attrs = {"order", "bulk_orders", "bulk_cancel", "cancel", "cancel_by_cloid", "schedule_cancel", "market_open", "market_close"}
    for path in sorted(PKG_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "hl_quant.hl_mm_avellaneda_stoikov", f"{path.name} imports the facade"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attrs, f"{path.name}:{node.lineno} calls .{node.func.attr}()"


def test_book_reader_is_pinned_to_testnet() -> None:
    """The package reads the pin from the client module, not from the executor: both must be the Testnet URL."""
    from hl_quant import hl_testnet_executor as executor
    from hl_quant.apps.mm_as import books

    assert books.TESTNET_INFO_URL == executor.TESTNET_INFO_URL == "https://api.hyperliquid-testnet.xyz/info"
