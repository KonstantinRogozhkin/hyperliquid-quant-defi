"""``hl_quant.hl_analytics_risk`` stays a complete re-export facade of ``hl_quant.analytics``.

Every top-level function/constant defined in the package submodules must be reachable from the
facade as the *same object* and be listed in ``__all__``, so existing ``from hl_quant.hl_analytics_risk
import ...`` and ``ar.<name>`` call sites (API, diagnostics, payback, activity log, strategy updates,
Autopilot, scripts, tests) keep working unchanged. The facade must hold no logic of its own, and the
submodules must import each other acyclically.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from hl_quant import hl_analytics_risk as facade

PKG = "hl_quant.analytics"
PKG_DIR = Path(__file__).resolve().parents[2] / "src" / "hl_quant" / "analytics"
FACADE_PATH = Path(facade.__file__)

# Names the pre-split module imported from elsewhere and callers still read through the facade.
_REEXPORTED_IMPORTS = (
    "_read_parquet_cached",
    "simulate_hwm_net_series",
    "simulate_net_series_from_inception",
    "TRADING_DAYS_PER_YEAR",
    "_period_key",
    "_quarter_key",
)


def _top_level_names(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return names


def _submodules() -> list[str]:
    return sorted(p.stem for p in PKG_DIR.glob("*.py") if p.stem != "__init__")


def test_facade_reexports_every_package_definition() -> None:
    exported = set(facade.__all__)
    seen: set[str] = set()
    for stem in _submodules():
        mod = importlib.import_module(f"{PKG}.{stem}")
        for name in _top_level_names(ast.parse((PKG_DIR / f"{stem}.py").read_text(encoding="utf-8"))):
            assert name not in seen, f"{name} is defined in more than one submodule"
            seen.add(name)
            assert name in exported, f"{stem}.{name} missing from hl_analytics_risk.__all__"
            assert getattr(facade, name) is getattr(mod, name), f"facade {name} is not {stem}.{name}"
    for name in _REEXPORTED_IMPORTS:
        assert name in exported and hasattr(facade, name), f"facade lost re-export {name}"
    assert len(facade.__all__) == len(exported), "duplicate names in hl_analytics_risk.__all__"
    assert all(hasattr(facade, name) for name in exported)


def test_facade_has_no_logic() -> None:
    tree = ast.parse(FACADE_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        assert isinstance(node, (ast.ImportFrom, ast.Expr, ast.Assign)), f"facade holds logic: {ast.dump(node)[:80]}"
        if isinstance(node, ast.Assign):
            assert [t.id for t in node.targets if isinstance(t, ast.Name)] == ["__all__"]


def test_submodule_imports_are_acyclic() -> None:
    deps: dict[str, set[str]] = {}
    for stem in _submodules():
        tree = ast.parse((PKG_DIR / f"{stem}.py").read_text(encoding="utf-8"))
        deps[stem] = {
            node.module.rsplit(".", 1)[1]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(f"{PKG}.")
        }
        assert not any(
            isinstance(node, ast.ImportFrom) and node.module == "hl_quant.hl_analytics_risk" for node in ast.walk(tree)
        ), f"{stem} imports the facade"
    state: dict[str, int] = {}

    def visit(node: str, path: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(deps.get(node, ())):
            assert state.get(nxt) != 1, f"import cycle: {' -> '.join([*path, node, nxt])}"
            if nxt not in state:
                visit(nxt, [*path, node])
        state[node] = 2

    for stem in deps:
        if stem not in state:
            visit(stem, [])
