"""``hl_quant.hl_autopilot`` stays a complete re-export facade of ``hl_quant.autopilot``.

Every top-level function/class/constant defined in the package submodules must be reachable from
the facade as the *same object*, so existing ``from hl_quant.hl_autopilot import ...`` and
``ap.<name>`` call sites (scheduler, CLI script, API, diagnostics, tests) keep working unchanged.
Submodules must import each other acyclically, and the allocator keeps logging under the
historical ``hl_quant.hl_autopilot`` logger name.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from hl_quant import hl_autopilot as facade

PKG = "hl_quant.autopilot"
PKG_DIR = Path(__file__).resolve().parents[2] / "src" / "hl_quant" / "autopilot"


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
    seen: set[str] = set()
    for stem in _submodules():
        mod = importlib.import_module(f"{PKG}.{stem}")
        for name in _top_level_names(ast.parse((PKG_DIR / f"{stem}.py").read_text(encoding="utf-8"))):
            assert name not in seen, f"{name} is defined in more than one submodule"
            seen.add(name)
            assert hasattr(facade, name), f"hl_autopilot facade lacks {stem}.{name}"
            assert getattr(facade, name) is getattr(mod, name), f"facade {name} is not {stem}.{name}"


def test_submodule_imports_are_acyclic() -> None:
    deps: dict[str, set[str]] = {}
    for stem in _submodules():
        tree = ast.parse((PKG_DIR / f"{stem}.py").read_text(encoding="utf-8"))
        deps[stem] = {
            node.module.rsplit(".", 1)[1]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(f"{PKG}.")
        }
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


def test_logger_name_is_stable() -> None:
    assert facade.logger.name == "hl_quant.hl_autopilot"
    for stem in _submodules():
        mod = importlib.import_module(f"{PKG}.{stem}")
        if hasattr(mod, "logger"):
            assert mod.logger is facade.logger, f"{stem} logs under a different logger"
