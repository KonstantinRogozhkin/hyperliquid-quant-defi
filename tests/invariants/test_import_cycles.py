"""Ratchet: import cycles between ``hl_quant`` modules may only shrink.

Function-local imports hide a cycle from Python, not from the reader: with them counted, 125 of the package's
modules once formed one strongly connected component, so any change could reach any module and nothing could be
loaded, tested or moved alone. This file measures the module graph and keeps two properties:

1. module-level imports alone form no cycle (today's code imports in any order);
2. with function-local imports included, the largest strongly connected component has at most
   ``MAX_COMPONENT_MODULES`` modules. When a change makes it smaller, lower the constant in the same change; to get
   under it, move the shared piece into a lower package (``common``, ``domain``, ``portfolio``, ``risk``) and import
   it from both sides, or import the canonical module instead of a root facade.

What is an edge: every ``import`` / ``from ... import`` of a ``hl_quant`` module, at any depth of the file, plus
``importlib.import_module("hl_quant...")`` with a literal name. ``from pkg import name`` points at ``pkg.name`` when
that is a module, else at ``pkg``. Not counted: ``if TYPE_CHECKING:`` blocks (never executed) and the ``__init__`` of
the parent packages, which Python runs on the way to a submodule.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
PACKAGE = "hl_quant"

# Largest strongly connected component today: ``autopilot`` caps / risk_budget / evidence_allocation and
# ``autopilot.portfolios`` spec / allocators / v6 with ``hl_promoted_alpha_pool``. Only ever lower it.
MAX_COMPONENT_MODULES = 7

# ``{module: {imported module: [(line, function-local?), ...]}}``
Graph = dict[str, dict[str, list[tuple[int, bool]]]]


def _module_files(src_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for path in sorted((src_root / PACKAGE).rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = path.relative_to(src_root).with_suffix("").parts
        out[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return out


def _is_type_checking(test: ast.expr) -> bool:
    name = test.id if isinstance(test, ast.Name) else test.attr if isinstance(test, ast.Attribute) else ""
    return name == "TYPE_CHECKING"


def _imports(node: ast.AST, local: bool = False) -> Iterator[tuple[ast.AST, bool]]:
    """Import statements and ``import_module`` calls that can run, each with "is it inside a function"."""
    if isinstance(node, ast.If) and _is_type_checking(node.test):
        for child in node.orelse:
            yield from _imports(child, local)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)) or (
        isinstance(node, ast.Call)
        and (node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")) == "import_module"
    ):
        yield node, local
    inner = local or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
    for child in ast.iter_child_nodes(node):
        yield from _imports(child, inner)


def _targets(node: ast.AST, package: list[str], modules: Mapping[str, Path]) -> set[str]:
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        parents = package[: len(package) - (node.level - 1)] if node.level else []
        base = ".".join([*parents, *filter(None, [node.module])])
        names = [full if (full := f"{base}.{alias.name}") in modules else base for alias in node.names]
    elif isinstance(node, ast.Call):
        names = [arg.value for arg in node.args[:1] if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
    else:
        names = []
    return {name for name in names if name in modules}


def import_graph(src_root: Path) -> Graph:
    modules = _module_files(src_root)
    graph: Graph = {}
    for module, path in modules.items():
        package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
        edges: dict[str, list[tuple[int, bool]]] = {}
        for node, local in _imports(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            for target in _targets(node, package, modules) - {module}:
                edges.setdefault(target, []).append((getattr(node, "lineno", 0), local))
        graph[module] = edges
    return graph


def module_level_only(graph: Graph) -> Graph:
    return {
        module: {dst: top for dst, sites in edges.items() if (top := [s for s in sites if not s[1]])}
        for module, edges in graph.items()
    }


def import_cycles(graph: Graph) -> list[list[str]]:
    """Strongly connected components of two or more modules, largest first (Tarjan, iterative)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    out: list[list[str]] = []
    for root in graph:
        if root in index:
            continue
        work = [(root, iter(graph[root]))]
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    index[child] = low[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(graph[child])))
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    component = stack[stack.index(node) :]
                    del stack[-len(component) :]
                    on_stack.difference_update(component)
                    if len(component) > 1:
                        out.append(sorted(component))
    return sorted(out, key=lambda c: (-len(c), c))


def _describe(graph: Graph, component: list[str]) -> str:
    """The component's own edges, one importer per line, with the lines to look at (``L`` = function-local)."""
    rows = []
    for module in component:
        inside = []
        for dst, sites in sorted(graph[module].items()):
            if dst in component:
                lines = "/".join(f"{line}L" if local else str(line) for line, local in sites)
                inside.append(f"{dst}:{lines}")
        rows.append(f"  {module} -> {', '.join(inside)}")
    return "\n".join(rows)


@lru_cache(maxsize=1)
def _graph() -> Graph:
    graph = import_graph(SRC_ROOT)
    assert len(graph) > 300, f"only {len(graph)} modules found under {SRC_ROOT}"
    return graph


def test_module_level_imports_form_no_cycle() -> None:
    graph = module_level_only(_graph())
    cycles = import_cycles(graph)
    assert not cycles, "Module-level import cycle(s):\n" + "\n\n".join(_describe(graph, c) for c in cycles)


def test_largest_import_cycle_does_not_grow() -> None:
    graph = _graph()
    largest = next(iter(import_cycles(graph)), [])
    assert len(largest) <= MAX_COMPONENT_MODULES, (
        f"{len(largest)} modules import each other in a circle (limit {MAX_COMPONENT_MODULES}). Move what they share "
        "into a lower package, or import the canonical module instead of a facade; do not raise the limit.\n"
        + _describe(graph, largest)
    )


def test_limit_is_tight() -> None:
    largest = len(next(iter(import_cycles(_graph())), []))
    assert largest >= MAX_COMPONENT_MODULES, f"Lower MAX_COMPONENT_MODULES: {MAX_COMPONENT_MODULES} -> {largest}"


@pytest.fixture()
def toy(tmp_path: Path) -> Path:
    files = {
        "__init__.py": "",
        "a.py": "from hl_quant import b\n",
        "b.py": "def f():\n    from hl_quant.pkg.c import thing\n    return thing\n",
        "pkg/__init__.py": "",
        "pkg/c.py": "from typing import TYPE_CHECKING\nfrom . import d\nif TYPE_CHECKING:\n    from hl_quant import e\n",
        "pkg/d.py": "import importlib\ndef g():\n    return importlib.import_module('hl_quant.a')\n",
        "e.py": "from .pkg import c\n",
    }
    for rel, text in files.items():
        path = tmp_path / PACKAGE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def test_graph_counts_local_and_dynamic_imports_but_not_type_checking(toy: Path) -> None:
    graph = import_graph(toy)
    assert import_cycles(graph) == [["hl_quant.a", "hl_quant.b", "hl_quant.pkg.c", "hl_quant.pkg.d"]]
    assert graph["hl_quant.e"] == {"hl_quant.pkg.c": [(1, False)]}  # imports the cycle, is not part of it
    assert import_cycles(module_level_only(graph)) == []


def test_module_level_cycle_is_found(toy: Path) -> None:
    (toy / PACKAGE / "pkg" / "d.py").write_text("import hl_quant.pkg.c\n", encoding="utf-8")
    assert import_cycles(module_level_only(import_graph(toy))) == [["hl_quant.pkg.c", "hl_quant.pkg.d"]]
