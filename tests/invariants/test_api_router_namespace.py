"""Structural guards for the ``create_app()`` split into ``hl_quant.api.context`` + ``hl_quant.api.routers``.

* Every ``api.<name>`` that the context/router modules resolve at call time exists in
  ``hl_quant.api.app`` and is declared in its ``__all__`` (ruff cannot see attribute typos, and
  ``__all__`` keeps those imports from being dropped as "unused").
* Context/router modules never import ``hl_quant.api.app`` (no import cycle; the namespace is passed
  explicitly as ``ctx.api``).
* ``app.routes`` stays a flat list of ``APIRoute`` objects (no ``include_router`` wrappers).
"""

from __future__ import annotations

import ast
from pathlib import Path

from fastapi.routing import APIRoute

import hl_quant.api.app as api_app
from hl_quant.api.app import create_app

API_PKG = Path(api_app.__file__).resolve().parent
SPLIT_MODULES = sorted([API_PKG / "context.py", *(API_PKG / "routers").glob("*.py")])


def _api_namespace_refs(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "api"
    }


def test_api_namespace_references_resolve_and_are_exported() -> None:
    assert len(SPLIT_MODULES) >= 13
    exported = set(api_app.__all__)
    missing: list[str] = []
    unexported: list[str] = []
    for path in SPLIT_MODULES:
        for name in sorted(_api_namespace_refs(path)):
            if not hasattr(api_app, name):
                missing.append(f"{path.name}: api.{name}")
            elif name not in exported:
                unexported.append(f"{path.name}: api.{name}")
    assert not missing, "api.<name> not defined in hl_quant.api.app:\n" + "\n".join(missing)
    assert not unexported, "api.<name> missing from hl_quant.api.app.__all__:\n" + "\n".join(unexported)
    stale = [n for n in api_app.__all__ if not hasattr(api_app, n)]
    assert not stale, f"__all__ lists undefined names: {stale}"


def test_split_modules_do_not_import_app_module() -> None:
    offenders: list[str] = []
    for path in SPLIT_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("hl_quant.api.app"):
                offenders.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module == "hl_quant.api":
                if any(alias.name == "app" for alias in node.names):
                    offenders.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.Import) and any(a.name.startswith("hl_quant.api.app") for a in node.names):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"context/router modules must not import hl_quant.api.app: {offenders}"


def test_app_routes_stay_flat_api_routes(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, build_sha="flat", warmup=False)
    kinds = {type(route).__name__ for route in app.routes}
    assert kinds == {"APIRoute"}, kinds
    assert all(isinstance(route, APIRoute) for route in app.routes)
