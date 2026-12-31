"""Test helper: stub a micro-alpha collaborator everywhere the tick and its CLI look it up.

``hl_quant.hl_micro_alpha_paper`` and ``scripts/analytics/run_hl_micro_alpha_paper_tick.py`` only re-export names of
``hl_quant.apps.micro_alpha``, and each module of the package holds its own binding. A patch on the facade or on the
loaded script alone would therefore not reach the code that runs. ``patch_micro_alpha`` replaces ``name`` on the
facade, on the loaded script (``cli``) and on every package module bound to the same object.
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Any

import pytest

from hl_quant import hl_micro_alpha_paper as _facade
from hl_quant.apps import micro_alpha as _pkg


def package_modules() -> list[ModuleType]:
    return [importlib.import_module(f"{_pkg.__name__}.{info.name}") for info in pkgutil.iter_modules(_pkg.__path__)]


def patch_micro_alpha(monkeypatch: pytest.MonkeyPatch, name: str, value: Any, *, cli: ModuleType | None = None) -> None:
    modules = package_modules()
    fronts = [m for m in (cli, _facade) if m is not None]
    original = next(getattr(m, name) for m in [*fronts, *modules] if hasattr(m, name))
    bound = [m for m in modules if getattr(m, name, None) is original]
    assert bound, f"{name} is not bound in any hl_quant.apps.micro_alpha module"
    for m in [*fronts, *bound]:
        if getattr(m, name, None) is original:
            monkeypatch.setattr(m, name, value)
