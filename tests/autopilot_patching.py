"""Test helper: stub an Autopilot collaborator everywhere the allocator looks it up.

``hl_quant.hl_autopilot`` is a re-export facade over ``hl_quant.autopilot.*``. Before the split,
``monkeypatch.setattr(ap, name, stub)`` replaced the single module global that every allocator
function read. Now each submodule holds its own binding, so a patch on the facade alone no longer
reaches e.g. ``run_autopilot_tick``. ``patch_autopilot`` restores the old semantics: it replaces
``name`` on the facade and on every ``hl_quant.autopilot`` submodule bound to the same object.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any

import pytest

from hl_quant import autopilot as _pkg
from hl_quant import hl_autopilot as _facade


def patch_autopilot(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    original = getattr(_facade, name)
    monkeypatch.setattr(_facade, name, value)
    patched = 0
    for info in pkgutil.iter_modules(_pkg.__path__):
        mod = importlib.import_module(f"{_pkg.__name__}.{info.name}")
        if getattr(mod, name, None) is original:
            monkeypatch.setattr(mod, name, value)
            patched += 1
    assert patched, f"{name} is not bound in any hl_quant.autopilot submodule"
