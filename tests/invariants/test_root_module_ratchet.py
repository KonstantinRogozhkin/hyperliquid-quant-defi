"""Ratchet: the flat root of ``src/hl_quant/`` may only shrink.

The package root holds ~90 legacy modules (~94k lines) next to the v2 packages, whose modules are
capped at 1,200 lines by ``test_architecture_boundaries.py`` (rule 7). The root has no such cap, so
it is frozen instead by ``tests/fixtures/root_modules_baseline.json`` (module -> line count):

1. No new ``.py`` module may appear in the root: new code goes into a package
   (``V2_DOMAIN_PACKAGES``).
2. A root module may not grow above its baseline line count: put the new code in a package and
   import it, or split the module into a package first. Shrinking is always allowed.
3. The baseline stays tight: a removed module must leave it and a shrunk module lowers its limit.
   Tighten it (it never loosens: no new modules, no higher limits) with::

       ROOT_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_root_module_ratchet.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "hl_quant"
BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "root_modules_baseline.json"
UPDATE = os.environ.get("ROOT_RATCHET_UPDATE", "").strip() == "1"
_UPDATE_CMD = "ROOT_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_root_module_ratchet.py"


def _line_count(path: Path) -> int:
    # Same measure as the v2 line budget (rule 7 in test_architecture_boundaries.py).
    return len(path.read_text(encoding="utf-8").splitlines())


def _current() -> dict[str, int]:
    return {p.name: _line_count(p) for p in sorted(PKG_ROOT.glob("*.py"))}


def _load_baseline() -> dict[str, int]:
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and all(isinstance(v, int) for v in data.values()), "baseline must map module -> int"
    return data


def tightened(baseline: dict[str, int], current: dict[str, int]) -> dict[str, int]:
    """Baseline after a tightening pass: drop removed modules, lower limits; never add or raise."""
    return {name: min(limit, current[name]) for name, limit in sorted(baseline.items()) if name in current}


def _baseline() -> dict[str, int]:
    baseline = _load_baseline()
    if UPDATE:
        new = tightened(baseline, _current())
        if new != baseline:
            BASELINE_PATH.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return new
    return baseline


def test_no_new_root_modules() -> None:
    new = sorted(set(_current()) - set(_baseline()))
    assert not new, (
        f"New module(s) in the src/hl_quant/ root: {', '.join(new)}.\n"
        "The root is frozen (tests/fixtures/root_modules_baseline.json). Put new code in a package "
        "(an existing one, or a new one registered in V2_DOMAIN_PACKAGES of "
        "tests/invariants/test_architecture_boundaries.py, where modules are capped at 1,200 lines). "
        "Never add a module to the baseline by hand."
    )


def test_root_modules_do_not_grow() -> None:
    baseline = _baseline()
    grown = {name: (baseline[name], n) for name, n in _current().items() if name in baseline and n > baseline[name]}
    assert not grown, (
        "Root module(s) of src/hl_quant/ grew above their ratchet baseline:\n"
        + "\n".join(f"  {name}: {n} lines > limit {limit} (+{n - limit})" for name, (limit, n) in sorted(grown.items()))
        + "\nThe root may only shrink. Move the new code into a package and import it from there, or split "
        "the module into a package first (keep a thin re-export facade, see hl_telemetry_diagnostics.py). "
        "Never raise a limit in tests/fixtures/root_modules_baseline.json."
    )


def test_baseline_is_tight() -> None:
    baseline = _baseline()
    current = _current()
    expected = tightened(baseline, current)
    loose = sorted(
        f"{name}: {limit} -> {expected[name]}" if name in expected else f"{name}: removed"
        for name, limit in baseline.items()
        if expected.get(name) != limit
    )
    assert not loose, (
        "Root modules shrank or were removed; tighten the ratchet baseline:\n  "
        + "\n  ".join(loose)
        + f"\nRun: {_UPDATE_CMD}"
    )


def test_tightening_never_loosens() -> None:
    baseline = {"a.py": 10, "b.py": 20, "gone.py": 5}
    current = {"a.py": 12, "b.py": 15, "new.py": 1}
    assert tightened(baseline, current) == {"a.py": 10, "b.py": 15}
