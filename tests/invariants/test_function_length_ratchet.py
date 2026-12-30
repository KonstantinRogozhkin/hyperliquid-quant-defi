"""Ratchet: no function in ``src/hl_quant/`` longer than 200 lines, and the existing long ones may only shrink.

The module budgets (rule 7 of ``test_architecture_boundaries.py`` and ``test_root_module_ratchet.py``) cap files,
not functions: a 1,100-line module may still be one function. The functions that were already longer than
``MAX_FUNCTION_LINES`` are frozen in ``tests/fixtures/function_lengths_baseline.json``, keyed
``src/hl_quant/<file>.py::<qualified name>`` (``Class.method``, ``outer.<locals>.inner``), value = lines from ``def``
to the last line of the body, docstring included, decorators not:

1. A function that is not in the baseline has at most ``MAX_FUNCTION_LINES`` lines.
2. A function in the baseline does not grow above its number.
3. The baseline stays tight: a function that shrank lowers its number, one that is short now leaves the file.

Tighten the baseline with::

    FUNCTION_LENGTH_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_function_length_ratchet.py

That command never makes room for new long code. It lowers numbers, drops entries, and follows a *move*: a long
function that is new in one place takes over the entry of a function with the same name (leading underscores aside)
that is no longer long in its old place, and only when it is not longer than that entry. One old entry pays for one
new place. Anything else, such as a new long function or a long piece cut out under a new name, stays out of the
file and the test stays red: split it.

There is one deliberate exception, for merging several branches that each cut long functions, where the pieces have
new names::

    FUNCTION_LENGTH_RATCHET_UPDATE=rebuild .venv/bin/pytest -q -n 0 tests/invariants/test_function_length_ratchet.py

It writes the baseline from the current tree and prints every entry that is new or higher as a pytest warning. Copy
that list into the pull request and say why each one is there; never use it to get one new function past rule 1.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from functools import lru_cache
import json
import os
from pathlib import Path
import warnings

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "hl_quant"
BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "function_lengths_baseline.json"
MAX_FUNCTION_LINES = 200
UPDATE = os.environ.get("FUNCTION_LENGTH_RATCHET_UPDATE", "").strip()
_UPDATE_CMD = (
    "FUNCTION_LENGTH_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_function_length_ratchet.py"
)


def _functions(node: ast.AST, prefix: str = "") -> Iterator[tuple[str, int]]:
    """``(qualified name, lines)`` of every function under ``node``, nested ones and methods included."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = prefix + child.name
            yield name, (child.end_lineno or child.lineno) - child.lineno + 1
            yield from _functions(child, f"{name}.<locals>.")
        elif isinstance(child, ast.ClassDef):
            yield from _functions(child, f"{prefix}{child.name}.")
        else:
            yield from _functions(child, prefix)


@lru_cache(maxsize=1)
def _current() -> dict[str, int]:
    """Every function longer than ``MAX_FUNCTION_LINES`` (the longest, if one name is defined twice)."""
    out: dict[str, int] = {}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for name, lines in _functions(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if lines > MAX_FUNCTION_LINES:
                key = f"{rel}::{name}"
                out[key] = max(lines, out.get(key, 0))
    return out


def _bare_name(key: str) -> str:
    return key.rsplit("::", 1)[1].rsplit(".", 1)[-1].lstrip("_")


def tightened(baseline: Mapping[str, int], current: Mapping[str, int]) -> dict[str, int]:
    """Baseline after a tightening pass: lower numbers, drop entries, follow moves; never add or raise otherwise."""
    out = {key: min(limit, current[key]) for key, limit in baseline.items() if key in current}
    freed = {key: limit for key, limit in baseline.items() if key not in current}
    # Longest first, each onto the smallest entry that still covers it: a pair of equal names cannot trade up.
    for key in sorted(set(current) - set(baseline), key=lambda k: (-current[k], k)):
        lines = current[key]
        homes = [old for old, limit in freed.items() if limit >= lines and _bare_name(old) == _bare_name(key)]
        if homes:
            del freed[min(homes, key=lambda old: (freed[old], old))]
            out[key] = lines
    return dict(sorted(out.items()))


def _load_baseline() -> dict[str, int]:
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and all(isinstance(v, int) for v in data.values()), "baseline must map function -> int"
    return data


@lru_cache(maxsize=1)
def _baseline() -> dict[str, int]:
    assert UPDATE in {"", "1", "rebuild"}, f"FUNCTION_LENGTH_RATCHET_UPDATE={UPDATE!r}: use 1 or rebuild"
    baseline = _load_baseline() if UPDATE != "rebuild" or BASELINE_PATH.is_file() else {}
    if not UPDATE:
        return baseline
    new = dict(sorted(_current().items())) if UPDATE == "rebuild" else tightened(baseline, _current())
    looser = {key: lines for key, lines in new.items() if lines > tightened(baseline, _current()).get(key, 0)}
    if looser:
        warnings.warn(
            f"rebuild accepted {len(looser)} new or longer function(s); justify each in the pull request:\n"
            + "\n".join(f"  {key}: {baseline.get(key, 'new')} -> {lines}" for key, lines in looser.items()),
            stacklevel=2,
        )
    if new != baseline:
        BASELINE_PATH.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return new


def test_no_new_long_functions() -> None:
    new = {key: lines for key, lines in _current().items() if key not in _baseline()}
    assert not new, (
        f"New function(s) longer than {MAX_FUNCTION_LINES} lines:\n"
        + "\n".join(f"  {key}: {lines}" for key, lines in sorted(new.items()))
        + f"\nSplit them. If a function only moved here and did not grow, run: {_UPDATE_CMD}"
    )


def test_long_functions_do_not_grow() -> None:
    baseline = _baseline()
    grown = {key: (baseline[key], n) for key, n in _current().items() if key in baseline and n > baseline[key]}
    assert not grown, (
        "Long function(s) grew above their ratchet baseline:\n"
        + "\n".join(f"  {key}: {n} lines > limit {limit} (+{n - limit})" for key, (limit, n) in sorted(grown.items()))
        + "\nThey may only shrink: put the new code in its own function. Never raise a number in "
        "tests/fixtures/function_lengths_baseline.json."
    )


def test_baseline_is_tight() -> None:
    baseline = _baseline()
    current = _current()
    loose = sorted(
        f"{key}: {limit} -> {current[key]}" if key in current else f"{key}: {limit} -> not long any more"
        for key, limit in baseline.items()
        if current.get(key, 0) < limit
    )
    assert not loose, (
        "Long functions shrank, moved or were removed; tighten the ratchet baseline:\n  "
        + "\n  ".join(loose)
        + f"\nRun: {_UPDATE_CMD}"
    )


def test_functions_are_measured_with_their_qualified_names() -> None:
    source = (
        "class Book:\n"
        "    @property\n"
        "    def nav(self):\n"
        "        return 1\n"
        "def tick():\n"
        "    if True:\n"
        "        async def leg():\n"
        "            pass\n"
        "    return leg\n"
    )
    assert dict(_functions(ast.parse(source))) == {"Book.nav": 2, "tick": 5, "tick.<locals>.leg": 2}


def test_tightening_lowers_and_drops_but_never_admits_new_code() -> None:
    baseline = {"a.py::f": 300, "a.py::g": 400, "a.py::gone": 250}
    current = {"a.py::f": 310, "a.py::g": 350, "b.py::new": 210}
    assert tightened(baseline, current) == {"a.py::f": 300, "a.py::g": 350}


def test_tightening_follows_a_move_without_growth() -> None:
    baseline = {"a.py::_run": 300, "a.py::Desk.tick": 500, "a.py::build": 260}
    # ``_run`` moved and lost its underscore, ``tick`` moved and grew, ``build`` moved and shrank.
    current = {"pkg/run.py::run": 300, "pkg/desk.py::tick": 501, "pkg/build.py::build": 220}
    assert tightened(baseline, current) == {"pkg/run.py::run": 300, "pkg/build.py::build": 220}


def test_one_freed_entry_pays_for_one_new_place() -> None:
    baseline = {"a.py::main": 900, "b.py::main": 300}
    current = {"b.py::main": 300, "c.py::main": 800, "d.py::main": 700}
    assert tightened(baseline, current) == {"b.py::main": 300, "c.py::main": 800}
