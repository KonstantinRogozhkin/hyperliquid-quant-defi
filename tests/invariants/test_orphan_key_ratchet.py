"""Ratchet: the modules that read our own documents do not ask for a key that no code writes.

``state.get("ex_ante_btc_beta")`` for a book that writes ``ex_ante_beta_btc`` is not an error, it is a ``None`` nobody
notices. Five such reads were found by hand in December 2026. This test finds the next one: a string key read with
``.get``, ``.pop`` or ``[...]`` in ``READERS`` must also be produced somewhere in ``src/``, ``scripts/`` or ``config/``.

Left out on purpose, so that ordinary work does not trip over it:

* packages that parse the answers of exchanges and other services (everything outside ``READERS``, ``EXTERNAL_API``),
  keys in ``camelCase`` (the exchanges' own) and in ``UPPER_CASE`` (environment);
* the old name of a renamed key, read after the current one for files written before the rename:
  ``doc.get("new", doc.get("old"))`` or ``doc.get("new") or doc.get("old")``, where ``new`` is written;
* a name from a list in a module that is not a reader, as in ``for key in ("a", "b"): doc[key] = ...``.

So it is a net with holes: a key that another document does have, or one that comes from a variable, passes. The keys
that matter most are held by ``test_document_key_contract.py`` against the documents themselves.

The names in ``tests/fixtures/orphan_keys_baseline.json`` were there before. The list may only shrink::

    ORPHAN_KEYS_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_orphan_key_ratchet.py

drops the names that are written or no longer read, and never adds one.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from functools import cache
import json
import os
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "hl_quant"
BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "orphan_keys_baseline.json"
UPDATE = os.environ.get("ORPHAN_KEYS_UPDATE", "").strip() == "1"
# Packages whose input is what other modules of this repository wrote.
READERS = ("analytics", "autopilot", "diagnostics", "domain", "portfolio", "telemetry")
# Modules inside them that talk to a service of somebody else.
EXTERNAL_API = frozenset({"autopilot/ai_council/providers.py", "autopilot/ai_council/gemini_cli.py"})

_OWN_KEY = re.compile(r"_?[a-z][a-z0-9_]*")
_YAML_KEY = re.compile(r"^[\s-]*([\w-]+):", re.M)


def _text(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _key_node(node: ast.AST) -> ast.expr | None:
    """The key expression of ``x.get(key)``, ``x.pop(key)`` or a loaded ``x[key]``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop") and node.args:
        return node.args[0]
    return node.slice if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) else None


def _reads(node: ast.AST) -> Iterator[ast.expr]:
    return (key for n in ast.walk(node) if (key := _key_node(n)) is not None and _text(key))


class _Keys:
    """Every key the code produces, and every one the readers ask for."""

    def __init__(self) -> None:
        self.written: set[str] = set()
        self.patterns: list[re.Pattern[str]] = []
        # ``(key, where, the names tried before it)`` of every read in a reader.
        self.reads: list[tuple[str, str, frozenset[str]]] = []

    def add_module(self, rel: str, tree: ast.AST, *, reader: bool) -> None:
        before: dict[int, set[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.keyword, ast.arg)) and node.arg:
                self.written.add(node.arg)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                self.written.add(node.target.id)
            elif isinstance(node, ast.Dict):
                self._write(*node.keys)
            elif isinstance(node, ast.DictComp):
                self._write(node.key)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                self._write(node.slice)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setdefault":
                self._write(*node.args[:1])
            elif isinstance(node, (ast.Tuple, ast.List, ast.Set)) and not reader:
                self._write(*node.elts)  # ``for key in ("a", "b"): doc[key] = ...``; in a reader it is a list of guesses
            for current, later in _alternatives(node) if reader else ():
                names = {str(_text(key)) for key in _reads(current)}
                for old in (key for expr in later for key in _reads(expr)):
                    before.setdefault(id(old), set()).update(names)
        for key in _reads(tree) if reader else ():
            self.reads.append((str(_text(key)), f"{rel}:{key.lineno}", frozenset(before.get(id(key), ()))))

    def _write(self, *keys: ast.expr | None) -> None:
        for key in keys:
            if (text := _text(key)) is not None:
                self.written.add(text)
            elif isinstance(key, ast.JoinedStr):
                fixed = [str(v.value) if isinstance(v, ast.Constant) else None for v in key.values]
                if sum(len(part or "") for part in fixed) >= 5:  # ``f"{window}_bps"`` would vouch for every ``_bps`` key
                    self.patterns.append(re.compile("".join(r"\w+" if part is None else re.escape(part) for part in fixed)))


def _alternatives(node: ast.AST) -> Iterator[tuple[ast.AST, list[ast.expr]]]:
    """``(current, older ones)`` of ``a or b`` and of a call with a default: ``doc.get(a, b)``, ``_f(a, b)``."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        for i in range(len(node.values) - 1):
            yield node.values[i], node.values[i + 1 :]
    elif isinstance(node, ast.Call) and len(node.args) > 1:
        yield (node if _text(node.args[0]) else node.args[0]), node.args[1:]


def _missing(keys: _Keys) -> dict[str, list[str]]:
    """``key -> where it is read`` for the keys nobody writes."""

    def orphan(name: str) -> bool:
        return bool(_OWN_KEY.fullmatch(name)) and name not in keys.written and not any(p.fullmatch(name) for p in keys.patterns)

    out: dict[str, list[str]] = {}
    for name, place, tried in sorted(keys.reads):
        if orphan(name) and all(orphan(other) for other in tried):
            out.setdefault(name, []).append(place)
    return out


@cache
def _orphans() -> dict[str, list[str]]:
    keys = _Keys()
    for path in [*sorted(PKG_ROOT.rglob("*.py")), *sorted((REPO_ROOT / "scripts").rglob("*.py"))]:
        rel = path.relative_to(PKG_ROOT).as_posix() if path.is_relative_to(PKG_ROOT) else path.relative_to(REPO_ROOT).as_posix()
        reader = rel.split("/")[0] in READERS and rel not in EXTERNAL_API
        keys.add_module(rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)), reader=reader)
    for path in sorted((REPO_ROOT / "config").rglob("*.yaml")):
        keys.written.update(_YAML_KEY.findall(path.read_text(encoding="utf-8")))
    return _missing(keys)


def _baseline() -> list[str]:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if UPDATE:
        kept = sorted(set(baseline) & set(_orphans()))
        if kept != baseline:
            BASELINE_PATH.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
        return kept
    return baseline


def test_no_new_key_is_read_that_nobody_writes() -> None:
    new = {name: places for name, places in _orphans().items() if name not in _baseline()}
    assert not new, (
        "Keys that are read but written nowhere in src/, scripts/ or config/, so the reader always gets None:\n"
        + "\n".join(f"  {name!r} at {', '.join(places)}" for name, places in new.items())
        + "\nLook up the name in the writer. An old name kept for old files goes after the current one, "
        'doc.get("new", doc.get("old")). A module that parses the answer of an outside service goes to EXTERNAL_API.'
    )


def test_baseline_only_shrinks() -> None:
    baseline = _baseline()
    assert baseline == sorted(set(baseline)), f"{BASELINE_PATH.name} must be sorted and unique"
    stale = sorted(set(baseline) - set(_orphans()))
    assert not stale, (
        f"{', '.join(stale)}: written or no longer read. Drop them from {BASELINE_PATH.name} with\n"
        "  ORPHAN_KEYS_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_orphan_key_ratchet.py"
    )


def _found(reader: str, writer: str = "") -> list[str]:
    keys = _Keys()
    keys.add_module("scripts/writer.py", ast.parse(writer), reader=False)
    keys.add_module("analytics/reader.py", ast.parse(reader), reader=True)
    return list(_missing(keys))


def test_the_scan_sees_a_lost_key_and_leaves_ordinary_code_alone() -> None:
    writer = 'state = {"ex_ante_beta_btc": beta, "risk": {"lockup_hours": 4.0}}\nstate["tick_ms"] = 1'
    assert _found('state.get("ex_ante_btc_beta")', writer) == ["ex_ante_btc_beta"]
    assert _found('next(x for x in (state.get("ex_ante_beta_btc"), state.get("beta_btc")) if x)', writer) == ["beta_btc"]
    assert _found('state["tick_ms"], state["risk"].get("lockup_hours"), state.get("ex_ante_beta_btc")', writer) == []
    # The old name of a renamed key, for files written before the rename; without a current name it is a lost key.
    assert _found('state.get("tick_ms", state.get("ts")) or _f(state.get("tick_ms"), _f(state.get("time_ms")))', writer) == []
    assert _found('state.get("tick_time", state.get("ts"))', writer) == ["tick_time", "ts"]
    # An exchange's field, an environment variable, a name built or listed elsewhere.
    names = 'doc[f"paper_fees_{w}"] = 1\nCOUNTS = ("cycles",)'
    assert _found('row.get("markPx"), env.get("HL_FLAG"), doc["paper_fees_7d"], doc.get("cycles")', names) == []
