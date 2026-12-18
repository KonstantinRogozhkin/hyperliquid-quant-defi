"""Ratchet: direct environment reads in ``src/hl_quant/`` may only shrink.

``hl_quant.common.env`` is the one place that parses environment variables (canonical
``env_bool`` / ``env_int`` / ``env_float`` / ``env_str``, the strict ``env_bool_strict``, and the
typed registry accessors). Two rules keep it that way:

1. **Per-file count.** ``tests/fixtures/env_reads_baseline.json`` maps each module to its number
   of direct ``os.environ.get`` / ``os.getenv`` calls (outside ``common/env.py``). A module may not
   exceed its count, and a module not in the baseline may not read the environment directly. Use
   the parsers in ``hl_quant.common.env`` instead. Tighten the baseline (it never loosens) with::

       ENV_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_env_reads_ratchet.py

2. **Shared variables go through the registry.** A variable named by a literal in a direct read,
   or in any env helper call (``env_bool("X")``, ``_env_flag("X")``, ...), in two or more modules
   must get a typed accessor in ``hl_quant.common.env`` instead. The only exceptions are the
   reviewed execution-plane and secret variables in ``SHARED_OUTSIDE_REGISTRY``, whose strict
   per-site parsing is intentionally left alone (see ``SECURITY.md``). That list may only shrink.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "hl_quant"
ENV_MODULE = "common/env.py"
BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "env_reads_baseline.json"
UPDATE = os.environ.get("ENV_RATCHET_UPDATE", "").strip() == "1"
_UPDATE_CMD = "ENV_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_env_reads_ratchet.py"

_DIRECT_CALLEES = frozenset({"os.getenv", "os.environ.get", "getenv", "environ.get"})
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")

# Read in 2+ modules on purpose, each with its own strict parsing: Testnet signing credentials and
# execution-plane limits (scheduler argv builder + executor), and Telegram bot secrets. Never add
# to this set: give a new shared variable a typed accessor in ``hl_quant.common.env``.
SHARED_OUTSIDE_REGISTRY: frozenset[str] = frozenset(
    {
        "HL_MM_COINS",
        "HL_TESTNET_ACCOUNT_ADDRESS",
        "HL_TESTNET_ALLOW_COINS",
        "HL_TESTNET_MAX_CHILD_USD",
        "HL_TESTNET_MAX_ENTRY_SPREAD_BPS",
        "HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT",
        "HL_TESTNET_MIN_TOP5_DEPTH_USD",
        "HL_TESTNET_PRIVATE_KEY",
        "HL_TESTNET_SIGNAL_SOURCE",
        "HL_TESTNET_TWO_LEG_SEQUENTIAL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_SIGNAL_BOT_TOKEN",
        "TELEGRAM_SIGNAL_CHAT_ID",
    }
)


def _modules() -> list[tuple[str, ast.Module]]:
    out: list[tuple[str, ast.Module]] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT).as_posix()
        if "__pycache__" in path.parts or rel == ENV_MODULE:
            continue
        out.append((rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))))
    return out


def _callee(func: ast.expr) -> str:
    """Dotted name of a call target (``os.environ.get``); ``?`` stands for any other expression."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return f"{_callee(func.value)}.{func.attr}"
    return "?"


@lru_cache(maxsize=1)
def _scan() -> tuple[dict[str, int], dict[str, set[str]]]:
    """``(direct-read count per module, env var name -> modules naming it in a read/helper call)``."""
    counts: dict[str, int] = {}
    readers: dict[str, set[str]] = defaultdict(set)
    for rel, tree in _modules():
        n_direct = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            callee = _callee(node.func)
            direct = callee in _DIRECT_CALLEES
            n_direct += int(direct)
            if not (direct or "env" in callee.lower()) or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and _ENV_NAME_RE.match(first.value):
                readers[first.value].add(rel)
        if n_direct:
            counts[rel] = n_direct
    return counts, readers


def _load_baseline() -> dict[str, int]:
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and all(isinstance(v, int) for v in data.values()), "baseline must map module -> int"
    return data


def tightened(baseline: dict[str, int], current: dict[str, int]) -> dict[str, int]:
    """Baseline after a tightening pass: drop modules without reads, lower counts; never add or raise."""
    return {rel: min(limit, current[rel]) for rel, limit in sorted(baseline.items()) if rel in current}


def _baseline() -> dict[str, int]:
    baseline = _load_baseline()
    if UPDATE:
        new = tightened(baseline, _scan()[0])
        if new != baseline:
            BASELINE_PATH.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return new
    return baseline


def test_scanner_sees_direct_reads() -> None:
    tree = ast.parse('import os\nos.environ.get("HL_A")\nos.getenv("HL_B", "")\nenv_bool("HL_C")\nx.get("HL_D")\n')
    calls = [_callee(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert sum(c in _DIRECT_CALLEES for c in calls) == 2
    counts, readers = _scan()
    assert ENV_MODULE not in counts
    assert "HL_BUILD_SHA" not in readers  # only read through the registry accessor


def test_no_new_modules_read_env_directly() -> None:
    new = sorted(set(_scan()[0]) - set(_baseline()))
    assert not new, (
        f"New direct os.environ.get / os.getenv reads in: {', '.join(new)}.\n"
        "Use hl_quant.common.env (env_bool / env_int / env_float / env_str or a registry accessor). "
        "Never add a module to tests/fixtures/env_reads_baseline.json by hand."
    )


def test_direct_env_reads_do_not_grow() -> None:
    baseline = _baseline()
    grown = {rel: (baseline[rel], n) for rel, n in _scan()[0].items() if rel in baseline and n > baseline[rel]}
    assert not grown, (
        "Direct os.environ.get / os.getenv reads grew above the ratchet baseline:\n"
        + "\n".join(f"  {rel}: {n} > limit {limit}" for rel, (limit, n) in sorted(grown.items()))
        + "\nRead the variable through hl_quant.common.env instead. "
        "Never raise a limit in tests/fixtures/env_reads_baseline.json."
    )


def test_baseline_is_tight() -> None:
    baseline = _baseline()
    current = _scan()[0]
    loose = tightened(baseline, current)
    assert loose == baseline, (
        "tests/fixtures/env_reads_baseline.json is looser than the code (reads were removed). "
        f"Tighten it with:\n    {_UPDATE_CMD}"
    )


def test_shared_variables_go_through_the_registry() -> None:
    _, readers = _scan()
    shared = {name: sorted(mods) for name, mods in readers.items() if len(mods) >= 2}
    unregistered = {name: mods for name, mods in shared.items() if name not in SHARED_OUTSIDE_REGISTRY}
    assert not unregistered, (
        "Environment variable(s) read in two or more modules outside the registry:\n"
        + "\n".join(f"  {name}: {', '.join(mods)}" for name, mods in sorted(unregistered.items()))
        + "\nAdd a typed accessor (one-line doc + REGISTRY entry) to hl_quant/common/env.py and use it at "
        "every call site. Execution/money flags keep their strict parsing (env_bool_strict), never env_bool."
    )
    stale = sorted(SHARED_OUTSIDE_REGISTRY - set(shared))
    assert not stale, f"Remove no-longer-shared names from SHARED_OUTSIDE_REGISTRY: {', '.join(stale)}"
