"""Ratchets: ad-hoc HTTP clients and silent ``except`` bodies in ``src/`` and ``scripts/`` may only shrink.

1. ``httpx.Client(`` / ``httpx.AsyncClient(`` constructions outside ``hl_quant.common.http`` and the
   execution modules in :data:`HTTP_CLIENT_EXEMPT` are frozen per file by
   ``tests/fixtures/http_client_baseline.json``. New read-only fetchers build clients with
   ``hl_quant.common.http.make_client`` (explicit timeout/limits, opt-in retry of idempotent reads only).
2. Silent handlers (``except ...:`` whose whole body is ``pass`` or ``continue``) are frozen per file by
   ``tests/fixtures/silent_excepts_baseline.json`` as ``{"all": n, "broad": m}``, where ``broad`` counts
   ``except Exception`` / ``BaseException`` / bare ``except`` (also inside a tuple). Log the fallback with
   ``hl_quant.common.degradation.note_degraded`` or narrow the exception type instead.

Both baselines stay tight (a file that improved lowers its limit, a cleaned file leaves the baseline) and
never loosen. Tighten them with::

    HTTP_EXCEPT_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_http_and_except_ratchet.py
"""

from __future__ import annotations

import ast
import functools
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS = (REPO_ROOT / "src", REPO_ROOT / "scripts")
HTTP_BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "http_client_baseline.json"
EXCEPT_BASELINE_PATH = REPO_ROOT / "tests" / "fixtures" / "silent_excepts_baseline.json"
UPDATE = os.environ.get("HTTP_EXCEPT_RATCHET_UPDATE", "").strip() == "1"
_UPDATE_CMD = "HTTP_EXCEPT_RATCHET_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_http_and_except_ratchet.py"

# The shared factory itself, plus order-placing / fund-moving execution paths that deliberately keep
# their own single-shot clients (never retried; see SECURITY.md execution hard-pinning).
HTTP_CLIENT_EXEMPT: tuple[str, ...] = (
    "src/hl_quant/common/http.py",
    "src/hl_quant/cross_usdc_micro_execution.py",
    "src/hl_quant/hl_testnet_executor.py",
    "src/hl_quant/mm_testnet_ledger.py",
    "src/hl_quant/apps/testnet_executor/",
    "src/hl_quant/execution/",
)
_BROAD = frozenset({"Exception", "BaseException"})


def _py_files() -> list[Path]:
    return sorted(p for root in SCAN_ROOTS for p in root.rglob("*.py"))


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def count_http_clients(tree: ast.AST) -> int:
    """``httpx.Client(...)`` / ``httpx.AsyncClient(...)`` calls, and bare ``Client(...)`` imported from httpx."""
    from_httpx: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "httpx":
            from_httpx.update(a.asname or a.name for a in node.names if a.name in {"Client", "AsyncClient"})
    n = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr in {"Client", "AsyncClient"}:
            if isinstance(fn.value, ast.Name) and fn.value.id == "httpx":
                n += 1
        elif isinstance(fn, ast.Name) and fn.id in from_httpx:
            n += 1
    return n


def _is_broad(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    if t is None:
        return True
    names = t.elts if isinstance(t, ast.Tuple) else [t]
    return any(isinstance(x, ast.Name) and x.id in _BROAD for x in names)


def count_silent_excepts(tree: ast.AST) -> dict[str, int]:
    all_n = broad_n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and len(node.body) == 1:
            if isinstance(node.body[0], (ast.Pass, ast.Continue)):
                all_n += 1
                broad_n += int(_is_broad(node))
    return {"all": all_n, "broad": broad_n}


@functools.lru_cache(maxsize=1)
def _current() -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    http: dict[str, int] = {}
    excepts: dict[str, dict[str, int]] = {}
    for path in _py_files():
        rel = _rel(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        n_http = count_http_clients(tree)
        if n_http and not rel.startswith(HTTP_CLIENT_EXEMPT):
            http[rel] = n_http
        silent = count_silent_excepts(tree)
        if silent["all"]:
            excepts[rel] = silent
    return http, excepts


def tightened_http(baseline: dict[str, int], current: dict[str, int]) -> dict[str, int]:
    """Drop cleaned files and lower limits; never add files or raise limits."""
    return {f: min(limit, current[f]) for f, limit in sorted(baseline.items()) if current.get(f, 0) > 0}


def tightened_excepts(
    baseline: dict[str, dict[str, int]], current: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for f, limits in sorted(baseline.items()):
        cur = current.get(f)
        if not cur:
            continue
        out[f] = {k: min(int(limits.get(k, 0)), int(cur.get(k, 0))) for k in ("all", "broad")}
    return out


def _load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path.name} must be a JSON object"
    return data


def _baselines() -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    http_base: dict[str, int] = _load(HTTP_BASELINE_PATH)
    exc_base: dict[str, dict[str, int]] = _load(EXCEPT_BASELINE_PATH)
    if UPDATE:
        http_cur, exc_cur = _current()
        new_http = tightened_http(http_base, http_cur)
        new_exc = tightened_excepts(exc_base, exc_cur)
        if new_http != http_base:
            HTTP_BASELINE_PATH.write_text(json.dumps(new_http, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if new_exc != exc_base:
            EXCEPT_BASELINE_PATH.write_text(json.dumps(new_exc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return new_http, new_exc
    return http_base, exc_base


def test_no_new_ad_hoc_http_clients() -> None:
    http_base, _ = _baselines()
    http_cur, _ = _current()
    grown = {f: (http_base.get(f, 0), n) for f, n in http_cur.items() if n > http_base.get(f, 0)}
    assert not grown, (
        "Ad-hoc httpx client construction(s) above the ratchet baseline:\n"
        + "\n".join(f"  {f}: {n} > limit {limit}" for f, (limit, n) in sorted(grown.items()))
        + "\nBuild clients with hl_quant.common.http.make_client(timeout=..., retries=...) instead. "
        "Never raise a limit in tests/fixtures/http_client_baseline.json."
    )


def test_no_new_silent_excepts() -> None:
    _, exc_base = _baselines()
    _, exc_cur = _current()
    grown: list[str] = []
    for f, cur in sorted(exc_cur.items()):
        limits = exc_base.get(f, {"all": 0, "broad": 0})
        for k in ("all", "broad"):
            if cur[k] > int(limits.get(k, 0)):
                grown.append(f"  {f}: {k} {cur[k]} > limit {limits.get(k, 0)}")
    assert not grown, (
        "Silent `except ...: pass/continue` handler(s) above the ratchet baseline:\n"
        + "\n".join(grown)
        + "\nNarrow the exception type, or keep the fallback and record it with "
        "hl_quant.common.degradation.note_degraded(__name__, '<op>', exc). "
        "Never raise a limit in tests/fixtures/silent_excepts_baseline.json."
    )


def test_baselines_are_tight() -> None:
    http_base, exc_base = _baselines()
    http_cur, exc_cur = _current()
    exp_http = tightened_http(http_base, http_cur)
    loose = [f"http {f}: {lim} -> {exp_http.get(f, 'removed')}" for f, lim in http_base.items() if exp_http.get(f) != lim]
    exp_exc = tightened_excepts(exc_base, exc_cur)
    loose += [f"except {f}: {lim} -> {exp_exc.get(f, 'removed')}" for f, lim in exc_base.items() if exp_exc.get(f) != lim]
    assert not loose, "Ratchet baselines shrank; tighten them:\n  " + "\n  ".join(sorted(loose)) + f"\nRun: {_UPDATE_CMD}"


def test_tightening_never_loosens() -> None:
    assert tightened_http({"a.py": 3, "b.py": 2, "gone.py": 1}, {"a.py": 5, "b.py": 1, "new.py": 4}) == {
        "a.py": 3,
        "b.py": 1,
    }
    assert tightened_excepts(
        {"a.py": {"all": 4, "broad": 2}, "gone.py": {"all": 1, "broad": 1}},
        {"a.py": {"all": 6, "broad": 1}, "new.py": {"all": 1, "broad": 1}},
    ) == {"a.py": {"all": 4, "broad": 1}}


def test_counters_see_the_patterns() -> None:
    tree = ast.parse(
        "import httpx\nfrom httpx import Client as C\n"
        "a = httpx.Client(timeout=1)\nb = httpx.AsyncClient()\nc = C()\n"
        "try:\n    pass\nexcept Exception:\n    pass\n"
        "try:\n    pass\nexcept (ValueError, BaseException):\n    pass\n"
        "for _ in []:\n    try:\n        pass\n    except KeyError:\n        continue\n"
        "try:\n    pass\nexcept Exception as exc:\n    print(exc)\n"
    )
    assert count_http_clients(tree) == 3
    assert count_silent_excepts(tree) == {"all": 3, "broad": 2}
