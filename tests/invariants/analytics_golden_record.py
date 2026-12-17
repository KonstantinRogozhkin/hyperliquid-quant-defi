"""pytest plugin that records desk analytics calls of the regular test suite as golden scenarios.

Not collected by pytest (no ``test_`` prefix). Every outermost call of an
``analytics_golden.ENTRYPOINTS`` function made by a test is saved, with its inputs, to
``$ANALYTICS_GOLDEN_RECORD_DIR/<n>.json``; a call whose arguments cannot be encoded (files outside
the test's tmp dir, pre-filled parquet caches, unknown objects) is skipped. Module monkeypatches made
by the recorded test are *not* part of a scenario: the golden output is whatever the replay produces,
so only replays that are deterministic and raise nothing are kept.

Regenerate (only when the analytics payload changes on purpose)::

    rm -rf /tmp/analytics_rec && ANALYTICS_GOLDEN_RECORD_DIR=/tmp/analytics_rec .venv/bin/pytest -q -n 0 \\
        -p tests.invariants.analytics_golden_record $(grep -rlE 'hl_analytics_risk|/api/v1/analytics' tests --include='test_*.py')
    .venv/bin/python -m tests.invariants.analytics_golden_select /tmp/analytics_rec
    ANALYTICS_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_analytics_golden.py
"""

from __future__ import annotations

import functools
import importlib
import itertools
import json
import os
from pathlib import Path
import time
from typing import Any

from tests.invariants.analytics_golden import ENTRYPOINTS, MODULE, ROOT_TOKEN, SECRET_ENV_RE, Unencodable, encode
from tests.invariants.carry_golden import capture_files

_counter = itertools.count()
_depth = 0


def _scenario_root(values: list[Any]) -> Path | None:
    """The pytest ``tmp_path`` of the recording test (``.../pytest-of-<user>/pytest-<n>/<test>``)."""
    paths = [v for v in values if isinstance(v, Path)]
    if not paths:
        return None
    parts = paths[0].parts
    idx = next((i for i, p in enumerate(parts) if p.startswith("pytest-") and not p.startswith("pytest-of-")), None)
    if idx is None or idx + 1 >= len(parts) or not any(p.startswith("pytest-of-") for p in parts):
        raise Unencodable("path outside pytest tmp dir")
    root = Path(*parts[: idx + 2])
    if not all(p == root or root in p.parents for p in paths):
        raise Unencodable("paths in different roots")
    return root


def _wrap(name: str, real: Any) -> Any:
    out_dir = Path(os.environ["ANALYTICS_GOLDEN_RECORD_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    @functools.wraps(real)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _depth
        if _depth:
            return real(*args, **kwargs)
        scenario: dict[str, Any] | None = None
        try:
            if kwargs.get("parquet_cache"):
                raise Unencodable("pre-filled parquet cache")
            root = _scenario_root([*args, *kwargs.values()])
            env = {k: v for k, v in os.environ.items() if k.startswith("HL_")}
            if any(SECRET_ENV_RE.search(k) for k in env):
                raise Unencodable("credential-like env")
            files = capture_files(root) if root is not None else {}
            for spec in files.values():
                if "__text__" in spec and root is not None:
                    spec["__text__"] = spec["__text__"].replace(str(root), ROOT_TOKEN)
            scenario = {
                "call": name,
                "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0],
                "now_ms": int(time.time() * 1000),
                "env": {k: (v.replace(str(root), ROOT_TOKEN) if root else v) for k, v in sorted(env.items())},
                "args": [encode(a, root) for a in args],
                "kwargs": {k: encode(v, root) for k, v in kwargs.items()},
                "files": files,
            }
        except (Unencodable, OSError, ValueError):
            scenario = None
        _depth += 1
        try:
            result = real(*args, **kwargs)
        finally:
            _depth -= 1
        if scenario is not None:
            path = out_dir / f"{os.getpid()}_{next(_counter):05d}.json"
            path.write_text(json.dumps(scenario, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        return result

    return wrapper


def pytest_configure(config: Any) -> None:  # noqa: ARG001 - pytest hook signature
    if not os.environ.get("ANALYTICS_GOLDEN_RECORD_DIR"):
        return
    mod = importlib.import_module(MODULE)
    for fn_name in ENTRYPOINTS:
        setattr(mod, fn_name, _wrap(fn_name, getattr(mod, fn_name)))
