"""pytest plugin that records carry-tick calls of the regular test suite as golden scenarios.

Not collected by pytest (no ``test_`` prefix). Every call of the four carry ticks made by a test is
saved, with its inputs, to ``$CARRY_GOLDEN_RECORD_DIR/<n>.json``; a call whose arguments cannot be
encoded (custom transports, local dataclasses, files outside the test's tmp dir) is skipped. Module
monkeypatches made by the recorded test are *not* part of a scenario: the golden output is whatever
the replay produces, so only replays that are deterministic and raise nothing are kept.

Regenerate (only when the four tick functions change on purpose)::

    rm -rf /tmp/carry_rec && CARRY_GOLDEN_RECORD_DIR=/tmp/carry_rec .venv/bin/pytest -q -n 0 \\
        -p tests.invariants.carry_golden_record $(grep -rlE 'run_(cex_dex|spot_perp|cross_dex|hip3)_paper_tick' tests --include='test_*.py')
    .venv/bin/python -m tests.invariants.carry_golden_select /tmp/carry_rec
    CARRY_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_carry_tick_golden.py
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

from tests.invariants.carry_golden import (
    ENTRYPOINTS,
    ROOT_TOKEN,
    SECRET_ENV_RE,
    Unencodable,
    call_key,
    capture_files,
    encode,
)

_FETCHER_KWARGS = ("book_fetcher", "settled_funding_fetcher")
_counter = itertools.count()
_depth = 0


class _RecordingFetcher:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[Any] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            key = call_key(args, kwargs)
        except Unencodable:
            key = None
        try:
            out = self.inner(*args, **kwargs)
        except Exception as exc:
            if key is not None:
                self.calls.append([key, {"__raise__": f"{type(exc).__module__}:{type(exc).__qualname__}", "msg": str(exc)}])
            raise
        if key is not None:
            try:
                self.calls.append([key, encode(out)])
            except Unencodable:
                self.calls.append([key, {"__raise__": "builtins:RuntimeError", "msg": "unencodable fetcher result"}])
        return out


def _scenario_root(values: list[Any]) -> Path | None:
    """The pytest ``tmp_path`` of the recording test (``.../pytest-of-<user>/pytest-<n>/<test>``)."""
    paths = [v for v in values if isinstance(v, Path)]
    if not paths:
        return None
    parts = paths[0].parts
    idx = next((i for i, p in enumerate(parts) if p.startswith("pytest-") and not p.startswith("pytest-of-")), None)
    if idx is None or idx + 1 >= len(parts) or not any(p.startswith("pytest-of-") for p in parts):
        return None
    root = Path(*parts[: idx + 2])
    if not all(p == root or root in p.parents for p in paths):
        return None
    return root


def _wrap(name: str, real: Any) -> Any:
    out_dir = Path(os.environ["CARRY_GOLDEN_RECORD_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    @functools.wraps(real)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _depth
        if _depth:
            return real(*args, **kwargs)
        scenario: dict[str, Any] | None = None
        fetchers: dict[str, _RecordingFetcher] = {}
        try:
            root = _scenario_root([*args, *kwargs.values()])
            if root is None:
                raise Unencodable("no tmp root")
            enc_kwargs: dict[str, Any] = {}
            for k, v in kwargs.items():
                if k in _FETCHER_KWARGS and v is not None:
                    fetchers[k] = _RecordingFetcher(v)
                    enc_kwargs[k] = None
                else:
                    enc_kwargs[k] = encode(v, root)
            enc_args = [encode(a, root) for a in args]
            env = {k: v for k, v in os.environ.items() if k.startswith("HL_")}
            if any(SECRET_ENV_RE.search(k) for k in env):
                raise Unencodable("credential-like env")
            files = capture_files(root)
            for spec in files.values():
                if "__text__" in spec:
                    spec["__text__"] = spec["__text__"].replace(str(root), ROOT_TOKEN)
            now_ms = kwargs.get("now_ms")
            scenario = {
                "call": name,
                "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0],
                "now_ms": int(now_ms) if now_ms is not None else int(time.time() * 1000),
                "env": {k: v.replace(str(root), ROOT_TOKEN) for k, v in sorted(env.items())},
                "args": enc_args,
                "kwargs": enc_kwargs,
                "files": files,
            }
            kwargs = {**kwargs, **fetchers}
        except (Unencodable, OSError, ValueError):
            scenario = None
        _depth += 1
        try:
            result = real(*args, **kwargs)
        finally:
            _depth -= 1
        if scenario is not None:
            for k, f in fetchers.items():
                scenario["kwargs"][k] = {"__fetcher__": f.calls}
            path = out_dir / f"{os.getpid()}_{next(_counter):05d}.json"
            path.write_text(json.dumps(scenario, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        return result

    return wrapper


def pytest_configure(config: Any) -> None:  # noqa: ARG001 - pytest hook signature
    if not os.environ.get("CARRY_GOLDEN_RECORD_DIR"):
        return
    for fn_name, mod_name in ENTRYPOINTS.items():
        mod = importlib.import_module(mod_name)
        setattr(mod, fn_name, _wrap(fn_name, getattr(mod, fn_name)))
