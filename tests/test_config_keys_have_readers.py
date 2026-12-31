"""Every key of ``config/`` has a reader: a key that changes nothing misleads whoever edits it.

* The files read key by key are loaded through their production readers on a document that records which keys were
  asked for. A key nobody asked for is a typo or a setting that was never connected.
* The files with a strict loader reject an unknown key themselves.
* A knob of ``strategies/autopilot.yaml`` that the live fund's policy overrides is marked in the file, and the mark
  is checked against the config the fund really ticks with.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import copy
from functools import lru_cache
import importlib.util
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any

import pytest
from typer.testing import CliRunner
import yaml

from hl_quant import cross_usdc_micro_execution as cross_usdc
from hl_quant.apps.cex_dex import state as cex_dex_state
from hl_quant.apps.cex_dex_canary.contract import load_contract
from hl_quant.apps.low_latency_daemon.daemon import load_low_latency_config_from_yaml
from hl_quant.autopilot.config import _load_boros_sandbox_yaml_defaults
from hl_quant.autopilot.portfolios.spec import parse_portfolio, primary_policy
from hl_quant.common import config_loader
from hl_quant.common.config_loader import (
    build_autopilot_cli_args_from_config,
    build_eligibility_policy_from_config,
    load_env_config,
    load_scheduler_param_defaults,
    load_yaml_config,
)
from hl_quant.promoted_pool_policy import load_promoted_pool_graduation_policy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
# Notes for a person: they describe the file or an entry and are not settings.
_NOTES = frozenset({"version", "strategy_id", "review_reason"})
# Tables of entries of one shape: a field counts as read when it is read in any entry.
_TABLES = frozenset({"value_flags", "bool_flags", "toxic_blacklist_meta"})
_YEAR_3000_MS = 32_503_680_000_000


def _script(rel: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"config_keys_{Path(rel).stem}", ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Recorded(dict[str, Any]):
    """A document that remembers which keys were asked for by name or walked over with ``items``."""

    def __init__(self, doc: dict[str, Any], seen: set[tuple[str, ...]], path: tuple[str, ...] = ()) -> None:
        self._seen, self._path = seen, path
        table = len(path) == 1 and path[0] in _TABLES
        super().__init__(
            {k: _Recorded(v, seen, (*path, "*" if table else k)) if isinstance(v, dict) else v for k, v in doc.items()}
        )

    def _mark(self, key: str) -> None:
        self._seen.add((*self._path, key))

    def __getitem__(self, key: str) -> Any:
        self._mark(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._mark(key)
        return super().get(key, default)

    def items(self) -> Any:
        for key in self:
            self._mark(key)
        return super().items()


def _keys(doc: dict[str, Any], path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    table = len(path) == 1 and path[0] in _TABLES
    for key, value in doc.items():
        yield (*path, key)
        if isinstance(value, dict):
            yield from _keys(value, (*path, "*" if table else key))


def _read_autopilot() -> None:
    build_autopilot_cli_args_from_config({})
    _load_boros_sandbox_yaml_defaults()
    load_promoted_pool_graduation_policy()


def _read_mm() -> None:
    load_low_latency_config_from_yaml()
    _script("scripts/ops/run_hl_market_data_daemon.py").load_market_data_daemon_defaults()


def _read_instruments() -> None:
    build_eligibility_policy_from_config()
    cex_dex_state._expired_ttl_blacklist_symbols(_YEAR_3000_MS)


READERS: dict[str, Callable[[], object]] = {
    "strategies/autopilot.yaml": _read_autopilot,
    "strategies/mm_hip3.yaml": _read_mm,
    "instruments.yaml": _read_instruments,
    "envs/mainnet.yaml": lambda: load_env_config("mainnet"),
    "envs/paper.yaml": lambda: load_env_config("paper"),
    "envs/testnet.yaml": lambda: load_env_config("testnet"),
    "cross_usdc_micro_execution.yml": lambda: cross_usdc.build_contract(CONFIG / "cross_usdc_micro_execution.yml"),
}
STRICT = ("strategies/cex_dex_canary.yaml", "strategies/scheduler_defaults.yaml")


def _unread(rel: str, doc: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: set[tuple[str, ...]] = set()
    recorded = _Recorded(doc, seen)
    real = config_loader.load_yaml_config
    with monkeypatch.context() as patch:
        patch.setattr(config_loader, "load_yaml_config", lambda p: recorded if Path(p) == CONFIG / rel else real(p))
        if rel == "cross_usdc_micro_execution.yml":  # it parses its file itself
            patch.setattr(cross_usdc.yaml, "safe_load", lambda _text: recorded)
        READERS[rel]()
    return sorted(".".join(k) for k in set(_keys(doc)) - seen if k[-1] not in _NOTES)


def test_every_file_under_config_is_covered() -> None:
    files = {p.relative_to(CONFIG).as_posix() for p in CONFIG.rglob("*") if p.suffix in {".yaml", ".yml"}}
    assert {f for f in files if not f.startswith("portfolios/")} == {*READERS, *STRICT}


@pytest.mark.parametrize("rel", READERS)
def test_every_key_is_read(rel: str, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = yaml.safe_load((CONFIG / rel).read_text(encoding="utf-8"))
    assert _unread(rel, doc, monkeypatch) == []


@pytest.mark.parametrize("rel", READERS)
def test_a_key_without_a_reader_is_noticed(rel: str, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = yaml.safe_load((CONFIG / rel).read_text(encoding="utf-8"))
    for path in {k[:-1] for k in _keys(doc)}:  # one planted key per section
        planted = copy.deepcopy(doc)
        node = planted
        for key in path:
            node = node[next(iter(node)) if key == "*" else key]
        if len(path) == 1 and path[0] in _TABLES:
            continue  # a new entry of a table has a reader; its fields are checked one level below
        node["no_reader"] = 1
        assert _unread(rel, planted, monkeypatch) == [".".join((*path, "no_reader"))]


@pytest.mark.parametrize("rel", STRICT)
def test_the_strict_loaders_reject_an_unknown_key(rel: str, tmp_path: Path) -> None:
    doc = load_yaml_config(CONFIG / rel)
    (tmp_path / rel).parent.mkdir()

    def _load(changed: dict[str, Any]) -> object:
        (tmp_path / rel).write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")
        return load_contract(tmp_path / rel) if "canary" in rel else load_scheduler_param_defaults(tmp_path)

    assert _load(doc)
    with pytest.raises(ValueError, match="no_reader"):
        _load({**doc, "no_reader": 1})


def test_portfolio_files_are_strict() -> None:
    doc = load_yaml_config(CONFIG / "portfolios" / "autopilot.yaml")
    with pytest.raises(ValueError, match="no_reader"):
        parse_portfolio({**doc, "no_reader": 1}, "autopilot.yaml")


# ----------------------------------------------------------------- knobs the live fund's policy overrides


class _Stop(Exception):
    """Ends the tick script once its config is known, before any network call."""


@lru_cache(maxsize=1)
def _tick_cli() -> ModuleType:
    return _script("scripts/analytics/run_hl_autopilot_tick.py")


def _fund_config(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> tuple[str, str] | None:
    """``(config of the flags, config the live fund ticks with)``, ``None`` when the CLI rejects a value."""
    cli = _tick_cli()
    seen: list[tuple[str, str]] = []

    def _tick(_client: Any, *, cfg: Any, risk_policy: Any, **_k: Any) -> None:
        seen.append((repr(cfg), repr(risk_policy.configure(cfg))))
        raise _Stop

    monkeypatch.setattr(cli.ap, "run_autopilot_tick", _tick)
    res = CliRunner().invoke(cli.app, argv)
    if not isinstance(res.exception, _Stop):
        assert res.exit_code == 2, res.output
        return None
    return seen[0]


def _other_values(default: str) -> list[str]:
    try:
        value = float(default)
    except ValueError:
        return [default.split(",")[0]] if "," in default else ["equal", "signal", "off"]
    if default.isdigit():
        return [str(int(value) + 1)]
    return [repr(v) for v in (value + 0.01, value / 2, value * 2, value + 1) if v != value]


def test_the_marks_name_exactly_the_knobs_the_live_fund_ignores(monkeypatch: pytest.MonkeyPatch) -> None:
    text = (CONFIG / "strategies" / "autopilot.yaml").read_text(encoding="utf-8")
    marked = set(re.findall(r"^  ([\w-]+):  # live fund: \S", text, flags=re.M))
    doc = yaml.safe_load(text)
    argv = build_autopilot_cli_args_from_config({})
    base = _fund_config(argv, monkeypatch)
    assert base is not None and primary_policy() is not None

    variants: dict[str, list[list[str]]] = {}
    for knob, spec in doc["value_flags"].items():
        at = argv.index(f"--{knob}") + 1
        variants[knob] = [[*argv[:at], other, *argv[at + 1 :]] for other in _other_values(str(spec["default"]))]
    for knob, spec in doc["bool_flags"].items():
        now, other = (spec["true_flag"], spec["false_flag"])[:: 1 if spec["default"] else -1]
        variants[knob] = [[a for a in argv if a != now] + ([other] if other else [])]

    ignored = set()
    for knob, tries in variants.items():
        results = [r for r in (_fund_config(t, monkeypatch) for t in tries) if r is not None and r[0] != base[0]]
        assert results, f"no other value of {knob} reaches the config"
        if all(fund == base[1] for _cfg, fund in results):
            ignored.add(knob)
    assert marked == ignored
