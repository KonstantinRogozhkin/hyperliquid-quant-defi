"""Portfolio files (``config/portfolios``): a file that is not what its author meant is rejected, and a broken
research file never stops the live fund's risk watch."""

from __future__ import annotations

from collections.abc import Iterator
import copy
from pathlib import Path
import shutil
from typing import Any

import pytest

from hl_quant.autopilot import market_data, risk_budget
from hl_quant.autopilot.portfolios.spec import (
    PortfolioConfigError,
    load_portfolio_specs,
    parse_portfolio,
    watched_portfolio_specs,
)
from hl_quant.autopilot.portfolios.worker import watch_paper_risk_once
from hl_quant.common.config_loader import load_yaml_config
from hl_quant.scheduler import WorkerScheduler, build_job_specs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"

BROKEN_FILES = {
    "syntax": "id: trial_b\nlimits: {xs_cap: 0.3\n",
    "tab": "id: trial_b\n\tname: B\n",
    "unknown_tag": "id: !!python/object:builtins.dict {}\n",
    "not_a_mapping": "- trial_b\n",
    "empty": "",
}


@pytest.mark.parametrize("body", BROKEN_FILES.values(), ids=BROKEN_FILES.keys())
def test_a_broken_research_file_does_not_stop_the_live_risk_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], body: str
) -> None:
    root, paper = tmp_path / "app", tmp_path / "data" / "paper"
    shutil.copytree(CONFIG, root / "config")
    (root / "config" / "portfolios" / "trial_b.yaml").write_text(body, encoding="utf-8")
    allocator = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    worker = WorkerScheduler(root_dir=root, data_dir=tmp_path / "data", jobs=[allocator], telegram_enabled=False)
    watched: list[str] = []

    def _check(root_dir: Path, *, portfolio_id: str = "autopilot", **_k: Any) -> bool:
        assert root_dir == paper
        watched.append(portfolio_id)
        return False

    monkeypatch.setattr(market_data, "fetch_mid_prices", lambda *_a, **_k: {})
    monkeypatch.setattr(risk_budget, "check_paper_book", _check)
    watch_paper_risk_once(worker, allocator, None)
    assert watched == ["autopilot"]
    assert "portfolio configs unreadable (PortfolioConfigError)" in capsys.readouterr().err


@pytest.mark.parametrize("body", BROKEN_FILES.values(), ids=BROKEN_FILES.keys())
def test_a_broken_file_is_a_config_error_that_names_the_file(tmp_path: Path, body: str) -> None:
    folder = tmp_path / "portfolios"
    folder.mkdir()
    (folder / "trial_b.yaml").write_text(body, encoding="utf-8")
    with pytest.raises(PortfolioConfigError, match="trial_b.yaml"):
        load_portfolio_specs(tmp_path)
    assert watched_portfolio_specs(tmp_path, tmp_path) == []
    with pytest.raises(ValueError):
        load_yaml_config(folder / "trial_b.yaml")


# --------------------------------------------------------------------------- every key of every file

# Optional settings: ``null`` is their documented "not set".
_NULL_OK = frozenset({"capital_usd", "min_sharpe", "max_drawdown_pct", "bounded_tilt_max", "micro_alpha_unproven_cap_weight"})


def _paths(node: Any, prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """Every mapping key of a document, sections included."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield (*prefix, key)
            yield from _paths(value, (*prefix, key))


def _parent(doc: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    for key in path[:-1]:
        doc = doc[key]
    return doc


def _wrong_types(key: str, value: Any) -> list[Any]:
    """Values an editor could leave in place of ``value`` that are not of its type."""
    nothing = [] if key in _NULL_OK else [None]
    if isinstance(value, bool):
        return ["false", "true", 0, 1, [value], *nothing]
    if isinstance(value, (int, float)):
        return [str(value), True, [value], {"value": value}, *nothing]
    if isinstance(value, str):
        return [7, False, [value], {"value": value}, *nothing]
    if isinstance(value, list):
        return ["text", 7, False, dict.fromkeys(value, 0.1), *nothing]
    return ["text", 7, False, list(value)]  # ``null``: a section left empty, the same as no section


def _accepted(doc: dict[str, Any], where: str) -> bool:
    """``False`` when the file is rejected. Any other exception is a bug of the parser and fails the test."""
    try:
        parse_portfolio(doc, where)
    except PortfolioConfigError:
        return False
    return True


PORTFOLIO_FILES = sorted((CONFIG / "portfolios").glob("*.yaml"))


@pytest.mark.parametrize("path", PORTFOLIO_FILES, ids=lambda p: p.stem)
def test_a_misspelled_key_is_rejected_in_every_section(path: Path) -> None:
    doc = load_yaml_config(path)
    assert _accepted(doc, path.name)
    missed = []
    for keys in _paths(doc):
        bad = copy.deepcopy(doc)
        parent = _parent(bad, keys)
        parent[f"{keys[-1]}x"] = parent.pop(keys[-1])
        if _accepted(bad, path.name):
            missed.append(".".join(keys))
    assert missed == []


@pytest.mark.parametrize("path", PORTFOLIO_FILES, ids=lambda p: p.stem)
def test_a_value_of_another_type_is_rejected_in_every_section(path: Path) -> None:
    doc = load_yaml_config(path)
    missed = []
    for keys in _paths(doc):
        for wrong in _wrong_types(keys[-1], _parent(doc, keys)[keys[-1]]):
            bad = copy.deepcopy(doc)
            _parent(bad, keys)[keys[-1]] = wrong
            if _accepted(bad, path.name):
                missed.append(f"{'.'.join(keys)}={wrong!r}")
    assert missed == []


@pytest.mark.parametrize("key", ["reserve_floor", "target_ann_vol_pct", "vol_floor_pct", "min_vol_scale", "sharpe_blend"])
def test_the_vol_target_numbers_have_a_range(key: str) -> None:
    doc = load_yaml_config(CONFIG / "portfolios" / "v5_target_30.yaml")
    value = doc["allocator"]["params"][key]
    for bad_value in (-value, value * 100, float("nan"), float("inf")):
        bad = copy.deepcopy(doc)
        bad["allocator"]["params"][key] = bad_value
        with pytest.raises(PortfolioConfigError, match=key):
            parse_portfolio(bad, "v5_target_30.yaml")


def test_a_setting_the_allocator_would_ignore_is_rejected() -> None:
    fixed = load_yaml_config(next(p for p in PORTFOLIO_FILES if load_yaml_config(p)["allocator"]["type"] == "fixed"))
    sharpe = load_yaml_config(CONFIG / "portfolios" / "max_sharpe.yaml")
    for doc, extra in ((fixed, {"params": {"active_budget": 0.1}}), (sharpe, {"targets": {"cex_dex_paper": 0.1}}), (sharpe, {"preset": "v1"})):
        with pytest.raises(PortfolioConfigError, match="allocator"):
            parse_portfolio({**doc, "allocator": {**doc["allocator"], **extra}}, "x.yaml")
