"""Invariant: every book a portfolio file admits is wired everywhere the fund needs to see it.

A new sleeve used to need about thirty edits, and a missed one stayed silent: no exposure in the coin limits, weight 0
because its metrics were never read, no row in payback. The books come from ``config/portfolios/*.yaml`` and the
registry, their states from the writer-shaped fixture of the position contract, so naming a sleeve in a portfolio file
is enough to put it under this check.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.autopilot.config import DEFAULT_BASE_WEIGHTS, PORTABLE_ALPHA_ELIGIBLE_SLEEVES
from hl_quant.autopilot.portfolios.spec import PortfolioSpec, load_portfolio_specs, primary_policy
from hl_quant.autopilot.risk_budget import MEASURED, FixedTargetPolicy
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.autopilot.trial_inputs import freeze_inputs
from hl_quant.diagnostics.data_gaps import find_data_gaps
from hl_quant.domain.strategy_registry import allocator_tick_dirs, telemetry_sleeve_folders
from hl_quant.hl_payback import build_payback_payload
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "position_contract" / "books.json"
SPECS = load_portfolio_specs(ROOT / "config")
FOLDERS = allocator_tick_dirs()
HOUR_MS, TICKS = 3_600_000, 240
# Held without a paper book: the reserves and the CTA the fund runs itself.
NOT_BOOKS = frozenset({"tier0_lending_reserve", "hyperevm_yield_stack", "hlp_savings_reserve", "crisis_cta"})
# Boros swaps funding rates and holds no coin: known to the limits, with nothing to add to a coin.
NO_COIN = frozenset({"boros_paper"})


def _admitted(spec: PortfolioSpec) -> set[str]:
    """Sleeves the file lets the portfolio hold; an empty selection means every sleeve of the base model."""
    policy = spec.policy
    if policy is None:  # the control arm of the trial: no limits at all
        return set(DEFAULT_BASE_WEIGHTS)
    if isinstance(policy, FixedTargetPolicy):
        return set(policy.target_map())
    selection = getattr(policy, "selection", None)
    names = set(selection.allowed if selection and selection.allowed else DEFAULT_BASE_WEIGHTS)
    names.update(key for field in ("core", "prior_weights", "base_weights") for key, _ in getattr(policy, field, ()))
    return names - policy.quarantined_sleeves()


BOOKS = sorted(set().union(*(_admitted(spec) for spec in SPECS)) - NOT_BOOKS)
LIMITED = sorted(set().union(*(_admitted(spec) for spec in SPECS if spec.policy is not None)) - NOT_BOOKS)
# Payback and the Doctor report on the live fund only, and its policy can never hold a quarantined book.
LIVE = [name for name in LIMITED if name not in primary_policy(ROOT / "config").quarantined_sleeves()]


@pytest.fixture(scope="module")
def fixture() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def root(tmp_path: Path, fixture: dict[str, Any]) -> Path:
    for rel, body in fixture["files"].items():
        path = tmp_path / "paper" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding="utf-8")
    last = int(fixture["now_ms"]) - 300_000
    for folder in FOLDERS.values():  # ten days of hourly ticks, the last one five minutes ago
        path = tmp_path / "paper" / folder / "state.json"
        if path.is_file():
            state = {**json.loads(path.read_text(encoding="utf-8")), "last_tick_ms": last}
            path.write_text(json.dumps(state), encoding="utf-8")
            rows = [{"tick_ms": last - k * HOUR_MS, "equity_usd": state["equity_usd"] * (1.0 - 1e-5 * k)} for k in range(TICKS - 1, -1, -1)]
            pd.DataFrame(rows).to_parquet(path.with_name("ticks.parquet"), index=False)
    return tmp_path / "paper"


def _state(fixture: dict[str, Any], name: str) -> dict[str, Any]:
    assert name in FOLDERS, f"{name}: no allocator folder in the registry, so its money would be sold without a word"
    state = fixture["files"].get(f"{FOLDERS[name]}/state.json")
    assert isinstance(state, dict), f"{name}: add a writer-shaped state.json to {FIXTURE.name}"
    return state


def test_the_portfolio_files_admit_the_books_under_test() -> None:
    assert len(SPECS) > 20 and {"cex_dex_paper", "micro_alpha_paper"} <= set(LIVE) <= set(LIMITED) <= set(BOOKS)
    assert set(PORTABLE_ALPHA_ELIGIBLE_SLEEVES) <= MEASURED  # the overlay is new weight as well


@pytest.mark.parametrize("name", BOOKS)
def test_the_allocator_and_the_portfolio_snapshot_read_the_book(name: str, root: Path, tmp_path: Path, fixture: dict[str, Any]) -> None:
    state = _state(fixture, name)
    record = collect_desk_sleeve_metrics(root).get(name)
    assert record and record["active"] and record["positions_count"] > 0, f"{name}: autopilot/sleeve_metrics.py does not read it"
    assert record["equity_usd"] == pytest.approx(state["equity_usd"])
    # Its track sizes the weight, and its clock tells a stopped book and a new one from a working one.
    assert len(record["returns"]) == len(record["full_returns"]) == TICKS - 1, f"{name}: its ticks.parquet is not read"
    last = int(fixture["now_ms"]) - 300_000
    clock = (record.get("ledger_start_ms"), record.get("ledger_tick_ms"))
    # A position opened before the first tick on file means that only the file is new.
    rows = state["positions"].values() if isinstance(state["positions"], dict) else state["positions"]
    start = min([last - (TICKS - 1) * HOUR_MS, *(int(p["opened_ms"]) for p in rows if p.get("opened_ms"))])
    assert clock == (start, last), f"{name}: not in _state_docs_by_sleeve of autopilot/sleeve_metrics.py, so stale_books stays silent"
    freeze_inputs(root, tmp_path / "frozen", {})
    for file in ("state.json", "ticks.parquet"):
        frozen = tmp_path / "frozen" / FOLDERS[name] / file
        assert frozen.is_file(), f"{name}: autopilot/trial_inputs.py does not copy {file} for the virtual portfolios"


@pytest.mark.parametrize("name", LIMITED)
def test_the_limits_and_the_minute_watch_see_the_book(name: str, root: Path) -> None:
    assert name in MEASURED, f"{name}: hl_portfolio_netting.py does not read its coins, so the limits keep it at 0%"
    assert name in {**telemetry_sleeve_folders(), **SHADOW_ORTHOGONAL_SLEEVE_FOLDERS}, f"{name}: the minute watch skips it"
    legs = extract_sleeve_exposures_per_usd(root)[0].get(name)
    assert bool(legs) is (name not in NO_COIN), f"{name}: positions in the fixture, exposure {legs}"


@pytest.mark.parametrize("name", LIVE)
def test_payback_and_the_doctor_see_the_book(name: str, root: Path, fixture: dict[str, Any]) -> None:
    now_ms = int(fixture["now_ms"])
    path = root / "hl_autopilot" / "state.json"
    row = {"name": name, "allocation_usd": 25_000.0, "actual_weight_pct": 10.0, "target_weight_pct": 10.0}
    fund = {**json.loads(path.read_text(encoding="utf-8")), "sleeves": [row], "sleeve_allocations_usd": {name: 25_000.0}, "last_tick_ms": now_ms}
    path.write_text(json.dumps(fund), encoding="utf-8")
    now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    held = [r for r in build_payback_payload(root, now_utc=now)["fund_positions"] if r["strategy_id"] == name]
    assert held, f"{name}: the fund holds it and payback shows no position (analytics/payback/alpha_books.py)"
    assert name not in find_data_gaps(root, None, now_ms=now_ms, has_trades=True)
    ledger = root / FOLDERS[name] / "state.json"
    ledger.unlink()
    assert find_data_gaps(root, None, now_ms=now_ms, has_trades=True).get(name) == "missing", f"{name}: the Doctor does not know it"
