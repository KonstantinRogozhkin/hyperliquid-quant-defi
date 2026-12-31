"""The forward trial as a cohort of virtual portfolios (``config/portfolios/trial_*.yaml``, ``portfolios/cohort.py``)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.evidence_allocation import EvidencePolicy
from hl_quant.autopilot.portfolios import cohort as cohort_mod, runner as runner_mod
from hl_quant.autopilot.portfolios.cohort import cohort_arms, trial_summary, update_cost_stress, write_trial_summary
from hl_quant.autopilot.portfolios.excess import paired_test, stationary_bootstrap_indices
from hl_quant.autopilot.portfolios.promotion import promotion_gate
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio
from hl_quant.autopilot.risk_budget import DAY_MS, DOUBLE_RISK, NEUTRAL, XS, PaperRiskPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.trial_view import COMPARISONS
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import cohort_summary_path, portfolio_store

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"
T0 = 20500 * DAY_MS + 3_600_000
HOUR = 3_600_000
MARKET = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
# The risk profiles the trial ran in code before it became a set of portfolio files.
PROFILES = {
    "A": None,
    "B": PaperRiskPolicy(),
    "C": PaperRiskPolicy(xs_cap=0.10, cta_cap=0.025, coin_cap=0.0075),
    "D": EvidencePolicy(),
    "E": PaperRiskPolicy(coin_cap=0.015),
    "F": DOUBLE_RISK,
    "N": NEUTRAL,
}


def _arms() -> list:
    return [s for s in load_portfolio_specs(REPO_CONFIG) if s.cohort == "forward_trial"]


def test_each_arm_file_is_the_profile_the_trial_ran_in_code() -> None:
    arms = cohort_arms(load_portfolio_specs(REPO_CONFIG))
    assert list(arms) == list(PROFILES)
    for arm, profile in PROFILES.items():
        spec = arms[arm]
        assert spec.id == f"trial_{arm.lower()}" and not spec.is_primary and spec.capital_usd is None
        if profile is None:
            assert spec.policy is None and spec.allocator == "model"
            continue
        # Every limit and allocator setting of the profile, field by field (D adds only a name and selection).
        assert {k: v for k, v in asdict(spec.policy).items() if k in asdict(profile)} == asdict(profile)
        assert spec.allocator == ("evidence" if arm == "D" else "model")
        if arm != "D":
            assert type(spec.policy) is PaperRiskPolicy


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"risk_profile": "none", "allocator": {"type": "fixed", "preset": "v1"}}, "only for the model allocator"),
        ({"risk_profile": "none", "limits": {"xs_cap": 0.1}}, "takes no limits"),
        ({"allocator": {"type": "model", "name": "x"}}, "takes no name"),
        ({"cohort": {"id": "other", "arm": "A"}}, "cohort.id"),
        ({"cohort": {"id": "forward_trial", "arm": "ab"}}, "one capital letter"),
        ({"cohort": "forward_trial"}, "mapping with id and arm"),
        ({"risk_profile": "double_risk", "limits": {"xs_cap": 0.6}}, "safety ceiling"),
    ],
)
def test_invalid_arm_files_are_rejected(override: dict, message: str) -> None:
    doc = {"id": "trial_x", "runner": "virtual", "risk_profile": "paper", "allocator": {"type": "model"}}
    doc.update(override)
    with pytest.raises(PortfolioConfigError, match=message):
        parse_portfolio(doc, "trial_x.yaml")


def test_the_live_fund_cannot_be_an_arm_or_drop_its_limits(tmp_path: Path) -> None:
    primary = (REPO_CONFIG / "portfolios" / "autopilot.yaml").read_text(encoding="utf-8")
    doc = yaml.safe_load(primary)
    with pytest.raises(PortfolioConfigError, match="no cohort arm"):
        parse_portfolio({**doc, "cohort": {"id": "forward_trial", "arm": "Z"}}, "autopilot.yaml")
    with pytest.raises(PortfolioConfigError, match="takes no risk_profile"):
        parse_portfolio({**doc, "risk_profile": "none"}, "autopilot.yaml")


def test_duplicate_arms_are_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "portfolios"
    folder.mkdir()
    for pid in ("trial_x", "trial_y"):
        (folder / f"{pid}.yaml").write_text(
            f"id: {pid}\nrunner: virtual\nrisk_profile: paper\nallocator: {{type: model}}\n"
            "cohort: {id: forward_trial, arm: B}\n",
            encoding="utf-8",
        )
    with pytest.raises(PortfolioConfigError, match="duplicate arm B"):
        load_portfolio_specs(tmp_path)


def test_arms_tick_in_their_own_directories_and_never_touch_the_fund(tmp_path: Path) -> None:
    main = {"sleeve_targets_usd": {"crisis_cta": {"ETH": 1000}}}
    fund = portfolio_store(tmp_path)
    write_json_atomic(fund.netting_snapshot, main)
    specs = _arms()
    run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, specs, now_ms=T0)
    assert not fund.state.exists() and read_json_safe(fund.netting_snapshot) == main
    targets = {"trial_a": 100, "trial_b": -50, "trial_c": 250}
    for pid, value in targets.items():
        store = portfolio_store(tmp_path, pid)
        assert store.ticks.exists() and store.cost_stress.exists()
        assert read_json_safe(store.netting_snapshot)["pretrade_net_deltas"]["net_targets_by_coin"] == {}
        write_json_atomic(store.netting_snapshot, {"sleeve_targets_usd": {"crisis_cta": {"SOL": value}}})
    run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, specs, now_ms=T0 + HOUR)
    for pid, value in targets.items():
        snapshot = read_json_safe(portfolio_store(tmp_path, pid).netting_snapshot)
        assert snapshot["pretrade_net_deltas"]["net_targets_by_coin"] == {"SOL": -value}
    assert read_json_safe(fund.netting_snapshot) == main
    summary = read_json_safe(cohort_summary_path(tmp_path))
    assert summary["status"] == "collecting" and summary["paired"]["aligned"]
    assert summary["manifest"]["portfolios"]["N"] == "trial_n" and summary["manifest"]["profiles"]["A"] is None
    assert summary["last_ms"] == T0 + HOUR and summary["start_ms"] == T0


def test_every_arm_reads_the_frozen_children_and_one_failure_stops_none(tmp_path: Path, monkeypatch) -> None:
    child = tmp_path / "hl_stat_arb_paper/state.json"
    original = {"config_hash": "v1", "closed_pairs_count": 5}
    write_json_atomic(child, original)
    seen = []

    def inspect_snapshot(**kwargs):
        seen.append(read_json_safe(kwargs["data_root"] / "hl_stat_arb_paper/state.json"))
        assert kwargs["data_root"].name.startswith(".frozen-")
        assert kwargs["market_snapshot"]["mids"]["BTC"] == 100
        # A child job writing meanwhile changes the live file, never what the next arm reads.
        write_json_atomic(child, {"config_hash": "v2", "closed_pairs_count": 106})
        kwargs["market_snapshot"]["mids"]["BTC"] = 999
        if kwargs["state_dir"].name == "trial_b":
            raise RuntimeError("injected")
        return run_autopilot_tick(**kwargs)

    monkeypatch.setattr(runner_mod, "run_autopilot_tick", inspect_snapshot)
    results = run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, _arms(), now_ms=T0)
    assert seen == [original] * 7
    assert results["trial_b"] == {"status": "failed", "error": "RuntimeError"}
    assert all(r["status"] == "ok" for pid, r in results.items() if pid != "trial_b")
    assert not portfolio_store(tmp_path, "trial_b").state.exists()
    summary = read_json_safe(cohort_summary_path(tmp_path))
    # The cohort goes on without the failed arm; it is not aligned until every arm runs every tick.
    assert "B" not in summary["profiles"] and not summary["paired"]["aligned"]


def test_a_child_written_during_the_copy_is_copied_again(tmp_path: Path, monkeypatch) -> None:
    calls = []
    freeze = runner_mod.freeze_inputs

    def flaky(root, frozen, market):
        calls.append(frozen)
        if len(calls) == 1:
            raise RuntimeError("Trial inputs changed while taking snapshot")
        return freeze(root, frozen, market)

    monkeypatch.setattr(runner_mod, "freeze_inputs", flaky)
    results = run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, _arms()[:1], now_ms=T0)
    assert len(calls) == 2 and results["trial_a"]["status"] == "ok"
    monkeypatch.setattr(runner_mod, "freeze_inputs", lambda *a: (_ for _ in ()).throw(RuntimeError("busy")))
    with pytest.raises(RuntimeError, match="busy"):
        run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, _arms()[:1], now_ms=T0 + HOUR)
    assert not list((tmp_path / "hl_portfolios").glob(".frozen-*"))


def test_cost_stress_charges_child_costs_at_held_units_and_survives_skips() -> None:
    state = {
        "last_tick_ms": T0,
        "net_equity_usd": 250050,
        "sleeve_allocations_usd": {XS[0]: 50000},
        "last_sleeve_equities": {XS[0]: 50000},
        "portable_alpha_overlay_usd": {},
    }
    first = update_cost_stress({}, state, {XS[0]: 0})
    assert first["rotation_usd"] == 0 and first["child_units"] == {XS[0]: 1.0}
    skipped = update_cost_stress(first, state, {XS[0]: 100})
    assert skipped == first
    state["last_tick_ms"] += HOUR
    observed = update_cost_stress(skipped, state, {XS[0]: 150})
    assert observed["rotation_usd"] == 150 and observed["unpriced_ticks"] == 0
    # A held book that loses its cost reading, or resets it, leaves the interval unpriced.
    state["last_tick_ms"] += HOUR
    assert update_cost_stress(observed, state, {})["unpriced_ticks"] == 1
    state["last_tick_ms"] += HOUR
    reset = update_cost_stress(observed, state, {XS[0]: 10})
    assert reset["unpriced_ticks"] == 1 and reset["rotation_usd"] == 150 and reset["child_costs"] == {XS[0]: 10}


def _write_arm(root: Path, pid: str, equities: list[float], *, step_ms: int = 4 * HOUR, start: int = T0) -> None:
    store = portfolio_store(root, pid)
    store.root.mkdir(parents=True, exist_ok=True)
    ticks = [start + i * step_ms for i in range(len(equities))]
    pd.DataFrame(
        {
            "tick_ms": ticks,
            "net_equity_usd": equities,
            "tier0_lending_apr_pct": [3.65] * len(ticks),
            "rebalance_cost_usd": [1.0] + [0.0] * (len(ticks) - 1),
            "config_hash": ["h1"] * len(ticks),
        }
    ).to_parquet(store.ticks, index=False)
    write_json_atomic(store.state, {"starting_capital_usd": 250000.0, "last_tick_ms": ticks[-1]})


def test_summary_scores_arms_from_their_ledgers_and_counts_revisions(tmp_path: Path) -> None:
    specs = {s.arm: s for s in _arms()}
    arms = {k: specs[k] for k in ("A", "B")}
    n = 6 * 33  # 33 days of 4-hourly ticks
    _write_arm(tmp_path, "trial_a", [250000.0 + 10.0 * i for i in range(n)])
    _write_arm(tmp_path, "trial_b", [250000.0 + 12.0 * i + (5.0 if i % 2 else 0.0) for i in range(n)])
    summary = trial_summary(tmp_path, arms, revision="r1")
    assert summary["paired"]["aligned"] and summary["paired"]["days"] == 31
    assert summary["complete"] and summary["status"] == "review"
    a = summary["profiles"]["A"]
    assert a["net_pnl_usd"] == pytest.approx(10.0 * (n - 1))
    assert a["fund_costs_usd"] == 1.0 and a["coverage"] and len(a["daily_excess_usd"]) == 31
    # 60 USD a day minus a Tier-0 hurdle of 3.65% a year (~25 USD a day on 250k).
    assert a["daily_excess_usd"][0] == pytest.approx(60.0 - 250000.0 * 0.0001, abs=1.0)
    assert a["statistics"]["evidence_sufficient"]
    assert summary["paired"]["B-A"]["mean_daily_delta_usd"] == pytest.approx(12.0, abs=0.5)
    assert summary["paired"]["B-A"]["evidence_sufficient"]
    assert [k for k in summary["paired"] if "-" in k] == ["B-A"]
    assert summary["environment_revision_count"] == 0
    again = trial_summary(tmp_path, arms, previous=summary, revision="r2")
    assert again["environment_revision_count"] == 1
    assert [e["revision"] for e in again["code_revisions"]["log"]] == ["r1", "r2"]


def test_a_gap_leaves_a_day_uncovered_without_restarting_the_cohort(tmp_path: Path) -> None:
    specs = {s.arm: s for s in _arms()}
    arms = {k: specs[k] for k in ("A", "B")}
    n = 6 * 5
    _write_arm(tmp_path, "trial_a", [250000.0 + 10.0 * i for i in range(n)])
    equities = [250000.0 + 12.0 * i for i in range(n)]
    _write_arm(tmp_path, "trial_b", equities)
    frame = pd.read_parquet(portfolio_store(tmp_path, "trial_b").ticks)
    frame.drop(index=[13, 14]).to_parquet(portfolio_store(tmp_path, "trial_b").ticks, index=False)  # a 12h gap
    summary = trial_summary(tmp_path, arms)
    b = summary["profiles"]["B"]
    assert not summary["paired"]["aligned"] and not b["coverage"] and b["uncovered_days"] == 1
    assert summary["profiles"]["A"]["coverage"]
    assert summary["paired"]["days"] == len(summary["profiles"]["A"]["daily_excess_usd"]) - 1
    assert summary["start_ms"] == T0


def test_write_summary_skips_a_run_without_arms_and_logs_the_code_revision(tmp_path: Path, monkeypatch) -> None:
    others = [s for s in load_portfolio_specs(REPO_CONFIG) if s.cohort is None]
    assert write_trial_summary(tmp_path, others) is None
    _write_arm(tmp_path, "trial_a", [250000.0, 250010.0])
    monkeypatch.setattr(cohort_mod, "economic_revision", lambda: "rev1")
    first = write_trial_summary(tmp_path, _arms())
    assert first["code_revisions"]["log"][0]["revision"] == "rev1"
    monkeypatch.setattr(cohort_mod, "economic_revision", lambda: "rev2")
    second = write_trial_summary(tmp_path, _arms())
    assert second["environment_revision_count"] == 1
    assert read_json_safe(cohort_summary_path(tmp_path))["code_revisions"] == second["code_revisions"]


def test_paired_test_needs_positive_lower_bound_and_survives_without_the_best_day() -> None:
    base = list(range(30))
    shift = {"A": 0, "B": 1, "C": -1, "D": 3, "E": 1, "F": 2, "N": 4}
    deltas = {f"{k}-{r}": [shift[k] - shift[r]] * 30 for k, r in COMPARISONS}
    stats = paired_test(deltas, candidate_sufficient={key: True for key in deltas})
    assert stats["B-A"]["simultaneous_ci95_usd"] == [1, 1] and stats["B-A"]["evidence_sufficient"]
    assert not stats["C-A"]["evidence_sufficient"]
    assert stats["D-B"]["simultaneous_ci95_usd"] == [2, 2] and stats["D-B"]["evidence_sufficient"]
    assert stats["E-B"]["mean_daily_delta_usd"] == 0 and not stats["E-B"]["evidence_sufficient"]
    assert stats["N-F"]["simultaneous_ci95_usd"] == [2, 2]
    assert not paired_test(deltas, candidate_sufficient={})["B-A"]["evidence_sufficient"]
    assert paired_test({"B-A": [*base[:-1], float("nan")]}, candidate_sufficient={"B-A": True}) is None


def test_bootstrap_resamples_runs_of_days_so_serial_correlation_widens_the_interval() -> None:
    n = 90
    idx = stationary_bootstrap_indices(n, n_bootstrap=2000, rng=np.random.default_rng(73))
    assert idx.shape == (2000, n) and set(np.unique(idx)) == set(range(n))
    # A day is followed by the next one (day 0 after the last) unless a new block starts: once in n ** (1/3) days.
    assert float(np.mean((idx[:, :-1] + 1) % n == idx[:, 1:])) == pytest.approx(1.0 - n ** (-1 / 3), abs=0.01)
    streaks = np.repeat([1.0, -1.0] * 5, 9)
    assert streaks[idx].mean(axis=1).std() > 1.5 * streaks.std() / np.sqrt(n)
    assert stationary_bootstrap_indices(1, n_bootstrap=5, rng=np.random.default_rng(0)).tolist() == [[0]] * 100


def test_the_unconstrained_arm_is_never_ready_for_promotion() -> None:
    ticks = pd.DataFrame(
        {"tick_ms": [T0 + i * 4 * HOUR for i in range(6 * 40)], "net_equity_usd": [250000.0 + 50.0 * i for i in range(240)]}
    )
    flat = ticks.assign(net_equity_usd=250000.0)
    assert promotion_gate(ticks, flat)["ready"]
    gate = promotion_gate(ticks, flat, has_limits=False)
    assert not gate["ready"] and gate["blockers"] == ["no_risk_limits"]


def test_the_minute_risk_watch_skips_the_arm_without_limits(tmp_path: Path) -> None:
    from hl_quant.scheduler import WorkerScheduler

    repo = Path(__file__).resolve().parents[1]
    sched = WorkerScheduler(root_dir=repo, data_dir=tmp_path, telegram_enabled=False, runner=lambda *_a: 0)
    for spec in _arms():
        write_json_atomic(portfolio_store(sched.paper_dir, spec.id).state, {"last_tick_ms": T0})
    watched = {s.id for s in sched._virtual_portfolio_specs()}
    assert {"trial_b", "trial_n"} <= watched and "trial_a" not in watched
