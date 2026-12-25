"""Golden of the forward-trial readers and statistics, recorded before the trial moved into the portfolios.

``tests/fixtures/forward_trial_golden`` holds a trial summary of a few days of synthetic history
(``trial_golden.py``) and what ``trial_scoreboard``, ``/overview.autopilot_trial`` and ``/portfolios.trial``
served from it, plus the bootstrap statistics on 40 completed days. They were recorded with the old
``record_trial`` / ``score_trial`` / ``paired_comparison`` (recorder ``tests/invariants/trial_golden_record.py`` in
the first commit of the PR that removed them); the fixture is frozen now.

Since the trial arms became virtual portfolios (``config/portfolios/trial_*.yaml``), the same history replayed
through ``run_portfolio_ticks`` must give the recorded scoreboard: every arm's P&L, excess over Tier-0,
drawdown, 2x cost stress and the paired deltas to the cent. Only the daily excess path moves, by cents: a day's
Tier-0 hurdle is now valued on the arm's NAV at the day's open (the Promotion Gate's rule) instead of on a
Tier-0 reserve compounded from the starting capital.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api.app import create_app
from hl_quant.autopilot import allocation_limits
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.excess import paired_test, score_excess
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.trial_view import COMPARISONS, trial_scoreboard
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import cohort_summary_path
from tests.invariants.trial_golden import (
    FIXTURE_DIR,
    TICKS,
    market,
    paired_profiles,
    score_inputs,
    tick_ms,
    write_children,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"

GOLDEN = json.loads((FIXTURE_DIR / "golden.json").read_text(encoding="utf-8"))
SUMMARY = read_json_safe(FIXTURE_DIR / "summary.json")


def assert_close(actual: Any, expected: Any, path: str = "$") -> None:
    """Equal up to the last ulp (Linux CI and macOS differ there), dict keys in any order."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), path
        for key, value in expected.items():
            assert_close(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9), path
    else:
        assert actual == expected, path


def install_summary(data_root: Path, summary: dict[str, Any]) -> None:
    write_json_atomic(cohort_summary_path(data_root), summary)


def test_scoreboard_of_the_recorded_summary_is_unchanged() -> None:
    assert_close(trial_scoreboard(SUMMARY), GOLDEN["scoreboard"])


def test_overview_and_portfolios_serve_the_recorded_scoreboard(tmp_path: Path) -> None:
    install_summary(tmp_path, SUMMARY)
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    assert_close(client.get("/api/v1/overview").json()["autopilot_trial"], GOLDEN["overview_autopilot_trial"])
    assert_close(client.get("/api/v1/portfolios").json()["trial"], GOLDEN["portfolios_trial"])


def test_bootstrap_statistics_are_unchanged() -> None:
    assert_close([score_excess(excess, **kwargs) for excess, kwargs in score_inputs()], GOLDEN["score"])
    profiles = paired_profiles()
    pairs = [f"{k}-{r}" for k, r in COMPARISONS]
    tests = paired_test(
        {
            f"{k}-{r}": [a - b for a, b in zip(profiles[k]["daily_excess_usd"], profiles[r]["daily_excess_usd"], strict=True)]
            for k, r in COMPARISONS
        },
        candidate_sufficient={f"{k}-{r}": profiles[k]["statistics"]["evidence_sufficient"] for k, r in COMPARISONS},
    )
    assert_close(tests, {key: GOLDEN["paired"][key] for key in pairs})


def _recorded_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fees and smoothing as they were when the fixture was recorded.

    Half of each leg on locked margin instead of notional, Crisis-CTA's capital moved for free, and the weight a
    departed sleeve left was spread over the others. The fixture proves that the arms' move into portfolios kept
    the ledger; these rules changed after it.
    """
    monkeypatch.setattr(
        allocation_limits, "_rest_to_tier0", lambda blended: {k: v / sum(blended.values()) for k, v in blended.items()}
    )
    full = RebalanceCosts.trading_cost_usd
    monkeypatch.setattr(RebalanceCosts, "traded_notional_per_usd", RebalanceCosts.deployed)
    monkeypatch.setattr(RebalanceCosts, "trading_cost_usd", lambda self, *a, **kw: 0.5 * full(self, *a, **kw))
    monkeypatch.setattr(RebalanceCosts, "cta_flow_cost_usd", lambda *_: 0.0)
    credit = RebalanceCosts.netting_savings

    def one_sided_credit(self: RebalanceCosts, *, netting_doc: dict[str, Any], **kw: Any) -> float:
        shared = [s for s in netting_doc.get("participating_sleeves") or [] if s != "crisis_cta"]
        return credit(self, netting_doc={**netting_doc, "gross_fee_savings_usd": 0.0, "participating_sleeves": shared}, **kw)

    monkeypatch.setattr(RebalanceCosts, "netting_savings", one_sided_credit)


def test_trial_arms_replayed_as_portfolios_give_the_recorded_scoreboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _recorded_rules(monkeypatch)
    specs = [s for s in load_portfolio_specs(REPO_CONFIG) if s.cohort == "forward_trial"]
    assert sorted(s.arm for s in specs) == sorted(GOLDEN["scoreboard"]["profiles"])
    for i in range(TICKS):
        write_children(tmp_path, i)
        results = run_portfolio_ticks(tmp_path, AutopilotConfig(), market(i), specs, now_ms=tick_ms(i))
        assert all(r["status"] == "ok" for r in results.values()), results
    board = trial_scoreboard(read_json_safe(cohort_summary_path(tmp_path)))
    expected = deepcopy(GOLDEN["scoreboard"])
    assert board is not None
    paths = {key: (board["profiles"][key].pop("cum_daily_excess_usd"), row.pop("cum_daily_excess_usd")) for key, row in expected["profiles"].items()}
    assert_close(board, expected)
    for key, (got, want) in paths.items():
        assert len(got) == len(want) == expected["days"], key
        for a, b in zip(got, want, strict=True):
            assert abs(a - b) <= 0.5, (key, got, want)
