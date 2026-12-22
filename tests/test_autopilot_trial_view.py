"""Forward-trial scoreboard: compact public view, /overview wiring and Prometheus metrics."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.autopilot.trial_view import COMPARISONS, LIVE_PROFILE, trial_scoreboard
from hl_quant.common.portfolio_store import cohort_summary_path
from hl_quant.metrics import render_prometheus_metrics


def _profile(net: float, excess: float, daily: list[float], *, sufficient: bool = False) -> dict:
    return {
        "last_ms": 2_000,
        "net_pnl_usd": net,
        "excess_usd": excess,
        "double_cost_excess_usd": excess - 10,
        "max_drawdown_pct": 0.044268,
        "coverage": True,
        "daily_excess_usd": daily,
        "child_units": {"secret_internal": 1.0},
        "statistics": {"days": len(daily), "evidence_sufficient": sufficient},
    }


def _summary() -> dict:
    caps = {"xs_cap": 0.3, "cta_cap": 0.1, "coin_cap": 0.02, "freeze_loss": 0.002}
    neutral = {**caps, "cta_cap": 0.02, "net_delta_cap": 0.02}
    return {
        "start_ms": 1_000,
        "last_ms": 2_000,
        "status": "collecting",
        "complete": False,
        "environment_revision_count": 2,
        "manifest": {
            "profiles": {"A": None, "B": {"xs_cap": 0.15, "cta_cap": 0.05, "coin_cap": 0.01}, "F": caps, "N": neutral},
            "benchmark": "tier0_compounded_365",
            "starting_capital_usd": 250000.0,
        },
        "profiles": {
            "A": _profile(-88.41, -96.46, [-5.0, 2.0]),
            "B": _profile(-56.79, -64.84, [-3.0, 1.0]),
            "F": _profile(-110.67, -118.72, [-6.0, 1.5]),
            "N": _profile(-20.5, -28.55, [-1.0, 0.5]),
        },
        "paired": {"aligned": True, "days": 2, "method": "stationary_bootstrap_bonferroni"},
        "receipt": {"build_sha": "abc"},
    }


def test_scoreboard_keeps_public_fields_and_live_comparison() -> None:
    board = trial_scoreboard(_summary())
    assert board is not None
    assert board["live_profile"] == LIVE_PROFILE is None
    assert board["days"] == 2 and board["review_days"] == 30
    f, n = board["profiles"]["F"], board["profiles"]["N"]
    assert not n["is_live"] and not f["is_live"] and not board["profiles"]["B"]["is_live"]
    assert f["caps"]["cta_cap"] == 0.1 and n["caps"]["cta_cap"] == 0.02
    assert board["profiles"]["A"]["caps"] is None
    assert f["cum_daily_excess_usd"] == [-6.0, -4.5]
    assert "child_units" not in f and "receipt" not in board
    fb = next(c for c in board["comparisons"] if c["id"] == "F-B")
    assert fb["delta_excess_usd"] == -53.88
    assert fb["simultaneous_ci95_usd"] is None and not fb["evidence_sufficient"]
    # The neutral profile is judged against F, the profile it replaced in production.
    nf = next(c for c in board["comparisons"] if c["id"] == "N-F")
    assert nf["delta_excess_usd"] == 90.17
    # Comparisons whose arms are missing are skipped, order follows the pre-registration.
    assert [c["id"] for c in board["comparisons"]] == [f"{k}-{r}" for k, r in COMPARISONS if k in "ABFN" and r in "ABFN"]


def test_scoreboard_rejects_missing_or_malformed_summary() -> None:
    assert trial_scoreboard(None) is None
    assert trial_scoreboard({"profiles": "x"}) is None
    bad = _summary()
    bad["profiles"]["F"]["daily_excess_usd"] = [1.0, "nan"]
    assert trial_scoreboard(bad)["profiles"]["F"]["cum_daily_excess_usd"] == []


def test_overview_exposes_trial_and_metrics_emit_profiles(tmp_path: Path) -> None:
    path = cohort_summary_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_summary()), encoding="utf-8")
    client = TestClient(create_app(data_root=tmp_path))
    overview = client.get("/api/v1/overview").json()
    assert overview["autopilot_trial"]["profiles"]["F"]["excess_usd"] == -118.72
    subset = client.get("/api/v1/overview", params={"include": "autopilot_trial"}).json()
    assert subset["autopilot_trial"]["live_profile"] is None

    text = render_prometheus_metrics(overview)
    assert 'hl_autopilot_trial_excess_usd{profile="F",live="0"} -118.72' in text
    assert 'hl_autopilot_trial_excess_usd{profile="N",live="0"} -28.55' in text
    assert 'hl_autopilot_trial_delta_excess_usd{comparison="F-B"} -53.88' in text
    assert "hl_autopilot_trial_days 2" in text
