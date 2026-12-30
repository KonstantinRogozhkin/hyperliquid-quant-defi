"""Boundaries of the Doctor, the gate report and the fund diagnostics: the last value that passes and the first that fails.

A mutation run showed that no test noticed when one of these limits moved, changed its sign or disappeared.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.diagnostics.telemetry.gates import build_gates_diagnostics_payload
from hl_quant.portfolio.cta_idle_cash import cta_idle_cash_and_swept_tier0
from hl_quant.storage.leverage_history import leverage_stats_30d

NOW_MS = 1_796_760_000_000  # a whole hour
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _invariant(root: Path, inv_id: str, **kwargs: Any) -> dict[str, Any]:
    kwargs = {
        "autopilot_attr": {"unattributed_pnl_usd": 0.0, "sleeves": [], "rebalances": []},
        "trades_payload": {"trades": []},
        **kwargs,
    }
    invariants, _, _ = evaluate_system_invariants(root, now_ms=NOW_MS, **kwargs)
    return next(inv for inv in invariants if inv["id"] == inv_id)


# --------------------------------------------------------------------------- Doctor


@pytest.mark.parametrize(("remaining_h", "status"), [(46.25, "PASS"), (45.75, "PASS"), (46.26, "FAIL"), (45.74, "FAIL")])
def test_inv03_matches_the_locked_dust_within_a_quarter_of_an_hour(tmp_path: Path, remaining_h: float, status: str) -> None:
    """The fund holds $5 of HLP for 50 h, so 46 h of its lock are left: a withdrawal above that dust is allowed."""
    fund = {
        "last_tick_ms": NOW_MS,
        "gross_equity_usd": 250_000.0,
        "hlp_tranches": [{"ts_ms": NOW_MS - 50 * HOUR_MS, "amount_usd": 5.0}],
    }
    before, after = {"hlp_savings_reserve": 0.10}, {"hlp_savings_reserve": 0.05}
    journal = [
        {"tick_ms": ts, "before_weights_json": json.dumps(before), "after_weights_json": json.dumps(after)}
        for ts in (NOW_MS - 100 * HOUR_MS, NOW_MS)
    ]
    (tmp_path / "hl_autopilot").mkdir()
    pd.DataFrame(journal).to_parquet(tmp_path / "hl_autopilot" / "rebalances.parquet")
    withdrawal = {
        "ts_ms": NOW_MS,
        "before_weights": before,
        "after_weights": after,
        "hlp_lockup_remaining_hours": remaining_h,
    }
    inv = _invariant(
        tmp_path,
        "INV-03",
        overview={"autopilot": fund},
        autopilot_attr={"unattributed_pnl_usd": 0.0, "sleeves": [], "rebalances": [withdrawal]},
    )
    assert inv["status"] == status


@pytest.mark.parametrize(("start_ms", "used"), [(NOW_MS, True), (NOW_MS + 1, False)])
def test_inv06_ignores_a_policy_start_in_the_future(tmp_path: Path, start_ms: int, used: bool) -> None:
    trades = [
        {
            "status": "closed",
            "strategy_id": "spot_perp_paper",
            "opened_at_ms": NOW_MS - 3 * HOUR_MS,
            "closed_at_ms": NOW_MS - HOUR_MS,
            "exit_diagnostics": {"premature_exit_flag": True},
        }
        for _ in range(5)
    ]
    _write(tmp_path / "hl_spot_perp_paper" / "state.json", {"last_tick_ms": NOW_MS, "carry_forward": {"start_ms": start_ms}})
    inv = _invariant(tmp_path, "INV-06", trades_payload={"trades": trades})
    [offender] = inv["evidence"]["offenders"]
    assert offender["strategy_id"] == "spot_perp_paper"
    assert ("policy_start_ms" in offender, "by_entry_time" in offender) == (used, used)


@pytest.mark.parametrize(("directions", "net_pct"), [(("forward", "reverse"), None), (("reverse", "reverse"), 16.0)])
def test_inv08_a_reverse_pair_has_the_opposite_sign(
    tmp_path: Path, directions: tuple[str, str], net_pct: float | None
) -> None:
    """Each pair is $2,000 longer in spot than short in the perp; a reverse one is short spot and long the perp."""
    book = {
        "last_tick_ms": NOW_MS,
        "equity_usd": 25_000.0,
        "positions": {
            str(i): {"direction": side, "spot_notional_usd": 12_000.0, "perp_notional_usd": 10_000.0}
            for i, side in enumerate(directions)
        },
    }
    _write(tmp_path / "hl_spot_perp_paper" / "state.json", book)
    _write(tmp_path / "deploy_epoch.json", {"epoch_id": "e1", "cutoff_ms": NOW_MS - DAY_MS})
    inv = _invariant(tmp_path, "INV-08", window="since_deploy")
    breaches = {b["strategy_id"]: b["max_net_directional_pct_nav"] for b in inv["evidence"]["breaches"]}
    assert breaches == ({} if net_pct is None else {"spot_perp_paper": net_pct})


@pytest.mark.parametrize(("other", "status"), [("toxic", "PASS"), ("rejected_for_another_reason", "FAIL")])
def test_inv09_a_pause_is_safe_only_when_toxicity_is_the_only_reason(tmp_path: Path, other: str, status: str) -> None:
    """A freshly calibrated market that failed without being toxic means the universe is starved, not protected."""
    fresh = {"observed_at_ms": NOW_MS - 25 * 60_000, "calibration_ok": False}
    paused = {"coin": "ETH", "paused": True, "pause_reason": "toxic_at_calibration", "calibration_ok": False}
    _write(tmp_path / "hl_mm_paper_queue" / "summary.json", {"observed_at_ms": NOW_MS, "summaries": {"ETH": paused}})
    _write(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {"ETH": {**fresh, "toxic_at_calibration": True}, "SOL": {**fresh, "toxic_at_calibration": other == "toxic"}},
    )
    inv = _invariant(tmp_path, "INV-09")
    assert (inv["status"], inv["evidence"]["safe_toxicity_pause"]) == (status, status == "PASS")


@pytest.mark.parametrize(("idle_usd", "flagged"), [(5_000.0, ["hip3_paper"]), (4_999.0, [])])
def test_inv11_names_a_sleeve_from_twenty_percent_of_idle_cash(tmp_path: Path, idle_usd: float, flagged: list[str]) -> None:
    """One idle sleeve is reported although the cash of all sleeves together stays below the limit."""
    for folder, equity, idle in (("hl_hip3_paper", 25_000.0, idle_usd), ("hl_cross_dex_paper", 75_000.0, 0.0)):
        _write(tmp_path / folder / "state.json", {"last_tick_ms": NOW_MS, "equity_usd": equity, "margin_locked_usd": equity - idle})
    inv = _invariant(tmp_path, "INV-11", overview={"autopilot": {"last_tick_ms": NOW_MS}})
    assert inv["metric_value"] == 5.0
    assert [s["strategy_id"] for s in inv["evidence"]["sleeves"]] == flagged
    assert inv["status"] == ("WARN" if flagged else "PASS")


@pytest.mark.parametrize(("perps_equity_usd", "status"), [(50.0, "FAIL"), (50.01, "PASS")])
def test_inv12_needs_more_than_fifty_dollars(tmp_path: Path, perps_equity_usd: float, status: str) -> None:
    overview = {
        "worker_status": {"testnet_execution_enabled": True},
        "testnet_risk": {"observed_at_ms": NOW_MS, "perps_equity_usd": perps_equity_usd},
        "testnet_audit_recent": [{"ts_ms": NOW_MS - HOUR_MS, "mode": "testnet_live", "status": "ok", "placed_count": 1}],
    }
    inv = _invariant(tmp_path, "INV-12", overview=overview)
    assert (inv["status"], inv["metric_value"], inv["evidence"]["orders_24h"]) == (status, perps_equity_usd, 1)


# --------------------------------------------------------------------------- gate report


@pytest.mark.parametrize(("window", "scope", "passed"), [("168h", "window", 3), ("169h", "cumulative_counter", 40)])
def test_gate_buckets_answer_for_seven_days_and_not_an_hour_more(tmp_path: Path, window: str, scope: str, passed: int) -> None:
    """A book keeps 168 hourly buckets, so for a longer window its lifetime counters are the honest answer."""
    book = {
        "last_tick_ms": NOW_MS,
        "gate_hourly_buckets_since_ms": 1,
        "gate_hourly_buckets": {str(NOW_MS // HOUR_MS): {"passed": 3, "rejected": 5}},
        "gate_rejections": {"payback_gate": 60},
        "signals_passed_count": 40,
    }
    _write(tmp_path / "hl_hip3_paper" / "state.json", book)
    rows = build_gates_diagnostics_payload(tmp_path, window=window)["by_strategy"]
    row = rows["hip3_paper"] if isinstance(rows, dict) else next(r for r in rows if r["strategy_id"] == "hip3_paper")
    assert (row["pass_rate_scope"], row["passed"]) == (scope, passed)


# --------------------------------------------------------------------------- fund capital


def test_at_most_ninety_percent_of_the_cta_collateral_is_lent() -> None:
    fund = {"cta_state": {"weights": {"BTC": -0.04}, "collateral_yield_enabled": True}}
    assert cta_idle_cash_and_swept_tier0(fund, 10_000.0) == pytest.approx((9_000.0, 600.0))
    fund["cta_state"]["weights"] = {"BTC": -0.25}
    assert cta_idle_cash_and_swept_tier0(fund, 10_000.0) == pytest.approx((7_500.0, 0.0))


def test_leverage_history_covers_exactly_thirty_days(tmp_path: Path) -> None:
    ticks = tmp_path / "ticks.parquet"
    pd.DataFrame(
        {"tick_ms": [NOW_MS - 30 * DAY_MS - 1, NOW_MS - 30 * DAY_MS], "gross_leverage": [9.0, 5.0]}
    ).to_parquet(ticks)
    assert leverage_stats_30d(ticks, 1.0, NOW_MS) == (3.0, 5.0)
