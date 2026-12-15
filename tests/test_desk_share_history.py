"""Parity checks for the intraday ledger and the closing prices used by the desk."""

from __future__ import annotations

import pandas as pd
import pytest

from hl_quant.domain.share_history import calculate_share_history, simulate_net_series_from_inception
from hl_quant.hl_analytics_risk import compute_correlation_matrix


DAY = 86_400_000
START = pd.Timestamp("2026-12-01T00:00:00Z").value // 1_000_000


def _history(ticks: pd.DataFrame | None, **state):
    return calculate_share_history(
        ticks,
        {"starting_capital_usd": 100, **state},
        net_col="net_equity_usd",
        mgmt_fee_pct=1.0,
        perf_fee_pct=10.0,
        is_autopilot=True,
        today_utc="2026-12-01",
    )


def test_intraday_and_daily_missing_net_prices_keep_distinct_fallbacks() -> None:
    ticks = pd.DataFrame(
        {
            "tick_ms": [START + DAY, START + 100, START, START + 200, START + 2 * DAY],
            "equity_usd": [105, 120, 110, 999, 0],
            "net_equity_usd": [None, None, 109, 990, None],
            "nav_guard_triggered": [False, False, False, True, False],
        }
    )
    original = ticks.copy()
    h = _history(ticks)
    assert h is not None
    assert h.dates == ["2026-12-01", "2026-12-02"]
    assert h.gross == [1.2, 1.05]
    assert h.net == [1.09, 1.05]
    assert h.tick_net == [1.09, 1.2, 1.05]
    assert h.equity_usd == 105
    pd.testing.assert_frame_equal(ticks, original)


def test_simulated_fees_accrue_per_tick_before_selecting_daily_closes() -> None:
    ticks = pd.DataFrame(
        {
            "ts_ms": [START, START + DAY // 2, START + DAY, START + 5 * DAY],
            "equity_usd": [100, 109, 106, 111],
        }
    )
    h = _history(ticks)
    assert h is not None
    net = simulate_net_series_from_inception(
        h.tick_dates, h.tick_gross, inception_share=1.0, perf_fee_pct=10.0, crystallization="quarter"
    )
    assert h.tick_net == net
    assert h.net == net[1:]
    assert h.dates == ["2026-12-01", "2026-12-02", "2026-12-06"]


@pytest.mark.parametrize("migrated", [True, False])
def test_first_day_keeps_all_observations_and_heals_legacy_fee_once(migrated: bool) -> None:
    ticks = pd.DataFrame(
        {
            "tick_hour_ms": [START, START + 3_600_000],
            "equity_usd": [100.0, 110.0],
            "net_equity_usd": [100.0, 108.0],
            "perf_fee_usd": [0.0, 2.0],
        }
    )
    h = _history(ticks, perf_fee_migrated_v2=migrated, cum_perf_fee_usd=2)
    assert h is not None
    assert h.tick_dates == h.dates == ["2026-12-01T00:00:00Z", "2026-12-01T01:00:00Z"]
    assert h.tick_net == h.net == [1.0, 1.08 if migrated else 1.09]


def test_only_absent_tick_file_allows_bootstrap_from_state() -> None:
    assert _history(pd.DataFrame(), gross_equity_usd=110) is None
    assert _history(None) is None
    h = _history(None, gross_equity_usd=110)
    assert h is not None and h.gross == [1.1] and h.tick_dates == []


def test_pairwise_correlation_uses_only_overlapping_consecutive_days() -> None:
    dates = pd.date_range("2026-11-01", periods=8)
    full = pd.Series([1, 2, 2.1, 1.8, 2, 1.6, 1.8, 1.9], index=dates)
    sparse = full.drop(dates[3])
    flat = pd.Series(1.0, index=dates[4:])
    data = {"full": full, "sparse": sparse, "flat": flat}
    result = compute_correlation_matrix(data, min_overlap=5)
    assert result["overlap_days"] == 5
    assert result["matrix"] == [[1.0, None, None], [1.0, 1.0, None], [None, None, 1.0]]
    assert compute_correlation_matrix(data, min_overlap=6)["matrix"][1][0] is None
    assert compute_correlation_matrix(data, min_overlap=2)["matrix"][2][0] is None


def test_inclusive_fund_window_ignores_guarded_marks_and_preserves_short_history() -> None:
    from hl_quant.domain.share_history import fund_ledger

    ticks = pd.DataFrame({
        "tick_ms": [START + 2, START, START + 1, START + 3],
        "net_equity_usd": [104, 100, 101, 999],
        "nav_guard_triggered": [False, False, False, True],
    })
    ledger = fund_ledger(ticks, {})
    assert ledger is not None
    assert ledger.bounds(START + 1) == (100, 104)
    assert ledger.bounds(START + 3) is None
    assert ledger.bounds(START - 1, require_full=True) is None
    assert ledger.bounds(START - 1) == (100, 104)


def test_gross_only_fund_windows_use_the_same_fee_model_as_the_chart() -> None:
    from hl_quant.domain.share_history import fund_ledger

    ticks = pd.DataFrame({"tick_ms": [START, START + 8 * DAY], "equity_usd": [100, 120]})
    ledger = fund_ledger(ticks, {"starting_capital_usd": 100})
    history = _history(ticks)
    assert ledger and history and history.tick_net
    assert ledger.net[-1] == pytest.approx(history.tick_net[-1] * 100)
    assert ledger.net[-1] < ledger.gross[-1]
