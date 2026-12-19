"""Offline unit tests for the HLP inventory flow & liquidation-wall magnet paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from hl_quant.apps.hlp_flow_liq import (
    HlpFlowLiqConfig,
    compute_hlp_flow_targets,
    run_hlp_flow_liq_paper_tick,
)


def _universe() -> dict[str, dict[str, float]]:
    return {
        "BTC": {"mark_px": 60_000.0, "funding_apr_pct": 10.0, "day_vol_usd": 500e6, "oi_usd": 200e6},
        "ETH": {"mark_px": 3_000.0, "funding_apr_pct": 8.0, "day_vol_usd": 300e6, "oi_usd": 120e6},
        "SOL": {"mark_px": 200.0, "funding_apr_pct": 12.0, "day_vol_usd": 200e6, "oi_usd": 80e6},
    }


def _onchain(now_ms: int, regime: str = "CALM") -> dict:
    return {
        "observed_at_ms": now_ms,
        "hlp_mm_pnl": {"mm_pnl_regime": regime, "hlp_pnl_delta_usd": 12000.0, "btc_ret_since_prev_bps": 5.0},
        "h5_events": [
            {"coin": "BTC", "hlp_net_usd": 5_000_000.0, "hlp_tvl_share_pct": 3.5},
            {"coin": "ETH", "hlp_net_usd": -4_000_000.0, "hlp_tvl_share_pct": -2.8},
        ],
        "h2_events": [
            {"coin": "BTC", "long_0_5_usd": 1_000_000.0, "short_0_5_usd": 8_000_000.0, "nearest_wall_pct": float("nan")},
            {"coin": "SOL", "long_0_5_usd": 5_000_000.0, "short_0_5_usd": 500_000.0, "nearest_wall_pct": 1.5},
        ],
        "h6_events": [
            {"coin": "SOL", "mid_vs_mark_bps": -35.0, "stress_type": "CRASH_BOOK_STRESS"},
        ],
    }


def test_hlp_flow_liq_dollar_neutral_and_nan_safe() -> None:
    t0 = int(datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = HlpFlowLiqConfig()
    targets, meta = compute_hlp_flow_targets(_universe(), _onchain(t0), None, cfg, now_ms=t0)
    assert meta["toxic_flow_standdown"] is False
    assert meta["h6_stressed_coins"] == ["SOL"]
    assert targets["BTC"] > 0.0
    assert targets["ETH"] < 0.0
    assert sum(targets.values()) == pytest.approx(0.0, abs=1e-5)
    assert all(abs(w) <= cfg.max_single_weight + 1e-6 for w in targets.values())


def test_hlp_flow_liq_stands_down_on_toxic_informed_flow(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = HlpFlowLiqConfig(starting_capital_usd=50_000.0)
    d = tmp_path / "hlp_flow"
    res1 = run_hlp_flow_liq_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        universe_override=_universe(),
        onchain_snapshot=_onchain(t0, regime="CALM"),
    )
    assert res1["status"] == "ok"
    assert len(res1["state"]["positions"]) >= 2

    # Duplicate tick within interval is skipped
    dup = run_hlp_flow_liq_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 60_000, universe_override=_universe())
    assert dup["status"] == "duplicate_tick_skipped"

    # Toxic informed flow regime triggers immediate stand-down even before next rebalance interval
    res2 = run_hlp_flow_liq_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 600_000,
        universe_override=_universe(),
        onchain_snapshot=_onchain(t0 + 600_000, regime="TOXIC_INFORMED_FLOW"),
    )
    assert res2["state"]["signal_snapshot"]["toxic_flow_standdown"] is True
    assert res2["state"]["positions"] == []
    assert (d / "state.json").is_file()
    assert (d / "ticks.parquet").is_file()


def test_hlp_flow_liq_falls_back_to_hlp_hedge_snapshot() -> None:
    t0 = int(datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = HlpFlowLiqConfig()
    hedge_doc = {
        "observed_at_ms": t0,
        "recommended_hedges": [
            {"coin": "BTC", "hlp_signed_notional_usd": 10_000_000.0, "hlp_delta_pct": 12.0},
            {"coin": "ETH", "hlp_signed_notional_usd": -10_000_000.0, "hlp_delta_pct": -12.0},
        ],
    }
    targets, meta = compute_hlp_flow_targets(_universe(), {"observed_at_ms": t0}, hedge_doc, cfg, now_ms=t0)
    assert meta["h5_signals"] == 2
    assert targets["BTC"] > 0.0 and targets["ETH"] < 0.0
    assert sum(targets.values()) == pytest.approx(0.0, abs=1e-5)
