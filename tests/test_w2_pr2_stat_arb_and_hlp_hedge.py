"""Offline unit tests for Wave 2 PR #2: Stat-Arb Paper, HLP Delta-Hedge & Passive MM Queue."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_hlp_delta_hedge as hdh
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_portfolio_dashboard as dash
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import metrics as m


def test_w2_pr2_stat_arb_entry_mean_reversion_and_autopilot(tmp_path: Path):
    # Build 60-bar series where ETH drops sharply vs BTC on the last bar (z < -2.0 -> Long ETH / Short BTC)
    btc = [90_000.0 + (i % 4) * 200.0 for i in range(60)]
    eth = [3_000.0 + (i % 4) * 7.0 for i in range(59)] + [2_800.0]
    t0 = 1_795_900_000_000
    sa_dir = tmp_path / "hl_stat_arb_paper"
    res1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth, "BTC": btc},
        live_marks={"ETH": 2_800.0, "BTC": btc[-1]},
    )
    assert res1["status"] == "ok"
    assert "ETH/BTC" in res1["state"]["positions"]
    assert res1["state"]["positions"]["ETH/BTC"]["sign_a"] == 1.0

    # Mean reverts on next hour -> closes with positive pair PnL
    t1 = t0 + 3_600_000
    eth_rev = eth + [3_010.0]
    btc_rev = btc + [btc[-1]]
    res2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        now_ms=t1,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_rev, "BTC": btc_rev},
        live_marks={"ETH": 3_010.0, "BTC": btc[-1]},
    )
    assert "ETH/BTC" not in res2["state"]["positions"]
    assert res2["state"]["equity_usd"] > 100_000.0

    # Verify Autopilot, Analytics, Overview, and Metrics recognize stat_arb_paper
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "stat_arb_paper" in sleeves
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False)
    assert w["stat_arb_paper"] > 0.0

    an = ar.build_desk_analytics_payload(tmp_path)
    assert any(r["id"] == "stat_arb_paper" for r in an["leaderboard"])
    ov = dash.collect_dashboard_payload(tmp_path)
    assert isinstance(ov.get("stat_arb_paper"), dict)
    prom = m.render_prometheus_metrics(ov)
    assert "hl_stat_arb_paper_equity_usd" in prom


def test_w2_pr2_hlp_delta_hedge_analyzer(tmp_path: Path):
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    (ap_dir / "state.json").write_text(
        json.dumps({"sleeve_allocations_usd": {"hlp_savings_reserve": 12_500.0}}),
        encoding="utf-8",
    )
    fake_ch = {
        "marginSummary": {"accountValue": "100000000"},
        "assetPositions": [
            {"position": {"coin": "BTC", "szi": "100", "positionValue": "9000000", "entryPx": "90000"}},
            {"position": {"coin": "ETH", "szi": "-500", "positionValue": "1500000", "entryPx": "3000"}},
        ],
    }
    rep = hdh.run_hlp_delta_hedge_tick(data_root=tmp_path, now_ms=1_795_900_000_000, clearinghouse_state=fake_ch)
    assert rep["hlp_equity_usd"] == pytest.approx(100_000_000.0)
    assert rep["hlp_net_delta_usd"] == pytest.approx(7_500_000.0)
    assert rep["hlp_net_directional_pct"] == pytest.approx(7.5)
    btc_hedge = next(h for h in rep["recommended_hedges"] if h["coin"] == "BTC")
    assert btc_hedge["hedge_side"] == "SHORT"
    assert btc_hedge["recommended_hedge_usd"] == pytest.approx(-1_125.0)
    assert (tmp_path / "hl_hlp_hedge" / "snapshot.json").is_file()


def test_w2_pr2_mm_paper_queue_tick_qualifies_for_autopilot(tmp_path: Path):
    snaps = {
        "BTC": ([(89_980.0, 2.0)], [(90_020.0, 2.0)]),
        "ETH": ([(2_998.0, 10.0)], [(3_002.0, 10.0)]),
    }
    t0 = 1_795_900_000_000
    for i in range(6):
        res = mm.run_mm_paper_queue_tick(tmp_path, snapshots=snaps, now_ms=t0 + i * 60_000)
    assert res["equity_usd"] > 10_000.0
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "mm_as_sleeve" in sleeves
    assert sleeves["mm_as_sleeve"]["fills_count"] >= 10
    assert sleeves["mm_as_sleeve"]["avg_markout_bps"] > 0.0
