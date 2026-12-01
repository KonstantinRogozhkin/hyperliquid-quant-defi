"""Regression tests for live telemetry audit fixes (2026-12-01)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_testnet_executor as ex


def test_analytics_ratios_include_day1_inception_drop_and_block_underwater_graduation(tmp_path: Path) -> None:
    dates = ["2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30", "2026-12-01"]
    # Live spot_perp reproduction: Day 1 ends at 0.999013 after entry fees, rebounds slightly to 0.99936 (< 1.0)
    sp_row = ar.compute_series_performance(
        strategy_id="spot_perp",
        name="HyperCore Spot+Perp",
        category="Market Neutral",
        dates=dates,
        gross_shares=[0.999013, 0.998946, 0.999303, 0.999464, 0.99936],
        inception_share=1.0,
        min_sharpe_days=4,
    )
    assert (sp_row["gross_returns"]["all_time"] or 0.0) < 0.0
    assert sp_row["sharpe_gross"] is not None and sp_row["sharpe_gross"] < 0.0
    assert sp_row["sortino_gross"] is not None and sp_row["sortino_gross"] < 0.0

    # Live metamodel reproduction: Day 1 loses -66 bps (0.993364), bounces to 0.994572 (still -0.54% underwater)
    mm_row = ar.compute_series_performance(
        strategy_id="metamodel",
        name="6-Family Metamodel (Obs)",
        category="Market Neutral (Obs)",
        dates=dates,
        gross_shares=[0.993364, 0.994498, 0.996155, 0.994611, 0.994572],
        inception_share=1.0,
        min_sharpe_days=4,
    )
    assert mm_row["sharpe_gross"] is not None and mm_row["sharpe_gross"] < 0.0
    assert mm_row["sharpe_net"] is not None and mm_row["sharpe_net"] < 0.0

    rd_mm, _ = ar.compute_strategy_readiness_and_capacity(tmp_path, mm_row)
    assert rd_mm["tier"] == "Observation"
    assert rd_mm["recommended_cap_weight_pct"] == 0.0
    assert rd_mm["axes"]["sharpe"] == 0.0

    # Even if an underwater <90d row has positive synthetic sharpe_net, sharpe axis is capped and metamodel stays Observation
    rd_underwater, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {
            "id": "metamodel",
            "days_tracked": 10,
            "sharpe_net": 2.5,
            "max_dd_net_pct": 0.6,
            "share_price_net": 0.994,
        },
    )
    assert rd_underwater["axes"]["sharpe"] <= 25.0
    assert rd_underwater["tier"] == "Observation"


def test_executor_unwinds_stranded_held_short_when_hedge_leg_is_blocked() -> None:
    now_ms = 1_796_132_830_000
    acct = ex.AccountSnapshot(
        equity_usd=937.50,
        free_margin_usd=893.88,
        positions_sz={"ETH": -0.077},
        open_orders=[],
        observed_at_ms=now_ms,
        position_notional_usd={"ETH": -130.82},
    )
    meta = {
        "ETH": ex.AssetSpec("ETH", 4, 25, False),
        "BTC": ex.AssetSpec("BTC", 5, 40, False),
    }
    # ETH has a valid two-sided book near oracle; BTC book is +15% dislocated above oracle -> oracle_blocked!
    bbo = {
        "ETH": (1698.5, 1699.3, now_ms),
        "BTC": (70_000.0, 70_020.0, now_ms),
    }
    refs = {"ETH": 1700.0, "BTC": 60_000.0}
    adapter = ex.DryRunAdapter()

    res = ex.execute_rebalance_cycle(
        acct,
        {"ETH": -0.14, "BTC": 0.14},
        meta,
        bbo,
        adapter,
        high_water_mark_usd=950.86,
        now_ms=now_ms,
        reference_px=refs,
    )
    assert res["oracle_band_blocked_coins"] == ["BTC"]
    # Stranded -14% ETH short (> 10% net_tol) must be passively unwound via reduce_only BUY ALO
    assert len(adapter.placed) == 1
    ord0 = adapter.placed[0]
    assert ord0["coin"] == "ETH"
    assert ord0["side"] == "buy"
    assert ord0["reduce_only"] is True
    assert ord0["sz"] == pytest.approx(0.077, rel=1e-3)


def test_post_trade_attribution_72h_lookback_and_persistent_markout_cache(tmp_path: Path) -> None:
    assert pta.MARKOUT_LOOKBACK_MS == 72 * 3_600_000
    cache_path = tmp_path / "markout_cache.json"
    fill_ms = 1_796_000_000_000
    fills = [
        {
            "tid": 9001,
            "oid": 501,
            "coin": "WLFI",
            "side": "B",
            "px": "1.0000",
            "sz": "100",
            "fee": "0.015",
            "closedPnl": "0.0",
            "crossed": False,
            "time": fill_ms,
        }
    ]
    snap_with_candles = {
        "account_address": "0x1111111111111111111111111111111111111111",
        "observed_at_ms": fill_ms + 300_000,
        "fills": fills,
        "fills_complete": True,
        "funding": [],
        "clearinghouse": {"marginSummary": {"accountValue": "990.0"}, "withdrawable": "990.0", "assetPositions": []},
        "spot": {"balances": []},
        "open_orders": [],
        "all_mids": {"WLFI": 0.995},
        "markout_series": {
            "WLFI": [(fill_ms + i * 60_000, 1.0 - 0.002 * (i + 1)) for i in range(8)],
            "BTC": [(fill_ms + i * 60_000, 60_000.0) for i in range(8)],
        },
    }
    attr1 = pta.compute_post_trade_attribution(snap_with_candles, markout_cache_path=cache_path)
    assert attr1.markout_fills_used == 1
    assert attr1.vw_markout_bps == pytest.approx(-40.0, abs=0.05)
    assert attr1.vw_deconfounded_markout_bps == pytest.approx(-40.0, abs=0.05)
    assert cache_path.is_file()

    # Run 2: 5 days later -> 1m candles aged out (markout_series is empty), but cache preserves 60s markout!
    snap_aged = {**snap_with_candles, "observed_at_ms": fill_ms + 5 * 86_400_000, "markout_series": {}}
    attr2 = pta.compute_post_trade_attribution(snap_aged, markout_cache_path=cache_path)
    assert attr2.markout_fills_used == 1
    assert attr2.vw_markout_bps == pytest.approx(-40.0, abs=0.05)
    assert attr2.vw_deconfounded_markout_bps == pytest.approx(-40.0, abs=0.05)

    # Cached fills are also skipped during fetch_markout_series so historical fills do not spam /info
    called_coins: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.read().decode("utf-8"))
        called_coins.append(body["req"]["coin"])
        return httpx.Response(200, json=[])

    cached_keys = set(pta.load_markout_cache(cache_path).keys())
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pta.fetch_markout_series(
            client,
            fills,
            now_ms=fill_ms + 300_000,
            include_btc_benchmark=True,
            skip_fill_keys=cached_keys,
        )
    assert called_coins == []


def test_mm_paper_queue_online_adverse_feedback_widens_toxic_coin_spread(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "HYPE": {
                    "calibration_ok": True,
                    "implied_min_half_spread_bps": 4.84,
                    "adverse_term_bps": 3.34,
                }
            }
        ),
        encoding="utf-8",
    )
    t0 = 1_796_100_000_000
    px = 70.0
    for i in range(10):
        # Alternating +15 / -15 bps adverse sweeps every 30s -> triggers adverse fills without hitting 1-sided inventory cap
        px *= 1.0015 if (i > 0 and i % 2 == 1) else (1.0 / 1.0015 if i > 0 else 1.0)
        snap = {"HYPE": ([(px * 0.9999, 50.0)], [(px * 1.0001, 50.0)])}
        res = mm.run_mm_paper_queue_tick(tmp_path, coins=("HYPE",), snapshots=snap, now_ms=t0 + i * 30_000)

    hype = res["summaries"]["HYPE"]
    assert hype["fills_count"] >= 6
    assert hype["vw_markout_5s_bps"] < 0.0
    assert hype["avg_half_spread_bps"] > 4.84


def test_cross_dex_7d_stability_blocks_adverse_hl_leg_chasing_counterparty_spike(tmp_path: Path) -> None:
    t0 = 1_796_127_000_000

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.read().decode("utf-8"))
        if body.get("type") == "fundingHistory":
            start = int(body.get("startTime", t0 - 168 * 3_600_000))
            # 80% positive over prior 7d, so naive pos_7d >= 55% would have passed for Short HL!
            rows = [{"time": start + i * 3_600_000, "fundingRate": "0.000020"} for i in range(120)]
            return httpx.Response(200, json=rows)
        return httpx.Response(200, json=[])

    # Live XMR trap: HL is -52.8% APR (Short HL PAYS 52.8%!), Lighter transiently spiked to -81.3% APR
    hl_quotes = {
        "XMR": cds.DexMarketQuote(
            "hyperliquid", "XMR", "XMR", 389.0, -52.8 / 100.0 / spa.HOURS_PER_YEAR, -52.8, 50_000_000.0, 20_000_000.0, 1.0
        )
    }
    lt_quotes = {
        "XMR": cds.DexMarketQuote(
            "lighter", "XMR", "XMR", 389.0, -81.3 / 100.0 / spa.HOURS_PER_YEAR, -81.3, 10_000_000.0, 5_000_000.0, 1.0
        )
    }
    cfg = cdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        require_7d_hl_funding_stability=True,
        enable_extended=False,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes=hl_quotes,
            lighter_quotes=lt_quotes,
            extended_quotes={},
            book_fetcher=lambda _d, _s: ([(388.95, 100.0)], [(389.05, 100.0)]),
        )
    assert "XMR" not in res["state"]["positions"]
    assert res["gated_stats"]["skipped_7d_stability"] >= 1


def test_autopilot_cta_deadband_allows_derisking_shrinking_shorts() -> None:
    # Realistic ~1.7% daily vol with mild negative drift producing ~ -0.08 vol-scaled weight while prev_weights was -0.1591
    px = 100.0
    closes = [px]
    for i in range(44):
        step = -0.020 if (i % 2 == 0) else 0.015
        px *= 1.0 + step
        closes.append(px)
    snap = ap.compute_crisis_cta_weights(
        {"PAXG": closes, "BTC": closes, "ETH": closes, "SOL": closes, "HYPE": [100.0] * 45, "io:NVDA": [100.0] * 45},
        prev_weights={"PAXG": -0.1591},
        cfg=ap.AutopilotConfig(),
    )
    assert abs(snap["weights"]["PAXG"]) < 0.12
    assert snap["turnover"] > 0.0
