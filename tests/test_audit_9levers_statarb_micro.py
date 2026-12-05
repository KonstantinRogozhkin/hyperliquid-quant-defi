from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_stat_arb_paper as sa


def _ts_utc(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp() * 1000)


def _stationary_oscillation(base: float, amp: float, n: int) -> list[float]:
    return [base * (1.0 + (amp if i % 2 == 0 else -amp)) for i in range(n)]


def test_lever6_mfe_partial_tp_and_breakeven_trailing_stop(tmp_path: Path) -> None:
    """Lever 6: MFE >= +75 bps realizes 50% and moves remaining half's stop to +10 bps breakeven."""
    t0 = _ts_utc(2026, 12, 3, 10, 0, 0)
    # Construct stationary ETH/BTC history with a z-hook entry at t0 (z < -2.0 -> Long ETH / Short BTC)
    eth_hist = _stationary_oscillation(3000.0, 0.004, 58) + [3000.0 * 0.985, 3000.0 * 0.987]
    btc_hist = [90_000.0 for _ in range(60)]
    closes = {"ETH": eth_hist, "BTC": btc_hist}
    books = {
        "ETH": ([(eth_hist[-1] * 0.9999, 50_000.0)], [(eth_hist[-1] * 1.0001, 50_000.0)]),
        "BTC": ([(btc_hist[-1] * 0.9999, 50_000.0)], [(btc_hist[-1] * 1.0001, 50_000.0)]),
    }
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=4.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_mfe_partial_tp=True,
        mfe_partial_tp_bps=75.0,
        mfe_partial_realize_frac=0.50,
        mfe_breakeven_stop_bps=10.0,
    )
    state_dir = tmp_path / "sa_mfe"
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes=closes,
        live_marks={"ETH": eth_hist[-1], "BTC": btc_hist[-1]},
        l2_books=books,
    )
    assert "ETH/BTC" in r0["state"]["positions"]
    pos0 = r0["state"]["positions"]["ETH/BTC"]
    assert pos0["sign_a"] == 1.0

    # Tick 1 (+1h): ETH rallies +1.24% (+124 bps MFE) while still below exit_z=0.10 (say z=-0.50)
    # Wait: keep z negative enough to not trigger mean_reverted, e.g. ETH rallies +1.10% (+110 bps)
    t1 = t0 + 3_600_000
    eth_t1 = eth_hist + [eth_hist[-1] * 1.011]
    btc_t1 = btc_hist + [90_000.0]
    closes_t1 = {"ETH": eth_t1[-60:], "BTC": btc_t1[-60:]}
    books_t1 = {
        "ETH": ([(eth_t1[-1] * 0.9999, 50_000.0)], [(eth_t1[-1] * 1.0001, 50_000.0)]),
        "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
    }
    # Force z to stay negative (-0.5) by using slightly smaller exit_z=-0.01? No, eth_t1[-1] is 3000*0.987*1.011 = 2993.5 < 3000!
    # So z is still negative (~ -0.5), NOT crossed 0 and NOT >= -0.10!
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("ETH", "BTC"),),
        candle_closes=closes_t1,
        live_marks={"ETH": eth_t1[-1], "BTC": 90_000.0},
        l2_books=books_t1,
    )
    partial_trades = [t for t in r1["trades_this_tick"] if t["action"] == "PARTIAL_CLOSE"]
    assert len(partial_trades) == 1
    assert partial_trades[0]["pair"] == "ETH/BTC"
    assert partial_trades[0]["final_net_pnl_usd"] > 0.0
    pos1 = r1["state"]["positions"]["ETH/BTC"]
    assert pos1["partial_tp_taken"] is True
    assert pos1["trailing_stop_bps"] == pytest.approx(10.0)
    assert pos1["notional_a_usd"] < 6_000.0  # 50% realized

    # Tick 2 (+2h): Spread reverses sharply back down so net_pnl_bps drops to +4 bps (<= +10 bps breakeven stop)
    t2 = t1 + 3_600_000
    eth_t2 = eth_t1 + [eth_hist[-1] * 1.0007]
    btc_t2 = btc_t1 + [90_000.0]
    closes_t2 = {"ETH": eth_t2[-60:], "BTC": btc_t2[-60:]}
    books_t2 = {
        "ETH": ([(eth_t2[-1] * 0.9999, 50_000.0)], [(eth_t2[-1] * 1.0001, 50_000.0)]),
        "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
    }
    r2 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t2,
        pairs=(("ETH", "BTC"),),
        candle_closes=closes_t2,
        live_marks={"ETH": eth_t2[-1], "BTC": 90_000.0},
        l2_books=books_t2,
    )
    assert "ETH/BTC" not in r2["state"]["positions"]
    close_trades = [t for t in r2["trades_this_tick"] if t["action"] == "CLOSE"]
    assert len(close_trades) == 1
    assert str(close_trades[0]["reason"]).startswith("mfe_breakeven_stop(")
    assert close_trades[0]["final_net_pnl_usd"] > 0.0
    assert r2["state"]["equity_usd"] > cfg.starting_capital_usd


def test_lever6_vol_parity_sizing_and_breakout_guard(tmp_path: Path) -> None:
    """Lever 6: target_risk_usd / sigma_spread_24h scales down volatile alt pairs and z-trend/breakout guard blocks breakouts."""
    t0 = _ts_utc(2026, 12, 3, 12, 0, 0)
    # Calm ETH/BTC: small oscillation, clean z-hook
    eth_s = _stationary_oscillation(3000.0, 0.003, 58) + [3000.0 * 0.990, 3000.0 * 0.992]
    btc_s = [90_000.0 for _ in range(60)]
    # Volatile AVAX/DOT: 4x higher spread vol, clean z-hook (no breakout)
    avax_s = _stationary_oscillation(35.0, 0.015, 58) + [35.0 * 0.955, 35.0 * 0.962]
    dot_s = [7.0 for _ in range(60)]
    # Breakout SOL/SUI: violent 6-bar dump (blocked by breakout guard)
    sol_base = _stationary_oscillation(150.0, 0.003, 54)
    sol_s = sol_base + [sol_base[-1] * (0.975 ** k) for k in range(1, 7)]
    sui_s = [2.0 for _ in range(60)]

    closes = {"ETH": eth_s, "BTC": btc_s, "AVAX": avax_s, "DOT": dot_s, "SOL": sol_s, "SUI": sui_s}
    books = {
        c: ([(v[-1] * 0.9999, 50_000.0)], [(v[-1] * 1.0001, 50_000.0)])
        for c, v in closes.items()
    }
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        target_risk_usd=300.0,
        min_slot_notional_usd=2_500.0,
        max_slot_notional_usd=10_500.0,
        entry_z=1.5,
        stop_z=3.5,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=True,
        max_leg_breakout_z=2.3,
        require_z_hook_confirmation=True,
        min_tp_cost_mult=0.0,
        max_slots=6,
    )
    res = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_vol_parity",
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"), ("AVAX", "DOT"), ("SOL", "SUI")),
        candle_closes=closes,
        live_marks={c: v[-1] for c, v in closes.items()},
        l2_books=books,
    )
    pos = res["state"]["positions"]
    assert "ETH/BTC" in pos
    assert "AVAX/DOT" in pos
    assert "SOL/SUI" not in pos  # Blocked by breakout/z-hook guard

    # Volatile AVAX/DOT must get strictly smaller notional than calm ETH/BTC and <= max_slot_notional_usd
    assert pos["AVAX/DOT"]["notional_a_usd"] < pos["ETH/BTC"]["notional_a_usd"]
    assert pos["ETH/BTC"]["notional_a_usd"] <= 10_500.0
    assert pos["AVAX/DOT"]["notional_a_usd"] >= 2_500.0
    sigs = {s["pair"]: s for s in res["signals"]}
    assert sigs["AVAX/DOT"]["sigma_spread_24h"] > sigs["ETH/BTC"]["sigma_spread_24h"]


def test_lever6_hip3_growth_mode_pairs_03bps_and_off_hours_guard(tmp_path: Path) -> None:
    """Lever 6: HIP-3 Growth Mode pairs model 0.30 bps maker fee and respect off-hours guards."""
    assert ("xyz:NVDA", "xyz:AVGO") in sa.HIP3_GROWTH_PAIRS
    assert ("xyz:XYZ100", "xyz:SP500") in sa.HIP3_GROWTH_PAIRS
    assert ("xyz:GOLD", "xyz:SILVER") in sa.HIP3_GROWTH_PAIRS
    assert sa.pair_cluster("xyz:NVDA", "xyz:AVGO") == "hip3_semis"

    nvda_s = _stationary_oscillation(140.0, 0.004, 58) + [140.0 * 0.985, 140.0 * 0.987]
    avgo_s = [180.0 for _ in range(60)]
    closes = {"xyz:NVDA": nvda_s, "xyz:AVGO": avgo_s, "BTC": [90_000.0] * 60}
    books = {
        c: ([(v[-1] * 0.9999, 50_000.0)], [(v[-1] * 1.0001, 50_000.0)])
        for c, v in closes.items()
    }
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_hip3_growth_pairs=True,
        respect_hip3_off_hours=True,
    )

    # 1. Saturday (US_WEEKEND) -> blocked by hip3_off_hours
    t_weekend = _ts_utc(2026, 12, 5, 15, 0, 0)
    r_wknd = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_hip3_wknd",
        cfg=cfg,
        now_ms=t_weekend,
        pairs=(("xyz:NVDA", "xyz:AVGO"),),
        candle_closes=closes,
        live_marks={c: v[-1] for c, v in closes.items()},
        l2_books=books,
    )
    assert "xyz:NVDA/xyz:AVGO" not in r_wknd["state"]["positions"]
    rejs = r_wknd["state"].get("recent_gate_rejections") or []
    assert any(r.get("reason_raw") == "hip3_off_hours" for r in rejs)

    # 2. Thursday 15:00 UTC (10:00 ET, NY_REGULAR) -> opens with 0.30 bps maker fee
    t_open = _ts_utc(2026, 12, 3, 15, 0, 0)
    r_open = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_hip3_open",
        cfg=cfg,
        now_ms=t_open,
        pairs=(("xyz:NVDA", "xyz:AVGO"),),
        candle_closes=closes,
        live_marks={c: v[-1] for c, v in closes.items()},
        l2_books=books,
    )
    assert "xyz:NVDA/xyz:AVGO" in r_open["state"]["positions"]
    pos = r_open["state"]["positions"]["xyz:NVDA/xyz:AVGO"]
    # Two legs * $10,000 * 0.30 bps = $0.60 (vs $3.00 at standard 1.50 bps maker)
    assert pos["cum_cost_usd"] == pytest.approx(0.60, abs=0.05)


def test_lever8_maker_alo_rt_cost_hurdle_and_dynamic_stop_loss(tmp_path: Path) -> None:
    """Lever 8: 1.75 bps RT ALO cost model, net-positive funding hurdle, and dynamic rvol stop-loss."""
    t_open = _ts_utc(2026, 12, 3, 12, 56, 30)
    snap_open = {
        "observed_at_ms": t_open,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "LOWFUND",
                "mark_px": 10.0,
                "open_interest_usd": 20_000_000.0,
                "funding_hourly_bps": 2.0,  # < 1.75 + 1.75 + 0.5 = 4.0 bps hedged hurdle
                "receiver_side": "short",
                "net_capture_1m_bps": 10.0,
                "net_capture_5m_bps": 10.0,
            },
            {
                "coin": "ETH",
                "mark_px": 3000.0,
                "open_interest_usd": 500_000_000.0,
                "funding_hourly_bps": 6.0,  # >= 4.0 bps hedged hurdle
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 12.0,
            },
        ],
    }
    cfg = ma.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_alo_rt_cost_bps=1.75,
        settlement_min_net_funding_bps=0.5,
        settlement_beta_hedge=True,
        settlement_stop_loss_rvol_mult=2.0,
        enforce_settlement_entry_window=True,
        settlement_min_post_hour_close_minutes=10.0,
    )
    state_dir = tmp_path / "ma_lever8"
    r0 = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_open,
        snapshot=snap_open,
        live_marks={"BTC": 60_000.0, "ETH": 3000.0, "LOWFUND": 10.0},
        live_funding_hourly_bps={"BTC": 0.1, "ETH": 6.0, "LOWFUND": 2.0},
        live_betas={"ETH": 1.0, "LOWFUND": 1.0},
        live_residual_vol_18m_bps={"ETH": 20.0, "LOWFUND": 20.0},
    )
    spos = r0["state"]["settlement_positions"]
    assert "LOWFUND" not in spos
    assert "ETH" in spos
    assert any(
        r.get("symbol") == "LOWFUND" and r.get("reason_raw") == "min_funding_net_cost"
        for r in (r0["state"].get("recent_gate_rejections") or [])
    )
    # 0.875 bps one-way * ($4000 primary + $4000 BTC hedge) = $0.70
    assert spos["ETH"]["entry_fee_usd"] == pytest.approx(0.70, abs=1e-4)

    # Dynamic stop-loss: ETH spikes +1.0% (-100 bps against short) while BTC is flat, BEFORE 10m post-hour floor
    t_sl = _ts_utc(2026, 12, 3, 13, 2, 0)
    r1 = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_sl,
        snapshot=snap_open,
        live_marks={"BTC": 60_000.0, "ETH": 3030.0},
        settled_funding_hourly_bps={"BTC": 0.1, "ETH": 6.0},
    )
    assert "ETH" not in r1["state"]["settlement_positions"]
    closes = [t for t in r1["trades"] if t["action"] == "SETTLEMENT_CLOSE"]
    assert len(closes) == 1
    assert str(closes[0]["reason"]).startswith("settlement_dynamic_stop_loss(")


def test_lever8_exposes_closed_trades_count_and_sharpe_ex_outliers(tmp_path: Path) -> None:
    """Lever 8: state and summary expose closed_trades_count and trimmed sharpe_ex_outliers."""
    rets = [-500.0, 12.0, 14.0, 11.0, 13.0, 15.0, 12.5, 13.5, 14.5, 800.0]
    sh = ma.compute_sharpe_ex_outliers(rets)
    assert sh > 5.0  # Trimming -500 and +800 leaves consistent positive trades

    state_dir = tmp_path / "ma_sharpe"
    t0 = _ts_utc(2026, 12, 3, 12, 56, 30)
    snap0 = {
        "observed_at_ms": t0,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "ETH",
                "mark_px": 3000.0,
                "open_interest_usd": 500_000_000.0,
                "funding_hourly_bps": 6.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 12.0,
            }
        ],
    }
    cfg = ma.MicroAlphaPaperConfig(settlement_alo_rt_cost_bps=1.75, settlement_min_net_funding_bps=0.5)
    r0 = ma.run_micro_alpha_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0, snapshot=snap0)
    assert "closed_trades_count" in r0["summary"]
    assert "sharpe_ex_outliers" in r0["summary"]
    assert r0["summary"]["closed_trades_count"] == 0
    assert r0["summary"]["sharpe_ex_outliers"] == 0.0

    # Close on next hour
    t1 = _ts_utc(2026, 12, 3, 13, 15, 0)
    r1 = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        snapshot=snap0,
        live_marks={"ETH": 3000.0},
        settled_funding_hourly_bps={"ETH": 6.0},
    )
    assert r1["state"]["closed_trades_count"] == 1
    assert r1["summary"]["closed_trades_count"] == 1
    assert len(r1["state"]["closed_trade_returns_bps"]) == 1


def test_statarb_fetches_hip3_builder_contexts_and_payback_aggregates_partial_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """HIP-3 builder marks/funding are fetched when live_marks is None, and hl_payback aggregates PARTIAL_CLOSE."""
    import json
    import pandas as pd
    from hl_quant import cross_dex_scanner as cds
    from hl_quant import hl_hip3_builder_arb as hip3_arb
    from hl_quant import hl_payback as pb

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        hip3_arb,
        "fetch_hip3_builders_and_markets",
        lambda *_a, **_kw: (
            1,
            [
                hip3_arb.Hip3BuilderMarket(
                    "xyz",
                    "TradeXYZ",
                    "xyz:NVDA",
                    "NVDA",
                    150.0,
                    150.0,
                    0.0,
                    0.0001,
                    87.6,
                    5_000_000.0,
                    5_000_000.0,
                    False,
                    20,
                    growth_mode=True,
                ),
                hip3_arb.Hip3BuilderMarket(
                    "xyz",
                    "TradeXYZ",
                    "xyz:AVGO",
                    "AVGO",
                    200.0,
                    200.0,
                    0.0,
                    -0.0001,
                    -87.6,
                    5_000_000.0,
                    5_000_000.0,
                    False,
                    20,
                    growth_mode=True,
                ),
            ],
        ),
    )
    t_ny = _ts_utc(2026, 12, 3, 15, 0, 0)
    sa_dir = tmp_path / "sa_builder"
    cfg = sa.StatArbPaperConfig(
        enable_hip3_growth_pairs=True,
        enable_stationarity_filter=False,
        require_z_hook_confirmation=False,
        enable_breakout_divergence_filter=False,
        min_take_profit_roe_bps=0.0,
        min_tp_cost_mult=0.0,
        max_adverse_funding_apr_pct=1000.0,
    )
    # Seed oscillating candles so sd > 0; live_marks=None & funding_rates_h=None must pull xyz:NVDA / xyz:AVGO from builder fetch
    closes = {
        "xyz:NVDA": [140.0 + 0.2 * ((-1) ** i) for i in range(120)],
        "xyz:AVGO": [200.0 + 0.2 * ((-1) ** (i + 1)) for i in range(120)],
    }
    import httpx
    res = sa.run_stat_arb_paper_tick(
        httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={}))),
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t_ny,
        pairs=(("xyz:NVDA", "xyz:AVGO"),),
        candle_closes=closes,
        live_marks=None,
        funding_rates_h=None,
        l2_books={
            "xyz:NVDA": ([(149.98, 1000.0)], [(150.02, 1000.0)]),
            "xyz:AVGO": ([(199.98, 1000.0)], [(200.02, 1000.0)]),
        },
    )
    assert res["status"] == "ok"
    assert "xyz:NVDA/xyz:AVGO" in res["state"]["positions"]

    # Verify hl_payback aggregates PARTIAL_CLOSE + CLOSE into realized_net_pnl_usd
    pb_root = tmp_path / "paper"
    sa_pb = pb_root / "hl_stat_arb_paper"
    sa_pb.mkdir(parents=True, exist_ok=True)
    (sa_pb / "state.json").write_text(
        json.dumps({"starting_capital_usd": 100_000.0, "equity_usd": 100_090.0, "closed_pairs_count": 1, "payback_achieved_count": 1}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"tick_ms": 1_000, "action": "OPEN", "pair": "ETH/SOL", "cost_usd": 3.0, "round_trip_cost_usd": 6.0},
            {"tick_ms": 2_000, "action": "PARTIAL_CLOSE", "pair": "ETH/SOL", "cost_usd": 1.5, "round_trip_cost_usd": 3.0, "final_net_pnl_usd": 80.0, "hours_held": 5.0},
            {"tick_ms": 3_000, "action": "CLOSE", "pair": "ETH/SOL", "cost_usd": 1.5, "round_trip_cost_usd": 3.0, "final_net_pnl_usd": 10.0, "hours_held": 10.0, "reason": "mean_reverted"},
        ]
    ).to_parquet(sa_pb / "trades.parquet", index=False)
    rep = pb.build_payback_payload(pb_root)
    sa_closed = [s for s in rep["closed_summary"] if s["strategy_id"] == "stat_arb_paper"]
    assert len(sa_closed) == 1
    assert sa_closed[0]["realized_net_pnl_usd"] == pytest.approx(90.0)
    assert sa_closed[0]["paid_back_count"] == 1


def test_micro_alpha_dynamic_stop_includes_hedge_funding_and_statarb_whole_trade_payback(tmp_path: Path) -> None:
    """1) Micro-Alpha dynamic stop includes hedge funding; 2) Stat-Arb whole-trade payback includes PARTIAL_CLOSE."""
    # 1) Micro-Alpha: short ETH + long BTC hedge.
    # Primary ETH price loss = -39.5 bps; RT fees = -3.5 bps; primary funding = +5.0 bps;
    # long BTC hedge pays +2.5 bps funding -> net = -39.5 - 3.5 + 5.0 - 2.5 = -40.5 bps <= -40.0 bps stop!
    # Without hedge funding it would be -38.0 bps (> -40.0 bps) and miss the stop.
    t_open = _ts_utc(2026, 12, 3, 12, 56, 0)
    snap = {
        "observed_at_ms": t_open,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "ETH",
                "mark_px": 3_000.0,
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": 5.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 12.0,
            }
        ],
    }
    cfg_ma = ma.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_alo_rt_cost_bps=1.75,
        settlement_min_abs_apr_pct=0.0,
        settlement_min_snr=0.0,
        settlement_beta_hedge=True,
        settlement_stop_loss_bps=40.0,
        settlement_stop_loss_rvol_mult=2.0,
        enforce_settlement_entry_window=True,
        settlement_min_post_hour_close_minutes=10.0,
    )
    ma_dir = tmp_path / "ma_hfund"
    r_open = ma.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=cfg_ma,
        now_ms=t_open,
        snapshot=snap,
        live_marks={"BTC": 60_000.0, "ETH": 3_000.0},
        live_funding_hourly_bps={"BTC": 2.5, "ETH": 5.0},
        live_betas={"ETH": 1.0},
        live_residual_vol_18m_bps={"ETH": 20.0},
    )
    assert "ETH" in r_open["state"]["settlement_positions"]
    t_sl = _ts_utc(2026, 12, 3, 13, 2, 0)
    r_sl = ma.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=cfg_ma,
        now_ms=t_sl,
        snapshot=snap,
        live_marks={"BTC": 60_000.0, "ETH": 3_011.85},  # -39.5 bps primary move
        settled_funding_hourly_bps={"BTC": 2.5, "ETH": 5.0},
    )
    assert "ETH" not in r_sl["state"]["settlement_positions"]
    closes = [t for t in r_sl["trades"] if t["action"] == "SETTLEMENT_CLOSE"]
    assert len(closes) == 1
    assert str(closes[0]["reason"]).startswith("settlement_dynamic_stop_loss(")

    # 2) Stat-Arb: profitable PARTIAL_CLOSE (+$80 net) followed by slightly losing remainder (-$10 net)
    # Whole-trade net = +$70 >= 0 -> payback_achieved_count MUST increment to 1!
    t0 = _ts_utc(2026, 12, 3, 10, 0, 0)
    sa_dir = tmp_path / "sa_whole_pb"
    cfg_sa = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        slot_equity_frac=0.0,
        enable_stationarity_filter=False,
        require_z_hook_confirmation=False,
        enable_breakout_divergence_filter=False,
        enable_mfe_partial_tp=True,
        mfe_partial_tp_bps=75.0,
        mfe_breakeven_stop_bps=10.0,
        min_take_profit_roe_bps=0.0,
        min_tp_cost_mult=0.0,
    )
    closes_sa = {
        "BTC": [100.0 + 3.0 * ((-1) ** i) for i in range(120)],
        "ETH": [100.0 + 0.1 * ((-1) ** (i + 1)) for i in range(120)],
    }
    r_sa0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=cfg_sa,
        now_ms=t0,
        pairs=(("BTC", "ETH"),),
        candle_closes=closes_sa,
        live_marks={"BTC": 109.0, "ETH": 100.0},  # z ~ +2.9 < stop_z, short BTC / long ETH
        funding_rates_h={"BTC": 0.0, "ETH": 0.0},
    )
    assert "BTC/ETH" in r_sa0["state"]["positions"]
    # Trigger PARTIAL_CLOSE at +120 bps MFE (BTC drops to 107.7, z ~ +2.5)
    r_part = sa.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=cfg_sa,
        now_ms=t0 + 3_600_000,
        pairs=(("BTC", "ETH"),),
        candle_closes=closes_sa,
        live_marks={"BTC": 107.7, "ETH": 100.0},
        funding_rates_h={"BTC": 0.0, "ETH": 0.0},
    )
    assert r_part["state"]["positions"]["BTC/ETH"]["partial_tp_taken"] is True
    # Remainder reverses slightly negative (-10 bps on remaining half -> triggers mfe_breakeven_stop <= +10 bps)
    r_fin = sa.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=cfg_sa,
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("BTC", "ETH"),),
        candle_closes=closes_sa,
        live_marks={"BTC": 109.05, "ETH": 100.0},
        funding_rates_h={"BTC": 0.0, "ETH": 0.0},
    )
    assert "BTC/ETH" not in r_fin["state"]["positions"]
    assert r_fin["state"]["closed_pairs_count"] == 1
    assert r_fin["state"]["payback_achieved_count"] == 1


def test_micro_alpha_dynamic_stop_ignores_stale_snapshot_when_live_marks_missing(tmp_path: Path) -> None:
    """When live_marks is None and snapshot is unchanged (stale), dynamic stop-loss MUST NOT fire."""
    t_open = _ts_utc(2026, 12, 3, 12, 56, 0)
    stale_snap = {
        "observed_at_ms": t_open - 60_000,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "ETH",
                "mark_px": 101.0,  # stale snapshot mark 100 bps above live entry 100.0
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": 5.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 12.0,
            }
        ],
    }
    cfg_ma = ma.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_alo_rt_cost_bps=1.75,
        settlement_min_abs_apr_pct=0.0,
        settlement_min_snr=0.0,
        settlement_beta_hedge=False,
        settlement_stop_loss_bps=40.0,
        settlement_stop_loss_rvol_mult=2.0,
        enforce_settlement_entry_window=True,
        settlement_min_post_hour_close_minutes=10.0,
    )
    ma_dir = tmp_path / "ma_stale"
    r_open = ma.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=cfg_ma,
        now_ms=t_open,
        snapshot=stale_snap,
        live_marks={"ETH": 100.0},
        live_funding_hourly_bps={"ETH": 5.0},
        live_residual_vol_18m_bps={"ETH": 20.0},
    )
    assert "ETH" in r_open["state"]["settlement_positions"]

    # Next tick 2m later: live_marks=None (fetch failed) and snapshot is the exact same stale snapshot -> MUST hold!
    r_next = ma.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=cfg_ma,
        now_ms=t_open + 120_000,
        snapshot=stale_snap,
        live_marks=None,
    )
    assert "ETH" in r_next["state"]["settlement_positions"]


def test_micro_alpha_effective_settlement_rt_cost_normalizes_capture_gate(tmp_path: Path) -> None:
    """settlement_alo_rt_cost_bps=1.75 normalizes 3.0 bps snapshot net_capture_1m_bps (+1.25 bps) before capture gate."""
    t_open = _ts_utc(2026, 12, 3, 12, 56, 0)
    snap = {
        "observed_at_ms": t_open,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "ETH",
                "mark_px": 3_000.0,
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": 5.0,
                "receiver_side": "short",
                # Measured at default 3.0 bps RT; at 1.75 bps RT this is 7.0 + 1.25 = 8.25 bps >= 8.0 bps hurdle
                "net_capture_1m_bps": 7.0,
                "net_capture_5m_bps": 7.0,
            }
        ],
    }
    cfg = ma.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_alo_rt_cost_bps=1.75,
        settlement_min_capture_1m_bps=8.0,
        settlement_min_capture_5m_bps=8.0,
        settlement_min_abs_apr_pct=0.0,
        settlement_min_snr=0.0,
        settlement_beta_hedge=False,
        enforce_settlement_entry_window=True,
    )
    assert cfg.effective_settlement_rt_cost_bps == pytest.approx(1.75)
    r_open = ma.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_norm",
        cfg=cfg,
        now_ms=t_open,
        snapshot=snap,
        live_marks={"ETH": 3_000.0},
        live_funding_hourly_bps={"ETH": 5.0},
    )
    assert "ETH" in r_open["state"]["settlement_positions"]


def test_statarb_uses_fetched_hip3_per_market_maker_fees(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-growth or scaled-fee HIP-3 markets use actual est_maker_fee_bps rather than 0.30 bps."""
    import httpx
    from hl_quant import cross_dex_scanner as cds
    from hl_quant import hl_hip3_builder_arb as hip3_arb

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        hip3_arb,
        "fetch_hip3_builders_and_markets",
        lambda *_a, **_kw: (
            1,
            [
                hip3_arb.Hip3BuilderMarket(
                    "xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 150.0, 150.0, 0.0, 0.0, 0.0,
                    5_000_000.0, 5_000_000.0, False, 20, growth_mode=False, est_maker_fee_bps=3.0,
                ),
                hip3_arb.Hip3BuilderMarket(
                    "xyz", "TradeXYZ", "xyz:AVGO", "AVGO", 200.0, 200.0, 0.0, 0.0, 0.0,
                    5_000_000.0, 5_000_000.0, False, 20, growth_mode=True, est_maker_fee_bps=2.0,
                ),
            ],
        ),
    )
    t_ny = _ts_utc(2026, 12, 3, 15, 0, 0)
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        slot_equity_frac=0.0,
        use_alo_maker=True,
        enable_hip3_growth_pairs=True,
        enable_stationarity_filter=False,
        require_z_hook_confirmation=False,
        enable_breakout_divergence_filter=False,
        min_take_profit_roe_bps=0.0,
        min_tp_cost_mult=0.0,
    )
    closes = {
        "xyz:NVDA": [140.0 + 0.2 * ((-1) ** i) for i in range(120)],
        "xyz:AVGO": [200.0 + 0.2 * ((-1) ** (i + 1)) for i in range(120)],
    }
    res = sa.run_stat_arb_paper_tick(
        httpx.Client(),
        state_dir=tmp_path / "sa_fees",
        cfg=cfg,
        now_ms=t_ny,
        pairs=(("xyz:NVDA", "xyz:AVGO"),),
        candle_closes=closes,
        live_marks=None,
        funding_rates_h=None,
        l2_books={
            "xyz:NVDA": ([(149.99, 100.0)], [(150.01, 100.0)]),
            "xyz:AVGO": ([(199.99, 100.0)], [(200.01, 100.0)]),
        },
    )
    pos = res["state"]["positions"]["xyz:NVDA/xyz:AVGO"]
    # Non-growth xyz:NVDA (3.0 bps) + growth xyz:AVGO (2.0 bps) -> strictly higher than 0.30 bps/leg ($0.60-$1.00)
    assert pos["cum_cost_usd"] > 1.0
    assert sa._effective_leg_maker_fee_bps("xyz:NVDA", cfg, {"xyz:NVDA": 3.0}) == pytest.approx(3.0)
    assert sa._effective_leg_maker_fee_bps("xyz:AVGO", cfg, {"xyz:AVGO": 2.0}) == pytest.approx(2.0)
