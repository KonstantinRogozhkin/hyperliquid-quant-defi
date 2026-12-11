"""Regression tests for pre-payback fee-churn remediation across sleeves & Go-Live Gate."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import alpha_families as af
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_payback as pb
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import paper_tracker as pt


def _dex_q(dex: str, coin: str, mark: float, apr: float, vol: float = 25_000_000.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=coin if dex == "hyperliquid" else f"{coin}-USDT-SWAP",
        mark_px=mark,
        funding_rate_h=apr / 100.0 / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=40_000_000.0,
        spread_bps=1.0,
    )


def _deep_book(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(1_000.0, 200_000.0 / max(mid, 1e-6))
    return [(mid * 0.99995, qty)], [(mid * 1.00005, qty)]


def test_cex_dex_bleed_guard_blocks_1h_panic_exit_and_enforces_payback_and_hl_maker(tmp_path: Path) -> None:
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        entry_apr_pct=15.0,
        hard_flip_apr_pct=-10.0,
        emergency_flip_apr_pct=-35.0,
        hard_flip_confirm_ticks=2,
        min_hold_hours_before_soft_exit=24.0,
        max_payback_hours=72.0,
        payback_bleed_exit_cost_ratio=0.35,
        use_hl_maker_fee=True,
    )
    assert cfg.one_way_hl_bps == pytest.approx(1.5)
    assert cfg.one_way_total_bps == pytest.approx(7.5)

    t0 = 1_796_000_000_000
    d = tmp_path / "cex_dex"
    # Low 16% spread takes >72h to pay back ~18 bps RT -> blocked by max_payback_hours
    for k in range(2):
        res_slow = cxdp.run_cex_dex_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=t0 + k * 4 * 3_600_000,
            hl_quotes={"SLOW": _dex_q("hyperliquid", "SLOW", 10.0, 18.0)},
            cex_quotes_by_venue={"okx": {"SLOW": _dex_q("okx", "SLOW", 10.0, 2.0)}},
            book_fetcher=lambda v, s, c="": _deep_book(10.0),
        )
    assert res_slow["state"]["positions"] == {}

    # High 85% spread clears both payback and 2.5x half-life/breakeven -> opens after 2 persistence ticks
    d2 = tmp_path / "cex_dex_kpepe"
    for k in range(2):
        res_open = cxdp.run_cex_dex_paper_tick(
            state_dir=d2,
            cfg=cfg,
            now_ms=t0 + k * 4 * 3_600_000,
            hl_quotes={"BTC": _dex_q("hyperliquid", "BTC", 90_000.0, 87.0)},
            cex_quotes_by_venue={"okx": {"BTC": _dex_q("okx", "BTC", 90_000.0, 2.0)}},
            book_fetcher=lambda v, s, c="": _deep_book(90_000.0),
        )
    assert "BTC" in res_open["state"]["positions"]

    # 1 hour later, HL hourly funding briefly dips to -10.5% spread (kPEPE scenario: $0.76 8h bleed << $6.80 exit cost)
    res_1h = cxdp.run_cex_dex_paper_tick(
        state_dir=d2,
        cfg=cfg,
        now_ms=t0 + 5 * 3_600_000,
        hl_quotes={"BTC": _dex_q("hyperliquid", "BTC", 90_000.0, -8.5)},
        cex_quotes_by_venue={"okx": {"BTC": _dex_q("okx", "BTC", 90_000.0, 2.0)}},
        book_fetcher=lambda v, s, c="": _deep_book(90_000.0),
    )
    assert "BTC" in res_1h["state"]["positions"]  # Held! Did NOT burn round-trip fee on 1-tick noise

    # Catastrophic -45% emergency flip exits immediately even on 1 tick
    res_emg = cxdp.run_cex_dex_paper_tick(
        state_dir=d2,
        cfg=cfg,
        now_ms=t0 + 6 * 3_600_000,
        hl_quotes={"BTC": _dex_q("hyperliquid", "BTC", 90_000.0, -43.0)},
        cex_quotes_by_venue={"okx": {"BTC": _dex_q("okx", "BTC", 90_000.0, 2.0)}},
        book_fetcher=lambda v, s, c="": _deep_book(90_000.0),
    )
    assert "BTC" not in res_emg["state"]["positions"]


def test_hip3_krx_session_and_off_hours_oracle_divergence_deferral(tmp_path: Path) -> None:
    # Mon 2026-11-30 04:00 UTC = 13:00 KST (KRX open) vs 08:22 UTC = 17:22 KST (KRX closed)
    ts_krx_open = int(datetime(2026, 11, 30, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_krx_closed = int(datetime(2026, 11, 30, 8, 22, tzinfo=timezone.utc).timestamp() * 1000)
    assert hip3.is_hip3_underlying_off_hours("SKHX", ts_krx_open) is False
    assert hip3.is_hip3_underlying_off_hours("SKHX", ts_krx_closed) is True
    assert hip3.is_hip3_underlying_off_hours("BTC", ts_krx_closed) is False

    def _mkts(ora_xyz: float, ora_flx: float) -> list[hip3.Hip3BuilderMarket]:
        return [
            hip3.Hip3BuilderMarket(
                dex="xyz",
                dex_full_name="XYZ",
                full_symbol="xyz:SKHX",
                base_symbol="SKHX",
                mark_px=200.0,
                oracle_px=ora_xyz,
                basis_vs_oracle_bps=0.0,
                funding_rate_h=0.0003,
                funding_apr_pct=262.8,
                day_vol_usd=5_000_000.0,
                oi_usd=5_000_000.0,
                only_isolated=False,
                max_leverage=10,
                growth_mode=True,
                est_taker_fee_bps=0.9,
                est_maker_fee_bps=0.3,
            ),
            hip3.Hip3BuilderMarket(
                dex="flx",
                dex_full_name="FLX",
                full_symbol="flx:SKHX",
                base_symbol="SKHX",
                mark_px=200.0,
                oracle_px=ora_flx,
                basis_vs_oracle_bps=0.0,
                funding_rate_h=0.0,
                funding_apr_pct=0.0,
                day_vol_usd=5_000_000.0,
                oi_usd=5_000_000.0,
                only_isolated=False,
                max_leverage=10,
                growth_mode=True,
                est_taker_fee_bps=0.9,
                est_maker_fee_bps=0.3,
            ),
        ]

    cfg = hp.Hip3PaperConfig(
        min_clean_streak=1,
        block_off_hours_entries=True,
        defer_off_hours_soft_exits=True,
        oracle_div_confirm_ticks=2,
        exit_oracle_div_bps=35.0,
    )
    book = lambda sym: _deep_book(200.0)

    # 1) Entry blocked when KRX is closed (08:22 UTC)
    d_closed = tmp_path / "hip3_closed"
    r_blk = hp.run_hip3_paper_tick(state_dir=d_closed, cfg=cfg, now_ms=ts_krx_closed, markets=_mkts(200.0, 200.0), book_fetcher=book)
    assert r_blk["state"]["positions"] == {}

    # 2) Opens during KRX regular hours (04:00 UTC), then survives moderate 45 bps off-hours oracle drift at 08:22 UTC
    d_open = tmp_path / "hip3_open"
    r_op = hp.run_hip3_paper_tick(state_dir=d_open, cfg=cfg, now_ms=ts_krx_open, markets=_mkts(200.0, 200.0), book_fetcher=book)
    assert "SKHX" in r_op["state"]["positions"]
    r_off = hp.run_hip3_paper_tick(state_dir=d_open, cfg=cfg, now_ms=ts_krx_closed, markets=_mkts(200.0, 200.9), book_fetcher=book)
    assert "SKHX" in r_off["state"]["positions"]  # Deferred! No panic close into closed KRX session


def test_cross_dex_writes_explicit_exit_reason_not_entry_type(tmp_path: Path) -> None:
    cfg = cdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        entry_apr_pct=15.0,
        exit_apr_pct=5.0,
        hard_flip_apr_pct=-10.0,
        emergency_flip_apr_pct=-25.0,
        enable_extended=False,
    )
    t0 = 1_796_000_000_000
    d = tmp_path / "hl_cross_dex_paper"
    cdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"XRP": _dex_q("hyperliquid", "XRP", 2.0, 35.0)},
        lighter_quotes={"XRP": _dex_q("lighter", "XRP", 2.0, 0.0)},
        book_fetcher=lambda v, s: _deep_book(2.0),
    )
    res_close = cdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        hl_quotes={"XRP": _dex_q("hyperliquid", "XRP", 2.0, -30.0)},
        lighter_quotes={"XRP": _dex_q("lighter", "XRP", 2.0, 0.0)},
        book_fetcher=lambda v, s: _deep_book(2.0),
    )
    closes = [r for r in res_close["trades"] if r["action"] == "CLOSE"]
    assert len(closes) == 1
    assert closes[0]["exit_reason"].startswith("hard_flip")

    payload = pb.build_payback_payload(tmp_path, now_utc=datetime.fromtimestamp((t0 + 5 * 3_600_000) / 1000.0, tz=timezone.utc))
    assert payload["recent_closed_deals"][0]["reason"].startswith("hard_flip")
    assert payload["recent_closed_deals"][0]["reason"] != "carry_persistent"


def test_stat_arb_stop_cooldown_half_life_and_funding_filter(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Trending non-stationary ratio -> half-life is None
    trend_a = list(100.0 * np.exp(np.linspace(0.0, 0.30, 60)))
    trend_b = [100.0] * 60
    assert sa.compute_pair_half_life_hours(trend_a, trend_b) is None

    # Mean-reverting OU ratio (phi = 0.85 -> half-life ~ 4.26h)
    ou = [0.0]
    for _ in range(58):
        ou.append(0.85 * ou[-1] + float(rng.normal(0.0, 0.005)))
    ou.append(0.025)  # +z spike
    mr_a = [100.0 * float(np.exp(x)) for x in ou]
    mr_b = [100.0] * 60
    hl_est = sa.compute_pair_half_life_hours(mr_a, mr_b)
    assert hl_est is not None and 1.0 <= hl_est <= 25.0

    cfg = sa.StatArbPaperConfig(
        entry_z=2.0,
        stop_z=3.5,
        stop_cooldown_hours=24.0,
        min_half_life_hours=1.0,
        max_half_life_hours=48.0,
        max_funding_drag_share=0.30,
    )
    t0 = 1_796_000_000_000
    d = tmp_path / "stat_arb"

    # Adverse funding (Short A pays -3500% APR) blocks entry
    r_fblk = sa.run_stat_arb_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": mr_a, "SOL": mr_b},
        live_marks={"HYPE": mr_a[-1], "SOL": 100.0},
        funding_rates_h={"HYPE": -0.004, "SOL": 0.0},
    )
    assert r_fblk["state"]["positions"] == {}

    # Neutral funding allows entry; then stop_z triggers and blocks immediate re-entry for 24h
    r_open = sa.run_stat_arb_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": mr_a, "SOL": mr_b},
        live_marks={"HYPE": mr_a[-1], "SOL": 100.0},
        funding_rates_h={"HYPE": 0.0, "SOL": 0.0},
    )
    assert "HYPE/SOL" in r_open["state"]["positions"]

    # Spike beyond stop_z (+4.5 sigma) -> stops out and sets 24h cooldown
    mr_stop = mr_a[:-1] + [108.0]
    r_stop = sa.run_stat_arb_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": mr_stop, "SOL": mr_b},
        live_marks={"HYPE": 108.0, "SOL": 100.0},
        funding_rates_h={"HYPE": 0.0, "SOL": 0.0},
    )
    assert "HYPE/SOL" not in r_stop["state"]["positions"]

    # 2 hours later z dips back to +2.4 -> blocked by 24h post-stop cooldown!
    r_cool = sa.run_stat_arb_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": mr_a, "SOL": mr_b},
        live_marks={"HYPE": mr_a[-1], "SOL": 100.0},
        funding_rates_h={"HYPE": 0.0, "SOL": 0.0},
    )
    assert "HYPE/SOL" not in r_cool["state"]["positions"]


def test_autopilot_idle_hlp_sweep_fills_10pct_cap_and_payback_gates_rebalance(tmp_path: Path, monkeypatch) -> None:
    sleeves = {
        "spot_perp_paper": {"active": True, "equity_usd": 100_000.0, "apr_pct": 8.0, "deployed_frac": 0.65, "positions_count": 2, "returns": [0.0002] * 8},
        "cross_dex_paper": {"active": True, "equity_usd": 50_000.0, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "hip3_paper": {"active": True, "equity_usd": 50_000.0, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.2, "deployed_frac": 1.0, "returns": []},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.66, "deployed_frac": 1.0, "returns": []},
    }
    cfg = ap.AutopilotConfig(
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        idle_sleeve_sweep_fraction=0.75,
        idle_sleeve_max_deployed_frac=0.50,
        max_idle_reserve_weight=0.55,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert w["hlp_savings_reserve"] == pytest.approx(0.10, abs=1e-4)  # Filled up to 10% cap before 5.2% lending!

    # Payback gate skips a fee-charging rebalance whose carry uplift takes >7d to recover cost
    patch_autopilot(monkeypatch, "collect_desk_sleeve_metrics", lambda data_root, default_hlp_apr_pct=12.0: sleeves)
    cfg_pb = ap.AutopilotConfig(
        rebalance_deadband_pct=3.0,
        rebalance_cost_bps=50.0,
        max_rebalance_payback_days=7.0,
    )
    out_dir = tmp_path / "hl_autopilot"
    t0 = 1_796_000_000_000
    ap.run_autopilot_tick(data_root=tmp_path, state_dir=out_dir, cfg=cfg_pb, now_ms=t0, daily_closes={"BTC": [60_000.0] * 30})
    st = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    # Perturb spot_perp_paper (+4% drift) vs cross_dex_paper (-4%) so traded_turnover > 0 but carry uplift is tiny vs 50bps fee
    st["sleeve_allocations_usd"]["spot_perp_paper"] += 10_000.0
    st["sleeve_allocations_usd"]["tier0_lending_reserve"] = max(26_000.0, st["sleeve_allocations_usd"]["tier0_lending_reserve"] - 10_000.0)
    (out_dir / "state.json").write_text(json.dumps(st), encoding="utf-8")
    r_skip = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=out_dir,
        cfg=cfg_pb,
        now_ms=t0 + 25 * 3_600_000,
        daily_closes={"BTC": [60_000.0] * 30},
    )
    assert int(r_skip["state"].get("rebalances_count", 0)) == 0


def test_metamodel_entry_filters_and_payback_rolling_window_and_spot_perp_fallback(tmp_path: Path, monkeypatch) -> None:
    hours_arr = np.array([1_796_000_000_000 + i * 3_600_000 for i in range(30)], dtype="int64")
    hours = pd.Index(hours_arr, name="hour_ms")
    coins = ["DUST", "WIDE", "BADFUND", "GOOD"]
    zeros = pd.DataFrame(0.0, index=hours, columns=coins)
    ones = pd.DataFrame(100.0, index=hours, columns=coins)
    ntl = pd.DataFrame(10_000_000.0, index=hours, columns=coins)
    fund_df = zeros.copy()
    fund_df["BADFUND"] = 0.0001  # +87.6% APR -> Long HL pays -87.6% APR
    market = af.WideMarket(
        hours=hours_arr,
        coins=coins,
        hl_close=ones,
        hl_ret_next=zeros,
        hl_fund_next=fund_df,
        hl_rate_h=fund_df,
        hl_notional=ntl,
        bybit_close=ones,
        bybit_ret_next=zeros,
        bybit_fund_next=zeros,
        bybit_rate_h=zeros,
        bybit_notional=ntl,
        binance_close=ones,
        binance_ret_next=zeros,
        binance_fund_next=zeros,
        binance_rate_h=zeros,
        binance_notional=ntl,
        okx_close=ones,
        okx_ret_next=zeros,
        okx_fund_next=zeros,
        okx_rate_h=zeros,
        okx_notional=ntl,
    )
    monkeypatch.setattr(
        pt,
        "compute_latest_target_positions",
        lambda m, s: {
            "DUST": {"hl_weight": 0.002, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
            "WIDE": {"hl_weight": -0.04, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
            "BADFUND": {"hl_weight": 0.04, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
            "GOOD": {"hl_weight": -0.04, "cex_legs": {}, "cex_weight": 0.0, "cex_venue": ""},
        },
    )
    quotes = {
        "DUST": pt.L2Quote("DUST", 99.995, 100.005, 100.0, 1.0, 50_000.0, 50_000.0),
        "WIDE": pt.L2Quote("WIDE", 99.836, 100.164, 100.0, 32.7, 5_000.0, 5_000.0),
        "BADFUND": pt.L2Quote("BADFUND", 99.99, 100.01, 100.0, 2.0, 50_000.0, 50_000.0),
        "GOOD": pt.L2Quote("GOOD", 99.99, 100.01, 100.0, 2.0, 50_000.0, 50_000.0),
    }
    res_mm = pt.run_paper_tick(
        market,
        quotes,
        state_dir=tmp_path / "mm",
        min_position_weight=0.015,
        max_entry_l2_spread_bps=8.0,
        max_adverse_xs_funding_apr_pct=25.0,
    )
    mm_state = json.loads((tmp_path / "mm" / "state.json").read_text(encoding="utf-8"))
    assert set(mm_state["positions"].keys()) == {"GOOD"}
    assert res_mm["active_coins"] == 1

    # Rolling 20-deal Go-Live Gate + Spot-Perp realized PnL fallback from state ledger
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    t_base = 1_795_000_000_000
    rows = []
    # 15 early legacy losses without final_net_pnl_usd, followed by 20 recent deals (13 wins = 65% >= 60%)
    for i in range(15):
        rows.append({"tick_ms": t_base + i * 3_600_000, "action": "CLOSE", "base_symbol": f"OLD{i}", "cost_usd": 5.0, "paid_back": False})
    for j in range(20):
        win = j < 13
        rows.append(
            {
                "tick_ms": t_base + 5 * 86_400_000 + j * 3_600_000,
                "action": "CLOSE",
                "base_symbol": f"NEW{j}",
                "cost_usd": 5.0,
                "final_net_pnl_usd": 12.0 if win else -2.0,
                "paid_back": win,
            }
        )
    pd.DataFrame(rows).to_parquet(sp_dir / "trades.parquet", index=False)

    # Separate directory for legacy spot_perp realized_net_pnl_usd fallback (when all rows lack final_net_pnl_usd)
    leg_root = tmp_path / "legacy_sp"
    (leg_root / "hl_spot_perp_paper").mkdir(parents=True)
    pd.DataFrame([{"tick_ms": t_base, "action": "CLOSE", "base_symbol": "SOL", "cost_usd": 6.0}]).to_parquet(
        leg_root / "hl_spot_perp_paper" / "trades.parquet", index=False
    )
    leg_pb = pb.build_payback_payload(
        leg_root,
        overview={
            "spot_perp_paper": {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_940.0,
                "cum_funding_usd": 5.0,
                "cum_basis_mtm_usd": -15.0,
                "cum_costs_usd": 50.0,
                "closed_positions_count": 1,
                "positions": {},
            }
        },
        now_utc=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
    )
    sp_sum = next(c for c in leg_pb["closed_summary"] if c["strategy_id"] == "spot_perp_paper")
    assert sp_sum["realized_net_pnl_usd"] == pytest.approx(-60.0)

    roll_pb = pb.build_payback_payload(
        tmp_path,
        overview={"spot_perp_paper": {"starting_capital_usd": 100_000.0, "equity_usd": 100_100.0, "positions": {}}},
        now_utc=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
    )
    c_hit = next(c for c in roll_pb["go_live_gate"]["criteria"] if c["id"] == "closed_hit_rate")
    assert c_hit["window_closed"] == 20
    assert c_hit["window_paid"] == 13
    assert c_hit["all_time_closed"] == 35
    assert c_hit["passed"] is True
