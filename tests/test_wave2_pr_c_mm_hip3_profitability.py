"""Regression tests for Wave-2 PR C: MM profitability fixes & HIP-3 carry bugfixes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import scheduler as sched
from hl_quant.hl_testnet_executor import AssetSpec


def _load_script_module(rel_path: str) -> ModuleType:
    root = Path(__file__).resolve().parents[1]
    script_path = root / rel_path
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_book(coin: str, mid: float = 100.0, half_spread_bps: float = 5.0, ts_ms: int = 1_796_000_000_000) -> mm.L2BookSnapshot:
    half_px = mid * (half_spread_bps * 1e-4)
    bb = mid - half_px
    ba = mid + half_px
    return mm.L2BookSnapshot(
        coin=coin,
        observed_ms=ts_ms,
        best_bid=bb,
        best_ask=ba,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=mid,
        microprice=mid,
        book_spread_bps=half_spread_bps * 2.0,
    )


def _make_hip3_market(
    dex: str,
    base: str,
    *,
    mark_px: float = 100.0,
    oracle_px: float = 100.0,
    funding_apr_pct: float = 0.0,
    day_vol_usd: float = 5_000_000.0,
    oi_usd: float = 2_000_000.0,
    growth_mode: bool = True,
    only_isolated: bool = False,
) -> hip3.Hip3BuilderMarket:
    return hip3.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex.upper(),
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark_px,
        oracle_px=oracle_px,
        basis_vs_oracle_bps=0.0,
        funding_rate_h=funding_apr_pct / (100.0 * hip3.HOURS_PER_YEAR),
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        only_isolated=only_isolated,
        max_leverage=10,
        growth_mode=growth_mode,
        deployer_fee_scale=0.1 if growth_mode else 1.0,
        est_taker_fee_bps=0.90 if growth_mode else 9.0,
        est_maker_fee_bps=0.30 if growth_mode else 3.0,
    )


# --------------------------------------------------------------------------- Part 1: MM Profitability Fixes


def test_is_hip3_growth_market_rejects_standard_fee_markets_and_honors_live_metadata() -> None:
    # Known Standard-fee HIP-3 markets (3.0/9.0 bps) must NOT be classified as Growth Mode
    assert mm.is_hip3_growth_market("xyz:GOLD") is False
    assert mm.is_hip3_growth_market("xyz:MSTR") is False
    assert mm.is_hip3_growth_market("xyz:STRC") is False
    assert mm.is_hip3_growth_market("xyz:PURRDAT") is False
    assert mm.is_hip3_growth_market("mkts:BVIV") is False
    # True Growth Mode markets & native HyperCore
    assert mm.is_hip3_growth_market("xyz:NVDA") is True
    assert mm.is_hip3_growth_market("io:NVDA") is True
    assert mm.is_hip3_growth_market("ETH") is False
    # Live metaAndAssetCtxs growth_mode flag is authoritative when passed
    assert mm.is_hip3_growth_market("xyz:NVDA", growth_mode=False) is False
    assert mm.is_hip3_growth_market("xyz:GOLD", growth_mode=True) is True
    assert mm.is_hip3_growth_market("BTC", growth_mode=True) is False


def test_compute_as_quotes_funding_target_inventory_shift_and_asymmetric_tkan() -> None:
    book = _make_book("xyz:NVDA", mid=100.0, half_spread_bps=5.0)
    spec = AssetSpec(coin="xyz:NVDA", sz_decimals=4, max_leverage=25, growth_mode=True)
    # 1. Target inventory shift q*_fund: positive funding (+40% APR -> ~0.4566 bps/h) makes short the receiving side,
    # shifting reservation price DOWN (even at 0 inventory) so fills bias toward short inventory!
    base_p = mm.ASParams(
        hip3_growth_mode=True,
        gamma=0.08,
        min_half_spread_bps=2.0,
        max_half_spread_bps=30.0,
        base_order_usd=30.0,
        max_inventory_usd=100.0,
        funding_target_inventory_share=0.35,
        funding_target_inventory_min_apr_pct=10.0,
        continuous_funding_skew_beta=0.0,
        clamp_to_bbo=False,
    )
    dec_zero = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=base_p, funding_rate_1h_bps=0.0)
    dec_pos = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=base_p, funding_rate_1h_bps=0.50)
    dec_neg = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=base_p, funding_rate_1h_bps=-0.50)
    assert dec_pos.reservation_px < dec_zero.reservation_px
    # Wave-4 PR 4 restricts HIP-3 US equity funding-skew strictly to SHORT+ (negative funding on US equities stays neutral)
    assert dec_neg.reservation_px == pytest.approx(dec_zero.reservation_px)
    # Non-equity HIP-3 commodity (xyz:SILVER) preserves symmetric negative-funding long skew
    book_ag = _make_book("xyz:SILVER", mid=100.0, half_spread_bps=5.0)
    spec_ag = AssetSpec(coin="xyz:SILVER", sz_decimals=4, max_leverage=25, growth_mode=True)
    dec_ag_zero = mm.compute_as_quotes(book_ag, spec_ag, inventory_sz=0.0, sigma_tau_bps=5.0, params=base_p, funding_rate_1h_bps=0.0)
    dec_ag_neg = mm.compute_as_quotes(book_ag, spec_ag, inventory_sz=0.0, sigma_tau_bps=5.0, params=base_p, funding_rate_1h_bps=-0.50)
    assert dec_ag_neg.reservation_px > dec_ag_zero.reservation_px

    # 2. Asymmetric T-KAN widening + opt-in HIP-3 growth lead-lag widening
    asym_p = mm.ASParams(
        hip3_growth_mode=True,
        lead_pull_bps=2.0,
        lead_beta=0.0,
        min_half_spread_bps=2.0,
        max_half_spread_bps=30.0,
        tkan_asymmetric_widen_mult=0.50,
        enable_hip3_growth_lead_widening=True,
        clamp_to_bbo=False,
    )
    d0 = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=asym_p, tkan_tilt_bps=0.0, lead_impulse_bps=0.0)
    d_tkan_up = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=asym_p, tkan_tilt_bps=4.0, lead_impulse_bps=0.0)
    assert d0.bid_px is not None and d0.ask_px is not None
    assert d_tkan_up.bid_px is not None and d_tkan_up.ask_px is not None
    # Bullish T-KAN widens ask relative to reservation_px more than bid!
    bid_dist = (d_tkan_up.reservation_px - d_tkan_up.bid_px) / d_tkan_up.reservation_px * 1e4
    ask_dist = (d_tkan_up.ask_px - d_tkan_up.reservation_px) / d_tkan_up.reservation_px * 1e4
    assert ask_dist > bid_dist + 1.0

    # HIP-3 growth lead-lag widening active when enable_hip3_growth_lead_widening=True
    d_lead_up = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=asym_p, lead_impulse_bps=1.5)
    assert d_lead_up.ask_px is not None and d_lead_up.ask_px > d0.ask_px
    assert d_lead_up.bid_px == d0.bid_px


def test_scale_invariant_relative_vol_pause_and_us_equity_open_pause() -> None:
    params = mm.ASParams.mm_v31_hip3_growth(pause_on_us_open_equities=True)
    ts_off = int(datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_us_open = int(datetime(2026, 12, 3, 14, 45, tzinfo=timezone.utc).timestamp() * 1000)  # Thu 09:45 EST

    # At tau=5s, baseline=2.5 bps -> 6.5 bps (2.6x >= 2.5x) MUST trigger scale-invariant high_vol pause!
    _, pause_rel = mm._resolve_session_vol_throttle(
        ts_off, 6.5, params, baseline_sigma_tau_bps=2.5, coin="xyz:NVDA"
    )
    assert pause_rel is not None and "high_vol_regime_pause:" in pause_rel and "2.5x" in pause_rel

    # Normal calm 2.8 bps (1.12x baseline) does NOT pause off-hours
    mult_calm, pause_calm = mm._resolve_session_vol_throttle(
        ts_off, 2.8, params, baseline_sigma_tau_bps=2.5, coin="xyz:NVDA"
    )
    assert mult_calm == pytest.approx(1.0)
    assert pause_calm is None

    # US equity HIP-3 ticker pauses during 09:30-10:30 ET cash open, while commodity xyz:SILVER only widens 1.8x
    _, pause_eq = mm._resolve_session_vol_throttle(
        ts_us_open, 2.5, params, baseline_sigma_tau_bps=2.5, coin="xyz:NVDA"
    )
    assert pause_eq == "us_open_session_pause"
    mult_comm, pause_comm = mm._resolve_session_vol_throttle(
        ts_us_open, 2.5, params, baseline_sigma_tau_bps=2.5, coin="xyz:SILVER"
    )
    assert pause_comm is None
    assert mult_comm == pytest.approx(1.8)


def test_mm_queue_tick_and_ws_loop_accrue_hourly_funding_and_ws_queue_touch_fills(tmp_path: Path) -> None:
    # 1. Queue tick crosses a UTC hour boundary with held short inventory (-$200) and +87.6% APR (+1.0 bps/h):
    # Short receives positive funding -> +$200 * 1e-4 = +$0.02!
    d_q = tmp_path / "queue"
    t0 = 1_796_000_000_000  # let's pick exact :55 -> :05 crossing
    hour_ms = 3_600_000
    t_before = (t0 // hour_ms) * hour_ms + 55 * 60_000
    t_after = (t0 // hour_ms + 1) * hour_ms + 5 * 60_000
    snaps = {"xyz:NVDA": ([(99.95, 50.0)], [(100.05, 50.0)])}
    params = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True, min_half_spread_bps=3.0)
    mm.run_mm_paper_queue_tick(
        d_q, coins=("xyz:NVDA",), snapshots=snaps, params=params, now_ms=t_before, funding_apr_by_coin={"xyz:NVDA": 87.6}
    )
    # Seed -$200 short inventory in summary.json so next tick crossing :00 accrues funding
    import json

    sp = d_q / "hl_mm_testnet" / "summary.json"
    doc = json.loads(sp.read_text(encoding="utf-8"))
    doc["summaries"]["xyz:NVDA"]["inventory_usd"] = -200.0
    sp.write_text(json.dumps(doc), encoding="utf-8")

    res_q = mm.run_mm_paper_queue_tick(
        d_q, coins=("xyz:NVDA",), snapshots=snaps, params=params, now_ms=t_after, funding_apr_by_coin={"xyz:NVDA": 87.6}
    )
    sq = res_q["summaries"]["xyz:NVDA"]
    assert sq["cum_funding_usd"] == pytest.approx(0.02, abs=1e-4)

    # 2. WS loop: queue-touch passive fill via real trade queue depletion (non-adverse, positive markout!) + hourly funding
    d_ws = tmp_path / "ws"
    ws_params = mm.ASParams.mm_v31_hip3_growth(
        hip3_growth_only=True,
        default_sigma_bps=4.0,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
        base_order_usd=100.0,
        max_inventory_usd=500.0,
        require_book_half_spread_ge_calibrated=False,
        funding_target_inventory_share=0.0,
        enable_ws_queue_touch_fills=True,
    )
    # Book 0 (t_before): spread is 16 bps (99.92 / 100.08) -> resting quote clamps to BBO (99.92 / 100.08) with bid_sz1=5.0, bid_sz=~1.0
    # Trades 1: sell print of sz=5.0 at 99.92 ONLY clears queue ahead (5.0) without covering our resting order (~1.0) -> MUST NOT fill!
    # Trades 2: additional sell print of sz=1.5 at 99.92 brings cum trade vol to 6.5 >= 5.0 + ~1.0 -> triggers non-adverse passive bid fill!
    # Book 3 (t_after): crosses hour boundary -> pays funding ONCE;
    # Book 4 (t_before + 300ms, out-of-order delayed packet) -> Book 5 (t_after + 500ms) -> MUST NOT double-charge funding!
    msgs = [
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_before, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
        {"channel": "trades", "data": [{"coin": "xyz:NVDA", "side": "A", "px": "99.92", "sz": "5.0", "time": t_before + 80}]},
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_before + 100, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
    ]
    res_no_fill = asyncio.run(
        mm.run_mm_paper_ws_loop(
            d_ws / "no_fill",
            coins=("xyz:NVDA",),
            params=ws_params,
            funding_apr_by_coin={"xyz:NVDA": 87.6},
            ws_messages=msgs,
        )
    )
    assert res_no_fill["summaries"]["xyz:NVDA"]["fills_count"] == 0

    # Delayed trade whose timestamp predates resting quote placed_ms must be excluded (0 fills!)
    msgs_predated = [
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_before, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
        {"channel": "trades", "data": [{"coin": "xyz:NVDA", "side": "A", "px": "99.92", "sz": "25.0", "time": t_before - 50}]},
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_before + 100, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
    ]
    res_predated = asyncio.run(
        mm.run_mm_paper_ws_loop(
            d_ws / "predated_trade",
            coins=("xyz:NVDA",),
            params=ws_params,
            funding_apr_by_coin={"xyz:NVDA": 87.6},
            ws_messages=msgs_predated,
        )
    )
    assert res_predated["summaries"]["xyz:NVDA"]["fills_count"] == 0

    msgs_fill = msgs + [
        {"channel": "trades", "data": [{"coin": "xyz:NVDA", "side": "A", "px": "99.92", "sz": "1.5", "time": t_before + 150}]},
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_before + 200, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_after, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
        # Out-of-order delayed BBO before hour boundary followed by fresh packet after hour boundary: must NOT double-charge funding!
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_before + 300, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
        {"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": t_after + 500, "levels": [[{"px": "99.92", "sz": "5.0"}], [{"px": "100.08", "sz": "5.0"}]]}},
    ]
    res_ws = asyncio.run(
        mm.run_mm_paper_ws_loop(
            d_ws / "fill_and_monotonic_funding",
            coins=("xyz:NVDA",),
            params=ws_params,
            funding_apr_by_coin={"xyz:NVDA": 87.6},
            ws_messages=msgs_fill,
        )
    )
    sws = res_ws["summaries"]["xyz:NVDA"]
    assert sws["non_adverse_fills_count"] == 1
    assert sws["adverse_fills_count"] == 0
    assert sws["vw_markout_5s_bps"] > 0.0
    # Exactly 1 hour settlement on ~$100 long at +1.0 bps/h = -$0.01 (never doubled to -$0.02!)
    assert sws["cum_funding_usd"] == pytest.approx(-sws["inventory_usd"] * 1e-4, abs=1e-4)
    assert sws["last_funding_accrual_ms"] == t_after + 500


def test_tkan_fit_resamples_variable_rate_ticks_to_1s_grid() -> None:
    cal_mod = _load_script_module("scripts/analytics/run_hl_mm_calibration.py")
    rng = np.random.default_rng(7)
    # 90 seconds of irregular bursts (3 ticks/sec in some seconds, 1 tick/sec in others)
    rows = []
    t0 = 1_796_000_000_000
    px = 100.0
    for sec in range(90):
        n_sub = 3 if sec % 2 == 0 else 1
        for k in range(n_sub):
            imb = float(rng.uniform(-0.8, 0.8))
            px += 0.01 * imb + float(rng.normal(0.0, 0.005))
            rows.append(
                {
                    "book_time_ms": t0 + sec * 1_000 + k * 200,
                    "best_bid": px - 0.02,
                    "best_ask": px + 0.02,
                    "bid_sz1": max(1.0, 10.0 * (1.0 + imb)),
                    "ask_sz1": max(1.0, 10.0 * (1.0 - imb)),
                    "imbalance5": imb,
                }
            )
    df = pd.DataFrame(rows)
    out = cal_mod._fit_coin_tkan_model(df)
    assert out is not None
    # Resampled onto 90 uniform 1s buckets -> n_samples <= 90 (not 180 raw irregular ticks!)
    assert out["fit_meta"]["n_samples"] <= 90
    assert out["fit_meta"]["n_samples"] >= 60
    assert out["lag_grid_sec"] == pytest.approx(1.0)

    # OnlineTKANEngine must align _lag_buf onto the exact same 1s grid (sub-second ticks update lag-0 in place!)
    from hl_quant.hl_lob_tkan import OnlineTKANEngine, TemporalKANSplineForecaster

    fc_loaded = TemporalKANSplineForecaster.from_dict(out)
    assert fc_loaded.lag_grid_sec == pytest.approx(1.0)
    eng = OnlineTKANEngine(fc_loaded)
    for k in range(5):
        eng.on_tick(_make_book("xyz:NVDA", mid=100.0, ts_ms=t0 + k * 150), ts_ms=t0 + k * 150, mid_px=100.0)
    assert len(eng._lag_buf) == 1  # 5 sub-second messages in the same 1s bucket -> single lag-0 bucket!
    eng.on_tick(_make_book("xyz:NVDA", mid=100.0, ts_ms=t0 + 1_100), ts_ms=t0 + 1_100, mid_px=100.0)
    assert len(eng._lag_buf) == 2  # next 1s bucket advances lag buffer by 1!


# --------------------------------------------------------------------------- Part 2: HIP-3 Carry Bugfixes & Autopilot Cap


def test_hip3_allowed_dexes_bans_para_alo_adverse_floor_and_funding_only_payback(tmp_path: Path) -> None:
    # Build two pairs: xyz x para (higher APR 70%, banned!) and xyz x io (40% APR, favorable +5 bps basis, allowed!)
    t0 = int(datetime(2026, 12, 3, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Thu 11:00 EST (US RTH)
    mkts = [
        _make_hip3_market("xyz", "NVDA", mark_px=100.05, oracle_px=100.00, funding_apr_pct=45.0, oi_usd=5_000_000.0),
        _make_hip3_market("io", "NVDA", mark_px=100.00, oracle_px=100.00, funding_apr_pct=5.0, oi_usd=2_000_000.0),
        _make_hip3_market("xyz", "AAOI", mark_px=50.03, oracle_px=50.00, funding_apr_pct=70.0, oi_usd=3_000_000.0),
        _make_hip3_market("para", "AAOI", mark_px=50.00, oracle_px=50.00, funding_apr_pct=0.0, oi_usd=1_000_000.0),
    ]

    def _book(sym: str):
        # 4 bps total spread (2 bps half-spread per leg), aligned with mark_px so exec_basis = +1 bp >= 0
        if sym == "xyz:NVDA":
            return ([(100.03, 500.0)], [(100.07, 500.0)])
        if sym == "xyz:AAOI":
            return ([(50.02, 500.0)], [(50.04, 500.0)])
        if sym == "para:AAOI":
            return ([(49.99, 500.0)], [(50.01, 500.0)])
        return ([(99.98, 500.0)], [(100.02, 500.0)])

    cfg = h3p.Hip3PaperConfig(
        allowed_dexes=("xyz", "io"),
        oracle_div_allowlist=(),
        default_expected_half_life_hours=6.0,
        min_clean_streak=1,
        min_streak_spacing_hours=1.0,
        min_exec_basis_bps=0.0,
        min_leg_oi_usd=500_000.0,
        enable_underwater_roe_exit=False,
        enable_concave_child_slicing=False,
        enable_lighter_rwa=False,
        use_passive_alo=True,
        use_taker_fees=False,
        alo_adverse_selection_half_spread_mult=0.5,
        payback_funding_only=True,
        min_half_life_to_breakeven_ratio=0.1,
    )
    res1 = h3p.run_hip3_paper_tick(None, state_dir=tmp_path, cfg=cfg, now_ms=t0, markets=mkts, book_fetcher=_book)
    positions = res1["state"]["positions"]
    # para pair MUST be excluded; xyz x io pair opens
    assert "AAOI" not in positions
    assert "NVDA" in positions
    pos = positions["NVDA"]
    # Realistic ALO adverse-selection floor charged: 0.5 * (2.0 + 2.0) = 2.0 bps > 0!
    assert pos["entry_alo_adverse_bps"] == pytest.approx(2.0, abs=0.05)
    assert pos["entry_cost_usd"] > pos["leg_notional_usd"] * (0.60 * 1e-4)
    # Finalized liquidation exit reserve MUST preserve the ALO adverse-selection component!
    expected_exit_cost = pos["leg_notional_usd"] * ((pos["entry_fee_bps"] + pos["entry_alo_adverse_bps"]) * 1e-4)
    assert pos["est_exit_cost_usd"] == pytest.approx(expected_exit_cost, abs=0.02)
    assert res1["state"]["est_exit_costs_usd"] == pytest.approx(expected_exit_cost, abs=0.02)
    assert res1["state"]["liquidation_equity_usd"] == pytest.approx(
        res1["state"]["equity_usd"] - expected_exit_cost, abs=0.02
    )

    # Tick 2 (+30m, NO hour boundary -> cum_funding=0, BUT favorable basis MTM +$15 >> 2 * entry_cost):
    # With payback_funding_only=True, payback_achieved MUST remain False despite positive basis MTM!
    mkts_mtm = [
        _make_hip3_market("xyz", "NVDA", mark_px=99.70, oracle_px=99.70, funding_apr_pct=45.0, oi_usd=5_000_000.0),
        _make_hip3_market("io", "NVDA", mark_px=100.00, oracle_px=100.00, funding_apr_pct=5.0, oi_usd=2_000_000.0),
    ]
    res2 = h3p.run_hip3_paper_tick(
        None,
        state_dir=tmp_path,
        cfg=h3p.Hip3PaperConfig(**{**cfg.to_dict(), "min_tick_interval_ms": 60_000}),
        now_ms=t0 + 1_800_000,
        markets=mkts_mtm,
        book_fetcher=_book,
    )
    pos2 = res2["state"]["positions"]["NVDA"]
    assert pos2["cum_basis_mtm_usd"] > 5.0
    assert pos2["cum_funding_usd"] == pytest.approx(0.0, abs=1e-6)
    assert pos2["payback_achieved"] is False


def test_autopilot_hip3_min_closed_trades_and_max_hip3_weight_cap() -> None:
    sleeves = {
        "stat_arb_paper": {
            "active": True,
            "positions_count": 2,
            "apr_pct": 22.0,
            "equity_usd": 105_000.0,
            "starting_capital_usd": 100_000.0,
            "closed_pairs_count": 20,
            "payback_achieved_count": 15,
            "returns": [0.001, 0.002, -0.0005, 0.0015] * 5,
            "returns_dt_hours": [1.0] * 20,
        },
        "hip3_paper": {
            "active": True,
            "positions_count": 1,
            "apr_pct": 25.0,
            "equity_usd": 50_200.0,
            "starting_capital_usd": 50_000.0,
            "closed_pairs_count": 5,
            "payback_achieved_count": 4,
            "returns": [0.0008, 0.0010, 0.0005, 0.0009] * 5,
            "returns_dt_hours": [1.0] * 20,
        },
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0, "equity_usd": 50_000.0, "returns": [0.0002] * 20, "returns_dt_hours": [1.0] * 20},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5, "equity_usd": 50_000.0, "returns": [0.0001] * 20, "returns_dt_hours": [1.0] * 20},
    }
    # Under hip3_min_closed_trades=10, 5 closed trades -> hip3_paper gets 0.0 weight
    cfg_gate = ap.AutopilotConfig(hip3_min_closed_trades=10, max_hip3_weight=0.02)
    alloc_gate = ap.compute_autopilot_target_weights(sleeves, cfg=cfg_gate)
    assert alloc_gate.get("hip3_paper", 0.0) == 0.0

    # Once closed_pairs_count >= 10 and profitable, uncapped gets > 0.02, while max_hip3_weight=0.02 caps it to <= 0.02
    sleeves["hip3_paper"]["closed_pairs_count"] = 12
    alloc_uncapped = ap.compute_autopilot_target_weights(
        sleeves, cfg=ap.AutopilotConfig(hip3_min_closed_trades=10, max_hip3_weight=1.0)
    )
    assert alloc_uncapped.get("hip3_paper", 0.0) > 0.02
    alloc_cap = ap.compute_autopilot_target_weights(sleeves, cfg=cfg_gate)
    assert 0.0 < alloc_cap.get("hip3_paper", 0.0) <= 0.02 + 1e-6


def test_scheduler_wires_wave2_pr_c_mm_and_hip3_flags(tmp_path: Path) -> None:
    jobs = {j.name: j for j in sched.build_job_specs()}
    hip3_cmd = jobs["hip3_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--allowed-dexes" in hip3_cmd and "xyz,io,para,flx,km,vntl,hyna,mkts" in hip3_cmd
    assert "--lighter-rwa" in hip3_cmd
    assert "--variational-rwa" in hip3_cmd
    assert "--underwater-roe-exit" in hip3_cmd
    assert "--concave-child-slicing" in hip3_cmd
    assert "--allow-liquid-us-overnight-entries" in hip3_cmd
    assert "--child-clip-usd" in hip3_cmd and "2000" in hip3_cmd
    assert "--payback-funding-only" in hip3_cmd
    assert "--default-expected-half-life-hours" in hip3_cmd and "36.0" in hip3_cmd
    assert "--min-clean-streak" in hip3_cmd and hip3_cmd[hip3_cmd.index("--min-clean-streak") + 1] == "2"
    assert "--min-streak-spacing-hours" in hip3_cmd and "0.85" in hip3_cmd
    assert "--min-exec-basis-bps" in hip3_cmd and "-5.0" in hip3_cmd
    assert "--min-leg-oi-usd" in hip3_cmd and "150000" in hip3_cmd

    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--hip3-min-closed-trades" in ap_cmd and ap_cmd[ap_cmd.index("--hip3-min-closed-trades") + 1] == "5"
    assert "--max-hip3-weight" in ap_cmd and ap_cmd[ap_cmd.index("--max-hip3-weight") + 1] == "0.12"

    mm_cmd = jobs["mm_paper_queue"].build_command(Path("/app"), tmp_path, False)
    assert "--pause-on-us-open-equities" in mm_cmd


def test_mm_queue_tick_preserves_elevated_ewma_vol_on_unchanged_mid(tmp_path: Path) -> None:
    """After a price shock triggers high-vol pause, an unchanged mid must decay EWMA smoothly, not reset to baseline."""
    import json

    t0 = int(datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "calibration_ok": True,
                    "observed_at_ms": t0 - 60_000,
                    "adverse_term_bps": 1.0,
                    "maker_fee_bps": 0.3,
                    "implied_min_half_spread_bps": 1.3,
                    "empirical_sigma_tau_bps": 2.0,
                    "kappa_per_bp": 0.5,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )
    params = mm.ASParams.mm_v31_hip3_growth(
        hip3_growth_only=True,
        require_book_half_spread_ge_calibrated=False,
        max_quoting_half_spread_bps=25.0,
    )
    mm.run_mm_paper_queue_tick(
        tmp_path, coins=("xyz:NVDA",), snapshots={"xyz:NVDA": ([(99.95, 50.0)], [(100.05, 50.0)])}, params=params, now_ms=t0
    )
    # Shock tick (+10 bps over 250ms) -> spikes EWMA sigma_tau well above 2.5x * 2.0 = 5.0 bps and pauses
    r_shock = mm.run_mm_paper_queue_tick(
        tmp_path, coins=("xyz:NVDA",), snapshots={"xyz:NVDA": ([(100.05, 50.0)], [(100.15, 50.0)])}, params=params, now_ms=t0 + 250
    )
    assert r_shock["summaries"]["xyz:NVDA"]["paused"] is True
    assert "high_vol_regime_pause" in str(r_shock["summaries"]["xyz:NVDA"]["halt_reason"])

    # Next tick 250ms later has UNCHANGED mid (100.10): EWMA decays 0.75x (still > 5.0 bps) -> MUST stay paused!
    r_flat = mm.run_mm_paper_queue_tick(
        tmp_path, coins=("xyz:NVDA",), snapshots={"xyz:NVDA": ([(100.05, 50.0)], [(100.15, 50.0)])}, params=params, now_ms=t0 + 500
    )
    assert r_flat["summaries"]["xyz:NVDA"]["paused"] is True
    assert "high_vol_regime_pause" in str(r_flat["summaries"]["xyz:NVDA"]["halt_reason"])
