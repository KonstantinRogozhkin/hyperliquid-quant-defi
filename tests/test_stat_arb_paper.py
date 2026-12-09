from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from hl_quant import hl_stat_arb_paper as sa


def _ts_utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _oscillating(base: float, amp: float, n: int) -> list[float]:
    return [base * (1.0 + (amp if i % 2 == 0 else -amp)) for i in range(n)]


def test_stat_arb_realistic_alo_maker_slippage_capped_below_taker_sweep(tmp_path: Path) -> None:
    """Post-only ALO maker orders charge capped passive maker slippage instead of full taker L2 book-walk (~10.5 bps)."""
    t0 = _ts_utc(2026, 12, 7, 3, 29)
    avax_hist = _oscillating(5.72, 0.004, 58) + [5.72 * 1.015, 5.72 * 1.013]
    dot_hist = [0.52 for _ in range(60)]
    avax_px = avax_hist[-1]
    dot_px = 0.52

    # Thin L2 books reproducing ~11 bps taker book-walk on $12k-$42k clips
    books = {
        "AVAX": (
            [(avax_px * 0.9999, 1000.0 / avax_px), (avax_px * 0.9987, 50_000.0 / avax_px)],
            [(avax_px * 1.0001, 1000.0 / avax_px), (avax_px * 1.0013, 50_000.0 / avax_px)],
        ),
        "DOT": (
            [(dot_px * 0.9999, 1000.0 / dot_px), (dot_px * 0.9987, 50_000.0 / dot_px)],
            [(dot_px * 1.0001, 1000.0 / dot_px), (dot_px * 1.0013, 50_000.0 / dot_px)],
        ),
    }

    # Confirm raw taker L2 sweep is ~11 bps per leg
    raw_avax_slip = sa._estimate_l2_book_slippage_bps(books["AVAX"], "sell", 12_500.0, avax_px)
    assert raw_avax_slip >= 10.0

    cfg_alo = sa.StatArbPaperConfig(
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
        use_alo_maker=True,
        enable_realistic_alo_slippage=True,
        realistic_hl_min_alo_cost_bps=1.0,
    )

    slip_out: list[float] = []
    _qa, _qb, eff_a, eff_b = sa._quote_alo_pair_legs(
        "AVAX",
        "DOT",
        "sell",
        "buy",
        12_500.0,
        12_500.0,
        marks={"AVAX": avax_px, "DOT": dot_px},
        hl_quotes={},
        l2_books=books,
        book_fetcher=None,
        http_client=None,
        live_marks_provided=True,
        info_url="",
        cfg=cfg_alo,
        ts_ms=t0,
        reduce_only=False,
        l2_cache={},
        out_slippage_bps=slip_out,
    )
    assert len(slip_out) == 2
    # Each leg capped at <= 2.5 bps (instead of ~11 bps taker book-walk!)
    assert 0.0 < slip_out[0] <= 2.5
    assert 0.0 < slip_out[1] <= 2.5
    assert eff_a <= 1.0 + 2.5 + 0.5
    assert eff_b <= 1.0 + 2.5 + 0.5

    r_alo = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_alo",
        cfg=cfg_alo,
        now_ms=t0,
        pairs=(("AVAX", "DOT"),),
        candle_closes={"AVAX": avax_hist, "DOT": dot_hist},
        live_marks={"AVAX": avax_px, "DOT": dot_px},
        l2_books=books,
    )
    open_alo = [t for t in r_alo["trades_this_tick"] if t["action"] == "OPEN"][0]
    assert open_alo["execution_mode"] == "ALO"
    # Capped passive maker slippage: <= 2.5 bps/leg on $10,000 = <= $5.00 total (vs ~$22.00 full taker sweep)
    assert 0.0 < open_alo["slippage_usd"] <= 5.0

    # Taker fallback (use_alo_maker=False) stays intact
    cfg_taker = sa.StatArbPaperConfig(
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
        use_alo_maker=False,
        one_way_cost_bps=4.5,
        enable_realistic_alo_slippage=True,
    )
    r_taker = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_taker",
        cfg=cfg_taker,
        now_ms=t0,
        pairs=(("AVAX", "DOT"),),
        candle_closes={"AVAX": avax_hist, "DOT": dot_hist},
        live_marks={"AVAX": avax_px, "DOT": dot_px},
        l2_books=books,
    )
    open_taker = [t for t in r_taker["trades_this_tick"] if t["action"] == "OPEN"][0]
    assert open_taker["execution_mode"] == "TAKER"
    assert open_taker["slippage_usd"] == 0.0
    assert open_taker["cost_usd"] == pytest.approx(2.0 * 10_000.0 * 4.5 / 1e4)


def test_stat_arb_caps_vol_scale_and_single_pair_notional_to_25pct_equity(tmp_path: Path) -> None:
    """Live AVAX/DOT regression: even with scheduler max_vol_scale=2.0 & target_risk_usd=1900, cap per-pair gross <= 25% equity."""
    cfg_prod = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_frac=0.24,
        per_leg_leverage=3.0,
        max_vol_scale=2.0,
        target_risk_usd=1_900.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=4.0,
        max_loss_bps=150.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_realistic_alo_slippage=True,
        realistic_hl_min_alo_cost_bps=1.0,
    )

    # 1) Unit check on compute_vol_parity_notional_usd:
    #    - Without equity_usd: effective vol_scale is capped at <= 1.25 (NOT 2.0!)
    ntl_no_eq, sc_no_eq = sa.compute_vol_parity_notional_usd(
        0.02, cfg_prod, base_slot_ntl=10_000.0, fallback_vol_scale=2.0
    )
    assert sc_no_eq <= 1.25
    assert ntl_no_eq <= 12_500.0

    #    - With equity_usd=$100k & base_slot_ntl=$24k: capped at $12,500/leg ($25k gross = 25% of equity!)
    ntl_eq, sc_eq = sa.compute_vol_parity_notional_usd(
        0.02, cfg_prod, base_slot_ntl=24_000.0, fallback_vol_scale=2.0, equity_usd=100_000.0
    )
    assert ntl_eq == pytest.approx(12_500.0)
    assert sc_eq <= 1.25

    # 2) End-to-end entry + -155 bps stop-loss: single-pair loss stays well under -$250 (vs -$718 before!)
    t0 = _ts_utc(2026, 12, 7, 3, 29)
    avax_hist = _oscillating(5.72, 0.004, 58) + [5.72 * 1.015, 5.72 * 1.013]
    dot_hist = [0.52 for _ in range(60)]
    avax_open = avax_hist[-1]
    dot_open = 0.52
    books_open = {
        "AVAX": (
            [(avax_open * 0.9999, 1000.0 / avax_open), (avax_open * 0.9987, 50_000.0 / avax_open)],
            [(avax_open * 1.0001, 1000.0 / avax_open), (avax_open * 1.0013, 50_000.0 / avax_open)],
        ),
        "DOT": (
            [(dot_open * 0.9999, 1000.0 / dot_open), (dot_open * 0.9987, 50_000.0 / dot_open)],
            [(dot_open * 1.0001, 1000.0 / dot_open), (dot_open * 1.0013, 50_000.0 / dot_open)],
        ),
    }

    state_dir = tmp_path / "sa_cap"
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg_prod,
        now_ms=t0,
        pairs=(("AVAX", "DOT"),),
        candle_closes={"AVAX": avax_hist, "DOT": dot_hist},
        live_marks={"AVAX": avax_open, "DOT": dot_open},
        l2_books=books_open,
    )
    assert "AVAX/DOT" in r0["state"]["positions"]
    pos = r0["state"]["positions"]["AVAX/DOT"]
    assert (pos["notional_a_usd"] + pos["notional_b_usd"]) <= 25_000.01
    assert pos["vol_scale"] <= 1.25

    # Adverse +1.55% move against Short AVAX / Long DOT trips stop_loss_bps(-155bps)
    avax_stop = avax_open * 1.0155
    books_stop = {
        "AVAX": (
            [(avax_stop * 0.9999, 1000.0 / avax_stop), (avax_stop * 0.9987, 50_000.0 / avax_stop)],
            [(avax_stop * 1.0001, 1000.0 / avax_stop), (avax_stop * 1.0013, 50_000.0 / avax_stop)],
        ),
        "DOT": books_open["DOT"],
    }
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg_prod,
        now_ms=t0 + 4 * 3_600_000,
        pairs=(("AVAX", "DOT"),),
        candle_closes={"AVAX": avax_hist[1:] + [avax_stop], "DOT": dot_hist},
        live_marks={"AVAX": avax_stop, "DOT": dot_open},
        l2_books=books_stop,
    )
    assert "AVAX/DOT" not in r1["state"]["positions"]
    close_tr = [t for t in r1["trades_this_tick"] if t["action"] == "CLOSE"][0]
    assert str(close_tr["reason"]).startswith("stop_loss_bps(")
    # Loss bounded well within -$250 instead of -$718!
    assert close_tr["final_net_pnl_usd"] > -250.0
    assert close_tr["round_trip_cost_usd"] < 20.0
