"""Black-box acceptance & regression tests for R3 Domain B (B-A1..B-A7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_onchain_event_alpha as oa


def _hl_quote(coin: str, mark_px: float, apr_pct: float = 40.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex="hyperliquid",
        coin=coin,
        raw_symbol=coin,
        mark_px=mark_px,
        funding_rate_h=apr_pct / 100.0 / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr_pct,
        day_vol_usd=50_000_000.0,
        oi_usd=20_000_000.0,
        spread_bps=2.0,
        oracle_px=mark_px,
    )


def _cex_quote(venue: str, coin: str, mark_px: float, apr_pct: float = 0.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=f"{coin}USDT",
        mark_px=mark_px,
        funding_rate_h=apr_pct / 100.0 / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr_pct,
        day_vol_usd=80_000_000.0,
        oi_usd=30_000_000.0,
        spread_bps=2.0,
        oracle_px=mark_px,
        funding_interval_h=8.0,
    )


def test_b_a1_cex_dex_basis_stop_guard_normalizes_usdt_and_guards_zero_mark(tmp_path: Path) -> None:
    """B-A1: basis_stop_guard normalizes cq.mark_px USDT->USDC and skips non-positive marks."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    state_dir = tmp_path / "cdx_ba1"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Suppose 1 USDC = 1.02 USDT (usdt_per_usdc = 1.02) -> 102 USDT = 100 USDC.
    # At entry, HL mark = 100.0 USDC, CEX raw mark = 102.0 USDT (= 100.0 USDC), so entry_signed_spread_bps = 0.0.
    # If basis_stop_guard forgot USDT->USDC normalization, (100 - 102)/102 * 1e4 = -196 bps <= -15 bps -> FALSE basis_stop_guard!
    # With proper normalization, live_signed_spread_bps == 0.0 -> NO false basis_stop_guard exit!
    seed_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 92_000.0,
        "margin_locked_usd": 8_000.0,
        "last_tick_ms": t0,
        "positions": {
            "ZETA": {
                "coin": "ZETA",
                "cex_venue": "binance",
                "cex_raw_symbol": "ZETAUSDT",
                "hl_sign": 1.0,  # Long HL / Short Binance
                "hl_notional_usd": 8_000.0,
                "cex_notional_usd": 8_000.0,
                "margin_locked_usd": 8_000.0,
                "hl_margin_usd": 4_000.0,
                "cex_margin_usd": 4_000.0,
                "entry_hl_mark_px": 100.0,
                "entry_cex_mark_px": 100.0,
                "last_hl_px": 100.0,
                "last_cex_px": 100.0,
                "entry_signed_spread_bps": 0.0,
                "basis_stop_guard_bps": -15.0,
                "entry_spread_apr_pct": 40.0,
                "live_spread_apr_pct": 40.0,
                "ewma_spread_apr_pct": 40.0,
                "opened_ms": t0 - 3_600_000,
                "last_accrual_ms": t0,
                "hours_held": 1.0,
                "cum_funding_usd": 5.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_cost_usd": 2.0,
            }
        },
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

    cfg = cdx.CexDexPaperConfig(
        idle_cash_lending_apr_pct=0.0,
        max_tick_nav_jump_pct=50.0,
        exit_apr_pct=-50.0,
        ewma_exit_apr_pct=-50.0,
        hard_flip_apr_pct=-100.0,
    )
    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        hl_quotes={"ZETA": _hl_quote("ZETA", 100.0, apr_pct=-40.0)},
        cex_quotes_by_venue={"binance": {"ZETA": _cex_quote("binance", "ZETA", 102.0, apr_pct=0.0)}},
        usdt_usdc_fx=1.02,
        exit_only=True,
    )
    assert "ZETA" in res["state"]["positions"]

    # Also verify non-positive hl_q.mark_px (0.0) never crashes or triggers basis_stop_guard
    res_zero = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1 + 3_600_000,
        hl_quotes={"ZETA": _hl_quote("ZETA", 0.0, apr_pct=-40.0)},
        cex_quotes_by_venue={"binance": {"ZETA": _cex_quote("binance", "ZETA", 102.0, apr_pct=0.0)}},
        usdt_usdc_fx=1.02,
        exit_only=True,
    )
    assert "ZETA" in res_zero["state"]["positions"]


def test_b_a2_cex_dex_dynamic_slip_fallback_resets_concave_slice_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-A2: dynamic-slippage fallback resets concave_slice_count=1 and concave_exec_sec=0.0."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    state_dir = tmp_path / "cdx_ba2"

    # Pre-seed persistence streak >= min_persistence_ticks so entry fires on this tick
    state_dir.mkdir(parents=True, exist_ok=True)
    seed_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 100_000.0,
        "margin_locked_usd": 0.0,
        "last_tick_ms": t0,
        "positions": {},
        "streaks": {"ETH@binance": {"count": 3, "last_ms": t0 - 4 * 3_600_000}},
        "ewma_by_pair": {"ETH@binance": {"val": 180.0, "last_ms": t0, "samples": 4}},
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

    # Book fetcher: accepts (venue, coin) or (venue, raw_sym, coin).
    # Wide BBO (4.5 bps half-spread per leg -> 9.0 bps L2 slip at ANY clip size) exceeds max_l2_slip_bps (4.0)
    # so concave slicing & adaptive sizing cannot pass <= 4.0 bps, leaving concave_slice_count=4 (from child_clip_usd=2000),
    # and dynamic-slippage fallback (<= 16.0 bps) MUST reset concave_slice_count=1 and concave_exec_sec=0.0.
    def _book_fetcher(*_args: Any) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        bids = [(99.955, 300.0)]
        asks = [(100.045, 300.0)]
        return bids, asks

    cfg = cdx.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        child_clip_usd=2_000.0,
        enable_concave_child_slicing=True,
        enable_dynamic_slip_payback_gate=True,
        enable_adaptive_clip_sizing=True,
        min_adaptive_clip_usd=2_000.0,
        max_l2_slip_bps=4.0,
        max_dynamic_l2_slip_bps=16.0,
        use_passive_alo=False,
        use_hl_maker_fee=False,
        use_maker_fees=False,
        entry_mode="taker",
        entry_apr_pct=22.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        require_funding_interval_match_on_squeeze=False,
        idle_cash_lending_apr_pct=0.0,
        enabled_cex_venues=("binance",),
    )

    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        hl_quotes={"ETH": _hl_quote("ETH", 100.0, apr_pct=400.0)},
        cex_quotes_by_venue={"binance": {"ETH": _cex_quote("binance", "ETH", 100.0, apr_pct=0.0)}},
        book_fetcher=_book_fetcher,
    )
    pos = res["state"]["positions"].get("ETH")
    assert pos is not None
    assert pos["concave_slice_count"] == 1
    assert pos["concave_exec_sec"] == pytest.approx(0.0)


def test_b_a3_cex_venue_cap_rebalance_uses_taker_fee_updates_cost_and_timeline(tmp_path: Path) -> None:
    """B-A3: cex_venue_cap_rebalance uses taker exit fee, updates cum_cost_usd, finalizes timeline & parquet."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    state_dir = tmp_path / "cdx_ba3"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Single CEX venue cap = 25% of $100k = $25k. Put two Binance positions totaling $32k cex_margin_usd (> $25k).
    # One with lower live APR ("ADA") will be force-closed by cex_venue_cap_rebalance.
    seed_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 36_000.0,
        "margin_locked_usd": 64_000.0,
        "last_tick_ms": t0,
        "closed_pairs_count": 0,
        "positions": {
            "ADA": {
                "coin": "ADA",
                "cex_venue": "binance",
                "cex_raw_symbol": "ADAUSDT",
                "hl_sign": -1.0,
                "hl_notional_usd": 32_000.0,
                "cex_notional_usd": 32_000.0,
                "margin_locked_usd": 32_000.0,
                "hl_margin_usd": 16_000.0,
                "cex_margin_usd": 16_000.0,
                "entry_hl_mark_px": 1.0,
                "entry_cex_mark_px": 1.0,
                "last_hl_px": 1.0,
                "last_cex_px": 1.0,
                "entry_spread_apr_pct": 30.0,
                "live_spread_apr_pct": 25.0,
                "ewma_spread_apr_pct": 25.0,
                "opened_ms": t0 - 5 * 3_600_000,
                "last_accrual_ms": t0,
                "hours_held": 5.0,
                "cum_funding_usd": 50.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_cost_usd": 10.0,
                "mae_bps": -5.0,
                "mfe_bps": 20.0,
                "timeline_snapshots": [{"ts_ms": t0 - 5 * 3_600_000, "px_long": 1.0, "px_short": 1.0, "event": "open"}],
            },
            "SOL": {
                "coin": "SOL",
                "cex_venue": "binance",
                "cex_raw_symbol": "SOLUSDT",
                "hl_sign": -1.0,
                "hl_notional_usd": 32_000.0,
                "cex_notional_usd": 32_000.0,
                "margin_locked_usd": 32_000.0,
                "hl_margin_usd": 16_000.0,
                "cex_margin_usd": 16_000.0,
                "entry_hl_mark_px": 100.0,
                "entry_cex_mark_px": 100.0,
                "last_hl_px": 100.0,
                "last_cex_px": 100.0,
                "entry_spread_apr_pct": 60.0,
                "live_spread_apr_pct": 60.0,
                "ewma_spread_apr_pct": 60.0,
                "opened_ms": t0 - 5 * 3_600_000,
                "last_accrual_ms": t0,
                "hours_held": 5.0,
                "cum_funding_usd": 80.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_cost_usd": 10.0,
                "timeline_snapshots": [{"ts_ms": t0 - 5 * 3_600_000, "px_long": 100.0, "px_short": 100.0, "event": "open"}],
            },
        },
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

    cfg = cdx.CexDexPaperConfig(
        max_single_cex_venue_share=0.25,
        hl_taker_fee_bps=4.5,
        cex_taker_fee_bps=5.0,
        rebalance_drag_bps=1.0,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        idle_cash_lending_apr_pct=0.0,
        max_tick_nav_jump_pct=50.0,
    )
    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        hl_quotes={
            "ADA": _hl_quote("ADA", 1.0, apr_pct=25.0),
            "SOL": _hl_quote("SOL", 100.0, apr_pct=60.0),
        },
        cex_quotes_by_venue={
            "binance": {
                "ADA": _cex_quote("binance", "ADA", 1.0, apr_pct=0.0),
                "SOL": _cex_quote("binance", "SOL", 100.0, apr_pct=0.0),
            }
        },
        exit_only=True,
    )
    assert "ADA" not in res["state"]["positions"]
    assert "SOL" in res["state"]["positions"]

    cap_closes = [tr for tr in res["trades_this_tick"] if tr.get("reason") == "cex_venue_cap_rebalance"]
    assert len(cap_closes) == 1
    tr = cap_closes[0]
    expected_taker_bps = cfg.hl_taker_fee_bps + cfg.cex_taker_fee_bps + cfg.rebalance_drag_bps + 2.0
    expected_exit_cost = 32_000.0 * (expected_taker_bps / 1e4)
    assert tr["exit_fee_usd"] == pytest.approx(expected_exit_cost, abs=1e-2)
    assert tr["round_trip_cost_usd"] == pytest.approx(10.0 + expected_exit_cost, abs=1e-2)
    assert tr["funding_pnl_usd"] is not None
    assert tr["basis_pnl_usd"] is not None
    assert tr["final_net_pnl_usd"] == pytest.approx(
        tr["funding_pnl_usd"] + tr["basis_pnl_usd"] - tr["round_trip_cost_usd"], abs=2e-4
    )
    assert tr["execution_tif"] == "Ioc"
    assert tr["post_only_safe"] is False
    assert tr["mae_bps"] == pytest.approx(-5.0)
    assert tr["mfe_bps"] == pytest.approx(20.0)

    # Verify trades.parquet and trade_timelines.json updated
    pq = pd.read_parquet(state_dir / "trades.parquet")
    assert (pq["reason"] == "cex_venue_cap_rebalance").any()
    tl = json.loads((state_dir / "trade_timelines.json").read_text(encoding="utf-8"))
    assert len(tl.get("trades") or {}) == 1


def test_b_a4_and_b_a7_boros_pos_notional_stale_snapshot_and_ttm_decay(tmp_path: Path) -> None:
    """B-A4 & B-A7: Boros uses pos['notional_usd'] on exit, blocks stale_snapshot entries, and decays rem_days."""
    t0 = 1_700_000_000_000
    t1 = t0 + 12 * 3_600_000  # +12h (0.5 days)
    state_dir = tmp_path / "boros_ba4_ba7"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Seed two positions with DIFFERENT notionals ($2k vs $10k) and an old snapshot (stale > 6h).
    # First position expires/exits; second position is NOT the last accrual position!
    # Also verify stale_snapshot blocks new market "NEW_MKT" and frozen snapshot decays rem_days by 0.5d.
    seed_state = {
        "starting_capital_usd": 25_000.0,
        "equity_usd": 25_000.0,
        "free_cash_usd": 22_000.0,
        "margin_locked_usd": 3_000.0,
        "last_tick_ms": t0,
        "snapshot_observed_at_ms": t0,
        "closed_trades_count": 0,
        "positions": {
            "MKT_EXIT": {
                "market_id": "MKT_EXIT",
                "symbol": "ETH",
                "side": "long_yu",
                "notional_usd": 2_000.0,
                "collateral_posted_usd": 500.0,
                "margin_locked_usd": 500.0,
                "entry_fixed_apr_pct": 5.0,
                "last_floating_apr_pct": 5.0,
                "last_mark_apr_pct": 5.0,
                "days_to_maturity": 0.4,  # decays to 0.0 over 12h -> maturity settlement exit
                "entry_days_to_maturity": 10.0,
                "opened_ms": t0 - 24 * 3_600_000,
                "cum_funding_usd": 10.0,
                "cum_cost_usd": 1.0,
                "mtm_value_usd": 0.0,
                "collateral_symbol": "ETH",  # triggers _coin_margin_hedge_leg_bps > 0
            },
            "MKT_KEEP": {
                "market_id": "MKT_KEEP",
                "symbol": "BTC",
                "side": "long_yu",
                "notional_usd": 10_000.0,
                "collateral_posted_usd": 2_500.0,
                "margin_locked_usd": 2_500.0,
                "entry_fixed_apr_pct": 5.0,
                "last_floating_apr_pct": 12.0,
                "last_mark_apr_pct": 12.0,
                "days_to_maturity": 20.0,  # frozen snapshot must decay to 19.5d!
                "entry_days_to_maturity": 25.0,
                "opened_ms": t0 - 24 * 3_600_000,
                "cum_funding_usd": 20.0,
                "cum_cost_usd": 5.0,
                "mtm_value_usd": 0.0,
            },
        },
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

    # Stale snapshot observed 8h before t1 (> max_snapshot_age_hours=6.0)
    stale_snap = {
        "observed_at_ms": t1 - 8 * 3_600_000,
        "markets": [
            {
                "market_id": "MKT_EXIT",
                "symbol": "ETH",
                "underlying": "ETH",
                "venue": "hyperliquid",
                "floating_apr_pct": 5.0,
                "mark_apr_pct": 5.0,
                "fixed_apr_pct": 5.0,
                "days_to_maturity": 5.0,  # frozen/stale TTM in snapshot should be ignored!
                "collateral_symbol": "ETH",
            },
            {
                "market_id": "MKT_KEEP",
                "symbol": "BTC",
                "underlying": "BTC",
                "venue": "hyperliquid",
                "floating_apr_pct": 12.0,
                "mark_apr_pct": 12.0,
                "fixed_apr_pct": 5.0,
                "days_to_maturity": 20.0,  # stale snapshot still reports 20.0!
                "collateral_symbol": "USDT0",
            },
            {
                "market_id": "NEW_MKT",
                "symbol": "SOL",
                "underlying": "SOL",
                "venue": "hyperliquid",
                "floating_apr_pct": 40.0,
                "mark_apr_pct": 10.0,
                "fixed_apr_pct": 10.0,
                "days_to_maturity": 30.0,
                "collateral_symbol": "USDT0",
                "oi_usd": 10_000_000.0,
            },
        ],
    }

    cfg = bp.BorosPaperConfig(
        max_snapshot_age_hours=6.0,
        enable_idle_cash_sweep=False,
        max_tick_nav_jump_pct=50.0,
    )
    res = bp.run_boros_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        snapshot=stale_snap,
    )

    st = res["state"]
    # B-A7: stale_snapshot blocked NEW_MKT
    assert "NEW_MKT" not in st["positions"]
    assert st["gate_rejections"].get("timing_gate", 0) >= 1 or any(
        r.get("reason_raw") == "stale_snapshot" for r in (st.get("recent_gate_rejections") or [])
    )
    # B-A7: MKT_KEEP's days_to_maturity decayed from 20.0 to 19.5 despite frozen snapshot reporting 20.0
    assert st["positions"]["MKT_KEEP"]["days_to_maturity"] == pytest.approx(19.5, abs=1e-3)

    # B-A4: MKT_EXIT closed with exit cost computed on its own pos["notional_usd"] (2_000), NOT MKT_KEEP's (10_000)!
    assert "MKT_EXIT" not in st["positions"]
    closed_rows = [tr for tr in res["trades"] if tr["market_id"] == "MKT_EXIT" and tr["action"] == "CLOSE"]
    assert len(closed_rows) == 1
    exit_cost = float(closed_rows[0]["cost_usd"])
    # 2000 * 4.5 bps = $0.90 (if leaked 10_000 notional were used, would be $4.50!)
    assert exit_cost < 2.0


def test_b_a5_load_h2_liq_wall_biases_selects_matching_directional_wall(tmp_path: Path) -> None:
    """B-A5: load_h2_liq_wall_biases selects directional wall matching cascade_bias."""
    now_ms = 1_700_000_000_000
    snap_dir = tmp_path / "hl_onchain_events"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap = {
        "observed_at_ms": now_ms - 60_000,
        "h2_events": [
            # Downside cascade, but long wall is 8.73% (> max_wall_pct=8.0) while nearby short wall is 1.38%.
            # Must NOT emit -0.8275 from short wall!
            {
                "coin": "BTC",
                "cascade_bias": "downside_cascade",
                "nearest_short_dist_pct": 1.38,
                "nearest_long_dist_pct": 8.73,
                "nearest_wall_pct": 1.38,
            },
            # Valid downside cascade with long wall at 2.0% -> -(1 - 2/8) = -0.75
            {
                "coin": "ETH",
                "cascade_bias": "downside_cascade",
                "long_wall_pct": 2.0,
                "short_wall_pct": 7.5,
            },
            # Valid upside squeeze with short wall at 4.0% -> +(1 - 4/8) = +0.50
            {
                "coin": "SOL",
                "cascade_bias": "upside_squeeze",
                "long_wall_pct": 9.0,
                "short_wall_pct": 4.0,
            },
        ],
    }
    (snap_dir / "latest_snapshot.json").write_text(json.dumps(snap), encoding="utf-8")

    biases = oa.load_h2_liq_wall_biases(tmp_path, max_wall_pct=8.0, now_ms=now_ms)
    assert "BTC" not in biases
    assert biases["ETH"] == pytest.approx(-0.75, abs=1e-4)
    assert biases["SOL"] == pytest.approx(0.50, abs=1e-4)


def test_b_a6_micro_alpha_enforces_shared_max_slots_and_min_free_cash_share(tmp_path: Path) -> None:
    """B-A6: micro_alpha enforces shared len(settlement_positions)+len(positions) < max_slots and min_free_cash_share."""
    t0 = 1_700_000_000_000
    # Align t0 to :59:20 UTC before a :00 settlement
    hour_ms = 3_600_000
    settle_ms = ((t0 // hour_ms) + 1) * hour_ms
    ts_entry = settle_ms - 40_000

    # Test 1: Shared max_slots=2 with 1 resting H2 bounce position already open -> only 1 settlement can open!
    state_dir_slots = tmp_path / "micro_slots"
    state_dir_slots.mkdir(parents=True, exist_ok=True)
    seed_slots = {
        "starting_capital_usd": 25_000.0,
        "equity_usd": 25_000.0,
        "free_cash_usd": 24_000.0,
        "margin_locked_usd": 1_000.0,
        "last_tick_ms": ts_entry - 3_600_000,
        "positions": {
            "HYPE": {
                "coin": "HYPE",
                "sleeve": "h2_bounce",
                "status": "resting_alo",
                "side": "long",
                "notional_usd": 4_000.0,
                "margin_locked_usd": 1_000.0,
                "opened_ms": ts_entry - 3_600_000,
                "hours_held": 1.0,
                "limit_px": 19.0,
                "tp_px": 21.0,
                "sl_px": 18.0,
            }
        },
        "settlement_positions": {},
    }
    (state_dir_slots / "state.json").write_text(json.dumps(seed_slots), encoding="utf-8")

    snap = {
        "observed_at_ms": ts_entry,
        "funding_micro": [
            {
                "coin": "BTC",
                "receiver_side": "short",
                "mark_px": 100_000.0,
                "open_interest_usd": 500_000_000.0,
                "funding_hourly_bps": 5.0,
                "net_capture_5m_bps": 25.0,
                "net_capture_1m_bps": 25.0,
                "bbo_spread_bps": 2.0,
                "residual_vol_18m_bps": 20.0,
                "snr": 1.5,
            },
            {
                "coin": "ETH",
                "receiver_side": "short",
                "mark_px": 3_000.0,
                "open_interest_usd": 300_000_000.0,
                "funding_hourly_bps": 4.0,
                "net_capture_5m_bps": 20.0,
                "net_capture_1m_bps": 20.0,
                "bbo_spread_bps": 2.0,
                "residual_vol_18m_bps": 20.0,
                "snr": 1.4,
            },
        ],
        "clusters": [
            # Include HYPE cluster so resting_alo isn't cancelled, plus SOL candidate that should be blocked by shared max_slots=2
            {
                "coin": "HYPE",
                "mark_px": 20.0,
                "long_liq_0_2_usd": 40_000_000.0,
                "long_liq_2_5_usd": 0.0,
                "short_liq_0_2_usd": 1_000_000.0,
                "short_liq_2_5_usd": 0.0,
                "nearest_long_dist_pct": 1.5,
                "nearest_short_dist_pct": 5.0,
            },
            {
                "coin": "SOL",
                "mark_px": 150.0,
                "long_liq_0_2_usd": 35_000_000.0,
                "long_liq_2_5_usd": 0.0,
                "short_liq_0_2_usd": 1_000_000.0,
                "short_liq_2_5_usd": 0.0,
                "nearest_long_dist_pct": 1.5,
                "nearest_short_dist_pct": 5.0,
            },
        ],
    }

    cfg = ma.MicroAlphaPaperConfig(
        max_slots=2,
        settlement_slot_notional_usd=4_000.0,
        bounce_slot_notional_usd=3_500.0,
        settlement_margin_ratio=0.25,
        bounce_margin_ratio=0.25,
        min_free_cash_share=0.05,
        use_live_reserve_benchmark=False,
        reserve_sweep_enabled=False,
        enable_adaptive_l2_clip=False,
    )
    res_slots = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir_slots,
        cfg=cfg,
        now_ms=ts_entry,
        snapshot=snap,
        live_marks={"BTC": 100_000.0, "ETH": 3_000.0, "HYPE": 20.0, "SOL": 150.0},
    )
    st_s = res_slots["state"]
    assert len(st_s["settlement_positions"]) + len(st_s["positions"]) <= 2
    assert len(st_s["settlement_positions"]) == 1
    assert "SOL" not in st_s["positions"]

    # Test 2: min_free_cash_share blocks new H2 bounce and settlement entries when free cash is near floor
    state_dir_cash = tmp_path / "micro_cash"
    state_dir_cash.mkdir(parents=True, exist_ok=True)
    seed_cash = {
        "starting_capital_usd": 10_000.0,
        "equity_usd": 10_000.0,
        "free_cash_usd": 600.0,  # min_free_cash = 5% of 10k = 500 -> adding $1000 margin breaches 500!
        "margin_locked_usd": 9_400.0,
        "last_tick_ms": ts_entry - 3_600_000,
        "positions": {
            "ADA": {
                "coin": "ADA",
                "sleeve": "h2_bounce",
                "status": "resting_alo",
                "side": "long",
                "notional_usd": 37_600.0,
                "margin_locked_usd": 9_400.0,
                "opened_ms": ts_entry - 3_600_000,
                "hours_held": 1.0,
                "limit_px": 0.9,
                "tp_px": 1.1,
                "sl_px": 0.8,
            }
        },
        "settlement_positions": {},
    }
    (state_dir_cash / "state.json").write_text(json.dumps(seed_cash), encoding="utf-8")
    res_cash = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir_cash,
        cfg=ma.MicroAlphaPaperConfig(
            starting_capital_usd=10_000.0,
            max_slots=6,
            settlement_slot_notional_usd=4_000.0,
            bounce_slot_notional_usd=4_000.0,
            settlement_margin_ratio=0.25,
            bounce_margin_ratio=0.25,
            min_free_cash_share=0.05,
            use_live_reserve_benchmark=False,
            reserve_sweep_enabled=False,
            enable_adaptive_l2_clip=False,
        ),
        now_ms=ts_entry,
        snapshot=snap,
        live_marks={"BTC": 100_000.0, "ETH": 3_000.0, "HYPE": 20.0, "SOL": 150.0, "ADA": 1.0},
    )
    assert res_cash["state"]["settlement_positions"] == {}
    assert res_cash["state"]["gate_rejections"].get("margin_cap", 0) >= 1
