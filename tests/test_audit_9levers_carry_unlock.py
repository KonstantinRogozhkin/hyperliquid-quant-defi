"""Regression tests for 9-Levers Carry Sleeves Unlock (Lever 5 + Lever 2 Cash Buffer)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

import hl_quant.hl_cex_dex_paper as cxd
import hl_quant.hl_cross_dex_paper as xdp
import hl_quant.hl_hip3_builder_arb as hip3
import hl_quant.hl_hip3_paper as hp
from hl_quant import cross_dex_scanner as cds


def _deep_book(mid: float, depth_qty: float = 5_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    return (
        [(round(mid * 0.9999, 6), depth_qty)],
        [(round(mid * 1.0001, 6), depth_qty)],
    )


def _thin_book(mid: float, top_notional: float = 2_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Top level holds `top_notional` at ~1 bp; deeper level is 25 bps away (fails L2 slip at $5k-$8k, passes at <=$2k)."""
    q1 = top_notional / mid
    q2 = 50_000.0 / mid
    return (
        [(round(mid * 0.9999, 6), q1), (round(mid * 0.9975, 6), q2)],
        [(round(mid * 1.0001, 6), q1), (round(mid * 1.0025, 6), q2)],
    )


def _cex_q(
    dex: str,
    coin: str,
    mark_px: float,
    apr_pct: float,
    *,
    raw_sym: str | None = None,
    interval_h: float = 1.0,
    next_ms: int = 0,
    oi_usd: float = 20_000_000.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw_sym or coin,
        mark_px=mark_px,
        funding_rate_h=apr_pct / 100.0 / 8760.0,
        funding_apr_pct=apr_pct,
        day_vol_usd=20_000_000.0,
        oi_usd=oi_usd,
        spread_bps=2.0,
        funding_interval_h=interval_h,
        next_funding_ms=next_ms,
        oracle_px=mark_px,
    )


def _hip3_mkt(
    dex: str,
    base: str,
    mark_px: float,
    apr_pct: float,
    *,
    oi_usd: float = 5_000_000.0,
    oracle_px: float | None = None,
    only_isolated: bool = False,
) -> hip3.Hip3BuilderMarket:
    ora = mark_px if oracle_px is None else oracle_px
    basis_bps = (mark_px - ora) / ora * 1e4 if ora > 0 else 0.0
    return hip3.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex,
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark_px,
        oracle_px=ora,
        basis_vs_oracle_bps=basis_bps,
        funding_rate_h=apr_pct / 100.0 / 8760.0,
        funding_apr_pct=apr_pct,
        day_vol_usd=5_000_000.0,
        oi_usd=oi_usd,
        only_isolated=only_isolated,
        max_leverage=5,
        growth_mode=True,
    )


def test_lever5_adaptive_clip_slicing_and_maker_alo_cex_and_cross_dex(tmp_path: Path) -> None:
    """Thin books failing $5k-$8k L2 slip unlock via $1.5k-$2.5k adaptive child clips; Maker ALO preserves LVR & 25% venue cap."""
    t0 = 1_796_400_000_000
    # 1. CEX x DEX: $8k slot fails L2 slip on _thin_book(top=$2k), adaptive slicing steps down to $2k
    cfg_cx = cxd.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        maker_subslot_lvr_bps=0.5,
        enable_maker_first_legging=False,
        enable_concave_child_slicing=False,
        max_payback_hours=72.0,
        use_maker_fees=True,
        min_adaptive_clip_usd=1_500.0,
    )
    assert cfg_cx.entry_mode == "maker_alo"
    assert cfg_cx.use_alo_maker_active is True
    assert cfg_cx.one_way_hl_bps == pytest.approx(2.0)  # 1.5 maker + 0.5 LVR preserved
    assert cfg_cx.max_single_cex_venue_share <= 0.25

    res_cx = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx",
        cfg=cfg_cx,
        now_ms=t0,
        hl_quotes={"SOL": _cex_q("hyperliquid", "SOL", 100.0, 60.0)},
        cex_quotes_by_venue={"okx": {"SOL": _cex_q("okx", "SOL", 100.0, 0.0, raw_sym="SOL-USDT-SWAP")}},
        book_fetcher=lambda _v, _s, _c="": _thin_book(100.0, top_notional=2_000.0),
    )
    pos_cx = res_cx["state"]["positions"]["SOL"]
    assert 1_500.0 <= pos_cx["leg_notional_usd"] <= 2_500.0
    assert pos_cx["execution_tif"] == "Alo"

    # Taker entry_mode disables ALO
    cfg_cx_taker = cxd.CexDexPaperConfig(entry_mode="taker")
    assert cfg_cx_taker.use_alo_maker_active is False

    # 2. Cross-DEX: $5k slot fails L2 slip on _thin_book(top=$2k), adaptive slicing steps down to $2k with 3-4 bps RT Maker ALO
    cfg_xd = xdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        maker_subslot_lvr_bps=0.5,
        extended_maker_fee_bps=0.0,
        enable_maker_first_legging=False,
        enable_concave_child_slicing=False,
        max_breakeven_hours=72.0,
    )
    assert cfg_xd.entry_mode == "maker_alo"
    assert cfg_xd.eff_hl_fee_bps == pytest.approx(2.0)  # 1.5 + 0.5 LVR -> 4.0 bps RT

    with httpx.Client() as client:
        res_xd = xdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "xd",
            cfg=cfg_xd,
            now_ms=t0,
            hl_quotes={"SOL": _cex_q("hyperliquid", "SOL", 100.0, 60.0)},
            lighter_quotes={"SOL": _cex_q("lighter", "SOL", 100.0, 0.0)},
            book_fetcher=lambda _d, _s: _thin_book(100.0, top_notional=2_000.0),
        )
    pos_xd = res_xd["state"]["positions"]["SOL"]
    assert 1_500.0 <= pos_xd["leg_notional_usd"] <= 2_500.0
    assert pos_xd["execution_tif"] == "Alo"


def test_lever5_calendar_normalized_squeeze_and_basis_stop_guard(tmp_path: Path) -> None:
    """Post-CEX-settlement aligned 8h squeeze enters at <=$2k clip with basis_stop_guard, and exits if basis breaches guard."""
    t0 = 1_796_400_000_000
    # 8h CEX contract, 1h elapsed since last settlement -> next_funding_ms = t0 + 7h
    next_8h_ms = t0 + 7 * 3_600_000
    cfg = cxd.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        require_funding_interval_match_on_squeeze=True,
        squeeze_funding_apr_threshold=-200.0,
        allow_calendar_normalized_squeeze=True,
        squeeze_mismatch_clip_usd=2_000.0,
        squeeze_basis_stop_guard_bps=-15.0,
        max_payback_hours=60.0,
    )
    res_open = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_cal",
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"BERA": _cex_q("hyperliquid", "BERA", 100.0, -250.0)},
        cex_quotes_by_venue={
            "okx": {"BERA": _cex_q("okx", "BERA", 100.0, 0.0, raw_sym="BERA-USDT-SWAP", interval_h=8.0, next_ms=next_8h_ms)}
        },
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert "BERA" in res_open["state"]["positions"]
    pos = res_open["state"]["positions"]["BERA"]
    assert pos["leg_notional_usd"] <= 2_000.0
    assert pos["interval_mismatch_aligned"] is True
    assert pos["basis_stop_guard_bps"] == pytest.approx(-15.0)

    # Basis drops to -20 bps (long HL drops to 99.80 vs CEX 100.00 -> breaches -15 bps stop guard) -> immediate basis_stop_guard exit
    res_stop = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_cal",
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        hl_quotes={"BERA": _cex_q("hyperliquid", "BERA", 99.80, -250.0)},
        cex_quotes_by_venue={
            "okx": {"BERA": _cex_q("okx", "BERA", 100.00, 0.0, raw_sym="BERA-USDT-SWAP", interval_h=8.0, next_ms=next_8h_ms - 3_600_000)}
        },
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert "BERA" not in res_stop["state"]["positions"]
    assert res_stop["state"]["closed_pairs_count"] == 1
    import pandas as pd
    trades_df = pd.read_parquet(tmp_path / "cx_cal" / "trades.parquet")
    assert trades_df.iloc[-1]["reason"] == "basis_stop_guard"


def test_lever5_ewma_exits_min_hold_until_payback_and_hard_overrides(tmp_path: Path) -> None:
    """Soft exits require 12-24h EWMA + payback_achieved; hard inversion < -25% APR and oracle div > 35 bps override."""
    t0 = 1_796_400_000_000
    # 1. Cross-DEX: pre-payback soft decay blocked at 14h, hard inversion (-30% <= -25%) exits
    cfg_xd = xdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        hard_flip_confirm_ticks=1,
        exit_confirm_ticks=1,
        max_breakeven_hours=100.0,
        hard_flip_apr_pct=-25.0,
        payback_bleed_exit_cost_ratio=2.0,
    )
    assert cfg_xd.min_hold_hours_before_soft_exit >= 12.0
    assert cfg_xd.exit_ewma_half_life_hours >= 12.0
    assert cfg_xd.hard_flip_apr_pct == pytest.approx(-25.0)

    with httpx.Client() as client:
        r1 = xdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "xd_exit",
            cfg=cfg_xd,
            now_ms=t0,
            hl_quotes={"ARB": _cex_q("hyperliquid", "ARB", 1.0, 25.0)},
            lighter_quotes={"ARB": _cex_q("lighter", "ARB", 1.0, 0.0)},
            book_fetcher=lambda _d, _s: _deep_book(1.0),
        )
        assert "ARB" in r1["state"]["positions"]

        # +14h: spread decays to -10% (soft negative, > -25% hard flip), payback_achieved=False -> MUST hold!
        r2 = xdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "xd_exit",
            cfg=cfg_xd,
            now_ms=t0 + 14 * 3_600_000,
            hl_quotes={"ARB": _cex_q("hyperliquid", "ARB", 1.0, -10.0)},
            lighter_quotes={"ARB": _cex_q("lighter", "ARB", 1.0, 0.0)},
            book_fetcher=lambda _d, _s: _deep_book(1.0),
        )
        assert "ARB" in r2["state"]["positions"]
        assert r2["state"]["positions"]["ARB"]["payback_achieved"] is False

        # +18h: hard inversion -30% (< -25% APR) -> MUST exit!
        r3 = xdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "xd_exit",
            cfg=cfg_xd,
            now_ms=t0 + 18 * 3_600_000,
            hl_quotes={"ARB": _cex_q("hyperliquid", "ARB", 1.0, -30.0)},
            lighter_quotes={"ARB": _cex_q("lighter", "ARB", 1.0, 0.0)},
            book_fetcher=lambda _d, _s: _deep_book(1.0),
        )
        assert "ARB" not in r3["state"]["positions"]
        assert "hard_flip" in r3["trades"][0]["exit_reason"]

    # 2. HIP-3: emergency oracle divergence > 35 bps exits pre-payback
    cfg_hp = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        block_off_hours_entries=False,
        oracle_div_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
        hard_flip_apr_pct=-25.0,
    )
    assert cfg_hp.min_hold_hours_before_soft_exit >= 12.0
    assert cfg_hp.exit_ewma_half_life_hours >= 12.0
    assert cfg_hp.hard_flip_apr_pct == pytest.approx(-25.0)
    assert cfg_hp.exit_oracle_div_bps == pytest.approx(35.0)

    mkts_open = [
        _hip3_mkt("io", "NVDA", 100.0, 40.0),
        _hip3_mkt("xyz", "NVDA", 100.0, 5.0),
    ]
    h1 = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hp_exit",
        cfg=cfg_hp,
        now_ms=t0,
        markets=mkts_open,
        book_fetcher=lambda _s: _deep_book(100.0),
    )
    assert "NVDA" in h1["state"]["positions"]

    # +1h: oracle divergence jumps to 40 bps (> 35 bps) -> emergency exit!
    mkts_ora = [
        _hip3_mkt("io", "NVDA", 100.0, 40.0, oracle_px=100.40),
        _hip3_mkt("xyz", "NVDA", 100.0, 5.0, oracle_px=100.00),
    ]
    h2 = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hp_exit",
        cfg=cfg_hp,
        now_ms=t0 + 3_600_000,
        markets=mkts_ora,
        book_fetcher=lambda _s: _deep_book(100.0),
    )
    assert "NVDA" not in h2["state"]["positions"]
    assert h2["trades"][0]["exit_reason"] == "oracle_divergence"


def test_lever5_hip3_dynamic_oi_sizing_and_guards(tmp_path: Path) -> None:
    """HIP-3 replaces static $250k OI floor with notional = min(max_clip, 0.025 * min(short_oi, long_oi)), preserving guards."""
    t0 = 1_796_400_000_000
    cfg = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        block_off_hours_entries=False,
        max_leg_oi_share=0.025,
        max_l2_slip_bps=5.0,
    )
    assert cfg.min_leg_oi_usd == 0.0
    assert cfg.max_leg_oi_share == pytest.approx(0.025)
    assert cfg.max_oracle_div_bps <= 15.0
    assert cfg.max_l2_slip_bps <= 5.0

    mkts = [
        # SMALL: $100k OI (<$250k old floor) -> 0.025 * 100k = $2,500 notional
        _hip3_mkt("io", "NVDA", 100.0, 45.0, oi_usd=100_000.0),
        _hip3_mkt("xyz", "NVDA", 100.0, 5.0, oi_usd=500_000.0),
        # TINY: $10k OI -> 0.025 * 10k = $250 < $500 min_oi_scaled_notional_usd -> blocked!
        _hip3_mkt("io", "AAPL", 100.0, 45.0, oi_usd=10_000.0),
        _hip3_mkt("xyz", "AAPL", 100.0, 5.0, oi_usd=500_000.0),
        # BADORA: oracle_divergence = 18 bps > 15 bps -> blocked!
        _hip3_mkt("io", "MSFT", 100.0, 45.0, oi_usd=1_000_000.0, oracle_px=100.18),
        _hip3_mkt("xyz", "MSFT", 100.0, 5.0, oi_usd=1_000_000.0, oracle_px=100.00),
    ]
    res = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hp_oi",
        cfg=cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=lambda _s: _deep_book(100.0),
    )
    pos = res["state"]["positions"]
    assert "NVDA" in pos
    assert pos["NVDA"]["leg_notional_usd"] == pytest.approx(2_500.0)
    assert pos["NVDA"]["margin_locked_usd"] == pytest.approx(2_500.0)  # independent_dex_margin=True (2 * 2500 / 2.0)
    assert "AAPL" not in pos
    assert "MSFT" not in pos


def test_lever2_cash_buffer_swept_to_0_5_to_1_pct(tmp_path: Path) -> None:
    """Default 0%-cash buffer in CEXxDEX and HIP-3 is 0.5-1% (0.0075), sweeping ~99.25% of free cash to reserve."""
    t0 = 1_796_400_000_000
    cfg_cx = cxd.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=4_000.0,
        per_leg_leverage=2.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        max_payback_hours=72.0,
        idle_cash_lending_apr_pct=8.0,
        min_cash_buffer_share=0.0075,
    )
    cfg_hp = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=4_000.0,
        per_leg_leverage=2.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        block_off_hours_entries=False,
        idle_cash_lending_apr_pct=8.0,
        margin_buffer_share=0.0075,
    )

    assert 0.005 <= cfg_cx.min_cash_buffer_share <= 0.01
    assert 0.005 <= cfg_hp.margin_buffer_share <= 0.01

    res_cx = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_buf",
        cfg=cfg_cx,
        now_ms=t0,
        hl_quotes={"BTC": _cex_q("hyperliquid", "BTC", 100.0, 100.0)},
        cex_quotes_by_venue={"okx": {"BTC": _cex_q("okx", "BTC", 100.0, 0.0, raw_sym="BTC-USDT-SWAP")}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert "BTC" in res_cx["state"]["positions"]
    assert res_cx["state"]["free_cash_usd"] <= res_cx["state"]["equity_usd"] * 0.01 + 1.0
    assert res_cx["state"]["swept_treasury_usd"] > 90_000.0

    res_hp = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hp_buf",
        cfg=cfg_hp,
        now_ms=t0,
        markets=[_hip3_mkt("io", "NVDA", 100.0, 45.0), _hip3_mkt("xyz", "NVDA", 100.0, 5.0)],
        book_fetcher=lambda _s: _deep_book(100.0),
    )
    assert "NVDA" in res_hp["state"]["positions"]
    assert res_hp["state"]["free_cash_usd"] <= res_hp["state"]["equity_usd"] * 0.01 + 1.0
    assert res_hp["state"]["swept_treasury_usd"] > 40_000.0


def test_lever5_basis_stop_guard_measures_relative_to_entry_basis(tmp_path: Path) -> None:
    """Short-HL entry with +20 bps favorable basis must NOT trip -15 bps stop when prices stay unchanged."""
    t0 = 1_796_400_000_000
    next_8h_ms = t0 + 7 * 3_600_000
    cfg = cxd.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=4_000.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        allow_calendar_normalized_squeeze=True,
        squeeze_mismatch_clip_usd=2_000.0,
        squeeze_post_cex_align_hours=2.0,
        squeeze_basis_stop_guard_bps=-15.0,
        max_payback_hours=72.0,
    )
    # Long HL at 99.80 vs CEX at 100.00 (-250% HL funding squeeze) -> favorable +20 bps entry basis (hl_sign = +1 -> signed_spread = -20 bps)
    res_open = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_rel",
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"BERA": _cex_q("hyperliquid", "BERA", 99.80, -250.0)},
        cex_quotes_by_venue={
            "okx": {"BERA": _cex_q("okx", "BERA", 100.00, 0.0, raw_sym="BERA-USDT-SWAP", interval_h=8.0, next_ms=next_8h_ms)}
        },
        book_fetcher=lambda v, _s, _c="": _deep_book(99.80 if v == "hyperliquid" else 100.00),
    )
    assert "BERA" in res_open["state"]["positions"]
    assert res_open["state"]["positions"]["BERA"]["basis_stop_guard_bps"] == pytest.approx(-15.0)
    assert res_open["state"]["positions"]["BERA"]["entry_signed_spread_bps"] == pytest.approx(-20.0)

    # Next tick with unchanged prices: live_basis_change = 0.0 bps -> MUST stay open!
    res_hold = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_rel",
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        hl_quotes={"BERA": _cex_q("hyperliquid", "BERA", 99.80, -250.0)},
        cex_quotes_by_venue={
            "okx": {"BERA": _cex_q("okx", "BERA", 100.00, 0.0, raw_sym="BERA-USDT-SWAP", interval_h=8.0, next_ms=next_8h_ms - 3_600_000)}
        },
        book_fetcher=lambda v, _s, _c="": _deep_book(99.80 if v == "hyperliquid" else 100.00),
    )
    assert "BERA" in res_hold["state"]["positions"]

    # Adverse basis move of -20 bps relative to entry (HL drops to 99.60 vs CEX 100.00) -> MUST trigger basis_stop_guard!
    res_stop = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_rel",
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        hl_quotes={"BERA": _cex_q("hyperliquid", "BERA", 99.60, -250.0)},
        cex_quotes_by_venue={
            "okx": {"BERA": _cex_q("okx", "BERA", 100.00, 0.0, raw_sym="BERA-USDT-SWAP", interval_h=8.0, next_ms=next_8h_ms - 2 * 3_600_000)}
        },
        book_fetcher=lambda v, _s, _c="": _deep_book(99.60 if v == "hyperliquid" else 100.00),
    )
    assert "BERA" not in res_stop["state"]["positions"]
