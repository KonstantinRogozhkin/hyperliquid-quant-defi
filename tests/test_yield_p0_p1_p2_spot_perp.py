"""Comprehensive Milestone M3 regression suite for Spot+Perp Carry (F4, F7, F8, F10, F11, F14, F15, F16, F17)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa


def _flat_book(
    mid: float, spread_bps: float = 2.0, depth_usd: float = 300_000.0
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    sz = depth_usd / max(mid, 1e-9)
    return [(mid - half, sz)], [(mid + half, sz)]


def _mkt(
    base: str = "BTC",
    spot_token: str = "UBTC",
    *,
    spot_pair: str = "@142",
    spot_px: float = 60_000.0,
    perp_px: float | None = None,
    funding_apr: float = 18.0,
    max_lev: int = 40,
    only_isolated: bool = False,
    is_proxy: bool = False,
    funding_history: list[float] | None = None,
    expected_half_life_hours: float | None = None,
) -> dict[str, Any]:
    p_px = perp_px if perp_px is not None else spot_px * 1.0002
    row: dict[str, Any] = {
        "base_symbol": base,
        "spot_pair": spot_pair,
        "spot_token": spot_token,
        "quote_token": "USDC",
        "is_proxy_hedge": is_proxy,
        "spot_mid_px": spot_px,
        "spot_day_vol_usd": 30_000_000.0,
        "perp_mark_px": p_px,
        "perp_oracle_px": spot_px,
        "funding_rate_h": funding_apr / 100.0 / spa.HOURS_PER_YEAR,
        "perp_day_vol_usd": 1_500_000_000.0,
        "perp_oi_usd": 500_000_000.0,
        "only_isolated": only_isolated,
        "max_leverage": max_lev,
    }
    if funding_history is not None:
        row["funding_history"] = funding_history
    if expected_half_life_hours is not None:
        row["expected_half_life_hours"] = expected_half_life_hours
    return row


# --------------------------------------------------------------------------- F4: Treasury Auto-Sweep


def test_f4_spot_perp_treasury_auto_sweep_pullback_clock_and_autopilot_parity(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.10,
        slot_equity_usd=20_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=2,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        tier0_lending_apr_pct=6.0,
        max_tick_nav_jump_pct=5.0,
    )
    mkts = [_mkt("BTC", "UBTC", spot_px=60_000.0, funding_apr=18.0)]
    books = lambda k: _flat_book(60_000.0 * (1.0002 if k == "BTC" else 1.0), spread_bps=2.0)
    t0 = 1_796_000_000_000

    # Tick 1: 0 positions -> $10k HLP, $0 free_cash, $90k swept to centralized Treasury pool
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    st1 = r1["state"]
    assert st1["positions"] == {}
    assert st1["free_cash_usd"] == 0.0
    assert st1["swept_treasury_usd"] == pytest.approx(90_000.0, abs=1.0)
    assert st1["pooled_treasury_usd"] == pytest.approx(90_000.0, abs=1.0)
    assert st1["in_centralized_treasury"] is True
    assert st1["last_idle_accrual_ms"] == t0
    vb1 = st1["risk_telemetry"]["venue_breakdown_usd"]
    tb1 = st1["risk_telemetry"]["asset_tier_breakdown_usd"]
    assert sum(vb1.values()) == pytest.approx(st1["equity_usd"], abs=0.05)
    assert sum(tb1.values()) == pytest.approx(st1["equity_usd"], abs=0.05)

    # Tick 2 (+2h exit_only): accrues 2h idle yield on $90k and advances last_idle_accrual_ms without advancing last_tick_ms
    t_eo = t0 + 2 * 3_600_000
    r_eo = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t_eo,
        markets=mkts,
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
        exit_only=True,
    )
    expected_2h_idle = 90_000.0 * (0.06 / spa.HOURS_PER_YEAR) * 2.0
    assert r_eo["state"]["last_tick_ms"] == t0
    assert r_eo["state"]["last_idle_accrual_ms"] == t_eo
    assert r_eo["state"]["cum_idle_yield_usd"] == pytest.approx(expected_2h_idle, abs=1e-2)

    # Tick 3 (+4h from t0 = +2h from t_eo): opens BTC -> pulls capital back from Treasury, retains <= 10% margin buffer
    t2 = t0 + 4 * 3_600_000
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t2,
        markets=mkts,
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    st2 = r2["state"]
    assert "BTC" in st2["positions"]
    assert st2["in_centralized_treasury"] is False
    assert st2["capital_pullback_on_signal"] is True
    assert st2["capital_pulled_back_usd"] > 15_000.0
    assert st2["free_cash_usd"] <= st2["equity_usd"] * 0.10 + 0.05
    assert st2["swept_treasury_usd"] > 50_000.0
    expected_4h_idle = expected_2h_idle + st_val_idle(r_eo["state"]["swept_treasury_usd"], 0.06, 2.0)
    assert st2["cum_idle_yield_usd"] == pytest.approx(expected_4h_idle, abs=0.05)
    assert sum(st2["risk_telemetry"]["venue_breakdown_usd"].values()) == pytest.approx(st2["equity_usd"], abs=0.05)

    # Autopilot integration: zero double counting of swept_treasury_usd
    metrics_map = ap.collect_desk_sleeve_metrics(tmp_path)
    sp_m = metrics_map["spot_perp_paper"]
    assert sp_m["swept_treasury_usd"] == pytest.approx(st2["swept_treasury_usd"], abs=0.1)
    assert 0.0 < sp_m["deployed_frac"] < 0.5

    # Tick 4 (+8h): huge corrupt spot spike triggers NAV guard -> rolls back idle yield & last_idle_accrual_ms cleanly
    mkts_bad = [_mkt("BTC", "UBTC", spot_px=120_000.0, perp_px=60_012.0, funding_apr=18.0)]
    r_bad = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        markets=mkts_bad,
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert r_bad["state"]["risk_telemetry"]["nav_guard_triggered"] is True
    assert r_bad["state"]["cum_idle_yield_usd"] == pytest.approx(st2["cum_idle_yield_usd"], abs=1e-4)
    assert r_bad["state"]["last_idle_accrual_ms"] == t2


def st_val_idle(cap: float, rate: float, dt_h: float) -> float:
    return cap * (rate / spa.HOURS_PER_YEAR) * dt_h


# --------------------------------------------------------------------------- F7: Asymmetric Exit Hysteresis


def test_f7_asymmetric_cost_aware_exit_hysteresis(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        slot_equity_usd=15_000.0,
        target_perp_leverage=2.0,
        min_hold_hours_before_soft_exit=16.0,
        exit_confirm_ticks=2,
    )
    assert cfg.exit_apr_pct == -5.0
    assert cfg.ewma_exit_apr_pct == -20.0
    assert cfg.hard_flip_apr_pct == -20.0
    assert cfg.hard_flip_confirm_ticks == 2
    assert cfg.emergency_flip_apr_pct == -50.0

    books = lambda k: _flat_book(100.0 * (1.0002 if k == "SOL" else 1.0), spread_bps=1.0)
    t0 = 1_796_000_000_000
    d1 = tmp_path / "soft_hold"

    # Open SOL at +25% APR
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=d1,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=25.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" in r0["state"]["positions"]

    # Hold past min_hold_hours (20h) at 0%, -4%, -5%, and -7% (where 24h bleed $1.92 < exit cost ~$4.50) -> MUST STAY OPEN!
    for idx, apr in enumerate((0.0, -4.0, -5.0, -7.0, -7.0), start=1):
        r_hold = spa.run_spot_perp_paper_tick(
            state_dir=d1,
            cfg=cfg,
            now_ms=t0 + idx * 5 * 3_600_000,
            markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=apr)],
            book_fetcher=books,
            hlp_summary=(10.0, 1e8),
        )
        assert "SOL" in r_hold["state"]["positions"], f"Unexpected exit at apr={apr}%"

    # Now drop to -18% APR (24h loss $4.93 > exit cost ~$4.50, > -20% hard flip) for 2 ticks -> cost-aware soft exit!
    r_w1 = spa.run_spot_perp_paper_tick(
        state_dir=d1,
        cfg=cfg,
        now_ms=t0 + 30 * 3_600_000,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=-18.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" in r_w1["state"]["positions"]
    r_w2 = spa.run_spot_perp_paper_tick(
        state_dir=d1,
        cfg=cfg,
        now_ms=t0 + 35 * 3_600_000,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=-18.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" not in r_w2["state"]["positions"]
    assert any("funding_decay" in t["reason"] for t in r_w2["trades_this_tick"])

    # Multi-tick hard flip (-25%): 1 tick stays open, 2nd spaced tick exits; -55% exits immediately in 1 tick
    d2 = tmp_path / "hard_flip"
    spa.run_spot_perp_paper_tick(
        state_dir=d2,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=25.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    r_hf1 = spa.run_spot_perp_paper_tick(
        state_dir=d2,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=-25.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" in r_hf1["state"]["positions"]
    r_hf2 = spa.run_spot_perp_paper_tick(
        state_dir=d2,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=-25.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" not in r_hf2["state"]["positions"]
    assert any("hard_funding_flip" in t["reason"] for t in r_hf2["trades_this_tick"])

    # EWMA(8h) sustained negative exit: 4 ticks at -24% bring EWMA to -19.4%, 5th tick at -21.5% pushes EWMA <= -20%
    d3 = tmp_path / "ewma_exit"
    cfg_ewma = spa.SpotPerpPaperConfig(**{**cfg.to_dict(), "hard_flip_apr_pct": -30.0, "exit_confirm_ticks": 10})
    spa.run_spot_perp_paper_tick(
        state_dir=d3,
        cfg=cfg_ewma,
        now_ms=t0,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=10.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    for k in range(1, 5):
        spa.run_spot_perp_paper_tick(
            state_dir=d3,
            cfg=cfg_ewma,
            now_ms=t0 + k * 4 * 3_600_000,
            markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=-24.0)],
            book_fetcher=books,
            hlp_summary=(10.0, 1e8),
        )
    r_ewma = spa.run_spot_perp_paper_tick(
        state_dir=d3,
        cfg=cfg_ewma,
        now_ms=t0 + 20 * 3_600_000,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, funding_apr=-21.5)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert "SOL" not in r_ewma["state"]["positions"]
    assert any("ewma_funding_decay" in t["reason"] for t in r_ewma["trades_this_tick"])


# --------------------------------------------------------------------------- F8: Half-Life / Breakeven >= 2.5


def test_f8_half_life_ou_estimator_and_entry_gate(tmp_path: Path) -> None:
    # < 12 samples -> None
    assert spa.compute_funding_half_life_hours([0.0001] * 11) is None

    # Exponential decay with 6h half-life
    decay_6h = [0.0005 * (0.5 ** (t / 6.0)) for t in range(24)]
    hl_6h = spa.compute_funding_half_life_hours(decay_6h)
    assert hl_6h is not None and hl_6h == pytest.approx(6.0, abs=0.25)

    # Persistent +25% APR with small noise -> high half-life (> 100h), NOT 1h
    persistent = [0.0000285 + (1e-6 if i % 2 == 0 else -1e-6) for i in range(48)]
    hl_pers = spa.compute_funding_half_life_hours(persistent, directional_sign=1.0)
    assert hl_pers is not None and hl_pers > 100.0

    # Sudden 1-tick flip after negative history -> clipped to short half-life (1h)
    flipped = [-0.00003] * 20 + [0.00004]
    assert spa.compute_funding_half_life_hours(flipped, directional_sign=1.0) == pytest.approx(1.0)

    # Scanner gate: 6h decay with ~10h breakeven (ratio < 2.5) rejected; persistent 720h accepted
    fast_decay = [0.0002 * (0.5 ** (t / 4.0)) for t in range(24)]
    mkts = [
        _mkt("BTC", "UBTC", spot_px=60_000.0, funding_apr=15.0, funding_history=persistent),
        _mkt("DOGE", "DOGE", spot_pair="@200", spot_px=0.2, funding_apr=15.0, funding_history=fast_decay),
    ]
    snap = spa.scan_spot_perp_opportunities(
        cfg=spa.SpotPerpPaperConfig(min_half_life_breakeven_ratio=2.5, enforce_half_life_gate=True),
        markets=mkts,
        book_fetcher=lambda k: _flat_book(60_000.0 if k in ("BTC", "@142") else 0.2, spread_bps=2.0),
        hlp_summary=(8.0, 1e8),
    )
    by_b = {o.base_symbol: o for o in snap.opportunities}
    assert by_b["BTC"].eligible is True
    assert by_b["BTC"].half_life_breakeven_ratio is not None and by_b["BTC"].half_life_breakeven_ratio >= 2.5
    assert by_b["DOGE"].eligible is False
    assert "half_life_ratio<2.5" in by_b["DOGE"].reject_reason


# --------------------------------------------------------------------------- F10: <45m Pre-Settlement EWMA Filter


def test_f10_pre_settlement_45m_ewma_filter(tmp_path: Path) -> None:
    # Backward-compatible 1-arg semantics
    assert spa.is_good_settlement_entry_window(datetime(2026, 12, 1, 12, 5, tzinfo=timezone.utc)) is False
    assert spa.is_good_settlement_entry_window(datetime(2026, 12, 1, 12, 27, tzinfo=timezone.utc)) is True

    # New pre-settlement EWMA semantics: :14 (46m left) allowed even unconfirmed; :27 & :57 (<45m) require EWMA
    t_14 = datetime(2026, 12, 1, 12, 14, tzinfo=timezone.utc)
    t_27 = datetime(2026, 12, 1, 12, 27, tzinfo=timezone.utc)
    t_57 = datetime(2026, 12, 1, 12, 57, tzinfo=timezone.utc)
    assert spa.is_good_settlement_entry_window(t_14, ewma_confirmed=False) is True
    assert spa.is_good_settlement_entry_window(t_27, ewma_confirmed=False) is False
    assert spa.is_good_settlement_entry_window(t_57, ewma_confirmed=False) is False
    assert spa.is_good_settlement_entry_window(t_27, ewma_confirmed=True) is True
    assert spa.is_good_settlement_entry_window(t_57, ewma_confirmed=True) is True

    # Paper tick at :27 UTC: unconfirmed spike (ETH) blocked, 6h EWMA-confirmed (BTC) opens!
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        enforce_settlement_window=True,
        enforce_pre_settlement_ewma_filter=True,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
    )
    pos_6h = [20.0 / 100.0 / spa.HOURS_PER_YEAR] * 6
    neg_6h = [-5.0 / 100.0 / spa.HOURS_PER_YEAR] * 6
    mkts = [
        _mkt("BTC", "UBTC", spot_px=60_000.0, funding_apr=20.0, funding_history=pos_6h),
        _mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, funding_apr=20.0, funding_history=neg_6h),
    ]
    t27_ms = int(t_27.timestamp() * 1000)
    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t27_ms,
        markets=mkts,
        book_fetcher=lambda k: _flat_book(60_000.0 if k in ("BTC", "@142") else 3_000.0),
        hlp_summary=(10.0, 1e8),
    )
    assert "BTC" in res["state"]["positions"]
    assert "ETH" not in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("ewma_gate", 0) >= 1


# --------------------------------------------------------------------------- F11: ALO Maker Execution


def test_f11_alo_maker_execution_open_close_and_fallback(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        slot_equity_usd=15_000.0,
        target_perp_leverage=2.0,
        use_alo_maker_execution=True,
    )
    mkts = [_mkt("BTC", "UBTC", spot_px=60_000.0, perp_px=60_010.0, funding_apr=20.0)]
    books = lambda k: _flat_book(60_010.0 if k == "BTC" else 60_000.0, spread_bps=4.0)
    t0 = 1_796_000_000_000

    # Open with ALO
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "alo", cfg=cfg, now_ms=t0, markets=mkts, book_fetcher=books, hlp_summary=(10.0, 1e8)
    )
    pos = r1["state"]["positions"]["BTC"]
    assert pos["execution_mode"] == "ALO"
    assert pos["tif"] == "Alo"
    assert pos["alo_post_only_safe"] is True
    assert pos["spot_limit_px"] < 60_000.0 + 12.0  # strictly passive buy below ask
    assert pos["perp_limit_px"] > 60_010.0 - 12.0  # strictly passive sell above bid
    # On 4 bps spread (half=2 bps), ALO maker fee (4.0-2.0) + (1.5-2.0=0.0) = 2.0 bps ($2.00 on $10k) < taker $5.50+
    assert pos["entry_cost_usd"] < 4.5
    assert r1["trades_this_tick"][0]["tif"] == "Alo"

    # Close via emergency flip -> uses ALO exit
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "alo",
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_mkt("BTC", "UBTC", spot_px=60_000.0, perp_px=60_010.0, funding_apr=-55.0)],
        book_fetcher=books,
        hlp_summary=(10.0, 1e8),
    )
    assert r2["state"]["positions"] == {}
    close_tr = next(t for t in r2["trades_this_tick"] if t["action"] == "CLOSE")
    assert close_tr["execution_mode"] == "ALO"
    assert close_tr["tif"] == "Alo"

    # Clean mid_px fallback when L2 book is unavailable in scan (fetch_l2=False)
    snap_fb = spa.scan_spot_perp_opportunities(
        cfg=cfg, fetch_l2=False, markets=mkts, hlp_summary=(10.0, 1e8), now_ms=t0
    )
    opp_fb = snap_fb.opportunities[0]
    assert opp_fb.execution_mode == "ALO"
    assert opp_fb.alo_used_l2_fallback is True
    assert opp_fb.alo_effective_cost_bps is not None and opp_fb.alo_effective_cost_bps > 0.0


# --------------------------------------------------------------------------- F14: Capital-Adjusted Hurdle


def test_f14_capital_adjusted_hurdle_rate_with_yield_stack_and_amortization(tmp_path: Path) -> None:
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True)
    (ys_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "inputs": {"morpho_feusd_apy_pct": 6.5, "morpho_feusd_tvl_usd": 5_000_000.0},
                "strategies": [
                    {"name": "kHYPE Loop", "rate_type": "loop", "net_deposit_apr_pct": 8.0, "liq_buffer_pct": 25.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    # Yield stack benchmark = 8.0%. At 2.0x lev (cap_eff=2/3), funding 12.6% -> ROE=8.40%.
    # RT ALO cost (~9 bps on 1 bps spread) amortized over 30d * 2/3 = 0.73% -> hurdle = 8.73% -> 12.6% BLOCKED!
    # At 15.0% funding -> ROE=10.00% > 8.73% -> OPENS!
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=True,
        hurdle_amortization_days=30.0,
        target_perp_leverage=2.0,
    )
    mkts = [
        _mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, funding_apr=12.6),
        _mkt("BTC", "UBTC", spot_pair="@142", spot_px=60_000.0, funding_apr=15.0),
    ]
    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=1_796_000_000_000,
        markets=mkts,
        book_fetcher=lambda k: _flat_book(60_000.0 if k in ("BTC", "@142") else 3_000.0, spread_bps=1.0),
        hlp_summary=(5.0, 1e8),
    )
    assert "ETH" not in res["state"]["positions"]
    assert "BTC" in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1


# --------------------------------------------------------------------------- F15: 3.5x-4.0x Liquid Leverage + Auto-Top-Up


def test_f15_liquid_pair_375x_leverage_no_self_deleverage_and_treasury_topup(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.10,
        slot_equity_usd=20_000.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        use_tier_based_leverage=True,
        liquid_pair_perp_leverage=3.75,
        liquid_pair_max_perp_leverage=5.0,
        liquid_pair_min_liq_distance_pct=18.0,
        min_liq_distance_pct=40.0,
        auto_top_up_margin=True,
        max_tick_nav_jump_pct=25.0,
    )
    t0 = 1_796_000_000_000
    books = lambda k: _flat_book(20.0 if k in ("HYPE", "@107") else 100.0, spread_bps=1.0)
    mkts1 = [
        _mkt("HYPE", "HYPE", spot_pair="@107", spot_px=20.0, funding_apr=25.0, max_lev=10),
        _mkt("ZEC", "ZEC", spot_pair="@200", spot_px=100.0, funding_apr=25.0, max_lev=10),
    ]
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0, markets=mkts1, book_fetcher=books, hlp_summary=(10.0, 1e8)
    )
    pos_hype = r1["state"]["positions"]["HYPE"]
    pos_zec = r1["state"]["positions"]["ZEC"]
    assert 3.5 <= pos_hype["effective_perp_leverage"] <= 4.0
    assert pos_hype["perp_liq_distance_pct"] >= 18.0
    assert pos_zec["effective_perp_leverage"] < 1.8  # Mid Cap stays ~1.5x

    # Tick 2 (+4h, flat price): must NOT self-trigger MARGIN_TOPUP or DELEVERAGE on 3.75x HYPE!
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0 + 4 * 3_600_000, markets=mkts1, book_fetcher=books, hlp_summary=(10.0, 1e8)
    )
    assert r2["state"]["rebalances_count"] == 0

    # Tick 3 (+8h, +12% rally): HYPE margin erodes -> pulls cash from swept Treasury to execute MARGIN_TOPUP cleanly
    swept_before = r2["state"]["swept_treasury_usd"]
    assert swept_before > 30_000.0
    mkts_rally = [
        _mkt("HYPE", "HYPE", spot_pair="@107", spot_px=22.4, funding_apr=25.0, max_lev=10),
        _mkt("ZEC", "ZEC", spot_pair="@200", spot_px=100.0, funding_apr=25.0, max_lev=10),
    ]
    r3 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        markets=mkts_rally,
        book_fetcher=lambda k: _flat_book(22.4 if k in ("HYPE", "@107") else 100.0, spread_bps=1.0),
        hlp_summary=(10.0, 1e8),
    )
    assert any(t["action"] == "MARGIN_TOPUP" and t["base_symbol"] == "HYPE" for t in r3["trades_this_tick"])
    assert not any(t["action"] == "DELEVERAGE" and t["base_symbol"] == "HYPE" for t in r3["trades_this_tick"])
    assert r3["state"]["swept_treasury_usd"] < swept_before


# --------------------------------------------------------------------------- F16: Yield Collateral + Portfolio Margin


def test_f16_yield_bearing_collateral_expanded_and_portfolio_margin_accounting(tmp_path: Path) -> None:
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True)
    (ys_dir / "snapshot.json").write_text(
        json.dumps({"inputs": {"khype_apy_pct": 3.65, "ueth_apy_pct": 3.2, "ubtc_apy_pct": 1.2}}),
        encoding="utf-8",
    )
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        slot_equity_usd=20_000.0,
        enable_yield_bearing_collateral=True,
        enable_portfolio_margin=True,
        portfolio_margin_collateral_haircut=0.15,
        portfolio_margin_buffer_share=0.10,
        max_tick_nav_jump_pct=15.0,
    )
    t0 = 1_796_000_000_000
    mkts = [
        _mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=15.0, max_lev=25),
        _mkt("BTC", "UBTC", spot_pair="@142", spot_px=60_000.0, perp_px=60_000.0, funding_apr=15.0, max_lev=40),
    ]
    books = lambda k: _flat_book(60_000.0 if k in ("BTC", "@142") else 3_000.0, spread_bps=1.0)
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    pos_eth = r1["state"]["positions"]["ETH"]
    pos_btc = r1["state"]["positions"]["BTC"]
    assert pos_eth["portfolio_margin"] is True
    assert pos_eth["collateral_apr_pct"] == pytest.approx(3.2)
    assert pos_btc["collateral_apr_pct"] == pytest.approx(1.2)
    # cap_eff_pm = 1 / 1.10 = 0.90909 -> ~$18,181.82 spot notional on $20k slot
    assert pos_eth["spot_notional_usd"] == pytest.approx(20_000.0 / 1.10, rel=1e-3)
    assert pos_eth["pm_collateral_credit_usd"] == pytest.approx(pos_eth["spot_notional_usd"] * 0.85, rel=1e-3)
    # Equity MUST NOT double-count pm_collateral_credit_usd!
    assert r1["state"]["equity_usd"] == pytest.approx(100_000.0 - pos_eth["entry_cost_usd"] - pos_btc["entry_cost_usd"], abs=0.5)

    # +24h with +15% rally: USDC perp variation margin goes negative, PM credit keeps it solvent and auto-tops-up USDC VM!
    mkts_up = [
        _mkt("ETH", "UETH", spot_pair="@151", spot_px=3_450.0, perp_px=3_450.0, funding_apr=15.0, max_lev=25),
        _mkt("BTC", "UBTC", spot_pair="@142", spot_px=69_000.0, perp_px=69_000.0, funding_apr=15.0, max_lev=40),
    ]
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 24 * 3_600_000,
        markets=mkts_up,
        book_fetcher=lambda k: _flat_book(69_000.0 if k in ("BTC", "@142") else 3_450.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "ETH" in r2["state"]["positions"]
    assert "BTC" in r2["state"]["positions"]
    assert r2["state"]["cum_collateral_yield_usd"] > 1.5
    assert r2["state"]["positions"]["ETH"]["perp_margin_usd"] > 0.0
    assert any(t["action"] == "MARGIN_TOPUP" for t in r2["trades_this_tick"])


# --------------------------------------------------------------------------- F17: Reverse Carry Equity Conservation


def test_f17_reverse_carry_equity_conservation_direction_streaks_and_payback(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.0,
        slot_equity_usd=30_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=2,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enable_reverse_carry=True,
        enable_yield_bearing_collateral=True,
        enable_portfolio_margin=True,
        enable_boros_fixed_lock=True,
        default_spot_borrow_apr_pct=0.0,  # isolate pure price-move equity conservation first
        tier0_lending_apr_pct=0.0,
        max_tick_nav_jump_pct=25.0,
    )
    # Seed local Boros snapshot to verify Reverse Carry NEVER locks Boros
    (tmp_path / "hl_boros").mkdir(parents=True)
    t0 = 1_796_000_000_000
    (tmp_path / "hl_boros" / "snapshot.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0,
                "markets": [
                    {
                        "underlying": "ETH",
                        "is_hyperliquid": True,
                        "is_spread_market": False,
                        "is_actionable": True,
                        "days_to_maturity": 28.0,
                        "best_bid_apr_pct": 25.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    books = lambda _k: _flat_book(3_000.0, spread_bps=1.0)
    # Tick 1: forward +20% (clean_streak=1, dir="forward")
    spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=20.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    # Tick 2 (+4h): flips to negative -25% -> direction changed, so clean_streak MUST reset to 1 (no open yet!)
    r_flip = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=-25.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    assert r_flip["state"]["positions"] == {}
    assert r_flip["state"]["clean_streaks"]["ETH"]["n"] == 1
    assert r_flip["state"]["clean_streaks"]["ETH"]["direction"] == "reverse"

    # Tick 3 (+8h): 2nd reverse tick (with 0% funding on open tick after streak? Keep -25%, then set 0% on price shock)
    r_open = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=-25.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    pos = r_open["state"]["positions"]["ETH"]
    assert pos["direction"] == "reverse"
    assert pos["rate_mode"] == "floating"  # Boros excluded!
    assert pos["portfolio_margin"] is False  # PM excluded on reverse!
    assert pos["collateral_apr_pct"] == 0.0  # LST collateral yield excluded on reverse!
    eq_after_open = r_open["state"]["equity_usd"]

    # Tick 4 (+12h): +15% price rally with 0% funding -> equity MUST be conserved (zero phantom +$3,000 gain!)
    r_up = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 12 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_450.0, perp_px=3_450.0, funding_apr=0.0)],
        book_fetcher=lambda _k: _flat_book(3_450.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    pos_up = r_up["state"]["positions"]["ETH"]
    assert r_up["state"]["equity_usd"] == pytest.approx(eq_after_open, abs=0.5)
    assert pos_up["spot_notional_usd"] == pytest.approx(23_000.0, rel=1e-2)
    assert pos_up["spot_collateral_usd"] < pos_up["spot_notional_usd"]
    assert abs(r_up["state"]["risk_telemetry"]["net_delta_usd"]) < 1.0

    # Tick 5 (+16h): -15% crash back to 2932.5 -> equity STILL conserved
    r_dn = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 16 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2_932.5, perp_px=2_932.5, funding_apr=0.0)],
        book_fetcher=lambda _k: _flat_book(2_932.5, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    assert r_dn["state"]["equity_usd"] == pytest.approx(eq_after_open, abs=0.5)

    # Check hl_payback compatibility on open Reverse Carry position
    pb_open = pb.build_payback_payload(tmp_path, now_utc=datetime.fromtimestamp((t0 + 16 * 3_600_000) / 1000.0, tz=timezone.utc))
    assert any(r["strategy_id"] == "spot_perp_paper" and r["symbol"] == "ETH" for r in pb_open["open_positions"])

    # Tick 6 (+20h): funding flips strongly positive (+55% -> live_dir_apr = -55% <= -50%) -> emergency close releases spot_collateral + perp_margin!
    r_close = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "hl_spot_perp_paper",
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 20 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2_932.5, perp_px=2_932.5, funding_apr=55.0)],
        book_fetcher=lambda _k: _flat_book(2_932.5, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    assert r_close["state"]["positions"] == {}
    close_tr = next(t for t in r_close["trades_this_tick"] if t["action"] == "CLOSE")
    # 4h of +55% reverse funding accrues -(pos_notional * 0.55 / 8760 * 4) before emergency close
    tick6_fund = r_close["state"]["cum_funding_usd"] - r_dn["state"]["cum_funding_usd"]
    assert r_close["state"]["equity_usd"] == pytest.approx(eq_after_open + tick6_fund - close_tr["cost_usd"], abs=0.5)

    pb_closed = pb.build_payback_payload(tmp_path, now_utc=datetime.fromtimestamp((t0 + 20 * 3_600_000) / 1000.0, tz=timezone.utc))
    assert any(r["strategy_id"] == "spot_perp_paper" and r["symbol"] == "ETH" for r in pb_closed["recent_closed_deals"])


def test_f8_http_single_call_reuse_for_half_life_and_7d_stability(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.read().decode("utf-8"))
        if body.get("type") == "fundingHistory":
            calls.append(str(body.get("coin")))
            start = int(body.get("startTime", t0 - 168 * 3_600_000))
            rows = [{"time": start + i * 3_600_000, "fundingRate": "0.00003"} for i in range(48)]
            return httpx.Response(200, json=rows)
        return httpx.Response(200, json=[])

    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        require_7d_funding_stability=True,
        enforce_half_life_gate=True,
        strict_half_life_history_required=True,
    )
    mkts = [_mkt("BTC", "UBTC", spot_px=60_000.0, funding_apr=26.0)]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = spa.run_spot_perp_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            markets=mkts,
            book_fetcher=lambda _k: _flat_book(60_000.0),
            hlp_summary=(8.0, 1e8),
        )
    assert "BTC" in res["state"]["positions"]
    assert calls == ["BTC"]  # Exactly 1 HTTP fundingHistory call shared across F8 & 7d stability!


# --------------------------------------------------------------------------- Iteration 2 Regression Tests


def test_r2_reverse_carry_short_spot_mmr_breach_liquidates_before_rebalance(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.0,
        slot_equity_usd=30_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=0.0,
        max_tick_nav_jump_pct=100.0,
    )
    t0 = 1_796_000_000_000
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("BTC", "UBTC", spot_px=100.0, perp_px=100.0, funding_apr=-25.0, max_lev=5)],
        book_fetcher=lambda _k: _flat_book(100.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "BTC" in r1["state"]["positions"]

    # +85% single-tick rally: spot_collateral drops from $20k to $3k <= spot_notional $37k * 10% MMR -> Step 4 MUST liquidate!
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_mkt("BTC", "UBTC", spot_px=185.0, perp_px=185.0, funding_apr=-25.0, max_lev=5)],
        book_fetcher=lambda _k: _flat_book(185.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "BTC" not in r2["state"]["positions"]
    close_tr = next(t for t in r2["trades_this_tick"] if t["action"] == "CLOSE")
    assert close_tr["reason"] == "perp_margin_liquidation"


def test_r2_reverse_carry_negative_free_cash_conservation_and_blended_apr(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=20_000.0,
        hlp_reserve_share=0.0,
        min_cash_buffer_share=0.0,
        slot_equity_usd=20_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enable_reverse_carry=True,
        enable_treasury_auto_sweep=True,
        default_spot_borrow_apr_pct=80.0,
        tier0_lending_apr_pct=0.0,
    )
    t0 = 1_796_000_000_000
    books = lambda _k: _flat_book(3_000.0, spread_bps=1.0)
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=-110.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    st1 = r1["state"]
    assert "ETH" in st1["positions"]
    # Reverse carry (+110% - 80% = +30% net carry on $13.3k notional over $20k equity) -> blended APR > 0!
    assert st1["blended_portfolio_apr_pct"] > 0.0

    # +24h tick: borrow fee drives free_cash < 0 -> Treasury auto-sweep MUST NOT clamp free_cash to 0.0
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 24 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=-110.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    st2 = r2["state"]
    assert st2["free_cash_usd"] < 0.0
    assert st2["swept_treasury_usd"] == 0.0
    expected_eq = (
        20_000.0
        + st2["cum_funding_usd"]
        + st2["cum_hlp_yield_usd"]
        + st2["cum_collateral_yield_usd"]
        + st2["cum_idle_yield_usd"]
        + st2["cum_basis_mtm_usd"]
        - st2["cum_costs_usd"]
    )
    assert st2["equity_usd"] == pytest.approx(expected_eq, abs=0.05)
    assert sum(st2["risk_telemetry"]["asset_tier_breakdown_usd"].values()) == pytest.approx(st2["equity_usd"], abs=0.05)
    assert sum(st2["risk_telemetry"]["venue_breakdown_usd"].values()) == pytest.approx(st2["equity_usd"], abs=0.05)


def test_r2_sustained_minus_10pct_carry_exits_with_idle_hlp_sweep_enabled(tmp_path: Path) -> None:
    for direction_mode in ("forward", "reverse"):
        sub_dir = tmp_path / direction_mode
        cfg = spa.SpotPerpPaperConfig(
            starting_capital_usd=100_000.0,
            hlp_reserve_share=0.10,
            max_hlp_reserve_share=0.15,
            enable_idle_hlp_sweep=True,
            idle_sweep_max_hlp_share=0.15,
            idle_sweep_hot_cash_share=0.12,
            require_hlp_hurdle=True,
            require_capital_adjusted_hurdle=False,
            enable_treasury_auto_sweep=True,
            enable_reverse_carry=(direction_mode == "reverse"),
            default_spot_borrow_apr_pct=5.0,
            slot_equity_usd=20_000.0,
            target_perp_leverage=2.0,
            min_clean_streak=1,
            min_hold_hours_before_soft_exit=16.0,
            exit_confirm_ticks=2,
            ewma_exit_apr_pct=-20.0,
            hard_flip_apr_pct=-20.0,
        )
        t0 = 1_796_000_000_000
        books = lambda _k: _flat_book(3_000.0, spread_bps=1.0)
        open_apr = 25.0 if direction_mode == "forward" else -30.0
        r_open = spa.run_spot_perp_paper_tick(
            state_dir=sub_dir,
            cfg=cfg,
            now_ms=t0,
            markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=open_apr)],
            book_fetcher=books,
            hlp_summary=(8.0, 1e8),
        )
        assert "ETH" in r_open["state"]["positions"]

        # Hold past min_hold_hours while profitable
        for h in (4, 8, 12, 16):
            spa.run_spot_perp_paper_tick(
                state_dir=sub_dir,
                cfg=cfg,
                now_ms=t0 + h * 3_600_000,
                markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=open_apr)],
                book_fetcher=books,
                hlp_summary=(8.0, 1e8),
            )

        # Flip to -10% effective directional carry: Forward -> -10%, Reverse -> +5% market (+ 5% borrow = -10% dir)
        bleed_apr = -10.0 if direction_mode == "forward" else 5.0
        exited = False
        for k in range(1, 12):
            rk = spa.run_spot_perp_paper_tick(
                state_dir=sub_dir,
                cfg=cfg,
                now_ms=t0 + (16 + 4 * k) * 3_600_000,
                markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=3_000.0, perp_px=3_000.0, funding_apr=bleed_apr)],
                book_fetcher=books,
                hlp_summary=(8.0, 1e8),
            )
            if "ETH" not in rk["state"]["positions"]:
                assert any("funding_decay" in t["reason"] for t in rk["trades_this_tick"])
                exited = True
                break
        assert exited, f"{direction_mode} stuck bleeding at -10% APR!"


def test_r2_pm_squeeze_cap_eff_and_tick_time_hurdle(tmp_path: Path) -> None:
    cfg_sq = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.0,
        slot_equity_usd=20_000.0,
        min_clean_streak=1,
        require_hlp_hurdle=True,
        require_capital_adjusted_hurdle=False,
        enable_portfolio_margin=True,
        use_tier_based_leverage=True,
        liquid_pair_perp_leverage=3.75,
    )
    t0 = 1_796_000_000_000
    books = lambda _k: _flat_book(100.0, spread_bps=1.0)
    # 1) SOL under upside_squeeze at 18% APR -> throttled to 1.25x (cap_eff=5/9 -> ROE=10.0% < 12.0% HLP hurdle) -> BLOCKED!
    #    BTC under upside_squeeze at 25% APR -> ROE=13.89% >= 12.0% -> OPENS at 1.25x (PM bypassed!)
    r_sq = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sq",
        cfg=cfg_sq,
        now_ms=t0,
        markets=[
            _mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, perp_px=100.0, funding_apr=18.0),
            _mkt("BTC", "UBTC", spot_pair="@142", spot_px=100.0, perp_px=100.0, funding_apr=25.0),
        ],
        book_fetcher=books,
        hlp_summary=(12.0, 1e8),
        liq_signals={"SOL": "upside_squeeze", "BTC": "upside_squeeze"},
    )
    assert "SOL" not in r_sq["state"]["positions"]
    pos_btc = r_sq["state"]["positions"]["BTC"]
    assert pos_btc["portfolio_margin"] is False
    assert pos_btc["spot_notional_usd"] == pytest.approx(20_000.0 * (1.25 / 2.25), rel=1e-2)

    # 2) SOL under PM=True (no squeeze) at 14% APR -> cap_eff=1/1.1 -> expected_roe=12.73% >= 12.0% HLP hurdle -> OPENS!
    r_pm = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "pm",
        cfg=cfg_sq,
        now_ms=t0,
        markets=[_mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, perp_px=100.0, funding_apr=14.0)],
        book_fetcher=books,
        hlp_summary=(12.0, 1e8),
    )
    assert "SOL" in r_pm["state"]["positions"]
    assert r_pm["state"]["positions"]["SOL"]["portfolio_margin"] is True


def test_r2_boros_tier_breakdown_conservation_and_half_life_sanitization(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.10,
        slot_equity_usd=20_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enable_boros_fixed_lock=True,
    )
    t0 = 1_796_000_000_000
    r_boros = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "boros",
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("BTC", "UBTC", spot_px=60_000.0, perp_px=60_000.0, funding_apr=15.0)],
        book_fetcher=lambda _k: _flat_book(60_000.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
        boros_rates={"BTC": {"fixed_bid_apr_pct": 24.0, "maturity_ms": t0 + 28 * 86_400_000, "days_to_maturity": 28.0}},
    )
    st_b = r_boros["state"]
    assert st_b["positions"]["BTC"]["rate_mode"] == "boros_fixed"
    assert "Pendle Boros Margin" in st_b["risk_telemetry"]["asset_tier_breakdown_usd"]
    assert sum(st_b["risk_telemetry"]["asset_tier_breakdown_usd"].values()) == pytest.approx(st_b["equity_usd"], abs=0.05)

    # F8 sanitization & 4h step_hours single-tick flip floor
    flip_4h = [-0.000023] * 11 + [0.000628]
    assert spa.compute_funding_half_life_hours(flip_4h, step_hours=4.0, directional_sign=1.0) == pytest.approx(1.0)

    dirty_hist: list[Any] = [0.00003] * 14 + [None, "bad", float("nan"), float("inf")]
    snap = spa.scan_spot_perp_opportunities(
        cfg=spa.SpotPerpPaperConfig(enforce_half_life_gate=True),
        markets=[_mkt("BTC", "UBTC", spot_px=60_000.0, funding_apr=25.0, funding_history=dirty_hist)],
        book_fetcher=lambda _k: _flat_book(60_000.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    assert len(snap.opportunities) == 1
    assert snap.opportunities[0].eligible is True


def test_r2_alo_open_falls_back_to_taker_ioc_when_not_post_only_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_quote = spa._quote_spot_perp_alo_legs

    def _unsafe_quote(**kwargs: Any) -> dict[str, Any]:
        q = orig_quote(**kwargs)
        q["post_only_safe"] = False
        q["used_l2_fallback"] = False
        return q

    monkeypatch.setattr(spa, "_quote_spot_perp_alo_legs", _unsafe_quote)
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        use_alo_maker_execution=True,
        require_alo_post_only_safe=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=1_796_000_000_000,
        markets=[_mkt("BTC", "UBTC", spot_px=60_000.0, perp_px=60_000.0, funding_apr=20.0)],
        book_fetcher=lambda _k: _flat_book(60_000.0, spread_bps=1.0),
        hlp_summary=(8.0, 1e8),
    )
    pos = res["state"]["positions"]["BTC"]
    assert pos["execution_mode"] == "TAKER"
    assert pos["tif"] == "Ioc"
    open_tr = next(t for t in res["trades_this_tick"] if t["action"] == "OPEN")
    assert open_tr["execution_mode"] == "TAKER"
    assert open_tr["tif"] == "Ioc"


def test_r3_nav_guard_reverse_carry_preserves_cum_costs_and_equity_conservation(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=50_000.0,
        hlp_reserve_share=0.0,
        min_cash_buffer_share=0.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=80.0,
        max_tick_nav_jump_pct=5.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=0.0,
    )
    t0 = 1_796_000_000_000
    books = lambda _k: _flat_book(100.0, spread_bps=1.0)
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=100.0, perp_px=100.0, funding_apr=-120.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    assert "ETH" in r0["state"]["positions"]

    # Normal +4h tick accrues borrow_fee_usd
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=100.0, perp_px=100.0, funding_apr=-120.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    st1 = r1["state"]
    costs_before_guard = st1["cum_costs_usd"]
    assert costs_before_guard > r0["state"]["cum_costs_usd"]

    # +8h glitch tick triggers nav_guard_triggered=True -> tick_costs_usd MUST roll back to 0.0
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=100.0, perp_px=135.0, funding_apr=-120.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    st2 = r2["state"]
    assert st2["risk_telemetry"]["nav_guard_triggered"] is True
    assert st2["cum_costs_usd"] == pytest.approx(costs_before_guard, abs=1e-6)
    ticks_df = pd.read_parquet(tmp_path / "ticks.parquet")
    assert float(ticks_df.iloc[-1]["tick_costs_usd"]) == 0.0
    exp_eq2 = (
        100_000.0
        + st2["cum_funding_usd"]
        + st2["cum_hlp_yield_usd"]
        + st2["cum_collateral_yield_usd"]
        + st2["cum_idle_yield_usd"]
        + st2["cum_basis_mtm_usd"]
        - st2["cum_costs_usd"]
    )
    assert st2["equity_usd"] == pytest.approx(exp_eq2, abs=0.05)

    # +12h normal price + positive funding triggers clean close -> equity conserved after close
    r3 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 12 * 3_600_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=100.0, perp_px=100.0, funding_apr=30.0)],
        book_fetcher=books,
        hlp_summary=(8.0, 1e8),
    )
    st3 = r3["state"]
    assert st3["positions"] == {}
    exp_eq3 = (
        100_000.0
        + st3["cum_funding_usd"]
        + st3["cum_hlp_yield_usd"]
        + st3["cum_collateral_yield_usd"]
        + st3["cum_idle_yield_usd"]
        + st3["cum_basis_mtm_usd"]
        - st3["cum_costs_usd"]
    )
    assert st3["equity_usd"] == pytest.approx(exp_eq3, abs=0.05)


def test_r3_crossed_l2_book_does_not_crash_alo_scan_or_paper_tick(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        use_alo_maker_execution=True,
        enforce_settlement_window=False,
    )
    crossed_book = ([(100.05, 10_000.0)], [(99.95, 10_000.0)])
    for is_exit in (False, True):
        q = spa._quote_spot_perp_alo_legs(
            base_symbol="ETH",
            spot_pair="@151",
            direction="forward",
            is_exit=is_exit,
            notional_usd=10_000.0,
            spot_mid_px=100.0,
            perp_mark_px=100.0,
            spot_book=crossed_book,
            perp_book=crossed_book,
            cfg=cfg,
            now_ms=1_796_000_000_000,
        )
        assert q["used_l2_fallback"] is False
        assert q["post_only_safe"] is False
        assert q["halt_reason"] == "crossed_book"
        assert math.isfinite(q["spot_limit_px"]) and q["spot_limit_px"] > 0.0
        assert math.isfinite(q["perp_limit_px"]) and q["perp_limit_px"] > 0.0

    snap = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=100.0, perp_px=100.0, funding_apr=20.0)],
        book_fetcher=lambda _k: crossed_book,
        hlp_summary=(8.0, 1e8),
    )
    assert len(snap.opportunities) == 1
    assert snap.opportunities[0].alo_used_l2_fallback is False
    assert snap.opportunities[0].alo_post_only_safe is False

    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=1_796_000_000_000,
        markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=100.0, perp_px=100.0, funding_apr=20.0)],
        book_fetcher=lambda _k: crossed_book,
        hlp_summary=(8.0, 1e8),
    )
    assert res["status"] == "ok"
    assert res["state"]["positions"] == {}


def test_r3_idle_hlp_sweep_releases_cash_for_portfolio_margin_roe(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=45_000.0,
        enable_idle_hlp_sweep=True,
        idle_sweep_max_hlp_share=0.45,
        idle_sweep_hot_cash_share=0.10,
        enable_portfolio_margin=True,
        require_hlp_hurdle=True,
        require_capital_adjusted_hurdle=False,
        min_clean_streak=1,
        use_tier_based_leverage=True,
        liquid_pair_perp_leverage=3.75,
    )
    t0 = 1_796_000_000_000
    books = lambda _k: _flat_book(100.0, spread_bps=1.0)
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("BTC", "UBTC", spot_pair="@142", spot_px=100.0, perp_px=100.0, funding_apr=30.0)],
        book_fetcher=books,
        hlp_summary=(12.0, 1e8),
    )
    assert "BTC" in r0["state"]["positions"]
    assert r0["state"]["hlp_reserve_usd"] > 44_000.0

    # SOL at 14.0% APR: non-PM net_deposit_apr_pct (~11.05%) < 12.0% hurdle,
    # while PM expected_roe (~12.73%) >= 12.0% hurdle -> must release swept HLP cash and open SOL.
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[
            _mkt("BTC", "UBTC", spot_pair="@142", spot_px=100.0, perp_px=100.0, funding_apr=30.0),
            _mkt("SOL", "SOL", spot_pair="@143", spot_px=100.0, perp_px=100.0, funding_apr=14.0),
        ],
        book_fetcher=books,
        hlp_summary=(12.0, 1e8),
    )
    assert "SOL" in r1["state"]["positions"]
    assert r1["state"]["positions"]["SOL"]["portfolio_margin"] is True
    assert r1["state"]["hlp_reserve_usd"] < 15_000.0


def test_r3_treasury_sweep_100_ticks_preserves_4dp_precision_and_conservation(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.03,
        enable_treasury_auto_sweep=True,
        tier0_lending_apr_pct=5.79,
        hlp_reserve_share=0.10,
        min_clean_streak=1,
    )
    t0 = 1_796_000_000_000
    last_state: dict[str, Any] = {}
    for i in range(100):
        res = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + i * 4 * 3_600_000,
            markets=[],
            hlp_summary=(8.0, 1e8),
        )
        st = res["state"]
        last_state = st
        pnl = (
            st["cum_funding_usd"]
            + st["cum_hlp_yield_usd"]
            + st["cum_collateral_yield_usd"]
            + st["cum_idle_yield_usd"]
            + st["cum_basis_mtm_usd"]
            - st["cum_costs_usd"]
        )
        assert st["equity_usd"] == pytest.approx(100_000.03 + pnl, abs=0.02)
        assert sum(st["risk_telemetry"]["venue_breakdown_usd"].values()) == pytest.approx(st["equity_usd"], abs=0.02)
        assert sum(st["risk_telemetry"]["asset_tier_breakdown_usd"].values()) == pytest.approx(
            st["equity_usd"], abs=0.02
        )

    assert last_state["swept_treasury_usd"] == last_state["pooled_treasury_usd"]
    assert round(last_state["swept_treasury_usd"], 4) == last_state["swept_treasury_usd"]
    assert abs(last_state["swept_treasury_usd"] - round(last_state["swept_treasury_usd"], 2)) > 0.0


def test_f8_spot_perp_unrounded_half_life_ratio_gate_blocks_2_496_and_allows_2_501() -> None:
    bf_zero = lambda _k: _flat_book(2500.0, spread_bps=0.0)

    # 1. Exact 10.0h breakeven (TAKER 5.5 bps one-way -> 11.0 bps RT at 96.36% APR = 1.1 bps/h):
    #    24.96h / 10.0h = 2.496 < 2.5 (rounds to 2.50 at 2dp) -> MUST be rejected!
    cfg_taker = spa.SpotPerpPaperConfig(
        min_half_life_breakeven_ratio=2.5,
        enforce_half_life_gate=True,
        strict_half_life_history_required=True,
        use_alo_maker_execution=False,
    )
    m_reject = _mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.0, perp_px=2500.0, funding_apr=96.36, expected_half_life_hours=24.96)
    m_accept = _mkt("BTC", "UBTC", spot_pair="@142", spot_px=2500.0, perp_px=2500.0, funding_apr=96.36, expected_half_life_hours=25.01)
    snap_taker = spa.scan_spot_perp_opportunities(
        cfg=cfg_taker,
        markets=[m_reject, m_accept],
        book_fetcher=bf_zero,
        hlp_summary=(8.0, 1e8),
    )
    by_taker = {o.base_symbol: o for o in snap_taker.opportunities}
    assert by_taker["ETH"].eligible is False
    assert "half_life_ratio<2.5" in by_taker["ETH"].reject_reason
    assert by_taker["ETH"].half_life_breakeven_ratio == pytest.approx(2.5, abs=0.01)
    assert by_taker["BTC"].eligible is True

    # 2. ALO path (5.48 bps -> raw breakeven ~9.9636h): 24.89h -> raw ratio ~2.498 < 2.5 -> rejected!
    cfg_alo = spa.SpotPerpPaperConfig(
        min_half_life_breakeven_ratio=2.5,
        enforce_half_life_gate=True,
        strict_half_life_history_required=True,
        use_alo_maker_execution=True,
    )
    m_alo_reject = _mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.0, perp_px=2500.0, funding_apr=96.36, expected_half_life_hours=24.89)
    snap_alo = spa.scan_spot_perp_opportunities(
        cfg=cfg_alo,
        markets=[m_alo_reject, m_accept],
        book_fetcher=bf_zero,
        hlp_summary=(8.0, 1e8),
    )
    by_alo = {o.base_symbol: o for o in snap_alo.opportunities}
    assert by_alo["ETH"].eligible is False
    assert "half_life_ratio<2.5" in by_alo["ETH"].reject_reason
    assert by_alo["BTC"].eligible is True


def test_f10_settlement_window_rejects_nan_inf_bool_and_corrupt_state_recovers(tmp_path: Path) -> None:
    for bad_ts in (float("nan"), float("inf"), float("-inf"), True, False, 1e20):
        assert spa.is_good_settlement_entry_window(bad_ts, ewma_confirmed=True) is False  # type: ignore[arg-type]

    sp_dir = tmp_path / "sp_corrupt"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text("{corrupt_json", encoding="utf-8")
    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=spa.SpotPerpPaperConfig(),
        now_ms=1_796_000_000_000,
        markets=[],
        hlp_summary=(8.0, 1e8),
    )
    assert res["status"] == "ok"
    assert res["state"]["equity_usd"] == pytest.approx(100_000.0)


def test_f11_f20_spot_perp_rejects_locked_book_and_halt_reason_even_with_l2_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        use_alo_maker_execution=True,
        alo_urgency=1.0,
    )
    mkt = _mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.0, perp_px=2500.0, funding_apr=40.0, max_lev=20)
    res_locked = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "locked",
        cfg=cfg,
        now_ms=1_796_000_000_000,
        markets=[mkt],
        book_fetcher=lambda _k: ([(2500.0, 100.0)], [(2500.0, 100.0)]),
        hlp_summary=(8.0, 1e8),
    )
    assert res_locked["state"]["positions"] == {}
    assert res_locked["state"]["gate_rejections"]["l2_slippage"] >= 1

    # halt_reason (e.g. tkan_alpha_decayed) must block entry even when used_l2_fallback=True
    from dataclasses import replace as dc_replace
    import hl_quant.hl_mm_avellaneda_stoikov as mm

    orig_passive = mm.compute_passive_execution_quote

    def _halted_passive(*args: Any, **kwargs: Any) -> Any:
        q = orig_passive(*args, **kwargs)
        return dc_replace(q, post_only_safe=False, halt_reason="tkan_alpha_decayed", sz=0.0, notional_usd=0.0)

    monkeypatch.setattr(spa, "compute_passive_execution_quote", _halted_passive)
    alo_fb_halted = spa._quote_spot_perp_alo_legs(
        base_symbol="ETH",
        spot_pair="@151",
        direction="forward",
        is_exit=False,
        notional_usd=5_000.0,
        spot_mid_px=2500.0,
        perp_mark_px=2500.0,
        spot_book=None,
        perp_book=None,
        cfg=cfg,
        now_ms=1_796_000_000_000,
    )
    assert alo_fb_halted["used_l2_fallback"] is True
    assert alo_fb_halted["post_only_safe"] is False
    assert alo_fb_halted["halt_reason"] == "tkan_alpha_decayed"

    res_halt = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "halted",
        cfg=cfg,
        now_ms=1_796_000_000_000,
        markets=[mkt],
        book_fetcher=lambda _k: _flat_book(2500.0, spread_bps=2.0),
        hlp_summary=(8.0, 1e8),
    )
    assert res_halt["state"]["positions"] == {}


def test_f15_f16_pm_deleverage_case_a_case_b_and_unrecoverable_conservation(tmp_path: Path) -> None:
    def _aave_mkt(px: float, max_lev: int = 10, funding_apr: float = 30.0) -> dict[str, Any]:
        return _mkt(
            "AAVE",
            "AAVE",
            spot_pair="@200",
            spot_px=px,
            perp_px=px,
            funding_apr=funding_apr,
            max_lev=max_lev,
            funding_history=[funding_apr] * 12,
        )

    def _bf(px: float) -> Any:
        return lambda _k: _flat_book(px, spread_bps=2.0, depth_usd=1_000_000.0)

    # Case A (hc=0.55, +35% rally) & Case B (hc=0.15, +130% rally)
    for hc, mult, label in [(0.55, 1.35, "case_a"), (0.15, 2.30, "case_b")]:
        cfg_pm = spa.SpotPerpPaperConfig(
            starting_capital_usd=25_000.0,
            slot_equity_usd=24_000.0,
            hlp_reserve_share=0.0,
            min_cash_buffer_share=0.0,
            enable_portfolio_margin=True,
            portfolio_margin_collateral_haircut=hc,
            min_liq_distance_pct=40.0,
            max_tick_nav_jump_pct=200.0,
            min_clean_streak=1,
            require_hlp_hurdle=False,
            require_capital_adjusted_hurdle=False,
            enforce_half_life_gate=False,
            enforce_settlement_window=False,
            use_alo_maker_execution=False,
        )
        t0 = 1_796_000_000_000
        d = tmp_path / label
        spa.run_spot_perp_paper_tick(
            state_dir=d, cfg=cfg_pm, now_ms=t0, markets=[_aave_mkt(100.0)], book_fetcher=_bf(100.0), hlp_summary=(8.0, 1e8)
        )
        r1 = spa.run_spot_perp_paper_tick(
            state_dir=d,
            cfg=cfg_pm,
            now_ms=t0 + 4 * 3_600_000,
            markets=[_aave_mkt(100.0 * mult)],
            book_fetcher=_bf(100.0 * mult),
            hlp_summary=(8.0, 1e8),
        )
        st = r1["state"]
        pos = st["positions"]["AAVE"]
        actions = [tr["action"] for tr in r1["trades_this_tick"]]
        assert "DELEVERAGE" in actions
        assert pos["perp_liq_distance_pct"] >= 40.0
        # Freed spot cash covers perp_margin deficit before free_cash
        assert st["free_cash_usd"] == pytest.approx(0.0, abs=0.01)
        if hc == 0.55:
            assert pos["perp_margin_usd"] > 0.0
        acct_eq = pos["spot_collateral_usd"] + pos["perp_margin_usd"] + st["free_cash_usd"] + st["hlp_reserve_usd"]
        assert abs(st["equity_usd"] - acct_eq) <= 0.01

    # Unrecoverable PM deleverage (num = cur_margin + R <= 0 while still above mmr) -> clean Step 4 close with conservation
    d_unrec = tmp_path / "unrec"
    cfg_open = spa.SpotPerpPaperConfig(
        starting_capital_usd=25_000.0,
        slot_equity_usd=24_000.0,
        hlp_reserve_share=0.0,
        min_cash_buffer_share=0.0,
        enable_portfolio_margin=True,
        portfolio_margin_collateral_haircut=0.0,
        min_liq_distance_pct=40.0,
        max_tick_nav_jump_pct=200.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        use_alo_maker_execution=False,
    )
    cfg_unrec = spa.SpotPerpPaperConfig(
        starting_capital_usd=25_000.0,
        slot_equity_usd=24_000.0,
        hlp_reserve_share=0.0,
        min_cash_buffer_share=0.0,
        enable_portfolio_margin=True,
        portfolio_margin_collateral_haircut=0.0,
        min_liq_distance_pct=40.0,
        max_tick_nav_jump_pct=200.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        use_alo_maker_execution=False,
        use_maker_fees=False,
        spot_taker_fee_bps=80.0,
        perp_taker_fee_bps=40.0,
    )
    t0 = 1_796_000_000_000
    spa.run_spot_perp_paper_tick(
        state_dir=d_unrec,
        cfg=cfg_open,
        now_ms=t0,
        markets=[_aave_mkt(100.0, max_lev=50)],
        book_fetcher=_bf(100.0),
        hlp_summary=(8.0, 1e8),
    )
    st_raw = json.loads((d_unrec / "state.json").read_text(encoding="utf-8"))
    pos_raw = st_raw["positions"]["AAVE"]
    # Set perp_margin_usd so eff_margin > mmr (0.01 * ntl) while cur_margin + R <= 0 (fee_rate = 123 bps > 100 bps mmr)
    ntl = float(pos_raw["perp_notional_usd"])
    pos_raw["spot_notional_usd"] = ntl
    pos_raw["spot_collateral_usd"] = ntl
    pos_raw["pm_collateral_credit_usd"] = ntl
    pos_raw["perp_margin_usd"] = round(-0.9885 * ntl, 4)
    pos_raw["perp_liq_distance_pct"] = 0.15
    pos_raw["effective_perp_leverage"] = round(ntl / (0.0115 * ntl), 3)
    st_raw["free_cash_usd"] = 0.0
    st_raw["equity_usd"] = round(ntl + pos_raw["perp_margin_usd"], 4)
    (d_unrec / "state.json").write_text(json.dumps(st_raw), encoding="utf-8")

    r_unrec = spa.run_spot_perp_paper_tick(
        state_dir=d_unrec,
        cfg=cfg_unrec,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_aave_mkt(100.0, max_lev=50, funding_apr=0.0)],
        book_fetcher=_bf(100.0),
        hlp_summary=(8.0, 1e8),
    )
    st_u = r_unrec["state"]
    assert st_u["positions"] == {}
    close_trs = [tr for tr in r_unrec["trades_this_tick"] if tr["action"] == "CLOSE"]
    assert len(close_trs) == 1
    assert close_trs[0]["reason"].startswith("deleverage_unrecoverable_")
    acct_u = st_u["free_cash_usd"] + st_u["hlp_reserve_usd"]
    assert abs(st_u["equity_usd"] - acct_u) <= 0.01


def test_spot_perp_alo_preserves_one_sided_and_malformed_books_fail_closed(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        use_alo_maker_execution=True,
    )
    bad_books: list[object] = [
        ([], [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], []),
        (None, [(2500.0, 100.0)]),
        ([(2500.0, 100.0)], None),
        "malformed",
        {"bids": [(2500.0, 100.0)], "asks": [(2501.0, 100.0)]},
        ([("bad", 100.0)], [(2500.0, 100.0)]),
        ([(None, 100.0)], [(2500.0, 100.0)]),
        ([100.0], [(2500.0, 100.0)]),
        ([(True, 100.0)], [(2500.0, 100.0)]),
    ]
    for is_exit in (False, True):
        for bk in bad_books:
            q = spa._quote_spot_perp_alo_legs(
                base_symbol="ETH",
                spot_pair="@151",
                direction="forward",
                is_exit=is_exit,
                notional_usd=5_000.0,
                spot_mid_px=2500.5,
                perp_mark_px=2500.5,
                spot_book=bk,  # type: ignore[arg-type]
                perp_book=bk,  # type: ignore[arg-type]
                cfg=cfg,
                now_ms=1_796_000_000_000,
            )
            assert q["post_only_safe"] is False
            assert q["halt_reason"] == "invalid_book"
            assert q["used_l2_fallback"] is False

        for absent_bk in (None, ([], []), (None, None)):
            q_fb = spa._quote_spot_perp_alo_legs(
                base_symbol="ETH",
                spot_pair="@151",
                direction="forward",
                is_exit=is_exit,
                notional_usd=5_000.0,
                spot_mid_px=2500.5,
                perp_mark_px=2500.5,
                spot_book=absent_bk,  # type: ignore[arg-type]
                perp_book=absent_bk,  # type: ignore[arg-type]
                cfg=cfg,
                now_ms=1_796_000_000_000,
            )
            assert q_fb["post_only_safe"] is True
            assert q_fb["halt_reason"] is None
            assert q_fb["used_l2_fallback"] is True

    # Exit path in run_spot_perp_paper_tick must NOT emit crossing ALO quotes on one-sided/malformed books
    t0 = 1_796_000_000_000
    for idx, bk in enumerate(bad_books):
        d = tmp_path / f"sp_exit_{idx}"
        spa.run_spot_perp_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=t0,
            markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.5, perp_px=2500.5, funding_apr=40.0, max_lev=20)],
            book_fetcher=lambda _k: _flat_book(2500.5, spread_bps=2.0),
            hlp_summary=(8.0, 1e8),
        )
        r_close = spa.run_spot_perp_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.5, perp_px=2500.5, funding_apr=-100.0, max_lev=20)],
            book_fetcher=lambda _k, b=bk: b,  # type: ignore[arg-type,return-value]
            hlp_summary=(8.0, 1e8),
        )
        close_trs = [tr for tr in r_close["trades_this_tick"] if tr["action"] == "CLOSE"]
        assert len(close_trs) == 1
        assert close_trs[0]["tif"] == "Ioc"
        assert close_trs[0]["alo_post_only_safe"] is False


@pytest.mark.parametrize("reverse_mode", [False, True])
def test_tier5_spot_perp_f7_monotonicity_forward_and_reverse(tmp_path: Path, reverse_mode: bool) -> None:
    t0 = 1_796_000_000_000

    def _run(sub: Path, seq: list[float]) -> int | None:
        for k, dir_apr in enumerate(seq):
            ts = t0 + k * 2 * 3_600_000
            mkt_apr = (-dir_apr - 5.0) if reverse_mode else dir_apr
            r = spa.run_spot_perp_paper_tick(
                state_dir=sub,
                cfg=spa.SpotPerpPaperConfig(
                    min_clean_streak=1,
                    require_hlp_hurdle=False,
                    require_capital_adjusted_hurdle=False,
                    enforce_half_life_gate=False,
                    enforce_settlement_window=False,
                    enable_reverse_carry=reverse_mode,
                    default_spot_borrow_apr_pct=5.0,
                    min_hold_hours_before_soft_exit=16.0,
                    hard_flip_confirm_ticks=2,
                    ewma_exit_apr_pct=-18.0,
                ),
                now_ms=ts,
                markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.0, perp_px=2500.0, funding_apr=mkt_apr)],
                book_fetcher=lambda _k: _flat_book(2500.0),
                hlp_summary=(8.0, 1e8),
            )
            if k == 0:
                assert "ETH" in r["state"]["positions"]
            elif "ETH" not in r["state"]["positions"]:
                return k
        return None

    warmup = [55.0] * 9
    exit_19 = _run(tmp_path / "m19", warmup + [-18.0, -19.0, -19.0, -19.0])
    exit_35 = _run(tmp_path / "m35", warmup + [-18.0, -35.0, -35.0, -35.0])
    assert exit_19 is not None and exit_35 is not None
    assert exit_35 <= exit_19


def test_tier5_spot_perp_proxy_basis_break_immediate_exit_despite_hard_flip(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        allow_proxy_hedges=True,
        max_proxy_basis_bps=120.0,
        hard_flip_apr_pct=-20.0,
        hard_flip_confirm_ticks=2,
    )
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[_mkt("PAXG", "XAUT0", spot_pair="@999", spot_px=2600.0, perp_px=2600.0, funding_apr=45.0, is_proxy=True)],
        book_fetcher=lambda _k: _flat_book(2600.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "PAXG" in r0["state"]["positions"]
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        markets=[_mkt("PAXG", "XAUT0", spot_pair="@999", spot_px=2600.0, perp_px=2600.0 * 1.019, funding_apr=-25.0, is_proxy=True)],
        book_fetcher=lambda _k: _flat_book(2600.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "PAXG" not in r1["state"]["positions"]
    assert any(str(tr["reason"]).startswith("proxy_basis_break(") for tr in r1["trades_this_tick"] if tr["action"] == "CLOSE")


def test_r3_2_spot_perp_corrupt_inner_position_fields_normal_and_nav_guard(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    t1 = t0 + 4 * 3_600_000
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
    )

    for mode in ("normal", "nav_guard"):
        sdir = tmp_path / mode
        spa.run_spot_perp_paper_tick(
            state_dir=sdir,
            cfg=cfg,
            now_ms=t0,
            markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.0, perp_px=2500.0, funding_apr=45.0)],
            book_fetcher=lambda _k: _flat_book(2500.0),
            hlp_summary=(8.0, 1e8),
        )
        st = json.loads((sdir / "state.json").read_text(encoding="utf-8"))
        st["positions"]["ETH"]["cum_funding_usd"] = float("nan")
        st["positions"]["ETH"]["cum_basis_mtm_usd"] = float("nan")
        st["positions"]["ETH"]["cum_cost_usd"] = "bad"
        (sdir / "state.json").write_text(json.dumps(st), encoding="utf-8")

        apr_t1 = 45.0 if mode == "normal" else 500_000.0
        res = spa.run_spot_perp_paper_tick(
            state_dir=sdir,
            cfg=cfg,
            now_ms=t1,
            markets=[_mkt("ETH", "UETH", spot_pair="@151", spot_px=2500.0, perp_px=2500.0, funding_apr=apr_t1)],
            book_fetcher=lambda _k: _flat_book(2500.0),
            hlp_summary=(8.0, 1e8),
        )
        if mode == "nav_guard":
            assert res["state"]["risk_telemetry"]["nav_guard_triggered"] is True
        assert math.isfinite(float(res["state"]["positions"]["ETH"]["net_pnl_usd"]))
        json.dumps(res["state"], allow_nan=False)







