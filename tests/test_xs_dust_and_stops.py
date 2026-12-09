"""Regression tests for Track 4: XS dust-trade filter, XS per-coin stop-loss, Spot+Perp & HIP-3 unblocking, and 30% APY YAML levers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.common.config_loader import (
    build_autopilot_cli_args_from_config,
    build_optimizer_config_from_config,
    build_treasury_config_from_config,
    load_strategy_config,
)


def _make_xsec_market(
    *,
    now_ms: int,
    n_hours: int = 200,
    seed: int = 42,
    shock_last_24h: dict[str, float] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    rng = np.random.default_rng(seed)
    hour_ms = 3_600_000
    base_hour = ((now_ms // hour_ms) - n_hours) * hour_ms
    coins = ["BTC", "ETH", "SOL", "HYPE", "LINK", "AAVE", "SUI", "DOGE", "XRP", "BNB", "NEAR", "ZEC"]
    true_betas = {
        "BTC": 1.0,
        "ETH": 1.15,
        "SOL": 1.35,
        "HYPE": 1.40,
        "LINK": 1.25,
        "AAVE": 1.20,
        "SUI": 1.50,
        "DOGE": 1.30,
        "XRP": 0.90,
        "BNB": 0.85,
        "NEAR": 1.45,
        "ZEC": 0.95,
    }
    btc_r = rng.normal(0.0, 0.006, size=n_hours)
    shocks = shock_last_24h or {}
    live_ctxs: dict[str, dict[str, Any]] = {}
    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}

    for coin in coins:
        b = true_betas[coin]
        idio = rng.normal(0.0, 0.005, size=n_hours) if coin != "BTC" else np.zeros(n_hours)
        rets = b * btc_r + idio
        if coin in shocks:
            rets[-24:] += shocks[coin] / 24.0
        px = 100.0 * np.exp(np.cumsum(rets))
        bars = []
        f_rows = []
        for i in range(n_hours):
            t_o = base_hour + i * hour_ms
            bars.append({"t": t_o, "T": t_o + hour_ms - 1, "c": float(px[i])})
            f_rows.append({"time": t_o + hour_ms, "fundingRate": 0.0000125, "premium": 0.0001})
        candles_by_coin[coin] = bars
        funding_by_coin[coin] = f_rows
        live_ctxs[coin] = {
            "mark_px": float(px[-1]),
            "oracle_px": float(px[-1]),
            "oi_usd": 50_000_000.0 if coin != "BTC" else 2_000_000_000.0,
            "day_vol_usd": 40_000_000.0 if coin != "BTC" else 5_000_000_000.0,
            "funding_hourly": 0.0000125,
            "impact_spread_bps": 4.0,
        }
    return live_ctxs, candles_by_coin, funding_by_coin


def _flat_book(mid: float, spread_bps: float = 2.0, depth_usd: float = 500_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    bid = mid - half
    ask = mid + half
    sz = depth_usd / max(mid, 1e-6)
    return [(bid, sz)], [(ask, sz)]


# ---------------------------------------------------------------------------
# 1. XS Dust-Trade Filter (< $50 rebalance_resize suppressed)
# ---------------------------------------------------------------------------


def test_xs_dust_resize_filter_suppresses_sub_50_but_keeps_closes_opens_and_flips() -> None:
    positions = {
        "BTC": {"signed_notional_usd": 5_000.0, "btc_beta": 1.0},
        "ETH": {"signed_notional_usd": -5_000.0, "btc_beta": 1.0},
        "XPL": {"signed_notional_usd": 1_000.0, "btc_beta": 1.0},
        "STRK": {"signed_notional_usd": -1_000.0, "btc_beta": 1.0},
        "SOL": {"signed_notional_usd": 2_000.0, "btc_beta": 1.0},
        "SUI": {"signed_notional_usd": -2_000.0, "btc_beta": 1.0},
    }
    planned = {
        "BTC": 5_007.74,     # +$7.74 dust resize -> MUST suppress
        "ETH": -5_003.67,    # -$3.67 dust resize -> MUST suppress
        "XPL": 1_000.31,     # +$0.31 dust resize -> MUST suppress
        "STRK": -1_000.92,   # -$0.92 dust resize -> MUST suppress
        "SOL": 0.0,          # full close -> NEVER suppress
        "SUI": 2_000.0,      # sign flip -> NEVER suppress
        "HYPE": -2_000.0,    # fresh open -> NEVER suppress
    }
    betas = {c: 1.0 for c in planned}
    out = xsec._suppress_dust_resizes(
        planned,
        positions,
        min_rebalance_notional_usd=50.0,
        equity_usd=50_000.0,
        max_net_dollar_frac=0.02,
        betas=betas,
        max_net_beta=0.05,
    )
    assert out["BTC"] == pytest.approx(5_000.0)
    assert out["ETH"] == pytest.approx(-5_000.0)
    assert out["XPL"] == pytest.approx(1_000.0)
    assert out["STRK"] == pytest.approx(-1_000.0)
    assert out["SOL"] == pytest.approx(0.0)
    assert out["SUI"] == pytest.approx(2_000.0)
    assert out["HYPE"] == pytest.approx(-2_000.0)


def test_xs_recenter_concentrates_trim_instead_of_spraying_dust_across_legs() -> None:
    """When recentering a small imbalance across 10 legs, concentrate on largest slack instead of 10 dust trims."""
    planned = {f"L{i}": 2_000.0 + i * 50.0 for i in range(10)}
    planned.update({f"S{i}": -2_000.0 for i in range(10)})
    # Total longs = 22,250, shorts = -20,000 -> net = +2,250 on $50k equity (> $375 limit)
    # Wait: make imbalance $600 so proportional across 10 legs would be ~$45/leg < $50!
    planned = {f"L{i}": 2_060.0 for i in range(10)}
    planned.update({f"S{i}": -2_000.0 for i in range(10)})
    # Net = +$600 (> 0.75% of $50k = $375). tol_usd = $93.75 -> take = $506.25.
    # Proportional across 10 legs = $50.62 -> slightly decrease to $520 net so take = $426.25 (~$42.6/leg < $50).
    planned["L0"] = 1_980.0  # Net = 9*2060 + 1980 - 20000 = +520
    out = xsec._project_post_deadband_targets(
        planned,
        planned,
        [],
        equity_usd=50_000.0,
        max_net_delta_frac=0.0075,
        min_position_notional_usd=250.0,
        min_rebalance_notional_usd=50.0,
    )
    changed_deltas = [abs(out[c] - planned[c]) for c in planned if abs(out[c] - planned[c]) > 1e-6]
    assert len(changed_deltas) == 1  # single clean concentrated trim instead of 10 dust trades!
    assert changed_deltas[0] >= 50.0
    assert abs(sum(out.values())) <= 0.0075 * 50_000.0 + 1e-3


# ---------------------------------------------------------------------------
# 2. XS Per-Coin Tail Stop-Loss & Cooldown
# ---------------------------------------------------------------------------


def test_xs_per_coin_stop_loss_closes_tail_loser_immediately_and_enforces_cooldown(tmp_path: Path) -> None:
    """Short leg breaching -450 bps MTM closes immediately on inter-rebalance tick with 6h cooldown."""
    t0 = 1_796_256_000_000
    ctxs, candles, funding = _make_xsec_market(
        now_ms=t0,
        shock_last_24h={"SOL": +0.18, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12},
    )
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    cfg = xsec.XSecAlphaConfig(
        starting_capital_usd=50_000.0,
        target_gross_leverage=1.5,
        rebalance_interval_hours=12.0,
        min_tick_interval_ms=60_000,
        per_coin_stop_loss_bps=450.0,
        per_coin_stop_cooldown_hours=6.0,
        min_rebalance_notional_usd=50.0,
        max_tick_nav_jump_pct=10.0,
    )

    r0 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t0,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert "SOL" in r0["state"]["positions"]
    assert r0["state"]["positions"]["SOL"]["side"] == "short"
    sol_entry_px = r0["state"]["positions"]["SOL"]["entry_px"]

    # +1h (inter-rebalance tick): SOL rallies +6.0% (-600 bps on short, worse than -450 bps stop-loss!)
    t1 = t0 + 3_600_000
    ctxs1 = {k: dict(v) for k, v in ctxs.items()}
    ctxs1["SOL"]["mark_px"] = sol_entry_px * 1.06
    r1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs1,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert "SOL" not in r1["state"]["positions"]
    assert len(r1["state"]["positions"]) >= 6  # healthy positions remain open
    sol_closes = [tr for tr in r1["trades"] if tr["coin"] == "SOL" and tr["action"] == "CLOSE"]
    assert len(sol_closes) == 1
    assert sol_closes[0]["exit_reason"] == "per_coin_stop_loss"
    assert r1["state"]["stop_loss_triggers_count"] == 1
    assert r1["state"]["stop_loss_cooldowns"]["SOL"] == t1 + 6 * 3_600_000
    # Zero dust resize trades (< $50) even if recentering triggered after closing SOL
    for tr in r1["trades"]:
        if tr["action"] == "REBALANCE":
            assert tr["notional_usd"] >= 50.0

    # +2h after stop (still inside 6h cooldown): force rebalance MUST NOT re-enter SOL!
    t2 = t1 + 2 * 3_600_000
    ctxs2, candles2, funding2 = _make_xsec_market(
        now_ms=t2,
        shock_last_24h={"SOL": +0.25, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12},
    )
    for k in ctxs2:
        ctxs2[k]["mark_px"] = ctxs1[k]["mark_px"]
    r2 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t2,
        live_ctxs=ctxs2,
        candles_by_coin=candles2,
        funding_by_coin=funding2,
        force_rebalance=True,
    )
    assert "SOL" not in r2["state"]["positions"]
    assert r2["state"]["last_signal_meta"]["rejected"].get("SOL") == "stop_loss_cooldown"

    # +7h after stop (cooldown expired): SOL is eligible again!
    t3 = t1 + 7 * 3_600_000
    ctxs3, candles3, funding3 = _make_xsec_market(
        now_ms=t3,
        shock_last_24h={"SOL": +0.25, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12},
    )
    for k in ctxs3:
        ctxs3[k]["mark_px"] = ctxs1[k]["mark_px"]
    r3 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t3,
        live_ctxs=ctxs3,
        candles_by_coin=candles3,
        funding_by_coin=funding3,
        force_rebalance=True,
    )
    assert "SOL" not in r3["state"]["stop_loss_cooldowns"]
    assert "SOL" in r3["state"]["positions"]


def test_xs_nav_guard_glitch_does_not_false_trigger_per_coin_stop_loss(tmp_path: Path) -> None:
    """Single-tick extreme quote glitch caught by NAV sanity guard MUST NOT stop out positions."""
    t0 = 1_796_256_000_000
    ctxs, candles, funding = _make_xsec_market(
        now_ms=t0,
        shock_last_24h={"SOL": +0.18, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12},
    )
    s_dir = tmp_path / "hl_xsec_nav"
    cfg = xsec.XSecAlphaConfig(
        starting_capital_usd=50_000.0,
        target_gross_leverage=1.5,
        max_tick_nav_jump_pct=5.0,
        per_coin_stop_loss_bps=450.0,
    )
    r0 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir, cfg=cfg, now_ms=t0, live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding
    )
    assert "SOL" in r0["state"]["positions"]
    # Corrupt SOL mark by 3x -> triggers NAV guard rollback (> 5% NAV jump) -> SOL stays open!
    ctxs_bad = {k: dict(v) for k, v in ctxs.items()}
    ctxs_bad["SOL"]["mark_px"] *= 3.0
    r1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        live_ctxs=ctxs_bad,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert r1["tick"]["nav_guard_triggered"] is True
    assert "SOL" in r1["state"]["positions"]
    assert r1["state"]["stop_loss_triggers_count"] == 0


# ---------------------------------------------------------------------------
# 3. Spot+Perp Blue-Chip Soft Starter & Saturated-HLP ROE Hurdle Fix
# ---------------------------------------------------------------------------


def test_spot_perp_bluechip_soft_starter_unblocks_streak1_while_alts_wait(tmp_path: Path) -> None:
    """Blue-chip majors (HYPE/BTC) deploy at 0.50x starter clip on streak=1 when carry+basis pass hurdle; alts still wait for streak=2."""
    t0 = 1_796_256_000_000 + 20 * 60_000  # :20 past hour (clean settlement window)
    # Seed state with saturated HLP (25% of $100k = $25k) so opportunity cost is Tier-0 (5.5%), not HLP (12%)
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "hlp_reserve_usd": 25_000.0,
                "free_cash_usd": 75_000.0,
                "positions": {},
                "clean_streaks": {},
                "last_tick_ms": 0,
            }
        ),
        encoding="utf-8",
    )
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        hlp_reserve_share=0.15,
        max_hlp_reserve_share=0.25,
        slot_equity_usd=14_000.0,
        min_clean_streak=2,
        min_streak_spacing_hours=1.0,
        use_tier_based_leverage=True,
        enable_portfolio_margin=True,
        enable_yield_bearing_collateral=True,
        use_24h_ewma_roe_hurdle=True,
        require_capital_adjusted_hurdle=True,
        require_hlp_hurdle=True,
        enable_idle_hlp_sweep=True,
        idle_sweep_max_hlp_share=0.25,
        hurdle_amortization_days=14.0,
        locked_roe_buffer_apr_pct=2.0,
        min_roe_excess_over_reserve_apr_pct=4.0,
        tier0_lending_apr_pct=5.5,
        enforce_settlement_window=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
    )
    mkts = [
        # Blue-chip HYPE at 13.5% APR + 3% kHYPE collateral yield -> easily beats ~10.4% locked ROE hurdle!
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 25.0,
            "spot_day_vol_usd": 40_000_000.0,
            "perp_mark_px": 25.01,
            "perp_oracle_px": 25.0,
            "funding_rate_h": 13.5 / (spa.HOURS_PER_YEAR * 100.0),
            "perp_day_vol_usd": 200_000_000.0,
            "perp_oi_usd": 150_000_000.0,
        },
        # Non-blue-chip alt NEAR at 18% APR -> must STILL wait for streak=2!
        {
            "base_symbol": "NEAR",
            "spot_pair": "@200",
            "spot_token": "ONEAR",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 5.0,
            "spot_day_vol_usd": 5_000_000.0,
            "perp_mark_px": 5.002,
            "perp_oracle_px": 5.0,
            "funding_rate_h": 18.0 / (spa.HOURS_PER_YEAR * 100.0),
            "perp_day_vol_usd": 30_000_000.0,
            "perp_oi_usd": 15_000_000.0,
        },
    ]

    def _books(k: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if k in ("HYPE", "@107"):
            return _flat_book(25.0, spread_bps=1.0)
        return _flat_book(5.0, spread_bps=1.0)

    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=_books,
        hlp_summary=(12.0, 150_000_000.0),
    )
    assert "HYPE" in res["state"]["positions"]
    # Starter clip is 0.50x of $14,000 = $7,000 equity -> notional ~ $6,363 under PM
    assert res["state"]["positions"]["HYPE"]["spot_notional_usd"] <= 7_200.0
    assert "NEAR" not in res["state"]["positions"]


# ---------------------------------------------------------------------------
# 4. HIP-3 Soft-Persistence Starter & Oracle/L2 Calibration
# ---------------------------------------------------------------------------


def _hip3_mkt(
    dex: str,
    base: str,
    mark: float,
    apr: float,
    *,
    oracle: float | None = None,
    only_isolated: bool = False,
    growth_mode: bool = True,
) -> hip3.Hip3BuilderMarket:
    ora = mark if oracle is None else oracle
    return hip3.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex,
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark,
        oracle_px=ora,
        basis_vs_oracle_bps=(mark - ora) / max(ora, 1e-9) * 1e4,
        funding_rate_h=apr / (hip3.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=5_000_000.0,
        oi_usd=2_000_000.0,
        only_isolated=only_isolated,
        max_leverage=10,
        growth_mode=growth_mode,
        deployer_fee_scale=1.0,
        est_taker_fee_bps=0.9 if growth_mode else 4.5,
        est_maker_fee_bps=0.3 if growth_mode else 1.5,
    )


def test_hip3_unblocks_streak1_starter_equity_oracle_13_7bps_and_l2_slip_7_9bps(tmp_path: Path) -> None:
    """HIP-3 ALO Growth Mode unlocks AAPL (23% streak=1), CBRS (28.4% ora=13.7bps), UNITREE (29.5% slip=7.9bps) while blocking ora>15bps."""
    # Regular US market hours: Wednesday 2026-12-02 16:00 UTC (11:00 ET)
    t_reg = int(datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        max_slots=5,
        slot_notional_usd=5_000.0,
        min_clean_streak=2,
        entry_apr_pct=20.0,
        max_oracle_div_bps=8.5,  # matches run_hl_hip3_paper_tick.py CLI default!
        max_median_oracle_div_bps=8.5,
        max_payback_hours=48.0,
        require_growth_mode=True,
        use_taker_fees=False,
        use_passive_alo=True,
        block_off_hours_entries=True,
        min_half_life_to_breakeven_ratio=0.0,
        min_roe_excess_over_reserve_apr_pct=0.0,
    )
    mkts = [
        # AAPL: 23% APR, streak=1, tight oracle -> opens at 0.35x soft starter ($1,750)!
        _hip3_mkt("io", "AAPL", 200.0, 28.0),
        _hip3_mkt("xyz", "AAPL", 200.0, 5.0),
        # CBRS: 28.4% APR, ora=13.7 bps (> 8.5, <= 15.0) -> unblocked cleanly!
        _hip3_mkt("io", "CBRS", 100.0, 33.4, oracle=100.137),
        _hip3_mkt("xyz", "CBRS", 100.0, 5.0, oracle=100.0),
        # UNITREE: 29.5% APR, +8 bps favorable mark basis, ~7.9 bps L2 slip (> 6 bps legacy cap, <= 10 bps) -> unblocked!
        _hip3_mkt("io", "UNITREE", 100.08, 34.5, oracle=100.0),
        _hip3_mkt("xyz", "UNITREE", 100.0, 5.0, oracle=100.0),
        # TOOTHIN: 29.5% APR, +14 bps basis, ~12.5 bps L2 slip (> 10.0 bps ceiling) -> MUST STAY BLOCKED!
        _hip3_mkt("io", "TOOTHIN", 100.14, 34.5, oracle=100.0),
        _hip3_mkt("xyz", "TOOTHIN", 100.0, 5.0, oracle=100.0),
        # BADORA: 40% APR, ora=18.5 bps (> 15.0 bps hard safety ceiling) -> MUST STAY BLOCKED!
        _hip3_mkt("io", "BADORA", 100.0, 45.0, oracle=100.185),
        _hip3_mkt("xyz", "BADORA", 100.0, 5.0, oracle=100.0),
    ]

    def _books(sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if "AAPL" in sym:
            return _flat_book(200.0, spread_bps=2.0)
        if sym == "io:UNITREE":
            return _flat_book(100.08, spread_bps=7.9)
        if sym == "xyz:UNITREE":
            return _flat_book(100.0, spread_bps=7.9)
        if sym == "io:TOOTHIN":
            return _flat_book(100.14, spread_bps=12.5)
        if sym == "xyz:TOOTHIN":
            return _flat_book(100.0, spread_bps=12.5)
        return _flat_book(100.0, spread_bps=2.0)

    res = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_unblock",
        cfg=cfg,
        now_ms=t_reg,
        markets=mkts,
        book_fetcher=_books,
    )
    pos = res["state"]["positions"]
    assert "AAPL" in pos
    assert pos["AAPL"]["entry_mode"] == "soft_persistence_starter"
    assert pos["AAPL"]["leg_notional_usd"] == pytest.approx(5_000.0 * 0.35)
    assert "CBRS" in pos
    assert "UNITREE" in pos
    assert "TOOTHIN" not in pos
    assert "BADORA" not in pos
    assert res["gated_stats"]["skipped_oracle"] >= 1
    assert res["gated_stats"]["skipped_l2_slip"] >= 1


# ---------------------------------------------------------------------------
# 5. Declarative YAML 30% APY Levers & Yield Stack Utilization
# ---------------------------------------------------------------------------


def test_declarative_yaml_30_apy_levers_and_autopilot_yield_stack_budget() -> None:
    """YAML levers unlock 2.5x neutral gross, 50% Yield Stack (5x10%), and 0% floor for bleeding xsec_alpha."""
    opt = build_optimizer_config_from_config()
    assert opt.max_gross_leverage == pytest.approx(2.50)
    assert opt.min_trade_notional_usd == pytest.approx(50.0)
    assert opt.max_net_dollar_frac == pytest.approx(0.02)
    assert opt.max_net_beta == pytest.approx(0.03)
    assert opt.max_coin_weight == pytest.approx(0.15)

    treasury = build_treasury_config_from_config()
    assert treasury.max_yield_stack_weight == pytest.approx(0.50)
    assert treasury.min_yield_stack_liq_buffer_pct == pytest.approx(25.0)

    ap_doc = load_strategy_config("autopilot")
    vf = ap_doc["value_flags"]
    assert vf["min-xsec-alpha-weight"]["default"] == "0.06"
    assert vf["max-yield-stack-weight"]["default"] == "0.50"
    assert vf["max-single-protocol-yield-stack-weight"]["default"] == "0.10"
    assert vf["max-hip3-weight"]["default"] == "0.12"
    assert vf["max-xs-cluster-weight"]["default"] == "0.48"
    assert vf["min-lookthrough-tier0-weight"]["default"] == "0.15"
    assert vf["max-directional-weight"]["default"] == "0.05"

    cli_args = build_autopilot_cli_args_from_config(environ={})
    assert cli_args[cli_args.index("--max-yield-stack-weight") + 1] == "0.50"
    assert cli_args[cli_args.index("--max-single-protocol-yield-stack-weight") + 1] == "0.10"
    assert cli_args[cli_args.index("--min-xsec-alpha-weight") + 1] == "0.06"

    # Verify Autopilot effective Yield Stack cap scales from 25% (5x5%) to 50% (5x10%) across 5 healthy protocols
    t0_info = {
        "apr_pct": 5.5,
        "yield_stack_healthy": True,
        "yield_stack_apr_pct": 11.2,
        "yield_stack_protocol_aprs": {
            "felix": 10.5,
            "hyperlend": 11.0,
            "liminal": 12.0,
            "morpho": 11.4,
            "pendle": 11.1,
        },
    }
    ap_cfg = ap.AutopilotConfig(
        max_yield_stack_weight=0.50,
        max_single_protocol_yield_stack_weight=0.10,
        min_xsec_alpha_weight=0.0,
    )
    eff_ys_cap = ap._effective_yield_stack_cap(ap_cfg, t0_info)
    assert eff_ys_cap == pytest.approx(0.50)
    blended_ys_apr, proto_weights = ap._compute_yield_stack_blended_apr(ap_cfg, t0_info, eff_ys_cap)
    assert blended_ys_apr >= 10.5
    assert sum(proto_weights.values()) == pytest.approx(0.50, abs=1e-4)
    assert all(w <= 0.10 + 1e-6 for w in proto_weights.values())
