"""Regression tests for Wave-6 PR B (Carry gates, Stat-Arb, MM/T-KAN sync, Testnet executor)."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as ex
from hl_quant import scheduler as sched

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Item #8: HIP-3 US_OVERNIGHT gate + scheduler CLI roundtrip
# ---------------------------------------------------------------------------


def _hip3_pair_markets(
    base: str,
    *,
    spread_apr_pct: float = 65.0,
    oracle_divergence_bps: float = 4.0,
) -> list[hip3.Hip3BuilderMarket]:
    short_ora = 100.0
    long_ora = 100.0 * (1.0 + oracle_divergence_bps / 10_000.0)
    return [
        hip3.Hip3BuilderMarket(
            dex="xyz",
            dex_full_name="xyz",
            full_symbol=f"xyz:{base}",
            base_symbol=base,
            mark_px=100.02,
            oracle_px=short_ora,
            basis_vs_oracle_bps=2.0,
            funding_rate_h=spread_apr_pct / 100.0 / 8760.0,
            funding_apr_pct=spread_apr_pct,
            day_vol_usd=10_000_000.0,
            oi_usd=5_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
            deployer_fee_scale=1.0,
            est_taker_fee_bps=0.9,
            est_maker_fee_bps=0.3,
        ),
        hip3.Hip3BuilderMarket(
            dex="io",
            dex_full_name="io",
            full_symbol=f"io:{base}",
            base_symbol=base,
            mark_px=100.0,
            oracle_px=long_ora,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=10_000_000.0,
            oi_usd=5_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
            deployer_fee_scale=1.0,
            est_taker_fee_bps=0.9,
            est_maker_fee_bps=0.3,
        ),
    ]


def test_hip3_liquid_us_overnight_allows_clean_equity_and_blocks_weekend_maintenance_krx(
    tmp_path: Path,
) -> None:
    # Mon Dec 7 2026 02:00 ET = 07:00 UTC -> US_OVERNIGHT (post-23x5 start)
    ts_ovn_ms = int(datetime(2026, 12, 7, 7, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Sat Dec 12 2026 15:00 UTC -> US_WEEKEND
    ts_wknd_ms = int(datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Mon Dec 7 2026 20:30 ET = Tue Dec 8 01:30 UTC -> US_MAINTENANCE
    ts_maint_ms = int(datetime(2026, 12, 8, 1, 30, tzinfo=timezone.utc).timestamp() * 1000)

    assert hip3.classify_ny_tradfi_session(ts_ovn_ms) == "US_OVERNIGHT"
    assert hip3.classify_ny_tradfi_session(ts_wknd_ms) == "US_WEEKEND"
    assert hip3.classify_ny_tradfi_session(ts_maint_ms) == "US_MAINTENANCE"

    book_fn = lambda _s: ([(99.99, 5000.0)], [(100.01, 5000.0)])  # noqa: E731
    cfg = hp.Hip3PaperConfig(
        min_clean_streak=1,
        min_streak_spacing_hours=0.0,
        min_half_life_to_breakeven_ratio=0.0,
        use_ewma_entry_gate=False,
        allow_liquid_us_overnight_entries=True,
        liquid_us_overnight_max_oracle_div_bps=10.0,
        liquid_us_overnight_min_spread_apr_pct=50.0,
        max_oracle_div_bps=15.0,
        max_median_oracle_div_bps=15.0,
        require_growth_mode=True,
    )

    # 1) Clean US equity (NVDA) during US_OVERNIGHT opens
    r_ok = hp.run_hip3_paper_tick(
        client=None,
        state_dir=tmp_path / "ovn_ok",
        cfg=cfg,
        now_ms=ts_ovn_ms,
        markets=_hip3_pair_markets("NVDA", spread_apr_pct=65.0, oracle_divergence_bps=4.0),
        book_fetcher=book_fn,
    )
    assert "NVDA" in r_ok["state"]["positions"]

    # 2) Low-carry (<50% APR), wide-oracle (>10 bps), KRX equity (SKHX), weekend, and maintenance stay blocked
    blocked_mkts = (
        _hip3_pair_markets("AMD", spread_apr_pct=35.0, oracle_divergence_bps=3.0)
        + _hip3_pair_markets("TSLA", spread_apr_pct=75.0, oracle_divergence_bps=12.0)
        + _hip3_pair_markets("SKHX", spread_apr_pct=85.0, oracle_divergence_bps=2.0)
    )
    r_blk = hp.run_hip3_paper_tick(
        client=None,
        state_dir=tmp_path / "ovn_blk",
        cfg=cfg,
        now_ms=ts_ovn_ms,
        markets=blocked_mkts,
        book_fetcher=book_fn,
    )
    assert r_blk["state"]["positions"] == {}

    for label, ts_bad in (("wknd", ts_wknd_ms), ("maint", ts_maint_ms)):
        r_bad = hp.run_hip3_paper_tick(
            client=None,
            state_dir=tmp_path / f"blk_{label}",
            cfg=cfg,
            now_ms=ts_bad,
            markets=_hip3_pair_markets("NVDA", spread_apr_pct=90.0, oracle_divergence_bps=2.0),
            book_fetcher=book_fn,
        )
        assert r_bad["state"]["positions"] == {}


def test_hip3_scheduler_cli_roundtrip_wave6_pr_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hip3_cli = _load_script("scripts/analytics/run_hl_hip3_paper_tick.py", "run_hl_hip3_prb_test")
    (tmp_path / "paper" / "hl_hip3_paper").mkdir(parents=True, exist_ok=True)
    jobs = {j.name: j for j in sched.build_job_specs()}
    hp_cmd = jobs["hip3_paper"].build_command(ROOT, tmp_path, False)
    captured: dict[str, Any] = {}

    def _fake_tick(_client: Any, *, state_dir: Path, cfg: hp.Hip3PaperConfig, **_kw: Any) -> dict[str, Any]:
        captured["cfg"] = cfg
        return {"status": "ok", "state": {"equity_usd": 50_000.0, "positions": {}}, "trades_this_tick": []}

    monkeypatch.setattr(hip3_cli.hp, "run_hip3_paper_tick", _fake_tick)
    monkeypatch.setattr(hip3_cli.hp, "format_hip3_paper_markdown", lambda _r: "ok")
    res = CliRunner().invoke(hip3_cli.app, hp_cmd[2:])
    assert res.exit_code == 0, res.output
    cfg: hp.Hip3PaperConfig = captured["cfg"]
    assert cfg.child_clip_usd == pytest.approx(2000.0)
    assert cfg.enable_concave_child_slicing is True
    assert cfg.enable_underwater_roe_exit is True
    assert cfg.allow_liquid_us_overnight_entries is True


# ---------------------------------------------------------------------------
# Item #9: CEXxDEX underwater ROE exit (min of EWMA & inst after 24h) + Carry Risk Monitor
# ---------------------------------------------------------------------------


def test_cexdex_underwater_roe_uses_min_ewma_and_inst_after_24h(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    state_dir = tmp_path / "cex_dex_uw"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Pre-seed an open position held 26h with high lagging EWMA (+30% APR) but collapsed live spread (+1% APR)
    seed_state = {
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "free_cash_usd": 42_000.0,
        "positions": {
            "ARB": {
                "coin": "ARB",
                "cex_venue": "okx",
                "hl_sign": -1.0,
                "cex_sign": 1.0,
                "qty": 8_000.0,
                "entry_hl_px": 1.0,
                "entry_cex_px": 1.0,
                "last_hl_px": 1.0,
                "last_cex_px": 1.0,
                "leg_notional_usd": 8_000.0,
                "margin_locked_usd": 8_000.0,
                "entry_spread_apr_pct": 30.0,
                "ewma_spread_apr_pct": 30.0,
                "live_spread_apr_pct": 1.0,
                "entry_cost_usd": 3.0,
                "est_exit_cost_usd": 3.0,
                "cum_cost_usd": 3.0,
                "cum_funding_usd": 10.0,
                "payback_achieved": True,
                "hours_held": 26.0,
                "opened_ms": t0 - 26 * 3_600_000,
                "last_accrual_ms": t0,
            }
        },
        "last_tick_ms": t0,
        "persistence_streaks": {},
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")
    cfg = cdp.CexDexPaperConfig(
        enable_underwater_roe_exit=True,
        underwater_roe_exit_min_hold_hours=12.0,
        underwater_roe_exit_gap_apr_pct=0.5,
        underwater_roe_exit_cost_mult=1.5,
        exit_confirm_ticks=2,
        min_streak_spacing_hours=1.0,
        reserve_benchmark_apr_pct=10.0,
        enforce_cex_settlement_clock=False,
        enable_settlement_timing_overlay=False,
    )
    hl_q = {"ARB": cds.DexMarketQuote("hyperliquid", "ARB", "ARB", 1.0, 1.0 / 876_000.0, 1.0, 1e8, 2e7, 1.0)}
    cex_q = {"okx": {"ARB": cds.DexMarketQuote("okx", "ARB", "ARB", 1.0, 0.0, 0.0, 1e8, 2e7, 1.0)}}
    mock_book = lambda _v, _c: ([(0.9999, 50_000.0)], [(1.0001, 50_000.0)])  # noqa: E731

    # Tick 1 (after 1.5h): 1st confirmation tick -> must NOT whipsaw close yet
    r1 = cdp.run_cex_dex_paper_tick(
        client=None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + int(1.5 * 3_600_000),
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=mock_book,
        exit_only=True,
    )
    assert "ARB" in r1["state"]["positions"]

    # Tick 2 (after 3.0h): 2nd spaced confirmation tick -> closes via underwater_roe_exit even while EWMA still > 10%
    r2 = cdp.run_cex_dex_paper_tick(
        client=None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + int(3.0 * 3_600_000),
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=mock_book,
        exit_only=True,
    )
    assert "ARB" not in r2["state"]["positions"]
    assert any("underwater_roe_exit" in str(t.get("reason") or "") for t in r2["trades_this_tick"])


def test_carry_risk_monitor_forwards_matching_scheduler_exit_flags(tmp_path: Path) -> None:
    crm = _load_script("scripts/analytics/run_hl_carry_risk_monitor.py", "run_hl_crm_prb_test")
    cmds = dict(crm.build_sleeve_commands(ROOT, tmp_path / "paper"))
    cx_cmd = cmds["cex_dex_paper"]
    assert "--cex-entry-blackout-min" in cx_cmd and "15.0" in cx_cmd
    assert "--cex-soft-exit-blackout-min" in cx_cmd and "25.0" in cx_cmd
    assert "--min-streak-spacing-hours" in cx_cmd and "1.35" in cx_cmd
    assert "--underwater-roe-exit-gap-apr-pct" in cx_cmd and "0.5" in cx_cmd
    assert "--streak-decay-hysteresis" in cx_cmd
    hp_cmd = cmds["hip3_paper"]
    assert "--underwater-roe-exit" in hp_cmd
    assert "--min-payback-hold-mult" in cmds["spot_perp_paper"]
    assert "--min-payback-hold-mult" in cmds["cross_dex_paper"]


# ---------------------------------------------------------------------------
# Item #10: Micro-Alpha universal economic EV spread gate
# ---------------------------------------------------------------------------


def test_micro_alpha_economic_spread_gate_tier1_tier2_missing_and_scaling(tmp_path: Path) -> None:
    # UTC :56:30 (inside pre-settlement entry window)
    ts_entry_ms = int(datetime(2026, 12, 7, 12, 56, 30, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = mapaper.MicroAlphaPaperConfig(
        enable_economic_spread_gate=True,
        settlement_max_spread_bps=25.0,
        settlement_spread_ev_mult=2.0,
        settlement_wide_spread_scale_bps=10.0,
        settlement_wide_spread_slot_scale=0.50,
        fail_closed_missing_bbo_spread=True,
        settlement_slot_notional_usd=6_000.0,
        settlement_alo_rt_cost_bps=3.0,
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_1m_bps=1.0,
        settlement_min_capture_5m_bps=1.0,
        settlement_min_abs_apr_pct=0.0,
        settlement_beta_hedge=False,
        settlement_enable_residual_vol_sizing=False,
        settlement_min_snr=0.0,
        h2_bounce_enabled=False,
    )

    def _row(coin: str, fund_bps: float) -> dict[str, Any]:
        return {
            "coin": coin,
            "mark_px": 100.0,
            "open_interest_usd": 20_000_000.0,  # Tier-1 OI!
            "funding_hourly_bps": fund_bps,
            "receiver_side": "short",
            "net_capture_1m_bps": fund_bps - 3.0,
            "net_capture_5m_bps": fund_bps - 3.0,
            "round_trip_maker_bps": 3.0,
        }

    # 1) Missing BBO spread fails closed; >25 bps hard-capped; |fund| < 2*(spread+3) rejected;
    #    wide spread 14 bps with |fund|=40 bps (>= 2*(14+3)=34) enters at 0.5x scale ($3,000)!
    rows = [
        _row("MISS", 30.0),
        _row("HUGE", 100.0),
        _row("LOWEV", 20.0),
        _row("GOODW", 40.0),
    ]
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_gate",
        cfg=cfg,
        now_ms=ts_entry_ms,
        live_funding_micro_rows=rows,
        live_marks={"MISS": 100.0, "HUGE": 100.0, "LOWEV": 100.0, "GOODW": 100.0},
        live_funding_hourly_bps={"MISS": 30.0, "HUGE": 100.0, "LOWEV": 20.0, "GOODW": 40.0},
        live_oi_usd={"MISS": 20e6, "HUGE": 20e6, "LOWEV": 20e6, "GOODW": 20e6},
        live_bbo_spread_bps={"HUGE": 30.0, "LOWEV": 8.0, "GOODW": 14.0},
    )
    pos = res["state"]["settlement_positions"]
    assert set(pos.keys()) == {"GOODW"}
    assert float(pos["GOODW"]["notional_usd"]) == pytest.approx(3_000.0, rel=1e-3)
    recent_rejs = res["state"].get("recent_gate_rejections") or []
    rej_by_sym = {str(r.get("symbol")): str(r.get("detail") or "") for r in recent_rejs}
    assert "missing_live_bbo_spread" in rej_by_sym.get("MISS", "")
    assert "30.00bps>25.0bps" in rej_by_sym.get("HUGE", "")
    assert "20.00bps<2.0x" in rej_by_sym.get("LOWEV", "")


# ---------------------------------------------------------------------------
# Item #11: Spot+Perp / Cross-DEX / Boros min_payback_hold_mult & Boros 28d floor
# ---------------------------------------------------------------------------


def test_spot_perp_payback_hold_mult_and_ewma_requires_both_samples_and_hold(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    books = lambda _s: ([(99.99, 1000.0)], [(100.01, 1000.0)])  # noqa: E731

    def _mkt(apr: float) -> dict[str, Any]:
        return {
            "base_symbol": "SOL",
            "spot_pair": "@143",
            "spot_token": "SOL",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 100.0,
            "perp_mark_px": 100.0,
            "perp_oracle_px": 100.0,
            "funding_rate_h": apr / 100.0 / 8760.0,
            "spot_day_vol_usd": 2e7,
            "perp_day_vol_usd": 1e8,
            "perp_oi_usd": 5e7,
        }

    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        min_streak_spacing_hours=0.0,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        enable_two_tier_exit_hysteresis=False,
        min_hold_hours_before_soft_exit=16.0,
        min_payback_hold_mult=1.5,
        ewma_exit_apr_pct=-10.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-80.0,
        exit_confirm_ticks=10,
        payback_bleed_exit_cost_ratio=0.0,
    )
    d = tmp_path / "sp_pb"
    # Open at +20% APR (~11 bps RT cost -> payback ~48h -> 1.5x = 72h hold floor!)
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=d, cfg=cfg, now_ms=t0, markets=[_mkt(20.0)], book_fetcher=books, hlp_summary=(8.0, 1e8)
    )
    assert "SOL" in r0["state"]["positions"]

    # After 3 ticks (12h total, ewma_8h_samples >= 2, ewma <= -10%), must NOT exit prematurely before hold floor
    for h in (4, 8, 12):
        r_mid = spa.run_spot_perp_paper_tick(
            state_dir=d,
            cfg=cfg,
            now_ms=t0 + h * 3_600_000,
            markets=[_mkt(-22.0)],
            book_fetcher=books,
            hlp_summary=(8.0, 1e8),
        )
    assert "SOL" in r_mid["state"]["positions"]


def test_boros_payback_hold_mult_and_scheduler_28d_maturity(tmp_path: Path) -> None:
    jobs = {j.name: j for j in sched.build_job_specs()}
    br_cmd = jobs["boros_paper"].build_command(ROOT, tmp_path, False)
    idx_ttm = br_cmd.index("--min-days-to-maturity")
    assert br_cmd[idx_ttm + 1] == "10.0"
    idx_pb = br_cmd.index("--min-payback-hold-mult")
    assert br_cmd[idx_pb + 1] == "1.5"

    # Verify Boros early inversion exit respects min(72h, 1.5 * min_payback_hours_at_entry)
    t0 = 1_796_000_000_000
    d = tmp_path / "boros_pb"
    d.mkdir(parents=True, exist_ok=True)
    seed = {
        "starting_capital_usd": 25_000.0,
        "equity_usd": 25_000.0,
        "last_tick_ms": t0,
        "positions": {
            "m1": {
                "market_id": "m1",
                "symbol": "HL-ETH-YU",
                "underlying": "ETH",
                "venue": "hyperliquid",
                "side": "short_yu",
                "notional_usd": 10_000.0,
                "collateral_posted_usd": 2_500.0,
                "margin_locked_usd": 2_500.0,
                "entry_fixed_apr_pct": 12.0,
                "last_floating_apr_pct": 25.0,
                "ewma_floating_apr_pct": 25.0,
                "last_mark_apr_pct": 12.0,
                "days_to_maturity": 30.0,
                "entry_days_to_maturity": 31.0,
                "hours_to_maturity": 720.0,
                "min_payback_hours_at_entry": 40.0,  # 1.5x = 60h hold floor!
                "hours_held": 20.0,
                "cum_cost_usd": 5.0,
                "cum_funding_usd": 0.0,
                "mtm_value_usd": 0.0,
                "low_edge_streak": 5,
            }
        },
    }
    (d / "state.json").write_text(json.dumps(seed), encoding="utf-8")
    snap = {
        "observed_at_ms": t0 + 2 * 3_600_000,
        "markets": [
            {
                "market_id": "m1",
                "symbol": "HL-ETH-YU",
                "underlying": "ETH",
                "is_hyperliquid": True,
                "mark_apr_pct": 12.0,
                "floating_apr_pct": 28.0,
                "days_to_maturity": 29.9,
                "is_actionable": True,
            }
        ],
    }
    cfg = bp.BorosPaperConfig(
        hold_to_maturity=False,
        exit_edge_apr_pct=-2.0,
        exit_confirm_ticks=1,
        min_hold_hours_before_exit=12.0,
        min_payback_hold_mult=1.5,
        require_exit_beats_cost=False,
        use_term_ewma_exit_reference=False,
    )
    r1 = bp.run_boros_paper_tick(state_dir=d, cfg=cfg, now_ms=t0 + 2 * 3_600_000, snapshot=snap, exit_only=True)
    # 22h held < 60h payback floor -> position stays open despite inverted edge
    assert "m1" in r1["state"]["positions"]

    # Verify Cross-DEX CLI roundtrip & scheduler --min-payback-hold-mult 1.5
    cd_cmd = jobs["cross_dex_paper"].build_command(ROOT, tmp_path, False)
    assert "--min-payback-hold-mult" in cd_cmd and "1.5" in cd_cmd
    cd_cfg = xdp.CrossDexPaperConfig(min_payback_hold_mult=1.5)
    assert cd_cfg.min_payback_hold_mult == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Item #12: Stat-Arb 7d stationarity, vol-adaptive entry_z, funding-adjusted TP edge
# ---------------------------------------------------------------------------


def test_stat_arb_7d_stationarity_vol_adaptive_entry_z_and_funding_net_edge(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_tot = 180
    t_arr = np.arange(n_tot, dtype=float)
    base_sp = 0.015 * np.sin(2.0 * math.pi * t_arr / 24.0) + rng.normal(0.0, 0.002, size=n_tot)
    mu60 = float(np.mean(base_sp[-60:-1]))
    sd60 = float(np.std(base_sp[-60:-1], ddof=1))
    base_sp[-1] = mu60 - 2.02 * sd60
    sb = [100.0] * n_tot
    sa_px = [100.0 * math.exp(float(x)) for x in base_sp]
    # Low-vol BTC series (quiet last 24h vs higher prior 144h) -> btc_vol_regime < 0.7 -> eff_entry_z clamped to 1.9
    btc_closes = [60_000.0 * math.exp(0.015 * math.sin(i * 0.9)) for i in range(156)] + [
        60_000.0 * (1.0 + 0.0005 * (i % 2)) for i in range(24)
    ]

    closes_map = {"AAA": sa_px, "BBB": sb, "BTC": btc_closes}
    marks = {"AAA": sa_px[-1], "BBB": sb[-1], "BTC": btc_closes[-1]}

    # 1) Vol-adaptive entry_z allows |z| = 2.02 when base entry_z=2.2 and BTC vol regime is quiet
    cfg_va = sa.StatArbPaperConfig(
        entry_z=2.2,
        enable_vol_adaptive_entry_z=True,
        vol_adaptive_entry_z_min=1.9,
        vol_adaptive_entry_z_max=2.5,
        stationarity_lookback_bars=168,
        enable_stationarity_filter=True,
        max_adf_tstat=-2.5,
        max_hurst=0.50,
        use_beta_neutral_sizing=False,
        enable_reversion_prob_model=False,
        require_non_negative_funding=False,
        min_tp_cost_mult=2.0,
        one_way_cost_bps=1.5,
        use_alo_maker=False,
    )
    res_open = sa._run_stat_arb_paper_tick_locked(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=tmp_path / "sa_va_ok",
        cfg=cfg_va,
        now_ms=1_796_000_000_000,
        pairs=(("AAA", "BBB"),),
        candle_closes=closes_map,
        live_marks=marks,
        funding_rates_h={"AAA": 0.0, "BBB": 0.0},
    )
    assert "AAA/BBB" in res_open["state"]["positions"]

    # 2) Heavy adverse funding drag kills net TP edge after funding (even with require_non_negative_funding=False)
    res_drag = sa._run_stat_arb_paper_tick_locked(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=tmp_path / "sa_va_drag",
        cfg=cfg_va,
        now_ms=1_796_000_000_000,
        pairs=(("AAA", "BBB"),),
        candle_closes=closes_map,
        live_marks=marks,
        funding_rates_h={"AAA": 0.0020, "BBB": 0.0},
    )
    assert "AAA/BBB" not in res_drag["state"]["positions"]
    assert any(
        "net_edge_after_funding" in str(r.get("detail") or "")
        for r in res_drag["state"].get("recent_gate_rejections") or []
    )


# ---------------------------------------------------------------------------
# Item #13: MM Calibration Sync, T-KAN model-hash reset & NY session telemetry
# ---------------------------------------------------------------------------


def test_mm_calibration_sync_excludes_zero_inv_retired_and_prioritizes_fresh_calibrated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal_cli = _load_script("scripts/analytics/run_hl_mm_calibration.py", "run_hl_mm_cal_prb_test")
    mm_cli = _load_script("scripts/analytics/run_hl_mm_paper_tick.py", "run_hl_mm_tick_prb_test")

    cap_dir = tmp_path / "hl_mm_calibration"
    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)
    cap_dir.mkdir(parents=True, exist_ok=True)
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "active_universe": ["xyz:NVDA", "xyz:XYZ100"],
                "summaries": {
                    "xyz:NVDA": {"coin": "xyz:NVDA", "inventory_usd": 0.0},
                    "xyz:OPENINV": {"coin": "xyz:OPENINV", "inventory_usd": 45.0},
                    "xyz:DEADZERO": {"coin": "xyz:DEADZERO", "inventory_usd": 0.0},
                    "xyz:XYZ100": {"coin": "xyz:XYZ100", "inventory_usd": 10.0},
                },
            }
        ),
        encoding="utf-8",
    )
    active = cal_cli.load_active_paper_mm_coins(cap_dir, hip3_growth_mode=True)
    assert active == ["xyz:NVDA", "xyz:OPENINV"]
    assert "xyz:DEADZERO" not in active
    assert "xyz:XYZ100" not in active

    # Verify min_book_spread_bps propagates to discover_mm_target_coins
    seen_spreads: list[float] = []

    def _fake_disc(_c: Any, **kw: Any) -> tuple[str, ...]:
        seen_spreads.append(float(kw.get("hip3_min_book_spread_bps", 0.0)))
        return ("xyz:TSLA",)

    monkeypatch.setattr(cal_cli.mm, "discover_mm_target_coins", _fake_disc)
    cal_cli.resolve_calibration_coins("AUTO", capture_dir=cap_dir, min_book_spread_bps=4.0)
    assert seen_spreads == [4.0]

    # Verify _prioritize_calibrated_coins ranks non-toxic freshly calibrated coins ahead of uncalibrated coins
    now_ms = 1_796_000_000_000
    (cap_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:CAL": {
                    "calibration_ok": True,
                    "observed_at_ms": now_ms - 60_000,
                    "median_book_spread_bps": 6.0,
                    "empirical_sigma_1s_bps": 1.0,
                    "maker_fee_bps": 0.3,
                }
            }
        ),
        encoding="utf-8",
    )
    (pq_dir / "summary.json").write_text(
        json.dumps(
            {
                "summaries": {
                    "xyz:UNCAL": {"tkan_alpha_ic": 0.20},  # stale positive IC but UNCALIBRATED
                    "xyz:CAL": {"tkan_alpha_ic": 0.01},  # freshly calibrated, non-toxic
                }
            }
        ),
        encoding="utf-8",
    )
    ranked = mm_cli._prioritize_calibrated_coins(
        tmp_path,
        ("xyz:UNCAL", "xyz:CAL"),
        hip3_growth_mode=True,
        max_calibration_age_hours=3.0,
        now_ms=now_ms,
    )
    assert ranked[0] == "xyz:CAL"


def test_tkan_model_hash_resets_stale_decayed_monitor_and_session_bucket_uses_ny_tz(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(80, 8))
    y1 = 0.5 * X[:, 0] + rng.normal(0.0, 0.1, size=80)
    y2 = -0.5 * X[:, 1] + rng.normal(0.0, 0.1, size=80)

    fc1 = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 2))
    fc1.fit(X, y1)
    fc2 = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 2))
    fc2.fit(X, y2)
    assert fc1.model_fingerprint() != ""
    assert fc1.model_fingerprint() != fc2.model_fingerprint()

    # Build decayed monitor state under fc1
    eng1 = tkan.OnlineTKANEngine(fc1)
    for k in range(25):
        eng1.monitor.update(float(k + 1), float(-(k + 1)))
    assert eng1.monitor.snapshot().decayed is True
    saved_state = eng1.to_dict()
    assert saved_state["model_hash"] == fc1.model_fingerprint()

    # Loading saved_state into new model fc2 MUST reset stale decayed monitor pairs!
    eng2 = tkan.OnlineTKANEngine(fc2)
    eng2.load_state_dict(saved_state)
    assert eng2.state_reset_for_new_model is True
    assert len(eng2.monitor._pairs) == 0
    assert eng2.monitor.model_hash == fc2.model_fingerprint()

    # Verify NY-timezone session telemetry buckets in run_mm_paper_queue_tick
    # Sat Dec 12 2026 15:00 UTC (10:00 ET Saturday) -> "weekend" (NOT "us_open"!)
    ts_sat = int(datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Mon Dec 7 2026 15:00 UTC (10:00 ET Monday) -> "us_open"
    ts_open = int(datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Mon Dec 7 2026 17:00 UTC (12:00 ET Monday) -> "us_regular"
    ts_reg = int(datetime(2026, 12, 7, 17, 0, tzinfo=timezone.utc).timestamp() * 1000)

    def _run_bucket(sub: Path, ts_ms: int) -> dict[str, Any]:
        cal_d = sub / "hl_mm_calibration"
        cal_d.mkdir(parents=True, exist_ok=True)
        (cal_d / "calibration.json").write_text(
            json.dumps(
                {
                    "xyz:GOLD": {
                        "coin": "xyz:GOLD",
                        "calibration_ok": True,
                        "observed_at_ms": ts_ms - 60_000,
                        "l2_ticks": 500,
                        "kappa_per_bp": 0.4,
                        "kappa_non_adverse_per_bp": 0.3,
                        "arrival_a_per_sec": 2.0,
                        "arrival_a_non_adverse_per_sec": 2.0,
                        "empirical_sigma_1s_bps": 0.8,
                        "empirical_sigma_tau_bps": 4.0,
                        "median_book_spread_bps": 6.0,
                        "implied_min_half_spread_bps": 1.5,
                        "maker_fee_bps": 0.3,
                    }
                }
            ),
            encoding="utf-8",
        )
        snap = {"xyz:GOLD": ([(99.97, 500.0)], [(100.03, 500.0)])}
        params = mm.ASParams(hip3_growth_mode=True, maker_fee_bps=0.3, min_half_spread_bps=2.0)
        mm.run_mm_paper_queue_tick(sub, coins=("xyz:GOLD",), params=params, now_ms=ts_ms - 5_000, snapshots=snap)
        return mm.run_mm_paper_queue_tick(sub, coins=("xyz:GOLD",), params=params, now_ms=ts_ms, snapshots=snap)

    assert "weekend" in _run_bucket(tmp_path / "b_sat", ts_sat)["toxicity_by_session"]
    assert "us_open" in _run_bucket(tmp_path / "b_open", ts_open)["toxicity_by_session"]
    assert "us_regular" in _run_bucket(tmp_path / "b_reg", ts_reg)["toxicity_by_session"]


# ---------------------------------------------------------------------------
# Item #14: Testnet Executor cancel confirmation, major oracle cap & fallback allowlist
# ---------------------------------------------------------------------------


def test_testnet_reconcile_cancel_confirm_major_oracle_cap_and_fallback_allowlist(tmp_path: Path) -> None:
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=20),
        "ETH": ex.AssetSpec("ETH", sz_decimals=3, max_leverage=20),
        "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
        "AVAX": ex.AssetSpec("AVAX", sz_decimals=2, max_leverage=20),
    }

    # 1) Unconfirmed cancel on non-DryRun adapter blocks Step 1 chase_ioc for that coin
    class _LiveLikeAdapter:
        def __init__(self) -> None:
            self.ioc_orders: list[ex.PlannedOrder] = []
            self.cancelled = 0

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            self.cancelled += len(open_orders)
            return [{"status": "ok"}]

        def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
            self.ioc_orders.append(order)
            return {"status": "ok", "order": order.to_dict()}

        def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
            return {"status": "ok", "order": order.to_dict()}

    sticky_acct = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"BTC": 0.002},
        position_notional_usd={"BTC": 200.0},
        open_orders=[{"coin": "ETH", "oid": 555, "reduceOnly": False}],
        observed_at_ms=1_796_000_000_000,
    )
    bbo_ok = {
        "BTC": (99_995.0, 100_005.0, 1_796_000_000_000),
        "ETH": (2_999.5, 3_000.5, 1_796_000_000_000),
        "SOL": (99.98, 100.02, 1_796_000_000_000),
    }
    live_adp = _LiveLikeAdapter()
    ticks = iter([0.0, 30.0])
    res_unconf = ex.reconcile_unhedged_leg_imbalance(
        live_adp,  # type: ignore[arg-type]
        meta,
        {"BTC": 0.20, "ETH": -0.20},
        fetch_account_fn=lambda: sticky_acct,
        fetch_bbo_fn=lambda _cs: bbo_ok,
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0, "ETH": 3_000.0},
        limits=ex.RiskLimits(max_entry_spread_bps=15.0, max_entry_oracle_dev_pct=0.20),
        leg_chase_timeout_s=20.0,
        sleep_fn=lambda _s: None,
        monotonic_fn=lambda: next(ticks),
    )
    assert not any(a["action"] == "chase_ioc" and a["order"]["coin"] == "ETH" for a in res_unconf["actions"])

    # 2) Major oracle dev cap (0.35% > 0.20%) allows BTC/ETH Step 1 chase_ioc at 0.28% dev
    acct_clean = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"BTC": 0.002},
        position_notional_usd={"BTC": 200.0},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
    )
    bbo_dev = {
        "BTC": (99_995.0, 100_005.0, 1_796_000_000_000),
        "ETH": (3_008.2, 3_008.6, 1_796_000_000_000),  # +0.28% vs ref 3000.0 -> passes 0.35%, fails 0.20%!
    }
    dry_adp = ex.DryRunAdapter()
    res_major = ex.reconcile_unhedged_leg_imbalance(
        dry_adp,
        meta,
        {"BTC": 0.20, "ETH": -0.20},
        fetch_account_fn=lambda: acct_clean,
        fetch_bbo_fn=lambda _cs: bbo_dev,
        fetch_reference_px_fn=lambda: {"BTC": 100_000.0, "ETH": 3_000.0},
        limits=ex.RiskLimits(
            max_entry_spread_bps=15.0,
            max_entry_oracle_dev_pct=0.20,
            max_major_entry_oracle_dev_pct=0.35,
        ),
        leg_chase_timeout_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert res_major["status"] == "chased_ioc"
    assert any(a["action"] == "chase_ioc" and a["order"]["coin"] == "ETH" for a in res_major["actions"])

    # 3) Step 3 fallback respects allowed_entry_coins & blocked_coins (skips blocked BTC, uses allowed ETH)
    acct_sol = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=800.0,
        positions_sz={"SOL": 2.0},
        position_notional_usd={"SOL": 200.0},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
    )
    bbo_wide_sol = {
        "SOL": (99.0, 101.0, 1_796_000_000_000),  # 200 bps wide -> Step 2 posts ALO, Step 3 fallback fires
        "AVAX": (9.0, 11.0, 1_796_000_000_000),  # 2000 bps wide -> Step 1 skips AVAX chase
        "BTC": (99_995.0, 100_005.0, 1_796_000_000_000),
        "ETH": (2_999.5, 3_000.5, 1_796_000_000_000),
    }
    fb_adp = ex.DryRunAdapter()
    res_fb = ex.reconcile_unhedged_leg_imbalance(
        fb_adp,
        meta,
        {"SOL": 0.20, "AVAX": -0.20},
        fetch_account_fn=lambda: acct_sol,
        fetch_bbo_fn=lambda _cs: bbo_wide_sol,
        fetch_reference_px_fn=lambda: {"SOL": 100.0, "AVAX": 10.0, "BTC": 100_000.0, "ETH": 3_000.0},
        limits=ex.RiskLimits(
            max_entry_spread_bps=15.0,
            max_entry_oracle_dev_pct=0.20,
            max_major_entry_oracle_dev_pct=0.35,
            allowed_entry_coins=("ETH", "SOL", "AVAX"),
            blocked_coins=("BTC",),
        ),
        leg_chase_timeout_s=0.0,
        enable_beta_hedge_fallback=True,
        residual_hedge_fallback_coins=("BTC", "ETH"),
        sleep_fn=lambda _s: None,
    )
    fb_coins = [a["order"]["coin"] for a in res_fb["actions"] if a["action"] == "fallback_hedge_ioc"]
    assert fb_coins == ["ETH"]

    # 4) Watchdog scheduler command forwards spread & major oracle dev flags
    jobs = {j.name: j for j in sched.build_job_specs()}
    wd_cmd = jobs["testnet_orphan_watchdog"].build_command(ROOT, tmp_path, False)
    assert "--max-entry-spread-bps" in wd_cmd and "15.0" in wd_cmd
    assert "--max-major-oracle-dev-pct" in wd_cmd and "0.35" in wd_cmd


# ---------------------------------------------------------------------------
# Codex PR #148 Review Regressions
# ---------------------------------------------------------------------------


def test_tkan_fingerprint_includes_feat_scale_and_max_pred_bps() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(0.0, 1.0, size=(60, 8))
    y = 0.4 * X[:, 0] + rng.normal(0.0, 0.1, size=60)
    fc_a = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 2), max_pred_bps=5.0)
    fc_a.fit(X, y)
    d_scale = fc_a.to_dict()
    d_scale["feat_scale"] = [float(v) * 10.0 for v in d_scale["feat_scale"]]
    fc_scale = tkan.TemporalKANSplineForecaster.from_dict(d_scale)
    assert fc_scale.model_fingerprint() != fc_a.model_fingerprint()

    d_clip = fc_a.to_dict()
    d_clip["max_pred_bps"] = 2.0
    fc_clip = tkan.TemporalKANSplineForecaster.from_dict(d_clip)
    assert fc_clip.model_fingerprint() != fc_a.model_fingerprint()


def test_spot_perp_reverse_payback_hold_floor_subtracts_borrow_cost(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    d = tmp_path / "sp_rev_pb"
    d.mkdir(parents=True, exist_ok=True)
    # Reverse carry receiving 30% funding (raw -30%) while paying 20% borrow APR -> net 10% APR!
    # With $8 RT cost on $10,000 notional, economic payback is ~70.1h -> 1.5x caps at 72h (NOT 35h).
    seed = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 80_000.0,
        "hlp_reserve_usd": 0.0,
        "last_tick_ms": t0,
        "positions": {
            "SOL": {
                "base_symbol": "SOL",
                "spot_token": "SOL",
                "spot_pair": "@143",
                "perp_coin": "SOL",
                "direction": "reverse",
                "qty": 100.0,
                "entry_spot_px": 100.0,
                "entry_perp_px": 100.0,
                "last_spot_px": 100.0,
                "last_perp_px": 100.0,
                "spot_notional_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 5_000.0,
                "entry_funding_apr_pct": -30.0,
                "borrow_apr_pct": 20.0,
                "entry_cost_usd": 4.0,
                "est_exit_cost_usd": 4.0,
                "cum_cost_usd": 4.0,
                "hours_held": 40.0,
                "opened_ms": t0 - 40 * 3_600_000,
                "last_accrual_ms": t0,
                "payback_achieved": False,
            }
        },
        "ewma_exit_apr_by_symbol": {"SOL": {"val": -15.0, "last_ms": t0, "samples": 3}},
    }
    (d / "state.json").write_text(json.dumps(seed), encoding="utf-8")
    mkt = {
        "base_symbol": "SOL",
        "spot_pair": "@143",
        "spot_token": "SOL",
        "quote_token": "USDC",
        "is_proxy_hedge": False,
        "only_isolated": False,
        "max_leverage": 10,
        "spot_mid_px": 100.0,
        "perp_mark_px": 100.0,
        "perp_oracle_px": 100.0,
        "funding_rate_h": 15.0 / 100.0 / 8760.0,  # directional carry for reverse = -15% APR
        "spot_day_vol_usd": 2e7,
        "perp_day_vol_usd": 1e8,
        "perp_oi_usd": 5e7,
    }
    cfg = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=20.0,
        min_hold_hours_before_soft_exit=16.0,
        min_payback_hold_mult=1.5,
        ewma_exit_apr_pct=-10.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-80.0,
        enable_two_tier_exit_hysteresis=False,
        payback_bleed_exit_cost_ratio=0.0,
        require_capital_adjusted_hurdle=False,
        enable_passive_underwater_roe_exit=False,
        require_hlp_hurdle=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=[mkt],
        book_fetcher=lambda _s: ([(99.99, 1000.0)], [(100.01, 1000.0)]),
        hlp_summary=(8.0, 1e8),
        exit_only=True,
    )
    # 44h held > 35h naive floor, but < 72h borrow-adjusted floor -> must stay open!
    assert "SOL" in res["state"]["positions"]


def test_stat_arb_live_candle_fetch_includes_stationarity_lookback_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_lookbacks: list[int] = []

    def _fake_fetch(_c: Any, _coins: Any, *, lookback_bars: int, **_kw: Any) -> dict[str, dict[int, float]]:
        seen_lookbacks.append(int(lookback_bars))
        return {}

    # The tick resolves the fetcher in its own module (the hl_stat_arb_paper facade only re-exports it).
    from hl_quant.apps.stat_arb import tick as stat_arb_tick

    monkeypatch.setattr(stat_arb_tick, "_fetch_hourly_closes_by_ts", _fake_fetch)
    cfg = sa.StatArbPaperConfig(
        lookback_bars=60,
        stationarity_lookback_bars=168,
        enable_vol_parity_sizing=False,
        enable_reversion_prob_model=False,
        max_drift_divergence_ann_pct=0.0,
        enable_vol_normalized_drift_filter=False,
    )
    sa._run_stat_arb_paper_tick_locked(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=tmp_path / "sa_fetch_168",
        cfg=cfg,
        now_ms=1_796_000_000_000,
        pairs=(("ETH", "BTC"),),
        live_marks={"ETH": 3000.0, "BTC": 60000.0},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert seen_lookbacks and seen_lookbacks[0] >= 168


def test_tkan_micro_burst_preserves_model_change_reset_against_stale_persisted_monitor(
    tmp_path: Path,
) -> None:
    mm_cli = _load_script("scripts/analytics/run_hl_mm_paper_tick.py", "run_hl_mm_burst_reset_test")
    rng = np.random.default_rng(23)
    X = rng.normal(0.0, 1.0, size=(80, 8))
    fc_old = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 2))
    fc_old.fit(X, 0.5 * X[:, 0] + rng.normal(0.0, 0.05, size=80))
    fc_new = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 2))
    fc_new.fit(X, -0.5 * X[:, 1] + rng.normal(0.0, 0.05, size=80))
    assert fc_old.model_fingerprint() != fc_new.model_fingerprint()

    cal_dir = tmp_path / "hl_mm_calibration"
    out_dir = tmp_path / "hl_mm_paper_queue"
    cal_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write NEW model to calibration dir, while summary.json and tkan_monitor_state.json hold OLD decayed history!
    tkan.save_tkan_models_atomic(cal_dir / "tkan_models.json", {"xyz:GOLD": fc_new})
    old_eng = tkan.OnlineTKANEngine(fc_old)
    for k in range(30):
        old_eng.monitor.update(float(k + 1), float(-(k + 1)))
    assert old_eng.monitor.snapshot().decayed is True
    (out_dir / "summary.json").write_text(
        json.dumps({"summaries": {"xyz:GOLD": {"tkan_state": old_eng.to_dict()}}}),
        encoding="utf-8",
    )
    tkan.save_alpha_decay_monitors_atomic(out_dir / "tkan_monitor_state.json", {"xyz:GOLD": old_eng.monitor})

    def _l2_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "coin": "xyz:GOLD",
                "time": int(datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc).timestamp() * 1000),
                "levels": [
                    [{"px": "100.00", "sz": "10.0", "n": 1}],
                    [{"px": "100.06", "sz": "10.0", "n": 1}],
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_l2_handler)) as client:
        updated = mm_cli.warm_up_tkan_micro_burst(
            tmp_path,
            client,
            coins=("xyz:GOLD",),
            out_subdir="hl_mm_paper_queue",
            steps=6,
            step_sleep_s=0.0,
        )
    assert updated >= 2
    saved_sum = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    st = saved_sum["summaries"]["xyz:GOLD"]["tkan_state"]
    assert st["model_hash"] == fc_new.model_fingerprint()
    # Must NOT have inherited the 30 decayed pairs from fc_old!
    assert len(st["monitor"]["pairs"]) < 10
    saved_mons = tkan.load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")
    assert saved_mons["xyz:GOLD"].model_hash == fc_new.model_fingerprint()
    assert len(saved_mons["xyz:GOLD"]._pairs) < 10
