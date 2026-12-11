"""Regression tests for PR A: Autopilot micro-alpha floor, CTA EWMA/HIP-3 fallback, MM readiness payback, and Spot+Perp fast passive exit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_spot_perp_arb as spa


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_micro_alpha_floor_survives_sweep_all_idle_cash_when_flat_at_autopilot_tick() -> None:
    """Healthy micro_alpha_paper (flat at :40 UTC) retains its configured floor under sweep_all_idle_cash."""
    sleeves = {
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 1,
            "deployed_frac": 0.10,
            "internal_hlp_share": 0.25,
            "trailing_dd_pct": 0.1,
            "readiness_tier": "Sandbox",
            "readiness_cap_weight": 0.10,
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_523.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "trailing_dd_pct": 0.36,
            "readiness_tier": "Sandbox",
            "readiness_cap_weight": 0.10,
        },
        "micro_alpha_paper": {
            "active": True,
            "equity_usd": 25_115.0,
            "starting_capital_usd": 25_000.0,
            "positions_count": 0,
            "ticks": 48,
            "deployed_frac": 0.0,
            "trailing_dd_pct": 0.46,
            "readiness_tier": "Sandbox",
            "readiness_cap_weight": 0.10,
        },
        "boros_paper": {
            "active": True,
            "equity_usd": 24_861.0,
            "starting_capital_usd": 25_000.0,
            "positions_count": 0,
            "ticks": 20,
            "deployed_frac": 0.0,
            "trailing_dd_pct": 0.57,
            "readiness_tier": "Observation",
            "readiness_cap_weight": 0.0,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 11.21},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.01},
    }
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.20,
        min_micro_alpha_weight=0.04,
        stat_arb_pre_gate_cap_weight=0.22,
        micro_alpha_pre_gate_cap_weight=0.04,
        sweep_all_idle_cash=True,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        max_idle_reserve_weight=0.80,
        enforce_readiness_caps=True,
        enable_go_live_gate_scaling=True,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert w["micro_alpha_paper"] == pytest.approx(0.04, abs=0.002)
    assert w["stat_arb_paper"] == pytest.approx(0.20, abs=0.002)
    assert w["boros_paper"] == 0.0
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)

    # Unhealthy micro_alpha (>2% loss) must NOT get forced floor protection
    sleeves_bad = dict(sleeves)
    sleeves_bad["micro_alpha_paper"] = {
        **sleeves["micro_alpha_paper"],
        "equity_usd": 24_000.0,
        "trailing_dd_pct": 4.5,
        "readiness_tier": "Observation",
        "readiness_cap_weight": 0.0,
    }
    w_bad = ap.compute_autopilot_target_weights(sleeves_bad, cta_active=True, cfg=cfg)
    assert w_bad["micro_alpha_paper"] == 0.0


def test_ewma_does_not_slash_reactivated_crisis_cta_and_ramps_hlp_faster(tmp_path: Path) -> None:
    """Reactivating crisis_cta from prev_target=0 must not EWMA-cut 5% -> 1.25%; HLP ramps at >=0.50 alpha when > Tier-0+0.5%."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = 1_796_300_000_000
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "gross_share_price": 1.0,
            "net_share_price": 1.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0 - 30 * 3_600_000,
            "last_rebalance_ts_ms": t0 - 30 * 3_600_000,
            "actual_weights": {
                "spot_perp_paper": 0.0,
                "cross_dex_paper": 0.0,
                "cex_dex_paper": 0.0,
                "stat_arb_paper": 0.0,
                "hip3_paper": 0.0,
                "boros_paper": 0.0,
                "micro_alpha_paper": 0.0,
                "mm_as_sleeve": 0.0,
                "metamodel_paper": 0.0,
                "tier0_lending_reserve": 0.87,
                "hlp_savings_reserve": 0.08,
                "crisis_cta": 0.05,
            },
            "target_weights": {
                "spot_perp_paper": 0.0,
                "cross_dex_paper": 0.0,
                "cex_dex_paper": 0.0,
                "stat_arb_paper": 0.0,
                "hip3_paper": 0.0,
                "boros_paper": 0.0,
                "micro_alpha_paper": 0.0,
                "mm_as_sleeve": 0.0,
                "metamodel_paper": 0.0,
                "tier0_lending_reserve": 0.92,
                "hlp_savings_reserve": 0.08,
                "crisis_cta": 0.0,
            },
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 217_500.0,
                "hlp_savings_reserve": 20_000.0,
                "crisis_cta": 12_500.0,
            },
            "cta_state": {"weights": {}, "last_closes": {}},
        },
    )
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"inputs": {"hlp_apr_pct": 12.2, "morpho_feusd_apy_pct": 10.7, "morpho_feusd_tvl_usd": 12_000_000.0}},
    )
    _write_json(data_root / "hl_hlp_hedge" / "snapshot.json", {"hlp_net_directional_pct": 1.0})

    # Strong downtrend closes -> active short CTA weights
    closes = {"BTC": [70_000.0 * (0.994**i) for i in range(60)]}
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.25,
        target_hlp_reserve_weight=0.18,
        max_hlp_reserve_weight=0.20,
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=5.0,
        cta_target_ann_vol=0.25,
        cta_short_confirm_z=-0.5,
        cta_short_min_ann_vol=0.05,
        enable_cta_collateral_yield=True,
    )
    res = ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        daily_closes=closes,
        now_ms=t0 + 4 * 3_600_000,
    )
    tw = res["state"]["target_weights"]
    # CTA must reactivate near full 5% (not slashed to 1.25%!)
    assert tw["crisis_cta"] >= 0.048
    # HLP must ramp faster than 0.25 EWMA (0.08 -> >0.125 toward 0.18)
    assert tw["hlp_savings_reserve"] >= 0.12


def test_cta_hip3_equities_fallback_reads_hl_hip3_snapshot_and_top_tradfi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When hl_hip3_arb/snapshot.json is absent, Autopilot loads NVDA/MU from hl_hip3/snapshot.json (cross_builder_opps + top_tradfi_markets)."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_hip3" / "snapshot.json",
        {
            "cross_builder_opps": [{"base_symbol": "NVDA", "short_symbol": "io:NVDA", "long_symbol": "xyz:NVDA"}],
            "top_tradfi_markets": [{"base_symbol": "MU", "full_symbol": "xyz:MU"}],
        },
    )
    seen_coins: list[str] = []

    def _fake_fetch(_client: Any, coins: tuple[str, ...], **_kwargs: Any) -> dict[str, list[dict[str, Any]]]:
        seen_coins.extend(coins)
        return {c: [{"date": f"2026-11-{d:02d}", "close": 100.0 + d} for d in range(1, 25)] for c in coins}

    patch_autopilot(monkeypatch, "fetch_hypercore_daily_closes_with_dates", _fake_fetch)
    patch_autopilot(monkeypatch, "_post_info_with_retry", lambda *_a, **_kw: None)

    ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=ap_dir,
        cfg=ap.AutopilotConfig(enable_cta_hip3_equities=True, cta_hip3_equity_symbols=("NVDA", "MU")),
        now_ms=1_796_330_000_000,
    )
    assert "io:NVDA" in seen_coins
    assert "xyz:MU" in seen_coins


def test_mm_paper_queue_readiness_computes_real_payback_and_deployed_notional(tmp_path: Path) -> None:
    """mm_paper_queue readiness reads hl_mm_paper_queue/summary.json instead of falling back to state_file_unavailable."""
    data_root = tmp_path / "paper"
    _write_json(
        data_root / "hl_mm_paper_queue" / "summary.json",
        {
            "equity_usd": 10_012.0,
            "net_pnl_usd": 12.0,
            "summaries": {
                "io:SKHX": {"cum_maker_fees_usd": -2.0, "net_pnl_usd": 8.0, "inventory_usd": 250.0},
                "io:NBIS": {"cum_maker_fees_usd": -2.0, "net_pnl_usd": 4.0, "inventory_usd": -150.0},
            },
        },
    )
    rd, cap = ar.compute_strategy_readiness_and_capacity(
        data_root,
        {
            "id": "mm_paper_queue",
            "equity_usd": 10_012.0,
            "share_price_net": 1.0012,
            "days_tracked": 7,
            "max_dd_net_pct": 0.2,
            "net_returns": {"all_time": 0.12},
        },
    )
    assert rd["axes_explain"]["payback"]["formula"] == "mm_gross_pnl_over_fees"
    assert rd["axes_explain"]["payback"]["is_fallback"] is False
    assert rd["axes_explain"]["payback"]["fallback_reason"] is None
    assert rd["axes"]["payback"] == 100.0
    assert cap["deployed_notional_usd"] == pytest.approx(400.0)


def test_spot_perp_paid_back_negative_roe_exits_without_waiting_24h(tmp_path: Path) -> None:
    """Already paid-back Spot+Perp positions bleeding negative funding ROE exit passively after 6h instead of waiting 24h."""
    state_dir = tmp_path / "hl_spot_perp_paper"
    t0 = 1_796_260_000_000
    t_now = t0 + int(10.0 * 3_600_000)  # 10h held (< 24h, >= 6h)
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_875.0,
            "share_price": 0.99875,
            "hlp_reserve_usd": 20_000.0,
            "free_cash_usd": 4_000.0,
            "swept_treasury_usd": 65_700.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_idle_accrual_ms": t_now - 3_600_000,
            "positions": {
                "ZEC": {
                    "base_symbol": "ZEC",
                    "spot_pair": "@272",
                    "spot_token": "UZEC",
                    "asset_tier": "Crypto - Mid Cap",
                    "direction": "forward",
                    "qty": 6.5,
                    "entry_spot_px": 770.0,
                    "entry_perp_px": 771.0,
                    "last_spot_px": 950.0,
                    "last_perp_px": 951.0,
                    "spot_notional_usd": 6175.0,
                    "spot_collateral_usd": 6175.0,
                    "perp_notional_usd": 6181.5,
                    "perp_margin_usd": 4000.0,
                    "margin_locked_usd": 4000.0,
                    "entry_funding_apr_pct": 10.95,
                    "live_funding_apr_pct": -6.5,
                    "ewma_funding_apr_pct": -6.5,
                    "ewma_24h_funding_apr_pct": -6.5,
                    "live_locked_roe_apr_pct": -4.0,
                    "entry_cost_usd": 2.5,
                    "cum_cost_usd": 2.5,
                    "cum_funding_usd": 8.0,
                    "cum_basis_mtm_usd": 4.3,
                    "net_pnl_usd": 9.8,
                    "hours_held": 9.0,
                    "opened_ms": t0,
                    "last_accrual_ms": t_now - 3_600_000,
                    "payback_achieved": True,
                    "underwater_roe_streak": {"n": 2, "first_ms": t0, "last_inc_ms": t_now - int(4.0 * 3_600_000)},
                }
            },
        },
    )
    market_row = {
        "base_symbol": "ZEC",
        "spot_pair": "@272",
        "spot_token": "UZEC",
        "quote_token": "USDC",
        "asset_tier": "Crypto - Mid Cap",
        "is_proxy_hedge": False,
        "only_isolated": False,
        "max_leverage": 10,
        "spot_mid_px": 950.0,
        "spot_day_vol_usd": 2_000_000.0,
        "perp_mark_px": 950.5,
        "perp_oracle_px": 950.5,
        "funding_rate_h": -6.5 / 100.0 / 8760.0,
        "perp_day_vol_usd": 20_000_000.0,
        "perp_oi_usd": 50_000_000.0,
    }
    cfg = spa.SpotPerpPaperConfig(
        min_hold_hours_before_soft_exit=24.0,
        exit_confirm_ticks=3,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=24,
        hysteresis_min_cum_bleed_bps=50.0,
        enable_passive_underwater_roe_exit=True,
        require_capital_adjusted_hurdle=True,
        enable_treasury_auto_sweep=True,
        tier0_lending_apr_pct=11.21,
        ewma_exit_apr_pct=-20.0,
        exit_apr_pct=-20.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
    )
    res = spa.run_spot_perp_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        markets=[market_row],
        book_fetcher=lambda _k: ([(949.9, 100.0)], [(950.1, 100.0)]),
        hlp_summary=(12.0, 150_000_000.0),
        exit_only=True,
    )
    assert "ZEC" not in (res["state"].get("positions") or {})
    close_trades = [t for t in res.get("trades_this_tick") or [] if t.get("action") == "CLOSE"]
    assert len(close_trades) == 1
    assert "underwater_roe_passive_exit" in str(close_trades[0].get("reason") or "")


def test_spot_perp_underwater_streak_resets_on_nonqualifying_tick_under_hysteresis(tmp_path: Path) -> None:
    """Qualifying -> nonqualifying -> qualifying under two-tier hysteresis must reset streak and NOT close early."""
    state_dir = tmp_path / "hl_spot_perp_paper"
    t0 = 1_796_260_000_000
    t_tick1 = t0 + int(10.0 * 3_600_000)  # qualifying tick 1 (10h held, negative ROE)
    t_tick2 = t_tick1 + int(4.0 * 3_600_000)  # nonqualifying tick (funding=0.0 -> live ROE >= 0.0)
    t_tick3 = t_tick2 + int(4.0 * 3_600_000)  # qualifying tick again (must restart at n=1, NOT exit on n=2!)
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_875.0,
            "share_price": 0.99875,
            "hlp_reserve_usd": 20_000.0,
            "free_cash_usd": 4_000.0,
            "swept_treasury_usd": 65_700.0,
            "last_tick_ms": t_tick1 - 3_600_000,
            "last_idle_accrual_ms": t_tick1 - 3_600_000,
            "positions": {
                "ZEC": {
                    "base_symbol": "ZEC",
                    "spot_pair": "@272",
                    "spot_token": "UZEC",
                    "asset_tier": "Crypto - Mid Cap",
                    "direction": "forward",
                    "qty": 6.5,
                    "entry_spot_px": 770.0,
                    "entry_perp_px": 771.0,
                    "last_spot_px": 950.0,
                    "last_perp_px": 950.5,
                    "spot_notional_usd": 6175.0,
                    "spot_collateral_usd": 6175.0,
                    "perp_notional_usd": 6178.25,
                    "perp_margin_usd": 4000.0,
                    "margin_locked_usd": 4000.0,
                    "entry_funding_apr_pct": 10.95,
                    "live_funding_apr_pct": -6.5,
                    "ewma_funding_apr_pct": -6.5,
                    "ewma_24h_funding_apr_pct": -6.5,
                    "live_locked_roe_apr_pct": -4.0,
                    "entry_cost_usd": 2.5,
                    "cum_cost_usd": 2.5,
                    "cum_funding_usd": 8.0,
                    "cum_basis_mtm_usd": 4.3,
                    "net_pnl_usd": 9.8,
                    "hours_held": 9.0,
                    "opened_ms": t0,
                    "last_accrual_ms": t_tick1 - 3_600_000,
                    "payback_achieved": True,
                }
            },
        },
    )
    cfg = spa.SpotPerpPaperConfig(
        min_hold_hours_before_soft_exit=24.0,
        exit_confirm_ticks=2,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=72,
        hysteresis_min_cum_bleed_bps=50.0,
        enable_passive_underwater_roe_exit=True,
        require_capital_adjusted_hurdle=True,
        enable_treasury_auto_sweep=True,
        tier0_lending_apr_pct=11.21,
        ewma_exit_apr_pct=-20.0,
        exit_apr_pct=-20.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
    )

    def _mkt(apr_pct: float) -> list[dict[str, object]]:
        return [
            {
                "base_symbol": "ZEC",
                "spot_pair": "@272",
                "spot_token": "UZEC",
                "quote_token": "USDC",
                "asset_tier": "Crypto - Mid Cap",
                "is_proxy_hedge": False,
                "only_isolated": False,
                "max_leverage": 10,
                "spot_mid_px": 950.0,
                "spot_day_vol_usd": 2_000_000.0,
                "perp_mark_px": 950.5,
                "perp_oracle_px": 950.5,
                "funding_rate_h": apr_pct / 100.0 / 8760.0,
                "perp_day_vol_usd": 20_000_000.0,
                "perp_oi_usd": 50_000_000.0,
            }
        ]

    book = lambda _k: ([(949.9, 100.0)], [(950.1, 100.0)])  # noqa: E731
    # Tick 1 (qualifying): streak -> 1
    r1 = spa.run_spot_perp_paper_tick(
        None, state_dir=state_dir, cfg=cfg, now_ms=t_tick1, markets=_mkt(-6.5), book_fetcher=book, hlp_summary=(12.0, 150_000_000.0), exit_only=True
    )
    assert "ZEC" in r1["state"]["positions"]
    assert r1["state"]["positions"]["ZEC"]["underwater_roe_streak"]["n"] == 1

    # Tick 2 (nonqualifying inside two-tier branch live_dir_apr <= 0.0):
    # 24h EWMA is positive (+5% => locked ROE > 0), while spot dips to -0.5% (enters two-tier branch <= 0.0).
    st_after_r1 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st_after_r1.setdefault("ewma_24h_apr_by_symbol", {})["ZEC"] = {"val": 5.0, "ts_ms": t_tick1, "samples": 10}
    _write_json(state_dir / "state.json", st_after_r1)
    r2 = spa.run_spot_perp_paper_tick(
        None, state_dir=state_dir, cfg=cfg, now_ms=t_tick2, markets=_mkt(-0.5), book_fetcher=book, hlp_summary=(12.0, 150_000_000.0), exit_only=True
    )
    assert "ZEC" in r2["state"]["positions"]
    assert r2["state"]["positions"]["ZEC"].get("underwater_roe_streak") is None

    # Tick 3 (qualifying again): 24h EWMA turns negative again -> streak must restart at 1 (NOT exit on confirm=2!)
    st_after_r2 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st_after_r2.setdefault("ewma_24h_apr_by_symbol", {})["ZEC"] = {"val": -6.5, "ts_ms": t_tick2, "samples": 10}
    _write_json(state_dir / "state.json", st_after_r2)
    r3 = spa.run_spot_perp_paper_tick(
        None, state_dir=state_dir, cfg=cfg, now_ms=t_tick3, markets=_mkt(-6.5), book_fetcher=book, hlp_summary=(12.0, 150_000_000.0), exit_only=True
    )
    assert "ZEC" in r3["state"]["positions"]
    assert r3["state"]["positions"]["ZEC"]["underwater_roe_streak"]["n"] == 1


def test_mm_readiness_preserves_maker_rebate_sign(tmp_path: Path) -> None:
    """Positive cum_maker_fees_usd (VIP maker rebates) with negative net_pnl_usd must yield 0 payback, never inflated gross."""
    data_root = tmp_path / "paper"
    _write_json(
        data_root / "hl_mm_paper_queue" / "summary.json",
        {
            "equity_usd": 49_999.0,
            "summaries": {
                "xyz:NET": {
                    "net_pnl_usd": -1.0,
                    "cum_maker_fees_usd": 2.0,  # +$2 rebate income => pre-fee trading PnL = -$3
                    "inventory_usd": 50.0,
                    "fills_count": 20,
                },
            },
        },
    )
    rd, _cap = ar.compute_strategy_readiness_and_capacity(
        data_root,
        {
            "id": "mm_paper_queue",
            "equity_usd": 49_999.0,
            "share_price_net": 0.99998,
            "days_tracked": 5,
            "max_dd_net_pct": 0.05,
            "net_returns": {"all_time": -0.01},
        },
    )
    assert rd["axes_explain"]["payback"]["formula"] == "mm_gross_pnl_over_fees"
    assert rd["axes"]["payback"] == 0.0
    assert rd["axes_explain"]["payback"]["raw_value"] == 0.0


def test_autopilot_ewma_acceleration_never_dilutes_tier0_floor(tmp_path: Path) -> None:
    """When Tier-0 is already at min_tier0_reserve_weight, HLP fast-ramp acceleration must not dilute Tier-0 below floor."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    t0 = 1_796_300_000_000
    t_now = t0 + 4 * 3_600_000
    _write_json(
        data_root / "hl_hyperevm_defi" / "snapshot.json",
        {"tier0_usdc_lending_apr_pct": 10.0, "observed_at_ms": t_now},
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "latest_scan.json",
        {"hlp_apr_pct": 12.0, "observed_at_ms": t_now},
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "margin_locked_usd": 80_000.0,
            "positions": {"BTC": {"notional_usd": 50_000.0, "spot_notional_usd": 50_000.0, "perp_margin_usd": 30_000.0, "live_funding_apr_pct": 25.0}},
            "last_tick_ms": t_now,
        },
    )
    _write_json(
        data_root / "hl_cross_dex_paper" / "state.json",
        {
            "equity_usd": 50_500.0,
            "starting_capital_usd": 50_000.0,
            "margin_locked_usd": 40_000.0,
            "positions": {"ETH": {"notional_usd": 20_000.0, "margin_locked_usd": 20_000.0, "live_spread_apr_pct": 30.0}},
            "last_tick_ms": t_now,
        },
    )
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "gross_share_price": 1.0,
            "net_share_price": 1.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0 - 30 * 3_600_000,
            "last_target_weights": {
                "tier0_lending_reserve": 0.10,
                "hlp_savings_reserve": 0.10,
                "spot_perp_paper": 0.40,
                "cross_dex_paper": 0.40,
                "crisis_cta": 0.0,
            },
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 25_000.0,
                "hlp_savings_reserve": 25_000.0,
                "spot_perp_paper": 100_000.0,
                "cross_dex_paper": 100_000.0,
                "crisis_cta": 0.0,
            },
            "last_sleeve_equities": {
                "spot_perp_paper": 100_500.0,
                "cross_dex_paper": 50_500.0,
            },
        },
    )
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.25,
        min_tier0_reserve_weight=0.10,
        target_reserve_weight=0.30,
        target_hlp_reserve_weight=0.20,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.20,
        enforce_readiness_caps=False,
        enable_idle_sleeve_hlp_sweep=False,
        enable_idle_sleeve_lending_sweep=False,
        max_directional_weight=0.0,
    )
    res = ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        daily_closes={},
        now_ms=t_now,
    )
    tw = res["state"]["target_weights"]
    assert tw["tier0_lending_reserve"] >= 0.10 - 1e-6, f"Tier-0 diluted below 10% floor: {tw}"
    assert abs(sum(tw.values()) - 1.0) <= 1e-4
