"""Tests for H1 (Spot-Perp baseline floor carry unblock) and H5 (Stress-Alpha intents + 30% APY decomposition)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_spot_perp_arb as spa
from hl_quant.portfolio import (
    PortfolioOptimizerConfig,
    StressAlphaIntentBundle,
    UnifiedPortfolioOptimizer,
    YieldTargetBreakdown,
    YieldTargetConfig,
    build_stress_alpha_intents_from_snapshots,
    evaluate_portfolio_yield_target,
    load_stress_alpha_intents,
)


def _liquid_book(mid: float, half_spread_bps: float = 0.8, size_usd: float = 500_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    hs = mid * (half_spread_bps / 1e4)
    qty = size_usd / mid
    bids = [(mid - hs * (1.0 + i * 0.5), qty) for i in range(5)]
    asks = [(mid + hs * (1.0 + i * 0.5), qty) for i in range(5)]
    return bids, asks


def _major_market(
    base: str,
    spot_tok: str,
    mid: float,
    *,
    mark_basis_bps: float = 4.5,
    funding_apr_pct: float = 10.95,
    perp_oi_usd: float = 250_000_000.0,
    spot_day_vol_usd: float = 40_000_000.0,
    expected_half_life_hours: float = 60.0,
) -> dict[str, Any]:
    perp_mark = mid * (1.0 + mark_basis_bps / 1e4)
    fund_h = funding_apr_pct / 100.0 / spa.HOURS_PER_YEAR
    return {
        "base_symbol": base,
        "spot_pair": f"@{base}",
        "spot_token": spot_tok,
        "quote_token": "USDC",
        "is_proxy_hedge": False,
        "only_isolated": False,
        "max_leverage": 20,
        "spot_mid_px": mid,
        "perp_mark_px": perp_mark,
        "perp_oracle_px": perp_mark,
        "funding_rate_h": fund_h,
        "spot_day_vol_usd": spot_day_vol_usd,
        "perp_day_vol_usd": 500_000_000.0,
        "perp_oi_usd": perp_oi_usd,
        "expected_half_life_hours": expected_half_life_hours,
    }


def _make_book_fetcher(markets: list[dict[str, Any]], *, thin_symbols: set[str] | None = None) -> Any:
    by_key: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    thin = thin_symbols or set()
    for m in markets:
        base = m["base_symbol"]
        size = 500.0 if base in thin else 500_000.0
        by_key[m["spot_pair"]] = _liquid_book(m["spot_mid_px"], half_spread_bps=0.8, size_usd=size)
        by_key[base] = _liquid_book(m["perp_mark_px"], half_spread_bps=0.8, size_usd=size)

    def _fetch(key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return by_key[key]

    return _fetch


# --------------------------------------------------------------------------- H1: Spot-Perp Baseline Floor Carry


def test_h1_baseline_floor_carry_default_off_and_opt_in_unblocks_liquid_majors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", raising=False)
    majors = [
        _major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=4.2),
        _major_market("ETH", "UETH", 3_200.0, mark_basis_bps=3.8),
        _major_market("SOL", "USOL", 180.0, mark_basis_bps=5.5),
        _major_market("HYPE", "HYPE", 25.0, mark_basis_bps=3.2),
    ]
    fetcher = _make_book_fetcher(majors)

    # 1. Default config (allow_baseline_floor_carry=False) preserves half_life_ratio<2.5 block
    cfg_default = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
    )
    snap_default = spa.scan_spot_perp_opportunities(
        cfg=cfg_default,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    for opp in snap_default.opportunities:
        assert not opp.eligible
        assert "half_life_ratio<2.5" in opp.reject_reason
        assert opp.baseline_floor_carry_override is False
        assert opp.net_deposit_apr_pct == pytest.approx(8.64, abs=0.05)

    # 2. Opt-in via config unblocks all 4 liquid majors at HyperCore's 10.95% baseline floor
    cfg_opt_in = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
        allow_baseline_floor_carry=True,
    )
    snap_opt_in = spa.scan_spot_perp_opportunities(
        cfg=cfg_opt_in,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    assert len(snap_opt_in.opportunities) == 4
    for opp in snap_opt_in.opportunities:
        assert opp.eligible is True
        assert opp.reject_reason == ""
        assert opp.baseline_floor_carry_override is True
        assert opp.payback_hours is not None and opp.payback_hours <= 120.0

    # 3. Env var HL_SPOT_PERP_ALLOW_BASELINE_CARRY=true enables override unless explicitly disabled
    monkeypatch.setenv("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", "true")
    snap_env = spa.scan_spot_perp_opportunities(
        cfg=cfg_default,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    assert all(o.eligible and o.baseline_floor_carry_override for o in snap_env.opportunities)

    snap_explicit_off = spa.scan_spot_perp_opportunities(
        cfg=cfg_default,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
        allow_baseline_floor_carry=False,
    )
    assert all((not o.eligible) and (not o.baseline_floor_carry_override) for o in snap_explicit_off.opportunities)


def test_h1_baseline_floor_carry_keeps_liquidity_basis_payback_and_l2_guards_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", raising=False)
    markets = [
        _major_market("LOWOI", "ULOWOI", 10.0, perp_oi_usd=20_000_000.0),
        _major_market("LOWVOL", "ULOWVOL", 10.0, spot_day_vol_usd=2_000_000.0),
        _major_market("NEGBASIS", "UNEGBASIS", 100.0, mark_basis_bps=-4.0),
        _major_market("SUBFLOOR", "USUBFLOOR", 100.0, funding_apr_pct=9.2),
        _major_market("THINBOOK", "UTHINBOOK", 100.0),
        _major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=4.0),
    ]
    fetcher = _make_book_fetcher(markets, thin_symbols={"THINBOOK"})
    cfg = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
        allow_baseline_floor_carry=True,
    )
    snap = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=markets,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    by_sym = {o.base_symbol: o for o in snap.opportunities}

    assert by_sym["BTC"].eligible is True
    assert by_sym["BTC"].baseline_floor_carry_override is True

    for blocked in ("LOWOI", "LOWVOL", "NEGBASIS", "SUBFLOOR", "THINBOOK"):
        assert by_sym[blocked].eligible is False, f"{blocked} must remain blocked"
        assert by_sym[blocked].baseline_floor_carry_override is False
        assert "half_life_ratio<2.5" in by_sym[blocked].reject_reason
    assert "thin_l2_book" in by_sym["THINBOOK"].reject_reason

    # High payback (> 120h) must NOT be waived even on liquid BTC
    cfg_high_fee = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
        allow_baseline_floor_carry=True,
        spot_maker_fee_bps=8.0,
        perp_maker_fee_bps=4.5,
    )
    snap_high_pb = spa.scan_spot_perp_opportunities(
        cfg=cfg_high_fee,
        markets=[_major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=1.0)],
        book_fetcher=_make_book_fetcher([_major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=1.0)]),
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    btc_pb = snap_high_pb.opportunities[0]
    assert btc_pb.payback_hours is not None and btc_pb.payback_hours > 120.0
    assert btc_pb.eligible is False
    assert btc_pb.baseline_floor_carry_override is False
    assert "half_life_ratio<2.5" in btc_pb.reject_reason


# --------------------------------------------------------------------------- H5a: Stress-Alpha TargetIntent Feed


def test_h5_stress_alpha_intents_convert_live_shaped_snapshots_and_ignore_noise(tmp_path: Path) -> None:
    liq_snap = {
        "observed_at_ms": 1_765_000_000_000,
        "funding_micro": [
            {
                "coin": "kPEPE",
                "settlements_measured": 12,
                "open_interest_usd": 28_000_000.0,
                "net_capture_5m_bps": 32.77,
                "receiver_side": "short",
            },
            # Noise: too few settlements
            {
                "coin": "DOGE",
                "settlements_measured": 3,
                "open_interest_usd": 40_000_000.0,
                "net_capture_5m_bps": 25.0,
                "receiver_side": "long",
            },
            # Noise: low OI & low edge
            {
                "coin": "MEME",
                "settlements_measured": 10,
                "open_interest_usd": 2_000_000.0,
                "net_capture_5m_bps": 18.0,
                "receiver_side": "short",
            },
            {
                "coin": "ETH",
                "settlements_measured": 12,
                "open_interest_usd": 400_000_000.0,
                "net_capture_5m_bps": 4.5,
                "receiver_side": "short",
            },
        ],
        "clusters": [
            {
                "coin": "BTC",
                "short_liq_0_2_usd": 2_020_000.0,
                "long_liq_0_2_usd": 250_000.0,
                "cascade_bias": "upside_squeeze",
            },
            # Noise: balanced cluster (< 2:1 asymmetry)
            {
                "coin": "SOL",
                "short_liq_0_2_usd": 2_000_000.0,
                "long_liq_0_2_usd": 1_400_000.0,
                "cascade_bias": "balanced",
            },
            # Noise: below $1.5M threshold
            {
                "coin": "AVAX",
                "short_liq_0_2_usd": 900_000.0,
                "long_liq_0_2_usd": 0.0,
                "cascade_bias": "upside_squeeze",
            },
        ],
    }
    defi_snap = {
        "observed_at_ms": 1_765_000_000_000,
        "stable_peg_arb": [
            {
                "pool_label": "PRJX V3 USDC/USDT0",
                "direction": "USDC -> USDT0",
                "net_peg_arb_bps": 6.81,
                "slippage_5k_bps": 0.30,
                "virtual_depth_usd": 12_000_000.0,
            },
            # Noise: low virtual depth
            {
                "pool_label": "Thin Pool USDC/USDT0",
                "direction": "USDC -> USDT0",
                "net_peg_arb_bps": 12.0,
                "slippage_5k_bps": 1.0,
                "virtual_depth_usd": 1_000_000.0,
            },
            # Noise: net edge < 3 bps
            {
                "pool_label": "Tight Pool USDC/USDT0",
                "direction": "USDC -> USDT0",
                "net_peg_arb_bps": 2.5,
                "slippage_5k_bps": 0.2,
                "virtual_depth_usd": 20_000_000.0,
            },
        ],
        "lst_depeg_arb": [
            {
                "pool_label": "Nest kHYPE/WHYPE",
                "base_symbol": "kHYPE",
                "nav_discount_bps": 10.5,
                "pool_fee_bps": 1.0,
                "slippage_25k_bps": 2.0,
                "onchain_tvl_usd": 1_500_000.0,
            },
            # Noise: low TVL
            {
                "pool_label": "Tiny LST",
                "base_symbol": "stHYPE",
                "nav_discount_bps": 20.0,
                "pool_fee_bps": 1.0,
                "slippage_25k_bps": 2.0,
                "onchain_tvl_usd": 150_000.0,
            },
        ],
    }

    equity = 250_000.0
    bundle = build_stress_alpha_intents_from_snapshots(
        liq_snap, defi_snap, equity_usd=equity, max_total_weight=0.08
    )
    assert isinstance(bundle, StressAlphaIntentBundle)
    assert bundle.liq_funding_count == 2
    assert bundle.defi_arb_count == 2
    assert len(bundle.intents) == 4
    assert bundle.total_notional_usd <= equity * 0.08 + 1e-6

    by_key = {(i.strategy_id, i.symbol): i for i in bundle.intents}
    pepe = by_key[("liq_funding_alpha", "kPEPE")]
    assert pepe.side == "short"
    assert pepe.horizon_hours == 1.0
    assert pepe.alpha_bps == pytest.approx(32.77 * 0.5, abs=1e-3)
    assert pepe.risk_budget_usd <= equity * 0.025 + 1e-6
    assert pepe.target_signed_notional_usd < 0.0

    btc = by_key[("liq_funding_alpha", "BTC")]
    assert btc.side == "long"
    assert btc.risk_budget_usd <= equity * 0.02 + 1e-6
    assert btc.target_signed_notional_usd > 0.0

    usdt0 = by_key[("hyperevm_defi_arb", "USDT0")]
    assert usdt0.side == "long"
    assert usdt0.horizon_hours == 4.0
    assert usdt0.alpha_bps == pytest.approx(6.51, abs=1e-3)

    khype = by_key[("hyperevm_defi_arb", "kHYPE")]
    assert khype.side == "long"
    assert khype.horizon_hours == 4.0
    assert khype.alpha_bps == pytest.approx(7.5, abs=1e-3)

    # Round-trip via disk helper and verify optimizer compatibility
    (tmp_path / "hl_liq_funding_alpha").mkdir()
    (tmp_path / "hl_hyperevm_defi").mkdir()
    (tmp_path / "hl_liq_funding_alpha" / "snapshot.json").write_text(json.dumps(liq_snap), encoding="utf-8")
    (tmp_path / "hl_hyperevm_defi" / "snapshot.json").write_text(json.dumps(defi_snap), encoding="utf-8")
    loaded = load_stress_alpha_intents(tmp_path, equity_usd=equity, max_total_weight=0.08)
    assert loaded.to_dict() == bundle.to_dict()

    opt = UnifiedPortfolioOptimizer(cfg=PortfolioOptimizerConfig(max_gross_leverage=1.5))
    res = opt.optimize(loaded.intents, equity_usd=equity)
    assert res.rejected_intents == {}
    assert res.converged is True


def test_h5_stress_alpha_enforces_group_and_global_weight_caps() -> None:
    equity = 200_000.0
    liq_snap = {
        "observed_at_ms": 1_765_000_000_000,
        "funding_micro": [
            {
                "coin": f"COIN{k}",
                "settlements_measured": 15,
                "open_interest_usd": 30_000_000.0,
                "net_capture_5m_bps": 80.0,  # hits 25 bps cap
                "receiver_side": "short",
            }
            for k in range(6)
        ],
        "clusters": [
            {"coin": "BTC", "short_liq_0_2_usd": 8_000_000.0, "long_liq_0_2_usd": 0.0},
            {"coin": "ETH", "short_liq_0_2_usd": 0.0, "long_liq_0_2_usd": 6_000_000.0},
        ],
    }
    defi_snap = {
        "observed_at_ms": 1_765_000_000_000,
        "stable_peg_arb": [
            {
                "pool_label": f"Pool {k}",
                "direction": "USDC -> USDT0",
                "net_peg_arb_bps": 20.0,
                "slippage_5k_bps": 0.5,
                "virtual_depth_usd": 50_000_000.0,
            }
            for k in range(4)
        ],
    }

    # First check individual group caps with high global ceiling
    wide = build_stress_alpha_intents_from_snapshots(
        liq_snap, defi_snap, equity_usd=equity, max_total_weight=0.50
    )
    micro_sum = sum(abs(i.target_signed_notional_usd) for i in wide.intents if i.horizon_hours == 1.0)
    cluster_sum = sum(abs(i.target_signed_notional_usd) for i in wide.intents if i.horizon_hours == 2.0)
    defi_sum = sum(abs(i.target_signed_notional_usd) for i in wide.intents if i.strategy_id == "hyperevm_defi_arb")
    assert micro_sum <= equity * 0.05 + 0.05
    assert cluster_sum <= equity * 0.02 + 0.05
    assert defi_sum <= equity * 0.05 + 0.05
    assert all(i.alpha_bps <= 25.0 for i in wide.intents)

    # Now verify global 8% cap binds across all combined intents
    tight = build_stress_alpha_intents_from_snapshots(
        liq_snap, defi_snap, equity_usd=equity, max_total_weight=0.08
    )
    assert tight.total_notional_usd <= equity * 0.08 + 0.05


# --------------------------------------------------------------------------- H5b: 30% APY Yield Decomposition


def test_h5_yield_target_exact_additive_bridge_and_gap() -> None:
    equity = 250_000.0
    cfg = YieldTargetConfig(
        target_net_apy_pct=30.0,
        max_gross_leverage=2.0,
        assumed_rebalances_per_year=365.0,
        one_way_cost_bps=3.0,
    )
    bundle = StressAlphaIntentBundle(
        intents=[],
        liq_funding_count=2,
        defi_arb_count=1,
        total_notional_usd=15_000.0,  # 6% of equity
        expected_weighted_alpha_bps=12.0,
    )
    bd = evaluate_portfolio_yield_target(
        equity_usd=equity,
        sleeve_weights={"spot_perp": 0.40, "cross_dex": 0.30, "hip3": 0.20, "stat_arb": 0.25},
        sleeve_expected_apr_pct={"spot_perp": 8.64, "cross_dex": 12.0, "hip3": 14.0, "stat_arb": 10.0},
        yield_stack_weight=0.35,
        yield_stack_apr_pct=9.5,
        freed_idle_weight=0.20,
        idle_base_apr_pct=0.0,
        reallocation_target_apr_pct=9.5,
        opposing_sleeve_flow_usd=130_000.0,
        stress_alpha_bundle=bundle,
        stress_events_per_year=52.0,
        config=cfg,
    )
    assert isinstance(bd, YieldTargetBreakdown)

    expected_baseline = 0.40 * 8.64 + 0.30 * 12.0 + 0.20 * 14.0 + 0.25 * 10.0  # 12.356%
    expected_ys = 0.35 * 9.5  # 3.325%
    expected_idle = 0.20 * 9.5  # 1.90%
    expected_netting = (130_000.0 * 3e-4 * 365.0 / equity) * 100.0  # 5.694%
    expected_stress = (15_000.0 / equity) * (12.0 / 100.0) * 52.0  # 0.3744%
    expected_total = expected_baseline + expected_ys + expected_idle + expected_netting + expected_stress

    assert bd.baseline_sleeve_apy_pct == pytest.approx(expected_baseline, abs=1e-4)
    assert bd.yield_stack_contribution_apy_pct == pytest.approx(expected_ys, abs=1e-4)
    assert bd.idle_floor_reallocation_gain_apy_pct == pytest.approx(expected_idle, abs=1e-4)
    assert bd.cross_sleeve_netting_savings_apy_pct == pytest.approx(expected_netting, abs=1e-4)
    assert bd.stress_alpha_gain_apy_pct == pytest.approx(expected_stress, abs=1e-4)
    assert bd.current_expected_net_apy_pct == pytest.approx(expected_total, abs=1e-3)
    assert bd.gap_to_target_apy_pct == pytest.approx(30.0 - expected_total, abs=1e-3)
    assert bd.progress_pct == pytest.approx((expected_total / 30.0) * 100.0, abs=0.02)
    assert bd.on_track_for_target is False

    payload = bd.to_dict()
    assert payload["target_net_apy_pct"] == 30.0
    assert any(row["lever"] == "remaining_gap_to_target" and row["status"] == "gap_open" for row in bd.top_levers)


def test_h5_yield_target_respects_leverage_cap_and_on_track_flag() -> None:
    # Gross weight = 4.0x exceeds max_gross_leverage = 2.0x -> scaled by 0.5x cleanly
    capped = evaluate_portfolio_yield_target(
        equity_usd=100_000.0,
        sleeve_weights={"spot_perp": 2.0, "cross_dex": 2.0},
        sleeve_expected_apr_pct={"spot_perp": 15.0, "cross_dex": 15.0},
        config=YieldTargetConfig(target_net_apy_pct=30.0, max_gross_leverage=2.0),
    )
    assert capped.baseline_sleeve_apy_pct == pytest.approx(30.0, abs=1e-4)
    assert capped.gap_to_target_apy_pct == 0.0
    assert capped.progress_pct == 100.0
    assert capped.on_track_for_target is True
    assert all(row["lever"] != "remaining_gap_to_target" for row in capped.top_levers)
