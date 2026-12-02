"""Regression tests for Audit Problem #3: Opportunity-Cost Net ROE Hurdle,
24h EWMA Deadband Exit Hysteresis, and Sliced Maker-First Execution.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_cross_dex_paper as cdx
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa

ROOT = Path(__file__).resolve().parents[1]


def _ts_h(h: int) -> int:
    # Monday 2025-12-01 15:00 UTC (NY_REGULAR session) + h hours
    return 1_764_601_200_000 + h * 3_600_000


def _load_cli_module(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 1. DRY Helpers


def test_resolve_live_reserve_benchmark_apr_and_net_roe(tmp_path: Path) -> None:
    t0, hlp, bench = pb.resolve_live_reserve_benchmark_apr(None)
    assert t0 == pytest.approx(10.42)
    assert hlp == pytest.approx(11.0)
    assert bench == pytest.approx(11.0)

    paper_dir = tmp_path / "paper"
    (paper_dir / "hl_hyperevm_defi").mkdir(parents=True)
    (paper_dir / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": 10.42}), encoding="utf-8"
    )
    (paper_dir / "hl_onchain_events").mkdir(parents=True)
    (paper_dir / "hl_onchain_events" / "latest_snapshot.json").write_text(
        json.dumps({"hlp_apr_pct": 11.24}), encoding="utf-8"
    )

    t0_live, hlp_live, bench_live = pb.resolve_live_reserve_benchmark_apr(tmp_path)
    assert t0_live == pytest.approx(10.42)
    assert hlp_live == pytest.approx(11.24)
    assert bench_live == pytest.approx(11.24)

    # 10.95% spread on $10k leg with $14,132 locked across both legs (~2.42x perp lev) -> ~7.75% Gross ROE
    net_roe = pb.compute_carry_net_roe_apr(
        spread_apr_pct=10.95,
        leg_notional_usd=10_000.0,
        total_locked_capital_usd=10_000.0 + 10_000.0 / 2.42,
        rt_cost_bps=11.0,
        amort_days=14.0,
    )
    assert net_roe < 7.75
    assert net_roe < bench_live + 4.0


# --------------------------------------------------------------------------- 2. Opportunity-Cost ROE Hurdle


def test_spot_perp_rejects_10_95_funding_at_2_42x_without_portfolio_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    (data_root / "hl_hyperevm_defi").mkdir(parents=True)
    (data_root / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": 10.42}), encoding="utf-8"
    )
    (data_root / "hl_onchain_events").mkdir(parents=True)
    (data_root / "hl_onchain_events" / "latest_snapshot.json").write_text(
        json.dumps({"hlp_apr_pct": 11.24}), encoding="utf-8"
    )

    opp = spa.SpotPerpOpportunity(
        base_symbol="ETH",
        spot_pair="UETH/USDC",
        spot_token="UETH",
        quote_token="USDC",
        asset_tier="Large Cap",
        is_proxy_hedge=False,
        only_isolated=False,
        max_leverage=25,
        spot_mid_px=3_000.0,
        perp_mark_px=3_000.0,
        perp_oracle_px=3_000.0,
        mark_basis_bps=0.0,
        funding_rate_h=0.0000125,
        funding_apr_pct=10.95,
        spot_day_vol_usd=10_000_000.0,
        perp_day_vol_usd=50_000_000.0,
        perp_oi_usd=100_000_000.0,
        entry_l2_slip_bps=1.0,
        exec_basis_bps=0.0,
        l2_full_fill_ok=True,
        one_way_fee_bps=5.5,
        capital_efficiency_pct=(2.42 / 3.42) * 100.0,
        net_deposit_apr_pct=10.95 * (2.42 / 3.42),
        boros_fixed_apr_pct=None,
        payback_hours=100.0,
        eligible=True,
        reject_reason="",
    )
    scan = spa.SpotPerpScanSnapshot(
        observed_at_ms=_ts_h(0),
        observed_at_utc="2025-12-01 15:00 UTC",
        hlp_apr_pct=11.24,
        hlp_tvl_usd=150_000_000.0,
        clip_usd=5_000.0,
        target_perp_leverage=2.42,
        use_maker_fees=True,
        opportunities=[opp],
    )
    monkeypatch.setattr(spa, "scan_spot_perp_opportunities", lambda *a, **kw: scan)
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        min_roe_excess_over_reserve_apr_pct=4.0,
        tier0_lending_apr_pct=10.42,
        enable_portfolio_margin=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=data_root / "hl_spot_perp_paper",
        cfg=cfg,
        now_ms=_ts_h(0),
        markets=[],
        book_fetcher=lambda _s: ([(2999.9, 50.0)], [(3000.1, 50.0)]),
        data_root=data_root,
    )
    assert "ETH" not in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1


def test_cross_dex_roe_hurdle_rejects_low_roe_and_accepts_high_roe(tmp_path: Path) -> None:
    t0 = _ts_h(0)
    hl_q = {
        "LOW": cds.DexMarketQuote("hyperliquid", "LOW", "LOW", 10.0, 0.00025, 22.0, 20_000_000.0, 10_000_000.0, 1.0),
        "HIGH": cds.DexMarketQuote("hyperliquid", "HIGH", "HIGH", 10.0, 0.00050, 44.0, 20_000_000.0, 10_000_000.0, 1.0),
    }
    lt_q = {
        "LOW": cds.DexMarketQuote("lighter", "LOW", "LOW", 10.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0),
        "HIGH": cds.DexMarketQuote("lighter", "HIGH", "HIGH", 10.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0),
    }

    def _book(_v: str, _s: str, coin: str = ""):
        return [(9.999, 50_000.0)], [(10.001, 50_000.0)]

    cfg = cdx.CrossDexPaperConfig(
        entry_apr_pct=20.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        max_breakeven_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_roe_excess_over_reserve_apr_pct=4.0,
        reserve_benchmark_apr_pct=11.0,
    )
    res = cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cdx",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=_book,
    )
    # LOW: 22% spread / 2x locked = 11% Gross ROE < 15% hurdle -> rejected
    assert "LOW" not in res["state"]["positions"]
    # HIGH: 44% spread / 2x locked = 22% Gross ROE > 15% hurdle -> accepted
    assert "HIGH" in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1


def test_cex_dex_roe_hurdle_rejects_low_roe_and_accepts_high_roe(tmp_path: Path) -> None:
    t0 = _ts_h(0)
    hl_q = {
        "LOW": cds.DexMarketQuote("hyperliquid", "LOW", "LOW", 10.0, 0.00014, 12.0, 20_000_000.0, 10_000_000.0, 1.0),
        "HIGH": cds.DexMarketQuote("hyperliquid", "HIGH", "HIGH", 10.0, 0.00030, 26.0, 20_000_000.0, 10_000_000.0, 1.0),
    }
    okx_q = {
        "LOW": cds.DexMarketQuote("okx", "LOW", "LOW-USDT-SWAP", 10.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0, funding_interval_h=8.0),
        "HIGH": cds.DexMarketQuote("okx", "HIGH", "HIGH-USDT-SWAP", 10.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0, funding_interval_h=8.0),
    }

    def _book(_v: str, _s: str, coin: str = ""):
        return [(9.999, 50_000.0)], [(10.001, 50_000.0)]

    cfg = cxd.CexDexPaperConfig(
        entry_apr_pct=10.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        max_payback_hours=500.0,
        min_half_life_to_breakeven_ratio=0.0,
        enforce_cex_settlement_clock=False,
        min_roe_excess_over_reserve_apr_pct=4.0,
        reserve_benchmark_apr_pct=11.0,
    )
    res = cxd.run_cex_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cxd",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=_book,
    )
    # LOW: 12% spread at 2x per_leg_leverage -> 12% Gross ROE < 15% hurdle -> rejected
    assert "LOW" not in res["state"]["positions"]
    # HIGH: 26% spread at 2x per_leg_leverage -> ~25.5% Net ROE > 15% hurdle -> accepted
    assert "HIGH" in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1


def test_hip3_roe_hurdle_rejects_low_roe_and_accepts_high_roe(tmp_path: Path) -> None:
    t0 = _ts_h(0)
    markets = [
        hip3.Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:LOW", "LOW", 100.0, 100.0, 0.0, 12.0 / 876000.0, 12.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
        hip3.Hip3BuilderMarket("io", "IO", "io:LOW", "LOW", 100.0, 100.0, 0.0, 0.0, 0.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
        hip3.Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:HIGH", "HIGH", 100.0, 100.0, 0.0, 26.0 / 876000.0, 26.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
        hip3.Hip3BuilderMarket("io", "IO", "io:HIGH", "HIGH", 100.0, 100.0, 0.0, 0.0, 0.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
    ]

    def _book(_sym: str):
        return [(99.99, 500.0)], [(100.01, 500.0)]

    cfg = h3p.Hip3PaperConfig(
        entry_apr_pct=10.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        max_payback_hours=48.0,
        min_half_life_to_breakeven_ratio=0.0,
        block_off_hours_entries=False,
        min_roe_excess_over_reserve_apr_pct=4.0,
        reserve_benchmark_apr_pct=11.0,
    )
    res = h3p.run_hip3_paper_tick(
        None,
        state_dir=tmp_path / "hip3",
        cfg=cfg,
        now_ms=t0,
        markets=markets,
        book_fetcher=_book,
    )
    assert "LOW" not in res["state"]["positions"]
    assert "HIGH" in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1


# --------------------------------------------------------------------------- 3. 24h EWMA Deadband & HIP-3 4h Guard


def test_hip3_never_exits_at_4h_apr_decay_before_24h_hold_and_payback(tmp_path: Path) -> None:
    t0 = _ts_h(0)

    def _mk(short_apr: float) -> list[hip3.Hip3BuilderMarket]:
        return [
            hip3.Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 140.0, 140.0, 0.0, short_apr / 876000.0, short_apr, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
            hip3.Hip3BuilderMarket("io", "IO", "io:NVDA", "NVDA", 140.0, 140.0, 0.0, 0.0, 0.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
        ]

    books = {
        "xyz:NVDA": ([(139.99, 500.0)], [(140.01, 500.0)]),
        "io:NVDA": ([(139.99, 500.0)], [(140.01, 500.0)]),
    }
    cfg = h3p.Hip3PaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        hard_flip_confirm_ticks=3,
        ewma_exit_apr_pct=-3.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        exit_review_window_hours=24.0,
        exit_cost_bleed_ratio=1.0,
        hysteresis_bleed_exit_cost_ratio=1.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        block_off_hours_entries=False,
        defer_off_hours_soft_exits=False,
    )
    r0 = h3p.run_hip3_paper_tick(None, state_dir=tmp_path / "hip3", cfg=cfg, now_ms=t0, markets=_mk(30.0), book_fetcher=lambda s: books[s])
    assert "NVDA" in r0["state"]["positions"]

    # 4 hours of mild negative noise (-0.44%..-5.0%): must NOT exit on apr_decay
    for h_step, apr in ((1, -0.44), (2, -2.0), (3, -5.0), (4, -5.0)):
        r_hold = h3p.run_hip3_paper_tick(
            None, state_dir=tmp_path / "hip3", cfg=cfg, now_ms=t0 + h_step * 3_600_000, markets=_mk(apr), book_fetcher=lambda s: books[s]
        )
        assert "NVDA" in r_hold["state"]["positions"]

    # Extreme squeeze (-55% <= -50%) exits immediately
    r_emg = h3p.run_hip3_paper_tick(
        None, state_dir=tmp_path / "hip3", cfg=cfg, now_ms=t0 + 5 * 3_600_000, markets=_mk(-55.0), book_fetcher=lambda s: books[s]
    )
    assert "NVDA" not in r_emg["state"]["positions"]


def test_single_tick_noise_suppressed_and_extreme_squeeze_exits_in_cross_and_cex_dex(tmp_path: Path) -> None:
    t0 = _ts_h(0)

    def _book(_v: str, _s: str, coin: str = ""):
        return [(99.99, 50_000.0)], [(100.01, 50_000.0)]

    # Cross-DEX
    cdx_cfg = cdx.CrossDexPaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        hard_flip_confirm_ticks=3,
        ewma_exit_apr_pct=-3.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        exit_review_window_hours=24.0,
        exit_cost_bleed_ratio=1.0,
        hysteresis_bleed_exit_cost_ratio=1.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
    )
    hl_open = {"SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 100.0, 0.0004, 35.0, 20_000_000.0, 10_000_000.0, 1.0)}
    lt_open = {"SOL": cds.DexMarketQuote("lighter", "SOL", "SOL", 100.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0)}
    cdx.run_cross_dex_paper_tick(None, state_dir=tmp_path / "cdx", cfg=cdx_cfg, now_ms=t0, hl_quotes=hl_open, lighter_quotes=lt_open, extended_quotes={}, book_fetcher=_book)  # type: ignore[arg-type]
    hl_noise = {"SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 100.0, -0.00005, -5.0, 20_000_000.0, 10_000_000.0, 1.0)}
    r_cdx_noise = cdx.run_cross_dex_paper_tick(None, state_dir=tmp_path / "cdx", cfg=cdx_cfg, now_ms=t0 + 3_600_000, hl_quotes=hl_noise, lighter_quotes=lt_open, extended_quotes={}, book_fetcher=_book)  # type: ignore[arg-type]
    assert "SOL" in r_cdx_noise["state"]["positions"]
    hl_emg = {"SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 100.0, -0.00065, -55.0, 20_000_000.0, 10_000_000.0, 1.0)}
    r_cdx_emg = cdx.run_cross_dex_paper_tick(None, state_dir=tmp_path / "cdx", cfg=cdx_cfg, now_ms=t0 + 2 * 3_600_000, hl_quotes=hl_emg, lighter_quotes=lt_open, extended_quotes={}, book_fetcher=_book)  # type: ignore[arg-type]
    assert "SOL" not in r_cdx_emg["state"]["positions"]

    # CEX x DEX
    cxd_cfg = cxd.CexDexPaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        hard_flip_confirm_ticks=3,
        ewma_exit_apr_pct=-3.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        exit_review_window_hours=24.0,
        exit_cost_bleed_ratio=1.0,
        hysteresis_bleed_exit_cost_ratio=1.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        max_payback_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        enforce_cex_settlement_clock=False,
    )
    okx_open = {"SOL": cds.DexMarketQuote("okx", "SOL", "SOL-USDT-SWAP", 100.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0, funding_interval_h=8.0)}
    cxd.run_cex_dex_paper_tick(None, state_dir=tmp_path / "cxd", cfg=cxd_cfg, now_ms=t0, hl_quotes=hl_open, cex_quotes_by_venue={"okx": okx_open}, book_fetcher=_book)  # type: ignore[arg-type]
    r_cxd_noise = cxd.run_cex_dex_paper_tick(None, state_dir=tmp_path / "cxd", cfg=cxd_cfg, now_ms=t0 + 3_600_000, hl_quotes=hl_noise, cex_quotes_by_venue={"okx": okx_open}, book_fetcher=_book)  # type: ignore[arg-type]
    assert "SOL" in r_cxd_noise["state"]["positions"]
    r_cxd_emg = cxd.run_cex_dex_paper_tick(None, state_dir=tmp_path / "cxd", cfg=cxd_cfg, now_ms=t0 + 2 * 3_600_000, hl_quotes=hl_emg, cex_quotes_by_venue={"okx": okx_open}, book_fetcher=_book)  # type: ignore[arg-type]
    assert "SOL" not in r_cxd_emg["state"]["positions"]


# --------------------------------------------------------------------------- 4. Sliced Maker-First Execution


def test_cex_dex_and_hip3_sliced_maker_first_execution(tmp_path: Path) -> None:
    t0 = _ts_h(0)

    # Book has $2,500 depth at tight spread (1 bps), then a wide 50 bps gap for >$2,500!
    # Full $8k/$5k clip fails max_l2_slip_bps=5.0, while $1,750 child_clip_usd passes cleanly!
    def _sliced_book(_v: str, _s: str, coin: str = ""):
        return [(99.99, 25.0), (99.40, 500.0)], [(100.01, 25.0), (100.60, 500.0)]

    hl_q = {"ARB": cds.DexMarketQuote("hyperliquid", "ARB", "ARB", 100.0, 0.0005, 44.0, 20_000_000.0, 10_000_000.0, 1.0)}
    okx_q = {"ARB": cds.DexMarketQuote("okx", "ARB", "ARB-USDT-SWAP", 100.0, 0.0, 0.0, 20_000_000.0, 10_000_000.0, 1.0, funding_interval_h=8.0)}
    cxd_cfg = cxd.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        child_clip_usd=1_750.0,
        enable_adaptive_clip_sizing=False,
        enable_dynamic_slip_payback_gate=False,
        max_l2_slip_bps=5.0,
        entry_apr_pct=20.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        max_payback_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        enforce_cex_settlement_clock=False,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        use_passive_alo=True,
        maker_subslot_lvr_bps=0.5,
    )
    r_cxd = cxd.run_cex_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cxd_slice",
        cfg=cxd_cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=_sliced_book,
    )
    assert "ARB" in r_cxd["state"]["positions"]
    assert r_cxd["state"]["positions"]["ARB"]["leg_notional_usd"] == pytest.approx(1_750.0)

    # HIP-3 Growth Mode ALO with $5,000 slot and $1,750 child slice
    markets = [
        hip3.Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 100.0, 100.0, 0.0, 40.0 / 876000.0, 40.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
        hip3.Hip3BuilderMarket("io", "IO", "io:NVDA", "NVDA", 100.0, 100.0, 0.0, 0.0, 0.0, 8_000_000.0, 5_000_000.0, False, 20, growth_mode=True),
    ]
    h3_cfg = h3p.Hip3PaperConfig(
        slot_notional_usd=5_000.0,
        child_clip_usd=1_750.0,
        max_l2_slip_bps=5.0,
        entry_apr_pct=20.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        max_payback_hours=48.0,
        min_half_life_to_breakeven_ratio=0.0,
        block_off_hours_entries=False,
        require_growth_mode=True,
        use_taker_fees=False,
        use_passive_alo=True,
    )
    r_h3 = h3p.run_hip3_paper_tick(
        None,
        state_dir=tmp_path / "h3_slice",
        cfg=h3_cfg,
        now_ms=t0,
        markets=markets,
        book_fetcher=lambda _s: ([(99.99, 25.0), (99.40, 500.0)], [(100.01, 25.0), (100.60, 500.0)]),
    )
    assert "NVDA" in r_h3["state"]["positions"]
    assert r_h3["state"]["positions"]["NVDA"]["leg_notional_usd"] == pytest.approx(1_750.0)
    assert r_h3["state"]["positions"]["NVDA"]["entry_fee_bps"] == pytest.approx(0.60)


# --------------------------------------------------------------------------- 5. CLI Runner Defaults


def test_cli_runner_defaults_aligned_for_audit_remediation() -> None:
    import inspect

    for rel, expected in (
        (
            "scripts/analytics/run_hl_spot_perp_paper_tick.py",
            {
                "min_roe_excess_over_reserve_apr_pct": 4.0,
                "ewma_exit_tau_hours": 24.0,
                "ewma_exit_apr_pct": -3.0,
                "exit_review_window_hours": 24.0,
                "exit_cost_bleed_ratio": 1.0,
                "hard_flip_apr_pct": -25.0,
                "hard_flip_confirm_ticks": 3,
                "emergency_flip_apr_pct": -50.0,
            },
        ),
        (
            "scripts/analytics/run_hl_cross_dex_paper_tick.py",
            {
                "min_roe_excess_over_reserve_apr_pct": 4.0,
                "exit_ewma_half_life_hours": 24.0,
                "ewma_exit_apr_pct": -3.0,
                "exit_review_window_hours": 24.0,
                "exit_cost_bleed_ratio": 1.0,
                "hard_flip_apr_pct": -25.0,
                "hard_flip_confirm_ticks": 3,
                "emergency_flip_apr_pct": -50.0,
            },
        ),
        (
            "scripts/analytics/run_hl_cex_dex_paper_tick.py",
            {
                "min_roe_excess_over_reserve_apr_pct": 4.0,
                "exit_ewma_half_life_hours": 24.0,
                "ewma_exit_apr_pct": -3.0,
                "exit_review_window_hours": 24.0,
                "exit_cost_bleed_ratio": 1.0,
                "hard_flip_apr_pct": -25.0,
                "hard_flip_confirm_ticks": 3,
                "emergency_flip_apr_pct": -50.0,
                "use_maker_fees": True,
                "use_hl_maker_fee": True,
                "use_passive_alo": True,
                "maker_subslot_lvr_bps": 0.5,
                "child_clip_usd": 1_750.0,
                "min_adaptive_clip_usd": 1_500.0,
            },
        ),
        (
            "scripts/analytics/run_hl_hip3_paper_tick.py",
            {
                "min_roe_excess_over_reserve_apr_pct": 4.0,
                "exit_ewma_half_life_hours": 24.0,
                "ewma_exit_apr_pct": -3.0,
                "exit_review_window_hours": 24.0,
                "exit_cost_bleed_ratio": 1.0,
                "hard_flip_apr_pct": -25.0,
                "hard_flip_confirm_ticks": 3,
                "emergency_flip_apr_pct": -50.0,
                "min_hold_hours_before_soft_exit": 24.0,
                "require_growth_mode": True,
                "use_taker_fees": False,
                "use_passive_alo": True,
                "child_clip_usd": 1_750.0,
            },
        ),
    ):
        mod = _load_cli_module(rel)
        sig = inspect.signature(mod.main)
        for param_name, exp_val in expected.items():
            assert sig.parameters[param_name].default.default == exp_val, f"{rel}:{param_name}"
