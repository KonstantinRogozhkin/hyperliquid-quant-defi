"""Regression & verification tests for Wave-2 PR A:
- Crisis-CTA v3 (13 Crypto + 9 HIP-3 GrowthMacro9, 70/30 bucket split, dual horizons, carry tilt,
  HIP-3 builder live funding fetch fix, Growth Mode 0.30 bps ALO cost, user-authorized 10% cap)
- Stat-Arb v3 (29-pair ultra-liquid universe, MeanReversionProbabilityModel overlay + confidence sizer,
  disabled MFE partial-TP, positive-carry asymmetric exit, live liquidity floor)
- Honest collateral calibration (2.55% HyperCore earn, 5.14% sUSDe, wrong-footed/chop stresses)
- HyperEVM Yield Stack live DeFiLlama /lendBorrow negative-carry loop blocking & utilization gating
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_capital_efficiency as ce
from hl_quant import hl_hyperevm_yield_stack as hys
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.scheduler import build_job_specs
from scripts.analytics import run_hl_stat_arb_paper_tick as sa_cli


# ---------------------------------------------------------------------------
# 1. Crisis-CTA v3 + 10% Directional Cap + HIP-3 Builder Live Funding Fix
# ---------------------------------------------------------------------------


def test_cta_v3_universe_dual_horizons_bucket_split_and_carry_tilt() -> None:
    assert len(ap.CTA_UNIVERSE_V2) == 13
    assert len(ap.CTA_HIP3_GROWTH_MACRO_UNIVERSE) == 9
    assert len(ap.CTA_UNIVERSE_V3) == 22
    # Standard-fee xyz:GOLD and single-name tech equities must not be in GrowthMacro9
    assert "xyz:GOLD" not in ap.CTA_HIP3_GROWTH_MACRO_UNIVERSE
    assert "xyz:NVDA" not in ap.CTA_HIP3_GROWTH_MACRO_UNIVERSE
    assert "xyz:SILVER" in ap.CTA_HIP3_GROWTH_MACRO_UNIVERSE
    assert "xyz:CL" in ap.CTA_HIP3_GROWTH_MACRO_UNIVERSE

    # 70-day closes with realistic ~40% annualized daily noise so 60d HIP-3 horizon is active
    # and weights sit well below per-asset cap_c (showing carry-tilt scaling clearly).
    closes_down_crypto = [100.0 * (0.996**i) * (1.0 + 0.02 * (1 if i % 2 == 0 else -1)) for i in range(70)]
    closes_up_crypto = [100.0 * (1.004**i) * (1.0 + 0.02 * (1 if i % 2 == 0 else -1)) for i in range(70)]
    closes_down_macro = [50.0 * (0.997**i) * (1.0 + 0.015 * (1 if i % 2 == 0 else -1)) for i in range(70)]
    closes = {
        "BTC": closes_down_crypto,
        "ETH": closes_up_crypto,
        "xyz:SILVER": closes_down_macro,
        "xyz:CL": closes_down_macro,
    }
    # Carry tilt: short BTC with +25% funding -> *1.25; long ETH with +50% funding -> *0.50
    cfg_no_tilt = ap.AutopilotConfig(
        cta_tsmom_horizons=(5, 10, 20, 40),
        cta_hip3_tsmom_horizons=(10, 20, 40, 60),
        cta_hip3_macro_bucket_share=0.30,
        enable_cta_funding_carry_tilt=False,
        cta_max_asset_weight=0.80,
    )
    cfg_tilt = ap.AutopilotConfig(
        cta_tsmom_horizons=(5, 10, 20, 40),
        cta_hip3_tsmom_horizons=(10, 20, 40, 60),
        cta_hip3_macro_bucket_share=0.30,
        enable_cta_funding_carry_tilt=True,
        cta_max_asset_weight=0.80,
    )
    fund_map = {"BTC": 25.0, "ETH": 50.0, "xyz:SILVER": 20.0, "xyz:CL": 5.0}
    res_plain = ap.compute_crisis_cta_weights(closes, cfg=cfg_no_tilt, funding_apr_by_coin=fund_map)
    res_tilt = ap.compute_crisis_cta_weights(closes, cfg=cfg_tilt, funding_apr_by_coin=fund_map)

    assert res_tilt["assets"]["BTC"]["carry_tilt_mult"] == pytest.approx(1.25)
    assert res_tilt["assets"]["ETH"]["carry_tilt_mult"] == pytest.approx(0.50)
    assert res_tilt["assets"]["xyz:SILVER"]["carry_tilt_mult"] == pytest.approx(1.25)
    assert res_tilt["assets"]["xyz:CL"]["carry_tilt_mult"] == pytest.approx(1.0)
    # Relative to ETH long, BTC short becomes strictly heavier after carry tilt
    assert abs(res_tilt["weights"]["BTC"]) / max(abs(res_tilt["weights"]["ETH"]), 1e-6) > (
        abs(res_plain["weights"]["BTC"]) / max(abs(res_plain["weights"]["ETH"]), 1e-6)
    )

    # 70/30 Crypto / HIP-3 Macro bucket split holds cleanly when both buckets are active
    w = res_plain["weights"]
    crypto_gross = sum(abs(v) for k, v in w.items() if ":" not in k)
    hip3_gross = sum(abs(v) for k, v in w.items() if ":" in k)
    assert hip3_gross / (crypto_gross + hip3_gross) == pytest.approx(0.30, abs=0.02)


def test_autopilot_fetches_hip3_builder_live_funding_and_applies_growth_mode_turnover_bps(tmp_path: Path) -> None:
    """HIP-3 CTA legs must query metaAndAssetCtxs(dex=bdex) instead of paying 10% fallback funding cost."""
    data_root = tmp_path / "paper"
    ap_dir = data_root / "hl_autopilot"
    t0 = 1_797_000_000_000
    t1 = t0 + 24 * 3_600_000
    queried_dexes: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        req_type = body.get("type")
        if req_type == "candleSnapshot":
            coin = body["req"]["coin"]
            # Clean downtrend so CTA shorts xyz:SILVER
            bars = [
                {"t": t0 - (75 - i) * 86_400_000, "T": t0 - (74 - i) * 86_400_000, "c": str(round(50.0 * (0.992**i), 4))}
                for i in range(74)
            ]
            if coin == "xyz:SILVER":
                return httpx.Response(200, json=bars)
            return httpx.Response(200, json=bars)
        if req_type == "allMids":
            if body.get("dex") == "xyz":
                return httpx.Response(200, json={"xyz:SILVER": "27.5"})
            return httpx.Response(200, json={"BTC": "60000.0"})
        if req_type == "metaAndAssetCtxs":
            queried_dexes.append(body.get("dex"))
            if body.get("dex") == "xyz":
                # +40% APR funding -> short xyz:SILVER RECEIVES +40% APR instead of paying -10% fallback!
                f_hr = 0.40 / ap.HOURS_PER_YEAR
                return httpx.Response(
                    200,
                    json=[
                        {"universe": [{"name": "xyz:SILVER"}]},
                        [{"funding": str(f_hr), "markPx": "27.5"}],
                    ],
                )
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "BTC"}]},
                    [{"funding": "0.00001", "markPx": "60000.0"}],
                ],
            )
        return httpx.Response(404)

    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_directional_weight=0.10,
        min_crisis_cta_floor_weight=0.07,
        cta_universe=("xyz:SILVER",),
        enable_cta_hip3_equities=False,
        cta_funding_cost_apr_pct=10.0,
        cta_turnover_cost_bps=1.5,
        cta_hip3_growth_turnover_cost_bps=0.3,
        use_sleeve_maker_rebalance_costs=True,
        enable_cta_collateral_yield=False,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r1 = ap.run_autopilot_tick(client, data_root=data_root, state_dir=ap_dir, cfg=cfg, now_ms=t0)
        assert "xyz" in queried_dexes
        # Bootstrap entry cost uses 0.30 bps Growth Mode fee, strictly smaller than 1.5 bps HyperCore fee!
        w_silv = r1["state"]["cta_state"]["weights"]["xyz:SILVER"]
        assert w_silv < 0.0
        cta_alloc_1 = r1["state"]["sleeve_allocations_usd"]["crisis_cta"]
        assert cta_alloc_1 > 0.0
        expected_gm_cost = (cta_alloc_1 + r1["state"]["cta_state"]["cum_cost_usd"]) * abs(w_silv) * (0.3 / 1e4)
        assert r1["state"]["cta_state"]["cum_cost_usd"] == pytest.approx(expected_gm_cost, rel=0.02)

        # Tick 2 (+24h): flat price, short xyz:SILVER receives +40% APR funding -> net positive CTA PnL!
        r2 = ap.run_autopilot_tick(client, data_root=data_root, state_dir=ap_dir, cfg=cfg, now_ms=t1)
        assert r2["state"]["sleeve_allocations_usd"]["crisis_cta"] > cta_alloc_1


# ---------------------------------------------------------------------------
# 2. Stat-Arb V3: Ultra-Liq Universe, MeanReversionProbabilityModel, Asym Exit & Liquidity Floor
# ---------------------------------------------------------------------------


def test_stat_arb_v3_universe_and_reversion_probability_model_overlay() -> None:
    assert len(sa.STAT_ARB_V3_ULTRA_LIQ_PAIRS) == 29
    pair_ids = {f"{a}/{b}" for a, b in sa.STAT_ARB_V3_ULTRA_LIQ_PAIRS}
    # Zero delisted, dead, or HIP-3 bleeder pairs in V3 universe
    for bad in ("TON/SUI", "AAVE/MKR", "DYDX/ARB", "HYPE/SOL", "HYPE/ETH", "PENDLE/ENA", "SOL/SUI"):
        assert bad not in pair_ids
        assert bad in sa.STAT_ARB_V3_BLACKLISTED_PAIRS
    assert not any(":" in p for p in pair_ids)

    model = sa.DEFAULT_REVERSION_PROB_MODEL
    calm_features = {
        "z_score": 2.25,
        "ou_half_life": 12.0,
        "half_life_change_24h": 0.1,
        "adf_tstat": -3.5,
        "hurst": 0.25,
        "spread_vol_ratio": 0.85,
        "net_funding_apr": 10.0,
        "btc_vol_regime": 0.55,
        "leg_breakout_z": 0.5,
        "z_accel": 0.0,
        "drift_z": 0.9,
    }
    cascade_features = {
        **calm_features,
        "btc_vol_regime": 3.2,
        "z_score": 3.4,
        "adf_tstat": -0.3,
        "leg_breakout_z": 3.5,
    }
    p_calm = model.predict_probability(calm_features)
    p_cascade = model.predict_probability(cascade_features)
    assert p_calm > 0.53
    assert p_cascade < 0.45
    assert model.confidence_size_multiplier(p_calm) > 1.0
    assert model.confidence_size_multiplier(0.4784) == pytest.approx(0.65)
    assert model.confidence_size_multiplier(0.5588) == pytest.approx(1.35)


def test_stat_arb_v3_positive_carry_asymmetric_exit_and_no_mfe_clip(tmp_path: Path) -> None:
    """Open pair carrying >= +15% net funding holds past z=0 until z >= +0.15 instead of exiting at z=0.0."""
    # Construct 60-bar cointegrated series where z currently sits at +0.05 (past 0.0, but < +0.15)
    base_b = [100.0] * 60
    # Spread log(A/B) mean=0, std=0.01, last bar slightly above 0 (+0.05 sigma)
    alternating = [0.01 if i % 2 == 0 else -0.01 for i in range(59)]
    sd_est = float(sum(x * x for x in alternating) / 58) ** 0.5
    series_a = [100.0 * math.exp(x) for x in alternating] + [100.0 * math.exp(0.05 * sd_est)]

    state_dir = tmp_path / "hl_stat_arb_paper"
    state_dir.mkdir(parents=True)
    t0 = 1_797_000_000_000
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 90_000.0,
                "swept_treasury_usd": 0.0,
                "last_tick_ms": t0,
                "positions": {
                    "ETH/SOL": {
                        "pair": "ETH/SOL",
                        "coin_a": "ETH",
                        "coin_b": "SOL",
                        "cluster": "majors_l1",
                        "sign_a": 1.0,  # Long ETH / Short SOL (entered at z < -2.2)
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                        "margin_locked_usd": 10_000.0,
                        "last_px_a": series_a[-1],
                        "last_px_b": 100.0,
                        "entry_z": -2.4,
                        "cum_cost_usd": 3.0,
                        "cum_pair_pnl_usd": 200.0,
                        "net_pnl_usd": 197.0,
                        "mfe_bps": 120.0,  # > 75 bps, would fire MFE partial TP if enabled
                        "hours_held": 5.0,
                        "opened_ms": t0 - 5 * 3_600_000,
                        "last_accrual_ms": t0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = sa.StatArbPaperConfig(
        use_alo_maker=False,
        enable_mfe_partial_tp=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        exit_z=0.10,
        pos_funding_apr_thresh=15.0,
        pos_funding_exit_z=-0.15,
    )
    # Short SOL receives +30% APR funding -> net carry = +30% >= +15% -> holds at z=+0.05!
    rates_pos = {"ETH": 0.0, "SOL": 0.30 / 8760.0}
    res_hold = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("ETH", "SOL"),),
        candle_closes={"ETH": series_a, "SOL": base_b, "BTC": base_b},
        live_marks={"ETH": series_a[-1], "SOL": 100.0, "BTC": 100.0},
        funding_rates_h=rates_pos,
    )
    assert "ETH/SOL" in res_hold["state"]["positions"]
    assert not any(t["action"] == "PARTIAL_CLOSE" for t in res_hold["trades_this_tick"])

    # Once z advances to +0.20 (>= +0.15 overshoot target), voluntary TP closes cleanly!
    series_a_tp = [100.0 * math.exp(x) for x in alternating] + [100.0 * math.exp(0.20 * sd_est)]
    res_close = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("ETH", "SOL"),),
        candle_closes={"ETH": series_a_tp, "SOL": base_b, "BTC": base_b},
        live_marks={"ETH": series_a_tp[-1], "SOL": 100.0, "BTC": 100.0},
        funding_rates_h=rates_pos,
    )
    assert "ETH/SOL" not in res_close["state"]["positions"]
    assert any(t["action"] == "CLOSE" and str(t["reason"]).startswith("mean_reverted") for t in res_close["trades_this_tick"])


def test_stat_arb_v3_live_liquidity_floor_and_scheduler_cli_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify scheduler wires all Stat-Arb V3 flags cleanly through Typer CLI
    jobs = {j.name: j for j in build_job_specs()}
    sa_cmd = jobs["stat_arb_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--use-v3-ultra-liq-universe" in sa_cmd
    assert "--no-enable-mfe-partial-tp" in sa_cmd
    assert "--enable-reversion-prob-model" in sa_cmd
    assert "--max-slots" in sa_cmd and "14" in sa_cmd
    assert "--target-risk-usd" in sa_cmd and "950" in sa_cmd
    assert "--pos-funding-apr-thresh" in sa_cmd and "15.0" in sa_cmd
    assert "--min-pair-oi-usd" in sa_cmd and "3500000" in sa_cmd

    captured: dict[str, Any] = {}

    def fake_run(_client: Any, *, state_dir: Path, data_root: Path, cfg: sa.StatArbPaperConfig, exit_only: bool) -> dict[str, Any]:
        captured["cfg"] = cfg
        return {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}, "trades_this_tick": []}

    monkeypatch.setattr(sa, "run_stat_arb_paper_tick", fake_run)
    runner = CliRunner()
    cli_res = runner.invoke(sa_cli.app, sa_cmd[2:])
    assert cli_res.exit_code == 0, cli_res.output
    pcfg: sa.StatArbPaperConfig = captured["cfg"]
    assert pcfg.use_v3_ultra_liq_universe is True
    assert pcfg.enable_mfe_partial_tp is False
    assert pcfg.enable_reversion_prob_model is True
    assert pcfg.max_slots == 14
    assert pcfg.max_pairs_per_cluster == 4
    assert pcfg.max_pairs_per_coin == 2
    assert pcfg.target_risk_usd == pytest.approx(950.0)
    assert pcfg.slot_equity_frac == pytest.approx(0.12)
    assert pcfg.max_vol_scale == pytest.approx(1.25)
    assert pcfg.stop_cooldown_hours == 48.0
    assert pcfg.enable_adaptive_hl_exit is True
    assert pcfg.time_stop_half_life_mult == pytest.approx(3.5)
    assert pcfg.require_non_negative_funding is False
    assert pcfg.max_adverse_funding_apr_pct == pytest.approx(15.0)
    assert pcfg.max_entry_z_accel == pytest.approx(0.05)
    assert pcfg.stationarity_lookback_bars == 168
    assert pcfg.enable_vol_adaptive_entry_z is True
    assert pcfg.pos_funding_apr_thresh == pytest.approx(15.0)
    assert pcfg.pos_funding_exit_z == pytest.approx(-0.15)
    assert pcfg.min_pair_oi_usd == pytest.approx(3_500_000.0)
    assert pcfg.max_pair_impact_spread_bps == pytest.approx(15.0)

    # 2. Verify live liquidity floor rejects sub-$3.5M OI pair when quotes are fetched
    thin_q = {
        "ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 3000.0, 0.0, 0.0, 1e9, 5e8, 0.5),
        "THIN": cds.DexMarketQuote("hyperliquid", "THIN", "THIN", 10.0, 0.0, 0.0, 1e6, 500_000.0, 4.0),
        "BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 60000.0, 0.0, 0.0, 2e9, 1e9, 0.2),
    }
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c, info_url="": thin_q)
    alternating = [0.01 if i % 2 == 0 else -0.01 for i in range(59)]
    sd_est = float(sum(x * x for x in alternating) / 58) ** 0.5
    sa_s = [100.0 * math.exp(x) for x in alternating] + [100.0 * math.exp(-2.4 * sd_est)]
    sb_s = [100.0] * 60
    res_liq = sa._run_stat_arb_paper_tick_locked(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=tmp_path / "liq_check",
        cfg=sa.StatArbPaperConfig(
            use_alo_maker=False,
            min_pair_oi_usd=3_500_000.0,
            max_pair_impact_spread_bps=15.0,
            min_tp_cost_mult=0.0,
        ),
        now_ms=1_797_000_000_000,
        pairs=(("ETH", "THIN"),),
        candle_closes={"ETH": sa_s, "THIN": sb_s, "BTC": sb_s},
        live_marks=None,
    )
    assert not res_liq["state"]["positions"]
    assert res_liq["state"]["gate_rejections"].get("liquidity_gate", 0) >= 1


# ---------------------------------------------------------------------------
# 3. Honest Collateral Calibration & HyperEVM Yield Stack lendBorrow Guards
# ---------------------------------------------------------------------------


def test_honest_collateral_defaults_and_10pct_cta_stress_audit() -> None:
    cfg = ce.YieldCollateralConfig()
    assert cfg.usdh_tbill_apr_pct == pytest.approx(2.55)
    assert cfg.susde_apr_pct == pytest.approx(5.14)
    assert ap.AutopilotConfig().yield_collateral_usdh_apr_pct == pytest.approx(2.55)
    assert ap.AutopilotConfig().yield_collateral_susde_apr_pct == pytest.approx(5.14)

    audit = ce.run_portfolio_regime_and_stress_audit(nav_usd=250_000.0)
    assert audit["all_stresses_passed"] is True
    assert audit["stress_tests"]["S1_flash_crash_35pct"]["nav_impact_pct"] == pytest.approx(-2.40, abs=0.05)
    assert audit["stress_tests"]["S1b_wrongfoot_crash_35pct"]["survives_10pct_limit"] is True
    assert audit["stress_tests"]["S5_sideways_chop_cta_15pct"]["nav_impact_pct"] == pytest.approx(-1.50, abs=0.05)
    assert audit["stress_tests"]["S3_susde_depeg_5pct"]["stressed_mmr_coverage_x"] >= 10.0
    assert audit["regimes"]["base"]["net_apr_pct"] >= 20.0


def test_hyperevm_yield_stack_lend_borrow_blocks_negative_carry_and_excludes_resolv() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "info" in url:
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "HYPE"}]},
                    [{"markPx": "32.0", "funding": str(0.06 / 8760.0)}],
                ],
            )
        if "lendBorrow" in url:
            return httpx.Response(
                200,
                json=[
                    {"pool": "p-khype-m", "apyBaseBorrow": 10.25, "apyRewardBorrow": 0.0},
                    {"pool": "p-limusd-m", "apyBaseBorrow": 14.76, "apyRewardBorrow": 0.0},
                    {"pool": "p-hlend-usdc", "totalSupplyUsd": 10_000_000.0, "totalBorrowUsd": 9_030_000.0},
                ],
            )
        if "yields.llama.fi/pools" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"pool": "p-resolv", "chain": "Hyperliquid L1", "project": "resolv", "symbol": "USR", "tvlUsd": 50_000_000, "apy": 25.0},
                        {"pool": "p-khype", "chain": "Hyperliquid L1", "project": "kinetiq-khype", "symbol": "KHYPE", "tvlUsd": 300_000_000, "apy": 2.05},
                        {"pool": "p-khype-m", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "KHYPE", "tvlUsd": 20_000_000, "apy": 0.1},
                        {"pool": "p-limusd-m", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "LIMUSD", "tvlUsd": 12_000_000, "apy": 0.1},
                        {"pool": "p-hlend-usdc", "chain": "Hyperliquid L1", "project": "hyperlend-pooled", "symbol": "USDC", "tvlUsd": 10_000_000, "apy": 5.2},
                        {"pool": "p-earn", "chain": "Hyperliquid L1", "project": "hyperliquid-earn", "symbol": "USDC", "tvlUsd": 80_000_000, "apy": 2.55},
                        {"pool": "p-limusd", "chain": "Hyperliquid L1", "project": "liminal-basis", "symbol": "LIMUSD", "tvlUsd": 9_570_000, "apy": 10.55},
                        {"pool": "p-val", "chain": "Hyperliquid L1", "project": "valantis-sthype-restaking", "symbol": "STHYPE", "tvlUsd": 15_000_000, "apy": 4.86},
                        {"pool": "p-hbeat", "chain": "Hyperliquid L1", "project": "hyperbeat-earn", "symbol": "USDC", "tvlUsd": 18_000_000, "apy": 4.96},
                        {"pool": "p-feusdt0", "chain": "Hyperliquid L1", "project": "morpho-blue", "symbol": "FEUSDT0V2", "tvlUsd": 11_000_000, "apy": 5.28},
                        {"pool": "p-felix-feusd", "chain": "Hyperliquid L1", "project": "felix-cdp", "symbol": "FEUSD", "tvlUsd": 14_000_000, "apy": 8.1},
                        {"pool": "p-felix-usdc", "chain": "Hyperliquid L1", "project": "felix-cdp", "symbol": "USDC", "tvlUsd": 7_000_000, "apy": 4.4},
                        {"pool": "p-hlp", "chain": "Hyperliquid L1", "project": "hyperliquid-hlp", "symbol": "HLP", "tvlUsd": 150_000_000, "apy": 13.5},
                    ]
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inp = hys.fetch_hyperevm_yield_inputs(client)

    assert inp.khype_borrow_apr_pct == pytest.approx(10.25)
    assert inp.limusd_borrow_apr_pct == pytest.approx(14.76)
    assert inp.hyperlend_usdc_utilization_pct == pytest.approx(90.3)
    assert inp.hyperlend_usdc_utilization_gated is True
    assert inp.hyperliquid_earn_usdc_apy_pct == pytest.approx(2.55)
    assert inp.liminal_limusd_apy_pct == pytest.approx(10.55)
    assert inp.valantis_sthype_apy_pct == pytest.approx(4.86)
    assert inp.hyperbeat_usdc_apy_pct == pytest.approx(4.96)
    assert inp.morpho_feusdt0_apy_pct == pytest.approx(5.28)
    # Pure Felix USDC separated cleanly from Felix FEUSD Stability Pool
    assert inp.felix_usdc_apy_pct == pytest.approx(4.4)
    assert inp.felix_feusd_stability_apy_pct == pytest.approx(8.1)

    strats = hys.build_hyperevm_yield_strategies(inp)
    loop_row = next(s for s in strats if s.name.startswith("Composable Loop:"))
    assert loop_row.rate_type == "Blocked (Neg-Carry)"
    assert loop_row.allocatable is False
    assert "NEGATIVE-CARRY LOOP BLOCKED" in loop_row.key_risks
    val_row = next(s for s in strats if "Valantis stHYPE" in s.name)
    assert val_row.net_deposit_apr_pct > 0.0
    lim_row = next(s for s in strats if "LIMUSD" in s.name)
    assert "БЕЗ лупинга" in lim_row.key_risks


def test_codex_regression_utilization_gate_and_blocked_loop_excluded_downstream(tmp_path: Path) -> None:
    """Codex P2 regressions: HyperLend >88% utilization & Blocked (Neg-Carry) loops must be excluded downstream."""
    from hl_quant import hl_payback as pb
    from hl_quant import hl_spot_perp_arb as sp

    # Even with 20% 30d Boros fixed bid producing +14.28% net APR on the loop row,
    # live borrow 10.25% >= kHYPE(2.05%) + floating(6.0%) blocks the loop from allocation.
    inp = hys.HyperEvmYieldInputs(
        observed_at_ms=1_797_000_000_000,
        hype_mark_px=32.0,
        hype_funding_apr_pct=6.0,
        boros_hype_market_name="HYPE-30D",
        boros_hype_fixed_bid_apr_pct=20.0,
        boros_hype_days_to_maturity=30.0,
        khype_apy_pct=2.05,
        khype_tvl_usd=300_000_000.0,
        sthype_apy_pct=2.0,
        sthype_tvl_usd=50_000_000.0,
        morpho_feusd_apy_pct=4.5,
        morpho_feusd_tvl_usd=10_000_000.0,
        hyperlend_khype_tvl_usd=20_000_000.0,
        felix_whype_tvl_usd=15_000_000.0,
        liminal_xhype_apy_pct=8.0,
        hlp_apr_pct=11.0,
        hlp_tvl_usd=150_000_000.0,
        hyperlend_usdc_apy_pct=12.0,
        hyperlend_usdc_tvl_usd=10_000_000.0,
        felix_usdc_apy_pct=4.4,
        felix_usdc_tvl_usd=8_000_000.0,
        khype_borrow_apr_pct=10.25,
        hyperlend_usdc_utilization_pct=95.0,
        hyperlend_usdc_utilization_gated=True,
    )
    strats = hys.build_hyperevm_yield_strategies(inp)
    loop_row = next(s for s in strats if s.name.startswith("Composable Loop:"))
    assert loop_row.rate_type == "Blocked (Neg-Carry)"
    assert loop_row.allocatable is False
    assert loop_row.net_deposit_apr_pct > 10.0  # positive due to Boros leg, yet still blocked!
    assert hys.is_allocatable_yield_stack_strategy(loop_row) is False

    # Build snapshot where ONLY the blocked loop has a huge APR (14.28%) and another valid strategy has 7.5%
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True)
    snap_doc = {
        "inputs": inp.to_dict(),
        "strategies": [
            loop_row.to_dict(),
            {
                "name": "Safe Floating Stack",
                "rate_type": "Floating",
                "allocatable": True,
                "net_deposit_apr_pct": 7.5,
                "liq_buffer_pct": 40.0,
            },
        ],
    }
    (ys_dir / "snapshot.json").write_text(json.dumps(snap_doc), encoding="utf-8")

    # 1. HyperLend 12% APY at 95% util MUST be ignored; Morpho 4.5% wins instead of 12.0%
    t0_pb, _, _ = pb.resolve_live_reserve_benchmark_apr(tmp_path, default_tier0_apr_pct=3.0)
    assert t0_pb == pytest.approx(4.5)

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path, default_tier0_lending_apr_pct=3.0)
    assert sleeves["tier0_lending_reserve"]["apr_pct"] == pytest.approx(4.5)
    assert sleeves["tier0_lending_reserve"]["yield_stack_apr_pct"] == pytest.approx(7.5)

    sp_t0, sp_ys, _ = sp._load_yield_benchmarks(tmp_path, sp.SpotPerpPaperConfig(tier0_lending_apr_pct=3.0))
    assert sp_t0 == pytest.approx(4.5)
    assert sp_ys == pytest.approx(7.5)


def test_codex_regression_statarb_half_life_change_history_and_max_slot_notional_clamp(tmp_path: Path) -> None:
    """Codex P2 regressions: prob model retains >=lookback+24 bars AND respects max_slot_notional_usd after conf scale."""
    rng = np.random.default_rng(77)
    n_bars = 120
    # Slowly reverting early segment -> rapidly reverting recent segment so hl_change_24h != 0.5
    spread = np.zeros(n_bars, dtype=float)
    for t in range(1, n_bars):
        phi = 0.96 if t < 70 else 0.55
        spread[t] = phi * spread[t - 1] + 0.008 * float(rng.standard_normal())
    sd_tail = float(np.std(spread[-60:-1], ddof=1))
    spread[-1] = -2.6 * sd_tail
    sa_s = [100.0 * math.exp(float(x)) for x in spread]
    sb_s = [100.0] * n_bars
    btc_s = [50_000.0 * math.exp(0.002 * math.sin(i / 5.0)) for i in range(n_bars)]

    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=200_000.0,
        use_alo_maker=False,
        use_beta_neutral_sizing=False,
        enable_vol_parity_sizing=False,  # default False!
        enable_reversion_prob_model=True,
        reversion_prob_min_threshold=0.05,  # ensure entry executes
        reversion_prob_hi_threshold=0.20,   # drive entry_conf_scale to max_scale (1.35)
        reversion_prob_max_scale=1.35,
        target_risk_usd=1_200.0,
        max_slot_notional_usd=10_500.0,
        min_slot_notional_usd=2_000.0,
        max_half_life_hours=0.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        enable_vol_normalized_drift_filter=False,
        max_drift_divergence_ann_pct=0.0,
        enable_vol_jump_exit=False,
        min_tp_cost_mult=0.0,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "statarb_codex_reg",
        cfg=cfg,
        now_ms=1_797_000_000_000,
        pairs=(("ETH", "SOL"),),
        candle_closes={"ETH": sa_s, "SOL": sb_s, "BTC": btc_s},
        live_marks={"ETH": sa_s[-1], "SOL": sb_s[-1], "BTC": btc_s[-1]},
        funding_rates_h={"ETH": 0.0, "SOL": 0.0001, "BTC": 0.0},
    )
    sig = res["signals"][0]
    # Real 24h half-life change computed instead of constant 0.5 fallback!
    assert sig["half_life_change_24h"] != pytest.approx(0.5)
    pos = res["state"]["positions"]["ETH/SOL"]
    assert pos["entry_conf_scale"] == pytest.approx(1.35)
    # Explicit max_slot_notional_usd cap MUST still hold after confidence scaling!
    assert pos["notional_a_usd"] <= 10_500.0 + 1e-6
    assert pos["notional_b_usd"] <= 10_500.0 + 1e-6


def test_codex_regression_stablecoin_loop_borrow_and_cov_vt_bucket_split() -> None:
    """Codex P2 regressions: ignore HyperLend kHYPE token borrow APR, and preserve 70/30 CTA split after cov-VT."""
    # 1. HyperLend pooled KHYPE borrow APR (40%) must NOT contaminate stablecoin debt cost;
    #    HyperLend pooled USDC borrow APR (11.5%) IS the borrowed stablecoin rate.
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "info" in url:
            return httpx.Response(200, json=[{"universe": [{"name": "HYPE"}]}, [{"markPx": "30.0", "funding": "0.00001"}]])
        if "yields.llama.fi/pools" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"pool": "p-hlend-khype", "chain": "Hyperliquid L1", "project": "hyperlend-pooled", "symbol": "KHYPE", "tvlUsd": 25_000_000, "apy": 0.5},
                        {"pool": "p-hlend-usdc", "chain": "Hyperliquid L1", "project": "hyperlend-pooled", "symbol": "USDC", "tvlUsd": 12_000_000, "apy": 5.0},
                        {"pool": "p-khype", "chain": "Hyperliquid L1", "project": "kinetiq-khype", "symbol": "KHYPE", "tvlUsd": 300_000_000, "apy": 2.1},
                        {"pool": "p-hlp", "chain": "Hyperliquid L1", "project": "hyperliquid-hlp", "symbol": "HLP", "tvlUsd": 150_000_000, "apy": 12.0},
                    ]
                },
            )
        if "lendBorrow" in url:
            return httpx.Response(
                200,
                json=[
                    {"pool": "p-hlend-khype", "apyBaseBorrow": 40.0, "apyRewardBorrow": 0.0},
                    {"pool": "p-hlend-usdc", "apyBaseBorrow": 11.5, "apyRewardBorrow": 0.0, "totalSupplyUsd": 12e6, "totalBorrowUsd": 8e6},
                ],
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        inp = hys.fetch_hyperevm_yield_inputs(client)
    assert inp.khype_borrow_apr_pct == pytest.approx(11.5)

    # 2. CTA 70/30 Crypto/Macro split must remain 70/30 AFTER covariance vol-targeting scales up & clips at 0.45!
    # Low-vol trends force vt_mult=3.0 so single crypto coin clips at 0.45 while macro coin would clip at 0.45 (50/50) without re-enforcement.
    rng = np.random.default_rng(11)
    closes_cov = {
        "BTC": [100.0 * math.exp(0.0020 * i + 0.0015 * float(rng.standard_normal())) for i in range(45)],
        "xyz:NVDA": [100.0 * math.exp(0.0020 * i + 0.0015 * float(rng.standard_normal())) for i in range(45)],
    }
    cfg_cov = ap.AutopilotConfig(
        cta_universe=("BTC", "xyz:NVDA"),
        cta_hip3_macro_bucket_share=0.30,
        enable_cta_cov_vol_target=True,
        cta_target_ann_vol=0.40,  # drives vt_mult -> 3.0x
        cta_max_asset_weight=0.45,
        cta_max_leverage=2.0,
        cta_min_open_weight=0.01,
        cta_weight_deadband=0.0,
    )
    res_cov = ap.compute_crisis_cta_weights(closes_cov, cfg=cfg_cov)
    w_btc = abs(res_cov["weights"]["BTC"])
    w_nvda = abs(res_cov["weights"]["xyz:NVDA"])
    assert res_cov["cov_vol_target_applied"] is True
    assert w_btc > 0.0 and w_nvda > 0.0
    assert w_nvda / (w_btc + w_nvda) == pytest.approx(0.30, abs=0.01)
    assert w_btc / (w_btc + w_nvda) == pytest.approx(0.70, abs=0.01)
