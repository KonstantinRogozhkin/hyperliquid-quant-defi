"""Comprehensive unit, invariant, integration, and latency tests for Architecture v2.2 Pillar 2.

Covers:
- :mod:`hl_quant.portfolio_optimizer` (:class:`UnifiedPortfolioOptimizer`)
- :mod:`hl_quant.central_treasury` (:class:`CentralTreasuryEngine`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from hl_quant.central_treasury import (
    HARD_MAX_HLP_WEIGHT,
    CentralTreasuryConfig,
    CentralTreasuryEngine,
    MarginBreakdown,
    TreasuryAllocationPlan,
)
from hl_quant.instrument_registry import (
    EligibilityPolicy,
    FactorStore,
    InstrumentRegistry,
    InstrumentSpec,
)
from hl_quant.portfolio_optimizer import (
    PortfolioOptimizationResult,
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
    to_execution_target_weights,
)

# --------------------------------------------------------------------------- Helpers


def _make_intent(
    strategy_id: str,
    symbol: str,
    side: str,
    alpha_bps: float,
    target_signed_notional_usd: float,
    *,
    risk_budget_usd: float | None = None,
    horizon_hours: float = 24.0,
    confidence: float = 1.0,
) -> TargetIntent:
    rb = abs(target_signed_notional_usd) if risk_budget_usd is None else risk_budget_usd
    return TargetIntent(
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        alpha_bps=alpha_bps,
        horizon_hours=horizon_hours,
        risk_budget_usd=rb,
        target_signed_notional_usd=target_signed_notional_usd,
        confidence=confidence,
    )


# --------------------------------------------------------------------------- Portfolio Optimizer Tests


def test_optimizer_tc_deadband_eliminates_whipsaw_zero_trade() -> None:
    """When marginal alpha gain <= gamma * c_i, proximal L1 soft-thresholding guarantees exact zero trade."""
    cfg = PortfolioOptimizerConfig(
        default_one_way_cost_bps=5.0,
        tc_aversion_gamma=1.0,
        risk_aversion_lambda=2.0,
        min_trade_notional_usd=0.0,  # test pure L1 mathematical deadband, not dust filter
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg)

    # Case 1: Starting from flat with |alpha| <= 5.0 bps
    intents = [
        _make_intent("xs_funding", "BTC", "long", 4.5, 10_000.0),
        _make_intent("xs_funding", "ETH", "short", -4.5, -10_000.0),
        _make_intent("xs_funding", "SOL", "long", 2.0, 5_000.0),
        _make_intent("xs_funding", "HYPE", "short", -2.0, -5_000.0),
    ]
    res = opt.optimize(intents, equity_usd=100_000.0)
    assert res.converged is True
    assert all(w == 0.0 for w in res.target_weights.values())
    assert all(d == 0.0 for d in res.net_deltas_usd.values())
    assert res.net_delta_flow_usd == 0.0
    assert res.gross_intent_flow_usd == pytest.approx(30_000.0)
    assert res.pretrade_netting_efficiency_pct == pytest.approx(100.0)
    assert res.estimated_fee_savings_usd == pytest.approx(30_000.0 * 5e-4)

    # Case 2: Starting from an existing feasible neutral portfolio with tiny alpha perturbation
    cur_pos = {"BTC": 8_000.0, "ETH": -8_000.0}
    # Diagonal cov so marginal risk gradient at w_prev = [+0.08, -0.08]:
    # 2 * lam * var * w_prev = 2 * 2.0 * 0.002 * 0.08 = 0.00064 = 6.4 bps
    # If alpha = [+8.0, -8.0] bps, net gradient is |8.0 - 6.4| = 1.6 bps <= 5.0 bps -> ZERO trade!
    cov = np.diag([0.002, 0.002])
    intents_hold = [
        _make_intent("xs_carry", "BTC", "long", 8.0, 9_500.0),
        _make_intent("xs_carry", "ETH", "short", -8.0, -9_500.0),
    ]
    res_hold = opt.optimize(
        intents_hold,
        equity_usd=100_000.0,
        current_positions_usd=cur_pos,
        cov_matrix=cov,
        cov_symbols=["BTC", "ETH"],
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res_hold.net_deltas_usd["BTC"] == 0.0
    assert res_hold.net_deltas_usd["ETH"] == 0.0
    assert res_hold.target_notionals_usd["BTC"] == pytest.approx(8_000.0)
    assert res_hold.target_notionals_usd["ETH"] == pytest.approx(-8_000.0)


def test_optimizer_pretrade_netting_and_strategy_attribution() -> None:
    """Opposing strategy intents on the same coin cancel pre-trade with exact netting telemetry."""
    opt = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(
            default_one_way_cost_bps=4.0,
            max_coin_weight=0.08,
            min_trade_notional_usd=10.0,
        )
    )

    # Full cancellation on BTC (+10k vs -10k) and partial netting on ETH (+12k vs -4k) + short SOL (-8k)
    intents = [
        _make_intent("strat_carry", "BTC", "long", 25.0, 10_000.0),
        _make_intent("strat_mr", "BTC", "short", 25.0, -10_000.0),  # positive magnitude with side="short"
        _make_intent("strat_carry", "ETH", "long", 35.0, 12_000.0),
        _make_intent("strat_mr", "ETH", "short", -15.0, -4_000.0),
        _make_intent("strat_mr", "SOL", "short", -30.0, -8_000.0),
    ]
    res = opt.optimize(
        intents,
        equity_usd=100_000.0,
        betas_by_coin={"BTC": 1.0, "ETH": 1.0, "SOL": 1.0},
    )
    # BTC opposing equal intents net to exact zero alpha & zero position
    assert res.target_weights["BTC"] == pytest.approx(0.0, abs=1e-9)
    assert res.net_deltas_usd["BTC"] == pytest.approx(0.0, abs=1e-9)
    # ETH net positive, SOL net negative
    assert res.target_weights["ETH"] > 0.0
    assert res.target_weights["SOL"] < 0.0
    assert res.gross_intent_flow_usd == pytest.approx(44_000.0)
    assert res.net_delta_flow_usd < res.gross_intent_flow_usd
    assert res.pretrade_netting_efficiency_pct > 50.0
    assert res.estimated_fee_savings_usd > 0.0

    # Per-strategy attribution sums to final target_notionals_usd for every coin
    for coin in ("BTC", "ETH", "SOL"):
        attr_sum = sum(
            strat_map.get(coin, 0.0) for strat_map in res.per_strategy_attribution.values()
        )
        assert attr_sum == pytest.approx(res.target_notionals_usd[coin], abs=1e-6)


def test_optimizer_enforces_dollar_beta_neutrality_and_caps() -> None:
    """Optimizer strictly enforces dollar neutrality, BTC beta neutrality, coin cap, and gross leverage."""
    fs = FactorStore()
    betas = {"BTC": 1.0, "ETH": 1.2, "SOL": 1.6, "HYPE": 1.8, "LINK": 0.9, "PAXG": 0.15}
    for coin, b in betas.items():
        fs.update(coin, rolling_beta_btc=b, sigma_1s_bps=1.6, ts_ms=1_760_000_000_000)

    cfg = PortfolioOptimizerConfig(
        max_coin_weight=0.12,
        max_gross_leverage=0.50,
        max_net_dollar_frac=0.02,
        max_net_beta=0.03,
        default_one_way_cost_bps=2.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg, factor_store=fs)

    # Strongly skewed long-biased alphas across varied betas to stress neutrality & leverage constraints
    intents = [
        _make_intent("xs_alpha", "HYPE", "long", 65.0, 20_000.0),
        _make_intent("xs_alpha", "SOL", "long", 55.0, 20_000.0),
        _make_intent("xs_alpha", "ETH", "long", 45.0, 20_000.0),
        _make_intent("xs_alpha", "BTC", "short", -30.0, -15_000.0),
        _make_intent("xs_alpha", "LINK", "short", -40.0, -15_000.0),
        _make_intent("xs_alpha", "PAXG", "short", -35.0, -15_000.0),
    ]
    res = opt.optimize(intents, equity_usd=100_000.0)
    assert isinstance(res, PortfolioOptimizationResult)
    assert abs(res.net_dollar_frac) <= cfg.max_net_dollar_frac + 1e-6
    assert abs(res.net_btc_beta) <= cfg.max_net_beta + 1e-6
    assert res.gross_leverage <= cfg.max_gross_leverage + 1e-6
    assert res.gross_leverage > 0.10  # actually deploys risk
    for coin, w in res.target_weights.items():
        assert abs(w) <= cfg.max_coin_weight + 1e-6, f"{coin} weight {w} breached max_coin_weight"


def test_optimizer_directional_sleeve_hard_cap() -> None:
    """Directional sleeve (e.g. crisis_cta) is hard-capped at max_directional_sleeve_weight."""
    cfg = PortfolioOptimizerConfig(
        max_coin_weight=0.15,
        max_directional_sleeve_weight=0.05,
        default_one_way_cost_bps=1.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg)
    intents = [
        _make_intent("crisis_cta", "BTC", "long", 120.0, 20_000.0),
        _make_intent("crisis_cta", "ETH", "short", -120.0, -20_000.0),
    ]
    res = opt.optimize(
        intents,
        equity_usd=100_000.0,
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res.gross_leverage <= cfg.max_directional_sleeve_weight + 1e-6
    assert abs(res.target_weights["BTC"]) <= cfg.max_directional_sleeve_weight + 1e-6
    assert abs(res.target_weights["ETH"]) <= cfg.max_directional_sleeve_weight + 1e-6


def test_optimizer_registry_eligibility_blocks_new_and_unwinds_held() -> None:
    """Ineligible symbols are rejected; held ineligible positions are cleanly forced to 0.0 unwind."""
    reg = InstrumentRegistry()
    reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 90_000.0, "oi_usd": 500e6, "day_vol_usd": 900e6, "impact_spread_bps": 1.2},
            "ETH": {"mark_px": 3_000.0, "oi_usd": 200e6, "day_vol_usd": 400e6, "impact_spread_bps": 2.0},
            "WLFI": {"mark_px": 0.25, "oi_usd": 20e6, "day_vol_usd": 25e6, "impact_spread_bps": None},
            "OLD": {"mark_px": 1.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "impact_spread_bps": 2.0, "is_delisted": True},
        }
    )
    opt = UnifiedPortfolioOptimizer(registry=reg, eligibility_policy=EligibilityPolicy())

    intents = [
        _make_intent("xs", "BTC", "long", 40.0, 10_000.0),
        _make_intent("xs", "ETH", "short", -40.0, -10_000.0),
        _make_intent("xs", "WLFI", "long", 80.0, 10_000.0),  # missing impact spread -> rejected
        _make_intent("xs", "BAD_NAN", "long", float("nan"), 5_000.0),  # non-finite -> rejected
    ]
    # Desk currently holds an open position in delisted OLD and ineligible WLFI
    res = opt.optimize(
        intents,
        equity_usd=100_000.0,
        current_positions_usd={"WLFI": 4_500.0, "OLD": -3_000.0},
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res.rejected_intents["WLFI"] == "missing_impact_spread"
    assert res.rejected_intents["OLD"] == "delisted"
    assert any("BAD_NAN" in k for k in res.rejected_intents)

    # Both held ineligible coins forced to exact 0.0 unwind
    assert res.target_weights["WLFI"] == 0.0
    assert res.net_deltas_usd["WLFI"] == pytest.approx(-4_500.0)
    assert res.target_weights["OLD"] == 0.0
    assert res.net_deltas_usd["OLD"] == pytest.approx(3_000.0)

    # Execution helper preserves explicit 0.0 targets for forced unwinds so ExecutionCore closes them
    exec_w = to_execution_target_weights(res)
    assert exec_w == UnifiedPortfolioOptimizer.to_execution_target_weights(res)
    assert exec_w["WLFI"] == 0.0
    assert exec_w["OLD"] == 0.0
    assert exec_w["BTC"] > 0.0
    assert exec_w["ETH"] < 0.0


def test_optimizer_min_trade_filter_and_validation() -> None:
    """Drops dust trades below min_trade_notional_usd and rejects invalid equity."""
    cfg = PortfolioOptimizerConfig(
        min_trade_notional_usd=500.0,
        default_one_way_cost_bps=0.5,
        risk_aversion_lambda=10.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg)
    with pytest.raises(ValueError, match="equity_usd"):
        opt.optimize([], equity_usd=0.0)
    with pytest.raises(ValueError, match="equity_usd"):
        opt.optimize([], equity_usd=float("nan"))

    # Small equity so desired trade (~$100) is below $500 min_trade_notional_usd
    intents = [
        _make_intent("s1", "BTC", "long", 6.0, 200.0),
        _make_intent("s1", "ETH", "short", -6.0, -200.0),
    ]
    res = opt.optimize(
        intents,
        equity_usd=5_000.0,
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res.net_deltas_usd["BTC"] == 0.0
    assert res.net_deltas_usd["ETH"] == 0.0
    assert res.target_weights["BTC"] == 0.0


def test_optimizer_50_assets_deterministic_and_sub_5ms_latency() -> None:
    """50-asset multi-strategy optimization is deterministic and solves in < 5 ms."""
    rng = np.random.default_rng(42)
    n_assets = 50
    symbols = [f"COIN{i:02d}" for i in range(n_assets)]
    betas = {sym: float(0.6 + 0.02 * (i % 35)) for i, sym in enumerate(symbols)}

    # Realistic 3-factor + idiosyncratic covariance matrix
    factors = rng.normal(0.0, 0.02, size=(n_assets, 3))
    cov = factors @ factors.T + np.diag(rng.uniform(0.001, 0.004, size=n_assets))

    intents: list[TargetIntent] = []
    alphas = rng.normal(0.0, 28.0, size=n_assets)
    for i, sym in enumerate(symbols):
        a = float(alphas[i])
        side = "long" if a >= 0 else "short"
        intents.append(_make_intent("xs_mom", sym, side, a, (1.0 if a >= 0 else -1.0) * 5_000.0))
        if i % 3 == 0:
            # Second overlapping strategy to exercise pre-trade netting
            opp = -a * 0.6
            intents.append(
                _make_intent("xs_rev", sym, "long" if opp >= 0 else "short", opp, (1.0 if opp >= 0 else -1.0) * 3_000.0)
            )

    cur_pos = {symbols[i]: float(rng.uniform(-3_000.0, 3_000.0)) for i in range(0, n_assets, 2)}
    opt = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.10,
            max_gross_leverage=1.40,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
            default_one_way_cost_bps=3.0,
        )
    )

    # Warm-up + 5 timed runs for stable median latency
    res1 = opt.optimize(
        intents,
        equity_usd=250_000.0,
        current_positions_usd=cur_pos,
        cov_matrix=cov,
        cov_symbols=symbols,
        betas_by_coin=betas,
    )
    latencies: list[float] = []
    res2 = res1
    for _ in range(5):
        res2 = opt.optimize(
            intents,
            equity_usd=250_000.0,
            current_positions_usd=cur_pos,
            cov_matrix=cov,
            cov_symbols=symbols,
            betas_by_coin=betas,
        )
        latencies.append(res2.solve_ms)

    median_ms = float(np.median(latencies))
    # Determinism check
    assert res1.target_weights == res2.target_weights
    assert res1.objective_value == res2.objective_value
    assert res1.iterations == res2.iterations
    # Feasibility check
    assert abs(res1.net_dollar_frac) <= 0.02 + 1e-6
    assert abs(res1.net_btc_beta) <= 0.03 + 1e-6
    assert res1.gross_leverage <= 1.40 + 1e-6
    assert all(abs(w) <= 0.10 + 1e-6 for w in res1.target_weights.values())
    # Latency SLA: < 5 ms standalone for 50 assets (15 ms ceiling under parallel xdist/CI CPU contention)
    import os

    sla_ms = 15.0 if (os.environ.get("CI") or os.environ.get("PYTEST_XDIST_WORKER")) else 5.0
    assert median_ms < sla_ms, f"50-asset median solve latency {median_ms:.3f} ms exceeded {sla_ms:.1f} ms SLA"


# --------------------------------------------------------------------------- Central Treasury Tests


def test_central_treasury_margin_separates_cross_and_independent_hip3_dexes() -> None:
    """Cross-margin pools HyperCore; HIP-3 builder DEXes clear independently without cross-DEX netting."""
    reg = InstrumentRegistry()
    reg.register(InstrumentSpec(symbol="BTC", max_leverage=40, only_isolated=False))
    reg.register(InstrumentSpec(symbol="ETH", max_leverage=25, only_isolated=False))
    reg.register(InstrumentSpec(symbol="MEME", max_leverage=3, only_isolated=True))
    reg.register(InstrumentSpec(symbol="xyz:NVDA", dex="xyz", base_symbol="NVDA", only_isolated=True, max_leverage=10))
    reg.register(InstrumentSpec(symbol="io:NVDA", dex="io", base_symbol="NVDA", only_isolated=True, max_leverage=10))
    reg.register(InstrumentSpec(symbol="para:SP500", dex="para", base_symbol="SP500", only_isolated=True, max_leverage=10))

    treasury = CentralTreasuryEngine(
        cfg=CentralTreasuryConfig(
            default_cross_leverage=3.0,
            hip3_isolated_leverage=2.0,
            margin_safety_buffer_frac=0.02,
        ),
        registry=reg,
    )

    # Opposite legs on xyz:NVDA (+10k) and io:NVDA (-10k) MUST NOT net across DEXes!
    mb = treasury.compute_margin_requirement(
        {
            "BTC": 30_000.0,
            "ETH": -30_000.0,
            "MEME": 4_000.0,
            "xyz:NVDA": 10_000.0,
            "io:NVDA": -10_000.0,
            "para:SP500": 6_000.0,
        },
        equity_usd=100_000.0,
    )
    assert isinstance(mb, MarginBreakdown)
    assert mb.cross_margin_usd == pytest.approx((30_000.0 + 30_000.0) / 3.0)
    assert mb.by_dex_usd["hypercore"] == pytest.approx(20_000.0)
    assert mb.by_dex_usd["xyz"] == pytest.approx(5_000.0)
    assert mb.by_dex_usd["io"] == pytest.approx(5_000.0)
    assert mb.by_dex_usd["para"] == pytest.approx(3_000.0)
    assert mb.by_dex_usd["isolated"] == pytest.approx(2_000.0)
    assert mb.hip3_isolated_margin_usd == pytest.approx(15_000.0)
    assert mb.safety_buffer_usd == pytest.approx(2_000.0)
    assert mb.total_required_margin_usd == pytest.approx(37_000.0)
    assert mb.free_collateral_usd == pytest.approx(63_000.0)


def test_central_treasury_hlp_caps_daily_inflow_and_locked_floor() -> None:
    """Enforces <= 5% HLP hard cap, daily inflow cap, and 96h locked floor without forced redemption."""
    treasury = CentralTreasuryEngine(
        cfg=CentralTreasuryConfig(
            max_hlp_weight=0.10,  # even if configured > 5%, hard cap <= 5% must hold!
            target_hlp_weight=0.05,
            max_daily_hlp_inflow_weight=0.015,
            margin_safety_buffer_frac=0.02,
        )
    )

    # 1. Fresh desk (0% current HLP): daily inflow cap throttles deposit to 1.5%
    plan_day1 = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd={"BTC": 30_000.0, "ETH": -30_000.0},
        current_hlp_usd=0.0,
        hlp_locked_usd=0.0,
        tier0_apr_pct=6.8,
        yield_stack_apr_pct=11.0,
        yield_stack_liq_buffer_pct=35.0,
        hlp_apr_pct=14.0,
        now_ms=1_770_000_000_000,
    )
    assert isinstance(plan_day1, TreasuryAllocationPlan)
    assert plan_day1.hlp_daily_inflow_capped is True
    assert plan_day1.hlp_lockup_active is False
    assert plan_day1.hlp_vault_usd == pytest.approx(1_500.0, abs=1.0)
    assert plan_day1.weights["hlp_vault"] <= 0.015 + 1e-6
    assert plan_day1.unswept_cash_pct <= 2.0
    assert plan_day1.unswept_cash_usd == pytest.approx(0.0, abs=1e-6)
    assert sum(plan_day1.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert (
        plan_day1.required_margin_usd
        + plan_day1.tier0_lending_usd
        + plan_day1.yield_stack_usd
        + plan_day1.hlp_vault_usd
        + plan_day1.unswept_cash_usd
    ) == pytest.approx(100_000.0, abs=1e-6)

    # 2. Desk already at 4.5% HLP: hard 5% cap limits HLP to <= 5.0% even though config had 10%
    plan_cap = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd={},
        current_hlp_usd=4_500.0,
        hlp_locked_usd=4_500.0,
        tier0_apr_pct=6.8,
        hlp_apr_pct=14.0,
    )
    assert plan_cap.hlp_lockup_active is True
    assert plan_cap.weights["hlp_vault"] <= HARD_MAX_HLP_WEIGHT + 1e-9
    assert plan_cap.hlp_vault_usd == pytest.approx(5_000.0, abs=1.0)

    # 3. Locked HLP already at 7% (above 5% hard cap): preserves 7% floor with ZERO new inflow
    plan_locked_above = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd={"BTC": 30_000.0},
        current_hlp_usd=7_000.0,
        hlp_locked_usd=7_000.0,
        tier0_apr_pct=6.8,
        hlp_apr_pct=18.0,
    )
    assert plan_locked_above.hlp_lockup_active is True
    assert plan_locked_above.hlp_vault_usd == pytest.approx(7_000.0, abs=1e-6)
    assert plan_locked_above.hlp_daily_inflow_capped is False
    assert sum(plan_locked_above.weights.values()) == pytest.approx(1.0, abs=1e-9)


def test_central_treasury_yield_stack_gating_and_live_snapshot_resolution(tmp_path: Path) -> None:
    """Yield Stack gates on APR > Tier-0 and liq_buffer >= min; resolves live APRs from data_root."""
    # Seed Wave-13 style yield stack + on-chain HLP snapshots
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True)
    snap = {
        "inputs": {
            "felix_feusd_stability_apy_pct": 11.0,
            "felix_feusd_stability_tvl_usd": 3_000_000.0,
            "arb_morpho_gtusdgp_apy_pct": 9.0,
            "arb_morpho_gtusdgp_tvl_usd": 6_000_000.0,
            "eth_fluid_lite_usdc_apy_pct": 7.0,
            "eth_fluid_lite_usdc_tvl_usd": 10_000_000.0,
        },
        "strategies": [
            {
                "name": "Safe Floating Stack",
                "rate_type": "Floating",
                "allocatable": True,
                "net_deposit_apr_pct": 12.5,
                "liq_buffer_pct": 35.0,
            }
        ],
    }
    (ys_dir / "snapshot.json").write_text(json.dumps(snap), encoding="utf-8")
    oc_dir = tmp_path / "hl_onchain_events"
    oc_dir.mkdir(parents=True)
    (oc_dir / "latest_snapshot.json").write_text(json.dumps({"hlp_apr_pct": 15.0}), encoding="utf-8")

    treasury = CentralTreasuryEngine(
        cfg=CentralTreasuryConfig(
            max_yield_stack_weight=0.35,
            min_yield_stack_liq_buffer_pct=25.0,
            margin_safety_buffer_frac=0.02,
            target_hlp_weight=0.03,
            max_daily_hlp_inflow_weight=0.03,
        )
    )

    # 1. Live snapshot resolution: Tier-0 = (11+9+7)/3 = 9.0%, Yield Stack = 12.5% (35% buf), HLP = 15.0%
    plan_live = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd={"BTC": 30_000.0},  # cross margin = 10k, buf = 2k -> req = 12k, free = 88k
        data_root=tmp_path,
    )
    assert plan_live.required_margin_usd == pytest.approx(12_000.0)
    assert plan_live.free_collateral_usd == pytest.approx(88_000.0)
    assert plan_live.hlp_vault_usd == pytest.approx(3_000.0, abs=1.0)
    assert plan_live.yield_stack_usd == pytest.approx(35_000.0, abs=1.0)
    assert plan_live.tier0_lending_usd == pytest.approx(50_000.0, abs=1.0)
    assert plan_live.unswept_cash_pct == pytest.approx(0.0, abs=1e-6)
    expected_idle_apr = (50_000.0 * 9.0 + 35_000.0 * 12.5 + 3_000.0 * 15.0) / 88_000.0
    assert plan_live.blended_idle_apr_pct == pytest.approx(expected_idle_apr, abs=0.02)
    assert plan_live.blended_total_apr_pct == pytest.approx(expected_idle_apr * 0.88, abs=0.02)

    # 2. Low liquidity buffer (< 25%) blocks Yield Stack -> sweeps into Tier-0 lending
    plan_low_buf = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd={"BTC": 30_000.0},
        tier0_apr_pct=8.0,
        yield_stack_apr_pct=14.0,
        yield_stack_liq_buffer_pct=18.0,
        hlp_apr_pct=6.0,  # below tier0 -> zero HLP inflow
    )
    assert plan_low_buf.yield_stack_usd == 0.0
    assert plan_low_buf.hlp_vault_usd == 0.0
    assert plan_low_buf.tier0_lending_usd == pytest.approx(88_000.0)
    assert plan_low_buf.blended_idle_apr_pct == pytest.approx(8.0)

    # 3. Yield Stack APR <= Tier-0 APR blocks Yield Stack
    plan_low_apr = treasury.allocate(
        equity_usd=100_000.0,
        net_positions_usd={},
        tier0_apr_pct=9.0,
        yield_stack_apr_pct=8.5,
        yield_stack_liq_buffer_pct=40.0,
        hlp_apr_pct=8.0,
    )
    assert plan_low_apr.yield_stack_usd == 0.0
    assert plan_low_apr.hlp_vault_usd == 0.0
    assert plan_low_apr.tier0_lending_usd == pytest.approx(98_000.0)


def test_central_treasury_handles_extreme_lockup_squeeze_gracefully() -> None:
    """When locked HLP + required margin > equity, plan stays valid with weights summing to 1.0."""
    treasury = CentralTreasuryEngine()
    plan = treasury.allocate(
        equity_usd=10_000.0,
        net_positions_usd={"BTC": 29_000.0},  # req margin ~9666.67 + 200 buf = 9866.67 -> free = 133.33
        current_hlp_usd=500.0,
        hlp_locked_usd=500.0,  # exceeds free_collateral_usd
        tier0_apr_pct=6.8,
        hlp_apr_pct=12.0,
    )
    assert plan.hlp_lockup_active is True
    assert plan.hlp_vault_usd == pytest.approx(500.0)
    assert plan.tier0_lending_usd == 0.0
    assert plan.yield_stack_usd == 0.0
    assert plan.unswept_cash_usd == 0.0
    assert sum(plan.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(math.isfinite(v) and v >= 0.0 for v in plan.weights.values())


def test_optimizer_empty_and_single_coin_edge_cases() -> None:
    """Handles empty intents and single-asset intents cleanly without spurious neutrality clamps."""
    opt = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.12,
            max_net_dollar_frac=0.02,
            default_one_way_cost_bps=2.0,
        )
    )
    empty = opt.optimize([], equity_usd=50_000.0)
    assert empty.converged is True
    assert empty.target_weights == {}
    assert empty.gross_leverage == 0.0

    # Single coin should not be crushed to 0.02 by 2-leg dollar neutrality
    single = opt.optimize(
        [_make_intent("xs_single", "BTC", "long", 60.0, 6_000.0)],
        equity_usd=50_000.0,
    )
    assert single.converged is True
    assert 0.05 < single.target_weights["BTC"] <= 0.12 + 1e-6


def test_end_to_end_optimizer_to_execution_core_and_central_treasury() -> None:
    """End-to-end Pillar 2 pipeline: TargetIntent -> Optimizer -> ExecutionCore -> CentralTreasury."""
    from hl_quant.execution_core import ExecutionCore, L2TopBook, PaperL2QueueAdapter
    from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits

    ts_ms = 1_770_000_000_000
    reg = InstrumentRegistry()
    reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 100_000.0, "oi_usd": 500e6, "day_vol_usd": 900e6, "impact_spread_bps": 1.0},
            "ETH": {"mark_px": 2_500.0, "oi_usd": 200e6, "day_vol_usd": 400e6, "impact_spread_bps": 1.5},
        }
    )
    fs = FactorStore()
    fs.update("BTC", rolling_beta_btc=1.0, sigma_1s_bps=1.2, ts_ms=ts_ms)
    fs.update("ETH", rolling_beta_btc=1.0, sigma_1s_bps=1.5, ts_ms=ts_ms)

    opt = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(max_coin_weight=0.12, default_one_way_cost_bps=2.0),
        registry=reg,
        factor_store=fs,
    )
    res = opt.optimize(
        [
            _make_intent("xs_carry", "BTC", "long", 45.0, 10_000.0),
            _make_intent("xs_carry", "ETH", "short", -45.0, -10_000.0),
        ],
        equity_usd=100_000.0,
    )
    exec_targets = to_execution_target_weights(res)
    assert exec_targets["BTC"] > 0.0
    assert exec_targets["ETH"] < 0.0

    meta = {
        "BTC": AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20, only_isolated=False),
        "ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20, only_isolated=False),
    }
    books = {
        "BTC": L2TopBook(
            coin="BTC",
            best_bid=100_000.0,
            best_ask=100_010.0,
            bid_usd1=20_000.0,
            ask_usd1=20_000.0,
            top5_depth_usd=100_000.0,
            ts_ms=ts_ms,
        ),
        "ETH": L2TopBook(
            coin="ETH",
            best_bid=2_500.0,
            best_ask=2_500.5,
            bid_usd1=20_000.0,
            ask_usd1=20_000.0,
            top5_depth_usd=100_000.0,
            ts_ms=ts_ms,
        ),
    }
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=100_000.0,
        meta=meta,
        books=books,
    )
    core = ExecutionCore(
        adapter=adapter,
        registry=reg,
        factor_store=fs,
        strategy_id="unified_v2_2",
    )
    account = adapter.fetch_account()
    bbo = {c: (b.best_bid, b.best_ask, b.ts_ms) for c, b in books.items()}
    summary = core.execute_rebalance(
        account=account,
        target_weights=exec_targets,
        meta=meta,
        bbo=bbo,
        limits=RiskLimits(),
        cycle_id="v22_test_1",
        now_ms=ts_ms,
    )
    assert summary["status"] == "ok"
    assert summary["execution_core"]["registry_rejected"] == {}
    assert summary["placed_count"] >= 1

    # Feed optimized net positions straight into CentralTreasuryEngine
    treasury = CentralTreasuryEngine(registry=reg)
    plan = treasury.allocate(
        equity_usd=res.equity_usd,
        net_positions_usd=res.target_notionals_usd,
        tier0_apr_pct=7.5,
        yield_stack_apr_pct=11.0,
        yield_stack_liq_buffer_pct=35.0,
        hlp_apr_pct=13.0,
        now_ms=ts_ms,
    )
    assert plan.free_collateral_usd > 80_000.0
    assert plan.unswept_cash_pct == pytest.approx(0.0, abs=1e-6)
    assert sum(plan.weights.values()) == pytest.approx(1.0, abs=1e-9)


def test_optimizer_cap_to_intent_notional_and_consistent_netting_metrics() -> None:
    """cap_to_intent_notional prevents oversizing beyond net strategy intent and keeps netting/savings consistent."""
    opt = UnifiedPortfolioOptimizer(
        cfg=PortfolioOptimizerConfig(
            cap_to_intent_notional=True,
            max_coin_weight=0.15,
            max_gross_leverage=1.50,
        )
    )
    intents = [
        TargetIntent("s1", "ETH", "long", 25.0, 12.0, 10_000.0, 10_000.0),
        TargetIntent("s2", "ETH", "short", -15.0, 12.0, 6_000.0, -6_000.0),
        TargetIntent("s1", "SOL", "short", -25.0, 12.0, 4_000.0, -4_000.0),
    ]
    res = opt.optimize(intents, equity_usd=250_000.0, betas_by_coin={"ETH": 1.0, "SOL": 1.0})
    # Net ETH intent is +$4k (1.15x slack = $4.6k), never inflated to $37.5k (15% of $250k)!
    assert abs(res.target_notionals_usd["ETH"]) <= 4_600.0 + 1e-3
    assert abs(res.target_notionals_usd["SOL"]) <= 4_600.0 + 1e-3
    assert res.net_delta_flow_usd < res.gross_intent_flow_usd
    assert res.pretrade_netting_efficiency_pct > 25.0
    assert res.estimated_fee_savings_usd > 0.0


def test_optimizer_cov_symbols_prefix_subset_slices_leading_submatrix() -> None:
    """When active coins form a strict leading prefix of cov_symbols, slice cov_matrix to (n, n).

    Regression test for Dokploy unified_portfolio_shadow ValueError:
    `matmul: Input operand 1 has a mismatch in its core dimension 0` triggered whenever
    every dropped/rejected/unwound symbol sorted lexicographically after all surviving coins.
    """
    reg = InstrumentRegistry()
    reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 90_000.0, "oi_usd": 500e6, "day_vol_usd": 900e6, "impact_spread_bps": 1.2},
            "ETH": {"mark_px": 3_000.0, "oi_usd": 200e6, "day_vol_usd": 400e6, "impact_spread_bps": 2.0},
            "WLFI": {"mark_px": 0.25, "oi_usd": 20e6, "day_vol_usd": 25e6, "impact_spread_bps": None},
        }
    )
    ridge = 1e-4
    cfg = PortfolioOptimizerConfig(
        cov_ridge=ridge,
        default_one_way_cost_bps=3.0,
        max_coin_weight=0.15,
        max_gross_leverage=1.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg, registry=reg, eligibility_policy=EligibilityPolicy())

    # 1. Direct _build_covariance check on strict leading prefixes (n=2 and n=1 from 4x4 matrix)
    full_cov = np.array(
        [
            [0.010, 0.004, 0.002, 0.001],
            [0.004, 0.020, 0.003, 0.002],
            [0.002, 0.003, 0.030, 0.005],
            [0.001, 0.002, 0.005, 0.040],
        ],
        dtype=np.float64,
    )
    full_cov_orig = full_cov.copy()
    full_syms = ["BTC", "ETH", "SOL", "xyz:NVDA"]

    sigma_2 = opt._build_covariance(
        ["BTC", "ETH"],
        betas=np.array([1.0, 1.2]),
        horizon_hours_by_coin={"BTC": 24.0, "ETH": 24.0},
        cov_matrix=full_cov,
        cov_symbols=full_syms,
    )
    assert sigma_2.shape == (2, 2)
    np.testing.assert_allclose(sigma_2, full_cov_orig[:2, :2] + ridge * np.eye(2), atol=1e-12)
    np.testing.assert_array_equal(full_cov, full_cov_orig)

    sigma_1 = opt._build_covariance(
        ["BTC"],
        betas=np.array([1.0]),
        horizon_hours_by_coin={"BTC": 24.0},
        cov_matrix=full_cov,
        cov_symbols=full_syms,
    )
    assert sigma_1.shape == (1, 1)
    np.testing.assert_allclose(sigma_1, np.array([[full_cov_orig[0, 0] + ridge]]), atol=1e-12)
    np.testing.assert_array_equal(full_cov, full_cov_orig)

    # 2. Full optimize() with trailing ineligible WLFI: feasible w_prev (KKT pre-check) & infeasible w_prev (FISTA)
    cov_trailing = full_cov_orig[:3, :3].copy()
    intents = [
        _make_intent("xs", "BTC", "long", 40.0, 10_000.0),
        _make_intent("xs", "ETH", "short", -40.0, -10_000.0),
        _make_intent("xs", "WLFI", "long", 80.0, 10_000.0),
    ]
    res_trailing = opt.optimize(
        intents,
        equity_usd=100_000.0,
        current_positions_usd={"BTC": 5_000.0, "ETH": -5_000.0},
        cov_matrix=cov_trailing,
        cov_symbols=["BTC", "ETH", "WLFI"],
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res_trailing.converged is True
    assert res_trailing.rejected_intents["WLFI"] == "missing_impact_spread"
    assert set(res_trailing.target_weights.keys()) == {"BTC", "ETH"}

    # Exact parity with permuted cov_matrix where WLFI sits at index 0 (non-prefix subset)
    perm = [2, 0, 1]
    cov_leading = cov_trailing[np.ix_(perm, perm)]
    res_leading = opt.optimize(
        intents,
        equity_usd=100_000.0,
        current_positions_usd={"BTC": 5_000.0, "ETH": -5_000.0},
        cov_matrix=cov_leading,
        cov_symbols=["WLFI", "BTC", "ETH"],
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res_trailing.target_weights["BTC"] == pytest.approx(res_leading.target_weights["BTC"], abs=1e-10)
    assert res_trailing.target_weights["ETH"] == pytest.approx(res_leading.target_weights["ETH"], abs=1e-10)
    assert res_trailing.objective_value == pytest.approx(res_leading.objective_value, abs=1e-10)

    # Infeasible w_prev path (forces power-iteration + FISTA matmul instead of KKT pre-check)
    res_infeasible_prev = opt.optimize(
        intents,
        equity_usd=100_000.0,
        current_positions_usd={"BTC": 30_000.0, "ETH": 0.0},
        cov_matrix=cov_trailing,
        cov_symbols=["BTC", "ETH", "WLFI"],
        betas_by_coin={"BTC": 1.0, "ETH": 1.0},
    )
    assert res_infeasible_prev.converged is True
    assert abs(res_infeasible_prev.net_dollar_frac) <= cfg.max_net_dollar_frac + 1e-6

    # 3. Single surviving coin (n=1) as strict leading prefix of cov_symbols
    res_single = opt.optimize(
        [
            _make_intent("xs", "BTC", "long", 40.0, 10_000.0),
            _make_intent("xs", "WLFI", "short", -40.0, -10_000.0),
        ],
        equity_usd=100_000.0,
        cov_matrix=cov_trailing,
        cov_symbols=["BTC", "ETH", "WLFI"],
        betas_by_coin={"BTC": 1.0},
    )
    assert res_single.converged is True
    assert set(res_single.target_weights.keys()) == {"BTC"}


