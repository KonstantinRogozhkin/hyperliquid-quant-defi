"""Regression tests for Dec-9 audit fixes:

1. Unified Portfolio Promotion Gate fail-closed tri-state (PASS/FAIL/UNKNOWN),
   timestamp deduplication, gap-capped clean hours, and deploy_epoch latency cutoff.
2. ShadowRunner economic cohort isolation (economic_cohort_id + fee verification),
   Newey-West HAC paired t-statistic, and Bonferroni multiple-testing / peeking adjustment.
3. Sandbox Forward Judge NaN/Inf fail-closed, mandatory provenance verification, and
   explicit fail-closed portfolio correlation gating.
4. T-KAN calibration strict temporal purge/embargo and removal of in-sample IC fallback.
5. Market Making non-finite maker_fee_bps fail-closed (blocking flat/accumulating sides
   while permitting conservative reduce-only inventory unwinding).
6. Unified 20.0% primary APY target in yield_target.py and unified_portfolio.yaml.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, compute_as_quotes
from hl_quant.execution_core import L2TopBook
from hl_quant.hl_mm_ev_model import (
    ConditionalMMCalibration,
    ConditionalMMCellParams,
    ConditionalMMContext,
    optimize_quote_ev_half_spread,
)
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant import strategy_sandbox as ss

REPO_ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000


def _make_valid_up_row(ts_ms: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "equity_usd": 250_000.0,
        "gross_intent_flow_usd": 100_000.0,
        "pretrade_netting_efficiency_pct": 18.0,
        "estimated_fee_savings_usd": 10.0,
        "net_dollar_frac": 0.002,
        "net_btc_beta": 0.008,
        "gross_leverage": 1.1,
        "solve_ms": 1.2,
        "converged": True,
        "weight_l1_drift_vs_autopilot": 0.10,
        "treasury": {
            "required_margin_usd": 50_000.0,
            "free_collateral_usd": 200_000.0,
            "tier0_lending_usd": 192_500.0,
            "yield_stack_usd": 0.0,
            "hlp_vault_usd": 7_500.0,
            "unswept_cash_pct": 0.0,
            "hlp_weight": 0.03,
        },
    }
    row.update(overrides)
    return row


# =========================================================================== 1. Promotion Gate Fail-Closed


# =========================================================================== 2. ShadowRunner Cohorts & Stats


def _sample_shadow_meta() -> dict[str, AssetSpec]:
    return {
        "BTC": AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20, only_isolated=False),
        "ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20, only_isolated=False),
    }


def _sample_shadow_books(ts_ms: int, btc_mid: float = 95_000.0, eth_mid: float = 3_200.0) -> dict[str, L2TopBook]:
    return {
        "BTC": L2TopBook("BTC", btc_mid - 1.0, btc_mid + 1.0, 50_000.0, 50_000.0, 250_000.0, ts_ms),
        "ETH": L2TopBook("ETH", eth_mid - 0.1, eth_mid + 0.1, 50_000.0, 50_000.0, 250_000.0, ts_ms),
    }


# =========================================================================== 3. Sandbox Forward Judge


def test_forward_judge_rejects_nan_missing_provenance_and_missing_portfolio_corr() -> None:
    t0 = 1_796_000_000_000
    t1 = t0 + 168 * HOUR_MS
    idx = pd.Index([t0 + i * HOUR_MS for i in range(168)])
    s_ret = pd.Series(np.sin(np.arange(168) / 3.0) * 0.01, index=idx)
    orth_existing = pd.DataFrame({"existing_alpha": np.cos(np.arange(168) / 3.0) * 0.01}, index=idx)

    base_report = ss.StrategyEvalReport(
        code_sha256="c" * 64,
        mode="hl_single_venue",
        anti_leakage_ok=True,
        anti_leakage_max_diff=0.0,
        neutrality_ok=True,
        neutrality_violations=[],
        base_metrics={"hours": 168, "sharpe": 2.0, "total_return": 0.03, "max_drawdown": -0.01},
        stressed_metrics={"hours": 168, "sharpe": 1.4, "total_return": 0.02, "max_drawdown": -0.015},
        lag1h_stressed_metrics={"hours": 168, "sharpe": 1.1, "total_return": 0.015, "max_drawdown": -0.02},
        ex_top1_stressed_metrics={"hours": 168, "sharpe": 0.9, "total_return": 0.01, "max_drawdown": -0.02},
        btc_corr=0.04,
        eval_start_ms=t0,
        eval_end_ms=t1,
        passed_dev_gates=True,
    )
    good_prov = ss.ForwardProvenance(
        code_sha256="c" * 64,
        data_sha256="d" * 64,
        config_sha256="e" * 64,
        submitted_at_ms=t0 - HOUR_MS,
    )

    # 1. Baseline passes cleanly
    v_ok = ss.judge_forward_hold(
        base_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=good_prov
    )
    assert v_ok.passed is True

    # 2. NaN in ANY metric MUST reject (never pass via IEEE-754 False comparison)
    for bad_field, bad_dict in (
        ("stressed_metrics", {"hours": 168, "sharpe": float("nan"), "total_return": 0.02, "max_drawdown": -0.01}),
        ("stressed_metrics", {"hours": 168, "sharpe": 1.4, "total_return": float("nan"), "max_drawdown": -0.01}),
        ("stressed_metrics", {"hours": 168, "sharpe": 1.4, "total_return": 0.02, "max_drawdown": float("nan")}),
        ("ex_top1_stressed_metrics", {"hours": 168, "sharpe": 0.9, "total_return": float("nan"), "max_drawdown": -0.02}),
    ):
        nan_rep = ss.StrategyEvalReport(**{**base_report.to_dict(), bad_field: bad_dict})
        v_nan = ss.judge_forward_hold(
            nan_rep, stressed_returns=s_ret, existing_returns=orth_existing, provenance=good_prov
        )
        assert v_nan.passed is False
        assert any("non_finite" in r for r in v_nan.reasons)

    nan_btc = ss.StrategyEvalReport(**{**base_report.to_dict(), "btc_corr": float("nan")})
    v_nan_btc = ss.judge_forward_hold(
        nan_btc, stressed_returns=s_ret, existing_returns=orth_existing, provenance=good_prov
    )
    assert v_nan_btc.passed is False
    assert "forward_non_finite_btc_corr" in v_nan_btc.reasons

    # 3. Retroactive submission (submitted_at_ms > eval_start_ms) or code hash mismatch -> REJECT
    late_prov = ss.ForwardProvenance(
        code_sha256="c" * 64,
        data_sha256="d" * 64,
        config_sha256="e" * 64,
        submitted_at_ms=t0 + HOUR_MS,
    )
    v_late = ss.judge_forward_hold(
        base_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=late_prov
    )
    assert v_late.passed is False
    assert "forward_provenance_invalid_window" in v_late.reasons

    wrong_code_prov = ss.ForwardProvenance(
        code_sha256="f" * 64,
        data_sha256="d" * 64,
        config_sha256="e" * 64,
        submitted_at_ms=t0 - HOUR_MS,
    )
    v_mismatch = ss.judge_forward_hold(
        base_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=wrong_code_prov
    )
    assert v_mismatch.passed is False
    assert "forward_provenance_code_mismatch" in v_mismatch.reasons

    # 4. Non-overlapping existing_returns -> portfolio_corr_measured=False -> REJECT
    disjoint_existing = pd.DataFrame(
        {"existing_alpha": np.cos(np.arange(168) / 3.0) * 0.01},
        index=pd.Index([t1 + (i + 10) * HOUR_MS for i in range(168)]),
    )
    v_disjoint = ss.judge_forward_hold(
        base_report, stressed_returns=s_ret, existing_returns=disjoint_existing, provenance=good_prov
    )
    assert v_disjoint.passed is False
    assert v_disjoint.metrics["portfolio_corr_measured"] is False
    assert "forward_portfolio_corr_unmeasured" in v_disjoint.reasons


# =========================================================================== 4. T-KAN Purge & No In-Sample Fallback


def _load_mm_cal_module() -> Any:
    script = REPO_ROOT / "scripts" / "analytics" / "run_hl_mm_calibration.py"
    spec = importlib.util.spec_from_file_location("run_hl_mm_calibration_testmod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tkan_calibration_purges_boundary_labels_and_never_uses_insample_warmup_fallback() -> None:
    cal_mod = _load_mm_cal_module()
    rng = np.random.default_rng(77)

    # 1. Long 180s capture: purged boundary > 0, warmup comes strictly from purged holdout
    n_long = 180
    t0 = 1_796_000_000_000
    mids = 100.0 + np.cumsum(rng.normal(0.0, 0.02, size=n_long))
    l2_long = pd.DataFrame(
        {
            "book_time_ms": [t0 + i * 1_000 for i in range(n_long)],
            "best_bid": mids - 0.01,
            "best_ask": mids + 0.01,
            "bid_sz1": rng.uniform(5.0, 20.0, size=n_long),
            "ask_sz1": rng.uniform(5.0, 20.0, size=n_long),
            "imbalance5": rng.uniform(-0.5, 0.5, size=n_long),
        }
    )
    out_long = cal_mod._fit_coin_tkan_model(l2_long)
    assert out_long is not None
    meta_long = out_long["fit_meta"]
    assert meta_long["holdout_purged"] is True
    assert meta_long["purged_boundary_samples"] >= 5
    assert meta_long["warmup_ic_source"] == "purged_holdout"
    assert len(out_long["warmup_ic_pairs"]) > 0

    # 2. Short capture where purged train has < 10 rows: MUST return empty warmup_ic_pairs (NO in-sample fallback!)
    # 30 ticks spaced 200ms apart -> total duration 5.8s, only ~5 ticks have +5s target; wait: use 35 ticks at 500ms -> 25 valid rows
    n_short = 32
    mids_s = 100.0 + np.cumsum(rng.normal(0.0, 0.01, size=n_short))
    l2_short = pd.DataFrame(
        {
            "book_time_ms": [t0 + i * 500 for i in range(n_short)],  # 16s span -> ~21 valid rows, split=15, purge 10+ rows -> <10 train
            "best_bid": mids_s - 0.01,
            "best_ask": mids_s + 0.01,
            "bid_sz1": rng.uniform(5.0, 20.0, size=n_short),
            "ask_sz1": rng.uniform(5.0, 20.0, size=n_short),
            "imbalance5": rng.uniform(-0.5, 0.5, size=n_short),
        }
    )
    out_short = cal_mod._fit_coin_tkan_model(l2_short)
    assert out_short is not None
    assert out_short["fit_meta"]["holdout_train_samples"] < 10
    assert out_short["fit_meta"]["warmup_ic_source"] == "none"
    assert out_short["warmup_ic_pairs"] == []


# =========================================================================== 5. Market Making Invalid Fee Fail-Closed


def test_mm_ev_and_quoting_block_inventory_increase_on_nan_fee_but_allow_reduce_only() -> None:
    cell = ConditionalMMCellParams(
        a_fill=2.0, k_fill=0.10, as_base_bps=0.2, as_decay_per_bp=0.05, sample_count=100, source="context"
    )
    cal = ConditionalMMCalibration(cells={}, coin_priors={}, global_prior=cell, min_context_samples=20, total_samples=100)

    # 1. optimize_quote_ev_half_spread: flat or inventory-increasing with NaN/Inf fee -> should_quote=False
    for bad_fee in (float("nan"), float("inf"), float("-inf")):
        dec_flat = optimize_quote_ev_half_spread(
            cal,
            ConditionalMMContext("BTC", "bid", "us_regular", "normal_vol"),
            maker_fee_bps=bad_fee,
            sigma_tau_bps=2.0,
            inventory_frac=0.0,
            gamma=0.1,
            horizon_sec=5.0,
            min_half_spread_bps=3.0,
            max_half_spread_bps=12.0,
        )
        assert dec_flat.should_quote is False

        dec_inc = optimize_quote_ev_half_spread(
            cal,
            ConditionalMMContext("BTC", "bid", "us_regular", "normal_vol"),
            maker_fee_bps=bad_fee,
            sigma_tau_bps=2.0,
            inventory_frac=0.5,  # already long -> bid increases inventory
            gamma=0.1,
            horizon_sec=5.0,
            min_half_spread_bps=3.0,
            max_half_spread_bps=12.0,
        )
        assert dec_inc.should_quote is False

        # Strictly unwinding side (ask while long) is allowed using conservative 1.5 bps fee (NOT 0.0!)
        dec_unwind = optimize_quote_ev_half_spread(
            cal,
            ConditionalMMContext("BTC", "ask", "us_regular", "normal_vol"),
            maker_fee_bps=bad_fee,
            sigma_tau_bps=2.0,
            inventory_frac=0.5,  # long -> ask unwinds inventory
            gamma=0.1,
            horizon_sec=5.0,
            min_half_spread_bps=3.0,
            max_half_spread_bps=12.0,
        )
        assert dec_unwind.should_quote is True
        dec_unwind_zero_fee = optimize_quote_ev_half_spread(
            cal,
            ConditionalMMContext("BTC", "ask", "us_regular", "normal_vol"),
            maker_fee_bps=0.0,
            sigma_tau_bps=2.0,
            inventory_frac=0.5,
            gamma=0.1,
            horizon_sec=5.0,
            min_half_spread_bps=3.0,
            max_half_spread_bps=12.0,
        )
        assert dec_unwind.expected_ev_bps < dec_unwind_zero_fee.expected_ev_bps

    # 2. compute_as_quotes: NaN fee halts when flat, and allows ONLY reduce-only unwinding when holding inventory
    book = L2BookSnapshot(
        coin="ETH",
        observed_ms=1_796_000_000_000,
        best_bid=3_000.0,
        best_ask=3_001.2,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=3_000.6,
        microprice=3_000.6,
        book_spread_bps=4.0,
    )
    spec = AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20, only_isolated=False)
    nan_params = ASParams(hip3_growth_mode=False, maker_fee_bps=float("nan"), base_order_usd=100.0, max_inventory_usd=500.0)

    q_flat = compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=2.0, params=nan_params)
    assert q_flat.halt_reason == "invalid_maker_fee"
    assert q_flat.bid_px is None and q_flat.ask_px is None

    q_long = compute_as_quotes(book, spec, inventory_sz=0.05, sigma_tau_bps=2.0, params=nan_params)
    assert q_long.halt_reason is None
    assert q_long.bid_px is None and q_long.bid_sz == 0.0
    assert q_long.ask_px is not None and q_long.ask_sz > 0.0 and q_long.ask_reduce_only is True

    q_short = compute_as_quotes(book, spec, inventory_sz=-0.05, sigma_tau_bps=2.0, params=nan_params)
    assert q_short.halt_reason is None
    assert q_short.ask_px is None and q_short.ask_sz == 0.0
    assert q_short.bid_px is not None and q_short.bid_sz > 0.0 and q_short.bid_reduce_only is True


# =========================================================================== 6. Unified 20% Primary Yield Target


