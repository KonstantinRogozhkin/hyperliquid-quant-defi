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
6. Gate Ablation cluster-stationary block bootstrap under timestamp clustering & serial correlation.
7. Unified 20.0% primary APY target in yield_target.py and unified_portfolio.yaml.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, compute_as_quotes
from hl_quant.common import (
    build_promotion_policy_from_config,
    build_unified_portfolio_promotion_policy_from_config,
    build_yield_target_config_from_config,
)
from hl_quant.execution_core import L2TopBook
from hl_quant.hl_gate_counterfactual import (
    SignalAuditRecord,
    _bootstrap_ev_stats,
    run_oos_gate_ablation,
)
from hl_quant.hl_mm_ev_model import (
    ConditionalMMCalibration,
    ConditionalMMCellParams,
    ConditionalMMContext,
    optimize_quote_ev_half_spread,
)
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits
from hl_quant.portfolio.yield_target import YieldTargetConfig, evaluate_portfolio_yield_target
from hl_quant.shadow import (
    ForwardJudgePromoter,
    ParameterBundle,
    PromotionPolicy,
    ShadowRunner,
    compute_economic_cohort_id,
    evaluate_unified_portfolio_promotion_gate,
)
from hl_quant.shadow.promoter import (
    _DEFAULT_ECONOMIC_CODE_REL_PATHS,
    _DEFAULT_ECONOMIC_CONFIG_REL_PATHS,
    compute_economic_logic_sha,
)
from hl_quant.shadow.runner import (
    _compute_hac_paired_tstat,
    _compute_paired_tstat,
    _multiple_testing_adjusted_tstat,
)
from hl_quant import strategy_sandbox as ss
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli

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


def test_promotion_gate_missing_or_partial_treasury_is_unknown_and_blocks_cutover() -> None:
    base_ms = 1_796_000_000_000
    rows_no_treasury = [_make_valid_up_row(base_ms + i * HOUR_MS) for i in range(169)]
    for r in rows_no_treasury:
        r.pop("treasury", None)

    v_missing = evaluate_unified_portfolio_promotion_gate(rows_no_treasury[-1], history_rows=rows_no_treasury)
    assert v_missing.status == "NOT_READY"
    assert v_missing.eligible_for_cutover is False
    assert v_missing.summary_metrics["reconciliation_parity"] is False
    assert v_missing.summary_metrics["reconciliation_measured"] is False
    rec_chk = next(c for c in v_missing.checks if c["name"] == "reconciliation_parity")
    assert rec_chk["state"] == "UNKNOWN"
    assert rec_chk["passed"] is False
    assert any("reconciliation_parity_unknown" in r for r in v_missing.failed_reasons)

    # Partial treasury (missing tier0/yield_stack/hlp conservation terms) must also be UNKNOWN
    rows_partial = [_make_valid_up_row(base_ms + i * HOUR_MS) for i in range(169)]
    rows_partial[-1]["treasury"] = {"free_collateral_usd": 200_000.0, "hlp_weight": 0.03}
    v_partial = evaluate_unified_portfolio_promotion_gate(rows_partial[-1], history_rows=rows_partial)
    assert v_partial.status == "NOT_READY"
    assert v_partial.eligible_for_cutover is False
    assert v_partial.summary_metrics["reconciliation_measured"] is False


def test_promotion_gate_missing_latency_is_unknown_not_zero_ms_pass() -> None:
    base_ms = 1_796_000_000_000
    rows = [_make_valid_up_row(base_ms + i * HOUR_MS) for i in range(169)]
    for r in rows:
        r.pop("solve_ms", None)

    verdict = evaluate_unified_portfolio_promotion_gate(rows[-1], history_rows=rows)
    assert verdict.status == "NOT_READY"
    assert verdict.eligible_for_cutover is False
    assert verdict.summary_metrics["optimizer_latency_measured"] is False
    lat_chk = next(c for c in verdict.checks if c["name"] == "optimizer_latency_p99_ms")
    assert lat_chk["state"] == "UNKNOWN"
    assert lat_chk["passed"] is False
    assert any("optimizer_latency_p99_unknown" in r for r in verdict.failed_reasons)


def test_promotion_gate_deduplicates_timestamps_and_caps_outage_gaps(tmp_path: Path) -> None:
    base_ms = 1_796_000_000_000

    # 1. 168 identical timestamps must collapse to 1 clean tick & 0 clean hours
    dup_rows = [_make_valid_up_row(base_ms) for _ in range(168)]
    v_dup = evaluate_unified_portfolio_promotion_gate(dup_rows[-1], history_rows=dup_rows)
    assert v_dup.summary_metrics["clean_shadow_ticks"] == 1
    assert v_dup.summary_metrics["total_shadow_ticks"] == 1
    assert v_dup.summary_metrics["clean_hours"] == pytest.approx(0.0)
    assert v_dup.eligible_for_cutover is False

    # 2. 168 duplicates at t0 + 1 tick at t0 + 168h must NEVER satisfy ticks or clean_hours
    gap_rows = dup_rows + [_make_valid_up_row(base_ms + 168 * HOUR_MS)]
    v_gap = evaluate_unified_portfolio_promotion_gate(gap_rows[-1], history_rows=gap_rows)
    assert v_gap.summary_metrics["clean_shadow_ticks"] == 2
    assert v_gap.summary_metrics["clean_hours"] == pytest.approx(0.0)
    assert v_gap.eligible_for_cutover is False

    # 3. 169 hourly ticks with a 10h outage gap in the middle -> only 167 clean hours (< 168h)
    pol = build_unified_portfolio_promotion_policy_from_config()
    assert pol.max_clean_step_gap_hours == pytest.approx(2.0)
    rows_mid_gap = [_make_valid_up_row(base_ms + i * HOUR_MS) for i in range(85)] + [
        _make_valid_up_row(base_ms + (84 + 10 + j) * HOUR_MS) for j in range(84)
    ]
    v_mid = evaluate_unified_portfolio_promotion_gate(rows_mid_gap[-1], history_rows=rows_mid_gap, policy=pol)
    assert v_mid.summary_metrics["clean_shadow_ticks"] == 169
    assert v_mid.summary_metrics["clean_hours"] == pytest.approx(167.0, abs=1e-6)
    assert v_mid.status == "NOT_READY"
    assert v_mid.eligible_for_cutover is False

    # 4. _append_shadow_history deduplicates repeated observed_at_ms on disk
    hist_path = tmp_path / "history.jsonl"
    s1 = _make_valid_up_row(base_ms, solve_ms=2.0)
    s2 = _make_valid_up_row(base_ms, solve_ms=1.1)
    rows_after = unified_cli._append_shadow_history(hist_path, s1)
    assert len(rows_after) == 1
    rows_after = unified_cli._append_shadow_history(hist_path, s2)
    assert len(rows_after) == 1
    assert rows_after[0]["solve_ms"] == pytest.approx(1.1)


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


def test_shadow_runner_economic_cohort_isolation_across_logic_and_fee_changes(tmp_path: Path) -> None:
    meta = _sample_shadow_meta()
    ctrl_v1 = ParameterBundle("xs_meta", "v1", {"mode": "autopilot_control"}, build_sha="ui_sha_1")
    cand_v1 = ParameterBundle("xs_meta", "up_v2", {"mode": "unified_portfolio_smart_v2"}, build_sha="ui_sha_1")
    limits = RiskLimits(max_child_usd=50_000.0, min_order_usd=10.0, two_leg_sequential_mode=False)

    def _sig(bundle: ParameterBundle, _b: dict[str, L2TopBook], _p: dict[str, float], _t: int) -> dict[str, float]:
        return {"BTC": 0.05, "ETH": -0.05} if bundle.config_version == "up_v2" else {}

    cp_path = tmp_path / "runner_state.json"
    t0 = 1_796_600_000_000
    r1 = ShadowRunner(
        control_bundle=ctrl_v1,
        candidate_bundles=[cand_v1],
        signal_fn=_sig,
        meta=meta,
        risk_limits=limits,
        economic_logic_sha="econ_logic_v21",
    )
    r1.step(_sample_shadow_books(t0), ts_ms=t0)
    r1.step(_sample_shadow_books(t0 + HOUR_MS, 95_500.0, 3_180.0), ts_ms=t0 + HOUR_MS)
    r1.save_checkpoint(cp_path)

    # 1. Cosmetic UI/logging deploy (build_sha changes, economic_logic_sha unchanged) -> RESTORES cohort!
    ctrl_cosmetic = ParameterBundle("xs_meta", "v1", {"mode": "autopilot_control"}, build_sha="ui_sha_2")
    cand_cosmetic = ParameterBundle("xs_meta", "up_v2", {"mode": "unified_portfolio_smart_v2"}, build_sha="ui_sha_2")
    r_cosmetic = ShadowRunner.from_checkpoint(
        cp_path,
        control_bundle=ctrl_cosmetic,
        candidate_bundles=[cand_cosmetic],
        signal_fn=_sig,
        meta=meta,
        risk_limits=limits,
        economic_logic_sha="econ_logic_v21",
    )
    assert r_cosmetic.get_metrics("up_v2").ticks == 2
    assert r_cosmetic.economic_cohort_id == r1.economic_cohort_id

    # 2. Economic logic release (e.g. PR #166 ExecutionCore/Optimizer change) -> CLEAN COHORT RESET!
    r_econ = ShadowRunner.from_checkpoint(
        cp_path,
        control_bundle=ctrl_cosmetic,
        candidate_bundles=[cand_cosmetic],
        signal_fn=_sig,
        meta=meta,
        risk_limits=limits,
        economic_logic_sha="econ_logic_v22",
    )
    assert r_econ.economic_cohort_id != r1.economic_cohort_id
    assert r_econ.get_metrics("up_v2").ticks == 0
    assert r_econ.get_metrics("up_v2").clean_hours == 0.0

    # 3. Fee schedule change with same logic & params -> CLEAN COHORT RESET!
    r_fee = ShadowRunner.from_checkpoint(
        cp_path,
        control_bundle=ctrl_v1,
        candidate_bundles=[cand_v1],
        signal_fn=_sig,
        meta=meta,
        maker_fee_bps=0.3,
        risk_limits=limits,
        economic_logic_sha="econ_logic_v21",
    )
    assert r_fee.economic_cohort_id != r1.economic_cohort_id
    assert r_fee.get_metrics("up_v2").ticks == 0

    # 4. Legacy checkpoint missing economic_cohort_id -> CLEAN RESET (never silently inherited)!
    legacy_cp = r1.to_checkpoint()
    legacy_cp.pop("economic_cohort_id", None)
    r_legacy = ShadowRunner.from_checkpoint(
        legacy_cp,
        control_bundle=ctrl_v1,
        candidate_bundles=[cand_v1],
        signal_fn=_sig,
        meta=meta,
        risk_limits=limits,
        economic_logic_sha="econ_logic_v21",
    )
    assert r_legacy.get_metrics("up_v2").ticks == 0

    # Pure helper determinism check
    cid_a = compute_economic_cohort_id(
        strategy_id="xs_meta",
        control_config_sha256="aaaa",
        candidate_hashes={"up_v2": "bbbb"},
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        economic_logic_sha="econ_1",
    )
    cid_b = compute_economic_cohort_id(
        strategy_id="xs_meta",
        control_config_sha256="aaaa",
        candidate_hashes={"up_v2": "bbbb"},
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        economic_logic_sha="econ_2",
    )
    assert cid_a != cid_b

    # All configured economic implementation & YAML paths MUST exist on disk and rotate hash when edited
    code_root = REPO_ROOT / "src" / "hl_quant"
    cfg_root = REPO_ROOT / "config"
    for rel in _DEFAULT_ECONOMIC_CODE_REL_PATHS:
        assert (code_root / rel).is_file(), f"Missing fingerprinted economic module: {rel}"
    for rel in _DEFAULT_ECONOMIC_CONFIG_REL_PATHS:
        assert (cfg_root / rel).is_file(), f"Missing fingerprinted economic config: {rel}"

    # Mutating central_treasury.py or execution/adapters/paper_l2.py rotates compute_economic_logic_sha
    tmp_code = tmp_path / "fake_hl_quant"
    for rel in _DEFAULT_ECONOMIC_CODE_REL_PATHS:
        p = tmp_code / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub {rel}\n", encoding="utf-8")
    base_sha = compute_economic_logic_sha(code_root=tmp_code, config_root=cfg_root)
    (tmp_code / "treasury/central_treasury.py").write_text("# updated treasury logic\n", encoding="utf-8")
    treasury_sha = compute_economic_logic_sha(code_root=tmp_code, config_root=cfg_root)
    assert treasury_sha != base_sha
    (tmp_code / "execution/adapters/paper_l2.py").write_text("# updated paper L2 fill logic\n", encoding="utf-8")
    l2_sha = compute_economic_logic_sha(code_root=tmp_code, config_root=cfg_root)
    assert l2_sha != treasury_sha


def test_shadow_runner_hac_deflates_autocorrelation_and_bonferroni_controls_multiple_testing() -> None:
    # Positively autocorrelated AR(1) excess returns -> HAC t-stat MUST be strictly below naive IID t-stat
    rng = np.random.default_rng(1234)
    n = 200
    diff = np.zeros(n, dtype=float)
    for i in range(1, n):
        diff[i] = 0.85 * diff[i - 1] + rng.normal(0.0002, 0.001)
    diff += 0.0005  # modest positive mean so both t-stats are positive
    ctrl = [0.0] * n
    cand = diff.tolist()

    t_iid = _compute_paired_tstat(ctrl, cand)
    t_hac = _compute_hac_paired_tstat(ctrl, cand)
    assert t_iid > 0.0 and t_hac > 0.0
    assert t_hac < t_iid * 0.75

    # Bonferroni adjustment across M=20 candidates and sequential looks
    assert _multiple_testing_adjusted_tstat(1.50, n_hypotheses=1, n_interim_looks=1) == pytest.approx(1.50)
    t_m20 = _multiple_testing_adjusted_tstat(1.50, n_hypotheses=20, n_interim_looks=1)
    assert t_m20 > 2.70
    t_m20_looks = _multiple_testing_adjusted_tstat(1.50, n_hypotheses=20, n_interim_looks=10)
    assert t_m20_looks > t_m20

    # PromotionPolicy default matches YAML (168h, HAC enabled, multiple-testing correction enabled)
    assert PromotionPolicy().min_clean_hours == pytest.approx(168.0)
    yaml_pol = build_promotion_policy_from_config()
    assert yaml_pol.min_clean_hours == pytest.approx(168.0)
    assert yaml_pol.use_hac_tstat is True
    assert yaml_pol.apply_multiple_testing_correction is True

    # Multi-candidate ShadowRunner raises effective_min_paired_tstat above raw 1.50
    meta = _sample_shadow_meta()
    ctrl_b = ParameterBundle("xs_meta", "ctrl", {"k": 0})
    cands = [ParameterBundle("xs_meta", f"cand_{i}", {"k": i + 1}) for i in range(5)]
    runner = ShadowRunner(
        control_bundle=ctrl_b,
        candidate_bundles=cands,
        signal_fn=lambda b, _bk, _p, _t: {},
        meta=meta,
    )
    dec = ForwardJudgePromoter().evaluate(runner, "cand_0", policy=yaml_pol, now_ms=1_000)
    assert dec.effective_min_paired_tstat > yaml_pol.min_paired_tstat
    assert dec.economic_cohort_id == runner.economic_cohort_id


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


# =========================================================================== 6. Gate Ablation Block/Cluster Bootstrap


def test_gate_ablation_cluster_stationary_bootstrap_widens_se_under_clustering_and_autocorr() -> None:
    # 1. Cross-sectional timestamp clustering: 10 coins sharing the exact same outcome per bar
    bar_vals = np.asarray([20.0, -10.0, 18.0, -8.0, 15.0, -5.0, 22.0, -12.0], dtype=float)
    pnls_clustered = np.repeat(bar_vals, 10)
    ts_clustered = np.repeat(np.arange(len(bar_vals), dtype=np.int64) * HOUR_MS, 10)
    ts_distinct = np.arange(pnls_clustered.size, dtype=np.int64) * HOUR_MS

    se_clust, lo_clust, hi_clust, _ = _bootstrap_ev_stats(
        pnls_clustered,
        n_bootstrap=800,
        rng=np.random.default_rng(11),
        timestamps_ms=ts_clustered,
    )
    se_unclust, lo_unclust, hi_unclust, _ = _bootstrap_ev_stats(
        pnls_clustered,
        n_bootstrap=800,
        rng=np.random.default_rng(11),
        timestamps_ms=ts_distinct,
        expected_block_len=1.0,
    )
    assert se_clust > se_unclust * 2.0
    assert (hi_clust - lo_clust) > (hi_unclust - lo_unclust) * 2.0

    # 2. End-to-end run_oos_gate_ablation preserves cluster dependence on simultaneous blocked signals
    base_ts = 1_796_000_000_000
    recs: list[SignalAuditRecord] = []
    # IS warmup
    for i in range(60):
        recs.append(
            SignalAuditRecord(
                sleeve="test",
                symbol="BTC",
                direction="long",
                ts_ms=base_ts + i * HOUR_MS,
                passed=True,
                evaluated_gates=["g1"],
                failed_gates=[],
                outcomes_net_pnl_bps={24.0: 5.0},
            )
        )
    # OOS: 6 timestamps x 10 simultaneous coins per timestamp (mean +3.0, high bar-level variance)
    oos_bar_pnls = [25.0, -19.0, 22.0, -16.0, 24.0, -18.0]
    for b_idx, bar_pnl in enumerate(oos_bar_pnls):
        ts_b = base_ts + (60 + b_idx) * HOUR_MS
        recs.append(
            SignalAuditRecord(
                sleeve="test",
                symbol="BTC",
                direction="long",
                ts_ms=ts_b,
                passed=True,
                evaluated_gates=["g1"],
                failed_gates=[],
                outcomes_net_pnl_bps={24.0: 5.0},
            )
        )
        for c_idx in range(10):
            recs.append(
                SignalAuditRecord(
                    sleeve="test",
                    symbol=f"ALT{c_idx}",
                    direction="long",
                    ts_ms=ts_b,
                    passed=False,
                    evaluated_gates=["g1"],
                    failed_gates=["g1"],
                    outcomes_net_pnl_bps={24.0: bar_pnl},
                )
            )
    rep = run_oos_gate_ablation(recs, train_frac=0.5, min_oos_samples=15, n_bootstrap=600, bootstrap_seed=9)
    g1 = rep.gates_by_name["g1"]
    # With 6 noisy timestamp clusters (+/-22 bps), true 95% CI must straddle 0 (NOT falsely CANDIDATE_RELAX!)
    assert g1.ev_ci_low_bps < 0.0 < g1.ev_ci_high_bps
    assert g1.verdict != "CANDIDATE_RELAX"

    # 3. Single timestamp cluster (20 simultaneous symbols at 1 timestamp: 9 x -100 bps, 11 x +100 bps -> mean +10 bps)
    #    MUST NOT report a zero-width positive CI or CANDIDATE_RELAX -> must be INSUFFICIENT_OOS_DATA!
    single_recs: list[SignalAuditRecord] = [
        SignalAuditRecord(
            sleeve="test",
            symbol="BTC",
            direction="long",
            ts_ms=base_ts + i * HOUR_MS,
            passed=True,
            evaluated_gates=["g_one_ts"],
            failed_gates=[],
            outcomes_net_pnl_bps={24.0: 5.0},
        )
        for i in range(40)
    ]
    ts_single = base_ts + 41 * HOUR_MS
    single_recs.append(
        SignalAuditRecord(
            sleeve="test",
            symbol="BTC",
            direction="long",
            ts_ms=ts_single,
            passed=True,
            evaluated_gates=["g_one_ts"],
            failed_gates=[],
            outcomes_net_pnl_bps={24.0: 5.0},
        )
    )
    single_outcomes = [-100.0] * 9 + [100.0] * 11
    for c_idx, pnl_v in enumerate(single_outcomes):
        single_recs.append(
            SignalAuditRecord(
                sleeve="test",
                symbol=f"SYM{c_idx}",
                direction="long",
                ts_ms=ts_single,
                passed=False,
                evaluated_gates=["g_one_ts"],
                failed_gates=["g_one_ts"],
                outcomes_net_pnl_bps={24.0: pnl_v},
            )
        )
    rep_single = run_oos_gate_ablation(single_recs, train_frac=40 / len(single_recs), min_oos_samples=15, n_bootstrap=400)
    g_one = rep_single.gates_by_name["g_one_ts"]
    assert g_one.exclusively_blocked_oos == 20
    assert g_one.ev_ci_low_bps <= 0.0
    assert g_one.verdict == "INSUFFICIENT_OOS_DATA"


# =========================================================================== 7. Unified 20% Primary Yield Target


def test_yield_target_defaults_and_yaml_unified_at_20pct_with_explicit_stretch_override() -> None:
    assert YieldTargetConfig().target_net_apy_pct == pytest.approx(20.0)
    cfg_yaml = build_yield_target_config_from_config()
    assert cfg_yaml.target_net_apy_pct == pytest.approx(20.0)

    bd_default = evaluate_portfolio_yield_target(
        equity_usd=250_000.0,
        sleeve_weights={"stat_arb": 1.0},
        sleeve_expected_apr_pct={"stat_arb": 14.48},
    )
    assert bd_default.target_net_apy_pct == pytest.approx(20.0)
    assert bd_default.gap_to_target_apy_pct == pytest.approx(5.52, abs=1e-3)
    assert bd_default.on_track_for_target is False

    bd_stretch = evaluate_portfolio_yield_target(
        equity_usd=250_000.0,
        sleeve_weights={"stat_arb": 1.0},
        sleeve_expected_apr_pct={"stat_arb": 22.0},
        config=YieldTargetConfig(target_net_apy_pct=30.0),
    )
    assert bd_stretch.target_net_apy_pct == pytest.approx(30.0)
    assert bd_stretch.gap_to_target_apy_pct == pytest.approx(8.0, abs=1e-3)
    assert bd_stretch.on_track_for_target is False
