"""Wave 7 P1 tests: Funding Survival Model & Unbiased Counterfactual OOS Gate Ablation."""

from __future__ import annotations

from itertools import pairwise
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hl_quant.hl_funding_survival import (
    HORIZONS_H,
    FundingSurvivalResult,
    compute_expected_lifetime_carry_ev,
    estimate_funding_survival_curve,
)
from hl_quant.hl_gate_counterfactual import (
    IMMUTABLE_SAFETY_GATES,
    VERDICT_CANDIDATE_RELAX,
    VERDICT_CANDIDATE_TUNE,
    VERDICT_INSUFFICIENT_OOS_DATA,
    VERDICT_KEEP_IMMUTABLE,
    VERDICT_KEEP_VALUABLE,
    SignalAuditRecord,
    append_signal_audit_record,
    append_signal_audit_records,
    attach_fixed_horizon_outcomes,
    is_immutable_safety_gate,
    load_signal_audit_records,
    make_signal_uid,
    run_oos_gate_ablation,
)
from hl_quant.hl_payback import compute_carry_net_roe_apr, evaluate_carry_survival_ev


# ---------------------------------------------------------------------------
# Part 1: Funding Survival & Expected Lifetime Net EV Model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "history",
    [
        [],
        [25.0],
        [30.0, 28.0, 26.0, 24.0, 22.0],
        [35.0, 34.5, 35.5, 34.8, 35.2] * 30,
        [40.0, 20.0, -5.0, 35.0, 10.0, -2.0] * 25,
        [25.0, float("nan"), 20.0, float("inf"), -10.0, 15.0, 12.0],
    ],
)
def test_survival_curve_monotonicity_and_bounds(history: list[float]) -> None:
    res = estimate_funding_survival_curve(
        history,
        current_spread_apr_pct=25.0,
        exit_threshold_apr_pct=0.0,
        horizons_h=HORIZONS_H,
        prior_half_life_hours=24.0,
    )

    assert set(res.survival_by_horizon_h.keys()) == set(HORIZONS_H)
    assert 0.0 <= res.confidence_score <= 1.0
    assert res.expected_survival_hours >= 0.0
    assert res.effective_half_life_hours > 0.0

    probs = [res.survival_by_horizon_h[h] for h in HORIZONS_H]
    for p in probs:
        assert 0.0 <= p <= 1.0
    for earlier, later in pairwise(probs):
        assert earlier >= later - 1e-12

    # Continuous survival_at() must also remain monotonically non-increasing across sub-steps & tails
    probe_hours = [0.0, 0.5, 1.0, 2.5, 4.0, 8.0, 16.0, 24.0, 48.0, 72.0, 120.0, 240.0]
    probe_vals = [res.survival_at(h) for h in probe_hours]
    assert probe_vals[0] == pytest.approx(1.0)
    for a, b in pairwise(probe_vals):
        assert 0.0 <= b <= a + 1e-12

    # Serialization round-trip sanity
    payload = json.dumps(res.to_dict())
    assert "survival_by_horizon_h" in payload


def test_short_sample_empirical_bayes_shrinkage_to_prior() -> None:
    prior_hl = 24.0

    # Empty history must reproduce exact prior exponential survival with half-life == prior_half_life_hours
    empty_res = estimate_funding_survival_curve(
        [],
        current_spread_apr_pct=30.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=prior_hl,
    )
    assert empty_res.confidence_score == pytest.approx(0.0)
    assert empty_res.effective_half_life_hours == pytest.approx(prior_hl, rel=1e-6)
    assert empty_res.survival_by_horizon_h[24.0] == pytest.approx(0.5, rel=1e-6)
    assert empty_res.survival_by_horizon_h[48.0] == pytest.approx(0.25, rel=1e-6)
    assert empty_res.survival_by_horizon_h[72.0] == pytest.approx(0.125, rel=1e-6)
    expected_exact_rmst = (prior_hl / math.log(2.0)) * (1.0 - 2.0 ** (-72.0 / prior_hl))
    assert empty_res.expected_survival_hours == pytest.approx(expected_exact_rmst, rel=1e-3)

    # Very short spiky sample (2 brief spikes) must shrink strongly toward prior rather than collapsing to 0
    short_spikes = [25.0, -5.0, 25.0, -5.0]
    short_res = estimate_funding_survival_curve(
        short_spikes,
        current_spread_apr_pct=25.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=prior_hl,
    )
    assert 0.0 < short_res.confidence_score < 0.25
    # Shrunk toward prior: still retains meaningful survival at 4h/8h instead of collapsing to 0
    assert short_res.survival_by_horizon_h[1.0] > 0.55
    assert short_res.effective_half_life_hours > 8.0

    # Large spiky sample (40 repeated 1h spikes) must overcome the prior and sharply lower survival
    long_spikes = [25.0, -5.0] * 40
    long_res = estimate_funding_survival_curve(
        long_spikes,
        current_spread_apr_pct=25.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=prior_hl,
    )
    assert long_res.confidence_score > short_res.confidence_score
    assert long_res.survival_by_horizon_h[1.0] < 0.20
    assert long_res.effective_half_life_hours < 2.0
    assert long_res.expected_survival_hours < short_res.expected_survival_hours


def test_persistent_positive_spread_vs_fast_spiky_episodes() -> None:
    # Persistent spread oscillating noisily around +35% APR for 180 hours must NOT be misclassified
    # as white-noise fast decay by naive demeaned AR(1).
    rng = np.random.default_rng(7)
    persistent_hist = 35.0 + rng.normal(0.0, 0.8, size=180)
    spiky_hist = [35.0, 20.0, -5.0, -3.0] * 45

    pers_res = estimate_funding_survival_curve(
        persistent_hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=24.0,
    )
    spiky_res = estimate_funding_survival_curve(
        spiky_hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=24.0,
    )

    assert pers_res.survival_by_horizon_h[24.0] > 0.70
    assert pers_res.effective_half_life_hours > 40.0
    assert spiky_res.survival_by_horizon_h[24.0] < 0.05
    assert spiky_res.effective_half_life_hours < 4.0
    assert pers_res.expected_survival_hours > 5.0 * spiky_res.expected_survival_hours


def test_below_exit_threshold_returns_zero_survival_and_rejects_entry() -> None:
    surv = estimate_funding_survival_curve(
        [30.0] * 50,
        current_spread_apr_pct=0.0,
        exit_threshold_apr_pct=0.0,
    )
    assert surv.is_above_exit_threshold is False
    assert all(p == 0.0 for p in surv.survival_by_horizon_h.values())
    assert surv.expected_survival_hours == 0.0
    assert surv.effective_half_life_hours == 0.0

    ev = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=0.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
    )
    assert ev.expected_gross_carry_bps == 0.0
    assert ev.expected_net_ev_bps == pytest.approx(-10.0)
    assert ev.prob_exceeds_breakeven == 0.0
    assert math.isinf(ev.breakeven_survival_hours)
    assert ev.should_enter is False
    assert ev.to_dict()["breakeven_survival_hours"] is None


def test_barrier_proximity_and_exit_threshold_monotonicity() -> None:
    rng = np.random.default_rng(19)
    hist = 20.0 + rng.normal(0.0, 8.0, size=120)

    near_barrier = estimate_funding_survival_curve(
        hist,
        current_spread_apr_pct=1.0,
        exit_threshold_apr_pct=0.0,
    )
    deep_cushion = estimate_funding_survival_curve(
        hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=0.0,
    )
    higher_exit = estimate_funding_survival_curve(
        hist,
        current_spread_apr_pct=35.0,
        exit_threshold_apr_pct=15.0,
    )

    assert deep_cushion.survival_by_horizon_h[1.0] > near_barrier.survival_by_horizon_h[1.0]
    assert deep_cushion.expected_survival_hours > near_barrier.expected_survival_hours
    assert deep_cushion.survival_by_horizon_h[24.0] >= higher_exit.survival_by_horizon_h[24.0]


def test_expected_lifetime_ev_entry_and_rejection_gates() -> None:
    persistent_hist = [60.0] * 120
    surv_strong = estimate_funding_survival_curve(
        persistent_hist,
        current_spread_apr_pct=60.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=24.0,
    )

    # Strong persistent carry easily clears friction + opportunity cost
    ev_good = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=60.0,
        survival=surv_strong,
        rt_fee_bps=7.0,
        est_slippage_bps=3.0,
        expected_basis_decay_bps=1.0,
        reserve_opportunity_apr_pct=6.5,
        capital_lock_mult=1.0,
        min_breakeven_survival_prob=0.5,
    )
    assert ev_good.expected_gross_carry_bps > 25.0
    assert ev_good.expected_net_ev_bps > 10.0
    assert ev_good.expected_annualized_net_roe_pct > 0.0
    assert ev_good.breakeven_survival_hours < 20.0
    assert ev_good.prob_exceeds_breakeven > 0.70
    assert ev_good.should_enter is True

    # Negative-EV rejection: low spread cannot overcome friction + reserve opportunity cost
    ev_bad = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=12.0,
        survival=surv_strong,
        rt_fee_bps=10.0,
        est_slippage_bps=6.0,
        expected_basis_decay_bps=3.0,
        reserve_opportunity_apr_pct=6.5,
        capital_lock_mult=1.0,
    )
    assert ev_bad.expected_net_ev_bps < 0.0
    assert ev_bad.expected_annualized_net_roe_pct < 0.0
    assert ev_bad.should_enter is False

    # Probability-of-breakeven rejection even if expected_net_ev_bps > 0:
    # Construct survival curve where breakeven_h ~ 24h has S(24h)=0.40, while min_breakeven_survival_prob=0.60
    custom_surv = FundingSurvivalResult(
        current_spread_apr_pct=80.0,
        exit_threshold_apr_pct=0.0,
        survival_by_horizon_h={1.0: 0.92, 4.0: 0.78, 8.0: 0.65, 24.0: 0.42, 48.0: 0.35, 72.0: 0.30},
        expected_survival_hours=34.0,
        effective_half_life_hours=18.0,
        confidence_score=0.8,
    )
    ev_prob_gate = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=80.0,
        survival=custom_surv,
        rt_fee_bps=12.0,
        est_slippage_bps=8.0,
        reserve_opportunity_apr_pct=6.5,
        min_breakeven_survival_prob=0.60,
    )
    assert ev_prob_gate.expected_net_ev_bps > 0.0
    assert ev_prob_gate.prob_exceeds_breakeven < 0.60
    assert ev_prob_gate.should_enter is False


def test_capital_lock_mult_and_mean_reversion_decay_economics() -> None:
    surv = estimate_funding_survival_curve(
        [],
        current_spread_apr_pct=20.0,
        exit_threshold_apr_pct=0.0,
        prior_half_life_hours=36.0,
    )

    ev_1x = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=20.0,
        survival=surv,
        rt_fee_bps=6.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=8.0,
        capital_lock_mult=1.0,
    )
    ev_2x = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=20.0,
        survival=surv,
        rt_fee_bps=6.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=8.0,
        capital_lock_mult=2.0,
    )
    ev_3x = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=20.0,
        survival=surv,
        rt_fee_bps=6.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=8.0,
        capital_lock_mult=3.0,
    )

    # Opportunity cost scales linearly with capital_lock_mult
    assert ev_2x.expected_opportunity_cost_bps == pytest.approx(2.0 * ev_1x.expected_opportunity_cost_bps, rel=1e-6)
    assert ev_2x.expected_net_ev_bps < ev_1x.expected_net_ev_bps
    assert ev_2x.breakeven_survival_hours > ev_1x.breakeven_survival_hours
    # At 3x lock * 8% reserve = 24% > 20% spread -> never breaks even
    assert math.isinf(ev_3x.breakeven_survival_hours)
    assert ev_3x.prob_exceeds_breakeven == 0.0
    assert ev_3x.should_enter is False

    # Mean-reversion decay strictly lowers expected gross carry and extends breakeven
    ev_flat = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=50.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=6.5,
        mean_reversion_decay_rate=0.0,
    )
    ev_decay = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=50.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=6.5,
        mean_reversion_decay_rate=0.08,
    )
    ev_fast_decay = compute_expected_lifetime_carry_ev(
        current_spread_apr_pct=50.0,
        survival=surv,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=6.5,
        mean_reversion_decay_rate=0.5,
    )
    assert ev_decay.expected_gross_carry_bps < ev_flat.expected_gross_carry_bps
    assert ev_decay.expected_net_ev_bps < ev_flat.expected_net_ev_bps
    assert ev_decay.breakeven_survival_hours > ev_flat.breakeven_survival_hours
    # Under extreme decay (0.5/h), max cumulative carry < 10 bps friction -> infinite breakeven
    assert math.isinf(ev_fast_decay.breakeven_survival_hours)
    assert ev_fast_decay.should_enter is False


def test_hl_payback_wrapper_and_backward_compatibility(tmp_path: Path) -> None:
    # Existing hl_payback.compute_carry_net_roe_apr remains completely untouched
    roe = compute_carry_net_roe_apr(
        spread_apr_pct=30.0,
        leg_notional_usd=10_000.0,
        total_locked_capital_usd=10_000.0,
        rt_cost_bps=10.0,
        amort_days=14.0,
    )
    assert roe == pytest.approx(30.0 - (10.0 / 100.0) * (365.0 / 14.0), rel=1e-6)

    # New opt-in wrapper evaluate_carry_survival_ev resolves live Tier-0 reserve APR when None
    evm_dir = tmp_path / "hl_hyperevm_defi"
    evm_dir.mkdir(parents=True, exist_ok=True)
    (evm_dir / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": 9.25}),
        encoding="utf-8",
    )
    wrapped = evaluate_carry_survival_ev(
        [55.0] * 72,
        current_spread_apr_pct=55.0,
        rt_fee_bps=7.0,
        est_slippage_bps=2.0,
        reserve_opportunity_apr_pct=None,
        data_root=tmp_path,
    )
    assert wrapped.reserve_opportunity_apr_pct == pytest.approx(9.25)
    assert wrapped.should_enter is True
    assert wrapped.survival.expected_survival_hours > 40.0


# ---------------------------------------------------------------------------
# Part 2: Unbiased Counterfactual Gate Dataset & Safe OOS Gate Ablation
# ---------------------------------------------------------------------------


def test_immutable_safety_gates_complete_and_case_insensitive() -> None:
    expected_safety = {
        "liquidation_guard",
        "stale_data",
        "oracle_divergence",
        "off_hours_weekend",
        "margin_cap",
        "nav_guard",
        "circuit_breaker",
        "unhedgeable_book",
        "missing_bbo_spread",
        "toxic_asset_blocked",
    }
    assert IMMUTABLE_SAFETY_GATES == expected_safety
    for gate in expected_safety:
        assert is_immutable_safety_gate(gate) is True
        assert is_immutable_safety_gate(f"  {gate.upper()} ") is True
    assert is_immutable_safety_gate("payback_gate") is False
    assert is_immutable_safety_gate("min_spread_apr") is False


def test_append_signal_audit_record_non_selective_and_deduplicated(tmp_path: Path) -> None:
    log_path = tmp_path / "audit" / "signals.jsonl"
    bucket_ms = 1_760_000_000_000

    rec_pass = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="ETH",
        direction="short_hl",
        ts_ms=bucket_ms + 1_000,
        ts_bucket_ms=bucket_ms,
        passed=True,
        evaluated_gates=["oracle_divergence", "payback_gate"],
        entry_spread_apr_pct=38.0,
    )
    rec_pass_dup = SignalAuditRecord(
        sleeve="CEX_DEX_PAPER",
        symbol="eth",
        direction="SHORT_HL",
        ts_ms=bucket_ms + 90_000,
        ts_bucket_ms=bucket_ms,
        passed=True,
        entry_spread_apr_pct=41.0,
    )
    rec_reject = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="SOL",
        direction="short_hl",
        ts_ms=bucket_ms + 2_000,
        ts_bucket_ms=bucket_ms,
        passed=False,
        failed_gates=["payback_gate", "l2_slippage"],
        evaluated_gates=["oracle_divergence", "payback_gate", "l2_slippage"],
        entry_spread_apr_pct=22.0,
    )
    rec_next_bucket = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="ETH",
        direction="short_hl",
        ts_ms=bucket_ms + 3_600_000,
        ts_bucket_ms=bucket_ms + 3_600_000,
        passed=False,
        failed_gates=["payback_gate"],
    )

    assert rec_pass.signal_uid == make_signal_uid("cex_dex_paper", "ETH", "short_hl", bucket_ms)
    assert rec_pass.signal_uid == rec_pass_dup.signal_uid

    assert append_signal_audit_record(log_path, rec_pass) is True
    assert append_signal_audit_record(log_path, rec_pass_dup) is False  # Deduplicated!
    assert append_signal_audit_record(log_path, rec_reject) is True  # Rejected logged uniformly!
    assert append_signal_audit_records(log_path, [rec_reject, rec_next_bucket]) == 1

    loaded = load_signal_audit_records(log_path)
    assert len(loaded) == 3
    assert sum(1 for r in loaded if r.passed) == 1
    assert sum(1 for r in loaded if not r.passed) == 2
    assert [r.symbol for r in loaded] == ["ETH", "SOL", "ETH"]
    assert loaded[1].failed_gates == ["payback_gate", "l2_slippage"]


def test_attach_fixed_horizon_outcomes_both_legs_and_leg2_failure_penalty() -> None:
    t0 = 1_760_000_000_000
    rec_both_ok = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="BTC",
        direction="short_hl",
        ts_ms=t0,
        ts_bucket_ms=t0,
        passed=True,
        notional_usd=10_000.0,
        rt_fee_bps=10.0,
        est_slippage_bps=4.0,
    )
    rec_leg2_fail = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="THIN",
        direction="short_hl",
        ts_ms=t0,
        ts_bucket_ms=t0,
        passed=False,
        failed_gates=["unhedgeable_book"],
        notional_usd=10_000.0,
        rt_fee_bps=10.0,
        est_slippage_bps=4.0,
        leg2_executable=False,
    )
    rec_leg2_partial = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="PART",
        direction="short_hl",
        ts_ms=t0,
        ts_bucket_ms=t0,
        passed=False,
        failed_gates=["l2_slippage"],
        notional_usd=10_000.0,
        rt_fee_bps=10.0,
        est_slippage_bps=4.0,
    )
    rec_leg1_unexec = SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol="DEAD",
        direction="short_hl",
        ts_ms=t0,
        ts_bucket_ms=t0,
        passed=False,
        failed_gates=["missing_bbo_spread"],
        leg1_executable=False,
    )

    def lookup(rec: SignalAuditRecord, h: float) -> dict[str, object]:
        if rec.symbol == "BTC":
            # Both legs execute cleanly: +87.6% APR = 1.0 bps/h funding; leg1 +10bps, leg2 +15bps -> basis +5 bps
            return {
                "realized_spread_apr_pct": 87.6,
                "leg1_entry_px": 100.0,
                "leg1_exit_px": 100.10,  # short leg1 => -10 bps
                "leg2_entry_px": 100.0,
                "leg2_exit_px": 100.15,  # long leg2  => +15 bps; net basis = +5 bps
                "leg1_is_maker": True,
                "leg2_is_maker": False,
                "maker_fee_bps": 1.5,  # 3.0 bps RT
                "taker_fee_bps": 4.0,  # 8.0 bps RT => total fee = 11.0 bps
                "leg1_slippage_bps": 1.0,
                "leg2_slippage_bps": 2.0,  # total slip = 3.0 bps
                "leg1_filled": True,
                "leg2_filled": True,
            }
        if rec.symbol == "THIN":
            # Huge headline funding APR (+400%), but Leg 2 fails to fill -> realistic negative unwind penalty!
            return {
                "realized_spread_apr_pct": 400.0,
                "leg1_filled": True,
                "leg2_filled": False,
                "leg1_scratch_ret_bps": -6.0,
            }
        if rec.symbol == "PART":
            # Leg 2 depth only covers half of $10k notional -> 50% hedged + 50% single-leg unwind penalty
            return {
                "realized_spread_apr_pct": 87.6,
                "leg1_filled": True,
                "leg2_filled": True,
                "leg2_depth_usd": 5_000.0,
            }
        return {
            "realized_spread_apr_pct": 300.0,
            "leg1_filled": False,
            "leg2_filled": False,
        }

    attached = attach_fixed_horizon_outcomes(
        [rec_both_ok, rec_leg2_fail, rec_leg2_partial, rec_leg1_unexec],
        lookup,
        horizons_h=(1.0, 4.0, 24.0),
        default_single_leg_unwind_penalty_bps=15.0,
    )
    assert len(attached) == 4
    assert set(rec_both_ok.outcomes_net_pnl_bps.keys()) == {1.0, 4.0, 24.0}

    # BTC @ 24h: funding = 24.0 bps, basis = +5.0 bps, fees = -11.0 bps, slip = -3.0 bps => +15.0 bps
    assert rec_both_ok.outcomes_net_pnl_bps[24.0] == pytest.approx(15.0, abs=1e-4)
    assert rec_both_ok.outcomes_net_pnl_bps[4.0] == pytest.approx(4.0 + 5.0 - 11.0 - 3.0, abs=1e-4)
    assert rec_both_ok.outcome_details[24.0]["single_leg_penalized"] is False

    # THIN @ 24h: single-leg failure -> -(5.0 leg1_fee + 2.0 leg1_slip + 15.0 unwind + 6.0 scratch) = -28.0 bps
    assert rec_leg2_fail.outcomes_net_pnl_bps[24.0] == pytest.approx(-28.0, abs=1e-4)
    assert rec_leg2_fail.outcome_details[24.0]["single_leg_penalized"] is True

    # PART @ 24h: 50% hedged (+24 - 10 - 4 = +10 bps) + 50% unwind (-(5 + 2 + 15) = -22 bps) => -6.0 bps
    assert rec_leg2_partial.outcomes_net_pnl_bps[24.0] == pytest.approx(-6.0, abs=1e-4)
    assert rec_leg2_partial.outcome_details[24.0]["leg2_fill_ratio"] == pytest.approx(0.5)

    # DEAD @ 24h: leg 1 never filled -> 0.0 bps (no phantom funding alpha)
    assert rec_leg1_unexec.outcomes_net_pnl_bps[24.0] == pytest.approx(0.0, abs=1e-6)


def test_attach_fixed_horizon_outcomes_supports_mapping_lookup() -> None:
    t0 = 1_760_000_000_000
    rec = SignalAuditRecord(
        sleeve="spot_perp_paper",
        symbol="HYPE",
        direction="short_perp",
        ts_ms=t0,
        ts_bucket_ms=t0,
        passed=True,
        rt_fee_bps=8.0,
        est_slippage_bps=2.0,
    )
    mapping_lookup = {
        rec.signal_uid: {
            1.0: {"realized_funding_bps": 2.0},
            4.0: {"realized_funding_bps": 8.0},
            24.0: {"realized_funding_bps": 30.0},
        }
    }
    attach_fixed_horizon_outcomes([rec], mapping_lookup, horizons_h=(1.0, 4.0, 24.0))
    assert rec.outcomes_net_pnl_bps[1.0] == pytest.approx(-8.0)
    assert rec.outcomes_net_pnl_bps[4.0] == pytest.approx(-2.0)
    assert rec.outcomes_net_pnl_bps[24.0] == pytest.approx(20.0)


def _make_synthetic_record(
    idx: int,
    *,
    ts_ms: int,
    passed: bool,
    failed_gates: list[str],
    pnl_24h_bps: float,
    symbol: str = "ETH",
) -> SignalAuditRecord:
    return SignalAuditRecord(
        sleeve="cex_dex_paper",
        symbol=f"{symbol}{idx}",
        direction="short_hl",
        ts_ms=ts_ms,
        ts_bucket_ms=ts_ms,
        passed=passed,
        failed_gates=failed_gates,
        evaluated_gates=failed_gates or ["payback_gate"],
        outcomes_net_pnl_bps={24.0: pnl_24h_bps},
    )


def test_oos_gate_ablation_chronological_split_and_zero_lookahead() -> None:
    rng = np.random.default_rng(101)
    base_ts = 1_760_000_000_000
    records_a: list[SignalAuditRecord] = []
    records_b: list[SignalAuditRecord] = []

    # 100 chronological hourly slots: first 60 IS, last 40 OOS
    for i in range(100):
        ts = base_ts + i * 3_600_000
        if i % 2 == 0:
            pnl = float(rng.normal(12.0, 3.0))
            rec_a = _make_synthetic_record(i, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=pnl)
            # In records_b, radically flip IS PnLs ONLY (first 60 hours) while keeping OOS identical!
            pnl_b = -500.0 if i < 60 else pnl
            rec_b = _make_synthetic_record(i, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=pnl_b)
        else:
            pnl = float(rng.normal(18.0, 3.0))
            rec_a = _make_synthetic_record(i, ts_ms=ts, passed=False, failed_gates=["overtight_gate"], pnl_24h_bps=pnl)
            pnl_b = -500.0 if i < 60 else pnl
            rec_b = _make_synthetic_record(i, ts_ms=ts, passed=False, failed_gates=["overtight_gate"], pnl_24h_bps=pnl_b)
        records_a.append(rec_a)
        records_b.append(rec_b)

    # Deliberately shuffle input order to verify internal strict chronological sorting
    perm = rng.permutation(len(records_a))
    shuffled_a = [records_a[int(k)] for k in perm]
    shuffled_b = [records_b[int(k)] for k in perm]

    rep_a = run_oos_gate_ablation(shuffled_a, train_frac=0.6, min_oos_samples=15)
    rep_b = run_oos_gate_ablation(shuffled_b, train_frac=0.6, min_oos_samples=15)

    assert rep_a.is_count == 36
    assert rep_a.to_dict()["purged_count"] == 24
    assert rep_a.oos_count == 40
    assert rep_a.is_max_ts_ms is not None and rep_a.oos_min_ts_ms is not None
    assert rep_a.is_max_ts_ms + 24 * 3_600_000 < rep_a.oos_min_ts_ms

    # OOS stats & verdict must be 100% invariant to IS perturbations (zero lookahead / leakage!)
    ga = rep_a.gates_by_name["overtight_gate"]
    gb = rep_b.gates_by_name["overtight_gate"]
    assert ga.oos_blocked_mean_ev_bps == pytest.approx(gb.oos_blocked_mean_ev_bps)
    assert ga.oos_delta_sharpe == pytest.approx(gb.oos_delta_sharpe)
    assert ga.verdict == gb.verdict == VERDICT_CANDIDATE_RELAX
    assert ga.is_blocked_mean_ev_bps != gb.is_blocked_mean_ev_bps


def test_oos_gate_ablation_sequential_multi_gate_no_double_counting() -> None:
    base_ts = 1_760_000_000_000
    records: list[SignalAuditRecord] = []
    idx = 0

    # Build 40 IS + 80 OOS records (train_frac = 0.333 -> 40 IS, 80 OOS)
    # In OOS:
    # - 25 baseline passed signals (+10 bps)
    # - 20 signals blocked ONLY by `gate_a` (-14 bps -> gate_a is genuinely VALUABLE!)
    # - 35 signals blocked by BOTH `gate_a` AND `gate_b` (+40 bps -> relaxing either alone does NOT admit them!)
    for _ in range(40):
        ts = base_ts + idx * 3_600_000
        records.append(_make_synthetic_record(idx, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=10.0))
        idx += 1

    for i in range(25):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(idx, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=10.0 + (i % 3))
        )
        idx += 1
    for i in range(20):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(idx, ts_ms=ts, passed=False, failed_gates=["gate_a"], pnl_24h_bps=-14.0 - (i % 3))
        )
        idx += 1
    for _ in range(35):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(
                idx,
                ts_ms=ts,
                passed=False,
                failed_gates=["gate_a", "gate_b"],
                pnl_24h_bps=40.0,
            )
        )
        idx += 1

    report = run_oos_gate_ablation(records, train_frac=40 / 120, min_oos_samples=15)
    assert report.is_count == 16
    assert report.oos_count == 80

    ga = report.gates_by_name["gate_a"]
    gb = report.gates_by_name["gate_b"]

    # Multi-gate rejections are tracked in co_blocked_oos and NEVER double-counted into marginal ablation!
    assert ga.total_blocked_oos == 55
    assert ga.co_blocked_oos == 35
    assert ga.exclusively_blocked_oos == 20
    assert ga.oos_blocked_mean_ev_bps is not None and ga.oos_blocked_mean_ev_bps < -13.0
    assert ga.verdict == VERDICT_KEEP_VALUABLE

    assert gb.total_blocked_oos == 35
    assert gb.co_blocked_oos == 35
    assert gb.exclusively_blocked_oos == 0
    assert gb.verdict == VERDICT_INSUFFICIENT_OOS_DATA


def test_oos_gate_ablation_all_non_safety_verdicts_and_bootstrap_bounds() -> None:
    rng = np.random.default_rng(2026)
    base_ts = 1_760_000_000_000
    records: list[SignalAuditRecord] = []
    idx = 0

    # IS warmup (120 records)
    for _ in range(120):
        ts = base_ts + idx * 3_600_000
        records.append(_make_synthetic_record(idx, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=12.0))
        idx += 1

    # OOS cohort (120 records):
    # - 40 baseline passed (+12 +- 4 bps)
    # - 25 exclusively blocked by `protective_gate` (-16 +- 4 bps -> KEEP_VALUABLE)
    # - 25 exclusively blocked by `overtight_gate` (+20 +- 4 bps -> CANDIDATE_RELAX)
    # - 24 exclusively blocked by `borderline_gate` (mean ~ +2.5 bps, wide spread so 95% CI straddles 0 -> CANDIDATE_TUNE)
    # - 6 exclusively blocked by `rare_gate` (+30 bps, < min_oos_samples=15 -> INSUFFICIENT_OOS_DATA)
    for _ in range(40):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(idx, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=float(rng.normal(12.0, 4.0)))
        )
        idx += 1
    for _ in range(25):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(
                idx,
                ts_ms=ts,
                passed=False,
                failed_gates=["protective_gate"],
                pnl_24h_bps=float(rng.normal(-16.0, 4.0)),
            )
        )
        idx += 1
    for _ in range(25):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(
                idx,
                ts_ms=ts,
                passed=False,
                failed_gates=["overtight_gate"],
                pnl_24h_bps=float(rng.normal(20.0, 4.0)),
            )
        )
        idx += 1
    # Deterministic +/- swings around +2.2 bps with modest dispersion (+-5 bps, n=18):
    # positive mean & positive delta_sharpe, while 95% CI still straddles 0 -> CANDIDATE_TUNE
    borderline_pnls = [2.2 + (5.0 if k % 2 == 0 else -5.0) for k in range(18)]
    for val in borderline_pnls:
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(
                idx,
                ts_ms=ts,
                passed=False,
                failed_gates=["borderline_gate"],
                pnl_24h_bps=val,
            )
        )
        idx += 1
    for _ in range(6):
        ts = base_ts + idx * 3_600_000
        records.append(
            _make_synthetic_record(idx, ts_ms=ts, passed=False, failed_gates=["rare_gate"], pnl_24h_bps=30.0)
        )
        idx += 1

    report = run_oos_gate_ablation(records, train_frac=120 / len(records), min_oos_samples=15, n_bootstrap=600, bootstrap_seed=7)
    assert report.is_count == 96
    assert report.oos_count == 114

    g_prot = report.gates_by_name["protective_gate"]
    assert g_prot.locked_safety_gate is False
    assert g_prot.verdict == g_prot.recommendation == VERDICT_KEEP_VALUABLE
    assert g_prot.oos_blocked_mean_ev_bps is not None and g_prot.oos_blocked_mean_ev_bps < -10.0
    assert g_prot.ev_ci_high_bps < 0.0
    assert g_prot.oos_delta_sharpe < 0.0
    assert g_prot.ev_se_bps > 0.0

    g_relax = report.gates_by_name["overtight_gate"]
    assert g_relax.locked_safety_gate is False
    assert g_relax.verdict == g_relax.recommendation == VERDICT_CANDIDATE_RELAX
    assert g_relax.oos_blocked_mean_ev_bps is not None and g_relax.oos_blocked_mean_ev_bps > 15.0
    assert g_relax.ev_ci_low_bps > 0.0
    assert g_relax.oos_delta_sharpe > 0.0
    assert g_relax.ev_ci_low_bps <= g_relax.oos_blocked_mean_ev_bps <= g_relax.ev_ci_high_bps

    g_tune = report.gates_by_name["borderline_gate"]
    assert g_tune.locked_safety_gate is False
    assert g_tune.oos_blocked_mean_ev_bps == pytest.approx(2.2)
    assert g_tune.ev_ci_low_bps <= 0.0 < g_tune.ev_ci_high_bps
    assert g_tune.oos_delta_sharpe >= 0.0
    assert g_tune.verdict == g_tune.recommendation == VERDICT_CANDIDATE_TUNE

    g_rare = report.gates_by_name["rare_gate"]
    assert g_rare.exclusively_blocked_oos == 6
    assert g_rare.verdict == g_rare.recommendation == VERDICT_INSUFFICIENT_OOS_DATA


def test_oos_gate_ablation_immutable_safety_gates_always_locked() -> None:
    base_ts = 1_760_000_000_000
    records: list[SignalAuditRecord] = []
    idx = 0

    # IS baseline records
    for _ in range(100):
        ts = base_ts + idx * 3_600_000
        records.append(_make_synthetic_record(idx, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=5.0))
        idx += 1

    # OOS baseline + EVERY immutable safety gate blocking 20 huge +120 bps trades!
    for _ in range(40):
        ts = base_ts + idx * 3_600_000
        records.append(_make_synthetic_record(idx, ts_ms=ts, passed=True, failed_gates=[], pnl_24h_bps=5.0))
        idx += 1

    for gate in sorted(IMMUTABLE_SAFETY_GATES):
        for _ in range(20):
            ts = base_ts + idx * 3_600_000
            records.append(
                _make_synthetic_record(
                    idx,
                    ts_ms=ts,
                    passed=False,
                    failed_gates=[gate],
                    pnl_24h_bps=120.0,
                )
            )
            idx += 1

    report = run_oos_gate_ablation(records, train_frac=100 / len(records), min_oos_samples=15)
    for gate in IMMUTABLE_SAFETY_GATES:
        res = report.gates_by_name[gate]
        assert res.exclusively_blocked_oos == 20
        assert res.oos_blocked_mean_ev_bps == pytest.approx(120.0)
        assert res.locked_safety_gate is True
        assert res.verdict == VERDICT_KEEP_IMMUTABLE
        assert res.recommendation == VERDICT_KEEP_IMMUTABLE


def test_oos_gate_ablation_deduplicates_and_handles_empty_records() -> None:
    empty_rep = run_oos_gate_ablation([])
    assert empty_rep.total_records == 0
    assert empty_rep.matured_records == 0
    assert empty_rep.gates == []
    assert json.loads(json.dumps(empty_rep.to_dict()))["total_records"] == 0

    # Duplicate signal_uid records passed in-memory must not inflate OOS sample counts
    base_ts = 1_760_000_000_000
    is_rec = _make_synthetic_record(1, ts_ms=base_ts, passed=True, failed_gates=[], pnl_24h_bps=10.0)
    oos_rec = _make_synthetic_record(
        2,
        ts_ms=base_ts + 3_600_000,
        passed=False,
        failed_gates=["payback_gate"],
        pnl_24h_bps=25.0,
    )
    # Repeat oos_rec 30 times with identical signal_uid
    rep = run_oos_gate_ablation([is_rec] + [oos_rec] * 30, train_frac=0.5, min_oos_samples=15)
    assert rep.total_records == 2
    assert rep.oos_count == 1
    assert rep.gates_by_name["payback_gate"].exclusively_blocked_oos == 1
    assert rep.gates_by_name["payback_gate"].verdict == VERDICT_INSUFFICIENT_OOS_DATA


def test_counterfactual_bounds_first_leg_execution_by_available_depth() -> None:
    """Codex P2: positive leg1_depth_usd below notional_usd must cap executed fraction rather than crediting full size."""
    def _eval_obs(obs: dict[str, float]) -> tuple[float, dict[str, object]]:
        rec = SignalAuditRecord(
            sleeve="cross_dex_paper",
            symbol="SOL",
            direction="short_hl",
            ts_ms=1_760_000_000_000,
            ts_bucket_ms=1_760_000_000_000,
            passed=True,
            notional_usd=10_000.0,
            rt_fee_bps=10.0,
            est_slippage_bps=0.0,
            leg1_executable=True,
            leg2_executable=True,
            leg2_fill_prob=1.0,
        )
        out = attach_fixed_horizon_outcomes([rec], lambda _r, _h: obs, horizons_h=(24.0,))
        return float(out[0].outcomes_net_pnl_bps[24.0]), dict(out[0].outcome_details[24.0])

    # Full depth on both legs -> full 90 bps net
    full_pnl, full_det = _eval_obs(
        {
            "realized_funding_bps": 100.0,
            "rt_fee_bps": 10.0,
            "l2_slippage_bps": 0.0,
            "leg1_depth_usd": 10_000.0,
            "leg2_depth_usd": 10_000.0,
        }
    )
    assert full_pnl == pytest.approx(90.0)
    assert full_det["leg1_fill_ratio"] == pytest.approx(1.0)
    assert full_det["hedged_fill_ratio"] == pytest.approx(1.0)

    # Codex exact example: $10,000 target signal with leg1_depth_usd=$1 -> 0.0001 executed fraction -> 0.009 bps, NOT 90 bps!
    tiny_pnl, tiny_det = _eval_obs(
        {
            "realized_funding_bps": 100.0,
            "rt_fee_bps": 10.0,
            "l2_slippage_bps": 0.0,
            "leg1_depth_usd": 1.0,
            "leg2_depth_usd": 10_000.0,
        }
    )
    assert tiny_pnl == pytest.approx(0.009, rel=1e-6)
    assert tiny_det["leg1_fill_ratio"] == pytest.approx(0.0001)
    assert tiny_det["hedged_fill_ratio"] == pytest.approx(0.0001)
    assert tiny_det["unmatched_fill_ratio"] == pytest.approx(0.0)

    # Partial leg-1 ($4,000) + smaller leg-2 ($2,000) -> 0.2 hedged + 0.2 unmatched single-leg penalty
    part_pnl, part_det = _eval_obs(
        {
            "realized_funding_bps": 100.0,
            "rt_fee_bps": 10.0,
            "l2_slippage_bps": 0.0,
            "leg1_depth_usd": 4_000.0,
            "leg2_depth_usd": 2_000.0,
            "single_leg_unwind_penalty_bps": 15.0,
        }
    )
    # 0.2 * 90.0 + 0.2 * -(5.0 + 15.0) = 18.0 - 4.0 = 14.0 bps
    assert part_pnl == pytest.approx(14.0, rel=1e-6)
    assert part_det["leg1_fill_ratio"] == pytest.approx(0.4)
    assert part_det["hedged_fill_ratio"] == pytest.approx(0.2)
    assert part_det["unmatched_fill_ratio"] == pytest.approx(0.2)
    assert part_det["single_leg_penalized"] is True


def test_oos_gate_ablation_rejects_single_timestamp_degenerate_split() -> None:
    """Codex P2: 60 distinct-symbol records at one single timestamp must NOT split cross-sectionally into IS/OOS or emit CANDIDATE_RELAX."""
    single_ts = 1_760_000_000_000
    same_batch: list[SignalAuditRecord] = []
    for i in range(60):
        # 60 distinct symbols all from one single scanner batch timestamp!
        rec = SignalAuditRecord(
            sleeve="cross_dex_paper",
            symbol=f"SYM{i:02d}",
            direction="short_hl",
            ts_ms=single_ts,
            ts_bucket_ms=single_ts,
            passed=(i % 3 == 0),
            failed_gates=[] if (i % 3 == 0) else ["payback_gate"],
            notional_usd=10_000.0,
            rt_fee_bps=10.0,
            est_slippage_bps=2.0,
            outcomes_net_pnl_bps={24.0: 80.0 if (i % 3 != 0) else 5.0},
        )
        same_batch.append(rec)

    rep = run_oos_gate_ablation(same_batch, train_frac=0.6, min_oos_samples=15)
    assert rep.total_records == 60
    assert rep.is_count == 60
    assert rep.oos_count == 0
    assert rep.oos_min_ts_ms is None
    assert rep.gates_by_name["payback_gate"].exclusively_blocked_oos == 0
    assert rep.gates_by_name["payback_gate"].verdict == VERDICT_INSUFFICIENT_OOS_DATA
    assert rep.gates_by_name["payback_gate"].recommendation == VERDICT_INSUFFICIENT_OOS_DATA


def test_counterfactual_honors_explicit_leg_signs_in_funding_accrual() -> None:
    """Codex P2: explicit leg1_sign=-1, leg2_sign=1 on reverse carry must apply to funding accrual too."""
    from hl_quant.hl_gate_counterfactual import _simulate_two_leg_horizon_outcome

    rec = SignalAuditRecord(
        sleeve="spot_perp_paper",
        symbol="BTC",
        direction="reverse",
        ts_ms=1_760_000_000_000,
        ts_bucket_ms=1_760_000_000_000,
        passed=True,
        notional_usd=10_000.0,
        rt_fee_bps=0.0,
        est_slippage_bps=0.0,
    )
    net_bps, details = _simulate_two_leg_horizon_outcome(
        rec,
        24.0,
        {
            "leg1_sign": -1.0,
            "leg2_sign": 1.0,
            "leg1_funding_apr_pct": 0.0,
            "leg2_funding_apr_pct": -100.0,
            "leg1_entry_px": 100.0,
            "leg1_exit_px": 100.0,
            "leg2_entry_px": 100.0,
            "leg2_exit_px": 100.0,
        },
    )
    # Long perp (leg2_sign=1) with -100% funding APR receives +100% APR * (24 / 8760) * 100 = +27.397 bps!
    assert details["realized_funding_bps"] == pytest.approx(100.0 * 100.0 / 8760.0 * 24.0, rel=1e-4)
    assert net_bps == pytest.approx(details["realized_funding_bps"], rel=1e-4)


def test_split_purges_late_publication_and_exact_boundary_at_requested_horizon() -> None:
    from hl_quant.hl_gate_counterfactual import SignalAuditRecord, _chronological_is_oos_split

    h = 3_600_000
    rows = [SignalAuditRecord("spot_perp", "X", "long", (500000+i)*h, True) for i in range(10)]
    rows[0].outcome_details[1.0] = {"evaluated_at_ms": rows[7].ts_ms}
    train, test = _chronological_is_oos_split(rows, 0.6, horizon_h=1)
    assert train == rows[1:5]
    assert test == rows[6:]
