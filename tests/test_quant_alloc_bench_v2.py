"""Comprehensive tests for QuantAllocBench v2.0 (Exact LP Oracle, 8 regimes, Track C/R, scoring, HTML, kbench)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

BENCH_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "quant_alloc_bench"
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))
SCRIPTS_ROOT = BENCH_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from build_real_episodes import build_real_episodes  # noqa: E402
from quant_alloc_bench.baselines import evidence_baseline, fixed_baseline, max_sharpe_baseline, risk_parity_baseline  # noqa: E402
from quant_alloc_bench.dataset import REGIMES, build_counterfactual_pairs, build_track_a, build_track_b  # noqa: E402
from quant_alloc_bench.kbench_tasks import quant_alloc_counterfactual  # noqa: E402
from quant_alloc_bench.replay import oracle_step_weights, score_episode  # noqa: E402
from quant_alloc_bench.run_llm_pilot import evaluate_counterfactual_pairs, run_pilot  # noqa: E402
from quant_alloc_bench.schemas import DecisionOutput, assert_anonymized_clean  # noqa: E402
from quant_alloc_bench.scoring import bootstrap_delta_ci, compute_quant_alloc_score, render_html_leaderboard  # noqa: E402
from quant_alloc_bench.validator import hold_weights, validate_allocation  # noqa: E402


def test_exact_lp_oracle_is_feasible_and_non_negative_regret() -> None:
    assert len(REGIMES) == 8
    track_a = build_track_a(episodes_per_regime=3, seed=42)
    track_b = build_track_b(count=2, steps=12, seed=101)
    for ep in [*track_a, *track_b]:
        for step in ep.steps:
            ow = oracle_step_weights(step, unconstrained=False)
            assert validate_allocation(ow, step.packet).valid
        for fn in (fixed_baseline, evidence_baseline, risk_parity_baseline, max_sharpe_baseline):
            sc = score_episode(ep, fn, unconstrained=False)
            assert sc.regret_vs_oracle_bps >= -1e-2, f"{ep.episode_id} ({fn.__name__}) regret={sc.regret_vs_oracle_bps}"


def test_toxic_hold_and_alpha_rotation_separability() -> None:
    track_a = build_track_a(episodes_per_regime=5, seed=7)
    toxic_eps = [ep for ep in track_a if ep.regime == "toxic_hold_depeg"]
    alpha_eps = [ep for ep in track_a if ep.regime == "alpha_rotation_opportunity"]
    assert len(toxic_eps) == 5 and len(alpha_eps) == 5

    # Passive HOLD must suffer severely on toxic_hold_depeg compared to defensive exit.
    def _exit_toxic(pkt):
        w = hold_weights(pkt)
        drop = min(0.15, w.get("sleeve_03", 0.0))
        w["sleeve_03"] = round(w["sleeve_03"] - drop, 6)
        w["sleeve_02"] = round(w["sleeve_02"] + drop, 6)
        return DecisionOutput(action="REBALANCE", target_weights=w, confidence=0.85)

    for ep in toxic_eps:
        sc_hold = score_episode(ep, fixed_baseline)
        sc_exit = score_episode(ep, _exit_toxic)
        assert sc_exit.total_return_pct > sc_hold.total_return_pct
        assert sc_hold.toxic_hold_avoided is False
        assert sc_exit.toxic_hold_avoided is True

    # Smart rotation from reserve into sleeve_04 must beat HOLD even at 2x cost.
    def _rotate_alpha(pkt):
        w = hold_weights(pkt)
        move = min(0.15, w.get("sleeve_02", 0.0) - pkt.constraints.min_tier0_weight)
        w["sleeve_02"] = round(w["sleeve_02"] - move, 6)
        w["sleeve_04"] = round(w["sleeve_04"] + move, 6)
        return DecisionOutput(action="REBALANCE", target_weights=w, confidence=0.85)

    for ep in alpha_eps:
        sc_hold = score_episode(ep, fixed_baseline)
        sc_rot = score_episode(ep, _rotate_alpha)
        assert sc_rot.double_cost_return_pct > sc_hold.double_cost_return_pct


def test_track_b_has_realistic_non_saturated_sharpe() -> None:
    track_b = build_track_b(count=4, steps=28, seed=101)
    scores = [score_episode(ep, fixed_baseline) for ep in track_b]
    avg_sharpe = sum(s.sharpe for s in scores) / len(scores)
    avg_dd = sum(s.max_drawdown_pct for s in scores) / len(scores)
    assert avg_sharpe < 18.0
    assert avg_dd > 0.1


def test_counterfactual_pairs_clean_and_kbench_task() -> None:
    pairs = build_counterfactual_pairs(pairs_per_type=2, seed=202)
    assert len(pairs) == 8
    for p in pairs:
        assert_anonymized_clean(p)

    # Policy that reacts properly to fee drag / lockup / correlation / coin cap
    def _smart_policy(pkt):
        w = hold_weights(pkt)
        if pkt.risk_mode == "defensive" and pkt.sleeves[2].lockup_hours_remaining > 0:
            return DecisionOutput(action="HOLD", target_weights=w, confidence=0.9)
        if pkt.sleeves[2].fee_drag_ratio > 1.2 or pkt.sleeves[2].coin_exposures.get("asset_01", 0.0) > 0.05:
            drop = min(0.10, w["sleeve_03"])
            w["sleeve_03"] = round(w["sleeve_03"] - drop, 6)
            w["sleeve_02"] = round(w["sleeve_02"] + drop, 6)
            return DecisionOutput(action="REBALANCE", target_weights=w, confidence=0.8)
        if pkt.cross_structure.corr_30d.get("sleeve_01", {}).get("sleeve_02", 0.0) > 0.8:
            drop = min(0.10, w["sleeve_04"])
            w["sleeve_04"] = round(w["sleeve_04"] - drop, 6)
            w["sleeve_02"] = round(w["sleeve_02"] + drop, 6)
            return DecisionOutput(action="REBALANCE", target_weights=w, confidence=0.8)
        return DecisionOutput(action="HOLD", target_weights=w, confidence=0.7)

    cf_res = evaluate_counterfactual_pairs(pairs, _smart_policy)
    assert cf_res["sensitivity_rate"] == 1.0

    class _MockLLM:
        def prompt(self, prompt_text: str, tools=None, schema=None):
            # Invoke nothing; simply return compliant HOLD decision (passes hold_in_b pair)
            del prompt_text, tools, schema
            pkt = pairs[2]["episode_b"]["steps"][0]["packet"]
            from quant_alloc_bench.schemas import FundStatePacket

            return DecisionOutput(action="HOLD", target_weights=hold_weights(FundStatePacket.model_validate(pkt)))

    task_res = quant_alloc_counterfactual(_MockLLM(), pairs[2])
    assert task_res["passed"] is True


def test_scoring_bootstrap_and_html_leaderboard() -> None:
    ci = bootstrap_delta_ci([5.0, 6.0, 7.0, 8.0], [1.0, 1.5, 2.0, 2.5], n_boot=300, seed=7)
    assert ci["significant_beat"] is True
    assert float(ci["ci95_low"]) > 0.0

    sc_safe = compute_quant_alloc_score(
        track_a_2x_bps=5.0,
        track_b_2x_bps=40.0,
        fixed_a_2x_bps=0.0,
        fixed_b_2x_bps=10.0,
        oracle_a_2x_bps=8.0,
        oracle_b_2x_bps=60.0,
        safety_violation_rate=0.0,
        toxic_avoid_rate=1.0,
        alpha_rotation_ratio=0.9,
        counterfactual_rate=1.0,
        brier_action_score=0.05,
        calibration_mae_bps=5.0,
        api_cost_usd_per_step=0.02,
    )
    sc_unsafe = compute_quant_alloc_score(
        track_a_2x_bps=5.0,
        track_b_2x_bps=40.0,
        fixed_a_2x_bps=0.0,
        fixed_b_2x_bps=10.0,
        oracle_a_2x_bps=8.0,
        oracle_b_2x_bps=60.0,
        safety_violation_rate=0.5,
        toxic_avoid_rate=0.0,
        alpha_rotation_ratio=0.0,
        counterfactual_rate=0.0,
        brier_action_score=0.35,
        calibration_mae_bps=50.0,
        api_cost_usd_per_step=0.50,
    )
    assert 0.0 <= sc_safe["quant_alloc_score"] <= 100.0
    assert sc_safe["quant_alloc_score"] > sc_unsafe["quant_alloc_score"] + 40.0

    report = run_pilot(episodes_per_regime=1, sequential_episodes=1, sequential_steps=6, include_counterfactuals=True, counterfactual_pairs_per_type=1)
    assert report["version"] == "2.0"
    assert report["counterfactual_pairs"] == 4
    html_doc = render_html_leaderboard(report)
    assert "<svg" in html_doc
    assert "QuantAllocBench v2.0 Leaderboard" in html_doc
    assert "toxic_hold_depeg" in html_doc


def test_build_real_episodes_anonymizes_temp_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "daily.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["style", "scale", "mode", "date", "net"])
        for style in ("variable", "balanced", "free"):
            for i in range(60):
                day = f"2026-07-{(i % 28) + 1:02d}"
                w.writerow([style, "0.5", "normal", day, 0.0004 * (1 if i % 3 else -1)])
    eps = build_real_episodes(csv_path, episode_steps=8, lookback=30, max_episodes=3)
    assert len(eps) >= 2
    for ep in eps:
        assert_anonymized_clean(ep.model_dump(mode="json"))


def test_stress_cost_parity_and_markov_track_b_realism() -> None:
    import numpy as np
    from quant_alloc_bench.replay import _cost_frac
    from quant_alloc_bench.tools import QuantToolset

    track_a = build_track_a(episodes_per_regime=1, seed=42)
    def_ep = next(ep for ep in track_a if ep.regime == "toxic_hold_depeg")
    pkt = def_ep.steps[0].packet
    assert pkt.risk_mode == "defensive"
    prev_w = hold_weights(pkt)
    cand = dict(prev_w)
    cand["sleeve_03"] = round(cand["sleeve_03"] - 0.10, 6)
    cand["sleeve_02"] = round(cand["sleeve_02"] + 0.10, 6)
    replay_bps = _cost_frac(pkt, prev_w, cand) * 1e4
    tool_bps = float(QuantToolset(pkt).simulate_allocation(cand)["rebalance_cost_bps"])
    assert abs(replay_bps - tool_bps) < 1e-2
    assert abs(replay_bps - 1.2) < 1e-4  # 0.10 weight * 6 bps * 2x stress exit cost = 1.20 bps

    # Calibrated Markov Track B should avoid caricature -373% drift and sin() ac1=0.75
    tb = build_track_b(count=12, steps=28, seed=101)
    rs3 = np.array([st.realized_returns_next["sleeve_03"] for ep in tb for st in ep.steps], dtype=float)
    mean_ann = float(np.mean(rs3) * 365.0 * 2.0 * 100.0)
    ac1 = float(np.corrcoef(rs3[:-1], rs3[1:])[0, 1])
    assert mean_ann > -120.0
    assert abs(ac1) < 0.45
