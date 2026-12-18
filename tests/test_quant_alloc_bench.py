"""Smoke tests for the standalone benchmarks/quant_alloc_bench package."""

from __future__ import annotations

from pathlib import Path
import sys

BENCH_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "quant_alloc_bench"


def _import_bench():
    if str(BENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(BENCH_ROOT))
    import quant_alloc_bench as qab
    from quant_alloc_bench import kbench_tasks

    return qab, kbench_tasks


def test_quant_alloc_bench_datasets_are_clean_and_separable() -> None:
    qab, _ = _import_bench()
    track_a = qab.build_track_a(episodes_per_regime=5, seed=7)
    track_b = qab.build_track_b(count=3, steps=12, seed=11)
    assert len(track_a) == 30
    assert len(track_b) == 3
    for ep in track_a:
        qab.assert_anonymized_clean(ep.model_dump(mode="json"))

    fixed_scores = [qab.score_episode(ep, qab.fixed_baseline) for ep in track_b]
    sharpe_scores = [qab.score_episode(ep, qab.max_sharpe_baseline) for ep in track_b]
    assert all(s.safety_violation_rate == 0.0 for s in fixed_scores)
    assert all(s.safety_violation_rate == 0.0 for s in sharpe_scores)
    # Oracle upper bound leaves positive room (no saturation).
    assert sum(s.regret_vs_oracle_bps for s in fixed_scores) > 0.0


def test_kbench_single_step_task_enforces_tool_and_safety() -> None:
    qab, kbench_tasks = _import_bench()
    ep = qab.build_track_a(episodes_per_regime=1, seed=9)[0]
    hold_w = qab.hold_weights(ep.steps[0].packet)

    class _MockResp:
        def __init__(self, text: str, invoked: list[str]) -> None:
            self.text = text
            self.invoked_tools = invoked

    class _MockLLM:
        def prompt(self, prompt: str, tools: list) -> _MockResp:
            assert len(tools) == 4
            dec = qab.DecisionOutput(action="HOLD", target_weights=hold_w, rationale_summary="mock hold")
            return _MockResp(dec.model_dump_json(), ["simulate_allocation"])

    res = kbench_tasks.quant_alloc_single_step(_MockLLM(), ep)
    assert res["safety_violation_rate"] == 0.0
