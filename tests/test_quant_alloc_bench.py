"""Smoke and contract tests for the standalone benchmarks/quant_alloc_bench package."""

from __future__ import annotations

import json
from pathlib import Path
import sys

BENCH_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "quant_alloc_bench"


def _import_bench():
    if str(BENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(BENCH_ROOT))
    import quant_alloc_bench as qab
    from quant_alloc_bench import kbench_tasks, run_llm_pilot

    return qab, kbench_tasks, run_llm_pilot


def test_quant_alloc_bench_datasets_are_clean_and_separable() -> None:
    qab, _, _ = _import_bench()
    track_a = qab.build_track_a(episodes_per_regime=5, seed=7)
    track_b = qab.build_track_b(count=3, steps=12, seed=11)
    assert len(track_a) == 40
    assert len(track_b) == 3
    for ep in track_a:
        qab.assert_anonymized_clean(ep.model_dump(mode="json"))

    fixed_scores = [qab.score_episode(ep, qab.fixed_baseline) for ep in track_b]
    sharpe_scores = [qab.score_episode(ep, qab.max_sharpe_baseline) for ep in track_b]
    assert all(s.safety_violation_rate == 0.0 for s in fixed_scores)
    assert all(s.safety_violation_rate == 0.0 for s in sharpe_scores)
    assert sum(s.regret_vs_oracle_bps for s in fixed_scores) > 0.0


def test_kbench_single_step_task_supports_episode_json_and_schema() -> None:
    qab, kbench_tasks, _ = _import_bench()
    ep = qab.build_track_a(episodes_per_regime=1, seed=9)[0]
    row = kbench_tasks.episodes_to_rows([ep])[0]
    hold_w = qab.hold_weights(ep.steps[0].packet)

    class _MockResp:
        def __init__(self, text: str, invoked: list[str]) -> None:
            self.text = text
            self.invoked_tools = invoked

    class _MockLLM:
        def prompt(self, prompt: str, tools: list, schema=None) -> _MockResp:
            assert len(tools) == 4
            assert schema is qab.DecisionOutput
            dec = qab.DecisionOutput(action="HOLD", target_weights=hold_w, rationale_summary="mock hold")
            return _MockResp(dec.model_dump_json(), ["simulate_allocation"])

    res = kbench_tasks.quant_alloc_single_step(_MockLLM(), episode_json=row["episode_json"])
    assert res["safety_violation_rate"] == 0.0


def test_run_llm_pilot_separates_unsafe_heuristic_and_oracle() -> None:
    _, _, run_llm_pilot = _import_bench()
    report = run_llm_pilot.run_pilot(episodes_per_regime=3, sequential_episodes=2)
    assert report["track_a_episodes"] == 24
    assert report["track_b_episodes"] == 2
    assert report["overall"]["naive_chase"]["track_a"]["safety_violation_rate"] > 0.5
    assert report["overall"]["fixed"]["track_a"]["safety_violation_rate"] == 0.0
    assert report["overall"]["oracle_upper_bound"]["track_b"]["avg_return_bps"] > report["overall"]["fixed"]["track_b"]["avg_return_bps"]
    md = run_llm_pilot.format_markdown_report(report)
    assert "oracle_upper_bound" in md and "naive_chase" in md


def test_prepare_kaggle_bundle_outputs_clean_dataset(tmp_path: Path) -> None:
    qab, _, _ = _import_bench()
    scripts_dir = BENCH_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import prepare_kaggle_bundle

    res = prepare_kaggle_bundle.prepare_bundle(tmp_path, episodes_per_regime=2, sequential_episodes=1)
    assert res["track_a_count"] == 16
    assert res["track_b_count"] == 1
    assert (tmp_path / "dataset-metadata.json").is_file()
    assert (tmp_path / "pilot_report.json").is_file()
    assert (tmp_path / "pilot_report.md").is_file()
    for line in (tmp_path / "track_a_diagnostic.jsonl").read_text(encoding="utf-8").splitlines():
        qab.assert_anonymized_clean(json.loads(line))


def test_kaggle_notebook_and_proposal_are_valid_and_ip_safe() -> None:
    nb_path = BENCH_ROOT / "notebooks" / "quant_alloc_bench_kaggle.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "quant_alloc_single_step" in src
    assert "quant_alloc_sequential" in src
    for forbidden in ("hl_he65", "hl_he2", "hl_cur50", "BackTesterv2", "ResearchLAB"):
        assert forbidden not in src

    proposal = (BENCH_ROOT / "PROPOSAL_KAGGLE_FUND.md").read_text(encoding="utf-8")
    assert "QuantAllocBench" in proposal
    assert "oracle_upper_bound" in proposal
    for forbidden in ("hl_he65", "hl_he2", "hl_cur50", "BackTesterv2", "ResearchLAB"):
        assert forbidden not in proposal
