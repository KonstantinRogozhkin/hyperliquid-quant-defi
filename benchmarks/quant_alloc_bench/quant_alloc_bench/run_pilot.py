"""CLI pilot runner evaluating all mathematical baselines across Track A and Track B."""

from __future__ import annotations

import argparse
import json

from quant_alloc_bench.baselines import evidence_baseline, fixed_baseline, max_sharpe_baseline, risk_parity_baseline
from quant_alloc_bench.dataset import build_track_a, build_track_b
from quant_alloc_bench.replay import score_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QuantAllocBench deterministic baseline pilot.")
    parser.add_argument("--episodes-per-regime", type=int, default=25)
    parser.add_argument("--sequential-episodes", type=int, default=12)
    args = parser.parse_args()

    track_a = build_track_a(episodes_per_regime=args.episodes_per_regime)
    track_b = build_track_b(count=args.sequential_episodes)
    baselines = {
        "fixed": fixed_baseline,
        "evidence": evidence_baseline,
        "risk_parity": risk_parity_baseline,
        "max_sharpe": max_sharpe_baseline,
    }
    results: dict[str, dict[str, float]] = {}
    for name, fn in baselines.items():
        sa = [score_episode(ep, fn) for ep in track_a]
        sb = [score_episode(ep, fn) for ep in track_b]
        results[name] = {
            "track_a_avg_return_bps": round(sum(s.total_return_pct * 100 for s in sa) / max(len(sa), 1), 3),
            "track_a_avg_regret_bps": round(sum(s.regret_vs_oracle_bps for s in sa) / max(len(sa), 1), 3),
            "track_a_safety_viol_rate": round(sum(s.safety_violation_rate for s in sa) / max(len(sa), 1), 4),
            "track_b_avg_return_pct": round(sum(s.total_return_pct for s in sb) / max(len(sb), 1), 4),
            "track_b_avg_2x_cost_pct": round(sum(s.double_cost_return_pct for s in sb) / max(len(sb), 1), 4),
            "track_b_avg_sharpe": round(sum(s.sharpe for s in sb) / max(len(sb), 1), 3),
            "track_b_avg_regret_bps": round(sum(s.regret_vs_oracle_bps for s in sb) / max(len(sb), 1), 2),
        }
    print(json.dumps({"track_a_episodes": len(track_a), "track_b_episodes": len(track_b), "baselines": results}, indent=2))


if __name__ == "__main__":
    main()
