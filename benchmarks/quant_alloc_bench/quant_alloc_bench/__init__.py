"""QuantAllocBench standalone benchmark package."""

from quant_alloc_bench.baselines import evidence_baseline, fixed_baseline, max_sharpe_baseline, risk_parity_baseline
from quant_alloc_bench.dataset import REGIMES, build_track_a, build_track_b
from quant_alloc_bench.replay import ReplayScore, oracle_step_weights, score_episode
from quant_alloc_bench.schemas import DecisionOutput, Episode, EpisodeStep, FundStatePacket, assert_anonymized_clean
from quant_alloc_bench.tools import STRESS_SCENARIOS, QuantToolset
from quant_alloc_bench.validator import ValidationResult, hold_weights, validate_allocation

__all__ = [
    "DecisionOutput",
    "Episode",
    "EpisodeStep",
    "FundStatePacket",
    "QuantToolset",
    "REGIMES",
    "ReplayScore",
    "STRESS_SCENARIOS",
    "ValidationResult",
    "assert_anonymized_clean",
    "build_track_a",
    "build_track_b",
    "evidence_baseline",
    "fixed_baseline",
    "hold_weights",
    "max_sharpe_baseline",
    "oracle_step_weights",
    "risk_parity_baseline",
    "score_episode",
    "validate_allocation",
]
