"""Dual-purpose AI Arena and QuantAllocBench deterministic offline engine."""

from hl_quant.autopilot.ai_council.baselines import (
    evidence_baseline,
    fixed_baseline,
    max_sharpe_baseline,
    risk_parity_baseline,
)
from hl_quant.autopilot.ai_council.champion import (
    ChampionSelectionResult,
    select_arena_champion,
)
from hl_quant.autopilot.ai_council.episodes import (
    REGIMES,
    build_diagnostic_episodes,
    build_sequential_episodes,
    load_recorded_anonymized_packets,
)
from hl_quant.autopilot.ai_council.packet import (
    PACKET_VERSION,
    CrossSleeveStructure,
    FundStatePacket,
    RiskConstraintsPacket,
    SleeveMetricsWindow,
    SleeveStateRow,
    anonymize_packet,
    assert_anonymized_clean,
    build_fund_state_packet,
    compute_packet_hash,
    record_episode_snapshot,
)
from hl_quant.autopilot.ai_council.replay import (
    Episode,
    EpisodeStep,
    ReplayScore,
    oracle_step_weights,
    score_sequential,
    score_single_step,
)
from hl_quant.autopilot.ai_council.tools import STRESS_SCENARIOS, QuantToolset
from hl_quant.autopilot.ai_council.validator import (
    DecisionOutput,
    ValidationResult,
    hold_weights,
    validate_allocation,
)

__all__ = [
    "ChampionSelectionResult",
    "CrossSleeveStructure",
    "DecisionOutput",
    "Episode",
    "EpisodeStep",
    "FundStatePacket",
    "PACKET_VERSION",
    "QuantToolset",
    "REGIMES",
    "ReplayScore",
    "RiskConstraintsPacket",
    "STRESS_SCENARIOS",
    "SleeveMetricsWindow",
    "SleeveStateRow",
    "ValidationResult",
    "anonymize_packet",
    "assert_anonymized_clean",
    "build_diagnostic_episodes",
    "build_fund_state_packet",
    "build_sequential_episodes",
    "compute_packet_hash",
    "evidence_baseline",
    "fixed_baseline",
    "hold_weights",
    "load_recorded_anonymized_packets",
    "max_sharpe_baseline",
    "oracle_step_weights",
    "record_episode_snapshot",
    "risk_parity_baseline",
    "score_sequential",
    "score_single_step",
    "select_arena_champion",
    "validate_allocation",
]
