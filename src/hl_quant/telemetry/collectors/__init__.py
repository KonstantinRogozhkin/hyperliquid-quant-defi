"""Declarative, ordered collector pipeline for ``hl_quant.metrics.render_prometheus_metrics``.

Each collector is ``collect_<domain>(b: _PromBuilder, ctx: MetricsContext) -> None``. The order of
:data:`PROMETHEUS_PIPELINE` is part of the exposition contract: ``_PromBuilder`` renders metric
families in first-emission order, and later collectors read state written by earlier ones
(see :class:`hl_quant.telemetry.core.MetricsContext`). It is frozen byte-for-byte by
``tests/invariants/test_metrics_golden.py``. The trailing Architecture v2, Silent-Degradation SLO
and live-health sections are invoked by ``render_prometheus_metrics`` itself.
"""

from __future__ import annotations

from collections.abc import Callable

from hl_quant.telemetry.collectors import (
    autopilot,
    carry,
    desk,
    diagnostics,
    execution,
    leaderboard,
    metamodel,
    mm,
    onchain,
    strategies,
    testnet,
    worker,
)
from hl_quant.telemetry.core import MetricsContext, _PromBuilder

Collector = Callable[[_PromBuilder, MetricsContext], None]

PROMETHEUS_PIPELINE: tuple[Collector, ...] = (
    worker.collect_build_info,
    worker.collect_worker_scheduler,  # 1
    worker.collect_artifact_freshness,  # 2
    testnet.collect_testnet_attribution,  # 3
    testnet.collect_testnet_risk,  # 3b
    carry.collect_hip3,  # 4
    carry.collect_cross_dex_and_scans,  # 5
    metamodel.collect_metamodel_paper,  # 6
    onchain.collect_onchain_hlp_boros_hyperevm,  # 7
    mm.collect_mm_calibration,  # 8
    carry.collect_spot_perp,  # 9a
    autopilot.collect_autopilot,  # 9b
    leaderboard.collect_leaderboard,  # 10
    leaderboard.collect_settlement_study,
    leaderboard.collect_sleeve_live_aprs,
    autopilot.collect_autopilot_strategy_row,
    strategies.collect_spot_perp_strategy_row,
    strategies.collect_cross_dex_strategy_row,
    strategies.collect_hip3_strategy_row,
    strategies.collect_cex_dex_strategy_row,
    strategies.collect_stat_arb_strategy_row,
    metamodel.collect_metamodel_strategy_row,
    testnet.collect_testnet_strategy_row,
    mm.collect_mm_paper_queue_strategy_row,
    strategies.collect_extra_strategy_rows,
    strategies.collect_hlp_benchmark_row,
    desk.collect_nav_guards,
    desk.collect_payback,
    desk.collect_desk_totals,
    diagnostics.collect_strategy_funnel,  # 13a
    autopilot.collect_autopilot_attribution,  # 13b
    mm.collect_mm_decomposition,  # 13c
    diagnostics.collect_sleeve_stats,  # 13d
    autopilot.collect_crisis_cta_row,
    diagnostics.collect_micro_alpha,
    diagnostics.collect_hlp_hedge_and_yield_stack,
    execution.collect_execution_funnel,  # 13e
    diagnostics.collect_doctor_and_capital_efficiency,  # 13f
    mm.collect_mm_diagnostics,
    autopilot.collect_autopilot_churn,
    autopilot.collect_autopilot_trial,
    autopilot.collect_fund_portfolios,
    diagnostics.collect_residual_delta_and_gate_pass,
)



