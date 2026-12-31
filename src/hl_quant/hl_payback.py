"""Capital & Payback («Окупаемость и капитал») telemetry and scenario forecasting.

Computes transparent, dollar-denominated breakeven distance, real-time net carry velocity,
round-trip fee recovery progress, 30d/90d 3-scenario equity fan trajectories, deal-level
payback anatomy, and a Churn-vs-Carry / thin-book outlier detector across all desk engines.

This module is the public entrypoint and a re-export facade. The report lives in ``hl_quant.analytics.payback``
(see its docstring for the parts); the reserve helpers of the paper books, which used to live here, are in
``hl_quant.autopilot.reserve_yield`` (the live rate and the reserve guard), ``hl_quant.portfolio.reserve_sweep`` (the
accrual) and ``hl_quant.portfolio.carry_forecast``. New code imports them from there.

``analytics`` may not import the Autopilot or the diagnostics (they import it), so ``build_payback_payload`` hands the
report its readers from those packages. They are imported only when the report calls them: nearly every scheduler job
loads this module for the reserve rate alone.

Note: ``monkeypatch.setattr`` on a name re-exported below changes what callers that look it up here see, not what the
implementation modules call; patch the owning module for that.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.analytics.payback.closed_deals import (
    _build_closed_deals_analytics as _build_closed_deals_analytics,
)
from hl_quant.analytics.payback.digest import (
    format_payback_telegram_digest as format_payback_telegram_digest,
)
from hl_quant.analytics.payback.go_live_gate import (
    _build_go_live_gate as _build_go_live_gate,
)
from hl_quant.analytics.payback.history import (
    _build_forecast_fan as _build_forecast_fan,
    _build_testnet_usd_history as _build_testnet_usd_history,
    _build_usd_history_from_ticks as _build_usd_history_from_ticks,
    _testnet_open_lot_stats as _testnet_open_lot_stats,
    _ticks_max_drawdown_pct as _ticks_max_drawdown_pct,
)
from hl_quant.analytics.payback.model import PaybackReaders
from hl_quant.analytics.payback.payload import (
    _build_boros_locks as _build_boros_locks,
    assemble_payback_payload,
)
from hl_quant.analytics.payback.rows import (
    EXPERIMENTAL_STRATEGY_IDS as EXPERIMENTAL_STRATEGY_IDS,
    SANDBOX_PAPER_STRATEGY_IDS as SANDBOX_PAPER_STRATEGY_IDS,
    _deal_payback_pct as _deal_payback_pct,
    _extract_positions_list as _extract_positions_list,
    _finalize_strategy_row as _finalize_strategy_row,
    _fmt_cap_tag as _fmt_cap_tag,
    _fmt_signed_usd as _fmt_signed_usd,
    _live_hours_held as _live_hours_held,
    estimate_concave_impact_bps as estimate_concave_impact_bps,
    format_spot_leg_label as format_spot_leg_label,
)
from hl_quant.autopilot.reserve_yield import (
    _CROSS_CHAIN_TIER0_POOL_KEYS as _CROSS_CHAIN_TIER0_POOL_KEYS,
    _HYPEREVM_TIER0_POOL_KEYS as _HYPEREVM_TIER0_POOL_KEYS,
    accrue_idle_cash_reserve_yield as accrue_idle_cash_reserve_yield,
    compute_tier0_lending_apr_from_snapshots as compute_tier0_lending_apr_from_snapshots,
    reserve_yield_blocked as reserve_yield_blocked,
    resolve_live_reserve_benchmark_apr as resolve_live_reserve_benchmark_apr,
)
from hl_quant.common.num import lenient_float as _sf  # noqa: F401 - the old private name
from hl_quant.portfolio.carry_forecast import (
    compute_carry_net_roe_apr as compute_carry_net_roe_apr,
)
from hl_quant.portfolio.reserve_sweep import (
    apply_idle_cash_reserve_sweep_to_state as apply_idle_cash_reserve_sweep_to_state,
)


def _local_funding_apr(data_root: Path) -> dict[str, float]:
    from hl_quant.autopilot.market_data import _load_local_funding_apr_map

    return _load_local_funding_apr_map(data_root)


def _tick_market(data_root: Path, now_ms: int) -> dict[str, Any] | None:
    from hl_quant.autopilot.portfolios.runner import read_tick_snapshot

    snapshot = read_tick_snapshot(data_root, now_ms=now_ms)
    return snapshot[1] if snapshot else None


def _yield_stack_exit_cost_bps() -> float:
    from hl_quant.autopilot.config import AutopilotConfig

    return AutopilotConfig().yield_stack_rebalance_cost_bps


def _is_allocatable_yield_stack_row(row: dict[str, Any]) -> bool:
    from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

    return is_allocatable_yield_stack_strategy(row)


def _live_reconciliation_bridge(data_root: Path) -> dict[str, Any]:
    from hl_quant.hl_diagnostics_doctor import build_live_reconciliation_bridge_payload

    return build_live_reconciliation_bridge_payload(data_root, window="7d")


def build_payback_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build complete Capital & Payback payload for ``GET /api/v1/payback`` and ``overview.payback``."""
    # Imported lazily: the dashboard stack (tear sheet, MM model) is only needed by the API payload,
    # not by the scheduler jobs that import this module for the reserve-benchmark APR.
    from hl_quant.hl_portfolio_dashboard import collect_dashboard_payload, normalize_autopilot_state

    now = now_utc or datetime.now(tz=timezone.utc)
    readers = PaybackReaders(
        normalize_fund_state=normalize_autopilot_state,
        tier0_apr_pct=lambda root: resolve_live_reserve_benchmark_apr(root)[0],
        local_funding_apr=_local_funding_apr,
        tick_market=_tick_market,
        yield_stack_exit_cost_bps=_yield_stack_exit_cost_bps,
        is_allocatable_yield_stack_row=_is_allocatable_yield_stack_row,
        live_reconciliation_bridge=_live_reconciliation_bridge,
    )
    ov = overview if overview is not None else collect_dashboard_payload(data_root)
    return assemble_payback_payload(data_root, ov, now=now, readers=readers)
