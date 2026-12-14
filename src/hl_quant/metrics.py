"""Zero-dependency Prometheus text exposition exporter for ``hl-backend``.

Converts the live atomic telemetry artifacts under ``/app/data/paper`` (plus unified
``hl_analytics_risk`` leaderboard / risk outputs) into valid Prometheus
``text/plain; version=0.0.4`` gauges and counters so Prometheus or VictoriaMetrics can
scrape ``GET /api/v1/metrics`` (or internal ``GET /metrics``) and power institutional
Grafana dashboards and critical alerting rules.

This module is the stable public entrypoint. The implementation lives in the read-only
``hl_quant.telemetry`` package: ``core`` (``_PromBuilder``, formatting/parsing helpers,
``MetricsContext``), ``v2_summary`` and the domain ``collectors`` run in the declared order of
``PROMETHEUS_PIPELINE`` (output order is part of the contract, frozen by
``tests/invariants/test_metrics_golden.py``). Legacy module-level helper names are re-exported
below for backward compatibility.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state
from hl_quant.telemetry.collectors import PROMETHEUS_PIPELINE
from hl_quant.telemetry.collectors.leaderboard import _compute_boros_live_apr_and_utilization
from hl_quant.telemetry.collectors.live_health import (
    AUTOPILOT_WATCH_METRIC_FAMILIES,
    _emit_live_health_and_rl_metrics,
    emit_autopilot_watch_metrics,
)
from hl_quant.telemetry.collectors.metamodel import _metamodel_position_gross
from hl_quant.telemetry.collectors.slo import (
    _accumulate_alo_counts_from_doc,
    _collect_signal_to_ack_from_doc,
    _emit_silent_degradation_slo_metrics,
    _extract_shortfall_from_attribution,
)
from hl_quant.telemetry.collectors.strategies import _emit_strategy_row
from hl_quant.telemetry.collectors.worker import collect_artifact_freshness, collect_worker_scheduler
from hl_quant.telemetry.collectors.v2 import (
    _compute_order_ledger_dir_size_mb,
    _emit_realtime_v2_metrics,
    _emit_v2_architecture_metrics,
)
from hl_quant.telemetry.core import (
    PROMETHEUS_CONTENT_TYPE,
    MetricsContext,
    _escape_label,
    _first_num,
    _fmt_labels,
    _fmt_value,
    _int_opt,
    _num,
    _obs_ms,
    _parse_utc_timestamp,
    _percentile_sorted,
    _PromBuilder,
    _read_optional_json,
    _read_optional_jsonl_tail,
)
from hl_quant.telemetry.v2_summary import V2_ARCHITECTURE_ARTIFACT_PATHS, read_v2_architecture_summary

__all__ = [
    "AUTOPILOT_WATCH_METRIC_FAMILIES",
    "PROMETHEUS_CONTENT_TYPE",
    "V2_ARCHITECTURE_ARTIFACT_PATHS",
    "build_openmetrics_text",
    "read_v2_architecture_summary",
    "render_prometheus_metrics",
    "render_realtime_v2_metrics",
    "render_worker_health_metrics",
    # Backward-compatible re-exports of the former module-level helpers.
    "MetricsContext",
    "PROMETHEUS_PIPELINE",
    "normalize_autopilot_state",
    "_PromBuilder",
    "_accumulate_alo_counts_from_doc",
    "_collect_signal_to_ack_from_doc",
    "_compute_boros_live_apr_and_utilization",
    "_compute_order_ledger_dir_size_mb",
    "_emit_live_health_and_rl_metrics",
    "_emit_realtime_v2_metrics",
    "_emit_silent_degradation_slo_metrics",
    "_emit_strategy_row",
    "_emit_v2_architecture_metrics",
    "_escape_label",
    "_extract_shortfall_from_attribution",
    "_first_num",
    "_fmt_labels",
    "_fmt_value",
    "_int_opt",
    "_metamodel_position_gross",
    "_num",
    "_obs_ms",
    "_parse_utc_timestamp",
    "_percentile_sorted",
    "_read_optional_json",
    "_read_optional_jsonl_tail",
]


def render_realtime_v2_metrics(
    v2_architecture: dict[str, Any] | None,
    *,
    data_root: Path | str | None = None,
    api_http_metrics: dict[str, Any] | None = None,
) -> str:
    """Render fast realtime Architecture v2, ledger directory footprint, and API HTTP Prometheus metrics.

    Designed for split-cache concatenation with ``render_prometheus_metrics(..., include_v2_architecture=False)``
    with zero duplicate ``# HELP`` / ``# TYPE`` families.
    """
    resolved_v2 = v2_architecture
    if resolved_v2 is None and data_root is not None:
        resolved_v2 = read_v2_architecture_summary(Path(data_root))
    b = _PromBuilder()
    _emit_realtime_v2_metrics(
        b,
        resolved_v2,
        data_root=data_root,
        api_http_metrics=api_http_metrics,
    )
    return b.render()


def render_worker_health_metrics(
    worker_status: dict[str, Any] | None,
    artifact_freshness: dict[str, Any] | None,
    *,
    data_root: Path | str | None = None,
    now_utc: datetime | None = None,
) -> str:
    """Render the worker-owned families that move between job runs.

    These are the heartbeat/job and artifact-age families (pipeline collectors 1-2) and, with
    ``data_root``, the paper fund risk-watch gauges (``AUTOPILOT_WATCH_METRIC_FAMILIES``).
    ``/metrics`` caches the expensive full render across worker heartbeats and overlays this
    block on every scrape, so ``hl_worker_up`` and these gauges never lag the worker.
    """
    b = _PromBuilder()
    ctx = MetricsContext(
        overview={"worker_status": worker_status, "artifact_freshness": artifact_freshness},
        analytics=None,
        diagnostics=None,
        data_root=None,
        now=now_utc or datetime.now(tz=timezone.utc),
    )
    collect_worker_scheduler(b, ctx)
    collect_artifact_freshness(b, ctx)
    if data_root is not None:
        emit_autopilot_watch_metrics(b, Path(data_root), now_utc=ctx.now)
    return b.render()


def render_prometheus_metrics(
    overview: dict[str, Any],
    *,
    analytics: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    v2_architecture: dict[str, Any] | None = None,
    data_root: Path | str | None = None,
    now_utc: datetime | None = None,
    include_v2_architecture: bool = True,
    api_http_metrics: dict[str, Any] | None = None,
) -> str:
    """Render full ``/api/v1/overview`` (+ optional ``/api/v1/analytics`` & diagnostics) as Prometheus exposition text."""
    now = now_utc or datetime.now(tz=timezone.utc)
    b = _PromBuilder()
    ctx = MetricsContext(
        overview=overview,
        analytics=analytics,
        diagnostics=diagnostics,
        data_root=data_root,
        now=now,
    )
    # 1-13. Domain collectors in the original emission order (see PROMETHEUS_PIPELINE).
    for collect in PROMETHEUS_PIPELINE:
        collect(b, ctx)
    diag = ctx.diag

    # 14. Architecture v2.1/v2.2 Read-Only JSON Telemetry Gauges (strictly :ro safe, zero sqlite3)
    resolved_v2: dict[str, Any] | None = None
    if include_v2_architecture:
        if isinstance(v2_architecture, dict):
            resolved_v2 = v2_architecture
        elif isinstance(overview.get("v2_architecture"), dict):
            resolved_v2 = overview["v2_architecture"]
        elif data_root is not None:
            resolved_v2 = read_v2_architecture_summary(Path(data_root), now_utc=now)
        _emit_realtime_v2_metrics(
            b,
            resolved_v2,
            data_root=data_root,
            api_http_metrics=api_http_metrics,
        )

    # 15. Silent-Degradation SLO Gauges (always emitted with safe finite defaults)
    _emit_silent_degradation_slo_metrics(
        b,
        overview=overview,
        diagnostics=diag,
        v2_architecture=resolved_v2,
        data_root=data_root,
    )

    # 16. RL Ensemble, MM Fresh Calibration, Autopilot Idle Capital & OrderLedger Size Gauges (read-only safe)
    _emit_live_health_and_rl_metrics(b, data_root=data_root, now_utc=now)

    return b.render()


def build_openmetrics_text(
    data_root: Path | str | None = None,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    v2_architecture: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
    include_v2_architecture: bool = True,
    api_http_metrics: dict[str, Any] | None = None,
) -> str:
    """Convenience OpenMetrics text entrypoint delegating to :func:`render_prometheus_metrics`."""
    return render_prometheus_metrics(
        overview if isinstance(overview, dict) else {},
        analytics=analytics,
        diagnostics=diagnostics,
        v2_architecture=v2_architecture,
        data_root=data_root,
        now_utc=now_utc,
        include_v2_architecture=include_v2_architecture,
        api_http_metrics=api_http_metrics,
    )
