"""Architecture v2 gauges, ``hl_order_ledger/`` disk footprint and API HTTP metrics (realtime split-cache)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.telemetry.core import _num, _PromBuilder


def _emit_v2_architecture_metrics(b: _PromBuilder, v2_arch: dict[str, Any] | None) -> None:
    """Emit additive Architecture v2.1/v2.2 OpenMetrics gauges with safe finite defaults."""
    arch = v2_arch if isinstance(v2_arch, dict) else {}
    ledger = arch.get("order_ledger") if isinstance(arch.get("order_ledger"), dict) else {}
    md = arch.get("market_data_bus") if isinstance(arch.get("market_data_bus"), dict) else {}
    up = arch.get("unified_portfolio") if isinstance(arch.get("unified_portfolio"), dict) else {}
    tr = up.get("treasury") if isinstance(up.get("treasury"), dict) else {}
    sh = arch.get("shadow_runner") if isinstance(arch.get("shadow_runner"), dict) else {}

    open_orders = _num(ledger.get("open_orders_count"))
    total_events = _num(ledger.get("total_events"))
    recon_ok = 1.0 if (ledger.get("last_reconciliation_ok") is True and ledger.get("present", True) is not False) else 0.0

    ws_connected = 1.0 if (bool(md.get("ws_connected", False)) and md.get("present", True) is not False) else 0.0
    stale_coins = _num(md.get("stale_coins_count"))
    if stale_coins is None and isinstance(md.get("stale_coins"), list):
        stale_coins = float(len(md["stale_coins"]))
    dropped_msgs = _num(md.get("dropped_messages"))

    netting_eff = _num(up.get("pretrade_netting_efficiency_pct"))
    unswept_pct = _num(tr.get("unswept_cash_pct"))
    if unswept_pct is None:
        unswept_pct = _num(up.get("unswept_cash_pct"))
    hlp_weight = _num(tr.get("hlp_weight"))
    if hlp_weight is None:
        hlp_weight = _num(up.get("hlp_weight"))

    cand_cnt = _num(sh.get("candidates_count"))
    approved_cnt = _num(sh.get("approved_count"))

    b.emit(
        "hl_v2_order_ledger_open_orders",
        open_orders if open_orders is not None else 0.0,
        help_text="Architecture v2.1 OrderLedger currently open non-terminal orders",
    )
    b.emit(
        "hl_v2_order_ledger_total_events",
        total_events if total_events is not None else 0.0,
        help_text="Architecture v2.1 OrderLedger total persisted append-only events",
    )
    b.emit(
        "hl_v2_order_ledger_last_recon_ok",
        recon_ok,
        help_text="1 if latest Architecture v2.1 OrderLedger boot reconciliation passed else 0",
    )
    b.emit(
        "hl_v2_market_data_ws_connected",
        ws_connected,
        help_text="1 if Architecture v2.2 MarketDataBus WebSocket feed is connected else 0",
    )
    b.emit(
        "hl_v2_market_data_stale_coins",
        stale_coins if stale_coins is not None else 0.0,
        help_text="Architecture v2.2 MarketDataBus stale coins count exceeding freshness threshold",
    )
    b.emit(
        "hl_v2_market_data_dropped_messages",
        dropped_msgs if dropped_msgs is not None else 0.0,
        help_text="Architecture v2.2 MarketDataBus dropped subscriber queue messages",
    )
    b.emit(
        "hl_v2_unified_netting_efficiency_pct",
        netting_eff if netting_eff is not None else 0.0,
        help_text="Architecture v2.2 UnifiedPortfolioOptimizer pre-trade netting efficiency %",
    )
    b.emit(
        "hl_v2_unified_unswept_cash_pct",
        unswept_pct if unswept_pct is not None else 0.0,
        help_text="Architecture v2.2 CentralTreasury unswept 0%-yield cash share %",
    )
    b.emit(
        "hl_v2_unified_hlp_weight",
        hlp_weight if hlp_weight is not None else 0.0,
        help_text="Architecture v2.2 CentralTreasury HLP vault collateral weight (0..1)",
    )
    b.emit(
        "hl_v2_shadow_candidates_count",
        cand_cnt if cand_cnt is not None else 0.0,
        help_text="Architecture v2.2 ShadowRunner active candidate parameter bundles count",
    )
    b.emit(
        "hl_v2_shadow_approved_count",
        approved_cnt if approved_cnt is not None else 0.0,
        help_text="Architecture v2.2 ShadowRunner Forward Judge approved promotion candidates count",
    )


def _compute_order_ledger_dir_size_mb(data_root: Path | str | None) -> float:
    """Return total read-only disk footprint (MB) of ``hl_order_ledger/`` (sqlite, WAL/SHM, archives, corrupt backups)."""
    if data_root is None:
        return 0.0
    ledger_dir = Path(data_root) / "hl_order_ledger"
    if not ledger_dir.is_dir():
        return 0.0
    total_bytes = 0
    try:
        for p in ledger_dir.rglob("*"):
            try:
                if p.is_file():
                    total_bytes += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0.0
    return round(total_bytes / 1_000_000.0, 4)


def _emit_realtime_v2_metrics(
    b: _PromBuilder,
    v2_architecture: dict[str, Any] | None,
    *,
    data_root: Path | str | None = None,
    api_http_metrics: dict[str, Any] | None = None,
) -> None:
    """Emit fast realtime Architecture v2, ledger directory size, and optional API HTTP metrics."""
    _emit_v2_architecture_metrics(b, v2_architecture)
    b.emit(
        "hl_order_ledger_dir_size_mb",
        _compute_order_ledger_dir_size_mb(data_root),
        help_text="Total disk footprint in megabytes of hl_order_ledger/ including SQLite, WAL, SHM, archives, and corrupt backups",
    )
    if isinstance(api_http_metrics, dict):
        req_tot = _num(api_http_metrics.get("requests_total"))
        if req_tot is not None:
            b.emit(
                "hl_api_requests_total",
                max(0.0, req_tot),
                metric_type="counter",
                help_text="Total HTTP requests served by hl-backend API",
            )
        err_5xx = _num(api_http_metrics.get("errors_5xx_total"))
        if err_5xx is not None:
            b.emit(
                "hl_api_errors_5xx_total",
                max(0.0, err_5xx),
                metric_type="counter",
                help_text="Total HTTP 5xx error responses returned by hl-backend API",
            )
        lat_p95 = _num(api_http_metrics.get("latency_p95_ms"))
        if lat_p95 is not None:
            b.emit(
                "hl_api_request_latency_p95_ms",
                max(0.0, lat_p95),
                help_text="Rolling p95 HTTP request latency in milliseconds for hl-backend API",
            )
        metrics_lat_p95 = _num(api_http_metrics.get("metrics_latency_p95_ms"))
        if metrics_lat_p95 is not None:
            b.emit(
                "hl_api_metrics_latency_p95_ms",
                max(0.0, metrics_lat_p95),
                help_text="Rolling p95 /metrics render latency in milliseconds for hl-backend API",
            )
