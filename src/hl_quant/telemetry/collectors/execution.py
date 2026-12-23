"""Execution funnel, time-to-fill / ACK latency, tracking-error decomposition and cross-venue margin risk."""

from __future__ import annotations

from pathlib import Path

from hl_quant.common.io import dict_or_empty
from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder, _read_optional_json


def collect_execution_funnel(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13e. Execution funnel, tracking error decomposition, venue margin/WS health and HyperEVM RPC latency."""
    overview = ctx.overview
    diag = ctx.diag
    data_root = ctx.data_root
    exec_orders_map = dict_or_empty(diag.get("exec_orders_total"))
    ack_p95_map = dict_or_empty(diag.get("ack_latency_p95_ms"))
    te_comp_map = (
        dict_or_empty(diag.get("tracking_error_components_bps"))
    )
    if not exec_orders_map and data_root is not None:
        try:
            from hl_quant.hl_telemetry_diagnostics import compute_execution_funnel_and_te

            fallback_exec_te = compute_execution_funnel_and_te(Path(data_root), overview=overview)
            if isinstance(fallback_exec_te.get("exec_orders_total"), dict):
                exec_orders_map = fallback_exec_te["exec_orders_total"]
            if not ack_p95_map and isinstance(fallback_exec_te.get("ack_latency_p95_ms"), dict):
                ack_p95_map = fallback_exec_te["ack_latency_p95_ms"]
            if not te_comp_map and isinstance(fallback_exec_te.get("tracking_error_components_bps"), dict):
                te_comp_map = fallback_exec_te["tracking_error_components_bps"]
        except Exception:
            pass
    for venue_k, st_map in exec_orders_map.items():
        if not isinstance(st_map, dict):
            continue
        for st_name, cnt in st_map.items():
            b.emit(
                "hl_exec_orders_total",
                cnt,
                metric_type="counter",
                help_text="Execution order funnel counts by venue and status",
                labels={"venue": venue_k, "status": st_name},
            )
    for venue_k, f_lats in (diag.get("fill_latencies_ms") or {}).items():
        if isinstance(f_lats, list) and f_lats:
            b.emit_histogram(
                "hl_exec_time_to_fill_ms",
                f_lats,
                (50.0, 200.0, 1000.0, 5000.0, 30000.0),
                help_text="Order time-to-fill latency distribution ms",
                labels={"venue": venue_k},
            )
    for venue_k, ack_p95 in ack_p95_map.items():
        b.emit("hl_exec_order_ack_latency_p95_ms", ack_p95, help_text="Order acknowledgement p95 latency ms", labels={"venue": venue_k})
    for te_comp, te_bps in te_comp_map.items():
        b.emit(
            "hl_exec_tracking_error_component_bps",
            te_bps,
            help_text="Paper-vs-Live tracking error decomposition bps",
            labels={"component": te_comp},
        )
    for venue_k, hr_pct in (diag.get("venue_margin_headroom_pct") or {}).items():
        b.emit("hl_venue_margin_headroom_pct", hr_pct, help_text="Available margin headroom % per venue", labels={"venue": venue_k})
    for venue_k, disc_cnt in (diag.get("venue_ws_disconnects_total") or {}).items():
        b.emit("hl_venue_ws_disconnects_total", disc_cnt, metric_type="counter", help_text="WebSocket disconnect count by venue", labels={"venue": venue_k})
    evm_doc = overview["hyperevm"] if isinstance(overview.get("hyperevm"), dict) else overview.get("hyperevm_defi")
    if not isinstance(evm_doc, dict) and data_root is not None:
        evm_doc = _read_optional_json(Path(data_root) / "hl_hyperevm_defi" / "snapshot.json")
    rpc_p95 = _num(diag.get("hyperevm_rpc_latency_p95_ms"))
    if rpc_p95 is None and isinstance(evm_doc, dict):
        rpc_p95 = _num(evm_doc.get("rpc_latency_p95_ms"))
        if rpc_p95 is None:
            chain_doc = evm_doc.get("chain")
            if isinstance(chain_doc, dict):
                rpc_p95 = _num(chain_doc.get("rpc_latency_p95_ms"))
                if rpc_p95 is None:
                    rpc_p95 = _num(chain_doc.get("rpc_latency_ms"))
    if rpc_p95 is not None:
        b.emit("hl_hyperevm_rpc_latency_p95_ms", rpc_p95, help_text="HyperEVM RPC p95 latency ms")
    if data_root is not None:
        mm_live_path = Path(data_root) / "hl_mm_testnet_live" / "ledger.json"
        if mm_live_path.is_file():
            mm_live_ledger = _read_optional_json(mm_live_path)
            halted_val = (
                1
                if (
                    not isinstance(mm_live_ledger, dict)
                    or not isinstance(mm_live_ledger.get("halted"), bool)
                    or mm_live_ledger["halted"]
                )
                else 0
            )
            open_pos_val = (
                (_num(mm_live_ledger.get("open_positions_count")) or 0)
                if isinstance(mm_live_ledger, dict)
                else 0
            )
            b.emit(
                "hl_mm_testnet_live_halted",
                halted_val,
                help_text="Live Testnet MM sub-account halt latch (1=halted, 0=active)",
            )
            b.emit(
                "hl_mm_testnet_live_open_positions",
                open_pos_val,
                help_text="Open positions count on the live Testnet MM sub-account",
            )
