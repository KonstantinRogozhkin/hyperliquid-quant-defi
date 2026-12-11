"""Silent-Degradation SLO gauges (paper-vs-live shortfall, signal-to-ACK latency, ALO/quote ratios, promotion gate)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.telemetry.core import (
    _first_num,
    _num,
    _percentile_sorted,
    _PromBuilder,
    _read_optional_json,
    _read_optional_jsonl_tail,
)


def _extract_shortfall_from_attribution(attr: dict[str, Any] | None) -> float | None:
    if not isinstance(attr, dict) or not attr:
        return None
    pc = attr.get("paper_comparison") if isinstance(attr.get("paper_comparison"), dict) else {}
    for key in ("shortfall_bps", "implementation_shortfall_bps", "tracking_error_bps", "total_tracking_diff_bps"):
        val = _num(pc.get(key))
        if val is not None:
            return val
    live_ret = _num(pc.get("testnet_return_pct"))
    paper_ret = _num(pc.get("paper_return_pct"))
    if live_ret is not None and paper_ret is not None:
        return round((live_ret - paper_ret) * 100.0, 4)
    for key in ("implementation_shortfall_bps", "shortfall_bps", "tracking_error_bps", "total_tracking_diff_bps"):
        val = _num(attr.get(key))
        if val is not None:
            return val
    te = attr.get("tracking_error_components_bps")
    if isinstance(te, dict):
        vals = [v for v in (_num(x) for x in te.values()) if v is not None]
        if vals:
            return round(sum(vals), 4)
    return None


def _collect_signal_to_ack_from_doc(
    doc: dict[str, Any] | None,
    samples: list[float],
    stats: dict[str, float],
) -> None:
    if not isinstance(doc, dict) or not doc:
        return
    raw_s2a = doc.get("signal_to_ack_ms")
    if isinstance(raw_s2a, dict):
        for k in ("p50", "p95", "latest"):
            v = _num(raw_s2a.get(k))
            if v is not None and v >= 0.0 and k not in stats:
                stats[k] = v
    elif isinstance(raw_s2a, list):
        for item in raw_s2a:
            v = _num(item)
            if v is not None and v >= 0.0:
                samples.append(v)
    else:
        v = _num(raw_s2a)
        if v is not None and v >= 0.0:
            samples.append(v)

    for list_key in ("signal_to_ack_latencies_ms", "ack_latencies_ms"):
        raw_list = doc.get(list_key)
        if isinstance(raw_list, list):
            for item in raw_list:
                v = _num(item)
                if v is not None and v >= 0.0:
                    samples.append(v)

    for stat_k, field_names in (
        ("p50", ("signal_to_ack_p50_ms", "ack_latency_p50_ms")),
        ("p95", ("signal_to_ack_p95_ms", "ack_latency_p95_ms")),
        ("latest", ("signal_to_ack_latest_ms", "ack_latency_latest_ms", "ack_latency_ms")),
    ):
        if stat_k in stats:
            continue
        for fname in field_names:
            v = _num(doc.get(fname))
            if v is not None and v >= 0.0:
                stats[stat_k] = v
                break


def _accumulate_alo_counts_from_doc(doc: dict[str, Any] | None) -> tuple[float, float, float]:
    """Return ``(rejected, cancelled, total_attempted)`` extracted from a summary/state doc."""
    if not isinstance(doc, dict) or not doc:
        return 0.0, 0.0, 0.0
    rej = _first_num(doc, "alo_rejected_count", "alo_rejected_cross", "rejected_count")
    canc = _first_num(
        doc,
        "alo_cancelled_count",
        "alo_canceled_count",
        "cancelled_count",
        "canceled_count",
        "canceled_stale",
    )
    sub = _first_num(
        doc,
        "alo_submitted_count",
        "submitted_count",
        "total_orders",
        "quotes_placed",
        "placed_count",
    )
    filled = _first_num(doc, "filled_count", "fills_count", "filled_full")

    status_map = doc.get("order_status_counts") or doc.get("status_counts")
    if isinstance(status_map, dict) and rej == 0.0 and canc == 0.0 and sub == 0.0:
        rej = sum(
            max(0.0, _num(status_map.get(k)) or 0.0)
            for k in ("rejected", "alo_rejected", "alo_rejected_cross")
        )
        canc = sum(
            max(0.0, _num(status_map.get(k)) or 0.0)
            for k in ("cancelled", "canceled", "canceled_stale", "alo_cancelled", "alo_canceled")
        )
        filled = sum(
            max(0.0, _num(status_map.get(k)) or 0.0)
            for k in ("filled", "filled_full", "partial_fill")
        )
        sub = max(
            _num(status_map.get("submitted")) or 0.0,
            sum(max(0.0, _num(v) or 0.0) for v in status_map.values()),
        )

    rej_c = max(0.0, rej)
    canc_c = max(0.0, canc)
    total = max(sub, filled + rej_c + canc_c, rej_c + canc_c)
    return rej_c, canc_c, total


def _emit_silent_degradation_slo_metrics(
    b: _PromBuilder,
    *,
    overview: dict[str, Any],
    diagnostics: dict[str, Any],
    v2_architecture: dict[str, Any] | None,
    data_root: Path | str | None,
) -> None:
    """Emit the 4 Silent-Degradation SLO OpenMetrics gauges with safe finite defaults.

    Strictly read-only JSON/JSONL reads when ``data_root`` is supplied (zero sqlite3 imports).
    """
    root = Path(data_root) if data_root is not None else None
    ledger_doc = _read_optional_json(root / "hl_order_ledger" / "summary.json") if root is not None else None
    ll_doc = _read_optional_json(root / "hl_low_latency_runner" / "state.json") if root is not None else None
    exec_doc: dict[str, Any] | None = None
    if root is not None:
        for rel in ("hl_testnet_exec/state.json", "hl_testnet_exec/summary.json", "hl_testnet_exec/latest.json"):
            exec_doc = _read_optional_json(root / rel)
            if exec_doc is not None:
                break
    audit_rows = _read_optional_jsonl_tail(root / "hl_testnet_audit.jsonl") if root is not None else []
    mm_q_doc = (
        _read_optional_json(root / "hl_mm_paper_queue" / "summary.json")
        if root is not None
        else (overview.get("mm_paper_queue") if isinstance(overview.get("mm_paper_queue"), dict) else None)
    )
    if mm_q_doc is None and isinstance(overview.get("mm_paper_queue"), dict):
        mm_q_doc = overview["mm_paper_queue"]

    # 1. hl_quant_paper_vs_live_shortfall_bps
    shortfall_bps: float | None = _num(diagnostics.get("paper_vs_live_shortfall_bps"))
    if shortfall_bps is None:
        rb = diagnostics.get("reconciliation_bridge")
        if isinstance(rb, dict):
            shortfall_bps = _num(rb.get("total_tracking_diff_bps"))
    if shortfall_bps is None:
        shortfall_bps = _num(overview.get("paper_vs_live_shortfall_bps"))
    if shortfall_bps is None:
        ov_rb = overview.get("reconciliation_bridge")
        if isinstance(ov_rb, dict):
            shortfall_bps = _num(ov_rb.get("total_tracking_diff_bps"))
    if shortfall_bps is None and root is not None:
        for rel in (
            "hl_live_reconciliation/bridge.json",
            "hl_reconciliation/bridge.json",
            "hl_reconciliation/latest.json",
        ):
            rdoc = _read_optional_json(root / rel)
            if isinstance(rdoc, dict):
                for key in ("total_tracking_diff_bps", "implementation_shortfall_bps", "shortfall_bps", "paper_vs_live_shortfall_bps"):
                    v = _num(rdoc.get(key))
                    if v is not None:
                        shortfall_bps = v
                        break
            if shortfall_bps is not None:
                break
    if shortfall_bps is None and root is not None:
        shortfall_bps = _extract_shortfall_from_attribution(
            _read_optional_json(root / "hl_testnet_attribution" / "attribution.json")
        )
    if shortfall_bps is None:
        shortfall_bps = _extract_shortfall_from_attribution(
            overview.get("attribution") if isinstance(overview.get("attribution"), dict) else None
        )
    if shortfall_bps is None:
        shortfall_bps = _extract_shortfall_from_attribution(
            overview.get("testnet_attribution") if isinstance(overview.get("testnet_attribution"), dict) else None
        )
    if shortfall_bps is None:
        diag_te = diagnostics.get("tracking_error_components_bps")
        if isinstance(diag_te, dict):
            vals = [v for v in (_num(x) for x in diag_te.values()) if v is not None]
            if vals:
                shortfall_bps = round(sum(vals), 4)

    b.emit(
        "hl_quant_paper_vs_live_shortfall_bps",
        shortfall_bps if shortfall_bps is not None else 0.0,
        help_text="Paper-vs-Live implementation shortfall gap in bps (signed; alert on abs > 15 bps)",
    )

    # 2. hl_quant_execution_signal_to_ack_ms{stat="p50"|"p95"|"latest"}
    lat_samples: list[float] = []
    lat_stats: dict[str, float] = {}
    for src_doc in (ledger_doc, exec_doc, ll_doc):
        _collect_signal_to_ack_from_doc(src_doc, lat_samples, lat_stats)
    if isinstance(ll_doc, dict):
        for sub_k in ("last_tick", "last_report"):
            if isinstance(ll_doc.get(sub_k), dict):
                _collect_signal_to_ack_from_doc(ll_doc[sub_k], lat_samples, lat_stats)
    for rec in audit_rows:
        v = _num(rec.get("signal_to_ack_ms"))
        if v is None:
            v = _num(rec.get("ack_latency_ms"))
        if v is not None and v >= 0.0:
            lat_samples.append(v)
    if not audit_rows and isinstance(overview.get("testnet_audit_recent"), list):
        for rec in overview["testnet_audit_recent"]:
            if not isinstance(rec, dict):
                continue
            v = _num(rec.get("signal_to_ack_ms"))
            if v is None:
                v = _num(rec.get("ack_latency_ms"))
            if v is not None and v >= 0.0:
                lat_samples.append(v)
    _collect_signal_to_ack_from_doc(diagnostics, lat_samples, lat_stats)
    if "p95" not in lat_stats and isinstance(diagnostics.get("ack_latency_p95_ms"), dict):
        p95_vals = [v for v in (_num(x) for x in diagnostics["ack_latency_p95_ms"].values()) if v is not None and v >= 0.0]
        if p95_vals:
            lat_stats["p95"] = max(p95_vals)

    if lat_samples:
        sorted_lats = sorted(lat_samples)
        s2a_p50 = lat_stats.get("p50", round(_percentile_sorted(sorted_lats, 0.50), 3))
        s2a_p95 = lat_stats.get("p95", round(_percentile_sorted(sorted_lats, 0.95), 3))
        s2a_latest = lat_stats.get("latest", round(lat_samples[-1], 3))
    elif lat_stats:
        fallback_lat = lat_stats.get("latest", lat_stats.get("p50", lat_stats.get("p95", 0.0)))
        s2a_p50 = lat_stats.get("p50", fallback_lat)
        s2a_p95 = lat_stats.get("p95", max(s2a_p50, fallback_lat))
        s2a_latest = lat_stats.get("latest", s2a_p50)
    else:
        # Optional last-resort fallback from low-latency runner cycle_latency_us -> ms
        ll_v2 = (
            v2_architecture.get("low_latency_runner")
            if isinstance(v2_architecture, dict) and isinstance(v2_architecture.get("low_latency_runner"), dict)
            else {}
        )
        cyc_us = _num(ll_v2.get("cycle_latency_us"))
        if cyc_us is None and isinstance(ll_doc, dict):
            cyc_us = _num(ll_doc.get("cycle_latency_us"))
        cyc_ms = round(max(0.0, cyc_us) / 1000.0, 4) if (cyc_us is not None and cyc_us >= 0.0) else 0.0
        s2a_p50 = cyc_ms
        s2a_p95 = cyc_ms
        s2a_latest = cyc_ms

    for stat_name, stat_val in (("p50", s2a_p50), ("p95", s2a_p95), ("latest", s2a_latest)):
        b.emit(
            "hl_quant_execution_signal_to_ack_ms",
            max(0.0, float(stat_val)),
            help_text="Execution signal-to-exchange-ACK latency in milliseconds (p50, p95, latest)",
            labels={"stat": stat_name},
        )

    # 3. hl_quant_alo_reject_cancel_ratio (real ALO reject ratio) & hl_quant_mm_quote_cancel_ratio
    total_rej = 0.0
    total_canc = 0.0
    total_att = 0.0
    for src_doc in (ledger_doc, exec_doc):
        r_i, c_i, att_i = _accumulate_alo_counts_from_doc(src_doc)
        total_rej += r_i
        total_canc += c_i
        total_att += att_i
    if audit_rows:
        a_rej = 0.0
        a_canc = 0.0
        a_placed = 0.0
        a_filled = 0.0
        for rec in audit_rows:
            a_rej += max(0.0, _num(rec.get("rejected_count")) or 0.0)
            a_canc += max(0.0, _num(rec.get("cancelled_count")) or _num(rec.get("canceled_count")) or 0.0)
            a_placed += max(0.0, _num(rec.get("placed_count")) or 0.0)
            a_filled += max(0.0, _num(rec.get("filled_count")) or 0.0)
        total_rej += a_rej
        total_canc += a_canc
        total_att += max(a_placed + a_rej, a_filled + a_rej + a_canc, a_rej + a_canc)
    elif isinstance(diagnostics.get("exec_orders_total"), dict):
        for st_map in diagnostics["exec_orders_total"].values():
            if not isinstance(st_map, dict):
                continue
            d_rej = max(0.0, _num(st_map.get("alo_rejected_cross")) or 0.0) + max(0.0, _num(st_map.get("rejected")) or 0.0)
            d_canc = (
                max(0.0, _num(st_map.get("canceled_stale")) or 0.0)
                + max(0.0, _num(st_map.get("cancelled")) or 0.0)
                + max(0.0, _num(st_map.get("canceled")) or 0.0)
            )
            d_sub = max(0.0, _num(st_map.get("submitted")) or 0.0)
            d_fill = max(0.0, _num(st_map.get("filled_full")) or 0.0) + max(0.0, _num(st_map.get("filled")) or 0.0)
            total_rej += d_rej
            total_canc += d_canc
            total_att += max(d_sub, d_fill + d_rej + d_canc, d_rej + d_canc)
    elif isinstance(overview.get("testnet_audit_recent"), list):
        r_rej = 0.0
        r_canc = 0.0
        r_placed = 0.0
        r_filled = 0.0
        for rec in overview["testnet_audit_recent"]:
            if not isinstance(rec, dict):
                continue
            r_rej += max(0.0, _num(rec.get("rejected_count")) or 0.0)
            r_canc += max(0.0, _num(rec.get("cancelled_count")) or _num(rec.get("canceled_count")) or 0.0)
            r_placed += max(0.0, _num(rec.get("placed_count")) or 0.0)
            r_filled += max(0.0, _num(rec.get("filled_count")) or 0.0)
        total_rej += r_rej
        total_canc += r_canc
        total_att += max(r_placed + r_rej, r_filled + r_rej + r_canc, r_rej + r_canc)
    if isinstance(mm_q_doc, dict):
        m_rej, m_canc, m_att = _accumulate_alo_counts_from_doc(mm_q_doc)
        if m_att > 0.0:
            total_rej += m_rej
            total_canc += m_canc
            total_att += m_att
        elif isinstance(mm_q_doc.get("summaries"), dict):
            for csum in mm_q_doc["summaries"].values():
                if isinstance(csum, dict):
                    cr, cc, ca = _accumulate_alo_counts_from_doc(csum)
                    total_rej += cr
                    total_canc += cc
                    total_att += ca

    alo_ratio: float | None = None
    for cand_doc in (diagnostics, ledger_doc, exec_doc, mm_q_doc):
        if isinstance(cand_doc, dict):
            v = _num(cand_doc.get("alo_reject_ratio"))
            if v is not None:
                alo_ratio = round(max(0.0, min(1.0, v)), 6)
                break
    if alo_ratio is None:
        if total_att > 0.0:
            alo_ratio = round(max(0.0, min(1.0, total_rej / total_att)), 6)
        else:
            for cand_doc in (diagnostics, ledger_doc, exec_doc, mm_q_doc):
                if isinstance(cand_doc, dict):
                    v = _num(cand_doc.get("alo_reject_cancel_ratio"))
                    if v is not None:
                        alo_ratio = round(max(0.0, min(1.0, v)), 6)
                        break
    if alo_ratio is None:
        alo_ratio = 0.0

    mm_cancel_ratio: float | None = None
    for cand_doc in (diagnostics, ledger_doc, exec_doc, mm_q_doc):
        if isinstance(cand_doc, dict):
            v = _num(cand_doc.get("mm_quote_cancel_ratio"))
            if v is None:
                v = _num(cand_doc.get("quote_cancel_ratio"))
            if v is not None:
                mm_cancel_ratio = round(max(0.0, min(1.0, v)), 6)
                break
    if mm_cancel_ratio is None:
        mm_cancel_ratio = round(max(0.0, min(1.0, total_canc / total_att)), 6) if total_att > 0.0 else 0.0

    b.emit(
        "hl_quant_alo_reject_cancel_ratio",
        alo_ratio,
        help_text="Ratio [0, 1] of rejected ALO post-only orders across execution telemetry (excludes routine MM quote cancels)",
    )
    b.emit(
        "hl_quant_mm_quote_cancel_ratio",
        mm_cancel_ratio,
        help_text="Ratio [0, 1] of routine MM quote cancellations/refreshes across execution telemetry",
    )

    # 4. hl_quant_unified_portfolio_promotion_ready (1.0 if eligible_for_cutover else 0.0)
    up_shadow_doc: dict[str, Any] | None = None
    if root is not None:
        for rel_candidate in (
            ("hl_unified_portfolio", "state.json"),
            ("paper", "hl_unified_portfolio", "state.json"),
            ("hl_unified_portfolio_shadow", "latest.json"),
        ):
            up_shadow_doc = _read_optional_json(root.joinpath(*rel_candidate))
            if isinstance(up_shadow_doc, dict) and isinstance(up_shadow_doc.get("promotion_gate"), dict):
                break
    if up_shadow_doc is None and isinstance(overview.get("unified_portfolio_shadow"), dict):
        up_shadow_doc = overview["unified_portfolio_shadow"]
    if up_shadow_doc is None and isinstance(diagnostics.get("unified_portfolio_shadow"), dict):
        up_shadow_doc = diagnostics["unified_portfolio_shadow"]
    promo_gate = (
        up_shadow_doc.get("promotion_gate")
        if isinstance(up_shadow_doc, dict) and isinstance(up_shadow_doc.get("promotion_gate"), dict)
        else {}
    )
    promo_ready = 1.0 if promo_gate.get("eligible_for_cutover") is True else 0.0
    b.emit(
        "hl_quant_unified_portfolio_promotion_ready",
        promo_ready,
        help_text="1 if unified portfolio shadow promotion_gate.eligible_for_cutover is true else 0",
    )
