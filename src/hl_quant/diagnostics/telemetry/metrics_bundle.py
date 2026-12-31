"""Execution funnel / tracking error, excess ROE vs Tier-0 and the ``/metrics`` diagnostics bundle.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.common.order_ledger_files import read_order_timing
from hl_quant.analytics._shared import is_dry_run_audit_rec
from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload
from hl_quant.diagnostics.reconciliation import (
    build_doctor_diagnostics_payload,
    build_live_reconciliation_bridge_payload,
)
from hl_quant.diagnostics.standards import (
    canonical_strategy_id,
    compute_capital_efficiency,
    extract_position_nominal_apr,
    extract_testnet_net_delta_pct,
    resolve_tier0_benchmark_apr,
)
from hl_quant.diagnostics.telemetry._shared import (
    _STRATEGY_FOLDERS,
    _f,
    _first_opt_f,
    _opt_f,
    _read_json,
    normalize_gate_reason,
)
from hl_quant.diagnostics.telemetry.trade_extraction import _TradeHistory, _diagnostic_trade_rows, _load_trade_history
from hl_quant.diagnostics.telemetry.gate_rules import _extract_boros_gate_state
from hl_quant.diagnostics.telemetry.gates import build_gates_diagnostics_payload
from hl_quant.diagnostics.telemetry.lookthrough import CARRY_EXCESS_ROE_SLEEVES
from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload
from hl_quant.diagnostics.telemetry.risk_stress import _compute_venue_margin_headroom
from hl_quant.common.portfolio_store import portfolio_store


def compute_execution_funnel_and_te(
    data_root: Path,
    overview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute execution order funnel, ACK/fill latencies, and tracking-error decomposition.

    Falls back to the daemon's ``hl_order_ledger`` summary tagged ``venue="hl_shadow_ledger"``
    whenever live/testnet order logs are absent or contain zero orders so execution
    telemetry panels never render empty/NO DATA.
    """
    ov = overview or {}
    exec_orders: dict[str, dict[str, int]] = {}
    fill_latencies_ms: dict[str, list[float]] = {}
    ack_latencies_ms: dict[str, list[float]] = {}
    ack_p95_override: dict[str, float] = {}

    # 1. Testnet executor audit JSONL, over the same 7 days as the attribution's fill count
    attr = ov["testnet_attribution"] if isinstance(ov.get("testnet_attribution"), dict) else _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    week = dict_or_empty(dict_or_empty((attr or {}).get("windowed_attribution")).get("7d"))
    week_fills = _opt_f(week.get("fills_count"))
    week_start_ms = _f(week.get("cutoff_ms")) if week_fills is not None else 0.0
    audit_path = data_root / "hl_testnet_audit.jsonl"
    saw_filled_count = False
    if audit_path.is_file():
        counts = exec_orders.setdefault("hl_testnet", {})
        try:
            # A week of executor cycles and 15-minute watchdog rows is under 1 000 records.
            tail = 3_000 if week_start_ms > 0.0 else 500
            for line in audit_path.read_text(encoding="utf-8").splitlines()[-tail:]:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict) or is_dry_run_audit_rec(rec) or _f(rec.get("ts_ms")) < week_start_ms:
                    continue
                # ``placed_count`` holds only the accepted orders.
                placed = int(_f(rec.get("placed_count")))
                rejected = int(_f(rec.get("rejected_count")))
                cancelled = int(_f(rec.get("cancelled_count")))
                counts["submitted"] = counts.get("submitted", 0) + placed + rejected
                counts["alo_rejected_cross"] = counts.get("alo_rejected_cross", 0) + rejected
                counts["canceled_stale"] = counts.get("canceled_stale", 0) + cancelled
                if rec.get("filled_count") is not None:
                    saw_filled_count = True
                    counts["filled_full"] = counts.get("filled_full", 0) + max(0, int(_f(rec.get("filled_count"))))
                if str(rec.get("status") or "") == "error":
                    counts["error"] = counts.get("error", 0) + 1
                lat = _opt_f(rec.get("ack_latency_ms"))
                if lat is not None and lat >= 0:
                    ack_latencies_ms.setdefault("hl_testnet", []).append(lat)
                flat = _opt_f(rec.get("time_to_fill_ms"))
                if flat is not None and flat >= 0:
                    fill_latencies_ms.setdefault("hl_testnet", []).append(flat)
        except Exception:
            pass

    # 2. Tracking error decomposition from testnet_attribution
    te_components: dict[str, float] = {}
    if isinstance(attr, dict):
        if not saw_filled_count:
            attr_fills = week_fills if week_fills is not None else _opt_f(attr.get("fills_count") or attr.get("total_fills"))
            if attr_fills is None and (_opt_f(attr.get("maker_fills")) is not None or _opt_f(attr.get("taker_fills")) is not None):
                attr_fills = _f(attr.get("maker_fills")) + _f(attr.get("taker_fills"))
            if attr_fills is not None:
                exec_orders.setdefault("hl_testnet", {})["filled_full"] = max(0, int(attr_fills))
        te = attr.get("tracking_error_components_bps")
        if isinstance(te, dict):
            for k in ("missed_fills", "price_slippage", "fees", "funding", "post_tge_outliers"):
                v = _opt_f(te.get(k))
                if v is not None:
                    te_components[k] = round(v, 3)
        elif _opt_f(attr.get("tracking_error_bps")) is not None:
            fees_u = abs(_f(attr.get("fees_usd")))
            fund_u = _f(attr.get("funding_pnl_usd"))
            eq_u = max(_f(attr.get("equity_usd")), 1.0)
            te_components["fees"] = round(-(fees_u / eq_u) * 1e4, 3)
            te_components["funding"] = round((fund_u / eq_u) * 1e4, 3)
            te_components.setdefault("missed_fills", 0.0)

    # 3. M7 fallback: read shadow/low-latency order ledger summary when live/testnet order logs are empty
    has_testnet_orders = any(
        int(v) > 0
        for st_map in exec_orders.values()
        if isinstance(st_map, dict)
        for v in st_map.values()
    )
    if not has_testnet_orders:
        ledger_sum = (
            ov["order_ledger_summary"]
            if isinstance(ov.get("order_ledger_summary"), dict)
            else read_order_timing(data_root)
        )
        if isinstance(ledger_sum, dict) and ledger_sum:
            st_counts = (
                ledger_sum["order_status_counts"]
                if isinstance(ledger_sum.get("order_status_counts"), dict)
                else (
                    dict_or_empty(ledger_sum.get("status_counts"))
                )
            )
            st_upper = {str(k).strip().upper(): max(0, int(_f(v))) for k, v in st_counts.items()}

            s_sub = _first_opt_f(
                ledger_sum.get("alo_submitted_count"),
                ledger_sum.get("orders_submitted"),
                ledger_sum.get("submitted_count"),
                ledger_sum.get("submitted"),
            )
            s_rej = _first_opt_f(
                ledger_sum.get("alo_rejected_count"),
                ledger_sum.get("orders_rejected"),
                ledger_sum.get("rejected_count"),
                ledger_sum.get("alo_rejected_cross"),
            )
            s_can = _first_opt_f(
                ledger_sum.get("alo_cancelled_count"),
                ledger_sum.get("alo_canceled_count"),
                ledger_sum.get("orders_cancelled"),
                ledger_sum.get("cancelled_count"),
                ledger_sum.get("canceled_stale"),
            )
            s_fil = _first_opt_f(
                ledger_sum.get("filled_count"),
                ledger_sum.get("orders_filled"),
                ledger_sum.get("filled_full"),
            )
            if s_sub is None:
                s_sub = float(
                    st_upper.get("SUBMITTED", 0)
                    + st_upper.get("ACKED", 0)
                    + st_upper.get("OPEN", 0)
                    + st_upper.get("NEW", 0)
                    + st_upper.get("FILLED", 0)
                    + st_upper.get("PARTIAL_FILL", 0)
                    + st_upper.get("CANCELLED", 0)
                    + st_upper.get("CANCELED", 0)
                )
                if s_sub <= 0.0 and _opt_f(ledger_sum.get("total_events")) is not None:
                    s_sub = max(0.0, _f(ledger_sum.get("total_events")))
            if s_rej is None:
                s_rej = float(st_upper.get("REJECTED", 0) + st_upper.get("ALO_REJECTED", 0))
            if s_can is None:
                s_can = float(st_upper.get("CANCELLED", 0) + st_upper.get("CANCELED", 0))
            if s_fil is None:
                s_fil = float(st_upper.get("FILLED", 0) + st_upper.get("PARTIAL_FILL", 0))

            exec_orders["hl_shadow_ledger"] = {
                "submitted": max(0, int(s_sub or 0)),
                "alo_rejected_cross": max(0, int(s_rej or 0)),
                "canceled_stale": max(0, int(s_can or 0)),
                "filled_full": max(0, int(s_fil or 0)),
            }

            raw_ack_list = ledger_sum.get("signal_to_ack_latencies_ms")
            if isinstance(raw_ack_list, list):
                valid_lats = [_f(x, -1.0) for x in raw_ack_list if _opt_f(x) is not None and _f(x, -1.0) >= 0.0]
                if valid_lats:
                    ack_latencies_ms["hl_shadow_ledger"] = valid_lats
            if "hl_shadow_ledger" not in ack_latencies_ms:
                s2a = ledger_sum.get("signal_to_ack_ms")
                p95_val = (
                    _first_opt_f(
                        s2a.get("p95") if isinstance(s2a, dict) else s2a,
                        s2a.get("p50") if isinstance(s2a, dict) else None,
                        s2a.get("latest") if isinstance(s2a, dict) else None,
                        ledger_sum.get("ack_latency_p95_ms"),
                    )
                )
                if p95_val is not None and p95_val >= 0.0:
                    ack_p95_override["hl_shadow_ledger"] = round(p95_val, 2)

            if "missed_fills" not in te_components:
                led_te = ledger_sum.get("tracking_error_components_bps")
                mf_val = _first_opt_f(
                    led_te.get("missed_fills") if isinstance(led_te, dict) else None,
                    ledger_sum.get("missed_fills_bps"),
                )
                te_components["missed_fills"] = round(mf_val, 3) if mf_val is not None else 0.0

    ack_p95_out = {
        v: round(float(pd.Series(vals).quantile(0.95)), 2) for v, vals in ack_latencies_ms.items() if vals
    }
    for v, p95_v in ack_p95_override.items():
        ack_p95_out.setdefault(v, p95_v)

    return {
        "exec_orders_total": exec_orders,
        "fill_latencies_ms": fill_latencies_ms,
        "ack_latency_p95_ms": ack_p95_out,
        "tracking_error_components_bps": te_components,
    }


_compute_execution_funnel_and_te = compute_execution_funnel_and_te


def compute_position_excess_roe_vs_tier0(
    pos: dict[str, Any],
    *,
    tier0_apr_pct: float,
    ewma_min_hold_hours: float = 6.0,
) -> dict[str, float] | None:
    """Canonical locked-capital excess ROE vs Tier-0 for a single open carry position.

    Shared by Doctor ``INV-04``, ``build_metrics_diagnostics_bundle``, and Prometheus
    ``/metrics`` so carry-vs-Tier0 gauges and invariant checks use identical EWMA
    horizon logic (``prefer_ewma=(hours_held >= ewma_min_hold_hours)``) and Boros
    margin fields (``collateral_posted_usd``, ``boros_margin_usd``).
    Returns ``None`` when notional is non-positive.
    """
    if not isinstance(pos, dict):
        return None
    ntl = max(
        0.0,
        _f(
            pos.get("notional_usd")
            or pos.get("leg_notional_usd")
            or pos.get("perp_notional_usd")
            or pos.get("spot_notional_usd")
        ),
    )
    if ntl <= 0.0:
        return None
    pos_hours_held = max(0.0, _f(pos.get("hours_held"), 0.0))
    nom_apr = extract_position_nominal_apr(pos, prefer_ewma=(pos_hours_held >= float(ewma_min_hold_hours)))
    spot_l = max(0.0, _f(pos.get("spot_notional_usd")))
    marg_l = max(
        0.0,
        _f(
            pos.get("margin_locked_usd"),
            _f(
                pos.get("perp_margin_usd"),
                _f(pos.get("collateral_posted_usd"), _f(pos.get("boros_margin_usd"))),
            ),
        ),
    )
    return compute_capital_efficiency(
        notional_usd=ntl,
        locked_spot_usd=spot_l,
        locked_margin_usd=marg_l,
        nominal_apr_pct=nom_apr,
        benchmark_tier0_apr_pct=tier0_apr_pct,
    )


def iter_open_positions_excess_roe(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    tier0_apr_pct: float | None = None,
    sleeves: tuple[str, ...] = CARRY_EXCESS_ROE_SLEEVES,
    ewma_min_hold_hours: float = 6.0,
) -> list[dict[str, Any]]:
    """Compute canonical excess ROE vs Tier-0 for every open carry position (including Boros)."""
    ov = overview or {}
    eff_tier0 = float(tier0_apr_pct) if tier0_apr_pct is not None else resolve_tier0_benchmark_apr(data_root, overview=ov)
    rows: list[dict[str, Any]] = []
    for raw_sid in sleeves:
        sid = canonical_strategy_id(raw_sid) or str(raw_sid)
        folder = _STRATEGY_FOLDERS.get(sid)
        st_p = (
            ov[sid]
            if isinstance(ov.get(sid), dict)
            else (_read_json(data_root / folder / "state.json") if folder else None)
        )
        if not isinstance(st_p, dict) or not isinstance(st_p.get("positions"), dict):
            continue
        for pkey, pos in st_p["positions"].items():
            if not isinstance(pos, dict):
                continue
            ce = compute_position_excess_roe_vs_tier0(
                pos,
                tier0_apr_pct=eff_tier0,
                ewma_min_hold_hours=ewma_min_hold_hours,
            )
            if ce is None:
                continue
            coin = str(pos.get("coin") or pos.get("base_symbol") or pos.get("symbol") or pkey)
            rows.append(
                {
                    "strategy_id": sid,
                    "strategy": sid,
                    "pair": coin,
                    "coin": coin,
                    "excess_roe_pct": ce["excess_roe_vs_tier0_pct"],
                    **ce,
                }
            )
    return rows


def build_metrics_diagnostics_bundle(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact low-cardinality diagnostics bundle for ``render_prometheus_metrics``."""
    ov = overview or {}
    gate_rejections: dict[str, dict[str, int]] = {}
    trade_exits: dict[str, dict[str, int]] = {}
    hold_hours_by_strategy: dict[str, list[float]] = {}
    strategy_ratios: dict[str, dict[str, float]] = {}
    sleeve_stats: dict[str, dict[str, float]] = {}

    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=ov)
    cutoff_24h = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0) - 86_400_000
    premature_exits_24h: dict[str, int] = {}
    histories: dict[str, _TradeHistory] = {}
    for strat, folder in _STRATEGY_FOLDERS.items():
        st = ov[strat] if isinstance(ov.get(strat), dict) else _read_json(data_root / folder / "state.json")
        if strat == "boros_paper" and isinstance(st, dict):
            st = _extract_boros_gate_state(data_root, st)
        if isinstance(st, dict):
            raw_gr = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
            if isinstance(raw_gr, dict):
                gmap: dict[str, int] = {}
                for k, v in raw_gr.items():
                    c = normalize_gate_reason(str(k))
                    c_v = max(0, int(_f(v)))
                    if c_v > 0:
                        gmap[c] = gmap.get(c, 0) + c_v
                if gmap:
                    gate_rejections[strat] = gmap

            eq = _f(st.get("equity_usd"))
            costs = _f(st.get("cum_costs_usd"), _f(st.get("cum_cost_usd")))
            funding = _f(st.get("cum_funding_usd"))
            locked = _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd")))
            if locked <= 0.0:
                pos_iter = list((st.get("positions") or {}).values()) if isinstance(st.get("positions"), dict) else []
                if strat == "micro_alpha_paper" and isinstance(st.get("settlement_positions"), dict):
                    pos_iter.extend(st["settlement_positions"].values())
                locked = sum(
                    max(0.0, _f(p.get("margin_locked_usd") or p.get("collateral_posted_usd") or p.get("notional_usd")))
                    for p in pos_iter
                    if isinstance(p, dict)
                )
            cash_info = extract_sleeve_cash_and_sweep(st, eq=eq, locked=locked, tier0_apr=tier0_apr)
            free_cash = float(cash_info["uninvested_cash_usd"])
            sleeve_stats[strat] = {
                "equity_usd": round(eq, 2),
                "cum_costs_usd": round(costs, 4),
                "deployed_notional_usd": round(locked, 2),
                "idle_cash_usd": round(free_cash, 2),
                "swept_tier0_usd": float(cash_info["tier0_swept_usd"]),
            }
            reserve_yield = float(cash_info["reserve_yield_usd"])
            if strat == "stat_arb_paper":
                gross_alpha = _f(st.get("cum_pair_pnl_usd")) + reserve_yield
            else:
                gross_alpha = (
                    funding
                    + _f(st.get("cum_pair_pnl_usd"))
                    + _f(st.get("cum_hlp_yield_usd"))
                    + _f(st.get("cum_collateral_yield_usd"))
                    + _f(st.get("cum_bounce_pnl_usd"))
                    + _f(st.get("cum_settlement_price_pnl_usd"))
                    + _f(st.get("cum_price_pnl_usd"))
                    + _f(st.get("cum_mtm_usd"))
                    + reserve_yield
                )
            if gross_alpha > 0.0:
                strategy_ratios.setdefault(strat, {})["cost_to_alpha_ratio"] = round(costs / gross_alpha, 4)

        history = _load_trade_history(data_root, strat, tier0_apr, state=st)
        histories[strat] = history
        closed_rows = history.closed_rows
        if closed_rows:
            exits_map: dict[str, int] = {}
            holds: list[float] = []
            wins = 0
            gross_win = 0.0
            gross_loss = 0.0
            paid = 0
            premature = 0
            for r in closed_rows:
                er = str(r.get("exit_reason") or "other")
                exits_map[er] = exits_map.get(er, 0) + 1
                holds.append(_f(r.get("hold_hours")))
                pnl = _f(r.get("net_pnl_usd"))
                if pnl > 0:
                    wins += 1
                    gross_win += pnl
                elif pnl < 0:
                    gross_loss += abs(pnl)
                if r.get("payback_achieved"):
                    paid += 1
                if (
                    (r.get("exit_diagnostics") or {}).get("premature_exit_flag") is True
                    and int(_f(r.get("closed_at_ms"))) >= cutoff_24h
                ):
                    premature += 1
            if premature:
                premature_exits_24h[canonical_strategy_id(strat)] = premature
            trade_exits[strat] = exits_map
            hold_hours_by_strategy[strat] = holds
            n_tr = len(closed_rows)
            sleeve_stats.setdefault(strat, {})["win_rate_pct"] = round((wins / n_tr) * 100.0, 2)
            if gross_loss > 0:
                sleeve_stats[strat]["profit_factor"] = round(gross_win / gross_loss, 4)
            strategy_ratios.setdefault(strat, {})["realized_payback_rate_pct"] = round((paid / n_tr) * 100.0, 2)

    ap_attr = build_autopilot_attribution_payload(data_root, overview=ov, analytics=analytics)
    ap_st = ov["autopilot"] if isinstance(ov.get("autopilot"), dict) else _read_json(portfolio_store(data_root).state)
    if isinstance(ap_st, dict):
        cta_st = dict_or_empty(ap_st.get("cta_state"))
        cta_alloc = _f((ap_st.get("sleeve_allocations_usd") or {}).get("crisis_cta"))
        cta_pnl = _f(cta_st.get("cum_pnl_usd"))
        cta_eq = round(cta_alloc, 2) if cta_alloc > 0.0 else round(max(0.0, cta_pnl), 2)
        if cta_eq > 0 or cta_st:
            cta_w = dict_or_empty(cta_st.get("weights"))
            cta_deployed = round(cta_eq * sum(abs(_f(w)) for w in cta_w.values()), 2)
            sleeve_stats["crisis_cta"] = {
                "equity_usd": cta_eq,
                "cum_costs_usd": round(_f(cta_st.get("cum_cost_usd")), 4),
                "deployed_notional_usd": cta_deployed,
                "idle_cash_usd": round(max(0.0, cta_eq - cta_deployed), 2),
            }

    # micro_alpha_paper specific summary metrics
    ma_st = ov["micro_alpha_paper"] if isinstance(ov.get("micro_alpha_paper"), dict) else _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    micro_alpha_metrics: dict[str, Any] = {}
    if isinstance(ma_st, dict):
        msum = ma_st["summary"] if isinstance(ma_st.get("summary"), dict) else ma_st
        if _opt_f(msum.get("avg_pre_slip_bps")) is not None:
            micro_alpha_metrics["avg_pre_slip_bps"] = _f(msum.get("avg_pre_slip_bps"))
        if _opt_f(msum.get("avg_net_capture_1m_bps")) is not None:
            micro_alpha_metrics["avg_net_capture_1m_bps"] = _f(msum.get("avg_net_capture_1m_bps"))
        if _opt_f(msum.get("avg_net_capture_5m_bps")) is not None:
            micro_alpha_metrics["avg_net_capture_5m_bps"] = _f(msum.get("avg_net_capture_5m_bps"))
    if not micro_alpha_metrics:
        liq_snap = (
            ov["liq_funding_alpha"]
            if isinstance(ov.get("liq_funding_alpha"), dict)
            else (
                ov["liq_funding"]
                if isinstance(ov.get("liq_funding"), dict)
                else _read_json(data_root / "hl_liq_funding_alpha" / "snapshot.json")
            )
        )
        if isinstance(liq_snap, dict):
            raw_micro_rows = liq_snap.get("funding_micro") or liq_snap.get("hourly_funding_micro") or []
            rows = [r for r in raw_micro_rows if isinstance(r, dict)]
            if rows:
                micro_alpha_metrics["avg_pre_slip_bps"] = round(
                    sum(_f(_first_opt_f(r.get("avg_pre_5m_bps"), r.get("pre_slip_bps"))) for r in rows) / len(rows),
                    3,
                )
                micro_alpha_metrics["avg_net_capture_1m_bps"] = round(sum(_f(r.get("net_capture_1m_bps")) for r in rows) / len(rows), 3)
                micro_alpha_metrics["avg_net_capture_5m_bps"] = round(sum(_f(r.get("net_capture_5m_bps")) for r in rows) / len(rows), 3)

    # hlp_delta_hedge metrics (supports both analyze_hlp_vault_delta() schema & direct summary overrides)
    hlp_hedge_doc = ov["hlp_hedge"] if isinstance(ov.get("hlp_hedge"), dict) else _read_json(data_root / "hl_hlp_hedge" / "snapshot.json")
    hlp_hedge_metrics: dict[str, float] = {}
    if isinstance(hlp_hedge_doc, dict):
        hlp_net_d = _opt_f(hlp_hedge_doc.get("hlp_net_delta_usd"))
        if hlp_net_d is None:
            hlp_net_d = _opt_f(hlp_hedge_doc.get("net_delta_usd"))
        alloc = max(_f(hlp_hedge_doc.get("autopilot_hlp_alloc_usd")), 0.0)
        hlp_eq = max(_f(hlp_hedge_doc.get("hlp_equity_usd")), 0.0)
        scaled_net_d = _opt_f(hlp_hedge_doc.get("scaled_net_delta_usd"))
        if scaled_net_d is None and hlp_net_d is not None:
            scaled_net_d = (hlp_net_d * (alloc / hlp_eq)) if (hlp_eq > 0.0 and alloc > 0.0) else hlp_net_d

        rec_hedges = hlp_hedge_doc.get("recommended_hedges")
        exec_hedge_signed = 0.0
        if isinstance(rec_hedges, list):
            for h in rec_hedges:
                if isinstance(h, dict) and h.get("executable"):
                    exec_hedge_signed += _f(h.get("recommended_hedge_usd"))

        if _opt_f(hlp_hedge_doc.get("residual_delta_usd")) is not None:
            residual_d = _f(hlp_hedge_doc.get("residual_delta_usd"))
        elif scaled_net_d is not None:
            residual_d = round(scaled_net_d + exec_hedge_signed, 2)
        else:
            residual_d = 0.0

        if _opt_f(hlp_hedge_doc.get("hedge_ratio_pct")) is not None:
            hlp_hedge_metrics["hedge_ratio_pct"] = _f(hlp_hedge_doc.get("hedge_ratio_pct"))
        elif scaled_net_d is not None and abs(scaled_net_d) > 1e-6:
            covered = max(0.0, abs(scaled_net_d) - abs(residual_d))
            hlp_hedge_metrics["hedge_ratio_pct"] = round(min(100.0, (covered / abs(scaled_net_d)) * 100.0), 2)

        if _opt_f(hlp_hedge_doc.get("cum_cost_usd")) is not None:
            hlp_hedge_metrics["cum_cost_usd"] = _f(hlp_hedge_doc.get("cum_cost_usd"))
        elif _opt_f(hlp_hedge_doc.get("est_hedge_funding_drag_apr_pct")) is not None and alloc > 0.0:
            hlp_hedge_metrics["cum_cost_usd"] = round(
                alloc * (_f(hlp_hedge_doc.get("est_hedge_funding_drag_apr_pct")) / 100.0) / 365.0, 4
            )
        elif _opt_f(hlp_hedge_doc.get("est_annual_funding_drag_usd")) is not None:
            hlp_hedge_metrics["cum_cost_usd"] = round(_f(hlp_hedge_doc.get("est_annual_funding_drag_usd")) / 365.0, 4)

        if scaled_net_d is not None or _opt_f(hlp_hedge_doc.get("residual_delta_usd")) is not None:
            hlp_hedge_metrics["residual_delta_usd"] = residual_d

    exec_te = _compute_execution_funnel_and_te(data_root, ov)
    venue_headroom = _compute_venue_margin_headroom(data_root, ov)
    evm_doc = (
        ov["hyperevm"]
        if isinstance(ov.get("hyperevm"), dict)
        else (
            ov["hyperevm_defi"]
            if isinstance(ov.get("hyperevm_defi"), dict)
            else _read_json(data_root / "hl_hyperevm_defi" / "snapshot.json")
        )
    )
    evm_chain = evm_doc["chain"] if isinstance(evm_doc, dict) and isinstance(evm_doc.get("chain"), dict) else {}
    rpc_p95 = (
        _first_opt_f(
            evm_doc.get("rpc_latency_p95_ms"),
            evm_chain.get("rpc_latency_p95_ms"),
            evm_chain.get("rpc_latency_ms"),
            evm_doc.get("rpc_latency_ms"),
        )
        if isinstance(evm_doc, dict)
        else None
    )

    # 10 new Prometheus alert metrics inputs (canonical helper shared with Doctor INV-04)
    position_excess_roe = [
        {
            "strategy": item["strategy"],
            "coin": item["coin"],
            "excess_roe_pct": item["excess_roe_pct"],
        }
        for item in iter_open_positions_excess_roe(
            data_root,
            overview=ov,
            tier0_apr_pct=tier0_apr,
        )
    ]

    mm_diag = build_mm_diagnostics_payload(data_root)
    gates_doc = build_gates_diagnostics_payload(data_root, window="24h", histories=histories)
    gate_pass_rate_24h: dict[str, float] = {}
    for sk, sinfo in (gates_doc.get("by_strategy") or {}).items():
        if isinstance(sinfo, dict) and sinfo.get("pass_rate_pct") is not None:
            gate_pass_rate_24h[str(sinfo.get("strategy_id") or sk)] = _f(sinfo.get("pass_rate_pct"))

    tn_risk_doc = ov["testnet_risk"] if isinstance(ov.get("testnet_risk"), dict) else (_read_json(data_root / "hl_testnet_risk" / "latest.json") or {})
    live_residual_delta_pct: dict[str, float] = {}
    if isinstance(tn_risk_doc, dict) and tn_risk_doc:
        nd_pct = extract_testnet_net_delta_pct(tn_risk_doc)
        if nd_pct is not None:
            live_residual_delta_pct["testnet"] = nd_pct

    doctor_doc = build_doctor_diagnostics_payload(
        data_root,
        window="24h",
        overview=ov,
        analytics=analytics,
        trades_payload={"trades": _diagnostic_trade_rows(data_root, tier0_apr, ov, histories=histories)},
        autopilot_attr=ap_attr,
        mm_diag=mm_diag,
        include_deploy_epochs=False,
    )

    bridge = build_live_reconciliation_bridge_payload(data_root, window="7d")
    return {
        "gate_rejections": gate_rejections,
        "trade_exits": trade_exits,
        "hold_hours_by_strategy": hold_hours_by_strategy,
        "strategy_ratios": strategy_ratios,
        "sleeve_stats": sleeve_stats,
        "autopilot_attribution": ap_attr,
        "micro_alpha_metrics": micro_alpha_metrics,
        "hlp_hedge_metrics": hlp_hedge_metrics,
        "venue_margin_headroom_pct": venue_headroom,
        "hyperevm_rpc_latency_p95_ms": rpc_p95,
        "doctor_summary": doctor_doc.get("summary") or {},
        "doctor_checks": [{"check_id": c.get("check_id"), "status": c.get("status")} for c in doctor_doc.get("checks") or []],
        "invariants_summary": doctor_doc.get("invariants_summary") or {},
        "position_excess_roe_vs_tier0": position_excess_roe,
        "sleeve_idle_uninvested_cash_usd": {
            canonical_strategy_id(k): v.get("idle_cash_usd", 0.0)
            for k, v in sleeve_stats.items()
            if isinstance(v, dict)
        },
        "trade_premature_exits_24h": premature_exits_24h,
        "mm_diagnostics_metrics": {
            "tkan_active_ic_by_coin": (mm_diag.get("tkan_health") or {}).get("ic_by_coin") or {},
            "active_quoting_ratio": mm_diag.get("active_quoting_ratio"),
            "horizon_to_calib_ratio": (mm_diag.get("horizon_calibration_audit") or {}).get("horizon_to_calib_ratio"),
        },
        "autopilot_target_jump_turnover_24h_pct": ap_attr.get("target_jump_turnover_24h_pct"),
        "autopilot_unattributed_pnl_abs_usd": round(abs(_f(ap_attr.get("unattributed_pnl_usd"))), 2),
        "live_unhedged_residual_delta_pct": live_residual_delta_pct,
        # Windowed paper-vs-live gap for hl_quant_paper_vs_live_shortfall_bps.
        "reconciliation_bridge": {
            k: bridge.get(k) for k in ("window", "window_applied", "total_tracking_diff_bps", "data_completeness")
        },
        "gate_pass_rate_24h_pct": gate_pass_rate_24h,
        **exec_te,
    }
