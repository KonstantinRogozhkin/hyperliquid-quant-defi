"""Quantitative System Invariants (INV-01..INV-12), Overview Diagnostics & Domain SLA Checks.

Evaluates 12 strict mathematical business invariants in-memory over existing JSON/Parquet
snapshots (<20 ms, zero external HTTP/DB calls) so silent alpha leaks, autopilot ping-pong
churn, cron phase drift, dormant ML models, and trapped testnet collateral surface immediately
in ``GET /api/v1/diagnostics/doctor``, ``GET /api/v1/overview``, ``GET /api/v1/scheduler/status``,
and ``GET /api/v1/metrics``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.domain.mm_universe import is_mm_idle
from hl_quant.diagnostics.data_gaps import find_data_gaps, mark_unverified
from hl_quant.diagnostics.health_sla import (
    _ALL_PAPER_SLEEVE_FOLDERS as _ALL_PAPER_SLEEVE_FOLDERS,
    _CARRY_SLEEVE_FOLDERS as _CARRY_SLEEVE_FOLDERS,
    _DIRECTIONAL_OR_RV_SLEEVES as _DIRECTIONAL_OR_RV_SLEEVES,
    _JOB_ARTIFACT_KEY as _JOB_ARTIFACT_KEY,
    _MARKET_NEUTRAL_SLEEVES as _MARKET_NEUTRAL_SLEEVES,
    _f as _f,
    _get_job_specs_by_name as _get_job_specs_by_name,
    _opt_f as _opt_f,
    _parse_cron_expr_minutes_hours as _parse_cron_expr_minutes_hours,
    _parse_cron_field as _parse_cron_field,
    _parse_utc_dt as _parse_utc_dt,
    build_mm_feature_health as build_mm_feature_health,
    build_testnet_alo_diagnostics as build_testnet_alo_diagnostics,
    compute_job_phase_sla as compute_job_phase_sla,
)
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.sleeve_trades import TAIL_SWEEP_TRIGGER


def _make_invariant(
    inv_id: str,
    *,
    code: str,
    status: str,
    severity: str,
    component: str,
    formula: str,
    message: str,
    metric_value: Any,
    threshold: Any,
    evidence: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": inv_id,
        "code": code,
        "status": status,
        "severity": severity,
        "component": component,
        "formula": formula,
        "message": message,
        "metric_value": metric_value,
        "threshold": threshold,
        "evidence": evidence or {},
    }
    if extra:
        item.update(extra)
    return item


def _to_anomaly_entry(inv: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": inv["id"],
        "code": inv["code"],
        "severity": inv["severity"],
        "component": inv["component"],
        "message": inv["message"],
        "metric_value": inv["metric_value"],
        "threshold": inv["threshold"],
    }
    for extra_k in ("uncalibrated_active", "calibrated_but_halted", "metric_name", "metric_unit", "sample_scope"):
        if extra_k in inv:
            out[extra_k] = inv[extra_k]
    return out


def anomaly_from_check(check: dict[str, Any], *, code: str, component: str) -> dict[str, Any]:
    """The ``active_anomalies`` entry of a Doctor check in WARN."""
    return {
        "id": check["check_id"],
        "code": code,
        "severity": "warning",
        "component": component,
        "message": check["summary"],
        **{key: check[key] for key in ("metric_value", "threshold", "category", "summary", "affected_strategies")},
    }


def complete_anomaly_entries(entries: list[Any]) -> list[dict[str, Any]]:
    """Entries that always fit ``api.schemas.ActiveAnomalyModel``.

    One entry without a required text would turn the whole Doctor answer into HTTP 500, so a missing or
    non-text field is filled in here and the anomaly stays visible.
    """
    out: list[dict[str, Any]] = []
    for raw in entries:
        entry = dict(raw) if isinstance(raw, dict) else {"message": str(raw)}
        code = str(entry.get("code") or entry.get("id") or "UNKNOWN_ANOMALY")
        out.append(
            {
                **entry,
                "id": str(entry["id"]) if entry.get("id") is not None else None,
                "code": code,
                "severity": str(entry.get("severity") or "warning"),
                "component": str(entry.get("component") or entry.get("category") or "unknown"),
                "message": str(entry.get("message") or entry.get("summary") or code),
            }
        )
    return out


def utf8_safe(value: Any) -> Any:
    """``value`` without lone surrogates: half of an emoji in a vendor's name fails the encoding of the whole answer."""
    if isinstance(value, str):
        return value if value.isascii() else value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {utf8_safe(k): utf8_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [utf8_safe(v) for v in value]
    return value


def evaluate_system_invariants(
    data_root: Path,
    *,
    window: str = "24h",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    trades_payload: dict[str, Any] | None = None,
    autopilot_attr: dict[str, Any] | None = None,
    mm_diag: dict[str, Any] | None = None,
    now_ms: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all 12 mathematical System Invariants (INV-01..INV-12).

    Returns ``(invariants, invariants_summary, active_anomalies)``.
    """
    from hl_quant.diagnostics.churn import evaluate_churn
    from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep
    from hl_quant.hl_diagnostics_doctor import (
        canonical_strategy_id,
        resolve_deploy_epoch,
        resolve_tier0_benchmark_apr,
        resolve_window_cutoff_ms,
    )

    eff_now_ms = int(now_ms if now_ms and now_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    cutoff_24h_ms = eff_now_ms - 86_400_000
    ov = overview or {}
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, now_ms=eff_now_ms, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=ov)

    # Load Autopilot attribution (or reuse passed)
    ap_attr = autopilot_attr
    if not isinstance(ap_attr, dict):
        from hl_quant.hl_telemetry_diagnostics import build_autopilot_attribution_payload

        ap_attr = build_autopilot_attribution_payload(
            data_root,
            overview=ov,
            analytics=analytics,
            window=norm_window,
            now_ms=eff_now_ms,
            build_sha=build_sha,
            built_at=built_at,
            epoch_id=epoch_id,
        )
    ap_state = (
        ov["autopilot"]
        if isinstance(ov.get("autopilot"), dict)
        else (read_json_safe(portfolio_store(data_root).state) or {})
    )
    has_ap = bool(ap_state)

    if not isinstance(trades_payload, dict) or not isinstance(trades_payload.get("trades"), list):
        from hl_quant.diagnostics.telemetry.trade_extraction import _diagnostic_trade_rows

        trades_payload = {"trades": _diagnostic_trade_rows(data_root, tier0_apr, ov)}

    closed_by_strat: dict[str, list[dict[str, Any]]] = {}
    closed_by_strat_itd: dict[str, list[dict[str, Any]]] = {}
    open_trades: list[dict[str, Any]] = []
    for trade in trades_payload["trades"]:
        if not isinstance(trade, dict):
            continue
        if str(trade.get("status", "closed")).lower() == "open":
            open_trades.append(trade)
            continue
        sid = canonical_strategy_id(trade.get("strategy_id") or trade.get("strategy"))
        if sid:
            closed_by_strat_itd.setdefault(sid, []).append(trade)
            if cutoff_ms <= 0 or int(_f(trade.get("closed_at_ms") or trade.get("opened_at_ms"))) >= cutoff_ms:
                closed_by_strat.setdefault(sid, []).append(trade)

    invariants: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ INV-01
    # |autopilot_unattributed_pnl| < 0.02 * |gross_pnl| + $5
    unattr_pnl = _f(ap_attr.get("unattributed_pnl_usd"))
    recon = dict_or_empty(ap_attr.get("reconciliation"))
    sum_sleeve_pnl = _f(
        recon.get("sum_sleeve_pnl_usd"),
        sum(_f(s.get("pnl_itd_usd")) for s in (ap_attr.get("sleeves") or []) if isinstance(s, dict)),
    )
    inv01_thresh = round(0.02 * abs(sum_sleeve_pnl) + 5.0, 2)
    inv01_fail = has_ap and abs(unattr_pnl) >= inv01_thresh
    invariants.append(
        _make_invariant(
            "INV-01",
            code="AUTOPILOT_UNATTRIBUTED_PNL_DRIFT",
            status="FAIL" if inv01_fail else "PASS",
            severity="critical" if inv01_fail else "ok",
            component="autopilot",
            formula="|autopilot_unattributed_pnl| < 0.02 * |gross_pnl| + $5",
            message=(
                f"Autopilot unattributed PnL ${unattr_pnl:+.2f} exceeds tolerance ±${inv01_thresh:.2f} (gross sleeve PnL ${sum_sleeve_pnl:+.2f})"
                if inv01_fail
                else f"Autopilot accounting reconciled within ±${inv01_thresh:.2f} (unattributed ${unattr_pnl:+.2f})"
            ),
            metric_value=round(unattr_pnl, 2),
            threshold=inv01_thresh,
            evidence={"unattributed_pnl_usd": round(unattr_pnl, 2), "sum_sleeve_pnl_usd": round(sum_sleeve_pnl, 2)},
        )
    )

    # ------------------------------------------------------------------ INV-02
    # rebalance_turnover_24h < 0.5 * NAV and no weight reversal within <6h
    rebalances = [r for r in (ap_attr.get("rebalances") or []) if isinstance(r, dict)]
    ap_last_tick_ms = int(_f(ap_state.get("last_tick_ms"), 0.0))
    ap_cutoff_24h_ms = (ap_last_tick_ms - 86_400_000) if ap_last_tick_ms > 0 else cutoff_24h_ms
    eff_inv02_cutoff_ms = (
        max(ap_cutoff_24h_ms, cutoff_ms)
        if (norm_window == "since_deploy" and cutoff_ms > 0)
        else ap_cutoff_24h_ms
    )
    # Tail sweeps are not rotations, and their cost is already in ``overlay_cost_24h`` below.
    rebal_24h = [
        r
        for r in rebalances
        if int(_f(r.get("ts_ms"))) >= eff_inv02_cutoff_ms and r.get("trigger_reason") != TAIL_SWEEP_TRIGGER
    ]
    ap_nav = max(_f(ap_state.get("gross_equity_usd"), _f(ap_state.get("starting_capital_usd"), 250_000.0)), 1.0)
    turnover_24h_usd = round(sum(max(0.0, _f(r.get("turnover_usd"))) for r in rebal_24h), 2)
    rebal_cost_from_log = sum(abs(_f(r.get("cost_usd"))) for r in rebal_24h)
    overlay_cost_24h = 0.0
    ticks_rebal_cost_24h = 0.0
    window_pnl_24h_usd: float | None = None
    ap_ticks_path = portfolio_store(data_root).ticks
    if ap_ticks_path.is_file():
        try:
            from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
            from hl_quant.domain.share_history import fund_ledger

            ap_tdf = _read_parquet_cached(ap_ticks_path)
            if ap_tdf is not None and not ap_tdf.empty:
                ts_c = "tick_ms" if "tick_ms" in ap_tdf.columns else ("ts_ms" if "ts_ms" in ap_tdf.columns else None)
                if ts_c is not None:
                    df_w = ap_tdf[ap_tdf[ts_c].astype(float) >= float(eff_inv02_cutoff_ms)]
                    if not df_w.empty:
                        ov_col = next(
                            (c for c in ("overlay_rebal_cost_usd", "tick_overlay_rebal_cost_usd") if c in df_w.columns),
                            None,
                        )
                        explicit_ov = float(df_w[ov_col].fillna(0.0).abs().sum()) if ov_col is not None else 0.0
                        non_rebal_cost = 0.0
                        if "rebalance_cost_usd" in df_w.columns:
                            ticks_rebal_cost_24h = float(df_w["rebalance_cost_usd"].fillna(0.0).abs().sum())
                            if "rebalanced" in df_w.columns:
                                non_reb_mask = ~df_w["rebalanced"].fillna(False).astype(bool)
                                non_rebal_cost = float(df_w.loc[non_reb_mask, "rebalance_cost_usd"].fillna(0.0).abs().sum())
                        overlay_cost_24h = max(explicit_ov, non_rebal_cost)
                ledger = fund_ledger(ap_tdf, ap_state)
                bounds = ledger.bounds(eff_inv02_cutoff_ms) if ledger else None
                if bounds is not None:
                    window_pnl_24h_usd = round(bounds[1] - bounds[0], 2)
        except Exception:
            pass
    rebal_cost_24h = round(max(rebal_cost_from_log + overlay_cost_24h, ticks_rebal_cost_24h), 2)
    ping_pong_events = [r for r in rebal_24h if r.get("reverses_previous_rebalance_within_6h") is True]
    inv02_thresh = round(0.5 * ap_nav, 2)
    # One-way low-cost policy/onboarding rebalances with 0 reversals and <=5 bps total fee impact
    # are structural allocation shifts rather than ping-pong churn (warn when >1 shift, fail on reversals or high burn).
    single_low_cost_deploy = (
        len(rebal_24h) == 1
        and not ping_pong_events
        and rebal_cost_24h <= max(25.0, 0.0005 * ap_nav)
    )
    multi_low_cost_policy_shift = (
        len(rebal_24h) >= 2
        and not ping_pong_events
        and rebal_cost_24h <= max(25.0, 0.0005 * ap_nav)
    )
    inv02_fail = has_ap and (
        bool(ping_pong_events)
        or (turnover_24h_usd >= inv02_thresh and not single_low_cost_deploy and not multi_low_cost_policy_shift)
    )
    inv02_warn = has_ap and (not inv02_fail) and (turnover_24h_usd >= inv02_thresh and multi_low_cost_policy_shift)
    span_min = 0.0
    if len(rebal_24h) >= 2:
        ts_sorted = sorted(int(_f(r.get("ts_ms"))) for r in rebal_24h if int(_f(r.get("ts_ms"))) > 0)
        if len(ts_sorted) >= 2:
            span_min = round((ts_sorted[-1] - ts_sorted[0]) / 60_000.0, 0)
    pnl_24h_label = f"${window_pnl_24h_usd:.2f}" if window_pnl_24h_usd is not None else "n/a"
    invariants.append(
        _make_invariant(
            "INV-02",
            code="AUTOPILOT_PING_PONG_CHURN",
            status="FAIL" if inv02_fail else ("WARN" if inv02_warn else "PASS"),
            severity="critical" if inv02_fail else ("warning" if inv02_warn else "ok"),
            component="autopilot",
            formula="rebalance_turnover_24h < 0.5 * NAV and no reversal within 6h",
            message=(
                f"{len(rebal_24h)} rebalances in {span_min:.0f}m (${turnover_24h_usd / 1000.0:.1f}k turnover); "
                f"rebalance cost (${rebal_cost_24h:.2f}) vs 24h net PnL ({pnl_24h_label}); "
                f"{len(ping_pong_events)} ping-pong reversal(s) <6h"
                if (inv02_fail or inv02_warn)
                else f"Autopilot 24h rebalance turnover ${turnover_24h_usd:,.2f} < ${inv02_thresh:,.2f} with zero <6h reversals"
            ),
            metric_value=turnover_24h_usd,
            threshold=inv02_thresh,
            evidence={
                "rebalances_24h_count": len(rebal_24h),
                "turnover_24h_usd": turnover_24h_usd,
                "rebalance_cost_24h_usd": rebal_cost_24h,
                "overlay_rebal_cost_24h_usd": round(overlay_cost_24h, 2),
                "window_pnl_24h_usd": window_pnl_24h_usd,
                "ping_pong_reversals_count": len(ping_pong_events),
            },
        )
    )

    # ------------------------------------------------------------------ INV-03
    # hlp_savings_reserve locked principal does not decrease before 96h lockup expires
    hlp_violations: list[dict[str, Any]] = []
    last_hlp_inc_ms = int(_f(ap_state.get("hlp_last_deposit_ts_ms"), 0.0))
    ap_gross_eq_inv03 = max(
        _f(ap_state.get("gross_equity_usd"), 0.0),
        _f(ap_state.get("net_equity_usd"), 0.0),
        _f(ap_state.get("starting_capital_usd"), 0.0),
    )
    ap_hlp_tranches: list[tuple[int, float]] = []
    raw_ap_tranches = ap_state.get("hlp_tranches")
    if isinstance(raw_ap_tranches, list):
        for tr_item in raw_ap_tranches:
            if not isinstance(tr_item, dict):
                continue
            tr_ts = int(_f(tr_item.get("ts_ms"), 0.0))
            tr_amt = _f(tr_item.get("amount_usd"), 0.0)
            if tr_ts > 0 and tr_amt > 1e-6:
                ap_hlp_tranches.append((tr_ts, tr_amt))
    hlp_dust_usd = max(10.0, 0.0005 * ap_gross_eq_inv03) if ap_gross_eq_inv03 > 0.0 else 10.0
    # Inspect the full unbounded rebalances.parquet so window-filtered attribution (e.g. 24h)
    # can never hide a material (>0.5%) HLP deposit that occurred 24h–96h before a withdrawal.
    full_rebal_earliest_ms: int | None = None
    full_material_hlp_inc_ms: list[int] = []
    ap_rebal_path = portfolio_store(data_root).rebalances
    if ap_rebal_path.is_file():
        try:
            from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

            full_rdf = _read_parquet_cached(ap_rebal_path)
            if full_rdf is not None and not full_rdf.empty:
                for rec in full_rdf.to_dict(orient="records"):
                    rec_ts = int(_f(rec.get("tick_ms"), _f(rec.get("ts_ms"))))
                    if rec_ts <= 0:
                        continue
                    if full_rebal_earliest_ms is None or rec_ts < full_rebal_earliest_ms:
                        full_rebal_earliest_ms = rec_ts
                    raw_bw = rec.get("before_weights_json")
                    raw_aw = rec.get("after_weights_json")
                    bw_rec = json.loads(raw_bw) if isinstance(raw_bw, str) and raw_bw.startswith("{") else (raw_bw if isinstance(raw_bw, dict) else None)
                    aw_rec = json.loads(raw_aw) if isinstance(raw_aw, str) and raw_aw.startswith("{") else (raw_aw if isinstance(raw_aw, dict) else None)
                    if isinstance(bw_rec, dict) and isinstance(aw_rec, dict):
                        if _f(aw_rec.get("hlp_savings_reserve")) > _f(bw_rec.get("hlp_savings_reserve")) + 0.005:
                            full_material_hlp_inc_ms.append(rec_ts)
        except Exception:
            full_rebal_earliest_ms = None
            full_material_hlp_inc_ms = []
    # Sort all rebalances chronologically to detect early redemptions of locked principal
    rebal_chrono = sorted(rebalances, key=lambda r: int(_f(r.get("ts_ms"))))
    for r in rebal_chrono:
        r_ts = int(_f(r.get("ts_ms")))
        bw = dict_or_empty(r.get("before_weights"))
        aw = dict_or_empty(r.get("after_weights"))
        if not bw or not aw:
            continue
        b_hlp = _f(bw.get("hlp_savings_reserve"))
        a_hlp = _f(aw.get("hlp_savings_reserve"))
        rem_h = _opt_f(r.get("hlp_lockup_remaining_hours"))
        locked_w_before = _opt_f(r.get("hlp_locked_weight_before"))
        if a_hlp > b_hlp + 0.005 and r_ts > 0:
            last_hlp_inc_ms = r_ts
            full_material_hlp_inc_ms.append(r_ts)
        elif a_hlp < b_hlp - 0.005:
            # Metrics reuse ITD attribution. Keep earlier deposits for the 96h
            # lock calculation, but only count withdrawals in the requested window.
            if 0 < r_ts < cutoff_ms:
                continue
            lock_rem = rem_h
            if lock_rem is None and last_hlp_inc_ms > 0 and r_ts > last_hlp_inc_ms:
                lock_rem = max(0.0, 96.0 - (r_ts - last_hlp_inc_ms) / 3_600_000.0)
            if lock_rem is not None and lock_rem > 0.0:
                # 1. Explicit FIFO locked-weight telemetry: only fail if withdrawal dipped below locked tranches.
                if locked_w_before is not None:
                    if a_hlp >= locked_w_before - 0.005:
                        continue
                # 2. Legacy rebalance rows without hlp_locked_weight_before: only exempt when unbounded
                #    rebalances.parquet covers >=96h before r_ts with ZERO material (>0.5%) HLP deposits
                #    in (r_ts - 96h, r_ts] AND state still holds the untouched dust tranche matching lock_rem.
                elif (
                    ap_hlp_tranches
                    and ap_gross_eq_inv03 > 0.0
                    and r_ts > 0
                    and full_rebal_earliest_ms is not None
                    and full_rebal_earliest_ms <= r_ts - 96 * 3_600_000
                    and not any(
                        (r_ts - 96 * 3_600_000) < inc_ts <= r_ts
                        for inc_ts in full_material_hlp_inc_ms
                    )
                ):
                    locked_at_r = [
                        (t_ts, t_amt)
                        for t_ts, t_amt in ap_hlp_tranches
                        if t_ts <= r_ts and 0.0 < (96.0 - (r_ts - t_ts) / 3_600_000.0) <= 96.0
                    ]
                    if locked_at_r:
                        newest_rem_h = max(0.0, 96.0 - (r_ts - max(t_ts for t_ts, _ in locked_at_r)) / 3_600_000.0)
                        locked_usd_at_r = sum(t_amt for _, t_amt in locked_at_r)
                        locked_w_at_r = locked_usd_at_r / ap_gross_eq_inv03
                        if (
                            abs(newest_rem_h - lock_rem) <= 0.25
                            and locked_usd_at_r <= hlp_dust_usd
                            and a_hlp >= locked_w_at_r - 0.005
                        ):
                            continue
                hlp_violations.append(
                    {
                        "date": r.get("date"),
                        "before_weight": round(b_hlp, 4),
                        "after_weight": round(a_hlp, 4),
                        "hlp_lockup_remaining_hours": round(lock_rem, 2),
                        **(
                            {"hlp_locked_weight_before": round(locked_w_before, 4)}
                            if locked_w_before is not None
                            else {}
                        ),
                    }
                )
    inv03_fail = bool(hlp_violations)
    invariants.append(
        _make_invariant(
            "INV-03",
            code="HLP_LOCKUP_EARLY_REDEMPTION",
            status="FAIL" if inv03_fail else "PASS",
            severity="critical" if inv03_fail else "ok",
            component="autopilot",
            formula="hlp_savings_reserve weight does not decrease before 96h lockup expires",
            message=(
                f"HLP weight reduced prematurely ({hlp_violations[-1]['before_weight']:.4f} -> {hlp_violations[-1]['after_weight']:.4f}) "
                f"with {hlp_violations[-1]['hlp_lockup_remaining_hours']:.1f}h lockup remaining"
                if inv03_fail
                else "No early HLP 96h lockup redemptions detected"
            ),
            metric_value=len(hlp_violations),
            threshold=0,
            evidence={"violations": hlp_violations[-5:]},
        )
    )

    # ------------------------------------------------------------------ INV-04
    # All open carry positions (including Boros): live_locked_roe >= tier0_apr - 0.5%
    # Uses canonical helper shared with Prometheus /metrics so both surfaces stay identical.
    from hl_quant.hl_telemetry_diagnostics import iter_open_positions_excess_roe

    # Read each ledger once for both the open book and the entry-time boundary.
    ov = dict(ov)
    carry_starts: dict[str, int] = {}
    for sid, folder in _CARRY_SLEEVE_FOLDERS:
        if not isinstance(ov.get(sid), dict):
            ov[sid] = read_json_safe(data_root / folder / "state.json") or {}
        start = int(_f(dict_or_empty(ov[sid].get("carry_forward")).get("start_ms")))
        if 0 < start <= eff_now_ms:
            carry_starts[sid] = start

    neg_roe_positions: list[dict[str, Any]] = [
        item
        for item in iter_open_positions_excess_roe(
            data_root,
            overview=ov,
            tier0_apr_pct=tier0_apr,
        )
        if item["excess_roe_vs_tier0_pct"] < -0.5
    ]
    inv04_fail = bool(neg_roe_positions)
    worst_inv04 = min(neg_roe_positions, key=lambda x: x["excess_roe_vs_tier0_pct"]) if neg_roe_positions else None
    inv04_comp = worst_inv04["strategy_id"] if worst_inv04 else "carry"
    # A rate gap estimates gross opportunity cost at today's rates, not realized PnL.
    # Weight over ALL breaches before limiting the display to ten examples.
    locked = math.fsum(x["total_locked_capital_usd"] for x in neg_roe_positions)
    annual = math.fsum(x["total_locked_capital_usd"] * x["gross_roe_on_locked_pct"] for x in neg_roe_positions)
    daily_gap = (locked * tier0_apr - annual) / 36_500
    for item in neg_roe_positions:
        item["estimated_tier0_gap_usd_per_day"] = round(
            item["total_locked_capital_usd"] * (tier0_apr - item["gross_roe_on_locked_pct"]) / 36_500, 6
        )
    neg_roe_positions.sort(key=lambda item: -item["estimated_tier0_gap_usd_per_day"])
    inv04_pairs = ", ".join(x["pair"] for x in neg_roe_positions[:4])
    evidence04: dict[str, Any] = {"positions": neg_roe_positions[:10]}
    roe_text = "locked capital unavailable"
    if locked > 0:
        weighted = annual / locked
        roe_text = f"{weighted:.2f}% capital-weighted gross ROE vs {tier0_apr:.2f}% Tier-0 (estimated gap ${daily_gap:.2f}/day)"
        evidence04.update(
            position_count=len(neg_roe_positions),
            total_locked_capital_usd=round(locked, 2),
            weighted_gross_roe_pct=round(weighted, 4),
            estimated_tier0_gap_usd_per_day=round(daily_gap, 6),
        )
    invariants.append(
        _make_invariant(
            "INV-04",
            code="NEGATIVE_EXCESS_ROE_OPEN_POS",
            status="FAIL" if inv04_fail else "PASS",
            severity="warning" if inv04_fail else "ok",
            component=inv04_comp,
            formula="live_locked_roe_pct >= tier0_apr - 0.5%",
            message=(
                f"{len(neg_roe_positions)} open position(s) below threshold ({inv04_pairs}), {roe_text}"
                if inv04_fail
                else f"All open carry positions earn within 0.5% of or above Tier-0 ({tier0_apr:.2f}%)"
            ),
            metric_value=worst_inv04["excess_roe_vs_tier0_pct"] if worst_inv04 else 0.0,
            threshold=-0.5,
            evidence=evidence04,
        )
    )

    # ------------------------------------------------------------------ INV-05
    # Expiry positions (Boros): min_payback_h <= 0.6 * ttm_h
    boros_ttm_breaches: list[dict[str, Any]] = []
    boros_legacy_breaches_excluded = 0
    boros_st = ov["boros_paper"] if isinstance(ov.get("boros_paper"), dict) else (read_json_safe(data_root / "hl_boros_paper" / "state.json") or {})
    for mid, pos in ((boros_st.get("positions") or {}).items() if isinstance(boros_st.get("positions"), dict) else ()):
        if not isinstance(pos, dict):
            continue
        pos_opened_ms = int(_f(pos.get("opened_ms"), 0))
        is_pre_deploy_open = norm_window == "since_deploy" and cutoff_ms > 0 and pos_opened_ms > 0 and pos_opened_ms < cutoff_ms
        ttm_h = _opt_f(pos.get("hours_to_maturity_at_entry"))
        if ttm_h is None and _opt_f(pos.get("entry_days_to_maturity")) is not None:
            ttm_h = _f(pos.get("entry_days_to_maturity")) * 24.0
        if ttm_h is None:
            ttm_h = _opt_f(pos.get("hours_to_maturity"))
        if ttm_h is None and _opt_f(pos.get("days_to_maturity")) is not None:
            ttm_h = _f(pos.get("days_to_maturity")) * 24.0
        pb_h = _opt_f(pos.get("min_payback_hours_at_entry"))
        if pb_h is None and _opt_f(pos.get("breakeven_days")) is not None:
            pb_h = _f(pos.get("breakeven_days")) * 24.0
        if ttm_h is not None and ttm_h > 0.0 and pb_h is not None and pb_h > 0.6 * ttm_h:
            if is_pre_deploy_open:
                boros_legacy_breaches_excluded += 1
                continue
            boros_ttm_breaches.append(
                {
                    "symbol": str(pos.get("symbol") or mid),
                    "status": "open",
                    "min_payback_h": round(pb_h, 1),
                    "ttm_h": round(ttm_h, 1),
                    "ratio": round(pb_h / ttm_h, 2),
                }
            )
    for t in closed_by_strat.get("boros_paper", []):
        eda = dict_or_empty(t.get("entry_decision_audit"))
        ed = dict_or_empty(t.get("exit_diagnostics"))
        ttm_h = _opt_f(eda.get("hours_to_maturity_at_entry"))
        if ttm_h is None and _opt_f(t.get("days_to_maturity")) is not None:
            ttm_h = _f(t.get("days_to_maturity")) * 24.0
        pb_h = _opt_f(ed.get("min_payback_hours_at_entry"))
        if (eda.get("payback_exceeds_maturity") is True) or (
            ttm_h is not None and ttm_h > 0.0 and pb_h is not None and pb_h > 0.6 * ttm_h
        ):
            boros_ttm_breaches.append(
                {
                    "symbol": str(t.get("pair") or ""),
                    "status": "closed",
                    "min_payback_h": round(pb_h, 1) if pb_h is not None else None,
                    "ttm_h": round(ttm_h, 1) if ttm_h is not None else None,
                    "ratio": round(pb_h / ttm_h, 2) if (pb_h is not None and ttm_h and ttm_h > 0) else None,
                }
            )
    inv05_fail = bool(boros_ttm_breaches)
    worst_b = max(boros_ttm_breaches, key=lambda x: _f(x.get("ratio"), 99.0)) if boros_ttm_breaches else None
    invariants.append(
        _make_invariant(
            "INV-05",
            code="BOROS_PAYBACK_EXCEEDS_MATURITY",
            status="FAIL" if inv05_fail else "PASS",
            severity="critical" if inv05_fail else "ok",
            component="boros_paper",
            formula="min_payback_h <= 0.6 * ttm_h",
            message=(
                f"{len(boros_ttm_breaches)} Boros position(s) exceed 60% TTM payback cap "
                f"(e.g. {worst_b['symbol']}: payback={worst_b['min_payback_h']}h vs TTM={worst_b['ttm_h']}h)"
                if (inv05_fail and worst_b)
                else "All Boros expiry positions satisfy min_payback_h <= 0.6 * ttm_h"
            ),
            metric_value=worst_b["ratio"] if worst_b else 0.0,
            threshold=0.6,
            evidence={"breaches": boros_ttm_breaches[:8], "legacy_open_breaches_excluded": boros_legacy_breaches_excluded},
        )
    )

    # ------------------------------------------------------------------ INV-06
    invariants.append(_make_invariant(
        "INV-06",
        **evaluate_churn(norm_window, closed_by_strat, closed_by_strat_itd, _DIRECTIONAL_OR_RV_SLEEVES, carry_starts=carry_starts),
    ))

    # ------------------------------------------------------------------ INV-07
    # :00 event trades opened_lag_sec in [-300, -5]
    ma_phase_bad: list[dict[str, Any]] = []
    seen_ma_open: set[str] = set()
    for t in [*closed_by_strat.get("micro_alpha_paper", []), *[x for x in open_trades if canonical_strategy_id(x.get("strategy_id") or x.get("strategy")) == "micro_alpha_paper"]]:
        if str(t.get("status") or "") == "open" and norm_window == "since_deploy" and cutoff_ms > 0:
            t_op_ms = int(_f(t.get("opened_at_ms"), 0))
            if t_op_ms > 0 and t_op_ms < cutoff_ms:
                continue
        lag = _opt_f((t.get("event_timing") or {}).get("opened_lag_sec"))
        if lag is None:
            continue
        if str(t.get("status") or "") == "open":
            seen_ma_open.add(str(t.get("pair") or ""))
        if lag < -300.0 or lag > -5.0:
            ma_phase_bad.append({"pair": t.get("pair"), "opened_lag_sec": lag})
    ma_st_inv7 = ov["micro_alpha_paper"] if isinstance(ov.get("micro_alpha_paper"), dict) else (read_json_safe(data_root / "hl_micro_alpha_paper" / "state.json") or {})
    for sp_k, sp_pos in ((ma_st_inv7.get("settlement_positions") or {}).items() if isinstance(ma_st_inv7.get("settlement_positions"), dict) else ()):
        if not isinstance(sp_pos, dict):
            continue
        if norm_window == "since_deploy" and cutoff_ms > 0:
            sp_op_ms = int(_f(sp_pos.get("opened_ms"), 0))
            if sp_op_ms > 0 and sp_op_ms < cutoff_ms:
                continue
        c_lbl = str(sp_pos.get("coin") or sp_k)
        if c_lbl in seen_ma_open:
            continue
        lag = _opt_f(sp_pos.get("opened_lag_sec"))
        if lag is not None and (lag < -300.0 or lag > -5.0):
            ma_phase_bad.append({"pair": c_lbl, "opened_lag_sec": lag})
    inv07_fail = bool(ma_phase_bad)
    any_post_hour = any(_f(x["opened_lag_sec"]) > 0.0 for x in ma_phase_bad)
    worst_lag = max(ma_phase_bad, key=lambda x: abs(_f(x["opened_lag_sec"])))["opened_lag_sec"] if ma_phase_bad else 0.0
    invariants.append(
        _make_invariant(
            "INV-07",
            code="EVENT_CRON_PHASE_ERROR",
            status="FAIL" if inv07_fail else "PASS",
            severity=("critical" if any_post_hour else "warning") if inv07_fail else "ok",
            component="micro_alpha_paper",
            formula="opened_lag_sec in [-300, -5] before :00 UTC",
            message=(
                f"{len(ma_phase_bad)} :00 settlement trade(s) opened outside [-300s, -5s] window (worst lag {worst_lag:+.1f}s)"
                if inv07_fail
                else "All :00 settlement trades opened inside pre-settlement window [-300s, -5s]"
            ),
            metric_value=round(float(worst_lag), 1),
            threshold="[-300, -5]",
            evidence={"offending_trades": ma_phase_bad[:8]},
        )
    )

    # ------------------------------------------------------------------ INV-08
    lb_by_sid: dict[str, dict[str, Any]] = {}
    if isinstance(analytics, dict):
        for r in analytics.get("leaderboard") or []:
            if isinstance(r, dict):
                cs = canonical_strategy_id(r.get("strategy_id") or r.get("id"))
                if cs:
                    lb_by_sid[cs] = r
    # Market Neutral sleeves: max_net_directional_pct_nav < 5%
    def _windowed_neutrality_peak(
        sid: str,
        st_doc: dict[str, Any],
        folder_name: str | None,
        min_ts_ms: int,
    ) -> tuple[float, float] | None:
        """Return (max_dir_pct, max_dir_usd) from post-cutoff ticks/state when available."""
        if min_ts_ms <= 0 or sid == "micro_alpha_paper":
            return None
        found = False
        peak_pct = 0.0
        peak_usd = 0.0
        if folder_name:
            ticks_p = data_root / folder_name / "ticks.parquet"
            if ticks_p.is_file():
                try:
                    from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

                    df_t = _read_parquet_cached(ticks_p)
                    if df_t is not None and not df_t.empty:
                        ts_col = "ts_ms" if "ts_ms" in df_t.columns else ("tick_ms" if "tick_ms" in df_t.columns else None)
                        if ts_col:
                            df_w = df_t[df_t[ts_col].astype(float) >= float(min_ts_ms)]
                            if not df_w.empty:
                                found = True
                                eq_col = "net_equity_usd" if "net_equity_usd" in df_w.columns else ("equity_usd" if "equity_usd" in df_w.columns else None)
                                for row in df_w.to_dict(orient="records"):
                                    eq_r = max(_f(row.get(eq_col), 25_000.0) if eq_col else 25_000.0, 1.0)
                                    nd_u = _opt_f(row.get("net_dollar_exposure_usd"))
                                    nd_p = _opt_f(row.get("net_delta_pct"))
                                    if nd_u is not None:
                                        u_val = abs(nd_u)
                                        p_val = (u_val / eq_r) * 100.0
                                    elif nd_p is not None:
                                        p_val = abs(nd_p)
                                        u_val = eq_r * (p_val / 100.0)
                                    else:
                                        continue
                                    if p_val > peak_pct:
                                        peak_pct = p_val
                                        peak_usd = u_val
                except Exception:
                    pass
        last_ms = int(_f(st_doc.get("last_tick_ms") or st_doc.get("observed_at_ms") or 0))
        if last_ms >= min_ts_ms:
            found = True
            eq_s = max(_f(st_doc.get("equity_usd"), 25_000.0), 1.0)
            rt_s = dict_or_empty(st_doc.get("risk_telemetry"))
            state_nd_u = _opt_f(st_doc.get("net_dollar_exposure_usd"))
            state_nd_p = _opt_f(st_doc.get("net_delta_pct"))
            rt_nd_p = _opt_f(rt_s.get("net_delta_pct"))
            if state_nd_u is not None:
                u_val = abs(state_nd_u)
                p_val = (u_val / eq_s) * 100.0
            elif state_nd_p is not None:
                p_val = abs(state_nd_p)
                u_val = eq_s * (p_val / 100.0)
            elif rt_nd_p is not None:
                p_val = abs(rt_nd_p)
                u_val = eq_s * (p_val / 100.0)
            else:
                pos_map = st_doc.get("positions")
                if isinstance(pos_map, dict) and pos_map:
                    signed_sum = 0.0
                    for p in pos_map.values():
                        if not isinstance(p, dict):
                            continue
                        sn = _opt_f(p.get("signed_notional_usd"))
                        if sn is not None:
                            signed_sum += sn
                        elif "spot_notional_usd" in p or "perp_notional_usd" in p:
                            sp_sign = -1.0 if str(p.get("direction") or "").strip().lower() == "reverse" else 1.0
                            signed_sum += sp_sign * (abs(_f(p.get("spot_notional_usd"))) - abs(_f(p.get("perp_notional_usd"))))
                        elif "notional_a_usd" in p or "notional_b_usd" in p:
                            sgn_a = _f(p.get("sign_a"), 1.0)
                            sgn_a = 1.0 if sgn_a >= 0.0 else -1.0
                            sgn_b = _opt_f(p.get("sign_b"))
                            sgn_b = (1.0 if sgn_b >= 0.0 else -1.0) if sgn_b is not None else -sgn_a
                            signed_sum += sgn_a * abs(_f(p.get("notional_a_usd"))) + sgn_b * abs(_f(p.get("notional_b_usd")))
                        elif "long_notional_usd" in p or "short_notional_usd" in p:
                            signed_sum += abs(_f(p.get("long_notional_usd"))) - abs(_f(p.get("short_notional_usd")))
                        elif "hl_notional_usd" in p or "other_notional_usd" in p or "cex_notional_usd" in p:
                            hl_s = _f(p.get("hl_sign"), 1.0)
                            hl_s = 1.0 if hl_s >= 0 else -1.0
                            hedge_leg = p.get("other_notional_usd") if "other_notional_usd" in p else p.get("cex_notional_usd")
                            signed_sum += hl_s * (abs(_f(p.get("hl_notional_usd"))) - abs(_f(hedge_leg)))
                        else:
                            ntl = _f(p.get("notional_usd"))
                            side_s = str(p.get("side") or "").strip().lower()
                            if side_s in {"short", "sell"}:
                                signed_sum -= abs(ntl)
                            elif side_s in {"long", "buy"}:
                                signed_sum += abs(ntl)
                    u_val = abs(signed_sum)
                    p_val = (u_val / eq_s) * 100.0
                else:
                    p_val = 0.0
                    u_val = 0.0
            if p_val > peak_pct:
                peak_pct = p_val
                peak_usd = u_val
        if not found:
            return None
        return round(peak_pct, 2), round(peak_usd, 2)

    mn_breaches: list[dict[str, Any]] = []
    folder_map = dict(_ALL_PAPER_SLEEVE_FOLDERS)
    for sid in _MARKET_NEUTRAL_SLEEVES:
        lb_row = lb_by_sid.get(sid)
        na = lb_row["neutrality_audit"] if isinstance(lb_row, dict) and isinstance(lb_row.get("neutrality_audit"), dict) else None
        folder = folder_map.get(sid)
        st = (ov[sid] if isinstance(ov.get(sid), dict) else (read_json_safe(data_root / folder / "state.json") if folder else None)) or {}
        win_peak = _windowed_neutrality_peak(sid, st, folder, cutoff_ms) if (norm_window == "since_deploy" and cutoff_ms > 0) else None
        if win_peak is not None:
            max_dir_pct, max_dir_usd = win_peak
            hedged = bool(na.get("is_hedged_structure", True)) if na is not None else True
        elif na is not None:
            max_dir_pct = _f(na.get("max_net_directional_pct_nav"))
            max_dir_usd = _f(na.get("max_net_directional_usd_24h"))
            hedged = bool(na.get("is_hedged_structure", True))
        else:
            # Direct lightweight check when analytics wasn't passed (e.g. direct unit call)
            eq_s = max(_f(st.get("equity_usd"), 25_000.0), 1.0)
            max_dir_usd = 0.0
            hedged = True
            if sid == "micro_alpha_paper":
                # Check open positions & settlement_positions + 24h closed unhedged trades
                unh_open = 0.0
                for p in (st.get("positions") or {}).values() if isinstance(st.get("positions"), dict) else ():
                    if isinstance(p, dict) and p.get("status") == "open":
                        unh_open += abs(_f(p.get("notional_usd")))
                        hedged = False
                for sp_p in (st.get("settlement_positions") or {}).values() if isinstance(st.get("settlement_positions"), dict) else ():
                    if isinstance(sp_p, dict):
                        if not bool(sp_p.get("beta_hedged", False)):
                            unh_open += abs(_f(sp_p.get("notional_usd")))
                            hedged = False
                        else:
                            unh_open += abs(_f(sp_p.get("unhedged_beta_usd")))
                unh_24h = 0.0
                for tr in closed_by_strat.get("micro_alpha_paper", []):
                    u_b = _opt_f((tr.get("event_timing") or {}).get("avg_unhedged_beta_usd"))
                    if u_b is not None and u_b > 0.0:
                        unh_24h += u_b
                        hedged = False
                max_dir_usd = max(unh_open, unh_24h, _f(st.get("avg_unhedged_beta_usd")))
            else:
                rt_s = dict_or_empty(st.get("risk_telemetry"))
                nd_p = abs(_f(st.get("net_delta_pct"), _f(rt_s.get("net_delta_pct"), 0.0)))
                max_dir_usd = eq_s * (nd_p / 100.0)
            max_dir_pct = round((max_dir_usd / eq_s) * 100.0, 2) if eq_s > 0.0 else 0.0
        if max_dir_pct >= 5.0:
            mn_breaches.append(
                {
                    "strategy_id": sid,
                    "is_hedged_structure": hedged,
                    "max_net_directional_usd_24h": round(max_dir_usd, 2),
                    "max_net_directional_pct_nav": round(max_dir_pct, 2),
                }
            )
    inv08_fail = bool(mn_breaches)
    worst_mn = max(mn_breaches, key=lambda x: x["max_net_directional_pct_nav"]) if mn_breaches else None
    invariants.append(
        _make_invariant(
            "INV-08",
            code="MARKET_NEUTRAL_DIRECTIONAL_BREACH",
            status="FAIL" if inv08_fail else "PASS",
            severity="critical" if inv08_fail else "ok",
            component=worst_mn["strategy_id"] if worst_mn else "market_neutral",
            formula="Market Neutral max_net_directional_pct_nav < 5%",
            message=(
                f"{worst_mn['strategy_id']} reached {worst_mn['max_net_directional_pct_nav']:.1f}% NAV net directional exposure "
                f"(${worst_mn['max_net_directional_usd_24h']:,.0f}, hedged={worst_mn['is_hedged_structure']})"
                if (inv08_fail and worst_mn)
                else "All Market Neutral sleeves remain below 5% NAV directional exposure"
            ),
            metric_value=worst_mn["max_net_directional_pct_nav"] if worst_mn else 0.0,
            threshold=5.0,
            evidence={"breaches": mn_breaches},
        )
    )

    # ------------------------------------------------------------------ INV-09 & INV-10
    mm_sess = (
        ov["mm_paper_queue"]
        if isinstance(ov.get("mm_paper_queue"), dict)
        else (
            ov["mm_session"]
            if isinstance(ov.get("mm_session"), dict)
            else (
                read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json")
                or read_json_safe(data_root / "hl_mm_testnet" / "summary.json")
                or {}
            )
        )
    )
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_doc = ov["mm_calibration"] if isinstance(ov.get("mm_calibration"), dict) else (read_json_safe(cal_path) or {})
    cal_mtime_ms: int | None = None
    try:
        if cal_path.is_file():
            cal_mtime_ms = int(cal_path.stat().st_mtime * 1000.0)
    except OSError:
        cal_mtime_ms = None

    feat_health = build_mm_feature_health(
        mm_sess,
        calibration=cal_doc,
        calibration_mtime_ms=cal_mtime_ms,
        now_ms=eff_now_ms,
    )
    uncal_active = feat_health["uncalibrated_active"]
    cal_halted = feat_health["calibrated_but_halted"]
    paused_coins = feat_health.get("paused_coins") or []
    fresh_ok_cal = feat_health.get("fresh_ok_calibrated") or []
    fresh_toxic_cal = feat_health.get("fresh_toxic_calibrated") or []
    fresh_nontoxic_fail = feat_health.get("fresh_nontoxic_failed_calibrated") or []
    fresh_toxic_set = set(fresh_toxic_cal)
    has_mm_sums = bool(isinstance(mm_sess.get("summaries"), dict) and mm_sess["summaries"])
    mm_idle = has_mm_sums and is_mm_idle(mm_sess)  # nothing is quoted, so there is nothing to calibrate or to score
    safe_toxicity_pause = bool(
        has_mm_sums
        and not uncal_active
        and float(feat_health["calibrated_active_coverage_pct"]) == 0.0
        and not cal_halted
        and len(paused_coins) > 0
        and all(c in fresh_toxic_set for c in paused_coins)
        and len(fresh_ok_cal) == 0
        and len(fresh_nontoxic_fail) == 0
    )
    cal_starved = bool(
        has_mm_sums
        and not mm_idle
        and float(feat_health["calibrated_active_coverage_pct"]) == 0.0
        and not cal_halted
        and not safe_toxicity_pause
    )
    inv09_fail = bool(uncal_active) or cal_starved
    invariants.append(
        _make_invariant(
            "INV-09",
            code="MM_UNIVERSE_CALIBRATION_DESYNC",
            status="FAIL" if inv09_fail else "PASS",
            severity="warning" if inv09_fail else "ok",
            component="mm_session",
            formula="All active mm_paper_queue coins have calibration_age_min < 300",
            message=(
                "0 active MM symbols: all universe symbols are paused without fresh calibration (0% calibrated active coverage)"
                if (cal_starved and not uncal_active)
                else (
                    f"{len(uncal_active)} active symbol(s) have calibration_age_min=null or >=300m; "
                    f"{len(cal_halted)} calibrated symbol(s) are halted"
                    if inv09_fail
                    else (
                        f"Safe pause: fresh calibration (<300m) rejected all {len(paused_coins)} paused market(s) due to toxicity guards"
                        if safe_toxicity_pause
                        else "MM idle: no market passes the quality gates"
                        if mm_idle
                        else f"No active MM symbols: {len(cal_halted)} paused with fresh calibration (<300m)"
                        if paused_coins and len(paused_coins) == int(feat_health["selected_coins_count"])
                        else ("All active MM symbols have fresh calibration (<300m)" if has_mm_sums else "MM session not active")
                    )
                )
            ),
            metric_value=feat_health["calibrated_active_coverage_pct"],
            threshold=100.0,
            evidence={
                "calibrated_active_coverage_pct": feat_health["calibrated_active_coverage_pct"],
                "uncalibrated_active": uncal_active,
                "calibrated_but_halted": cal_halted,
                "stale_calibrated_halted": feat_health.get("stale_calibrated_halted") or [],
                "paused_coins": paused_coins,
                "fresh_toxic_calibrated": fresh_toxic_cal,
                "safe_toxicity_pause": safe_toxicity_pause,
            },
            extra={
                "uncalibrated_active": uncal_active,
                "calibrated_but_halted": cal_halted,
            },
        )
    )

    has_mm_coins = bool(isinstance(mm_sess.get("summaries"), dict) and mm_sess["summaries"])
    tkan_nz = int(feat_health["tkan_nonzero_coins_count"])
    inv10_fail = has_mm_coins and tkan_nz == 0 and not mm_idle
    invariants.append(
        _make_invariant(
            "INV-10",
            code="ML_ALPHA_DORMANT",
            status="FAIL" if inv10_fail else "PASS",
            severity="warning" if inv10_fail else "ok",
            component="mm_session",
            formula="Enabled ML modules (T-KAN) have nonzero_signals_24h > 0",
            message=(
                f"T-KAN tilt & IC are zero across all {feat_health['selected_coins_count']} MM coin(s) of the current selection ({feat_health['tkan_status']})"
                if inv10_fail
                else "MM idle: no market passes the quality gates"
                if mm_idle and tkan_nz == 0
                else f"T-KAN active on {tkan_nz} coin(s)" if has_mm_coins else "MM session not active"
            ),
            metric_value=tkan_nz,
            threshold=1,
            evidence={"tkan_status": feat_health["tkan_status"], "tkan_nonzero_coins_count": tkan_nz},
        )
    )

    # ------------------------------------------------------------------ INV-11
    # Active sleeves unswept 0%-yield cash share < 20%
    tot_sleeve_eq = 0.0
    tot_unswept_usd = 0.0
    protected_cash_usd = 0.0
    unswept_sleeves: list[dict[str, Any]] = []
    for sid, folder in _ALL_PAPER_SLEEVE_FOLDERS:
        st = ov[sid] if isinstance(ov.get(sid), dict) else (read_json_safe(data_root / folder / "state.json") or {})
        eq_s = max(0.0, _f(st.get("equity_usd")))
        if eq_s <= 0.0:
            continue
        locked = max(0.0, _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd"))))
        if locked <= 0.0 and isinstance(st.get("positions"), dict):
            locked = sum(
                max(
                    0.0,
                    _f(p.get("margin_locked_usd"), _f(p.get("collateral_posted_usd"), _f(p.get("spot_notional_usd")) + _f(p.get("perp_margin_usd")))),
                )
                for p in st["positions"].values()
                if isinstance(p, dict)
            )
        if locked <= 0.0 and isinstance(st.get("positions"), dict):
            # Positions that report only notional (e.g. listing_short_paper) count their notional as
            # deployed capital, matching the leaderboard's cash split in hl_analytics_risk.
            locked = sum(
                max(0.0, _f(p.get("notional_usd") or p.get("leg_notional_usd") or p.get("perp_notional_usd")))
                for p in st["positions"].values()
                if isinstance(p, dict)
            )
        ci = extract_sleeve_cash_and_sweep(st, eq=eq_s, locked=locked, tier0_apr=tier0_apr)
        residual = float(ci["uninvested_cash_usd"])
        protected = min(residual, max(0.0, _f(st.get("margin_buffer_usd"))))
        protected_cash_usd += protected
        unswept = residual - protected
        unswept_pct = unswept / eq_s * 100.0
        tot_sleeve_eq += eq_s
        tot_unswept_usd += unswept
        if unswept_pct >= 20.0:
            unswept_sleeves.append(
                {
                    "strategy_id": sid,
                    "uninvested_cash_usd": unswept,
                    "uninvested_cash_pct": round(unswept_pct, 4),
                    "foregone_daily_usd": round(unswept * tier0_apr / 36_500, 4),
                }
            )
    agg_unswept_pct = round((tot_unswept_usd / tot_sleeve_eq) * 100.0, 2) if tot_sleeve_eq > 0.0 else 0.0
    foregone_day = round(tot_unswept_usd * (tier0_apr / 100.0) / 365.0, 2)
    inv11_warn = tot_sleeve_eq > 0.0 and (agg_unswept_pct >= 20.0 or bool(unswept_sleeves))
    invariants.append(
        _make_invariant(
            "INV-11",
            code="IDLE_CASH_UNSWEPT_HIGH",
            status="WARN" if inv11_warn else "PASS",
            severity="warning" if inv11_warn else "ok",
            component="treasury",
            formula="unswept_cash_0pct_share < 20%",
            message=(
                f"${tot_unswept_usd:,.0f} ({agg_unswept_pct:.1f}%) paper cash sits unswept at 0% (foregone -${foregone_day:.2f}/day vs Tier-0 {tier0_apr:.2f}%)"
                if inv11_warn
                else f"Unswept 0% cash share healthy ({agg_unswept_pct:.1f}% < 20%)"
            ),
            metric_value=agg_unswept_pct,
            threshold=20.0,
            evidence={
                **({"protected_margin_buffer_usd": round(protected_cash_usd, 2),
                    "gross_unswept_cash_usd": round(tot_unswept_usd + protected_cash_usd, 2)}
                    if protected_cash_usd else {}),
                "total_unswept_cash_usd": round(tot_unswept_usd, 2),
                "total_unswept_cash_pct": agg_unswept_pct,
                "foregone_daily_usd": foregone_day,
                "sleeves": unswept_sleeves,
            },
        )
    )

    # ------------------------------------------------------------------ INV-12
    # If testnet_alo_live is enabled: perps_equity > $50 and orders_24h > 0
    tn_diag = build_testnet_alo_diagnostics(data_root, overview=ov, now_ms=eff_now_ms)
    tn_enforced = bool(
        tn_diag["testnet_execution_enabled"]
        or (
            not tn_diag["explicitly_disabled"]
            and tn_diag["idle_reason"] == "perps_margin_zero_all_usdc_in_spot"
        )
    )
    tn_book_only_warn = bool(
        tn_enforced
        and tn_diag["perps_equity_usd"] > 50.0
        and tn_diag["spot_usdc_trapped_usd"] <= 0.0
        and tn_diag["orders_24h"] <= 0
        and tn_diag.get("idle_reason") == "testnet_book_or_oracle_blocked_24h"
    )
    tn_cb_halted_warn = bool(
        tn_enforced
        and tn_diag["perps_equity_usd"] > 50.0
        and tn_diag["spot_usdc_trapped_usd"] <= 0.0
        and tn_diag["orders_24h"] <= 0
        and tn_diag.get("idle_reason") == "circuit_breaker_halted_24h"
    )
    tn_benign_idle = bool(
        tn_enforced
        and tn_diag["perps_equity_usd"] > 50.0
        and tn_diag["spot_usdc_trapped_usd"] <= 0.0
        and tn_diag["orders_24h"] <= 0
        and bool(tn_diag.get("zero_orders_benign"))
    )
    inv12_fail = tn_enforced and (
        tn_diag["perps_equity_usd"] <= 50.0
        or (tn_diag["orders_24h"] <= 0 and not tn_benign_idle and not tn_book_only_warn and not tn_cb_halted_warn)
    )
    dd_peak_12 = tn_diag.get("drawdown_from_peak_pct")
    dd_hwm_12 = tn_diag.get("drawdown_pct")
    cap_loss_12 = tn_diag.get("capital_loss_pct")
    dd_suffix_12 = ""
    if dd_peak_12 is not None and float(dd_peak_12) > 0.0:
        dd_parts = [f"all_time_dd={float(dd_peak_12):.2f}%"]
        if dd_hwm_12 is not None:
            dd_parts.append(f"hwm_dd={float(dd_hwm_12):.2f}%")
        if cap_loss_12 is not None:
            dd_parts.append(f"cap_loss={float(cap_loss_12):.2f}%")
        dd_suffix_12 = "; " + ", ".join(dd_parts)
    if inv12_fail:
        inv12_status = "FAIL"
        inv12_severity = "critical"
        inv12_msg = (
            f"Testnet ALO blocked ({tn_diag['idle_reason']}): perps_equity=${tn_diag['perps_equity_usd']:.2f}, "
            f"spot_usdc_trapped=${tn_diag['spot_usdc_trapped_usd']:.2f}, orders_24h={tn_diag['orders_24h']}{dd_suffix_12}"
        )
    elif tn_book_only_warn:
        inv12_status = "WARN"
        inv12_severity = "warning"
        inv12_msg = (
            f"Testnet ALO funded (${tn_diag['perps_equity_usd']:.2f}), entries gated by Testnet L2/oracle guards "
            f"({', '.join(tn_diag.get('book_blocked_coins_24h') or []) or 'thin_book'}){dd_suffix_12}"
        )
    elif tn_cb_halted_warn:
        inv12_status = "WARN"
        inv12_severity = "warning"
        inv12_msg = (
            f"Testnet ALO halted by circuit breaker in last 24h (${tn_diag['perps_equity_usd']:.2f} funded, "
            f"orders_24h={tn_diag['orders_24h']}){dd_suffix_12}"
        )
    elif tn_benign_idle:
        inv12_status = "PASS"
        inv12_severity = "ok"
        inv12_msg = (
            f"Testnet ALO funded and healthy (perps_equity=${tn_diag['perps_equity_usd']:.2f}, "
            f"{tn_diag['idle_reason']}, live_cycles_24h={tn_diag.get('live_cycles_24h', 0)}{dd_suffix_12})"
        )
    elif tn_enforced:
        inv12_status = "PASS"
        inv12_severity = "ok"
        inv12_msg = f"Testnet ALO funded (perps_equity=${tn_diag['perps_equity_usd']:.2f}, orders_24h={tn_diag['orders_24h']}{dd_suffix_12})"
    else:
        inv12_status = "PASS"
        inv12_severity = "ok"
        inv12_msg = "Testnet ALO execution disabled"
    invariants.append(
        _make_invariant(
            "INV-12",
            code="TESTNET_ALO_IDLE_OR_UNFUNDED",
            status=inv12_status,
            severity=inv12_severity,
            component="testnet_alo_live",
            formula="if testnet_alo_live enabled: perps_equity > $50 and (orders_24h > 0 or benign flat/CB cycles)",
            message=inv12_msg,
            metric_value=tn_diag["perps_equity_usd"],
            threshold=50.0,
            evidence=tn_diag,
        )
    )

    mark_unverified(
        invariants,
        find_data_gaps(data_root, overview, now_ms=eff_now_ms, has_trades=bool(trades_payload["trades"])),
        testnet_enforced=tn_enforced,
    )

    pass_cnt = sum(1 for inv in invariants if inv["status"] == "PASS")
    warn_cnt = sum(1 for inv in invariants if inv["status"] == "WARN")
    unknown_cnt = sum(1 for inv in invariants if inv["status"] == "UNKNOWN")
    fail_cnt = sum(1 for inv in invariants if inv["status"] == "FAIL")
    crit_sev_cnt = sum(1 for inv in invariants if inv["severity"] == "critical")
    warn_sev_cnt = sum(1 for inv in invariants if inv["severity"] == "warning")

    summary = {
        "total": len(invariants),
        "pass": pass_cnt,
        "warn": warn_cnt,
        "fail": fail_cnt,
        "critical": crit_sev_cnt,
        "warning": warn_sev_cnt,
        **({"unknown": unknown_cnt} if unknown_cnt else {}),
    }
    active_anomalies = [
        _to_anomaly_entry(inv)
        for inv in invariants
        if inv["status"] != "PASS"
    ]
    return invariants, summary, active_anomalies
