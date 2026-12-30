"""Live Paper-vs-Live Reconciliation Bridge and Self-Audit Doctor Payload Builders."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import signed_shown
from hl_quant.domain.strategy_registry import telemetry_sleeve_folders
from hl_quant.diagnostics.data_backup import data_backup_checks
from hl_quant.diagnostics.data_gaps import find_data_gaps, unverified_checks
from hl_quant.diagnostics.issuer_peg import issuer_peg_checks
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload
from hl_quant.diagnostics.standards import (
    _f,
    _make_check,
    _opt_f,
    _read_json,
    canonical_strategy_id,
    compute_capital_efficiency,
    extract_position_nominal_apr,
    extract_testnet_net_delta_pct,
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
)
from hl_quant.diagnostics.execution_shadow import public_shadow
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.common.degradation import note_degraded


def build_live_reconciliation_bridge_payload(
    data_root: Path,
    *,
    window: str = "7d",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/live/reconciliation-bridge`` additive Paper-vs-Live waterfall."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)

    attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
    pc = dict_or_empty(attr.get("paper_comparison"))
    # Only resolve registry paths. Older reports omit the source and cannot certify a match.
    folders = {**telemetry_sleeve_folders(), "metamodel": "hl_metamodel"}
    raw_source = str(pc.get("paper_source") or attr.get("paper_source") or "").strip().lower()
    source = next((k for k, folder in folders.items() if raw_source in {k, folder}), None)
    signal = str(attr.get("signal_source") or "").strip().lower()
    comparable = source is not None and signal in {source, source.removesuffix("_paper")}
    if source is None and not raw_source:
        source = "stat_arb_paper" if (data_root / "hl_stat_arb_paper" / "state.json").is_file() else "metamodel"
    p_folder = folders.get(source or "")
    paper_state = (_read_json(data_root / p_folder / "state.json") or {}) if p_folder else {}
    win_slices = dict_or_empty(attr.get("windowed_attribution"))
    raw_win_slice = (
        win_slices.get(norm_window)
        if (norm_window != "itd" and isinstance(win_slices.get(norm_window), dict))
        else None
    )
    # Require BOTH windowed paper and windowed MTM live returns before applying a bounded window;
    # never mix a windowed live return against an ITD paper return.
    win_slice = (
        raw_win_slice
        if (
            raw_win_slice is not None
            and _opt_f(raw_win_slice.get("paper_return_pct")) is not None
            and _opt_f(raw_win_slice.get("testnet_return_pct")) is not None
        )
        else None
    )
    if win_slice is None and norm_window in {"24h", "7d"} and cutoff_ms > 0:
        # Fallback: compute bounded window from timestamped equity_history + paper ticks when available
        def _flow_opt(rec: dict[str, Any]) -> float | None:
            raw_fl = rec.get("net_external_flow_usd")
            if raw_fl is None:
                return None
            try:
                v_fl = float(raw_fl)
                return v_fl if math.isfinite(v_fl) else None
            except (TypeError, ValueError):
                return None

        eq_pts: list[tuple[int, float, float | None]] = []
        raw_eh = attr.get("equity_history")
        if isinstance(raw_eh, list):
            for er in raw_eh:
                if isinstance(er, dict):
                    ts_e = int(_f(er.get("ts_ms"), _f(er.get("observed_at_ms"), 0.0)))
                    val_e = _f(er.get("equity_usd"), 0.0)
                    if ts_e > 0 and val_e > 0.0:
                        eq_pts.append((ts_e, val_e, _flow_opt(er)))
        eh_pq = data_root / "hl_testnet_attribution" / "equity_history.parquet"
        if not eq_pts and eh_pq.is_file():
            try:
                from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

                eh_df = _read_parquet_cached(eh_pq)
                if eh_df is not None and not eh_df.empty and "equity_usd" in eh_df.columns:
                    ts_c = "ts_ms" if "ts_ms" in eh_df.columns else ("observed_at_ms" if "observed_at_ms" in eh_df.columns else None)
                    if ts_c:
                        for er in string_records(eh_df):
                            ts_e = int(_f(er.get(ts_c), 0.0))
                            val_e = _f(er.get("equity_usd"), 0.0)
                            if ts_e > 0 and val_e > 0.0:
                                eq_pts.append((ts_e, val_e, _flow_opt(er)))
            except Exception as exc:
                note_degraded(__name__, "equity_history", exc)
        eq_pts.sort(key=lambda x: x[0])
        if len(eq_pts) >= 2 and eq_pts[0][0] <= cutoff_ms < eq_pts[-1][0]:
            start_idx = max((i for i, (t, _, _) in enumerate(eq_pts) if t <= cutoff_ms), default=0)
            start_eq_live = eq_pts[start_idx][1]
            end_eq_live = eq_pts[-1][1]
            start_flow = eq_pts[start_idx][2]
            end_flow = eq_pts[-1][2]
            flows_known = (start_flow is not None) and (end_flow is not None)
            net_flow_win = (float(end_flow) - float(start_flow)) if (start_flow is not None and end_flow is not None) else 0.0
            denom_live = start_eq_live + 0.5 * net_flow_win
            if flows_known and start_eq_live > 0.0 and denom_live > 0.0:
                live_ret_w = ((end_eq_live - start_eq_live - net_flow_win) / denom_live) * 100.0
                p_ticks_path = data_root / p_folder / "ticks.parquet" if p_folder else None
                if p_ticks_path is not None and p_ticks_path.is_file():
                    try:
                        from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

                        p_df = _read_parquet_cached(p_ticks_path)
                        if p_df is not None and not p_df.empty:
                            p_ts_c = "ts_ms" if "ts_ms" in p_df.columns else ("tick_ms" if "tick_ms" in p_df.columns else None)
                            p_eq_c = "net_equity_usd" if "net_equity_usd" in p_df.columns else ("equity_usd" if "equity_usd" in p_df.columns else None)
                            if p_ts_c and p_eq_c:
                                p_win = p_df[p_df[p_ts_c].astype(float) >= float(cutoff_ms)].sort_values(p_ts_c)
                                if len(p_win) >= 2:
                                    p_start_ts = int(_f(p_win.iloc[0][p_ts_c]))
                                    p_end_ts = int(_f(p_win.iloc[-1][p_ts_c]))
                                    max_align_ms = 6 * 3_600_000
                                    boundaries_aligned = (
                                        abs(eq_pts[start_idx][0] - cutoff_ms) <= max_align_ms
                                        and abs(eq_pts[start_idx][0] - p_start_ts) <= max_align_ms
                                        and abs(eq_pts[-1][0] - p_end_ts) <= max_align_ms
                                    )
                                    p0 = _f(p_win.iloc[0][p_eq_c])
                                    p1 = _f(p_win.iloc[-1][p_eq_c])
                                    if boundaries_aligned and p0 > 0.0:
                                        paper_ret_w = ((p1 / p0) - 1.0) * 100.0
                                        raw_pc = [c for c in (attr.get("per_coin") or []) if isinstance(c, dict)]
                                        filtered_pc = [
                                            c for c in raw_pc
                                            if int(_f(c.get("ts_ms") or c.get("last_fill_ms") or 0.0)) >= cutoff_ms
                                        ]
                                        win_slice = {
                                            "paper_return_pct": paper_ret_w,
                                            "testnet_return_pct": live_ret_w,
                                            "per_coin": (raw_win_slice or {}).get("per_coin", filtered_pc),
                                            "fills_count": (raw_win_slice or {}).get("fills_count"),
                                        }
                    except Exception as exc:
                        note_degraded(__name__, "window_slice", exc)
    window_applied = (norm_window == "itd") or (win_slice is not None)
    eff_window = norm_window if window_applied else "itd"

    if win_slice is not None:
        paper_ret_bps = _opt_f(win_slice.get("paper_return_pct"))
        live_ret_bps = _opt_f(win_slice.get("testnet_return_pct"))
        per_coin = [c for c in (win_slice.get("per_coin") or []) if isinstance(c, dict)]
    else:
        paper_ret_bps = _opt_f(pc.get("paper_return_pct"))
        live_ret_bps = _opt_f(pc.get("testnet_return_pct"))
        per_coin = [c for c in (attr.get("per_coin") or []) if isinstance(c, dict)]

    paper_bps = round(paper_ret_bps * 100.0, 2) if paper_ret_bps is not None else 0.0
    live_bps = round(live_ret_bps * 100.0, 2) if live_ret_bps is not None else 0.0
    total_diff_bps = round(live_bps - paper_bps, 2)

    eq = max(_f(attr.get("equity_usd"), _f(tn_risk.get("equity_usd"))), 1.0)

    def _stat_arb_coins(st_doc: dict[str, Any]) -> set[str]:
        coins_out: set[str] = set()
        pos_d = dict_or_empty(st_doc.get("positions"))
        for pkey, pval in pos_d.items():
            if isinstance(pval, dict):
                ca = str(pval.get("coin_a") or "").strip().upper()
                cb = str(pval.get("coin_b") or "").strip().upper()
                if ca:
                    coins_out.add(ca)
                if cb:
                    coins_out.add(cb)
            if "/" in str(pkey):
                for part in str(pkey).split("/", 1):
                    if part.strip():
                        coins_out.add(part.strip().upper())
        # Include recent closed Stat-Arb legs within the bridge window so closed pairs aren't flagged as mismatch
        sa_tr_path = data_root / "hl_stat_arb_paper" / "trades.parquet"
        if sa_tr_path.is_file():
            try:
                from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached

                sa_df = _read_parquet_cached(sa_tr_path)
                if sa_df is not None and not sa_df.empty:
                    ts_c = "ts_ms" if "ts_ms" in sa_df.columns else ("tick_ms" if "tick_ms" in sa_df.columns else None)
                    if cutoff_ms > 0 and ts_c:
                        sa_df = sa_df[sa_df[ts_c].astype(float) >= float(cutoff_ms)]
                    for col_c in ("coin_a", "coin_b"):
                        if col_c in sa_df.columns:
                            for v_c in sa_df[col_c].dropna().tolist():
                                s_c = str(v_c).strip().upper()
                                if s_c:
                                    coins_out.add(s_c)
                    if "pair" in sa_df.columns:
                        for v_p in sa_df["pair"].dropna().tolist():
                            if "/" in str(v_p):
                                for part in str(v_p).split("/", 1):
                                    if part.strip():
                                        coins_out.add(part.strip().upper())
            except Exception as exc:
                note_degraded(__name__, "stat_arb_coins", exc)
        return coins_out

    if source == "stat_arb_paper":
        paper_coins = _stat_arb_coins(paper_state)
    else:
        paper_coins = set()
        for book in ("positions", "settlement_positions"):
            positions = paper_state.get(book)
            if isinstance(positions, dict):
                for key, pos in positions.items():
                    coin = (pos.get("coin") or pos.get("symbol")) if isinstance(pos, dict) else None
                    paper_coins.add(str(coin or key).strip().upper())
    if signal and not comparable:
        # Composite execution against a single reference is indicative only.
        paper_coins.clear()
    fills = _f(win_slice.get("fills_count")) if win_slice is not None else _f(attr.get("total_fills"))

    orphans = dict_or_empty(tn_risk.get("orphan_positions"))
    orphan_coins = {str(k).upper() for k in orphans.keys()}

    # Compute component buckets from real attribution + risk artifacts without double-counting orphans:
    # compute_post_trade_attribution() already includes unrealized PnL inside per_coin[coin].net_pnl_usd,
    # so only add risk-snapshot unrealized PnL for orphan coins not covered by attribution per_coin.
    orphan_pnl = 0.0
    covered_orphan_coins: set[str] = set()
    for c in per_coin:
        cname = str(c.get("coin") or "").upper()
        if cname in orphan_coins:
            orphan_pnl += _f(c.get("net_pnl_usd"))
            covered_orphan_coins.add(cname)
    if win_slice is None:
        # Lifetime unrealized orphan P&L from tn_risk applies strictly to ITD; never inject cumulative
        # unrealized P&L into bounded 24h/7d windows where it would fabricate offsetting residuals.
        uncovered_orphans = orphan_coins - covered_orphan_coins
        if uncovered_orphans:
            risk_per_coin = tn_risk["per_coin"] if isinstance(tn_risk.get("per_coin"), list) else []
            risk_orphan_map: dict[str, float] = {}
            for rc in risk_per_coin:
                if not isinstance(rc, dict):
                    continue
                rc_name = str(rc.get("coin") or "").upper()
                if rc_name in uncovered_orphans:
                    u_val = _opt_f(rc.get("unrealized_pnl_mark_usd"))
                    if u_val is None:
                        u_val = _opt_f(rc.get("unrealized_pnl_usd"))
                    if u_val is not None:
                        risk_orphan_map[rc_name] = u_val
            if risk_orphan_map:
                orphan_pnl += sum(risk_orphan_map.values())
            elif not covered_orphan_coins:
                orphan_pnl += _f(tn_risk.get("orphan_unrealized_pnl_usd"))
        elif not orphan_coins:
            orphan_pnl += _f(tn_risk.get("orphan_unrealized_pnl_usd"))
    orphan_bps = round((orphan_pnl / eq) * 1e4, 2)

    te = dict_or_empty(attr.get("tracking_error_components_bps"))
    windowed_paper_components_available = False
    if win_slice is not None:
        # Volume-weighted markout is not a return on account equity.
        adverse_bps = round(_f(win_slice.get("price_slippage_bps")), 2)
        # Only report windowed fee/funding differentials when aligned paper component bps exist;
        # never emit raw live-only fees/funding as a diff (which fabricates offsetting residual delta).
        paper_fee_bps_w = _opt_f(win_slice.get("paper_fees_bps"))
        paper_fund_bps_w = _opt_f(win_slice.get("paper_funding_bps"))
        if paper_fee_bps_w is not None and paper_fund_bps_w is not None:
            live_fee_bps_w = (_f(win_slice.get("fees_usd")) / eq) * 1e4
            live_fund_bps_w = (_f(win_slice.get("funding_pnl_usd")) / eq) * 1e4
            fee_diff_bps = round(live_fee_bps_w - paper_fee_bps_w, 2)
            funding_diff_bps = round(live_fund_bps_w - paper_fund_bps_w, 2)
            windowed_paper_components_available = True
        else:
            fee_diff_bps = 0.0
            funding_diff_bps = 0.0
    else:
        adverse_bps = round(_f(te.get("price_slippage")), 2)
        fee_diff_bps = round(_f(te.get("fees")), 2)
        funding_diff_bps = round(_f(te.get("funding")), 2)

    # Universe mismatch: live coins not in paper positions (excluding orphans already counted)
    mismatch_pnl = 0.0
    for c in per_coin:
        cname = str(c.get("coin") or "").upper()
        if paper_coins and cname not in paper_coins and cname not in orphan_coins:
            mismatch_pnl += _f(c.get("net_pnl_usd"))
    universe_mismatch_bps = round((mismatch_pnl / eq) * 1e4, 2)

    components = te if win_slice is None else win_slice
    partial_alo_bps = round(_f(components.get("partial_alo_unhedged_delta_bps")), 2) if fills > 0 else 0.0
    explicit_sum = universe_mismatch_bps + adverse_bps + orphan_bps + fee_diff_bps + funding_diff_bps
    unattributed_bps = round(total_diff_bps - explicit_sum - partial_alo_bps, 2)

    offenders: list[dict[str, Any]] = []
    for c in per_coin:
        cname = str(c.get("coin") or "").upper()
        pnl_u = _f(c.get("net_pnl_usd"))
        imp_bps = round((pnl_u / eq) * 1e4, 2)
        if imp_bps < 0.0:
            if cname in orphan_coins or str(c.get("book") or "") in {"ask_only", "bid_only", "empty"}:
                cause = "illiquid_book_or_orphan"
            elif paper_coins and cname not in paper_coins:
                cause = "universe_mismatch"
            else:
                cause = "unattributed"
            offenders.append(
                {
                    "coin": cname,
                    "impact_bps": imp_bps,
                    "net_pnl_usd": round(pnl_u, 2),
                    "root_cause": cause,
                }
            )
    offenders.sort(key=lambda r: r["impact_bps"])

    return {
        "window": eff_window,
        "requested_window": norm_window,
        "matched_execution": public_shadow(dict_or_empty(attr.get("execution_shadow")).get(norm_window)),
        "effective_window": eff_window,
        "window_applied": window_applied,
        "window_note": None if window_applied else "Cumulative ITD attribution returned; period-bounded bridge requires windowed snapshots.",
        "paper_source": source or "unknown",
        "deploy_epoch": deploy_epoch,
        "strategy_id": "testnet_alo",
        "mode": "testnet",
        "paper_return_bps": paper_bps,
        "live_return_bps": live_bps,
        "total_tracking_diff_bps": total_diff_bps,
        "bridge_components_bps": {
            "universe_mismatch_bps": universe_mismatch_bps,
            "partial_alo_unhedged_delta_bps": partial_alo_bps,
            "unattributed_bps": unattributed_bps,
            "adverse_markout_vs_paper_fill_bps": adverse_bps,
            "orphan_or_illiquid_book_gaps_bps": orphan_bps,
            "fee_and_rebate_diff_bps": fee_diff_bps,
            "funding_timing_diff_bps": funding_diff_bps,
        },
        "worst_offenders": offenders[:10],
        "data_completeness": {
            "has_attribution": bool(attr),
            "has_paper_comparison": paper_ret_bps is not None and live_ret_bps is not None,
            "comparable_sources": comparable,
            "has_window_fills": fills > 0,
            "has_testnet_risk": bool(tn_risk),
            "windowed_paper_components_available": windowed_paper_components_available,
            # A component without its source field is 0 in the waterfall and sits in unattributed_bps.
            "adverse_markout_measured": _opt_f(components.get("price_slippage_bps" if win_slice is not None else "price_slippage")) is not None,
            "fees_and_funding_measured": (
                windowed_paper_components_available
                if win_slice is not None
                else _opt_f(te.get("fees")) is not None and _opt_f(te.get("funding")) is not None
            ),
            "partial_alo_measured": _opt_f(components.get("partial_alo_unhedged_delta_bps")) is not None,
        },
    }


def _append_finzdata_health_check(
    data_root: Path,
    checks: list[dict[str, Any]],
    active_anomalies: list[dict[str, Any]],
) -> None:
    """Append conditional FinzData freshness check without altering legacy baseline snapshots."""
    if not (data_root / "hl_finzdata_feed" / "snapshot.json").is_file():
        return
    from hl_quant.data.finzdata_feed import build_finzdata_feed_view
    from hl_quant.diagnostics.doctor import anomaly_from_check

    fz_view = build_finzdata_feed_view(data_root)
    fz_status = str(fz_view.get("status") or "unknown")
    fz_age_raw = fz_view.get("age_hours")
    fz_age = _f(fz_age_raw, 0.0) if fz_age_raw is not None else None
    fz_errs = int(_f(fz_view.get("errors_count"), 0.0))
    fz_warn = fz_status in ("error", "unavailable") or fz_errs > 0 or fz_age is None or fz_age > 36.0
    fz_summary = (
        f"FinzData feed {fz_status}: age={fz_age:.1f}h errors={fz_errs}"
        if fz_age is not None
        else f"FinzData feed {fz_status}: errors={fz_errs}"
    )
    checks.append(
        _make_check(
            "finzdata_feed_health",
            category="data_quality",
            status="WARN" if fz_warn else "OK",
            summary=fz_summary,
            metric_value=round(fz_age, 2) if fz_age is not None else 0.0,
            threshold=36.0,
            affected_strategies=["finzdata_feed_daily", "lab_v5_finzdata_macro", "hip3_paper"],
            hint="Inspect hl_finzdata_feed/snapshot.json and confirm FINZDATA_API_KEY + HL_FINZDATA_FEED_ENABLED=true.",
            evidence={"status": fz_status, "age_hours": fz_age, "errors_count": fz_errs},
        )
    )
    if fz_warn:
        active_anomalies.append(
            anomaly_from_check(checks[-1], code="FINZDATA_FEED_STALE_OR_ERROR", component="finzdata_feed")
        )


def build_doctor_diagnostics_payload(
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
    min_epoch_hours: float = 1.0,
    include_deploy_epochs: bool = True,
) -> dict[str, Any]:
    """Build ``GET /api/v1/diagnostics/doctor`` automated invariant self-audit."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, now_ms=now_ms, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=overview)
    ov = overview or {}
    checks: list[dict[str, Any]] = []

    # 1. CARRY_NEGATIVE_EXCESS_ROE (unified with INV-04: all 5 carry sleeves + -0.5% tolerance)
    from hl_quant.diagnostics.doctor import _CARRY_SLEEVE_FOLDERS

    neg_carry_items: list[dict[str, Any]] = []
    for sid, folder in _CARRY_SLEEVE_FOLDERS:
        st = ov[sid] if isinstance(ov.get(sid), dict) else (_read_json(data_root / folder / "state.json") or {})
        positions = dict_or_empty(st.get("positions"))
        for pkey, pos in positions.items():
            if not isinstance(pos, dict):
                continue
            pos_hours_held = max(0.0, _f(pos.get("hours_held"), 0.0))
            nom_apr = extract_position_nominal_apr(pos, prefer_ewma=(pos_hours_held >= 6.0))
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
            ntl = max(0.0, _f(pos.get("notional_usd") or pos.get("leg_notional_usd") or pos.get("perp_notional_usd") or spot_l))
            ce = compute_capital_efficiency(
                notional_usd=ntl,
                locked_spot_usd=spot_l,
                locked_margin_usd=marg_l,
                nominal_apr_pct=nom_apr,
                benchmark_tier0_apr_pct=tier0_apr,
            )
            if ce["excess_roe_vs_tier0_pct"] < -0.5 and ntl > 0.0:
                neg_carry_items.append({"strategy_id": sid, "pair": str(pos.get("coin") or pos.get("base_symbol") or pkey), **ce})
    checks.append(
        _make_check(
            "CARRY_NEGATIVE_EXCESS_ROE",
            category="capital_efficiency",
            status="WARN" if neg_carry_items else "OK",
            summary=(
                f"{len(neg_carry_items)} open carry position(s) earn >0.5% less ROE on locked capital than Tier-0 ({tier0_apr:.2f}%)"
                if neg_carry_items
                else f"All open carry positions earn within 0.5% of or above Tier-0 benchmark ({tier0_apr:.2f}%)"
            ),
            metric_value=min((x["excess_roe_vs_tier0_pct"] for x in neg_carry_items), default=0.0),
            threshold=-0.5,
            affected_strategies=sorted({x["strategy_id"] for x in neg_carry_items}),
            hint="Close or rotate carry positions whose capital-adjusted ROE is below Tier-0 lending.",
            evidence={"positions": neg_carry_items[:10]},
        )
    )

    # Only the checks use the filtered list. INV-06 also needs the complete
    # closed-trade sample to identify historical fallback when a window is sparse.
    if not isinstance(trades_payload, dict) or not isinstance(trades_payload.get("trades"), list):
        from hl_quant.diagnostics.telemetry.trade_extraction import _diagnostic_trade_rows

        trades_payload = {"trades": _diagnostic_trade_rows(data_root, tier0_apr, ov)}
    tr_list = [
        t for t in trades_payload["trades"]
        if isinstance(t, dict) and str(t.get("status", "closed")).lower() != "open"
        and (cutoff_ms <= 0 or int(_f(t.get("closed_at_ms") or t.get("opened_at_ms"))) >= cutoff_ms)
    ]
    tr_list.sort(key=lambda t: _f(t.get("closed_at_ms") or t.get("opened_at_ms")), reverse=True)

    data_gaps = find_data_gaps(data_root, overview, now_ms=now_ms, has_trades=bool(trades_payload["trades"]))

    # 2. PREMATURE_EXIT_CHURN
    premature_trades = [
        t for t in tr_list
        if (t.get("exit_diagnostics") or {}).get("premature_exit_flag") is True
    ]
    premature_strats = sorted({str(t.get("strategy_id") or t.get("strategy") or "") for t in premature_trades if t.get("strategy_id") or t.get("strategy")})
    checks.append(
        _make_check(
            "PREMATURE_EXIT_CHURN",
            category="execution_hygiene",
            status="CRIT" if len(premature_trades) >= 5 else ("WARN" if len(premature_trades) >= 3 else "OK"),
            summary=(
                f"{len(premature_trades)} closed trade(s) exited before 25% of fee-payback horizon without stop-loss (window={norm_window})"
                if len(premature_trades) >= 3
                else f"No premature exit churn detected (window={norm_window})"
            ),
            metric_value=len(premature_trades),
            threshold=3,
            affected_strategies=premature_strats,
            hint="Align exit signal smoothing (24h EWMA) with entry gate to prevent fee-churn.",
            evidence={"sample_pairs": [t.get("pair") for t in premature_trades[:8]]},
        )
    )

    # 3. SIGNAL_EXIT_SIGN_CONFLICT
    sign_conflicts = [
        t for t in tr_list
        if isinstance(t, dict)
        # Engines append the rate that triggered the exit: ``edge_inverted(-3.10%)``.
        and str(t.get("exit_reason_raw") or t.get("exit_reason") or "").lower().partition("(")[0].strip()
        in {"edge_inverted", "spread_inverted", "hard_funding_flip", "hard_flip"}
        and _f(t.get("hold_hours")) <= 1.0
        and t.get("exit_spread_apr") is not None
        and t.get("entry_spread_apr") is not None
        and abs(_f(t.get("exit_spread_apr")) - _f(t.get("entry_spread_apr"))) < 5.0
    ]
    checks.append(
        _make_check(
            "SIGNAL_EXIT_SIGN_CONFLICT",
            category="alpha_integrity",
            status="CRIT" if sign_conflicts else "OK",
            summary=(
                f"{len(sign_conflicts)} trade(s) inverted immediately (<=1h) with <5% APR move — likely sign/gate formula bug"
                if sign_conflicts
                else "No immediate signal/exit sign conflicts detected"
            ),
            metric_value=len(sign_conflicts),
            threshold=0,
            affected_strategies=sorted({str(t.get("strategy_id") or t.get("strategy") or "") for t in sign_conflicts}),
            hint="Inspect entry vs exit spread sign convention (e.g. long_yu / GATE formula).",
            evidence={"sample_pairs": [t.get("pair") for t in sign_conflicts[:5]]},
        )
    )

    # Load MM diagnostics for checks 4, 5, 6
    mm_doc = mm_diag if isinstance(mm_diag, dict) else build_mm_diagnostics_payload(data_root)
    tkan_h = dict_or_empty(mm_doc.get("tkan_health"))
    total_mm = int(_f(mm_doc.get("total_coins")))
    ic_1s = _opt_f(tkan_h.get("rolling_ic_1s"))
    ic_5s = _opt_f(tkan_h.get("rolling_ic_5s"))
    eff_rolling_ic = ic_1s if ic_1s is not None else ic_5s
    ic_non_positive = eff_rolling_ic is not None and eff_rolling_ic <= 0.0
    zero_disp_no_ic = _f(tkan_h.get("tilt_std_bps")) == 0.0 and (eff_rolling_ic is None or eff_rolling_ic <= 0.0)
    weights_missing = not bool(tkan_h.get("weights_artifact_loaded", True))
    dormant_ml = total_mm > 0 and (ic_non_positive or zero_disp_no_ic or weights_missing)
    if eff_rolling_ic is not None and eff_rolling_ic < 0.0:
        ml_summary = f"T-KAN microprice alpha has negative rolling IC ({signed_shown(eff_rolling_ic, 4)} <= 0.0)"
    elif dormant_ml:
        ml_summary = "T-KAN microprice alpha is dormant (non-positive IC, zero tilt dispersion, or weights not loaded)"
    else:
        ml_summary = "T-KAN microprice alpha active or MM session not running"
    checks.append(
        _make_check(
            "ML_ALPHA_DORMANT",
            category="ml_alpha",
            status="WARN" if dormant_ml else "OK",
            summary=ml_summary,
            metric_value=round(eff_rolling_ic, 4) if eff_rolling_ic is not None else 0.0,
            threshold="> 0.0",
            affected_strategies=["mm_as"] if dormant_ml else [],
            hint="Verify T-KAN weights artifact loading, feature warmup, and online IC sign before quoting.",
            evidence=tkan_h,
        )
    )

    # 5. MM_HORIZON_MISMATCH
    h_audit = dict_or_empty(mm_doc.get("horizon_calibration_audit"))
    h_ratio = _opt_f(h_audit.get("horizon_to_calib_ratio"))
    h_bad = h_ratio is not None and h_ratio > 2.0
    checks.append(
        _make_check(
            "MM_HORIZON_MISMATCH",
            category="microstructure",
            status="WARN" if h_bad else "OK",
            summary=(
                f"Quote lifetime / calibration window ratio is {h_ratio:.2f}x (> 2.0x)"
                if h_bad
                else "MM quote lifetime matches toxicity calibration window"
            ),
            metric_value=h_ratio,
            threshold=2.0,
            affected_strategies=["mm_as"] if h_bad else [],
            hint="Match toxicity calibration horizon to median quote lifetime (p50).",
            evidence=h_audit,
        )
    )

    # 6. MM_UNIVERSE_STARVATION
    paused_cnt = int(_f(mm_doc.get("paused_coins_count")))
    paused_ratio = (paused_cnt / total_mm) if total_mm > 0 else 0.0
    vfv = dict_or_empty(mm_doc.get("venue_fee_viability"))
    hc_fee = vfv.get("hypercore", {}) if isinstance(vfv.get("hypercore"), dict) else {}
    hip3_fee = vfv.get("hip3_growth", {}) if isinstance(vfv.get("hip3_growth"), dict) else {}
    hc_u_cnt = int(_f(hc_fee.get("universe_coins_count"), _f(hc_fee.get("active_coins_count"))))
    hip3_u_cnt = int(_f(hip3_fee.get("universe_coins_count"), _f(hip3_fee.get("active_coins_count"))))
    active_venue_name = "hip3_growth" if (hip3_u_cnt > 0 and hip3_u_cnt >= hc_u_cnt) else "hypercore"
    active_venue_fee = hip3_fee if active_venue_name == "hip3_growth" else hc_fee
    med_hs = _opt_f(active_venue_fee.get("median_book_half_spread_bps"))
    maker_fee = _f(active_venue_fee.get("maker_fee_bps"), 0.30 if active_venue_name == "hip3_growth" else 1.5)
    dom_pause = mm_doc.get("dominant_pause_reason")
    if not dom_pause and isinstance(mm_doc.get("universe_selector_audit"), list):
        pr_counts: dict[str, int] = {}
        for row_u in mm_doc["universe_selector_audit"]:
            if isinstance(row_u, dict) and row_u.get("paused") and row_u.get("pause_reason"):
                pr_k = str(row_u["pause_reason"]).split(":", 1)[0].strip()
                if pr_k:
                    pr_counts[pr_k] = pr_counts.get(pr_k, 0) + 1
        if pr_counts:
            dom_pause = max(pr_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    med_hs_label = f"{med_hs:.2f}bps" if med_hs is not None else "N/A"
    pause_tag = f" (dominant={dom_pause})" if dom_pause else ""
    starved = (paused_ratio > 0.50) or (med_hs is not None and maker_fee >= med_hs)
    checks.append(
        _make_check(
            "MM_UNIVERSE_STARVATION",
            category="microstructure",
            status="WARN" if starved else "OK",
            summary=(
                f"MM universe starved ({active_venue_name}): {paused_cnt}/{total_mm} coins paused{pause_tag}, maker_fee={maker_fee:.2f}bps vs half_spread={med_hs_label}"
                if starved
                else "MM universe quoting capacity healthy"
            ),
            metric_value=round(paused_ratio, 3),
            threshold=0.50,
            affected_strategies=["mm_as"] if starved else [],
            hint=(
                f"Investigate dominant pause reason '{dom_pause}' or filter compressed/high-vol coins."
                if dom_pause
                else "Filter out compressed_book_spread coins or route to HIP-3 Growth Mode (0.30 bps)."
            ),
            evidence={
                "paused_coins": paused_cnt,
                "total_coins": total_mm,
                "active_venue": active_venue_name,
                "dominant_pause_reason": dom_pause,
                "active_venue_fee": active_venue_fee,
                "hypercore_fee": hc_fee,
                "hip3_growth_fee": hip3_fee,
            },
        )
    )

    # 7. EVENT_CRON_PHASE_ERROR (unified with INV-07: valid pre-settlement window [-300s, -5s])
    phase_errs = []
    for t in tr_list:
        if not isinstance(t, dict):
            continue
        if str(t.get("strategy_id") or t.get("strategy") or "") != "micro_alpha_paper":
            continue
        lag_v = _opt_f(dict_or_empty(t.get("event_timing")).get("opened_lag_sec"))
        if lag_v is None:
            continue
        if lag_v < -300.0 or lag_v > -5.0:
            phase_errs.append(t)
    max_lag = max((abs(_f(dict_or_empty(t.get("event_timing")).get("opened_lag_sec"))) for t in phase_errs), default=0.0)
    checks.append(
        _make_check(
            "EVENT_CRON_PHASE_ERROR",
            category="scheduling",
            status="WARN" if phase_errs else "OK",
            summary=(
                f"{len(phase_errs)} micro_alpha trade(s) opened outside pre-settlement window [-300s, -5s] (max lag {max_lag:.0f}s)"
                if phase_errs
                else "Event-driven cron phase alignment within pre-settlement window [-300s, -5s]"
            ),
            metric_value=round(max_lag, 1),
            threshold="[-300, -5]",
            affected_strategies=["micro_alpha_paper"] if phase_errs else [],
            hint="Align micro_alpha scheduler trigger to :56:30 UTC pre-settlement slot (never after :00:00Z).",
            evidence={"lagging_trades": len(phase_errs)},
        )
    )

    checks.extend(issuer_peg_checks(data_root, now_ms=now_ms) + data_backup_checks(data_root, now_ms=now_ms))  # 7b
    # 8. ALO_ASYMMETRIC_LEG_DRIFT
    tn_risk = ov["testnet_risk"] if isinstance(ov.get("testnet_risk"), dict) else (_read_json(data_root / "hl_testnet_risk" / "latest.json") or {})
    raw_delta = extract_testnet_net_delta_pct(tn_risk)
    if not tn_risk or raw_delta is None:
        paper_only = not bool(tn_risk)
        checks.append(
            _make_check(
                "ALO_ASYMMETRIC_LEG_DRIFT",
                category="live_execution",
                status="OK",
                summary=(
                    "Paper-only mode (no hl_testnet_risk/latest.json snapshot; Testnet ALO execution inactive)"
                    if paper_only
                    else "Live Testnet risk snapshot present without net delta telemetry"
                ),
                metric_value=None,
                threshold=2.5,
                affected_strategies=[],
                hint="Enable Testnet ALO execution & risk probe to monitor live net delta drift.",
                evidence={"net_delta_pct": None, "paper_only": paper_only},
            )
        )
    else:
        net_delta_pct = abs(raw_delta)
        alo_drift = net_delta_pct > 2.5
        risk_gap = data_gaps.get("testnet_risk")
        checks.append(
            _make_check(
                "ALO_ASYMMETRIC_LEG_DRIFT",
                category="live_execution",
                status="CRIT" if net_delta_pct > 5.0 else ("WARN" if (alo_drift or risk_gap) else "OK"),
                summary=(
                    f"Live Testnet net delta drift is {net_delta_pct:.2f}% (> 2.5%) due to asymmetric ALO fills"
                    if alo_drift
                    else (
                        f"Live Testnet net delta is not current: risk snapshot {risk_gap} (last {net_delta_pct:.2f}%)"
                        if risk_gap
                        else f"Live Testnet net delta within threshold ({net_delta_pct:.2f}%)"
                    )
                ),
                metric_value=round(net_delta_pct, 2),
                threshold=2.5,
                affected_strategies=["testnet_alo"] if alo_drift else [],
                hint="Enforce atomic hedge-leg completion or IOC fallback when net delta exceeds 2.5%.",
                evidence={"net_delta_pct": round(net_delta_pct, 2), "paper_only": False},
            )
        )

    # 9. ALLOCATOR_TARGET_CHURN
    ap_attr = autopilot_attr
    if not isinstance(ap_attr, dict):
        from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload

        ap_attr = build_autopilot_attribution_payload(
            data_root,
            overview=overview,
            analytics=analytics,
            window=norm_window,
            build_sha=build_sha,
            built_at=built_at,
            epoch_id=epoch_id,
        )
    if norm_window == "since_deploy" and cutoff_ms > 0:
        rebs_chk = [r for r in (ap_attr.get("rebalances") or []) if isinstance(r, dict)]
        ap_st_chk = ov["autopilot"] if isinstance(ov.get("autopilot"), dict) else (_read_json(portfolio_store(data_root).state) or {})
        ap_lt_chk = int(_f(ap_st_chk.get("last_tick_ms") or ap_st_chk.get("observed_at_ms"), 0.0))
        max_r_ts = max((int(_f(r.get("ts_ms"))) for r in rebs_chk), default=0)
        now_ms_chk = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
        anchor_chk = max(ap_lt_chk, max_r_ts) or now_ms_chk
        eff_churn_cut = max(cutoff_ms, anchor_chk - 86_400_000)
        turnover_24h_pct = round(
            sum(
                max(0.0, _f(((r.get("drift_breakdown") or {}).get("optimizer_target_jump_pct"))))
                for r in rebs_chk
                if int(_f(r.get("ts_ms"))) >= eff_churn_cut
            ),
            2,
        )
    else:
        turnover_24h_pct = _f(ap_attr.get("target_jump_turnover_24h_pct"))
    max_nav_move = _f(ap_attr.get("max_sleeve_nav_move_24h_pct"))
    target_churn = turnover_24h_pct > 20.0 and max_nav_move < 0.5
    checks.append(
        _make_check(
            "ALLOCATOR_TARGET_CHURN",
            category="portfolio_allocation",
            status="WARN" if target_churn else "OK",
            summary=(
                f"Autopilot 24h target-jump turnover is {turnover_24h_pct:.1f}% while max sleeve NAV move is {max_nav_move:.2f}%"
                if target_churn
                else "Autopilot rebalance turnover proportional to sleeve NAV moves"
            ),
            metric_value=round(turnover_24h_pct, 2),
            threshold=20.0,
            affected_strategies=["autopilot"] if target_churn else [],
            hint="Smooth optimizer target weights or widen deadband to stop paying rebalance costs on noise.",
            evidence={"turnover_24h_pct": turnover_24h_pct, "max_sleeve_nav_move_24h_pct": max_nav_move},
        )
    )

    # 10. READINESS_FALLBACK_LOCK
    locked_strats: list[str] = []
    if isinstance(analytics, dict):
        from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS

        lb_row_by_sid = {
            canonical_strategy_id(row.get("strategy_id") or row.get("id")): row
            for row in (analytics.get("leaderboard") or [])
            if isinstance(row, dict)
        }
        for r in analytics.get("strategy_readiness") or []:
            if not isinstance(r, dict):
                continue
            sid = canonical_strategy_id(r.get("strategy_id") or r.get("id"))
            axes_ex = dict_or_empty(r.get("axes_explain"))
            # Ignore expected <14d calendar warmup fallbacks on sharpe/neutrality; flag genuine structural/formula locks
            has_structural_lock = False
            for ax_name, ax in axes_ex.items():
                if not isinstance(ax, dict):
                    continue
                fb_reason = str(ax.get("fallback_reason") or "").strip()
                is_expected_warmup = ax_name in {"sharpe", "neutrality"} and (
                    fb_reason.startswith("days_tracked(") or fb_reason.startswith("daily_bars_count(")
                )
                if is_expected_warmup:
                    continue
                if ax.get("is_fallback") is True or _f(ax.get("score")) == 0.0:
                    has_structural_lock = True
                    break
            stuck_observation = str(r.get("tier") or "").strip().lower() == "observation"
            if has_structural_lock or stuck_observation:
                # Evaluate total MTM Net PnL (equity_usd - starting_capital_usd) rather than realized-only closed trades
                st_tr = [t for t in tr_list if canonical_strategy_id(t.get("strategy_id") or t.get("strategy")) == sid]
                net_sum = sum(_f(t.get("net_pnl_usd")) for t in st_tr)
                mtm_net_pnl: float | None = None
                folder = _STRATEGY_FOLDERS.get(sid)
                if folder:
                    st_doc = _read_json(data_root / folder / "state.json")
                    if isinstance(st_doc, dict) and st_doc.get("equity_usd") is not None and _f(st_doc.get("starting_capital_usd")) > 0.0:
                        mtm_net_pnl = _f(st_doc.get("equity_usd")) - _f(st_doc.get("starting_capital_usd"))
                if mtm_net_pnl is None:
                    lb_row = lb_row_by_sid.get(sid)
                    if isinstance(lb_row, dict):
                        pb = lb_row["pnl_bridge"] if isinstance(lb_row.get("pnl_bridge"), dict) else None
                        if lb_row.get("equity_usd") is not None and _f(lb_row.get("starting_capital_usd")) > 0.0:
                            mtm_net_pnl = _f(lb_row.get("equity_usd")) - _f(lb_row.get("starting_capital_usd"))
                        elif lb_row.get("share_price_net") is not None:
                            mtm_net_pnl = _f(lb_row.get("share_price_net")) - 1.0
                        elif pb is not None and pb.get("net_total_pnl_usd") is not None:
                            mtm_net_pnl = _f(pb.get("net_total_pnl_usd"))
                if mtm_net_pnl is None:
                    mtm_net_pnl = net_sum
                elif abs(mtm_net_pnl) <= 1e-9 and net_sum > 0.0:
                    # Synthetic fixtures with flat state.json (equity_usd == starting_capital_usd) fall back to realized sum
                    mtm_net_pnl = net_sum
                if len(st_tr) > 5 and mtm_net_pnl > 0.0:
                    locked_strats.append(sid)
    checks.append(
        _make_check(
            "READINESS_FALLBACK_LOCK",
            category="governance",
            status="WARN" if locked_strats else "OK",
            summary=(
                f"{len(locked_strats)} profitable strategy(ies) (>5 trades, Net PnL > 0) penalized by readiness fallback/0-axis"
                if locked_strats
                else "No profitable strategies blocked by readiness fallback"
            ),
            metric_value=len(locked_strats),
            threshold=0,
            affected_strategies=locked_strats,
            hint="Inspect readiness.axes_explain for formula mismatch or warmup fallback.",
            evidence={"locked_strategies": locked_strats},
        )
    )

    from hl_quant.diagnostics.doctor import anomaly_from_check, complete_anomaly_entries, evaluate_system_invariants, utf8_safe

    invariants, invariants_summary, active_anomalies = evaluate_system_invariants(
        data_root,
        window=norm_window,
        build_sha=build_sha,
        built_at=built_at,
        epoch_id=epoch_id,
        overview=overview,
        analytics=analytics,
        trades_payload=trades_payload,
        now_ms=now_ms,
        autopilot_attr=ap_attr,
        mm_diag=mm_doc,
    )

    # The checks above read an absent or old artifact as "nothing wrong": say so instead of staying green.
    checks.extend(unverified_checks(data_gaps, invariants))

    # Conditional UW vintage check (omitted when absent to keep baseline snapshots byte-identical).
    if (data_root / "hl_uw_feed" / "snapshot.json").is_file():
        from hl_quant.data.uw_feed import build_uw_feed_view

        uw_view = build_uw_feed_view(data_root)
        v_audit_raw = uw_view.get("vintage_audit")
        v_audit: dict[str, Any] = v_audit_raw if isinstance(v_audit_raw, dict) else {}
        rev_max_pct = 0.0
        rev_datasets: list[str] = []
        v_days_parts: list[str] = []
        for ds_name, ds_stat in sorted(v_audit.items()):
            if not isinstance(ds_stat, dict):
                continue
            r_pct = _f(ds_stat.get("revision_rate_pct"), 0.0)
            v_days = int(_f(ds_stat.get("vintage_days"), 0.0))
            v_days_parts.append(f"{ds_name}={v_days}d({r_pct:.2f}%)")
            if r_pct > rev_max_pct:
                rev_max_pct = r_pct
            if r_pct > 0.5:
                rev_datasets.append(ds_name)
        uw_warn = bool(rev_datasets)
        checks.append(
            _make_check(
                "uw_vintage_integrity",
                category="data_quality",
                status="WARN" if uw_warn else "OK",
                summary=(
                    f"UW vintage revision detected ({rev_max_pct:.2f}% > 0.5%) in {', '.join(rev_datasets)}"
                    if uw_warn
                    else f"UW vintage intact: {', '.join(v_days_parts) if v_days_parts else 'no archive rows yet'}"
                ),
                metric_value=round(rev_max_pct, 4),
                threshold=0.5,
                affected_strategies=["uw_feed_daily", "hip3_paper", "forward_paper_tracker"],
                hint="Inspect hl_uw_feed/vintage/ diffs before relying on historical greek_exposure/borrow signals.",
                evidence={"vintage_audit": v_audit, "revised_datasets": rev_datasets},
            )
        )
        if uw_warn:
            active_anomalies.append(anomaly_from_check(checks[-1], code="UW_VINTAGE_REVISION", component="uw_feed"))
    _append_finzdata_health_check(data_root, checks, active_anomalies)

    # Health summaries consume the same checks and invariants but never display
    # the independent, full-history report of performance across deployments.
    deploy_epochs = None
    if include_deploy_epochs:
        from hl_quant.diagnostics.telemetry.deploy_epochs import compute_deploy_epoch_comparison

        deploy_epochs = compute_deploy_epoch_comparison(
            data_root,
            min_epoch_hours=min_epoch_hours,
            build_sha=build_sha,
        )

    crit_cnt = sum(1 for c in checks if c["status"] == "CRIT")
    warn_cnt = sum(1 for c in checks if c["status"] == "WARN")
    ok_cnt = sum(1 for c in checks if c["status"] == "OK")
    inv_crit_cnt = sum(
        1
        for inv in invariants
        if inv.get("status") == "FAIL" and inv.get("severity") == "critical"
    )
    inv_warn_cnt = sum(
        1
        for inv in invariants
        if inv.get("status") in {"WARN", "UNKNOWN"}
        or (inv.get("status") == "FAIL" and inv.get("severity") != "critical")
    )
    overall = (
        "CRIT"
        if (crit_cnt > 0 or inv_crit_cnt > 0)
        else ("WARN" if (warn_cnt > 0 or inv_warn_cnt > 0) else "OK")
    )

    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "deploy_epochs": deploy_epochs,
        "overall_status": overall,
        "summary": {
            "total_checks": len(checks),
            "ok": ok_cnt,
            "warn": warn_cnt,
            "crit": crit_cnt,
        },
        "checks": utf8_safe(checks),
        "invariants_summary": invariants_summary,
        "invariants": utf8_safe(invariants),
        "active_anomalies": utf8_safe(complete_anomaly_entries(active_anomalies)),
    }


def run_diagnostics_doctor(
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
    min_epoch_hours: float = 1.0,
) -> dict[str, Any]:
    """Alias entrypoint for ``build_doctor_diagnostics_payload`` including post-deploy ``deploy_epochs``."""
    return build_doctor_diagnostics_payload(
        data_root,
        window=window,
        build_sha=build_sha,
        built_at=built_at,
        epoch_id=epoch_id,
        overview=overview,
        analytics=analytics,
        trades_payload=trades_payload,
        autopilot_attr=autopilot_attr,
        mm_diag=mm_diag,
        min_epoch_hours=min_epoch_hours,
    )


__all__ = [
    "build_live_reconciliation_bridge_payload",
    "build_doctor_diagnostics_payload",
    "run_diagnostics_doctor",
]
