"""Quantitative System Invariants (INV-01..INV-12), Overview Diagnostics & Domain SLA Checks.

Evaluates 12 strict mathematical business invariants in-memory over existing JSON/Parquet
snapshots (<20 ms, zero external HTTP/DB calls) so silent alpha leaks, autopilot ping-pong
churn, cron phase drift, dormant ML models, and trapped testnet collateral surface immediately
in ``GET /api/v1/diagnostics/doctor``, ``GET /api/v1/overview``, ``GET /api/v1/scheduler/status``,
and ``GET /api/v1/metrics``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import read_json_safe

_JOB_SPECS_CACHE: dict[str, Any] | None = None

_CARRY_SLEEVE_FOLDERS: tuple[tuple[str, str], ...] = (
    ("spot_perp_paper", "hl_spot_perp_paper"),
    ("cross_dex_paper", "hl_cross_dex_paper"),
    ("cex_dex_paper", "hl_cex_dex_paper"),
    ("hip3_paper", "hl_hip3_paper"),
    ("boros_paper", "hl_boros_paper"),
)

_ALL_PAPER_SLEEVE_FOLDERS: tuple[tuple[str, str], ...] = (
    ("spot_perp_paper", "hl_spot_perp_paper"),
    ("cross_dex_paper", "hl_cross_dex_paper"),
    ("cex_dex_paper", "hl_cex_dex_paper"),
    ("hip3_paper", "hl_hip3_paper"),
    ("stat_arb_paper", "hl_stat_arb_paper"),
    ("boros_paper", "hl_boros_paper"),
    ("micro_alpha_paper", "hl_micro_alpha_paper"),
    ("xsec_alpha_paper", "hl_xsec_alpha_paper"),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper"),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper"),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper"),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper"),
    ("listing_short_paper", "hl_listing_short_paper"),
    ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper"),
)

_MARKET_NEUTRAL_SLEEVES: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "hip3_paper",
    "stat_arb_paper",
    "boros_paper",
    "micro_alpha_paper",
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
)

_DIRECTIONAL_OR_RV_SLEEVES: frozenset[str] = frozenset(
    {
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "listing_short_paper",
        "stat_arb_paper",
        # Runs the xsec engine (dollar/BTC-beta neutral long/short basket), not a carry sleeve.
        "promoted_alpha_pool_paper",
    }
)

_JOB_ARTIFACT_KEY: dict[str, str] = {
    "onchain_events": "onchain_events",
    "metamodel_paper": "metamodel_paper",
    "testnet_executor": "testnet_audit",
    "cex_dex_paper": "cex_dex_paper",
    "cross_dex_paper": "cross_dex_paper",
    "frontier_persistence": "frontier_history",
    "hip3_paper": "hip3_paper",
    "cross_dex_scan": "cross_dex_scan",
    "spot_perp_paper": "spot_perp_paper",
    "stat_arb_paper": "stat_arb_paper",
    "hlp_delta_hedge": "hlp_hedge",
    "mm_paper_queue": "mm_paper_queue",
    "hyperevm_defi_scan": "hyperevm_defi",
    "liq_funding_alpha": "liq_funding_alpha",
    "autopilot_allocator": "autopilot",
    "mm_calibration": "mm_calibration",
    "boros_paper": "boros_paper",
    "micro_alpha_paper": "micro_alpha_paper",
    "xsec_alpha_paper": "xsec_alpha_paper",
    "xs_funding_shock_paper": "xs_funding_shock_paper",
    "xs_session_vol_paper": "xs_session_vol_paper",
    "xs_clv_pressure_paper": "xs_clv_pressure_paper",
    "xs_funding_vr_paper": "xs_funding_vr_paper",
    "listing_short_paper": "listing_short_paper",
    "xs_meta_combiner": "xs_meta_combiner",
    "unified_portfolio_shadow": "unified_portfolio_shadow",
    "shadow_runner_eval": "shadow_runner_eval",
    "carry_risk_monitor": "carry_risk_monitor",
    "settlement_study": "settlement_study",
    "testnet_attribution": "testnet_attribution",
    "testnet_risk_probe": "testnet_risk",
    "testnet_reconciliation": "reconciliation",
}


def _f(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _parse_utc_dt(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            return None
        sec = val / 1000.0 if val > 1e11 else val
        return datetime.fromtimestamp(sec, tz=timezone.utc)
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith(" UTC"):
        text = text[:-4] + "+00:00"
    elif text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _get_job_specs_by_name() -> dict[str, Any]:
    global _JOB_SPECS_CACHE
    if _JOB_SPECS_CACHE is None:
        try:
            from hl_quant.scheduler import build_job_specs

            _JOB_SPECS_CACHE = {spec.name: spec for spec in build_job_specs()}
        except Exception:
            _JOB_SPECS_CACHE = {}
    return _JOB_SPECS_CACHE


def build_mm_feature_health(
    mm_session: dict[str, Any] | None,
    *,
    calibration: dict[str, Any] | None = None,
    calibration_mtime_ms: int | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Compute top-level ``feature_health`` summary for ``mm_session`` / ``mm_paper_queue``.

    Surfaces silent ML/T-KAN cold-start, lead-lag coverage, active-vs-calibrated universe
    desynchronization, and fee-tier PnL breakdown (HIP-3 Growth 0.3 bps vs Core 1.5 bps).
    """
    sess = mm_session if isinstance(mm_session, dict) else {}
    summaries = sess.get("summaries") if isinstance(sess.get("summaries"), dict) else {}
    if not summaries and isinstance(sess.get("summary"), dict) and sess["summary"].get("coin"):
        summaries = {str(sess["summary"]["coin"]): sess["summary"]}

    cal = calibration if isinstance(calibration, dict) else {}
    if isinstance(cal.get("coins"), dict):
        cal_coins = cal["coins"]
    else:
        cal_coins = {k: v for k, v in cal.items() if isinstance(v, dict)}

    sess_obs_ms = int(_f(sess.get("observed_at_ms"), 0.0))
    eff_now_ms = int(
        now_ms
        if now_ms and now_ms > 0
        else (sess_obs_ms if sess_obs_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    )
    cal_file_age_min: float | None = None
    if calibration_mtime_ms and calibration_mtime_ms > 0:
        cal_file_age_min = max(0.0, (eff_now_ms - calibration_mtime_ms) / 60_000.0)

    raw_active_univ = sess.get("active_universe")
    active_univ_set: set[str] | None = (
        {str(c).strip() for c in raw_active_univ if str(c).strip()}
        if isinstance(raw_active_univ, list) and raw_active_univ
        else None
    )

    tkan_nonzero = 0
    lead_lag_active = 0
    any_weights_loaded = bool(sess.get("tkan_weights_loaded") is True)
    warmups: list[float] = []

    active_coins: list[str] = []
    paused_coins: list[str] = []
    uncalibrated_active: list[str] = []
    calibrated_but_halted: list[str] = []

    tier_acc: dict[str, dict[str, float]] = {
        "hip3_growth_0_3bps": {"fills": 0.0, "net_pnl": 0.0, "mk_num": 0.0, "mk_den": 0.0},
        "core_standard_1_5bps": {"fills": 0.0, "net_pnl": 0.0, "mk_num": 0.0, "mk_den": 0.0},
    }

    for coin_k, csum in summaries.items():
        if not isinstance(csum, dict):
            continue
        c_name = str(csum.get("coin") or coin_k)
        pause_reason = str(csum.get("halt_reason") or csum.get("pause_reason") or "").strip()
        is_paused = bool(csum.get("paused") or pause_reason)
        inv_abs = abs(_f(csum.get("inventory_usd"), 0.0))
        is_retired = active_univ_set is not None and c_name not in active_univ_set and inv_abs <= 1e-6

        # Fee-tier breakdown covers all summaries that accumulated fills / PnL
        maker_fee = _opt_f(csum.get("maker_fee_bps"))
        is_growth = bool(
            csum.get("hip3_growth_mode") is True
            or csum.get("is_growth_mode") is True
            or (maker_fee is not None and maker_fee <= 0.5)
            or (":" in c_name and (maker_fee is None or maker_fee <= 0.5))
        )
        t_key = "hip3_growth_0_3bps" if is_growth else "core_standard_1_5bps"
        fills_c = max(0, int(_f(csum.get("fills_count"), _f(csum.get("fills")))))
        net_pnl_c = _f(csum.get("net_pnl_usd"))
        mk60 = _opt_f(csum.get("vw_markout_60s_bps"))
        if mk60 is None:
            mk60 = _opt_f(csum.get("vw_markout_30s_bps"))
        tier_acc[t_key]["fills"] += fills_c
        tier_acc[t_key]["net_pnl"] += net_pnl_c
        if mk60 is not None and (fills_c > 0 or mk60 != 0.0):
            w_mk = float(fills_c) if fills_c > 0 else 1.0
            tier_acc[t_key]["mk_num"] += mk60 * w_mk
            tier_acc[t_key]["mk_den"] += w_mk

        if is_retired:
            continue

        # T-KAN signal activity (scoped strictly to non-retired active/open-inventory coins)
        t_tilt = _opt_f(csum.get("tkan_tilt_bps"))
        if t_tilt is None:
            t_tilt = _opt_f(csum.get("tkan_tilt_p90_bps"))
        t_ic = _opt_f(csum.get("tkan_alpha_ic"))
        if t_ic is None:
            t_ic = _opt_f(csum.get("tkan_ic_1s"))
        if t_ic is None:
            t_ic = _opt_f(csum.get("tkan_ic_5s"))
        if (t_tilt is not None and abs(t_tilt) > 1e-9) or (t_ic is not None and abs(t_ic) > 1e-9):
            tkan_nonzero += 1
            any_weights_loaded = True
        if csum.get("tkan_weights_loaded") is True:
            any_weights_loaded = True
        wu = _opt_f(csum.get("tkan_warmup_pct"))
        if wu is not None:
            warmups.append(wu)

        # Lead-lag activity
        ll_active = bool(
            csum.get("lead_active") is True
            or int(_f(csum.get("lead_pulls_count"), _f(csum.get("lead_pulls")))) > 0
            or abs(_f(csum.get("lead_pull_saved_bps"))) > 1e-9
            or abs(_f(csum.get("lead_impulse_bps"))) > 1e-9
        )
        if ll_active:
            lead_lag_active += 1

        # Calibration freshness per coin
        has_explicit_age = "calibration_age_min" in csum
        cal_age_min = _opt_f(csum.get("calibration_age_min"))
        cal_entry = cal_coins.get(c_name) if isinstance(cal_coins.get(c_name), dict) else None
        norm_pause_reason = pause_reason.split(":", 1)[0].strip() if pause_reason else ""
        cal_ok_flag = (
            csum.get("calibration_ok") is not False
            and norm_pause_reason != "uncalibrated_kappa_fit"
            and (cal_entry is None or cal_entry.get("calibration_ok", True) is not False)
        )
        if has_explicit_age:
            is_calibrated = (
                cal_ok_flag
                and cal_age_min is not None
                and cal_age_min < 300.0
                and csum.get("calibration_stale") is not True
            )
        elif cal_entry is not None:
            cal_ok = bool(cal_entry.get("calibration_ok", True))
            ent_age = _opt_f(cal_entry.get("calibration_age_min"))
            if ent_age is None:
                ent_ts = _opt_f(cal_entry.get("calibrated_at_ms") or cal_entry.get("observed_at_ms"))
                if ent_ts is not None and ent_ts > 0:
                    ent_age = max(0.0, (eff_now_ms - ent_ts) / 60_000.0)
                else:
                    ent_age = cal_file_age_min
            is_calibrated = cal_ok and (ent_age is None or ent_age < 300.0)
        else:
            is_calibrated = False

        has_cal_artifact = cal_ok_flag and (
            bool(cal_entry is not None and cal_entry.get("calibration_ok", True))
            or (has_explicit_age and cal_age_min is not None)
        )
        if is_paused:
            paused_coins.append(c_name)
            if is_calibrated or has_cal_artifact:
                calibrated_but_halted.append(c_name)
        else:
            active_coins.append(c_name)
            if not is_calibrated:
                uncalibrated_active.append(c_name)

    total_summaries = len(summaries)
    if total_summaries == 0:
        tkan_status = "no_session"
    elif tkan_nonzero > 0:
        tkan_status = "active"
    elif (not any_weights_loaded) or (warmups and (sum(warmups) / len(warmups)) < 100.0):
        tkan_status = "inactive_cold_start"
    else:
        tkan_status = "dormant_zero_signal"

    if active_coins:
        cal_cov_pct = round(((len(active_coins) - len(uncalibrated_active)) / len(active_coins)) * 100.0, 2)
    elif calibrated_but_halted or total_summaries > 0:
        cal_cov_pct = 0.0
    else:
        cal_cov_pct = 100.0

    fee_tier_breakdown: dict[str, dict[str, Any]] = {}
    for t_key, acc in tier_acc.items():
        vw_mk = round(acc["mk_num"] / acc["mk_den"], 2) if acc["mk_den"] > 0.0 else None
        fee_tier_breakdown[t_key] = {
            "fills": int(acc["fills"]),
            "net_pnl_usd": round(acc["net_pnl"], 4),
            "vw_markout_60s_bps": vw_mk,
        }

    fresh_ok_cal: list[str] = []
    fresh_toxic_cal: list[str] = []
    fresh_nontoxic_fail_cal: list[str] = []
    for ck, cent in cal_coins.items():
        if not isinstance(cent, dict):
            continue
        ent_age = _opt_f(cent.get("calibration_age_min"))
        if ent_age is None:
            ent_ts = _opt_f(cent.get("calibrated_at_ms") or cent.get("observed_at_ms"))
            if ent_ts is not None and ent_ts > 0:
                ent_age = max(0.0, (eff_now_ms - ent_ts) / 60_000.0)
            else:
                ent_age = cal_file_age_min
        if ent_age is None or ent_age >= 300.0:
            continue
        if cent.get("calibration_ok") is True:
            fresh_ok_cal.append(str(ck))
        elif cent.get("toxic_at_calibration") is True:
            fresh_toxic_cal.append(str(ck))
        else:
            fresh_nontoxic_fail_cal.append(str(ck))

    return {
        "tkan_nonzero_coins_count": tkan_nonzero,
        "tkan_status": tkan_status,
        "lead_lag_active_coins_count": lead_lag_active,
        "calibrated_active_coverage_pct": cal_cov_pct,
        "uncalibrated_active": sorted(uncalibrated_active),
        "calibrated_but_halted": sorted(calibrated_but_halted),
        "paused_coins": sorted(paused_coins),
        "fresh_ok_calibrated": sorted(fresh_ok_cal),
        "fresh_toxic_calibrated": sorted(fresh_toxic_cal),
        "fresh_nontoxic_failed_calibrated": sorted(fresh_nontoxic_fail_cal),
        "fee_tier_breakdown": fee_tier_breakdown,
    }


def build_testnet_alo_diagnostics(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Compute ``testnet_alo_live.diagnostics`` execution blockers and concentration risk."""
    ov = overview or {}
    attr = (
        ov.get("attribution")
        if isinstance(ov.get("attribution"), dict)
        else (read_json_safe(data_root / "hl_testnet_attribution" / "attribution.json") or {})
    )
    tn_risk = (
        ov.get("testnet_risk")
        if isinstance(ov.get("testnet_risk"), dict)
        else (read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {})
    )
    ws = (
        ov.get("worker_status")
        if isinstance(ov.get("worker_status"), dict)
        else (read_json_safe(data_root / "hl_worker_status.json") or {})
    )
    cb = (
        ov.get("circuit_breaker")
        if isinstance(ov.get("circuit_breaker"), dict)
        else (read_json_safe(data_root / "circuit_breaker.json") or {})
    )

    eff_now_ms = int(now_ms if now_ms and now_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    cutoff_24h_ms = eff_now_ms - 86_400_000

    # Determine whether testnet_alo_live execution is enabled
    ws_enabled_flag = ws.get("testnet_execution_enabled") if isinstance(ws, dict) else None
    exec_job_enabled: bool | None = None
    if isinstance(ws, dict) and isinstance(ws.get("jobs"), list):
        for j in ws["jobs"]:
            if isinstance(j, dict) and str(j.get("name") or "") == "testnet_executor":
                exec_job_enabled = bool(j.get("enabled"))
                break
    testnet_enabled = bool(ws_enabled_flag is True or exec_job_enabled is True)
    explicitly_disabled = (ws_enabled_flag is False) and (exec_job_enabled is not True)

    # Count 24h non-dry-run orders placed from hl_testnet_audit.jsonl (or overview tail)
    orders_24h = 0
    latest_live_status: str | None = None
    audit_path = data_root / "hl_testnet_audit.jsonl"
    audit_recs: list[dict[str, Any]] = []
    if audit_path.is_file():
        try:
            for line in audit_path.read_text(encoding="utf-8").splitlines()[-500:]:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if isinstance(rec, dict):
                    audit_recs.append(rec)
        except Exception:
            audit_recs = []
    elif isinstance(ov.get("testnet_audit_recent"), list):
        audit_recs = [r for r in ov["testnet_audit_recent"] if isinstance(r, dict)]

    from hl_quant.hl_analytics_risk import is_dry_run_audit_rec

    live_audits = [r for r in audit_recs if not is_dry_run_audit_rec(r)]
    live_cycles_24h = 0
    non_empty_target_cycles_24h = 0
    book_blocked_cycles_24h = 0
    cb_halted_cycles_24h = 0
    book_blocked_coins_24h: set[str] = set()
    if live_audits:
        live_audits.sort(key=lambda r: int(_f(r.get("ts_ms"))))
        latest_live_status = str(live_audits[-1].get("status") or "") or None
        for r in live_audits:
            ts_r = int(_f(r.get("ts_ms")))
            if ts_r >= cutoff_24h_ms or ts_r == 0:
                live_cycles_24h += 1
                orders_24h += max(0, int(_f(r.get("placed_count"))))
                tw_r = r.get("target_weights")
                if isinstance(tw_r, dict) and any(abs(_f(v)) > 1e-9 for v in tw_r.values()):
                    non_empty_target_cycles_24h += 1
                ob_r = [str(c) for c in (r.get("oracle_band_blocked_coins") or []) if str(c).strip()]
                tb_r = [str(c) for c in (r.get("thin_book_blocked_coins") or []) if str(c).strip()]
                l2_r = r.get("l2_liquidity_rejections")
                l2_coins = [str(c) for c in (l2_r.keys() if isinstance(l2_r, dict) else ()) if str(c).strip()]
                if ob_r or tb_r or l2_coins:
                    book_blocked_cycles_24h += 1
                    book_blocked_coins_24h.update(ob_r + tb_r + l2_coins)
                viols_r = [str(v) for v in (r.get("violations") or []) if str(v).strip()]
                if any("circuit_breaker" in v.lower() for v in viols_r):
                    cb_halted_cycles_24h += 1

    perps_eq_opt = _opt_f(tn_risk.get("perps_equity_usd"))
    if perps_eq_opt is None:
        perps_eq_opt = _opt_f(attr.get("perps_equity_usd"))
    spot_usdc_raw = _opt_f(tn_risk.get("available_spot_usdc_usd"))
    if spot_usdc_raw is None:
        spot_usdc_raw = _opt_f(tn_risk.get("spot_usdc_usd"))
    if spot_usdc_raw is None:
        spot_usdc_raw = _opt_f(attr.get("spot_usdc_usd"))
    spot_usdc = max(0.0, spot_usdc_raw or 0.0)

    total_eq = _f(tn_risk.get("equity_usd"), _f(attr.get("equity_usd"), 0.0))
    if perps_eq_opt is not None:
        perps_eq = max(0.0, perps_eq_opt)
    else:
        perps_eq = max(0.0, total_eq - spot_usdc) if total_eq > 0.0 else 0.0

    free_margin_opt = _opt_f(tn_risk.get("free_margin_usd"))
    if perps_eq <= 1e-6:
        perps_avail = 0.0
    elif free_margin_opt is not None:
        perps_avail = round(min(perps_eq, max(0.0, free_margin_opt)), 2) if tn_risk.get("spot_to_perp_transfer_needed") else round(max(0.0, free_margin_opt), 2)
    else:
        perps_avail = round(perps_eq, 2)

    spot_trapped = round(spot_usdc, 2) if ((perps_eq < 50.0 and spot_usdc > 0.0) or bool(tn_risk.get("spot_to_perp_transfer_needed"))) else 0.0

    execution_blockers: list[str] = []
    if (perps_eq <= 1.0 and spot_usdc > 10.0) or bool(tn_risk.get("spot_to_perp_transfer_needed")):
        execution_blockers.append("perps_margin_zero_all_usdc_in_spot")
    elif perps_eq <= 50.0 and (testnet_enabled or bool(tn_risk) or bool(attr)):
        execution_blockers.append("perps_equity_below_minimum_50_usd")
    if bool(cb.get("tripped")) or latest_live_status == "kill_switch_triggered":
        execution_blockers.append("kill_switch_or_circuit_breaker_halted")
    if explicitly_disabled:
        execution_blockers.append("testnet_execution_disabled")
    zero_orders_benign = False
    cb_halted_24h = False
    if orders_24h == 0 and (testnet_enabled or bool(live_audits)):
        if perps_eq > 50.0 and spot_trapped <= 0.0 and live_cycles_24h > 0:
            if book_blocked_cycles_24h > 0:
                execution_blockers.append("testnet_book_or_oracle_blocked_24h")
            elif cb_halted_cycles_24h > 0 and non_empty_target_cycles_24h == 0:
                cb_halted_24h = True
            elif non_empty_target_cycles_24h == 0:
                zero_orders_benign = True
            else:
                execution_blockers.append("no_orders_placed_24h")
        else:
            execution_blockers.append("no_orders_placed_24h")
    orphans = tn_risk.get("orphan_positions") if isinstance(tn_risk.get("orphan_positions"), dict) else {}
    if orphans:
        execution_blockers.append(f"orphan_positions:{','.join(sorted(orphans.keys())[:5])}")

    if "perps_margin_zero_all_usdc_in_spot" in execution_blockers:
        idle_reason: str | None = "perps_margin_zero_all_usdc_in_spot"
    elif "kill_switch_or_circuit_breaker_halted" in execution_blockers:
        idle_reason = "kill_switch_or_circuit_breaker_halted"
    elif "testnet_execution_disabled" in execution_blockers:
        idle_reason = "testnet_execution_disabled"
    elif "perps_equity_below_minimum_50_usd" in execution_blockers:
        idle_reason = "perps_equity_below_minimum_50_usd"
    elif "testnet_book_or_oracle_blocked_24h" in execution_blockers:
        idle_reason = "testnet_book_or_oracle_blocked_24h"
    elif "no_orders_placed_24h" in execution_blockers:
        idle_reason = "no_orders_placed_24h"
    elif cb_halted_24h:
        idle_reason = "circuit_breaker_halted_24h"
    elif zero_orders_benign:
        idle_reason = "no_active_signals_flat_24h"
    else:
        idle_reason = None

    # Concentration risk & worst contributor
    per_coin = [c for c in (attr.get("per_coin") or []) if isinstance(c, dict)]
    if not per_coin and isinstance(tn_risk.get("per_coin"), list):
        per_coin = [c for c in tn_risk["per_coin"] if isinstance(c, dict)]

    neg_contributors: list[tuple[str, float]] = []
    illiquid_gt100 = 0
    explicit_illiquid = _opt_f(attr.get("illiquid_fills_gt_100bps_drift_count"))
    for c in per_coin:
        cname = str(c.get("coin") or "").strip()
        if not cname:
            continue
        pnl = _opt_f(c.get("net_pnl_usd"))
        if pnl is None:
            pnl = _opt_f(c.get("unrealized_pnl_mark_usd"))
        if pnl is not None and pnl < 0.0:
            neg_contributors.append((cname, pnl))
        if explicit_illiquid is None:
            drift_bps = _opt_f(c.get("vw_mark_drift_bps"))
            mk_bps = _opt_f(c.get("vw_markout_bps"))
            dev_pct = _opt_f(c.get("mark_oracle_dev_pct"))
            is_illiquid_drift = (
                (drift_bps is not None and abs(drift_bps) > 100.0)
                or (mk_bps is not None and abs(mk_bps) > 100.0)
                or (dev_pct is not None and abs(dev_pct) > 1.0)
            )
            if is_illiquid_drift:
                fc = int(_f(c.get("fills_count"), 1.0))
                illiquid_gt100 += max(1, fc)
    if explicit_illiquid is not None:
        illiquid_gt100 = max(0, int(explicit_illiquid))

    worst_coin: str | None = None
    worst_share_pct = 0.0
    if neg_contributors:
        total_loss = sum(abs(p) for _, p in neg_contributors)
        worst_coin, worst_pnl = min(neg_contributors, key=lambda item: item[1])
        if total_loss > 0.0:
            worst_share_pct = round((abs(worst_pnl) / total_loss) * 100.0, 2)

    tn_dd_hwm = _opt_f(tn_risk.get("drawdown_pct"))
    tn_dd_peak = _opt_f(tn_risk.get("drawdown_from_peak_pct"))
    tn_max_dd = _opt_f(tn_risk.get("max_drawdown_pct"))
    tn_cap_loss = _opt_f(tn_risk.get("capital_loss_pct"))

    return {
        "idle_reason": idle_reason,
        "perps_available_margin_usd": perps_avail,
        "perps_equity_usd": round(perps_eq, 2),
        "spot_usdc_trapped_usd": spot_trapped,
        "orders_24h": orders_24h,
        "live_cycles_24h": live_cycles_24h,
        "non_empty_target_cycles_24h": non_empty_target_cycles_24h,
        "book_blocked_cycles_24h": book_blocked_cycles_24h,
        "book_blocked_coins_24h": sorted(book_blocked_coins_24h),
        "cb_halted_cycles_24h": cb_halted_cycles_24h,
        "zero_orders_benign": zero_orders_benign,
        "testnet_execution_enabled": testnet_enabled,
        "explicitly_disabled": explicitly_disabled,
        "drawdown_pct": round(tn_dd_hwm, 4) if tn_dd_hwm is not None else None,
        "drawdown_from_peak_pct": round(tn_dd_peak, 4) if tn_dd_peak is not None else None,
        "max_drawdown_pct": round(tn_max_dd, 4) if tn_max_dd is not None else None,
        "capital_loss_pct": round(tn_cap_loss, 4) if tn_cap_loss is not None else None,
        "worst_contributor_coin": worst_coin,
        "worst_contributor_share_of_loss_pct": worst_share_pct,
        "illiquid_fills_gt_100bps_drift_count": illiquid_gt100,
        "execution_blockers": execution_blockers,
        "concentration_risk": {
            "worst_contributor_coin": worst_coin,
            "worst_contributor_share_of_loss_pct": worst_share_pct,
            "illiquid_fills_gt_100bps_drift_count": illiquid_gt100,
        },
    }


def _parse_cron_field(expr: str, lo: int, hi: int) -> tuple[int, ...] | None:
    """Parse a single 5-field cron token supporting ``*``, ``*/N``, ``a-b``, ``a-b/n``, and ``,`` lists."""
    s = str(expr or "").strip()
    if not s:
        return None
    vals: set[int] = set()
    for raw_part in s.split(","):
        part = raw_part.strip()
        if not part:
            return None
        step = 1
        has_step = "/" in part
        if has_step:
            base, step_s = part.split("/", 1)
            base = base.strip()
            try:
                step = int(step_s.strip())
            except ValueError:
                return None
            if step <= 0:
                return None
        else:
            base = part
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            try:
                start, end = int(a_s.strip()), int(b_s.strip())
            except ValueError:
                return None
            if start < lo or end > hi or start > end:
                return None
        else:
            try:
                v = int(base)
            except ValueError:
                return None
            if v < lo or v > hi:
                return None
            start, end = (v, hi) if has_step else (v, v)
        vals.update(range(start, end + 1, step))
    return tuple(sorted(vals)) if vals else None


def _parse_cron_expr_minutes_hours(cron_expr: str) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Parse ``(minutes, hours)`` from a standard 5-field cron expression.

    Returns ``hours=None`` when the hour field covers all 24 hours (``*``).
    """
    parts = str(cron_expr or "").strip().split()
    if len(parts) < 2:
        return None, None
    mins = _parse_cron_field(parts[0], 0, 59)
    if mins is None:
        return None, None
    hour_tok = parts[1].strip()
    if hour_tok == "*":
        hrs: tuple[int, ...] | None = None
    else:
        parsed_hrs = _parse_cron_field(hour_tok, 0, 23)
        if parsed_hrs is None:
            return None, None
        hrs = None if len(parsed_hrs) == 24 else parsed_hrs
    return mins, hrs


def compute_job_phase_sla(
    job: dict[str, Any],
    *,
    freshness: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute cron phase lag and Domain SLA status for a scheduled worker job."""
    jname = str(job.get("name") or job.get("job_id") or "").strip()
    process_status = str(job.get("state") or "idle").strip().lower()
    enabled = bool(job.get("enabled", True))
    specs = _get_job_specs_by_name()
    spec = specs.get(jname)

    last_started_dt = _parse_utc_dt(job.get("last_started_at_utc") or job.get("last_run_utc"))
    last_finished_dt = _parse_utc_dt(job.get("last_finished_at_utc"))
    ref_dt = last_started_dt or last_finished_dt
    last_run_iso = ref_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if ref_dt is not None else None
    noop_runs = max(0, int(_f(job.get("noop_consecutive_runs"), 0.0)))

    # Expected window formatting & phase lag calculation
    phase_lag_sec: float | None = None
    domain_violated = False

    if jname == "micro_alpha_paper":
        expected_window = "HH:56:00..HH:58:30 UTC"
        cron_raw_ma = str(job.get("cron_expr") or (spec.cron_expr if spec is not None else "")).strip()
        ma_min_part = cron_raw_ma.split()[0] if cron_raw_ma else ""
        ma_mins = {int(tok) for tok in ma_min_part.split(",") if tok.strip().isdigit()}
        if not ma_mins and spec is not None and spec.minutes:
            ma_mins = set(spec.minutes)
        if ref_dt is not None:
            sec_in_hour = ref_dt.minute * 60.0 + ref_dt.second + (ref_dt.microsecond / 1e6)
            # Valid pre-settlement entry window: HH:56:00..HH:58:30 (3360..3510s)
            # Valid intrahour SL/close windows when scheduled: HH:01:00..HH:02:30 (60..150s),
            # HH:05:00..HH:06:30 (300..390s), and HH:15:00..HH:16:30 (900..990s).
            if 3360.0 <= sec_in_hour <= 3510.0:
                phase_lag_sec = 0.0
            elif 900.0 <= sec_in_hour <= 990.0:
                phase_lag_sec = 0.0
            elif 1 in ma_mins and 60.0 <= sec_in_hour <= 150.0:
                phase_lag_sec = 0.0
            elif 5 in ma_mins and 300.0 <= sec_in_hour <= 390.0:
                phase_lag_sec = 0.0
            elif sec_in_hour < 900.0:
                # Ran AFTER :00 settlement boundary outside scheduled intrahour SL/close windows
                phase_lag_sec = round(sec_in_hour, 1)
                domain_violated = True
            elif 3510.0 < sec_in_hour < 3600.0:
                phase_lag_sec = round(sec_in_hour - 3510.0, 1)
                domain_violated = phase_lag_sec > 60.0
            else:
                # Between :16:31 and :55:59 — off-phase
                dist_close = abs(sec_in_hour - 900.0)
                dist_entry = abs(3390.0 - sec_in_hour)
                phase_lag_sec = round(min(dist_close, dist_entry), 1)
                domain_violated = True
    else:
        raw_job_cron = str(job.get("cron_expr") or "").strip()
        cron_expr = raw_job_cron or (str(spec.cron_expr).strip() if spec is not None else "")
        parsed_mins, parsed_hours = _parse_cron_expr_minutes_hours(raw_job_cron) if raw_job_cron else (None, None)
        if parsed_mins is not None:
            eff_mins = list(parsed_mins)
            eff_hours = parsed_hours
            use_spec_sec = spec is not None and (not spec.cron_expr or raw_job_cron == str(spec.cron_expr).strip())
        elif spec is not None and spec.minutes:
            eff_mins = list(spec.minutes)
            eff_hours = tuple(spec.hours) if spec.hours is not None else None
            use_spec_sec = True
        else:
            eff_mins = []
            eff_hours = None
            use_spec_sec = False

        def _slot_second(minute_val: int) -> int:
            if use_spec_sec and spec is not None:
                return int(spec.second_for_minute(minute_val))
            return 0

        if eff_mins:
            if len(eff_mins) <= 4:
                win_parts = [f"HH:{m:02d}:{_slot_second(m):02d}..HH:{(m + 2) % 60:02d}:00 UTC" for m in eff_mins]
                expected_window = ", ".join(win_parts)
            else:
                expected_window = cron_expr or "scheduled"
        else:
            expected_window = cron_expr or "unscheduled"

        if ref_dt is not None and eff_mins:
            # Find nearest scheduled slot within [-24h, +24h] (or [-1h, +1h] for hourly schedules) of ref_dt
            base_day = ref_dt.replace(minute=0, second=0, microsecond=0)
            best_lag: float | None = None
            dh_range = range(-1, 2) if eff_hours is None else range(-24, 25)
            for dh in dh_range:
                cand_h = base_day + timedelta(hours=dh)
                if eff_hours is not None and cand_h.hour not in eff_hours:
                    continue
                for m in eff_mins:
                    slot = cand_h.replace(minute=m, second=_slot_second(m), microsecond=0)
                    diff = (ref_dt - slot).total_seconds()
                    if best_lag is None or abs(diff) < abs(best_lag):
                        best_lag = diff
            if best_lag is not None:
                phase_lag_sec = round(best_lag, 1)
                if abs(best_lag) > 180.0:
                    domain_violated = True

    art_key = _JOB_ARTIFACT_KEY.get(jname)
    art_stale = bool(
        isinstance(freshness, dict)
        and art_key
        and isinstance(freshness.get(art_key), dict)
        and freshness[art_key].get("is_stale") is True
    )

    if not enabled:
        domain_sla = "disabled"
    elif process_status in {"failed", "interrupted"} or domain_violated or art_stale:
        domain_sla = "violated"
    elif ref_dt is None:
        domain_sla = "unknown"
    else:
        domain_sla = "ok"

    return {
        "job_id": jname,
        "process_status": process_status,
        "domain_sla_status": domain_sla,
        "expected_cron_window": expected_window,
        "last_run_utc": last_run_iso,
        "phase_lag_sec": phase_lag_sec,
        "noop_consecutive_runs": noop_runs,
    }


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
    for extra_k in ("uncalibrated_active", "calibrated_but_halted"):
        if extra_k in inv:
            out[extra_k] = inv[extra_k]
    return out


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
    from hl_quant.hl_analytics_risk import extract_sleeve_cash_and_sweep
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
        ov.get("autopilot")
        if isinstance(ov.get("autopilot"), dict)
        else (read_json_safe(data_root / "hl_autopilot" / "state.json") or {})
    )
    has_ap = bool(ap_state)

    # Load closed (ITD for INV-06 >=5 trade statistical check + window-scoped) & open trades
    closed_trades_all: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    open_trades: list[dict[str, Any]] = []
    if isinstance(trades_payload, dict) and isinstance(trades_payload.get("trades"), list):
        for t in trades_payload["trades"]:
            if not isinstance(t, dict):
                continue
            if str(t.get("status") or "closed").lower() == "open":
                open_trades.append(t)
            else:
                closed_trades_all.append(t)
                if cutoff_ms <= 0 or int(_f(t.get("closed_at_ms") or t.get("opened_at_ms"))) >= cutoff_ms:
                    closed_trades.append(t)
    else:
        from hl_quant.hl_telemetry_diagnostics import build_trades_payload

        tr_all_doc = build_trades_payload(data_root, status="all", limit=1000, window="itd")
        for t in tr_all_doc.get("trades") or []:
            if not isinstance(t, dict):
                continue
            if str(t.get("status") or "").lower() == "open":
                open_trades.append(t)
            else:
                closed_trades_all.append(t)
                if cutoff_ms <= 0 or int(_f(t.get("closed_at_ms") or t.get("opened_at_ms"))) >= cutoff_ms:
                    closed_trades.append(t)

    # Full ITD closed counts per strategy for INV-06 (>=5 closed trades check) and window-scoped map
    closed_by_strat: dict[str, list[dict[str, Any]]] = {}
    for t in closed_trades:
        sid = canonical_strategy_id(t.get("strategy_id") or t.get("strategy"))
        if sid:
            closed_by_strat.setdefault(sid, []).append(t)
    closed_by_strat_itd: dict[str, list[dict[str, Any]]] = {}
    for t in closed_trades_all:
        sid = canonical_strategy_id(t.get("strategy_id") or t.get("strategy"))
        if sid:
            closed_by_strat_itd.setdefault(sid, []).append(t)

    invariants: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ INV-01
    # |autopilot_unattributed_pnl| < 0.02 * |gross_pnl| + $5
    unattr_pnl = _f(ap_attr.get("unattributed_pnl_usd"))
    recon = ap_attr.get("reconciliation") if isinstance(ap_attr.get("reconciliation"), dict) else {}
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
    rebal_24h = [r for r in rebalances if int(_f(r.get("ts_ms"))) >= eff_inv02_cutoff_ms]
    ap_nav = max(_f(ap_state.get("gross_equity_usd"), _f(ap_state.get("starting_capital_usd"), 250_000.0)), 1.0)
    turnover_24h_usd = round(sum(max(0.0, _f(r.get("turnover_usd"))) for r in rebal_24h), 2)
    rebal_cost_from_log = sum(abs(_f(r.get("cost_usd"))) for r in rebal_24h)
    overlay_cost_24h = 0.0
    ticks_rebal_cost_24h = 0.0
    ap_ticks_path = data_root / "hl_autopilot" / "ticks.parquet"
    if ap_ticks_path.is_file():
        try:
            from hl_quant.hl_analytics_risk import _read_parquet_cached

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
                f"rebalance cost (${rebal_cost_24h:.2f}) vs gross sleeve PnL (${sum_sleeve_pnl:.2f}); "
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
    ap_rebal_path = data_root / "hl_autopilot" / "rebalances.parquet"
    if ap_rebal_path.is_file():
        try:
            from hl_quant.hl_analytics_risk import _read_parquet_cached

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
        bw = r.get("before_weights") if isinstance(r.get("before_weights"), dict) else {}
        aw = r.get("after_weights") if isinstance(r.get("after_weights"), dict) else {}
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
    inv04_pairs = ", ".join(x["pair"] for x in neg_roe_positions[:4])
    avg_neg_roe = (
        round(sum(x["gross_roe_on_locked_pct"] for x in neg_roe_positions) / len(neg_roe_positions), 2)
        if neg_roe_positions
        else tier0_apr
    )
    avg_neg_spread = round(avg_neg_roe - tier0_apr, 2) if neg_roe_positions else 0.0
    invariants.append(
        _make_invariant(
            "INV-04",
            code="NEGATIVE_EXCESS_ROE_OPEN_POS",
            status="FAIL" if inv04_fail else "PASS",
            severity="warning" if inv04_fail else "ok",
            component=inv04_comp,
            formula="live_locked_roe_pct >= tier0_apr - 0.5%",
            message=(
                f"{len(neg_roe_positions)} open position(s) ({inv04_pairs}) earn {avg_neg_roe:.2f}% locked ROE vs {tier0_apr:.2f}% Tier-0 ({avg_neg_spread:+.2f}% spread)"
                if inv04_fail
                else f"All open carry positions earn within 0.5% of or above Tier-0 ({tier0_apr:.2f}%)"
            ),
            metric_value=worst_inv04["excess_roe_vs_tier0_pct"] if worst_inv04 else 0.0,
            threshold=-0.5,
            evidence={"positions": neg_roe_positions[:10]},
        )
    )

    # ------------------------------------------------------------------ INV-05
    # Expiry positions (Boros): min_payback_h <= 0.6 * ttm_h
    boros_ttm_breaches: list[dict[str, Any]] = []
    boros_legacy_breaches_excluded = 0
    boros_st = ov.get("boros_paper") if isinstance(ov.get("boros_paper"), dict) else (read_json_safe(data_root / "hl_boros_paper" / "state.json") or {})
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
        eda = t.get("entry_decision_audit") if isinstance(t.get("entry_decision_audit"), dict) else {}
        ed = t.get("exit_diagnostics") if isinstance(t.get("exit_diagnostics"), dict) else {}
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
    # When closed >= 5: premature_exit_rate < 40% and costs / gross_carry < 0.8
    # When a bounded window (e.g. since_deploy / 24h / 7d) is requested, strictly evaluate window-scoped trades
    # so pre-deploy legacy churn cannot taint post-deploy cohorts.
    inv06_offenders: list[dict[str, Any]] = []
    lb_by_sid: dict[str, dict[str, Any]] = {}
    if isinstance(analytics, dict):
        for r in analytics.get("leaderboard") or []:
            if isinstance(r, dict):
                cs = canonical_strategy_id(r.get("strategy_id") or r.get("id"))
                if cs:
                    lb_by_sid[cs] = r
    inv06_use_window_only = norm_window == "since_deploy" and cutoff_ms > 0
    for sid, rows_itd in closed_by_strat_itd.items():
        if inv06_use_window_only:
            rows = closed_by_strat.get(sid) or []
            row_scope = norm_window
        else:
            win_rows = closed_by_strat.get(sid) or []
            if len(win_rows) >= 5:
                rows = win_rows
                row_scope = norm_window
            else:
                rows = rows_itd
                row_scope = "itd_fallback" if norm_window != "itd" else "itd"
        if len(rows) < 5:
            continue
        prem_cnt = sum(1 for r in rows if (r.get("exit_diagnostics") or {}).get("premature_exit_flag") is True)
        prem_rate = round((prem_cnt / len(rows)) * 100.0, 1)
        bridge = (lb_by_sid.get(sid) or {}).get("pnl_bridge") if row_scope in ("itd", "itd_fallback") else None
        if isinstance(bridge, dict) and "cost_to_gross_alpha_ratio" in bridge:
            cost_ratio = _opt_f(bridge.get("cost_to_gross_alpha_ratio"))
            costs_abs = abs(_f(bridge.get("total_execution_costs_usd")))
            gross_a = _f(bridge.get("gross_funding_usd")) + _f(bridge.get("gross_basis_or_pair_mtm_usd"))
        else:
            costs_abs = sum(abs(_f(r.get("round_trip_cost_usd"))) for r in rows)
            gross_a = sum(_f(r.get("gross_alpha_usd")) for r in rows)
            cost_ratio = round(costs_abs / gross_a, 2) if gross_a > 1e-4 else (None if costs_abs > 0.0 else 0.0)
        burn_breach = (costs_abs > 0.0 and gross_a <= 1e-4) or (cost_ratio is not None and cost_ratio >= 0.8)
        total_notional = sum(abs(_f(r.get("notional_usd"))) for r in rows)
        cost_to_notional_bps = round((costs_abs / total_notional) * 1e4, 2) if total_notional > 1e-6 else None
        is_directional_zero_churn_low_cost = bool(
            sid in _DIRECTIONAL_OR_RV_SLEEVES
            and prem_rate == 0.0
            and burn_breach
            and (cost_to_notional_bps is None or cost_to_notional_bps < 30.0)
        )
        if prem_rate >= 40.0 or burn_breach:
            off_row: dict[str, Any] = {
                "strategy_id": sid,
                "closed_count": len(rows),
                "premature_exit_rate_pct": prem_rate,
                "cost_to_gross_alpha_ratio": cost_ratio,
                "window": row_scope,
            }
            if cost_to_notional_bps is not None:
                off_row["cost_to_notional_bps"] = cost_to_notional_bps
            if is_directional_zero_churn_low_cost:
                off_row["soft_warning"] = True
                off_row["downgraded_reason"] = "directional_zero_churn_low_cost"
            inv06_offenders.append(off_row)
    inv06_fail = bool(inv06_offenders)
    inv06_legacy_only = bool(
        inv06_offenders
        and norm_window in ("24h", "7d")
        and all(o.get("window") == "itd_fallback" for o in inv06_offenders)
    )
    inv06_directional_soft_only = bool(
        inv06_offenders
        and not inv06_legacy_only
        and all(
            bool(o.get("soft_warning")) or (norm_window in ("24h", "7d") and o.get("window") == "itd_fallback")
            for o in inv06_offenders
        )
    )
    worst_inv06 = max(inv06_offenders, key=lambda x: x["premature_exit_rate_pct"]) if inv06_offenders else None
    inv06_details_str = ", ".join(
        f"{o['strategy_id']} [{o['window']}] (premature {o['premature_exit_rate_pct']}%, cost/alpha "
        + (
            f"{o['cost_to_gross_alpha_ratio']}x"
            if o["cost_to_gross_alpha_ratio"] is not None
            else "∞ (gross<=0)"
        )
        + (
            f", cost/notional {o['cost_to_notional_bps']} bps"
            if (o.get("soft_warning") and o.get("cost_to_notional_bps") is not None)
            else ""
        )
        + ")"
        for o in inv06_offenders
    )
    if inv06_legacy_only:
        inv06_status = "WARN"
        inv06_severity = "warning"
        inv06_code = "LEGACY_ITD_CHURN_OR_COST_BURN"
        inv06_msg = (
            f"{len(inv06_offenders)} sleeve(s) breach churn/cost-burn caps (legacy ITD fallback; 0 active breaches in {norm_window} window): "
            + inv06_details_str
        )
    elif inv06_directional_soft_only:
        inv06_status = "WARN"
        inv06_severity = "warning"
        inv06_code = "DIRECTIONAL_NEGATIVE_GROSS_LOW_COST"
        inv06_msg = (
            f"{len(inv06_offenders)} directional/RV sleeve(s) had negative/low short-term gross alpha with 0% premature exits and low execution cost (window={norm_window}): "
            + inv06_details_str
        )
    elif inv06_fail:
        inv06_status = "FAIL"
        inv06_severity = "critical"
        inv06_code = "EXCESSIVE_PREMATURE_EXIT_OR_COST_BURN"
        inv06_msg = (
            f"{len(inv06_offenders)} sleeve(s) breach churn/cost-burn caps (window={norm_window}): "
            + inv06_details_str
        )
    else:
        inv06_status = "PASS"
        inv06_severity = "ok"
        inv06_code = "EXCESSIVE_PREMATURE_EXIT_OR_COST_BURN"
        inv06_msg = f"All sleeves with >=5 closed trades keep premature exits <40% and cost/alpha <0.8x (window={norm_window})"
    invariants.append(
        _make_invariant(
            "INV-06",
            code=inv06_code,
            status=inv06_status,
            severity=inv06_severity,
            component=worst_inv06["strategy_id"] if worst_inv06 else "execution",
            formula="closed >= 5 => premature_exit_rate < 40% and costs / gross_carry < 0.8",
            message=inv06_msg,
            metric_value=worst_inv06["premature_exit_rate_pct"] if worst_inv06 else 0.0,
            threshold=40.0,
            evidence={
                "requested_window": norm_window,
                "legacy_itd_fallback_only": inv06_legacy_only,
                "directional_zero_churn_soft_only": inv06_directional_soft_only,
                "offenders": inv06_offenders,
            },
        )
    )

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
    ma_st_inv7 = ov.get("micro_alpha_paper") if isinstance(ov.get("micro_alpha_paper"), dict) else (read_json_safe(data_root / "hl_micro_alpha_paper" / "state.json") or {})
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
                    from hl_quant.hl_analytics_risk import _read_parquet_cached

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
            rt_s = st_doc.get("risk_telemetry") if isinstance(st_doc.get("risk_telemetry"), dict) else {}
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
        na = lb_row.get("neutrality_audit") if isinstance(lb_row, dict) and isinstance(lb_row.get("neutrality_audit"), dict) else None
        folder = folder_map.get(sid)
        st = (ov.get(sid) if isinstance(ov.get(sid), dict) else (read_json_safe(data_root / folder / "state.json") if folder else None)) or {}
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
                rt_s = st.get("risk_telemetry") if isinstance(st.get("risk_telemetry"), dict) else {}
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
        ov.get("mm_paper_queue")
        if isinstance(ov.get("mm_paper_queue"), dict)
        else (
            ov.get("mm_session")
            if isinstance(ov.get("mm_session"), dict)
            else (
                read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json")
                or read_json_safe(data_root / "hl_mm_testnet" / "summary.json")
                or {}
            )
        )
    )
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_doc = ov.get("mm_calibration") if isinstance(ov.get("mm_calibration"), dict) else (read_json_safe(cal_path) or {})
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
                        else "All active MM symbols have fresh calibration (<300m)"
                    )
                )
            ),
            metric_value=feat_health["calibrated_active_coverage_pct"],
            threshold=100.0,
            evidence={
                "calibrated_active_coverage_pct": feat_health["calibrated_active_coverage_pct"],
                "uncalibrated_active": uncal_active,
                "calibrated_but_halted": cal_halted,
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
    inv10_fail = has_mm_coins and tkan_nz == 0
    invariants.append(
        _make_invariant(
            "INV-10",
            code="ML_ALPHA_DORMANT",
            status="FAIL" if inv10_fail else "PASS",
            severity="warning" if inv10_fail else "ok",
            component="mm_session",
            formula="Enabled ML modules (T-KAN) have nonzero_signals_24h > 0",
            message=(
                f"T-KAN tilt & IC are zero across all {len(mm_sess.get('summaries') or {})} MM coins ({feat_health['tkan_status']})"
                if inv10_fail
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
    unswept_sleeves: list[dict[str, Any]] = []
    for sid, folder in _ALL_PAPER_SLEEVE_FOLDERS:
        st = ov.get(sid) if isinstance(ov.get(sid), dict) else (read_json_safe(data_root / folder / "state.json") or {})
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
        unswept = float(ci["uninvested_cash_usd"])
        tot_sleeve_eq += eq_s
        tot_unswept_usd += unswept
        if float(ci["uninvested_cash_pct"]) >= 20.0:
            unswept_sleeves.append(
                {
                    "strategy_id": sid,
                    "uninvested_cash_usd": unswept,
                    "uninvested_cash_pct": float(ci["uninvested_cash_pct"]),
                    "foregone_daily_usd": float(ci["foregone_tier0_yield_usd_per_day"]),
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

    pass_cnt = sum(1 for inv in invariants if inv["status"] == "PASS")
    warn_cnt = sum(1 for inv in invariants if inv["status"] == "WARN")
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
    }
    active_anomalies = [
        _to_anomaly_entry(inv)
        for inv in invariants
        if inv["status"] != "PASS"
    ]
    return invariants, summary, active_anomalies
