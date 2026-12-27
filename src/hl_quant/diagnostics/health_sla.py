"""MM Feature Health, Testnet ALO Diagnostics, and Cron Phase / Domain SLA Helpers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.domain.mm_universe import markout_60s_of_all_fills_bps, quoted_mm_universe
from hl_quant.domain.strategy_registry import (
    PAPER_SLEEVE_ENGINES,
    STRATEGY_REGISTRY,
    carry_stress_ids,
    directional_or_rv_ids,
    market_neutral_sleeve_ids,
    telemetry_sleeve_folders,
)

_JOB_SPECS_CACHE: dict[str, Any] | None = None

# Mirrors ``hl_quant.scheduler.RUN_TRIGGER_CRON`` without importing the scheduler here.
_CRON_TRIGGER = "cron"

_FOLDER_BY_ID: dict[str, str] = telemetry_sleeve_folders()

_CARRY_SLEEVE_FOLDERS: tuple[tuple[str, str], ...] = tuple(
    (sid, _FOLDER_BY_ID[sid]) for sid in carry_stress_ids() if sid in _FOLDER_BY_ID
)

_ALL_PAPER_SLEEVE_FOLDERS: tuple[tuple[str, str], ...] = tuple(
    (sid, folder) for sid, folder in _FOLDER_BY_ID.items()
)

# Derived from the strategy registry ``engine``: hedged books (carry / fixed-rate / pairs / event / xsec)
# and directional or relative-value books (xsec / pairs / listing).
_MARKET_NEUTRAL_SLEEVES: tuple[str, ...] = market_neutral_sleeve_ids()

_DIRECTIONAL_OR_RV_SLEEVES: frozenset[str] = frozenset(directional_or_rv_ids())

_JOB_ARTIFACT_KEY: dict[str, str] = {
    **{
        spec.id: spec.artifact_key
        for spec in STRATEGY_REGISTRY
        if spec.artifact_key and (spec.engine in PAPER_SLEEVE_ENGINES or spec.engine in {"combiner", "mm"})
    },
    "onchain_events": "onchain_events",
    "metamodel_paper": "metamodel_paper",
    "testnet_executor": "testnet_audit",
    "frontier_persistence": "frontier_history",
    "cross_dex_scan": "cross_dex_scan",
    "hlp_delta_hedge": "hlp_hedge",
    "mm_paper_queue": "mm_paper_queue",
    "hyperevm_defi_scan": "hyperevm_defi",
    "liq_funding_alpha": "liq_funding_alpha",
    "autopilot_allocator": "autopilot",
    "mm_calibration": "mm_calibration",
    "carry_risk_monitor": "carry_risk_monitor",
    "cex_dex_canary_dry": "cex_dex_canary_dry",
    "fund_portfolios": "fund_portfolios",
    "settlement_study": "settlement_study",
    "testnet_attribution": "testnet_attribution",
    "testnet_risk_probe": "testnet_risk",
    "testnet_reconciliation": "reconciliation",
    "forward_paper_tracker": "forward_paper",
    "uw_feed_daily": "uw_feed",
    "ai_council_tick": "ai_council_tick",
    "data_backup": "data_backup",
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
    summaries = dict_or_empty(sess.get("summaries"))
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

    active_univ_set = quoted_mm_universe(sess)

    tkan_nonzero = 0
    lead_lag_active = 0
    any_weights_loaded = bool(sess.get("tkan_weights_loaded") is True)
    warmups: list[float] = []

    active_coins: list[str] = []
    paused_coins: list[str] = []
    uncalibrated_active: list[str] = []
    calibrated_but_halted: list[str] = []
    stale_calibrated_halted: list[str] = []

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
        mk60 = markout_60s_of_all_fills_bps(csum)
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
        tkan_decayed = csum.get("tkan_decayed") is True
        if tkan_decayed:
            # The decay monitor zeroed this coin's tilt; its stale IC is not a live signal.
            any_weights_loaded = True
        if (t_tilt is not None and abs(t_tilt) > 1e-9) or (
            not tkan_decayed and t_ic is not None and abs(t_ic) > 1e-9
        ):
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
        cal_entry = cal_coins[c_name] if isinstance(cal_coins.get(c_name), dict) else None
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
        if norm_pause_reason == "stale_calibration":
            is_calibrated = False  # the quoting engine has its own, shorter limit

        has_cal_artifact = cal_ok_flag and (
            bool(cal_entry is not None and cal_entry.get("calibration_ok", True))
            or (has_explicit_age and cal_age_min is not None)
        )
        if is_paused:
            paused_coins.append(c_name)
            if is_calibrated:
                calibrated_but_halted.append(c_name)
            elif has_cal_artifact:
                stale_calibrated_halted.append(c_name)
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
    elif total_summaries > 0:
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
        "stale_calibrated_halted": sorted(stale_calibrated_halted),
        "paused_coins": sorted(paused_coins),
        "selected_coins_count": len(active_coins) + len(paused_coins),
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
        ov["attribution"]
        if isinstance(ov.get("attribution"), dict)
        else (read_json_safe(data_root / "hl_testnet_attribution" / "attribution.json") or {})
    )
    tn_risk = (
        ov["testnet_risk"]
        if isinstance(ov.get("testnet_risk"), dict)
        else (read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {})
    )
    ws = (
        ov["worker_status"]
        if isinstance(ov.get("worker_status"), dict)
        else (read_json_safe(data_root / "hl_worker_status.json") or {})
    )
    cb = (
        ov["circuit_breaker"]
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

    from hl_quant.analytics._shared import is_dry_run_audit_rec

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
    orphans = dict_or_empty(tn_risk.get("orphan_positions"))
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


# A run is overdue once its slot is this old: one more interval of the job, between 30 and 60 minutes (a job may
# wait for a dependency or lose one slot to a lock), plus the time the worker needs to publish the next start.
_MISSED_RUN_GRACE_S = (1_800.0, 3_600.0)
_MISSED_RUN_PUBLISH_S = 300.0


def _slots_between(
    start: datetime,
    end: datetime,
    minutes: list[int],
    hours: tuple[int, ...] | None,
    second_of: Callable[[int], int],
    *,
    max_hours: int = 24 * 14,
) -> list[datetime]:
    """Scheduled slots in ``(start, end]``, oldest first (at most ``max_hours`` after ``start``)."""
    out: list[datetime] = []
    hour = start.replace(minute=0, second=0, microsecond=0)
    for _ in range(max_hours + 1):
        if hour > end:
            break
        if hours is None or hour.hour in hours:
            slots = (hour.replace(minute=m, second=second_of(m)) for m in minutes)
            out.extend(slot for slot in slots if start < slot <= end)
        hour += timedelta(hours=1)
    return sorted(out)


def _missed_run_overdue_sec(
    last_run: datetime, now: datetime, minutes: list[int], hours: tuple[int, ...] | None, second_of: Callable[[int], int]
) -> float | None:
    """Seconds since the first slot the job did not start at, or ``None`` while it is still on time."""
    after = last_run + timedelta(seconds=180.0)
    if not minutes or now <= after:
        return None
    first = next(iter(_slots_between(after, min(now, after + timedelta(hours=48)), minutes, hours, second_of)), None)
    if first is None:
        return None
    following = next(iter(_slots_between(first, first + timedelta(hours=25), minutes, hours, second_of)), None)
    interval = (following - first).total_seconds() if following is not None else _MISSED_RUN_GRACE_S[1]
    grace = min(_MISSED_RUN_GRACE_S[1], max(_MISSED_RUN_GRACE_S[0], interval)) + _MISSED_RUN_PUBLISH_S
    overdue = (now - first).total_seconds()
    return round(overdue, 1) if overdue > grace else None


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
    raw_trigger = job.get("last_trigger")
    last_trigger = raw_trigger.strip().lower() if isinstance(raw_trigger, str) and raw_trigger.strip() else None
    # A run the worker started on purpose outside its slot (risk watch, deferred retry, bootstrap,
    # operator ``--run-once``) keeps its lag for information but is not a phase violation.
    # Status files without ``last_trigger`` predate the field and stay held to the window.
    phase_exempt = last_trigger is not None and last_trigger != _CRON_TRIGGER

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
            if 3360.0 <= sec_in_hour <= 3510.0:
                phase_lag_sec = 0.0
            elif 900.0 <= sec_in_hour <= 990.0:
                phase_lag_sec = 0.0
            elif 1 in ma_mins and 60.0 <= sec_in_hour <= 150.0:
                phase_lag_sec = 0.0
            elif 5 in ma_mins and 300.0 <= sec_in_hour <= 390.0:
                phase_lag_sec = 0.0
            elif sec_in_hour < 900.0:
                phase_lag_sec = round(sec_in_hour, 1)
                domain_violated = True
            elif 3510.0 < sec_in_hour < 3600.0:
                phase_lag_sec = round(sec_in_hour - 3510.0, 1)
                domain_violated = phase_lag_sec > 60.0
            else:
                dist_close = abs(sec_in_hour - 900.0)
                dist_entry = abs(3390.0 - sec_in_hour)
                phase_lag_sec = round(min(dist_close, dist_entry), 1)
                domain_violated = True
    else:
        if eff_mins:
            if len(eff_mins) <= 4:
                win_parts = [f"HH:{m:02d}:{_slot_second(m):02d}..HH:{(m + 2) % 60:02d}:00 UTC" for m in eff_mins]
                expected_window = ", ".join(win_parts)
            else:
                expected_window = cron_expr or "scheduled"
        else:
            expected_window = cron_expr or "unscheduled"

        if ref_dt is not None and eff_mins:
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

    if phase_exempt:
        domain_violated = False

    # The phase check only sees the last run, so a job that stopped starting looks on time for ever.
    now = now_utc or datetime.now(tz=timezone.utc)
    overdue_sec: float | None = None
    if enabled and ref_dt is not None and process_status != "running":
        overdue_sec = _missed_run_overdue_sec(ref_dt, now, eff_mins, eff_hours, _slot_second)
    if overdue_sec is not None:
        phase_lag_sec = overdue_sec
        phase_exempt = False
        domain_violated = True

    art_key = _JOB_ARTIFACT_KEY.get(jname)
    raw_art = freshness.get(art_key) if isinstance(freshness, dict) and art_key else None
    art_info = dict_or_empty(raw_art)
    art_stale = art_info.get("is_stale") is True

    # Runs that ended "ok" but left the artifact untouched (``duplicate_tick_skipped``): the scheduler sees only
    # the exit code, so count the slots between the last write and the last run.
    noop_runs = max(0, int(_f(job.get("noop_consecutive_runs"), 0.0)))
    art_age_min = _opt_f(art_info.get("age_minutes"))
    if noop_runs == 0 and process_status == "ok" and ref_dt is not None and art_age_min is not None:
        written = now - timedelta(minutes=art_age_min) + timedelta(seconds=60.0)
        if written < ref_dt:
            noop_runs = len(_slots_between(written, ref_dt + timedelta(seconds=1.0), eff_mins, eff_hours, _slot_second))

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
        "phase_check_exempt": phase_exempt,
        "last_trigger": last_trigger,
        "noop_consecutive_runs": noop_runs,
        "missed_run_overdue_sec": overdue_sec,
    }
