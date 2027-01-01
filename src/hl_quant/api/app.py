"""Read-only FastAPI backend serving live Hyperliquid Quant DeFi telemetry and desk state.

Reads atomic JSON/Parquet snapshots produced by ``hl_quant.scheduler`` (mounted read-only at
``HL_DATA_ROOT`` in Docker) and exposes clean JSON endpoints for the React/Vite dashboard SPA
plus immutable ``/build-info.json`` and ``/healthz`` probes for Dokploy CI/CD verification.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from hl_quant.common.frames import string_records
from hl_quant.api.context import build_api_context
from hl_quant.api.routers import register_routes
from hl_quant.api.routers.auth import ApiTokenCreateBody, SiweVerifyBody
from hl_quant.api.sanitization import (
    _ADDRESS_KEYS as _ADDRESS_KEYS,
    _BATCH_EXTRA_CACHE_PATHS as _BATCH_EXTRA_CACHE_PATHS,
    _BOT_TOKEN_RE as _BOT_TOKEN_RE,
    _ERROR_TEXT_KEYS as _ERROR_TEXT_KEYS,
    _EVM_ADDR_RE as _EVM_ADDR_RE,
    _EXTRA_CACHE_PATHS as _EXTRA_CACHE_PATHS,
    _HEX64_RE as _HEX64_RE,
    _REALTIME_V2_CACHE_PATHS as _REALTIME_V2_CACHE_PATHS,
    _mask_evm_address as _mask_evm_address,
    _opt_float as _opt_float,
    _public_risk_watch as _public_risk_watch,
    _read_json as _read_json,
    _redact_error_text as _redact_error_text,
    _sanitize_json_inner as _sanitize_json_inner,
    build_v2_architecture_payload as build_v2_architecture_payload,
    sanitize_json as sanitize_json,
)
from hl_quant.api.schemas import (
    DoctorDiagnosticsResponse,
    MmDiagnosticsResponse,
    ReconciliationBridgeResponse,
    TradeTimelineResponse,
)
from hl_quant.diagnostics.doctor import (
    build_mm_feature_health,
    build_testnet_alo_diagnostics,
    compute_job_phase_sla,
)
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, api_route_aliases, artifact_file_entry
from hl_quant.hl_analytics_risk import (
    STRATEGY_NAMES,
    _read_parquet_cached,
    build_desk_analytics_payload,
    is_dry_run_audit_rec,
)
from hl_quant.hl_diagnostics_doctor import (
    build_doctor_diagnostics_payload,
    build_live_reconciliation_bridge_payload,
    build_mm_diagnostics_payload,
    canonical_strategy_id,
    strategy_mode,
)
from hl_quant.hl_payback import build_payback_payload
from hl_quant.hl_position_spread import STRATEGY_STATE_FILES as _SPREAD_STRATEGY_FILES
from hl_quant.hl_position_spread import build_position_spread_payload
from hl_quant.hl_scanner_pair_history import build_scanner_pair_payload
from hl_quant.hl_portfolio_dashboard import collect_dashboard_payload, normalize_autopilot_state
from hl_quant.hl_telemetry_diagnostics import (
    _STRATEGY_ALIASES as _TRADE_STRATEGY_ALIASES,
    _STRATEGY_FOLDERS as _TRADE_STRATEGY_FOLDERS,
    build_autopilot_attribution_payload,
    build_gates_diagnostics_payload,
    build_metrics_diagnostics_bundle,
    build_risk_stress_payload,
    build_trade_timeline_payload,
    build_trades_payload,
)
from hl_quant.api.live_account_service import LiveDeskService
from hl_quant.api.siwe_auth import (
    API_TOKEN_COOKIE_NAME,
    API_TOKEN_COOKIE_PATH,
    DEFAULT_API_TOKEN_TTL_DAYS,
    MAX_API_TOKEN_TTL_DAYS,
    SESSION_COOKIE_NAME,
    ApiTokenClaims,
    AuthError,
    SessionClaims,
    SiweAuthManager,
    can_access_address,
    extract_bearer_token,
    get_admin_wallets,
    list_authorized_accounts,
    normalize_evm_address,
)
from hl_quant import metrics as hl_metrics
from hl_quant.metrics import (
    PROMETHEUS_CONTENT_TYPE,
    read_v2_architecture_summary as read_v2_architecture_summary,
    render_prometheus_metrics,
)

logger = logging.getLogger(__name__)

# Explicit module namespace. Besides the public API and compat re-exports, it lists every name that
# ``hl_quant.api.context`` and ``hl_quant.api.routers`` resolve as ``api.<name>`` at call time, so
# ``hl_quant.api.app.<name>`` stays the single monkeypatch point (see ``hl_quant.api.routers``).
__all__ = [
    # Public API.
    "create_app",
    "app",
    "ARTIFACT_FILES",
    "ARTIFACT_SLA_MINUTES",
    "ARTIFACT_TO_JOB_NAME",
    "collect_artifact_freshness",
    "sanitize_json",
    "build_v2_architecture_payload",
    # Compat re-exports (request bodies moved to ``routers/auth.py``; types used by the routers).
    "SiweVerifyBody",
    "ApiTokenCreateBody",
    "SessionClaims",
    "ApiTokenClaims",
    "DoctorDiagnosticsResponse",
    "MmDiagnosticsResponse",
    "ReconciliationBridgeResponse",
    "TradeTimelineResponse",
    # Router/context namespace (``api.<name>``).
    "API_TOKEN_COOKIE_NAME",
    "API_TOKEN_COOKIE_PATH",
    "AuthError",
    "DEFAULT_API_TOKEN_TTL_DAYS",
    "LiveDeskService",
    "MAX_API_TOKEN_TTL_DAYS",
    "PROMETHEUS_CONTENT_TYPE",
    "SESSION_COOKIE_NAME",
    "STRATEGY_NAMES",
    "SiweAuthManager",
    "_ARB_DEPTH_COIN_RE",
    "_BATCH_EXTRA_CACHE_PATHS",
    "_REALTIME_V2_CACHE_PATHS",
    "_SPREAD_STRATEGY_FILES",
    "_accepts_kwarg",
    "_enforce_same_origin",
    "_extract_prometheus_metric_names",
    "_has_explicit_param",
    "_mask_evm_address",
    "_merge_prometheus_blocks",
    "_strip_prometheus_families",
    "_no_store",
    "_normalize_trades_status",
    "_normalize_trades_strategy",
    "_opt_float",
    "_read_json",
    "_public_risk_watch",
    "_read_metamodel_positions",
    "_read_parquet_tail",
    "_read_testnet_audit_tail",
    "_redact_error_text",
    "_request_origin_context",
    "_resolve_epoch_cache_key",
    "_resolve_strategy_route_id",
    "_sanitize_json_inner",
    "_supports_split_metrics_render",
    "_tail_jsonl_lines",
    "_validate_arb_venue_param",
    "_validate_epoch_id",
    "_validate_window",
    "_worker_job_states_signature",
    "build_autopilot_attribution_payload",
    "build_desk_analytics_payload",
    "build_doctor_diagnostics_payload",
    "build_gates_diagnostics_payload",
    "build_live_reconciliation_bridge_payload",
    "build_metrics_diagnostics_bundle",
    "build_mm_diagnostics_payload",
    "build_mm_feature_health",
    "build_payback_payload",
    "build_position_spread_payload",
    "build_risk_stress_payload",
    "build_scanner_pair_payload",
    "build_testnet_alo_diagnostics",
    "build_trade_timeline_payload",
    "build_trades_payload",
    "can_access_address",
    "canonical_strategy_id",
    "collect_dashboard_payload",
    "compute_job_phase_sla",
    "extract_bearer_token",
    "get_admin_wallets",
    "list_authorized_accounts",
    "logger",
    "normalize_autopilot_state",
    "normalize_evm_address",
    "render_prometheus_metrics",
    "strategy_mode",
]

# Strategy entries are derived from the strategy registry (``hl_quant.domain.strategy_registry``);
# non-strategy scanner / telemetry artifacts stay literal. Key order is part of the API contract.
ARTIFACT_FILES: dict[str, str] = dict(
    [
        ("frontier_history", "hl_frontier_history/latest_summary.json"),
        ("hip3", "hl_hip3_arb/snapshot.json"),
        artifact_file_entry("hip3_paper"),
        artifact_file_entry("spot_perp_paper"),
        ("spot_perp_scan", "hl_spot_perp_paper/snapshot.json"),
        artifact_file_entry("autopilot"),
        ("autopilot_watch", "hl_autopilot/risk_watch.json"),
        ("benchmarks", "hl_benchmarks/daily_closes.json"),
        ("boros", "hl_boros/snapshot.json"),
        ("yield_stack", "hl_hyperevm_yield_stack/snapshot.json"),
        ("onchain_events", "hl_onchain_events/latest_snapshot.json"),
        ("liq_funding_alpha", "hl_liq_funding_alpha/snapshot.json"),
        artifact_file_entry("metamodel"),
        artifact_file_entry("cross_dex_paper"),
        artifact_file_entry("cex_dex_paper"),
        artifact_file_entry("stat_arb_paper"),
        artifact_file_entry("mm_as"),
        ("hlp_hedge", "hl_hlp_hedge/snapshot.json"),
        ("reconciliation", "hl_reconciliation/latest.json"),
        ("cross_dex_scan", "hl_cross_dex_v2/opportunities.parquet"),
        ("hyperevm_defi", "hl_hyperevm_defi/snapshot.json"),
        ("mm_calibration", "hl_mm_calibration/calibration.json"),
        ("settlement_study", "hl_funding_settlement_study/stats.parquet"),
        ("testnet_attribution", "hl_testnet_attribution/attribution.json"),
        ("testnet_audit", "hl_testnet_audit.jsonl"),
        ("testnet_risk", "hl_testnet_risk/latest.json"),
        ("circuit_breaker", "circuit_breaker.json"),
        ("portfolio_netting", "hl_autopilot/netting_snapshot.json"),
        ("worker_status", "hl_worker_status.json"),
        artifact_file_entry("boros_paper"),
        artifact_file_entry("micro_alpha_paper"),
        artifact_file_entry("xsec_alpha_paper"),
        artifact_file_entry("xs_funding_shock_paper"),
        artifact_file_entry("xs_session_vol_paper"),
        artifact_file_entry("xs_clv_pressure_paper"),
        artifact_file_entry("xs_funding_vr_paper"),
        artifact_file_entry("listing_short_paper"),
        artifact_file_entry("promoted_alpha_pool_paper"),
        artifact_file_entry("xs_meta_combiner"),
        artifact_file_entry("options_vrp_paper"),
        artifact_file_entry("hip3_tradfi_mm_paper"),
        artifact_file_entry("hip3_equity_rv_paper"),
        artifact_file_entry("cex_dex_basis_paper"),
        artifact_file_entry("crowding_fade_paper"),
        artifact_file_entry("hlp_flow_liq_paper"),
        ("carry_risk_monitor", "hl_carry_risk_monitor/latest.json"),
        ("cex_dex_canary_dry", "hl_cex_dex_canary_dry/state.json"),
        ("fund_portfolios", "hl_portfolios/last_run.json"),
        ("forward_paper", "hl_forward_paper/state.json"),
        artifact_file_entry("nmr_hedge_paper"),
        artifact_file_entry("nmr_hedge_v3_paper"),
        artifact_file_entry("nmr_hedge_v3_grid_paper"),
        ("uw_feed", "hl_uw_feed/snapshot.json"),
        ("ai_council_tick", "hl_ai_council/last_run.json"),
        ("data_backup", "hl_data_backup/latest.json"),
    ]
)


def _read_parquet_tail(path: Path, limit: int = 100) -> list[dict[str, Any]]:
    df = _read_parquet_cached(path)
    if df is None or df.empty:
        return []
    try:
        if limit > 0 and len(df) > limit:
            df = df.tail(limit)
        return string_records(df)
    except Exception:
        return []


def _safe_float(raw: Any, default: float = 0.0) -> float:
    v = _opt_float(raw)
    return v if v is not None else default


def _read_metamodel_positions(data_root: Path) -> list[dict[str, Any]]:
    state = _read_json(data_root / "hl_metamodel" / "state.json")
    raw_pos = (state or {}).get("positions")
    if not isinstance(raw_pos, dict):
        return []
    rows: list[dict[str, Any]] = []
    for coin, info in raw_pos.items():
        if not isinstance(info, dict):
            continue
        raw_legs = info.get("cex_legs")
        cex_legs: dict[str, float] = {}
        if isinstance(raw_legs, dict):
            for k, v in raw_legs.items():
                fv = _opt_float(v)
                if fv is not None:
                    cex_legs[str(k)] = fv
        rows.append(
            {
                "coin": str(coin),
                "hl_weight": _safe_float(info.get("hl_weight"), 0.0),
                "cex_weight": _safe_float(info.get("cex_weight"), 0.0),
                "cex_venue": str(info.get("cex_venue") or ""),
                "cex_legs": cex_legs,
                "last_hl_px": _opt_float(info.get("last_hl_px")),
                "l2_spread_bps": _opt_float(info.get("l2_spread_bps")),
                "cum_pnl_usd": _safe_float(info.get("cum_pnl_usd"), 0.0),
            }
        )
    rows.sort(key=lambda r: (-abs(r["hl_weight"]), r["coin"]))
    return rows


def _tail_jsonl_lines(path: Path, max_lines: int, *, block_size: int = 65_536) -> list[str]:
    """Read up to ``max_lines`` trailing non-empty lines in O(1) memory via reverse 64KB block seeks."""
    if max_lines <= 0 or not path.is_file():
        return []
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            pos = fh.tell()
            if pos <= 0:
                return []
            chunks: list[bytes] = []
            nonempty_seen = 0
            carry = b""
            while pos > 0 and nonempty_seen < max_lines:
                read_sz = min(block_size, pos)
                pos -= read_sz
                fh.seek(pos, os.SEEK_SET)
                buf = fh.read(read_sz)
                if not buf:
                    break
                combined = buf + carry
                parts = combined.split(b"\n")
                if pos > 0:
                    carry = parts[0]
                    complete = parts[1:]
                else:
                    carry = b""
                    complete = parts
                chunks.append(buf)
                nonempty_seen += sum(1 for ln in complete if ln.strip())
    except OSError:
        return []
    raw = b"".join(reversed(chunks))
    raw_lines = raw.splitlines()
    if pos > 0 and raw_lines:
        raw_lines = raw_lines[1:]
    out: list[str] = []
    for b_line in reversed(raw_lines):
        s = b_line.decode("utf-8", errors="replace").strip()
        if s:
            out.append(s)
            if len(out) >= max_lines:
                break
    out.reverse()
    return out


def _read_testnet_audit_tail(data_root: Path, limit: int = 15) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    path = data_root / "hl_testnet_audit.jsonl"
    lines = _tail_jsonl_lines(path, max_lines=limit + 5)
    if not lines:
        return []
    records: list[dict[str, Any]] = []
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        try:
            records.append(_audit_record(rec))
        except (TypeError, ValueError, OverflowError):
            continue  # skip malformed audit lines instead of 500-ing /overview and /metrics
        if len(records) >= limit:
            break
    return records


def _audit_record(rec: dict[str, Any]) -> dict[str, Any]:
    ts_ms = int(rec.get("ts_ms") or 0)
    obs = (
        datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if ts_ms > 0
        else None
    )
    out: dict[str, Any] = {
        "ts_ms": ts_ms,
        "observed_at_utc": obs,
        "mode": "dry_run" if is_dry_run_audit_rec(rec) else str(rec.get("mode") or "testnet_live"),
        "status": str(rec.get("status") or "unknown"),
        "derisk_mode": rec.get("derisk_mode"),
        "violations": list(rec.get("violations") or []),
        "cancelled_count": int(rec.get("cancelled_count", 0) or 0),
        "placed_count": int(rec.get("placed_count", 0) or 0),
        "is_agent_wallet": rec.get("is_agent_wallet"),
        "risk_config_sha256": rec.get("risk_config_sha256"),
        "rejected_count": int(rec.get("rejected_count", 0) or 0),
        "orphan_unwind_count": int(rec.get("orphan_unwind_count", 0) or 0),
        "total_notional_usd": float(rec.get("total_notional_usd", 0.0) or 0.0),
        "high_water_mark_usd": float(rec.get("high_water_mark_usd", 0.0) or 0.0),
        "blocked_isolated_coins": list(rec.get("blocked_isolated_coins") or []),
        "blocked_leverage_coins": list(rec.get("blocked_leverage_coins") or []),
        "cancel_failed_coins": list(rec.get("cancel_failed_coins") or []),
        "oracle_band_blocked_coins": list(rec.get("oracle_band_blocked_coins") or []),
        "thin_book_blocked_coins": list(rec.get("thin_book_blocked_coins") or []),
        "foreign_coins": list(rec.get("foreign_coins") or []),
        "skipped_unquoted_coins": list(rec.get("skipped_unquoted_coins") or []),
        # None = field absent (pre-field record), {} = executor reported no orphans.
        "orphan_positions": dict(rec.get("orphan_positions") or {}) if "orphan_positions" in rec else None,
        "equity_usd": _opt_float(rec.get("equity_usd")),
        "free_margin_usd": _opt_float(rec.get("free_margin_usd")),
        "drawdown_pct": _opt_float(rec.get("drawdown_pct")),
        "orphan_notional_usd": _opt_float(rec.get("orphan_notional_usd")),
        "capital_base_usd": _opt_float(rec.get("capital_base_usd")),
        "capital_loss_pct": _opt_float(rec.get("capital_loss_pct")),
    }
    if rec.get("event"):  # not a rebalance cycle: the orders and the neutrality check that followed one
        out["event"] = str(rec["event"])
    if "surveillance_meta" in rec:
        out["surveillance_meta"] = sanitize_json(rec.get("surveillance_meta"))
    return out


ARTIFACT_SLA_MINUTES: dict[str, int] = {
    "worker_status": 10,
    "testnet_risk": 30,
    "circuit_breaker": 30,
    "onchain_events": 30,
    "mm_paper_queue": 30,
    "hlp_hedge": 300,
    "reconciliation": 60,
    "cex_dex_paper": 300,
    "stat_arb_paper": 90,
    "frontier_history": 300,
    "hip3": 300,
    "hip3_paper": 300,
    "spot_perp_paper": 300,
    "spot_perp_scan": 300,
    "autopilot": 300,
    "autopilot_watch": 5,
    "benchmarks": 300,
    "boros": 300,
    "yield_stack": 300,
    "liq_funding_alpha": 300,
    "metamodel_paper": 300,
    "cross_dex_paper": 300,
    "cross_dex_scan": 300,
    "hyperevm_defi": 300,
    "testnet_attribution": 300,
    "testnet_audit": 300,
    "portfolio_netting": 300,
    "mm_calibration": 1500,
    "settlement_study": 1500,
    "boros_paper": 120,
    "micro_alpha_paper": 120,
    "xsec_alpha_paper": 180,
    "xs_funding_shock_paper": 180,
    "xs_session_vol_paper": 180,
    "xs_clv_pressure_paper": 180,
    "xs_funding_vr_paper": 180,
    "listing_short_paper": 180,
    "promoted_alpha_pool_paper": 180,
    "options_vrp_paper": 180,
    "hip3_tradfi_mm_paper": 180,
    "hip3_equity_rv_paper": 180,
    "cex_dex_basis_paper": 180,
    "crowding_fade_paper": 180,
    "hlp_flow_liq_paper": 180,
    "xs_meta_combiner": 120,
    "carry_risk_monitor": 60,
    "cex_dex_canary_dry": 90,
    # Hourly after the fund tick (:40) with a :55 catch-up; two missed hours is stale.
    "fund_portfolios": 150,
    "ai_council_tick": 420,
    "forward_paper": 360,
    "nmr_hedge_paper": 300,
    "nmr_hedge_v3_paper": 300,
    "nmr_hedge_v3_grid_paper": 300,
    "uw_feed": 1800,
    "data_backup": 1800,
}

ARTIFACT_TO_JOB_NAME: dict[str, str] = {
    "testnet_audit": "testnet_executor",
    "testnet_risk": "testnet_risk_probe",
    "reconciliation": "testnet_reconciliation",
    "circuit_breaker": "testnet_executor",
    "testnet_attribution": "testnet_attribution",
    "autopilot": "autopilot_allocator",
    "autopilot_watch": "autopilot_allocator",
    "portfolio_netting": "autopilot_allocator",
    "frontier_history": "frontier_persistence",
    "hip3": "frontier_persistence",
    "boros": "frontier_persistence",
    "yield_stack": "frontier_persistence",
    "spot_perp_scan": "spot_perp_paper",
    "hlp_hedge": "hlp_delta_hedge",
    "hyperevm_defi": "hyperevm_defi_scan",
    "xs_meta_combiner": "xs_meta_combiner",
    "carry_risk_monitor": "carry_risk_monitor",
    "fund_portfolios": "fund_portfolios",
    "ai_council_tick": "ai_council_tick",
    "forward_paper": "forward_paper_tracker",
    "uw_feed": "uw_feed_daily",
}

_TESTNET_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {"testnet_audit", "testnet_risk", "reconciliation", "circuit_breaker", "testnet_attribution"}
)

_OPTIONAL_V2_ARTIFACT_KEYS: frozenset[str] = frozenset({"xs_meta_combiner"})


def collect_artifact_freshness(data_root: Path, now_utc: datetime | None = None) -> dict[str, dict[str, Any]]:
    """Return existence, UTC mtime, age in minutes, and SLA staleness for each expected artifact."""
    now = now_utc or datetime.fromtimestamp(time.time(), tz=timezone.utc)
    disabled_jobs: set[str] = set()
    enabled_jobs: set[str] = set()
    ws_rel = ARTIFACT_FILES.get("worker_status", "hl_worker_status.json")
    ws_doc = _read_json(data_root / ws_rel)
    ws_testnet_disabled = False
    ws_has_jobs = False
    if isinstance(ws_doc, dict):
        if ws_doc.get("testnet_execution_enabled") is False:
            ws_testnet_disabled = True
        raw_jobs = ws_doc.get("jobs")
        job_iter: list[tuple[str, dict[str, Any]]] = []
        if isinstance(raw_jobs, list):
            for job in raw_jobs:
                if isinstance(job, dict):
                    job_iter.append((str(job.get("name") or "").strip(), job))
        elif isinstance(raw_jobs, dict):
            for jname_k, job in raw_jobs.items():
                if isinstance(job, dict):
                    job_iter.append((str(job.get("name") or jname_k).strip(), job))
        ws_has_jobs = bool(job_iter)
        for jname, job in job_iter:
            if not jname:
                continue
            if job.get("enabled") is False or str(job.get("state") or "").lower() == "disabled":
                disabled_jobs.add(jname)
            else:
                enabled_jobs.add(jname)
    out: dict[str, dict[str, Any]] = {}
    for key, rel in ARTIFACT_FILES.items():
        target = data_root / rel
        sla_min = ARTIFACT_SLA_MINUTES.get(key, 300)
        job_name = ARTIFACT_TO_JOB_NAME.get(key, key)
        is_disabled = (key in disabled_jobs) or (job_name in disabled_jobs)
        if not is_disabled and key in _TESTNET_ARTIFACT_KEYS and ws_testnet_disabled and job_name not in enabled_jobs:
            is_disabled = True
        if not is_disabled and key in _OPTIONAL_V2_ARTIFACT_KEYS:
            if ws_has_jobs:
                is_disabled = job_name not in enabled_jobs
            elif not target.is_file():
                is_disabled = True
        if target.is_file():
            mtime = datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc)
            age_min = round(max((now - mtime).total_seconds() / 60.0, 0.0), 1)
            row: dict[str, Any] = {
                "exists": True,
                "path": rel,
                "updated_at_utc": mtime.strftime("%Y-%m-%d %H:%M UTC"),
                "age_minutes": age_min,
                "expected_sla_minutes": sla_min,
                "is_stale": False if is_disabled else (age_min > float(sla_min)),
            }
            if is_disabled:
                row["disabled"] = True
            out[key] = row
        else:
            row = {
                "exists": False,
                "path": rel,
                "updated_at_utc": None,
                "age_minutes": None,
                "expected_sla_minutes": sla_min,
                "is_stale": not is_disabled,
            }
            if is_disabled:
                row["disabled"] = True
            out[key] = row
    return out


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


_ALLOWED_WINDOWS: frozenset[str] = frozenset({"itd", "7d", "24h", "since_deploy"})
_EPOCH_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
_STRATEGY_ROUTE_ALIASES: dict[str, str] = api_route_aliases()


def _validate_window(window: str | None, *, default: str) -> str:
    raw = str(window if window is not None else default).strip().lower()
    if not raw:
        raw = default
    if raw not in _ALLOWED_WINDOWS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid window parameter; expected one of {sorted(_ALLOWED_WINDOWS)}",
        )
    return raw


def _validate_epoch_id(epoch_id: str | None) -> str | None:
    if epoch_id is None:
        return None
    cleaned = str(epoch_id).strip()
    if not cleaned:
        return None
    if not _EPOCH_ID_RE.match(cleaned) or ".." in cleaned:
        raise HTTPException(
            status_code=422,
            detail="Invalid epoch_id parameter; expected 1-64 chars matching [a-zA-Z0-9._-] without '..'",
        )
    return cleaned


_UNKNOWN_EPOCH_CACHE_KEY = "__unknown__"


def _resolve_epoch_cache_key(
    data_root: Path,
    epoch_id: str | None,
    *,
    build_sha: str | None = None,
) -> str | None:
    """Map an already-validated ``epoch_id`` to a bounded cache key.

    Returns ``None`` when ``epoch_id`` is absent or matches the current deploy epoch (routing back
    to the primary current-epoch cache), the matching historical epoch ID when present in
    ``deploy_epoch.json['history']``, or the single canonical ``"__unknown__"`` sentinel otherwise
    so arbitrary caller strings can never thrash or bloat ``SubrouteCache``.
    """
    if epoch_id is None:
        return None
    cleaned = str(epoch_id).strip()
    if not cleaned:
        return None
    epoch_doc = _read_json(data_root / "deploy_epoch.json") or {}
    worker_doc = _read_json(data_root / "hl_worker_status.json") or {}
    resolved_sha = str(
        epoch_doc.get("build_sha") or worker_doc.get("build_sha") or build_sha or "dev"
    ).strip() or "dev"
    canonical_current = str(epoch_doc.get("epoch_id") or resolved_sha).strip() or resolved_sha
    if cleaned in {canonical_current, resolved_sha}:
        return None
    raw_history = epoch_doc.get("history")
    history: list[Any] = raw_history if isinstance(raw_history, list) else []
    for entry in reversed(history):
        if not isinstance(entry, dict):
            continue
        h_id = str(entry.get("epoch_id") or "").strip()
        h_sha = str(entry.get("build_sha") or "").strip()
        if cleaned in {h_id, h_sha} and (entry.get("cutoff_ms") or entry.get("started_at_utc")):
            return h_id or h_sha
    return _UNKNOWN_EPOCH_CACHE_KEY


def _normalize_trades_status(status: str | None) -> str:
    norm = str(status or "closed").strip().lower()
    return norm if norm in {"closed", "open", "all"} else "closed"


def _normalize_trades_strategy(strategy: str | None) -> tuple[str | None, str]:
    raw = str(strategy or "").strip()
    if not raw:
        return None, "all"
    s_low = raw.lower()[:64]
    canon = _TRADE_STRATEGY_ALIASES.get(s_low, canonical_strategy_id(s_low))
    if canon in _TRADE_STRATEGY_FOLDERS:
        return canon, canon
    return "__unknown__", "__unknown__"


def _resolve_strategy_route_id(raw_id: str, extra_aliases: dict[str, str] | None = None) -> str:
    """Analytics id of a strategy named by any id or alias of the registry; an unknown name comes back as is."""
    cleaned = str(raw_id or "").strip()
    aliases = {**_STRATEGY_ROUTE_ALIASES, **(extra_aliases or {})}
    if cleaned in aliases or cleaned in STRATEGY_NAMES:
        return aliases.get(cleaned, cleaned)
    spec = STRATEGY_REGISTRY.resolve(cleaned)
    return spec.analytics_id if spec is not None and spec.analytics_id else cleaned


class _DefaultNoStoreMiddleware:
    """Ensure every HTTP response (including 401/403/404/422/500/openapi) sends Cache-Control: no-store."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or [])
                if not any(k.lower() == b"cache-control" for k, _ in headers):
                    headers.append((b"cache-control", b"no-store"))
                    message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_wrapper)


class _ApiHttpTelemetry:
    """Zero-overhead, lock-guarded in-process HTTP request latency & 5xx ring buffer."""

    __slots__ = ("_lock", "_requests_total", "_errors_5xx_total", "_latencies_ms", "_metrics_latencies_ms")

    def __init__(self, maxlen: int = 256) -> None:
        self._lock = threading.Lock()
        self._requests_total: int = 0
        self._errors_5xx_total: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=maxlen)
        self._metrics_latencies_ms: deque[float] = deque(maxlen=maxlen)

    def record(self, *, path: str, status_code: int, duration_ms: float) -> None:
        dur = max(0.0, float(duration_ms)) if math.isfinite(duration_ms) else 0.0
        is_5xx = int(status_code) >= 500
        is_metrics = path in ("/metrics", "/api/v1/metrics")
        with self._lock:
            self._requests_total += 1
            if is_5xx:
                self._errors_5xx_total += 1
            self._latencies_ms.append(dur)
            if is_metrics:
                self._metrics_latencies_ms.append(dur)

    @staticmethod
    def _p95(samples: list[float]) -> float:
        if not samples:
            return 0.0
        samples.sort()
        idx = min(len(samples) - 1, max(0, int(math.ceil(0.95 * len(samples))) - 1))
        return round(samples[idx], 3)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            req_total = self._requests_total
            err_5xx = self._errors_5xx_total
            all_lat = list(self._latencies_ms)
            met_lat = list(self._metrics_latencies_ms)
        return {
            "requests_total": req_total,
            "errors_5xx_total": err_5xx,
            "latency_p95_ms": self._p95(all_lat),
            "metrics_latency_p95_ms": self._p95(met_lat),
        }


class _ApiHttpTelemetryMiddleware:
    """Pure-ASGI middleware recording HTTP request count, 5xx count, and rolling p95 latency."""

    def __init__(self, app: Any, *, telemetry: _ApiHttpTelemetry) -> None:
        self.app = app
        self.telemetry = telemetry

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        path = str(scope.get("path") or "")
        status_code = 500

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status") or 500)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.record(path=path, status_code=status_code, duration_ms=elapsed_ms)


def _has_explicit_param(fn: Any, param_name: str) -> bool:
    try:
        return param_name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _accepts_kwarg(fn: Any, param_name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if param_name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _supports_split_metrics_render(render_fn: Any) -> tuple[bool, Any]:
    """Return ``(True, render_realtime_v2_metrics)`` when split-cache rendering is supported."""
    rt_fn = getattr(hl_metrics, "render_realtime_v2_metrics", None)
    if not callable(rt_fn):
        return False, None
    if not _has_explicit_param(render_fn, "include_v2_architecture"):
        return False, None
    return True, rt_fn


def _extract_prometheus_metric_names(body: str) -> frozenset[str]:
    names: set[str] = set()
    for line in body.splitlines():
        if line.startswith("# TYPE ") or line.startswith("# HELP "):
            parts = line.split(" ", 3)
            if len(parts) >= 3 and parts[2]:
                names.add(parts[2])
    return frozenset(names)


def _strip_prometheus_families(body: str, drop_names: set[str]) -> str:
    if not drop_names or not body:
        return body
    out_lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("# HELP ") or line.startswith("# TYPE "):
            parts = line.split(" ", 3)
            if len(parts) >= 3 and parts[2] in drop_names:
                continue
        elif line and not line.startswith("#"):
            metric_part = line.split(" ", 1)[0]
            sample_name = metric_part.split("{", 1)[0]
            base_name = sample_name
            for suffix in ("_bucket", "_sum", "_count"):
                if sample_name.endswith(suffix) and sample_name[: -len(suffix)] in drop_names:
                    base_name = sample_name[: -len(suffix)]
                    break
            if sample_name in drop_names or base_name in drop_names:
                continue
        out_lines.append(line)
    return ("\n".join(out_lines) + "\n") if out_lines else ""


def _merge_prometheus_blocks(
    slow_body: str,
    slow_metric_names: frozenset[str],
    realtime_body: str,
) -> str:
    """Concatenate slow + realtime Prometheus exposition blocks with zero duplicate families."""
    s_body = slow_body or ""
    r_body = realtime_body or ""
    if s_body and not s_body.endswith("\n"):
        s_body += "\n"
    if r_body and not r_body.endswith("\n"):
        r_body += "\n"
    if not r_body:
        return s_body
    if not s_body:
        return r_body
    rt_names = _extract_prometheus_metric_names(r_body)
    overlap = set(rt_names & slow_metric_names)
    if overlap:
        s_body = _strip_prometheus_families(s_body, overlap)
    return s_body + r_body


_ARB_DEPTH_COIN_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
_ARB_DEPTH_VENUES: frozenset[str] = frozenset(
    {
        "binance",
        "bybit",
        "okx",
        "gate",
        "bitget",
        "mexc",
        "kraken_futures",
        "deribit_usdc",
        "phemex",
        "lighter",
        "extended",
        "dydx",
        "paradex",
        "aster",
        "variational",
        "grvt",
    }
)
_ARB_CROSS_PAIR_VENUES: frozenset[str] = _ARB_DEPTH_VENUES | {"hyperliquid"}


def _validate_arb_venue_param(venue: str, *, allow_cross_venue: bool = True) -> str:
    """Validate single venue (``okx``) or cross-venue pair (``okx:aster``, ``hyperliquid:okx``)."""
    clean_venue = str(venue or "").strip().lower()
    if ":" in clean_venue:
        if not allow_cross_venue:
            raise HTTPException(status_code=422, detail="Unsupported venue parameter")
        parts = [p.strip() for p in clean_venue.split(":")]
        if (
            len(parts) != 2
            or not parts[0]
            or not parts[1]
            or parts[0] == parts[1]
            or parts[0] not in _ARB_CROSS_PAIR_VENUES
            or parts[1] not in _ARB_CROSS_PAIR_VENUES
        ):
            raise HTTPException(status_code=422, detail="Unsupported venue parameter")
        return f"{parts[0]}:{parts[1]}"
    if clean_venue not in _ARB_DEPTH_VENUES:
        raise HTTPException(status_code=422, detail="Unsupported venue parameter")
    return clean_venue


def _request_origin_context(request: Request) -> tuple[str, str, bool]:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip().lower()
    is_https = proto == "https"
    scheme = "https" if is_https else "http"
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
        or "localhost"
    ).split(",")[0].strip()
    return host, f"{scheme}://{host}", is_https


def _enforce_same_origin(request: Request, expected_host: str, allowed_cors_origins: set[str]) -> None:
    _ = allowed_cors_origins  # CORS is GET-only and non-credentialed; never bypasses auth CSRF checks.
    origin = request.headers.get("origin", "").strip()
    if not origin:
        # Browsers send Origin with every POST; without one only our own page or a non-browser client may pass.
        sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
        if sec_fetch_site not in {"", "same-origin", "none"}:
            raise HTTPException(status_code=403, detail="Cross-site auth request rejected")
        return
    try:
        parsed = urlparse(origin)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Invalid Origin header") from exc
    _, _, is_https = _request_origin_context(request)
    expected_scheme = "https" if is_https else "http"
    if (parsed.scheme or "").lower() != expected_scheme or (parsed.netloc or "").lower() != expected_host.lower():
        raise HTTPException(status_code=403, detail="Cross-origin auth request rejected")


def _worker_job_states_signature(worker_doc: dict[str, Any] | None) -> tuple[tuple[str, str, bool], ...]:
    """Return a sorted signature of (job_name, state, enabled) ignoring heartbeat timestamps."""
    if not isinstance(worker_doc, dict):
        return ()
    raw_jobs = worker_doc.get("jobs")
    entries: list[tuple[str, str, bool]] = []
    if isinstance(raw_jobs, list):
        for job in raw_jobs:
            if isinstance(job, dict):
                jname = str(job.get("name") or "").strip()
                if jname:
                    entries.append(
                        (
                            jname,
                            str(job.get("state") or "").strip().lower(),
                            bool(job.get("enabled", True)),
                        )
                    )
    elif isinstance(raw_jobs, dict):
        for jname_k, job in raw_jobs.items():
            if isinstance(job, dict):
                jname = str(job.get("name") or jname_k).strip()
                if jname:
                    entries.append(
                        (
                            jname,
                            str(job.get("state") or "").strip().lower(),
                            bool(job.get("enabled", True)),
                        )
                    )
    entries.sort()
    return tuple(entries)


def create_app(
    *,
    data_root: Path | None = None,
    build_sha: str | None = None,
    built_at: str | None = None,
    auth_manager: SiweAuthManager | None = None,
    live_service: LiveDeskService | None = None,
    warmup: bool | None = None,
) -> FastAPI:
    """Create the configured read-only FastAPI application.

    Shared per-app state (resolved config, caches, ETag/freshness helpers, SIWE manager, live-desk
    service, warmup lifespan) lives in :class:`hl_quant.api.context.ApiContext`; handlers live in the
    domain modules of :mod:`hl_quant.api.routers`, registered on ``app.router`` in route order.
    """
    cors_raw = os.environ.get("HL_CORS_ORIGINS", "").strip()
    cors_origins: list[str] = [o.strip() for o in cors_raw.split(",") if o.strip()] if cors_raw else []
    allowed_cors_set: set[str] = set(cors_origins)
    api_http_telemetry = _ApiHttpTelemetry(maxlen=256)
    ctx = build_api_context(
        api=sys.modules[__name__],
        data_root=data_root,
        build_sha=build_sha,
        built_at=built_at,
        auth_manager=auth_manager,
        live_service=live_service,
        warmup=warmup,
        allowed_cors_set=allowed_cors_set,
        api_http_telemetry=api_http_telemetry,
    )

    enable_api_docs = os.environ.get("HL_ENABLE_API_DOCS", "").strip().lower() in {"1", "true", "yes", "on"}
    app = FastAPI(
        title="Hyperliquid Quant DeFi API",
        version="0.1.0",
        docs_url="/api/docs" if enable_api_docs else None,
        swagger_ui_oauth2_redirect_url="/api/docs/oauth2-redirect" if enable_api_docs else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if enable_api_docs else None,
        lifespan=ctx.lifespan,
    )

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET"],
            allow_headers=["*"],
        )

    app.state.api_http_telemetry = api_http_telemetry
    app.add_middleware(_DefaultNoStoreMiddleware)
    app.add_middleware(_ApiHttpTelemetryMiddleware, telemetry=api_http_telemetry)

    @app.exception_handler(500)
    async def _internal_server_error_handler(_request: Request, _exc: Exception) -> PlainTextResponse:
        return PlainTextResponse(
            content="Internal Server Error",
            status_code=500,
            headers={"Cache-Control": "no-store"},
        )

    register_routes(app.router, ctx)
    return app


app = create_app()
