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
import pandas as pd

from hl_quant.api.context import build_api_context
from hl_quant.api.routers import register_routes
from hl_quant.api.routers.auth import ApiTokenCreateBody, SiweVerifyBody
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
from hl_quant.domain.strategy_registry import api_route_aliases, artifact_file_entry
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
from hl_quant.live_desk import (
    API_TOKEN_COOKIE_NAME,
    API_TOKEN_COOKIE_PATH,
    DEFAULT_API_TOKEN_TTL_DAYS,
    MAX_API_TOKEN_TTL_DAYS,
    SESSION_COOKIE_NAME,
    ApiTokenClaims,
    AuthError,
    LiveDeskService,
    SessionClaims,
    SiweAuthManager,
    can_access_address,
    extract_bearer_token,
    get_admin_wallets,
    list_authorized_accounts,
    normalize_evm_address,
)
from hl_quant import metrics as hl_metrics
from hl_quant.metrics import PROMETHEUS_CONTENT_TYPE, read_v2_architecture_summary, render_prometheus_metrics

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
    "_merge_prometheus_blocks",
    "_no_store",
    "_normalize_trades_status",
    "_normalize_trades_strategy",
    "_read_json",
    "_public_risk_watch",
    "_read_metamodel_positions",
    "_read_parquet_tail",
    "_read_testnet_audit_tail",
    "_redact_error_text",
    "_request_origin_context",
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
        ("unified_portfolio_shadow", "hl_unified_portfolio/state.json"),
        ("shadow_runner_eval", "hl_shadow/report.json"),
        ("carry_risk_monitor", "hl_carry_risk_monitor/latest.json"),
    ]
)


_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_EVM_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")
_ADDRESS_KEYS = frozenset(
    {"account_address", "user_address", "wallet_address", "subaccount_address", "conflicting_subaccount"}
)
_ERROR_TEXT_KEYS = frozenset(
    {"last_error", "error", "stderr", "traceback", "halt_reason", "reason", "reasons", "warnings", "violations"}
)


def _mask_evm_address(addr: str) -> str:
    """Mask 42-character EVM hex addresses (``0x1234...abcd``) in public HTTP payloads."""
    s = addr.strip()
    if len(s) == 42 and s.lower().startswith("0x") and all(ch in "0123456789abcdefABCDEF" for ch in s[2:]):
        return f"{s[:6]}...{s[-4:]}"
    return addr


def _redact_error_text(text: str, *, expose_addr: bool) -> str:
    s = _BOT_TOKEN_RE.sub("bot[REDACTED]", text)
    s = _HEX64_RE.sub("0x[REDACTED_KEY]", s)
    if not expose_addr:
        s = _EVM_ADDR_RE.sub(lambda m: _mask_evm_address(m.group(0)), s)
    return s


def _sanitize_json_inner(value: Any, expose_addr: bool) -> Any:
    if value is None or value is pd.NaT or isinstance(value, (bool, int)):
        return None if value is pd.NaT else value
    if isinstance(value, str):
        s = value
        if "bot" in s:
            s = _BOT_TOKEN_RE.sub("bot[REDACTED]", s)
        if len(s) >= 64:
            s = _HEX64_RE.sub("0x[REDACTED_KEY]", s)
        return s
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return 0.0 if value == 0 else value  # normalize IEEE -0.0
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):  # type probe: fall through to isoformat()
            pass
        return value.isoformat()
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if ks in _ADDRESS_KEYS and isinstance(v, str) and not expose_addr:
                out[ks] = _mask_evm_address(v)
            elif ks in _ERROR_TEXT_KEYS and isinstance(v, str):
                out[ks] = _redact_error_text(v, expose_addr=expose_addr)
            elif ks in _ERROR_TEXT_KEYS and isinstance(v, (list, tuple)):
                out[ks] = [
                    _redact_error_text(item, expose_addr=expose_addr)
                    if isinstance(item, str)
                    else _sanitize_json_inner(item, expose_addr)
                    for item in v
                ]
            else:
                out[ks] = _sanitize_json_inner(v, expose_addr)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_inner(v, expose_addr) for v in value]
    # Handle pandas/numpy scalars (np.float64, np.int64, np.bool_, pd.Timestamp, pd.NA)
    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            if pd.isna(value):
                return None
            return value.isoformat()
        except (TypeError, ValueError, AttributeError, OverflowError):  # type probe: try .item() / str() next
            pass
    if hasattr(value, "item") and callable(value.item):
        try:
            return _sanitize_json_inner(value.item(), expose_addr)
        except (TypeError, ValueError, AttributeError, OverflowError):  # e.g. multi-element ndarray.item()
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):  # array-like isna() is ambiguous in a bool context
        pass
    return str(value)


def sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf, NaT, NumPy scalars, Timestamps, and Paths into strict JSON values."""
    expose_addr = os.environ.get("HL_EXPOSE_ACCOUNT_ADDRESS", "").strip().lower() in {"1", "true", "yes", "on"}
    return _sanitize_json_inner(value, expose_addr)


def _public_risk_watch(root: Path) -> dict[str, Any] | None:
    """Keep per-position fallback prices private to the paper worker."""
    watch = _read_json(root / "hl_autopilot" / "risk_watch.json")
    if watch is None:
        return None
    return {k: v for k, v in watch.items() if k != "price_checkpoints"}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# High-frequency v2 daemon artifacts rewritten every 0.25-0.5s. Kept out of the default
# _artifact_fingerprint() path set so /overview, /analytics, and /diagnostics/doctor retain ~100%
# cache hit rates; explicitly included by /api/v1/v2/architecture and /api/v1/metrics.
_REALTIME_V2_CACHE_PATHS: tuple[str, ...] = (
    "hl_market_data_bus/snapshot.json",
    "hl_low_latency_runner/state.json",
)

_BATCH_EXTRA_CACHE_PATHS: tuple[str, ...] = (
    "hl_autopilot/ticks.parquet",
    "hl_autopilot/rebalances.parquet",
    "hl_spot_perp_paper/ticks.parquet",
    "hl_spot_perp_paper/trades.parquet",
    "hl_cross_dex_paper/ticks.parquet",
    "hl_cross_dex_paper/trades.parquet",
    "hl_cex_dex_paper/ticks.parquet",
    "hl_cex_dex_paper/trades.parquet",
    "hl_stat_arb_paper/ticks.parquet",
    "hl_stat_arb_paper/trades.parquet",
    "hl_hip3_paper/ticks.parquet",
    "hl_hip3_paper/trades.parquet",
    "hl_metamodel/ticks.parquet",
    "hl_frontier_history/hip3_history.parquet",
    "hl_mm_testnet/summary.json",
    "hl_mm_testnet/quotes.parquet",
    "hl_mm_paper_queue/summary.json",
    "hl_mm_paper_queue/ticks.parquet",
    "hl_funding_settlement_study/meta.json",
    "hl_funding_settlement_study/last_attempt.json",
    "hl_funding_settlement_study_52d/stats.parquet",
    "hl_funding_settlement_study_52d/meta.json",
    "hl_funding_settlement_study_52d/last_attempt.json",
    "hl_spot_perp_arb/snapshot.json",
    "hl_testnet_drawdown.json",
    "hl_spot_perp_paper/trade_timelines.json",
    "hl_cross_dex_paper/trade_timelines.json",
    "hl_cex_dex_paper/trade_timelines.json",
    "hl_hip3_paper/trade_timelines.json",
    "hl_stat_arb_paper/trade_timelines.json",
    "hl_boros_paper/trade_timelines.json",
    "hl_micro_alpha_paper/trade_timelines.json",
    "hl_xsec_alpha_paper/trade_timelines.json",
    "hl_xs_funding_shock_paper/trade_timelines.json",
    "hl_xs_session_vol_paper/trade_timelines.json",
    "hl_xs_clv_pressure_paper/trade_timelines.json",
    "hl_xs_funding_vr_paper/trade_timelines.json",
    "hl_boros_paper/ticks.parquet",
    "hl_boros_paper/trades.parquet",
    "hl_micro_alpha_paper/ticks.parquet",
    "hl_micro_alpha_paper/trades.parquet",
    "hl_xsec_alpha_paper/ticks.parquet",
    "hl_xsec_alpha_paper/trades.parquet",
    "hl_xs_funding_shock_paper/ticks.parquet",
    "hl_xs_funding_shock_paper/trades.parquet",
    "hl_xs_session_vol_paper/ticks.parquet",
    "hl_xs_session_vol_paper/trades.parquet",
    "hl_xs_clv_pressure_paper/ticks.parquet",
    "hl_xs_clv_pressure_paper/trades.parquet",
    "hl_xs_funding_vr_paper/ticks.parquet",
    "hl_xs_funding_vr_paper/trades.parquet",
    "hl_listing_short_paper/ticks.parquet",
    "hl_listing_short_paper/trades.parquet",
    "hl_promoted_alpha_pool_paper/ticks.parquet",
    "hl_promoted_alpha_pool_paper/trades.parquet",
    "hl_promoted_alpha_pool_paper/pool_summary.json",
    "hl_mm_calibration/tkan_models.json",
    "deploy_epoch.json",
    "hl_counterfactual/latest.json",
    "hl_order_ledger/summary.json",
    "hl_unified_portfolio/state.json",
    "hl_shadow/report.json",
)

# Full non-SLA cache catalog (union of batch + realtime v2 paths) preserved for contract checks.
_EXTRA_CACHE_PATHS: tuple[str, ...] = (*_BATCH_EXTRA_CACHE_PATHS, *_REALTIME_V2_CACHE_PATHS)


def _compact_smart_autopilot_summary(raw_sa: dict[str, Any]) -> dict[str, Any]:
    regime = raw_sa.get("regime") if isinstance(raw_sa.get("regime"), dict) else {}
    raw_probs = regime.get("probabilities") if isinstance(regime.get("probabilities"), dict) else {}
    probabilities = {
        str(k): round(fv, 6)
        for k, v in raw_probs.items()
        if (fv := _opt_float(v)) is not None
    }
    idle_rel = raw_sa.get("idle_floor_release") if isinstance(raw_sa.get("idle_floor_release"), dict) else {}
    cf = raw_sa.get("counterfactual") if isinstance(raw_sa.get("counterfactual"), dict) else {}
    raw_quar = raw_sa.get("quarantined_sleeves")
    if not isinstance(raw_quar, list):
        cusum = raw_sa.get("cusum_decay") if isinstance(raw_sa.get("cusum_decay"), dict) else {}
        raw_quar = cusum.get("quarantined_sleeves") if isinstance(cusum.get("quarantined_sleeves"), list) else []
    dom = regime.get("dominant_regime")
    cf_act = cf.get("action")
    return {
        "dominant_regime": str(dom) if dom is not None else None,
        "probabilities": probabilities,
        "cov_stress_multiplier": _opt_float(regime.get("cov_stress_multiplier")),
        "quarantined_sleeves": [str(s) for s in raw_quar],
        "idle_floor_released_weight": _opt_float(idle_rel.get("released_total_weight")),
        "counterfactual_action": str(cf_act) if cf_act is not None else None,
        "recommended_tc_aversion_gamma": _opt_float(cf.get("recommended_tc_aversion_gamma")),
    }


def _compact_stress_alpha_summary(raw_stress: dict[str, Any]) -> dict[str, Any]:
    raw_intents = raw_stress.get("intents")
    liq_raw = _opt_float(raw_stress.get("liq_funding_count"))
    defi_raw = _opt_float(raw_stress.get("defi_arb_count"))
    liq_cnt = max(0, int(liq_raw)) if liq_raw is not None else 0
    defi_cnt = max(0, int(defi_raw)) if defi_raw is not None else 0
    intents_cnt = len(raw_intents) if isinstance(raw_intents, list) else (liq_cnt + defi_cnt)
    return {
        "intents_count": max(0, intents_cnt),
        "liq_funding_count": liq_cnt,
        "defi_arb_count": defi_cnt,
        "total_notional_usd": _opt_float(raw_stress.get("total_notional_usd")),
        "expected_weighted_alpha_bps": _opt_float(raw_stress.get("expected_weighted_alpha_bps")),
    }


def _compact_yield_target_summary(raw_yt: dict[str, Any]) -> dict[str, Any]:
    raw_levers = raw_yt.get("top_levers")
    top_levers: list[dict[str, Any]] = []
    if isinstance(raw_levers, list):
        for item in raw_levers[:10]:
            if not isinstance(item, dict):
                continue
            top_levers.append(
                {
                    "lever": str(item.get("lever") or ""),
                    "category": str(item.get("category") or ""),
                    "contribution_apy_pct": _opt_float(item.get("contribution_apy_pct")),
                    "status": str(item.get("status") or ""),
                    "detail": str(item.get("detail") or ""),
                }
            )
    raw_on_track = raw_yt.get("on_track_for_target")
    return {
        "target_net_apy_pct": _opt_float(raw_yt.get("target_net_apy_pct")),
        "current_expected_net_apy_pct": _opt_float(raw_yt.get("current_expected_net_apy_pct")),
        "gap_to_target_apy_pct": _opt_float(raw_yt.get("gap_to_target_apy_pct")),
        "progress_pct": _opt_float(raw_yt.get("progress_pct")),
        "cross_sleeve_netting_savings_apy_pct": _opt_float(raw_yt.get("cross_sleeve_netting_savings_apy_pct")),
        "idle_floor_reallocation_gain_apy_pct": _opt_float(raw_yt.get("idle_floor_reallocation_gain_apy_pct")),
        "stress_alpha_gain_apy_pct": _opt_float(raw_yt.get("stress_alpha_gain_apy_pct")),
        "on_track_for_target": bool(raw_on_track) if isinstance(raw_on_track, bool) else False,
        "top_levers": top_levers,
    }


def build_v2_architecture_payload(data_root: Path) -> dict[str, Any]:
    """Build read-only Architecture v2.1/v2.2 summary strictly from worker-exported atomic JSON files."""
    root = Path(data_root)
    payload = read_v2_architecture_summary(root, json_reader=_read_json)
    up_state = _read_json(root / "hl_unified_portfolio" / "state.json")
    if isinstance(up_state, dict):
        up_block = payload.get("unified_portfolio")
        if isinstance(up_block, dict):
            if "promotion_gate" in up_state:
                raw_gate = up_state.get("promotion_gate")
                up_block["promotion_gate"] = dict(raw_gate) if isinstance(raw_gate, dict) else None
            if "smart_autopilot" in up_state:
                raw_sa = up_state.get("smart_autopilot")
                up_block["smart_autopilot"] = (
                    _compact_smart_autopilot_summary(raw_sa) if isinstance(raw_sa, dict) else None
                )
            if "stress_alpha" in up_state:
                raw_stress = up_state.get("stress_alpha")
                up_block["stress_alpha"] = (
                    _compact_stress_alpha_summary(raw_stress) if isinstance(raw_stress, dict) else None
                )
            if "yield_target" in up_state:
                raw_yt = up_state.get("yield_target")
                up_block["yield_target"] = (
                    _compact_yield_target_summary(raw_yt) if isinstance(raw_yt, dict) else None
                )
    return payload


def _read_parquet_tail(path: Path, limit: int = 100) -> list[dict[str, Any]]:
    df = _read_parquet_cached(path)
    if df is None or df.empty:
        return []
    try:
        if limit > 0 and len(df) > limit:
            df = df.tail(limit)
        return df.to_dict(orient="records")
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
    if "surveillance_meta" in rec:
        out["surveillance_meta"] = sanitize_json(rec.get("surveillance_meta"))
    return out


def _opt_float(raw: Any) -> float | None:
    """Optional numeric audit field (absent or non-numeric on malformed/legacy records)."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        x = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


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
    "xs_meta_combiner": 120,
    "unified_portfolio_shadow": 45,
    "shadow_runner_eval": 90,
    "carry_risk_monitor": 60,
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
    "unified_portfolio_shadow": "unified_portfolio_shadow",
    "shadow_runner_eval": "shadow_runner_eval",
    "carry_risk_monitor": "carry_risk_monitor",
}

_TESTNET_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {"testnet_audit", "testnet_risk", "reconciliation", "circuit_breaker", "testnet_attribution"}
)

_OPTIONAL_V2_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {"xs_meta_combiner", "unified_portfolio_shadow", "shadow_runner_eval"}
)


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
    cleaned = str(raw_id or "").strip()
    aliases = {**_STRATEGY_ROUTE_ALIASES, **(extra_aliases or {})}
    return aliases.get(cleaned, cleaned)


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
    origin = request.headers.get("origin", "").strip()
    if not origin:
        return
    if origin in allowed_cors_origins:
        return
    parsed = urlparse(origin)
    if (parsed.netloc or "").lower() != expected_host.lower():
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
