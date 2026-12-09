"""Read-only FastAPI backend serving live Hyperliquid Quant DeFi telemetry and desk state.

Reads atomic JSON/Parquet snapshots produced by ``hl_quant.scheduler`` (mounted read-only at
``HL_DATA_ROOT`` in Docker) and exposes clean JSON endpoints for the React/Vite dashboard SPA
plus immutable ``/build-info.json`` and ``/healthz`` probes for Dokploy CI/CD verification.
"""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
import pandas as pd
from pydantic import BaseModel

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

ARTIFACT_FILES: dict[str, str] = {
    "frontier_history": "hl_frontier_history/latest_summary.json",
    "hip3": "hl_hip3_arb/snapshot.json",
    "hip3_paper": "hl_hip3_paper/state.json",
    "spot_perp_paper": "hl_spot_perp_paper/state.json",
    "spot_perp_scan": "hl_spot_perp_paper/snapshot.json",
    "autopilot": "hl_autopilot/state.json",
    "benchmarks": "hl_benchmarks/daily_closes.json",
    "boros": "hl_boros/snapshot.json",
    "yield_stack": "hl_hyperevm_yield_stack/snapshot.json",
    "onchain_events": "hl_onchain_events/latest_snapshot.json",
    "liq_funding_alpha": "hl_liq_funding_alpha/snapshot.json",
    "metamodel_paper": "hl_metamodel/state.json",
    "cross_dex_paper": "hl_cross_dex_paper/state.json",
    "cex_dex_paper": "hl_cex_dex_paper/state.json",
    "stat_arb_paper": "hl_stat_arb_paper/state.json",
    "mm_paper_queue": "hl_mm_paper_queue/summary.json",
    "hlp_hedge": "hl_hlp_hedge/snapshot.json",
    "reconciliation": "hl_reconciliation/latest.json",
    "cross_dex_scan": "hl_cross_dex_v2/opportunities.parquet",
    "hyperevm_defi": "hl_hyperevm_defi/snapshot.json",
    "mm_calibration": "hl_mm_calibration/calibration.json",
    "settlement_study": "hl_funding_settlement_study/stats.parquet",
    "testnet_attribution": "hl_testnet_attribution/attribution.json",
    "testnet_audit": "hl_testnet_audit.jsonl",
    "testnet_risk": "hl_testnet_risk/latest.json",
    "circuit_breaker": "circuit_breaker.json",
    "portfolio_netting": "hl_autopilot/netting_snapshot.json",
    "worker_status": "hl_worker_status.json",
    "boros_paper": "hl_boros_paper/state.json",
    "micro_alpha_paper": "hl_micro_alpha_paper/state.json",
    "xsec_alpha_paper": "hl_xsec_alpha_paper/state.json",
    "xs_funding_shock_paper": "hl_xs_funding_shock_paper/state.json",
    "xs_session_vol_paper": "hl_xs_session_vol_paper/state.json",
    "xs_clv_pressure_paper": "hl_xs_clv_pressure_paper/state.json",
    "xs_funding_vr_paper": "hl_xs_funding_vr_paper/state.json",
    "listing_short_paper": "hl_listing_short_paper/state.json",
    "promoted_alpha_pool_paper": "hl_promoted_alpha_pool_paper/state.json",
    "xs_meta_combiner": "hl_xs_meta_combiner/state.json",
    "unified_portfolio_shadow": "hl_unified_portfolio/state.json",
    "shadow_runner_eval": "hl_shadow/report.json",
    "carry_risk_monitor": "hl_carry_risk_monitor/latest.json",
}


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
        except Exception:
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
        except Exception:
            pass
    if hasattr(value, "item") and callable(value.item):
        try:
            return _sanitize_json_inner(value.item(), expose_addr)
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf, NaT, NumPy scalars, Timestamps, and Paths into strict JSON values."""
    expose_addr = os.environ.get("HL_EXPOSE_ACCOUNT_ADDRESS", "").strip().lower() in {"1", "true", "yes", "on"}
    return _sanitize_json_inner(value, expose_addr)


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
_STRATEGY_ROUTE_ALIASES: dict[str, str] = {
    "mm_as": "mm_paper_queue",
    "mm_as_sleeve": "mm_paper_queue",
    "spot_perp_paper": "spot_perp",
    "cross_dex_paper": "cross_dex",
    "metamodel_paper": "metamodel",
}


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


class SiweVerifyBody(BaseModel):
    address: str
    message: str
    signature: str


class ApiTokenCreateBody(BaseModel):
    ttl_days: int = DEFAULT_API_TOKEN_TTL_DAYS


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
    """Create the configured read-only FastAPI application."""
    resolved_data_root = Path(
        data_root if data_root is not None else os.environ.get("HL_DATA_ROOT", "data/paper")
    )
    resolved_sha = (build_sha if build_sha is not None else os.environ.get("HL_BUILD_SHA", "dev")).strip() or "dev"
    resolved_built_at = (built_at if built_at is not None else os.environ.get("HL_BUILT_AT", "")).strip()
    siwe_auth = auth_manager if auth_manager is not None else SiweAuthManager()
    live_desk = live_service if live_service is not None else LiveDeskService()
    fanout_rl_lock = threading.Lock()
    fanout_rl_hits: dict[str, list[float]] = {}

    def _enforce_live_fanout_rate_limit(request: Request) -> None:
        raw_lim = os.environ.get("HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN", "").strip()
        try:
            limit_per_min = max(1, int(raw_lim)) if raw_lim else 30
        except ValueError:
            limit_per_min = 30
        client_ip = (request.client.host if request.client and request.client.host else "unknown")[:64]
        now_m = time.monotonic()
        cutoff_m = now_m - 60.0
        with fanout_rl_lock:
            if len(fanout_rl_hits) >= 4096 and client_ip not in fanout_rl_hits:
                stale_ips = [ip for ip, ts_list in fanout_rl_hits.items() if not ts_list or ts_list[-1] < cutoff_m]
                for ip in stale_ips:
                    fanout_rl_hits.pop(ip, None)
                if len(fanout_rl_hits) >= 4096:
                    oldest_ip = min(fanout_rl_hits, key=lambda ip: fanout_rl_hits[ip][-1] if fanout_rl_hits[ip] else 0.0)
                    fanout_rl_hits.pop(oldest_ip, None)
            recent = [t for t in fanout_rl_hits.get(client_ip, []) if t >= cutoff_m]
            if len(recent) >= limit_per_min:
                fanout_rl_hits[client_ip] = recent
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for live market fan-out",
                    headers={"Retry-After": "60"},
                )
            recent.append(now_m)
            fanout_rl_hits[client_ip] = recent

    if warmup is None:
        should_warmup = (
            resolved_data_root.is_dir()
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("HL_WARMUP_ON_STARTUP", "true").strip().lower() not in {"0", "false", "no", "off"}
        )
    else:
        should_warmup = bool(warmup)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = threading.Event()
        if should_warmup:

            def _warm_once() -> None:
                ov_fp_w = _artifact_fingerprint(id(collect_dashboard_payload), ttl_seconds=30, include_ttl_bucket=False)
                ov_etag_w = _weak_etag(
                    "overview:all",
                    ov_fp_w,
                    extra=_freshness_validator(ov_fp_w, max_age_bucket_s=120),
                )
                with cache_lock:
                    ov_hot = overview_response_cache["etag"] == ov_etag_w and overview_response_cache["json_bytes"] is not None
                if not ov_hot:
                    _build_overview_response_bytes(ov_etag_w)
                an_etag_w = _weak_etag(
                    "analytics:itd:",
                    _artifact_fingerprint(
                        id(build_desk_analytics_payload),
                        ttl_seconds=300,
                        include_worker_status=False,
                        include_ttl_bucket=False,
                    ),
                    extra=int(time.time() // 300),
                )
                with cache_lock:
                    an_hot = analytics_cache.get("etag") == an_etag_w and analytics_cache.get("json_bytes") is not None
                if not an_hot:
                    _build_analytics_cached(sanitized=True)
                    with cache_lock:
                        if analytics_cache.get("json_bytes") is not None:
                            analytics_cache["etag"] = an_etag_w

            def _run_warmup_loop() -> None:
                try:
                    _warm_once()
                except Exception:
                    logger.exception("startup warmup failed; continuing with lazy cache")
                while not stop_event.wait(15.0):
                    try:
                        _warm_once()
                    except Exception:
                        logger.debug("background cache refresh iteration failed", exc_info=True)

            threading.Thread(target=_run_warmup_loop, name="hl-api-warmup", daemon=True).start()
        try:
            yield
        finally:
            stop_event.set()

    enable_api_docs = os.environ.get("HL_ENABLE_API_DOCS", "").strip().lower() in {"1", "true", "yes", "on"}
    app = FastAPI(
        title="Hyperliquid Quant DeFi API",
        version="0.1.0",
        docs_url="/api/docs" if enable_api_docs else None,
        swagger_ui_oauth2_redirect_url="/api/docs/oauth2-redirect" if enable_api_docs else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if enable_api_docs else None,
        lifespan=lifespan,
    )

    cors_raw = os.environ.get("HL_CORS_ORIGINS", "").strip()
    allowed_cors_set: set[str] = set()
    if cors_raw:
        origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
        if origins:
            allowed_cors_set = set(origins)
            app.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_credentials=False,
                allow_methods=["GET"],
                allow_headers=["*"],
            )

    api_http_telemetry = _ApiHttpTelemetry(maxlen=256)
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

    build_payload = {
        "service": "hl-backend",
        "sha": resolved_sha,
        "built_at": resolved_built_at,
    }

    @app.get("/healthz")
    @app.get("/api/v1/healthz")
    def healthz(response: Response) -> dict[str, Any]:
        _no_store(response)
        data_root_exists = resolved_data_root.is_dir()
        # Stays HTTP 200 (container liveness); "degraded" tells deploy/cutover checks that no data is mounted.
        return {
            "status": "ok" if data_root_exists else "degraded",
            "service": "hl-backend",
            "sha": resolved_sha,
            "data_root_exists": data_root_exists,
        }

    @app.get("/build-info.json")
    @app.get("/api/v1/build-info.json")
    def build_info(response: Response) -> dict[str, Any]:
        _no_store(response)
        return dict(build_payload)

    cache_lock = threading.Lock()
    overview_base_build_lock = threading.Lock()
    overview_build_lock = threading.Lock()
    overview_response_build_lock = threading.Lock()
    analytics_build_lock = threading.Lock()
    metrics_diag_build_lock = threading.Lock()
    metrics_build_lock = threading.Lock()
    metrics_realtime_build_lock = threading.Lock()
    subroute_lock_stripes: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))
    overview_base_cache: dict[str, Any] = {"fp": None, "payload": None}
    overview_cache: dict[str, Any] = {"fp": None, "raw": None, "sanitized": None}
    overview_response_cache: dict[str, Any] = {"etag": None, "json_bytes": None, "built_mono": 0.0}
    overview_bg_refreshing: dict[str, bool] = {"active": False}
    analytics_cache: dict[str, Any] = {"fp": None, "raw": None, "sanitized": None, "json_bytes": None, "built_mono": 0.0, "etag": None}
    analytics_bg_refreshing: dict[str, bool] = {"active": False}
    metrics_diag_cache: dict[str, Any] = {"fp": None, "bundle": None}
    metrics_slow_cache: dict[str, Any] = {"fp": None, "body": None, "metric_names": frozenset()}
    metrics_realtime_cache: dict[str, Any] = {"fp": None, "body": None}
    metrics_response_cache: dict[str, Any] = {"fp": None, "body": None}
    subroute_cache: dict[str, tuple[Any, dict[str, Any]]] = {}

    def _get_subroute_lock(route_key: str) -> threading.Lock:
        idx = int.from_bytes(hashlib.blake2b(route_key.encode("utf-8"), digest_size=4).digest(), "big") % len(
            subroute_lock_stripes
        )
        return subroute_lock_stripes[idx]

    def _realtime_v2_stat_sig() -> tuple[tuple[str, int, int, int], ...]:
        if not resolved_data_root.is_dir():
            return ()
        stats: list[tuple[str, int, int, int]] = []
        for rel in _REALTIME_V2_CACHE_PATHS:
            target = resolved_data_root / rel
            try:
                st = target.stat()
                stats.append((rel, st.st_mtime_ns, st.st_size, st.st_ino))
            except OSError:
                stats.append((rel, -1, -1, -1))
        return tuple(stats)

    def _artifact_fingerprint(
        extra_id: int,
        *,
        ttl_seconds: int = 30,
        include_worker_status: bool = True,
        include_ttl_bucket: bool = True,
        include_realtime_v2: bool = False,
    ) -> tuple[Any, ...]:
        dir_exists = resolved_data_root.is_dir()
        stats: list[tuple[Any, ...]] = []
        ws_rel_fp = ARTIFACT_FILES.get("worker_status", "hl_worker_status.json")
        if dir_exists:
            for rel in dict.fromkeys((*ARTIFACT_FILES.values(), *_BATCH_EXTRA_CACHE_PATHS)):
                if (not include_worker_status) and rel == ws_rel_fp:
                    continue
                target = resolved_data_root / rel
                try:
                    st = target.stat()
                    stats.append((rel, st.st_mtime_ns, st.st_size))
                except OSError:
                    stats.append((rel, -1, -1))
            if include_realtime_v2:
                stats.extend(_realtime_v2_stat_sig())
        expose_flag = os.environ.get("HL_EXPOSE_ACCOUNT_ADDRESS", "").strip().lower() in {"1", "true", "yes", "on"}
        bucket = int(time.monotonic() // max(1, int(ttl_seconds))) if include_ttl_bucket else 0
        return (dir_exists, bucket, extra_id, expose_flag, tuple(stats))

    def _freshness_validator(
        fp: tuple[Any, ...],
        *,
        max_age_bucket_s: int = 120,
    ) -> tuple[Any, ...]:
        """Wall-clock freshness signature for time-dependent routes (/overview, /diagnostics/doctor).

        Combines immediate per-artifact SLA transition flags (derived from mtimes already in ``fp[4]``
        against ``ARTIFACT_SLA_MINUTES``) with a bounded wall-clock revalidation bucket so expired SLAs
        invalidate conditional requests immediately and ``age_minutes`` never freezes when the worker stops.
        """
        now_s = time.time()
        mtime_by_rel: dict[str, int] = {}
        if len(fp) >= 5 and isinstance(fp[4], tuple):
            for entry in fp[4]:
                if isinstance(entry, tuple) and len(entry) >= 2:
                    mtime_by_rel[str(entry[0])] = int(entry[1])
        stale_flags = tuple(
            (
                key,
                (mtime_ns < 0)
                or (((now_s - (mtime_ns / 1e9)) / 60.0) > float(ARTIFACT_SLA_MINUTES.get(key, 300))),
            )
            for key, rel in ARTIFACT_FILES.items()
            for mtime_ns in (mtime_by_rel.get(rel, -1),)
        )
        return (int(now_s // max(1, int(max_age_bucket_s))), stale_flags)

    def _weak_etag(route_key: str, fp: tuple[Any, ...], *, extra: Any = None) -> str:
        # Exclude monotonic TTL bucket (fp[1]) so ETag stays genuinely stable across 30s/60s
        # boundaries whenever backing artifact mtimes/sizes have not changed.
        # Time-dependent routes pass ``extra=_freshness_validator(fp)`` to reflect SLA expiry and
        # bounded wall-clock freshness revalidation.
        content_fp = (fp[0], fp[2], fp[3], fp[4]) if len(fp) >= 5 else fp
        raw = f"{resolved_sha}:{route_key}:{content_fp!r}:{extra!r}".encode("utf-8")
        return f'W/"{hashlib.sha256(raw).hexdigest()[:16]}"'

    def _maybe_not_modified(request: Request, response: Response, etag: str) -> Response | None:
        response.headers["ETag"] = etag
        inm = request.headers.get("if-none-match")
        if not inm:
            return None
        cand_norm = etag.removeprefix("W/").strip()
        for part in inm.split(","):
            tok = part.strip()
            if tok == "*" or tok == etag or tok.removeprefix("W/").strip() == cand_norm:
                return Response(
                    status_code=304,
                    headers={"ETag": etag, "Cache-Control": "no-store"},
                )
        return None

    def _build_overview_base_uncached(worker_doc: dict[str, Any] | None) -> dict[str, Any]:
        payload = collect_dashboard_payload(resolved_data_root)
        payload["build_info"] = dict(build_payload)
        payload["worker_status"] = worker_doc
        payload["paper_positions"] = _read_metamodel_positions(resolved_data_root)
        payload["testnet_audit_recent"] = _read_testnet_audit_tail(resolved_data_root, limit=15)
        payload["testnet_risk"] = _read_json(resolved_data_root / "hl_testnet_risk" / "latest.json")
        payload["mm_paper_queue"] = _read_json(resolved_data_root / "hl_mm_paper_queue" / "summary.json")
        payload["boros_paper"] = _read_json(resolved_data_root / "hl_boros_paper" / "state.json")
        payload["micro_alpha_paper"] = _read_json(resolved_data_root / "hl_micro_alpha_paper" / "state.json")
        payload["xsec_alpha_paper"] = _read_json(resolved_data_root / "hl_xsec_alpha_paper" / "state.json")
        payload["xs_funding_shock_paper"] = _read_json(resolved_data_root / "hl_xs_funding_shock_paper" / "state.json")
        payload["xs_session_vol_paper"] = _read_json(resolved_data_root / "hl_xs_session_vol_paper" / "state.json")
        payload["xs_clv_pressure_paper"] = _read_json(resolved_data_root / "hl_xs_clv_pressure_paper" / "state.json")
        payload["xs_funding_vr_paper"] = _read_json(resolved_data_root / "hl_xs_funding_vr_paper" / "state.json")
        payload["listing_short_paper"] = _read_json(resolved_data_root / "hl_listing_short_paper" / "state.json")
        payload["promoted_alpha_pool_paper"] = _read_json(
            resolved_data_root / "hl_promoted_alpha_pool_paper" / "state.json"
        )
        payload["promoted_alpha_pool_summary"] = _read_json(
            resolved_data_root / "hl_promoted_alpha_pool_paper" / "pool_summary.json"
        )
        if payload.get("yield_stack") is None:
            payload["yield_stack"] = _read_json(resolved_data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
        if payload.get("hlp_hedge") is None:
            payload["hlp_hedge"] = _read_json(resolved_data_root / "hl_hlp_hedge" / "snapshot.json")

        # Enrich mm_session & mm_paper_queue with top-level feature_health (silent ML / fee-tier breakdown)
        mm_cal_path = resolved_data_root / "hl_mm_calibration" / "calibration.json"
        mm_cal_doc = payload.get("mm_calibration") if isinstance(payload.get("mm_calibration"), dict) else _read_json(mm_cal_path)
        mm_cal_mtime_ms: int | None = None
        if mm_cal_path.is_file():
            try:
                mm_cal_mtime_ms = int(mm_cal_path.stat().st_mtime * 1000.0)
            except OSError:
                mm_cal_mtime_ms = None
        mm_sess_raw = payload.get("mm_session")
        mm_pq_raw = payload.get("mm_paper_queue")
        mm_same_doc = (
            isinstance(mm_sess_raw, dict)
            and isinstance(mm_pq_raw, dict)
            and mm_sess_raw == mm_pq_raw
        )
        mm_fh: dict[str, Any] | None = None
        if isinstance(mm_sess_raw, dict):
            mm_fh = build_mm_feature_health(
                mm_sess_raw,
                calibration=mm_cal_doc,
                calibration_mtime_ms=mm_cal_mtime_ms,
            )
            payload["mm_session"] = {**mm_sess_raw, "feature_health": mm_fh}
        if isinstance(mm_pq_raw, dict):
            mm_pq_fh = (
                mm_fh
                if (mm_same_doc and mm_fh is not None)
                else build_mm_feature_health(
                    mm_pq_raw,
                    calibration=mm_cal_doc,
                    calibration_mtime_ms=mm_cal_mtime_ms,
                )
            )
            payload["mm_paper_queue"] = {**mm_pq_raw, "feature_health": mm_pq_fh}

        payload["payback"] = build_payback_payload(resolved_data_root, overview=payload)
        return payload

    def _apply_overview_overlay(base_payload: dict[str, Any], worker_doc: dict[str, Any] | None) -> dict[str, Any]:
        payload = dict(base_payload)
        payload["worker_status"] = worker_doc
        payload["artifact_freshness"] = collect_artifact_freshness(resolved_data_root)

        mm_job = next(
            (
                j
                for j in ((worker_doc or {}).get("jobs") or [])
                if isinstance(j, dict) and str(j.get("name") or "") == "metamodel_paper"
            ),
            None,
        )
        paper_doc = payload.get("paper") if isinstance(payload.get("paper"), dict) else None
        mm_disabled = bool(
            (paper_doc is not None and paper_doc.get("disabled") is True)
            or (
                mm_job is not None
                and (mm_job.get("enabled") is False or str(mm_job.get("state") or "").strip().lower() == "disabled")
            )
        )
        if mm_disabled:
            payload["paper_positions"] = []
            if paper_doc is not None:
                payload["paper"] = {
                    **paper_doc,
                    "disabled": True,
                    "active_positions": 0,
                    "positions": {},
                    "nav_guard_triggered": False,
                }

        # Enrich testnet_alo_live & attribution with execution_blockers / concentration_risk diagnostics
        tn_diag_bundle = build_testnet_alo_diagnostics(resolved_data_root, overview=payload)
        tn_diag_public = {
            "idle_reason": tn_diag_bundle.get("idle_reason"),
            "perps_available_margin_usd": tn_diag_bundle.get("perps_available_margin_usd"),
            "spot_usdc_trapped_usd": tn_diag_bundle.get("spot_usdc_trapped_usd"),
            "worst_contributor_coin": tn_diag_bundle.get("worst_contributor_coin"),
            "worst_contributor_share_of_loss_pct": tn_diag_bundle.get("worst_contributor_share_of_loss_pct"),
            "illiquid_fills_gt_100bps_drift_count": tn_diag_bundle.get("illiquid_fills_gt_100bps_drift_count"),
        }
        attr_doc = payload.get("attribution") if isinstance(payload.get("attribution"), dict) else None
        tn_risk_doc = payload.get("testnet_risk") if isinstance(payload.get("testnet_risk"), dict) else None
        if attr_doc is not None or tn_risk_doc is not None or tn_diag_bundle.get("testnet_execution_enabled"):
            payload["testnet_alo_live"] = {
                "enabled": bool(tn_diag_bundle.get("testnet_execution_enabled")),
                "equity_usd": (tn_risk_doc or {}).get("equity_usd") if (tn_risk_doc or {}).get("equity_usd") is not None else (attr_doc or {}).get("equity_usd"),
                "perps_equity_usd": tn_diag_bundle.get("perps_equity_usd"),
                "spot_usdc_usd": (tn_risk_doc or {}).get("available_spot_usdc_usd")
                if (tn_risk_doc or {}).get("available_spot_usdc_usd") is not None
                else (attr_doc or {}).get("spot_usdc_usd"),
                "total_fills": (attr_doc or {}).get("total_fills", 0),
                "net_pnl_usd": (attr_doc or {}).get("net_attributed_pnl_usd"),
                "orders_24h": tn_diag_bundle.get("orders_24h", 0),
                "execution_blockers": tn_diag_bundle.get("execution_blockers") or [],
                "concentration_risk": tn_diag_bundle.get("concentration_risk") or {},
                "diagnostics": tn_diag_public,
            }
            if attr_doc is not None:
                payload["attribution"] = {**attr_doc, "diagnostics": tn_diag_public}
        return payload

    def _build_overview_payload(*, sanitized: bool = False) -> dict[str, Any]:
        full_fp = _artifact_fingerprint(id(collect_dashboard_payload), include_ttl_bucket=False)
        fp = (full_fp, _freshness_validator(full_fp, max_age_bucket_s=120))
        cached_raw: dict[str, Any] | None = None
        with cache_lock:
            if overview_cache["fp"] == fp and overview_cache["raw"] is not None:
                if not sanitized:
                    return overview_cache["raw"]
                if overview_cache["sanitized"] is not None:
                    return overview_cache["sanitized"]
                cached_raw = overview_cache["raw"]
        if cached_raw is not None:
            clean_cached = sanitize_json(cached_raw)
            with cache_lock:
                if overview_cache["fp"] == fp:
                    overview_cache["sanitized"] = clean_cached
            return clean_cached

        with overview_build_lock:
            with cache_lock:
                if overview_cache["fp"] == fp and overview_cache["raw"] is not None:
                    if not sanitized:
                        return overview_cache["raw"]
                    if overview_cache["sanitized"] is not None:
                        return overview_cache["sanitized"]
                    cached_raw = overview_cache["raw"]
            if cached_raw is not None:
                clean_cached = sanitize_json(cached_raw)
                with cache_lock:
                    if overview_cache["fp"] == fp:
                        overview_cache["sanitized"] = clean_cached
                return clean_cached

            worker_doc = _read_json(resolved_data_root / "hl_worker_status.json")
            data_fp = _artifact_fingerprint(
                id(collect_dashboard_payload),
                include_worker_status=False,
                include_ttl_bucket=False,
            )
            base_time_bucket = int(time.time() // 300)
            base_fp = (
                data_fp,
                worker_doc is not None,
                _worker_job_states_signature(worker_doc),
                base_time_bucket,
            )
            base_payload: dict[str, Any] | None = None
            with cache_lock:
                if overview_base_cache["fp"] == base_fp and overview_base_cache["payload"] is not None:
                    base_payload = overview_base_cache["payload"]
            if base_payload is None:
                with overview_base_build_lock:
                    with cache_lock:
                        if overview_base_cache["fp"] == base_fp and overview_base_cache["payload"] is not None:
                            base_payload = overview_base_cache["payload"]
                    if base_payload is None:
                        base_payload = _build_overview_base_uncached(worker_doc)
                        with cache_lock:
                            overview_base_cache["fp"] = base_fp
                            overview_base_cache["payload"] = base_payload

            built = _apply_overview_overlay(base_payload, worker_doc)
            clean = sanitize_json(built) if sanitized else None
            with cache_lock:
                overview_cache["fp"] = fp
                overview_cache["raw"] = built
                overview_cache["sanitized"] = clean
            return clean if sanitized and clean is not None else built

    def _build_analytics_cached(*, sanitized: bool = False) -> dict[str, Any]:
        fp: tuple[Any, ...] = (
            _artifact_fingerprint(
                id(build_desk_analytics_payload),
                ttl_seconds=300,
                include_worker_status=False,
                include_ttl_bucket=False,
            ),
            int(time.time() // 300),
        )
        cached_raw: dict[str, Any] | None = None
        with cache_lock:
            if analytics_cache["fp"] == fp and analytics_cache["raw"] is not None:
                if not sanitized:
                    return analytics_cache["raw"]
                if analytics_cache["sanitized"] is not None:
                    return analytics_cache["sanitized"]
                cached_raw = analytics_cache["raw"]
        if cached_raw is not None:
            clean_cached = sanitize_json(cached_raw)
            json_bytes = json.dumps(clean_cached, allow_nan=False, separators=(",", ":")).encode("utf-8")
            with cache_lock:
                if analytics_cache["fp"] == fp:
                    analytics_cache["sanitized"] = clean_cached
                    analytics_cache["json_bytes"] = json_bytes
                    analytics_cache["built_mono"] = time.monotonic()
            return clean_cached

        with analytics_build_lock:
            with cache_lock:
                if analytics_cache["fp"] == fp and analytics_cache["raw"] is not None:
                    if not sanitized:
                        return analytics_cache["raw"]
                    if analytics_cache["sanitized"] is not None:
                        return analytics_cache["sanitized"]
                    cached_raw = analytics_cache["raw"]
            if cached_raw is not None:
                clean_cached = sanitize_json(cached_raw)
                json_bytes = json.dumps(clean_cached, allow_nan=False, separators=(",", ":")).encode("utf-8")
                with cache_lock:
                    if analytics_cache["fp"] == fp:
                        analytics_cache["sanitized"] = clean_cached
                        analytics_cache["json_bytes"] = json_bytes
                return clean_cached

            built = build_desk_analytics_payload(resolved_data_root)
            clean = sanitize_json(built) if sanitized else None
            json_bytes = (
                json.dumps(clean, allow_nan=False, separators=(",", ":")).encode("utf-8")
                if clean is not None
                else None
            )
            with cache_lock:
                analytics_cache["fp"] = fp
                analytics_cache["raw"] = built
                analytics_cache["sanitized"] = clean
                analytics_cache["json_bytes"] = json_bytes
                if json_bytes is not None:
                    analytics_cache["built_mono"] = time.monotonic()
            return clean if sanitized and clean is not None else built

    @app.get("/metrics")
    @app.get("/api/v1/metrics")
    def prometheus_metrics(request: Request) -> PlainTextResponse:
        expected_token = os.environ.get("HL_METRICS_BEARER_TOKEN", "").strip()
        require_auth = os.environ.get("HL_REQUIRE_METRICS_AUTH", "").strip().lower() in {"1", "true", "yes"}
        if expected_token:
            auth_raw = request.headers.get("authorization", "").strip()
            scheme, _, supplied = auth_raw.partition(" ")
            supplied_b = supplied.strip().encode("utf-8", errors="surrogateescape")
            expected_b = expected_token.encode("utf-8", errors="surrogateescape")
            if scheme.lower() != "bearer" or not hmac.compare_digest(supplied_b, expected_b):
                return PlainTextResponse(
                    content="Unauthorized\n",
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
                )
        elif require_auth:
            return PlainTextResponse(
                content="Metrics authentication not configured\n",
                status_code=403,
                headers={"Cache-Control": "no-store"},
            )
        sanitize_metrics_inputs = not bool(expected_token)
        ov_full_fp = _artifact_fingerprint(id(collect_dashboard_payload), include_ttl_bucket=False)
        overview_fp = (ov_full_fp, _freshness_validator(ov_full_fp, max_age_bucket_s=120))
        analytics_fp = (
            _artifact_fingerprint(
                id(build_desk_analytics_payload),
                ttl_seconds=300,
                include_worker_status=False,
                include_ttl_bucket=False,
            ),
            int(time.time() // 300),
        )
        realtime_stat_sig = _realtime_v2_stat_sig()
        split_ok, render_rt_fn = _supports_split_metrics_render(render_prometheus_metrics)

        def _load_slow_metrics_inputs() -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, int]:
            errs = 0
            try:
                ov_payload = _build_overview_payload(sanitized=sanitize_metrics_inputs)
            except Exception:
                logger.exception("metrics: _build_overview_payload failed; emitting fallback empty overview")
                ov_payload = {}
                errs += 1
            # Analytics-derived gauges are best-effort: a failure there must not turn the whole scrape into a 500
            # (that would also fire HLWorkerDown via absent(hl_worker_up)).
            try:
                an_payload: dict[str, Any] | None = _build_analytics_cached(sanitized=sanitize_metrics_inputs)
            except Exception:
                logger.exception("metrics: build_desk_analytics_payload failed; emitting overview-only metrics")
                an_payload = None
                errs += 1
            try:
                diag_fp = (
                    overview_fp,
                    analytics_fp,
                    sanitize_metrics_inputs,
                    id(build_metrics_diagnostics_bundle),
                )
                diag_bundle: dict[str, Any] | None = None
                if errs == 0:
                    with cache_lock:
                        if metrics_diag_cache["fp"] == diag_fp:
                            diag_bundle = metrics_diag_cache["bundle"]
                if diag_bundle is None:
                    with metrics_diag_build_lock:
                        if errs == 0:
                            with cache_lock:
                                if metrics_diag_cache["fp"] == diag_fp:
                                    diag_bundle = metrics_diag_cache["bundle"]
                        if diag_bundle is None:
                            diag_bundle = build_metrics_diagnostics_bundle(
                                resolved_data_root,
                                overview=ov_payload,
                                analytics=an_payload,
                            )
                            if errs == 0:
                                with cache_lock:
                                    metrics_diag_cache["fp"] = diag_fp
                                    metrics_diag_cache["bundle"] = diag_bundle
            except Exception:
                logger.exception("metrics: build_metrics_diagnostics_bundle failed; omitting extended diagnostics")
                diag_bundle = None
                errs += 1
            return ov_payload, an_payload, diag_bundle, errs

        if split_ok and render_rt_fn is not None:
            slow_metrics_fp = (
                overview_fp,
                analytics_fp,
                sanitize_metrics_inputs,
                id(build_metrics_diagnostics_bundle),
                id(render_prometheus_metrics),
            )
            slow_body: str | None = None
            slow_metric_names: frozenset[str] = frozenset()
            slow_render_errors = 0
            with cache_lock:
                if metrics_slow_cache["fp"] == slow_metrics_fp and metrics_slow_cache["body"] is not None:
                    slow_body = metrics_slow_cache["body"]
                    slow_metric_names = metrics_slow_cache["metric_names"]

            if slow_body is None:
                with metrics_build_lock:
                    with cache_lock:
                        if metrics_slow_cache["fp"] == slow_metrics_fp and metrics_slow_cache["body"] is not None:
                            slow_body = metrics_slow_cache["body"]
                            slow_metric_names = metrics_slow_cache["metric_names"]
                    if slow_body is None:
                        overview_payload, analytics_payload, diagnostics_bundle, slow_render_errors = (
                            _load_slow_metrics_inputs()
                        )
                        try:
                            slow_body = render_prometheus_metrics(
                                overview_payload,
                                analytics=analytics_payload,
                                diagnostics=diagnostics_bundle,
                                v2_architecture=None,
                                data_root=resolved_data_root,
                                include_v2_architecture=False,
                            )
                        except Exception:
                            if analytics_payload is None and diagnostics_bundle is None:
                                raise
                            logger.exception("metrics: analytics-derived rendering failed; emitting overview-only metrics")
                            slow_render_errors += 1
                            slow_body = render_prometheus_metrics(
                                overview_payload,
                                analytics=None,
                                diagnostics=None,
                                v2_architecture=None,
                                data_root=resolved_data_root,
                                include_v2_architecture=False,
                            )
                        slow_metric_names = _extract_prometheus_metric_names(slow_body)
                        if slow_render_errors == 0:
                            with cache_lock:
                                metrics_slow_cache["fp"] = slow_metrics_fp
                                metrics_slow_cache["body"] = slow_body
                                metrics_slow_cache["metric_names"] = slow_metric_names

            http_metrics_snap = api_http_telemetry.snapshot()
            http_metrics_key = (
                http_metrics_snap["requests_total"],
                http_metrics_snap["errors_5xx_total"],
                http_metrics_snap["latency_p95_ms"],
                http_metrics_snap["metrics_latency_p95_ms"],
            )
            realtime_fp = (
                realtime_stat_sig,
                ov_full_fp,
                id(build_v2_architecture_payload),
                id(render_rt_fn),
                http_metrics_key,
            )
            realtime_body: str | None = None
            rt_render_errors = 0
            with cache_lock:
                if metrics_realtime_cache["fp"] == realtime_fp and metrics_realtime_cache["body"] is not None:
                    realtime_body = metrics_realtime_cache["body"]

            if realtime_body is None:
                with metrics_realtime_build_lock:
                    with cache_lock:
                        if metrics_realtime_cache["fp"] == realtime_fp and metrics_realtime_cache["body"] is not None:
                            realtime_body = metrics_realtime_cache["body"]
                    if realtime_body is None:
                        try:
                            v2_arch_payload: dict[str, Any] | None = _cached_subroute(
                                "v2_architecture",
                                lambda: build_v2_architecture_payload(resolved_data_root),
                                include_realtime_v2=True,
                            )
                        except Exception:
                            logger.exception("metrics: build_v2_architecture_payload failed; emitting default v2 gauges")
                            v2_arch_payload = None
                            rt_render_errors += 1
                        try:
                            rt_kwargs: dict[str, Any] = {"data_root": resolved_data_root}
                            if _accepts_kwarg(render_rt_fn, "api_http_metrics"):
                                rt_kwargs["api_http_metrics"] = http_metrics_snap
                            realtime_body = render_rt_fn(v2_arch_payload, **rt_kwargs)
                        except Exception:
                            logger.exception("metrics: render_realtime_v2_metrics failed; omitting realtime v2 gauges")
                            realtime_body = ""
                            rt_render_errors += 1
                        if rt_render_errors == 0:
                            with cache_lock:
                                metrics_realtime_cache["fp"] = realtime_fp
                                metrics_realtime_cache["body"] = realtime_body

            total_render_errors = slow_render_errors + rt_render_errors
            body = _merge_prometheus_blocks(slow_body or "", slow_metric_names, realtime_body or "")
            if body and not body.endswith("\n"):
                body += "\n"
            body += (
                "# HELP hl_metrics_render_errors Analytics sections that failed during this /metrics render\n"
                "# TYPE hl_metrics_render_errors gauge\n"
                f"hl_metrics_render_errors {total_render_errors}\n"
            )
            return PlainTextResponse(
                content=body,
                media_type=PROMETHEUS_CONTENT_TYPE,
                headers={"Cache-Control": "no-store"},
            )

        metrics_fp = (
            overview_fp,
            analytics_fp,
            sanitize_metrics_inputs,
            realtime_stat_sig,
            id(build_metrics_diagnostics_bundle),
            id(build_v2_architecture_payload),
            id(render_prometheus_metrics),
        )
        with cache_lock:
            if metrics_response_cache["fp"] == metrics_fp and metrics_response_cache["body"] is not None:
                return PlainTextResponse(
                    content=metrics_response_cache["body"],
                    media_type=PROMETHEUS_CONTENT_TYPE,
                    headers={"Cache-Control": "no-store"},
                )

        with metrics_build_lock:
            with cache_lock:
                if metrics_response_cache["fp"] == metrics_fp and metrics_response_cache["body"] is not None:
                    return PlainTextResponse(
                        content=metrics_response_cache["body"],
                        media_type=PROMETHEUS_CONTENT_TYPE,
                        headers={"Cache-Control": "no-store"},
                    )

            overview_payload, analytics_payload, diagnostics_bundle, render_errors = _load_slow_metrics_inputs()
            try:
                v2_arch_payload = _cached_subroute(
                    "v2_architecture",
                    lambda: build_v2_architecture_payload(resolved_data_root),
                    include_realtime_v2=True,
                )
            except Exception:
                logger.exception("metrics: build_v2_architecture_payload failed; emitting default v2 gauges")
                v2_arch_payload = None
                render_errors += 1
            try:
                render_kwargs: dict[str, Any] = {
                    "analytics": analytics_payload,
                    "diagnostics": diagnostics_bundle,
                    "v2_architecture": v2_arch_payload,
                    "data_root": resolved_data_root,
                }
                if _has_explicit_param(render_prometheus_metrics, "api_http_metrics"):
                    render_kwargs["api_http_metrics"] = api_http_telemetry.snapshot()
                body = render_prometheus_metrics(overview_payload, **render_kwargs)
            except Exception:
                if analytics_payload is None and diagnostics_bundle is None and v2_arch_payload is None:
                    raise
                logger.exception("metrics: analytics-derived rendering failed; emitting overview-only metrics")
                render_errors += 1
                body = render_prometheus_metrics(
                    overview_payload,
                    analytics=None,
                    diagnostics=None,
                    v2_architecture=None,
                    data_root=resolved_data_root,
                )
            if body and not body.endswith("\n"):
                body += "\n"
            body += (
                "# HELP hl_metrics_render_errors Analytics sections that failed during this /metrics render\n"
                "# TYPE hl_metrics_render_errors gauge\n"
                f"hl_metrics_render_errors {render_errors}\n"
            )
            if render_errors == 0:
                with cache_lock:
                    metrics_response_cache["fp"] = metrics_fp
                    metrics_response_cache["body"] = body
            return PlainTextResponse(
                content=body,
                media_type=PROMETHEUS_CONTENT_TYPE,
                headers={"Cache-Control": "no-store"},
            )

    _OVERVIEW_INTERNAL_HISTORY_KEYS = frozenset(
        {
            "spread_history_by_key",
            "apr_history_by_key",
            "oracle_div_history_by_key",
            "median_oracle_div_bps_by_key",
            "funding_history_by_symbol",
            "ewma_apr_by_key",
            "spread_streaks",
            "gate_hourly_buckets",
        }
    )
    _OVERVIEW_TOP_LEVEL_UNUSED_TICKS = ("hip3_paper_ticks", "spot_perp_paper_ticks")
    _OVERVIEW_MM_SUMMARY_HEAVY_KEYS = frozenset(
        {
            "quote_lifetimes_ms",
            "tkan_inference_latencies_us",
            "pending_60s_markouts",
            "tkan_state",
            "model_challengers",
        }
    )
    _OVERVIEW_PAPER_STATE_KEYS = (
        "cex_dex_paper",
        "cross_dex_paper",
        "hip3_paper",
        "spot_perp_paper",
        "stat_arb_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "listing_short_paper",
        "promoted_alpha_pool_paper",
    )

    def _strip_overview_internal_bloat(doc: dict[str, Any]) -> dict[str, Any]:
        """Drop high-volume engine-internal ring buffers from HTTP /overview responses.

        Disk state files (read directly by ``/api/v1/positions/spread-history`` and ``/api/v1/hip3``)
        and internal diagnostics/payback builders are unaffected.
        """
        out = {k: v for k, v in doc.items() if k not in _OVERVIEW_TOP_LEVEL_UNUSED_TICKS}
        for key in _OVERVIEW_PAPER_STATE_KEYS:
            val = out.get(key)
            if not isinstance(val, dict):
                continue
            trimmed = {k: v for k, v in val.items() if k not in _OVERVIEW_INTERNAL_HISTORY_KEYS}
            pos_map = trimmed.get("positions")
            if isinstance(pos_map, dict) and pos_map:
                clean_pos: dict[str, Any] = {}
                changed = False
                for p_key, p_val in pos_map.items():
                    if isinstance(p_val, dict) and "timeline_snapshots" in p_val:
                        clean_pos[p_key] = {pk: pv for pk, pv in p_val.items() if pk != "timeline_snapshots"}
                        changed = True
                    else:
                        clean_pos[p_key] = p_val
                if changed:
                    trimmed["positions"] = clean_pos
            out[key] = trimmed
        for mm_key in ("mm_session", "mm_paper_queue"):
            mm_val = out.get(mm_key)
            if not isinstance(mm_val, dict):
                continue
            sums = mm_val.get("summaries")
            if isinstance(sums, dict) and sums:
                clean_sums = {
                    c_k: (
                        {sk: sv for sk, sv in c_v.items() if sk not in _OVERVIEW_MM_SUMMARY_HEAVY_KEYS}
                        if isinstance(c_v, dict)
                        else c_v
                    )
                    for c_k, c_v in sums.items()
                }
                out[mm_key] = {**mm_val, "summaries": clean_sums}
        return out

    def _build_overview_response_bytes(ov_etag: str) -> bytes:
        with overview_response_build_lock:
            with cache_lock:
                if overview_response_cache["etag"] == ov_etag and overview_response_cache["json_bytes"] is not None:
                    return overview_response_cache["json_bytes"]
            full = _build_overview_payload(sanitized=True)
            doc_flags = _cached_subroute(
                "doctor:24h:",
                lambda: build_doctor_diagnostics_payload(
                    resolved_data_root,
                    window="24h",
                    build_sha=resolved_sha,
                    built_at=resolved_built_at,
                    epoch_id=None,
                    overview=full,
                    analytics=_build_analytics_cached(sanitized=True),
                ),
                include_freshness=True,
            )
            health_flags = {
                "overall_status": (doc_flags or {}).get("overall_status", "OK"),
                "summary": (doc_flags or {}).get("summary", {"total_checks": 0, "ok": 0, "warn": 0, "crit": 0}),
                "invariants_summary": (doc_flags or {}).get("invariants_summary") or {},
                "active_alerts": [
                    {"check_id": c["check_id"], "status": c["status"], "summary": c["summary"]}
                    for c in ((doc_flags or {}).get("checks") or [])
                    if isinstance(c, dict) and c.get("status") != "OK"
                ],
            }
            active_anomalies = list((doc_flags or {}).get("active_anomalies") or [])
            combined = {
                **_strip_overview_internal_bloat(full),
                "system_health_flags": health_flags,
                "active_anomalies": active_anomalies,
            }
            serialized = json.dumps(combined, allow_nan=False, separators=(",", ":")).encode("utf-8")
            with cache_lock:
                overview_response_cache["etag"] = ov_etag
                overview_response_cache["json_bytes"] = serialized
                overview_response_cache["built_mono"] = time.monotonic()
            return serialized

    def _trigger_overview_bg_refresh(target_etag: str) -> None:
        with cache_lock:
            if overview_bg_refreshing["active"]:
                return
            overview_bg_refreshing["active"] = True

        def _worker() -> None:
            try:
                _build_overview_response_bytes(target_etag)
            except Exception:
                logger.debug("background overview refresh failed", exc_info=True)
            finally:
                with cache_lock:
                    overview_bg_refreshing["active"] = False

        threading.Thread(target=_worker, name="hl-api-ov-swr", daemon=True).start()

    @app.get("/api/v1/overview")
    def overview(request: Request, response: Response, include: str | None = None) -> Any:
        _no_store(response)
        inc_raw = str(include or "").strip().lower()
        ov_fp = _artifact_fingerprint(id(collect_dashboard_payload), ttl_seconds=30, include_ttl_bucket=False)
        ov_etag = _weak_etag(
            f"overview:{inc_raw or 'all'}",
            ov_fp,
            extra=_freshness_validator(ov_fp, max_age_bucket_s=120),
        )
        not_mod = _maybe_not_modified(request, response, ov_etag)
        if not_mod is not None:
            return not_mod
        if not inc_raw or inc_raw == "all":
            with cache_lock:
                cached_etag = overview_response_cache["etag"]
                cached_bytes = overview_response_cache["json_bytes"]
                cached_age_s = time.monotonic() - float(overview_response_cache["built_mono"] or 0.0)
            if cached_etag == ov_etag and cached_bytes is not None:
                return Response(
                    content=cached_bytes,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store", "ETag": ov_etag},
                )
            # In server mode (should_warmup=True), serve a recent snapshot immediately (SWR)
            # and refresh asynchronously so worker heartbeats never stall browser initial load.
            if should_warmup and cached_bytes is not None and cached_etag and cached_age_s <= 120.0:
                _trigger_overview_bg_refresh(ov_etag)
                swr_not_mod = _maybe_not_modified(request, response, str(cached_etag))
                if swr_not_mod is not None:
                    return swr_not_mod
                return Response(
                    content=cached_bytes,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store", "ETag": str(cached_etag)},
                )
            serialized = _build_overview_response_bytes(ov_etag)
            return Response(
                content=serialized,
                media_type="application/json",
                headers={"Cache-Control": "no-store", "ETag": ov_etag},
            )
        full = _build_overview_payload(sanitized=True)
        doc_flags = _cached_subroute(
            "doctor:24h:",
            lambda: build_doctor_diagnostics_payload(
                resolved_data_root,
                window="24h",
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=None,
                overview=full,
                analytics=_build_analytics_cached(sanitized=True),
            ),
            include_freshness=True,
        )
        health_flags = {
            "overall_status": (doc_flags or {}).get("overall_status", "OK"),
            "summary": (doc_flags or {}).get("summary", {"total_checks": 0, "ok": 0, "warn": 0, "crit": 0}),
            "invariants_summary": (doc_flags or {}).get("invariants_summary") or {},
            "active_alerts": [
                {"check_id": c["check_id"], "status": c["status"], "summary": c["summary"]}
                for c in ((doc_flags or {}).get("checks") or [])
                if isinstance(c, dict) and c.get("status") != "OK"
            ],
        }
        active_anomalies = list((doc_flags or {}).get("active_anomalies") or [])
        slim_full = _strip_overview_internal_bloat(full)
        requested = {part.strip() for part in inc_raw.split(",") if part.strip()}
        filtered: dict[str, Any] = {
            "build_info": slim_full.get("build_info"),
            "system_health_flags": health_flags,
        }
        if "summary" in requested:
            for k in (
                "generated_at_utc",
                "autopilot",
                "hlp_metrics",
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
                "listing_short_paper",
                "promoted_alpha_pool_paper",
                "promoted_alpha_pool_summary",
                "paper",
            ):
                if k in slim_full:
                    filtered[k] = slim_full[k]
        if "anomalies" in requested:
            filtered["active_anomalies"] = active_anomalies
            for k in ("circuit_breaker", "reconciliation", "testnet_risk", "testnet_alo_live"):
                if k in slim_full:
                    filtered[k] = slim_full[k]
        if "scheduler" in requested:
            for k in ("worker_status", "artifact_freshness"):
                if k in slim_full:
                    filtered[k] = slim_full[k]
        if "payback" in requested and "payback" in slim_full:
            filtered["payback"] = slim_full["payback"]
        for extra_k in requested - {"summary", "anomalies", "scheduler", "payback"}:
            if extra_k in slim_full:
                filtered[extra_k] = slim_full[extra_k]
        return filtered

    def _cached_subroute(
        route_key: str,
        builder: Any,
        *,
        include_freshness: bool = False,
        freshness_bucket_s: int = 120,
        ttl_seconds: int = 120,
        include_realtime_v2: bool = False,
    ) -> Any:
        base_fp = _artifact_fingerprint(
            hash(route_key),
            include_ttl_bucket=False,
            include_realtime_v2=include_realtime_v2,
        )
        fp: tuple[Any, ...] = (
            (base_fp, _freshness_validator(base_fp, max_age_bucket_s=freshness_bucket_s))
            if include_freshness
            else (base_fp, int(time.time() // max(1, int(ttl_seconds))))
        )
        with cache_lock:
            hit = subroute_cache.get(route_key)
            if hit is not None and hit[0] == fp:
                return hit[1]
        sub_lock = _get_subroute_lock(route_key)
        with sub_lock:
            with cache_lock:
                hit = subroute_cache.get(route_key)
                if hit is not None and hit[0] == fp:
                    return hit[1]
            raw_built = builder()
            if raw_built is None:
                return None
            built = sanitize_json(raw_built)
            with cache_lock:
                if len(subroute_cache) >= 128:
                    subroute_cache.clear()
                subroute_cache[route_key] = (fp, built)
            return built

    @app.get("/api/v1/v2/architecture")
    def v2_architecture(response: Response) -> dict[str, Any]:
        _no_store(response)
        return _cached_subroute(
            "v2_architecture",
            lambda: build_v2_architecture_payload(resolved_data_root),
            include_realtime_v2=True,
        )

    @app.get("/api/v1/metamodel/positions")
    def metamodel_positions(response: Response) -> dict[str, Any]:
        _no_store(response)

        def _build() -> dict[str, Any]:
            positions = _read_metamodel_positions(resolved_data_root)
            return {"count": len(positions), "positions": positions}

        return _cached_subroute("metamodel_positions", _build)

    @app.get("/api/v1/hip3/persistence")
    def hip3_persistence(response: Response) -> dict[str, Any]:
        _no_store(response)
        return _cached_subroute(
            "hip3_persistence",
            lambda: {
                "frontier_history": _read_json(resolved_data_root / "hl_frontier_history" / "latest_summary.json"),
                "hip3": _read_json(resolved_data_root / "hl_hip3_arb" / "snapshot.json"),
                "hip3_paper": _read_json(resolved_data_root / "hl_hip3_paper" / "state.json"),
                "hip3_paper_ticks": _read_parquet_tail(
                    resolved_data_root / "hl_hip3_paper" / "ticks.parquet", limit=100
                ),
                "boros": _read_json(resolved_data_root / "hl_boros" / "snapshot.json"),
                "yield_stack": _read_json(resolved_data_root / "hl_hyperevm_yield_stack" / "snapshot.json"),
                "history_tail": _read_parquet_tail(
                    resolved_data_root / "hl_frontier_history" / "hip3_history.parquet", limit=100
                ),
            },
        )

    @app.get("/api/v1/spot-perp")
    def spot_perp(response: Response) -> dict[str, Any]:
        _no_store(response)

        def _build() -> dict[str, Any]:
            scan = _read_json(resolved_data_root / "hl_spot_perp_paper" / "snapshot.json") or _read_json(
                resolved_data_root / "hl_spot_perp_arb" / "snapshot.json"
            )
            return {
                "state": _read_json(resolved_data_root / "hl_spot_perp_paper" / "state.json"),
                "scan": scan,
                "ticks": _read_parquet_tail(resolved_data_root / "hl_spot_perp_paper" / "ticks.parquet", limit=200),
                "trades": _read_parquet_tail(resolved_data_root / "hl_spot_perp_paper" / "trades.parquet", limit=100),
            }

        return _cached_subroute("spot_perp", _build)

    @app.get("/api/v1/autopilot")
    def autopilot(response: Response) -> dict[str, Any]:
        _no_store(response)
        return _cached_subroute(
            "autopilot",
            lambda: {
                "state": normalize_autopilot_state(
                    _read_json(resolved_data_root / "hl_autopilot" / "state.json"),
                    ticks_path=resolved_data_root / "hl_autopilot" / "ticks.parquet",
                ),
                "ticks": _read_parquet_tail(resolved_data_root / "hl_autopilot" / "ticks.parquet", limit=200),
                "rebalances": _read_parquet_tail(resolved_data_root / "hl_autopilot" / "rebalances.parquet", limit=100),
            },
        )

    @app.get("/api/v1/analytics")
    def analytics_risk(
        request: Request,
        response: Response,
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> Any:
        _no_store(response)
        w_clean = _validate_window(window, default="itd")
        e_clean = _validate_epoch_id(epoch_id)
        use_base_an = (w_clean == "itd") and (e_clean is None)
        has_deploy_epoch = (resolved_data_root / "deploy_epoch.json").is_file()
        an_etag = _weak_etag(
            f"analytics:{w_clean}:{e_clean or ''}",
            _artifact_fingerprint(
                id(build_desk_analytics_payload),
                ttl_seconds=300 if use_base_an else 30,
                include_worker_status=(w_clean == "since_deploy") and (not has_deploy_epoch),
                include_ttl_bucket=False,
            ),
            extra=int(time.time() // (300 if use_base_an else 120)),
        )
        not_mod = _maybe_not_modified(request, response, an_etag)
        if not_mod is not None:
            return not_mod
        if use_base_an:
            if should_warmup:
                with cache_lock:
                    cached_an_bytes = analytics_cache.get("json_bytes")
                    cached_an_etag = analytics_cache.get("etag")
                    cached_an_age = time.monotonic() - float(analytics_cache.get("built_mono") or 0.0)
                if cached_an_bytes is not None and cached_an_etag == an_etag:
                    return Response(
                        content=cached_an_bytes,
                        media_type="application/json",
                        headers={"Cache-Control": "no-store", "ETag": an_etag},
                    )
                if cached_an_bytes is not None and cached_an_etag and cached_an_age <= 600.0:
                    with cache_lock:
                        should_spawn = not analytics_bg_refreshing["active"]
                        if should_spawn:
                            analytics_bg_refreshing["active"] = True
                    if should_spawn:
                        def _refresh_an(target_etag: str = an_etag) -> None:
                            try:
                                _build_analytics_cached(sanitized=True)
                                with cache_lock:
                                    analytics_cache["etag"] = target_etag
                            except Exception:
                                logger.debug("background analytics refresh failed", exc_info=True)
                            finally:
                                with cache_lock:
                                    analytics_bg_refreshing["active"] = False

                        threading.Thread(target=_refresh_an, name="hl-api-an-swr", daemon=True).start()
                    swr_an_not_mod = _maybe_not_modified(request, response, str(cached_an_etag))
                    if swr_an_not_mod is not None:
                        return swr_an_not_mod
                    return Response(
                        content=cached_an_bytes,
                        media_type="application/json",
                        headers={"Cache-Control": "no-store", "ETag": str(cached_an_etag)},
                    )
            base_an = _build_analytics_cached(sanitized=True)
            with cache_lock:
                cached_bytes = analytics_cache.get("json_bytes")
                if cached_bytes is not None:
                    analytics_cache["etag"] = an_etag
            if cached_bytes is not None:
                return Response(
                    content=cached_bytes,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store", "ETag": an_etag},
                )
            return base_an
        return _cached_subroute(
            f"analytics:{w_clean}:{e_clean or ''}",
            lambda: build_desk_analytics_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            ),
        )

    @app.get("/api/v1/payback")
    def payback_telemetry(response: Response) -> dict[str, Any]:
        _no_store(response)
        ov = _build_overview_payload(sanitized=True)
        pb = ov.get("payback") if isinstance(ov, dict) else None
        if isinstance(pb, dict):
            return pb
        return _cached_subroute("payback", lambda: build_payback_payload(resolved_data_root))

    @app.get("/api/v1/events/latest")
    def events_latest(response: Response) -> dict[str, Any]:
        _no_store(response)
        def _load_events() -> dict[str, Any]:
            evm = _read_json(resolved_data_root / "hl_hyperevm_defi" / "snapshot.json")
            if isinstance(evm, dict) and not evm.get("observed_at_utc") and evm.get("observed_at_ms"):
                evm = {
                    **evm,
                    "observed_at_utc": datetime.fromtimestamp(
                        int(evm["observed_at_ms"]) / 1000.0, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC"),
                }
            return {
                "onchain_events": _read_json(resolved_data_root / "hl_onchain_events" / "latest_snapshot.json"),
                "hyperevm": evm,
            }
        return _cached_subroute("events_latest", _load_events)

    @app.get("/api/v1/attribution")
    def attribution(response: Response) -> dict[str, Any]:
        _no_store(response)

        def _build_attr() -> dict[str, Any]:
            attr_doc = _read_json(resolved_data_root / "hl_testnet_attribution" / "attribution.json")
            tn_risk = _read_json(resolved_data_root / "hl_testnet_risk" / "latest.json")
            mm_sess = _read_json(resolved_data_root / "hl_mm_testnet" / "summary.json") or _read_json(
                resolved_data_root / "hl_mm_paper_queue" / "summary.json"
            )
            cal_path = resolved_data_root / "hl_mm_calibration" / "calibration.json"
            mm_cal = _read_json(cal_path)
            cal_mtime_ms: int | None = None
            if cal_path.is_file():
                try:
                    cal_mtime_ms = int(cal_path.stat().st_mtime * 1000.0)
                except OSError:
                    cal_mtime_ms = None
            if isinstance(mm_sess, dict):
                mm_sess = {
                    **mm_sess,
                    "feature_health": build_mm_feature_health(
                        mm_sess,
                        calibration=mm_cal,
                        calibration_mtime_ms=cal_mtime_ms,
                    ),
                }
            tn_diag = build_testnet_alo_diagnostics(
                resolved_data_root,
                overview={"attribution": attr_doc, "testnet_risk": tn_risk},
            )
            if isinstance(attr_doc, dict):
                attr_doc = {
                    **attr_doc,
                    "diagnostics": {
                        "idle_reason": tn_diag.get("idle_reason"),
                        "perps_available_margin_usd": tn_diag.get("perps_available_margin_usd"),
                        "spot_usdc_trapped_usd": tn_diag.get("spot_usdc_trapped_usd"),
                        "worst_contributor_coin": tn_diag.get("worst_contributor_coin"),
                        "worst_contributor_share_of_loss_pct": tn_diag.get("worst_contributor_share_of_loss_pct"),
                        "illiquid_fills_gt_100bps_drift_count": tn_diag.get("illiquid_fills_gt_100bps_drift_count"),
                    },
                }
            return {
                "attribution": attr_doc,
                "testnet_audit_recent": _read_testnet_audit_tail(resolved_data_root, limit=15),
                "testnet_risk": tn_risk,
                "mm_session": mm_sess,
                "mm_calibration": mm_cal,
            }

        return _cached_subroute("attribution", _build_attr)

    @app.get("/api/v1/scheduler/status")
    def scheduler_status(response: Response) -> dict[str, Any]:
        _no_store(response)

        def _build_sched() -> dict[str, Any]:
            freshness = collect_artifact_freshness(resolved_data_root)
            ws = _read_json(resolved_data_root / "hl_worker_status.json")
            if isinstance(ws, dict) and isinstance(ws.get("jobs"), list):
                ws = dict(ws)
                enriched_jobs: list[Any] = []
                for job in ws["jobs"]:
                    if isinstance(job, dict):
                        j_name = str(job.get("name") or "")
                        phase_sla = compute_job_phase_sla(job, freshness=freshness)
                        enriched_jobs.append(
                            {
                                **job,
                                "strategy_id": canonical_strategy_id(j_name),
                                "mode": strategy_mode(j_name),
                                **phase_sla,
                            }
                        )
                    else:
                        enriched_jobs.append(job)
                ws["jobs"] = enriched_jobs
            return {
                "build_info": dict(build_payload),
                "worker_status": ws,
                "artifact_freshness": freshness,
            }

        return _cached_subroute("scheduler_status", _build_sched, include_freshness=True, freshness_bucket_s=30)

    @app.get("/api/v1/trades/{trade_id:path}/timeline", response_model=TradeTimelineResponse)
    def trade_timeline(trade_id: str, response: Response) -> dict[str, Any]:
        _no_store(response)
        tid = str(trade_id or "").strip()
        if not tid or len(tid) > 200 or ".." in tid:
            raise HTTPException(status_code=400, detail="Invalid trade_id")
        payload = _cached_subroute(
            f"trade_timeline:{tid}",
            lambda: build_trade_timeline_payload(resolved_data_root, tid),
        )
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Trade timeline not found: {tid}")
        return payload

    _SPREAD_SYMBOL_RE = re.compile(r"^[A-Za-z0-9_:./ ()%+\-]{1,80}$")

    @app.get("/api/v1/positions/spread-history")
    def position_spread_history(response: Response, strategy_id: str, symbol: str) -> dict[str, Any]:
        _no_store(response)
        sid = str(strategy_id or "").strip()
        sym = str(symbol or "").strip()
        if sid not in _SPREAD_STRATEGY_FILES:
            raise HTTPException(status_code=404, detail="Unknown strategy_id")
        if not _SPREAD_SYMBOL_RE.match(sym) or ".." in sym:
            raise HTTPException(status_code=422, detail="Invalid symbol parameter")
        try:
            payload = build_position_spread_payload(resolved_data_root, sid, sym)
        except Exception as exc:
            logger.warning("position_spread_history failed (%s): %s", sid, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Spread history temporarily unavailable") from exc
        if payload is None:
            raise HTTPException(status_code=404, detail="Open position not found")
        return _sanitize_json_inner(payload, expose_addr=False)

    _SCANNER_BASE_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,32}$")
    _SCANNER_LEG_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,16}:?[A-Za-z0-9_.\-]{1,32}$")

    @app.get("/api/v1/scanner/pair-history")
    def scanner_pair_history(
        response: Response,
        kind: str,
        base: str,
        short: str | None = None,
        long: str | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        _no_store(response)
        k = str(kind or "").strip()
        b = str(base or "").strip()
        if k not in {"hip3", "spot_perp"}:
            raise HTTPException(status_code=422, detail="kind must be hip3 or spot_perp")
        if not _SCANNER_BASE_RE.match(b):
            raise HTTPException(status_code=422, detail="Invalid base parameter")
        legs = [str(x).strip() for x in (short, long) if x is not None]
        if len(legs) == 1 or any(not _SCANNER_LEG_RE.match(x) for x in legs):
            raise HTTPException(status_code=422, detail="short and long must be given together as builder:SYMBOL")
        src = str(source or "").strip() or None
        if src not in {None, "persistence", "live"}:
            raise HTTPException(status_code=422, detail="source must be persistence or live")
        try:
            # Legs only select among pairs present in the scanner's own artifacts; they never reach the network
            # unless such a pair exists.
            payload = build_scanner_pair_payload(
                resolved_data_root, k, b, short=legs[0] if legs else None, long=legs[1] if legs else None, source=src
            )
        except Exception as exc:
            logger.warning("scanner_pair_history failed (%s): %s", k, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Scanner history temporarily unavailable") from exc
        if payload is None:
            raise HTTPException(status_code=404, detail="Scanner row not found")
        return _sanitize_json_inner(payload, expose_addr=False)

    @app.get("/api/v1/trades")
    def trades_journal(
        response: Response,
        strategy: str | None = None,
        status: str = "closed",
        limit: int = Query(default=100, ge=1),
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> dict[str, Any]:
        _no_store(response)
        w_clean = _validate_window(window, default="itd")
        e_clean = _validate_epoch_id(epoch_id)
        norm_status = _normalize_trades_status(status)
        s_arg, s_key = _normalize_trades_strategy(strategy)
        eff_limit = min(int(limit), 1000)
        key = f"trades:{s_key}:{norm_status}:{eff_limit}:{w_clean}:{e_clean or ''}"
        return _cached_subroute(
            key,
            lambda: build_trades_payload(
                resolved_data_root,
                strategy=s_arg,
                status=norm_status,
                limit=eff_limit,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            ),
        )

    @app.get("/api/v1/diagnostics/gates")
    def diagnostics_gates(
        response: Response,
        window: str = "24h",
        limit: int = Query(default=10, ge=1),
        epoch_id: str | None = None,
    ) -> dict[str, Any]:
        _no_store(response)
        w_clean = _validate_window(window, default="24h")
        e_clean = _validate_epoch_id(epoch_id)
        eff_limit = min(int(limit), 100)
        key = f"gates:{w_clean}:{eff_limit}:{e_clean or ''}"
        return _cached_subroute(
            key,
            lambda: build_gates_diagnostics_payload(
                resolved_data_root,
                window=w_clean,
                limit=eff_limit,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            ),
        )

    @app.get("/api/v1/autopilot/attribution")
    def autopilot_attribution(
        request: Request,
        response: Response,
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> Any:
        _no_store(response)
        w_clean = _validate_window(window, default="itd")
        e_clean = _validate_epoch_id(epoch_id)
        attr_etag = _weak_etag(
            f"autopilot_attribution:{w_clean}:{e_clean or ''}",
            _artifact_fingerprint(
                id(build_autopilot_attribution_payload),
                ttl_seconds=60,
                include_worker_status=False,
            ),
        )
        not_mod = _maybe_not_modified(request, response, attr_etag)
        if not_mod is not None:
            return not_mod

        def _build() -> dict[str, Any]:
            ov = _build_overview_payload(sanitized=True)
            an = _build_analytics_cached(sanitized=True)
            return build_autopilot_attribution_payload(
                resolved_data_root,
                overview=ov,
                analytics=an,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            )

        return _cached_subroute(f"autopilot_attribution:{w_clean}:{e_clean or ''}", _build)

    @app.get("/api/v1/diagnostics/doctor", response_model=DoctorDiagnosticsResponse)
    def diagnostics_doctor(
        request: Request,
        response: Response,
        window: str = "24h",
        epoch_id: str | None = None,
    ) -> Any:
        _no_store(response)
        w_clean = _validate_window(window, default="24h")
        e_clean = _validate_epoch_id(epoch_id)
        doc_fp = _artifact_fingerprint(id(build_doctor_diagnostics_payload), ttl_seconds=30)
        doc_etag = _weak_etag(
            f"doctor:{w_clean}:{e_clean or ''}",
            doc_fp,
            extra=_freshness_validator(doc_fp, max_age_bucket_s=120),
        )
        not_mod = _maybe_not_modified(request, response, doc_etag)
        if not_mod is not None:
            return not_mod

        def _build() -> dict[str, Any]:
            ov = _build_overview_payload(sanitized=True)
            an = _build_analytics_cached(sanitized=True)
            return build_doctor_diagnostics_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
                overview=ov,
                analytics=an,
            )

        return _cached_subroute(
            f"doctor:{w_clean}:{e_clean or ''}",
            _build,
            include_freshness=True,
        )

    @app.get("/api/v1/live/reconciliation-bridge", response_model=ReconciliationBridgeResponse)
    def live_reconciliation_bridge(
        response: Response,
        window: str = "7d",
        epoch_id: str | None = None,
    ) -> dict[str, Any]:
        _no_store(response)
        w_clean = _validate_window(window, default="7d")
        e_clean = _validate_epoch_id(epoch_id)
        return _cached_subroute(
            f"recon_bridge:{w_clean}:{e_clean or ''}",
            lambda: build_live_reconciliation_bridge_payload(
                resolved_data_root,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_clean,
            ),
        )

    @app.get("/api/v1/mm/diagnostics", response_model=MmDiagnosticsResponse)
    def mm_diagnostics(response: Response) -> dict[str, Any]:
        _no_store(response)
        return _cached_subroute(
            "mm_diagnostics",
            lambda: build_mm_diagnostics_payload(resolved_data_root),
        )

    @app.get("/api/v1/risk/stress")
    def risk_stress(response: Response) -> dict[str, Any]:
        _no_store(response)

        def _build() -> dict[str, Any]:
            ov = _build_overview_payload(sanitized=True)
            an = _build_analytics_cached(sanitized=True)
            return build_risk_stress_payload(resolved_data_root, overview=ov, analytics=an)

        return _cached_subroute("risk_stress", _build)

    @app.get("/api/v1/strategies/{strategy_id}")
    def strategy_detail(strategy_id: str, response: Response) -> dict[str, Any]:
        from hl_quant.hl_strategy_updates import (
            STRATEGY_ID_ALIASES,
            STRATEGY_MANDATES,
            build_strategy_detail_payload,
        )

        _no_store(response)
        if len(strategy_id) > 64:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        resolved_id = _resolve_strategy_route_id(strategy_id, STRATEGY_ID_ALIASES)
        if resolved_id not in STRATEGY_NAMES and resolved_id not in STRATEGY_MANDATES:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        payload = _cached_subroute(
            f"strategy_detail:{resolved_id}",
            lambda: build_strategy_detail_payload(resolved_data_root, resolved_id),
        )
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        return payload

    @app.get("/api/v1/strategies/{strategy_id}/export.csv")
    def strategy_export_csv(strategy_id: str) -> Response:
        from hl_quant.hl_strategy_updates import (
            STRATEGY_ID_ALIASES,
            STRATEGY_MANDATES,
            render_strategy_csv,
        )

        if len(strategy_id) > 64:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        resolved_id = _resolve_strategy_route_id(strategy_id, STRATEGY_ID_ALIASES)
        if resolved_id not in STRATEGY_NAMES and resolved_id not in STRATEGY_MANDATES:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        csv_res = _cached_subroute(
            f"strategy_csv:{resolved_id}",
            lambda: render_strategy_csv(resolved_data_root, resolved_id),
        )
        if csv_res is None:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        safe_fname = re.sub(r"[^A-Za-z0-9_.-]", "_", resolved_id)
        return Response(
            content=str(csv_res),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_fname}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/v1/updates")
    def strategy_updates(
        response: Response,
        strategy_id: str | None = None,
        limit: int = Query(default=50, ge=1),
    ) -> dict[str, Any]:
        from hl_quant.hl_strategy_updates import (
            STRATEGY_ID_ALIASES,
            STRATEGY_MANDATES,
            build_strategy_updates_feed,
        )

        _no_store(response)
        eff_lim = min(int(limit), 200)
        raw_sid = (strategy_id or "").strip()[:64] or None
        if raw_sid is not None:
            resolved_sid = _resolve_strategy_route_id(raw_sid, STRATEGY_ID_ALIASES)
            eff_sid = resolved_sid if (resolved_sid in STRATEGY_NAMES or resolved_sid in STRATEGY_MANDATES) else "__unknown__"
        else:
            eff_sid = None
        return _cached_subroute(
            f"updates:{eff_sid or 'all'}:{eff_lim}",
            lambda: {"updates": build_strategy_updates_feed(resolved_data_root, strategy_id=eff_sid, limit=eff_lim)},
        )

    @app.get("/api/v1/activity")
    def activity_log(response: Response, limit: int = Query(default=500, ge=1)) -> dict[str, Any]:
        """Unified chronological feed of every recorded system action (Live Desk "Activity Log")."""
        from hl_quant.hl_activity_log import MAX_LIMIT, build_activity_log_payload

        _no_store(response)
        eff_lim = min(int(limit), MAX_LIMIT)
        expose_addr = os.environ.get("HL_EXPOSE_ACCOUNT_ADDRESS", "").strip().lower() in {"1", "true", "yes", "on"}

        def _build_activity() -> dict[str, Any]:
            payload = build_activity_log_payload(
                resolved_data_root,
                tail_fn=lambda path, n: _tail_jsonl_lines(path, max_lines=n),
                limit=eff_lim,
                build_info=dict(build_payload),
            )
            # Titles/details may quote raw exchange or job errors: apply the same error-text redaction
            # (bot tokens, 64-hex keys, EVM addresses) that ``sanitize_json`` applies to error keys.
            for ev in payload["events"]:
                for key in ("title_en", "title_ru", "detail_en", "detail_ru"):
                    if isinstance(ev.get(key), str):
                        ev[key] = _redact_error_text(ev[key], expose_addr=expose_addr)
            return payload

        return _cached_subroute(f"activity:{eff_lim}", _build_activity)

    @app.get("/api/v1/auth/nonce")
    def auth_nonce(request: Request, response: Response, chain_id: int = Query(default=1, ge=1)) -> dict[str, Any]:
        _no_store(response)
        host, origin_uri, _ = _request_origin_context(request)
        return siwe_auth.issue_nonce(domain=host, uri=origin_uri, chain_id=chain_id)

    @app.post("/api/v1/auth/verify")
    def auth_verify(body: SiweVerifyBody, request: Request, response: Response) -> dict[str, Any]:
        _no_store(response)
        host, _, is_https = _request_origin_context(request)
        _enforce_same_origin(request, host, allowed_cors_set)
        try:
            claims, token, max_age_s = siwe_auth.verify_siwe_and_mint_session(
                address=body.address,
                message=body.message,
                signature=body.signature,
                expected_domain=host,
            )
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=max_age_s,
            path="/api/v1",
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        return {
            "authenticated": True,
            "address": claims.address,
            "is_admin": claims.is_admin,
            "admin_lock_enabled": claims.admin_lock_enabled,
            "expires_at_utc": datetime.fromtimestamp(claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "available_accounts": list_authorized_accounts(claims, resolved_data_root),
        }

    @app.get("/api/v1/auth/session")
    def auth_session(request: Request, response: Response) -> dict[str, Any]:
        _no_store(response)
        token = request.cookies.get(SESSION_COOKIE_NAME)
        claims = siwe_auth.verify_session_token(token)
        admin_lock = bool(get_admin_wallets())
        if claims is None:
            return {
                "authenticated": False,
                "address": None,
                "is_admin": False,
                "admin_lock_enabled": admin_lock,
                "expires_at_utc": None,
                "available_accounts": [],
            }
        return {
            "authenticated": True,
            "address": claims.address,
            "is_admin": claims.is_admin,
            "admin_lock_enabled": claims.admin_lock_enabled,
            "expires_at_utc": datetime.fromtimestamp(claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "available_accounts": list_authorized_accounts(claims, resolved_data_root),
        }

    def _resolve_read_auth_claims(request: Request) -> SessionClaims | None:
        cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
        claims = siwe_auth.verify_session_token(cookie_tok)
        if claims is not None:
            return claims
        bearer_tok = extract_bearer_token(request.headers.get("authorization"))
        api_claims = siwe_auth.verify_api_token(bearer_tok)
        if api_claims is None:
            return None
        return SessionClaims(
            address=api_claims.address,
            issued_at_s=api_claims.issued_at_s,
            expires_at_s=api_claims.expires_at_s,
            is_admin=api_claims.is_admin,
            admin_lock_enabled=api_claims.admin_lock_enabled,
        )

    @app.post("/api/v1/auth/api-token")
    def auth_mint_api_token(
        request: Request,
        response: Response,
        body: ApiTokenCreateBody | None = None,
    ) -> dict[str, Any]:
        _no_store(response)
        host, _, is_https = _request_origin_context(request)
        _enforce_same_origin(request, host, allowed_cors_set)
        cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
        claims = siwe_auth.verify_session_token(cookie_tok)
        if claims is None:
            raise HTTPException(status_code=401, detail="Wallet SIWE authentication required")
        req_days = body.ttl_days if body is not None else DEFAULT_API_TOKEN_TTL_DAYS
        clamped_days = max(1, min(int(req_days), MAX_API_TOKEN_TTL_DAYS))
        api_claims, raw_token = siwe_auth.mint_api_token(claims, ttl_days=clamped_days)
        # Keep the token in an HttpOnly cookie (never JS-readable storage) so the same signed-in wallet
        # can view it again after a reload via GET /api/v1/auth/api-token/current.
        response.set_cookie(
            key=API_TOKEN_COOKIE_NAME,
            value=raw_token,
            max_age=max(60, int(api_claims.expires_at_s - api_claims.issued_at_s)),
            path=API_TOKEN_COOKIE_PATH,
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        return _api_token_payload(raw_token, api_claims)

    def _api_token_payload(raw_token: str, api_claims: ApiTokenClaims) -> dict[str, Any]:
        ttl_days = max(1, round((api_claims.expires_at_s - api_claims.issued_at_s) / 86_400))
        return {
            "token": raw_token,
            "token_preview": f"{raw_token[:12]}...{raw_token[-6:]}",
            "scope": api_claims.scope,
            "address": api_claims.address,
            "is_admin": api_claims.is_admin,
            "ttl_days": ttl_days,
            "issued_at_utc": datetime.fromtimestamp(api_claims.issued_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "expires_at_utc": datetime.fromtimestamp(api_claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
        }

    @app.get("/api/v1/auth/api-token/current")
    def auth_current_api_token(request: Request, response: Response) -> dict[str, Any]:
        """Return the last minted token from its HttpOnly cookie, only to a SIWE session of the same wallet."""
        _no_store(response)
        claims = siwe_auth.verify_session_token(request.cookies.get(SESSION_COOKIE_NAME))
        if claims is None:
            raise HTTPException(status_code=401, detail="Wallet SIWE authentication required")
        raw_token = request.cookies.get(API_TOKEN_COOKIE_NAME)
        api_claims = siwe_auth.verify_api_token(raw_token)
        if raw_token is None or api_claims is None or api_claims.address.lower() != claims.address.lower():
            return {"present": False}
        return {"present": True, **_api_token_payload(raw_token, api_claims)}

    @app.get("/api/v1/auth/api-token/verify")
    def auth_verify_api_token(request: Request, response: Response) -> dict[str, Any]:
        _no_store(response)
        bearer_tok = extract_bearer_token(request.headers.get("authorization"))
        api_claims = siwe_auth.verify_api_token(bearer_tok)
        if api_claims is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired read-only API token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return {
            "valid": True,
            "scope": api_claims.scope,
            "address": api_claims.address,
            "is_admin": api_claims.is_admin,
            "expires_at_utc": datetime.fromtimestamp(api_claims.expires_at_s, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
        }

    @app.post("/api/v1/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        _no_store(response)
        host, _, is_https = _request_origin_context(request)
        _enforce_same_origin(request, host, allowed_cors_set)
        response.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/api/v1",
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        response.delete_cookie(
            key=API_TOKEN_COOKIE_NAME,
            path=API_TOKEN_COOKIE_PATH,
            secure=is_https,
            httponly=True,
            samesite="strict",
        )
        return {"ok": True}

    @app.get("/api/v1/live/account")
    def live_account(
        request: Request,
        response: Response,
        network: str = "mainnet",
        address: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        _no_store(response)
        claims = _resolve_read_auth_claims(request)
        if claims is None:
            raise HTTPException(status_code=401, detail="Wallet SIWE authentication required")

        target_addr = normalize_evm_address(address) if address else claims.address
        if not target_addr:
            raise HTTPException(status_code=400, detail="Invalid Ethereum wallet address")
        if not can_access_address(claims, target_addr):
            raise HTTPException(status_code=403, detail="Wallet session is not authorized for this address")

        net = (network or "mainnet").strip().lower()
        if net not in {"mainnet", "testnet"}:
            raise HTTPException(status_code=400, detail="network must be 'mainnet' or 'testnet'")

        try:
            payload = live_desk.get_live_account(target_addr, network=net, force=bool(force))
        except Exception as exc:
            logger.warning("live_account fetch failed (%s, %s): %s", net, target_addr, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream Hyperliquid API temporarily unavailable") from exc
        return _sanitize_json_inner(payload, expose_addr=True)

    @app.get("/api/v1/live/arb-spreads")
    def live_arb_spreads(
        request: Request,
        response: Response,
        min_day_vol_usd: float = Query(default=250_000.0, allow_inf_nan=False),
        min_oi_usd: float = Query(default=0.0, allow_inf_nan=False),
        limit: int = Query(default=80, ge=1),
        include_cross_venue: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        _no_store(response)
        if not (math.isfinite(min_day_vol_usd) and math.isfinite(min_oi_usd)):
            raise HTTPException(status_code=422, detail="Numeric filters must be finite")
        _enforce_live_fanout_rate_limit(request)
        claims = _resolve_read_auth_claims(request)
        eff_force = bool(force) and (claims is not None)
        clamped_limit = min(int(limit), 500)
        clamped_vol = min(max(float(min_day_vol_usd), 0.0), 100_000_000.0)
        clamped_oi = min(max(float(min_oi_usd), 0.0), 1_000_000_000.0)
        try:
            payload = live_desk.get_live_arb_spreads(
                min_day_vol_usd=clamped_vol,
                min_oi_usd=clamped_oi,
                limit=clamped_limit,
                include_cross_venue=bool(include_cross_venue),
                force=eff_force,
            )
        except Exception as exc:
            logger.warning("live_arb_spreads fetch failed: %s", type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream market feeds temporarily unavailable") from exc
        return _sanitize_json_inner(payload, expose_addr=False)

    @app.get("/api/v1/live/arb-depth")
    def live_arb_depth(
        request: Request,
        response: Response,
        coin: str,
        venue: str,
        clip_usd: float = Query(default=10_000.0, allow_inf_nan=False),
        short_hl: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        _no_store(response)
        if not math.isfinite(clip_usd):
            raise HTTPException(status_code=422, detail="clip_usd must be finite")
        _enforce_live_fanout_rate_limit(request)
        claims = _resolve_read_auth_claims(request)
        eff_force = bool(force) and (claims is not None)
        clean_coin = str(coin or "").strip()
        if not _ARB_DEPTH_COIN_RE.match(clean_coin):
            raise HTTPException(status_code=422, detail="Invalid coin parameter")
        clean_venue = _validate_arb_venue_param(venue, allow_cross_venue=True)
        clamped_clip = min(max(float(clip_usd), 100.0), 500_000.0)
        try:
            depth_kwargs: dict[str, Any] = {
                "clip_usd": clamped_clip,
                "short_hl": bool(short_hl),
            }
            if eff_force:
                depth_kwargs["force"] = True
            payload = live_desk.get_live_arb_depth(
                clean_coin,
                clean_venue,
                **depth_kwargs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("live_arb_depth fetch failed (%s/%s): %s", clean_coin, clean_venue, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream orderbook feed temporarily unavailable") from exc
        return _sanitize_json_inner(payload, expose_addr=False)

    @app.get("/api/v1/live/arb-history")
    def live_arb_history(
        request: Request,
        response: Response,
        coin: str,
        venue: str,
        short_hl: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        _no_store(response)
        _enforce_live_fanout_rate_limit(request)
        claims = _resolve_read_auth_claims(request)
        eff_force = bool(force) and (claims is not None)
        clean_coin = str(coin or "").strip()
        if not _ARB_DEPTH_COIN_RE.match(clean_coin):
            raise HTTPException(status_code=422, detail="Invalid coin parameter")
        clean_venue = _validate_arb_venue_param(venue, allow_cross_venue=True)
        try:
            hist_kwargs: dict[str, Any] = {"short_hl": bool(short_hl)}
            if eff_force:
                hist_kwargs["force"] = True
            payload = live_desk.get_live_arb_history(
                clean_coin,
                clean_venue,
                **hist_kwargs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("live_arb_history fetch failed (%s/%s): %s", clean_coin, clean_venue, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Upstream spread history temporarily unavailable") from exc
        return _sanitize_json_inner(payload, expose_addr=False)

    @app.get("/api/v1/promoted-alphas")
    def promoted_alphas(response: Response) -> dict[str, Any]:
        """Read-only promoted neutral alpha registry and live pool tracker status."""
        from hl_quant.hl_promoted_alpha_pool import load_promoted_alpha_registry

        _no_store(response)
        summary = _read_json(resolved_data_root / "hl_promoted_alpha_pool_paper" / "pool_summary.json")
        sleeve_state = _read_json(resolved_data_root / "hl_promoted_alpha_pool_paper" / "state.json")
        if isinstance(summary, dict):
            payload: dict[str, Any] = {
                **summary,
                "source": "live_pool_summary",
                "sleeve_equity_usd": sleeve_state.get("equity_usd") if isinstance(sleeve_state, dict) else None,
                "sleeve_total_return_pct": (
                    sleeve_state.get("total_return_pct") if isinstance(sleeve_state, dict) else None
                ),
            }
            return _sanitize_json_inner(payload, expose_addr=False)

        reg = load_promoted_alpha_registry()
        tier_counts = {"shadow": 0, "sandbox": 0, "core": 0}
        quarantined = 0
        retired = 0
        models_out: list[dict[str, Any]] = []
        for m in reg.models:
            if m.status == "retired":
                retired += 1
            elif m.status == "quarantined":
                quarantined += 1
            else:
                tier_counts[m.tier] = tier_counts.get(m.tier, 0) + 1
            models_out.append(
                {
                    "public_id": m.public_id,
                    "name": m.name,
                    "direction": m.direction,
                    "registry_tier": m.tier,
                    "effective_tier": m.tier,
                    "stage_verified": m.stage_verified,
                    "promoted_at_utc": m.promoted_at_utc,
                    "code_sha256": m.code_sha256[:12],
                    "status": m.status,
                    "quarantined": m.status == "quarantined",
                    "quarantine_reason": None,
                    "active_signal": False,
                    "ensemble_share": 0.0,
                    "live_hours": 0.0,
                    "live_total_return_pct": 0.0,
                    "live_max_dd_pct": 0.0,
                    "live_sharpe": None,
                    "live_btc_corr": None,
                    "t0_stressed_sharpe": m.metrics.get("t0_stressed_sharpe"),
                    "t0_lag1h_sharpe": m.metrics.get("t0_lag1h_sharpe"),
                    "oou_stressed_sharpe": m.metrics.get("oou_stressed_sharpe"),
                    "novelty_deg": m.metrics.get("novelty_deg"),
                }
            )
        fallback_payload: dict[str, Any] = {
            "schema": "hl_promoted_alpha_pool_summary_v1",
            "source": "registry_manifest",
            "updated_at_utc": reg.updated_at_utc,
            "last_replenished_date_utc": reg.last_replenished_date_utc,
            "registry_updated_at_utc": reg.updated_at_utc,
            "total_models": len(reg.models),
            "active_models": sum(tier_counts.values()),
            "quarantined_models": quarantined,
            "retired_models": retired,
            "tier_counts": tier_counts,
            "internal_netting_pct": 0.0,
            "bars_used": 0,
            "coins_used": 0,
            "integrity_errors": list(reg.integrity_errors),
            "models": models_out,
            "sleeve_equity_usd": sleeve_state.get("equity_usd") if isinstance(sleeve_state, dict) else None,
            "sleeve_total_return_pct": (
                sleeve_state.get("total_return_pct") if isinstance(sleeve_state, dict) else None
            ),
        }
        return _sanitize_json_inner(fallback_payload, expose_addr=False)

    return app


app = create_app()
