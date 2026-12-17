"""Payload sanitization, address/secret redaction, and read-only v2 summary builders for FastAPI."""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.metrics import read_v2_architecture_summary
from hl_quant.common.portfolio_store import portfolio_store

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


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _public_risk_watch(root: Path) -> dict[str, Any] | None:
    """Keep per-position fallback prices private to the paper worker."""
    watch = _read_json(portfolio_store(root).risk_watch)
    if watch is None:
        return None
    return {k: v for k, v in watch.items() if k != "price_checkpoints"}


def _opt_float(raw: Any) -> float | None:
    """Optional numeric audit field (absent or non-numeric on malformed/legacy records)."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        x = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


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
    "hl_autopilot/forward_trial/summary.json",
    # Written once after every virtual portfolio of the fund ticked (config/portfolios).
    "hl_portfolios/last_run.json",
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
    "hl_mm_testnet/ticks.parquet",
    "hl_cex_dex_paper/snapshot.json",
    "hl_testnet_hwm.json",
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
    regime = dict_or_empty(raw_sa.get("regime"))
    raw_probs = dict_or_empty(regime.get("probabilities"))
    probabilities = {
        str(k): round(fv, 6)
        for k, v in raw_probs.items()
        if (fv := _opt_float(v)) is not None
    }
    idle_rel = dict_or_empty(raw_sa.get("idle_floor_release"))
    cf = dict_or_empty(raw_sa.get("counterfactual"))
    raw_quar = raw_sa.get("quarantined_sleeves")
    if not isinstance(raw_quar, list):
        cusum = dict_or_empty(raw_sa.get("cusum_decay"))
        raw_quar = cusum["quarantined_sleeves"] if isinstance(cusum.get("quarantined_sleeves"), list) else []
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
