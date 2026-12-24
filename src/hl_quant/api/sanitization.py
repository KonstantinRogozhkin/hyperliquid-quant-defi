"""Payload sanitization, address/secret redaction, and read-only v2 summary builders for FastAPI."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd

from hl_quant.common.env import expose_account_address
from hl_quant.metrics import read_v2_architecture_summary
from hl_quant.common.portfolio_store import portfolio_store

_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_SK_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-[A-Za-z0-9_-]*-)?[A-Za-z0-9_-]{20,}\b")
_AIZA_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_UW_KEY_RE = re.compile(r"(?i)\bUW_API_KEY\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{4,}['\"]?")
_HLRO_TOKEN_RE = re.compile(r"\bhlro_[A-Za-z0-9._-]{8,}")
_EVM_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")
_ADDRESS_KEYS = frozenset(
    {"account_address", "user_address", "wallet_address", "subaccount_address", "conflicting_subaccount"}
)
_ERROR_TEXT_KEYS = frozenset(
    {
        "last_error",
        "error",
        "stderr",
        "traceback",
        "halt_reason",
        "reason",
        "reasons",
        "warnings",
        "violations",
        "detail",
        "breaches",
        "message",
        "summary",
        "hint",
        "status_reason",
        "fallback_reason",
        "last_fallback_reason",
    }
)


def _mask_evm_address(addr: str) -> str:
    """Mask 42-character EVM hex addresses (``0x1234...abcd``) in public HTTP payloads."""
    s = addr.strip()
    if len(s) == 42 and s.lower().startswith("0x") and all(ch in "0123456789abcdefABCDEF" for ch in s[2:]):
        return f"{s[:6]}...{s[-4:]}"
    return addr


def _redact_secrets(text: str) -> str:
    s = text
    if "bot" in s:
        s = _BOT_TOKEN_RE.sub("bot[REDACTED]", s)
    if len(s) >= 64:
        s = _HEX64_RE.sub("0x[REDACTED_KEY]", s)
    if "sk-" in s:
        s = _SK_KEY_RE.sub("sk-[REDACTED]", s)
    if "AIza" in s:
        s = _AIZA_KEY_RE.sub("AIza[REDACTED]", s)
    if "hlro_" in s:
        s = _HLRO_TOKEN_RE.sub("hlro_[REDACTED]", s)
    s_low = s.lower()
    if "bearer" in s_low:
        s = _BEARER_RE.sub("Bearer [REDACTED]", s)
    if "uw_api_key" in s_low:
        s = _UW_KEY_RE.sub("UW_API_KEY=[REDACTED]", s)
    return s


def _redact_error_text(text: str, *, expose_addr: bool) -> str:
    s = _redact_secrets(text)
    if not expose_addr:
        s = _EVM_ADDR_RE.sub(lambda m: _mask_evm_address(m.group(0)), s)
    return s


def _sanitize_json_inner(value: Any, expose_addr: bool) -> Any:
    if value is None or value is pd.NaT or isinstance(value, (bool, int)):
        return None if value is pd.NaT else value
    if isinstance(value, str):
        return _redact_secrets(value)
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
            if ks in _ADDRESS_KEYS and isinstance(v, str):
                redacted = _redact_secrets(v)
                out[ks] = redacted if expose_addr else _mask_evm_address(redacted)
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
    expose_addr = expose_account_address()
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
    "hl_live_marks/snapshot.json",
    "hl_low_latency_runner/state.json",
)

_BATCH_EXTRA_CACHE_PATHS: tuple[str, ...] = (
    "hl_autopilot/ticks.parquet",
    "hl_autopilot/rebalances.parquet",
    # Written once after every virtual portfolio of the fund ticked (config/portfolios), then the
    # forward-trial summary of the trial arms among them.
    "hl_portfolios/last_run.json",
    "hl_portfolios/forward_trial.json",
    "hl_portfolios/ai_arena.json",
    "hl_ai_council/last_run.json",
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
    "hl_options_vrp_paper/state.json",
    "hl_options_vrp_paper/ticks.parquet",
    "hl_hip3_tradfi_mm_paper/state.json",
    "hl_hip3_tradfi_mm_paper/ticks.parquet",
    "hl_hip3_equity_rv_paper/state.json",
    "hl_hip3_equity_rv_paper/ticks.parquet",
    "hl_cex_dex_basis_paper/state.json",
    "hl_cex_dex_basis_paper/ticks.parquet",
    "hl_crowding_fade_paper/state.json",
    "hl_crowding_fade_paper/ticks.parquet",
    "hl_hlp_flow_liq_paper/state.json",
    "hl_hlp_flow_liq_paper/ticks.parquet",
    "hl_mm_calibration/tkan_models.json",
    "deploy_epoch.json",
    "hl_counterfactual/latest.json",
    "hl_order_ledger/summary.json",
)

# Full non-SLA cache catalog (union of batch + realtime v2 paths) preserved for contract checks.
_EXTRA_CACHE_PATHS: tuple[str, ...] = (*_BATCH_EXTRA_CACHE_PATHS, *_REALTIME_V2_CACHE_PATHS)


def build_v2_architecture_payload(data_root: Path) -> dict[str, Any]:
    """Build read-only Architecture v2.1/v2.2 summary strictly from worker-exported atomic JSON files."""
    root = Path(data_root)
    return read_v2_architecture_summary(root, json_reader=_read_json)
