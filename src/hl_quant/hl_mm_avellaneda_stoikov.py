"""Avellaneda–Stoikov (2008) Market Making engine for Hyperliquid Testnet.

Implements a scale-invariant (bps-space) Avellaneda–Stoikov / GLFT quoting model with:
* Microstructure fair price (top-of-book microprice + top-5 Order Book Imbalance tilt);
* Online EWMA realized-volatility estimation (per-second variance scaled to horizon tau);
* Reservation price inventory skew + asymmetric quote sizing + hard inventory caps;
* Maker-fee floor + post-only BBO clamping (pure ``ALO``, zero taker crossing);
* Requote deadband to preserve Hyperliquid queue priority and limit cancel/replace churn;
* Adverse-selection (post-fill markout) widening & volatility/drawdown kill-switches;
* Both offline L2 replay simulator and live Hyperliquid Testnet quoting loop (hard-pinned
  to ``https://api.hyperliquid-testnet.xyz`` with guaranteed ``finally:`` order cleanup).

This module keeps the order-placing Testnet sessions and the two paper loops. Everything else lives in
``hl_quant.apps.mm_as`` and is re-exported here under its former name. The package modules call each
other directly, so patching a moved helper here does not change what they call: patch the owning module.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import replace
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, TypeGuard

import httpx
from hl_quant.common.http import make_client
import numpy as np
import pandas as pd

from hl_quant import hl_circuit_breaker as _circuit_breaker
from hl_quant.execution.mm_testnet_halted import CircuitBreakerPollGuard, cancel_active_orders_for_cb_halt
from hl_quant.common.env import env_bool, mm_fast_scratch_sec
from hl_quant.common.io import dict_or_empty
from hl_quant.log_safety import safe_exc_summary
from hl_quant.mm_paper_corrections import apply_mm_paper_corrections
from hl_quant.hl_lob_tkan import (
    OnlineTKANEngine,
    RollingAlphaDecayMonitor,
    TemporalKANSplineForecaster,
    load_alpha_decay_monitors,
    load_tkan_models,
)
from hl_quant.alpha.mm.quoting import (
    _DEFAULT_COMPRESSED_MAJORS as _DEFAULT_COMPRESSED_MAJORS,
    ASParams as ASParams,
    L2BookSnapshot as L2BookSnapshot,
    MMQuoteDecision as MMQuoteDecision,
    OutcomeQuoteDecision as OutcomeQuoteDecision,
    _hl_price_tick as _hl_price_tick,
    compute_adaptive_action_interval_ms as compute_adaptive_action_interval_ms,
    compute_as_quotes as compute_as_quotes,
    compute_logit_outcome_quotes as compute_logit_outcome_quotes,
    reduce_only_is_valid as reduce_only_is_valid,
)
from hl_quant.alpha.mm.toxicity import (
    CalibrationToxicityConfig as CalibrationToxicityConfig,
    CalibrationToxicityDecision as CalibrationToxicityDecision,
    EWMAVolatilityEstimator as EWMAVolatilityEstimator,
    OrderFlowToxicityEstimator as OrderFlowToxicityEstimator,
    ToxicCoinEvictionConfig as ToxicCoinEvictionConfig,
    ToxicCoinEvictionDecision as ToxicCoinEvictionDecision,
    compute_informed_flow_surcharge as compute_informed_flow_surcharge,
    evaluate_calibration_toxicity as evaluate_calibration_toxicity,
    evaluate_dvol_mm_guard as evaluate_dvol_mm_guard,
    evaluate_toxic_coin_eviction as evaluate_toxic_coin_eviction,
    interpolate_depth_toxicity_bps as interpolate_depth_toxicity_bps,
    is_calibration_entry_healthy as is_calibration_entry_healthy,
)
from hl_quant.hl_microstructure import MAINNET_WS_URL, TESTNET_WS_URL
from hl_quant.hl_mm_ev_model import (
    ConditionalMMCalibration as ConditionalMMCalibration,
    ConditionalMMContext as ConditionalMMContext,
    classify_session_bucket as classify_session_bucket,
    classify_vol_regime as classify_vol_regime,
    optimize_quote_ev_half_spread as optimize_quote_ev_half_spread,
)
from hl_quant.persistence_clock import settled_hours_between
from hl_quant.hl_testnet_executor import (
    TESTNET_API_URL as TESTNET_API_URL,
    TESTNET_INFO_URL,
    AssetSpec,
    DryRunAdapter,
    ExchangeAdapter,
    PlannedOrder,
    extract_hl_order_statuses,
    fetch_testnet_meta,
    round_hl_price,
    round_hl_size,
)


from hl_quant.domain.mm_universe import DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS as DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS
from hl_quant.instrument_registry import (
    CRYPTO_DVOL_SENSITIVE_HIP3_BASES as _CRYPTO_DVOL_SENSITIVE_HIP3_BASES,  # noqa: F401
    HIP3_GROWTH_MAKER_FEE_BPS as HIP3_GROWTH_MAKER_FEE_BPS,
    HIP3_NON_US_EQUITY_BASES as _HIP3_NON_US_EQUITY_BASES,  # noqa: F401
    KNOWN_HIP3_STANDARD_FEE_MARKETS as _KNOWN_HIP3_STANDARD_FEE_MARKETS,  # noqa: F401
    canonicalize_coin as _canonicalize_coin,
    is_crypto_dvol_sensitive_coin as is_crypto_dvol_sensitive_coin,
    is_hip3_growth_market as is_hip3_growth_market,
    is_hip3_us_equity as _is_hip3_us_equity_ticker,  # noqa: F401
)
from hl_quant.apps.mm_as.dvol import (
    DERIBIT_BTC_DVOL_URL as DERIBIT_BTC_DVOL_URL,
    _DVOL_CACHE as _DVOL_CACHE,
    _DVOL_CACHE_LOCK as _DVOL_CACHE_LOCK,
    fetch_deribit_btc_dvol as fetch_deribit_btc_dvol,
)
from hl_quant.apps.mm_as.discovery import (
    DEFAULT_MM_RETARGET_COINS as DEFAULT_MM_RETARGET_COINS,
    _DEFAULT_COMPRESSED_HIP3_INDICES as _DEFAULT_COMPRESSED_HIP3_INDICES,
    _fetch_l2_bbo_spread_bps as _fetch_l2_bbo_spread_bps,
    _mm_universe_score_key as _mm_universe_score_key,
    discover_mm_target_coins as discover_mm_target_coins,
)
from hl_quant.apps.mm_as.universe import (
    _write_mm_universe_atomic as _write_mm_universe_atomic,
    resolve_mm_universe as resolve_mm_universe,
)
from hl_quant.apps.mm_as.books import (
    _append_monotonic_mid as _append_monotonic_mid,
    fetch_testnet_l2_snapshot as fetch_testnet_l2_snapshot,
    parse_bbo_snapshot as parse_bbo_snapshot,
    parse_l2_snapshot as parse_l2_snapshot,
)
from hl_quant.apps.mm_as.lead_lag import (
    CrossVenueLeadLagGuard as CrossVenueLeadLagGuard,
    LeadLagEstimator as LeadLagEstimator,
    compute_funding_settlement_overlay_bps as compute_funding_settlement_overlay_bps,
)
from hl_quant.apps.mm_as.models import (
    ArrivalCalibrationResult as ArrivalCalibrationResult,
    MMSessionSummary as MMSessionSummary,
    _InventoryLedger as _InventoryLedger,
    _compute_vw_markout as _compute_vw_markout,
    should_requote_side as should_requote_side,
)
from hl_quant.apps.mm_as.simulation import (
    simulate_avellaneda_stoikov_on_l2 as simulate_avellaneda_stoikov_on_l2,
    sweep_as_parameters_on_l2 as sweep_as_parameters_on_l2,
)
from hl_quant.apps.mm_as.arrival import (
    calibrate_arrival_from_l2 as calibrate_arrival_from_l2,
    calibrate_as_arrival_intensity as calibrate_as_arrival_intensity,
)
from hl_quant.apps.mm_as.passive_quote import (
    PassiveLegExecutionQuote as PassiveLegExecutionQuote,
    _infer_passive_sz_decimals as _infer_passive_sz_decimals,
    _is_valid_l2_snapshot as _is_valid_l2_snapshot,
    _parse_book_num as _parse_book_num,
    _safe_pos_finite_float as _safe_pos_finite_float,
    compute_passive_execution_quote as compute_passive_execution_quote,
)
from hl_quant.apps.mm_as.reports import (
    benchmark_tick_to_quote_latency as benchmark_tick_to_quote_latency,
    benchmark_tkan_tick_to_quote_latency as benchmark_tkan_tick_to_quote_latency,
    format_mm_report_markdown as format_mm_report_markdown,
    format_mm_telegram_rich_html as format_mm_telegram_rich_html,
)
from hl_quant.apps.mm_as.paper_state import (
    PRICE_DISCONTINUITY_MAX_RATIO as PRICE_DISCONTINUITY_MAX_RATIO,
    PRICE_DISCONTINUITY_REBASE_REASON as PRICE_DISCONTINUITY_REBASE_REASON,
    _ADVERSE_RECOVERY_PROBE_FILLS as _ADVERSE_RECOVERY_PROBE_FILLS,
    _US_EASTERN_TZ as _US_EASTERN_TZ,
    _classify_mm_session_bucket as _classify_mm_session_bucket,
    _flush_mm_paper_state_atomic as _flush_mm_paper_state_atomic,
    _is_asia_window as _is_asia_window,
    _is_recoverable_adverse_pause_reason as _is_recoverable_adverse_pause_reason,
    _is_us_equity_open_window as _is_us_equity_open_window,
    _is_weekend_window as _is_weekend_window,
    _reset_legacy_quote_lifetimes_on_build_change as _reset_legacy_quote_lifetimes_on_build_change,
    _resolve_adverse_markout_pause_state as _resolve_adverse_markout_pause_state,
    _resolve_session_vol_throttle as _resolve_session_vol_throttle,
    is_corporate_action_price_jump as is_corporate_action_price_jump,
)
from hl_quant.apps.mm_as.paper_markouts import (
    _build_historical_60s_price_lookup as _build_historical_60s_price_lookup,
    _extract_price_points_from_records as _extract_price_points_from_records,
    _make_historical_price_lookup_from_points as _make_historical_price_lookup_from_points,
    _resolve_and_record_pending_60s_markouts as _resolve_and_record_pending_60s_markouts,
    _update_model_challengers as _update_model_challengers,
)


# --------------------------------------------------------------------------- Data models


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- Microstructure & EWMA vol


# --------------------------------------------------------------------------- Avellaneda–Stoikov core


def fetch_open_orders_checked(http: httpx.Client, account_address: str) -> list[dict[str, Any]] | None:
    """``openOrders`` for ``account_address``, or ``None`` when the response is not a valid list.

    Callers must skip order-tracking reconciliation on ``None``: treating an error payload (dict /
    null / HTTP error) as "no live orders" would drop every tracked quote and re-place duplicates.
    """
    try:
        resp = http.post(TESTNET_INFO_URL, json={"type": "openOrders", "user": account_address})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, list):
        return None
    return [o for o in payload if isinstance(o, dict)]


def fetch_user_fills_checked(http: httpx.Client, account_address: str) -> list[dict[str, Any]] | None:
    """``userFills`` for ``account_address``, or ``None`` when the response is not a valid HTTP 200 list."""
    try:
        resp = http.post(TESTNET_INFO_URL, json={"type": "userFills", "user": account_address})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, list):
        return None
    return [fl for fl in payload if isinstance(fl, dict)]


def fetch_clearinghouse_state_checked(
    http: httpx.Client,
    account_address: str,
    *,
    retries: int = 3,
    backoff_sec: float = 0.05,
) -> dict[str, Any] | None:
    """Fetch verified ``clearinghouseState`` (requiring HTTP 200 and ``assetPositions`` list)."""
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            resp = http.post(TESTNET_INFO_URL, json={"type": "clearinghouseState", "user": account_address})
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("assetPositions"), list):
                    return payload
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "mm_clearinghouse_fetch_failed attempt=%d/%d: %s",
                attempt + 1,
                attempts,
                safe_exc_summary(exc),
            )
        if attempt + 1 < attempts and backoff_sec > 0:
            time.sleep(backoff_sec)
    return None


def _is_ambiguous_order_status(status: str) -> bool:
    """True when an order response did not carry a definite acceptance OID or explicit exchange error."""
    s = str(status or "").strip()
    if s in {"resting", "filled", "simulated_alo", "simulated_modify"}:
        return False
    if s.startswith("error:"):
        return False
    return True


def _adopt_matching_open_orders_for_cleanup(
    coin: str,
    ambiguous: list[dict[str, Any]],
    oo: list[dict[str, Any]],
    all_mm_oids: set[int],
) -> None:
    """Ensure any untracked resting order from an ambiguous submission is added to ``all_mm_oids``."""
    if not ambiguous or not oo:
        return
    for o in oo:
        if not isinstance(o, dict) or str(o.get("coin") or "") != coin or o.get("oid") is None:
            continue
        try:
            oid = int(o["oid"])
        except (TypeError, ValueError):
            continue
        if oid in all_mm_oids:
            continue
        raw_side = str(o.get("side") or "").upper()
        o_side = "buy" if raw_side in {"B", "BUY"} else ("sell" if raw_side in {"A", "S", "SELL"} else "")
        try:
            o_px = float(o.get("limitPx", o.get("px", o.get("limit_px", 0.0))) or 0.0)
            o_sz = float(o.get("sz", o.get("origSz", 0.0)) or 0.0)
        except (TypeError, ValueError):
            continue
        o_ts = o.get("timestamp")
        for sub in ambiguous:
            if o_side != sub["side"]:
                continue
            if isinstance(o_ts, (int, float)) and o_ts > 0 and int(o_ts) < int(sub["ts_ms"]) - 5_000:
                continue
            if abs(o_px - sub["px"]) <= max(1e-8, 1e-5 * sub["px"]) and 0 < o_sz <= sub["sz"] * (1.0 + 1e-4):
                all_mm_oids.add(oid)
                break


def _reconcile_ambiguous_submissions(
    coin: str,
    ambiguous: list[dict[str, Any]],
    *,
    oo: list[dict[str, Any]],
    uf: list[dict[str, Any]],
    active_orders: dict[str, dict[str, Any]],
    all_mm_oids: set[int],
    started_ms: int,
) -> int:
    """Reconcile timed-out/ambiguous ALO placements against verified ``openOrders`` and ``userFills``."""
    if not ambiguous:
        return 0
    adopted = 0
    for sub in ambiguous:
        side_k = str(sub["side"])
        sub_px = float(sub["px"])
        sub_sz = float(sub["sz"])
        sub_ts = int(sub["ts_ms"])
        matched_oid: int | None = None
        for o in oo:
            if not isinstance(o, dict) or str(o.get("coin") or "") != coin or o.get("oid") is None:
                continue
            try:
                oid = int(o["oid"])
            except (TypeError, ValueError):
                continue
            if oid in all_mm_oids:
                continue
            raw_side = str(o.get("side") or "").upper()
            o_side = "buy" if raw_side in {"B", "BUY"} else ("sell" if raw_side in {"A", "S", "SELL"} else "")
            if o_side != side_k:
                continue
            o_ts = o.get("timestamp")
            if isinstance(o_ts, (int, float)) and o_ts > 0 and int(o_ts) < sub_ts - 5_000:
                continue
            try:
                o_px = float(o.get("limitPx", o.get("px", o.get("limit_px", 0.0))) or 0.0)
                o_sz = float(o.get("sz", o.get("origSz", 0.0)) or 0.0)
                o_orig = float(o.get("origSz", o_sz) or o_sz)
            except (TypeError, ValueError):
                continue
            if (
                abs(o_px - sub_px) <= max(1e-8, 1e-5 * sub_px)
                and 0 < o_sz <= sub_sz * (1.0 + 1e-4)
                and o_orig <= sub_sz * (1.0 + 1e-4)
            ):
                matched_oid = oid
                all_mm_oids.add(oid)
                active_orders[side_k] = {
                    "oid": oid,
                    "px": o_px,
                    "sz": o_sz,
                    "reduce_only": bool(o.get("reduceOnly", sub["reduce_only"])),
                }
                adopted += 1
                break
        if matched_oid is not None:
            continue
        min_fill_ms = max(started_ms - 5_000, sub_ts - 2_000)
        for fl in uf:
            if not isinstance(fl, dict) or str(fl.get("coin") or "") != coin or fl.get("oid") is None:
                continue
            try:
                f_oid = int(fl["oid"])
                f_time = int(fl.get("time", 0) or 0)
                f_px = float(fl.get("px", 0.0) or 0.0)
                f_sz = abs(float(fl.get("sz", 0.0) or 0.0))
            except (TypeError, ValueError):
                continue
            if f_oid in all_mm_oids or f_time < min_fill_ms or f_px <= 0 or f_sz <= 0:
                continue
            f_side = "buy" if str(fl.get("side") or "").upper() in {"B", "BUY"} else "sell"
            if f_side != side_k or f_sz > sub_sz * (1.0 + 1e-4):
                continue
            px_ok = (f_px <= sub_px * (1.0 + 1e-5)) if side_k == "buy" else (f_px >= sub_px * (1.0 - 1e-5))
            if px_ok:
                all_mm_oids.add(f_oid)
                adopted += 1
                break
    ambiguous.clear()
    return adopted


MAX_BOOK_STALENESS_FOR_DMS_SEC = 10.0


# --------------------------------------------------------------------------- Average-cost PnL ledger


# --------------------------------------------------------------------------- Offline L2 Replay Simulator


# --------------------------------------------------------------------------- Live Hyperliquid Testnet MM loop


def _fill_dedup_key(
    fl: dict[str, Any],
    coin: str,
    f_oid: int,
    f_side: str,
    f_sz: float,
    f_time: int,
) -> tuple[Any, ...]:
    """Build a collision-free fill deduplication key prioritizing Hyperliquid's unique ``tid``."""
    tid = fl.get("tid")
    if tid is not None:
        try:
            return ("tid", int(tid))
        except (TypeError, ValueError):
            return ("tid", str(tid))
    return ("fallback", coin, f_oid, f_side, f_sz, f_time, str(fl.get("hash") or ""))


def _unwrap_sdk_response(resp: dict[str, Any]) -> dict[str, Any] | None:
    """Accept both ``HyperliquidTestnetSDKAdapter`` wrapper dicts and direct SDK order dicts."""
    inner = resp.get("response")
    if isinstance(inner, dict) and ("status" in inner or "response" in inner):
        return inner
    if isinstance(inner, dict) and "data" in inner:
        return resp
    return None


def _extract_order_oid(resp: dict[str, Any]) -> tuple[int | None, str]:
    if not isinstance(resp, dict):
        return None, "invalid_response"
    sdk_resp = _unwrap_sdk_response(resp)
    if sdk_resp is None:
        if resp.get("mode") == "dry_run":
            return None, "simulated_alo"
        return None, str(resp.get("status", "unknown"))
    statuses, err_msg = extract_hl_order_statuses(sdk_resp)
    if err_msg is not None:
        return None, f"error:{err_msg}"
    for st in statuses:
        if not isinstance(st, dict):
            continue
        if "resting" in st and isinstance(st["resting"], dict) and "oid" in st["resting"]:
            return int(st["resting"]["oid"]), "resting"
        if "filled" in st and isinstance(st["filled"], dict) and "oid" in st["filled"]:
            return int(st["filled"]["oid"]), "filled"
        if "error" in st:
            return None, f"error:{st['error']}"
    if resp.get("mode") == "dry_run":
        return None, "simulated_alo"
    return None, str(resp.get("status", "unknown"))


def _extract_ioc_fill(
    resp: Any,
    *,
    fallback_sz: float,
    fallback_px: float,
    execute_live: bool,
) -> tuple[float, float]:
    """Extract ``(filled_sz, avg_px)`` from an IOC flatten response (honoring dry-run & live SDK shapes)."""
    if not execute_live:
        return fallback_sz, fallback_px
    if not isinstance(resp, dict):
        return 0.0, fallback_px
    sdk_resp = _unwrap_sdk_response(resp)
    if sdk_resp is None:
        if resp.get("mode") == "dry_run":
            return fallback_sz, fallback_px
        return 0.0, fallback_px
    statuses, err_msg = extract_hl_order_statuses(sdk_resp)
    if err_msg is not None:
        return 0.0, fallback_px
    filled_sz = 0.0
    notional = 0.0
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("filled"), dict):
            fl = st["filled"]
            sz = abs(float(fl.get("totalSz") or fl.get("sz") or 0.0))
            px = float(fl.get("avgPx") or fl.get("px") or fallback_px)
            filled_sz += sz
            notional += sz * px
    avg_px = (notional / filled_sz) if filled_sz > 0 else fallback_px
    return filled_sz, avg_px


class _ScheduledCancel(Protocol):
    """Optional venue support for scheduled cancellation."""

    def schedule_cancel(self, trigger_time_ms: int | None) -> dict[str, Any]: ...


def _supports_scheduled_cancel(adapter: ExchangeAdapter) -> TypeGuard[_ScheduledCancel]:
    # Some adapters delegate venue methods dynamically through __getattr__.
    return hasattr(adapter, "schedule_cancel")


def run_live_mm_session(
    coin: str,
    adapter: ExchangeAdapter,
    *,
    account_address: str | None = None,
    execute_live: bool = False,
    duration_sec: float = 45.0,
    poll_interval_sec: float = 2.0,
    enable_dead_man_switch: bool = False,
    dead_man_timeout_ms: int = 15_000,
    flatten_on_exit: bool = False,
    params: ASParams = ASParams(),
    audit_log_path: Path | None = None,
    data_root: Path | None = None,
    client: httpx.Client | None = None,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_engine: OnlineTKANEngine | None = None,
) -> tuple[MMSessionSummary, pd.DataFrame, pd.DataFrame]:
    """Run an Avellaneda–Stoikov MM session against live Hyperliquid Testnet L2 books.

    In ``execute_live=True`` mode, submits real two-sided ``ALO`` quotes on Testnet for ``coin``
    (refusing ``onlyIsolated`` coins), monitors real fills & markouts, and guarantees canceling
    every open MM quote inside ``finally:`` upon exit or error.
    """
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    started_ms = int(time.time() * 1000)

    active_orders: dict[str, dict[str, Any]] = {}  # {"buy": {oid, px, sz}, "sell": ...}
    all_mm_oids: set[int] = set()
    seen_fill_keys: set[tuple[Any, ...]] = set()
    cleanup_cancelled = 0
    dead_man_refreshes = 0
    dead_man_armed = False
    flattened_exit_sz = 0.0
    dms_left_armed = False
    spec: AssetSpec | None = None
    ledger: _InventoryLedger | None = None
    last_mid = 0.0
    fills: list[dict[str, Any]] = []

    def _refresh_rest_dms(ts_ms: int) -> None:
        nonlocal dead_man_refreshes, dead_man_armed
        if not (enable_dead_man_switch and _supports_scheduled_cancel(adapter)):
            return
        try:
            resp = adapter.schedule_cancel(ts_ms + max(6_000, dead_man_timeout_ms))
            inner = resp.get("response") if isinstance(resp, dict) else None
            if (
                (isinstance(resp, dict) and resp.get("status") == "ok")
                or (isinstance(inner, dict) and inner.get("status") == "ok")
            ):
                dead_man_refreshes += 1
                dead_man_armed = True
        except Exception:
            return

    ticks_observed = 0
    quotes_placed = 0
    quotes_cancelled = 0
    requotes_skipped = 0
    halt_events: list[str] = []
    quote_rows: list[dict[str, Any]] = []
    mids_series: list[tuple[int, float]] = []
    half_spreads: list[float] = []
    sigmas: list[float] = []
    ambiguous_subs: list[dict[str, Any]] = []
    live_init_ok = True

    def _ingest_rest_fills(uf_rows: list[dict[str, Any]]) -> None:
        assert ledger is not None
        for fl in uf_rows:
            if not isinstance(fl, dict) or str(fl.get("coin")) != coin:
                continue
            try:
                f_oid = int(fl.get("oid", -1))
                f_time = int(fl.get("time", 0))
            except (TypeError, ValueError):
                continue
            if f_oid not in all_mm_oids or f_time < started_ms - 5_000:
                continue
            f_sz = abs(float(fl.get("sz", 0.0)))
            f_px = float(fl.get("px", 0.0))
            f_side = "buy" if str(fl.get("side")) == "B" else "sell"
            key = _fill_dedup_key(fl, coin, f_oid, f_side, f_sz, f_time)
            if key in seen_fill_keys:
                continue
            seen_fill_keys.add(key)
            ledger.on_fill(f_side, f_px, f_sz, fee_usd=float(fl.get("fee", 0.0)))
            fills.append(
                {
                    "ts_ms": f_time,
                    "oid": f_oid,
                    "side": f_side,
                    "px": f_px,
                    "sz": f_sz,
                    "notional_usd": f_px * f_sz,
                    "crossed": bool(fl.get("crossed", False)),
                }
            )

    try:
        meta = fetch_testnet_meta(http)
        if coin not in meta:
            raise ValueError(f"coin {coin!r} not listed on Hyperliquid Testnet")
        spec = meta[coin]
        if spec.only_isolated:
            raise ValueError(f"refusing to market-make onlyIsolated asset {coin!r} ({spec.margin_mode})")

        # Read starting position on this coin so MM tracks only its own delta inventory.
        # Fail closed if live account state cannot be verified so we never quote against a fictitious 0 baseline.
        start_inv_sz = 0.0
        if execute_live:
            ch = fetch_clearinghouse_state_checked(http, account_address) if account_address else None
            if ch is None:
                halt_events.append("init_clearinghouse_unavailable")
                live_init_ok = False
            else:
                for entry in ch.get("assetPositions") or []:
                    p = (entry.get("position") or {}) if isinstance(entry, dict) else {}
                    if str(p.get("coin")) == coin:
                        start_inv_sz = float(p.get("szi", 0.0))
                        break
                # Ensure safe cross leverage (<=3x) before quoting
                try:
                    adapter.set_leverage(coin, max(1, min(3, spec.max_leverage)), is_cross=True)
                except Exception as exc:
                    # Intentional broad catch: exchange SDK may raise arbitrary errors; leverage setup is best-effort.
                    logger.warning("mm_set_leverage_failed coin=%s: %s", coin, safe_exc_summary(exc))

        vol_est = EWMAVolatilityEstimator(
            horizon_sec=params.horizon_sec,
            half_life_sec=params.vol_half_life_sec,
            default_sigma_bps=params.default_sigma_bps,
        )
        ledger = _InventoryLedger(start_sz=start_inv_sz, maker_fee_bps=params.effective_maker_fee_bps())
        eff_tkan_engine = tkan_engine or (
            OnlineTKANEngine(tkan_forecaster, alpha_decay_monitor)
            if tkan_forecaster is not None
            else None
        )

        if live_init_ok and enable_dead_man_switch:
            _refresh_rest_dms(started_ms)
        dms_refresh_sec = max(3.0, (dead_man_timeout_ms / 1000.0) * 0.4)
        last_dms_mono = time.monotonic()
        last_book_ok_mono = time.monotonic()
        rest_peak_pnl = 0.0
        cb_guard = CircuitBreakerPollGuard(data_root, execute_live=execute_live, is_entries_halted_fn=_circuit_breaker.is_entries_halted)

        deadline = time.monotonic() + max(1.0, duration_sec)
        while live_init_ok:
            loop_start = time.monotonic()
            now_ms = int(time.time() * 1000)
            cb_halt_reason = cb_guard.check(loop_start)
            # Stale market data must not keep quotes alive: only extend the exchange-side Dead Man's
            # Switch while books keep arriving, so a frozen feed lets it fire and pull the quotes.
            if (
                enable_dead_man_switch
                and (loop_start - last_dms_mono) >= dms_refresh_sec
                and (loop_start - last_book_ok_mono) <= MAX_BOOK_STALENESS_FOR_DMS_SEC
            ):
                _refresh_rest_dms(now_ms)
                last_dms_mono = loop_start
            try:
                book = fetch_testnet_l2_snapshot(http, coin)
            except Exception:
                book = None
            if book is not None:
                last_book_ok_mono = time.monotonic()
            if book is None:
                if active_orders:
                    to_cancel_none = [
                        {"coin": coin, "oid": o["oid"]} for o in active_orders.values() if o.get("oid") is not None
                    ]
                    if to_cancel_none:
                        try:
                            c_resps = adapter.cancel_all_open_orders(to_cancel_none)
                        except Exception as exc:
                            c_resps = [{"status": "err", "response": str(exc)}]
                        if _cancel_response_ok(c_resps):
                            quotes_cancelled += len(to_cancel_none)
                            active_orders.clear()
                        elif _cancel_response_confirmed_gone(c_resps):
                            active_orders.clear()
                    else:
                        active_orders.clear()
                    halt_events.append("empty_or_invalid_book")
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
                continue

            ticks_observed += 1
            last_mid = book.mid_px
            _append_monotonic_mid(mids_series, now_ms, book.mid_px)

            # 1. Reconcile fills & ambiguous placements BEFORE popping vanished open orders or quoting
            fill_sync_halt: str | None = None
            if execute_live and account_address:
                uf = fetch_user_fills_checked(http, account_address)
                oo = fetch_open_orders_checked(http, account_address)
                if ambiguous_subs and oo is not None and uf is not None:
                    quotes_placed += _reconcile_ambiguous_submissions(
                        coin,
                        ambiguous_subs,
                        oo=oo,
                        uf=uf,
                        active_orders=active_orders,
                        all_mm_oids=all_mm_oids,
                        started_ms=started_ms,
                    )
                if uf is None:
                    fill_sync_halt = "user_fills_unavailable"
                else:
                    _ingest_rest_fills(uf)
                    if oo is not None:
                        live_oids = {int(o["oid"]) for o in oo if o.get("oid") is not None}
                        for side_k in list(active_orders.keys()):
                            oid = active_orders[side_k].get("oid")
                            if oid is not None and oid not in live_oids:
                                active_orders.pop(side_k, None)
                if ambiguous_subs:
                    fill_sync_halt = fill_sync_halt or "ambiguous_placement_unreconciled"
            else:
                # Dry-run paper touch fills
                for side_k in list(active_orders.keys()):
                    ord_info = active_orders[side_k]
                    if (side_k == "buy" and book.best_ask <= ord_info["px"]) or (
                        side_k == "sell" and book.best_bid >= ord_info["px"]
                    ):
                        ledger.on_fill(side_k, ord_info["px"], ord_info["sz"])
                        fills.append(
                            {
                                "ts_ms": now_ms,
                                "oid": ord_info.get("oid"),
                                "side": side_k,
                                "px": ord_info["px"],
                                "sz": ord_info["sz"],
                                "notional_usd": ord_info["px"] * ord_info["sz"],
                                "crossed": False,
                            }
                        )
                        active_orders.pop(side_k, None)

            # 2. Check session HWM drawdown circuit breaker
            cur_net = ledger.net_pnl_usd(book.mid_px)
            rest_peak_pnl = max(rest_peak_pnl, cur_net)
            if (rest_peak_pnl - cur_net) >= abs(params.max_session_drawdown_usd):
                halt_events.append(f"drawdown_stop:{cur_net - rest_peak_pnl:.2f}$")
                break

            # 3. Compute Avellaneda–Stoikov quotes (with adverse-markout widen & halt circuit breaker)
            sigma_tau = vol_est.update(book.observed_ms, book.mid_px)
            adverse_halt: str | None = None
            tox_mult = 1.0
            if len(fills) >= 3:
                mk5 = _compute_vw_markout(fills[-10:], mids_series, 5_000)
                if mk5 is not None:
                    if mk5 <= params.adverse_markout_halt_bps:
                        adverse_halt = f"adverse_markout_halt:{mk5:.1f}bps"
                    elif mk5 <= params.adverse_markout_widen_bps:
                        tox_mult = 1.5
            tkan_tilt = 0.0
            tkan_decayed = False
            if eff_tkan_engine is not None:
                tkan_tilt, d_snap = eff_tkan_engine.on_tick(book, ts_ms=now_ms, mid_px=book.mid_px)
                tkan_decayed = d_snap.decayed
            dec = compute_as_quotes(
                book,
                spec,
                inventory_sz=ledger.net_sz,
                sigma_tau_bps=sigma_tau,
                params=params,
                toxicity_mult=tox_mult,
                account_position_sz=ledger.start_sz + ledger.net_sz,
                tkan_tilt_bps=tkan_tilt,
                tkan_decayed=tkan_decayed,
            )
            eff_halt = cb_halt_reason or fill_sync_halt or adverse_halt or dec.halt_reason
            if eff_halt:
                halt_events.append(eff_halt)
                to_cancel = [{"coin": coin, "oid": o["oid"]} for o in active_orders.values() if o.get("oid") is not None]
                if to_cancel:
                    try:
                        c_resps = adapter.cancel_all_open_orders(to_cancel, fast=True)
                    except Exception as exc:
                        c_resps = [{"status": "err", "response": str(exc)}]
                    if _cancel_response_ok(c_resps):
                        quotes_cancelled += len(to_cancel)
                        active_orders.clear()
                    elif _cancel_response_confirmed_gone(c_resps):
                        active_orders.clear()
                else:
                    active_orders.clear()
            else:
                half_spreads.append(dec.half_spread_bps)
                sigmas.append(dec.sigma_tau_bps)
                desired = {
                    "buy": (dec.bid_px, dec.bid_sz, dec.bid_reduce_only),
                    "sell": (dec.ask_px, dec.ask_sz, dec.ask_reduce_only),
                }
                for side_k, (d_px, d_sz, d_red) in desired.items():
                    cur_ord = active_orders.get(side_k)
                    cur_tuple = (
                        (cur_ord["px"], cur_ord["sz"], bool(cur_ord.get("reduce_only", False))) if cur_ord else None
                    )
                    if not should_requote_side(
                        d_px,
                        d_sz,
                        cur_tuple,
                        mid_px=book.mid_px,
                        threshold_bps=params.requote_threshold_bps,
                        desired_reduce_only=d_red,
                    ):
                        requotes_skipped += 1
                        continue
                    # Cancel existing side order if present before replacing
                    if cur_ord is not None:
                        if cur_ord.get("oid") is not None:
                            try:
                                c_resps = adapter.cancel_all_open_orders([{"coin": coin, "oid": cur_ord["oid"]}])
                            except Exception as exc:
                                c_resps = [{"status": "err", "response": str(exc)}]
                            if _cancel_response_ok(c_resps):
                                quotes_cancelled += 1
                                active_orders.pop(side_k, None)
                            elif _cancel_response_confirmed_gone(c_resps):
                                active_orders.pop(side_k, None)
                                continue
                            else:
                                continue
                        else:
                            quotes_cancelled += 1
                            active_orders.pop(side_k, None)
                    # Place new passive ALO quote
                    if d_px is not None and d_sz > 0:
                        order = PlannedOrder(
                            coin=coin,
                            side=side_k,
                            limit_px=d_px,
                            sz=d_sz,
                            notional_usd=round(d_px * d_sz, 2),
                            tif="Alo",
                            reduce_only=d_red,
                        )
                        try:
                            resp = adapter.place_alo_order(order)
                        except Exception as exc:
                            resp = {
                                "status": f"ambiguous_exception:{type(exc).__name__}",
                                "response": f"{type(exc).__name__}: {exc}",
                            }
                        oid, status = _extract_order_oid(resp)
                        is_ambig = execute_live and oid is None and _is_ambiguous_order_status(status)
                        if not _is_ambiguous_order_status(status) and not status.startswith("err"):
                            quotes_placed += 1
                        if oid is not None:
                            all_mm_oids.add(oid)
                        if status in {"resting", "simulated_alo"}:
                            active_orders[side_k] = {"oid": oid, "px": d_px, "sz": d_sz, "reduce_only": bool(d_red)}
                        elif is_ambig:
                            ambiguous_subs.append(
                                {
                                    "side": side_k,
                                    "px": float(d_px),
                                    "sz": float(d_sz),
                                    "reduce_only": bool(d_red),
                                    "ts_ms": now_ms,
                                }
                            )
                            halt_events.append(f"ambiguous_placement:{side_k}")
                        if audit_log_path is not None:
                            is_dry = isinstance(adapter, DryRunAdapter) or (
                                isinstance(resp, dict) and resp.get("mode") == "dry_run"
                            )
                            from hl_quant.common.jsonl_log import MM_AUDIT_LOG

                            MM_AUDIT_LOG.append(
                                audit_log_path,
                                [
                                    {
                                        "ts_ms": now_ms,
                                        "mode": "dry_run" if is_dry else "rest_live",
                                        "coin": coin,
                                        "status": status,
                                        "oid": oid,
                                        "order": order.to_dict(),
                                    }
                                ],
                            )

            quote_rows.append(
                {
                    "ts_ms": now_ms,
                    "mid_px": book.mid_px,
                    "fair_px": dec.fair_px,
                    "reservation_px": dec.reservation_px,
                    "sigma_tau_bps": dec.sigma_tau_bps,
                    "q_norm": dec.q_norm,
                    "skew_bps": dec.skew_bps,
                    "half_spread_bps": dec.half_spread_bps,
                    "bid_px": dec.bid_px,
                    "ask_px": dec.ask_px,
                    "inventory_sz": ledger.net_sz,
                    "net_pnl_usd": ledger.net_pnl_usd(book.mid_px),
                }
            )

            if time.monotonic() >= deadline:
                break
            elapsed = time.monotonic() - loop_start
            sleep_for = min(max(0.0, poll_interval_sec - elapsed), max(0.0, deadline - time.monotonic()))
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        # Guaranteed cleanup: cancel every MM order created in this session so nothing is left orphaned.
        cancel_list: list[dict[str, Any]] = []
        if execute_live and account_address:
            oo_final = fetch_open_orders_checked(http, account_address)
            if oo_final is not None:
                _adopt_matching_open_orders_for_cleanup(coin, ambiguous_subs, oo_final, all_mm_oids)
                for o in oo_final:
                    if isinstance(o, dict) and str(o.get("coin")) == coin and o.get("oid") is not None:
                        if int(o["oid"]) in all_mm_oids:
                            cancel_list.append({"coin": coin, "oid": int(o["oid"])})
            else:
                cancel_list = [{"coin": coin, "oid": o["oid"]} for o in active_orders.values() if o.get("oid") is not None]
        else:
            cancel_list = [{"coin": coin, "oid": o.get("oid")} for o in active_orders.values()]
        if cancel_list:
            try:
                c_resps_fin = adapter.cancel_all_open_orders(cancel_list)
                if (not execute_live) or _cancel_response_ok(c_resps_fin):
                    cleanup_cancelled = len(cancel_list)
            except Exception as exc:
                # Intentional broad catch: exchange SDK may raise arbitrary errors; cleanup_cancelled stays 0 on failure.
                logger.warning("mm_cleanup_cancel_failed count=%d: %s", len(cancel_list), safe_exc_summary(exc))

        mm_orders_cleared = True
        if execute_live and account_address:
            mm_orders_cleared = False
            for _attempt in range(2):
                oo_check = fetch_open_orders_checked(http, account_address)
                if oo_check is None:
                    break
                _adopt_matching_open_orders_for_cleanup(coin, ambiguous_subs, oo_check, all_mm_oids)
                leftovers = [
                    {"coin": coin, "oid": int(o["oid"])}
                    for o in oo_check
                    if isinstance(o, dict)
                    and str(o.get("coin")) == coin
                    and o.get("oid") is not None
                    and int(o["oid"]) in all_mm_oids
                ]
                if not leftovers:
                    mm_orders_cleared = True
                    break
                try:
                    adapter.cancel_all_open_orders(leftovers)
                except Exception as exc:
                    # Intentional broad catch: exchange SDK may raise arbitrary errors during leftover cleanup.
                    logger.warning("mm_leftover_cancel_failed count=%d: %s", len(leftovers), safe_exc_summary(exc))

        final_fills_synced = True
        if execute_live and account_address and ledger is not None and (all_mm_oids or ambiguous_subs):
            uf_fin = fetch_user_fills_checked(http, account_address)
            oo_fin_chk = fetch_open_orders_checked(http, account_address) if ambiguous_subs else []
            if uf_fin is None or oo_fin_chk is None:
                final_fills_synced = False
            else:
                if ambiguous_subs:
                    quotes_placed += _reconcile_ambiguous_submissions(
                        coin,
                        ambiguous_subs,
                        oo=oo_fin_chk,
                        uf=uf_fin,
                        active_orders=active_orders,
                        all_mm_oids=all_mm_oids,
                        started_ms=started_ms,
                    )
                _ingest_rest_fills(uf_fin)

        if (
            flatten_on_exit
            and live_init_ok
            and final_fills_synced
            and spec is not None
            and ledger is not None
            and last_mid > 0
            and abs(ledger.net_sz) > 1e-12
        ):
            unwind_sz = round_hl_size(abs(ledger.net_sz), spec.sz_decimals)
            unwind_side = "sell" if ledger.net_sz > 0 else "buy"
            acct_pos = ledger.start_sz + ledger.net_sz
            flat_reduce_only = reduce_only_is_valid(unwind_side, unwind_sz, acct_pos)
            closes_full_acct = flat_reduce_only and abs(unwind_sz - abs(acct_pos)) <= max(
                1e-9, 0.5 * (10.0 ** -spec.sz_decimals)
            )
            min_flat_usd = 0.50 if closes_full_acct else 10.5
            if unwind_sz > 0 and unwind_sz * last_mid >= min_flat_usd and hasattr(adapter, "place_ioc_order"):
                raw_px = last_mid * (0.9975 if unwind_side == "sell" else 1.0025)
                limit_px = round_hl_price(raw_px, spec.sz_decimals, side=unwind_side)
                flat_ord = PlannedOrder(
                    coin=coin,
                    side=unwind_side,
                    limit_px=limit_px,
                    sz=unwind_sz,
                    notional_usd=round(unwind_sz * last_mid, 2),
                    tif="Ioc",
                    reduce_only=flat_reduce_only,
                )
                try:
                    flat_resp = adapter.place_ioc_order(flat_ord)
                    flat_oid = _extract_order_oid(flat_resp)[0]
                    if flat_oid is not None:
                        all_mm_oids.add(flat_oid)
                    filled_sz, filled_px = _extract_ioc_fill(
                        flat_resp, fallback_sz=unwind_sz, fallback_px=last_mid, execute_live=execute_live
                    )
                    if filled_sz > 0:
                        flattened_exit_sz = filled_sz
                        ledger.on_fill(unwind_side, filled_px, filled_sz, fee_usd=filled_sz * filled_px * 4.5e-4)
                        fills.append(
                            {
                                "ts_ms": int(time.time() * 1000),
                                "oid": flat_oid,
                                "side": unwind_side,
                                "px": filled_px,
                                "sz": filled_sz,
                                "notional_usd": filled_sz * filled_px,
                                "crossed": True,
                            }
                        )
                    if audit_log_path is not None:
                        is_dry_flat = (
                            (not execute_live)
                            or isinstance(adapter, DryRunAdapter)
                            or (isinstance(flat_resp, dict) and flat_resp.get("mode") == "dry_run")
                        )
                        from hl_quant.common.jsonl_log import MM_AUDIT_LOG

                        MM_AUDIT_LOG.append(
                            audit_log_path,
                            [
                                {
                                    "ts_ms": int(time.time() * 1000),
                                    "mode": "dry_run" if is_dry_flat else "rest_flatten_ioc",
                                    "action": "rest_flatten_ioc",
                                    "coin": coin,
                                    "oid": _extract_order_oid(flat_resp)[0],
                                    "status": "flatten",
                                    "filled_sz": filled_sz,
                                    "order": flat_ord.to_dict(),
                                }
                            ],
                        )
                except Exception as exc:
                    # Intentional broad catch: exchange SDK may raise arbitrary errors; shutdown must continue to schedule_cancel.
                    logger.warning(
                        "mm_rest_flatten_ioc_failed coin=%s; inventory may remain open: %s",
                        coin,
                        safe_exc_summary(exc),
                    )

        if dead_man_armed and not mm_orders_cleared:
            dms_left_armed = True
        if dead_man_armed and mm_orders_cleared and _supports_scheduled_cancel(adapter):
            try:
                adapter.schedule_cancel(None)
            except Exception as exc:
                # Intentional broad catch: exchange SDK may raise arbitrary errors on dead-man switch reset.
                logger.warning("mm_schedule_cancel_clear_failed: %s", safe_exc_summary(exc))
        if owns_client:
            http.close()

    ended_ms = int(time.time() * 1000)
    maker_vol = sum(f["notional_usd"] for f in fills if not f.get("crossed", False))
    tot_vol = sum(f["notional_usd"] for f in fills)
    assert spec is not None and ledger is not None
    rest_api_reqs = quotes_placed + quotes_cancelled + cleanup_cancelled + dead_man_refreshes
    summary = MMSessionSummary(
        mode="testnet_live_mm" if execute_live else "testnet_dry_run_mm",
        coin=coin,
        started_ms=started_ms,
        ended_ms=ended_ms,
        ticks_observed=ticks_observed,
        quotes_placed=quotes_placed,
        quotes_cancelled=quotes_cancelled,
        requotes_skipped_deadband=requotes_skipped,
        fills_count=len(fills),
        buy_fills=ledger.buy_fills,
        sell_fills=ledger.sell_fills,
        volume_usd=round(ledger.volume_usd, 2),
        maker_share_pct=round(maker_vol / tot_vol * 100.0, 1) if tot_vol > 0 else (100.0 if not fills else 0.0),
        start_inventory_sz=round(start_inv_sz, spec.sz_decimals),
        end_inventory_sz=round(ledger.net_sz, spec.sz_decimals),
        max_abs_inventory_usd=round(ledger.max_abs_inv_usd, 2),
        avg_half_spread_bps=round(float(np.mean(half_spreads)), 2) if half_spreads else 0.0,
        avg_sigma_tau_bps=round(float(np.mean(sigmas)), 2) if sigmas else 0.0,
        realized_spread_pnl_usd=round(ledger.realized_pnl_usd, 4),
        inventory_mtm_pnl_usd=round(ledger.unrealized_pnl_usd(last_mid), 4),
        fees_usd=round(-ledger.fees_usd, 4),
        net_pnl_usd=round(ledger.net_pnl_usd(last_mid), 4),
        vw_markout_5s_bps=_compute_vw_markout(fills, mids_series, 5_000),
        vw_markout_30s_bps=_compute_vw_markout(fills, mids_series, 30_000),
        halt_events=halt_events[:20],
        final_cleanup_cancelled=cleanup_cancelled,
        flattened_exit_sz=round(flattened_exit_sz, spec.sz_decimals),
        dead_man_refreshes=dead_man_refreshes,
        dms_left_armed=dms_left_armed,
        api_requests_per_usd_vol=round(rest_api_reqs / max(ledger.volume_usd, 1.0), 3),
    )
    return summary, pd.DataFrame(fills), pd.DataFrame(quote_rows)


# --------------------------------------------------------------------------- Calibration & Grid Sweep


# --------------------------------------------------------------------------- Live WebSocket MM Loop (v2: Lead-Lag + batchModify + scheduleCancel + Multi-Coin)

BINANCE_FUTURES_STREAM_URL = "wss://fstream.binance.com/stream"


def binance_futures_symbol(coin: str) -> str | None:
    """Map Hyperliquid perp symbol to Binance USD-M Futures symbol (e.g. ``kPEPE`` -> ``1000PEPEUSDT``), or ``None`` for HIP-3 ``dex:SYMBOL`` tickers."""
    if ":" in coin:
        return None
    if len(coin) > 1 and coin.startswith("k") and coin[1].isupper():
        return f"1000{coin[1:].upper()}USDT"
    return f"{coin.upper()}USDT"


async def _binance_lead_reader(
    coins: list[str],
    estimators: dict[str, LeadLagEstimator],
    stop_event: asyncio.Event,
    wakeup_event: asyncio.Event | None = None,
) -> None:
    """Background Binance Futures ``bookTicker`` WS reader with auto-reconnect and ``k*`` mapping."""
    import websockets

    sym_to_coin = {sym: c for c in coins if c and (sym := binance_futures_symbol(c)) is not None}
    if not sym_to_coin:
        return
    streams = "/".join(f"{sym.lower()}@bookTicker" for sym in sym_to_coin)
    url = f"{BINANCE_FUTURES_STREAM_URL}?streams={streams}"
    failures = 0
    while not stop_event.is_set():
        try:
            async with websockets.connect(url, open_timeout=6, ping_interval=20) as ws:
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    failures = 0
                    msg = json.loads(raw)
                    data = msg.get("data") if isinstance(msg, dict) and "data" in msg else msg
                    if not isinstance(data, dict):
                        continue
                    coin = sym_to_coin.get(str(data.get("s", "")).upper())
                    if coin is None:
                        continue
                    bid = float(data.get("b", 0.0) or 0.0)
                    ask = float(data.get("a", 0.0) or 0.0)
                    if bid > 0 and ask >= bid:
                        estimators[coin].update_cex(int(time.time() * 1000), 0.5 * (bid + ask))
                        if wakeup_event is not None:
                            wakeup_event.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            for est in estimators.values():
                est.clear_cex()
            if stop_event.is_set():
                return
            failures += 1
            backoff_s = min(5.0, 0.5 * (2 ** min(failures - 1, 4)))
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff_s)
            except asyncio.TimeoutError:
                continue


_MM_CANCEL_GONE_MARKERS = ("already canceled", "already cancelled", "filled", "never placed")


def _cancel_response_ok(cancel_resps: Any) -> bool:
    """Return True when an explicit cancel confirmed the order was removed without error.

    Returns False when the cancel reported an exchange error (e.g. order already filled/cancelled
    or rate-limited), so failed ``batchModify`` fallback never re-places on stale inventory or
    stacks a duplicate quote on top of an uncancelled resting order.
    """
    if isinstance(cancel_resps, int):
        return cancel_resps > 0
    if not isinstance(cancel_resps, list) or not cancel_resps:
        return False
    for item in cancel_resps:
        if not isinstance(item, dict):
            continue
        if item.get("status") == "err" or item.get("error"):
            return False
        if item.get("mode") == "dry_run":
            continue
        sdk_resp = _unwrap_sdk_response(item)
        if sdk_resp is not None:
            statuses, err_msg = extract_hl_order_statuses(sdk_resp)
            if err_msg is not None:
                return False
            for st in statuses:
                if isinstance(st, dict) and st.get("error"):
                    return False
                if isinstance(st, str) and "error" in st.lower():
                    return False
    return True


def _cancel_response_confirmed_gone(cancel_resps: Any) -> bool:
    """Return True when every cancel status indicates the order was already filled/cancelled/gone.

    Distinguishes an order that is verifiably no longer resting on the book (safe to drop from
    ``active_orders``, unsafe to immediately re-quote before fill ingestion) from an HTTP 429 or
    transport timeout where ``prev_oid`` may STILL rest live on the book (must keep ``prev_oid`` in
    ``active_orders`` so subsequent ticks never stack duplicate orders).
    """
    if not isinstance(cancel_resps, list) or not cancel_resps:
        return False
    saw_gone = False
    for item in cancel_resps:
        if not isinstance(item, dict) or item.get("status") == "err" or item.get("error"):
            return False
        sdk_resp = _unwrap_sdk_response(item)
        if sdk_resp is None:
            return False
        statuses, err_msg = extract_hl_order_statuses(sdk_resp)
        if err_msg is not None or not statuses:
            return False
        for st in statuses:
            if st == "success":
                continue
            if isinstance(st, dict) and st.get("error"):
                err_l = str(st.get("error")).lower()
                if any(m in err_l for m in _MM_CANCEL_GONE_MARKERS):
                    saw_gone = True
                    continue
            return False
    return saw_gone


async def _sync_coin_quotes_atomic(
    coin: str,
    dec: MMQuoteDecision,
    active_orders: dict[str, dict[str, Any]],
    all_mm_oids: set[int],
    adapter: Any,
    *,
    mid_px: float,
    params: ASParams,
    recv_ms: int,
    audit_log_path: Path | None,
    prefer_explicit_cancel: bool = False,
    execute_live: bool = False,
    ambiguous_out: list[dict[str, Any]] | None = None,
    attempts_out: list[int] | None = None,
) -> tuple[int, int, int, int]:
    """Synchronize bid/ask for one coin using HyperCore priority-aware cancel/modify/place.

    HyperCore sorts explicit ``cancel`` ahead of incoming taker IOCs inside a block,
    whereas ``modify`` (``batchModify``) does NOT receive cancel priority. Therefore:
    - Routine calm requotes (``prefer_explicit_cancel=False``) use atomic ``modify_bulk_alo_orders``
      to conserve API rate-limit budget (1 request per 1 USDC traded).
    - Urgent toxic-flow / Binance Lead-Lag defensive moves (``prefer_explicit_cancel=True``)
      bypass ``modify`` and send explicit ``cancel`` first so stale quotes beat incoming snipers,
      then place fresh ``Alo`` quotes.

    Returns ``(placed_cnt, modified_cnt, cancelled_cnt, skipped_cnt)``.
    """
    desired = {
        "buy": (dec.bid_px, dec.bid_sz, dec.bid_reduce_only),
        "sell": (dec.ask_px, dec.ask_sz, dec.ask_reduce_only),
    }
    to_cancel: list[dict[str, Any]] = []
    cancel_sides: list[str] = []
    to_modify: list[tuple[str, int, PlannedOrder]] = []
    to_place: list[tuple[str, PlannedOrder]] = []
    deferred_after_cancel: list[tuple[str, PlannedOrder]] = []
    skipped = 0

    for side_k, (d_px, d_sz, d_red) in desired.items():
        cur_ord = active_orders.get(side_k)
        cur_tuple = (
            (cur_ord["px"], cur_ord["sz"], bool(cur_ord.get("reduce_only", False))) if cur_ord else None
        )
        if not should_requote_side(
            d_px,
            d_sz,
            cur_tuple,
            mid_px=mid_px,
            threshold_bps=params.requote_threshold_bps,
            desired_reduce_only=d_red,
        ):
            skipped += 1
            continue
        if d_px is None or d_sz <= 0:
            if cur_ord is not None:
                if cur_ord.get("oid") is not None:
                    to_cancel.append({"coin": coin, "oid": cur_ord["oid"]})
                    cancel_sides.append(side_k)
                else:
                    active_orders.pop(side_k, None)
            continue
        order = PlannedOrder(
            coin=coin,
            side=side_k,
            limit_px=d_px,
            sz=d_sz,
            notional_usd=round(d_px * d_sz, 2),
            tif="Alo",
            reduce_only=d_red,
        )
        can_use_modify = (
            not prefer_explicit_cancel
            and cur_ord is not None
            and cur_ord.get("oid") is not None
            and hasattr(adapter, "modify_bulk_alo_orders")
        )
        if can_use_modify and cur_ord is not None:
            to_modify.append((side_k, int(cur_ord["oid"]), order))
        else:
            if cur_ord is not None and cur_ord.get("oid") is not None:
                to_cancel.append({"coin": coin, "oid": cur_ord["oid"]})
                cancel_sides.append(side_k)
                deferred_after_cancel.append((side_k, order))
            else:
                if cur_ord is not None:
                    active_orders.pop(side_k, None)
                to_place.append((side_k, order))

    cancelled = 0
    api_attempts = 0
    if to_cancel:
        api_attempts += len(to_cancel)
        try:
            if prefer_explicit_cancel:
                try:
                    cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_cancel, fast=True)
                except TypeError:
                    cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_cancel)
            else:
                cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, to_cancel)
        except Exception as exc:
            cancel_resps = [{"status": "err", "response": str(exc)}]
        if _cancel_response_ok(cancel_resps):
            for side_k in cancel_sides:
                active_orders.pop(side_k, None)
            cancelled += len(to_cancel)
            to_place.extend(deferred_after_cancel)
        elif _cancel_response_confirmed_gone(cancel_resps):
            for side_k in cancel_sides:
                active_orders.pop(side_k, None)

    modified = 0
    if to_modify:
        api_attempts += len(to_modify)
        try:
            mod_resps = await asyncio.to_thread(adapter.modify_bulk_alo_orders, [(oid, o) for _, oid, o in to_modify])
            if not isinstance(mod_resps, list):
                mod_resps = [{"status": "invalid_response", "response": "invalid_modify_response"} for _ in to_modify]
        except Exception as exc:
            mod_resps = [
                {"status": f"ambiguous_exception:{type(exc).__name__}", "response": f"{type(exc).__name__}: {exc}"}
                for _ in to_modify
            ]
        if len(mod_resps) < len(to_modify):
            mod_resps = list(mod_resps) + [
                {"status": "unknown", "response": "missing_modify_status"} for _ in range(len(to_modify) - len(mod_resps))
            ]
        for (side_k, prev_oid, order), resp in zip(to_modify, mod_resps, strict=False):
            new_oid, status = _extract_order_oid(resp)
            if status in {"resting", "simulated_alo"} and new_oid is not None:
                modified += 1
                all_mm_oids.add(new_oid)
                active_orders[side_k] = {
                    "oid": new_oid,
                    "px": order.limit_px,
                    "sz": order.sz,
                    "reduce_only": bool(order.reduce_only),
                }
            elif status == "filled":
                modified += 1
                if new_oid is not None:
                    all_mm_oids.add(new_oid)
                active_orders.pop(side_k, None)
            else:
                # Modify rejected/failed: prev_oid may STILL rest live on the book (e.g. ALO cross
                # rejection, HTTP 429, or transport timeout) OR may have already filled/cancelled.
                # Never pop active_orders[side_k] before cancel confirms removal; otherwise a failed
                # cancel leaves prev_oid resting invisibly and the next tick stacks a duplicate order!
                if new_oid is not None:
                    all_mm_oids.add(new_oid)
                cancel_req = [{"coin": coin, "oid": prev_oid}]
                api_attempts += 1
                try:
                    cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, cancel_req, fast=True)
                except TypeError:
                    try:
                        cancel_resps = await asyncio.to_thread(adapter.cancel_all_open_orders, cancel_req)
                    except Exception as exc:
                        cancel_resps = [{"status": "err", "response": f"{type(exc).__name__}: {exc}"}]
                except Exception as exc:
                    cancel_resps = [{"status": "err", "response": f"{type(exc).__name__}: {exc}"}]
                if _cancel_response_ok(cancel_resps):
                    active_orders.pop(side_k, None)
                    cancelled += 1
                    to_place.append((side_k, order))
                elif _cancel_response_confirmed_gone(cancel_resps):
                    # Order already filled/cancelled (or replaced by a timed-out modify): drop prev_oid and reconcile before re-quoting.
                    active_orders.pop(side_k, None)
                    if execute_live and new_oid is None and _is_ambiguous_order_status(status) and ambiguous_out is not None:
                        ambiguous_out.append(
                            {
                                "side": side_k,
                                "px": float(order.limit_px),
                                "sz": float(order.sz),
                                "reduce_only": bool(order.reduce_only),
                                "ts_ms": recv_ms,
                            }
                        )
            if audit_log_path is not None:
                is_dry = isinstance(adapter, DryRunAdapter) or (
                    isinstance(resp, dict) and resp.get("mode") == "dry_run"
                )
                from hl_quant.common.jsonl_log import MM_AUDIT_LOG

                MM_AUDIT_LOG.append(
                    audit_log_path,
                    [
                        {
                            "ts_ms": recv_ms,
                            "mode": "dry_run" if is_dry else "ws_modify",
                            "action": "ws_modify",
                            "coin": coin,
                            "prev_oid": prev_oid,
                            "oid": new_oid,
                            "status": status,
                            "order": order.to_dict(),
                        }
                    ],
                )

    placed = 0
    if to_place:
        api_attempts += len(to_place)
        if hasattr(adapter, "place_bulk_alo_orders"):
            try:
                pl_resps = await asyncio.to_thread(adapter.place_bulk_alo_orders, [o for _, o in to_place])
                if not isinstance(pl_resps, list):
                    pl_resps = [{"status": "invalid_response", "response": "invalid_bulk_response"} for _ in to_place]
            except Exception as exc:
                pl_resps = [
                    {"status": f"ambiguous_exception:{type(exc).__name__}", "response": f"{type(exc).__name__}: {exc}"}
                    for _ in to_place
                ]
        else:
            pl_resps = []
            for _, o in to_place:
                try:
                    pl_resps.append(await asyncio.to_thread(adapter.place_alo_order, o))
                except Exception as exc:
                    pl_resps.append(
                        {"status": f"ambiguous_exception:{type(exc).__name__}", "response": f"{type(exc).__name__}: {exc}"}
                    )
        if len(pl_resps) < len(to_place):
            pl_resps = list(pl_resps) + [
                {"status": "unknown", "response": "missing_bulk_status"} for _ in range(len(to_place) - len(pl_resps))
            ]
        for (side_k, order), resp in zip(to_place, pl_resps, strict=False):
            oid, status = _extract_order_oid(resp)
            is_ambig = execute_live and oid is None and _is_ambiguous_order_status(status)
            if not _is_ambiguous_order_status(status) and not status.startswith("err"):
                placed += 1
            if oid is not None:
                all_mm_oids.add(oid)
            if status in {"resting", "simulated_alo"}:
                active_orders[side_k] = {
                    "oid": oid,
                    "px": order.limit_px,
                    "sz": order.sz,
                    "reduce_only": bool(order.reduce_only),
                }
            elif is_ambig and ambiguous_out is not None:
                ambiguous_out.append(
                    {
                        "side": side_k,
                        "px": float(order.limit_px),
                        "sz": float(order.sz),
                        "reduce_only": bool(order.reduce_only),
                        "ts_ms": recv_ms,
                    }
                )
            if audit_log_path is not None:
                is_dry = isinstance(adapter, DryRunAdapter) or (
                    isinstance(resp, dict) and resp.get("mode") == "dry_run"
                )
                from hl_quant.common.jsonl_log import MM_AUDIT_LOG

                MM_AUDIT_LOG.append(
                    audit_log_path,
                    [
                        {
                            "ts_ms": recv_ms,
                            "mode": "dry_run" if is_dry else "ws_bulk",
                            "action": "ws_bulk",
                            "coin": coin,
                            "oid": oid,
                            "status": status,
                            "order": order.to_dict(),
                        }
                    ],
                )

    if attempts_out is not None:
        attempts_out.append(api_attempts)
    return placed, modified, cancelled, skipped


async def run_live_mm_ws_session(
    coin: str,
    adapter: ExchangeAdapter,
    *,
    account_address: str | None = None,
    execute_live: bool = False,
    duration_sec: float = 35.0,
    min_action_interval_ms: int = 400,
    flatten_on_exit: bool = False,
    enable_lead_lag: bool = True,
    enable_dead_man_switch: bool = True,
    dead_man_timeout_ms: int = 15_000,
    params: ASParams = ASParams(),
    ws_url: str = TESTNET_WS_URL,
    audit_log_path: Path | None = None,
    data_root: Path | None = None,
    client: httpx.Client | None = None,
    ws_messages: list[dict[str, Any]] | None = None,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_engine: OnlineTKANEngine | None = None,
) -> tuple[MMSessionSummary, pd.DataFrame, pd.DataFrame]:
    """Sub-second WebSocket Avellaneda–Stoikov MM loop (``bbo + l2Book + trades + userFills + orderUpdates``).

    Includes Binance Futures Lead-Lag fair price + toxic-side pull, atomic ``bulk_orders`` /
    ``bulk_modify_orders_new``, native Hyperliquid ``scheduleCancel`` Dead Man's Switch, and
    guaranteed ``finally:`` cancel-all + optional ``flatten_on_exit``.
    """
    res = await run_multi_coin_mm_ws_session(
        [coin],
        adapter,
        account_address=account_address,
        execute_live=execute_live,
        duration_sec=duration_sec,
        min_action_interval_ms=min_action_interval_ms,
        flatten_on_exit=flatten_on_exit,
        enable_lead_lag=enable_lead_lag,
        enable_dead_man_switch=enable_dead_man_switch,
        dead_man_timeout_ms=dead_man_timeout_ms,
        params=params,
        ws_url=ws_url,
        audit_log_path=audit_log_path,
        data_root=data_root,
        client=client,
        ws_messages=ws_messages,
        tkan_forecasters={coin: tkan_forecaster} if tkan_forecaster is not None else None,
        alpha_decay_monitors={coin: alpha_decay_monitor} if alpha_decay_monitor is not None else None,
        tkan_engines={coin: tkan_engine} if tkan_engine is not None else None,
    )
    return res["summaries"][coin], res["fills_df"], res["quotes_df"]


async def run_multi_coin_mm_ws_session(
    coins: list[str],
    adapter: ExchangeAdapter,
    *,
    account_address: str | None = None,
    execute_live: bool = False,
    duration_sec: float = 35.0,
    min_action_interval_ms: int = 400,
    flatten_on_exit: bool = False,
    enable_lead_lag: bool = True,
    enable_dead_man_switch: bool = True,
    dead_man_timeout_ms: int = 15_000,
    params: ASParams = ASParams(),
    ws_url: str = TESTNET_WS_URL,
    audit_log_path: Path | None = None,
    data_root: Path | None = None,
    client: httpx.Client | None = None,
    ws_messages: list[dict[str, Any]] | None = None,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    tkan_engines: dict[str, OnlineTKANEngine] | None = None,
) -> dict[str, Any]:
    """Multi-coin beta-neutral WebSocket Avellaneda–Stoikov MM session in one async event loop.

    Cross-hedges correlated inventory across ``coins`` via ``params.portfolio_beta_coupling``,
    streams concurrent Binance Futures ``bookTicker`` lead-lag fair prices, uses atomic
    ``bulk_orders`` / ``batchModify`` + ``scheduleCancel`` heartbeat, and cleanly cancels
    (and optionally flattens) every coin in ``finally:``.
    """
    coin_list = list(dict.fromkeys(c.strip() for c in coins if c.strip()))
    if not coin_list:
        raise ValueError("coins must be non-empty")

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    started_ms = int(time.time() * 1000)

    specs: dict[str, AssetSpec] = {}
    active_orders: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in coin_list}
    all_mm_oids: dict[str, set[int]] = {c: set() for c in coin_list}
    seen_fill_keys: set[tuple[Any, ...]] = set()
    ledgers: dict[str, _InventoryLedger] = {
        c: _InventoryLedger(maker_fee_bps=params.effective_maker_fee_bps()) for c in coin_list
    }
    eff_tkan_engines: dict[str, OnlineTKANEngine] = {}
    for c in coin_list:
        if tkan_engines and c in tkan_engines and tkan_engines[c] is not None:
            eff_tkan_engines[c] = tkan_engines[c]
        elif tkan_forecasters and c in tkan_forecasters and tkan_forecasters[c] is not None:
            mon = alpha_decay_monitors.get(c) if alpha_decay_monitors else None
            eff_tkan_engines[c] = OnlineTKANEngine(tkan_forecasters[c], mon)
    vol_ests: dict[str, EWMAVolatilityEstimator] = {
        c: EWMAVolatilityEstimator(
            horizon_sec=params.horizon_sec,
            half_life_sec=params.vol_half_life_sec,
            default_sigma_bps=params.default_sigma_bps,
        )
        for c in coin_list
    }
    lead_ests: dict[str, LeadLagEstimator] = {c: LeadLagEstimator() for c in coin_list}
    flow_ests: dict[str, OrderFlowToxicityEstimator] = {
        c: OrderFlowToxicityEstimator(window_sec=params.vpin_window_sec, min_volume_usd=params.vpin_min_volume_usd)
        for c in coin_list
    }
    latest_imb5: dict[str, float] = {c: 0.0 for c in coin_list}
    last_mids: dict[str, float] = {c: 0.0 for c in coin_list}
    last_action_mono: dict[str, float] = {c: 0.0 for c in coin_list}

    stats: dict[str, dict[str, Any]] = {
        c: {
            "ticks": 0,
            "bbo_ticks": 0,
            "placed": 0,
            "modified": 0,
            "cancelled": 0,
            "api_attempts": 0,
            "skipped": 0,
            "lead_pulls": 0,
            "urgent_cancels": 0,
            "vpin_widen_events": 0,
            "rate_limit_throttles": 0,
            "cleanup_cancelled": 0,
            "dms_left_armed": False,
            "flattened_exit_sz": 0.0,
            "half_spreads": [],
            "sigmas": [],
            "mids_series": [],
            "fills": [],
            "halt_events": [],
        }
        for c in coin_list
    }
    quote_rows: list[dict[str, Any]] = []
    dead_man_refreshes = 0
    dead_man_armed = False
    peak_port_net_pnl = 0.0
    lead_stop = asyncio.Event()
    lead_wakeup = asyncio.Event()
    lead_task: asyncio.Task[None] | None = None
    mempool_priority_ok = True
    ambiguous_by_coin: dict[str, list[dict[str, Any]]] = {c: [] for c in coin_list}
    unsynced_fill_oids: dict[int, int] = {}
    ws_fills_unsynced = False
    ws_live_init_ok = True
    cb_guard = CircuitBreakerPollGuard(data_root, execute_live=execute_live, is_entries_halted_fn=_circuit_breaker.is_entries_halted)

    try:
        meta = fetch_testnet_meta(http)
        for c in coin_list:
            if c not in meta:
                raise ValueError(f"coin {c!r} not listed on Hyperliquid Testnet")
            if meta[c].only_isolated:
                raise ValueError(f"refusing to market-make onlyIsolated asset {c!r} ({meta[c].margin_mode})")
            specs[c] = meta[c]

        # Best-effort live funding APR lookup for :59 -> :05 hourly settlement quote-skew overlay
        funding_apr_by_coin: dict[str, float] = {}
        try:
            mc_r = http.post(TESTNET_INFO_URL, json={"type": "metaAndAssetCtxs"})
            if mc_r.status_code == 200 and isinstance(mc_r.json(), list) and len(mc_r.json()) == 2:
                mc_meta, mc_ctxs = mc_r.json()
                for u, ctx in zip(mc_meta.get("universe") or [], mc_ctxs or [], strict=False):
                    u_name = str(u.get("name") or "")
                    if u_name in specs:
                        funding_apr_by_coin[u_name] = float(ctx.get("funding", 0.0) or 0.0) * 24.0 * 365.0 * 100.0
        except Exception:
            funding_apr_by_coin = {}

        if execute_live:
            if account_address:
                # HyperCore mempool cancel/ALO prioritization is ONLY active in Standard account mode;
                # Unified Account / Portfolio Margin disables mempool priority!
                try:
                    ua_r = http.post(TESTNET_INFO_URL, json={"type": "userAbstraction", "user": account_address})
                    if ua_r.status_code == 200 and isinstance(ua_r.json(), str):
                        ua_mode = str(ua_r.json())
                        if ua_mode in {"unifiedAccount", "portfolioMargin"}:
                            mempool_priority_ok = False
                            for c in coin_list:
                                stats[c]["halt_events"].append(f"mempool_priority_disabled:{ua_mode}")
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning(
                        "mm_user_abstraction_fetch_failed; mempool priority not re-verified this run: %s",
                        safe_exc_summary(exc),
                    )
            ch = fetch_clearinghouse_state_checked(http, account_address) if account_address else None
            if ch is None:
                ws_live_init_ok = False
                for c in coin_list:
                    stats[c]["halt_events"].append("init_clearinghouse_unavailable")
            else:
                pos_by_coin = {
                    str((e.get("position") or {}).get("coin")): float((e.get("position") or {}).get("szi", 0.0))
                    for e in (ch.get("assetPositions") or [])
                    if isinstance(e, dict)
                }
                for c in coin_list:
                    ledgers[c] = _InventoryLedger(
                        start_sz=pos_by_coin.get(c, 0.0),
                        maker_fee_bps=params.effective_maker_fee_bps(),
                    )
                    try:
                        await asyncio.to_thread(adapter.set_leverage, c, max(1, min(3, specs[c].max_leverage)), is_cross=True)
                    except Exception as exc:
                        # Intentional broad catch: exchange SDK may raise arbitrary errors; leverage setup is best-effort.
                        logger.warning("mm_set_leverage_failed coin=%s: %s", c, safe_exc_summary(exc))

        async def _refresh_dead_man(now_ms: int) -> None:
            nonlocal dead_man_refreshes, dead_man_armed
            if not (enable_dead_man_switch and _supports_scheduled_cancel(adapter)):
                return
            try:
                resp = await asyncio.to_thread(adapter.schedule_cancel, now_ms + max(6_000, dead_man_timeout_ms))
                inner = resp.get("response") if isinstance(resp, dict) else None
                if (isinstance(resp, dict) and resp.get("status") == "ok") or (isinstance(inner, dict) and inner.get("status") == "ok"):
                    dead_man_refreshes += 1
                    dead_man_armed = True
            except Exception:
                return

        if ws_live_init_ok and enable_dead_man_switch:
            await _refresh_dead_man(int(time.time() * 1000))

        if ws_live_init_ok and enable_lead_lag and ws_messages is None:
            lead_task = asyncio.create_task(_binance_lead_reader(coin_list, lead_ests, lead_stop, lead_wakeup))

        init_mono = time.monotonic()
        last_valid_book_mono: dict[str, float] = {c: init_mono for c in coin_list}
        latest_books: dict[str, L2BookSnapshot] = {}

        def _ingest_live_fill(fl: dict[str, Any], *, default_ts_ms: int, check_session_window: bool = False) -> None:
            c_name = str(fl.get("coin") or "")
            if c_name not in all_mm_oids:
                return
            try:
                f_oid = int(fl.get("oid", -1))
            except (TypeError, ValueError):
                return
            f_time = int(fl.get("time", default_ts_ms) or default_ts_ms)
            if f_oid not in all_mm_oids[c_name]:
                return
            if check_session_window and f_time < started_ms - 5_000:
                return
            f_sz = abs(float(fl.get("sz", 0.0)))
            f_px = float(fl.get("px", 0.0))
            f_side = "buy" if str(fl.get("side")) == "B" else "sell"
            key = _fill_dedup_key(fl, c_name, f_oid, f_side, f_sz, f_time)
            if key in seen_fill_keys:
                return
            seen_fill_keys.add(key)
            unsynced_fill_oids.pop(f_oid, None)
            ledgers[c_name].on_fill(f_side, f_px, f_sz, fee_usd=float(fl.get("fee", 0.0)))
            stats[c_name]["fills"].append(
                {
                    "coin": c_name,
                    "ts_ms": f_time,
                    "oid": f_oid,
                    "side": f_side,
                    "px": f_px,
                    "sz": f_sz,
                    "notional_usd": f_px * f_sz,
                    "crossed": bool(fl.get("crossed", False)),
                }
            )

        async def _handle_message(msg: dict[str, Any], recv_ms: int, *, synthetic_wakeup: bool = False) -> bool:
            channel = msg.get("channel")
            data = msg.get("data")

            if channel == "cexLead" and isinstance(data, dict):
                c_name = str(data.get("coin", ""))
                if c_name in lead_ests:
                    lead_ests[c_name].update_cex(recv_ms, float(data.get("mid", 0.0)))
                return True

            if channel == "userFills" and isinstance(data, dict) and execute_live:
                nonlocal ws_fills_unsynced
                # Process both streaming and reconnect isSnapshot=True fills strictly filtered by all_mm_oids + seen_fill_keys.
                for fl in data.get("fills") or []:
                    if isinstance(fl, dict):
                        _ingest_live_fill(fl, default_ts_ms=recv_ms, check_session_window=False)
                if data.get("isSnapshot") is True:
                    snap_oids = {
                        int(fl["oid"])
                        for fl in (data.get("fills") or [])
                        if isinstance(fl, dict) and fl.get("oid") is not None
                    }
                    for k_oid in list(unsynced_fill_oids.keys()):
                        if k_oid in snap_oids or (recv_ms - unsynced_fill_oids[k_oid]) >= 15_000:
                            unsynced_fill_oids.pop(k_oid, None)
                    ws_fills_unsynced = bool(unsynced_fill_oids)
                elif data.get("fills"):
                    ws_fills_unsynced = bool(unsynced_fill_oids)
                return True

            if channel == "orderUpdates" and isinstance(data, list) and execute_live:
                for upd in data:
                    if not isinstance(upd, dict):
                        continue
                    status_str = str(upd.get("status") or "")
                    ord_obj = upd.get("order") or {}
                    c_name = str(ord_obj.get("coin") or "")
                    oid = ord_obj.get("oid")
                    if c_name in active_orders and oid is not None:
                        oid_int = int(oid)
                        for side_k in list(active_orders[c_name].keys()):
                            if active_orders[c_name][side_k].get("oid") == oid_int:
                                if status_str == "open":
                                    rem_sz = ord_obj.get("sz")
                                    if rem_sz is not None:
                                        rem_val = float(rem_sz)
                                        if rem_val > 0:
                                            active_orders[c_name][side_k]["sz"] = rem_val
                                        else:
                                            active_orders[c_name].pop(side_k, None)
                                            if not any(f.get("oid") == oid_int for f in stats[c_name]["fills"]):
                                                unsynced_fill_oids[oid_int] = recv_ms
                                                ws_fills_unsynced = True
                                else:
                                    active_orders[c_name].pop(side_k, None)
                                    # Hold new quotes until matching userFills updates inventory!
                                    if "fill" in status_str.lower() and not any(
                                        f.get("oid") == oid_int for f in stats[c_name]["fills"]
                                    ):
                                        unsynced_fill_oids[oid_int] = recv_ms
                                        ws_fills_unsynced = True
                return True

            if channel == "trades" and isinstance(data, list):
                for tr in data:
                    if not isinstance(tr, dict):
                        continue
                    c_name = str(tr.get("coin") or "")
                    if c_name not in active_orders:
                        continue
                    t_side = str(tr.get("side", ""))
                    t_px = float(tr.get("px", 0.0))
                    t_sz = abs(float(tr.get("sz", 0.0)))
                    if t_px > 0 and t_sz > 0 and c_name in flow_ests:
                        flow_ests[c_name].update(recv_ms, t_side, t_px * t_sz)
                    if not execute_live:
                        ao = active_orders[c_name]
                        if t_side == "A" and "buy" in ao and t_px <= ao["buy"]["px"]:
                            o = ao.pop("buy")
                            ledgers[c_name].on_fill("buy", o["px"], o["sz"])
                            stats[c_name]["fills"].append({"coin": c_name, "ts_ms": recv_ms, "oid": o.get("oid"), "side": "buy", "px": o["px"], "sz": o["sz"], "notional_usd": o["px"] * o["sz"], "crossed": False})
                        elif t_side == "B" and "sell" in ao and t_px >= ao["sell"]["px"]:
                            o = ao.pop("sell")
                            ledgers[c_name].on_fill("sell", o["px"], o["sz"])
                            stats[c_name]["fills"].append({"coin": c_name, "ts_ms": recv_ms, "oid": o.get("oid"), "side": "sell", "px": o["px"], "sz": o["sz"], "notional_usd": o["px"] * o["sz"], "crossed": False})
                return True

            if channel not in {"bbo", "l2Book"} or not isinstance(data, dict):
                return True
            c_name = str(data.get("coin") or "")
            if c_name not in specs:
                return True

            if channel == "bbo":
                book = parse_bbo_snapshot(c_name, data, prev_imbalance5=latest_imb5[c_name], now_ms=recv_ms)
                if book is None:
                    return True
                if not synthetic_wakeup:
                    stats[c_name]["bbo_ticks"] += 1
            else:
                book = parse_l2_snapshot(c_name, data, now_ms=recv_ms)
                if book is None:
                    return True
                latest_imb5[c_name] = book.imbalance5

            st = stats[c_name]
            if not synthetic_wakeup:
                last_valid_book_mono[c_name] = time.monotonic()
                latest_books[c_name] = book
                st["ticks"] += 1
                last_mids[c_name] = book.mid_px
                _append_monotonic_mid(st["mids_series"], book.observed_ms if execute_live else recv_ms, book.mid_px)

                # Dry-run touch fills
                if not execute_live:
                    ao = active_orders[c_name]
                    for side_k in list(ao.keys()):
                        o = ao[side_k]
                        if (side_k == "buy" and book.best_ask <= o["px"]) or (side_k == "sell" and book.best_bid >= o["px"]):
                            ledgers[c_name].on_fill(side_k, o["px"], o["sz"])
                            st["fills"].append({"coin": c_name, "ts_ms": recv_ms, "oid": o.get("oid"), "side": side_k, "px": o["px"], "sz": o["sz"], "notional_usd": o["px"] * o["sz"], "crossed": False})
                            ao.pop(side_k, None)

            # Reconcile pending ambiguous submissions & unsynced WS fills BEFORE drawdown/markout/quoting
            ws_reconcile_halt: str | None = None
            if execute_live and (ambiguous_by_coin[c_name] or ws_fills_unsynced):
                if not account_address:
                    st["halt_events"].append("ambiguous_placement_halt")
                    return False
                oo_chk = await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                uf_chk = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
                if uf_chk is not None:
                    if oo_chk is not None:
                        for k_coin in coin_list:
                            if ambiguous_by_coin[k_coin]:
                                stats[k_coin]["placed"] += _reconcile_ambiguous_submissions(
                                    k_coin,
                                    ambiguous_by_coin[k_coin],
                                    oo=oo_chk,
                                    uf=uf_chk,
                                    active_orders=active_orders[k_coin],
                                    all_mm_oids=all_mm_oids[k_coin],
                                    started_ms=started_ms,
                                )
                    for fl in uf_chk:
                        _ingest_live_fill(fl, default_ts_ms=recv_ms, check_session_window=True)
                    stale_fill_cutoff = recv_ms - 5_000
                    for u_oid in [oid_k for oid_k, ts_v in unsynced_fill_oids.items() if ts_v <= stale_fill_cutoff]:
                        unsynced_fill_oids.pop(u_oid, None)
                    ws_fills_unsynced = bool(unsynced_fill_oids)
                if ambiguous_by_coin[c_name]:
                    ws_reconcile_halt = "ambiguous_placement_unreconciled"
                elif ws_fills_unsynced:
                    ws_reconcile_halt = "user_fills_unavailable" if uf_chk is None else "unsynced_order_fill_pending"

            # Portfolio-level HWM drawdown circuit breaker (includes realized PnL even before all coins tick)
            nonlocal peak_port_net_pnl
            port_net_pnl = sum(ledgers[k].net_pnl_usd(last_mids[k]) for k in coin_list)
            peak_port_net_pnl = max(peak_port_net_pnl, port_net_pnl)
            if (peak_port_net_pnl - port_net_pnl) >= abs(params.max_session_drawdown_usd):
                st["halt_events"].append(f"portfolio_drawdown_stop:{port_net_pnl - peak_port_net_pnl:.2f}$")
                return False

            sigma_tau = vol_ests[c_name].update(book.observed_ms, book.mid_px)
            lead_imp = lead_ests[c_name].impulse_bps(recv_ms, book.mid_px) if enable_lead_lag else 0.0
            other_inv_usd = sum(ledgers[k].net_sz * last_mids[k] for k in coin_list if k != c_name and last_mids[k] > 0)

            adverse_halt: str | None = None
            tox_mult = 1.0
            mk5_live: float | None = None
            if len(st["fills"]) >= 3:
                mk5_live = _compute_vw_markout(st["fills"][-10:], st["mids_series"], 5_000)
                if mk5_live is not None:
                    if mk5_live <= params.adverse_markout_halt_bps:
                        adverse_halt = f"adverse_markout_halt:{mk5_live:.1f}bps"
                    elif mk5_live <= params.adverse_markout_widen_bps:
                        tox_mult = 1.5
            cur_vpin = flow_ests[c_name].vpin(recv_ms)
            cur_signed_vpin = flow_ests[c_name].signed_vpin(recv_ms)
            if cur_vpin >= params.vpin_widen_threshold:
                tox_mult = max(tox_mult, 1.35)
                st["vpin_widen_events"] += 1

            fund_ov_bps = compute_funding_settlement_overlay_bps(
                recv_ms,
                funding_apr_by_coin.get(c_name, 0.0),
                apr_threshold=params.funding_overlay_apr_threshold,
                skew_bps=params.funding_overlay_skew_bps,
            )
            tkan_tilt = 0.0
            tkan_decayed = False
            eng = eff_tkan_engines.get(c_name)
            if eng is not None:
                if not synthetic_wakeup:
                    tkan_tilt, d_snap = eng.on_tick(book, ts_ms=recv_ms, mid_px=book.mid_px)
                    tkan_decayed = d_snap.decayed
                else:
                    tkan_tilt = eng.last_tilt_bps
                    tkan_decayed = eng.last_decay_snapshot.decayed
            dec = compute_as_quotes(
                book,
                specs[c_name],
                inventory_sz=ledgers[c_name].net_sz,
                sigma_tau_bps=sigma_tau,
                params=params,
                toxicity_mult=tox_mult,
                lead_impulse_bps=lead_imp,
                portfolio_other_inv_usd=other_inv_usd,
                funding_overlay_bps=fund_ov_bps,
                funding_rate_1h_bps=funding_apr_by_coin.get(c_name, 0.0) * (100.0 / 8760.0),
                account_position_sz=ledgers[c_name].start_sz + ledgers[c_name].net_sz,
                signed_vpin=cur_signed_vpin,
                rolling_markout_5s_bps=mk5_live,
                tkan_tilt_bps=tkan_tilt,
                tkan_decayed=tkan_decayed,
            )
            if abs(lead_imp) >= params.lead_pull_bps and params.lead_pull_bps > 0:
                st["lead_pulls"] += 1

            now_mono = time.monotonic()
            # Address-wide adaptive API rate-limit governor (counts all L1 attempts + DMS across all coins)
            api_reqs_live = (
                sum(max(stats[k]["api_attempts"], stats[k]["placed"] + stats[k]["modified"] + stats[k]["cancelled"]) for k in coin_list)
                + dead_man_refreshes
            )
            tot_vol_live = sum(ledgers[k].volume_usd for k in coin_list)
            eff_interval_ms = compute_adaptive_action_interval_ms(
                min_action_interval_ms,
                api_reqs_live,
                tot_vol_live,
                free_buffer_reqs=params.api_budget_free_buffer_reqs,
                is_growth_mode=bool(getattr(specs[c_name], "growth_mode", False)),
            )
            elapsed_ms = (now_mono - last_action_mono[c_name]) * 1000.0
            # Bypass rate-limit when lead-lag demands an urgent adverse-side pull
            urgent_pull = abs(lead_imp) >= params.lead_pull_bps and params.lead_pull_bps > 0
            can_act = urgent_pull or elapsed_ms >= eff_interval_ms or (ws_messages is not None)
            if not can_act and eff_interval_ms > min_action_interval_ms and elapsed_ms >= min_action_interval_ms:
                st["rate_limit_throttles"] += 1

            eff_halt = cb_guard.check(now_mono) or ws_reconcile_halt or adverse_halt or dec.halt_reason
            if eff_halt:
                st["halt_events"].append(eff_halt)
                if any(o.get("oid") is not None for o in active_orders[c_name].values()):
                    await cancel_active_orders_for_cb_halt([c_name], active_orders, stats, last_action_mono, adapter, None, now_mono, cancel_ok_fn=_cancel_response_ok, cancel_gone_fn=_cancel_response_confirmed_gone)
                else:
                    active_orders[c_name].clear()
            elif can_act:
                st["half_spreads"].append(dec.half_spread_bps)
                st["sigmas"].append(dec.sigma_tau_bps)
                # HyperCore grants in-block cancel priority ahead of taker IOCs ONLY to explicit
                # cancel (not modify). Force explicit cancel on Binance lead-lag shocks or toxic flow.
                use_explicit_cancel = bool(urgent_pull or tox_mult > 1.0)
                prev_ambig_len = len(ambiguous_by_coin[c_name])
                att_box: list[int] = []
                pl, md, cn, sk = await _sync_coin_quotes_atomic(
                    c_name,
                    dec,
                    active_orders[c_name],
                    all_mm_oids[c_name],
                    adapter,
                    mid_px=book.mid_px,
                    params=params,
                    recv_ms=recv_ms,
                    audit_log_path=audit_log_path,
                    prefer_explicit_cancel=use_explicit_cancel,
                    execute_live=execute_live,
                    ambiguous_out=ambiguous_by_coin[c_name],
                    attempts_out=att_box,
                )
                for sub_new in ambiguous_by_coin[c_name][prev_ambig_len:]:
                    st["halt_events"].append(f"ambiguous_placement:{sub_new['side']}")
                st["placed"] += pl
                st["modified"] += md
                st["cancelled"] += cn
                st["api_attempts"] += att_box[0] if att_box else (pl + md + cn)
                if use_explicit_cancel and cn > 0:
                    st["urgent_cancels"] += cn
                st["skipped"] += sk
                if pl or md or cn:
                    last_action_mono[c_name] = time.monotonic()

            if not synthetic_wakeup:
                quote_rows.append(
                    {
                        "coin": c_name,
                        "ts_ms": recv_ms,
                        "mid_px": book.mid_px,
                        "fair_px": dec.fair_px,
                        "reservation_px": dec.reservation_px,
                        "sigma_tau_bps": dec.sigma_tau_bps,
                        "lead_impulse_bps": round(lead_imp, 2),
                        "q_norm": dec.q_norm,
                        "skew_bps": dec.skew_bps,
                        "half_spread_bps": dec.half_spread_bps,
                        "bid_px": dec.bid_px,
                        "ask_px": dec.ask_px,
                        "inventory_sz": ledgers[c_name].net_sz,
                        "net_pnl_usd": ledgers[c_name].net_pnl_usd(book.mid_px),
                    }
                )
            return True

        if not ws_live_init_ok:
            pass
        elif ws_messages is not None:
            for idx, msg in enumerate(ws_messages):
                keep = await _handle_message(msg, started_ms + idx * 500)
                if not keep:
                    break
        else:
            import websockets

            deadline = time.monotonic() + max(1.0, duration_sec)
            last_dms = time.monotonic()
            dms_refresh_sec = max(3.0, (dead_man_timeout_ms / 1000.0) * 0.4)
            reconnects = 0
            max_reconnects = 3
            stop_session = False

            while not stop_session and time.monotonic() < deadline:
                try:
                    async with websockets.connect(
                        ws_url, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024
                    ) as ws:
                        subs: list[dict[str, Any]] = []
                        for c in coin_list:
                            subs.extend(
                                [{"type": "bbo", "coin": c}, {"type": "l2Book", "coin": c}, {"type": "trades", "coin": c}]
                            )
                        if execute_live and account_address:
                            subs.append({"type": "userFills", "user": account_address})
                            subs.append({"type": "orderUpdates", "user": account_address})
                        for sub in subs:
                            await ws.send(json.dumps({"method": "subscribe", "subscription": sub}))

                        last_ping = time.monotonic()
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                stop_session = True
                                break
                            now_mono = time.monotonic()
                            if cb_now := cb_guard.check(now_mono):
                                await cancel_active_orders_for_cb_halt(coin_list, active_orders, stats, last_action_mono, adapter, cb_now, now_mono, cancel_ok_fn=_cancel_response_ok, cancel_gone_fn=_cancel_response_confirmed_gone)
                            if now_mono - last_ping >= 25.0:
                                await ws.send(json.dumps({"method": "ping"}))
                                last_ping = now_mono
                            active_dms_coins = [c for c in coin_list if active_orders[c]] or coin_list
                            books_fresh_for_dms = all(
                                (now_mono - last_valid_book_mono[c]) <= MAX_BOOK_STALENESS_FOR_DMS_SEC
                                for c in active_dms_coins
                            )
                            if (
                                enable_dead_man_switch
                                and (now_mono - last_dms) >= dms_refresh_sec
                                and books_fresh_for_dms
                            ):
                                # Extend the DMS only while every active coin has fresh valid two-sided books.
                                await _refresh_dead_man(int(time.time() * 1000))
                                last_dms = now_mono
                            recv_task = asyncio.create_task(ws.recv())
                            wake_task = asyncio.create_task(lead_wakeup.wait())
                            done_tasks, pending_tasks = await asyncio.wait(
                                {recv_task, wake_task},
                                timeout=min(1.5, remaining),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for pt_task in pending_tasks:
                                pt_task.cancel()
                                try:
                                    await pt_task
                                except asyncio.CancelledError:
                                    pass
                                except Exception as exc:
                                    # Intentional broad catch: drain cancelled ws task; errors resurface on next recv.
                                    logger.warning("mm_pending_ws_task_failed: %s", safe_exc_summary(exc))
                            if not done_tasks:
                                continue
                            if wake_task in done_tasks and recv_task not in done_tasks:
                                lead_wakeup.clear()
                                wake_ms = int(time.time() * 1000)
                                wake_mono = time.monotonic()
                                for c_wake, bk_prev in list(latest_books.items()):
                                    if (
                                        active_orders.get(c_wake)
                                        and (wake_mono - last_valid_book_mono[c_wake]) <= MAX_BOOK_STALENESS_FOR_DMS_SEC
                                    ):
                                        re_msg = {
                                            "channel": "bbo",
                                            "data": {
                                                "coin": c_wake,
                                                "time": bk_prev.observed_ms,
                                                "bbo": [
                                                    {"px": str(bk_prev.best_bid), "sz": str(bk_prev.bid_sz1)},
                                                    {"px": str(bk_prev.best_ask), "sz": str(bk_prev.ask_sz1)},
                                                ],
                                            },
                                        }
                                        keep_w = await _handle_message(re_msg, wake_ms, synthetic_wakeup=True)
                                        if not keep_w:
                                            stop_session = True
                                            break
                                continue
                            lead_wakeup.clear()
                            raw = recv_task.result()
                            recv_ms = int(time.time() * 1000)
                            try:
                                msg = json.loads(raw)
                            except ValueError:
                                continue
                            if isinstance(msg, dict):
                                keep = await _handle_message(msg, recv_ms)
                                if not keep:
                                    stop_session = True
                                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    reconnects += 1
                    for c in coin_list:
                        stats[c]["halt_events"].append(f"ws_reconnect:{reconnects}:{type(exc).__name__}")
                    if reconnects > max_reconnects or time.monotonic() >= deadline:
                        break
                    if execute_live and account_address:
                        oo_rc = await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                        uf_rc = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
                        if uf_rc is None and any(all_mm_oids.values()):
                            ws_fills_unsynced = True
                        elif uf_rc is not None:
                            now_rc_ms = int(time.time() * 1000)
                            if oo_rc is not None:
                                for cn in coin_list:
                                    if ambiguous_by_coin[cn]:
                                        stats[cn]["placed"] += _reconcile_ambiguous_submissions(
                                            cn,
                                            ambiguous_by_coin[cn],
                                            oo=oo_rc,
                                            uf=uf_rc,
                                            active_orders=active_orders[cn],
                                            all_mm_oids=all_mm_oids[cn],
                                            started_ms=started_ms,
                                        )
                            for fl in uf_rc:
                                _ingest_live_fill(fl, default_ts_ms=now_rc_ms, check_session_window=True)
                            ws_fills_unsynced = False
                            if oo_rc is not None:
                                live_by_coin: dict[str, set[int]] = {c: set() for c in coin_list}
                                for o in oo_rc:
                                    if isinstance(o, dict) and o.get("oid") is not None:
                                        cn = str(o.get("coin") or "")
                                        if cn in live_by_coin:
                                            live_by_coin[cn].add(int(o["oid"]))
                                for cn in coin_list:
                                    for sk in list(active_orders[cn].keys()):
                                        oid_v = active_orders[cn][sk].get("oid")
                                        if oid_v is not None and int(oid_v) not in live_by_coin[cn]:
                                            active_orders[cn].pop(sk, None)
                    backoff_s = min(0.5 * reconnects, max(0.0, deadline - time.monotonic()))
                    if backoff_s > 0:
                        await asyncio.sleep(backoff_s)

            # Final REST fill reconciliation for any fill arriving right at socket close
            if execute_live and account_address and (any(all_mm_oids.values()) or any(ambiguous_by_coin.values())):
                uf_fin = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
                oo_fin = await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                if uf_fin is None:
                    ws_fills_unsynced = True
                else:
                    now_fin_ms = int(time.time() * 1000)
                    if oo_fin is not None:
                        for cn in coin_list:
                            if ambiguous_by_coin[cn]:
                                stats[cn]["placed"] += _reconcile_ambiguous_submissions(
                                    cn,
                                    ambiguous_by_coin[cn],
                                    oo=oo_fin,
                                    uf=uf_fin,
                                    active_orders=active_orders[cn],
                                    all_mm_oids=all_mm_oids[cn],
                                    started_ms=started_ms,
                                )
                    for fl in uf_fin:
                        _ingest_live_fill(fl, default_ts_ms=now_fin_ms, check_session_window=True)
                    ws_fills_unsynced = False
    finally:
        lead_stop.set()
        if lead_task is not None:
            lead_task.cancel()
            try:
                await lead_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                # Intentional broad catch: shutdown must proceed to the cancel-all cleanup below.
                logger.warning("mm_lead_task_failed: %s", safe_exc_summary(exc))

        # 1. Cancel all resting MM orders across all coins atomically
        cancel_all: list[dict[str, Any]] = []
        cancel_counts_by_coin: dict[str, int] = {c: 0 for c in coin_list}
        if execute_live and account_address:
            oo_final = fetch_open_orders_checked(http, account_address)
            if oo_final is not None:
                for c_name in coin_list:
                    _adopt_matching_open_orders_for_cleanup(
                        c_name, ambiguous_by_coin[c_name], oo_final, all_mm_oids[c_name]
                    )
                for o in oo_final:
                    c_name = str(o.get("coin") or "")
                    if c_name in all_mm_oids and o.get("oid") is not None and int(o["oid"]) in all_mm_oids[c_name]:
                        cancel_all.append({"coin": c_name, "oid": int(o["oid"])})
                        cancel_counts_by_coin[c_name] += 1
            else:
                for c_name in coin_list:
                    for o in active_orders[c_name].values():
                        if o.get("oid") is not None:
                            cancel_all.append({"coin": c_name, "oid": int(o["oid"])})
                            cancel_counts_by_coin[c_name] += 1
        else:
            for c_name in coin_list:
                for o in active_orders[c_name].values():
                    cancel_all.append({"coin": c_name, "oid": o.get("oid")})
                    cancel_counts_by_coin[c_name] += 1
        if cancel_all:
            try:
                c_resps_all = await asyncio.to_thread(adapter.cancel_all_open_orders, cancel_all)
                if (not execute_live) or _cancel_response_ok(c_resps_all):
                    for c_name, c_cnt in cancel_counts_by_coin.items():
                        stats[c_name]["cleanup_cancelled"] += c_cnt
            except Exception as exc:
                # Intentional broad catch: exchange SDK may raise arbitrary errors; cleanup_cancelled stays 0 on failure.
                logger.warning("mm_cleanup_cancel_failed count=%d: %s", len(cancel_all), safe_exc_summary(exc))

        # 1b. Verify nothing of ours is still resting before the exchange-side Dead Man's Switch is
        # disarmed; if a cancel failed (timeout / 429) or verification is impossible, keep the DMS
        # armed so Hyperliquid cancels the leftovers at its trigger time instead of never.
        mm_orders_cleared = True
        if execute_live and account_address:
            mm_orders_cleared = False
            for _attempt in range(2):
                oo_check = fetch_open_orders_checked(http, account_address)
                if oo_check is None:
                    break
                for c_name in coin_list:
                    _adopt_matching_open_orders_for_cleanup(
                        c_name, ambiguous_by_coin[c_name], oo_check, all_mm_oids[c_name]
                    )
                leftovers = [
                    {"coin": str(o.get("coin") or ""), "oid": int(o["oid"])}
                    for o in oo_check
                    if isinstance(o, dict)
                    and o.get("oid") is not None
                    and str(o.get("coin") or "") in all_mm_oids
                    and int(o["oid"]) in all_mm_oids[str(o.get("coin") or "")]
                ]
                if not leftovers:
                    mm_orders_cleared = True
                    break
                try:
                    await asyncio.to_thread(adapter.cancel_all_open_orders, leftovers)
                except Exception as exc:
                    # Intentional broad catch: exchange SDK may raise arbitrary errors during leftover cleanup.
                    logger.warning("mm_leftover_cancel_failed count=%d: %s", len(leftovers), safe_exc_summary(exc))

        # 1c. Final post-cancel REST fill reconciliation BEFORE flatten_on_exit computes unwind_sz
        if execute_live and account_address and (any(all_mm_oids.values()) or any(ambiguous_by_coin.values())):
            uf_post_cancel = await asyncio.to_thread(fetch_user_fills_checked, http, account_address)
            oo_post_cancel = (
                await asyncio.to_thread(fetch_open_orders_checked, http, account_address)
                if any(ambiguous_by_coin.values())
                else []
            )
            if uf_post_cancel is None or oo_post_cancel is None:
                ws_fills_unsynced = True
            else:
                now_post_ms = int(time.time() * 1000)
                for cn in coin_list:
                    if ambiguous_by_coin[cn]:
                        stats[cn]["placed"] += _reconcile_ambiguous_submissions(
                            cn,
                            ambiguous_by_coin[cn],
                            oo=oo_post_cancel,
                            uf=uf_post_cancel,
                            active_orders=active_orders[cn],
                            all_mm_oids=all_mm_oids[cn],
                            started_ms=started_ms,
                        )
                for fl in uf_post_cancel:
                    _ingest_live_fill(fl, default_ts_ms=now_post_ms, check_session_window=True)
                ws_fills_unsynced = False

        # 2. Optional flatten-on-exit per coin (only when initial position & fills are verified)
        if flatten_on_exit and ws_live_init_ok and not ws_fills_unsynced:
            for c_name in coin_list:
                sp = specs.get(c_name)
                mid = last_mids.get(c_name, 0.0)
                net = ledgers[c_name].net_sz
                if sp is None or mid <= 0 or abs(net) <= 1e-12:
                    continue
                unwind_sz = round_hl_size(abs(net), sp.sz_decimals)
                unwind_side = "sell" if net > 0 else "buy"
                # Returning the session delta to zero may *increase* the shared account
                # position (other engines' inventory); reduceOnly would then be rejected.
                acct_pos = ledgers[c_name].start_sz + net
                flat_reduce_only = reduce_only_is_valid(unwind_side, unwind_sz, acct_pos)
                closes_full_acct = flat_reduce_only and abs(unwind_sz - abs(acct_pos)) <= max(
                    1e-9, 0.5 * (10.0 ** -sp.sz_decimals)
                )
                min_flat_usd = 0.50 if closes_full_acct else 10.5
                if unwind_sz > 0 and unwind_sz * mid >= min_flat_usd:
                    raw_px = mid * (0.9975 if unwind_side == "sell" else 1.0025)
                    limit_px = round_hl_price(raw_px, sp.sz_decimals, side=unwind_side)
                    flat_ord = PlannedOrder(
                        coin=c_name,
                        side=unwind_side,
                        limit_px=limit_px,
                        sz=unwind_sz,
                        notional_usd=round(unwind_sz * mid, 2),
                        tif="Ioc",
                        reduce_only=flat_reduce_only,
                    )
                    try:
                        flat_resp = await asyncio.to_thread(adapter.place_ioc_order, flat_ord)
                        flat_oid = _extract_order_oid(flat_resp)[0]
                        if flat_oid is not None:
                            all_mm_oids[c_name].add(flat_oid)
                        filled_sz, filled_px = _extract_ioc_fill(
                            flat_resp, fallback_sz=unwind_sz, fallback_px=mid, execute_live=execute_live
                        )
                        if filled_sz > 0:
                            stats[c_name]["flattened_exit_sz"] = filled_sz
                            ledgers[c_name].on_fill(
                                unwind_side, filled_px, filled_sz, fee_usd=filled_sz * filled_px * 4.5e-4
                            )
                            stats[c_name]["fills"].append(
                                {
                                    "coin": c_name,
                                    "ts_ms": int(time.time() * 1000),
                                    "oid": flat_oid,
                                    "side": unwind_side,
                                    "px": filled_px,
                                    "sz": filled_sz,
                                    "notional_usd": filled_sz * filled_px,
                                    "crossed": True,
                                }
                            )
                        if audit_log_path is not None:
                            # Log the exit IOC so attribution can tell MM flatten fills from foreign ones,
                            # while tagging dry-run simulates as mode="dry_run" so OIDs stay out of live sets.
                            is_dry_flat = (
                                (not execute_live)
                                or isinstance(adapter, DryRunAdapter)
                                or (isinstance(flat_resp, dict) and flat_resp.get("mode") == "dry_run")
                            )
                            from hl_quant.common.jsonl_log import MM_AUDIT_LOG

                            MM_AUDIT_LOG.append(
                                audit_log_path,
                                [
                                    {
                                        "ts_ms": int(time.time() * 1000),
                                        "mode": "dry_run" if is_dry_flat else "ws_flatten_ioc",
                                        "action": "ws_flatten_ioc",
                                        "coin": c_name,
                                        "oid": _extract_order_oid(flat_resp)[0],
                                        "status": "flatten",
                                        "filled_sz": filled_sz,
                                        "order": flat_ord.to_dict(),
                                    }
                                ],
                            )
                    except Exception as exc:
                        # Intentional broad catch: exchange SDK may raise arbitrary errors; shutdown must continue for remaining coins.
                        logger.warning(
                            "mm_ws_flatten_ioc_failed coin=%s; inventory may remain open: %s",
                            c_name,
                            safe_exc_summary(exc),
                        )

        # 3. Disarm Dead Man's Switch so it never consumes a daily trigger on clean shutdown —
        # only once every MM order is confirmed gone (see 1b).
        if dead_man_armed and not mm_orders_cleared:
            for c_name in coin_list:
                stats[c_name]["dms_left_armed"] = True
        if dead_man_armed and mm_orders_cleared and _supports_scheduled_cancel(adapter):
            try:
                await asyncio.to_thread(adapter.schedule_cancel, None)
            except Exception as exc:
                # Intentional broad catch: exchange SDK may raise arbitrary errors on dead-man switch reset.
                logger.warning("mm_schedule_cancel_clear_failed: %s", safe_exc_summary(exc))

        if owns_client:
            http.close()

    ended_ms = int(time.time() * 1000)
    summaries: dict[str, MMSessionSummary] = {}
    all_fills: list[dict[str, Any]] = []
    for c_name in coin_list:
        st = stats[c_name]
        lg = ledgers[c_name]
        sp = specs[c_name]
        mid = last_mids[c_name]
        c_fills = st["fills"]
        all_fills.extend(c_fills)
        maker_vol = sum(f["notional_usd"] for f in c_fills if not f.get("crossed", False))
        tot_vol = sum(f["notional_usd"] for f in c_fills)
        api_reqs = max(st["api_attempts"], st["placed"] + st["modified"] + st["cancelled"]) + st["cleanup_cancelled"] + dead_man_refreshes
        summaries[c_name] = MMSessionSummary(
            mode="testnet_ws_live_mm" if execute_live else "testnet_ws_dry_run_mm",
            coin=c_name,
            started_ms=started_ms,
            ended_ms=ended_ms,
            ticks_observed=st["ticks"],
            quotes_placed=st["placed"],
            quotes_cancelled=st["cancelled"],
            requotes_skipped_deadband=st["skipped"],
            fills_count=len(c_fills),
            buy_fills=lg.buy_fills,
            sell_fills=lg.sell_fills,
            volume_usd=round(lg.volume_usd, 2),
            maker_share_pct=round(maker_vol / tot_vol * 100.0, 1) if tot_vol > 0 else (100.0 if not c_fills else 0.0),
            start_inventory_sz=round(lg.start_sz, sp.sz_decimals),
            end_inventory_sz=round(lg.net_sz, sp.sz_decimals),
            max_abs_inventory_usd=round(lg.max_abs_inv_usd, 2),
            avg_half_spread_bps=round(float(np.mean(st["half_spreads"])), 2) if st["half_spreads"] else 0.0,
            avg_sigma_tau_bps=round(float(np.mean(st["sigmas"])), 2) if st["sigmas"] else 0.0,
            realized_spread_pnl_usd=round(lg.realized_pnl_usd, 4),
            inventory_mtm_pnl_usd=round(lg.unrealized_pnl_usd(mid), 4),
            fees_usd=round(-lg.fees_usd, 4),
            net_pnl_usd=round(lg.net_pnl_usd(mid), 4),
            vw_markout_5s_bps=_compute_vw_markout(c_fills, st["mids_series"], 5_000),
            vw_markout_30s_bps=_compute_vw_markout(c_fills, st["mids_series"], 30_000),
            halt_events=st["halt_events"][:20],
            final_cleanup_cancelled=st["cleanup_cancelled"],
            flattened_exit_sz=st["flattened_exit_sz"],
            bbo_ticks_observed=st["bbo_ticks"],
            quotes_modified=st["modified"],
            lead_pulls=st["lead_pulls"],
            dead_man_refreshes=dead_man_refreshes,
            dms_left_armed=bool(st["dms_left_armed"]),
            urgent_cancels=st["urgent_cancels"],
            api_requests_per_usd_vol=round(api_reqs / max(lg.volume_usd, 1.0), 3),
            vpin_widen_events=st["vpin_widen_events"],
            rate_limit_throttles=st["rate_limit_throttles"],
            mempool_priority_eligible=mempool_priority_ok,
        )

    return {
        "coins": coin_list,
        "summaries": summaries,
        "fills_df": pd.DataFrame(all_fills),
        "quotes_df": pd.DataFrame(quote_rows),
        "dead_man_refreshes": dead_man_refreshes,
    }


# --------------------------------------------------------------------------- Passive Execution Layer (Carry & Stat-Arb)


# --------------------------------------------------------------------------- Reporting


def run_mm_paper_queue_tick(
    data_root: Path,
    *,
    client: httpx.Client | None = None,
    coins: tuple[str, ...] | None = None,
    snapshots: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] | None = None,
    params: ASParams | None = None,
    starting_capital_usd: float = 10_000.0,
    now_ms: int | None = None,
    out_subdir: str = "hl_mm_testnet",
    info_url: str = "https://api.hyperliquid.xyz/info",
    strict_adverse_fills: bool = True,
    cex_mids: dict[str, float] | None = None,
    liq_cascade_biases: dict[str, float] | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    max_calibration_age_hours: float = 6.0,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    quote_refresh_ms: float | None = None,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    deployer_fee_scale_by_coin: Mapping[str, float] | None = None,
    h6_stress_biases: Mapping[str, float] | None = None,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
    price_history_by_coin: Mapping[str, Sequence[Any]] | None = None,
    signed_vpin_by_coin: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run one passive Avellaneda-Stoikov paper MM queue tick and persist ``<out_subdir>/summary.json``."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out_dir = data_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_mm_paper_corrections(out_dir)
    summary_path = out_dir / "summary.json"

    if params is None:
        params = (
            ASParams.retargeted_hip3_growth(hip3_growth_only=True)
            if (coins is None and snapshots is None)
            else ASParams()
        )

    toxic_eviction_enabled = env_bool("HL_MM_TOXIC_EVICTION_ENABLED")
    env_fast_scratch_sec = mm_fast_scratch_sec()
    if env_fast_scratch_sec > 0.0 and params.fast_scratch_age_sec <= 0.0:
        params = replace(params, fast_scratch_age_sec=env_fast_scratch_sec)
    toxic_evicted_coins: dict[str, str] = {}

    prev_doc: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_doc = loaded
        except Exception:
            prev_doc = {}

    cal_map: dict[str, dict[str, Any]] = {}
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_loaded = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_loaded, dict):
                cal_map = cal_loaded
        except Exception:
            cal_map = {}

    tkan_map, tkan_warmup_map = load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json")
    )
    if tkan_forecasters:
        for tm_coin, fc_obj in tkan_forecasters.items():
            if fc_obj is not None and fc_obj.is_fitted:
                tkan_map[str(tm_coin)] = fc_obj
    persisted_monitors = load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")
    monitors_to_save: dict[str, RollingAlphaDecayMonitor] = {}

    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    cur_build_sha = current_build_sha()
    tick_session_bucket = _classify_mm_session_bucket(ts_ms)
    summaries: dict[str, dict[str, Any]] = dict(prev_doc.get("summaries") or {})
    _reset_legacy_quote_lifetimes_on_build_change(
        summaries,
        prev_build_sha=str(prev_doc.get("build_sha") or "").strip(),
        cur_build_sha=cur_build_sha,
        had_prev_doc=bool(prev_doc),
    )
    prev_obs_ms = int(prev_doc.get("observed_at_ms") or 0)
    horizon_s = max(3.0, float(params.horizon_sec))
    own_client = client is None and snapshots is None
    http_client = client or (make_client(timeout=15.0, retries=2) if own_client else None)
    tick_pnl_total = 0.0
    tick_fill_samples: list[tuple[str, int, float, float]] = []
    bus_trades_cache: dict[str, list[tuple[int, float]]] = {}
    bus_raw_trades_by_coin: dict[str, list[Any]] = {}
    bus_snap_path = data_root / "hl_market_data_bus" / "snapshot.json"
    if bus_snap_path.is_file():
        try:
            bus_snap_doc = json.loads(bus_snap_path.read_text(encoding="utf-8"))
            raw_tmap = bus_snap_doc.get("recent_trades_by_coin") if isinstance(bus_snap_doc, dict) else None
            if isinstance(raw_tmap, dict):
                bus_raw_trades_by_coin = {
                    str(c_k): tr_l for c_k, tr_l in raw_tmap.items() if isinstance(tr_l, list)
                }
        except Exception:
            bus_raw_trades_by_coin = {}
    try:
        if coins is not None:
            base_coins = tuple(coins)
        elif snapshots is not None:
            base_coins = tuple(snapshots.keys())
        else:
            adv_share_map = {
                c: float(cm["adverse_fill_share"])
                for c, cm in cal_map.items()
                if isinstance(cm, dict) and cm.get("adverse_fill_share") is not None
            }
            toxic_cal_coins = {
                c
                for c, cm in cal_map.items()
                if isinstance(cm, dict)
                and (cm.get("toxic_at_calibration") is True or (cm.get("calibration_ok") is True and not is_calibration_entry_healthy(cm)))
            }
            if params.hip3_growth_mode and params.maker_fee_bps > 0.0:
                eff_sp_floor = max(2.5, float(params.min_book_spread_bps))
                tkan_ic_map = {
                    c: float(s.get("tkan_alpha_ic") or 0.0)
                    for c, s in summaries.items()
                    if isinstance(s, dict) and s.get("tkan_alpha_ic") is not None
                }
                as_min_map = {
                    c: float(cm.get("implied_min_half_spread_bps") or 0.0)
                    for c, cm in cal_map.items()
                    if isinstance(cm, dict) and is_calibration_entry_healthy(cm)
                }
                r2_fit_map = {
                    c: float(cm["r2_fit"] if cm.get("r2_fit") is not None else 0.0)
                    for c, cm in cal_map.items()
                    if isinstance(cm, dict) and ("r2_fit" in cm or "calibration_ok" in cm)
                }
                base_coins = discover_mm_target_coins(
                    http_client,
                    include_hip3_growth=True,
                    include_mid_liq_alts=False,
                    min_book_spread_bps=eff_sp_floor,
                    hip3_min_book_spread_bps=eff_sp_floor,
                    tkan_ic_by_coin=tkan_ic_map or None,
                    as_min_half_spread_by_coin=as_min_map or None,
                    r2_fit_by_coin=r2_fit_map or None,
                    min_r2_ok=0.5,
                    adverse_fill_share_by_coin=adv_share_map or None,
                    toxic_coins=toxic_cal_coins or None,
                )
            else:
                r2_fit_map = {
                    c: float(cm["r2_fit"] if cm.get("r2_fit") is not None else 0.0)
                    for c, cm in cal_map.items()
                    if isinstance(cm, dict) and ("r2_fit" in cm or "calibration_ok" in cm)
                }
                base_coins = discover_mm_target_coins(
                    http_client,
                    r2_fit_by_coin=r2_fit_map or None,
                    min_r2_ok=0.5,
                    adverse_fill_share_by_coin=adv_share_map or None,
                    toxic_coins=toxic_cal_coins or None,
                )
        uni = resolve_mm_universe(
            data_root=data_root,
            requested_coins=base_coins if coins is not None else None,
            discovered_coins=base_coins if coins is None else (),
            cal_map=cal_map,
            summaries=summaries,
            hip3_growth_mode=params.hip3_growth_mode,
            hip3_growth_only=params.hip3_growth_only,
            maker_fee_bps=params.maker_fee_bps,
            require_fresh_calibration=params.require_fresh_calibration,
            max_calibration_age_hours=max_calibration_age_hours,
            growth_mode_by_coin=growth_mode_by_coin,
            now_ms=ts_ms,
            allow_fresh_fallback=(snapshots is None),
            persist=True,
        )
        eff_coins_list: list[str] = list(uni["active_coins"])
        held_dropped = tuple(
            c
            for c, s in summaries.items()
            if c not in eff_coins_list
            and isinstance(s, dict)
            and abs(float(s.get("inventory_usd") or 0.0)) > 1e-6
        )
        dropped_set = set(held_dropped)
        eval_queue: list[str] = [*eff_coins_list, *held_dropped]
        evaluated_canon: set[str] = set()
        backfilled_liquid_fallbacks: set[str] = set()
        cached_fallback_books: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
        fallback_cursor = 0
        min_active_mm_coins = 2
        idx = 0
        while True:
            if idx >= len(eval_queue):
                if not toxic_eviction_enabled:
                    break
                healthy_active_count = sum(
                    1
                    for c in eff_coins_list
                    if c not in toxic_evicted_coins
                    and isinstance(summaries.get(c), dict)
                    and not bool(summaries[c].get("paused"))
                )
                if healthy_active_count >= min_active_mm_coins:
                    break
                if fallback_cursor >= len(DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS):
                    break
                blocked_toxic_canon: set[str] = {_canonicalize_coin(c).upper() for c in toxic_evicted_coins}
                for prev_c, prev_row in summaries.items():
                    if not isinstance(prev_row, Mapping):
                        continue
                    prev_name = str(prev_row.get("coin") or prev_c).strip()
                    if not prev_name:
                        continue
                    prev_mk60 = prev_row.get("vw_markout_60s_bps")
                    if prev_mk60 is None:
                        prev_mk60 = prev_row.get("realized_vw_markout_60s_bps")
                    prev_tox = evaluate_toxic_coin_eviction(
                        prev_name,
                        vw_markout_60s_bps=float(prev_mk60) if prev_mk60 is not None else 0.0,
                        vw_markout_1s_bps=float(prev_row.get("vw_markout_1s_bps") or 0.0),
                        fills=int(prev_row.get("fills_count") or 0),
                        adverse_fills=int(prev_row.get("adverse_fills_count") or 0),
                    )
                    if prev_tox.evicted:
                        blocked_toxic_canon.add(_canonicalize_coin(prev_name).upper())
                for cal_c, cal_row in cal_map.items():
                    if isinstance(cal_row, Mapping) and (
                        cal_row.get("toxic_at_calibration") is True
                        or cal_row.get("calibration_ok") is False
                        or not is_calibration_entry_healthy(cal_row)
                    ):
                        blocked_toxic_canon.add(_canonicalize_coin(str(cal_c)).upper())
                added_fb = False
                while fallback_cursor < len(DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS):
                    fb_coin = DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS[fallback_cursor]
                    fallback_cursor += 1
                    fb_key = _canonicalize_coin(fb_coin).upper()
                    if not fb_key or fb_key in evaluated_canon or fb_key in blocked_toxic_canon:
                        continue
                    fb_live_gm = growth_mode_by_coin.get(fb_coin) if growth_mode_by_coin is not None else None
                    if not is_hip3_growth_market(fb_coin, growth_mode=fb_live_gm):
                        continue
                    if snapshots is not None:
                        if fb_coin not in snapshots:
                            continue
                        fb_bids, fb_asks = snapshots[fb_coin]
                    else:
                        if http_client is None:
                            continue
                        try:
                            fb_resp = http_client.post(info_url, json={"type": "l2Book", "coin": fb_coin})
                            if fb_resp.status_code != 200 or not isinstance(fb_resp.json(), dict):
                                continue
                            fb_levels = fb_resp.json().get("levels") or [[], []]
                            fb_bids = [
                                (float(lv["px"]), float(lv["sz"]))
                                for lv in (fb_levels[0] or [])[:5]
                                if float(lv.get("px", 0)) > 0
                            ]
                            fb_asks = [
                                (float(lv["px"]), float(lv["sz"]))
                                for lv in (fb_levels[1] or [])[:5]
                                if float(lv.get("px", 0)) > 0
                            ]
                        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                            logger.warning(
                                "mm_fallback_l2book_fetch_failed coin=%s: %s",
                                fb_coin,
                                safe_exc_summary(exc),
                            )
                            continue
                    if not fb_bids or not fb_asks:
                        continue
                    fb_bid, fb_ask = fb_bids[0][0], fb_asks[0][0]
                    fb_mid = 0.5 * (fb_bid + fb_ask)
                    if fb_mid <= 0.0 or fb_ask <= fb_bid:
                        continue
                    fb_spread_bps = (fb_ask - fb_bid) / fb_mid * 1e4
                    fb_half_sp_bps = 0.5 * fb_spread_bps
                    fb_maker_fee = (
                        params.effective_maker_fee_bps() if params.hip3_growth_mode else HIP3_GROWTH_MAKER_FEE_BPS
                    )
                    min_healthy_spread_bps = max(0.8, 2.0 * fb_maker_fee + 0.5)
                    max_healthy_half_bps = max(25.0, float(params.max_quoting_half_spread_hard_cap_bps or 20.0))
                    if fb_spread_bps < min_healthy_spread_bps or fb_half_sp_bps > max_healthy_half_bps:
                        continue
                    cached_fallback_books[fb_coin] = (fb_bids, fb_asks)
                    backfilled_liquid_fallbacks.add(fb_coin)
                    if fb_coin not in eff_coins_list:
                        eff_coins_list.append(fb_coin)
                    eval_queue.append(fb_coin)
                    added_fb = True
                    break
                if not added_fb:
                    break
            coin = eval_queue[idx]
            idx += 1
            evaluated_canon.add(_canonicalize_coin(coin).upper())
            is_liquid_fallback = coin in backfilled_liquid_fallbacks
            is_dropped = coin in dropped_set
            coin_live_gm = growth_mode_by_coin.get(coin) if growth_mode_by_coin is not None else None
            coin_hip3_growth = bool(
                (params.hip3_growth_mode or is_liquid_fallback)
                and is_hip3_growth_market(coin, growth_mode=coin_live_gm)
            )
            coin_dfs = (
                float(deployer_fee_scale_by_coin[coin])
                if (deployer_fee_scale_by_coin is not None and coin in deployer_fee_scale_by_coin)
                else params.deployer_fee_scale
            )
            coin_params = (
                params
                if (coin_hip3_growth == params.hip3_growth_mode and coin_dfs == params.deployer_fee_scale)
                else replace(params, hip3_growth_mode=coin_hip3_growth, deployer_fee_scale=coin_dfs)
            )
            eff_maker_fee = coin_params.effective_maker_fee_bps()
            eff_fee_floor = eff_maker_fee + coin_params.min_edge_bps
            base_min_half = (
                eff_fee_floor
                if (coin_hip3_growth and eff_fee_floor <= coin_params.min_half_spread_bps)
                else max(coin_params.min_half_spread_bps, eff_fee_floor)
            )
            if coin in cached_fallback_books:
                bids, asks = cached_fallback_books[coin]
            elif snapshots is not None:
                if coin not in snapshots:
                    continue
                bids, asks = snapshots[coin]
            else:
                assert http_client is not None
                resp = http_client.post(info_url, json={"type": "l2Book", "coin": coin})
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    continue
                levels = resp.json().get("levels") or [[], []]
                bids = [(float(lv["px"]), float(lv["sz"])) for lv in (levels[0] or [])[:5] if float(lv.get("px", 0)) > 0]
                asks = [(float(lv["px"]), float(lv["sz"])) for lv in (levels[1] or [])[:5] if float(lv.get("px", 0)) > 0]
            if not bids or not asks:
                continue
            best_bid, best_ask = bids[0][0], asks[0][0]
            mid = 0.5 * (best_bid + best_ask)
            if mid <= 0.0:
                continue
            # Everything after the book fetch for this coin runs in a nested function so pyright analyses it once
            # instead of re-inferring ~900 lines on every pass over this loop's back edge (84 s -> a few seconds
            # per check). Pure restructuring: same statements, same order, rebinding the three enclosing locals below.
            def _quote_and_settle_coin() -> None:
                nonlocal coin_params, is_dropped, tick_pnl_total

                book_half_sp_bps = (best_ask - best_bid) / mid * 1e4 * 0.5
                cal_coin = cal_map[coin] if isinstance(cal_map.get(coin), dict) else None
                cal_ok = bool(cal_coin and is_calibration_entry_healthy(cal_coin))
                cal_min_half = float(cal_coin.get("implied_min_half_spread_bps") or 0.0) if cal_ok and cal_coin is not None else 0.0
                raw_cal_adv = float((cal_coin or {}).get("adverse_term_bps") or 0.0)
                cal_adverse_cap = raw_cal_adv if (cal_ok or (cal_coin is not None and raw_cal_adv > 0.0)) else 1.0
                cal_obs_ms = int((cal_coin or {}).get("observed_at_ms") or 0)
                if cal_coin is not None and cal_obs_ms > 0 and ts_ms >= cal_obs_ms:
                    cal_age_min: float | None = round((ts_ms - cal_obs_ms) / 60_000.0, 2)
                    cal_stale = bool(cal_age_min > max_calibration_age_hours * 60.0)
                else:
                    cal_age_min = None
                    cal_stale = bool(cal_coin is not None)
                prev_s = dict(summaries.get(coin) or {})

                # 1. CEX Lead-Lag estimator (persisted rolling basis across ticks)
                raw_cex_mid = (cex_mids or {}).get(coin)
                lead_active = raw_cex_mid is not None and math.isfinite(float(raw_cex_mid)) and float(raw_cex_mid) > 0.0
                prev_basis_bps = prev_s.get("lead_basis_bps")
                prev_basis_ms = int(prev_s.get("lead_basis_updated_ms") or 0)
                if lead_active and raw_cex_mid is not None:
                    lead_est = LeadLagEstimator()
                    if prev_basis_bps is not None:
                        lead_est._basis_bps = float(prev_basis_bps)
                        lead_est._last_update_ms = prev_basis_ms if prev_basis_ms > 0 else ts_ms
                    lead_est.update_cex(ts_ms, float(raw_cex_mid))
                    lead_impulse_bps = lead_est.impulse_bps(ts_ms, mid)
                    new_lead_basis_bps: float | None = lead_est._basis_bps
                else:
                    lead_impulse_bps = 0.0
                    new_lead_basis_bps = float(prev_basis_bps) if prev_basis_bps is not None else None
                lead_pulled = bool(lead_active and params.lead_pull_bps > 0 and abs(lead_impulse_bps) >= params.lead_pull_bps)

                prev_fills_for_widen = int(prev_s.get("fills_count") or 0)
                prev_mk_for_widen = float(prev_s["ewma_markout_bps"] if prev_s.get("ewma_markout_bps") is not None else (prev_s.get("vw_markout_5s_bps") or 0.0))
                online_adverse_widen_bps = (
                    min(25.0, abs(prev_mk_for_widen) * min(1.0, (prev_fills_for_widen - 5) / 20.0))
                    if (prev_fills_for_widen >= 6 and prev_mk_for_widen < 0.0)
                    else 0.0
                )
                cal_recorded_fee = (
                    float(cal_coin["maker_fee_bps"])
                    if (cal_coin is not None and cal_coin.get("maker_fee_bps") is not None)
                    else float(coin_params.maker_fee_bps)
                )
                eff_cal_min = max(0.0, cal_min_half - max(0.0, cal_recorded_fee - eff_maker_fee)) if cal_ok else 0.0
                eff_min_edge = (
                    min(float(coin_params.min_edge_bps), 0.25)
                    if (coin_hip3_growth and coin_params.fee_scale_min_book_spread)
                    else float(coin_params.min_edge_bps)
                )
                min_required_half = max(base_min_half, eff_cal_min + eff_min_edge) if cal_ok else base_min_half
                eff_cal_floor = min_required_half if cal_ok else 0.0
                depth_tox_bps = interpolate_depth_toxicity_bps(min_required_half, (cal_coin or {}).get("toxicity_by_depth_bps"))
                tox_floor_bps = (eff_maker_fee + depth_tox_bps) if depth_tox_bps > 0.0 else 0.0
                half_sp_bps = max(min_required_half, book_half_sp_bps, tox_floor_bps) + online_adverse_widen_bps
                coin_liq_bias = float((liq_cascade_biases or {}).get(coin) or 0.0)
                bid_sz1 = float(bids[0][1])
                ask_sz1 = float(asks[0][1])
                denom_sz1 = max(bid_sz1 + ask_sz1, 1e-12)
                micro_px = (best_bid * ask_sz1 + best_ask * bid_sz1) / denom_sz1
                bid_sum5 = sum(float(lv[1]) for lv in bids[:5])
                ask_sum5 = sum(float(lv[1]) for lv in asks[:5])
                imb5 = (bid_sum5 - ask_sum5) / max(bid_sum5 + ask_sum5, 1e-12)
                l2_snap = L2BookSnapshot(
                    coin=coin,
                    observed_ms=ts_ms,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    bid_sz1=bid_sz1,
                    ask_sz1=ask_sz1,
                    imbalance5=imb5,
                    mid_px=mid,
                    microprice=micro_px,
                    book_spread_bps=book_half_sp_bps * 2.0,
                )
                prev_inv_usd = float(prev_s.get("inventory_usd") or 0.0)
                coin_prev_obs_ms = int(prev_s.get("observed_at_ms") or prev_obs_ms)
                prev_tkan_state_raw = prev_s.get("tkan_state")
                tkan_state_last_ms = (
                    int(prev_tkan_state_raw.get("last_tick_ms") or 0)
                    if isinstance(prev_tkan_state_raw, dict)
                    else 0
                )
                tkan_prev_obs_ms = int(prev_s.get("tkan_observed_at_ms") or tkan_state_last_ms or coin_prev_obs_ms)
                tkan_gap_ms = (ts_ms - tkan_prev_obs_ms) if (tkan_prev_obs_ms > 0 and ts_ms > tkan_prev_obs_ms) else 0
                tkan_fc = tkan_map.get(coin)
                tkan_mon = alpha_decay_monitors.get(coin) if alpha_decay_monitors else None
                tkan_tilt_bps = 0.0
                tkan_alpha_ic = 0.0
                tkan_confidence_scale = 1.0
                tkan_decayed = False
                tkan_warmup_pct = 0.0
                tkan_state_out: dict[str, Any] | None = None
                raw_hist_inf = prev_s.get("tkan_inference_latencies_us")
                hist_inf_us = [
                    float(x)
                    for x in (raw_hist_inf if isinstance(raw_hist_inf, list) else [])
                    if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0
                ]
                if not is_dropped and tkan_fc is not None and tkan_fc.is_fitted:
                    eng = OnlineTKANEngine(tkan_fc, tkan_mon)
                    prev_tkan_state = prev_s.get("tkan_state")
                    if isinstance(prev_tkan_state, dict):
                        if tkan_mon is not None:
                            eng.load_state_dict({k: v for k, v in prev_tkan_state.items() if k != "monitor"})
                        else:
                            eng.load_state_dict(prev_tkan_state)
                    if tkan_mon is None and coin in persisted_monitors and not eng.state_reset_for_new_model:
                        p_mon = persisted_monitors[coin]
                        p_mon_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
                        p_mon_compatible = not (p_mon_hash and eng.model_hash and p_mon_hash != eng.model_hash)
                        if p_mon_compatible and len(p_mon._pairs) > len(eng.monitor._pairs):
                            if eng.model_hash:
                                p_mon.model_hash = eng.model_hash
                            eng.monitor = p_mon
                            eng._last_decay_snap = p_mon.snapshot()
                    warmup_pairs = tkan_warmup_map.get(coin)
                    if warmup_pairs and len(eng.monitor._pairs) < eng.monitor.min_samples:
                        for p_val, r_val in warmup_pairs:
                            eng.monitor.update(p_val, r_val)
                        eng._last_decay_snap = eng.monitor.snapshot()
                    if eng.model_hash:
                        eng.monitor.model_hash = eng.model_hash
                    if tkan_gap_ms > eng.max_horizon_ms:
                        # Sparse snapshot (e.g. 15m paper tick): skip +5s inference/decay update to avoid horizon mismatch.
                        eng._pending.clear()
                        eng._lag_buf.clear()
                        eng._last_lag_bucket = -1
                        eng._last_tick_ms = ts_ms
                        d_snap = eng.monitor.snapshot()
                        tkan_tilt_bps = 0.0
                        tkan_alpha_ic = float(d_snap.rolling_ic)
                        tkan_confidence_scale = float(d_snap.confidence_scale)
                        tkan_decayed = bool(d_snap.decayed)
                        tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
                        tkan_state_out = eng.to_dict()
                    else:
                        t_inf0_ns = time.perf_counter_ns()
                        tkan_tilt_bps, d_snap = eng.on_tick(l2_snap, ts_ms=ts_ms, mid_px=mid)
                        hist_inf_us.append(round(max(0.01, (time.perf_counter_ns() - t_inf0_ns) / 1_000.0), 3))
                        hist_inf_us = hist_inf_us[-64:]
                        tkan_alpha_ic = float(d_snap.rolling_ic)
                        tkan_confidence_scale = float(d_snap.confidence_scale)
                        tkan_decayed = bool(d_snap.decayed)
                        tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
                        tkan_state_out = eng.to_dict()
                    monitors_to_save[coin] = eng.monitor
                elif tkan_mon is not None:
                    d_snap = tkan_mon.snapshot()
                    tkan_alpha_ic = float(d_snap.rolling_ic)
                    tkan_confidence_scale = float(d_snap.confidence_scale)
                    tkan_decayed = bool(d_snap.decayed)
                    tkan_warmup_pct = round(min(100.0, len(tkan_mon._pairs) / max(1, tkan_mon.min_samples) * 100.0), 1)
                    monitors_to_save[coin] = tkan_mon

                raw_fund_apr = (funding_apr_by_coin or {}).get(coin, 0.0)
                try:
                    coin_funding_apr = float(raw_fund_apr) if raw_fund_apr is not None else 0.0
                except (TypeError, ValueError):
                    coin_funding_apr = 0.0
                if not math.isfinite(coin_funding_apr):
                    coin_funding_apr = 0.0
                coin_funding_1h_bps = coin_funding_apr * (100.0 / 8760.0)
                coin_funding_overlay_bps = compute_funding_settlement_overlay_bps(
                    ts_ms,
                    coin_funding_apr,
                    apr_threshold=coin_params.funding_overlay_apr_threshold,
                    skew_bps=coin_params.funding_overlay_skew_bps,
                )

                ref_med_half_bps = (
                    0.5 * float(prev_s.get("median_book_spread_bps") or 0.0)
                    if float(prev_s.get("median_book_spread_bps") or 0.0) > 0.0
                    else book_half_sp_bps
                )
                eff_max_quote_half = coin_params.effective_max_quoting_half_spread_bps(ref_med_half_bps)

                (
                    adv_should_pause,
                    next_adv_pause_since_ms,
                    eff_prev_ewma_mk,
                    adv_tox_mult,
                    adv_size_scale,
                    next_adv_recovery_until,
                ) = _resolve_adverse_markout_pause_state(
                    prev_s=prev_s,
                    ts_ms=ts_ms,
                    prev_fills=prev_fills_for_widen,
                    prev_mk=prev_mk_for_widen,
                    tkan_alpha_ic=tkan_alpha_ic,
                    coin_params=coin_params,
                )
                cal_sigma_tau = float((cal_coin or {}).get("empirical_sigma_tau_bps") or coin_params.default_sigma_bps)
                prev_mid_vol = float(prev_s.get("last_mid_px") or mid)
                raw_dt_ms_vol = (ts_ms - coin_prev_obs_ms) if (coin_prev_obs_ms > 0 and ts_ms > coin_prev_obs_ms) else 0
                prev_ewma_sig_1s = float(prev_s.get("ewma_sigma_1s_bps") or (cal_sigma_tau / math.sqrt(horizon_s)))
                # A split is a re-denomination, not volatility: keep it out of the sigma EWMA and the MTM below.
                price_jump = is_corporate_action_price_jump(coin, prev_mid_vol, mid)
                if raw_dt_ms_vol > 0 and prev_mid_vol > 0.0 and not price_jump:
                    vol_dt_s = max(0.25, min(3600.0, raw_dt_ms_vol / 1000.0))
                    inst_sig_1s = abs((mid - prev_mid_vol) / prev_mid_vol * 1e4) / math.sqrt(vol_dt_s)
                    new_ewma_sig_1s = 0.75 * prev_ewma_sig_1s + 0.25 * min(50.0, inst_sig_1s)
                else:
                    new_ewma_sig_1s = prev_ewma_sig_1s
                coin_sigma_tau = max(cal_sigma_tau, new_ewma_sig_1s * math.sqrt(horizon_s))
                sess_vol_mult, sess_vol_pause = _resolve_session_vol_throttle(
                    ts_ms,
                    coin_sigma_tau,
                    coin_params,
                    baseline_sigma_tau_bps=cal_sigma_tau,
                    coin=coin,
                )
                eff_tox_mult = max(1.0, adv_tox_mult)
                if adv_size_scale < 0.999:
                    eff_order_usd = max(coin_params.min_order_usd, round(coin_params.base_order_usd * adv_size_scale, 2))
                    coin_params = replace(coin_params, base_order_usd=eff_order_usd)

                coin_h6_bias = float((h6_stress_biases or {}).get(coin) or 0.0)
                prev_inv_open_ms = (
                    int(prev_s.get("inventory_open_ts_ms") or prev_s.get("observed_at_ms") or prev_obs_ms or 0)
                    if abs(prev_inv_usd) > 1e-6
                    else 0
                )
                inv_age_sec = (
                    max(0.0, (ts_ms - prev_inv_open_ms) / 1000.0)
                    if (abs(prev_inv_usd) > 1e-6 and prev_inv_open_ms > 0 and ts_ms >= prev_inv_open_ms)
                    else 0.0
                )
                coin_signed_vpin = 0.0
                if signed_vpin_by_coin is not None and coin in signed_vpin_by_coin:
                    try:
                        sv_raw = float(signed_vpin_by_coin[coin])
                        if math.isfinite(sv_raw):
                            coin_signed_vpin = max(-1.0, min(1.0, sv_raw))
                    except (TypeError, ValueError):
                        coin_signed_vpin = 0.0
                elif bus_raw_trades_by_coin:
                    raw_tr_list = bus_raw_trades_by_coin.get(coin)
                    if raw_tr_list:
                        vpin_est = OrderFlowToxicityEstimator(
                            window_sec=coin_params.vpin_window_sec,
                            min_volume_usd=coin_params.vpin_min_volume_usd,
                        )
                        for tr in raw_tr_list:
                            if not isinstance(tr, Mapping):
                                continue
                            try:
                                t_ms_v = int(tr.get("time") or tr.get("ts_ms") or 0)
                                t_px_v = float(tr.get("px") or 0.0)
                                t_sz_v = abs(float(tr.get("sz") or 0.0))
                            except (TypeError, ValueError):
                                continue
                            if t_ms_v > 0 and t_px_v > 0.0 and t_sz_v > 0.0:
                                vpin_est.update(t_ms_v, str(tr.get("side") or ""), t_px_v * t_sz_v)
                        coin_signed_vpin = vpin_est.signed_vpin(ts_ms)
                dec = compute_as_quotes(
                    l2_snap,
                    AssetSpec(coin=coin, sz_decimals=4, max_leverage=25, growth_mode=coin_hip3_growth),
                    inventory_sz=prev_inv_usd / mid,
                    sigma_tau_bps=coin_sigma_tau,
                    params=coin_params,
                    toxicity_mult=eff_tox_mult,
                    lead_impulse_bps=lead_impulse_bps,
                    funding_overlay_bps=coin_funding_overlay_bps,
                    funding_rate_1h_bps=coin_funding_1h_bps,
                    signed_vpin=coin_signed_vpin,
                    rolling_markout_5s_bps=eff_prev_ewma_mk if prev_s.get("ewma_markout_bps") is not None else None,
                    tkan_tilt_bps=tkan_tilt_bps,
                    tkan_decayed=tkan_decayed,
                    liq_cascade_bias=coin_liq_bias,
                    depth_toxicity_bps=depth_tox_bps,
                    calibrated_min_half_spread_bps=eff_cal_floor,
                    rolling_median_half_spread_bps=ref_med_half_bps,
                    session_vol_mult=sess_vol_mult,
                    btc_dvol=btc_dvol,
                    btc_dvol_24h_ratio=btc_dvol_24h_ratio,
                    h6_stress_bias=coin_h6_bias,
                    ewma_sigma_1s_bps=new_ewma_sig_1s,
                    inventory_age_sec=inv_age_sec,
                    session_bucket=tick_session_bucket,
                    tkan_alpha_ic=tkan_alpha_ic if tkan_fc is not None else None,
                )
                bid_quote_dist_bps = (
                    max(0.0, (mid - dec.bid_px) / mid * 1e4) if (dec.bid_px is not None and mid > 0.0) else None
                )
                ask_quote_dist_bps = (
                    max(0.0, (dec.ask_px - mid) / mid * 1e4) if (dec.ask_px is not None and mid > 0.0) else None
                )
                if bid_quote_dist_bps is not None and ask_quote_dist_bps is not None:
                    quoted_half_sp_bps = 0.5 * (bid_quote_dist_bps + ask_quote_dist_bps)
                elif bid_quote_dist_bps is not None:
                    quoted_half_sp_bps = bid_quote_dist_bps
                elif ask_quote_dist_bps is not None:
                    quoted_half_sp_bps = ask_quote_dist_bps
                else:
                    quoted_half_sp_bps = max(0.0, float(dec.half_spread_bps))
                floor_half_sp_bps = half_sp_bps
                if quoted_half_sp_bps > half_sp_bps:
                    half_sp_bps = quoted_half_sp_bps

                non_hip3_excluded = bool(
                    coin_params.hip3_growth_only
                    and not coin_hip3_growth
                    and coin_params.maker_fee_bps > 0.0
                )
                if non_hip3_excluded and abs(prev_inv_usd) > 1e-6:
                    is_dropped = True

                tox_evict_reason: str | None = None
                if toxic_eviction_enabled:
                    prev_mk60_raw = prev_s.get("vw_markout_60s_bps")
                    if prev_mk60_raw is None:
                        prev_mk60_raw = prev_s.get("realized_vw_markout_60s_bps")
                    tox_dec = evaluate_toxic_coin_eviction(
                        coin,
                        vw_markout_60s_bps=float(prev_mk60_raw) if prev_mk60_raw is not None else 0.0,
                        vw_markout_1s_bps=float(prev_s.get("vw_markout_1s_bps") or 0.0),
                        fills=int(prev_s.get("fills_count") or 0),
                        adverse_fills=int(prev_s.get("adverse_fills_count") or 0),
                    )
                    if tox_dec.evicted:
                        toxic_evicted_coins[coin] = tox_dec.reason
                        tox_evict_reason = f"toxic_coin_evicted:{tox_dec.reason}"

                pause_reason: str | None = None
                if is_dropped:
                    pause_reason = "dropped_from_universe_unwind"
                elif tox_evict_reason is not None:
                    pause_reason = tox_evict_reason
                elif coin_params.require_fresh_calibration and (not is_liquid_fallback) and (cal_coin is None or cal_age_min is None):
                    pause_reason = "missing_calibration"
                elif coin_params.require_fresh_calibration and (not is_liquid_fallback) and cal_stale:
                    pause_reason = f"stale_calibration:{cal_age_min:.1f}m>{max_calibration_age_hours * 60.0:.0f}m"
                elif coin_params.require_fresh_calibration and (not is_liquid_fallback or cal_coin is not None) and not cal_ok:
                    pause_reason = "uncalibrated_kappa_fit"
                elif dec.halt_reason:
                    pause_reason = dec.halt_reason
                elif sess_vol_pause is not None:
                    pause_reason = sess_vol_pause
                elif eff_max_quote_half > 0.0 and floor_half_sp_bps > eff_max_quote_half:
                    pause_reason = "wide_spread_adverse_pause"
                elif adv_should_pause:
                    pause_reason = f"adverse_markout_pause:{prev_mk_for_widen:.2f}bps<={coin_params.paper_adverse_pause_bps:.2f}bps"

                prev_mid = float(prev_s.get("last_mid_px") or mid)
                if price_jump:
                    # Re-denominated mark (split): rebase without MTM and sit out this tick.
                    prev_mid = mid
                    if pause_reason is None:
                        pause_reason = PRICE_DISCONTINUITY_REBASE_REASON
                raw_dt_ms =(ts_ms - coin_prev_obs_ms) if (coin_prev_obs_ms > 0 and ts_ms > coin_prev_obs_ms) else 0
                coin_dt_s = max(5.0, raw_dt_ms / 1000.0) if raw_dt_ms > 0 else horizon_s
                arrival_window_s = (
                    min(horizon_s, max(0.05, raw_dt_ms / 1000.0))
                    if (raw_dt_ms > 0 and (raw_dt_ms / 1000.0) < horizon_s)
                    else horizon_s
                )
                move_bps = ((mid - prev_mid) / prev_mid * 1e4) if prev_mid > 0.0 else 0.0
                scaled_move_bps = abs(move_bps) * math.sqrt(horizon_s / max(coin_dt_s, horizon_s))
                exposed_quote_dist_bps = half_sp_bps
                if move_bps < 0.0 and bid_quote_dist_bps is not None:
                    exposed_quote_dist_bps = max(half_sp_bps, bid_quote_dist_bps)
                elif move_bps > 0.0 and ask_quote_dist_bps is not None:
                    exposed_quote_dist_bps = max(half_sp_bps, ask_quote_dist_bps)
                prev_progress = float(prev_s.get("arrival_progress") or 0.0)
                new_progress = prev_progress
                lead_pulls_delta = 1 if lead_pulled else 0
                fill_half_sp_bps = max(half_sp_bps, eff_cal_floor) if eff_cal_floor > 0.0 else half_sp_bps
                if pause_reason is not None:
                    fills_delta = 0
                    adverse_fills_delta = 0
                    non_adverse_fills_delta = 0
                    adverse_cost_bps = 0.0
                elif strict_adverse_fills:
                    # Lalor & Swishchuk (2026): directional sweeps (>= exposed_quote_dist_bps) hit ONLY the exposed
                    # quote with p=1.0 (never a fake two-sided spread round-trip), while bounded intra-spread
                    # oscillations earn non-adverse Poisson arrival fills governed by (A_non_adv, kappa_non_adv)
                    # without any artificial >= 1 fill floor when arrival intensity is low.
                    if scaled_move_bps >= exposed_quote_dist_bps:
                        if lead_pulled and (move_bps * lead_impulse_bps > 0.0):
                            fills_delta = 0
                            adverse_fills_delta = 0
                            non_adverse_fills_delta = 0
                            adverse_cost_bps = 0.0
                        else:
                            fills_delta = 1
                            adverse_fills_delta = 1
                            non_adverse_fills_delta = 0
                            fill_half_sp_bps = exposed_quote_dist_bps
                            adverse_cost_bps = min(50.0, max(scaled_move_bps, min(abs(move_bps), cal_adverse_cap)))
                    else:
                        adverse_fills_delta = 0
                        a_na = float((cal_coin or {}).get("arrival_a_non_adverse_per_sec") or 0.0) if cal_ok else 0.0
                        k_na = float((cal_coin or {}).get("kappa_non_adverse_per_bp") or 0.0) if cal_ok else 0.0
                        prev_ewma_k = float(prev_s.get("ewma_kappa") or 0.0)
                        eff_a = a_na if (a_na > 0.0 and k_na > 0.0) else 0.08
                        if a_na > 0.0 and k_na > 0.0:
                            eff_k = (0.5 * k_na + 0.5 * prev_ewma_k) if prev_ewma_k > 0.0 else k_na
                        else:
                            eff_k = prev_ewma_k if prev_ewma_k > 0.0 else max(params.kappa, 0.05)
                        exp_arrivals = 2.0 * eff_a * math.exp(-eff_k * half_sp_bps) * arrival_window_s
                        tot_prog = prev_progress + exp_arrivals
                        max_tick_fills = 2 if (tot_prog >= 1.5 and scaled_move_bps <= 0.25 * half_sp_bps) else 1
                        fills_delta = min(max_tick_fills, int(math.floor(tot_prog)))
                        new_progress = max(0.0, min(1.0, tot_prog - fills_delta))
                        non_adverse_fills_delta = fills_delta
                        adverse_cost_bps = (
                            min(50.0, min(scaled_move_bps, cal_adverse_cap) * (scaled_move_bps / max(half_sp_bps, 1e-6)))
                            if abs(move_bps) > 0.0
                            else 0.0
                        )
                else:
                    fills_delta = 2 if scaled_move_bps >= half_sp_bps * 0.5 else 1
                    adverse_fills_delta = 1 if scaled_move_bps >= exposed_quote_dist_bps else 0
                    non_adverse_fills_delta = max(0, fills_delta - adverse_fills_delta)
                    adverse_cost_bps = (
                        min(50.0, max(min(scaled_move_bps, cal_adverse_cap), scaled_move_bps * 0.5))
                        if abs(move_bps) > 0.0
                        else 0.0
                    )
                if (
                    (dec.bid_px is None and dec.ask_px is None)
                    or (move_bps < 0.0 and dec.bid_px is None)
                    or (move_bps > 0.0 and dec.ask_px is None)
                ):
                    fills_delta = 0
                    adverse_fills_delta = 0
                    non_adverse_fills_delta = 0
                    adverse_cost_bps = 0.0
                elif (dec.bid_px is None or dec.ask_px is None) and fills_delta > 1:
                    fills_delta = 1
                    non_adverse_fills_delta = max(0, fills_delta - adverse_fills_delta)
                realized_markout_bps = fill_half_sp_bps - eff_maker_fee - adverse_cost_bps
                inv_mtm_pnl = prev_inv_usd * (move_bps / 1e4)
                prev_fund_wm_q = max(int(prev_s.get("last_funding_accrual_ms") or 0), coin_prev_obs_ms)
                settled_h = (
                    settled_hours_between(prev_fund_wm_q, ts_ms, cap_hours=24.0)
                    if (prev_fund_wm_q > 0 and ts_ms > prev_fund_wm_q)
                    else 0.0
                )
                next_fund_wm_q = max(prev_fund_wm_q, ts_ms)
                funding_pnl = (
                    -prev_inv_usd * (coin_funding_1h_bps * 1e-4) * settled_h
                    if (abs(prev_inv_usd) > 1e-6 and settled_h > 0.0 and coin_funding_1h_bps != 0.0)
                    else 0.0
                )
                if is_dropped:
                    unwind_notional = abs(prev_inv_usd)
                    unwind_fee_bps = 0.90 if coin_hip3_growth else 4.50
                    spread_cap_delta = -unwind_notional * (book_half_sp_bps / 1e4)
                    adv_sel_delta = 0.0
                    maker_fee_delta = -unwind_notional * (unwind_fee_bps / 1e4)
                    new_inv_usd = 0.0
                    tick_coin_pnl = inv_mtm_pnl + spread_cap_delta + maker_fee_delta + funding_pnl
                else:
                    _, _, dvol_inv_scale_q, _ = evaluate_dvol_mm_guard(btc_dvol, btc_dvol_24h_ratio, coin=coin)
                    if (
                        coin_params.asset_vol_warn_sigma_1s_bps > 0.0
                        and not is_crypto_dvol_sensitive_coin(coin)
                        and new_ewma_sig_1s > coin_params.asset_vol_warn_sigma_1s_bps
                    ):
                        dvol_inv_scale_q = min(dvol_inv_scale_q, 0.25)
                    eff_max_inv_q = coin_params.max_inventory_usd * dvol_inv_scale_q
                    bid_q_usd = (
                        (float(dec.bid_sz) * float(dec.bid_px))
                        if (dec.bid_px is not None and dec.bid_sz > 0.0)
                        else 0.0
                    )
                    ask_q_usd = (
                        (float(dec.ask_sz) * float(dec.ask_px))
                        if (dec.ask_px is not None and dec.ask_sz > 0.0)
                        else 0.0
                    )
                    if fills_delta == 0:
                        fill_ntl_total = 0.0
                        inv_delta = 0.0
                    elif fills_delta == 2 and adverse_fills_delta == 0:
                        fill_ntl_total = (
                            (bid_q_usd + ask_q_usd)
                            if (bid_q_usd > 0.0 and ask_q_usd > 0.0)
                            else (2.0 * coin_params.base_order_usd)
                        )
                        inv_delta = (bid_q_usd - ask_q_usd) if (bid_q_usd > 0.0 and ask_q_usd > 0.0) else 0.0
                    elif move_bps > 0.0:
                        fill_ntl_total = ask_q_usd if ask_q_usd > 0.0 else coin_params.base_order_usd
                        inv_delta = -fill_ntl_total
                    elif move_bps < 0.0:
                        fill_ntl_total = bid_q_usd if bid_q_usd > 0.0 else coin_params.base_order_usd
                        inv_delta = fill_ntl_total
                    else:
                        if prev_inv_usd > 0.0 and ask_q_usd > 0.0:
                            inv_delta = -min(ask_q_usd, max(0.25 * prev_inv_usd, coin_params.min_order_usd), prev_inv_usd)
                            fill_ntl_total = abs(inv_delta)
                        elif prev_inv_usd < 0.0 and bid_q_usd > 0.0:
                            inv_delta = min(bid_q_usd, max(0.25 * (-prev_inv_usd), coin_params.min_order_usd), -prev_inv_usd)
                            fill_ntl_total = abs(inv_delta)
                        elif dec.bid_px is not None and dec.ask_px is not None:
                            fill_ntl_total = min(bid_q_usd, ask_q_usd) if (bid_q_usd > 0.0 and ask_q_usd > 0.0) else coin_params.base_order_usd
                            inv_delta = 0.0
                        else:
                            fill_ntl_total = 0.0
                            inv_delta = 0.0
                            fills_delta = 0
                            non_adverse_fills_delta = 0
                    spread_cap_delta = fill_ntl_total * (fill_half_sp_bps / 1e4)
                    adv_sel_delta = -fill_ntl_total * (adverse_cost_bps / 1e4)
                    maker_fee_delta = -fill_ntl_total * (eff_maker_fee / 1e4)
                    cand_inv_usd = prev_inv_usd + inv_delta
                    if eff_max_inv_q > 0.0:
                        # Respect reduced DVOL inventory cap without silently teleporting pre-existing excess inventory.
                        cap_pos = max(eff_max_inv_q, prev_inv_usd) if prev_inv_usd > eff_max_inv_q else eff_max_inv_q
                        cap_neg = min(-eff_max_inv_q, prev_inv_usd) if prev_inv_usd < -eff_max_inv_q else -eff_max_inv_q
                        new_inv_usd = max(cap_neg, min(cap_pos, cand_inv_usd))
                    else:
                        new_inv_usd = prev_inv_usd
                    tick_coin_pnl = (
                        fill_ntl_total * (realized_markout_bps / 1e4)
                        + inv_mtm_pnl
                        + funding_pnl
                    )
                tick_pnl_total += tick_coin_pnl
                prev_fills = int(prev_s.get("fills_count") or 0)
                prev_adv_fills = int(prev_s.get("adverse_fills_count") or 0)
                prev_non_adv_fills = int(prev_s.get("non_adverse_fills_count") or 0)
                prev_mk = float(prev_s.get("vw_markout_5s_bps") or 0.0) if prev_fills > 0 else 0.0
                new_fills = prev_fills + fills_delta
                new_mk = (
                    ((prev_mk * prev_fills) + (realized_markout_bps * fills_delta)) / new_fills
                    if (fills_delta > 0 and new_fills > 0)
                    else (prev_mk if new_fills > 0 else 0.0)
                )
                # Multi-horizon markout curve (1s, 5s, 15s, 30s, 60s): 1s captures immediate spread,
                # longer horizons reflect sqrt(T/5s) toxicity decay unless non-adverse.
                prev_half_sp = float(prev_s.get("avg_half_spread_bps") or half_sp_bps)
                prev_fee = float(prev_s.get("maker_fee_bps") or eff_maker_fee)
                hist_adv_bps = max(0.0, prev_half_sp - prev_fee - prev_mk) if prev_fills > 0 else 0.0
                markouts_collapsed = prev_fills > 0 and hist_adv_bps > 0.05 and (
                    prev_s.get("vw_markout_1s_bps") is None
                    or all(
                        abs(float(prev_s[k] if prev_s.get(k) is not None else prev_mk) - prev_mk) < 1e-6
                        for k in ("vw_markout_1s_bps", "vw_markout_15s_bps", "vw_markout_30s_bps", "vw_markout_60s_bps")
                    )
                )
                base_1s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(1.0 / 5.0))) if prev_fills > 0 else 0.0
                base_15s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(15.0 / 5.0))) if prev_fills > 0 else 0.0
                base_30s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(30.0 / 5.0))) if prev_fills > 0 else 0.0
                base_60s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(60.0 / 5.0))) if prev_fills > 0 else 0.0

                mk_1s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(1.0 / 5.0))
                mk_15s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(15.0 / 5.0))
                mk_30s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(30.0 / 5.0))
                mk_60s = fill_half_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(60.0 / 5.0))

                def _upd_mk(key: str, cur_v: float, fallback_base: float | None = None) -> float:
                    if new_fills <= 0:
                        return 0.0
                    if markouts_collapsed and fallback_base is not None:
                        pv = fallback_base
                    elif prev_fills > 0 and prev_s.get(key) is not None:
                        pv = float(prev_s[key])
                    else:
                        pv = fallback_base if fallback_base is not None else prev_mk
                    return round(((pv * prev_fills) + (cur_v * fills_delta)) / new_fills, 3) if (fills_delta > 0 and new_fills > 0) else round(pv, 3)

                prev_sc = float(prev_s.get("cum_spread_capture_usd") or 0.0)
                prev_mf = float(prev_s.get("cum_maker_fees_usd") or 0.0)
                prev_as = float(prev_s.get("cum_adverse_selection_usd") or 0.0)
                prev_im = float(prev_s.get("cum_inventory_mtm_usd") or 0.0)
                prev_fn = float(prev_s.get("cum_funding_usd") or 0.0)
                prev_net = float(prev_s.get("net_pnl_usd") or 0.0)
                if prev_fills > 0 and abs(prev_sc) < 1e-9 and abs(prev_mf) < 1e-9 and abs(prev_net) > 1e-6:
                    hist_ntl = prev_fills * params.base_order_usd
                    prev_sc = hist_ntl * (prev_half_sp / 1e4)
                    prev_mf = -hist_ntl * (prev_fee / 1e4)
                    prev_as = -hist_ntl * (hist_adv_bps / 1e4)
                    prev_im = prev_net - (prev_sc + prev_mf + prev_as) - prev_fn

                prev_bid_q = int(prev_s.get("bid_quotes_count") or 0) + (1 if dec.bid_px is not None else 0)
                prev_ask_q = int(prev_s.get("ask_quotes_count") or 0) + (1 if dec.ask_px is not None else 0)
                bid_fill_d = fills_delta if (fills_delta > 0 and (move_bps <= 0.0 or fills_delta == 2)) else 0
                ask_fill_d = fills_delta if (fills_delta > 0 and (move_bps > 0.0 or fills_delta == 2)) else 0
                if fills_delta == 2:
                    bid_fill_d = 1
                    ask_fill_d = 1
                new_bid_fills = int(prev_s.get("bid_fills_count") or 0) + bid_fill_d
                new_ask_fills = int(prev_s.get("ask_fills_count") or 0) + ask_fill_d
                prev_saved = float(prev_s.get("lead_pull_saved_bps") or 0.0)
                prev_pulls = int(prev_s.get("lead_pulls_count") or 0)
                new_pulls = prev_pulls + lead_pulls_delta
                if lead_pulls_delta > 0:
                    saved_this = max(0.0, abs(lead_impulse_bps) - half_sp_bps)
                    new_saved_bps = round(((prev_saved * prev_pulls) + saved_this) / max(new_pulls, 1), 3)
                else:
                    new_saved_bps = round(prev_saved, 3)
                alpha_ewma = 0.20
                base_ewma_mk = (
                    eff_prev_ewma_mk
                    if (prev_s.get("ewma_markout_bps") is not None or eff_prev_ewma_mk != prev_mk_for_widen)
                    else prev_mk
                )
                new_ewma_mk = (
                    ((1.0 - alpha_ewma) * base_ewma_mk + alpha_ewma * realized_markout_bps)
                    if fills_delta > 0
                    else base_ewma_mk
                )
                cal_k = float((cal_coin or {}).get("kappa_per_bp") or params.kappa)
                base_ewma_k = float(prev_s["ewma_kappa"]) if prev_s.get("ewma_kappa") is not None else cal_k
                if fills_delta > 0:
                    obs_k = min(2.5, max(0.05, 1.0 / max(half_sp_bps + (adverse_cost_bps if adverse_fills_delta > 0 else 0.0), 0.5)))
                    new_ewma_k = min(2.5, max(0.05, (1.0 - alpha_ewma) * base_ewma_k + alpha_ewma * obs_k))
                else:
                    obs_k = min(2.5, max(0.05, 1.0 / max(book_half_sp_bps * 2.0, 1.0)))
                    new_ewma_k = min(2.5, max(0.05, (1.0 - 0.05) * base_ewma_k + 0.05 * obs_k))

                # Measured quote lifetime tracking: elapsed ms between quote placement and cancel/fill/requote.
                raw_hist_lt = prev_s.get("quote_lifetimes_ms")
                hist_lifetimes = [
                    float(x)
                    for x in (raw_hist_lt if isinstance(raw_hist_lt, list) else [])
                    if isinstance(x, (int, float)) and math.isfinite(float(x)) and 0.0 < float(x) <= 86_400_000.0
                ]
                prev_bid_px_lt = prev_s.get("last_bid_px")
                prev_ask_px_lt = prev_s.get("last_ask_px")
                was_paused_prev = bool(prev_s.get("paused"))
                had_resting_q = (
                    not was_paused_prev
                    and ((prev_bid_px_lt is not None) or (prev_ask_px_lt is not None))
                )
                prev_placed_raw = prev_s.get("quote_placed_ms")
                if prev_placed_raw is None and had_resting_q:
                    prev_placed_raw = prev_s.get("observed_at_ms")
                try:
                    prev_placed_ms = int(prev_placed_raw) if prev_placed_raw is not None else 0
                except (TypeError, ValueError):
                    prev_placed_ms = 0
                bid_requoted = (
                    (prev_bid_px_lt is None) != (dec.bid_px is None)
                    or (
                        prev_bid_px_lt is not None
                        and dec.bid_px is not None
                        and mid > 0.0
                        and (abs(float(dec.bid_px) - float(prev_bid_px_lt)) / mid) * 10_000.0 >= float(coin_params.requote_threshold_bps)
                    )
                )
                ask_requoted = (
                    (prev_ask_px_lt is None) != (dec.ask_px is None)
                    or (
                        prev_ask_px_lt is not None
                        and dec.ask_px is not None
                        and mid > 0.0
                        and (abs(float(dec.ask_px) - float(prev_ask_px_lt)) / mid) * 10_000.0 >= float(coin_params.requote_threshold_bps)
                    )
                )
                elapsed_q_ms = (
                    float(ts_ms - prev_placed_ms)
                    if (had_resting_q and prev_placed_ms > 0 and ts_ms > prev_placed_ms)
                    else 0.0
                )
                eff_max_age_ms = (
                    float(coin_params.max_quote_age_sec) * 1000.0
                    if coin_params.max_quote_age_sec > 0.0
                    else horizon_s * 1000.0
                )
                eff_q_refresh_ms = (
                    min(float(quote_refresh_ms), eff_max_age_ms)
                    if (quote_refresh_ms is not None and math.isfinite(quote_refresh_ms) and quote_refresh_ms > 0.0)
                    else None
                )
                aged_refresh = bool(
                    had_resting_q
                    and elapsed_q_ms > 0.0
                    and (
                        (eff_q_refresh_ms is not None and elapsed_q_ms >= eff_q_refresh_ms)
                        or (coin_params.max_quote_age_sec > 0.0 and elapsed_q_ms >= eff_max_age_ms)
                    )
                )
                quote_lifecycle_event = bool(
                    had_resting_q
                    and (
                        fills_delta > 0
                        or pause_reason is not None
                        or lead_pulled
                        or is_dropped
                        or bid_requoted
                        or ask_requoted
                        or aged_refresh
                    )
                )
                has_new_quote = bool(
                    pause_reason is None
                    and not is_dropped
                    and (dec.bid_px is not None or dec.ask_px is not None)
                )
                if quote_lifecycle_event and elapsed_q_ms > 0.0:
                    tick_life_ms = min(elapsed_q_ms, 86_400_000.0)
                    hist_lifetimes.append(round(tick_life_ms, 1))
                    next_quote_placed_ms: int | None = ts_ms if has_new_quote else (prev_placed_ms if prev_placed_ms > 0 else None)
                elif had_resting_q and has_new_quote and prev_placed_ms > 0:
                    next_quote_placed_ms = prev_placed_ms
                else:
                    next_quote_placed_ms = ts_ms if has_new_quote else (prev_placed_ms if prev_placed_ms > 0 else None)
                hist_lifetimes = hist_lifetimes[-32:]
                quote_lifetime_p50_ms = (
                    round(float(np.median(hist_lifetimes)), 1)
                    if hist_lifetimes
                    else (
                        round(min(max(50.0, float(coin_params.quote_refresh_ms)), eff_max_age_ms), 1)
                        if has_new_quote
                        else 0.0
                    )
                )

                ticks_total_c = int(prev_s.get("ticks_total") or 0) + 1
                ticks_active_c = int(prev_s.get("ticks_active") or 0) + (0 if pause_reason is not None else 1)
                uptime_pct_c = round((ticks_active_c / max(ticks_total_c, 1)) * 100.0, 1)
                tkan_loaded_c = bool(
                    (tkan_fc is not None and tkan_fc.is_fitted)
                    or tkan_state_out is not None
                    or abs(tkan_alpha_ic) > 0.0
                    or abs(tkan_tilt_bps) > 0.0
                )
                tkan_warmup_pct_c: float | None = tkan_warmup_pct
                if tkan_warmup_pct_c is None and isinstance(tkan_state_out, dict):
                    mon = tkan_state_out["monitor"] if isinstance(tkan_state_out.get("monitor"), dict) else None
                    if mon is not None:
                        pairs_list = mon["pairs"] if isinstance(mon.get("pairs"), list) else []
                        min_req = max(1, int(mon.get("min_samples") or 20))
                        tkan_warmup_pct_c = round(min(100.0, max(0.0, (len(pairs_list) / float(min_req)) * 100.0)), 1)
                    elif tkan_state_out.get("n_updates") is not None or tkan_state_out.get("obs_count") is not None:
                        n_obs = float(tkan_state_out.get("n_updates") or tkan_state_out.get("obs_count") or 0.0)
                        min_req_f = max(1.0, float(tkan_state_out.get("min_samples") or 20.0))
                        tkan_warmup_pct_c = round(min(100.0, max(0.0, (n_obs / min_req_f) * 100.0)), 1)

                if fills_delta > 0:
                    tick_fill_samples.append((coin, int(fills_delta), float(realized_markout_bps), float(mk_30s)))

                synth_key_q = "synthetic_vw_markout_60s_bps" if prev_s.get("synthetic_vw_markout_60s_bps") is not None else "vw_markout_60s_bps"
                synth_vw_60s = _upd_mk(synth_key_q, mk_60s, base_60s)
                new_pending_60s: list[tuple[str, float, float, float, int]] = []
                if not is_dropped and fills_delta > 0:
                    prev_bid_px = float(prev_s.get("last_bid_px") or prev_s.get("bid_px") or 0.0)
                    prev_ask_px = float(prev_s.get("last_ask_px") or prev_s.get("ask_px") or 0.0)
                    if bid_fill_d > 0:
                        f_px_b = (
                            prev_bid_px
                            if prev_bid_px > 0.0
                            else (float(dec.bid_px) if dec.bid_px is not None else mid * (1.0 - fill_half_sp_bps / 1e4))
                        )
                        new_pending_60s.append(("bid", f_px_b, coin_params.base_order_usd * bid_fill_d, eff_maker_fee, int(bid_fill_d)))
                    if ask_fill_d > 0:
                        f_px_a = (
                            prev_ask_px
                            if prev_ask_px > 0.0
                            else (float(dec.ask_px) if dec.ask_px is not None else mid * (1.0 + fill_half_sp_bps / 1e4))
                        )
                        new_pending_60s.append(("ask", f_px_a, coin_params.base_order_usd * ask_fill_d, eff_maker_fee, int(ask_fill_d)))
                hist_60s_lookup = _build_historical_60s_price_lookup(
                    prev_s,
                    coin=coin,
                    now_ms=ts_ms,
                    data_root=data_root,
                    http_client=http_client,
                    info_url=info_url,
                    explicit_history=(price_history_by_coin.get(coin) if price_history_by_coin is not None else None),
                    bus_trades_cache=bus_trades_cache,
                )
                mk60_fields = _resolve_and_record_pending_60s_markouts(
                    prev_s,
                    now_ms=ts_ms,
                    mid_px=mid,
                    new_fills=new_pending_60s,
                    synthetic_vw_60s_bps=synth_vw_60s,
                    historical_price_lookup=hist_60s_lookup,
                    total_fills_count=new_fills,
                )
                challengers_c = _update_model_challengers(
                    prev_s,
                    mid_px=mid,
                    microprice_px=micro_px,
                    tkan_tilt_bps=tkan_tilt_bps,
                    half_sp_bps=half_sp_bps,
                    eff_maker_fee=eff_maker_fee,
                    move_bps=move_bps,
                    adverse_cost_bps=adverse_cost_bps,
                    order_usd=coin_params.base_order_usd,
                    non_adverse_fills_delta=non_adverse_fills_delta,
                    active_quoting=(pause_reason is None and not is_dropped),
                    had_resting_quote=False if is_dropped else None,
                    quote_replaced=True,
                )

                if abs(new_inv_usd) <= 1e-6:
                    next_inv_open_ms: int | None = None
                elif abs(prev_inv_usd) <= 1e-6 or (prev_inv_usd * new_inv_usd < 0.0):
                    next_inv_open_ms = ts_ms
                else:
                    next_inv_open_ms = prev_inv_open_ms if prev_inv_open_ms > 0 else ts_ms

                summaries[coin] = {
                    "coin": coin,
                    "fills_count": new_fills,
                    "adverse_fills_count": prev_adv_fills + adverse_fills_delta,
                    "non_adverse_fills_count": prev_non_adv_fills + non_adverse_fills_delta,
                    "vw_markout_1s_bps": _upd_mk("vw_markout_1s_bps", mk_1s, base_1s),
                    "vw_markout_5s_bps": round(new_mk, 3),
                    "vw_markout_15s_bps": _upd_mk("vw_markout_15s_bps", mk_15s, base_15s),
                    "vw_markout_30s_bps": _upd_mk("vw_markout_30s_bps", mk_30s, base_30s),
                    **mk60_fields,
                    "model_challengers": challengers_c,
                    "ewma_markout_bps": round(new_ewma_mk, 4),
                    "ewma_kappa": round(new_ewma_k, 4),
                    "net_pnl_usd": round(prev_net + tick_coin_pnl, 4),
                    "cum_spread_capture_usd": round(prev_sc + spread_cap_delta, 4),
                    "cum_adverse_selection_usd": round(prev_as + adv_sel_delta, 4),
                    "cum_inventory_mtm_usd": round(prev_im + inv_mtm_pnl, 4),
                    "cum_maker_fees_usd": round(prev_mf + maker_fee_delta, 4),
                    "cum_funding_usd": round(prev_fn + funding_pnl, 4),
                    "ewma_sigma_1s_bps": round(new_ewma_sig_1s, 4),
                    "bid_quotes_count": prev_bid_q,
                    "ask_quotes_count": prev_ask_q,
                    "bid_fills_count": new_bid_fills,
                    "ask_fills_count": new_ask_fills,
                    "fill_ratio_bid_pct": round((new_bid_fills / prev_bid_q) * 100.0, 2) if prev_bid_q > 0 else 0.0,
                    "fill_ratio_ask_pct": round((new_ask_fills / prev_ask_q) * 100.0, 2) if prev_ask_q > 0 else 0.0,
                    "quote_lifetime_p50_ms": quote_lifetime_p50_ms,
                    "quote_lifetimes_ms": hist_lifetimes,
                    "quote_placed_ms": next_quote_placed_ms,
                    "lead_pull_saved_bps": new_saved_bps,
                    "avg_half_spread_bps": round(half_sp_bps, 2),
                    "bid_half_spread_bps": round(float(dec.bid_half_spread_bps), 4),
                    "ask_half_spread_bps": round(float(dec.ask_half_spread_bps), 4),
                    "signed_vpin": round(coin_signed_vpin, 4),
                    "median_book_spread_bps": round(book_half_sp_bps * 2.0, 2),
                    "inventory_usd": round(new_inv_usd, 2),
                    **({"inventory_open_ts_ms": next_inv_open_ms} if next_inv_open_ms is not None else {}),
                    "arrival_progress": round(new_progress, 4),
                    "calibrated_adverse_bps": round(cal_adverse_cap, 3),
                    "depth_toxicity_bps": round(depth_tox_bps, 4),
                    "lead_active": lead_active,
                    "lead_basis_bps": round(new_lead_basis_bps, 4) if new_lead_basis_bps is not None else None,
                    "lead_basis_updated_ms": ts_ms if lead_active else prev_basis_ms,
                    "lead_impulse_bps": round(lead_impulse_bps, 4),
                    "lead_pulls_count": int(prev_s.get("lead_pulls_count") or 0) + lead_pulls_delta,
                    "liq_cascade_bias": round(coin_liq_bias, 4),
                    "funding_apr_pct": round(coin_funding_apr, 2),
                    "funding_rate_1h_bps": round(coin_funding_1h_bps, 4),
                    "maker_fee_bps": round(eff_maker_fee, 4),
                    "hip3_growth_mode": coin_hip3_growth,
                    "is_growth_mode": coin_hip3_growth,
                    "paused": bool(pause_reason is not None),
                    "halt_reason": pause_reason,
                    "adverse_pause_since_ms": (
                        (next_adv_pause_since_ms if next_adv_pause_since_ms is not None else (int(prev_s.get("adverse_pause_since_ms") or 0) or ts_ms))
                        if _is_recoverable_adverse_pause_reason(pause_reason)
                        else None
                    ),
                    "adverse_recovery_until_fills": (
                        next_adv_recovery_until
                        if (
                            next_adv_recovery_until is not None
                            and not _is_recoverable_adverse_pause_reason(pause_reason)
                            and new_fills < next_adv_recovery_until
                        )
                        else None
                    ),
                    "ticks_total": ticks_total_c,
                    "ticks_active": ticks_active_c,
                    "active_quoting_uptime_pct": uptime_pct_c,
                    "calibration_age_min": cal_age_min,
                    "calibration_stale": cal_stale,
                    "last_mid_px": round(mid, 6),
                    "last_fair_px": round(dec.fair_px, 6),
                    "last_bid_px": dec.bid_px,
                    "last_ask_px": dec.ask_px,
                    "observed_at_ms": ts_ms,
                    "last_funding_accrual_ms": next_fund_wm_q,
                    "tkan_observed_at_ms": ts_ms,
                    "updated_at_utc": obs_utc,
                    "tkan_weights_loaded": tkan_loaded_c,
                    **({"tkan_warmup_pct": tkan_warmup_pct_c} if tkan_warmup_pct_c is not None else {}),
                    "tkan_tilt_bps": round(tkan_tilt_bps, 4),
                    "tkan_alpha_ic": round(tkan_alpha_ic, 4),
                    "tkan_confidence_scale": round(tkan_confidence_scale, 4),
                    "tkan_decayed": bool(tkan_decayed),
                    **(
                        {
                            "tkan_inference_p99_us": round(float(np.percentile(hist_inf_us, 99)), 2),
                            "tkan_inference_p50_us": round(float(np.percentile(hist_inf_us, 50)), 2),
                            "tkan_inference_latencies_us": hist_inf_us,
                        }
                        if hist_inf_us
                        else {}
                    ),
                    **({"tkan_state": tkan_state_out} if tkan_state_out is not None else {}),
                }
                if toxic_eviction_enabled and coin not in toxic_evicted_coins:
                    upd_row = summaries[coin]
                    upd_mk60_raw = upd_row.get("vw_markout_60s_bps")
                    if upd_mk60_raw is None:
                        upd_mk60_raw = upd_row.get("realized_vw_markout_60s_bps")
                    post_tox = evaluate_toxic_coin_eviction(
                        coin,
                        vw_markout_60s_bps=float(upd_mk60_raw) if upd_mk60_raw is not None else 0.0,
                        vw_markout_1s_bps=float(upd_row.get("vw_markout_1s_bps") or 0.0),
                        fills=int(upd_row.get("fills_count") or 0),
                        adverse_fills=int(upd_row.get("adverse_fills_count") or 0),
                    )
                    if post_tox.evicted:
                        toxic_evicted_coins[coin] = post_tox.reason
                        summaries[coin]["paused"] = True
                        summaries[coin]["halt_reason"] = f"toxic_coin_evicted:{post_tox.reason}"

            _quote_and_settle_coin()
    finally:
        if own_client and http_client is not None:
            http_client.close()

    # Update rolling fill toxicity buckets by America/New_York equity session (DST-aware) and volatility regime
    session_bucket = tick_session_bucket

    tox_by_session = dict(prev_doc.get("toxicity_by_session") or {}) if isinstance(prev_doc.get("toxicity_by_session"), dict) else {}
    tox_by_vol = dict(prev_doc.get("toxicity_by_vol_regime") or {}) if isinstance(prev_doc.get("toxicity_by_vol_regime"), dict) else {}

    def _upd_tox_bucket(store: dict[str, Any], key: str, mk5: float, mk30: float, n_new: int) -> None:
        if n_new <= 0:
            return
        cur = dict(store.get(key) or {}) if isinstance(store.get(key), dict) else {}
        prev_n = int(cur.get("fills") or 0)
        tot_n = prev_n + n_new
        p5 = float(cur.get("vw_markout_5s_bps") or 0.0)
        p30 = float(cur.get("vw_markout_30s_bps") or 0.0)
        store[key] = {
            "fills": tot_n,
            "vw_markout_5s_bps": round(((p5 * prev_n) + (mk5 * n_new)) / max(tot_n, 1), 3),
            "vw_markout_30s_bps": round(((p30 * prev_n) + (mk30 * n_new)) / max(tot_n, 1), 3),
        }

    for coin_k, d_fills, tick_mk5, tick_mk30 in tick_fill_samples:
        if d_fills > 0:
            _upd_tox_bucket(tox_by_session, session_bucket, tick_mk5, tick_mk30, d_fills)
            c_cal = dict_or_empty(cal_map.get(coin_k))
            sig_tau = float(c_cal.get("empirical_sigma_tau_bps") or params.default_sigma_bps)
            vol_key = "high_vol" if sig_tau >= 20.0 else ("normal_vol" if sig_tau >= 8.0 else "low_vol")
            _upd_tox_bucket(tox_by_vol, vol_key, tick_mk5, tick_mk30, d_fills)

    for _coin_k, _row in summaries.items():
        if not isinstance(_row, dict):
            continue
        if int(_row.get("fills_count") or 0) <= 0 and int(_row.get("realized_60s_fills_count") or 0) <= 0:
            for _mk_key in (
                "vw_markout_1s_bps",
                "vw_markout_5s_bps",
                "vw_markout_15s_bps",
                "vw_markout_30s_bps",
                "vw_markout_60s_bps",
                "synthetic_vw_markout_60s_bps",
            ):
                if _mk_key in _row:
                    _row[_mk_key] = 0.0
            _row["realized_vw_markout_60s_bps"] = None
            _row["markout_60s_source"] = "no_fills"

    base_cap = float(prev_doc.get("starting_capital_usd") or starting_capital_usd)
    tot_pnl = sum(float(s.get("net_pnl_usd") or 0.0) for s in summaries.values() if isinstance(s, dict))
    eq_usd = round(base_cap + tot_pnl, 2)
    if toxic_eviction_enabled:
        for sum_c, sum_row in summaries.items():
            if not isinstance(sum_row, Mapping):
                continue
            coin_name = str(sum_row.get("coin") or sum_c).strip()
            if not coin_name or coin_name in toxic_evicted_coins:
                continue
            mk60_v = sum_row.get("vw_markout_60s_bps")
            if mk60_v is None:
                mk60_v = sum_row.get("realized_vw_markout_60s_bps")
            tox_check = evaluate_toxic_coin_eviction(
                coin_name,
                vw_markout_60s_bps=float(mk60_v) if mk60_v is not None else 0.0,
                vw_markout_1s_bps=float(sum_row.get("vw_markout_1s_bps") or 0.0),
                fills=int(sum_row.get("fills_count") or 0),
                adverse_fills=int(sum_row.get("adverse_fills_count") or 0),
            )
            if tox_check.evicted:
                toxic_evicted_coins[coin_name] = tox_check.reason
    eff_active_universe = (
        [
            c
            for c in eff_coins_list
            if c not in toxic_evicted_coins
            and (
                c not in backfilled_liquid_fallbacks
                or (isinstance(summaries.get(c), dict) and not bool(summaries[c].get("paused")))
            )
        ]
        if toxic_eviction_enabled
        else list(eff_coins_list)
    )
    # Synchronize hl_mm_universe.json atomically AFTER toxic eviction & liquid fallback backfilling
    evicted_keys_post = {_canonicalize_coin(c).upper() for c in toxic_evicted_coins}
    synced_active_paper: list[str] = []
    seen_sync_paper: set[str] = set()
    for c_p in (*eff_active_universe, *uni.get("active_paper_coins", ())):
        c_key = _canonicalize_coin(str(c_p)).upper()
        if not c_key or c_key in evicted_keys_post or c_key in seen_sync_paper:
            continue
        seen_sync_paper.add(c_key)
        synced_active_paper.append(str(c_p))
    synced_candidates: list[str] = []
    seen_sync_cand: set[str] = set()
    for c_k in (*eff_active_universe, *uni.get("candidate_coins", ())):
        c_key = _canonicalize_coin(str(c_k)).upper()
        if not c_key or c_key in evicted_keys_post or c_key in seen_sync_cand:
            continue
        seen_sync_cand.add(c_key)
        synced_candidates.append(str(c_k))
    synced_fresh = [
        str(c_f)
        for c_f in uni.get("fresh_calibrated_coins", ())
        if _canonicalize_coin(str(c_f)).upper() not in evicted_keys_post
    ]
    _write_mm_universe_atomic(
        data_root / "hl_mm_universe.json",
        {
            "observed_at_ms": ts_ms,
            "active_coins": list(eff_active_universe),
            "fresh_calibrated_coins": synced_fresh,
            "active_paper_coins": synced_active_paper,
            "candidate_coins": synced_candidates,
            "toxic_evicted_coins": dict(toxic_evicted_coins),
            "used_fresh_fallback": bool(uni.get("used_fresh_fallback", False)),
            "hip3_growth_mode": bool(params.hip3_growth_mode),
            "hip3_growth_only": bool(params.hip3_growth_only),
            "require_fresh_calibration": bool(params.require_fresh_calibration),
        },
    )
    payload = {
        "mode": "paper_queue",
        "build_sha": cur_build_sha,
        "config_hash": compute_config_hash(params),
        "starting_capital_usd": base_cap,
        "equity_usd": eq_usd,
        "net_pnl_usd": round(tot_pnl, 4),
        "observed_at_ms": ts_ms,
        "observed_at_utc": obs_utc,
        "active_universe": eff_active_universe,
        "toxic_evicted_coins": toxic_evicted_coins,
        "tkan_weights_loaded": any(bool(s.get("tkan_weights_loaded")) for s in summaries.values() if isinstance(s, dict)),
        "toxicity_by_session": tox_by_session,
        "toxicity_by_vol_regime": tox_by_vol,
        "btc_dvol": btc_dvol,
        "btc_dvol_24h_ratio": btc_dvol_24h_ratio,
        "summaries": summaries,
    }
    _flush_mm_paper_state_atomic(
        out_dir,
        payload=payload,
        tick_ms=ts_ms,
        obs_utc=obs_utc,
        equity_usd=eq_usd,
        tick_pnl_total=tick_pnl_total,
        monitors_to_save=monitors_to_save,
        models_to_save=tkan_map if tkan_map else None,
        warmup_map=tkan_warmup_map,
    )
    return payload


async def run_mm_paper_ws_loop(
    data_root: Path,
    *,
    coins: tuple[str, ...],
    params: ASParams | None = None,
    starting_capital_usd: float = 10_000.0,
    out_subdir: str = "hl_mm_paper_queue",
    ws_url: str = MAINNET_WS_URL,
    duration_sec: float = 60.0,
    quote_refresh_ms: float = 250.0,
    state_flush_sec: float = 5.0,
    parquet_flush_sec: float = 60.0,
    max_tick_rows: int = 2_000,
    strict_adverse_fills: bool = True,
    cex_mids: dict[str, float] | None = None,
    cex_mids_observed_ms: int | None = None,
    cex_mids_refresher: Callable[[], dict[str, float]] | None = None,
    cex_ref_refresh_sec: float = 2.0,
    lead_lag_guard: CrossVenueLeadLagGuard | None = None,
    liq_cascade_biases: dict[str, float] | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    funding_apr_refresher: Callable[[], dict[str, float]] | None = None,
    funding_refresh_sec: float = 60.0,
    max_calibration_age_hours: float = 3.0,
    tkan_forecasters: dict[str, TemporalKANSplineForecaster] | None = None,
    alpha_decay_monitors: dict[str, RollingAlphaDecayMonitor] | None = None,
    ws_messages: Iterable[dict[str, Any]] | None = None,
    stop_event: asyncio.Event | None = None,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    deployer_fee_scale_by_coin: Mapping[str, float] | None = None,
    h6_stress_biases: Mapping[str, float] | None = None,
    btc_dvol: float | None = None,
    btc_dvol_24h_ratio: float | None = None,
    btc_dvol_refresher: Callable[[], tuple[float | None, float | None]] | None = None,
    dvol_refresh_sec: float = 900.0,
) -> dict[str, Any]:
    """Persistent async sub-second WebSocket MM paper runner with T-KAN, lead-lag guard, and atomic flushes.

    Read-only public WebSocket market data only; zero live orders are ever submitted.
    Maintains real measured ``quote_lifetime_p50_ms <= 500 ms``, causal online ``OnlineTKANEngine``
    inference with persisted ``RollingAlphaDecayMonitor`` state, ``CrossVenueLeadLagGuard`` pull
    protection, strict adverse fill accounting (``strict_adverse_fills=True``), and non-blocking
    off-loop atomic state flushes (``asyncio.to_thread``) with bounded ``ticks.parquet`` tail storage.
    """
    eff_coins = tuple(dict.fromkeys(str(c).strip() for c in coins if str(c).strip()))
    if not eff_coins:
        raise ValueError("coins must be non-empty")

    eff_params = params if params is not None else ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    horizon_s = max(3.0, float(eff_params.horizon_sec))
    eff_refresh_ms = max(50.0, min(500.0, float(quote_refresh_ms)))
    if eff_params.max_quote_age_sec > 0.0:
        eff_refresh_ms = min(eff_refresh_ms, min(2.0, float(eff_params.max_quote_age_sec)) * 1000.0)
    eff_flush_sec = max(0.5, float(state_flush_sec))
    eff_parquet_flush_sec = max(eff_flush_sec, float(parquet_flush_sec))
    eff_max_tick_rows = max(1, int(max_tick_rows))
    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    ws_build_sha = current_build_sha()
    ws_config_hash = compute_config_hash(eff_params)
    out_dir = data_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_mm_paper_corrections(out_dir)
    summary_path = out_dir / "summary.json"

    prev_doc: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prev_doc = loaded
        except Exception:
            prev_doc = {}
    summaries: dict[str, dict[str, Any]] = dict(prev_doc.get("summaries") or {})
    _reset_legacy_quote_lifetimes_on_build_change(
        summaries,
        prev_build_sha=str(prev_doc.get("build_sha") or "").strip(),
        cur_build_sha=ws_build_sha,
        had_prev_doc=bool(prev_doc),
    )
    for _coin_k, _row in summaries.items():
        if not isinstance(_row, dict):
            continue
        if int(_row.get("fills_count") or 0) <= 0 and int(_row.get("realized_60s_fills_count") or 0) <= 0:
            for _mk_key in (
                "vw_markout_1s_bps",
                "vw_markout_5s_bps",
                "vw_markout_15s_bps",
                "vw_markout_30s_bps",
                "vw_markout_60s_bps",
                "synthetic_vw_markout_60s_bps",
            ):
                if _mk_key in _row:
                    _row[_mk_key] = 0.0
            _row["realized_vw_markout_60s_bps"] = None
            _row["markout_60s_source"] = "no_fills"

    base_cap = float(prev_doc.get("starting_capital_usd") or starting_capital_usd)

    cal_map: dict[str, dict[str, Any]] = {}
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    if cal_path.is_file():
        try:
            cal_loaded = json.loads(cal_path.read_text(encoding="utf-8"))
            if isinstance(cal_loaded, dict):
                cal_map = cal_loaded
        except Exception:
            cal_map = {}

    tkan_map, tkan_warmup_map = load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json")
    )
    if tkan_forecasters:
        for c_k, fc_obj in tkan_forecasters.items():
            if fc_obj is not None and fc_obj.is_fitted:
                tkan_map[str(c_k)] = fc_obj
    persisted_monitors = load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")

    guard = lead_lag_guard or CrossVenueLeadLagGuard(pull_threshold_bps=eff_params.lead_pull_bps)
    for c_k, prev_s in summaries.items():
        if isinstance(prev_s, dict) and prev_s.get("lead_basis_bps") is not None:
            guard.load_state_dict(
                {c_k: {"basis_bps": prev_s.get("lead_basis_bps"), "last_update_ms": prev_s.get("lead_basis_updated_ms") or 0}}
            )
    seeded_static_refs: set[str] = set()
    if cex_mids:
        for ref_c, ref_px in cex_mids.items():
            ref_f = float(ref_px)
            if not (math.isfinite(ref_f) and ref_f > 0.0):
                continue
            existing_est = guard._estimators.get(ref_c)
            if existing_est is not None and existing_est._cex_ms > 0:
                seeded_static_refs.add(ref_c)
            elif cex_mids_observed_ms is not None and int(cex_mids_observed_ms) > 0:
                guard.update_reference(ref_c, int(cex_mids_observed_ms), ref_f)
                seeded_static_refs.add(ref_c)

    live_funding_apr: dict[str, float] = {}
    if funding_apr_by_coin:
        for f_c, f_apr in funding_apr_by_coin.items():
            try:
                f_val = float(f_apr)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f_val):
                live_funding_apr[str(f_c)] = f_val
    cur_btc_dvol: float | None = btc_dvol
    cur_btc_dvol_ratio: float | None = btc_dvol_24h_ratio

    engines: dict[str, OnlineTKANEngine] = {}
    vols: dict[str, EWMAVolatilityEstimator] = {}
    vpins: dict[str, OrderFlowToxicityEstimator] = {}
    prev_imb5: dict[str, float] = {}
    last_books: dict[str, L2BookSnapshot] = {}
    resting_quotes: dict[str, dict[str, Any]] = {}
    ws_touch_prog: dict[str, float] = {}
    ws_funding_watermarks: dict[str, int] = {}
    lifetimes_by_coin: dict[str, list[float]] = {}
    tkan_latencies_by_coin: dict[str, list[float]] = {}
    last_ts_ms = int(prev_doc.get("observed_at_ms") or 0)
    pending_pnl_total = 0.0
    ticks_processed = 0
    flushes_completed = 0

    held_dropped = tuple(
        c
        for c, s in summaries.items()
        if c not in eff_coins
        and isinstance(s, dict)
        and abs(float(s.get("inventory_usd") or 0.0)) > 1e-6
    )
    dropped_set = set(held_dropped)
    ws_coins = eff_coins + held_dropped

    for coin in ws_coins:
        prev_s = dict_or_empty(summaries.get(coin))
        cal_c = cal_map[coin] if isinstance(cal_map.get(coin), dict) else {}
        vols[coin] = EWMAVolatilityEstimator(
            horizon_sec=eff_params.horizon_sec,
            half_life_sec=eff_params.vol_half_life_sec,
            default_sigma_bps=float((cal_c or {}).get("empirical_sigma_tau_bps") or eff_params.default_sigma_bps),
        )
        vpins[coin] = OrderFlowToxicityEstimator(
            window_sec=eff_params.vpin_window_sec,
            min_volume_usd=eff_params.vpin_min_volume_usd,
        )
        ws_touch_prog[coin] = float(prev_s.get("arrival_progress") or 0.0)
        ws_funding_watermarks[coin] = max(
            int(prev_s.get("last_funding_accrual_ms") or 0),
            int(prev_s.get("observed_at_ms") or 0),
        )
        raw_lt = prev_s.get("quote_lifetimes_ms")
        lifetimes_by_coin[coin] = [
            float(x)
            for x in (raw_lt if isinstance(raw_lt, list) else [])
            if isinstance(x, (int, float)) and math.isfinite(float(x)) and 0.0 < float(x) <= 5_000.0
        ][-32:]
        fc = tkan_map.get(coin)
        ext_mon = alpha_decay_monitors.get(coin) if alpha_decay_monitors else None
        if fc is not None and fc.is_fitted:
            eng = OnlineTKANEngine(fc, ext_mon)
            prev_tkan_state = prev_s.get("tkan_state")
            if isinstance(prev_tkan_state, dict):
                if ext_mon is not None:
                    eng.load_state_dict({k: v for k, v in prev_tkan_state.items() if k != "monitor"})
                else:
                    eng.load_state_dict(prev_tkan_state)
            if ext_mon is None and coin in persisted_monitors and not eng.state_reset_for_new_model:
                p_mon = persisted_monitors[coin]
                p_mon_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
                p_mon_compatible = not (p_mon_hash and eng.model_hash and p_mon_hash != eng.model_hash)
                if p_mon_compatible and len(p_mon._pairs) > len(eng.monitor._pairs):
                    if eng.model_hash:
                        p_mon.model_hash = eng.model_hash
                    eng.monitor = p_mon
                    eng._last_decay_snap = eng.monitor.snapshot()
            wp = tkan_warmup_map.get(coin)
            if wp and len(eng.monitor._pairs) < eng.monitor.min_samples:
                for p_v, r_v in wp:
                    eng.monitor.update(p_v, r_v)
                eng._last_decay_snap = eng.monitor.snapshot()
            if eng.model_hash:
                eng.monitor.model_hash = eng.model_hash
            engines[coin] = eng

    def _record_quote_lifetime(coin: str, life_ms: float) -> float:
        actual = round(max(1.0, float(life_ms)), 1)
        hist = lifetimes_by_coin.setdefault(coin, [])
        hist.append(actual)
        if len(hist) > 64:
            del hist[:-64]
        return round(float(np.median(hist)), 1)

    def _sweep_expired_resting_quotes(
        *,
        now_ms: int,
        now_mono: float | None = None,
        exclude_coin: str | None = None,
    ) -> None:
        """Refresh quiet resting quotes whose actual elapsed age reached ``eff_refresh_ms``."""
        for c_r, rq in list(resting_quotes.items()):
            if exclude_coin is not None and c_r == exclude_coin:
                continue
            if now_mono is not None and rq.get("placed_mono") is not None:
                age_r = (now_mono - float(rq["placed_mono"])) * 1000.0
            else:
                age_r = float(now_ms - int(rq["placed_ms"]))
            if age_r >= eff_refresh_ms:
                p50_r = _record_quote_lifetime(c_r, age_r)
                rq["placed_ms"] = now_ms
                if now_mono is not None:
                    rq["placed_mono"] = now_mono
                if c_r in summaries and isinstance(summaries[c_r], dict):
                    summaries[c_r]["quote_lifetime_p50_ms"] = p50_r
                    summaries[c_r]["quote_lifetimes_ms"] = list(lifetimes_by_coin[c_r][-32:])

    def _process_book(book: L2BookSnapshot) -> None:
        nonlocal last_ts_ms, pending_pnl_total, ticks_processed
        coin = book.coin
        if coin not in vols:
            return
        ticks_processed += 1
        obs_ms = int(book.observed_ms)
        if obs_ms > last_ts_ms:
            last_ts_ms = obs_ms
        obs_utc = datetime.fromtimestamp(obs_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        prev_book = last_books.get(coin)
        last_books[coin] = book
        mid = book.mid_px
        book_half_sp_bps = 0.5 * book.book_spread_bps

        # Seed static fallback reference AT MOST ONCE with its initial timestamp so max_ref_age_ms expires cleanly.
        if cex_mids and coin in cex_mids and coin not in seeded_static_refs:
            ref_m = float(cex_mids[coin])
            if math.isfinite(ref_m) and ref_m > 0.0:
                init_ref_ms = int(cex_mids_observed_ms) if (cex_mids_observed_ms is not None and int(cex_mids_observed_ms) > 0) else obs_ms
                guard.update_reference(coin, init_ref_ms, ref_m)
            seeded_static_refs.add(coin)
        lead_impulse_bps, lead_pulled = guard.evaluate(coin, obs_ms, mid)
        lead_active = guard.is_active(coin, obs_ms)

        coin_live_gm_ws = growth_mode_by_coin.get(coin) if growth_mode_by_coin is not None else None
        coin_hip3_growth = bool(
            eff_params.hip3_growth_mode and is_hip3_growth_market(coin, growth_mode=coin_live_gm_ws)
        )
        coin_dfs_ws = (
            float(deployer_fee_scale_by_coin[coin])
            if (deployer_fee_scale_by_coin is not None and coin in deployer_fee_scale_by_coin)
            else eff_params.deployer_fee_scale
        )
        coin_params = (
            eff_params
            if (coin_hip3_growth == eff_params.hip3_growth_mode and coin_dfs_ws == eff_params.deployer_fee_scale)
            else replace(eff_params, hip3_growth_mode=coin_hip3_growth, deployer_fee_scale=coin_dfs_ws)
        )
        eff_maker_fee = coin_params.effective_maker_fee_bps()
        eff_fee_floor = eff_maker_fee + coin_params.min_edge_bps
        base_min_half = (
            eff_fee_floor
            if (coin_hip3_growth and eff_fee_floor <= coin_params.min_half_spread_bps)
            else max(coin_params.min_half_spread_bps, eff_fee_floor)
        )

        cal_coin = cal_map[coin] if isinstance(cal_map.get(coin), dict) else None
        cal_ok = bool(cal_coin and is_calibration_entry_healthy(cal_coin))
        cal_min_half = float(cal_coin.get("implied_min_half_spread_bps") or 0.0) if cal_ok and cal_coin is not None else 0.0
        raw_cal_adv = float((cal_coin or {}).get("adverse_term_bps") or 0.0)
        cal_adverse_cap = raw_cal_adv if (cal_ok or (cal_coin is not None and raw_cal_adv > 0.0)) else 1.0
        cal_obs_ms = int((cal_coin or {}).get("observed_at_ms") or 0)
        if cal_coin is not None and cal_obs_ms > 0 and obs_ms >= cal_obs_ms:
            cal_age_min: float | None = round((obs_ms - cal_obs_ms) / 60_000.0, 2)
            cal_stale = bool(cal_age_min > max_calibration_age_hours * 60.0)
        else:
            cal_age_min = None
            cal_stale = bool(cal_coin is not None)

        prev_s = dict(summaries.get(coin) or {})
        prev_inv_usd = float(prev_s.get("inventory_usd") or 0.0)
        sig_tau = vols[coin].update(obs_ms, mid)
        signed_vpin = vpins[coin].signed_vpin(obs_ms)

        tkan_tilt_bps = 0.0
        tkan_alpha_ic = 0.0
        tkan_confidence_scale = 1.0
        tkan_decayed = False
        tkan_warmup_pct = 0.0
        tkan_state_out: dict[str, Any] | None = None
        eng = engines.get(coin)
        if eng is not None:
            t_inf0_ns = time.perf_counter_ns()
            tkan_tilt_bps, d_snap = eng.on_tick(book, ts_ms=obs_ms, mid_px=mid)
            lat_list = tkan_latencies_by_coin.setdefault(coin, [])
            lat_list.append(round(max(0.01, (time.perf_counter_ns() - t_inf0_ns) / 1_000.0), 3))
            if len(lat_list) > 64:
                del lat_list[:-64]
            tkan_alpha_ic = float(d_snap.rolling_ic)
            tkan_confidence_scale = float(d_snap.confidence_scale)
            tkan_decayed = bool(d_snap.decayed)
            tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
            tkan_state_out = eng.to_dict()

        cal_recorded_fee = (
            float(cal_coin["maker_fee_bps"])
            if (cal_coin is not None and cal_coin.get("maker_fee_bps") is not None)
            else float(coin_params.maker_fee_bps)
        )
        eff_cal_min = max(0.0, cal_min_half - max(0.0, cal_recorded_fee - eff_maker_fee)) if cal_ok else 0.0
        eff_min_edge = (
            min(float(coin_params.min_edge_bps), 0.25)
            if (coin_hip3_growth and coin_params.fee_scale_min_book_spread)
            else float(coin_params.min_edge_bps)
        )
        min_required_half = max(base_min_half, eff_cal_min + eff_min_edge) if cal_ok else base_min_half
        eff_cal_floor = min_required_half if cal_ok else 0.0
        depth_tox_bps = interpolate_depth_toxicity_bps(min_required_half, (cal_coin or {}).get("toxicity_by_depth_bps"))
        tox_floor_bps = (eff_maker_fee + depth_tox_bps) if depth_tox_bps > 0.0 else 0.0
        half_sp_bps = max(min_required_half, book_half_sp_bps, tox_floor_bps)
        coin_liq_bias = float((liq_cascade_biases or {}).get(coin) or 0.0)
        coin_funding_apr = float(live_funding_apr.get(coin) or 0.0)
        if not math.isfinite(coin_funding_apr):
            coin_funding_apr = 0.0
        coin_funding_1h_bps = coin_funding_apr * (100.0 / 8760.0)
        coin_funding_overlay_bps = compute_funding_settlement_overlay_bps(
            obs_ms,
            coin_funding_apr,
            apr_threshold=coin_params.funding_overlay_apr_threshold,
            skew_bps=coin_params.funding_overlay_skew_bps,
        )

        ref_med_half_bps = (
            0.5 * float(prev_s.get("median_book_spread_bps") or 0.0)
            if float(prev_s.get("median_book_spread_bps") or 0.0) > 0.0
            else book_half_sp_bps
        )
        eff_max_quote_half = coin_params.effective_max_quoting_half_spread_bps(ref_med_half_bps)

        prev_fills_for_pause = int(prev_s.get("fills_count") or 0)
        prev_mk_for_pause = float(
            prev_s["ewma_markout_bps"]
            if prev_s.get("ewma_markout_bps") is not None
            else (prev_s.get("vw_markout_5s_bps") or 0.0)
        )
        (
            adv_should_pause_ws,
            next_adv_pause_since_ws,
            eff_prev_ewma_mk_ws,
            adv_tox_mult_ws,
            adv_size_scale_ws,
            next_adv_recovery_until_ws,
        ) = _resolve_adverse_markout_pause_state(
            prev_s=prev_s,
            ts_ms=obs_ms,
            prev_fills=prev_fills_for_pause,
            prev_mk=prev_mk_for_pause,
            tkan_alpha_ic=tkan_alpha_ic,
            coin_params=coin_params,
        )
        cal_baseline_sigma_ws = float((cal_coin or {}).get("empirical_sigma_tau_bps") or 0.0)
        sess_vol_mult_ws, sess_vol_pause_ws = _resolve_session_vol_throttle(
            obs_ms,
            sig_tau,
            coin_params,
            baseline_sigma_tau_bps=cal_baseline_sigma_ws if cal_baseline_sigma_ws > 0.0 else None,
            coin=coin,
        )
        eff_tox_mult_ws = max(1.0, adv_tox_mult_ws)
        if adv_size_scale_ws < 0.999:
            eff_ws_ord = max(coin_params.min_order_usd, round(coin_params.base_order_usd * adv_size_scale_ws, 2))
            coin_params = replace(coin_params, base_order_usd=eff_ws_ord)

        dec = compute_as_quotes(
            book,
            AssetSpec(coin=coin, sz_decimals=4, max_leverage=25, growth_mode=coin_hip3_growth),
            inventory_sz=prev_inv_usd / mid,
            sigma_tau_bps=sig_tau,
            params=coin_params,
            toxicity_mult=eff_tox_mult_ws,
            lead_impulse_bps=lead_impulse_bps,
            funding_overlay_bps=coin_funding_overlay_bps,
            funding_rate_1h_bps=coin_funding_1h_bps,
            signed_vpin=signed_vpin,
            rolling_markout_5s_bps=eff_prev_ewma_mk_ws if prev_s.get("ewma_markout_bps") is not None else None,
            tkan_tilt_bps=tkan_tilt_bps,
            tkan_decayed=tkan_decayed,
            liq_cascade_bias=coin_liq_bias,
            depth_toxicity_bps=depth_tox_bps,
            calibrated_min_half_spread_bps=eff_cal_floor,
            rolling_median_half_spread_bps=ref_med_half_bps,
            session_vol_mult=sess_vol_mult_ws,
            btc_dvol=cur_btc_dvol,
            btc_dvol_24h_ratio=cur_btc_dvol_ratio,
            h6_stress_bias=float((h6_stress_biases or {}).get(coin) or 0.0),
        )
        ws_quoted_half_sp_bps = 0.0
        if dec.bid_px is not None and dec.ask_px is not None and mid > 0.0:
            ws_quoted_half_sp_bps = max(0.0, (dec.ask_px - dec.bid_px) / (2.0 * mid) * 1e4)
        elif dec.bid_px is not None and mid > 0.0:
            ws_quoted_half_sp_bps = max(0.0, (mid - dec.bid_px) / mid * 1e4)
        elif dec.ask_px is not None and mid > 0.0:
            ws_quoted_half_sp_bps = max(0.0, (dec.ask_px - mid) / mid * 1e4)
        elif dec.half_spread_bps > 0.0:
            ws_quoted_half_sp_bps = float(dec.half_spread_bps)
        ws_floor_half_sp_bps = half_sp_bps
        if ws_quoted_half_sp_bps > half_sp_bps:
            half_sp_bps = ws_quoted_half_sp_bps

        non_hip3_excluded = bool(
            coin_params.hip3_growth_only
            and not coin_hip3_growth
            and coin_params.maker_fee_bps > 0.0
        )
        is_dropped = bool(coin in dropped_set or (non_hip3_excluded and abs(prev_inv_usd) > 1e-6))

        pause_reason: str | None = None
        if is_dropped:
            pause_reason = "dropped_from_universe_unwind"
        elif coin_params.require_fresh_calibration and (cal_coin is None or cal_age_min is None):
            pause_reason = "missing_calibration"
        elif coin_params.require_fresh_calibration and cal_stale:
            pause_reason = f"stale_calibration:{cal_age_min:.1f}m>{max_calibration_age_hours * 60.0:.0f}m"
        elif coin_params.require_fresh_calibration and not cal_ok:
            pause_reason = "uncalibrated_kappa_fit"
        elif dec.halt_reason is not None:
            pause_reason = dec.halt_reason
        elif sess_vol_pause_ws is not None:
            pause_reason = sess_vol_pause_ws
        elif eff_max_quote_half > 0.0 and ws_floor_half_sp_bps > eff_max_quote_half:
            pause_reason = "wide_spread_adverse_pause"
        elif adv_should_pause_ws:
            pause_reason = (
                f"adverse_markout_pause:{prev_mk_for_pause:.2f}bps<={coin_params.paper_adverse_pause_bps:.2f}bps"
            )

        # Evaluate fills against the ALREADY-RESTING quote's stored limit prices BEFORE applying
        # the new book's pause/cancel/replacement decision so gradual walks across resting quotes
        # and sweep-induced pauses never understate adverse fills or inventory PnL.
        cur_q = resting_quotes.get(coin)
        prev_mid = prev_book.mid_px if prev_book is not None else float(prev_s.get("last_mid_px") or mid)
        if is_corporate_action_price_jump(coin, prev_mid, mid):
            # Re-denominated mark (split): rebase without MTM, drop the quote resting at the old scale
            # (it would "fill" at a pre-split price) and sit out this message.
            prev_mid = mid
            cur_q = None
            resting_quotes.pop(coin, None)
            if pause_reason is None:
                pause_reason = PRICE_DISCONTINUITY_REBASE_REASON
        move_bps =((mid - prev_mid) / prev_mid * 1e4) if prev_mid > 0.0 else 0.0
        best_bid = float(book.best_bid) if book.best_bid > 0.0 else mid
        best_ask = float(book.best_ask) if book.best_ask > 0.0 else mid
        fills_delta = 0
        fill_notional = 0.0
        adverse_fills_delta = 0
        non_adverse_fills_delta = 0
        adverse_cost_bps = 0.0
        fill_half_sp_bps = max(half_sp_bps, eff_cal_floor) if eff_cal_floor > 0.0 else half_sp_bps
        bid_fill_d = 0
        ask_fill_d = 0

        if cur_q is not None:
            resting_bid = float(cur_q["bid_px"]) if cur_q.get("bid_px") is not None else None
            resting_ask = float(cur_q["ask_px"]) if cur_q.get("ask_px") is not None else None
            bid_crossed = resting_bid is not None and (best_ask <= resting_bid + 1e-12 or mid <= resting_bid)
            ask_crossed = resting_ask is not None and (best_bid >= resting_ask - 1e-12 or mid >= resting_ask)
            if bid_crossed and ask_crossed:
                if move_bps <= 0.0:
                    ask_crossed = False
                else:
                    bid_crossed = False
            if bid_crossed or ask_crossed:
                # Only suppress if a fresh cross-venue lead-lag impulse aligned with the sweep pulled the quote pre-arrival
                pre_arrival_pulled = bool(
                    lead_pulled
                    and ((bid_crossed and lead_impulse_bps < 0.0) or (ask_crossed and lead_impulse_bps > 0.0))
                )
                if not pre_arrival_pulled:
                    placed_mid = float(cur_q.get("placed_mid") or prev_mid or mid)
                    ws_dt_s = max(0.05, (obs_ms - int(cur_q["placed_ms"])) / 1000.0)
                    move_since_place_bps = (
                        abs((mid - placed_mid) / placed_mid * 1e4) if placed_mid > 0.0 else abs(move_bps)
                    )
                    scaled_move_bps = move_since_place_bps * math.sqrt(horizon_s / max(ws_dt_s, horizon_s))
                    if bid_crossed and resting_bid is not None:
                        fill_half_sp_bps = (
                            max(0.0, ((placed_mid - resting_bid) / placed_mid) * 1e4)
                            if placed_mid > 0.0
                            else float(cur_q.get("half_sp_bps") or half_sp_bps)
                        )
                        through_bps = max(0.0, ((resting_bid - mid) / resting_bid) * 1e4) if resting_bid > 0.0 else 0.0
                        raw_bid_sz = float(cur_q.get("bid_sz") or 0.0)
                        fill_notional = (
                            raw_bid_sz * resting_bid
                            if (math.isfinite(raw_bid_sz) and raw_bid_sz > 0.0 and resting_bid > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        bid_fill_d = 1
                        adverse_fills_delta = 1 if strict_adverse_fills else 0
                        adverse_cost_bps = min(
                            50.0,
                            max(
                                through_bps,
                                scaled_move_bps,
                                cal_adverse_cap if strict_adverse_fills else min(move_since_place_bps, cal_adverse_cap),
                            ),
                        )
                    elif ask_crossed and resting_ask is not None:
                        fill_half_sp_bps = (
                            max(0.0, ((resting_ask - placed_mid) / placed_mid) * 1e4)
                            if placed_mid > 0.0
                            else float(cur_q.get("half_sp_bps") or half_sp_bps)
                        )
                        through_bps = max(0.0, ((mid - resting_ask) / resting_ask) * 1e4) if resting_ask > 0.0 else 0.0
                        raw_ask_sz = float(cur_q.get("ask_sz") or 0.0)
                        fill_notional = (
                            raw_ask_sz * resting_ask
                            if (math.isfinite(raw_ask_sz) and raw_ask_sz > 0.0 and resting_ask > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        ask_fill_d = 1
                        adverse_fills_delta = 1 if strict_adverse_fills else 0
                        adverse_cost_bps = min(
                            50.0,
                            max(
                                through_bps,
                                scaled_move_bps,
                                cal_adverse_cap if strict_adverse_fills else min(move_since_place_bps, cal_adverse_cap),
                            ),
                        )
            elif coin_params.enable_ws_queue_touch_fills and pause_reason is None and not is_dropped:
                bid_at_bbo = resting_bid is not None and best_bid <= resting_bid + 1e-12
                ask_at_bbo = resting_ask is not None and best_ask >= resting_ask - 1e-12
                bid_pre_pulled = bool(lead_pulled and lead_impulse_bps < 0.0)
                ask_pre_pulled = bool(lead_pulled and lead_impulse_bps > 0.0)
                bid_q_vol = float(cur_q.get("bid_trade_vol_at_px") or 0.0)
                ask_q_vol = float(cur_q.get("ask_trade_vol_at_px") or 0.0)
                bid_q_ahead = float(cur_q.get("bid_queue_ahead_sz") or 0.0)
                ask_q_ahead = float(cur_q.get("ask_queue_ahead_sz") or 0.0)
                bid_order_sz = float(cur_q.get("bid_sz") or 0.0)
                if not (math.isfinite(bid_order_sz) and bid_order_sz > 0.0):
                    bid_order_sz = (float(coin_params.base_order_usd) / resting_bid) if (resting_bid and resting_bid > 0.0) else 0.0
                ask_order_sz = float(cur_q.get("ask_sz") or 0.0)
                if not (math.isfinite(ask_order_sz) and ask_order_sz > 0.0):
                    ask_order_sz = (float(coin_params.base_order_usd) / resting_ask) if (resting_ask and resting_ask > 0.0) else 0.0
                bid_req_vol = bid_q_ahead + max(1e-9, bid_order_sz)
                ask_req_vol = ask_q_ahead + max(1e-9, ask_order_sz)
                bid_trade_filled = bool(
                    bid_at_bbo and not bid_pre_pulled and bid_q_vol > 0.0 and bid_q_vol >= bid_req_vol
                )
                ask_trade_filled = bool(
                    ask_at_bbo and not ask_pre_pulled and ask_q_vol > 0.0 and ask_q_vol >= ask_req_vol
                )
                if bid_trade_filled or ask_trade_filled:
                    if bid_trade_filled and (not ask_trade_filled or move_bps <= 0.0) and resting_bid is not None:
                        fill_half_sp_bps = max(0.0, ((mid - resting_bid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                        raw_bid_sz = float(cur_q.get("bid_sz") or 0.0)
                        fill_notional = (
                            raw_bid_sz * resting_bid
                            if (math.isfinite(raw_bid_sz) and raw_bid_sz > 0.0 and resting_bid > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        bid_fill_d = 1
                        non_adverse_fills_delta = 1
                        adverse_fills_delta = 0
                        adverse_cost_bps = max(0.0, -move_bps) * 0.25
                        cur_q["bid_trade_vol_at_px"] = 0.0
                    elif ask_trade_filled and resting_ask is not None:
                        fill_half_sp_bps = max(0.0, ((resting_ask - mid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                        raw_ask_sz = float(cur_q.get("ask_sz") or 0.0)
                        fill_notional = (
                            raw_ask_sz * resting_ask
                            if (math.isfinite(raw_ask_sz) and raw_ask_sz > 0.0 and resting_ask > 0.0)
                            else float(coin_params.base_order_usd)
                        )
                        fills_delta = 1
                        ask_fill_d = 1
                        non_adverse_fills_delta = 1
                        adverse_fills_delta = 0
                        adverse_cost_bps = max(0.0, move_bps) * 0.25
                        cur_q["ask_trade_vol_at_px"] = 0.0
                elif (bid_at_bbo and not bid_pre_pulled) or (ask_at_bbo and not ask_pre_pulled):
                    prev_obs_t = prev_book.observed_ms if prev_book is not None else int(cur_q.get("placed_ms") or obs_ms)
                    touch_dt_s = min(horizon_s, max(0.0, (obs_ms - prev_obs_t) / 1000.0))
                    if touch_dt_s > 0.0:
                        a_na = float((cal_coin or {}).get("arrival_a_non_adverse_per_sec") or 0.0) if cal_ok else 0.0
                        k_na = float((cal_coin or {}).get("kappa_non_adverse_per_bp") or 0.0) if cal_ok else 0.0
                        eff_a = a_na if (a_na > 0.0 and k_na > 0.0) else 0.08
                        eff_k = k_na if (a_na > 0.0 and k_na > 0.0) else max(coin_params.kappa, 0.05)
                        active_sides = (1 if (bid_at_bbo and not bid_pre_pulled) else 0) + (
                            1 if (ask_at_bbo and not ask_pre_pulled) else 0
                        )
                        ws_prog = ws_touch_prog.get(coin, 0.0) + active_sides * eff_a * math.exp(-eff_k * half_sp_bps) * touch_dt_s
                        if ws_prog >= 1.0:
                            ws_touch_prog[coin] = max(0.0, min(0.99, ws_prog - 1.0))
                            choose_bid = bool(bid_at_bbo and not bid_pre_pulled and (not (ask_at_bbo and not ask_pre_pulled) or move_bps <= 0.0))
                            if choose_bid and resting_bid is not None:
                                fill_half_sp_bps = max(0.0, ((mid - resting_bid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                                raw_bid_sz = float(cur_q.get("bid_sz") or 0.0)
                                fill_notional = (
                                    raw_bid_sz * resting_bid
                                    if (math.isfinite(raw_bid_sz) and raw_bid_sz > 0.0 and resting_bid > 0.0)
                                    else float(coin_params.base_order_usd)
                                )
                                fills_delta = 1
                                bid_fill_d = 1
                                non_adverse_fills_delta = 1
                                adverse_fills_delta = 0
                                adverse_cost_bps = max(0.0, -move_bps) * 0.25
                            elif resting_ask is not None:
                                fill_half_sp_bps = max(0.0, ((resting_ask - mid) / mid) * 1e4) if mid > 0.0 else half_sp_bps
                                raw_ask_sz = float(cur_q.get("ask_sz") or 0.0)
                                fill_notional = (
                                    raw_ask_sz * resting_ask
                                    if (math.isfinite(raw_ask_sz) and raw_ask_sz > 0.0 and resting_ask > 0.0)
                                    else float(coin_params.base_order_usd)
                                )
                                fills_delta = 1
                                ask_fill_d = 1
                                non_adverse_fills_delta = 1
                                adverse_fills_delta = 0
                                adverse_cost_bps = max(0.0, move_bps) * 0.25
                        else:
                            ws_touch_prog[coin] = ws_prog

        quoted_half_sp_bps = (
            ((dec.ask_px - dec.bid_px) / (2.0 * mid)) * 1e4
            if (dec.bid_px is not None and dec.ask_px is not None and mid > 0.0 and dec.ask_px >= dec.bid_px)
            else half_sp_bps
        )
        eff_fill_sp_bps = fill_half_sp_bps if fills_delta > 0 else quoted_half_sp_bps
        realized_markout_bps = eff_fill_sp_bps - eff_maker_fee - adverse_cost_bps

        prev_fills = int(prev_s.get("fills_count") or 0)
        new_fills = prev_fills + fills_delta
        prev_fill_vol = (
            float(prev_s["cum_fill_notional_usd"])
            if prev_s.get("cum_fill_notional_usd") is not None
            else (float(prev_fills) * float(coin_params.base_order_usd))
        )
        new_fill_vol = prev_fill_vol + fill_notional
        prev_mk = float(prev_s["vw_markout_5s_bps"]) if prev_s.get("vw_markout_5s_bps") is not None else 0.0
        alpha_ewma = 0.20
        base_ewma_mk = (
            eff_prev_ewma_mk_ws
            if (prev_s.get("ewma_markout_bps") is not None or eff_prev_ewma_mk_ws != prev_mk_for_pause)
            else prev_mk
        )
        new_ewma_mk = (
            ((1.0 - alpha_ewma) * base_ewma_mk + alpha_ewma * realized_markout_bps)
            if fills_delta > 0
            else base_ewma_mk
        )
        if (
            pause_reason is None
            and coin_params.paper_adverse_pause_bps < 0.0
            and new_fills >= 6
            and new_ewma_mk <= coin_params.paper_adverse_pause_bps
            and not (
                coin_params.paper_adverse_pause_cooldown_min > 0.0
                and (float(prev_s.get("net_pnl_usd") or 0.0) > 0.0 and tkan_alpha_ic >= 0.10)
            )
        ):
            pause_reason = (
                f"adverse_markout_pause:{new_ewma_mk:.2f}bps<={coin_params.paper_adverse_pause_bps:.2f}bps"
            )
            if next_adv_pause_since_ws is None:
                next_adv_pause_since_ws = obs_ms

        inv_mtm_pnl = prev_inv_usd * (move_bps / 1e4)
        prev_fund_wm_ws = max(
            int(ws_funding_watermarks.get(coin) or 0),
            int(prev_s.get("last_funding_accrual_ms") or 0),
            int(prev_s.get("observed_at_ms") or 0),
        )
        settled_h_ws = (
            settled_hours_between(prev_fund_wm_ws, obs_ms, cap_hours=24.0)
            if (prev_fund_wm_ws > 0 and obs_ms > prev_fund_wm_ws)
            else 0.0
        )
        next_fund_wm_ws = max(prev_fund_wm_ws, obs_ms)
        ws_funding_watermarks[coin] = next_fund_wm_ws
        funding_pnl_ws = (
            -prev_inv_usd * (coin_funding_1h_bps * 1e-4) * settled_h_ws
            if (abs(prev_inv_usd) > 1e-6 and settled_h_ws > 0.0 and coin_funding_1h_bps != 0.0)
            else 0.0
        )
        if is_dropped and abs(prev_inv_usd) > 1e-6:
            unwind_notional = abs(prev_inv_usd)
            unwind_fee_bps = 0.90 if coin_hip3_growth else 4.50
            spread_cap_delta = -unwind_notional * (book_half_sp_bps / 1e4)
            adv_sel_delta = 0.0
            maker_fee_delta = -unwind_notional * (unwind_fee_bps / 1e4)
            new_inv_usd = 0.0
        else:
            spread_cap_delta = fill_notional * (eff_fill_sp_bps / 1e4)
            adv_sel_delta = -fill_notional * (adverse_cost_bps / 1e4)
            maker_fee_delta = -fill_notional * (eff_maker_fee / 1e4)
            inv_delta = 0.0
            if bid_fill_d > 0:
                inv_delta += fill_notional
            if ask_fill_d > 0:
                inv_delta -= fill_notional
            # Preserve exact executed inventory (never silently clamp away executed fill exposure)
            new_inv_usd = prev_inv_usd + inv_delta
        tick_coin_pnl = spread_cap_delta + adv_sel_delta + maker_fee_delta + inv_mtm_pnl + funding_pnl_ws
        pending_pnl_total += tick_coin_pnl

        if fills_delta > 0 and pause_reason is None and not is_dropped:
            # Recompute replacement quotes from updated post-fill inventory & markout so skew and
            # max-inventory side disablement reflect the fill before installing replacement quotes.
            dec = compute_as_quotes(
                book,
                AssetSpec(coin=coin, sz_decimals=4, max_leverage=25, growth_mode=coin_hip3_growth),
                inventory_sz=new_inv_usd / mid,
                sigma_tau_bps=sig_tau,
                params=coin_params,
                toxicity_mult=eff_tox_mult_ws,
                lead_impulse_bps=lead_impulse_bps,
                funding_overlay_bps=coin_funding_overlay_bps,
                funding_rate_1h_bps=coin_funding_1h_bps,
                signed_vpin=signed_vpin,
                rolling_markout_5s_bps=new_ewma_mk,
                tkan_tilt_bps=tkan_tilt_bps,
                tkan_decayed=tkan_decayed,
                liq_cascade_bias=coin_liq_bias,
                depth_toxicity_bps=depth_tox_bps,
                calibrated_min_half_spread_bps=eff_cal_floor,
                rolling_median_half_spread_bps=ref_med_half_bps,
                session_vol_mult=sess_vol_mult_ws,
                btc_dvol=cur_btc_dvol,
                btc_dvol_24h_ratio=cur_btc_dvol_ratio,
                h6_stress_bias=float((h6_stress_biases or {}).get(coin) or 0.0),
            )
            if dec.halt_reason is not None:
                pause_reason = dec.halt_reason

        need_refresh = False
        if cur_q is None:
            need_refresh = pause_reason is None and (dec.bid_px is not None or dec.ask_px is not None)
        else:
            age_ms = max(1.0, float(obs_ms - int(cur_q["placed_ms"])))
            if pause_reason is not None or lead_pulled or age_ms >= eff_refresh_ms or fills_delta > 0:
                _record_quote_lifetime(coin, age_ms)
                need_refresh = True
            else:
                bid_changed = should_requote_side(
                    dec.bid_px,
                    dec.bid_sz,
                    (cur_q["bid_px"], cur_q["bid_sz"]) if cur_q.get("bid_px") is not None else None,
                    mid_px=mid,
                    threshold_bps=coin_params.requote_threshold_bps,
                )
                ask_changed = should_requote_side(
                    dec.ask_px,
                    dec.ask_sz,
                    (cur_q["ask_px"], cur_q["ask_sz"]) if cur_q.get("ask_px") is not None else None,
                    mid_px=mid,
                    threshold_bps=coin_params.requote_threshold_bps,
                )
                if bid_changed or ask_changed:
                    _record_quote_lifetime(coin, age_ms)
                    need_refresh = True

        placed_replacement = False
        if need_refresh:
            if pause_reason is None and (dec.bid_px is not None or dec.ask_px is not None):
                resting_quotes[coin] = {
                    "bid_px": dec.bid_px,
                    "bid_sz": dec.bid_sz,
                    "ask_px": dec.ask_px,
                    "ask_sz": dec.ask_sz,
                    "placed_mid": mid,
                    "half_sp_bps": half_sp_bps,
                    "placed_ms": obs_ms,
                    "placed_mono": time.monotonic(),
                    "bid_queue_ahead_sz": (
                        float(book.bid_sz1)
                        if (dec.bid_px is not None and abs(dec.bid_px - best_bid) <= max(1e-9, best_bid * 1e-6))
                        else 0.0
                    ),
                    "ask_queue_ahead_sz": (
                        float(book.ask_sz1)
                        if (dec.ask_px is not None and abs(dec.ask_px - best_ask) <= max(1e-9, best_ask * 1e-6))
                        else 0.0
                    ),
                    "bid_trade_vol_at_px": 0.0,
                    "ask_trade_vol_at_px": 0.0,
                }
                placed_replacement = True
            else:
                resting_quotes.pop(coin, None)

        quote_lifetime_p50_ms = (
            round(float(np.median(lifetimes_by_coin[coin])), 1)
            if lifetimes_by_coin.get(coin)
            else round(eff_refresh_ms, 1)
        )

        new_mk = (
            ((prev_mk * prev_fill_vol) + (realized_markout_bps * fill_notional)) / new_fill_vol
            if (fill_notional > 0.0 and new_fill_vol > 0.0)
            else (prev_mk if new_fills > 0 else 0.0)
        )
        mk_1s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(1.0 / 5.0))
        mk_15s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(15.0 / 5.0))
        mk_30s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(30.0 / 5.0))
        mk_60s = eff_fill_sp_bps - eff_maker_fee - (adverse_cost_bps * math.sqrt(60.0 / 5.0))

        def _upd_ws_mk(key: str, cur_v: float) -> float:
            if new_fills <= 0:
                return 0.0
            raw_prev = prev_s.get(key)
            if raw_prev is not None:
                pv = float(raw_prev)
            else:
                pv = prev_mk if prev_fill_vol > 0.0 else 0.0
            if fill_notional > 0.0 and new_fill_vol > 0.0:
                return round(((pv * prev_fill_vol) + (cur_v * fill_notional)) / new_fill_vol, 3)
            return round(pv, 3)

        prev_bid_q = int(prev_s.get("bid_quotes_count") or 0) + (1 if (placed_replacement and dec.bid_px is not None) else 0)
        prev_ask_q = int(prev_s.get("ask_quotes_count") or 0) + (1 if (placed_replacement and dec.ask_px is not None) else 0)
        new_bid_fills = int(prev_s.get("bid_fills_count") or 0) + bid_fill_d
        new_ask_fills = int(prev_s.get("ask_fills_count") or 0) + ask_fill_d
        lead_pulls_delta = 1 if lead_pulled else 0
        prev_pulls = int(prev_s.get("lead_pulls_count") or 0)
        new_pulls = prev_pulls + lead_pulls_delta
        prev_saved = float(prev_s.get("lead_pull_saved_bps") or 0.0)
        if lead_pulls_delta > 0:
            saved_this = max(0.0, abs(lead_impulse_bps) - half_sp_bps)
            new_saved_bps = round(((prev_saved * prev_pulls) + saved_this) / max(new_pulls, 1), 3)
        else:
            new_saved_bps = round(prev_saved, 3)

        synth_key_ws = "synthetic_vw_markout_60s_bps" if prev_s.get("synthetic_vw_markout_60s_bps") is not None else "vw_markout_60s_bps"
        synth_ws_60s = _upd_ws_mk(synth_key_ws, mk_60s)
        ws_new_pending_60s: list[tuple[str, float, float, float, int]] = []
        if not is_dropped and fills_delta > 0 and fill_notional > 0.0:
            side_tot = max(1, int(bid_fill_d) + int(ask_fill_d))
            if bid_fill_d > 0:
                f_px_b = float((cur_q or {}).get("bid_px") or (dec.bid_px or mid * (1.0 - eff_fill_sp_bps / 1e4)))
                ws_new_pending_60s.append(("bid", f_px_b, fill_notional * (bid_fill_d / side_tot), eff_maker_fee, int(bid_fill_d)))
            if ask_fill_d > 0:
                f_px_a = float((cur_q or {}).get("ask_px") or (dec.ask_px or mid * (1.0 + eff_fill_sp_bps / 1e4)))
                ws_new_pending_60s.append(("ask", f_px_a, fill_notional * (ask_fill_d / side_tot), eff_maker_fee, int(ask_fill_d)))
        ws_mk60_fields = _resolve_and_record_pending_60s_markouts(
            prev_s,
            now_ms=obs_ms,
            mid_px=mid,
            new_fills=ws_new_pending_60s,
            synthetic_vw_60s_bps=synth_ws_60s,
            total_fills_count=new_fills,
        )
        ws_challengers = _update_model_challengers(
            prev_s,
            mid_px=mid,
            microprice_px=book.microprice,
            tkan_tilt_bps=tkan_tilt_bps,
            half_sp_bps=half_sp_bps,
            eff_maker_fee=eff_maker_fee,
            move_bps=move_bps,
            adverse_cost_bps=adverse_cost_bps,
            order_usd=(fill_notional / max(1, fills_delta)) if (fill_notional > 0.0 and fills_delta > 0) else coin_params.base_order_usd,
            non_adverse_fills_delta=non_adverse_fills_delta,
            active_quoting=(pause_reason is None and not is_dropped),
            had_resting_quote=(cur_q is not None and not is_dropped),
            quote_replaced=placed_replacement,
        )

        summaries[coin] = {
            "coin": coin,
            "fills_count": new_fills,
            "cum_fill_notional_usd": round(new_fill_vol, 4),
            "adverse_fills_count": int(prev_s.get("adverse_fills_count") or 0) + adverse_fills_delta,
            "non_adverse_fills_count": int(prev_s.get("non_adverse_fills_count") or 0) + non_adverse_fills_delta,
            "vw_markout_1s_bps": _upd_ws_mk("vw_markout_1s_bps", mk_1s),
            "vw_markout_5s_bps": round(new_mk, 3),
            "vw_markout_15s_bps": _upd_ws_mk("vw_markout_15s_bps", mk_15s),
            "vw_markout_30s_bps": _upd_ws_mk("vw_markout_30s_bps", mk_30s),
            **ws_mk60_fields,
            "model_challengers": ws_challengers,
            "ewma_markout_bps": round(new_ewma_mk, 4),
            "ewma_kappa": round(float(prev_s.get("ewma_kappa") or (cal_coin or {}).get("kappa_per_bp") or eff_params.kappa), 4),
            "net_pnl_usd": round(float(prev_s.get("net_pnl_usd") or 0.0) + tick_coin_pnl, 4),
            "cum_spread_capture_usd": round(float(prev_s.get("cum_spread_capture_usd") or 0.0) + spread_cap_delta, 4),
            "cum_adverse_selection_usd": round(float(prev_s.get("cum_adverse_selection_usd") or 0.0) + adv_sel_delta, 4),
            "cum_inventory_mtm_usd": round(float(prev_s.get("cum_inventory_mtm_usd") or 0.0) + inv_mtm_pnl, 4),
            "cum_maker_fees_usd": round(float(prev_s.get("cum_maker_fees_usd") or 0.0) + maker_fee_delta, 4),
            "cum_funding_usd": round(float(prev_s.get("cum_funding_usd") or 0.0) + funding_pnl_ws, 4),
            "bid_quotes_count": prev_bid_q,
            "ask_quotes_count": prev_ask_q,
            "bid_fills_count": new_bid_fills,
            "ask_fills_count": new_ask_fills,
            "fill_ratio_bid_pct": round((new_bid_fills / prev_bid_q) * 100.0, 2) if prev_bid_q > 0 else 0.0,
            "fill_ratio_ask_pct": round((new_ask_fills / prev_ask_q) * 100.0, 2) if prev_ask_q > 0 else 0.0,
            "quote_lifetime_p50_ms": quote_lifetime_p50_ms,
            "quote_lifetimes_ms": list(lifetimes_by_coin[coin][-32:]),
            "quote_placed_ms": (
                int(resting_quotes[coin]["placed_ms"])
                if coin in resting_quotes
                else (
                    int(prev_s["quote_placed_ms"])
                    if isinstance(prev_s.get("quote_placed_ms"), (int, float)) and int(prev_s["quote_placed_ms"]) > 0
                    else None
                )
            ),
            "lead_pull_saved_bps": new_saved_bps,
            "avg_half_spread_bps": round(eff_fill_sp_bps, 2),
            "bid_half_spread_bps": round(float(dec.bid_half_spread_bps), 4),
            "ask_half_spread_bps": round(float(dec.ask_half_spread_bps), 4),
            "signed_vpin": round(signed_vpin, 4),
            "inventory_usd": round(new_inv_usd, 2),
            "arrival_progress": round(float(ws_touch_prog.get(coin, 0.0)), 4),
            "calibrated_adverse_bps": round(cal_adverse_cap, 3),
            "depth_toxicity_bps": round(depth_tox_bps, 4),
            "lead_active": lead_active,
            "lead_basis_bps": round(float(basis), 4) if (basis := guard.basis_bps(coin)) is not None else None,
            "lead_basis_updated_ms": obs_ms if lead_active else int(prev_s.get("lead_basis_updated_ms") or 0),
            "lead_impulse_bps": round(lead_impulse_bps, 4),
            "lead_pulls_count": new_pulls,
            "liq_cascade_bias": round(coin_liq_bias, 4),
            "funding_apr_pct": round(coin_funding_apr, 2),
            "funding_rate_1h_bps": round(coin_funding_1h_bps, 4),
            "maker_fee_bps": round(eff_maker_fee, 4),
            "hip3_growth_mode": coin_hip3_growth,
            "is_growth_mode": coin_hip3_growth,
            "paused": bool(pause_reason is not None),
            "halt_reason": pause_reason,
            "adverse_pause_since_ms": (
                (next_adv_pause_since_ws if next_adv_pause_since_ws is not None else (int(prev_s.get("adverse_pause_since_ms") or 0) or obs_ms))
                if _is_recoverable_adverse_pause_reason(pause_reason)
                else None
            ),
            "adverse_recovery_until_fills": (
                next_adv_recovery_until_ws
                if (
                    next_adv_recovery_until_ws is not None
                    and not _is_recoverable_adverse_pause_reason(pause_reason)
                    and new_fills < next_adv_recovery_until_ws
                )
                else None
            ),
            "calibration_age_min": cal_age_min,
            "calibration_stale": cal_stale,
            "last_mid_px": round(mid, 6),
            "last_fair_px": round(dec.fair_px, 6),
            "last_bid_px": dec.bid_px,
            "last_ask_px": dec.ask_px,
            "observed_at_ms": obs_ms,
            "last_funding_accrual_ms": next_fund_wm_ws,
            "tkan_observed_at_ms": obs_ms,
            "updated_at_utc": obs_utc,
            "tkan_weights_loaded": bool(eng is not None and eng.forecaster.is_fitted),
            "tkan_warmup_pct": tkan_warmup_pct,
            "tkan_tilt_bps": round(tkan_tilt_bps, 4),
            "tkan_alpha_ic": round(tkan_alpha_ic, 4),
            "tkan_confidence_scale": round(tkan_confidence_scale, 4),
            "tkan_decayed": bool(tkan_decayed),
            **(
                {
                    "tkan_inference_p99_us": round(float(np.percentile(tkan_latencies_by_coin[coin], 99)), 2),
                    "tkan_inference_p50_us": round(float(np.percentile(tkan_latencies_by_coin[coin], 50)), 2),
                    "tkan_inference_latencies_us": list(tkan_latencies_by_coin[coin][-64:]),
                }
                if tkan_latencies_by_coin.get(coin)
                else {}
            ),
            **({"tkan_state": tkan_state_out} if tkan_state_out is not None else {}),
        }

    def _handle_ws_msg(msg: dict[str, Any]) -> None:
        channel = msg.get("channel")
        data = msg.get("data")
        now_ms_fallback = int(time.time() * 1000)
        if channel == "lead_ref" and isinstance(data, dict):
            c_ref = str(data.get("coin") or "").strip()
            ref_mid = float(data.get("mid_px") or 0.0)
            ref_ts = int(data.get("time") or now_ms_fallback)
            if c_ref and ref_mid > 0.0 and math.isfinite(ref_mid):
                guard.update_reference(c_ref, ref_ts, ref_mid)
            return
        if channel == "l2Book" and isinstance(data, dict):
            c_name = str(data.get("coin") or "").strip()
            snap = parse_l2_snapshot(c_name, data, now_ms=now_ms_fallback)
            if snap is not None:
                prev_imb5[c_name] = snap.imbalance5
                _process_book(snap)
                if ws_messages is not None:
                    _sweep_expired_resting_quotes(now_ms=int(snap.observed_ms), exclude_coin=c_name)
        elif channel == "bbo" and isinstance(data, dict):
            c_name = str(data.get("coin") or "").strip()
            snap = parse_bbo_snapshot(c_name, data, prev_imbalance5=prev_imb5.get(c_name, 0.0), now_ms=now_ms_fallback)
            if snap is not None:
                _process_book(snap)
                if ws_messages is not None:
                    _sweep_expired_resting_quotes(now_ms=int(snap.observed_ms), exclude_coin=c_name)
        elif channel == "trades" and isinstance(data, list):
            for tr in data:
                if not isinstance(tr, dict):
                    continue
                c_name = str(tr.get("coin") or "").strip()
                if c_name not in vpins:
                    continue
                try:
                    t_px = float(tr.get("px") or 0.0)
                    t_sz = float(tr.get("sz") or 0.0)
                    t_ms = int(tr.get("time") or now_ms_fallback)
                except (TypeError, ValueError):
                    continue
                if t_px > 0.0 and t_sz > 0.0 and math.isfinite(t_px) and math.isfinite(t_sz):
                    tr_side_raw = str(tr.get("side") or "")
                    vpins[c_name].update(t_ms, tr_side_raw, t_px * t_sz)
                    rq_t = resting_quotes.get(c_name)
                    if rq_t is not None and t_ms >= int(rq_t.get("placed_ms") or 0):
                        tr_side_u = tr_side_raw.upper()
                        r_bid_t = rq_t.get("bid_px")
                        r_ask_t = rq_t.get("ask_px")
                        if tr_side_u in {"A", "S", "SELL"} and r_bid_t is not None and t_px <= float(r_bid_t) + 1e-12:
                            rq_t["bid_trade_vol_at_px"] = float(rq_t.get("bid_trade_vol_at_px") or 0.0) + t_sz
                        elif tr_side_u in {"B", "BUY"} and r_ask_t is not None and t_px >= float(r_ask_t) - 1e-12:
                            rq_t["ask_trade_vol_at_px"] = float(rq_t.get("ask_trade_vol_at_px") or 0.0) + t_sz

    flush_lock = asyncio.Lock()
    flush_task: asyncio.Task[dict[str, Any]] | None = None
    pending_parquet_rows: list[dict[str, Any]] = []
    parquet_flushes_completed = 0

    async def _flush_async(*, write_parquet: bool = False) -> dict[str, Any]:
        nonlocal pending_pnl_total, flushes_completed, parquet_flushes_completed
        async with flush_lock:
            tot_pnl = sum(float(s.get("net_pnl_usd") or 0.0) for s in summaries.values() if isinstance(s, dict))
            eq_usd = round(base_cap + tot_pnl, 2)
            snap_ts_ms = int(last_ts_ms if last_ts_ms > 0 else time.time() * 1000)
            obs_utc = datetime.fromtimestamp(snap_ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            snap_tick_pnl = float(pending_pnl_total)
            pending_pnl_total = 0.0
            tot_fees = sum(abs(float(s.get("cum_maker_fees_usd") or 0.0)) for s in summaries.values() if isinstance(s, dict))
            tot_fills = sum(max(0, int(float(s.get("fills_count") or 0))) for s in summaries.values() if isinstance(s, dict))
            pending_parquet_rows.append(
                {
                    "tick_ms": snap_ts_ms,
                    "observed_at_utc": obs_utc,
                    "equity_usd": float(eq_usd),
                    "tick_pnl_usd": round(snap_tick_pnl, 4),
                    "cum_maker_fees_usd": round(tot_fees, 4),
                    "fills_count": tot_fills,
                }
            )
            if len(pending_parquet_rows) > eff_max_tick_rows:
                del pending_parquet_rows[:-eff_max_tick_rows]
            rows_to_write: list[dict[str, Any]] | None = None
            if write_parquet:
                rows_to_write = list(pending_parquet_rows)
                pending_parquet_rows.clear()
            payload_snap: dict[str, Any] = {
                "mode": "paper_ws",
                "build_sha": ws_build_sha,
                "config_hash": ws_config_hash,
                "starting_capital_usd": base_cap,
                "equity_usd": eq_usd,
                "net_pnl_usd": round(tot_pnl, 4),
                "observed_at_ms": snap_ts_ms,
                "observed_at_utc": obs_utc,
                "quote_refresh_ms": eff_refresh_ms,
                "strict_adverse_fills": bool(strict_adverse_fills),
                "ticks_processed": ticks_processed,
                "active_universe": list(eff_coins),
                "tkan_weights_loaded": any(
                    bool(s.get("tkan_weights_loaded")) for s in summaries.values() if isinstance(s, dict)
                ),
                "btc_dvol": cur_btc_dvol,
                "btc_dvol_24h_ratio": cur_btc_dvol_ratio,
                "summaries": copy.deepcopy(summaries),
            }
            mons_snap = {c: eng.monitor.to_dict() for c, eng in engines.items()}
            models_snap = {c: fc.to_dict() for c, fc in tkan_map.items() if fc.is_fitted} if tkan_map else None
            warmup_snap = {c: list(v) for c, v in tkan_warmup_map.items()} if tkan_warmup_map else None
            await asyncio.to_thread(
                _flush_mm_paper_state_atomic,
                out_dir,
                payload=payload_snap,
                tick_ms=snap_ts_ms,
                obs_utc=obs_utc,
                equity_usd=eq_usd,
                tick_pnl_total=snap_tick_pnl,
                monitors_to_save=mons_snap,
                models_to_save=models_snap,
                warmup_map=warmup_snap,
                write_parquet=write_parquet,
                tick_rows=rows_to_write,
                max_tick_rows=eff_max_tick_rows,
            )
            flushes_completed += 1
            if write_parquet:
                parquet_flushes_completed += 1
            return payload_snap

    def _schedule_background_flush(*, write_parquet: bool) -> bool:
        nonlocal flush_task
        if flush_task is not None:
            if not flush_task.done():
                return False
            if not flush_task.cancelled():
                _ = flush_task.exception()
        flush_task = asyncio.create_task(_flush_async(write_parquet=write_parquet))
        return True

    started_mono = time.monotonic()
    last_flush_mono = started_mono
    last_parquet_flush_mono = started_mono
    last_ref_refresh_mono = started_mono
    last_funding_refresh_mono = started_mono
    last_dvol_refresh_mono = started_mono
    eff_ref_refresh_sec = max(0.5, float(cex_ref_refresh_sec))
    eff_funding_refresh_sec = max(5.0, float(funding_refresh_sec))
    eff_dvol_refresh_sec = max(0.05, float(dvol_refresh_sec))
    ref_refresh_task: asyncio.Task[None] | None = None
    funding_refresh_task: asyncio.Task[None] | None = None
    dvol_refresh_task: asyncio.Task[None] | None = None
    deadline_mono = (started_mono + float(duration_sec)) if float(duration_sec) > 0.0 else None

    async def _refresh_refs_async() -> None:
        if cex_mids_refresher is None:
            return
        try:
            fresh = await asyncio.to_thread(cex_mids_refresher)
        except Exception:
            return
        if isinstance(fresh, dict):
            ref_now_ms = int(time.time() * 1000)
            for ref_c, ref_px in fresh.items():
                try:
                    rf = float(ref_px)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(rf) and rf > 0.0:
                    guard.update_reference(str(ref_c), ref_now_ms, rf)

    def _schedule_ref_refresh() -> bool:
        nonlocal ref_refresh_task
        if cex_mids_refresher is None:
            return False
        if ref_refresh_task is not None:
            if not ref_refresh_task.done():
                return False
            if not ref_refresh_task.cancelled():
                _ = ref_refresh_task.exception()
        ref_refresh_task = asyncio.create_task(_refresh_refs_async())
        return True

    async def _refresh_funding_async() -> None:
        if funding_apr_refresher is None:
            return
        try:
            fresh = await asyncio.to_thread(funding_apr_refresher)
        except Exception:
            return
        if isinstance(fresh, dict):
            for f_c, f_apr in fresh.items():
                try:
                    fv = float(f_apr)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    live_funding_apr[str(f_c)] = fv

    def _schedule_funding_refresh() -> bool:
        nonlocal funding_refresh_task
        if funding_apr_refresher is None:
            return False
        if funding_refresh_task is not None:
            if not funding_refresh_task.done():
                return False
            if not funding_refresh_task.cancelled():
                _ = funding_refresh_task.exception()
        funding_refresh_task = asyncio.create_task(_refresh_funding_async())
        return True

    async def _refresh_dvol_async() -> None:
        nonlocal cur_btc_dvol, cur_btc_dvol_ratio
        if btc_dvol_refresher is None:
            return
        try:
            fresh = await asyncio.to_thread(btc_dvol_refresher)
        except Exception:
            return
        if isinstance(fresh, tuple) and len(fresh) == 2:
            raw_dv, raw_rt = fresh
            next_dv = float(raw_dv) if (raw_dv is not None and math.isfinite(float(raw_dv)) and float(raw_dv) > 0.0) else None
            next_rt = float(raw_rt) if (raw_rt is not None and math.isfinite(float(raw_rt)) and float(raw_rt) > 0.0) else None
            cur_btc_dvol = next_dv
            cur_btc_dvol_ratio = next_rt

    def _schedule_dvol_refresh() -> bool:
        nonlocal dvol_refresh_task
        if btc_dvol_refresher is None:
            return False
        if dvol_refresh_task is not None:
            if not dvol_refresh_task.done():
                return False
            if not dvol_refresh_task.cancelled():
                _ = dvol_refresh_task.exception()
        dvol_refresh_task = asyncio.create_task(_refresh_dvol_async())
        return True

    try:
        if ws_messages is not None:
            for msg in ws_messages:
                if stop_event is not None and stop_event.is_set():
                    break
                now_m_pre = time.monotonic()
                if btc_dvol_refresher is not None and (now_m_pre - last_dvol_refresh_mono) >= eff_dvol_refresh_sec:
                    await _refresh_dvol_async()
                    last_dvol_refresh_mono = time.monotonic()
                if isinstance(msg, dict):
                    _handle_ws_msg(msg)
                now_m = time.monotonic()
                if now_m - last_flush_mono >= eff_flush_sec:
                    do_pq = (now_m - last_parquet_flush_mono) >= eff_parquet_flush_sec
                    await _flush_async(write_parquet=do_pq)
                    last_flush_mono = now_m
                    if do_pq:
                        last_parquet_flush_mono = now_m
        else:
            import websockets

            reconnect_backoff = 0.5
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    break
                try:
                    async with websockets.connect(
                        ws_url, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024
                    ) as ws:
                        reconnect_backoff = 0.5
                        for c_sub in ws_coins:
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "bbo", "coin": c_sub}}))
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": c_sub}}))
                            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": c_sub}}))
                        last_ping = time.monotonic()
                        while True:
                            if stop_event is not None and stop_event.is_set():
                                break
                            now_m = time.monotonic()
                            if deadline_mono is not None and now_m >= deadline_mono:
                                break
                            if now_m - last_ping >= 25.0:
                                await ws.send(json.dumps({"method": "ping"}))
                                last_ping = now_m
                            if cex_mids_refresher is not None and (now_m - last_ref_refresh_mono) >= eff_ref_refresh_sec:
                                if _schedule_ref_refresh():
                                    last_ref_refresh_mono = now_m
                            if funding_apr_refresher is not None and (now_m - last_funding_refresh_mono) >= eff_funding_refresh_sec:
                                if _schedule_funding_refresh():
                                    last_funding_refresh_mono = now_m
                            if btc_dvol_refresher is not None and (now_m - last_dvol_refresh_mono) >= eff_dvol_refresh_sec:
                                if _schedule_dvol_refresh():
                                    last_dvol_refresh_mono = now_m
                            if now_m - last_flush_mono >= eff_flush_sec:
                                do_pq = (now_m - last_parquet_flush_mono) >= eff_parquet_flush_sec
                                if _schedule_background_flush(write_parquet=do_pq):
                                    last_flush_mono = now_m
                                    if do_pq:
                                        last_parquet_flush_mono = now_m
                            # Drive per-market refresh deadlines independently of ws.recv() timeouts so quiet
                            # books never wait behind busy markets on the shared WebSocket connection.
                            _sweep_expired_resting_quotes(now_ms=int(time.time() * 1000), now_mono=now_m)
                            wait_s = eff_refresh_ms / 1000.0
                            if resting_quotes:
                                next_rem = min(
                                    max(0.005, (eff_refresh_ms / 1000.0) - (now_m - float(rq.get("placed_mono", now_m))))
                                    for rq in resting_quotes.values()
                                )
                                wait_s = min(wait_s, next_rem)
                            if deadline_mono is not None:
                                wait_s = min(wait_s, max(0.01, deadline_mono - now_m))
                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=wait_s)
                            except asyncio.TimeoutError:
                                _sweep_expired_resting_quotes(
                                    now_ms=int(time.time() * 1000), now_mono=time.monotonic()
                                )
                                continue
                            try:
                                msg = json.loads(raw)
                            except ValueError:
                                continue
                            if isinstance(msg, dict):
                                _handle_ws_msg(msg)
                            _sweep_expired_resting_quotes(
                                now_ms=int(time.time() * 1000), now_mono=time.monotonic()
                            )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    guard.clear_all()
                    if deadline_mono is not None and time.monotonic() >= deadline_mono:
                        break
                    await asyncio.sleep(min(5.0, reconnect_backoff))
                    reconnect_backoff = min(5.0, reconnect_backoff * 2.0)
    finally:
        if ref_refresh_task is not None:
            await asyncio.gather(ref_refresh_task, return_exceptions=True)
        if funding_refresh_task is not None:
            await asyncio.gather(funding_refresh_task, return_exceptions=True)
        if dvol_refresh_task is not None:
            await asyncio.gather(dvol_refresh_task, return_exceptions=True)
        if flush_task is not None:
            await asyncio.gather(flush_task, return_exceptions=True)
        final_payload = await _flush_async(write_parquet=True)
    final_payload["flushes_completed"] = flushes_completed
    final_payload["parquet_flushes_completed"] = parquet_flushes_completed
    return final_payload

