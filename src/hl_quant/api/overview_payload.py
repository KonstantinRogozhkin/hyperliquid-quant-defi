"""``/api/v1/overview`` payload: base build, per-request overlay, caches and response bytes.

Split out of :func:`hl_quant.api.context.build_api_context`. The pure parts are module functions
(:func:`build_overview_base`, :func:`apply_overview_overlay`, :func:`strip_overview_internal_bloat`,
:func:`overview_health_flags`); :class:`OverviewBuilder` owns the three cache tiers of one app:

1. the expensive *base* (dashboard + paper states), keyed on heartbeat-free artifact stats, the
   worker's job states and a 5-minute bucket;
2. the raw/sanitized *payload* (base + worker heartbeat/risk-watch overlay), keyed on the full
   fingerprint and its freshness validator;
3. the encoded *response bytes* of the full document, keyed on the route's ETag.

Helpers and payload builders are resolved through the ``hl_quant.api.app`` namespace (``api.<name>``)
at call time, so ``hl_quant.api.app.<name>`` stays the single monkeypatch point.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import Any

from hl_quant.api.freshness import FreshnessEvaluator
from hl_quant.autopilot.portfolios.summary import fund_portfolios_summary
from hl_quant.autopilot.trial_view import trial_scoreboard
from hl_quant.common.portfolio_store import cohort_summary_path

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
_OVERVIEW_TOP_LEVEL_UNUSED_TICKS = ("hip3_paper_ticks", "spot_perp_paper_ticks", "autopilot_ticks")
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
    "options_vrp_paper",
    "hip3_tradfi_mm_paper",
    "hip3_equity_rv_paper",
    "cex_dex_basis_paper",
    "crowding_fade_paper",
    "hlp_flow_liq_paper",
)
_EMPTY_DOCTOR_SUMMARY = {"total_checks": 0, "ok": 0, "warn": 0, "crit": 0}


def build_overview_base(
    api: ModuleType, data_root: Path, build_payload: dict[str, Any], worker_doc: dict[str, Any] | None
) -> dict[str, Any]:
    """Expensive part of the overview: dashboard, paper states, MM feature health, trial, fund, payback."""
    payload = api.collect_dashboard_payload(data_root)
    payload["build_info"] = dict(build_payload)
    payload["worker_status"] = worker_doc
    payload["paper_positions"] = api._read_metamodel_positions(data_root)
    payload["testnet_audit_recent"] = api._read_testnet_audit_tail(data_root, limit=15)
    payload["testnet_risk"] = api._read_json(data_root / "hl_testnet_risk" / "latest.json")
    payload["mm_paper_queue"] = api._read_json(data_root / "hl_mm_paper_queue" / "summary.json")
    payload["boros_paper"] = api._read_json(data_root / "hl_boros_paper" / "state.json")
    payload["micro_alpha_paper"] = api._read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    payload["xsec_alpha_paper"] = api._read_json(data_root / "hl_xsec_alpha_paper" / "state.json")
    payload["xs_funding_shock_paper"] = api._read_json(data_root / "hl_xs_funding_shock_paper" / "state.json")
    payload["xs_session_vol_paper"] = api._read_json(data_root / "hl_xs_session_vol_paper" / "state.json")
    payload["xs_clv_pressure_paper"] = api._read_json(data_root / "hl_xs_clv_pressure_paper" / "state.json")
    payload["xs_funding_vr_paper"] = api._read_json(data_root / "hl_xs_funding_vr_paper" / "state.json")
    payload["listing_short_paper"] = api._read_json(data_root / "hl_listing_short_paper" / "state.json")
    payload["promoted_alpha_pool_paper"] = api._read_json(data_root / "hl_promoted_alpha_pool_paper" / "state.json")
    payload["options_vrp_paper"] = api._read_json(data_root / "hl_options_vrp_paper" / "state.json")
    payload["hip3_tradfi_mm_paper"] = api._read_json(data_root / "hl_hip3_tradfi_mm_paper" / "state.json")
    payload["hip3_equity_rv_paper"] = api._read_json(data_root / "hl_hip3_equity_rv_paper" / "state.json")
    payload["cex_dex_basis_paper"] = api._read_json(data_root / "hl_cex_dex_basis_paper" / "state.json")
    payload["crowding_fade_paper"] = api._read_json(data_root / "hl_crowding_fade_paper" / "state.json")
    payload["hlp_flow_liq_paper"] = api._read_json(data_root / "hl_hlp_flow_liq_paper" / "state.json")
    from hl_quant.hl_promoted_alpha_pool import build_promoted_alphas_view
    from hl_quant.alpha.forward_paper import build_forward_paper_view
    from hl_quant.data.uw_feed import build_uw_feed_view

    payload["promoted_alpha_pool_summary"] = build_promoted_alphas_view(data_root)
    payload["forward_paper_summary"] = build_forward_paper_view(data_root)
    payload["uw_feed_summary"] = build_uw_feed_view(data_root)
    if payload.get("yield_stack") is None:
        payload["yield_stack"] = api._read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    if payload.get("hlp_hedge") is None:
        payload["hlp_hedge"] = api._read_json(data_root / "hl_hlp_hedge" / "snapshot.json")

    # Enrich mm_session & mm_paper_queue with top-level feature_health (silent ML / fee-tier breakdown)
    mm_cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    mm_cal_doc = payload.get("mm_calibration") if isinstance(payload.get("mm_calibration"), dict) else api._read_json(mm_cal_path)
    mm_cal_mtime_ms: int | None = None
    if mm_cal_path.is_file():
        try:
            mm_cal_mtime_ms = int(mm_cal_path.stat().st_mtime * 1000.0)
        except OSError:
            mm_cal_mtime_ms = None
    mm_sess_raw = payload.get("mm_session")
    mm_pq_raw = payload.get("mm_paper_queue")
    mm_same_doc = isinstance(mm_sess_raw, dict) and isinstance(mm_pq_raw, dict) and mm_sess_raw == mm_pq_raw
    mm_fh: dict[str, Any] | None = None
    if isinstance(mm_sess_raw, dict):
        mm_fh = api.build_mm_feature_health(
            mm_sess_raw,
            calibration=mm_cal_doc,
            calibration_mtime_ms=mm_cal_mtime_ms,
        )
        payload["mm_session"] = {**mm_sess_raw, "feature_health": mm_fh}
    if isinstance(mm_pq_raw, dict):
        mm_pq_fh = (
            mm_fh
            if (mm_same_doc and mm_fh is not None)
            else api.build_mm_feature_health(
                mm_pq_raw,
                calibration=mm_cal_doc,
                calibration_mtime_ms=mm_cal_mtime_ms,
            )
        )
        payload["mm_paper_queue"] = {**mm_pq_raw, "feature_health": mm_pq_fh}

    payload["autopilot_trial"] = trial_scoreboard(api._read_json(cohort_summary_path(data_root)))
    payload["fund_portfolios"] = fund_portfolios_summary(data_root)
    payload["payback"] = api.build_payback_payload(data_root, overview=payload)
    return payload


def apply_overview_overlay(
    api: ModuleType, data_root: Path, base_payload: dict[str, Any], worker_doc: dict[str, Any] | None
) -> dict[str, Any]:
    """Cheap per-request part: heartbeat, risk watch, freshness, disabled metamodel, testnet diagnostics."""
    payload = dict(base_payload)
    payload["worker_status"] = worker_doc
    payload["autopilot_watch"] = api._public_risk_watch(data_root)
    payload["artifact_freshness"] = api.collect_artifact_freshness(data_root)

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
    tn_diag_bundle = api.build_testnet_alo_diagnostics(data_root, overview=payload)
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


def strip_overview_internal_bloat(doc: dict[str, Any]) -> dict[str, Any]:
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


def overview_health_flags(doc_flags: dict[str, Any] | None) -> tuple[dict[str, Any], list[Any]]:
    """``(system_health_flags, active_anomalies)`` of the overview from a doctor payload."""
    doc = doc_flags or {}
    health_flags = {
        "overall_status": doc.get("overall_status", "OK"),
        "summary": doc.get("summary", dict(_EMPTY_DOCTOR_SUMMARY)),
        "invariants_summary": doc.get("invariants_summary") or {},
        "active_alerts": [
            {"check_id": c["check_id"], "status": c["status"], "summary": c["summary"]}
            for c in (doc.get("checks") or [])
            if isinstance(c, dict) and c.get("status") != "OK"
        ],
    }
    return health_flags, list(doc.get("active_anomalies") or [])


class OverviewBuilder:
    """Cached overview payload and response bytes of one app (see the module docstring for the tiers)."""

    def __init__(
        self,
        *,
        api: ModuleType,
        data_root: Path,
        build_payload: dict[str, Any],
        freshness: FreshnessEvaluator,
        cache_lock: threading.Lock | threading.RLock,
        health: Callable[[], tuple[dict[str, Any], list[Any]]],
        clock: Any = time,
        turn: threading.Lock | None = None,
    ) -> None:
        self._api = api
        self._data_root = data_root
        self._build_payload = build_payload
        self._freshness = freshness
        self._lock = cache_lock
        self._health = health
        self._clock = clock
        # Background rebuilds of the whole app run one at a time (``BackgroundRefresher.turn``).
        self._turn = turn if turn is not None else threading.Lock()
        self._base_build_lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._response_build_lock = threading.Lock()
        self._base_cache: dict[str, Any] = {"fp": None, "payload": None}
        self._cache: dict[str, Any] = {"fp": None, "raw": None, "sanitized": None}
        # ``parts`` are the inputs of an ``?include=`` answer: stripped document, health flags, anomalies.
        self.response_cache: dict[str, Any] = {"etag": None, "json_bytes": None, "built_mono": 0.0, "parts": None}
        self._bg_refreshing = False

    def _cached(self, fp: Any, sanitized: bool) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """``(hit, raw_to_sanitize)`` for ``fp``; caller holds ``self._lock``."""
        if self._cache["fp"] == fp and self._cache["raw"] is not None:
            if not sanitized:
                return self._cache["raw"], None
            if self._cache["sanitized"] is not None:
                return self._cache["sanitized"], None
            return None, self._cache["raw"]
        return None, None

    def _sanitize_cached(self, fp: Any, raw: dict[str, Any]) -> dict[str, Any]:
        clean = self._api.sanitize_json(raw)
        with self._lock:
            if self._cache["fp"] == fp:
                self._cache["sanitized"] = clean
        return clean

    def _base(self, worker_doc: dict[str, Any] | None) -> dict[str, Any]:
        api = self._api
        data_fp = self._freshness.artifact_fingerprint(
            id(api.collect_dashboard_payload),
            include_worker_status=False,
            include_ttl_bucket=False,
        )
        base_fp = (
            data_fp,
            worker_doc is not None,
            api._worker_job_states_signature(worker_doc),
            int(self._clock.time() // 300),
        )
        with self._lock:
            if self._base_cache["fp"] == base_fp and self._base_cache["payload"] is not None:
                return self._base_cache["payload"]
        with self._base_build_lock:
            with self._lock:
                if self._base_cache["fp"] == base_fp and self._base_cache["payload"] is not None:
                    return self._base_cache["payload"]
            base_payload = build_overview_base(api, self._data_root, self._build_payload, worker_doc)
            with self._lock:
                self._base_cache["fp"] = base_fp
                self._base_cache["payload"] = base_payload
            return base_payload

    def payload(self, *, sanitized: bool = False) -> dict[str, Any]:
        """Full overview (raw, or sanitized with ``sanitized=True``), rebuilt only when its inputs change."""
        api = self._api
        full_fp = self._freshness.artifact_fingerprint(id(api.collect_dashboard_payload), include_ttl_bucket=False)
        fp = (full_fp, self._freshness.freshness_validator(full_fp, max_age_bucket_s=120))
        with self._lock:
            hit, to_sanitize = self._cached(fp, sanitized)
        if hit is not None:
            return hit
        if to_sanitize is not None:
            return self._sanitize_cached(fp, to_sanitize)

        with self._build_lock:
            with self._lock:
                hit, to_sanitize = self._cached(fp, sanitized)
            if hit is not None:
                return hit
            if to_sanitize is not None:
                return self._sanitize_cached(fp, to_sanitize)

            worker_doc = api._read_json(self._data_root / "hl_worker_status.json")
            built = apply_overview_overlay(api, self._data_root, self._base(worker_doc), worker_doc)
            clean = api.sanitize_json(built) if sanitized else None
            with self._lock:
                self._cache["fp"] = fp
                self._cache["raw"] = built
                self._cache["sanitized"] = clean
            return clean if sanitized and clean is not None else built

    def response_bytes(self, etag: str) -> bytes:
        """Encoded full ``/overview`` response for ``etag`` (stripped, sanitized, with health flags)."""
        with self._response_build_lock:
            with self._lock:
                if self.response_cache["etag"] == etag and self.response_cache["json_bytes"] is not None:
                    return self.response_cache["json_bytes"]
            # Drop the engine ring buffers before the recursive redaction pass: they never leave
            # the process, so scanning them first only burned CPU. Everything emitted is still
            # sanitized below; the doctor keeps reading the full sanitized overview.
            stripped = strip_overview_internal_bloat(self.payload(sanitized=False))
            health_flags, active_anomalies = self._health()
            combined = {
                **self._api.sanitize_json(stripped),
                "system_health_flags": health_flags,
                "active_anomalies": active_anomalies,
            }
            serialized = json.dumps(combined, allow_nan=False, separators=(",", ":")).encode("utf-8")
            with self._lock:
                self.response_cache["etag"] = etag
                self.response_cache["json_bytes"] = serialized
                self.response_cache["built_mono"] = self._clock.monotonic()
                self.response_cache["parts"] = (stripped, health_flags, active_anomalies)
            return serialized

    def is_hot(self, etag: str) -> bool:
        with self._lock:
            return self.response_cache["etag"] == etag and self.response_cache["json_bytes"] is not None

    def trigger_bg_refresh(self, target_etag: str) -> None:
        """Rebuild the response bytes for ``target_etag`` in one background thread (no-op while one runs)."""
        with self._lock:
            if self._bg_refreshing:
                return
            self._bg_refreshing = True

        def _worker() -> None:
            try:
                with self._turn:
                    self.response_bytes(target_etag)
            except Exception:
                self._api.logger.debug("background overview refresh failed", exc_info=True)
            finally:
                with self._lock:
                    self._bg_refreshing = False

        try:
            threading.Thread(target=_worker, name="hl-api-ov-swr", daemon=True).start()
        except Exception:
            with self._lock:
                self._bg_refreshing = False
            raise


__all__ = [
    "OverviewBuilder",
    "apply_overview_overlay",
    "build_overview_base",
    "overview_health_flags",
    "strip_overview_internal_bloat",
]
