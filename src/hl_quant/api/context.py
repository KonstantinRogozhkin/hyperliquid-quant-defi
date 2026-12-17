"""Shared per-app state of the read-only FastAPI backend (caches, ETag/freshness helpers, warmup).

``create_app()`` builds exactly one :class:`ApiContext` per application via :func:`build_api_context`
and hands it to every ``hl_quant.api.routers`` factory. The context replaces the former
``create_app()`` closure: it owns the resolved ``data_root``/build metadata, the SIWE auth manager and
live-desk service, the overview/analytics/sub-route caches with their locks, the ETag and freshness
helpers and the warmup ``lifespan``. All of this was moved verbatim from ``create_app()``.

Module-level helpers, constants and payload builders are still resolved through the
``hl_quant.api.app`` namespace (``ctx.api`` / ``api.<name>``) at call time, exactly like the former
closure resolved them as ``app.py`` globals. This keeps ``hl_quant.api.app.<name>`` the single
patch point (``monkeypatch.setattr(hl_quant.api.app, "build_desk_analytics_payload", ...)``) and keeps
function-identity cache fingerprints (``id(api.collect_dashboard_payload)``) unchanged.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import Any

from fastapi import FastAPI, Request, Response

from hl_quant.api.analytics_cache import AnalyticsCache, AnalyticsVersion
from hl_quant.autopilot.portfolios.summary import fund_portfolios_summary
from hl_quant.autopilot.trial_view import trial_scoreboard
from hl_quant.live_desk import LiveDeskService, SiweAuthManager
from hl_quant.common.portfolio_store import portfolio_store

# Sanitized sub-route payloads kept per app (LRU) and remembered 404s for opted-in routes.
_SUBROUTE_CACHE_MAX = 128
_SUBROUTE_MISS_CACHE_MAX = 256


@dataclass(frozen=True)
class ApiContext:
    """Per-app shared state handed to every router factory (built once by :func:`build_api_context`)."""

    api: ModuleType
    data_root: Path
    build_sha: str
    built_at: str
    build_payload: dict[str, Any]
    should_warmup: bool
    siwe_auth: SiweAuthManager
    live_desk: LiveDeskService
    allowed_cors_set: set[str]
    api_http_telemetry: Any
    lifespan: Callable[[FastAPI], Any]
    cache_lock: threading.Lock
    overview_response_cache: dict[str, Any]
    analytics_cache: AnalyticsCache
    artifact_fingerprint: Callable[..., tuple[Any, ...]]
    freshness_validator: Callable[..., tuple[Any, ...]]
    weak_etag: Callable[..., str]
    maybe_not_modified: Callable[[Request, Response, str], Response | None]
    realtime_v2_stat_sig: Callable[[], tuple[tuple[str, int, int, int], ...]]
    build_overview_payload: Callable[..., dict[str, Any]]
    build_analytics_cached: Callable[..., dict[str, Any]]
    doctor_checks: Callable[..., dict[str, Any]]
    overview_health: Callable[..., tuple[dict[str, Any], list[Any]]]
    build_overview_response_bytes: Callable[[str], bytes]
    trigger_overview_bg_refresh: Callable[[str], None]
    strip_overview_internal_bloat: Callable[[dict[str, Any]], dict[str, Any]]
    cached_subroute: Callable[..., Any]
    worker_state_signature: Callable[[], tuple[Any, ...]]


def build_api_context(
    *,
    api: ModuleType,
    data_root: Path | None,
    build_sha: str | None,
    built_at: str | None,
    auth_manager: SiweAuthManager | None,
    live_service: LiveDeskService | None,
    warmup: bool | None,
    allowed_cors_set: set[str],
    api_http_telemetry: Any,
) -> ApiContext:
    """Resolve config and build the shared caches/helpers formerly defined inside ``create_app()``."""
    resolved_data_root = Path(
        data_root if data_root is not None else os.environ.get("HL_DATA_ROOT", "data/paper")
    )
    resolved_sha = (build_sha if build_sha is not None else os.environ.get("HL_BUILD_SHA", "dev")).strip() or "dev"
    resolved_built_at = (built_at if built_at is not None else os.environ.get("HL_BUILT_AT", "")).strip()
    siwe_auth = auth_manager if auth_manager is not None else api.SiweAuthManager()
    live_desk = live_service if live_service is not None else api.LiveDeskService()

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
                ov_fp_w = _artifact_fingerprint(id(api.collect_dashboard_payload), ttl_seconds=30, include_ttl_bucket=False)
                ov_etag_w = _weak_etag(
                    "overview:all",
                    ov_fp_w,
                    extra=_freshness_validator(ov_fp_w, max_age_bucket_s=120),
                )
                with cache_lock:
                    ov_hot = overview_response_cache["etag"] == ov_etag_w and overview_response_cache["json_bytes"] is not None
                if not ov_hot:
                    _build_overview_response_bytes(ov_etag_w)
                analytics_cache.get()

            def _run_warmup_loop() -> None:
                try:
                    _warm_once()
                except Exception:
                    api.logger.exception("startup warmup failed; continuing with lazy cache")
                while not stop_event.wait(15.0):
                    try:
                        _warm_once()
                    except Exception:
                        api.logger.debug("background cache refresh iteration failed", exc_info=True)

            threading.Thread(target=_run_warmup_loop, name="hl-api-warmup", daemon=True).start()
        try:
            yield
        finally:
            stop_event.set()

    build_payload = {
        "service": "hl-backend",
        "sha": resolved_sha,
        "built_at": resolved_built_at,
    }

    cache_lock = threading.Lock()
    overview_base_build_lock = threading.Lock()
    overview_build_lock = threading.Lock()
    overview_response_build_lock = threading.Lock()

    subroute_lock_stripes: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))
    overview_base_cache: dict[str, Any] = {"fp": None, "payload": None}
    overview_cache: dict[str, Any] = {"fp": None, "raw": None, "sanitized": None}
    overview_response_cache: dict[str, Any] = {"etag": None, "json_bytes": None, "built_mono": 0.0}
    overview_bg_refreshing: dict[str, bool] = {"active": False}
    # Bounded LRU: evicting the least recently used route keeps hot doctor/gates/attribution entries
    # warm when many per-ID keys (trade timelines) arrive, instead of flushing the whole cache.
    subroute_cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
    # 404s (builder returned ``None``) for routes that opt in, under the same fingerprint a hit would
    # use. Kept apart so a stream of unknown IDs can never evict positive entries.
    subroute_miss_cache: OrderedDict[str, Any] = OrderedDict()

    def _get_subroute_lock(route_key: str) -> threading.Lock:
        idx = int.from_bytes(hashlib.blake2b(route_key.encode("utf-8"), digest_size=4).digest(), "big") % len(
            subroute_lock_stripes
        )
        return subroute_lock_stripes[idx]

    def _realtime_v2_stat_sig() -> tuple[tuple[str, int, int, int], ...]:
        if not resolved_data_root.is_dir():
            return ()
        stats: list[tuple[str, int, int, int]] = []
        for rel in api._REALTIME_V2_CACHE_PATHS:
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
        # Apply minute marks and heartbeats after the expensive portfolio build.
        # The full response ETag still changes whenever either snapshot changes.
        volatile = {api.ARTIFACT_FILES["worker_status"], api.ARTIFACT_FILES["autopilot_watch"]}
        if dir_exists:
            for rel in dict.fromkeys((*api.ARTIFACT_FILES.values(), *api._BATCH_EXTRA_CACHE_PATHS)):
                if not include_worker_status and rel in volatile:
                    continue
                target = resolved_data_root / rel
                if not include_worker_status and rel == "deploy_epoch.json":
                    # publish_status rewrites this file on each heartbeat. Keep epoch
                    # cutoffs, history and config changes in the analytics version.
                    epoch = api._read_json(target)
                    if epoch is not None:
                        stable = {k: v for k, v in epoch.items() if k not in {"last_seen_ms", "last_seen_utc"}}
                        encoded = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
                        stats.append((rel, 0, len(encoded), hashlib.sha256(encoded).hexdigest()))
                        continue
                try:
                    st = target.stat()
                    stats.append((rel, st.st_mtime_ns, st.st_size, st.st_ino))
                except OSError:
                    stats.append((rel, -1, -1, -1))
            if include_realtime_v2:
                stats.extend(_realtime_v2_stat_sig())
        expose_flag = os.environ.get("HL_EXPOSE_ACCOUNT_ADDRESS", "").strip().lower() in {"1", "true", "yes", "on"}
        bucket = int(time.monotonic() // max(1, int(ttl_seconds))) if include_ttl_bucket else 0
        return (dir_exists, bucket, extra_id, expose_flag, tuple(stats))

    worker_state_sig_cache: dict[str, Any] = {"stat": None, "sig": ()}

    def _worker_state_signature() -> tuple[Any, ...]:
        """Heartbeat-free identity of the worker: job states, build and restart.

        The worker rewrites its status file every 15s for the heartbeat alone. Derived routes
        only change meaning when a job starts, finishes, fails or is toggled, or when the worker
        restarts on another build, so they key on this instead of the file's mtime.
        """
        path = resolved_data_root / api.ARTIFACT_FILES["worker_status"]
        try:
            st = path.stat()
        except OSError:
            return ()
        stat_key = (st.st_mtime_ns, st.st_size, st.st_ino)
        with cache_lock:
            if worker_state_sig_cache["stat"] == stat_key:
                return worker_state_sig_cache["sig"]
        doc = api._read_json(path)
        sig: tuple[Any, ...] = (
            (
                api._worker_job_states_signature(doc),
                doc.get("build_sha"),
                doc.get("started_at_utc"),
                doc.get("testnet_execution_enabled"),
            )
            if doc is not None
            else ()
        )
        with cache_lock:
            worker_state_sig_cache["stat"] = stat_key
            worker_state_sig_cache["sig"] = sig
        return sig

    def _risk_watch_stat() -> tuple[int, int, int]:
        try:
            st = (resolved_data_root / api.ARTIFACT_FILES["autopilot_watch"]).stat()
        except OSError:
            return (-1, -1, -1)
        return (st.st_mtime_ns, st.st_size, st.st_ino)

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
                or (((now_s - (mtime_ns / 1e9)) / 60.0) > float(api.ARTIFACT_SLA_MINUTES.get(key, 300))),
            )
            for key, rel in api.ARTIFACT_FILES.items()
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
        payload = api.collect_dashboard_payload(resolved_data_root)
        payload["build_info"] = dict(build_payload)
        payload["worker_status"] = worker_doc
        payload["paper_positions"] = api._read_metamodel_positions(resolved_data_root)
        payload["testnet_audit_recent"] = api._read_testnet_audit_tail(resolved_data_root, limit=15)
        payload["testnet_risk"] = api._read_json(resolved_data_root / "hl_testnet_risk" / "latest.json")
        payload["mm_paper_queue"] = api._read_json(resolved_data_root / "hl_mm_paper_queue" / "summary.json")
        payload["boros_paper"] = api._read_json(resolved_data_root / "hl_boros_paper" / "state.json")
        payload["micro_alpha_paper"] = api._read_json(resolved_data_root / "hl_micro_alpha_paper" / "state.json")
        payload["xsec_alpha_paper"] = api._read_json(resolved_data_root / "hl_xsec_alpha_paper" / "state.json")
        payload["xs_funding_shock_paper"] = api._read_json(resolved_data_root / "hl_xs_funding_shock_paper" / "state.json")
        payload["xs_session_vol_paper"] = api._read_json(resolved_data_root / "hl_xs_session_vol_paper" / "state.json")
        payload["xs_clv_pressure_paper"] = api._read_json(resolved_data_root / "hl_xs_clv_pressure_paper" / "state.json")
        payload["xs_funding_vr_paper"] = api._read_json(resolved_data_root / "hl_xs_funding_vr_paper" / "state.json")
        payload["listing_short_paper"] = api._read_json(resolved_data_root / "hl_listing_short_paper" / "state.json")
        payload["promoted_alpha_pool_paper"] = api._read_json(
            resolved_data_root / "hl_promoted_alpha_pool_paper" / "state.json"
        )
        from hl_quant.hl_promoted_alpha_pool import build_promoted_alphas_view

        payload["promoted_alpha_pool_summary"] = build_promoted_alphas_view(resolved_data_root)
        if payload.get("yield_stack") is None:
            payload["yield_stack"] = api._read_json(resolved_data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
        if payload.get("hlp_hedge") is None:
            payload["hlp_hedge"] = api._read_json(resolved_data_root / "hl_hlp_hedge" / "snapshot.json")

        # Enrich mm_session & mm_paper_queue with top-level feature_health (silent ML / fee-tier breakdown)
        mm_cal_path = resolved_data_root / "hl_mm_calibration" / "calibration.json"
        mm_cal_doc = payload.get("mm_calibration") if isinstance(payload.get("mm_calibration"), dict) else api._read_json(mm_cal_path)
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

        payload["autopilot_trial"] = trial_scoreboard(
            api._read_json(portfolio_store(resolved_data_root).forward_trial_summary)
        )
        payload["fund_portfolios"] = fund_portfolios_summary(resolved_data_root)
        payload["payback"] = api.build_payback_payload(resolved_data_root, overview=payload)
        return payload

    def _apply_overview_overlay(base_payload: dict[str, Any], worker_doc: dict[str, Any] | None) -> dict[str, Any]:
        payload = dict(base_payload)
        payload["worker_status"] = worker_doc
        payload["autopilot_watch"] = api._public_risk_watch(resolved_data_root)
        payload["artifact_freshness"] = api.collect_artifact_freshness(resolved_data_root)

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
        tn_diag_bundle = api.build_testnet_alo_diagnostics(resolved_data_root, overview=payload)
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
        full_fp = _artifact_fingerprint(id(api.collect_dashboard_payload), include_ttl_bucket=False)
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
            clean_cached = api.sanitize_json(cached_raw)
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
                clean_cached = api.sanitize_json(cached_raw)
                with cache_lock:
                    if overview_cache["fp"] == fp:
                        overview_cache["sanitized"] = clean_cached
                return clean_cached

            worker_doc = api._read_json(resolved_data_root / "hl_worker_status.json")
            data_fp = _artifact_fingerprint(
                id(api.collect_dashboard_payload),
                include_worker_status=False,
                include_ttl_bucket=False,
            )
            base_time_bucket = int(time.time() // 300)
            base_fp = (
                data_fp,
                worker_doc is not None,
                api._worker_job_states_signature(worker_doc),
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
            clean = api.sanitize_json(built) if sanitized else None
            with cache_lock:
                overview_cache["fp"] = fp
                overview_cache["raw"] = built
                overview_cache["sanitized"] = clean
            return clean if sanitized and clean is not None else built

    def _analytics_version(window: str, epoch_id: str | None) -> AnalyticsVersion:
        fp = _artifact_fingerprint(
            id(api.build_desk_analytics_payload), include_worker_status=False, include_ttl_bucket=False
        )
        # resolve_deploy_epoch may use the worker's identity/start time even for a partial
        # deploy_epoch.json. Heartbeats and job progress alone do not change any returns.
        worker = api._read_json(resolved_data_root / api.ARTIFACT_FILES["worker_status"]) or {}
        ttl = 300 if window == "itd" and epoch_id is None else 120
        extra = (int(time.time() // ttl), worker.get("build_sha"), worker.get("started_at_utc"))
        etag = _weak_etag(f"analytics:{window}:{epoch_id or ''}", fp, extra=extra)
        return AnalyticsVersion(etag=etag, expose_addresses=fp[3])

    analytics_cache = AnalyticsCache(
        version=_analytics_version,
        build=lambda: api.build_desk_analytics_payload(resolved_data_root),
        sanitize=lambda raw: api.sanitize_json(raw),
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

    def _doctor_checks(
        window: str, epoch_id: str | None, overview: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _cached_subroute(
            f"doctor:{window}:{epoch_id or ''}",
            lambda: api.build_doctor_diagnostics_payload(
                resolved_data_root,
                window=window,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=epoch_id,
                overview=overview if overview is not None else _build_overview_payload(sanitized=True),
                # Serve the last good analytics while a background rebuild runs (server mode, same
                # SWR rule as /api/v1/analytics) so a doctor miss never blocks on a full rebuild.
                analytics=analytics_cache.get(allow_stale=should_warmup).sanitized,
                include_deploy_epochs=False,
            ),
            include_freshness=True,
        )

    def _overview_health(full: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[Any]]:
        # ``full`` must be the sanitized overview; ``None`` builds it only on a doctor cache miss.
        doc_flags = _doctor_checks("24h", None, full)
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
        return health_flags, active_anomalies

    def _build_overview_response_bytes(ov_etag: str) -> bytes:
        with overview_response_build_lock:
            with cache_lock:
                if overview_response_cache["etag"] == ov_etag and overview_response_cache["json_bytes"] is not None:
                    return overview_response_cache["json_bytes"]
            # Drop the engine ring buffers before the recursive redaction pass: they never leave
            # the process, so scanning them first only burned CPU. Everything emitted is still
            # sanitized below; the doctor keeps reading the full sanitized overview.
            raw_full = _build_overview_payload(sanitized=False)
            health_flags, active_anomalies = _overview_health()
            combined = {
                **api.sanitize_json(_strip_overview_internal_bloat(raw_full)),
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
                api.logger.debug("background overview refresh failed", exc_info=True)
            finally:
                with cache_lock:
                    overview_bg_refreshing["active"] = False

        threading.Thread(target=_worker, name="hl-api-ov-swr", daemon=True).start()

    def _lru_put(cache: OrderedDict[str, Any], key: str, value: Any, limit: int) -> None:
        """Insert as most recently used and evict the oldest entries beyond ``limit`` (hold ``cache_lock``)."""
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)

    def _cached_subroute(
        route_key: str,
        builder: Any,
        *,
        cache_none: bool = False,
        include_freshness: bool = False,
        freshness_bucket_s: int = 120,
        ttl_seconds: int = 120,
        include_realtime_v2: bool = False,
        source_version: AnalyticsVersion | None = None,
        include_worker_status: bool = False,
        include_risk_watch: bool = False,
    ) -> Any:
        """Cache a sanitized route payload until its input artifacts change or its time bucket rolls.

        By default the worker heartbeat is not an input: the key follows the worker's job states,
        build and restart instead (``_worker_state_signature``), and the time bucket bounds how
        stale heartbeat-derived fields can get. Pass ``include_worker_status=True`` only for routes
        that render the heartbeat itself. The paper risk watcher rewrites ``risk_watch.json`` about
        once a minute apart from any job run, so routes that render it pass ``include_risk_watch=True``.
        ``cache_none=True`` also remembers a ``None`` result (a 404) for the same fingerprint, so a
        repeated miss is not rebuilt until the inputs change or the time bucket rolls.
        """
        # A strategy projection inherits the exact input version of its parent snapshot.
        # Re-statting the files here could tag an old curve with a newer tick's fingerprint.
        if source_version is not None:
            fp = (source_version, int(time.time() // max(1, ttl_seconds)))
        else:
            base_fp = _artifact_fingerprint(
                hash(route_key),
                include_ttl_bucket=False,
                include_realtime_v2=include_realtime_v2,
                include_worker_status=include_worker_status,
            )
            data_fp = base_fp if include_worker_status else (base_fp, _worker_state_signature())
            if include_risk_watch and not include_worker_status:
                data_fp = (data_fp, _risk_watch_stat())
            fp = (
                (data_fp, _freshness_validator(base_fp, max_age_bucket_s=freshness_bucket_s))
                if include_freshness
                else (data_fp, int(time.time() // max(1, int(ttl_seconds))))
            )

        def _lookup() -> tuple[bool, Any]:
            # Caller holds ``cache_lock``.
            hit = subroute_cache.get(route_key)
            if hit is not None and hit[0] == fp:
                subroute_cache.move_to_end(route_key)
                return True, hit[1]
            if cache_none and route_key in subroute_miss_cache and subroute_miss_cache[route_key] == fp:
                subroute_miss_cache.move_to_end(route_key)
                return True, None
            return False, None

        with cache_lock:
            found, cached = _lookup()
        if found:
            return cached
        sub_lock = _get_subroute_lock(route_key)
        with sub_lock:
            with cache_lock:
                found, cached = _lookup()
            if found:
                return cached
            raw_built = builder()
            if raw_built is None:
                if cache_none:
                    with cache_lock:
                        subroute_cache.pop(route_key, None)
                        _lru_put(subroute_miss_cache, route_key, fp, _SUBROUTE_MISS_CACHE_MAX)
                return None
            built = api.sanitize_json(raw_built)
            with cache_lock:
                subroute_miss_cache.pop(route_key, None)
                _lru_put(subroute_cache, route_key, (fp, built), _SUBROUTE_CACHE_MAX)
            return built

    return ApiContext(
        api=api,
        data_root=resolved_data_root,
        build_sha=resolved_sha,
        built_at=resolved_built_at,
        build_payload=build_payload,
        should_warmup=should_warmup,
        siwe_auth=siwe_auth,
        live_desk=live_desk,
        allowed_cors_set=allowed_cors_set,
        api_http_telemetry=api_http_telemetry,
        lifespan=lifespan,
        cache_lock=cache_lock,
        overview_response_cache=overview_response_cache,
        analytics_cache=analytics_cache,
        artifact_fingerprint=_artifact_fingerprint,
        freshness_validator=_freshness_validator,
        weak_etag=_weak_etag,
        maybe_not_modified=_maybe_not_modified,
        realtime_v2_stat_sig=_realtime_v2_stat_sig,
        build_overview_payload=_build_overview_payload,
        build_analytics_cached=analytics_cache.payload,
        doctor_checks=_doctor_checks,
        overview_health=_overview_health,
        build_overview_response_bytes=_build_overview_response_bytes,
        trigger_overview_bg_refresh=_trigger_overview_bg_refresh,
        strip_overview_internal_bloat=_strip_overview_internal_bloat,
        cached_subroute=_cached_subroute,
        worker_state_signature=_worker_state_signature,
    )
