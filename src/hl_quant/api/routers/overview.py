"""Portfolio overview.

``/api/v1/overview`` with ETag/304, SWR snapshot, ``include=`` filtering and the lighter ``view=desk``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import json
import time
from typing import Any

from fastapi import APIRouter, Request, Response

from hl_quant.api.context import ApiContext
from hl_quant.api.overview_payload import PAPER_BOOK_FILES
from hl_quant.api.overview_views import OverviewView, desk_view
from hl_quant.api.schemas import OverviewResponse
from hl_quant.domain.strategy_registry import telemetry_sleeve_folders

# The long-lived sleeves come first and the experimental books after the alpha-pool blocks: the order of the
# JSON keys has always been this one.
_SLEEVE_KEYS: tuple[str, ...] = tuple(key for key in PAPER_BOOK_FILES if key in telemetry_sleeve_folders())
_SUMMARY_KEYS: tuple[str, ...] = (
    "generated_at_utc",
    "autopilot",
    "hlp_metrics",
    *_SLEEVE_KEYS,
    "promoted_alpha_pool_summary",
    "forward_paper_summary",
    "uw_feed_summary",
    *(key for key in PAPER_BOOK_FILES if key not in _SLEEVE_KEYS),
    "paper",
)
_ANOMALY_KEYS: tuple[str, ...] = ("circuit_breaker", "reconciliation", "testnet_risk", "testnet_alo_live")
_SCHEDULER_KEYS: tuple[str, ...] = ("worker_status", "artifact_freshness")
_INCLUDE_GROUPS = frozenset({"summary", "anomalies", "scheduler", "payback"})
# Encoded partial responses per (ETag, requested keys, view); the frontend asks for three.
_INCLUDE_BYTES_CACHE_MAX = 16

_HEALTH_FLAGS = object()
_ACTIVE_ANOMALIES = object()


def select_overview_include(
    stripped: dict[str, Any],
    requested: frozenset[str] | set[str],
    health_flags: dict[str, Any],
    active_anomalies: list[Any],
    sanitize: Callable[[Any], Any],
) -> dict[str, Any]:
    """Build the ``?include=`` subset of the (bloat-stripped, unsanitized) overview.

    ``sanitize`` runs over the selected top-level keys only. ``sanitize_json`` redacts by each value's own
    key and contents, never by its siblings or its path, so this equals filtering the sanitized full doc
    (``tests/test_api_timeline_404_and_overview_include.py``) at a fraction of the cost. Health flags and
    anomalies come from the already-sanitized doctor payload and are passed through as before.
    """
    # Key order mirrors the former filter-after-sanitize implementation.
    order: list[tuple[str, Any]] = [("build_info", stripped.get("build_info")), ("system_health_flags", _HEALTH_FLAGS)]
    if "summary" in requested:
        order.extend((k, stripped[k]) for k in _SUMMARY_KEYS if k in stripped)
    if "anomalies" in requested:
        order.append(("active_anomalies", _ACTIVE_ANOMALIES))
        order.extend((k, stripped[k]) for k in _ANOMALY_KEYS if k in stripped)
    if "scheduler" in requested:
        order.extend((k, stripped[k]) for k in _SCHEDULER_KEYS if k in stripped)
    if "payback" in requested and "payback" in stripped:
        order.append(("payback", stripped["payback"]))
    for extra_k in requested - _INCLUDE_GROUPS:
        if extra_k in stripped:
            order.append((extra_k, stripped[extra_k]))
    clean = sanitize({k: v for k, v in order if v is not _HEALTH_FLAGS and v is not _ACTIVE_ANOMALIES})
    filtered: dict[str, Any] = {}
    for k, v in order:
        if v is _HEALTH_FLAGS:
            filtered[k] = health_flags
        elif v is _ACTIVE_ANOMALIES:
            filtered[k] = active_anomalies
        else:
            filtered[k] = clean[k]
    return filtered


def register_overview_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``overview`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _artifact_fingerprint = ctx.artifact_fingerprint
    _build_overview_payload = ctx.build_overview_payload
    _build_overview_response_bytes = ctx.build_overview_response_bytes
    _freshness_validator = ctx.freshness_validator
    _maybe_not_modified = ctx.maybe_not_modified
    _strip_overview_internal_bloat = ctx.strip_overview_internal_bloat
    _trigger_overview_bg_refresh = ctx.trigger_overview_bg_refresh
    _weak_etag = ctx.weak_etag
    cache_lock = ctx.cache_lock
    overview_response_cache = ctx.overview_response_cache
    should_warmup = ctx.should_warmup
    include_bytes_cache: OrderedDict[tuple[str, frozenset[str] | None, OverviewView | None], bytes] = OrderedDict()

    def _include_bytes(
        requested: frozenset[str] | None,
        view: OverviewView | None,
        source_etag: str,
        parts: Callable[[], tuple[dict[str, Any], dict[str, Any], list[Any]]],
    ) -> bytes:
        """Encoded part of the full overview that ``source_etag`` names (built from ``parts``).

        ``requested``: the ``?include=`` keys, ``None`` for all of them; ``view`` drops its branches first.
        """
        cache_key = (source_etag, requested, view)
        with cache_lock:
            serialized = include_bytes_cache.get(cache_key)
        if serialized is None:
            stripped, health_flags, active_anomalies = parts()
            doc = desk_view(stripped, PAPER_BOOK_FILES) if view == "desk" else stripped
            if requested is None:
                filtered = {
                    **api.sanitize_json(doc),
                    "system_health_flags": health_flags,
                    "active_anomalies": active_anomalies,
                }
            else:
                filtered = select_overview_include(doc, requested, health_flags, active_anomalies, api.sanitize_json)
            serialized = json.dumps(filtered, allow_nan=False, separators=(",", ":")).encode("utf-8")
        with cache_lock:
            include_bytes_cache[cache_key] = serialized
            include_bytes_cache.move_to_end(cache_key)
            while len(include_bytes_cache) > _INCLUDE_BYTES_CACHE_MAX:
                include_bytes_cache.popitem(last=False)
        return serialized

    def _build_include_parts() -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
        health_flags, active_anomalies = ctx.overview_health()
        stripped = _strip_overview_internal_bloat(_build_overview_payload(sanitized=False))
        return stripped, health_flags, active_anomalies

    # Always returns ready ``Response`` bytes, so ``response_model`` only documents the contract.
    @router.get("/api/v1/overview", response_model=OverviewResponse)
    def overview(
        request: Request, response: Response, include: str | None = None, view: OverviewView | None = None
    ) -> Any:
        api._no_store(response)
        inc_raw = str(include or "").strip().lower()
        everything = not inc_raw or inc_raw == "all"
        ov_fp = _artifact_fingerprint(id(api.collect_dashboard_payload), ttl_seconds=30, include_ttl_bucket=False)
        ov_etag = _weak_etag("overview:all", ov_fp, extra=_freshness_validator(ov_fp, max_age_bucket_s=120))
        full = everything and view is None
        part_key = f"overview:{'all' if everything else inc_raw}{f'@{view}' if view else ''}"
        not_mod = _maybe_not_modified(request, response, ov_etag if full else _weak_etag(part_key, (ov_etag,)))
        if not_mod is not None:
            return not_mod
        with cache_lock:
            cached_etag = overview_response_cache["etag"]
            cached_bytes = overview_response_cache["json_bytes"]
            cached_parts = overview_response_cache["parts"]
            cached_age_s = time.monotonic() - float(overview_response_cache["built_mono"] or 0.0)
        if full:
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
        requested = None if everything else frozenset(part.strip() for part in inc_raw.split(",") if part.strip())
        source_etag, parts = ov_etag, _build_include_parts
        if cached_parts is not None and cached_etag:
            with cache_lock:
                current_ready = (ov_etag, requested, view) in include_bytes_cache
            # The Live Desk asks for a part: cut it from the last full copy, under the same 120s rule.
            serve_stale = should_warmup and cached_etag != ov_etag and not current_ready and cached_age_s <= 120.0
            if serve_stale:
                _trigger_overview_bg_refresh(ov_etag)
            if serve_stale or cached_etag == ov_etag:
                source_etag, parts = str(cached_etag), lambda: cached_parts
        inc_etag = _weak_etag(part_key, (source_etag,))
        not_mod = _maybe_not_modified(request, response, inc_etag)
        if not_mod is not None:
            return not_mod
        return Response(
            content=_include_bytes(requested, view, source_etag, parts),
            media_type="application/json",
            headers={"Cache-Control": "no-store", "ETag": inc_etag},
        )
