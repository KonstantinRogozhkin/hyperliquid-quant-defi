"""Read-only Allora Forge worker status payload builder (``GET /api/v1/allora/status``).

Reads optional local ``<data_root>/hl_allora/state.json`` and ``models/<topic>.json`` metadata,
plus public Allora watch addresses from ``HL_ALLORA_WATCH_ADDRESSES``, and queries the public
Allora Cosmos REST API for on-chain submission counts with in-process TTL + stale-fallback caching.

Strictly read-only: never reads ``ALLORA_API_KEY``, wallet mnemonics, or exposes host paths.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

from hl_quant.apps.allora.config import (
    DEFAULT_VOL_TOPICS,
    AlloraTopicSpec,
    AlloraVolConfig,
)
from hl_quant.apps.allora.onchain import query_onchain_submissions
from hl_quant.api.sanitization import sanitize_json
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import (
    allora_cache_ttl_s,
    allora_network,
    allora_rest_url,
    allora_watch_addresses,
)
from hl_quant.common.io import read_json_safe

ALLORA_STATE_REL = "hl_allora/state.json"
ALLORA_MODELS_REL = "hl_allora/models"
STALE_FALLBACK_TTL_S = 600.0
DEFAULT_ONCHAIN_MAX_PAGES = 2
DEFAULT_ONCHAIN_TIMEOUT_S = 4.0
DEFAULT_ONCHAIN_RETRIES = 0
DEFAULT_REFRESH_DEADLINE_S = 12.0

_ALLORA_ADDR_RE = re.compile(r"^allo1[a-z0-9]{8,80}$")
@dataclass(frozen=True)
class _CacheEntry:
    fetched_at_mono: float
    payload: dict[str, Any]
    retry_after_mono: float = 0.0


_CACHE_LOCK = threading.Lock()
_STATUS_CACHE: dict[tuple[Any, ...], _CacheEntry] = {}
_INFLIGHT: dict[tuple[Any, ...], threading.Event] = {}


def clear_allora_status_cache() -> None:
    """Clear the in-process Allora status cache (used by tests)."""
    with _CACHE_LOCK:
        _STATUS_CACHE.clear()
        _INFLIGHT.clear()


def _read_cache_locked(
    cache_key: tuple[Any, ...],
    now_mono: float,
    ttl_s: float,
) -> tuple[dict[str, Any] | None, _CacheEntry | None]:
    """Return ``(fresh_or_backoff_payload, stale_entry)`` while holding ``_CACHE_LOCK``."""
    cached = _STATUS_CACHE.get(cache_key)
    if cached is None:
        return None, None
    age = now_mono - cached.fetched_at_mono
    if age < ttl_s:
        return copy.deepcopy(cached.payload), None
    if age < STALE_FALLBACK_TTL_S:
        if cached.retry_after_mono > 0.0 and now_mono < cached.retry_after_mono:
            fallback = copy.deepcopy(cached.payload)
            fallback["status"] = "degraded"
            fallback["stale"] = True
            return fallback, None
        return None, cached
    return None, None


def _as_float(raw: Any, default: float | None = None) -> float | None:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    if val != val or val in (float("inf"), float("-inf")):
        return default
    return val


def _as_int(raw: Any, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_addr(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    addr = raw.strip().lower()
    if not addr:
        return None
    if not _ALLORA_ADDR_RE.fullmatch(addr):
        note_degraded("api.allora", "invalid_watch_address")
        return None
    return addr


def _resolve_topic_name(key: str) -> str | None:
    cleaned = key.strip().upper()
    for spec in DEFAULT_VOL_TOPICS:
        if cleaned == spec.name or cleaned == spec.asset:
            return spec.name
    return None


def parse_watch_addresses(raw: str) -> tuple[dict[str, str], str | None]:
    """Parse ``HL_ALLORA_WATCH_ADDRESSES`` into ``(per_topic_map, default_address)``.

    Supported formats:
    - JSON object mapping topic name or asset ticker to ``allo1...`` address
    - Comma-separated ``ASSET=allo1...`` / ``TOPIC=allo1...`` entries
    - Comma-separated bare ``allo1...`` addresses (first becomes default)
    """
    text = raw.strip()
    if not text:
        return {}, None

    per_topic: dict[str, str] = {}
    default_addr: str | None = None

    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            note_degraded("api.allora", "parse_watch_addresses_json", exc)
            return {}, None
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                addr = _normalize_addr(v)
                if addr is None:
                    continue
                key_str = str(k).strip().upper()
                if key_str in {"DEFAULT", "*"}:
                    default_addr = addr
                    continue
                topic_name = _resolve_topic_name(key_str)
                if topic_name is not None:
                    per_topic[topic_name] = addr
                elif default_addr is None:
                    default_addr = addr
        return per_topic, default_addr

    for token in text.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" in item:
            k_raw, v_raw = item.split("=", 1)
            addr = _normalize_addr(v_raw)
            if addr is None:
                continue
            key_str = k_raw.strip().upper()
            if key_str in {"DEFAULT", "*"}:
                default_addr = addr
                continue
            topic_name = _resolve_topic_name(key_str)
            if topic_name is not None:
                per_topic[topic_name] = addr
            elif default_addr is None:
                default_addr = addr
        else:
            addr = _normalize_addr(item)
            if addr is not None and default_addr is None:
                default_addr = addr

    return per_topic, default_addr


def _load_local_artifacts(
    data_root: Path,
    specs: tuple[AlloraTopicSpec, ...],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], bool]:
    """Read local ``state.json`` and model metadata JSONs without touching secrets or pickles."""
    state_path = data_root / ALLORA_STATE_REL
    raw_state = read_json_safe(state_path)
    state = raw_state if isinstance(raw_state, dict) else {}
    has_state = isinstance(raw_state, dict)

    models_dir = data_root / ALLORA_MODELS_REL
    model_meta: dict[str, dict[str, Any]] = {}
    for spec in specs:
        meta_path = models_dir / f"{spec.name}.json"
        meta = read_json_safe(meta_path)
        if isinstance(meta, dict):
            model_meta[spec.name] = meta
    return state, model_meta, has_state


def _merge_addresses(
    state: dict[str, Any],
    env_per_topic: dict[str, str],
    env_default: str | None,
) -> tuple[dict[str, str], str | None]:
    addr_map: dict[str, str] = {}
    raw_addrs = state.get("worker_addresses")
    if isinstance(raw_addrs, dict):
        for k, v in raw_addrs.items():
            addr = _normalize_addr(v)
            if addr is None:
                continue
            topic_name = _resolve_topic_name(str(k))
            addr_map[topic_name or str(k)] = addr
    addr_map.update(env_per_topic)

    default_addr = env_default or _normalize_addr(state.get("worker_address"))
    return addr_map, default_addr


def _build_topic_row(
    spec: AlloraTopicSpec,
    network: str,
    onchain_row: dict[str, Any] | None,
    pred: dict[str, Any] | None,
    meta: dict[str, Any] | None,
    resolved_addr: str | None,
) -> dict[str, Any]:
    oos = (meta or {}).get("oos_metrics") if isinstance(meta, dict) else None
    oos_map = oos if isinstance(oos, dict) else {}
    pred_map = pred if isinstance(pred, dict) else {}
    onchain = onchain_row if isinstance(onchain_row, dict) else {}

    confirmed_txs = _as_int(onchain.get("confirmed_txs"), 0)
    failed_txs = _as_int(onchain.get("failed_txs"), 0)
    unique_nonces = _as_int(onchain.get("confirmed_unique_nonces"), 0)
    confirmed_per_hour = _as_float(onchain.get("confirmed_per_hour"), 0.0) or 0.0
    model_r2 = _as_float(pred_map.get("model_r2_oos"))
    if model_r2 is None:
        model_r2 = _as_float(oos_map.get("r2"))
    model_qlike = _as_float(pred_map.get("model_qlike_oos"))
    if model_qlike is None:
        model_qlike = _as_float(oos_map.get("qlike"))
    model_composite = _as_float(pred_map.get("model_composite_oos"))
    if model_composite is None:
        model_composite = _as_float(oos_map.get("composite_score"))

    query_error = str(onchain.get("query_error")) if onchain.get("query_error") else None
    if query_error is not None:
        query_error = "onchain_query_failed"

    return {
        "name": spec.name,
        "asset": spec.asset,
        "topic_id": spec.topic_id_for(network),
        "network": network,
        "worker_address": _normalize_addr(onchain.get("worker_address")) or resolved_addr,
        "confirmed_txs": confirmed_txs,
        "failed_txs": failed_txs,
        "confirmed_unique_nonces": unique_nonces,
        "confirmed_per_hour": confirmed_per_hour,
        "latest_confirmed_nonce": _as_int(onchain.get("latest_confirmed_nonce"))
        if onchain.get("latest_confirmed_nonce") is not None
        else None,
        "latest_confirmed_at_utc": (
            str(onchain.get("latest_confirmed_at_utc")) if onchain.get("latest_confirmed_at_utc") else None
        ),
        "truncated": bool(onchain.get("truncated", False)),
        "pred_15m_vol": _as_float(pred_map.get("pred_15m_vol")),
        "predicted_at_utc": str(pred_map.get("predicted_at_utc")) if pred_map.get("predicted_at_utc") else None,
        "model_r2_oos": model_r2,
        "model_qlike_oos": model_qlike,
        "model_composite_oos": model_composite,
        "nonlinear_backend": str(meta.get("nonlinear_backend")) if isinstance(meta, dict) and meta.get("nonlinear_backend") else None,
        "query_error": query_error,
    }


def _summarize_topics(topics: list[dict[str, Any]], hours: float) -> dict[str, Any]:
    total_confirmed = sum(_as_int(t.get("confirmed_txs"), 0) for t in topics)
    total_failed = sum(_as_int(t.get("failed_txs"), 0) for t in topics)
    total_nonces = sum(_as_int(t.get("confirmed_unique_nonces"), 0) for t in topics)
    active_topics = sum(1 for t in topics if _as_int(t.get("confirmed_unique_nonces"), 0) > 0)
    watched_topics = sum(1 for t in topics if t.get("worker_address"))
    error_topics = sum(1 for t in topics if t.get("query_error"))
    return {
        "topics_total": len(topics),
        "topics_watched": watched_topics,
        "topics_active": active_topics,
        "topics_with_errors": error_topics,
        "confirmed_txs": total_confirmed,
        "failed_txs": total_failed,
        "confirmed_unique_nonces": total_nonces,
        "confirmed_per_hour": round(total_nonces / hours, 2) if hours > 0 else 0.0,
    }


def _unconfigured_payload(network: str, rest_url: str, hours: float, queried_at: str) -> dict[str, Any]:
    topics = [
        _build_topic_row(spec, network, None, None, None, None)
        for spec in DEFAULT_VOL_TOPICS
    ]
    return {
        "available": False,
        "status": "unconfigured",
        "network": network,
        "rest_url": rest_url,
        "window_hours": hours,
        "queried_at_utc": queried_at,
        "stale": False,
        "local_state_present": False,
        "summary": _summarize_topics(topics, hours),
        "topics": topics,
    }


def _safe_network() -> str:
    raw = allora_network().strip().lower()
    if raw in {"testnet", "mainnet"}:
        return raw
    note_degraded("api.allora", f"invalid_network:{raw}")
    return "testnet"


def build_allora_status_payload(
    data_root: Path,
    *,
    hours: float = 12.0,
) -> dict[str, Any]:
    """Build sanitized read-only Allora worker status payload with TTL + stale fallback cache."""
    eff_hours = max(1.0, min(float(hours), 72.0))
    network = _safe_network()
    rest_override = allora_rest_url().strip() or None
    watch_raw = allora_watch_addresses()
    ttl_s = allora_cache_ttl_s()

    cfg = AlloraVolConfig(
        network=network,
        cache_dir=Path(data_root) / "hl_allora",
        rest_url=rest_override,
    )
    eff_rest_url = cfg.effective_rest_url
    env_per_topic, env_default = parse_watch_addresses(watch_raw)

    cache_key = (
        str(Path(data_root)),
        round(eff_hours, 2),
        network,
        eff_rest_url,
        tuple(sorted(env_per_topic.items())),
        env_default,
    )
    stale_entry: _CacheEntry | None = None
    my_event: threading.Event | None = None
    for _attempt in range(2):
        now_mono = time.monotonic()
        with _CACHE_LOCK:
            hit, stale_entry = _read_cache_locked(cache_key, now_mono, ttl_s)
            if hit is not None:
                return hit
            inflight = _INFLIGHT.get(cache_key)
            if inflight is None:
                my_event = threading.Event()
                _INFLIGHT[cache_key] = my_event
                break
        inflight.wait(timeout=DEFAULT_ONCHAIN_TIMEOUT_S * 3.0)

    if my_event is None:
        now_mono = time.monotonic()
        with _CACHE_LOCK:
            hit, stale_entry = _read_cache_locked(cache_key, now_mono, ttl_s)
            if hit is not None:
                return hit
            my_event = threading.Event()
            _INFLIGHT[cache_key] = my_event

    try:
        state, model_meta, has_state = _load_local_artifacts(Path(data_root), DEFAULT_VOL_TOPICS)
        addr_map, default_addr = _merge_addresses(state, env_per_topic, env_default)
        raw_topics_state = state.get("topics")
        topics_state: dict[str, Any] = raw_topics_state if isinstance(raw_topics_state, dict) else {}
        has_watch = bool(addr_map or default_addr)
        queried_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        if not has_state and not has_watch:
            payload = sanitize_json(_unconfigured_payload(network, eff_rest_url, eff_hours, queried_at))
            with _CACHE_LOCK:
                _STATUS_CACHE[cache_key] = _CacheEntry(fetched_at_mono=now_mono, payload=payload)
            return copy.deepcopy(payload)

        onchain_by_name: dict[str, dict[str, Any]] = {}
        onchain_exception = False
        if has_watch:
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(
                query_onchain_submissions,
                cfg,
                DEFAULT_VOL_TOPICS,
                hours=eff_hours,
                worker_addresses=addr_map,
                default_address=default_addr,
                max_pages=DEFAULT_ONCHAIN_MAX_PAGES,
                timeout_s=DEFAULT_ONCHAIN_TIMEOUT_S,
                retries=DEFAULT_ONCHAIN_RETRIES,
            )
            try:
                onchain_res = future.result(timeout=DEFAULT_REFRESH_DEADLINE_S)
                queried_at = str(onchain_res.get("queried_at_utc") or queried_at)
                for row in onchain_res.get("topics") or []:
                    if isinstance(row, dict) and row.get("name"):
                        onchain_by_name[str(row["name"])] = row
            except FutureTimeoutError as exc:
                onchain_exception = True
                future.cancel()
                note_degraded("api.allora", "query_onchain_deadline_exceeded", exc)
            except Exception as exc:
                onchain_exception = True
                note_degraded("api.allora", "query_onchain_submissions", exc)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        topics: list[dict[str, Any]] = []
        for spec in DEFAULT_VOL_TOPICS:
            resolved_addr = addr_map.get(spec.name) or default_addr
            pred = topics_state.get(spec.name)
            meta = model_meta.get(spec.name)
            onchain_row = onchain_by_name.get(spec.name)
            topics.append(_build_topic_row(spec, network, onchain_row, pred, meta, resolved_addr))

        summary = _summarize_topics(topics, eff_hours)
        all_watched_errored = (
            summary["topics_watched"] > 0 and summary["topics_with_errors"] == summary["topics_watched"]
        )
        if (onchain_exception or all_watched_errored) and stale_entry is not None:
            backoff_s = min(ttl_s, 60.0)
            with _CACHE_LOCK:
                _STATUS_CACHE[cache_key] = _CacheEntry(
                    fetched_at_mono=stale_entry.fetched_at_mono,
                    payload=stale_entry.payload,
                    retry_after_mono=now_mono + backoff_s,
                )
            fallback = copy.deepcopy(stale_entry.payload)
            fallback["status"] = "degraded"
            fallback["stale"] = True
            return fallback

        if onchain_exception or summary["topics_with_errors"] > 0:
            status = "degraded"
        elif summary["topics_watched"] == 0 and has_state:
            status = "local_only"
        else:
            status = "ok"

        payload = sanitize_json(
            {
                "available": True,
                "status": status,
                "network": network,
                "rest_url": eff_rest_url,
                "window_hours": eff_hours,
                "queried_at_utc": queried_at,
                "stale": False,
                "local_state_present": has_state,
                "summary": summary,
                "topics": topics,
            }
        )
        with _CACHE_LOCK:
            _STATUS_CACHE[cache_key] = _CacheEntry(fetched_at_mono=now_mono, payload=payload)
        return copy.deepcopy(payload)
    finally:
        with _CACHE_LOCK:
            if _INFLIGHT.get(cache_key) is my_event:
                _INFLIGHT.pop(cache_key, None)
            my_event.set()
