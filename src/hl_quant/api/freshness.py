"""Artifact fingerprints, freshness validators and weak ETags of the read-only API.

Split out of :func:`hl_quant.api.context.build_api_context`. The pure helpers (:func:`freshness_validator`,
:func:`weak_etag`, :func:`maybe_not_modified`) take every input explicitly, so they are unit-testable
without an app. :class:`FreshnessEvaluator` binds them to one app's ``data_root``/build and stats the
artifacts. Module constants are still read through the ``hl_quant.api.app`` namespace (``api.<name>``)
at call time, so ``hl_quant.api.app.<name>`` stays the single monkeypatch point.

The clock is injected (``clock.time()`` / ``clock.monotonic()``): ``build_api_context`` passes the
``time`` global of ``hl_quant.api.context``, so patching that global before ``create_app()`` still
pins every cache bucket.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
from pathlib import Path
import threading
import time
from types import ModuleType
from typing import Any

from fastapi import Request, Response

from hl_quant.common.env import expose_account_address
from hl_quant.api.analytics_cache import AnalyticsVersion
from hl_quant.diagnostics.standards import resolve_deploy_epoch


def freshness_validator(
    fp: tuple[Any, ...],
    *,
    artifact_files: Mapping[str, str],
    sla_minutes: Mapping[str, float],
    now_s: float,
    max_age_bucket_s: int = 120,
) -> tuple[Any, ...]:
    """Wall-clock freshness signature for time-dependent routes (/overview, /diagnostics/doctor).

    Combines immediate per-artifact SLA transition flags (derived from mtimes already in ``fp[4]``
    against ``sla_minutes``, default 300) with a bounded wall-clock revalidation bucket so expired SLAs
    invalidate conditional requests immediately and ``age_minutes`` never freezes when the worker stops.
    """
    mtime_by_rel: dict[str, int] = {}
    if len(fp) >= 5 and isinstance(fp[4], tuple):
        for entry in fp[4]:
            if isinstance(entry, tuple) and len(entry) >= 2:
                mtime_by_rel[str(entry[0])] = int(entry[1])
    stale_flags = tuple(
        (
            key,
            (mtime_ns < 0) or (((now_s - (mtime_ns / 1e9)) / 60.0) > float(sla_minutes.get(key, 300))),
        )
        for key, rel in artifact_files.items()
        for mtime_ns in (mtime_by_rel.get(rel, -1),)
    )
    return (int(now_s // max(1, int(max_age_bucket_s))), stale_flags)


def weak_etag(build_sha: str, route_key: str, fp: tuple[Any, ...], *, extra: Any = None) -> str:
    """Weak ETag of a route over its content fingerprint (the monotonic TTL bucket ``fp[1]`` excluded).

    Excluding the TTL bucket keeps the ETag stable across 30s/60s boundaries whenever the backing
    artifacts did not change. Time-dependent routes pass ``extra=freshness_validator(...)`` to reflect
    SLA expiry and bounded wall-clock freshness revalidation.
    """
    content_fp = (fp[0], fp[2], fp[3], fp[4]) if len(fp) >= 5 else fp
    raw = f"{build_sha}:{route_key}:{content_fp!r}:{extra!r}".encode("utf-8")
    return f'W/"{hashlib.sha256(raw).hexdigest()[:16]}"'


def maybe_not_modified(request: Request, response: Response, etag: str) -> Response | None:
    """Set ``ETag`` on ``response``; return a bare ``304`` when ``If-None-Match`` matches it (weakly)."""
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


def _stat_key(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size, st.st_ino)


class FreshnessEvaluator:
    """Artifact fingerprints and validators of one app (``data_root`` + build), with an injected clock."""

    def __init__(
        self,
        *,
        api: ModuleType,
        data_root: Path,
        build_sha: str,
        cache_lock: threading.Lock | threading.RLock,
        clock: Any = time,
    ) -> None:
        self._api = api
        self.data_root = data_root
        self.build_sha = build_sha
        self._lock = cache_lock
        self._clock = clock
        self._worker_sig_cache: dict[str, Any] = {"stat": None, "sig": ()}
        self._epoch_cache: tuple[Any, tuple[Any, ...]] | None = None

    def _stats(self, rels: Iterable[str]) -> list[tuple[Any, ...]]:
        stats: list[tuple[Any, ...]] = []
        for rel in rels:
            try:
                stats.append((rel, *_stat_key(self.data_root / rel)))
            except OSError:
                stats.append((rel, -1, -1, -1))
        return stats

    def realtime_v2_stat_sig(self) -> tuple[tuple[str, int, int, int], ...]:
        """``(rel, mtime_ns, size, ino)`` of the realtime v2 artifacts (``-1`` when missing)."""
        if not self.data_root.is_dir():
            return ()
        return tuple(self._stats(self._api._REALTIME_V2_CACHE_PATHS))  # type: ignore[arg-type]

    def artifact_fingerprint(
        self,
        extra_id: int,
        *,
        ttl_seconds: int = 30,
        include_worker_status: bool = True,
        include_ttl_bucket: bool = True,
        include_realtime_v2: bool = False,
    ) -> tuple[Any, ...]:
        """``(dir_exists, ttl_bucket, extra_id, expose_addresses, artifact stats)``."""
        api = self._api
        dir_exists = self.data_root.is_dir()
        stats: list[tuple[Any, ...]] = []
        # Apply minute marks and heartbeats after the expensive portfolio build.
        # The full response ETag still changes whenever either snapshot changes.
        volatile = {api.ARTIFACT_FILES["worker_status"], api.ARTIFACT_FILES["autopilot_watch"]}
        if dir_exists:
            for rel in dict.fromkeys((*api.ARTIFACT_FILES.values(), *api._BATCH_EXTRA_CACHE_PATHS)):
                if not include_worker_status and rel in volatile:
                    continue
                target = self.data_root / rel
                if not include_worker_status and rel == "deploy_epoch.json":
                    # publish_status rewrites this file on each heartbeat. Keep epoch
                    # cutoffs, history and config changes in the analytics version.
                    epoch = api._read_json(target)
                    if epoch is not None:
                        stable = {k: v for k, v in epoch.items() if k not in {"last_seen_ms", "last_seen_utc"}}
                        encoded = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
                        stats.append((rel, 0, len(encoded), hashlib.sha256(encoded).hexdigest()))
                        continue
                stats.extend(self._stats((rel,)))
            if include_realtime_v2:
                stats.extend(self.realtime_v2_stat_sig())
        expose_flag = expose_account_address()
        bucket = int(self._clock.monotonic() // max(1, int(ttl_seconds))) if include_ttl_bucket else 0
        return (dir_exists, bucket, extra_id, expose_flag, tuple(stats))

    def worker_state_signature(self) -> tuple[Any, ...]:
        """Heartbeat-free identity of the worker: job states, build and restart.

        The worker rewrites its status file every 15s for the heartbeat alone. Derived routes
        only change meaning when a job starts, finishes, fails or is toggled, or when the worker
        restarts on another build, so they key on this instead of the file's mtime.
        """
        api = self._api
        path = self.data_root / api.ARTIFACT_FILES["worker_status"]
        try:
            stat_key = _stat_key(path)
        except OSError:
            return ()
        with self._lock:
            if self._worker_sig_cache["stat"] == stat_key:
                return self._worker_sig_cache["sig"]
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
        with self._lock:
            self._worker_sig_cache["stat"] = stat_key
            self._worker_sig_cache["sig"] = sig
        return sig

    def serving_scope(self) -> tuple[Any, ...]:
        """What an outdated payload must share with the present to be served: address exposure and deploy epoch."""
        stat_key = tuple(self._stats(("deploy_epoch.json", self._api.ARTIFACT_FILES["worker_status"])))
        cached = self._epoch_cache
        if cached is None or cached[0] != stat_key:
            epoch = resolve_deploy_epoch(self.data_root)
            self._epoch_cache = cached = (stat_key, (epoch["epoch_id"], epoch["cutoff_ms"]))
        return (expose_account_address(), *cached[1])

    def risk_watch_stat(self) -> tuple[int, int, int]:
        try:
            return _stat_key(self.data_root / self._api.ARTIFACT_FILES["autopilot_watch"])
        except OSError:
            return (-1, -1, -1)

    def freshness_validator(self, fp: tuple[Any, ...], *, max_age_bucket_s: int = 120) -> tuple[Any, ...]:
        """:func:`freshness_validator` against ``api.ARTIFACT_FILES`` / ``api.ARTIFACT_SLA_MINUTES`` now."""
        return freshness_validator(
            fp,
            artifact_files=self._api.ARTIFACT_FILES,
            sla_minutes=self._api.ARTIFACT_SLA_MINUTES,
            now_s=self._clock.time(),
            max_age_bucket_s=max_age_bucket_s,
        )

    def weak_etag(self, route_key: str, fp: tuple[Any, ...], *, extra: Any = None) -> str:
        return weak_etag(self.build_sha, route_key, fp, extra=extra)

    def subroute_fingerprint(
        self,
        route_key: str,
        *,
        include_freshness: bool = False,
        freshness_bucket_s: int = 120,
        ttl_seconds: int = 120,
        include_realtime_v2: bool = False,
        source_version: AnalyticsVersion | None = None,
        include_worker_status: bool = False,
        include_risk_watch: bool = False,
    ) -> tuple[Any, ...]:
        """Cache key of a sanitized sub-route payload (see ``ApiContext.cached_subroute``).

        By default the worker heartbeat is not an input: the key follows the worker's job states,
        build and restart instead (:meth:`worker_state_signature`), and the time bucket bounds how
        stale heartbeat-derived fields can get. ``include_worker_status=True`` is only for routes that
        render the heartbeat itself; ``include_risk_watch=True`` for routes that render the minute risk
        watcher (it rewrites ``risk_watch.json`` apart from any job run).
        """
        # A strategy projection inherits the exact input version of its parent snapshot.
        # Re-statting the files here could tag an old curve with a newer tick's fingerprint.
        if source_version is not None:
            return (source_version, int(self._clock.time() // max(1, ttl_seconds)))
        base_fp = self.artifact_fingerprint(
            hash(route_key),
            include_ttl_bucket=False,
            include_realtime_v2=include_realtime_v2,
            include_worker_status=include_worker_status,
        )
        data_fp: Any = base_fp if include_worker_status else (base_fp, self.worker_state_signature())
        if include_risk_watch and not include_worker_status:
            data_fp = (data_fp, self.risk_watch_stat())
        if include_freshness:
            return (data_fp, self.freshness_validator(base_fp, max_age_bucket_s=freshness_bucket_s))
        return (data_fp, int(self._clock.time() // max(1, int(ttl_seconds))))

    def analytics_version(self, window: str, epoch_id: str | None) -> AnalyticsVersion:
        """Version (ETag + address exposure) of ``/api/v1/analytics`` for ``window``/``epoch_id``."""
        api = self._api
        fp = self.artifact_fingerprint(
            id(api.build_desk_analytics_payload), include_worker_status=False, include_ttl_bucket=False
        )
        # resolve_deploy_epoch may use the worker's identity/start time even for a partial
        # deploy_epoch.json. Heartbeats and job progress alone do not change any returns.
        worker = api._read_json(self.data_root / api.ARTIFACT_FILES["worker_status"]) or {}
        ttl = 300 if window == "itd" and epoch_id is None else 120
        extra = (int(self._clock.time() // ttl), worker.get("build_sha"), worker.get("started_at_utc"))
        etag = self.weak_etag(f"analytics:{window}:{epoch_id or ''}", fp, extra=extra)
        return AnalyticsVersion(etag=etag, expose_addresses=fp[3], scope=self.serving_scope())


__all__ = ["FreshnessEvaluator", "freshness_validator", "maybe_not_modified", "weak_etag"]
