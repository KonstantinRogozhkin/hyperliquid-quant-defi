"""One inception-to-date analytics snapshot per application, shared by all desk readers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import threading
import time
from typing import Any

from hl_quant.api.background_refresh import BackgroundRefresher


@dataclass(frozen=True, slots=True)
class AnalyticsVersion:
    etag: str
    expose_addresses: bool
    # Current deploy epoch (``FreshnessEvaluator.serving_scope``): a snapshot of another one is never served stale.
    scope: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class AnalyticsSnapshot:
    """Publish the validator with its exact response bytes, never as a later cache update."""

    version: AnalyticsVersion
    raw: dict[str, Any]
    sanitized: dict[str, Any]
    json_bytes: bytes
    built_mono: float


class AnalyticsCache:
    def __init__(
        self,
        *,
        version: Callable[[str, str | None], AnalyticsVersion],
        build: Callable[[], dict[str, Any]],
        sanitize: Callable[[dict[str, Any]], dict[str, Any]],
        refresher: BackgroundRefresher | None = None,
    ) -> None:
        self._version = version
        self._build = build
        self._sanitize = sanitize
        self._current: AnalyticsSnapshot | None = None
        self._build_lock = threading.Lock()
        self._refresher = refresher if refresher is not None else BackgroundRefresher()

    def version(self, window: str = "itd", epoch_id: str | None = None) -> AnalyticsVersion:
        return self._version(window, epoch_id)

    def get(self, *, allow_stale: bool = False) -> AnalyticsSnapshot:
        version = self.version()
        current = self._current
        if current is not None:
            if current.version == version:
                return current
            if (
                allow_stale
                and current.version.expose_addresses == version.expose_addresses
                and current.version.scope == version.scope
                and time.monotonic() - current.built_mono <= 600.0
            ):
                self._refresh_in_background()
                return current

        with self._build_lock:
            # A queued request may have waited through another tick or a full rebuild.
            version = self.version()
            current = self._current
            if current is not None and current.version == version:
                return current
            raw = self._build()
            # A worker can replace files between reading the curve and its ledger.
            # Retry one crossed generation, but cap work if writes are continuous.
            latest = self.version()
            if latest != version:
                version = latest
                raw = self._build()
            clean = self._sanitize(raw)
            snapshot = AnalyticsSnapshot(
                version=version,
                raw=raw,
                sanitized=clean,
                json_bytes=json.dumps(clean, allow_nan=False, separators=(",", ":")).encode("utf-8"),
                built_mono=time.monotonic(),
            )
            self._current = snapshot
            return snapshot

    def payload(self, *, sanitized: bool = False) -> dict[str, Any]:
        snapshot = self.get()
        return snapshot.sanitized if sanitized else snapshot.raw

    def _refresh_in_background(self) -> None:
        self._refresher.start(f"analytics:{id(self)}", self.get, thread_name="hl-api-an-swr")
