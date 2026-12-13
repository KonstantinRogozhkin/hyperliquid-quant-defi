"""One inception-to-date analytics snapshot per application, shared by all desk readers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AnalyticsVersion:
    etag: str
    expose_addresses: bool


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
    ) -> None:
        self._version = version
        self._build = build
        self._sanitize = sanitize
        self._current: AnalyticsSnapshot | None = None
        self._build_lock = threading.Lock()
        self._refresh_lock = threading.Lock()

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
        if not self._refresh_lock.acquire(blocking=False):
            return

        def refresh() -> None:
            try:
                self.get()
            except Exception:
                logger.debug("background analytics refresh failed", exc_info=True)
            finally:
                self._refresh_lock.release()

        try:
            threading.Thread(target=refresh, name="hl-api-an-swr", daemon=True).start()
        except RuntimeError:
            self._refresh_lock.release()
            logger.debug("could not start background analytics refresh", exc_info=True)
