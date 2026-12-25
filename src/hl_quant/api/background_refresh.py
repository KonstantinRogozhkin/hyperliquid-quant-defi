"""Background rebuilds of one app's caches (stale-while-revalidate), one at a time.

A worker job rewrites some artifact about once a minute, which outdates every heavy payload at once. The
rebuilds are pure Python: side by side they only slow each other, and every request in flight, down.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


class BackgroundRefresher:
    """Daemon-thread rebuilds: at most one pending per key, and one running across all keys.

    ``turn`` is held by the rebuild that runs. Only background threads take it, never a request, so a request
    that has to build in the foreground cannot wait for a queue of rebuilds.
    """

    def __init__(self) -> None:
        self.turn = threading.Lock()
        self._lock = threading.Lock()
        self._pending: set[str] = set()

    def start(self, key: str, job: Callable[[], Any], *, thread_name: str = "hl-api-swr") -> None:
        """Run ``job`` in the background unless a rebuild of ``key`` is already waiting or running."""
        with self._lock:
            if key in self._pending:
                return
            self._pending.add(key)

        def run() -> None:
            try:
                with self.turn:
                    job()
            except Exception:
                logger.debug("background refresh of %s failed", key, exc_info=True)
            finally:
                with self._lock:
                    self._pending.discard(key)

        try:
            threading.Thread(target=run, name=thread_name, daemon=True).start()
        except RuntimeError:
            with self._lock:
                self._pending.discard(key)
            logger.debug("could not start the background refresh of %s", key, exc_info=True)


__all__ = ["BackgroundRefresher"]
