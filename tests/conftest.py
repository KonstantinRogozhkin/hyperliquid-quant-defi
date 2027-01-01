"""Root pytest configuration: block external network I/O and local `.env` loading in unit tests."""

from __future__ import annotations

import os
import socket
import sys
import threading
from pathlib import Path
from time import monotonic as _monotonic  # bound here: tests patch the ``time`` module
from typing import Any

# Pin BLAS/OpenMP thread pools before numpy/scipy imports so pytest-xdist (-n auto)
# on shared CI runners never oversubscribes CPU cores during latency-sensitive tests.
for _blas_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

# Never read a developer's local ``.env`` (Testnet private key included) during tests: the CLI
# entrypoints call ``hl_quant.common.dotenv.load_dotenv(ROOT / ".env")`` from ``main()``, which would
# otherwise copy every value into this worker's ``os.environ`` for the rest of the run. Forced (not
# ``setdefault``) so a stray ``HL_DISABLE_DOTENV=0`` in the shell cannot re-enable it; set before any
# ``hl_quant`` / ``scripts`` import. Keep the literal in sync with ``DOTENV_DISABLE_ENV``.
_DOTENV_DISABLE_ENV = "HL_DISABLE_DOTENV"
os.environ[_DOTENV_DISABLE_ENV] = "1"

import pytest

_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1", "0.0.0.0", "::", "::ffff:127.0.0.1"})


class ExternalNetworkBlockedError(RuntimeError):
    """Raised when a unit test attempts an unmocked outbound network connection."""


def _is_local_host(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="ignore")
    s = str(host).strip().lower()
    if s in _LOCAL_HOSTS or s.startswith("127."):
        return True
    return False


_blocked_network_calls: list[str] = []
_allow_network_for_current_test = False


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Any:
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call":
        item._call_failed = rep.failed


@pytest.fixture(autouse=True)
def _forbid_local_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-assert ``HL_DISABLE_DOTENV=1`` per test so an earlier test's env edits cannot drop the guard.

    A test that exercises the loader itself may ``monkeypatch.delenv`` it; teardown restores ``1``.
    """
    monkeypatch.setenv(_DOTENV_DISABLE_ENV, "1")


@pytest.fixture
def isolated_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send what a run mirrors for the paper books to ``tmp_path``.

    Without ``HL_DATA_ROOT`` it lands in the repo's own ``data/paper``: the test overwrites the local feed, and
    ``test_security_invariants_and_isolated_typer_cli`` fails when it runs in another worker at that moment.
    """
    root = tmp_path / "paper"
    monkeypatch.setenv("HL_DATA_ROOT", str(root))
    return root


@pytest.fixture(autouse=True)
def _testnet_liquidity_from_fixture_ctxs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runner tests feed synthetic Testnet ``asset_ctxs``; keep their volume / OI instead of a Mainnet read.

    The production default (Mainnet volume / OI) is pinned in ``tests/test_testnet_mainnet_liquidity.py``,
    which overrides this with ``HL_TESTNET_LIQUIDITY_CTX_SOURCE=mainnet``.
    """
    monkeypatch.setenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "testnet")


@pytest.fixture(autouse=True)
def _live_stop_watch_without_exchange_marks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The live stop watch confirms a breach by the exchange's mark price. Tests have no exchange: the watch then
    acts on the live price alone, as it does when the exchange does not answer (``tests/test_audit_dec25_livedata.py``
    covers the confirmation)."""
    watchers = sys.modules.get("hl_quant.scheduling.watchers")
    if watchers is not None:
        monkeypatch.setattr(watchers.WatchersMixin, "_exchange_marks", lambda self, now_ms: None)


@pytest.fixture(autouse=True)
def _api_threads_end_with_their_test(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Wait for the API's background rebuilds before the patches of the test are undone.

    A rebuild looks its builder up in ``hl_quant.api.app`` when it runs. One that outlives its test calls the builder
    the *next* test has patched in, with a foreign data root (``tests/test_api_background_threads.py``).
    """
    yield
    deadline = _monotonic() + 30.0
    for thread in threading.enumerate():
        if thread.name.startswith("hl-api-"):
            thread.join(max(0.0, deadline - _monotonic()))
            if thread.is_alive():
                pytest.fail(f"API thread {thread.name} is still running 30 s after the test: it would leak into the next one")


@pytest.fixture(scope="session", autouse=True)
def _install_offline_network_guard() -> Any:
    """Block all non-loopback sockets during tests unless explicitly opted in."""
    if os.environ.get("HL_ALLOW_LIVE_TEST_NETWORK", "").strip().lower() in {"1", "true", "yes"}:
        yield
        return

    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _guard_getaddrinfo(
        host: Any,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> Any:
        # AI_NUMERICHOST parses an IP literal locally without DNS I/O; connect() still enforces loopback-only.
        is_numeric_only = bool(flags & getattr(socket, "AI_NUMERICHOST", 0))
        if not _allow_network_for_current_test and not is_numeric_only and not _is_local_host(host):
            detail = f"getaddrinfo({host!r}, {port!r})"
            _blocked_network_calls.append(detail)
            raise ExternalNetworkBlockedError(
                f"External network blocked in unit tests: {detail}. "
                "Mock the HTTP client/fetcher or mark @pytest.mark.live_network."
            )
        return real_getaddrinfo(host, port, family, type, proto, flags)

    def _guard_connect(self: socket.socket, address: Any) -> Any:
        if (
            not _allow_network_for_current_test
            and isinstance(address, tuple)
            and len(address) >= 1
            and not _is_local_host(address[0])
        ):
            detail = f"connect({address!r})"
            _blocked_network_calls.append(detail)
            raise ExternalNetworkBlockedError(
                f"External network blocked in unit tests: {detail}. "
                "Mock the HTTP client/fetcher or mark @pytest.mark.live_network."
            )
        return real_connect(self, address)

    def _guard_connect_ex(self: socket.socket, address: Any) -> Any:
        if (
            not _allow_network_for_current_test
            and isinstance(address, tuple)
            and len(address) >= 1
            and not _is_local_host(address[0])
        ):
            detail = f"connect_ex({address!r})"
            _blocked_network_calls.append(detail)
            raise ExternalNetworkBlockedError(
                f"External network blocked in unit tests: {detail}. "
                "Mock the HTTP client/fetcher or mark @pytest.mark.live_network."
            )
        return real_connect_ex(self, address)

    socket.getaddrinfo = _guard_getaddrinfo  # type: ignore[assignment]
    socket.socket.connect = _guard_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _guard_connect_ex  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.getaddrinfo = real_getaddrinfo  # type: ignore[assignment]
        socket.socket.connect = real_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = real_connect_ex  # type: ignore[method-assign]


@pytest.fixture(autouse=True)
def _enforce_no_swallowed_external_network(request: pytest.FixtureRequest) -> Any:
    """Fail the test if external network I/O was attempted and silently swallowed."""
    global _allow_network_for_current_test
    allow = bool(request.node.get_closest_marker("live_network")) or (
        os.environ.get("HL_ALLOW_LIVE_TEST_NETWORK", "").strip().lower() in {"1", "true", "yes"}
    )
    prev = _allow_network_for_current_test
    _allow_network_for_current_test = allow
    _blocked_network_calls.clear()
    try:
        yield
        if not allow and _blocked_network_calls and not getattr(request.node, "_call_failed", False):
            calls = ", ".join(_blocked_network_calls[:5])
            extra = f" (+{len(_blocked_network_calls) - 5} more)" if len(_blocked_network_calls) > 5 else ""
            pytest.fail(f"Test attempted unmocked external network I/O (swallowed internally): {calls}{extra}")
    finally:
        _blocked_network_calls.clear()
        _allow_network_for_current_test = prev
