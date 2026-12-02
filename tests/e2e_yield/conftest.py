"""Pytest fixtures for opaque-box E2E yield testing in complete isolation from repo ``data/``."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from hl_quant import hl_testnet_executor as te
from tests.e2e_yield import helpers as h

SLEEVE_DIR_NAMES: tuple[str, ...] = (
    "hl_autopilot",
    "hl_boros",
    "hl_boros_paper",
    "hl_hip3_paper",
    "hl_cross_dex_paper",
    "hl_cex_dex_paper",
    "hl_spot_perp_paper",
    "hl_stat_arb_paper",
    "hl_mm_paper_queue",
    "hl_mm_calibration",
    "hl_hyperevm_defi",
    "hl_testnet_risk",
    "hl_reconciliation",
    "hl_onchain_events",
)


@pytest.fixture
def e2e_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated temporary ``data/paper`` root and quarantine all relevant env vars."""
    data_dir = tmp_path / "data"
    paper_root = data_dir / "paper"
    paper_root.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("HL_DATA_ROOT", str(paper_root))
    monkeypatch.setenv("HL_ENABLE_TESTNET_EXECUTION", "false")
    monkeypatch.delenv("HL_ALLOW_MAINNET_MICRO_EXECUTION", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_HYPEREVM_RPC_URLS", raising=False)
    return paper_root


@pytest.fixture
def e2e_sleeve_dirs(e2e_data_root: Path) -> dict[str, Path]:
    """Create and return isolated subdirectories for every desk sleeve and risk feed."""
    dirs: dict[str, Path] = {}
    for name in SLEEVE_DIR_NAMES:
        d = e2e_data_root / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = d
    return dirs


@pytest.fixture
def e2e_base_now_ms() -> int:
    """Deterministic UTC timestamp on a clean :15 UTC boundary (> 10m past :00 and 45m before next :00)."""
    # 2023-11-14T22:15:00Z -> minute 15
    return 1_700_000_100_000


@pytest.fixture
def e2e_book_fetcher():
    """Default synthetic L2 book fetcher matching all carry engines."""
    return h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "SOL": h.make_l2_book(150.0, spread_bps=2.0),
            "@156": h.make_l2_book(150.0, spread_bps=2.0),
            "BTC": h.make_l2_book(80_000.0, spread_bps=2.0),
            "@142": h.make_l2_book(80_000.0, spread_bps=2.0),
            "xyz:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
            "io:NVDA": h.make_l2_book(120.0, spread_bps=2.0),
        }
    )


@pytest.fixture
def e2e_hyperevm_client() -> httpx.Client:
    """Offline ``httpx.MockTransport`` client simulating HyperEVM Chain 999 + HyperCore."""
    client = h.make_hyperevm_rpc_client()
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def e2e_daily_closes() -> dict[str, list[float]]:
    """Deterministic daily closes covering ``CTA_UNIVERSE``."""
    return h.make_daily_closes()


@pytest.fixture
def e2e_dry_run_adapter() -> te.DryRunAdapter:
    """In-memory ``DryRunAdapter`` for offline Testnet executor testing."""
    return te.DryRunAdapter()
