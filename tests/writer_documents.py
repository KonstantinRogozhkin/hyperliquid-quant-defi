"""Documents of the paper books and the fund as their own writers leave them, for tests of the readers.

A reader tested on a dict the test wrote itself agrees with the test, not with the writer. The ticks here run offline
in well under a second: a replay of the inputs the golden snapshots recorded, or a synthetic market.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest
from typer.testing import CliRunner

from hl_quant.autopilot.risk_budget import PaperRiskPolicy
from hl_quant.hl_xs_session_vol_paper import run_xs_session_vol_paper_tick
from hl_quant.market_data_bus import MarketDataBus, SharedMarketSnapshotStore, default_market_snapshot_path
from scripts.ops import run_hl_low_latency_runner as ll_cli
from tests.invariants import carry_golden, test_autopilot_golden as fund_golden
from tests.synthetic_xs import make_synthetic_market


def replay_book(scenario: str, root: Path) -> Path:
    """Replay one recorded book tick (``run_stat_arb_paper_tick__10``) under ``root``; the files stay there."""
    carry_golden.render_scenario(carry_golden.load_scenario(carry_golden.INPUTS_DIR / f"{scenario}.json"), root)
    return root


def replay_fund(scenario: str, root: Path) -> dict[str, Any]:
    """The state one recorded fund tick publishes, run under the live fund's risk policy."""
    recorded = fund_golden.load_scenario(fund_golden.INPUTS_DIR / f"{scenario}.json")
    doc = json.loads(fund_golden.render_scenario(recorded, root, {"risk_policy": PaperRiskPolicy()}))
    return doc["result"]["state"]


def read_document(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def session_vol_book(
    data_root: Path, *, now_ms: int, btc_dvol: float = 60.0, exit_only: bool = False, seed: int = 0
) -> dict[str, Any]:
    """Run one tick of the XS session-vol book (the second local source of BTC DVOL) and return its state.

    Another ``seed`` is another market, so that the book trades and earns between two ticks.
    """
    ctxs, candles, funding = make_synthetic_market(now_ms, n_hours=400, seed_offset=seed)
    result = run_xs_session_vol_paper_tick(
        state_dir=data_root / "hl_xs_session_vol_paper",
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": btc_dvol, "btc_dvol_24h_ratio": 1.0},
        exit_only=exit_only,
    )
    assert not result["skipped"], result
    return read_document(data_root / "hl_xs_session_vol_paper" / "state.json")


def low_latency_daemon(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the daemon for a moment with its shadow order ledger on, quotes cancelled on exit; return what it exports."""
    now_ms = int(time.time() * 1000)
    bus = MarketDataBus(snapshot_store=SharedMarketSnapshotStore(default_market_snapshot_path(data_root)), max_stale_ms=10_000)
    bus.ws_connected = True
    levels = [[{"px": str(px), "sz": "50.0"}, {"px": str(px * next_level), "sz": "200.0"}] for px, next_level in ((140.0, 0.999), (140.14, 1.001))]
    bus.ingest_ws_message({"channel": "l2Book", "data": {"coin": "xyz:NVDA", "time": now_ms, "levels": levels}}, now_ms=now_ms)
    assert bus.flush_to_store(now_ms=now_ms) is not None
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    args = ["--data-root", data_root, "--coins", "xyz:NVDA", "--record-shadow-ledger", "--max-quote-age-ms", 60_000]
    args += ["--poll-interval-ms", 15, "--state-flush-interval-ms", 5_000, "--duration-sec", 0.06]
    result = CliRunner().invoke(ll_cli.app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return read_document(data_root / "hl_order_ledger" / "shadow_summary.json")
