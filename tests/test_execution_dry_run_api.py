"""Strategy page: the dry-run canary's summary goes out, its journal and order details do not."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.api.execution_dry_run import read_execution_dry_run
from hl_quant.apps.cex_dex_canary.report import summarize


def _result(action: str, outcome: str, cost: float | None) -> dict[str, Any]:
    hows = {"maker_maker": ("maker", "maker"), "maker_taker": ("maker", "taker"), "missed": (None, None)}[outcome]
    return {
        "event": "pair_result", "action": action, "reason": "paper_opened" if action == "open" else "paper_closed", "outcome": outcome,
        "cost_bps": cost, "paper_cost_bps": 5.0,
        "legs": [{"venue": v, "how": h} for v, h in zip(("hyperliquid", "bybit"), hows, strict=True)],
    }  # fmt: skip


EVENTS = [
    _result("open", "maker_maker", 2.0), _result("open", "maker_taker", 12.0), _result("open", "missed", None), _result("close", "maker_taker", 10.0)
]  # fmt: skip


def _write(root: Path, **over: Any) -> None:
    state = {
        "mode": "dry_run", "last_tick_ms": 1_798_200_000_000, "halted": False, "halt_reason": "", "equity_usd": 499.0,
        "pairs": {"ETH": {"qty": 0.05, "entry_px": {"hyperliquid": 3000.0}}}, "summary": summarize(EVENTS), **over,
    }  # fmt: skip
    path = root / "hl_cex_dex_canary_dry/state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def test_summary_has_shares_costs_and_pair_counts(tmp_path: Path) -> None:
    _write(tmp_path)
    run = read_execution_dry_run(tmp_path, "cex_dex_paper")
    assert run is not None
    assert (run["sessions"], run["pairs_opened"], run["pairs_closed"], run["open_pairs"]) == (4, 2, 1, 1)
    assert run["both_legs_maker"]["share_pct"] == 25.0 and run["both_legs_maker"]["n"] == 4
    assert (run["opens_missed"]["hits"], run["opens_missed"]["n"]) == (1, 3)
    assert run["maker_share_by_venue"]["hyperliquid"]["hits"] == 3 and run["maker_share_by_venue"]["bybit"]["hits"] == 1
    assert (run["mean_cost_bps"], run["mean_paper_cost_bps"], run["mean_cost_minus_paper_bps"]) == (8.0, 5.0, 3.0)


def test_endpoint_adds_the_field_only_to_the_page_that_has_a_dry_run(tmp_path: Path) -> None:
    client = TestClient(create_app(data_root=tmp_path, build_sha="t"))
    assert "execution_dry_run" not in client.get("/api/v1/strategies/cex_dex_paper").json()
    _write(tmp_path)
    body = client.get("/api/v1/strategies/cex_dex_paper").json()
    assert body["execution_dry_run"]["pairs_opened"] == 2 and body["id"] == "cex_dex_paper"
    assert "execution_dry_run" not in client.get("/api/v1/strategies/cross_dex").json()
    # Order prices, sizes and the canary's own equity stay on the server.
    text = json.dumps(body["execution_dry_run"])
    assert not any(word in text for word in ("qty", "entry_px", "equity", "ETH"))


def test_halt_reason_loses_its_detail_and_a_foreign_or_broken_state_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path, halted=True, halt_reason="unhedged_leg:ETH")
    run = read_execution_dry_run(tmp_path, "cex_dex_paper")
    assert run is not None and run["halted"] and run["halt_reason"] == "unhedged_leg"
    _write(tmp_path, mode="live")
    assert read_execution_dry_run(tmp_path, "cex_dex_paper") is None
    _write(tmp_path, summary="broken", pairs=None)
    run = read_execution_dry_run(tmp_path, "cex_dex_paper")
    assert run is not None and run["sessions"] == 0 and run["both_legs_maker"]["share_pct"] is None
