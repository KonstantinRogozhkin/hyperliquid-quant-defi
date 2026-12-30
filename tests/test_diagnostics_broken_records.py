"""One broken record of an artifact must not take a whole diagnostics report down."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.diagnostics.telemetry.gates import build_gates_diagnostics_payload

NOW_MS = 1_798_500_000_000
HOUR_MS = 3_600_000


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


# --------------------------------------------------------------------------- gate report


@pytest.mark.parametrize("broken", [7, "text", ["a", 1], True, None])
def test_gate_report_skips_a_counterfactual_that_is_not_a_record(tmp_path: Path, broken: Any) -> None:
    good = {
        "strategy_id": "cross_dex_paper",
        "symbol": "ETH",
        "venue": "lighter",
        "ts_ms": NOW_MS - 30 * HOUR_MS,
        "evaluated_at_ms": NOW_MS - 6 * HOUR_MS,
        "shadow_net_pnl_24h_bps": 4.0,
        "avg_apr_24h_pct": 25.0,
        "reason": "payback_gate",
    }
    _write(tmp_path / "hl_cross_dex_paper" / "state.json", {"last_tick_ms": NOW_MS, "positions": {}})
    _write(tmp_path / "hl_counterfactual" / "latest.json", {"rejected_gates": {"broken": broken, "good": good}})

    scorecard = build_gates_diagnostics_payload(tmp_path, window="24h")["rejected_counterfactual_24h"]

    assert [(item["symbol"], item["shadow_net_pnl_24h_bps"]) for item in scorecard["items"]] == [("ETH", 4.0)]
    assert scorecard["evaluated_count"] == 1
