from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from hl_quant import hl_payback as pb
from hl_quant.api.app import create_app


def test_payback_emits_days_observed_hlp_carry_pb_and_cta_hours_held(tmp_path: Path):
    """All strategies expose numeric days_observed, HLP rows expose carry_payback_pct=100, and CTA rows expose numeric hours_held."""
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    now_dt = datetime(2026, 11, 29, 14, 0, tzinfo=timezone.utc)
    btc_opened_ms = int(now_dt.timestamp() * 1000) - int(6.5 * 3_600_000)
    overview: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "net_equity_usd": 250_020.0,
            "sleeves": [
                {"name": "hlp_savings_reserve", "allocation_usd": 62_000.0, "actual_weight_pct": 24.8},
                {"name": "crisis_cta", "allocation_usd": 12_500.0, "actual_weight_pct": 5.0},
            ],
            "cta_state": {
                "gross_leverage": 0.4,
                "weights": {"BTC": -0.25, "ETH": 0.15},
                "leg_opened_ms": {"BTC": btc_opened_ms},
            },
        },
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_010.0,
            "hlp_reserve_usd": 45_000.0,
            "hlp_apr_pct": 13.2,
            "positions": {},
        },
    }
    payload = pb.build_payback_payload(tmp_path, overview=overview, now_utc=now_dt)
    for st in payload["strategies"]:
        assert isinstance(st.get("days_observed"), (int, float))

    ap_hlp = next(r for r in payload["open_positions"] if r["strategy_id"] == "autopilot" and "HLP Savings" in r["symbol"])
    sp_hlp = next(r for r in payload["open_positions"] if r["strategy_id"] == "spot_perp_paper" and r["symbol"] == "HLP Vault")
    cta_btc = next(r for r in payload["open_positions"] if r["strategy_id"] == "autopilot" and r["symbol"] == "BTC (CTA)")
    cta_eth = next(r for r in payload["open_positions"] if r["strategy_id"] == "autopilot" and r["symbol"] == "ETH (CTA)")
    assert ap_hlp["carry_payback_pct"] == 100.0
    assert sp_hlp["carry_payback_pct"] == 100.0
    assert cta_btc["hours_held"] == 6.5
    assert cta_eth["hours_held"] is None


def test_api_populates_hyperevm_observed_at_utc_from_ms(tmp_path: Path):
    """Overview and /api/v1/events/latest derive hyperevm.observed_at_utc from observed_at_ms when missing."""
    evm_dir = tmp_path / "hl_hyperevm_defi"
    evm_dir.mkdir(parents=True)
    ts_ms = int(datetime(2026, 11, 29, 12, 32, tzinfo=timezone.utc).timestamp() * 1000)
    (evm_dir / "snapshot.json").write_text(
        json.dumps({"observed_at_ms": ts_ms, "chain": {"block_number": 52560095}}),
        encoding="utf-8",
    )
    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    ov = client.get("/api/v1/overview").json()
    assert ov["hyperevm"]["observed_at_utc"] == "2026-11-29 12:32 UTC"

    ev = client.get("/api/v1/events/latest").json()
    assert ev["hyperevm"]["observed_at_utc"] == "2026-11-29 12:32 UTC"
