"""Offline unit tests for Wave 2 PR #3: Strategy Detail Cards, Updates Feed & CSV Export."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd

from hl_quant.api.app import create_app
from hl_quant import hl_strategy_updates as su


def test_w2_pr3_strategy_detail_updates_and_csv_endpoints(tmp_path: Path):
    t0 = 1_795_900_000_000
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "gross_equity_usd": 252_000.0,
                "net_equity_usd": 251_800.0,
                "sleeves": [{"name": "tier0_lending_reserve", "actual_weight_pct": 30.0}],
                "risk_telemetry": {
                    "liquidity_ladder": {
                        "total_usd": 252_000.0,
                        "t0_instant_usd": 75_600.0,
                        "t0_instant_pct": 30.0,
                        "t1h_liquid_usd": 163_800.0,
                        "t1h_liquid_pct": 65.0,
                        "t4d_locked_usd": 12_600.0,
                        "t4d_locked_pct": 5.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"tick_ms": t0 - 86_400_000, "observed_at_utc": "2026-11-28 12:00 UTC", "equity_usd": 250_000.0, "gross_equity_usd": 250_000.0, "net_equity_usd": 250_000.0},
            {"tick_ms": t0, "observed_at_utc": "2026-11-29 12:00 UTC", "equity_usd": 252_000.0, "gross_equity_usd": 252_000.0, "net_equity_usd": 251_800.0},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)
    pd.DataFrame(
        [{"tick_ms": t0, "observed_at_utc": "2026-11-29 12:00 UTC", "reason": "deadband_drift(3.50%)", "turnover_pct": 4.2}]
    ).to_parquet(ap_dir / "rebalances.parquet", index=False)
    (tmp_path / "circuit_breaker.json").write_text(
        json.dumps({"tripped": False, "evaluated_at_ms": t0 + 60_000, "evaluated_at_utc": "2026-11-29 12:01 UTC", "reasons": []}),
        encoding="utf-8",
    )

    feed = su.build_strategy_updates_feed(tmp_path)
    assert len(feed) >= 2
    assert feed[0]["ts_ms"] >= feed[1]["ts_ms"]

    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    r_detail = client.get("/api/v1/strategies/autopilot")
    assert r_detail.status_code == 200
    body = r_detail.json()
    assert body["id"] == "autopilot"
    assert body["mandate"]["fee_structure"]
    assert body["liquidity_ladder"]["t0_instant_pct"] == 30.0
    assert len(body["series"]) >= 2
    assert body["series"][-1]["gross_share_price"] is not None
    assert body["series"][-1]["net_share_price"] is not None

    r_csv = client.get("/api/v1/strategies/autopilot/export.csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert "date,gross_share_price,net_share_price" in r_csv.text
    assert ",1.0," in r_csv.text

    # Spot-perp trade base_symbol/spot_pair & testnet_alo_live per_coin positions
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"tick_ms": t0, "observed_at_utc": "2026-11-29 12:00 UTC", "action": "OPEN", "base_symbol": "HYPE", "reason": "streak=2"}]).to_parquet(
        sp_dir / "trades.parquet", index=False
    )
    sp_feed = su.build_strategy_updates_feed(tmp_path, strategy_id="spot_perp")
    assert sp_feed and "HYPE" in sp_feed[0]["title_en"]

    tr_dir = tmp_path / "hl_testnet_risk"
    tr_dir.mkdir(parents=True, exist_ok=True)
    (tr_dir / "latest.json").write_text(
        json.dumps({"observed_at_ms": t0, "drawdown_pct": 0.4, "per_coin": {"ETH": {"notional_usd": 1200.0}}}),
        encoding="utf-8",
    )
    live_detail = client.get("/api/v1/strategies/testnet_alo_live").json()
    assert len(live_detail["positions"]) == 1

    r_upd = client.get("/api/v1/updates?strategy_id=autopilot&limit=10")
    assert r_upd.status_code == 200
    assert len(r_upd.json()["updates"]) >= 2

    r_404 = client.get("/api/v1/strategies/nonexistent_strategy")
    assert r_404.status_code == 404
