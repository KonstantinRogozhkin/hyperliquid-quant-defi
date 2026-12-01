"""Offline unit tests for Go-Live tuning, HLP child-vault aggregation, and MM paper scheduler job."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from hl_quant import hl_hlp_delta_hedge as hdh
from hl_quant import scheduler as sched


def test_hlp_delta_hedge_aggregates_parent_and_child_vaults(tmp_path: Path):
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    (ap_dir / "state.json").write_text(
        json.dumps({"sleeve_allocations_usd": {"hlp_savings_reserve": 12_500.0}}),
        encoding="utf-8",
    )
    child_a = "0x" + "a" * 40
    child_b = "0x" + "b" * 40

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        rtype = body.get("type")
        if rtype == "vaultDetails":
            return httpx.Response(200, json={"relationship": {"type": "parent", "data": {"childAddresses": [child_a, child_b]}}})
        if rtype == "clearinghouseState":
            user = body.get("user")
            if user == hdh.HLP_VAULT_ADDRESS:
                return httpx.Response(200, json={"marginSummary": {"accountValue": "10000000"}, "assetPositions": []})
            if user == child_a:
                return httpx.Response(
                    200,
                    json={
                        "marginSummary": {"accountValue": "60000000"},
                        "assetPositions": [{"position": {"coin": "BTC", "szi": "100", "positionValue": "9000000", "entryPx": "90000"}}],
                    },
                )
            if user == child_b:
                return httpx.Response(
                    200,
                    json={
                        "marginSummary": {"accountValue": "30000000"},
                        "assetPositions": [
                            {"position": {"coin": "BTC", "szi": "-20", "positionValue": "1800000", "entryPx": "90000"}},
                            {"position": {"coin": "ETH", "szi": "-400", "positionValue": "1200000", "entryPx": "3000"}},
                        ],
                    },
                )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = hdh.run_hlp_delta_hedge_tick(client, data_root=tmp_path, now_ms=1_795_900_000_000)

    assert rep["child_vaults_count"] == 2
    assert rep["hlp_equity_usd"] == pytest.approx(100_000_000.0)
    # BTC: +9.0M - 1.8M = +7.2M; ETH: -1.2M -> net delta = +6.0M (+6.0%)
    assert rep["hlp_net_delta_usd"] == pytest.approx(6_000_000.0)
    assert rep["hlp_net_directional_pct"] == pytest.approx(6.0)
    btc = next(h for h in rep["recommended_hedges"] if h["coin"] == "BTC")
    assert btc["hedge_side"] == "SHORT"
    assert btc["recommended_hedge_usd"] == pytest.approx(-900.0)


def test_hlp_delta_hedge_rejects_partial_child_failure(tmp_path: Path):
    child_a = "0x" + "a" * 40
    snap_path = tmp_path / "hl_hlp_hedge" / "snapshot.json"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text('{"preserved": true}', encoding="utf-8")

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("type") == "vaultDetails":
            return httpx.Response(200, json={"relationship": {"data": {"childAddresses": [child_a]}}})
        if body.get("user") == hdh.HLP_VAULT_ADDRESS:
            return httpx.Response(200, json={"marginSummary": {"accountValue": "10000000"}, "assetPositions": []})
        return httpx.Response(502)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            hdh.run_hlp_delta_hedge_tick(client, data_root=tmp_path, now_ms=1_795_900_000_000)

    assert json.loads(snap_path.read_text(encoding="utf-8")) == {"preserved": True}


def test_hlp_delta_hedge_rejects_vault_details_failure(tmp_path: Path):
    snap_path = tmp_path / "hl_hlp_hedge" / "snapshot.json"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text('{"preserved": true}', encoding="utf-8")

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            hdh.run_hlp_delta_hedge_tick(client, data_root=tmp_path, now_ms=1_795_900_000_000)
    assert json.loads(snap_path.read_text(encoding="utf-8")) == {"preserved": True}


def test_mm_paper_queue_scheduled_in_21_jobs(tmp_path: Path):
    jobs = {j.name: j for j in sched.build_job_specs()}
    assert len(jobs) == 24
    assert "mm_paper_queue" in jobs
    mm_job = jobs["mm_paper_queue"]
    assert mm_job.minutes == (11, 26, 41, 56)
    assert mm_job.readonly is True
    cmd = mm_job.build_command(Path("/app"), tmp_path, False)
    assert "run_hl_mm_paper_tick.py" in cmd[1]
