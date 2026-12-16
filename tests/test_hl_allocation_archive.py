"""Hourly allocation-experiment archive: offline fixtures, public info API mocked."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import httpx
import pandas as pd

from hl_quant import hl_allocation_archive as arc
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.hyperliquid import HyperliquidInfoClient
from hl_quant.scheduler import build_job_specs

NOW = int(datetime(2026, 12, 16, 3, 46, tzinfo=timezone.utc).timestamp() * 1000)
DAY0 = int(datetime(2026, 12, 15, tzinfo=timezone.utc).timestamp() * 1000)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fund(root: Path) -> None:
    _write(
        root / "hl_autopilot/state.json",
        {
            "actual_weights": {"xs_funding_shock_paper": 0.1, "tier0_lending_reserve": 0.9},
            "net_equity_usd": 250_000.0,
            "risk_telemetry": {"reserve_guard": {"blocked": False}},
            "unrelated_blob": list(range(50)),
        },
    )
    shock = STRATEGY_REGISTRY.get("xs_funding_shock_paper")
    assert shock is not None and shock.state_file
    _write(
        root / shock.state_file,
        {
            "equity_usd": 25_000.0,
            "positions": {
                "BTC": {"side": "long", "qty": 0.1, "net_pnl_usd": 3.0, "timeline_snapshots": [1, 2, 3]},
                "ETH": {"side": "short", "qty": -1.0},
            },
        },
    )


def _handler(calls: list[dict], *, fail_coin: str | None = None, late_coin: str | None = None):
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        kind = body["type"]
        if kind == "metaAndAssetCtxs":
            meta = {
                "universe": [{"name": "BTC", "maxLeverage": 40, "marginTableId": 56}, {"name": "OLD", "isDelisted": True}],
                "marginTables": [[56, {"description": "tiered"}]],
            }
            return httpx.Response(200, json=[meta, [{"markPx": "60000", "funding": "0.0000125"}, {"markPx": "1"}]])
        coin = (body.get("req") or body).get("coin")
        if coin == fail_coin:
            return httpx.Response(400, text="bad coin")
        if kind == "candleSnapshot":
            day0 = (body["req"]["startTime"] // 86_400_000) * 86_400_000
            first = 60 if coin == late_coin else 0
            rows = [
                {"t": day0 + i * 60_000, "T": day0 + (i + 1) * 60_000 - 1, "s": coin, "i": "1m",
                 "o": "1", "c": "1", "h": "1", "l": "1", "v": "1", "n": 1}
                for i in range(first, 1440)
            ]
            return httpx.Response(200, json=rows)
        if kind == "fundingHistory":
            day0 = (body["startTime"] // 86_400_000) * 86_400_000
            rows = [{"coin": coin, "fundingRate": "0.00001", "premium": "0", "time": day0 + h * 3_600_000} for h in range(24)]
            return httpx.Response(200, json=rows)
        return httpx.Response(404)

    return handle


def _client(handler) -> HyperliquidInfoClient:
    return HyperliquidInfoClient(transport=httpx.MockTransport(handler), max_retries=0, sleep=lambda _s: None)


def test_snapshot_keeps_compact_state_and_skips_clean_retry(tmp_path: Path) -> None:
    _fund(tmp_path)
    calls: list[dict] = []
    summary = arc.run_archive(tmp_path, now_ms=NOW, client=_client(_handler(calls)))
    assert summary["snapshot_written"] is True and summary["snapshot_errors"] == {}

    lines = (tmp_path / arc.ARCHIVE_DIR / "snapshots/2026-12-16.jsonl").read_text().splitlines()
    snap = json.loads(lines[0])
    assert "unrelated_blob" not in snap["autopilot"]
    assert snap["autopilot"]["actual_weights"]["xs_funding_shock_paper"] == 0.1
    positions = snap["sleeves"]["xs_funding_shock_paper"]["positions"]
    assert positions["BTC"] == {"side": "long", "qty": 0.1, "net_pnl_usd": 3.0}
    assert set(snap["market"]["assets"]) == {"BTC"}
    tables = tmp_path / arc.ARCHIVE_DIR / "margin_tables" / f"{snap['market']['margin_tables_sha256']}.json"
    assert json.loads(tables.read_text())["margin_tables"] == [[56, {"description": "tiered"}]]

    again = arc.run_archive(tmp_path, now_ms=NOW + 60_000, client=None)
    assert again["snapshot_written"] is False
    assert len((tmp_path / arc.ARCHIVE_DIR / "snapshots/2026-12-16.jsonl").read_text().splitlines()) == 1


def test_section_failure_is_reported_and_retry_appends(tmp_path: Path) -> None:
    snap = arc.build_snapshot(tmp_path, now_ms=NOW, info=None)
    assert "autopilot" in snap["errors"]
    assert arc.append_snapshot(tmp_path, snap) is True
    _fund(tmp_path)
    assert arc.append_snapshot(tmp_path, arc.build_snapshot(tmp_path, now_ms=NOW, info=None)) is True
    assert arc.append_snapshot(tmp_path, arc.build_snapshot(tmp_path, now_ms=NOW, info=None)) is False


def test_market_day_archives_held_xs_coins_once(tmp_path: Path) -> None:
    _fund(tmp_path)
    calls: list[dict] = []
    summary = arc.run_archive(tmp_path, now_ms=NOW, client=_client(_handler(calls)))
    [market] = summary["market_days"]
    assert market["status"] == "archived" and market["coins"] == ["BTC", "ETH"]
    out = tmp_path / arc.ARCHIVE_DIR / "market/2026-12-15"
    candles = pd.read_parquet(out / "candles_1m.parquet")
    assert len(candles) == 2 * 1440 and set(candles["coin"]) == {"BTC", "ETH"}
    assert len(pd.read_parquet(out / "funding.parquet")) == 2 * 24
    assert json.loads((out / "manifest.json").read_text())["rows"] == {"candles_1m": 2880, "funding": 48}

    calls.clear()
    second = arc.run_archive(tmp_path, now_ms=NOW + 3_600_000, client=_client(_handler(calls)))
    assert second["market_days"] == []
    assert [c["type"] for c in calls] == ["metaAndAssetCtxs"]


def test_market_day_failure_publishes_nothing(tmp_path: Path) -> None:
    _fund(tmp_path)
    summary = arc.run_archive(tmp_path, now_ms=NOW, client=_client(_handler([], fail_coin="ETH")))
    [market] = summary["market_days"]
    assert market["status"] == "failed"
    assert [f.split(":")[0] for f in market["failures"]] == ["ETH"]
    assert not (tmp_path / arc.ARCHIVE_DIR / "market/2026-12-15/manifest.json").exists()


def test_held_xs_coins_ignores_non_xs_sleeves() -> None:
    snaps = [
        {"sleeves": {"xs_funding_vr_paper": {"positions": {"SOL": {}}}, "hip3_paper": {"positions": {"NVDA": {}}}}},
        {"sleeves": {"xs_funding_shock_paper": {"positions": {"kPEPE": {}, "bad/coin": {}}}}},
    ]
    assert arc.held_xs_coins(snaps) == ["SOL", "kPEPE"]


def test_scheduler_runs_archive_hourly_read_only(tmp_path: Path) -> None:
    job = next(j for j in build_job_specs() if j.name == "allocation_archive")
    assert job.readonly and job.minutes == (46,) and job.hours is None and not job.bootstrap_eligible
    argv = job.build_command(Path("/repo"), tmp_path, False)
    assert argv[1].endswith("scripts/analytics/run_hl_allocation_archive.py")
    assert argv[2:] == ["--data-root", str(tmp_path / "paper")]


def test_partial_history_stays_retryable(tmp_path: Path) -> None:
    _fund(tmp_path)
    summary = arc.run_archive(tmp_path, now_ms=NOW, client=_client(_handler([], late_coin="ETH")))
    [market] = summary["market_days"]
    assert market["status"] == "failed" and market["failures"] == ["ETH:candles_partial_history"]
    assert not (tmp_path / arc.ARCHIVE_DIR / "market/2026-12-15/manifest.json").exists()


def test_failed_day_is_retried_after_utc_date_change(tmp_path: Path) -> None:
    _fund(tmp_path)
    arc.run_archive(tmp_path, now_ms=NOW - 5 * 3_600_000, client=None)  # 2026-12-15 22:46 snapshot
    failed = arc.run_archive(tmp_path, now_ms=NOW, client=_client(_handler([], fail_coin="ETH")))
    assert [d["status"] for d in failed["market_days"]] == ["failed"]

    recovered = arc.run_archive(tmp_path, now_ms=NOW + 86_400_000, client=_client(_handler([])))
    assert [(d["day"], d["status"]) for d in recovered["market_days"]] == [
        ("2026-12-15", "archived"),
        ("2026-12-16", "archived"),
    ]


def test_multi_leg_positions_keep_every_scalar_field() -> None:
    hip3 = {
        "NVDA": {
            "short_symbol": "xyz:NVDA",
            "long_symbol": "flx:NVDA",
            "short_qty": 2.0,
            "long_qty": 2.0,
            "margin_mode": "isolated",
            "legs": {"short": {"px": 180.1, "fills": [1, 2]}},
            "timeline_snapshots": [{"t": 1}],
        }
    }
    compact = arc._compact_positions(hip3)["NVDA"]
    assert compact["short_symbol"] == "xyz:NVDA" and compact["long_qty"] == 2.0
    assert compact["legs"] == {"short": {"px": 180.1}}
    assert "timeline_snapshots" not in compact
