"""Portfolio comparison page: ``/api/v1/portfolios`` payload and position compaction."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pandas as pd

from hl_quant.api.app import create_app
from hl_quant.autopilot.trial_view import LIVE_PROFILE
from hl_quant.common.portfolio_store import cohort_summary_path
from hl_quant.domain.positions import position_schema, to_snapshot
from hl_quant.hl_portfolio_compare import (
    MAX_POSITIONS,
    build_portfolio_compare_payload,
    compact_position,
)

DAY_MS = 86_400_000


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _seed(root: Path) -> int:
    now = int(time.time() * 1000)
    t0 = now - 5 * DAY_MS
    ap = root / "hl_autopilot"
    _write_json(
        ap / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_600.0,
            "net_equity_usd": 250_500.0,
            "equity_usd": 250_500.0,
            "last_tick_ms": now,
            "sleeves": [
                {"name": "xs_funding_vr_paper", "category": "XS", "target_weight_pct": 8.0, "actual_weight_pct": 8.1, "allocation_usd": 20_000.0, "tick_pnl_usd": -3.0},
                {"name": "stat_arb_paper", "category": "Pairs", "target_weight_pct": 0.0, "actual_weight_pct": 0.0, "allocation_usd": 0.0, "tick_pnl_usd": 0.0},
                {"name": "crisis_cta", "category": "CTA", "target_weight_pct": 10.0, "actual_weight_pct": 9.8, "allocation_usd": 24_500.0, "tick_pnl_usd": -30.0},
            ],
            "actual_weights": {"xs_funding_vr_paper": 0.081, "crisis_cta": 0.098, "metamodel_paper": 0.0},
            "sleeve_allocations_usd": {"crisis_cta": 24_500.0},
            "cta_state": {
                "positions_qty": {"BTC": -0.1},
                "weights": {"BTC": -0.2},
                "assets": {"BTC": {"mark_px": 50_000.0}},
                "cum_pnl_usd": -512.0,
            },
        },
    )
    pd.DataFrame(
        [
            {
                "tick_ms": t0 + i * DAY_MS,
                "observed_at_utc": "",
                "equity_usd": 250_000.0 + 100.0 * i,
                "gross_equity_usd": 250_000.0 + 120.0 * i,
                "net_equity_usd": 250_000.0 + 100.0 * i,
                "tier0_lending_apr_pct": 3.65,
                "cta_net_ret_pct": -0.5,
            }
            for i in range(6)
        ]
    ).to_parquet(ap / "ticks.parquet", index=False)

    vr = root / "hl_xs_funding_vr_paper"
    _write_json(
        vr / "state.json",
        {
            "equity_usd": 51_000.0,
            "starting_capital_usd": 50_000.0,
            "positions": {
                "HYPE": {
                    "coin": "HYPE",
                    "side": "long",
                    "qty": 10.0,
                    "entry_px": 50.0,
                    "last_mark_px": 60.0,
                    "notional_usd": 600.0,
                    "signed_notional_usd": 600.0,
                    "net_pnl_usd": 98.5,
                    "hours_held": 30.25,
                    "opened_ms": now - DAY_MS,
                    "timeline_snapshots": [{"ts": 1, "px": 1.0}] * 50,
                    "build_sha": "deadbeef",
                },
                "SOL": {
                    "coin": "SOL",
                    "side": "short",
                    "notional_usd": 900.0,
                    "signed_notional_usd": -900.0,
                    "net_pnl_usd": -12.0,
                },
            },
        },
    )
    pd.DataFrame(
        [{"ts_ms": t0 + i * DAY_MS, "equity_usd": 50_000.0 + 200.0 * i} for i in range(6)]
    ).to_parquet(vr / "ticks.parquet", index=False)

    # A disabled book stays listed but reads "paused".
    mm = root / "hl_metamodel"
    _write_json(mm / "state.json", {"equity_usd": 99_400.0, "starting_capital_usd": 100_000.0, "disabled": True, "positions": {}})
    pd.DataFrame(
        [{"ts_ms": t0 + i * DAY_MS, "equity_usd": 100_000.0 - 100.0 * i} for i in range(6)]
    ).to_parquet(mm / "ticks.parquet", index=False)

    trial = {
        "start_ms": t0,
        "last_ms": now,
        "status": "collecting",
        "manifest": {"profiles": {"F": {"cta_cap": 0.1}}, "benchmark": "tier0_compounded_365", "starting_capital_usd": 250_000.0},
        "profiles": {
            "F": {"net_pnl_usd": -110.0, "excess_usd": -118.0, "coverage": True, "daily_excess_usd": [-6.0, 1.5], "child_units": {"x": 1}, "statistics": {"days": 2}},
        },
        "paired": {"days": 2, "aligned": True},
    }
    _write_json(cohort_summary_path(root), trial)
    return now


def test_compact_position_keeps_only_shared_scalar_fields() -> None:
    xs = position_schema("xs_funding_vr_paper")
    snap = to_snapshot(
        xs,
        {
            "coin": "HYPE",
            "side": "long",
            "notional_usd": 600.0,
            "signed_notional_usd": 600.0,
            "net_pnl_usd": 98.456,
            "last_mark_px": 60.0,
            "timeline_snapshots": [1, 2, 3],
            "build_sha": "deadbeef",
        },
    )
    assert snap is not None
    row = compact_position(snap)
    assert row["label"] == "HYPE" and row["side"] == "long"
    assert row["pnl_usd"] == 98.46 and row["mark_px"] == 60.0
    assert "timeline_snapshots" not in row and "build_sha" not in row
    # Side is inferred from the signed notional when the row has none.
    eth = to_snapshot(xs, {"coin": "ETH", "signed_notional_usd": -5.0})
    assert eth is not None and compact_position(eth)["side"] == "short"
    # Rows without their label are not positions.
    assert to_snapshot(xs, {"notional_usd": 5.0}) is None


def test_portfolios_payload_lists_books_with_positions_curves_and_status(tmp_path: Path) -> None:
    now = _seed(tmp_path)
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    resp = client.get("/api/v1/portfolios")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    by_id = {p["id"]: p for p in body["portfolios"]}

    fund = by_id["autopilot"]
    assert fund["net_equity_usd"] == 250_500.0
    assert fund["group"] == "fund" and fund["status"] == "running"
    # Zero-allocation sleeves are not "open positions".
    assert {p["label"] for p in fund["positions"]} == {"xs_funding_vr_paper", "crisis_cta"}
    assert fund["curve"]["dates"] and len(fund["curve"]["dates"]) == len(fund["curve"]["return_pct"])
    assert fund["excess_vs_tier0_pct"] is not None

    vr = by_id["xs_funding_vr_paper"]
    assert vr["group"] == "book"
    assert vr["fund_weight_pct"] == 8.1
    assert vr["positions_count"] == 2
    assert [p["label"] for p in vr["positions"]] == ["SOL", "HYPE"]  # largest notional first
    assert vr["gross_exposure_usd"] == 1500.0 and vr["net_exposure_usd"] == -300.0
    assert vr["open_pnl_usd"] == 86.5
    assert vr["curve"]["return_pct"][-1] > 0
    assert "timeline_snapshots" not in json.dumps(body)

    cta = by_id["crisis_cta"]
    assert cta["group"] == "fund_sleeve" and cta["pnl_usd"] == -512.0
    assert cta["positions"][0]["label"] == "BTC" and cta["positions"][0]["side"] == "short"

    assert by_id["metamodel"]["status"] == "paused"
    assert by_id["metamodel"]["group"] == "sandbox"

    tier0 = next(b for b in body["benchmarks"] if b["id"] == "bench_tier0")
    assert tier0["return_pct"] > 0 and len(tier0["curve"]["dates"]) >= 2

    trial = body["trial"]
    assert trial["live_profile"] == LIVE_PROFILE
    assert trial["profiles"]["F"]["is_live"] is (LIVE_PROFILE == "F")
    assert "child_units" not in json.dumps(trial)
    assert body["summary"]["portfolios"] == len(body["portfolios"])
    assert body["summary"]["open_positions"] >= 5
    assert now > 0


def test_stale_book_and_position_cap(tmp_path: Path) -> None:
    _seed(tmp_path)
    vr = tmp_path / "hl_xs_funding_vr_paper"
    positions = {f"C{i}": {"coin": f"C{i}", "notional_usd": 100.0 + i} for i in range(MAX_POSITIONS + 5)}
    _write_json(vr / "state.json", {"equity_usd": 51_000.0, "starting_capital_usd": 50_000.0, "positions": positions})
    old = time.time() - 3 * 86_400
    for path in (vr / "state.json", vr / "ticks.parquet"):
        os.utime(path, (old, old))

    from hl_quant.hl_analytics_risk import build_desk_analytics_payload

    payload = build_portfolio_compare_payload(tmp_path, analytics=build_desk_analytics_payload(tmp_path))
    row = next(p for p in payload["portfolios"] if p["id"] == "xs_funding_vr_paper")
    assert row["status"] == "stale"
    assert row["positions_count"] == MAX_POSITIONS + 5
    assert len(row["positions"]) == MAX_POSITIONS and row["positions_truncated"]
    assert row["positions"][0]["label"] == f"C{MAX_POSITIONS + 4}"
    # The Promotion Gate belongs to the fund's virtual portfolios only.
    assert all("promotion" not in p for p in payload["portfolios"] if not p["id"].startswith("pf_"))


def test_virtual_performance_does_not_prepend_prior_day_anchor() -> None:
    import pandas as pd
    from hl_quant.autopilot.portfolios.spec import PortfolioSpec
    from hl_quant.hl_portfolio_compare import PERFORMANCE_VERSION, virtual_performance

    spec = PortfolioSpec(
        id="arena_fixed_v2",
        name="Arena A",
        runner="virtual",
        description="test",
        enabled=True,
        allocator="fixed",
        capital_usd=250_000.0,
        policy=None,
    )
    ticks = pd.DataFrame(
        [
            {"tick_ms": 1_797_636_575_000, "equity_usd": 250_000.0, "net_equity_usd": 250_000.0, "tier0_lending_apr_pct": 7.0},
            {"tick_ms": 1_797_722_975_000, "equity_usd": 250_200.0, "net_equity_usd": 250_190.0, "tier0_lending_apr_pct": 7.0},
        ]
    )
    doc = virtual_performance(
        spec,
        {"starting_capital_usd": 250_000.0, "last_tick_ms": 1_797_722_975_000},
        ticks,
        "2026-12-20",
    )
    assert doc is not None
    assert doc["version"] == PERFORMANCE_VERSION
    assert doc["version"] >= 2
    # Must start on the actual first tick UTC date (2026-12-18), never phantom 2026-12-17.
    assert doc["curve"]["dates"][0] == "2026-12-18"
