from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa


def test_autopilot_charges_zero_rebalance_cost_on_idle_hlp_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Sweeping idle cash from flat sleeve (deployed_frac=0) into HLP incurs $0.00 trading fee."""
    t0 = 1_795_800_000_000
    sleeves = {
        "spot_perp_paper": {"active": True, "equity_usd": 100_000.0, "deployed_frac": 0.4, "positions_count": 1, "returns": [0.0002] * 5},
        "cross_dex_paper": {"active": True, "equity_usd": 50_000.0, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 5},
        "hip3_paper": {"active": True, "equity_usd": 50_000.0, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 14.0, "deployed_frac": 1.0, "returns": []},
    }
    patch_autopilot(monkeypatch, "collect_desk_sleeve_metrics", lambda data_root, default_hlp_apr_pct=12.0: sleeves)

    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        rebalance_deadband_pct=2.0,
        rebalance_cost_bps=5.0,
        enable_idle_sleeve_hlp_sweep=True,
    )
    out_dir = tmp_path / "hl_autopilot"
    r0 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=out_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes={"BTC": [60_000.0] * 30},
    )
    cost0 = float(r0["state"]["cum_rebalance_cost_usd"])

    # Force drift between flat hip3_paper (deployed_frac=0) and hlp_savings_reserve -> $0 extra trading fee
    st = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    prev_hlp = float(st["sleeve_allocations_usd"]["hlp_savings_reserve"])
    prev_h3 = float(st["sleeve_allocations_usd"]["hip3_paper"])
    st["sleeve_allocations_usd"]["hlp_savings_reserve"] = 5_000.0
    st["sleeve_allocations_usd"]["hip3_paper"] = prev_h3 + (prev_hlp - 5_000.0)
    (out_dir / "state.json").write_text(json.dumps(st), encoding="utf-8")

    r1 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=out_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        daily_closes={"BTC": [60_000.0] * 30},
    )
    assert r1["state"]["rebalances_count"] == 1
    assert float(r1["state"]["cum_rebalance_cost_usd"]) == pytest.approx(cost0, abs=1e-6)


def test_payback_dynamic_hlp_savings_pct_and_carry_payback_pct(tmp_path: Path):
    """Direct HLP Savings label reflects actual % (24.8%) and carry_payback_pct isolates funding progress."""
    overview: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "sleeves": [
                {"name": "hlp_savings_reserve", "allocation_usd": 62_100.0, "actual_weight_pct": 24.84},
                {"name": "spot_perp_paper", "allocation_usd": 187_900.0, "actual_weight_pct": 75.16},
            ],
        },
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_900.0,
            "hlp_reserve_usd": 45_000.0,
            "hlp_apr_pct": 13.2,
            "positions": {
                "ZEC": {
                    "spot_pair": "@272",
                    "spot_token": "UZEC",
                    "spot_notional_usd": 9_000.0,
                    "perp_notional_usd": 9_000.0,
                    "live_funding_apr_pct": 10.95,
                    "entry_cost_usd": 8.0,
                    "cum_cost_usd": 8.0,
                    "est_exit_cost_usd": 8.0,
                    "cum_funding_usd": 4.8,
                    "cum_basis_mtm_usd": -6.0,
                    "net_pnl_usd": -9.2,
                    "opened_ms": 1_795_700_000_000,
                }
            },
        },
    }
    payload = pb.build_payback_payload(tmp_path, overview=overview, now_utc=datetime(2026, 11, 29, 13, 0, tzinfo=timezone.utc))
    ap_hlp = next(r for r in payload["open_positions"] if r["strategy_id"] == "autopilot" and "HLP Savings" in r["symbol"])
    assert ap_hlp["symbol"] == "HLP Savings (24.8%)"

    zec = next(r for r in payload["open_positions"] if r["strategy_id"] == "spot_perp_paper" and r["symbol"] == "ZEC")
    assert zec["payback_pct"] == 0.0
    assert zec["carry_payback_pct"] == pytest.approx(30.0, abs=0.2)


def test_cross_dex_7d_hl_funding_stability_blocks_one_day_spike(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cross-DEX with require_7d_hl_funding_stability=True skips 1-day spike XMR while opening steady BNB."""
    t0 = 1_795_800_000_000

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read().decode("utf-8"))
        if payload.get("type") == "fundingHistory":
            coin = payload.get("coin")
            start = int(payload.get("startTime", t0 - 168 * 3_600_000))
            if coin == "XMR":
                # 140 positive HL settlements + 10 negative -> unstable for Long HL (short_hl=False)
                rows = [{"time": start + i * 3_600_000, "fundingRate": "0.000030" if i < 140 else "-0.000050"} for i in range(150)]
                return httpx.Response(200, json=rows)
            if coin == "BNB":
                # 150 steady negative HL settlements -> stable for Long HL (short_hl=False)
                rows = [{"time": start + i * 3_600_000, "fundingRate": "-0.000015"} for i in range(150)]
                return httpx.Response(200, json=rows)
        return httpx.Response(200, json=[])

    hl_quotes = {
        "XMR": cds.DexMarketQuote("hyperliquid", "XMR", "XMR", 200.0, -20.0 / 100.0 / spa.HOURS_PER_YEAR, -20.0, 10_000_000.0, 5_000_000.0, 1.0),
        "BNB": cds.DexMarketQuote("hyperliquid", "BNB", "BNB", 600.0, -15.0 / 100.0 / spa.HOURS_PER_YEAR, -15.0, 50_000_000.0, 20_000_000.0, 1.0),
    }
    lt_quotes = {
        "XMR": cds.DexMarketQuote("lighter", "XMR", "XMR", 200.0, 10.0 / 100.0 / spa.HOURS_PER_YEAR, 10.0, 5_000_000.0, 2_000_000.0, 1.0),
        "BNB": cds.DexMarketQuote("lighter", "BNB", "BNB", 600.0, 8.0 / 100.0 / spa.HOURS_PER_YEAR, 8.0, 20_000_000.0, 10_000_000.0, 1.0),
    }

    def fake_book(dex: str, sym: str):
        if sym == "XMR":
            return [(199.98, 1000.0)], [(200.02, 1000.0)]
        return [(599.95, 1000.0)], [(600.05, 1000.0)]

    cfg = cdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        require_7d_hl_funding_stability=True,
        min_7d_hl_same_sign_share_pct=55.0,
        enable_extended=False,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes=hl_quotes,
            lighter_quotes=lt_quotes,
            extended_quotes={},
            book_fetcher=fake_book,
        )

    assert set(res["state"]["positions"].keys()) == {"BNB"}
    assert res["gated_stats"]["skipped_7d_stability"] >= 1
