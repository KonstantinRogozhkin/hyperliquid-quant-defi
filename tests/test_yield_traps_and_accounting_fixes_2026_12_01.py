"""Regression tests for yield-trap & collateral-accounting fixes (2026-12-01)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_hlp_delta_hedge as hdh
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import metrics as met


def _flat_book(px: float, spread_bps: float = 1.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = px * (spread_bps * 0.5 / 1e4)
    return [(px - half, 1000.0)], [(px + half, 1000.0)]


def test_spot_perp_deploys_overflow_cash_when_hlp_cap_saturated_and_blocks_full_cap_exit(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=14_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=2,
        require_hlp_hurdle=True,
        enable_idle_hlp_sweep=True,
        idle_sweep_hot_cash_share=0.12,
        idle_sweep_max_hlp_share=0.45,
        exit_confirm_ticks=1,
    )
    markets: list[dict[str, Any]] = [
        {
            "base_symbol": "BTC",
            "spot_pair": "@142",
            "spot_token": "UBTC",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 60_000.0,
            "spot_day_vol_usd": 30_000_000.0,
            "perp_mark_px": 60_006.0,
            "perp_oracle_px": 60_000.0,
            "funding_rate_h": 10.95 / 100.0 / spa.HOURS_PER_YEAR,  # ~7.30% net deposit APR < 11.08% HLP
            "perp_day_vol_usd": 5_000_000_000.0,
            "perp_oi_usd": 800_000_000.0,
            "only_isolated": False,
            "max_leverage": 40,
        }
    ]
    book_fn = lambda k: _flat_book(60_006.0 if k == "BTC" else 60_000.0, spread_bps=1.0)
    t0 = 1_796_100_000_000

    # Tick 1: streak=1 (<2) -> idle sweep fills HLP cap to 45% ($45,000), leaving $55,000 in 0% cash
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0, markets=markets, book_fetcher=book_fn, hlp_summary=(11.08, 155e6)
    )
    assert r1["state"]["positions"] == {}
    assert r1["state"]["hlp_reserve_usd"] == pytest.approx(45_000.0, abs=5.0)

    # Tick 2 (+4h): streak=2 -> HLP cap ($45k) is ALREADY full, so BTC deploys out of 0% overflow cash without reducing HLP!
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=markets,
        book_fetcher=book_fn,
        hlp_summary=(11.08, 155e6),
    )
    assert "BTC" in r2["state"]["positions"]
    assert r2["state"]["hlp_reserve_usd"] == pytest.approx(45_000.0, abs=5.0)

    # Tick 3 (+72h): BTC has achieved payback & held >24h, net_deposit_apr (7.30%) > 0.65*11.08 (7.20%);
    # even if HLP jumps to 14.0% (0.65*14 = 9.1% > 7.30%), full HLP cap blocks fee-wasting hlp_opportunity_cost exit!
    r3 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 76 * 3_600_000,
        markets=markets,
        book_fetcher=book_fn,
        hlp_summary=(14.0, 155e6),
    )
    assert "BTC" in r3["state"]["positions"]


def test_spot_perp_collateral_yield_propagates_to_analytics_payback_and_metrics(tmp_path: Path) -> None:
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    now_ms = 1_796_130_000_000
    sp_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_050.0,
        "share_price": 1.0005,
        "hlp_reserve_usd": 10_000.0,
        "hlp_apr_pct": 11.0,
        "free_cash_usd": 75_050.0,
        "cum_funding_usd": 20.0,
        "cum_hlp_yield_usd": 10.0,
        "cum_collateral_yield_usd": 45.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 50.0,
        "positions": {
            "HYPE": {
                "base_symbol": "HYPE",
                "spot_pair": "@107",
                "spot_token": "HYPE",
                "spot_notional_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 5_000.0,
                "live_funding_apr_pct": 26.0,
                "collateral_apr_pct": 2.5,
                "cum_funding_usd": 20.0,
                "cum_collateral_yield_usd": 45.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_cost_usd": 10.0,
                "est_exit_cost_usd": 6.5,
                "opened_ms": now_ms - 48 * 3_600_000,
            }
        },
    }
    (sp_dir / "state.json").write_text(json.dumps(sp_state), encoding="utf-8")
    pd.DataFrame(
        {"tick_ms": [now_ms - 86_400_000, now_ms], "equity_usd": [100_000.0, 100_050.0]}
    ).to_parquet(sp_dir / "ticks.parquet", index=False)

    # 1) Readiness payback axis includes cum_collateral_yield_usd: (20+10+45)/50 = 1.5 -> 100.0!
    rd, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {"id": "spot_perp", "days_tracked": 14, "sharpe_net": 2.0, "max_dd_net_pct": 0.5, "share_price_net": 1.0005},
    )
    assert rd["axes"]["payback"] == pytest.approx(100.0)

    # 2) Payback payload includes collateral yield in sleeve & position earned_carry_usd and daily carry
    pb_out = pb.build_payback_payload(tmp_path, now_utc=datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc))
    sp_pb = next(s for s in pb_out["strategies"] if s["strategy_id"] == "spot_perp_paper")
    assert sp_pb["earned_carry_usd"] == pytest.approx(75.0)
    hype_open = next(r for r in pb_out["open_positions"] if r["strategy_id"] == "spot_perp_paper" and r["symbol"] == "HYPE")
    assert hype_open["earned_carry_usd"] == pytest.approx(65.0)
    assert hype_open["live_apr_pct"] == pytest.approx(28.5)

    # 3) Prometheus unified ledger funding_pnl_usd includes cum_collateral_yield_usd
    prom = met.render_prometheus_metrics({"spot_perp_paper": sp_state})
    fund_lines = [ln for ln in prom.splitlines() if ln.startswith("hl_strategy_funding_pnl_usd") and 'strategy="spot_perp_hlp"' in ln]
    assert fund_lines and fund_lines[0].endswith(" 75")


def test_cex_dex_7d_stability_runs_with_hl_quotes_and_blocks_adverse_hl_leg(tmp_path: Path) -> None:
    t0 = 1_796_127_000_000

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.read().decode("utf-8"))
        if body.get("type") == "fundingHistory":
            start = int(body.get("startTime", t0 - 168 * 3_600_000))
            rows = [{"time": start + i * 3_600_000, "fundingRate": "0.000025"} for i in range(120)]
            return httpx.Response(200, json=rows)
        return httpx.Response(200, json=[])

    hl_q = {
        # Adverse HL leg: HL is -95% APR while OKX spiked to -205% APR -> Short HL would pay 95% APR!
        "XMR": cds.DexMarketQuote("hyperliquid", "XMR", "XMR", 380.0, -95.0 / 100.0 / spa.HOURS_PER_YEAR, -95.0, 20e6, 10e6, 1.0),
        # Healthy HL leg: HL is +105% APR while OKX is +4% APR -> Short HL receives +105% APR!
        "ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 1700.0, 105.0 / 100.0 / spa.HOURS_PER_YEAR, 105.0, 500e6, 200e6, 1.0),
    }
    cex_q = {
        "okx": {
            "XMR": cds.DexMarketQuote("okx", "XMR-USDT-SWAP", "XMR", 380.0, -205.0 / 100.0 / spa.HOURS_PER_YEAR, -205.0, 20e6, 10e6, 1.0),
            "ETH": cds.DexMarketQuote("okx", "ETH-USDT-SWAP", "ETH", 1700.0, 4.0 / 100.0 / spa.HOURS_PER_YEAR, 4.0, 500e6, 200e6, 1.0),
        },
        "bybit": {},
        "binance": {},
    }
    cfg = cxd.CexDexPaperConfig(
        entry_apr_pct=10.5,
        min_persistence_ticks=1,
        require_7d_hl_funding_stability=True,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = cxd.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes=hl_q,
            cex_quotes_by_venue=cex_q,
            book_fetcher=lambda *_a, **_kw: _flat_book(1700.0 if "ETH" in str(_a) else 380.0, spread_bps=1.0),
        )
    assert set(res["state"]["positions"].keys()) == {"ETH"}


def test_autopilot_idle_sweep_unlocks_flat_5pct_sleeves_and_hlp_hedge_uses_consolidated_hlp(tmp_path: Path) -> None:
    # Even when flat/under-deployed sleeves start at 5% floor, idle sweep reduces them down toward max(1%, w*dep_f)
    sleeves = {
        "spot_perp_paper": {"active": True, "deployed_frac": 0.90, "positions_count": 4, "returns": [0.0004] * 8},
        "stat_arb_paper": {"active": True, "deployed_frac": 0.60, "positions_count": 3, "returns": [0.0003] * 8},
        "cex_dex_paper": {"active": True, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "cross_dex_paper": {"active": True, "deployed_frac": 0.20, "positions_count": 1, "returns": [-0.0001] * 8},
        "hip3_paper": {"active": True, "deployed_frac": 0.20, "positions_count": 1, "returns": [-0.0001] * 8},
        "hlp_savings_reserve": {"active": True, "apr_pct": 11.08, "deployed_frac": 1.0, "returns": []},
    }
    w_unswept = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(enable_idle_sleeve_hlp_sweep=False, enable_idle_sleeve_lending_sweep=False),
    )
    w = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(
            enable_idle_sleeve_hlp_sweep=True,
            enable_idle_sleeve_lending_sweep=True,
            idle_sleeve_sweep_fraction=0.90,
            max_idle_reserve_weight=0.80,
        ),
    )
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)
    assert w["cex_dex_paper"] == pytest.approx(0.01, abs=0.015)  # swept below legacy 0.05 floor!
    assert w["cross_dex_paper"] < w_unswept["cross_dex_paper"]
    assert w["hip3_paper"] < w_unswept["hip3_paper"]

    # HLP delta hedge reads consolidated HyperCore HLP Vault exposure ($42,340 > $24,983 direct reserve)
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "sleeve_allocations_usd": {"hlp_savings_reserve": 24_983.33},
                "risk_telemetry": {"venue_breakdown_usd": {"HyperCore HLP Vault": 42_340.18}},
            }
        ),
        encoding="utf-8",
    )
    ch = {
        "marginSummary": {"accountValue": "50000000.0"},
        "assetPositions": [{"position": {"coin": "BTC", "szi": "-10.0", "positionValue": "20000000.0"}}],
    }
    rep = hdh.run_hlp_delta_hedge_tick(data_root=tmp_path, clearinghouse_state=ch, now_ms=1_796_130_000_000)
    assert rep["autopilot_hlp_alloc_usd"] == pytest.approx(42_340.18)
    assert rep["executable_hedges_count"] == 1
