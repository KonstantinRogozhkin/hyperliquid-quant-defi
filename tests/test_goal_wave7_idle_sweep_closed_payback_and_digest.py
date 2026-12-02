from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa


def _flat_book(
    mid: float, spread_bps: float = 1.0, depth_usd: float = 250_000.0
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    bid_px = mid - half
    ask_px = mid + half
    sz = depth_usd / mid
    return [(bid_px, sz)], [(ask_px, sz)]


def test_spot_perp_7d_funding_stability_filter_blocks_one_day_spike(tmp_path: Path):
    """require_7d_funding_stability blocks ZEC (negative 7d median) while accepting persistent HYPE."""
    t0 = 1_795_800_000_000

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read().decode("utf-8"))
        if payload.get("type") == "fundingHistory":
            coin = payload.get("coin")
            start = int(payload.get("startTime", t0 - 168 * 3_600_000))
            if coin == "ZEC":
                # 140 negative settlements + 10 positive spike settlements -> median < 0%, pos_share < 60%
                rows = [
                    {"time": start + i * 3_600_000, "fundingRate": "-0.000020" if i < 140 else "0.000040"}
                    for i in range(150)
                ]
                return httpx.Response(200, json=rows)
            if coin == "HYPE":
                # 150 steady positive settlements (+10.95% APR) -> median > 3%, pos_share = 100%
                rows = [
                    {"time": start + i * 3_600_000, "fundingRate": "0.0000125"}
                    for i in range(150)
                ]
                return httpx.Response(200, json=rows)
        return httpx.Response(200, json=[])

    markets = [
        {
            "base_symbol": "ZEC",
            "spot_pair": "@201",
            "spot_token": "UZEC",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 700.0,
            "spot_day_vol_usd": 5_000_000.0,
            "perp_mark_px": 700.35,
            "perp_oracle_px": 700.0,
            "funding_rate_h": 22.0 / 100.0 / spa.HOURS_PER_YEAR,  # big 1h spike
            "perp_day_vol_usd": 40_000_000.0,
            "perp_oi_usd": 12_000_000.0,
            "only_isolated": False,
            "max_leverage": 10,
        },
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 62.0,
            "spot_day_vol_usd": 45_000_000.0,
            "perp_mark_px": 62.03,
            "perp_oracle_px": 62.0,
            "funding_rate_h": 14.0 / 100.0 / spa.HOURS_PER_YEAR,
            "perp_day_vol_usd": 350_000_000.0,
            "perp_oi_usd": 150_000_000.0,
            "only_isolated": False,
            "max_leverage": 10,
        },
    ]

    def fake_book(k: str):
        if k in ("@201", "ZEC"):
            return _flat_book(700.0 if k == "@201" else 700.35)
        if k in ("@107", "HYPE"):
            return _flat_book(62.0 if k == "@107" else 62.03)
        return [], []

    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_7d_funding_stability=True,
        min_7d_median_apr_pct=3.0,
        min_7d_positive_share_pct=60.0,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        zec_stab = spa.fetch_7d_funding_stability(client, "ZEC", t0)
        hype_stab = spa.fetch_7d_funding_stability(client, "HYPE", t0)
        assert zec_stab is not None and zec_stab[0] < 0.0 and zec_stab[1] < 20.0
        assert hype_stab is not None and hype_stab[0] > 10.0 and hype_stab[1] == 100.0

        res = spa.run_spot_perp_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            markets=markets,
            book_fetcher=fake_book,
            hlp_summary=(14.0, 150e6),
        )

    opened = set(res["state"]["positions"].keys())
    assert opened == {"HYPE"}


def test_spot_perp_idle_hlp_sweep_slow_payback_scale_and_close_audit(tmp_path: Path):
    """Idle Spot+Perp sweeps free cash to 45% HLP, releases for entries, scales slow payback, and logs paid_back."""
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=15_000.0,
        target_perp_leverage=2.0,
        min_clean_streak=2,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        hard_flip_confirm_ticks=1,
        enable_idle_hlp_sweep=True,
        idle_sweep_hot_cash_share=0.25,
        idle_sweep_max_hlp_share=0.45,
        fast_payback_hours=36.0,
        slow_payback_slot_scale=0.60,
    )

    def make_mkt(apr_pct: float) -> list[dict[str, Any]]:
        return [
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
                "funding_rate_h": apr_pct / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 1_500_000_000.0,
                "perp_oi_usd": 400_000_000.0,
                "only_isolated": False,
                "max_leverage": 40,
            }
        ]

    def fake_book(k: str):
        if k == "@142":
            return _flat_book(60_000.0, spread_bps=2.0)
        if k == "BTC":
            return _flat_book(60_006.0, spread_bps=2.0)
        return [], []

    t0 = 1_795_810_000_000
    # Tick 1: streak=1 (<2), no positions opened -> idle sweep pushes HLP reserve from $10k up to 45% ($45k)
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=make_mkt(9.0),  # ~9% APR -> payback > 36h -> slow_payback_slot_scale (0.60x) applies on Tick 2
        book_fetcher=fake_book,
        hlp_summary=(14.6, 152e6),
    )
    assert r1["state"]["positions"] == {}
    assert r1["state"]["hlp_reserve_usd"] == pytest.approx(45_000.0, abs=5.0)
    assert r1["state"]["free_cash_usd"] == 0.0
    assert r1["state"]["swept_treasury_usd"] == pytest.approx(55_000.0, abs=5.0)

    # Tick 2 (+4h): streak=2 -> BTC opens with 0.60x slow-payback sizing ($9,000 slot equity -> $6,000 spot notional)
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=make_mkt(9.0),
        book_fetcher=fake_book,
        hlp_summary=(14.6, 152e6),
    )
    btc_pos = r2["state"]["positions"]["BTC"]
    assert btc_pos["spot_notional_usd"] == pytest.approx(6_000.0, rel=0.02)

    # Tick 3 (+8h): hard funding flip (-20% APR <= -15%) closes BTC and persists hours_held, final_net_pnl_usd & paid_back
    r3 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        markets=make_mkt(-20.0),
        book_fetcher=fake_book,
        hlp_summary=(14.6, 152e6),
    )
    assert r3["state"]["positions"] == {}
    assert r3["state"]["closed_positions_count"] == 1
    trades_df = pd.read_parquet(tmp_path / "trades.parquet")
    close_row = trades_df[trades_df["action"] == "CLOSE"].iloc[0]
    assert float(close_row["hours_held"]) == pytest.approx(4.0, abs=0.2)
    assert "final_net_pnl_usd" in trades_df.columns
    assert "paid_back" in trades_df.columns


def test_autopilot_idle_sleeve_hlp_sweep_boosts_reserve_up_to_cap():
    """Undeployed flat sleeves (deployed_frac=0) sweep half their idle weight into hlp_savings_reserve (<=35%)."""
    sleeves = {
        "spot_perp_paper": {"active": True, "deployed_frac": 0.45, "positions_count": 2, "returns": [0.0002] * 8},
        "cross_dex_paper": {"active": True, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "hip3_paper": {"active": True, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "hlp_savings_reserve": {"active": True, "apr_pct": 14.6, "deployed_frac": 1.0, "returns": []},
    }
    w_base = ap.compute_autopilot_target_weights(
        sleeves, cta_active=True, cfg=ap.AutopilotConfig(enable_idle_sleeve_hlp_sweep=False)
    )
    w_sweep = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(
            enable_idle_sleeve_hlp_sweep=True,
            idle_sleeve_sweep_fraction=0.50,
            max_idle_reserve_weight=0.35,
        ),
    )
    assert sum(w_base.values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(w_sweep.values()) == pytest.approx(1.0, abs=1e-4)
    res_base = w_base["tier0_lending_reserve"] + w_base["hlp_savings_reserve"]
    res_sweep = w_sweep["tier0_lending_reserve"] + w_sweep["hlp_savings_reserve"]
    assert res_sweep > res_base
    assert res_sweep <= 0.35 + 1e-4
    assert w_sweep["tier0_lending_reserve"] > w_base["tier0_lending_reserve"]
    assert w_sweep["hlp_savings_reserve"] <= 0.10 + 1e-6
    assert w_sweep["hip3_paper"] < w_base["hip3_paper"]
    assert w_sweep["cross_dex_paper"] < w_base["cross_dex_paper"]


def test_payback_closed_deals_boros_locks_and_telegram_digest(tmp_path: Path):
    """build_payback_payload emits closed_summary, recent_closed_deals, boros_locks, and clean HTML digest."""
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "tick_ms": 1_795_700_000_000,
                "observed_at_utc": "2026-11-27 12:00 UTC",
                "action": "OPEN",
                "base_symbol": "PAXG",
                "spot_pair": "@182",
                "notional_usd": 10_000.0,
                "funding_apr_pct": 14.0,
                "cost_usd": 6.5,
                "reason": "streak=2",
            },
            {
                "tick_ms": 1_795_800_800_000,
                "observed_at_utc": "2026-11-28 16:00 UTC",
                "action": "CLOSE",
                "base_symbol": "PAXG",
                "spot_pair": "@182",
                "notional_usd": 10_000.0,
                "funding_apr_pct": 3.0,
                "cost_usd": 6.5,
                "round_trip_cost_usd": 13.0,
                "hours_held": 28.0,
                "final_net_pnl_usd": 8.4,
                "paid_back": True,
                "reason": "funding_decay",
            },
        ]
    ).to_parquet(sp_dir / "trades.parquet", index=False)

    overview: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 249_945.0,
            "cum_mgmt_fees_usd": 20.0,
            "cum_rebalance_costs_usd": 35.0,
            "weights": {"spot_perp_paper": 0.40, "hlp_savings_reserve": 0.35, "crisis_cta": 0.25},
        },
        "spot_perp_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_022.0,
            "hlp_reserve_usd": 45_000.0,
            "hlp_apr_pct": 14.6,
            "cum_funding_usd": 21.4,
            "cum_hlp_yield_usd": 13.6,
            "cum_basis_mtm_usd": 0.0,
            "cum_costs_usd": 13.0,
            "closed_positions_count": 1,
            "payback_achieved_count": 1,
            "positions": {
                "HYPE": {
                    "spot_pair": "@107",
                    "spot_token": "HYPE",
                    "spot_notional_usd": 10_000.0,
                    "perp_notional_usd": 10_000.0,
                    "live_funding_apr_pct": 11.2,
                    "entry_cost_usd": 6.0,
                    "cum_cost_usd": 6.0,
                    "cum_funding_usd": 4.0,
                    "cum_basis_mtm_usd": 0.0,
                    "net_pnl_usd": -2.0,
                    "opened_ms": 1_795_850_000_000,
                }
            },
        },
        "attribution": {
            "equity_usd": 952.0,
            "per_coin": [
                {"coin": "WLFI", "position_sz": 0.0, "fills_count": 4, "fees_usd": 0.8, "net_pnl_usd": -35.49},
                {"coin": "INIT", "position_sz": 10.0, "position_usd": 80.0, "fills_count": 6, "fees_usd": 0.4, "net_pnl_usd": 15.21},
            ],
        },
        "testnet_audit_recent": [{"thin_book_blocked_coins": ["WLFI"], "oracle_band_blocked_coins": []}],
        "boros": {
            "markets": [
                {
                    "market_id": 41,
                    "name": "HYPEUSD-HL",
                    "symbol": "HYPEUSD-HL-261225",
                    "underlying": "HYPE",
                    "is_spread_market": False,
                    "is_hyperliquid": True,
                    "days_to_maturity": 26.0,
                    "best_bid_apr_pct": 13.1,
                    "floating_apr_pct": 11.2,
                },
                {
                    "market_id": 12,
                    "name": "BTCUSD-HL",
                    "symbol": "BTCUSD-HL-261225",
                    "underlying": "BTC",
                    "is_spread_market": False,
                    "is_hyperliquid": True,
                    "days_to_maturity": 26.0,
                    "best_bid_apr_pct": 9.8,
                    "floating_apr_pct": 10.95,
                },
            ]
        },
        "onchain_events": {"active_alert_keys": ["H2:BTC"]},
    }

    now = datetime(2026, 11, 29, 8, 30, tzinfo=timezone.utc)
    payload = pb.build_payback_payload(tmp_path, overview=overview, now_utc=now)

    sp_sum = next(c for c in payload["closed_summary"] if c["strategy_id"] == "spot_perp_paper")
    assert sp_sum["closed_count"] == 1
    assert sp_sum["paid_back_count"] == 1
    assert sp_sum["payback_hit_rate_pct"] == 100.0
    assert sp_sum["realized_net_pnl_usd"] == pytest.approx(8.4, abs=0.01)

    tn_sum = next(c for c in payload["closed_summary"] if c["strategy_id"] == "testnet_alo_live")
    assert tn_sum["closed_count"] == 1
    assert tn_sum["paid_back_count"] == 0

    symbols_closed = [d["symbol"] for d in payload["recent_closed_deals"]]
    assert "PAXG" in symbols_closed
    assert "WLFI" in symbols_closed

    locks = payload["boros_locks"]
    assert len(locks) == 2
    assert locks[0]["underlying"] == "HYPE"
    assert locks[0]["held_in_spot_perp"] is True
    assert locks[0]["lock_edge_pct"] == pytest.approx(1.9, abs=0.01)

    html_msg = pb.format_payback_telegram_digest(payload, overview)
    assert "Окупаемость и капитал" in html_msg
    assert "Автопилот" in html_msg
    assert "1/1 (100%)" in html_msg
    assert "WLFI" in html_msg
    assert "H2:BTC" in html_msg
