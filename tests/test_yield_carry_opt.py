"""Tests for Spot+Perp ROE filter, CEXxDEX adaptive L2 clip sizing, and idle cash Tier-0 lending sweep."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_cross_dex_paper as crdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_spot_perp_arb as spa


def _flat_book(mid: float, depth_usd: float = 200_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    sz = depth_usd / max(mid, 1e-6)
    return [(mid * 0.9999, sz)], [(mid * 1.0001, sz)]


def _mkt(base: str, spot_token: str, funding_apr: float, *, max_lev: int = 20) -> dict[str, Any]:
    return {
        "base_symbol": base,
        "spot_pair": f"@{base}",
        "spot_token": spot_token,
        "quote_token": "USDC",
        "is_proxy_hedge": False,
        "spot_mid_px": 100.0,
        "spot_day_vol_usd": 20_000_000.0,
        "perp_mark_px": 100.05,
        "perp_oracle_px": 100.0,
        "funding_rate_h": funding_apr / 100.0 / spa.HOURS_PER_YEAR,
        "perp_day_vol_usd": 50_000_000.0,
        "perp_oi_usd": 20_000_000.0,
        "only_isolated": False,
        "max_leverage": max_lev,
    }


def test_spot_perp_roe_filter_blocks_low_roe_standard_and_floor_overflow(tmp_path: Path):
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        min_clean_streak=1,
        min_roe_excess_over_reserve_apr_pct=2.0,
        tier0_lending_apr_pct=5.79,
        default_hlp_apr_pct=11.2,
        enable_idle_hlp_sweep=False,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=2.5,
        require_7d_funding_stability=False,
        enforce_settlement_window=False,
    )
    t0 = 1_760_000_000_000
    # HYPE at 10.95% funding -> net_dep 7.30% + LST ~1.67% = ~8.97% < 11.2 + 2.0 (13.2%) -> skipped
    # BTC at 8.25% funding -> net_dep 5.50% <= 5.79 + 1.0 (6.79%) -> overflow bypass ALSO skipped
    # SOL at 24.0% funding -> net_dep 16.00% > 13.2% -> opened
    markets = [
        _mkt("HYPE", "HYPE", 10.95),
        _mkt("BTC", "UBTC", 8.25, max_lev=40),
        _mkt("SOL", "SOL", 24.0),
    ]
    res = spa.run_spot_perp_paper_tick(
        None,
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=markets,
        book_fetcher=lambda sym: _flat_book(100.0),
        hlp_summary=(11.2, 500_000_000.0),
        boros_rates={},
    )
    positions = res["state"]["positions"]
    assert "HYPE" not in positions
    assert "BTC" not in positions
    assert "SOL" in positions

    # Now raise BTC to 12.0% funding -> 8.0% ROE > 5.79 + 1.0 (6.79%) -> allowed via core overflow bypass!
    t1 = t0 + 4 * 3_600_000
    res2 = spa.run_spot_perp_paper_tick(
        None,
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t1,
        markets=[_mkt("BTC", "UBTC", 12.0, max_lev=40)],
        book_fetcher=lambda sym: _flat_book(100.0),
        hlp_summary=(11.2, 500_000_000.0),
        boros_rates={},
    )
    assert "BTC" in res2["state"]["positions"]


def test_cex_dex_adaptive_clip_sizing_steps_down_and_scales_margin(tmp_path: Path):
    def _q(dex: str, coin: str, raw: str, apr: float) -> cds.DexMarketQuote:
        return cds.DexMarketQuote(
            dex=dex,
            coin=coin,
            raw_symbol=raw,
            mark_px=100.0,
            funding_rate_h=apr / 100.0 / cds.HOURS_PER_YEAR,
            funding_apr_pct=apr,
            day_vol_usd=20_000_000.0,
            oi_usd=50_000_000.0,
            spread_bps=1.0,
        )

    # Book has $4,500 depth at tight spread (1 bps) and thin 2nd level (+50 bps)
    # So $8k and $6k (0.75x) fail max_l2_slip_bps=4.0, while $4k (0.50x) succeeds!
    def _thin_book(dex: str, sym: str, coin: str | None = None):
        bids = [(99.99, 45.0), (99.50, 200.0)]
        asks = [(100.01, 45.0), (100.50, 200.0)]
        return bids, asks

    hl_q = {"SOL": _q("hyperliquid", "SOL", "SOL", 125.0)}
    cex_q = {"okx": {"SOL": _q("okx", "SOL", "SOL-USDT-SWAP", 2.0)}, "bybit": {}, "binance": {}}
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        per_leg_leverage=2.0,
        min_persistence_ticks=1,
        max_l2_slip_bps=4.0,
        enable_adaptive_clip_sizing=True,
        min_adaptive_clip_usd=2_000.0,
    )
    t0 = 1_760_000_000_000
    res = cxdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=_thin_book,
    )
    pos = res["state"]["positions"]["SOL"]
    assert pos["leg_notional_usd"] == pytest.approx(4_000.0)
    assert pos["margin_locked_usd"] == pytest.approx(4_000.0)


def test_cex_dex_adaptive_switch_compares_dollar_carry_not_apr_alone(tmp_path: Path):
    import json
    def _q(dex: str, coin: str, raw: str, apr: float) -> cds.DexMarketQuote:
        return cds.DexMarketQuote(
            dex=dex,
            coin=coin,
            raw_symbol=raw,
            mark_px=100.0,
            funding_rate_h=apr / 100.0 / cds.HOURS_PER_YEAR,
            funding_apr_pct=apr,
            day_vol_usd=20_000_000.0,
            oi_usd=50_000_000.0,
            spread_bps=1.0,
        )

    # BTC book supports full $8k; SOL book only supports $2k (0.25x)
    def _books(dex: str, sym: str, coin: str | None = None):
        if "SOL" in sym or coin == "SOL":
            return ([(99.99, 20.0), (99.50, 200.0)], [(100.01, 20.0), (100.50, 200.0)])
        return ([(99.99, 500.0)], [(100.01, 500.0)])

    t0 = 1_760_000_000_000
    state_dir = tmp_path / "cex"
    state_dir.mkdir()
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 92_000.0,
                "last_tick_ms": t0,
                "positions": {
                    "BTC": {
                        "coin": "BTC",
                        "cex_venue": "okx",
                        "cex_raw_symbol": "BTC-USDT-SWAP",
                        "direction": "Short HL / Long okx",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 8_000.0,
                        "hl_notional_usd": 8_000.0,
                        "cex_notional_usd": 8_000.0,
                        "hl_margin_usd": 4_000.0,
                        "cex_margin_usd": 4_000.0,
                        "margin_locked_usd": 8_000.0,
                        "last_hl_px": 100.0,
                        "last_cex_px": 100.0,
                        "live_spread_apr_pct": 80.0,
                        "payback_achieved": True,
                        "hours_held": 30.0,
                    }
                },
                "spread_streaks": {},
                "ewma_apr_by_key": {},
                "closed_pairs_count": 0,
                "payback_achieved_count": 1,
            }
        ),
        encoding="utf-8",
    )
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        max_slots=1,
        slot_notional_usd=8_000.0,
        per_leg_leverage=2.0,
        min_persistence_ticks=1,
        max_l2_slip_bps=4.0,
        enable_adaptive_clip_sizing=True,
        min_adaptive_clip_usd=2_000.0,
        idle_cash_lending_apr_pct=5.5,
        switch_uplift_apr_pct=15.0,
        switch_max_payback_hours=24.0,
    )
    hl_q = {"BTC": _q("hyperliquid", "BTC", "BTC", 80.0), "SOL": _q("hyperliquid", "SOL", "SOL", 240.0)}
    cex_q = {
        "okx": {"BTC": _q("okx", "BTC", "BTC-USDT-SWAP", 0.0), "SOL": _q("okx", "SOL", "SOL-USDT-SWAP", 0.0)},
        "bybit": {},
        "binance": {},
    }
    res = cxdp.run_cex_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=_books,
    )
    # $2k * 240% + $6k * 5.5% = $5,130 < $8k * 80% = $6,400 -> BTC must NOT be displaced!
    assert "BTC" in res["state"]["positions"]
    assert "SOL" not in res["state"]["positions"]


@pytest.mark.parametrize("sleeve", ["cex_dex", "cross_dex", "hip3"])
def test_idle_cash_lending_sweep_no_double_accrual_and_nav_guard_rollback(tmp_path: Path, sleeve: str):
    t0 = 1_760_000_000_000
    t1 = t0 + 3_600_000  # +1h (exit_only)
    t2 = t0 + 4 * 3_600_000  # +4h (normal)
    apr = 5.5
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[]))) as client:
        if sleeve == "cex_dex":
            cfg = cxdp.CexDexPaperConfig(starting_capital_usd=100_000.0, idle_cash_lending_apr_pct=apr)
            run_fn = lambda ts, eo=False, c=cfg: cxdp.run_cex_dex_paper_tick(
                client,
                state_dir=tmp_path,
                cfg=c,
                now_ms=ts,
                hl_quotes={},
                cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}},
                exit_only=eo,
            )
            start_cap = 100_000.0
        elif sleeve == "cross_dex":
            cfg = crdp.CrossDexPaperConfig(starting_capital_usd=50_000.0, idle_cash_lending_apr_pct=apr)
            run_fn = lambda ts, eo=False, c=cfg: crdp.run_cross_dex_paper_tick(
                client,
                state_dir=tmp_path,
                cfg=c,
                now_ms=ts,
                hl_quotes={},
                lighter_quotes={},
                extended_quotes={},
                exit_only=eo,
            )
            start_cap = 50_000.0
        else:
            cfg = hp.Hip3PaperConfig(starting_capital_usd=50_000.0, idle_cash_lending_apr_pct=apr)
            run_fn = lambda ts, eo=False, c=cfg: hp.run_hip3_paper_tick(
                client, state_dir=tmp_path, cfg=c, now_ms=ts, markets=[], exit_only=eo
            )
            start_cap = 50_000.0

        r0 = run_fn(t0, False)
        assert r0["state"]["cum_idle_yield_usd"] == 0.0
        assert r0["state"]["last_idle_accrual_ms"] == t0

        r1 = run_fn(t1, True)
        expected_1h = start_cap * (apr / 100.0 / hip3.HOURS_PER_YEAR) * 1.0
        assert r1["state"]["cum_idle_yield_usd"] == pytest.approx(expected_1h, abs=1e-3)
        assert r1["state"]["last_idle_accrual_ms"] == t1
        assert r1["state"]["last_tick_ms"] == t0

        r2 = run_fn(t2, False)
        expected_3h = (start_cap + expected_1h) * (apr / 100.0 / hip3.HOURS_PER_YEAR) * 3.0
        assert r2["state"]["cum_idle_yield_usd"] == pytest.approx(expected_1h + expected_3h, abs=1e-2)
        assert r2["state"]["last_idle_accrual_ms"] == t2

        # NAV guard rollback test: absurdly low max_tick_nav_jump_pct triggers guard and rolls back idle yield
        t3 = t2 + 10 * 3_600_000
        if sleeve == "cex_dex":
            cfg_guard = cxdp.CexDexPaperConfig(
                starting_capital_usd=100_000.0, idle_cash_lending_apr_pct=apr, max_tick_nav_jump_pct=0.0001
            )
        elif sleeve == "cross_dex":
            cfg_guard = crdp.CrossDexPaperConfig(
                starting_capital_usd=50_000.0, idle_cash_lending_apr_pct=apr, max_tick_nav_jump_pct=0.0001
            )
        else:
            cfg_guard = hp.Hip3PaperConfig(
                starting_capital_usd=50_000.0, idle_cash_lending_apr_pct=apr, max_tick_nav_jump_pct=0.0001
            )
        r3 = run_fn(t3, False, cfg_guard)
        assert r3["state"]["nav_guard_triggered"] is True
        assert r3["state"]["cum_idle_yield_usd"] == pytest.approx(r2["state"]["cum_idle_yield_usd"], abs=1e-4)
        assert r3["state"]["last_idle_accrual_ms"] == t2
