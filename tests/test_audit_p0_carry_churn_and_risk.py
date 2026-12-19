from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cex_p
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_spot_perp_arb as spa


def _flat_book(mid: float, spread_bps: float = 2.0, size_usd: float = 500_000.0):
    half = mid * (spread_bps / 2.0) * 1e-4
    qty = size_usd / max(mid, 1e-9)
    return [(mid - half, qty)], [(mid + half, qty)]


def _q(dex: str, coin: str, px: float, apr: float, vol: float = 10_000_000.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=coin,
        mark_px=px,
        oracle_px=px,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=5_000_000.0,
        spread_bps=1.0,
    )


def test_spot_perp_proxy_discount_liq_floor_deleverage_upside_squeeze_and_timing(tmp_path: Path):
    # 1. Settlement window helper: :00..:10 is False, :11..:59 is True
    assert spa.is_good_settlement_entry_window(datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)) is False
    assert spa.is_good_settlement_entry_window(datetime(2026, 12, 1, 12, 10, tzinfo=timezone.utc)) is False
    assert spa.is_good_settlement_entry_window(datetime(2026, 12, 1, 12, 11, tzinfo=timezone.utc)) is True
    assert spa.is_good_settlement_entry_window(datetime(2026, 12, 1, 12, 50, tzinfo=timezone.utc)) is True

    # 2. Proxy discount & allow_proxy_hedges=False
    zec_px = 50.0
    paxg_px = 3600.0

    def make_markets(z_px: float, apr: float = 20.0) -> list[dict[str, Any]]:
        return [
            {
                "base_symbol": "ZEC",
                "spot_pair": "@200",
                "spot_token": "ZEC",
                "quote_token": "USDC",
                "is_proxy_hedge": False,
                "spot_mid_px": z_px,
                "spot_day_vol_usd": 5_000_000.0,
                "perp_mark_px": z_px,
                "perp_oracle_px": z_px,
                "funding_rate_h": apr / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 10_000_000.0,
                "perp_oi_usd": 5_000_000.0,
                "only_isolated": False,
                "max_leverage": 10,
            },
            {
                "base_symbol": "PAXG",
                "spot_pair": "@182",
                "spot_token": "XAUT0",
                "quote_token": "USDC",
                "is_proxy_hedge": True,
                "spot_mid_px": paxg_px,
                "spot_day_vol_usd": 2_000_000.0,
                "perp_mark_px": paxg_px,
                "perp_oracle_px": paxg_px,
                "funding_rate_h": 14.0 / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 5_000_000.0,
                "perp_oi_usd": 3_000_000.0,
                "only_isolated": False,
                "max_leverage": 10,
            },
        ]

    state_px = {"zec": zec_px}

    def fake_book(coin_key: str):
        if coin_key in ("@200", "ZEC"):
            return _flat_book(state_px["zec"], spread_bps=1.0)
        return _flat_book(paxg_px, spread_bps=1.0)

    # Scan with proxy enabled vs disabled
    scan_proxy_on = spa.scan_spot_perp_opportunities(
        cfg=spa.SpotPerpPaperConfig(allow_proxy_hedges=True, proxy_apr_discount_pct=5.0),
        fetch_l2=False,
        markets=make_markets(zec_px),
        hlp_summary=(10.0, 100e6),
    )
    paxg_opp = next(o for o in scan_proxy_on.opportunities if o.base_symbol == "PAXG")
    # 14% - 5% discount = 9% * (2/3) = 6.0% net_deposit_apr_pct
    assert paxg_opp.net_deposit_apr_pct == pytest.approx(6.0, abs=0.05)

    scan_proxy_off = spa.scan_spot_perp_opportunities(
        cfg=spa.SpotPerpPaperConfig(allow_proxy_hedges=False),
        fetch_l2=False,
        markets=make_markets(zec_px),
        hlp_summary=(10.0, 100e6),
    )
    paxg_off = next(o for o in scan_proxy_off.opportunities if o.base_symbol == "PAXG")
    assert paxg_off.eligible is False
    assert "proxy_disabled" in paxg_off.reject_reason

    # 3. Settlement window deferral (:05 UTC) & exit_only=True
    t_bad_min = int(datetime(2026, 12, 1, 12, 5, tzinfo=timezone.utc).timestamp() * 1000)
    cfg_win = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        allow_proxy_hedges=False,
        enforce_settlement_window=True,
    )
    r_defer = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "win",
        cfg=cfg_win,
        now_ms=t_bad_min,
        markets=make_markets(zec_px),
        book_fetcher=fake_book,
        hlp_summary=(10.0, 100e6),
    )
    assert r_defer["state"]["positions"] == {}

    # exit_only=True blocks opens even in good window
    t_good_min = int(datetime(2026, 12, 1, 16, 50, tzinfo=timezone.utc).timestamp() * 1000)
    r_exit_only = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "win",
        cfg=cfg_win,
        now_ms=t_good_min,
        markets=make_markets(zec_px),
        book_fetcher=fake_book,
        hlp_summary=(10.0, 100e6),
        exit_only=True,
    )
    assert r_exit_only["state"]["positions"] == {}

    # 4. Upside squeeze caps leverage to 1.25x & enforces >= 50% liq distance
    cfg_sq = spa.SpotPerpPaperConfig(
        starting_capital_usd=30_000.0,
        slot_equity_usd=20_000.0,
        hlp_reserve_share=0.0,
        min_cash_buffer_share=0.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        allow_proxy_hedges=False,
        min_liq_distance_pct=40.0,
        max_tick_nav_jump_pct=25.0,
    )
    r_open = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sq",
        cfg=cfg_sq,
        now_ms=t_good_min,
        markets=make_markets(zec_px),
        book_fetcher=fake_book,
        hlp_summary=(10.0, 100e6),
        liq_signals={"ZEC": {"regime": "upside_squeeze"}},
    )
    pos_zec = r_open["state"]["positions"]["ZEC"]
    assert pos_zec["effective_perp_leverage"] <= 1.30
    assert pos_zec["perp_liq_distance_pct"] >= 50.0

    # Rally ZEC +30% -> liq distance drops below 50%, triggers MARGIN_TOPUP / DELEVERAGE to restore >= 50%
    state_px["zec"] = zec_px * 1.30
    r_rally = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sq",
        cfg=cfg_sq,
        now_ms=t_good_min + 4 * 3_600_000,
        markets=make_markets(state_px["zec"]),
        book_fetcher=fake_book,
        hlp_summary=(10.0, 100e6),
        liq_signals={"ZEC": {"regime": "upside_squeeze"}},
    )
    assert r_rally["state"]["positions"]["ZEC"]["perp_liq_distance_pct"] >= 49.9
    assert any(t["action"] in ("MARGIN_TOPUP", "DELEVERAGE") for t in r_rally["trades_this_tick"])


def test_cross_dex_scanner_honest_breakeven_no_basis_credit_and_thin_book():
    hl_q = {"BTC": _q("hyperliquid", "BTC", 60000.0, 25.0), "THIN": _q("hyperliquid", "THIN", 10.0, 40.0)}
    lt_q = {"BTC": _q("lighter", "BTC", 59900.0, 0.0), "THIN": _q("lighter", "THIN", 10.0, 0.0)}
    df = cds.scan_cross_dex_opportunities(hl_q, lt_q, min_day_vol_usd=500_000.0)

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.read().decode("utf-8", errors="ignore")
        if "THIN" in body:
            # Insufficient depth for $10k clip
            return httpx.Response(200, json={"levels": [[{"px": "10.0", "sz": "10"}], [{"px": "10.1", "sz": "10"}]]})
        if "hyperliquid" in str(req.url):
            return httpx.Response(200, json={"levels": [[{"px": "60000", "sz": "5"}], [{"px": "60006", "sz": "5"}]]})
        return httpx.Response(200, json={"bids": [{"price": "59900", "remaining_base_amount": "5"}], "asks": [{"price": "59906", "remaining_base_amount": "5"}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        enriched = cds.enrich_opportunities_with_l2_depth(client, df, top_n=5)
    btc_row = enriched[enriched["coin"] == "BTC"].iloc[0]
    thin_row = enriched[enriched["coin"] == "THIN"].iloc[0]
    assert btc_row["funding_only_be_10k_h"] > 0.0
    assert btc_row["breakeven_hours"] >= btc_row["depth_be_10k_h"]
    assert btc_row["breakeven_hours"] >= btc_row["funding_only_be_10k_h"]
    assert thin_row["breakeven_hours"] == float("inf")


def test_cross_dex_ewma_hysteresis_negative_exit_and_opportunity_switch(tmp_path: Path):
    def fake_book(_dex: str, _sym: str):
        return ([(100.0, 500.0)], [(100.01, 500.0)])

    t0 = 1_796_000_000_000
    cfg = cdp.CrossDexPaperConfig(
        max_slots=1,
        entry_apr_pct=35.0,
        exit_apr_pct=-5.0,
        hard_flip_apr_pct=-15.0,
        min_negative_exit_ticks=2,
        exit_confirm_ticks=2,
        min_persistence_ticks=2,
        max_breakeven_hours=48.0,
        min_hold_hours_before_soft_exit=0.0,
        require_cost_or_ewma_for_soft_exit=False,
        ewma_alpha=0.35,
    )
    with httpx.Client() as client:
        # Tick 1: SOL at 50% APR -> EWMA=50%, streak=1
        r1 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd",
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -50.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        assert r1["state"]["positions"] == {}

        # Tick 2 (+4h): SOL still 50% APR -> opens
        r2 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd",
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -50.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        assert "SOL" in r2["state"]["positions"]

        # Tick 3 (+8h): SOL dips to +2% APR (positive!) -> MUST NOT EXIT
        r3 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd",
            cfg=cfg,
            now_ms=t0 + 8 * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -2.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        assert "SOL" in r3["state"]["positions"]

        # Tick 4 (+12h): SOL flips to -6% APR (1st negative tick < -5%) -> MUST NOT EXIT yet (needs 2 ticks)
        r4 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd",
            cfg=cfg,
            now_ms=t0 + 12 * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, +6.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        assert "SOL" in r4["state"]["positions"]

        # Tick 5 (+16h): SOL stays -6% APR (2nd negative tick) -> EXITS!
        r5 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd",
            cfg=cfg,
            now_ms=t0 + 16 * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, +6.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        assert r5["state"]["positions"] == {}

    # Opportunity switch test: max_slots=1, SOL paid back at 10% APR, ETH at 80% APR -> switches!
    with httpx.Client() as client:
        sw_dir = tmp_path / "sw"
        sw_cfg = cdp.CrossDexPaperConfig(
            max_slots=1,
            entry_apr_pct=35.0,
            exit_apr_pct=-5.0,
            min_persistence_ticks=1,
            max_breakeven_hours=48.0,
            switch_uplift_apr_pct=25.0,
            switch_max_payback_hours=24.0,
        )
        cdp.run_cross_dex_paper_tick(
            client,
            state_dir=sw_dir,
            cfg=sw_cfg,
            now_ms=t0,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -50.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        # Hold 30h at 50% APR so payback_achieved becomes True, then SOL decays to 10% while ETH is 80%
        cdp.run_cross_dex_paper_tick(
            client,
            state_dir=sw_dir,
            cfg=sw_cfg,
            now_ms=t0 + 24 * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -50.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=fake_book,
        )
        r_sw = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=sw_dir,
            cfg=sw_cfg,
            now_ms=t0 + 28 * 3_600_000,
            hl_quotes={
                "SOL": _q("hyperliquid", "SOL", 100.0, -10.0),
                "ETH": _q("hyperliquid", "ETH", 100.0, -90.0),
            },
            lighter_quotes={
                "SOL": _q("lighter", "SOL", 100.0, 0.0),
                "ETH": _q("lighter", "ETH", 100.0, 0.0),
            },
            extended_quotes={},
            book_fetcher=fake_book,
        )
        assert "ETH" in r_sw["state"]["positions"]
        assert "SOL" not in r_sw["state"]["positions"]
        assert any("opportunity_switch" in t["reason"] for t in r_sw["trades"])


def test_cex_dex_8h_settlement_clock_and_exit_only(tmp_path: Path):
    # 04:00 UTC -> 4.0h to 08:00 UTC (> 3.5h -> block open)
    t_far = int(datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # 01:00 UTC -> 7.0h to 08:00 UTC (> 6.5h -> block)
    t_far = int(datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert cex_p.hours_to_next_cex_settlement(t_far) == pytest.approx(7.0, abs=0.01)

    # 05:00 UTC -> 3.0h to 08:00 UTC (<= 3.5h -> allow open)
    t_ok = int(datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert cex_p.hours_to_next_cex_settlement(t_ok) == pytest.approx(3.0, abs=0.01)

    # 07:00 UTC -> 1.0h to 08:00 UTC (<= 1.5h -> defer soft exit)
    t_close = int(datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert cex_p.hours_to_next_cex_settlement(t_close) == pytest.approx(1.0, abs=0.01)

    def fake_book(_v: str, _sym: str, _coin: str | None = None):
        return ([(100.0, 500.0)], [(100.01, 500.0)])

    cfg = cex_p.CexDexPaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-5.0,
        min_persistence_ticks=1,
        max_payback_hours=96.0,
        enforce_cex_settlement_clock=True,
    )
    r_far = cex_p.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cex",
        cfg=cfg,
        now_ms=t_far,
        hl_quotes={"BTC": _q("hyperliquid", "BTC", 100.0, 85.0)},
        cex_quotes_by_venue={"okx": {"BTC": _q("okx", "BTC", 100.0, 0.0)}},
        book_fetcher=fake_book,
    )
    assert r_far["state"]["positions"] == {}

    # exit_only=True in good window still blocks new opens
    r_eo = cex_p.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cex",
        cfg=cfg,
        now_ms=t_ok,
        hl_quotes={"BTC": _q("hyperliquid", "BTC", 100.0, 85.0)},
        cex_quotes_by_venue={"okx": {"BTC": _q("okx", "BTC", 100.0, 0.0)}},
        book_fetcher=fake_book,
        exit_only=True,
    )
    assert r_eo["state"]["positions"] == {}

    # Normal open in good window (<= 3.5h before 08:00 UTC)
    r_open = cex_p.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cex",
        cfg=cfg,
        now_ms=t_ok + 3_600_000,
        hl_quotes={"BTC": _q("hyperliquid", "BTC", 100.0, 85.0)},
        cex_quotes_by_venue={"okx": {"BTC": _q("okx", "BTC", 100.0, 0.0)}},
        book_fetcher=fake_book,
    )
    assert "BTC" in r_open["state"]["positions"]


def test_hip3_exit_only_respects_no_new_entries(tmp_path: Path):
    def _hm(dex: str, base: str, apr: float) -> hip3.Hip3BuilderMarket:
        return hip3.Hip3BuilderMarket(
            dex=dex,
            dex_full_name=dex,
            full_symbol=f"{dex}:{base}",
            base_symbol=base,
            mark_px=100.0,
            oracle_px=100.0,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=apr / (hip3.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=apr,
            day_vol_usd=5_000_000.0,
            oi_usd=5_000_000.0,
            max_leverage=10,
            only_isolated=False,
            growth_mode=False,
        )

    t0 = 1_796_100_000_000
    r = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3",
        cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, max_payback_hours=48.0),
        now_ms=t0,
        markets=[_hm("xyz", "NVDA", 50.0), _hm("io", "NVDA", 0.0)],
        book_fetcher=lambda _s: _flat_book(100.0, 1.0),
        exit_only=True,
    )
    assert r["state"]["positions"] == {}
