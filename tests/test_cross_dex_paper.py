from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cross_dex_paper as cdp


def _dex_q(
    dex: str,
    coin: str,
    px: float,
    apr: float,
    *,
    vol: float = 20_000_000.0,
    oi: float = 10_000_000.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=coin,
        mark_px=px,
        oracle_px=px,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=oi,
        spread_bps=1.0,
    )


def test_cross_dex_open_trades_never_record_nan_limit_prices_in_parquet(tmp_path: Path) -> None:
    """Maker-first legging on either HL or counterparty DEX must never write NaN limit prices to trades.parquet."""
    t0 = 1_796_600_000_000

    # 1) Thin Lighter book + deep HL book -> maker_first_leg == "lighter" (reproduces live OPEN kPEPE@lighter)
    def _book_thin_lt(venue: str, _sym: str, _coin: str = ""):
        if venue == "hyperliquid":
            return [(0.003810, 5_000_000.0)], [(0.003812, 5_000_000.0)]
        # Thin BBO ($500) forces Lighter maker-first legging + HL market hedge
        return [(0.003811, 130_000.0), (0.003700, 5_000_000.0)], [(0.003813, 130_000.0), (0.003920, 5_000_000.0)]

    cfg = cdp.CrossDexPaperConfig(
        slot_notional_usd=5_000.0,
        child_clip_usd=1_750.0,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        use_other_maker_alo=True,
        enable_maker_first_legging=True,
        max_l2_slip_bps=5.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enable_extended=False,
    )

    dir_lt = tmp_path / "maker_first_lt"
    with httpx.Client() as client:
        r_lt = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=dir_lt,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"kPEPE": _dex_q("hyperliquid", "kPEPE", 0.003811, -94.2)},
            lighter_quotes={"kPEPE": _dex_q("lighter", "kPEPE", 0.003812, 0.0)},
            extended_quotes={},
            book_fetcher=_book_thin_lt,
        )
    assert "kPEPE" in r_lt["state"]["positions"]
    assert r_lt["state"]["positions"]["kPEPE"]["maker_first_leg"] == "lighter"
    df_lt = pd.read_parquet(dir_lt / "trades.parquet")
    open_lt = df_lt[df_lt["action"] == "OPEN"].iloc[0]
    assert pd.notna(open_lt["limit_px"]) and float(open_lt["limit_px"]) > 0.0
    assert pd.notna(open_lt["entry_hl_limit_px"]) and float(open_lt["entry_hl_limit_px"]) == pytest.approx(0.003811)
    assert pd.notna(open_lt["entry_other_limit_px"]) and float(open_lt["entry_other_limit_px"]) > 0.0
    assert float(open_lt["limit_px"]) == pytest.approx(float(open_lt["entry_other_limit_px"]))

    # 2) Thin HL book + deep Lighter book -> maker_first_leg == "hyperliquid" (reproduces live OPEN STRK@lighter)
    def _book_thin_hl(venue: str, _sym: str, _coin: str = ""):
        if venue == "lighter":
            return [(0.05557, 500_000.0)], [(0.05560, 500_000.0)]
        return [(0.05557, 8_000.0), (0.05400, 500_000.0)], [(0.05560, 8_000.0), (0.05700, 500_000.0)]

    dir_hl = tmp_path / "maker_first_hl"
    with httpx.Client() as client:
        r_hl = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=dir_hl,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"STRK": _dex_q("hyperliquid", "STRK", 0.055585, 75.38)},
            lighter_quotes={"STRK": _dex_q("lighter", "STRK", 0.055585, 0.0)},
            extended_quotes={},
            book_fetcher=_book_thin_hl,
        )
    assert "STRK" in r_hl["state"]["positions"]
    assert r_hl["state"]["positions"]["STRK"]["maker_first_leg"] == "hyperliquid"
    df_hl = pd.read_parquet(dir_hl / "trades.parquet")
    open_hl = df_hl[df_hl["action"] == "OPEN"].iloc[0]
    assert pd.notna(open_hl["limit_px"]) and float(open_hl["limit_px"]) > 0.0
    assert pd.notna(open_hl["entry_hl_limit_px"]) and float(open_hl["entry_hl_limit_px"]) > 0.0
    assert pd.notna(open_hl["entry_other_limit_px"]) and float(open_hl["entry_other_limit_px"]) == pytest.approx(0.055585)
    assert float(open_hl["limit_px"]) == pytest.approx(float(open_hl["entry_hl_limit_px"]))


def test_cross_dex_sustained_negative_spread_exit_closes_bleeding_position_under_two_tier_hysteresis(
    tmp_path: Path,
) -> None:
    """Live WLD@aster regression: -11.6% APR with collapsed EWMA must close cleanly instead of bleeding for 24h."""

    def _deep_book(_venue: str, _sym: str, _coin: str = ""):
        return [(0.20609, 500_000.0)], [(0.20611, 500_000.0)]

    t0 = 1_796_608_000_000
    # Matches production run_hl_cross_dex_paper_tick.py settings (two-tier hysteresis + 24h soft hold + -25% hard flip)
    cfg = cdp.CrossDexPaperConfig(
        slot_notional_usd=5_000.0,
        per_leg_leverage=2.0,
        entry_apr_pct=22.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        hard_flip_confirm_ticks=3,
        ewma_exit_apr_pct=-3.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_hold_hours_before_soft_exit=24.0,
        min_payback_hold_mult=1.5,
        payback_bleed_exit_cost_ratio=1.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=1.0,
        use_ewma_entry_gate=False,
        enable_aster=True,
        enable_extended=False,
    )

    state_dir = tmp_path / "wld_aster"
    with httpx.Client() as client:
        r_open = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"WLD": _dex_q("hyperliquid", "WLD", 0.2061, 57.7)},
            lighter_quotes={},
            extended_quotes={},
            aster_quotes={"WLD": _dex_q("aster", "WLD", 0.2061, 0.0)},
            book_fetcher=_deep_book,
        )
        assert "WLD" in r_open["state"]["positions"]

        # Feed sustained -11.6% APR spaced by 2h: must NOT close on tick 1 (EWMA still positive),
        # and MUST close cleanly well before 24h once EWMA collapses <= 0 and streak reaches 2.
        closed_res = None
        for step in range(1, 8):
            res = cdp.run_cross_dex_paper_tick(
                client,
                state_dir=state_dir,
                cfg=cfg,
                now_ms=t0 + step * 2 * 3_600_000,
                hl_quotes={"WLD": _dex_q("hyperliquid", "WLD", 0.2061, -11.6)},
                lighter_quotes={},
                extended_quotes={},
                aster_quotes={"WLD": _dex_q("aster", "WLD", 0.2061, 0.0)},
                book_fetcher=_deep_book,
            )
            if step == 1:
                # Tick 1 (+2h): EWMA still > 0 -> no premature churn
                assert "WLD" in res["state"]["positions"]
            if "WLD" not in res["state"]["positions"]:
                closed_res = res
                break

    assert closed_res is not None, "Position stayed trapped bleeding -11.6% APR past 14h!"
    close_trades = [t for t in closed_res["trades"] if t["action"] == "CLOSE"]
    assert len(close_trades) == 1
    assert str(close_trades[0]["exit_reason"]).startswith("sustained_neg_spread(")
    assert float(close_trades[0]["hours_held"]) < 16.0
