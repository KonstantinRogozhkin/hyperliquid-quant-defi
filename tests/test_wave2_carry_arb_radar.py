"""Wave 1-3 regression tests for Carry Sleeves, Live Arb Radar, Arb History & Venue Scanners.

Covers:
- H2: Per-event settlement cadence in ``hl_live_arb_history._expand_events_to_hourly_rates``
  (mixed 1h+4h, 1h+8h, outage gaps > 24h; no 4x-8x APR spikes or missing funding_hours).
- H8: Default cron jitter tolerance in ``persistence_clock`` (59m 50.4s advances 1->2 on 1h spacing;
  rapid reruns stay blocked; explicit ``jitter_tolerance_sec=0.0`` keeps strict boundary).
- Opportunity #2: Streak-relaxed breakeven/payback cap (up to 36h for streak>=2 while keeping 24h for
  streak<2) and underwater slot rotation in ``hl_cross_dex_paper`` and ``hl_cex_dex_paper``.
- H10: Structured gate rejection reasons (no generic ``reason="other"``) across carry engines +
  ``direction`` / ``short_hl`` on ``hl_cex_dex_paper`` CLOSE rows unlocking ``hl_counterfactual``.
- H9: ``LiveDeskService`` pool/httpx sizing (>=20 workers / >=64 conns), late-completing venue
  ``done_callback`` caching, single fan-out reuse across ``include_cross_venue`` toggle, and
  tightened per-venue timeout budgets on MEXC / GRVT / Aster / Binance.
- M8 & Opportunity #8: ``oi_missing`` / ``open_interest_usd`` distinction on Binance & Aster,
  symmetric ``min_day_vol_usd`` & ``min_oi_usd`` filtering across cross-venue legs, cross-venue
  ``v1:v2`` L2 depth simulation in ``LiveDeskService.get_live_arb_depth``, and TTL review metadata
  in ``config/instruments.yaml``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_counterfactual as cf
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_live_arb_history as arb_hist
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import live_desk as ld
from hl_quant import persistence_clock as pc
from hl_quant.common.config_loader import load_instruments_config

HOUR_MS = 3_600_000


def _q(
    venue: str,
    coin: str,
    raw_symbol: str,
    mark_px: float,
    funding_apr_pct: float,
    *,
    interval_h: float = 1.0,
    day_vol_usd: float = 25_000_000.0,
    oi_usd: float = 15_000_000.0,
    spread_bps: float | None = 1.0,
    oi_missing: bool = False,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=raw_symbol,
        mark_px=mark_px,
        funding_rate_h=funding_apr_pct / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        spread_bps=spread_bps,
        oracle_px=mark_px,
        funding_interval_h=interval_h,
        oi_missing=oi_missing,
    )


def _book(mid: float, *, spread_bps: float = 1.0, depth_usd: float = 250_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = (spread_bps / 2.0) / 1e4
    bid = mid * (1.0 - half)
    ask = mid * (1.0 + half)
    return [(bid, depth_usd / bid)], [(ask, depth_usd / ask)]


# --------------------------------------------------------------------------- H2: Per-event cadence in arb history


def test_h2_mixed_1h_and_4h_coupons_preserve_full_funding_hours_without_4x_spike() -> None:
    """Mixed 1h + 4h coupon series produces ~168-169 continuous hours and zero 4x APR blowup."""
    base = (1_796_000_000_000 // HOUR_MS) * HOUR_MS
    start_ms = base
    end_ms = base + 168 * HOUR_MS
    # True hourly rate = 0.0001 / h (87.6% APR) across the entire 7-day window.
    # Days 1-3 (72h): 4h coupons of 0.0004 each; Days 4-7 (96h): 1h coupons of 0.0001 each.
    events: list[tuple[int, float]] = []
    t = start_ms
    events.append((t, 0.0004))  # t == start_ms
    for _ in range(18):  # 72h of 4h coupons
        t += 4 * HOUR_MS
        events.append((t, 0.0004))
    for _ in range(96):  # 96h of 1h coupons (majority of gaps are 1h!)
        t += HOUR_MS
        events.append((t, 0.0001))

    hourly = arb_hist._expand_events_to_hourly_rates(
        events,
        start_ms=start_ms,
        end_ms=end_ms,
        is_hourly_rate=False,
        interval_h_hint=1.0,
    )
    assert 168 <= len(hourly) <= 169
    # Every single hour must stay at 0.0001/h (never 0.0004/h 4x blowup)
    assert all(abs(rate - 0.0001) < 1e-12 for rate in hourly.values())

    # End-to-end build_live_arb_history_payload check on 24h & 7d realized APR
    hl_rates = {start_ms + h * HOUR_MS: 0.0 for h in range(169)}
    payload = arb_hist.build_live_arb_history_payload(
        coin="MEME",
        venue_key="okx",
        leg_a_venue="hyperliquid",
        leg_a_label="HL",
        leg_a_quote=_q("hyperliquid", "MEME", "MEME", 0.01, 0.0, interval_h=1.0),
        leg_b_venue="okx",
        leg_b_label="OKX",
        leg_b_quote=_q("okx", "MEME", "MEME-USDT-SWAP", 0.01, 87.6, interval_h=1.0),
        short_a=False,
        now_ms=end_ms,
        fetch_closes=lambda _v, _s, _a, _b: {},
        fetch_funding=lambda v, _s, _a, _b, _h: hl_rates if v == "hyperliquid" else hourly,
    )
    assert 168 <= payload["stats"]["funding_hours"] <= 169
    assert payload["stats"]["realized_net_apr_24h_pct"] == pytest.approx(87.6, abs=0.2)
    assert payload["stats"]["realized_net_apr_7d_pct"] == pytest.approx(87.6, abs=0.2)


def test_h2_mixed_1h_and_8h_coupons_and_outage_gap_no_8x_spike() -> None:
    """Mixed 1h + 8h series (both directions) and >24h outage gaps avoid 8x blowups and fake fill."""
    base = (1_796_000_000_000 // HOUR_MS) * HOUR_MS
    end_ms = base + 168 * HOUR_MS

    # 1. 120h of 1h coupons (-0.0002/h) followed by 48h of 8h coupons (-0.0016 per 8h)
    events_1_to_8: list[tuple[int, float]] = [(base, -0.0002)]
    t = base
    for _ in range(120):
        t += HOUR_MS
        events_1_to_8.append((t, -0.0002))
    for _ in range(6):
        t += 8 * HOUR_MS
        events_1_to_8.append((t, -0.0016))

    hourly_1_8 = arb_hist._expand_events_to_hourly_rates(
        events_1_to_8,
        start_ms=base,
        end_ms=end_ms,
        is_hourly_rate=False,
        interval_h_hint=8.0,
    )
    assert 168 <= len(hourly_1_8) <= 169
    assert all(abs(r - (-0.0002)) < 1e-12 for r in hourly_1_8.values())

    # 2. Outage gap of 36h in a 4h coupon series must NOT divide post-outage coupon by 24h
    # nor fabricate 24 outage hours.
    outage_events = [
        (base + 4 * HOUR_MS, 0.0004),
        (base + 8 * HOUR_MS, 0.0004),
        # 36h outage -> next event at base + 44h, then regular 4h cadence
        (base + 44 * HOUR_MS, 0.0004),
        (base + 48 * HOUR_MS, 0.0004),
        (base + 52 * HOUR_MS, 0.0004),
    ]
    hourly_out = arb_hist._expand_events_to_hourly_rates(
        outage_events,
        start_ms=base,
        end_ms=base + 52 * HOUR_MS,
        is_hourly_rate=False,
        interval_h_hint=4.0,
    )
    # Post-outage coupon at base+44h uses 4h cadence (0.0001/h), NOT 0.0004/24
    assert hourly_out[base + 44 * HOUR_MS] == pytest.approx(0.0001)
    assert (base + 20 * HOUR_MS) not in hourly_out  # Outage middle stays honestly absent


# --------------------------------------------------------------------------- H8: Persistence clock jitter tolerance


def test_h8_persistence_clock_cron_jitter_tolerance_and_strict_override() -> None:
    """9.6s cron jitter (59m 50.4s < 60m) advances 1->2 on 1h spacing while rapid reruns stay blocked."""
    t0 = 1_796_000_000_000
    s1 = pc.advance_streak(None, qualifies=True, now_ms=t0, min_spacing_hours=1.0)
    assert s1["n"] == 1

    # Rapid manual rerun (+20m) MUST NOT advance
    s_rapid = pc.advance_streak(s1, qualifies=True, now_ms=t0 + 20 * 60_000, min_spacing_hours=1.0)
    assert s_rapid["n"] == 1

    # 59m 50.4s (9.6s early cron jitter) MUST advance 1 -> 2
    s2 = pc.advance_streak(s1, qualifies=True, now_ms=t0 + 3_590_400, min_spacing_hours=1.0)
    assert s2["n"] == 2

    # Same via update_streak_map
    m1 = pc.update_streak_map({}, ["ETH@okx:short_hl"], now_ms=t0, min_spacing_hours=1.0)
    m2 = pc.update_streak_map(m1, ["ETH@okx:short_hl"], now_ms=t0 + 3_590_400, min_spacing_hours=1.0)
    assert pc.streak_count(m2["ETH@okx:short_hl"]) == 2

    # Explicit jitter_tolerance_sec=0.0 restores strict exact-boundary check
    s_strict_early = pc.advance_streak(
        s1, qualifies=True, now_ms=t0 + 3_590_400, min_spacing_hours=1.0, jitter_tolerance_sec=0.0
    )
    assert s_strict_early["n"] == 1
    s_strict_exact = pc.advance_streak(
        s1, qualifies=True, now_ms=t0 + 3_600_000, min_spacing_hours=1.0, jitter_tolerance_sec=0.0
    )
    assert s_strict_exact["n"] == 2


# --------------------------------------------------------------------------- Opportunity #2: Streak-relaxed breakeven & underwater rotation


def test_opp2_cross_dex_streak_relaxed_breakeven_allows_28h_at_streak2_but_blocks_streak1(tmp_path: Path) -> None:
    """Cross-DEX preserves 24h breakeven bar at streak=1 but relaxes up to 36h at streak>=2."""
    t0 = 1_796_100_000_000
    # Extended maker RT = 2*(1.5 + 2.0) + 1.5 = 8.5 bps + 1.0 bps adverse exec basis = 9.5 bps.
    # Spread = 30.0% APR -> 0.3425 bps/h -> BE = 27.7h (> 24h, <= 36h).
    hl_q = {"ETH": _q("hyperliquid", "ETH", "ETH", 2500.0, 35.0)}
    ext_q = {"ETH": _q("extended", "ETH", "ETH-USD", 2500.0, 5.0)}
    bf = lambda _d, _s: _book(2500.0, spread_bps=1.0)  # noqa: E731

    # 1. streak=1 (min_persistence_ticks=1): tighter 24h bar blocks 27.7h breakeven
    cfg_s1 = xdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        enable_basis_carry_combo=False,
        enable_extended=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        min_half_life_to_breakeven_ratio=0.0,
    )
    r1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "xd_s1",
        cfg=cfg_s1,
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes={},
        extended_quotes=ext_q,
        book_fetcher=bf,
    )
    assert "ETH" not in r1["state"]["positions"]
    assert r1["gated_stats"]["skipped_breakeven"] == 1

    # 2. streak=2 (confirmed persistence): relaxes breakeven cap up to 36h -> opens ETH!
    cfg_s2 = xdp.CrossDexPaperConfig(
        min_persistence_ticks=2,
        min_streak_spacing_hours=1.0,
        enable_basis_carry_combo=False,
        enable_extended=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        min_half_life_to_breakeven_ratio=0.0,
    )
    for idx in range(2):
        r2 = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path / "xd_s2",
            cfg=cfg_s2,
            now_ms=t0 + idx * HOUR_MS,
            hl_quotes=hl_q,
            lighter_quotes={},
            extended_quotes=ext_q,
            book_fetcher=bf,
        )
    assert "ETH" in r2["state"]["positions"]
    assert 24.0 < r2["state"]["positions"]["ETH"]["entry_breakeven_hours"] <= 36.0


def test_opp2_cex_dex_streak_relaxed_payback_allows_28h_at_streak2_but_blocks_streak1(tmp_path: Path) -> None:
    """CEXxDEX preserves 24h payback bar at streak=1 but relaxes up to 36h at streak>=2."""
    t0 = 1_796_100_000_000
    # Dual ALO maker: one_way = 1.5 + 2.0 + 1.0 = 4.5 bps -> RT = 9.0 bps (+ 1.0 bps adverse basis = 10.0 bps).
    # Discount 0.35 -> eff spread = 0.65 * 48% = 31.2% -> 0.356 bps/h -> payback = ~28.1h (> 24h, <= 36h).
    hl_q = {"ETH": _q("hyperliquid", "ETH", "ETH", 2500.0, 50.0)}
    cex_q = {"okx": {"ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 2500.0, 2.0, interval_h=8.0)}}
    bf = lambda _v, _s, _c="": _book(2500.0, spread_bps=1.0)  # noqa: E731

    cfg_s1 = cxd.CexDexPaperConfig(
        enabled_cex_venues=("okx",),
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        use_passive_alo=True,
        min_half_life_to_breakeven_ratio=0.0,
    )
    r1 = cxd.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cxd_s1",
        cfg=cfg_s1,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=bf,
    )
    assert "ETH" not in r1["state"]["positions"]
    assert any(r.get("reason") == "payback_gate" for r in r1["state"]["recent_gate_rejections"])

    cfg_s2 = cxd.CexDexPaperConfig(
        enabled_cex_venues=("okx",),
        min_persistence_ticks=2,
        min_streak_spacing_hours=1.0,
        use_ewma_entry_gate=False,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        use_passive_alo=True,
        min_half_life_to_breakeven_ratio=0.0,
    )
    for idx in range(2):
        r2 = cxd.run_cex_dex_paper_tick(
            state_dir=tmp_path / "cxd_s2",
            cfg=cfg_s2,
            now_ms=t0 + idx * HOUR_MS,
            hl_quotes=hl_q,
            cex_quotes_by_venue=cex_q,
            book_fetcher=bf,
        )
    assert "ETH" in r2["state"]["positions"]
    assert 24.0 < r2["state"]["positions"]["ETH"]["entry_breakeven_hours"] <= 36.0


def test_opp2_underwater_slot_rotation_in_cross_dex_and_cex_dex(tmp_path: Path) -> None:
    """Underwater non-paid-back slots rotate faster into streak>=2 high-APR replacements in both sleeves."""
    t0 = 1_796_200_000_000
    bf_xd = lambda _d, _s: _book(100.0, spread_bps=1.0)  # noqa: E731
    bf_cx = lambda _v, _s, _c="": _book(100.0, spread_bps=1.0)  # noqa: E731

    # --- 1. Cross-DEX underwater rotation ---
    xd_dir = tmp_path / "xd_rot"
    xd_cfg = xdp.CrossDexPaperConfig(
        max_slots=1,
        entry_apr_pct=25.0,
        exit_apr_pct=-5.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=1.0,
        enable_extended=False,
        use_ewma_entry_gate=False,
        min_half_life_to_breakeven_ratio=0.0,
        switch_uplift_apr_pct=25.0,
        switch_max_payback_hours=24.0,
        idle_cash_lending_apr_pct=10.42,
        underwater_rotate_min_hold_hours=4.0,
    )
    # Open SOL at 50% APR
    xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=t0,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 50.0)},
        lighter_quotes={"SOL": _q("lighter", "SOL", "SOL", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=bf_xd,
    )
    # Tick +4h: SOL decays to 4% (underwater vs Tier-0 10.42%, payback_achieved still False!);
    # ETH appears at 65% with streak=1 -> MUST NOT rotate on unconfirmed streak=1.
    r_xd_s1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=t0 + 4 * HOUR_MS,
        hl_quotes={
            "SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 4.0),
            "ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 65.0),
        },
        lighter_quotes={
            "SOL": _q("lighter", "SOL", "SOL", 100.0, 0.0),
            "ETH": _q("lighter", "ETH", "ETH", 100.0, 0.0),
        },
        extended_quotes={},
        book_fetcher=bf_xd,
    )
    assert "SOL" in r_xd_s1["state"]["positions"]
    assert r_xd_s1["state"]["positions"]["SOL"]["payback_achieved"] is False

    # Tick +5h: ETH confirms streak=2 at 65% -> rotates underwater SOL out and opens ETH!
    r_xd_s2 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=t0 + 5 * HOUR_MS,
        hl_quotes={
            "SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 4.0),
            "ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 65.0),
        },
        lighter_quotes={
            "SOL": _q("lighter", "SOL", "SOL", 100.0, 0.0),
            "ETH": _q("lighter", "ETH", "ETH", 100.0, 0.0),
        },
        extended_quotes={},
        book_fetcher=bf_xd,
    )
    assert "ETH" in r_xd_s2["state"]["positions"]
    assert "SOL" not in r_xd_s2["state"]["positions"]
    assert any("opportunity_switch(" in str(t.get("reason")) and "underwater" in str(t.get("reason")) for t in r_xd_s2["trades"])

    # --- 2. CEXxDEX underwater rotation ---
    cx_dir = tmp_path / "cx_rot"
    cx_cfg = cxd.CexDexPaperConfig(
        max_slots=1,
        enabled_cex_venues=("okx",),
        entry_apr_pct=25.0,
        exit_apr_pct=-5.0,
        min_persistence_ticks=1,
        min_streak_spacing_hours=1.0,
        use_ewma_entry_gate=False,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
        max_payback_hours=48.0,
        min_half_life_to_breakeven_ratio=0.0,
        switch_uplift_apr_pct=25.0,
        switch_max_payback_hours=24.0,
        idle_cash_lending_apr_pct=10.42,
        underwater_rotate_min_hold_hours=4.0,
    )
    r_cx_open = cxd.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t0,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 50.0)},
        cex_quotes_by_venue={"okx": {"SOL": _q("okx", "SOL", "SOL-USDT-SWAP", 100.0, 0.0, interval_h=8.0)}},
        book_fetcher=bf_cx,
    )
    assert "SOL" in r_cx_open["state"]["positions"]
    # Tick +4h: SOL decays to 3% (underwater vs Tier-0), ETH at streak=1 -> stays in SOL
    r_cx_s1 = cxd.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t0 + 4 * HOUR_MS,
        hl_quotes={
            "SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 3.0),
            "ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 85.0),
        },
        cex_quotes_by_venue={
            "okx": {
                "SOL": _q("okx", "SOL", "SOL-USDT-SWAP", 100.0, 0.0, interval_h=8.0),
                "ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.0, interval_h=8.0),
            }
        },
        book_fetcher=bf_cx,
    )
    assert "SOL" in r_cx_s1["state"]["positions"]
    # Tick +5h: ETH confirms streak=2 -> rotates underwater SOL into ETH!
    r_cx_s2 = cxd.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t0 + 5 * HOUR_MS,
        hl_quotes={
            "SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 3.0),
            "ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 85.0),
        },
        cex_quotes_by_venue={
            "okx": {
                "SOL": _q("okx", "SOL", "SOL-USDT-SWAP", 100.0, 0.0, interval_h=8.0),
                "ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.0, interval_h=8.0),
            }
        },
        book_fetcher=bf_cx,
    )
    assert "ETH" in r_cx_s2["state"]["positions"]
    assert "SOL" not in r_cx_s2["state"]["positions"]
    cx_trades_df = pd.read_parquet(cx_dir / "trades.parquet")
    assert any(
        "opportunity_switch(" in str(r) and "underwater" in str(r)
        for r in cx_trades_df["reason"].tolist()
    )


# --------------------------------------------------------------------------- H10: Engine gate reasons & cex_dex CLOSE metadata


def test_h10_structured_gate_reasons_and_cex_dex_close_counterfactual_scoring(tmp_path: Path) -> None:
    """Zero opaque reason='other' across carry engines, and cex_dex CLOSE rows carry direction+short_hl for counterfactuals."""
    t0 = 1_796_300_000_000
    bf = lambda _v, _s, _c="": _book(100.0, spread_bps=1.0)  # noqa: E731

    # 1. CEXxDEX: blacklisted_pair + min_other_oi_usd + CLOSE direction/short_hl -> counterfactual scores it!
    data_root = tmp_path / "data"
    cx_dir = data_root / "hl_cex_dex_paper"
    cx_cfg = cxd.CexDexPaperConfig(
        enabled_cex_venues=("okx",),
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        min_other_oi_usd=2_000_000.0,
        min_half_life_to_breakeven_ratio=0.0,
        max_payback_hours=48.0,
        emergency_flip_apr_pct=-40.0,
    )
    r_open = cxd.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t0,
        hl_quotes={
            "FARTCOIN": _q("hyperliquid", "FARTCOIN", "FARTCOIN", 100.0, 80.0),
            "THINOI": _q("hyperliquid", "THINOI", "THINOI", 100.0, 80.0),
            "ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 60.0),
        },
        cex_quotes_by_venue={
            "okx": {
                "FARTCOIN": _q("okx", "FARTCOIN", "FARTCOIN-USDT-SWAP", 100.0, 0.0, oi_usd=10_000_000.0),
                "THINOI": _q("okx", "THINOI", "THINOI-USDT-SWAP", 100.0, 0.0, oi_usd=500_000.0),
                "ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.0, oi_usd=20_000_000.0),
            }
        },
        book_fetcher=bf,
    )
    rejs = r_open["state"]["recent_gate_rejections"]
    assert all(r.get("reason") != "other" for r in rejs)
    assert any(r.get("symbol") == "FARTCOIN" and r.get("reason_raw") == "blacklisted_pair" and r.get("reason") == "cooldown" for r in rejs)
    assert any(r.get("symbol") == "THINOI" and r.get("reason_raw") == "min_other_oi_usd" and r.get("reason") == "liquidity_gate" for r in rejs)
    assert "ETH" in r_open["state"]["positions"]

    # Force close ETH via emergency flip -> inspect CLOSE trade row
    r_close = cxd.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t0 + HOUR_MS,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, -55.0)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 100.0, 0.0)}},
        book_fetcher=bf,
    )
    assert "ETH" not in r_close["state"]["positions"]
    trades_df = pd.read_parquet(cx_dir / "trades.parquet")
    close_rows = trades_df[trades_df["action"] == "CLOSE"]
    assert len(close_rows) == 1
    assert close_rows.iloc[0]["short_hl"] is True or bool(close_rows.iloc[0]["short_hl"]) is True
    assert "short hl" in str(close_rows.iloc[0]["direction"]).lower()

    # Feed post-exit snapshot observation (+2h after close) and score at +5h via hl_counterfactual
    snap_path = cx_dir / "snapshot.json"
    snap_path.write_text(
        json.dumps(
            {
                "observed_at_ms": t0 + 3 * HOUR_MS,
                "candidates": [
                    {
                        "coin": "ETH",
                        "cex_venue": "okx",
                        "hl_apr_pct": 40.0,
                        "cex_apr_pct": 5.0,
                        "spread_apr_pct": 35.0,
                        "short_hl": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cf_res = cf.evaluate_counterfactuals(data_root, now_ms=t0 + 6 * HOUR_MS)
    assert cf_res["post_exit_trades_count"] >= 1
    scored = next(iter(cf_res["post_exit_trades"].values()))
    assert scored["direction"] == "short_hl"
    assert scored["would_have_earned_4h_usd"] is not None
    assert scored["would_have_earned_4h_usd"] > 0.0

    # 2. Cross-DEX structured gate reasons (blacklisted_pair + min_other_oi_usd + min_oi_leg_cap)
    xd_res = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "xd_h10",
        cfg=xdp.CrossDexPaperConfig(
            min_persistence_ticks=1,
            enable_extended=False,
            use_ewma_entry_gate=False,
            enforce_canonical_blacklist=True,
            min_other_oi_usd=2_000_000.0,
            max_leg_oi_share=0.025,
            min_half_life_to_breakeven_ratio=0.0,
        ),
        now_ms=t0,
        hl_quotes={
            "FARTCOIN": _q("hyperliquid", "FARTCOIN", "FARTCOIN", 100.0, 80.0),
            "THINOI": _q("hyperliquid", "THINOI", "THINOI", 100.0, 80.0),
            "TINYHL": _q("hyperliquid", "TINYHL", "TINYHL", 100.0, 80.0, oi_usd=10_000.0),
        },
        lighter_quotes={
            "FARTCOIN": _q("lighter", "FARTCOIN", "FARTCOIN", 100.0, 0.0),
            "THINOI": _q("lighter", "THINOI", "THINOI", 100.0, 0.0, oi_usd=500_000.0),
            "TINYHL": _q("lighter", "TINYHL", "TINYHL", 100.0, 0.0, oi_usd=5_000_000.0),
        },
        extended_quotes={},
        book_fetcher=lambda _d, _s: _book(100.0, spread_bps=1.0),
    )
    xd_rejs = xd_res["state"]["recent_gate_rejections"]
    assert all(r.get("reason") != "other" for r in xd_rejs)
    assert any(r.get("symbol") == "FARTCOIN" and r.get("reason_raw") == "blacklisted_pair" and r.get("reason") == "cooldown" for r in xd_rejs)
    assert any(r.get("symbol") == "THINOI" and r.get("reason_raw") == "min_other_oi_usd" and r.get("reason") == "liquidity_gate" for r in xd_rejs)
    assert any(r.get("symbol") == "TINYHL" and r.get("reason_raw") == "min_oi_leg_cap" and r.get("reason") == "liquidity_gate" for r in xd_rejs)

    # 3. Spot+Perp structured gate reason for blacklisted coin (blocked_coin -> cooldown, not other)
    sp_cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        blacklisted_coins=("PAXG",),
        slot_equity_usd=20_000.0,
    )
    sp_mkts = [
        {
            "base_symbol": "PAXG",
            "spot_pair": "PAXG/USDC",
            "spot_token": "PAXG",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 2500.0,
            "spot_day_vol_usd": 10_000_000.0,
            "perp_mark_px": 2500.0,
            "perp_oracle_px": 2500.0,
            "funding_rate_h": 40.0 / 100.0 / spa.HOURS_PER_YEAR,
            "perp_day_vol_usd": 20_000_000.0,
            "perp_oi_usd": 15_000_000.0,
            "only_isolated": False,
            "max_leverage": 10,
        }
    ]
    sp_res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_h10",
        cfg=sp_cfg,
        now_ms=t0,
        markets=sp_mkts,
        book_fetcher=lambda _k: _book(2500.0, spread_bps=1.0),
        hlp_summary=(10.0, 200e6),
    )
    sp_rejs = sp_res["state"]["recent_gate_rejections"]
    assert any(r.get("symbol") == "PAXG" and r.get("reason_raw") == "blocked_coin" and r.get("reason") == "cooldown" for r in sp_rejs)
    assert all(r.get("reason") != "other" for r in sp_rejs)


# --------------------------------------------------------------------------- H9: LiveDesk pool/limits, late callback, cross-venue cache reuse, timeouts


def test_h9_live_desk_pool_limits_late_callback_and_cross_venue_cache_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >=20 pool workers, >=64 httpx conns, late-future _venue_cache population, and single fan-out on cross-venue toggle."""
    sig = inspect.signature(ld.LiveDeskService.__init__)
    assert sig.parameters["pool_workers"].default >= 20
    # Verify tightened slow-venue defaults
    assert inspect.signature(cex.fetch_mexc_live_quotes).parameters["funding_meta_budget_sec"].default <= 3.0
    assert inspect.signature(cds.fetch_grvt_quotes).parameters["budget_sec"].default <= 3.0
    assert inspect.signature(cds.fetch_aster_quotes).parameters["oi_budget_sec"].default <= 3.0
    assert inspect.signature(cex.fetch_binance_live_quotes).parameters["oi_budget_sec"].default <= 3.0

    svc_real = ld.LiveDeskService()
    c = svc_real._client()
    try:
        pool = getattr(c._transport, "_pool", None)
        assert getattr(pool, "_max_connections", 0) >= 64
        assert getattr(pool, "_max_keepalive_connections", 0) >= 32
    finally:
        c.close()
        svc_real._pool.shutdown(wait=False)

    hl_q = {"ETH": _q("hyperliquid", "ETH", "ETH", 2500.0, 60.0)}
    okx_q = {"ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 2500.0, 5.0, interval_h=8.0)}
    bybit_q = {"ETH": _q("bybit", "ETH", "ETHUSDT", 2500.0, -30.0, interval_h=8.0)}
    late_gate = threading.Event()
    calls = {"hl": 0, "okx": 0, "bybit": 0}

    def fake_hl(_c: Any) -> dict[str, cds.DexMarketQuote]:
        calls["hl"] += 1
        return hl_q

    def fake_okx(_c: Any) -> dict[str, cds.DexMarketQuote]:
        calls["okx"] += 1
        return okx_q

    def slow_bybit(_c: Any) -> dict[str, cds.DexMarketQuote]:
        calls["bybit"] += 1
        late_gate.wait(timeout=2.0)
        return bybit_q

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", fake_hl)
    monkeypatch.setattr(cex, "fetch_okx_live_quotes", fake_okx)
    monkeypatch.setattr(cex, "fetch_bybit_live_quotes", slow_bybit)
    for fn in (
        "fetch_binance_live_quotes",
        "fetch_gate_live_quotes",
        "fetch_bitget_live_quotes",
        "fetch_mexc_live_quotes",
        "fetch_kraken_futures_live_quotes",
        "fetch_deribit_usdc_live_quotes",
        "fetch_phemex_live_quotes",
    ):
        monkeypatch.setattr(cex, fn, lambda _c, **_kw: {})
    for fn in (
        "fetch_lighter_quotes",
        "fetch_extended_quotes",
        "fetch_aster_quotes",
        "fetch_dydx_quotes",
        "fetch_paradex_quotes",
        "fetch_variational_quotes",
        "fetch_grvt_quotes",
    ):
        monkeypatch.setattr(cds, fn, lambda _c: {})

    svc = ld.LiveDeskService(
        http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))),
        arb_deadline_s=0.25,
    )
    try:
        # 1. First call times out waiting for slow_bybit
        r1 = svc.get_live_arb_spreads(include_cross_venue=False, min_day_vol_usd=0.0)
        assert r1["venues_failed"].get("bybit") == "TimeoutError"
        assert calls["hl"] == 1
        assert calls["okx"] == 1

        # 2. Release slow_bybit -> done_callback populates _venue_cache["bybit"]!
        late_gate.set()
        deadline = time.monotonic() + 2.0
        while "bybit" not in svc._venue_cache and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "bybit" in svc._venue_cache
        assert "ETH" in svc._venue_cache["bybit"][1]

        # 3. Toggle include_cross_venue=True immediately -> reuses cached bundle + late _venue_cache upgrade with ZERO extra fan-out!
        r_cross = svc.get_live_arb_spreads(include_cross_venue=True, min_day_vol_usd=0.0)
        assert calls["hl"] == 1
        assert calls["okx"] == 1
        assert calls["bybit"] == 1
        assert "bybit" in r_cross["venues_ok"]
        assert any(row["venue"] in ("bybit:okx", "okx:bybit") for row in r_cross["rows"])
    finally:
        late_gate.set()
        svc._pool.shutdown(wait=False)


# --------------------------------------------------------------------------- M8 + Opportunity #8: Missing OI, symmetric vol, v1:v2 depth, YAML TTL


def test_m8_missing_oi_vs_zero_oi_on_binance_aster_and_symmetric_cross_venue_vol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binance/Aster mark unfetched OI as oi_missing=True (open_interest_usd=None); live_desk enforces symmetric min_day_vol_usd."""
    # 1. Binance missing OI vs fetched OI (including top-volume backfill)
    def bin_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.endswith("/fapi/v1/premiumIndex"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "markPrice": "100000", "lastFundingRate": "0.0001"},  # low APR, high vol!
                    {"symbol": "SKIPUSDT", "markPrice": "10", "lastFundingRate": "0.00005"},  # low APR, low vol -> skipped
                ],
            )
        if p.endswith("/fapi/v1/fundingInfo"):
            return httpx.Response(200, json=[])
        if p.endswith("/fapi/v1/ticker/24hr"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "quoteVolume": "900000000"},
                    {"symbol": "SKIPUSDT", "quoteVolume": "100000"},
                ],
            )
        if p.endswith("/fapi/v1/ticker/bookTicker"):
            return httpx.Response(200, json=[])
        if p.endswith("/fapi/v1/openInterest"):
            sym = req.url.params.get("symbol")
            if sym == "BTCUSDT":
                return httpx.Response(200, json={"symbol": "BTCUSDT", "openInterest": "500"})
            return httpx.Response(404)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(bin_handler)) as c:
        bq = cex.fetch_binance_live_quotes(c, fetch_oi_limit=5)
    assert bq["BTC"].oi_missing is False
    assert bq["BTC"].open_interest_usd == pytest.approx(50_000_000.0)
    assert bq["SKIP"].oi_missing is True
    assert bq["SKIP"].open_interest_usd is None
    assert bq["SKIP"].oi_usd == 0.0  # numeric backward compatibility preserved

    # 2. Aster missing OI vs fetched OI
    def aster_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.endswith("/fapi/v1/premiumIndex"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "HYPEUSDT", "markPrice": "25", "lastFundingRate": "0.002"},
                    {"symbol": "UNFETCHUSDT", "markPrice": "5", "lastFundingRate": "0.00001"},
                ],
            )
        if p.endswith("/fapi/v1/fundingInfo"):
            return httpx.Response(200, json=[])
        if p.endswith("/fapi/v1/ticker/24hr"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "HYPEUSDT", "quoteVolume": "20000000"},
                    {"symbol": "UNFETCHUSDT", "quoteVolume": "50000"},
                ],
            )
        if p.endswith("/fapi/v1/ticker/bookTicker"):
            return httpx.Response(200, json=[])
        if p.endswith("/fapi/v1/openInterest"):
            return httpx.Response(200, json={"symbol": "HYPEUSDT", "openInterest": "100000"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(aster_handler)) as c:
        aq = cds.fetch_aster_quotes(c, fetch_oi_limit=1)
    assert aq["HYPE"].oi_missing is False
    assert aq["HYPE"].open_interest_usd == pytest.approx(2_500_000.0)
    assert aq["UNFETCH"].oi_missing is True
    assert aq["UNFETCH"].open_interest_usd is None
    assert aq["UNFETCH"].to_dict()["open_interest_usd"] is None

    # 3. Symmetric min_day_vol_usd across cross-venue legs (no 0.4x asymmetry on leg 2)
    hl_map = {"SYM": _q("hyperliquid", "SYM", "SYM", 10.0, 20.0, day_vol_usd=1_000_000.0)}
    okx_map = {"SYM": _q("okx", "SYM", "SYM-USDT-SWAP", 10.0, 80.0, day_vol_usd=600_000.0, oi_usd=0.0, oi_missing=True)}
    bybit_map = {"SYM": _q("bybit", "SYM", "SYMUSDT", 10.0, 10.0, day_vol_usd=150_000.0)}  # > 0.4*250k but < 250k!

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: hl_map)
    monkeypatch.setattr(cex, "fetch_okx_live_quotes", lambda _c: okx_map)
    monkeypatch.setattr(cex, "fetch_bybit_live_quotes", lambda _c: bybit_map)
    for fn in (
        "fetch_binance_live_quotes",
        "fetch_gate_live_quotes",
        "fetch_bitget_live_quotes",
        "fetch_mexc_live_quotes",
        "fetch_kraken_futures_live_quotes",
        "fetch_deribit_usdc_live_quotes",
        "fetch_phemex_live_quotes",
    ):
        monkeypatch.setattr(cex, fn, lambda _c, **_kw: {})
    for fn in (
        "fetch_lighter_quotes",
        "fetch_extended_quotes",
        "fetch_aster_quotes",
        "fetch_dydx_quotes",
        "fetch_paradex_quotes",
        "fetch_variational_quotes",
        "fetch_grvt_quotes",
    ):
        monkeypatch.setattr(cds, fn, lambda _c: {})

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    try:
        res = svc.get_live_arb_spreads(min_day_vol_usd=250_000.0, include_cross_venue=True)
        # bybit has 150k < 250k -> MUST be filtered out both on HL:bybit AND bybit:okx!
        assert not any("bybit" in row["venue"] for row in res["rows"])
        okx_row = next(row for row in res["rows"] if row["venue"] == "okx")
        assert okx_row["venue_oi_missing"] is True
        assert okx_row["venue_open_interest_usd"] is None
        assert "LOW_OI" not in okx_row["risk_flags"]
    finally:
        svc._pool.shutdown(wait=False)


def test_opp8_cross_venue_v1_v2_arb_depth_simulates_both_books(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveDeskService.get_live_arb_depth supports cross-venue v1:v2 (e.g. okx:aster) without assuming HL leg 1."""
    okx_q = {"ETH": _q("okx", "ETH", "ETH-USDT-SWAP", 2502.0, 80.0, interval_h=8.0)}
    aster_q = {"ETH": _q("aster", "ETH", "ETHUSDT", 2500.0, 10.0, interval_h=8.0)}
    fetched_books: list[tuple[str, str]] = []

    def fake_cex_book(_c: Any, venue: str, raw_sym: str, **_kw: Any):
        fetched_books.append((venue, raw_sym))
        return ([(2501.5, 50.0)], [(2502.5, 50.0)])

    def fake_dex_book(_c: Any, venue: str, raw_sym: str):
        fetched_books.append((venue, raw_sym))
        return ([(2499.5, 50.0)], [(2500.5, 50.0)])

    monkeypatch.setattr(cex, "fetch_okx_live_quotes", lambda _c: okx_q)
    monkeypatch.setattr(cds, "fetch_aster_quotes", lambda _c: aster_q)
    monkeypatch.setattr(cex, "fetch_cex_l2_book", fake_cex_book)
    monkeypatch.setattr(cds, "fetch_dex_l2_book", fake_dex_book)

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    try:
        res = svc.get_live_arb_depth("ETH", "okx:aster", clip_usd=10_000.0, short_hl=True)
        assert res["venue"] == "okx:aster"
        assert res["leg_a_venue"] == "okx"
        assert res["leg_b_venue"] == "aster"
        assert res["direction"] == "Short OKX / Long Aster"
        assert res["spread_apr_pct"] == pytest.approx(70.0)
        assert res["hl_spread_apr_pct"] == pytest.approx(80.0)
        assert res["venue_spread_apr_pct"] == pytest.approx(10.0)
        assert res["leg_a_spread_apr_pct"] == pytest.approx(80.0)
        assert res["leg_b_spread_apr_pct"] == pytest.approx(10.0)
        assert ("okx", "ETH-USDT-SWAP") in fetched_books
        assert ("aster", "ETHUSDT") in fetched_books
        assert not any(v == "hyperliquid" for v, _ in fetched_books)
        assert all(c["full_fill_ok"] is True for c in res["clips"])
        assert all(c["net_payback_taker_h"] is not None for c in res["clips"])

        # Opposite direction flips signed spread & payback becomes None
        res_rev = svc.get_live_arb_depth("ETH", "okx:aster", clip_usd=10_000.0, short_hl=False)
        assert res_rev["direction"] == "Long OKX / Short Aster"
        assert res_rev["spread_apr_pct"] == pytest.approx(-70.0)
        assert all(c["net_payback_taker_h"] is None for c in res_rev["clips"])

        # Invalid cross-venue specs raise ValueError
        for bad_v in ("okx:okx", "okx:unknown", "okx:aster:bybit", "hyperliquid"):
            with pytest.raises(ValueError):
                svc.get_live_arb_depth("ETH", bad_v)
    finally:
        svc._pool.shutdown(wait=False)


def test_opp8_instruments_yaml_blacklist_ttl_metadata_and_opt_in_graduation() -> None:
    """config/instruments.yaml preserves toxic_blacklist and provides TTL graduation metadata."""
    doc = load_instruments_config()
    assert {"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"}.issubset(set(doc["toxic_blacklist"]))
    meta = doc.get("toxic_blacklist_meta")
    assert isinstance(meta, dict)
    assert meta["WLFI"]["ttl_days"] == 30
    assert meta["WLFI"]["evidence_status"] == "ttl_review_eligible"
    assert meta["TRUMP"]["evidence_status"] == "permanent"

    # Default fail-closed (respect_blacklist_ttl=False) still blocks WLFI
    now_after_ttl = 1_796_700_000_000  # 2026-12-08 (> 30d after 2026-10-15)
    bl_default = cxd._resolve_canonical_blacklist(
        cxd.CexDexPaperConfig(enforce_canonical_blacklist=True, respect_blacklist_ttl=False),
        now_ms=now_after_ttl,
    )
    assert "WLFI" in bl_default
    assert "TRUMP" in bl_default

    # Opt-in TTL graduation graduates WLFI once TTL elapses while keeping permanent TRUMP/FARTCOIN blocked
    bl_ttl = cxd._resolve_canonical_blacklist(
        cxd.CexDexPaperConfig(enforce_canonical_blacklist=True, respect_blacklist_ttl=True),
        now_ms=now_after_ttl,
    )
    assert "WLFI" not in bl_ttl
    assert "TRUMP" in bl_ttl
    assert "FARTCOIN" in bl_ttl
    assert "MELANIA" in bl_ttl
