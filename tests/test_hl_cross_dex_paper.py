from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cross_dex_paper as cdp


def _q(dex: str, coin: str, px: float, apr: float, vol: float = 10_000_000.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=coin,
        mark_px=px,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=5_000_000.0,
        spread_bps=1.0,
    )


def test_cross_dex_paper_lifecycle_open_accrue_funding_and_hysteresis_exit(tmp_path: Path):
    def fake_book(dex: str, sym: str):
        if sym == "ETH":
            return ([(2000.0, 20.0)], [(2000.4, 20.0)])  # ~1 bp half-spread, deep book
        return ([(10.0, 100.0)], [(10.5, 100.0)])  # wide illiquid book -> should be rejected!

    t0 = 1_795_700_000_000
    cfg = cdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        entry_apr_pct=15.0,
        exit_apr_pct=5.0,
        min_persistence_ticks=1,
        require_cost_or_ewma_for_soft_exit=False,
    )
    with httpx.Client() as client:
        res1 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", 2000.0, 15.0), "THIN": _q("hyperliquid", "THIN", 10.2, 30.0)},
            lighter_quotes={"ETH": _q("lighter", "ETH", 2000.0, -10.0), "THIN": _q("lighter", "THIN", 10.2, 0.0)},
            book_fetcher=fake_book,
        )
        assert list(res1["state"]["positions"].keys()) == ["ETH"]
        assert res1["state"]["positions"]["ETH"]["hl_sign"] == -1.0  # Short HL / Long Lighter

        res2 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + 10 * 3_600_000,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", 2020.0, 15.0)},
            lighter_quotes={"ETH": _q("lighter", "ETH", 2020.0, -10.0)},
            book_fetcher=fake_book,
        )
        assert "ETH" in res2["state"]["positions"]
        assert res2["state"]["positions"]["ETH"]["hours_held"] == pytest.approx(10.0)
        expected_10h_fund = 5_000.0 * (25.0 / 100.0) * (10.0 / 8760.0)
        assert res2["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(expected_10h_fund, abs=0.05)
        assert res2["state"]["positions"]["ETH"]["cum_basis_mtm_usd"] == pytest.approx(0.0, abs=0.01)

        res3 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + 14 * 3_600_000,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", 2020.0, 2.0)},
            lighter_quotes={"ETH": _q("lighter", "ETH", 2020.0, 0.0)},
            book_fetcher=fake_book,
        )
        assert res3["state"]["positions"] == {}
        assert res3["state"]["closed_pairs_count"] == 1
        assert res3["trades"][0]["action"] == "CLOSE"

    md = cdp.format_cross_dex_paper_markdown(res2)
    rich = cdp.format_cross_dex_paper_telegram_rich_html(res2)
    assert "Hyperliquid × Lighter × Extended" in md
    assert '<table bordered striped>' in rich


def test_cross_dex_paper_v2_persistence_gate_tight_l2_and_h1_basis_carry_combo(tmp_path: Path):
    def fake_book(dex: str, sym: str):
        if sym == "SOL":
            return ([(100.0, 200.0)], [(100.02, 200.0)])  # tight 2bp spread
        if sym == "PUMP":
            # Favorable +15 bps basis for Long HL (ask 1.0000) / Short Extended (bid 1.0015)!
            if dex == "hyperliquid":
                return ([(0.9999, 20_000.0)], [(1.0000, 20_000.0)])
            return ([(1.0015, 20_000.0)], [(1.0016, 20_000.0)])
        return ([(10.0, 1000.0)], [(10.12, 1000.0)])  # ~120 bp slip -> rejected by 5 bp cap!

    t0 = 1_795_800_000_000
    cfg = cdp.CrossDexPaperConfig(
        max_l2_slip_bps=5.0,
        min_persistence_ticks=2,
        enable_extended=True,
        enable_basis_carry_combo=True,
        combo_min_exec_basis_bps=8.0,
        combo_min_apr_pct=8.0,
        combo_min_persistence_ticks=1,  # same-tick H1 entry under test
        max_breakeven_hours=240.0,
        min_half_life_to_breakeven_ratio=0.0,
        entry_apr_pct=15.0,
    )
    with httpx.Client() as client:
        # Tick 1: SOL has 20% carry on Lighter (streak=1 < 2 -> held back by Persistence Gate!),
        # PUMP has 11% carry + +15 bps L2 exec basis on Extended -> opens IMMEDIATELY via H1 Combo!
        r1 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={
                "SOL": _q("hyperliquid", "SOL", 100.0, -20.0),
                "PUMP": _q("hyperliquid", "PUMP", 1.0000, -11.0),
                "XMR": _q("hyperliquid", "XMR", 10.06, -50.0),
            },
            lighter_quotes={
                "SOL": _q("lighter", "SOL", 100.0, 0.0),
                "XMR": _q("lighter", "XMR", 10.06, 0.0),
            },
            extended_quotes={
                "PUMP": _q("extended", "PUMP", 1.0015, 0.0),
            },
            book_fetcher=fake_book,
        )
        assert "SOL" not in r1["state"]["positions"]  # blocked on tick 1 by Persistence Gate!
        assert "XMR" not in r1["state"]["positions"]
        assert "PUMP" in r1["state"]["positions"]  # opened via H1 Basis+Carry Combo on Extended!
        assert r1["state"]["positions"]["PUMP"]["other_dex"] == "extended"
        assert r1["state"]["positions"]["PUMP"]["entry_type"] == "basis_carry_combo"

        # Tick 2: SOL persists at 20% APR (streak=2 >= 2) -> now opens! XMR still blocked by L2 slip > 5 bps!
        r2 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={
                "SOL": _q("hyperliquid", "SOL", 100.0, -20.0),
                "PUMP": _q("hyperliquid", "PUMP", 1.0010, -11.0),
                "XMR": _q("hyperliquid", "XMR", 10.06, -50.0),
            },
            lighter_quotes={
                "SOL": _q("lighter", "SOL", 100.0, 0.0),
                "XMR": _q("lighter", "XMR", 10.06, 0.0),
            },
            extended_quotes={
                "PUMP": _q("extended", "PUMP", 1.0015, 0.0),
            },
            book_fetcher=fake_book,
        )
        assert "SOL" in r2["state"]["positions"]
        assert r2["state"]["positions"]["SOL"]["entry_type"] == "carry_persistent"
        assert "XMR" not in r2["state"]["positions"]
        assert r2["gated_stats"]["skipped_l2_slip"] >= 1


def test_cross_dex_h1_combo_enforces_venue_fee_floor_and_exits_on_negative_funding_or_time_stop(tmp_path: Path):
    def fake_book(dex: str, sym: str):
        if sym == "ETH":
            # +11 bps basis on Extended: above 8 bps legacy floor, but BELOW Extended's 14.5 bps RT fee+bridge!
            if dex == "hyperliquid":
                return ([(1999.9, 20.0)], [(2000.0, 20.0)])
            return ([(2002.2, 20.0)], [(2002.3, 20.0)])
        # NEAR: +20 bps basis on Extended (covers 14.5 bps RT fee+bridge!)
        if dex == "hyperliquid":
            return ([(2.9999, 10_000.0)], [(3.0000, 10_000.0)])
        return ([(3.0060, 10_000.0)], [(3.0061, 10_000.0)])

    t0 = 1_795_900_000_000
    cfg = cdp.CrossDexPaperConfig(
        combo_max_hold_hours=48.0,
        combo_min_persistence_ticks=1,
        max_breakeven_hours=240.0,
        min_half_life_to_breakeven_ratio=0.0,
        combo_min_apr_pct=12.0,
        exit_apr_pct=5.0,
        hard_flip_apr_pct=0.0,
        hard_flip_confirm_ticks=1,
        use_hl_maker_fee=False,
        use_passive_alo=False,
        require_cost_or_ewma_for_soft_exit=False,
    )
    with httpx.Client() as client:
        # Tick 1: ETH (13% APR, +11 bps basis < 14.5 bps Extended RT fee) must be blocked;
        # NEAR (20% APR, +20 bps basis >= 14.5 bps) opens via H1 combo.
        r1 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={
                "ETH": _q("hyperliquid", "ETH", 2000.0, -13.0),
                "NEAR": _q("hyperliquid", "NEAR", 3.0000, -20.0),
            },
            lighter_quotes={},
            extended_quotes={
                "ETH": _q("extended", "ETH", 2002.2, 0.0),
                "NEAR": _q("extended", "NEAR", 3.0060, 0.0),
            },
            book_fetcher=fake_book,
        )
        assert "ETH" not in r1["state"]["positions"]
        assert "NEAR" in r1["state"]["positions"]
        assert r1["state"]["positions"]["NEAR"]["entry_type"] == "basis_carry_combo"

        # Tick 2 (+4h): NEAR funding flips NEGATIVE (-5% APR) while structural mark basis is still +20 bps -> MUST exit!
        r2 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"NEAR": _q("hyperliquid", "NEAR", 3.0000, +5.0)},
            lighter_quotes={},
            extended_quotes={"NEAR": _q("extended", "NEAR", 3.0060, 0.0)},
            book_fetcher=fake_book,
        )
        assert r2["state"]["positions"] == {}
        assert r2["trades"][0]["action"] == "CLOSE"

    # Separate directory: test combo_max_hold_hours time-stop when carry decays to 3% (<5%) and basis stays stuck at +20 bps
    dir2 = tmp_path / "timestop"
    cfg_stop = cdp.CrossDexPaperConfig(
        combo_max_hold_hours=8.0,
        combo_min_persistence_ticks=1,
        max_breakeven_hours=240.0,
        min_half_life_to_breakeven_ratio=0.0,
        combo_min_apr_pct=12.0,
        exit_apr_pct=5.0,
        require_cost_or_ewma_for_soft_exit=False,
    )
    with httpx.Client() as client:
        r_open = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=dir2,
            cfg=cfg_stop,
            now_ms=t0,
            hl_quotes={"NEAR": _q("hyperliquid", "NEAR", 3.0000, -20.0)},
            lighter_quotes={},
            extended_quotes={"NEAR": _q("extended", "NEAR", 3.0060, 0.0)},
            book_fetcher=fake_book,
        )
        assert "NEAR" in r_open["state"]["positions"]
        # At +4h with 3% carry and +20 bps basis: still held (< 8h cap)
        r_mid = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=dir2,
            cfg=cfg_stop,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"NEAR": _q("hyperliquid", "NEAR", 3.0000, -3.0)},
            lighter_quotes={},
            extended_quotes={"NEAR": _q("extended", "NEAR", 3.0060, 0.0)},
            book_fetcher=fake_book,
        )
        assert "NEAR" in r_mid["state"]["positions"]
        # At +8h with 3% carry and stuck +20 bps basis: hits time-stop -> closes cleanly!
        r_stop = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=dir2,
            cfg=cfg_stop,
            now_ms=t0 + 8 * 3_600_000,
            hl_quotes={"NEAR": _q("hyperliquid", "NEAR", 3.0000, -3.0)},
            lighter_quotes={},
            extended_quotes={"NEAR": _q("extended", "NEAR", 3.0060, 0.0)},
            book_fetcher=fake_book,
        )
        assert r_stop["state"]["positions"] == {}
        assert r_stop["trades"][0]["action"] == "CLOSE"


def test_cross_dex_risk_monitor_does_not_starve_full_tick_and_subhourly_spacing(tmp_path: Path):
    def fake_book(dex: str, sym: str):
        return ([(2.9997, 10_000.0)], [(3.0003, 10_000.0)])

    t0 = 1_795_700_000_000
    cfg = cdp.CrossDexPaperConfig(
        min_persistence_ticks=2,
        min_streak_spacing_hours=0.40,
        min_tick_interval_ms=1_200_000,
        enable_basis_carry_combo=False,
        max_breakeven_hours=240.0,
    )
    hl_q = {"NEAR": _q("hyperliquid", "NEAR", 3.0000, 45.0)}
    ext_q = {"NEAR": _q("extended", "NEAR", 3.0000, 0.0)}

    with httpx.Client() as client:
        r1 = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=t0,
            hl_quotes=hl_q, lighter_quotes={}, extended_quotes=ext_q, book_fetcher=fake_book,
        )
        assert r1["state"]["last_tick_ms"] == t0
        assert r1["state"]["positions"] == {}

        # Risk monitor (exit_only=True) at +15m must NOT overwrite last_tick_ms
        r_risk = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=t0 + 900_000,
            hl_quotes=hl_q, lighter_quotes={}, extended_quotes=ext_q, book_fetcher=fake_book, exit_only=True,
        )
        assert r_risk["status"] == "ok"
        assert r_risk["state"]["last_tick_ms"] == t0
        assert r_risk["state"]["last_risk_check_ms"] == t0 + 900_000

        # Duplicate exit_only within 10m is skipped
        r_risk_dup = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=t0 + 1_200_000,
            hl_quotes=hl_q, lighter_quotes={}, extended_quotes=ext_q, book_fetcher=fake_book, exit_only=True,
        )
        assert r_risk_dup["status"] == "duplicate_hour_skipped"

        # Full tick at +30m (>= 20m after t0 and >= 0.40h spacing) is NOT starved and opens NEAR
        r2 = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=t0 + 1_800_000,
            hl_quotes=hl_q, lighter_quotes={}, extended_quotes=ext_q, book_fetcher=fake_book,
        )
        assert r2["status"] == "ok"
        assert "NEAR" in r2["state"]["positions"]


def test_cross_dex_oi_floor_hl_maker_and_pre_payback_soft_exit_lock(tmp_path: Path):
    from dataclasses import replace

    def fake_book(dex: str, sym: str):
        return ([(2.9997, 10_000.0)], [(3.0003, 10_000.0)])

    t0 = 1_795_700_000_000
    base_ext = _q("extended", "NEAR", 3.0000, 0.0)
    low_oi_ext = {"NEAR": replace(base_ext, oi_usd=500_000.0)}
    high_oi_ext = {"NEAR": replace(base_ext, oi_usd=5_000_000.0)}
    hl_q = {"NEAR": _q("hyperliquid", "NEAR", 3.0000, 45.0)}

    cfg = cdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        min_other_oi_usd=2_000_000.0,
        use_hl_maker_fee=True,
        payback_bleed_exit_cost_ratio=0.35,
        min_hold_hours_before_soft_exit=4.0,
        exit_apr_pct=5.0,
        hard_flip_apr_pct=-8.0,
        max_breakeven_hours=240.0,
    )
    with httpx.Client() as client:
        r_low = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path / "low_oi", cfg=cfg, now_ms=t0,
            hl_quotes=hl_q, lighter_quotes={}, extended_quotes=low_oi_ext, book_fetcher=fake_book,
        )
        assert r_low["state"]["positions"] == {}
        assert r_low["gated_stats"]["skipped_oi"] >= 1

        # High OI opens with HL maker fee (1.5 bps + extended 2.0 + bridge 1.5 = 5.0 bps < taker 8.0 bps)
        r_open = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path / "lock", cfg=cfg, now_ms=t0,
            hl_quotes=hl_q, lighter_quotes={}, extended_quotes=high_oi_ext, book_fetcher=fake_book,
        )
        assert "NEAR" in r_open["state"]["positions"]
        assert r_open["state"]["positions"]["NEAR"]["payback_achieved"] is False

        # At +5h (> min_hold_hours_before_soft_exit=4h), positive low APR (1% < 5%) must NOT soft-exit pre-payback
        r_hold = cdp.run_cross_dex_paper_tick(
            client, state_dir=tmp_path / "lock", cfg=cfg, now_ms=t0 + 5 * 3_600_000,
            hl_quotes={"NEAR": _q("hyperliquid", "NEAR", 3.0000, 1.0)},
            lighter_quotes={}, extended_quotes=high_oi_ext, book_fetcher=fake_book,
        )
        assert "NEAR" in r_hold["state"]["positions"]
