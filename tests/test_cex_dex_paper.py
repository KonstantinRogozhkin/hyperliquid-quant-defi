from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxdp


def _q(
    dex: str,
    coin: str,
    raw: str,
    mark: float,
    apr: float,
    *,
    vol: float = 20_000_000.0,
    oi: float = 50_000_000.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        oracle_px=mark,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=oi,
        spread_bps=1.0,
    )


def _deep_book(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(1_000.0, 200_000.0 / max(mid, 1e-6))
    return [(mid * 0.99995, qty)], [(mid * 1.00005, qty)]


def test_cex_dex_enforces_canonical_toxic_blacklist_blocking_fartcoin_and_wlfi(tmp_path: Path) -> None:
    """Canonical toxic/illiquid blacklist (config/instruments.yaml) blocks FARTCOIN & WLFI while allowing clean coins."""
    t0 = 1_796_600_000_000
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        entry_apr_pct=22.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enabled_cex_venues=("okx", "gate", "mexc"),
        max_payback_hours=48.0,
        min_half_life_to_breakeven_ratio=0.0,
        blacklisted_coins=("BADCOIN@gate",),
    )
    hl_q = {
        "FARTCOIN": _q("hyperliquid", "FARTCOIN", "FARTCOIN", 0.061, 45.0),
        "WLFI": _q("hyperliquid", "WLFI", "WLFI", 0.0072, 215.0),
        "BADCOIN": _q("hyperliquid", "BADCOIN", "BADCOIN", 1.0, 80.0),
        "ETH": _q("hyperliquid", "ETH", "ETH", 2500.0, 48.0),
    }
    cex_q = {
        "okx": {},
        "gate": {
            "FARTCOIN": _q("gate", "FARTCOIN", "FARTCOIN_USDT", 0.061, 0.0),
            "BADCOIN": _q("gate", "BADCOIN", "BADCOIN_USDT", 1.0, 0.0),
            "ETH": _q("gate", "ETH", "ETH_USDT", 2500.0, 0.0),
        },
        "mexc": {
            "WLFI": _q("mexc", "WLFI", "WLFI_USDT", 0.0072, 0.0),
        },
    }

    def fake_book(_venue: str, sym: str, *_extra):
        if "FARTCOIN" in sym:
            return _deep_book(0.061)
        if "WLFI" in sym:
            return _deep_book(0.0072)
        if "BADCOIN" in sym:
            return _deep_book(1.0)
        return _deep_book(2500.0)

    res = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cexdex_bl",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=fake_book,
    )
    positions = res["state"]["positions"]
    assert "FARTCOIN" not in positions
    assert "WLFI" not in positions
    assert "BADCOIN" not in positions
    assert list(positions.keys()) == ["ETH"]

    rejs = res["state"]["recent_gate_rejections"]
    bl_syms = {r.get("symbol") for r in rejs if r.get("detail") == "blacklisted"}
    assert {"FARTCOIN", "WLFI", "BADCOIN"}.issubset(bl_syms)


def test_cex_dex_soft_persistence_starter_hardening_thin_venues_basis_and_stop_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Soft-persistence starters on thin venues require warmed EWMA, scale to 0.25x, reject adverse basis, and arm basis_stop_guard."""
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    t0 = 1_796_600_000_000
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        per_leg_leverage=2.0,
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        min_streak_spacing_hours=3.0,
        enabled_cex_venues=("okx", "bitget", "kraken_futures"),
        use_passive_alo=True,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        max_payback_hours=48.0,
        min_half_life_to_breakeven_ratio=0.0,
        idle_cash_lending_apr_pct=7.0,
    )

    # 1) Tick 1: un-warmed spot_1h_funding-only ONDO@bitget MUST be blocked on thin venue
    hl_t1 = {"ONDO": _q("hyperliquid", "ONDO", "ONDO", 1.0, 55.0)}
    cex_t1 = {"okx": {}, "bitget": {"ONDO": _q("bitget", "ONDO", "ONDOUSDT", 1.0, 0.0)}, "kraken_futures": {}}
    state_dir = tmp_path / "starter_hardening"
    r1 = cxdp.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_t1,
        cex_quotes_by_venue=cex_t1,
        book_fetcher=lambda *_a: _deep_book(1.0),
        enable_soft_persistence_entry=True,
    )
    assert "ONDO" not in r1["state"]["positions"]
    assert any(
        r.get("symbol") == "ONDO" and "soft_persistence_thin_venue_unwarmed_ewma" in str(r.get("detail"))
        for r in r1["state"]["recent_gate_rejections"]
    )

    # 2) Tick 2 (+1h < min_streak_spacing_hours=3h, so streak stays 1, but EWMA is now warmed at 55% >= 27.5%):
    #    - First test adverse entry basis (-10 bps < -3 bps) -> MUST be rejected on starter!
    def _adverse_basis_book(venue: str, _sym: str, *_extra):
        if venue == "hyperliquid":
            return _deep_book(0.9990)  # Short HL at 0.9990 vs Long Bitget at 1.0000 -> -10 bps adverse basis
        return _deep_book(1.0000)

    r2_adv = cxdp.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 1 * 3_600_000,
        hl_quotes={"ONDO": _q("hyperliquid", "ONDO", "ONDO", 0.9990, 55.0)},
        cex_quotes_by_venue={"okx": {}, "bitget": {"ONDO": _q("bitget", "ONDO", "ONDOUSDT", 1.0000, 0.0)}, "kraken_futures": {}},
        book_fetcher=_adverse_basis_book,
        enable_soft_persistence_entry=True,
    )
    assert "ONDO" not in r2_adv["state"]["positions"]
    assert any(
        r.get("symbol") == "ONDO" and "soft_persistence_exec_basis" in str(r.get("detail"))
        for r in r2_adv["state"]["recent_gate_rejections"]
    )

    # 3) Tick 3 (+2h, still streak=1, EWMA warmed at 55%, clean basis ~0 bps): opens at 0.25x thin-venue scale ($2,000)
    #    with basis_stop_guard_bps == -15.0 armed!
    r3 = cxdp.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        hl_quotes={"ONDO": _q("hyperliquid", "ONDO", "ONDO", 1.0000, 55.0)},
        cex_quotes_by_venue={"okx": {}, "bitget": {"ONDO": _q("bitget", "ONDO", "ONDOUSDT", 1.0000, 0.0)}, "kraken_futures": {}},
        book_fetcher=lambda *_a: _deep_book(1.0000),
        enable_soft_persistence_entry=True,
    )
    assert "ONDO" in r3["state"]["positions"]
    pos = r3["state"]["positions"]["ONDO"]
    assert pos["entry_mode"] == "soft_persistence_starter"
    assert pos["slot_scale"] == pytest.approx(0.25)
    assert pos["leg_notional_usd"] == pytest.approx(8_000.0 * 0.25)
    assert pos["basis_stop_guard_bps"] == pytest.approx(-15.0)
    open_tr = [t for t in r3["trades_this_tick"] if t["action"] == "OPEN"][0]
    assert open_tr["slot_scale"] == pytest.approx(0.25)

    # 4) Tick 4 (+3h): adverse -20 bps basis move trips starter basis_stop_guard cleanly!
    r4 = cxdp.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3 * 3_600_000,
        hl_quotes={"ONDO": _q("hyperliquid", "ONDO", "ONDO", 1.0020, 55.0)},
        cex_quotes_by_venue={"okx": {}, "bitget": {"ONDO": _q("bitget", "ONDO", "ONDOUSDT", 1.0000, 0.0)}, "kraken_futures": {}},
        book_fetcher=lambda venue, *_a: _deep_book(1.0020 if venue == "hyperliquid" else 1.0000),
        enable_soft_persistence_entry=True,
    )
    assert "ONDO" not in r4["state"]["positions"]
    close_tr = [t for t in r4["trades_this_tick"] if t["action"] == "CLOSE"][0]
    assert close_tr["reason"] == "basis_stop_guard"


def _stress_tick(
    root: Path,
    spreads: dict[str, float],
    *,
    hour: int = 0,
    fx: float = 1.0,
    cex_apr: float = 5.0,
    **overrides,
):
    cfg = cxdp.CexDexPaperConfig(
        **{
            "stress_round_trip_mult": 1.25,
            "use_maker_fees": True,
            "min_persistence_ticks": 1,
            "use_ewma_entry_gate": False,
            "funding_mean_reversion_discount": 0.0,
            "min_half_life_to_breakeven_ratio": 0.0,
            "max_payback_hours": 36.0,
            "per_leg_leverage": 2.0,
            "reserve_benchmark_apr_pct": 10.0,
            "idle_cash_lending_apr_pct": 10.0,
            **overrides,
        }
    )
    return cxdp.run_cex_dex_paper_tick(
        state_dir=root,
        cfg=cfg,
        now_ms=1_796_600_000_000 + hour * 3_600_000,
        hl_quotes={coin: _q("hyperliquid", coin, coin, 100.0, apr + cex_apr) for coin, apr in spreads.items()},
        cex_quotes_by_venue={"okx": {coin: _q("okx", coin, f"{coin}-USDT-SWAP", 100.0, cex_apr) for coin in spreads}},
        usdt_usdc_fx=fx,
        book_fetcher=lambda *_: _deep_book(100.0),
    )


def test_cex_dex_stress_checks_both_margins_and_actual_horizon(tmp_path: Path) -> None:
    # Dual ALO costs (1.5 + 2 + 1) * 2 * 1.25 = 11.25 bps stressed, or 27.375% over 36h.
    # At 2x the two margins total $8k. The 35% pair earns 7.625% net, below 10% idle.
    run = _stress_tick(tmp_path / "base", {"BTC": 35, "ETH": 40})
    assert set(run["state"]["positions"]) == {"ETH"}
    assert run["state"]["positions"]["ETH"]["margin_locked_usd"] == 8000.0
    assert run["state"]["cum_costs_usd"] == 3.6  # Only the actual opening fee is booked.
    rejection = run["state"]["recent_gate_rejections"][0]
    assert rejection["symbol"] == "BTC"
    assert rejection["reason"] == "roe_hurdle"
    assert "rt=11.25bps,horizon=36.00h" in rejection["detail"]
    short = _stress_tick(tmp_path / "short", {"ETH": 40}, default_expected_half_life_hours=18.0)
    assert "horizon=18.00h" in short["state"]["recent_gate_rejections"][0]["detail"]
    assert not short["state"]["positions"]


def test_cex_dex_stress_charges_adverse_fx_and_slip_without_double_counting(tmp_path: Path) -> None:
    # 2 bps adverse USDT basis raises the 36h break-even spread from 37.375% to 43.458%.
    fx = _stress_tick(tmp_path / "fx", {"ETH": 40, "BTC": 44}, fx=0.9998)
    assert set(fx["state"]["positions"]) == {"BTC"}
    assert "rt=13.75bps" in fx["state"]["recent_gate_rejections"][0]["detail"]
    # One taker hedge: entry slip 0.5 bps, normal exit slip 1 bp, fees 7.5 bps each way.
    single = _stress_tick(tmp_path / "single", {"ETH": 60}, use_maker_fees=False)
    assert not single["state"]["positions"]
    assert "rt=20.62bps" in single["state"]["recent_gate_rejections"][0]["detail"]


def test_cex_dex_stress_switch_charges_extra_margin_and_keeps_protective_exit(tmp_path: Path) -> None:
    config = {"max_slots": 1, "switch_uplift_apr_pct": 5.0}
    opened = _stress_tick(tmp_path, {"BTC": 100}, slot_notional_usd=2000, **config)
    assert opened["state"]["positions"]["BTC"]["margin_locked_usd"] == 2000.0
    # Moving $2k -> $8k consumes ~$600/year of idle income. The resulting ~$2k/year uplift
    # cannot pay the $6.10 switch floor within 24h, although both pairs pay on their own.
    _stress_tick(tmp_path, {"BTC": 30}, hour=16, **config)
    held = _stress_tick(tmp_path, {"BTC": 30, "ETH": 40}, hour=32, **config)
    assert held["state"]["positions"]["BTC"]["payback_achieved"]
    assert not held["trades_this_tick"]
    switched = _stress_tick(tmp_path, {"BTC": 30, "ETH": 65}, hour=33, **config)
    assert set(switched["state"]["positions"]) == {"ETH"}
    assert [t["action"] for t in switched["trades_this_tick"]] == ["CLOSE", "OPEN"]
    stopped = _stress_tick(tmp_path, {"ETH": -100}, hour=34, **config)
    assert not stopped["state"]["positions"]
    assert stopped["trades_this_tick"][0]["action"] == "CLOSE"


def test_cex_dex_stress_does_not_credit_an_unsettled_cex_coupon(tmp_path: Path) -> None:
    # Short OKX at 180%, long HL at zero. A 6h horizon after settlement contains no OKX coupon.
    config = {"cex_apr": 180.0, "default_expected_half_life_hours": 6.0, "use_discrete_settlement_accrual": True}
    after = _stress_tick(tmp_path / "after", {"BTC": -180}, hour=1, **config)
    assert not after["state"]["positions"]
    assert after["state"]["recent_gate_rejections"][0]["reason"] == "roe_hurdle"
    before = _stress_tick(tmp_path / "before", {"BTC": -180}, hour=0, **config)
    assert "BTC" in before["state"]["positions"]
