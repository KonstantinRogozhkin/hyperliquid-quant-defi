"""Offline unit tests for the short-dated options VRP paper sleeve."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp.pricing import (
    OptionQuote,
    bs_price_and_delta,
    compute_realized_vol_pct,
    parse_deribit_instrument,
)


def _sample_chain(now_ms: int, iv_pct: float = 55.0) -> list[OptionQuote]:
    exp_ms = now_ms + 3 * 86_400_000
    spot = 50_000.0
    return [
        OptionQuote("BTC-21DEC26-50000-C", "BTC", exp_ms, 50_000.0, "C", spot, iv_pct, 1200.0, 1180.0, 1220.0, 50.0, 3.0, 0.50),
        OptionQuote("BTC-21DEC26-50000-P", "BTC", exp_ms, 50_000.0, "P", spot, iv_pct, 1190.0, 1170.0, 1210.0, 50.0, 3.0, -0.50),
        OptionQuote("BTC-21DEC26-52000-C", "BTC", exp_ms, 52_000.0, "C", spot, iv_pct, 420.0, 410.0, 430.0, 60.0, 3.0, 0.22),
        OptionQuote("BTC-21DEC26-55000-C", "BTC", exp_ms, 55_000.0, "C", spot, iv_pct, 80.0, 75.0, 85.0, 40.0, 3.0, 0.05),
        OptionQuote("BTC-21DEC26-48000-P", "BTC", exp_ms, 48_000.0, "P", spot, iv_pct, 410.0, 400.0, 420.0, 60.0, 3.0, -0.22),
        OptionQuote("BTC-21DEC26-45000-P", "BTC", exp_ms, 45_000.0, "P", spot, iv_pct, 70.0, 65.0, 75.0, 40.0, 3.0, -0.05),
    ]


def _flat_closes(n: int = 40, base: float = 50_000.0) -> list[float]:
    return [base * (1.0 + (0.001 if i % 2 == 0 else -0.001)) for i in range(n)]


def test_bs_price_and_delta_call_put_parity() -> None:
    c_px, c_d = bs_price_and_delta(50_000.0, 50_000.0, 7.0 / 365.0, 0.50, "C")
    p_px, p_d = bs_price_and_delta(50_000.0, 50_000.0, 7.0 / 365.0, 0.50, "P")
    assert c_px == pytest.approx(p_px, rel=1e-6)
    assert c_d - p_d == pytest.approx(1.0, rel=1e-6)
    assert 0.45 < c_d < 0.55


def test_parse_deribit_instrument_and_rv() -> None:
    parsed = parse_deribit_instrument("BTC-20DEC26-43500-P")
    assert parsed is not None
    assert parsed.underlying == "BTC"
    assert parsed.strike == 43500.0
    assert parsed.option_type == "P"
    assert parse_deribit_instrument("INVALID") is None

    rv = compute_realized_vol_pct(_flat_closes())
    assert rv is not None and 10.0 < rv < 30.0


def test_options_vrp_opens_winged_condor_and_persists(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0)
    res = run_options_vrp_paper_tick(
        None,
        state_dir=tmp_path / "vrp",
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=55.0)},
        closes_by_coin={"BTC": _flat_closes()},
    )
    assert res["status"] == "ok"
    st = res["state"]
    assert len(st["positions"]) == 4  # short C, long C wing, short P, long P wing
    assert st["cum_premium_usd"] > 0.0
    assert (tmp_path / "vrp" / "state.json").is_file()
    assert (tmp_path / "vrp" / "ticks.parquet").is_file()

    # Duplicate tick within interval is skipped
    dup = run_options_vrp_paper_tick(None, state_dir=tmp_path / "vrp", cfg=cfg, now_ms=t0 + 60_000)
    assert dup["status"] == "duplicate_tick_skipped"


def test_options_vrp_skips_when_vrp_spread_below_gate(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0)
    res = run_options_vrp_paper_tick(
        None,
        state_dir=tmp_path / "vrp_low",
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=20.0)},
        closes_by_coin={"BTC": _flat_closes()},
    )
    assert res["state"]["positions"] == []
    assert res["state"]["vrp_snapshot"]["BTC"]["gate_ok"] is False


def test_options_vrp_hard_dd_stop_flattens_book(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0, max_dd_stop_pct=5.0)
    run_options_vrp_paper_tick(
        None,
        state_dir=tmp_path / "vrp_dd",
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=55.0)},
        closes_by_coin={"BTC": _flat_closes()},
    )
    # Blow up short call mark price to trigger > 5% trailing DD
    shock = _sample_chain(t0 + 3_600_000, iv_pct=85.0)
    shock[2] = OptionQuote("BTC-21DEC26-52000-C", "BTC", shock[2].expiry_ms, 52_000.0, "C", 50_000.0, 85.0, 2_500.0, 2_450.0, 2_550.0, 60.0, 2.9, 0.70)
    res2 = run_options_vrp_paper_tick(
        None,
        state_dir=tmp_path / "vrp_dd",
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        chains_by_coin={"BTC": shock},
        closes_by_coin={"BTC": _flat_closes()},
    )
    assert res2["state"]["dd_stop_halted"] is True
    assert res2["state"]["positions"] == []
    assert res2["state"]["perp_hedges"] == {}


def _volatile_closes(n: int = 40, base: float = 50_000.0) -> list[float]:
    return [base * (1.0 + (0.004 if i % 2 == 0 else -0.004)) for i in range(n)]


def test_options_vrp_opens_long_gamma_straddle_when_iv_cheap(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(
        underlyings=("BTC",),
        starting_capital_usd=50_000.0,
        enable_long_gamma=True,
        long_gamma_max_premium_nav_share=0.04,
    )
    res = run_options_vrp_paper_tick(
        None,
        state_dir=tmp_path / "vrp_lg",
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=45.0)},
        closes_by_coin={"BTC": _volatile_closes()},
    )
    assert res["status"] == "ok"
    st = res["state"]
    snap = st["vrp_snapshot"]["BTC"]
    assert snap["gate_ok"] is False
    assert snap["long_gamma_gate_ok"] is True
    assert snap["active_regime"] == "long_gamma"
    assert len(st["positions"]) == 2
    assert all(p["qty"] > 0.0 and p["regime"] == "long_gamma" for p in st["positions"])
    total_prem = sum(p["qty"] * p["entry_price_usd"] for p in st["positions"])
    assert total_prem <= 50_000.0 * 0.04 + 1.0


def test_options_vrp_long_gamma_disabled_stays_flat(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0, enable_long_gamma=False)
    res = run_options_vrp_paper_tick(
        None,
        state_dir=tmp_path / "vrp_lg_off",
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=45.0)},
        closes_by_coin={"BTC": _volatile_closes()},
    )
    assert res["state"]["positions"] == []
    assert res["state"]["vrp_snapshot"]["BTC"]["long_gamma_gate_ok"] is False
    assert res["state"]["vrp_snapshot"]["BTC"]["active_regime"] == "flat"


def test_options_vrp_long_gamma_delta_hedge_captures_gamma_swing(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0, delta_hedge_band_usd=100.0)
    d = tmp_path / "vrp_gamma_scalp"
    run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=45.0)},
        closes_by_coin={"BTC": _volatile_closes()},
    )
    exp_ms = t0 + 3 * 86_400_000
    # Spot rallies to 51,000 -> call delta rises, put delta shrinks -> engine sells perp hedge
    up_chain = [
        OptionQuote("BTC-21DEC26-50000-C", "BTC", exp_ms, 50_000.0, "C", 51_000.0, 45.0, 1750.0, 1730.0, 1770.0, 50.0, 2.9, 0.72),
        OptionQuote("BTC-21DEC26-50000-P", "BTC", exp_ms, 50_000.0, "P", 51_000.0, 45.0, 740.0, 720.0, 760.0, 50.0, 2.9, -0.28),
    ]
    res_up = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        chains_by_coin={"BTC": up_chain},
        closes_by_coin={"BTC": [*_volatile_closes(), 51_000.0]},
    )
    assert res_up["state"]["perp_hedges"]["BTC"]["qty"] < 0.0
    # Spot drops back to 50,000 -> short perp hedge locks in positive hedge PnL
    res_back = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 7_200_000,
        chains_by_coin={"BTC": _sample_chain(t0, iv_pct=45.0)},
        closes_by_coin={"BTC": _volatile_closes()},
    )
    assert res_back["state"]["cum_hedge_pnl_usd"] > 0.0


def _calendar_chain(now_ms: int, *, front_iv: float = 55.0, back_iv: float = 38.0) -> list[OptionQuote]:
    front_exp = now_ms + 3 * 86_400_000
    back_exp = now_ms + 21 * 86_400_000
    spot = 50_000.0
    return [
        OptionQuote("BTC-21DEC26-50000-C", "BTC", front_exp, 50_000.0, "C", spot, front_iv, 1000.0, 980.0, 1020.0, 50.0, 3.0, 0.50),
        OptionQuote("BTC-21DEC26-50000-P", "BTC", front_exp, 50_000.0, "P", spot, front_iv, 990.0, 970.0, 1010.0, 50.0, 3.0, -0.50),
        OptionQuote("BTC-08JAN27-50000-C", "BTC", back_exp, 50_000.0, "C", spot, back_iv, 2100.0, 2060.0, 2140.0, 50.0, 21.0, 0.52),
        OptionQuote("BTC-08JAN27-50000-P", "BTC", back_exp, 50_000.0, "P", spot, back_iv, 2050.0, 2010.0, 2090.0, 50.0, 21.0, -0.48),
    ]


def _mid_closes(n: int = 40, base: float = 50_000.0) -> list[float]:
    # ~52% annualized RV so front IV (55) is neutral vs RV while front-back term spread is +17 vol pts
    return [base * (1.0 + (0.0029 if i % 2 == 0 else -0.0029)) for i in range(n)]


def test_options_vrp_opens_calendar_spread_and_paired_closeout_on_front_expiry(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(
        underlyings=("BTC",),
        starting_capital_usd=50_000.0,
        enable_calendar_spread=True,
        calendar_min_term_spread_vol_pts=12.0,
        calendar_max_debit_nav_share=0.04,
    )
    d = tmp_path / "vrp_cal"
    res1 = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _calendar_chain(t0, front_iv=55.0, back_iv=38.0)},
        closes_by_coin={"BTC": _mid_closes()},
    )
    assert res1["status"] == "ok"
    st1 = res1["state"]
    snap = st1["vrp_snapshot"]["BTC"]
    assert snap["gate_ok"] is False
    assert snap["long_gamma_gate_ok"] is False
    assert snap["calendar_gate_ok"] is True
    assert snap["term_spread_pts"] == pytest.approx(17.0, abs=0.1)
    assert snap["active_regime"] == "calendar_spread"
    assert len(st1["positions"]) == 2
    assert {p["regime"] for p in st1["positions"]} == {"calendar_spread"}
    front_leg = next(p for p in st1["positions"] if p["qty"] < 0.0)
    back_leg = next(p for p in st1["positions"] if p["qty"] > 0.0)
    net_debit = (back_leg["entry_price_usd"] - front_leg["entry_price_usd"]) * back_leg["qty"]
    assert net_debit <= 50_000.0 * 0.04 + 1.0

    # Advance past front expiry with flat term structure -> paired closeout must close the back leg too!
    t_exp = t0 + 3 * 86_400_000 + 60_000
    back_only_chain = [
        OptionQuote("BTC-08JAN27-50000-C", "BTC", t0 + 21 * 86_400_000, 50_000.0, "C", 50_000.0, 40.0, 2000.0, 1980.0, 2020.0, 50.0, 18.0, 0.50),
        OptionQuote("BTC-08JAN27-50000-P", "BTC", t0 + 21 * 86_400_000, 50_000.0, "P", 50_000.0, 40.0, 1990.0, 1970.0, 2010.0, 50.0, 18.0, -0.50),
    ]
    res2 = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t_exp,
        chains_by_coin={"BTC": back_only_chain},
        closes_by_coin={"BTC": _mid_closes()},
    )
    assert res2["state"]["positions"] == []
    assert res2["state"]["closed_condors_count"] == 1
    assert res2["state"]["cum_costs_usd"] > st1["cum_costs_usd"]
