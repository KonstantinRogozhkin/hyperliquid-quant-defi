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
