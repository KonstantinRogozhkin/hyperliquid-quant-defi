"""Paper exits pay what the market charges: options cross the spread, HIP-3 markets pay their own fee tier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.apps.hip3_equity_rv.config import Hip3EquityRvConfig
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp.engine import _exit_fill_px
from hl_quant.apps.options_vrp.pricing import OptionQuote

T0 = 1_797_600_000_000
DAY = 86_400_000


def _quote(name: str, strike: float, kind: str, *, bid: float | None, mark: float, ask: float | None, dte: float) -> OptionQuote:
    return OptionQuote(
        instrument_name=name, underlying="BTC", expiry_ms=T0 + int(dte * DAY), strike=strike, option_type=kind,
        underlying_price=50_000.0, mark_iv_pct=50.0, mark_price_usd=mark, bid_price_usd=bid, ask_price_usd=ask,
        open_interest=500.0, dte_days=dte, delta=0.2 if kind == "C" else -0.2,
    )


@pytest.mark.parametrize(
    ("qty", "bid", "ask", "expected"),
    [(1.0, 90.0, 110.0, 90.0), (-1.0, 90.0, 110.0, 110.0), (1.0, None, 110.0, 100.0), (-1.0, 90.0, None, 100.0)],
)
def test_exit_price_is_the_side_that_is_crossed(qty: float, bid: float | None, ask: float | None, expected: float) -> None:
    quote = _quote("X", 50_000.0, "C", bid=bid, mark=100.0, ask=ask, dte=1.0)
    assert _exit_fill_px({"qty": qty, "mark_price_usd": 77.0}, quote) == expected
    assert _exit_fill_px({"qty": qty, "mark_price_usd": 77.0}, None) == 77.0


def test_gamma_pin_exit_buys_shorts_at_the_ask_and_sells_wings_at_the_bid(tmp_path: Path) -> None:
    dte = 0.4  # inside the 0.5 day gamma pin: the structure is closed at this tick
    legs = [("C52", 52_000.0, "C", -1.0, 80.0, 100.0, 130.0), ("C55", 55_000.0, "C", 1.0, 10.0, 20.0, 40.0),
            ("P48", 48_000.0, "P", -1.0, 70.0, 90.0, 120.0), ("P45", 45_000.0, "P", 1.0, 5.0, 15.0, 30.0)]
    position = {"coin": "BTC", "regime": "short_vrp", "structure_id": "BTC:short_vrp:1", "underlying": "BTC",
                "expiry_ms": T0 + int(dte * DAY), "last_spot_px": 50_000.0, "delta": 0.0}
    state: dict[str, Any] = {
        "strategy_id": "options_vrp_paper", "starting_capital_usd": 50_000.0, "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0, "cash_usd": 50_155.0, "perp_hedges": {}, "dd_stop_halted": False,
        "last_tick_ms": T0 - 3_600_000,
        "positions": [
            {**position, "instrument_name": n, "strike": k, "option_type": t, "qty": q, "entry_price_usd": m, "mark_price_usd": m}
            for n, k, t, q, _, m, _ in legs
        ],
    }
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    chain = [_quote(n, k, t, bid=b, mark=m, ask=a, dte=dte) for n, k, t, _, b, m, a in legs]
    cfg = OptionsVrpConfig(underlyings=("BTC",), tier0_idle_apr_pct=0.0, option_fee_bps=0.0)
    out = run_options_vrp_paper_tick(
        None, state_dir=tmp_path, cfg=cfg, now_ms=T0, chains_by_coin={"BTC": chain},
        closes_by_coin={"BTC": [50_000.0] * 40}, funding_rates_by_coin={"BTC": 0.0},
    )["state"]
    assert out["positions"] == []
    # Shorts back at 130 + 120, wings sold at 10 + 5. At the marks it would have been 190 - 35 = 155.
    assert out["cash_usd"] == pytest.approx(50_155.0 - 250.0 + 15.0, abs=0.01)


def test_equity_rv_charges_the_standard_fee_where_there_is_no_growth_mode() -> None:
    cfg = Hip3EquityRvConfig()
    assert cfg.cost_rate("xyz:NVDA") == pytest.approx((0.3 + 2.5) / 1e4)
    assert cfg.cost_rate("xyz:GOLD") == cfg.cost_rate("xyz:MSTR") == pytest.approx((3.0 + 2.5) / 1e4)
