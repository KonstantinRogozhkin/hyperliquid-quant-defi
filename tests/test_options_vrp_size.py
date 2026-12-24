"""Size of the options VRP sleeve: condor notional, whole Deribit lots, and a separate track for every rule set."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp import engine as vrp
from hl_quant.apps.options_vrp.pricing import OptionQuote, bs_price_and_delta
from hl_quant.autopilot.sleeve_metrics import _read_sleeve_tick_returns_with_dt
from hl_quant.autopilot.sleeve_quality import _read_sleeve_epoch_start_equity_usd
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY

H = 3_600_000
DAY = 24 * H
NOW = int(datetime(2026, 12, 24, 21, 21, tzinfo=timezone.utc).timestamp() * 1000)
EXPIRY = int(datetime(2026, 12, 26, 8, tzinfo=timezone.utc).timestamp() * 1000)
SPOT = {"BTC": 48_400.0, "ETH": 1_544.0}
STEP = {"BTC": 500.0, "ETH": 20.0}


def _chains(ts: int, move: float = 1.0, *, expiry: int = EXPIRY, iv: float = 52.0) -> dict[str, list[OptionQuote]]:
    out: dict[str, list[OptionQuote]] = {}
    dte = (expiry - ts) / DAY
    for coin, spot0 in SPOT.items():
        spot, mid = spot0 * move, round(spot0 / STEP[coin])
        out[coin] = []
        for k in [(mid + i) * STEP[coin] for i in range(-25, 26)] if dte > 0 else []:
            for kind in "CP":
                px, delta = bs_price_and_delta(spot, k, dte / 365.0, iv / 100.0, kind)
                name = f"{coin}-{expiry}-{int(k)}-{kind}"
                out[coin].append(OptionQuote(name, coin, expiry, k, kind, spot, iv, px, px * 0.98, px * 1.02, 100.0, dte, delta))
    return out


def _closes(rv_pct: float, move: float = 1.0) -> dict[str, list[float]]:
    step = rv_pct / 100.0 / math.sqrt(8760.0)
    return {c: [s * move * (1.0 + (step / 2 if i % 2 else -step / 2)) for i in range(78)] for c, s in SPOT.items()}


def _tick(path: Path, ts: int, *, rv: float, move: float = 1.0, cfg: OptionsVrpConfig | None = None, **chain: Any) -> dict[str, Any]:
    return run_options_vrp_paper_tick(
        None, state_dir=path, cfg=cfg or OptionsVrpConfig(), now_ms=ts, chains_by_coin=_chains(ts, move, **chain),
        closes_by_coin=_closes(rv, move), funding_rates_by_coin={},
    )["state"]  # fmt: skip


def test_a_gap_costs_no_more_than_the_stated_share_of_nav(tmp_path: Path) -> None:
    for move in (0.8, 0.9, 1.1, 1.2):
        path = tmp_path / str(move)
        opened = _tick(path, NOW, rv=20.0)
        assert {p["regime"] for p in opened["positions"]} == {"short_vrp"} and len(opened["positions"]) == 8
        short = sum(-p["qty"] * SPOT[p["underlying"]] for p in opened["positions"] if p["qty"] < 0.0)
        assert short / opened["equity_usd"] < 5.0  # the wings of this chain are narrow; at 0.50 it was close to 30x
        gap = _tick(path, NOW + H, rv=20.0, move=move)
        assert -0.09 < gap["equity_usd"] / opened["equity_usd"] - 1.0 < 0.0  # 8% of wings, the hedge and the fees


def test_every_new_leg_is_a_whole_number_of_deribit_lots(tmp_path: Path) -> None:
    for rv, regime in ((20.0, "short_vrp"), (90.0, "long_gamma")):
        positions = _tick(tmp_path / regime, NOW, rv=rv)["positions"]
        assert {p["regime"] for p in positions} == {regime} and {p["underlying"] for p in positions} == {"BTC", "ETH"}
        for p in positions:
            lots = abs(p["qty"]) / {"BTC": 0.1, "ETH": 1.0}[p["underlying"]]
            assert lots >= 1.0 and lots == pytest.approx(round(lots))


def test_a_budget_below_one_lot_opens_nothing_and_says_so(tmp_path: Path) -> None:
    cfg = OptionsVrpConfig(starting_capital_usd=1_000.0)  # $40 of risk per coin, a BTC lot needs over $100
    assert vrp._lot_qty(cfg, "BTC", 0.7222) == 0.7 and vrp._lot_qty(cfg, "ETH", 19.5658) == 19.0
    assert vrp._lot_qty(cfg, "BTC", 0.3) == 0.3  # 0.3 / 0.1 is 2.9999999999999996
    state = _tick(tmp_path, NOW, rv=20.0, cfg=cfg)
    assert not [p for p in state["positions"] if p["underlying"] == "BTC"]
    assert state["vrp_snapshot"]["BTC"]["gate_ok"] and state["vrp_snapshot"]["BTC"]["below_min_size"]


def test_site_text_states_the_configured_size() -> None:
    mandate = STRATEGY_REGISTRY.get("options_vrp_paper").mandate
    assert mandate is not None
    assert mandate.max_leverage.startswith(f"{OptionsVrpConfig().max_nav_margin_util:.0%} of NAV at risk")


def _production_state(path: Path) -> dict[str, Any]:
    """State and ticks of the former rules: no ``config_hash``, straddles in fractions of a lot."""
    legs = [
        {"coin": c, "regime": "long_gamma", "structure_id": f"{c}:long_gamma:1", "instrument_name": f"{c}-{EXPIRY}-{int(k)}-{kind}",
         "underlying": c, "expiry_ms": EXPIRY, "strike": k, "option_type": kind, "qty": q, "entry_price_usd": px, "mark_price_usd": px,
         "last_spot_px": SPOT[c], "net_pnl_usd": 0.0, "entry_iv_pct": 52.0, "delta": 0.5 if kind == "C" else -0.5}
        for c, k, q, px in (("ETH", 1_560.0, 19.5658, 25.0), ("BTC", 48_000.0, 0.7222, 700.0)) for kind in "CP"
    ]  # fmt: skip
    state = {
        "strategy_id": "options_vrp_paper", "starting_capital_usd": 50_000.0, "equity_usd": 49_636.67, "hwm_equity_usd": 49_900.0,
        "share_price": 0.99, "return_pct": -0.7267, "max_drawdown_pct": 3.2306, "cash_usd": 47_650.0, "positions": legs,
        "perp_hedges": {}, "cum_costs_usd": 2_144.9, "closed_condors_count": 25, "dd_stop_halted": False, "last_tick_ms": NOW - H,
    }  # fmt: skip
    path.mkdir()
    (path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    pd.DataFrame(
        [{"tick_ms": NOW - k * H, "equity_usd": 50_000.0 - 40.0 * (k % 9), "return_pct": 0.0, "max_drawdown_pct": 3.2, "open_legs": 4,
          "dd_stop_halted": False} for k in range(40, 0, -1)]
    ).to_parquet(path / "ticks.parquet", index=False)  # fmt: skip
    return state


def test_open_straddles_live_on_and_the_new_size_gets_its_own_track(tmp_path: Path) -> None:
    path = tmp_path / "vrp"
    old = _production_state(path)
    state = _tick(path, NOW, rv=60.0)
    assert [p["qty"] for p in state["positions"]] == [p["qty"] for p in old["positions"]]
    assert state["track"]["config_hash"] == vrp.LEGACY_CONFIG_HASH and state["closed_tracks"] == []
    assert state["track"]["return_pct"] == state["return_pct"]

    # The straddles expire; a condor of the new size opens on the next series, and only then the new track begins.
    after, later = EXPIRY + H, EXPIRY + 3 * DAY
    state = _tick(path, after, rv=20.0, expiry=later)
    assert {p["regime"] for p in state["positions"]} == {"short_vrp"}
    (closed,) = state["closed_tracks"]
    assert closed["config_hash"] == vrp.LEGACY_CONFIG_HASH and closed["start_equity_usd"] == 50_000.0 and closed["ended_ms"] == after
    track = state["track"]
    assert track["started_ms"] == after and track["start_equity_usd"] == closed["end_equity_usd"]
    assert track["config_hash"] == state["config_hash"] != vrp.LEGACY_CONFIG_HASH
    assert -1.0 < track["return_pct"] < 0.0  # the entry costs of the new condors belong to the new track
    assert state["hwm_equity_usd"] >= old["hwm_equity_usd"]  # the stop keeps its peak

    for k in range(1, 5):
        state = _tick(path, after + k * H, rv=20.0, expiry=later)
    assert state["track"]["started_ms"] == after and len(state["closed_tracks"]) == 1
    ticks = pd.read_parquet(path / "ticks.parquet")
    assert len(ticks) == 40 + 1 + 5 and ticks["config_hash"].notna().all()
    assert ticks.groupby("config_hash").size().to_dict() == {vrp.LEGACY_CONFIG_HASH: 41, state["config_hash"]: 5}
    # Portfolios that hold the sleeve estimate its return and risk from the new track only.
    returns, _ = _read_sleeve_tick_returns_with_dt(path / "ticks.parquet")
    assert len(returns) == 4
    assert _read_sleeve_epoch_start_equity_usd(path / "ticks.parquet") == ticks["equity_usd"].iloc[-5]


def test_a_new_book_starts_with_one_track(tmp_path: Path) -> None:
    state = _tick(tmp_path, NOW, rv=60.0)
    assert state["closed_tracks"] == [] and state["track"]["started_ms"] == NOW
    assert state["track"]["config_hash"] == state["config_hash"] == pd.read_parquet(tmp_path / "ticks.parquet")["config_hash"].iloc[0]
