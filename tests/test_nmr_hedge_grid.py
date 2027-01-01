"""Counter-NMR V3 Grid: V3 whose NMR and Bear CTA shorts are closed in steps on the way down and refilled on the way up."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from itertools import pairwise
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from hl_quant.api.app import create_app
from hl_quant.apps.nmr_hedge import MarketPanel, NmrHedgeConfig, compute_live_target_positions, run_backtest, run_paper_tick
from hl_quant.apps.nmr_hedge.paper_ledger import _config_fingerprint
from hl_quant.apps.nmr_hedge.price_grid import PriceGrid
from tests.test_nmr_hedge import _make_panel
from tests.test_nmr_hedge_v3 import H5, V3, _job_config

GRID = "nmr_hedge_v3_grid_paper"
CFG = NmrHedgeConfig(
    nmr_hedge_mode="funding_gated_reserve", bybit_floor_headroom_mult=3.0, bybit_reserve_proxy_surplus_mult=2.0, grid_steps=6
)


def _close(nmr: float, index: float = 1.0) -> dict[str, float]:
    return {"NMR": nmr, "BTC": 50_000.0 * index, "ETH": 2_000.0 * index, "SOL": 100.0 * index}


def _falling_market(bars: int) -> MarketPanel:
    """NMR swings down and back while BTC, ETH and SOL slide, so that the Bear CTA opens and its grid moves."""
    t = np.arange(bars)
    slide = np.exp(-0.0016 * t)
    return _make_panel(
        bars,
        nmr_prices=7.0 * np.exp(-0.25 * np.sin(t / 25.0) ** 2 - 0.0003 * t),
        maj_prices={"BTC": 50_000.0 * slide, "ETH": 2_000.0 * slide, "SOL": 100.0 * slide},
    )


def test_job_is_v3_plus_the_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v3, grid = _job_config(V3, tmp_path, monkeypatch), _job_config(GRID, tmp_path, monkeypatch)
    assert {k: v for k, v in vars(grid).items() if v != getattr(v3, k)} == {"grid_steps": 6, "cache_dir": grid.cache_dir}
    assert grid.cache_dir.name == "hl_nmr_hedge_v3_grid"
    # A new fingerprint makes the running book refuse its next tick: change it only together with a new forward.
    assert _config_fingerprint(grid) == "85a581dbf172f8ab"
    assert _config_fingerprint(replace(grid, grid_step_log=0.1)) != _config_fingerprint(grid)


def test_nmr_levels_need_a_whole_step_in_either_direction() -> None:
    grid, seen = PriceGrid(CFG), []
    for px in (10.0, 9.6, 9.5, 9.7, 9.5, 9.99, 10.0, 5.0, 7.5, 7.9, 30.0):
        grid.advance(_close(px))
        seen.append(grid.nmr_level)
    #               start  -4%  -5%  back a bit  again  almost  home  crash: the last step  up  up  above the start
    assert seen == [0, 0, 1, 1, 1, 1, 0, 6, 6, 5, 0]
    grid.nmr_level = 6
    assert grid.nmr_share == 0.5


def test_bear_grid_starts_over_with_every_episode() -> None:
    panel = _falling_market(400)
    short = compute_live_target_positions(panel, CFG, bybit_equity_usd=1_500.0, hl_equity_usd=709.0)
    flat = replace(short, bear_targets_short_qty={c: 0.0 for c in short.bear_targets_short_qty})
    full = short.bear_targets_notional_usd["BTC"]
    assert full > 0.0

    grid, left = PriceGrid(CFG), []
    for index, signal in ((1.0, flat), (0.8, short), (0.8 * 0.9, short), (0.8, short), (0.4, short), (0.4, flat), (0.3, short)):
        left.append(grid.step(_close(7.0, index), signal, 1_500.0).bear_targets_notional_usd["BTC"] / full)
    # no short | entry at the close of a falling bar: full | two steps lower | refilled | all taken | exit | a new entry: full
    assert left == pytest.approx([0.0, 1.0, 4 / 6, 1.0, 0.0, 0.0, 1.0], abs=0.01)
    assert grid.bear_index == 1.0


def test_grid_only_makes_targets_smaller_and_is_repeatable() -> None:
    panel = _falling_market(400)
    full = compute_live_target_positions(panel, CFG, bybit_equity_usd=1_500.0, hl_equity_usd=709.0)
    grid = PriceGrid(CFG)
    grid.advance(_close(7.0))
    grid.advance(_close(5.0))
    before = replace(grid)
    once, twice = grid.apply(full, 1_500.0), grid.apply(full, 1_500.0)
    assert once == twice and grid == before  # asking for targets changes nothing
    assert once.nmr_target_short_qty == 42.0 < full.nmr_target_short_qty  # half of 84.1 in whole lots
    assert once.nmr_target_notional_usd == pytest.approx(42.0 * full.nmr_mark_price)
    assert once.nmr_squeeze_mult_to_liq is not None and full.nmr_squeeze_mult_to_liq is not None
    assert once.nmr_squeeze_mult_to_liq > full.nmr_squeeze_mult_to_liq
    capped = replace(full, nmr_target_short_qty=10.0)
    assert grid.apply(capped, 1_500.0).nmr_target_short_qty == 10.0  # the margin reserve still rules
    assert PriceGrid(replace(CFG, grid_steps=0)).apply(full, 1_500.0) is full


def test_ticks_one_by_one_a_catch_up_and_the_backtest_agree(tmp_path: Path) -> None:
    """The worker restarts between bars and sometimes misses some: the grid must come out of ``state.json`` the same."""
    panel, n = _falling_market(420), 120
    start = 420 - n

    def upto(bars: int) -> MarketPanel:
        frames = ("open_4h", "high_4h", "low_4h", "close_4h", "funding_4h")
        return replace(panel, **{f: getattr(panel, f).iloc[:bars] for f in frames})

    books: dict[str, dict[str, Any]] = {}
    for name, steps in (("each bar", range(start, 421)), ("catch-up", (start, start + 50, 420))):
        cfg = replace(CFG, cache_dir=tmp_path / name)
        for bars in steps:
            books[name] = run_paper_tick(cfg, panel=upto(bars))
    one, late = books["each bar"], books["catch-up"]
    assert one["grid"] == late["grid"] and one["bybit"] == late["bybit"] and one["hyperliquid"] == late["hyperliquid"]
    assert one["grid"]["bear_index"] < 0.95 and one["grid"]["anchor_px"] == panel.close_4h["NMR"].iloc[start - 1]

    again = run_paper_tick(replace(CFG, cache_dir=tmp_path / "each bar"), panel=panel)
    assert again["bars_processed"] == 0
    assert (again["grid"], again["last_decision"]) == (one["grid"], one["last_decision"])


def test_backtest_takes_profit_on_the_way_down_and_refills() -> None:
    wave = 7.0 * np.exp(-0.35 * (1.0 - np.cos(np.arange(720) * 2.0 * np.pi / 180.0)) / 2.0)  # four falls by 30% and back
    plain, grid = (run_backtest(_make_panel(720, nmr_prices=wave), cfg).summary for cfg in (replace(CFG, grid_steps=0), CFG))
    assert grid["avg_nmr_short_tokens"] < plain["avg_nmr_short_tokens"]
    assert grid["bybit_pnl_usd"] > plain["bybit_pnl_usd"] + 50.0  # the price ends where it began: only the swings pay
    assert grid["bybit"]["deleverage_events"] == grid["bybit"]["liquidated_bars"] == 0


@pytest.mark.parametrize("damage", [None, {}, {"anchor_px": 0.0}, {"nmr_level": 7}, {"marks": {"BTC": 1.0}}])
def test_a_running_book_without_its_grid_stops(tmp_path: Path, damage: dict[str, Any] | None) -> None:
    cfg = replace(CFG, cache_dir=tmp_path)
    run_paper_tick(cfg, panel=_falling_market(300))
    path = tmp_path / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["grid"] = {**state["grid"], **damage} if damage else damage
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="price grid"):
        run_paper_tick(cfg, panel=_falling_market(301))


def test_three_books_live_side_by_side(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nmr = np.linspace(7.0, 5.5, 200)
    for name in (H5, V3, GRID):
        cfg = _job_config(name, tmp_path, monkeypatch)
        for bars in (140, 200):
            run_paper_tick(cfg, panel=_make_panel(bars, nmr_prices=nmr[:bars]))
    root = tmp_path / "paper"
    states = {d: json.loads((root / d / "state.json").read_text(encoding="utf-8")) for d in ("hl_nmr_hedge", "hl_nmr_hedge_v3", "hl_nmr_hedge_v3_grid")}
    assert ["grid" in s for s in states.values()] == [False, False, True]  # the other books keep their format
    shorts = [-s["bybit"]["positions_qty"]["NMR"] for s in states.values()]
    assert shorts == [84.1, 84.1, 77.1]  # one step of the grid taken

    client = TestClient(create_app(data_root=root))
    row = next(r for r in client.get("/api/v1/analytics").json()["leaderboard"] if r["id"] == GRID)
    assert row["is_experimental"] is True
    payload = client.get(f"/api/v1/nmr-hedge?strategy={GRID}").json()
    assert payload["grid"]["nmr_level"] == states["hl_nmr_hedge_v3_grid"]["grid"]["nmr_level"] > 0
    assert "grid" not in client.get("/api/v1/nmr-hedge").json()
    assert client.get(f"/api/v1/strategies/{GRID}").json()["updates"][0]["title_en"].startswith("Counter-NMR V3 Grid")


def test_bear_entry_and_exit_do_not_depend_on_when_the_worker_ran(tmp_path: Path) -> None:
    """The latest signal must not open or close an episode before the bars in between are replayed (review of #571)."""
    t = np.arange(480)
    wave = np.exp(-0.0022 * np.minimum(t, 420) + 0.0045 * np.clip(t - 420, 0, None))  # a downtrend that turns: the CTA flickers
    panel = _make_panel(480, maj_prices={"BTC": 50_000.0 * wave, "ETH": 2_000.0 * wave, "SOL": 100.0 * wave})
    frames = ("open_4h", "high_4h", "low_4h", "close_4h", "funding_4h")

    def run(name: str, stops: Iterable[int]) -> list[dict[str, Any]]:
        cfg = replace(CFG, cache_dir=tmp_path / name)
        return [run_paper_tick(cfg, panel=replace(panel, **{f: getattr(panel, f).iloc[:b] for f in frames})) for b in stops]

    each = run("each bar", range(425, 481))
    index = [book["grid"]["bear_index"] for book in each]
    entries = [b for a, b in pairwise(index) if a is None and b is not None]
    assert entries == [1.0, 1.0, 1.0]  # every entry is the start of its own grid
    assert sum(b is None and a is not None for a, b in pairwise(index)) == 4

    for name, stops in (("two days late", (*range(425, 480, 12), 480)), ("a week late", (425, 480))):
        late = run(name, stops)[-1]
        assert late["grid"] == each[-1]["grid"] and late["hyperliquid"] == each[-1]["hyperliquid"], name
