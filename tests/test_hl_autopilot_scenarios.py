"""Monte Carlo what-if runner for the Autopilot allocator (``hl_quant.hl_autopilot_scenarios``).

It must run the real allocator on simulated futures without touching the live data root or fund state,
be reproducible from its seed, and pair baseline and candidate configs on identical futures.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_autopilot_scenarios as sc
from hl_quant.autopilot.reserve_guard import QUOTE_FILE, reserve_guard

REPO = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000
T0 = 1_795_700_000_000
N_HOURS = 240


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _ticks(folder: Path, start_eq: float, drift: float, vol: float, seed: int) -> float:
    rng = np.random.default_rng(seed)
    eq, rows = start_eq, []
    for i in range(N_HOURS):
        if i:
            eq *= 1.0 + drift + vol * float(rng.standard_normal())
        rows.append({"tick_ms": T0 + i * HOUR_MS, "equity_usd": eq, "tick_costs_usd": 0.0})
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(folder / "ticks.parquet", index=False)
    return eq


def _build_paper_root(data_root: Path) -> ap.AutopilotConfig:
    """Three sleeves with 10 days of hourly ticks, BTC/ETH closes and one live allocator tick."""
    eq = _ticks(data_root / "hl_cex_dex_paper", 100_000.0, 1.2e-5, 4e-5, 1)
    _write_json(
        data_root / "hl_cex_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": eq,
            "free_cash_usd": 20_000.0,
            "swept_treasury_usd": 55_000.0,
            "reserve_apr_pct": 6.8,
            "positions": {"SOL": {"hl_notional_usd": 25_000.0, "live_net_spread_apr_pct": 9.0}},
        },
    )
    eq = _ticks(data_root / "hl_hip3_paper", 50_000.0, 4e-6, 6e-5, 2)
    _write_json(
        data_root / "hl_hip3_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": eq,
            "margin_locked_usd": 20_000.0,
            "positions": {"xyz:EWY": {"notional_usd": 15_000.0, "margin_locked_usd": 15_000.0}},
        },
    )
    eq = _ticks(data_root / "hl_xs_funding_shock_paper", 50_000.0, 4e-5, 8e-4, 3)
    _write_json(
        data_root / "hl_xs_funding_shock_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": eq,
            "margin_locked_usd": 10_000.0,
            "last_tick_ms": T0 + (N_HOURS - 1) * HOUR_MS,
            # A marked position: the allocator re-marks it with the tick's BTC mid.
            "positions": {
                "BTC": {
                    "coin": "BTC", "side": "long", "qty": 0.05, "last_mark_px": 80_000.0, "opened_ms": T0,
                    "notional_usd": 4_000.0, "margin_locked_usd": 4_000.0,
                },
            },
        },
    )
    rng = np.random.default_rng(9)
    days = [f"2026-{m:02d}-{d:02d}" for m in (10, 11) for d in range(1, 29)]
    bench: dict[str, list[dict[str, Any]]] = {}
    for coin, px in (("BTC", 90_000.0), ("ETH", 3_000.0)):
        pts = []
        for d in days:
            px *= math.exp(0.03 * float(rng.standard_normal()))
            pts.append({"date": d, "close": px})
        bench[coin] = pts
    _write_json(data_root / "hl_benchmarks" / "daily_closes.json", {"benchmarks": bench})
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        cta_universe=("BTC", "ETH"),
        max_directional_weight=0.05,
        target_weight_ewma_alpha=1.0,
        min_rebalance_interval_hours=12.0,
        max_rebalance_step_weight=0.06,
    )
    closes = {c: [float(p["close"]) for p in pts] for c, pts in bench.items()}
    market = {"closes": closes, "mids": {c: v[-1] for c, v in closes.items()}, "funding": {}}
    ap.run_autopilot_tick(data_root=data_root, cfg=cfg, now_ms=T0 + N_HOURS * HOUR_MS, market_snapshot=market)
    return cfg


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()
    }


SMALL = sc.SimSettings(paths=2, horizon_days=1.0, step_hours=4.0, seed=11, stress_paths=1, workers=1)


# --- generators ----------------------------------------------------------------------------------------------------


def test_step_buckets_compound_from_latest_tick_and_drop_partial_bucket() -> None:
    rets = [0.5, 0.01, 0.02, 0.03, 0.04]  # the oldest tick cannot fill a 2-tick bucket
    out = sc.step_buckets(rets, [2.0] * 5, step_hours=4.0)
    assert out == pytest.approx([1.01 * 1.02 - 1.0, 1.03 * 1.04 - 1.0])
    assert sc.step_buckets([0.01] * 3, None, step_hours=4.0) == pytest.approx([0.01] * 3)


def test_step_buckets_rescale_observations_longer_than_the_step() -> None:
    # Hourly observations at a half-hour step: each bucket is half an hour at the same compound rate.
    assert sc.step_buckets([0.01] * 4, [1.0] * 4, step_hours=0.5) == pytest.approx([1.01**0.5 - 1.0] * 4)
    # A bucket that overshoots the boundary (3h + 3h for a 4h step) is scaled back to 4h.
    assert sc.step_buckets([0.03, 0.03], [3.0, 3.0], step_hours=4.0) == pytest.approx([1.03 ** (2 * 4 / 6) - 1.0])


def test_time_buckets_spread_returns_over_the_calendar_grid() -> None:
    step = 4 * HOUR_MS
    # Hourly ticks closing at 1..8 h: buckets (4, 8] and (0, 4] against an anchor at 8 h.
    ends = [float(h * HOUR_MS) for h in range(1, 9)]
    out = sc.time_buckets([0.01] * 8, ends, 1.0, anchor_ms=8 * HOUR_MS, step_hours=4.0)
    assert out == pytest.approx({0: 1.01**4 - 1.0, 1: 1.01**4 - 1.0})
    # The same track seen against an anchor 4 h later: its returns move one bucket back in time.
    later = sc.time_buckets([0.01] * 8, ends, 1.0, anchor_ms=8 * HOUR_MS + step, step_hours=4.0)
    assert set(later) == {1, 2}
    # One 8 h interval spreads at its own rate over both buckets; a half-covered bucket is kept, less is not.
    spread = sc.time_buckets([0.0201], [8.0 * HOUR_MS], 8.0, anchor_ms=8 * HOUR_MS, step_hours=4.0)
    assert spread == pytest.approx({0: 1.0201**0.5 - 1.0, 1: 1.0201**0.5 - 1.0})
    assert sc.time_buckets([0.01], [8.0 * HOUR_MS], 1.0, anchor_ms=8 * HOUR_MS, step_hours=4.0) == {}


def test_joint_tracks_pair_returns_of_the_same_period(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    # The hip3 sleeve stopped ticking four hours before the others.
    path = base.data_root / "hl_hip3_paper" / "ticks.parquet"
    pd.read_parquet(path).iloc[:-4].to_parquet(path, index=False)
    rets, dts, ends = ap._read_sleeve_tick_track(path, slice_epoch=False)
    sleeves = deepcopy(base.sleeves)
    sleeves["hip3_paper"].update(full_returns=rets, full_returns_dt_hours=dts)
    tracks, short = sc.sleeve_tracks(replace(base, sleeves=sleeves), 4.0)
    assert not short and len({len(row) for row in tracks.values()}) == 1
    assert not math.isnan(tracks["cex_dex_paper"][-1]) and math.isnan(tracks["hip3_paper"][-1])
    # The column before holds each sleeve's return over the same four wall-clock hours.
    assert tracks["hip3_paper"][-2] == pytest.approx(math.prod(1.0 + r for r in rets[-4:]) - 1.0)
    cex = ap._read_sleeve_tick_track(base.data_root / "hl_cex_dex_paper" / "ticks.parquet", slice_epoch=False)[0]
    assert tracks["cex_dex_paper"][-2] == pytest.approx(math.prod(1.0 + r for r in cex[-8:-4]) - 1.0)
    # Without timestamps a track still counts, aligned to the latest observation.
    plain = deepcopy(sleeves)
    plain["hip3_paper"].update(full_returns=[0.001] * 12, full_returns_dt_hours=[4.0] * 12)
    tracks, _ = sc.sleeve_tracks(replace(base, sleeves=plain), 4.0)
    assert tracks["hip3_paper"][-12:] == pytest.approx([0.001] * 12)


def test_sleeve_drawdown_follows_simulated_equity() -> None:
    sleeves = {"cex_dex_paper": {"equity_usd": 98.0, "trailing_dd_pct": 2.0}}
    world = sc._PathWorld({"cex_dex_paper": np.array([-0.05, 0.10])}, {}, np.array([5.0, 5.0]), {}, {})
    peaks = {"cex_dex_paper": sc._start_peak(sleeves["cex_dex_paper"])}
    sc._advance_sleeves(sleeves, world, 0, 4.0, peaks)
    assert sleeves["cex_dex_paper"]["trailing_dd_pct"] == pytest.approx((1 - 0.98 * 0.95) * 100, abs=1e-3)
    sc._advance_sleeves(sleeves, world, 1, 4.0, peaks)  # back above the old peak
    assert sleeves["cex_dex_paper"]["trailing_dd_pct"] == 0.0


def test_stationary_bootstrap_is_seeded_and_in_range() -> None:
    a = sc.stationary_bootstrap(17, 200, 6.0, np.random.default_rng(3))
    b = sc.stationary_bootstrap(17, 200, 6.0, np.random.default_rng(3))
    assert (a == b).all()
    assert a.min() >= 0 and a.max() < 17
    # Mostly consecutive steps inside a block.
    assert np.mean(np.diff(a) % 17 == 1) > 0.6


def test_stress_shifts_returns_and_quotes_on_the_same_future(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    settings = replace(SMALL, horizon_days=6.0)
    calm = sc.build_world(base, settings, None, seed=5)
    stress = next(s for s in sc.DEFAULT_STRESSES if s.name == "funding_reversal")
    hit = sc.build_world(base, settings, stress, seed=5)
    days = np.arange(1, settings.steps + 1) * settings.step_hours / 24.0
    active = (days >= stress.start_day) & (days < stress.start_day + stress.duration_days)
    for name in ("cex_dex_paper", "xs_funding_shock_paper"):
        assert (hit.sleeve_returns[name][active] < calm.sleeve_returns[name][active]).all()
        assert hit.sleeve_returns[name][~active] == pytest.approx(calm.sleeve_returns[name][~active])
    # Carry quotes flip sign while the reversal lasts.
    assert (hit.quotes["cex_dex_paper"][active] < 0).all()
    assert (calm.quotes["cex_dex_paper"] > 0).all()
    crash = next(s for s in sc.DEFAULT_STRESSES if s.name == "crypto_crash")
    crashed = sc.build_world(base, settings, crash, seed=5)
    day3 = int(np.argmax(days >= 3.0))
    assert crashed.price_paths["BTC"][day3] < calm.price_paths["BTC"][day3] * 0.85


def test_price_shock_is_a_jump_at_its_start_and_skipped_beyond_the_horizon(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    base = replace(base, start_ms=(base.start_ms // sc.DAY_MS) * sc.DAY_MS)  # a UTC midnight start
    crash = next(s for s in sc.DEFAULT_STRESSES if s.name == "crypto_crash")  # -20% on day 2
    # Half a day: the crash is beyond the horizon and must not touch prices.
    short = replace(SMALL, horizon_days=0.5)
    assert sc.build_world(base, short, crash, seed=5).price_paths["BTC"] == pytest.approx(
        sc.build_world(base, short, None, seed=5).price_paths["BTC"]
    )
    # Four days: the full jump lands at day 2, on marks and on the completed daily closes.
    long = replace(SMALL, horizon_days=4.0)
    calm, hit = sc.build_world(base, long, None, seed=5), sc.build_world(base, long, crash, seed=5)
    hours = np.arange(1, long.steps + 1) * long.step_hours
    ratio = hit.price_paths["BTC"] / calm.price_paths["BTC"]
    assert ratio[hours < 48] == pytest.approx(1.0)
    assert ratio[hours >= 48] == pytest.approx(0.8)
    assert np.array(hit.day_closes["BTC"]) / np.array(calm.day_closes["BTC"]) == pytest.approx([1.0, 0.8, 0.8, 0.8, 0.8])


def test_idle_yield_counter_advances_with_the_simulated_return() -> None:
    sleeves = {
        "stat_arb_paper": {"equity_usd": 100.0, "swept_share": 0.5, "reserve_apr_pct": 8.76, "cum_idle_yield_usd": 1.0},
        "xs_funding_shock_paper": {"equity_usd": 100.0, "swept_share": 1.0, "cum_idle_yield_usd": 0.0},
    }
    world = sc._PathWorld(
        {"stat_arb_paper": np.array([0.001]), "xs_funding_shock_paper": np.array([0.0])}, {}, np.array([4.38]), {}, {}
    )
    sc._advance_sleeves(sleeves, world, 0, 4.0)
    assert sleeves["stat_arb_paper"]["cum_idle_yield_usd"] == pytest.approx(1.0 + 100 * 0.5 * 0.0876 * 4 / 8760)
    # Without a sleeve reserve rate the path's Tier-0 rate is used.
    assert sleeves["xs_funding_shock_paper"]["cum_idle_yield_usd"] == pytest.approx(100 * 0.0438 * 4 / 8760)


def test_price_paths_start_at_the_funds_accepted_cta_marks(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    last_close = base.price_history["BTC"][-1]
    anchored = replace(base, start_marks={"BTC": last_close * 1.02})
    plain = sc.build_world(replace(base, start_marks={}), SMALL, None, seed=5)
    moved = sc.build_world(anchored, SMALL, None, seed=5)
    # Same generated returns, applied from the fund's own mark instead of the daily close.
    assert moved.price_paths["BTC"] == pytest.approx(plain.price_paths["BTC"] * 1.02)
    assert moved.price_paths["ETH"] == pytest.approx(plain.price_paths["ETH"])


def test_daily_closes_follow_utc_candles_from_a_mid_day_start(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    start = (base.start_ms // sc.DAY_MS) * sc.DAY_MS + 20 * HOUR_MS  # 20:00 UTC
    base = replace(base, start_ms=start)
    settings = replace(SMALL, horizon_days=2.0)
    world = sc.build_world(base, settings, None, seed=5)
    # Steps at 00:00, 04:00, ... : the start day's candle completes at the first step.
    assert world.completed_days[:7] == [1, 1, 1, 1, 1, 1, 2]
    n_hist = len(base.price_history["BTC"])
    first = sc._market(base, world, 0, settings.step_hours)
    assert len(first["closes"]["BTC"]) == min(75, n_hist + 1)
    # At midnight the mark equals the completed day's close; prices are continuous across the boundary.
    assert first["mids"]["BTC"] == pytest.approx(world.day_closes["BTC"][0])
    assert first["closes"]["BTC"][-1] == pytest.approx(world.day_closes["BTC"][0])
    later = sc._market(base, world, 6, settings.step_hours)
    assert later["closes"]["BTC"][-2:] == pytest.approx(world.day_closes["BTC"][:2])


def test_snapshot_retries_when_a_live_input_changes_mid_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    child = root / "hl_cex_dex_paper" / "state.json"
    real_freeze = sc.freeze_inputs
    calls: list[int] = []

    def racing_freeze(data_root: Path, frozen: Path, market: dict[str, Any]) -> str:
        calls.append(1)
        out = real_freeze(data_root, frozen, market)
        if len(calls) == 1:  # a child ledger update lands after the fund checkpoint was copied
            doc = json.loads(child.read_text())
            _write_json(child, {**doc, "equity_usd": doc["equity_usd"] + 1_000.0})
        return out

    monkeypatch.setattr(sc, "freeze_inputs", racing_freeze)
    base = sc.prepare_base(root, tmp_path / "work", cfg)
    assert len(calls) == 2
    frozen_child = json.loads((base.data_root / "hl_cex_dex_paper" / "state.json").read_text())
    assert frozen_child == json.loads(child.read_text())


def _interrupt_publication(fund_dir: Path, **changes: Any) -> dict[str, Any]:
    """Leave a decided but unpublished tick behind, as a worker killed inside ``stage_tick`` would."""
    pending = fund_dir / sc.PENDING_TICK
    pending.mkdir()
    state = {**json.loads((fund_dir / "state.json").read_text()), **changes}
    _write_json(pending / "state.json", state)
    digest = hashlib.sha256((pending / "state.json").read_bytes()).hexdigest()
    _write_json(pending / "commit.json", {"state.json": digest})
    return state


def test_snapshot_recovers_a_pending_tick_in_its_copy_only(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    fund = root / "hl_autopilot"
    live_state = (fund / "state.json").read_bytes()
    decided = _interrupt_publication(fund, net_equity_usd=123_456.0, last_tick_ms=T0 + 30 * HOUR_MS)
    live = _tree_digest(fund)
    base = sc.prepare_base(root, tmp_path / "work", cfg)
    # The simulation starts from the decided checkpoint, as the next live tick would.
    assert json.loads((base.state_dir / "state.json").read_text()) == decided
    assert base.start_net_equity_usd == pytest.approx(123_456.0)
    assert not (base.state_dir / sc.PENDING_TICK).exists()
    # The live fund, pending commit included, is left for its own writer.
    assert _tree_digest(fund) == live and (fund / "state.json").read_bytes() == live_state


def test_snapshot_rejects_a_corrupt_pending_tick(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    fund = root / "hl_autopilot"
    _interrupt_publication(fund, net_equity_usd=1.0)
    _write_json(fund / sc.PENDING_TICK / "state.json", {"tampered": True})
    with pytest.raises(ValueError, match="pending ledger"):
        sc.prepare_base(root, tmp_path / "work", cfg)


def test_a_latched_risk_watch_carries_into_the_simulated_fund(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    state = json.loads((root / "hl_autopilot" / "state.json").read_text())
    start_ms, net = state["last_tick_ms"], state["net_equity_usd"]
    # The minute watch latched "defensive" an hour after the last accepted tick.
    watch_ts = start_ms + HOUR_MS
    budget = {"day_utc": watch_ts // sc.DAY_MS, "opening_net_usd": net, "peak_net_usd": net, "mode": "defensive"}
    _write_json(root / "hl_autopilot" / "risk_watch.json", {"base_tick_ms": start_ms, "ts_ms": watch_ts, "budget": budget})
    base = sc.prepare_base(root, tmp_path / "work", cfg)
    assert (base.state_dir / "risk_watch.json").is_file()
    root_p, state_dir = tmp_path / "run" / "data", tmp_path / "run" / "state"
    sc._link_tree(base.data_root, root_p)
    shutil.copytree(base.state_dir, state_dir)
    now_ms = start_ms + 4 * HOUR_MS
    assert now_ms // sc.DAY_MS == watch_ts // sc.DAY_MS
    sc._align_watch(state_dir, start_ms, now_ms)
    world = sc.build_world(base, SMALL, None, seed=5)
    sleeves = deepcopy(base.sleeves)
    sc._advance_sleeves(sleeves, world, 0, 4.0)
    market = sc._market(base, world, 0, 4.0)
    res = ap.run_autopilot_tick(
        data_root=root_p, state_dir=state_dir, cfg=cfg, now_ms=now_ms, market_snapshot=market,
        sleeve_snapshot=deepcopy(sleeves), risk_policy=ap.PaperRiskPolicy(),
    )
    assert res["state"]["risk_telemetry"]["loss_budget"]["mode"] == "defensive"


def test_a_watch_newer_than_the_first_step_moves_onto_it(tmp_path: Path) -> None:
    start_ms = (T0 // sc.DAY_MS) * sc.DAY_MS + HOUR_MS
    _write_json(tmp_path / "risk_watch.json", {"base_tick_ms": start_ms, "ts_ms": start_ms + 3 * HOUR_MS})
    sc._align_watch(tmp_path, start_ms, start_ms + 2 * HOUR_MS)
    assert json.loads((tmp_path / "risk_watch.json").read_text())["ts_ms"] == start_ms + 2 * HOUR_MS
    # A watch of another base tick is left alone.
    _write_json(tmp_path / "risk_watch.json", {"base_tick_ms": start_ms - HOUR_MS, "ts_ms": start_ms + 3 * HOUR_MS})
    sc._align_watch(tmp_path, start_ms, start_ms + 2 * HOUR_MS)
    assert json.loads((tmp_path / "risk_watch.json").read_text())["ts_ms"] == start_ms + 3 * HOUR_MS


def test_simulated_xs_equity_survives_the_ticks_mark_to_market(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    start_state = json.loads((base.state_dir / "state.json").read_text())
    # The XS sleeve starts at the fund's accepted (marked) valuation, not the raw child equity.
    accepted = start_state["last_sleeve_equities"]["xs_funding_shock_paper"]
    assert base.sleeves["xs_funding_shock_paper"]["equity_usd"] == pytest.approx(accepted)
    world = sc.build_world(base, SMALL, None, seed=5)
    world.sleeve_returns["xs_funding_shock_paper"][:] = 0.10
    root, state_dir = tmp_path / "run" / "data", tmp_path / "run" / "state"
    sc._link_tree(base.data_root, root)
    shutil.copytree(base.state_dir, state_dir)
    sleeves = deepcopy(base.sleeves)
    frozen_before = _tree_digest(base.data_root)
    now_ms = base.start_ms + 4 * HOUR_MS
    sc._advance_sleeves(sleeves, world, 0, 4.0)
    market = sc._market(base, world, 0, 4.0)
    sc._sync_xs_children(base.data_root, root, sleeves, market["mids"], now_ms)
    res = ap.run_autopilot_tick(
        data_root=root, state_dir=state_dir, cfg=cfg, now_ms=now_ms,
        market_snapshot=market, sleeve_snapshot=deepcopy(sleeves),
    )
    booked = res["state"]["last_sleeve_equities"]["xs_funding_shock_paper"]
    assert booked == pytest.approx(accepted * 1.10, rel=1e-9)
    assert _tree_digest(base.data_root) == frozen_before


def test_freshened_reserve_quotes_keep_their_age_and_leave_the_frozen_copy(tmp_path: Path) -> None:
    frozen, root = tmp_path / "frozen", tmp_path / "root"
    base_ms = T0
    _write_json(frozen / QUOTE_FILE, {"observed_ms": base_ms - 60_000, "deviation_bps": 3.0})
    for rel in ("hl_hyperevm_defi/snapshot.json",):
        _write_json(frozen / rel, {"observed_at_ms": base_ms - 600_000})
    _write_json(frozen / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": base_ms - 600_000}})
    sc._link_tree(frozen, root)
    before = _tree_digest(frozen)
    now = base_ms + 30 * HOUR_MS
    assert reserve_guard(root, now).blocked  # a 30h-old quote blocks the reserve
    sc._freshen_reserve_quotes(frozen, root, base_ms, now)
    assert json.loads((root / QUOTE_FILE).read_text())["observed_ms"] == now - 60_000
    assert not reserve_guard(root, now).blocked
    assert _tree_digest(frozen) == before


def test_reserve_quotes_newer_than_the_last_tick_stay_fresh(tmp_path: Path) -> None:
    # The peg watch refreshed its quote two minutes after the last allocator tick.
    frozen, root = tmp_path / "frozen", tmp_path / "root"
    start_ms = T0
    _write_json(frozen / QUOTE_FILE, {"observed_ms": start_ms + 120_000, "deviation_bps": 3.0})
    _write_json(frozen / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": start_ms - 600_000})
    _write_json(frozen / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": start_ms - 600_000}})
    sc._link_tree(frozen, root)
    capture = start_ms + 150_000  # the snapshot is taken 30 s after that refresh
    anchor = sc._quote_anchor_ms(frozen, start_ms, capture)
    assert anchor == capture
    now = start_ms + 4 * HOUR_MS
    sc._freshen_reserve_quotes(frozen, root, start_ms, now)
    assert reserve_guard(root, now).blocked  # anchored at the last tick, the quote lands in the future
    sc._freshen_reserve_quotes(frozen, root, anchor, now)
    assert json.loads((root / QUOTE_FILE).read_text())["observed_ms"] == now - 30_000
    assert not reserve_guard(root, now).blocked


def test_reserve_quotes_that_were_stale_at_capture_stay_stale(tmp_path: Path) -> None:
    # Tick at 12:00, last peg quote at 13:00, snapshot at 14:00: the live guard rejects the hour-old quote.
    frozen, root = tmp_path / "frozen", tmp_path / "root"
    start_ms = T0
    _write_json(frozen / QUOTE_FILE, {"observed_ms": start_ms + HOUR_MS, "deviation_bps": 3.0})
    _write_json(frozen / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": start_ms})
    _write_json(frozen / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": start_ms}})
    sc._link_tree(frozen, root)
    anchor = sc._quote_anchor_ms(frozen, start_ms, start_ms + 2 * HOUR_MS)
    now = start_ms + 6 * HOUR_MS
    sc._freshen_reserve_quotes(frozen, root, anchor, now)
    assert json.loads((root / QUOTE_FILE).read_text())["observed_ms"] == now - HOUR_MS
    assert reserve_guard(root, now).blocked


def test_daily_book_rolls_simulated_equity_into_dated_daily_returns() -> None:
    day0 = 1_796_256_000_000  # a UTC midnight
    d0, d1 = sc._utc_day(day0), sc._utc_day(day0 + 24 * HOUR_MS)
    sleeves = {"cex_dex_paper": {"equity_usd": 100.0, "daily_returns": {d0: 0.01}, "days_tracked": 5}}
    book = sc._DailyBook(sleeves, ["cex_dex_paper"], day0 + 20 * HOUR_MS)
    for hours, eq in ((24, 102.0), (28, 103.0), (48, 104.0)):
        sleeves["cex_dex_paper"]["equity_usd"] = eq
        book.update(sleeves, day0 + hours * HOUR_MS)
    rets = sleeves["cex_dex_paper"]["daily_returns"]
    assert rets[d0] == pytest.approx(0.01)  # no simulated move left on the start day
    assert rets[d1] == pytest.approx(103.0 / 100.0 - 1.0)  # last equity of each UTC day
    assert rets[sc._utc_day(day0 + 48 * HOUR_MS)] == pytest.approx(104.0 / 103.0 - 1.0)  # the open day so far
    assert sleeves["cex_dex_paper"]["days_tracked"] == 7


def test_daily_book_publishes_the_open_days_return_on_every_tick() -> None:
    day0 = 1_796_256_000_000  # a UTC midnight
    d0 = sc._utc_day(day0)
    # Start at 08:00 with a flat day so far, then lose 10% by noon: the live reader would show -10%.
    sleeves = {"cex_dex_paper": {"equity_usd": 100.0, "daily_returns": {d0: 0.0}, "days_tracked": 3}}
    book = sc._DailyBook(sleeves, ["cex_dex_paper"], day0 + 8 * HOUR_MS)
    sleeves["cex_dex_paper"]["equity_usd"] = 90.0
    book.update(sleeves, day0 + 12 * HOUR_MS)
    assert sleeves["cex_dex_paper"]["daily_returns"][d0] == pytest.approx(-0.10)
    assert sleeves["cex_dex_paper"]["days_tracked"] == 3


# --- config ----------------------------------------------------------------------------------------------------------


def test_apply_overrides_parses_declared_types_and_rejects_unknown_fields() -> None:
    cfg = ap.AutopilotConfig()
    out = sc.apply_overrides(
        cfg,
        ["below_reserve_weight_cap=0.02", "derisk-below-reserve-donors=true", "cta_universe=BTC, ETH", "hip3_min_closed_trades=7"],
    )
    assert out.below_reserve_weight_cap == 0.02
    assert out.derisk_below_reserve_donors is True
    assert out.cta_universe == ("BTC", "ETH")
    assert out.hip3_min_closed_trades == 7
    with pytest.raises(ValueError):
        sc.apply_overrides(cfg, ["no_such_field=1"])
    with pytest.raises(ValueError):
        sc.apply_overrides(cfg, ["derisk_below_reserve_donors=maybe"])


def test_production_config_is_resolved_through_the_tick_script() -> None:
    spec = importlib.util.spec_from_file_location("scen_cli", REPO / "scripts/analytics/run_hl_autopilot_scenarios.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.production_config()
    assert cfg.below_reserve_min_track_days == pytest.approx(10.0)
    assert cfg.derisk_below_reserve_donors is True
    assert isinstance(cfg.cta_universe, tuple) and "BTC" in cfg.cta_universe
    assert sc.config_from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg


# --- end to end ------------------------------------------------------------------------------------------------------


def test_scenarios_run_the_real_allocator_without_touching_live_files(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    live_before = _tree_digest(root)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report.md").symlink_to(root / "hl_autopilot" / "state.json")
    # An identical candidate must produce identical paths: same seeds, deterministic allocator.
    same = sc.apply_overrides(cfg, [f"carry_tilt_strength={cfg.carry_tilt_strength}"])
    summary = sc.run_scenarios(root, tmp_path / "out", cfg=cfg, candidate=same, settings=SMALL)

    assert _tree_digest(root) == live_before
    assert set(summary["scenarios"]) == {"bootstrap", *(s.name for s in sc.DEFAULT_STRESSES)}
    boot = summary["scenarios"]["bootstrap"]
    assert boot["baseline"]["paths"] == 2
    delta = boot["candidate_minus_baseline"]["delta_excess_usd"]
    assert delta["p5"] == delta["p95"] == 0.0
    assert summary["candidate_changes"] == {}

    paths = json.loads((tmp_path / "out" / "paths.json").read_text())
    ticks = paths["bootstrap/baseline"][0]["ticks"]
    assert len(ticks) == SMALL.steps
    assert all(t["status"] == "ok" for t in ticks)
    # Every simulated tick was booked: the fund ledger moved with the simulated sleeves.
    assert len({t["net_equity_usd"] for t in ticks}) > 1
    assert "## bootstrap" in (tmp_path / "out" / "report.md").read_text()


def test_skipped_ticks_do_not_repeat_the_previous_rebalance(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    base = sc.prepare_base(root, tmp_path / "work", cfg)
    # The last live tick rebalanced; a skipped simulated tick returns that state unchanged.
    start = json.loads((base.state_dir / "state.json").read_text())
    start["risk_telemetry"]["rebalanced_this_tick"] = True
    (base.state_dir / "state.json").write_text(json.dumps(start), encoding="utf-8")
    # A 6-minute step is below min_tick_spacing_min (10): every other simulated tick is skipped.
    settings = replace(SMALL, step_hours=0.1, horizon_days=0.3 / 24.0)
    path = sc.run_path(base, cfg, None, settings, None, seed=3, work=tmp_path)
    first, second = path["ticks"][0], path["ticks"][1]
    assert first["status"] == "duplicate_tick_skipped"
    assert not first["rebalanced"] and first["skip_reason"] == "tick_skipped"
    assert second["status"] == "ok"
    assert path["first_rebalance_hours"] != pytest.approx(0.1)


def test_each_config_gets_signal_closes_for_its_own_cta_universe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    btc_only = replace(cfg, cta_universe=("BTC",))
    # Futures are simulated for the union of both universes, so the candidate's ETH has prices.
    real_run = sc.run_path
    seen: set[tuple[str, ...]] = set()

    def recording_run(base: sc.SimBase, *args: Any) -> dict[str, Any]:
        seen.add(tuple(sorted(base.price_history)))
        return real_run(base, *args)

    monkeypatch.setattr(sc, "run_path", recording_run)
    settings = replace(SMALL, paths=1, stress_paths=0)
    sc.run_scenarios(root, tmp_path / "out", cfg=btc_only, candidate=cfg, settings=settings)
    assert seen == {("BTC", "ETH")}
    # Each config's CTA signal inputs are limited to its own universe; marks cover every symbol.
    base = sc.prepare_base(root, tmp_path / "work", cfg, coins=("BTC", "ETH"))
    world = sc.build_world(base, SMALL, None, seed=5)
    only = sc._market(base, world, 0, 4.0, sc.cta_coins(base.data_root, btc_only))
    both = sc._market(base, world, 0, 4.0, sc.cta_coins(base.data_root, cfg))
    assert set(only["closes"]) == {"BTC"} and set(both["closes"]) == {"BTC", "ETH"}
    assert set(only["mids"]) == set(both["mids"]) == {"BTC", "ETH"}
    assert sc.cta_coins(base.data_root, replace(cfg, cta_universe=())) == ap.CTA_UNIVERSE


def test_cta_universe_includes_resolved_hip3_equities_like_the_live_tick(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_hip3_arb" / "snapshot.json",
        {
            "cross_builder_opps": [{"base_symbol": "NVDA", "short_symbol": "xyz:NVDA"}],
            "top_tradfi_markets": [{"base_symbol": "MU", "full_symbol": "km:MU"}],
        },
    )
    cfg = ap.AutopilotConfig(
        cta_universe=("BTC",), enable_cta_hip3_equities=True, cta_hip3_equity_symbols=("NVDA", "MU")
    )
    # One resolver for the live collector and the simulator.
    assert sc.cta_coins(tmp_path, cfg) == ("BTC", "xyz:NVDA", "km:MU")
    assert tuple(ap._cta_universe_coins(tmp_path, cfg)) == sc.cta_coins(tmp_path, cfg)
    assert sc.cta_coins(tmp_path, replace(cfg, enable_cta_hip3_equities=False)) == ("BTC",)


def test_young_sleeves_earn_their_quote_and_take_the_stress(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    young = deepcopy(base.sleeves)
    young["hip3_paper"].update(returns=[0.001, 0.002], full_returns=[0.001, 0.002], apr_pct=12.0)
    young["hip3_paper"].pop("returns_dt_hours", None)
    young["hip3_paper"].pop("full_returns_dt_hours", None)
    base = replace(base, sleeves=young)
    tracks, short = sc.sleeve_tracks(base, 4.0)
    assert "hip3_paper" in short and "hip3_paper" not in tracks
    settings = replace(SMALL, horizon_days=6.0)
    calm = sc.build_world(base, settings, None, seed=5)
    # Not frozen: it earns the simulated quote each step.
    assert calm.sleeve_returns["hip3_paper"] == pytest.approx(calm.quotes["hip3_paper"] / 100 * 4 / 8760)
    reversal = next(s for s in sc.DEFAULT_STRESSES if s.name == "funding_reversal")
    hit = sc.build_world(base, settings, reversal, seed=5)
    days = np.arange(1, settings.steps + 1) * settings.step_hours / 24.0
    active = (days >= reversal.start_day) & (days < reversal.start_day + reversal.duration_days)
    assert (hit.sleeve_returns["hip3_paper"][active] < calm.sleeve_returns["hip3_paper"][active]).all()


def test_each_config_starts_from_its_own_sleeve_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    real_read = sc._read_tick_sleeves

    def read_with_readiness(data_root: Path, conf: ap.AutopilotConfig) -> dict[str, dict[str, Any]]:
        out = real_read(data_root, conf)
        if conf.enforce_readiness_caps:  # stands in for the analytics readiness overlay
            out["hip3_paper"].update(readiness_cap_weight=0.02, readiness_tier="probation")
        return out

    monkeypatch.setattr(sc, "_read_tick_sleeves", read_with_readiness)
    real_run = sc.run_path
    starts: dict[bool, dict[str, Any]] = {}

    def recording_run(base: sc.SimBase, conf: ap.AutopilotConfig, *args: Any) -> dict[str, Any]:
        sleeves = args[-1] if len(args) == 6 else None
        starts[conf.enforce_readiness_caps] = (sleeves if sleeves is not None else base.sleeves)["hip3_paper"]
        return real_run(base, conf, *args)

    monkeypatch.setattr(sc, "run_path", recording_run)
    baseline = replace(cfg, enforce_readiness_caps=True)
    candidate = replace(cfg, enforce_readiness_caps=False)
    settings = replace(SMALL, paths=1, stress_paths=0)
    sc.run_scenarios(root, tmp_path / "out", cfg=baseline, candidate=candidate, settings=settings)
    assert starts[True]["readiness_cap_weight"] == 0.02
    assert "readiness_cap_weight" not in starts[False] and "readiness_tier" not in starts[False]
    # Same futures: equities and tracks are identical, only the metadata differs.
    assert starts[True]["equity_usd"] == starts[False]["equity_usd"]


def test_scenarios_are_reproducible_and_worker_count_does_not_matter(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    captured = T0 + N_HOURS * HOUR_MS
    settings = replace(SMALL, stress_paths=0, paths=2, capture_ms=captured)
    one = sc.run_scenarios(root, tmp_path / "a", cfg=cfg, settings=settings)
    two = sc.run_scenarios(root, tmp_path / "b", cfg=cfg, settings=replace(settings, workers=2))
    assert one["quote_anchor_ms"] == two["quote_anchor_ms"] == captured
    assert one["scenarios"] == two["scenarios"]
    other = sc.run_scenarios(root, tmp_path / "c", cfg=cfg, settings=replace(settings, seed=12))
    assert other["scenarios"] != one["scenarios"]


def test_stresses_reshape_the_bootstrap_paths_own_futures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    real_run = sc.run_path
    seeds: dict[tuple[str, str], list[int]] = {}

    def recording_run(base: sc.SimBase, conf: Any, policy: Any, settings: Any, stress: Any, seed: int, *rest: Any) -> Any:
        key = (stress.name if stress else "bootstrap", "candidate" if conf is not cfg else "baseline")
        seeds.setdefault(key, []).append(seed)
        return real_run(base, conf, policy, settings, stress, seed, *rest)

    monkeypatch.setattr(sc, "run_path", recording_run)
    settings = replace(SMALL, paths=2, stress_paths=2)
    sc.run_scenarios(root, tmp_path / "out", cfg=cfg, candidate=replace(cfg), settings=settings)
    assert len(seeds) == 2 * (1 + len(sc.DEFAULT_STRESSES))
    reference = seeds[("bootstrap", "baseline")]
    assert len(set(reference)) == 2
    assert all(found == reference for found in seeds.values())


def test_reports_cannot_replace_sleeve_inputs_even_through_symlink(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    link = tmp_path / "alias"
    link.symlink_to(root / "hl_hip3_paper", target_is_directory=True)
    with pytest.raises(ValueError, match="paper inputs"):
        sc.run_scenarios(root, link, cfg=cfg, settings=SMALL)
    assert not (link / "summary.json").exists()


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_candidate_rejects_nonfinite_weights(value: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        sc.apply_overrides(ap.AutopilotConfig(), [f"below_reserve_weight_cap={value}"])


def test_cta_symbols_without_cached_closes_are_refused_unless_the_live_tick_lacks_them_too(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    cfg = _build_paper_root(root)
    settings = replace(SMALL, paths=1, stress_paths=0)
    # A candidate adding a symbol the live collector never fetched would test another portfolio.
    candidate = replace(cfg, cta_universe=("BTC", "ETH", "SOL"))
    with pytest.raises(ValueError, match="SOL"):
        sc.run_scenarios(root, tmp_path / "a", cfg=cfg, candidate=candidate, settings=settings)
    # The baseline's own gap is tolerated (the live tick has no closes for it either) and reported.
    summary = sc.run_scenarios(root, tmp_path / "b", cfg=candidate, settings=settings)
    assert summary["symbols_without_prices"] == ["SOL"]
    assert "`SOL`" in sc.format_report(summary)
    # Unless the fund holds it: its P&L would freeze at the last mark.
    state_path = root / "hl_autopilot" / "state.json"
    state = json.loads(state_path.read_text())
    state.setdefault("cta_state", {})["positions_qty"] = {"SOL": 10.0}
    _write_json(state_path, state)
    with pytest.raises(ValueError, match="SOL"):
        sc.run_scenarios(root, tmp_path / "c", cfg=candidate, settings=settings)
    # A removed instrument still needs a mark until its position is closed.
    with pytest.raises(ValueError, match="SOL"):
        sc.run_scenarios(root, tmp_path / "d", cfg=cfg, settings=settings)
    state["cta_state"] = {"weights": {"SOL": -0.2}}
    _write_json(state_path, state)
    with pytest.raises(ValueError, match="SOL"):
        sc.run_scenarios(root, tmp_path / "e", cfg=cfg, settings=settings)


def test_prices_draw_only_jointly_observed_returns(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    hist = {"BTC": [100.0] * 12, "ETH": [math.nan] * 8 + [1.0, 2.0, 4.0, math.nan]}
    base = replace(base, price_history=hist, start_marks={}, start_ms=(base.start_ms // sc.DAY_MS) * sc.DAY_MS)
    world = sc.build_world(base, replace(SMALL, horizon_days=4), None, seed=5)
    assert world.day_closes["ETH"][:4] == pytest.approx([8.0, 16.0, 32.0, 64.0])
    # Missing internal observations must not produce synthetic flat prices either.
    hist["BTC"][9] = math.nan
    with pytest.raises(ValueError, match="overlapping CTA history"):
        sc.build_world(base, SMALL, None, seed=5)


def test_symbols_with_short_cached_history_resample_their_own_returns(tmp_path: Path) -> None:
    cfg = _build_paper_root(tmp_path / "paper")
    base = sc.prepare_base(tmp_path / "paper", tmp_path / "work", cfg)
    eth = list(base.price_history["ETH"])
    short = [math.nan] * (len(eth) - 4) + eth[-4:]  # ETH listed three days ago
    base = replace(base, price_history={**base.price_history, "ETH": short})
    own = set(np.round(np.diff(np.log(eth[-4:])), 12))
    world = sc.build_world(base, replace(SMALL, horizon_days=20.0), None, seed=5)
    closes = np.asarray(world.day_closes["ETH"])
    drawn = np.round(np.diff(np.log(closes)), 12)
    assert len(drawn) >= 10 and set(drawn) <= own  # never a flat, made-up day
