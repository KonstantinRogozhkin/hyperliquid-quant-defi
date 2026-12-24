"""Regressions for the Dec 24 audit: standalone paper engines, forward paper, and the strategy sandbox."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import alpha_families as af
from hl_quant import strategy_sandbox as ss
from hl_quant.alpha import history_window as hw
from hl_quant.alpha.forward_paper import market_feeds as mf
from hl_quant.alpha.forward_paper import tracker as fp
from hl_quant.alpha.forward_paper.champion_signals import compute_xfund_spread_24h_weights
from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
from hl_quant.alpha.forward_paper.goal100_signals import compute_goal100_target_weights
from hl_quant.alpha.forward_paper.regime import build_live_regime_panel
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.apps.crowding_fade import run_crowding_fade_paper_tick
from hl_quant.apps.hip3_equity_rv import Hip3EquityRvConfig, compute_sector_neutral_targets, run_hip3_equity_rv_paper_tick
from hl_quant.apps.hip3_equity_rv.config import DEFAULT_CLUSTERS
from hl_quant.apps.hip3_tradfi_mm import run_hip3_tradfi_mm_paper_tick
from hl_quant.apps.hlp_flow_liq import run_hlp_flow_liq_paper_tick
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp import engine as vrp
from hl_quant.apps.options_vrp.pricing import OptionQuote, bs_price_and_delta
from hl_quant.common.deadband import legs_held_by_deadband
from hl_quant.promoted_evaluation import evaluate_signals

H = 3_600_000
DAY = 24 * H
ROOT = Path(__file__).resolve().parents[1]


def _ms(*args: int) -> int:
    return int(datetime(*args, tzinfo=timezone.utc).timestamp() * 1000)


# ------------------------------------------------------------------------------------------------ options_vrp
def _chain(now: int, spot: float, expiries: list[tuple[float, float, float]], *, spread: float = 0.03) -> list[OptionQuote]:
    """Flat smile per expiry: ``expiries`` holds (dte_days, iv_pct, forward basis)."""
    out: list[OptionQuote] = []
    for dte, iv, basis in expiries:
        fwd = spot * (1.0 + basis)
        for i in range(-60, 61):
            strike = round(spot / 500.0) * 500.0 + i * 500.0
            for kind in "CP":
                px, delta = bs_price_and_delta(fwd, strike, dte / 365.0, iv / 100.0, kind)
                if px < 1.0:
                    continue
                out.append(
                    OptionQuote(
                        f"BTC-{dte}-{int(strike)}-{kind}", "BTC", now + int(dte * DAY), strike, kind, fwd, iv,
                        px, px * (1 - spread / 2), px * (1 + spread / 2), 100.0, dte, delta,
                    )
                )  # fmt: skip
    return out


def _closes(rv_pct: float, spot: float, n: int = 78) -> list[float]:
    step = rv_pct / 100.0 / math.sqrt(8760.0)
    return [spot * (1.0 + (step / 2 if i % 2 else -step / 2)) for i in range(n)]


def test_options_vrp_signal_reads_only_the_traded_expiry(tmp_path: Path) -> None:
    now = _ms(2026, 12, 18, 12)
    cfg = OptionsVrpConfig(underlyings=("BTC",))
    # Cheap weekend, rich midweek, no skew inside any expiry; RV equals the IV of the expiry that would be sold.
    term = [(1.3, 34.0, 0.0), (2.3, 33.0, 0.0), (3.3, 41.0, 0.0), (4.3, 43.0, 0.0), (20.3, 42.0, 0.0)]
    for i in range(12):
        spot = 90_000.0 + 137.0 * i
        chain = _chain(now, spot, term)
        random.Random(i).shuffle(chain)
        state = run_options_vrp_paper_tick(
            None, state_dir=tmp_path / str(i), cfg=cfg, now_ms=now,
            chains_by_coin={"BTC": chain}, closes_by_coin={"BTC": _closes(33.5, spot)},
        )["state"]  # fmt: skip
        snap = state["vrp_snapshot"]["BTC"]
        assert snap["iv_atm_pct"] == pytest.approx(34.0)
        assert snap["rr25_vol_pts"] == pytest.approx(0.0, abs=1e-9)
        assert state["positions"] == []


def test_options_vrp_expiry_settles_on_spot_not_on_a_far_forward(tmp_path: Path) -> None:
    now = _ms(2026, 12, 18, 12)
    front = 1.8
    spot = 90_000.0
    cfg = OptionsVrpConfig(underlyings=("BTC",), tier0_idle_apr_pct=0.0)

    def tick(ts: int, *, far: bool) -> dict[str, Any]:
        gone = (ts - now) / DAY
        term = [(d - gone, iv, b) for d, iv, b in ((front, 58.0, 0.0), (front + 18.0, 43.0, 0.003)) if d - gone > 0]
        chain = _chain(ts, spot, term)
        # Names must survive the shorter time to expiry of a later tick.
        chain = [
            OptionQuote(f"BTC-{q.expiry_ms}-{int(q.strike)}-{q.option_type}", *[getattr(q, f) for f in q.__slots__[1:]])
            for q in chain
        ]
        if far:  # a far series closes the chain: its forward sits 5% above spot
            chain += _chain(ts, spot, [(280.0 - gone, 45.0, 0.05)])
        return run_options_vrp_paper_tick(
            None, state_dir=tmp_path / str(far), cfg=cfg, now_ms=ts, chains_by_coin={"BTC": chain},
            closes_by_coin={"BTC": _closes(45.0, spot)}, funding_rates_by_coin={},
        )["state"]  # fmt: skip

    for far in (False, True):
        opened = tick(now, far=far)
        assert {p["regime"] for p in opened["positions"]} == {"calendar_spread"}
        before = tick(now + int(front * DAY) - 30 * 60_000, far=far)
        settled = tick(now + int(front * DAY) + 30 * 60_000, far=far)
        assert settled["dd_stop_halted"] is False
        assert not any(p["expiry_ms"] == now + int(front * DAY) for p in settled["positions"])
        # Spot did not move, so settlement costs no more than the spread and the fees.
        assert settled["equity_usd"] == pytest.approx(before["equity_usd"], rel=0.01)


def test_options_vrp_fee_is_capped_by_the_option_price() -> None:
    cfg = OptionsVrpConfig()
    assert vrp._option_fee_usd(cfg, -2.0, 90_000.0, 1_500.0) == pytest.approx(2 * 27.0)
    # A 5-delta wing worth $40 pays 12.5% of its price, not 3 bps of the underlying ($27).
    assert vrp._option_fee_usd(cfg, 2.0, 90_000.0, 40.0) == pytest.approx(2 * 5.0)
    assert vrp._option_fee_usd(cfg, 2.0, 90_000.0, 0.0) == 0.0


def test_options_vrp_pays_the_delivery_fee_on_friday_expiries_only(tmp_path: Path) -> None:
    cfg = OptionsVrpConfig(underlyings=("BTC",), tier0_idle_apr_pct=0.0, max_dd_stop_pct=100.0)
    spot, strike = 90_000.0, 89_000.0
    # 1.5 bps of spot for the call; the put expires worthless and pays nothing.
    for expiry, fee in ((_ms(2026, 12, 18, 8), 2.0 * 13.5), (_ms(2026, 12, 19, 8), 0.0)):
        legs = [
            {"underlying": "BTC", "coin": "BTC", "regime": "long_gamma", "structure_id": "s", "instrument_name": f"X-{kind}", "qty": 2.0,
             "expiry_ms": expiry, "strike": strike, "option_type": kind, "entry_price_usd": 500.0, "mark_price_usd": 500.0}
            for kind in "CP"
        ]  # fmt: skip
        path = tmp_path / str(expiry)
        path.mkdir()
        state = vrp._init_state(cfg, expiry - H) | {"positions": legs, "cash_usd": 48_000.0}
        (path / "state.json").write_text(json.dumps(state), encoding="utf-8")
        out = run_options_vrp_paper_tick(
            None, state_dir=path, cfg=cfg, now_ms=expiry + H, chains_by_coin={"BTC": []},
            closes_by_coin={"BTC": [spot] * 78}, funding_rates_by_coin={},
        )["state"]  # fmt: skip
        assert out["positions"] == []
        assert out["cum_costs_usd"] == pytest.approx(fee)
        assert out["cash_usd"] == pytest.approx(48_000.0 + 2.0 * (spot - strike) - fee)
    # A call one dollar in the money pays 12.5% of that dollar.
    assert vrp._delivery_fee_usd(cfg, -3.0, spot, 1.0, _ms(2026, 12, 18, 8)) == pytest.approx(3 * 0.125)


def test_options_vrp_opens_only_two_sided_tight_quotes(tmp_path: Path) -> None:
    now = _ms(2026, 12, 18, 12)
    cfg = OptionsVrpConfig(underlyings=("BTC",))

    def opened(chain: list[OptionQuote], name: str) -> list[dict[str, Any]]:
        return run_options_vrp_paper_tick(
            None, state_dir=tmp_path / name, cfg=cfg, now_ms=now,
            chains_by_coin={"BTC": chain}, closes_by_coin={"BTC": _closes(33.0, 90_000.0)},
        )["state"]["positions"]  # fmt: skip

    term = [(2.0, 50.0, 0.0)]
    assert len(opened(_chain(now, 90_000.0, term), "tight")) == 4
    assert opened(_chain(now, 90_000.0, term, spread=0.40), "wide") == []


def test_options_vrp_hedge_reanchors_without_pnl_and_keeps_funding_due(tmp_path: Path) -> None:
    now = _ms(2026, 12, 18, 12)
    cfg = OptionsVrpConfig(underlyings=("BTC",), tier0_idle_apr_pct=0.0)
    state = vrp._init_state(cfg, now)
    # Marked by the old code on a far forward (+5%), 0.5 BTC short; options keep the target delta unchanged.
    state["perp_hedges"] = {"BTC": {"qty": -0.5, "mark_px": 94_500.0}}
    state["positions"] = [
        {"coin": "BTC", "underlying": "BTC", "regime": "long_gamma", "structure_id": "s", "instrument_name": "X",
         "expiry_ms": now + 9 * DAY, "strike": 1.0, "option_type": "C", "qty": 0.5, "entry_price_usd": 90_000.0,
         "mark_price_usd": 89_999.0, "entry_iv_pct": 50.0, "delta": 1.0}
    ]  # fmt: skip
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    far_only = _chain(now, 90_000.0, [(280.0, 45.0, 0.05)])

    def tick(k: int, funding: dict[str, float]) -> dict[str, Any]:
        return run_options_vrp_paper_tick(
            None, state_dir=tmp_path, cfg=cfg, now_ms=now + k * H, chains_by_coin={"BTC": far_only},
            closes_by_coin={"BTC": [90_000.0] * 78}, funding_rates_by_coin=funding,
        )["state"]  # fmt: skip

    first = tick(1, {})  # no funding rate on this tick
    assert first["perp_hedges"]["BTC"]["mark_px"] == pytest.approx(90_000.0)
    assert first["cum_hedge_pnl_usd"] == pytest.approx(0.0, abs=1e-6)
    second = tick(2, {"BTC": 1e-5})
    assert second["cum_hedge_pnl_usd"] == pytest.approx(0.5 * 90_000.0 * 1e-5 * 2.0)  # both hours


# --------------------------------------------------------------------------- hip3_equity_rv, crowding_fade, hlp_flow
def _equity_inputs(seed: int, *, scale: float = 0.006) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    rng = random.Random(seed)
    ctx: dict[str, dict[str, float]] = {}
    closes: dict[str, list[float]] = {}
    for sym in sorted({s for syms in DEFAULT_CLUSTERS.values() for s in syms}):
        path = [100.0]
        for _ in range(79):
            path.append(path[-1] * (1.0 + rng.gauss(0.0, scale)))
        closes[sym] = path
        ctx[sym] = {
            "mark_px": path[-1],
            "oracle_px": path[-1] * (1.0 + rng.gauss(0.0, 0.0005)),
            "funding_h": 1e-5,
            "funding_apr_pct": rng.gauss(5.0, 15.0),
            "day_vol_usd": 5e6,
        }
    return ctx, closes


def test_hip3_equity_rv_clusters_are_neutral_and_shared_symbol_keeps_both_weights() -> None:
    cfg = Hip3EquityRvConfig()
    shared = "xyz:XYZ100"
    for seed in range(30):
        ctx, closes = _equity_inputs(seed)
        weights, meta = compute_sector_neutral_targets(ctx, closes, cfg)
        assert abs(sum(weights.values())) < 1e-3
        assert max(abs(w) for w in weights.values()) <= cfg.max_single_weight + 1e-6
        for name, syms in DEFAULT_CLUSTERS.items():
            assert abs(meta["clusters"][name]["net_weight"]) < 1e-6
            if shared not in syms:
                assert abs(sum(weights.get(s, 0.0) for s in syms)) < 1e-3, name
        # What XYZ100 does not carry for one cluster it carries for the other.
        both = set(DEFAULT_CLUSTERS["tech"]) | set(DEFAULT_CLUSTERS["indices"])
        assert abs(sum(weights.get(s, 0.0) for s in both)) < 1e-3


def test_deadband_never_leaves_more_net_than_allowed() -> None:
    rng = random.Random(5)
    for _ in range(200):
        raw = [rng.uniform(-0.1, 0.1) for _ in range(14)]
        targets = {f"C{i}": w - sum(raw) / len(raw) for i, w in enumerate(raw)}
        current = {c: w + rng.uniform(-0.05, 0.05) for c, w in targets.items()}
        held = legs_held_by_deadband(current, targets, deadband=0.04, max_net=0.01)
        assert all(abs(targets[c] - current[c]) < 0.04 for c in held)
        assert abs(sum(current[c] if c in held else w for c, w in targets.items())) <= 0.01 + 1e-9
    # Small drifts that cancel out still save the turnover.
    assert legs_held_by_deadband({"A": 0.11, "B": -0.11}, {"A": 0.10, "B": -0.10}, deadband=0.04, max_net=0.01) == {"A", "B"}


def test_hip3_equity_rv_book_stays_neutral_and_reports_its_own_net(tmp_path: Path) -> None:
    t0 = _ms(2026, 12, 1)
    ctx, closes = _equity_inputs(1, scale=0.004)
    rng = random.Random(2)
    for step in range(12):
        for sym, path in closes.items():
            for _ in range(6):
                path.append(path[-1] * (1.0 + rng.gauss(0.0, 0.004)))
            ctx[sym] = {**ctx[sym], "mark_px": path[-1], "oracle_px": path[-1], "funding_apr_pct": rng.gauss(5.0, 15.0)}
        state = run_hip3_equity_rv_paper_tick(
            None, state_dir=tmp_path, now_ms=t0 + step * 6 * H, market_ctx=ctx,
            closes_by_sym={s: p[-80:] for s, p in closes.items()}, uw_snapshot={},
        )["state"]  # fmt: skip
        net = sum(p["signed_notional_usd"] for p in state["positions"]) / state["equity_usd"]
        assert abs(net) <= 0.011
        assert state["signal_snapshot"]["book_net_weight"] == pytest.approx(net, abs=1e-5)


def test_cut_off_feeds_do_not_close_the_book(tmp_path: Path) -> None:
    t0 = _ms(2026, 12, 1)
    ctx, closes = _equity_inputs(3)
    eq = tmp_path / "eq"
    opened = run_hip3_equity_rv_paper_tick(None, state_dir=eq, now_ms=t0, market_ctx=ctx, closes_by_sym=closes, uw_snapshot={})
    cut = run_hip3_equity_rv_paper_tick(
        None, state_dir=eq, now_ms=t0 + 7 * H, market_ctx=ctx, closes_by_sym={s: p[-10:] for s, p in closes.items()}, uw_snapshot={}
    )
    assert len(cut["state"]["positions"]) == len(opened["state"]["positions"]) > 0
    assert cut["state"]["signal_snapshot"]["feed_gap"] is True

    universe = {f"C{i}": {"mark_px": 1.0, "funding_apr_pct": 0.0, "day_vol_usd": 5e7, "oi_usd": 5e7} for i in range(8)}
    onchain = {
        "ts_ms": t0,
        "h5_events": [{"coin": f"C{i}", "hlp_net_usd": (1 if i % 2 else -1) * 5e6, "hlp_tvl_share_pct": 2.0} for i in range(8)],
    }
    flow = tmp_path / "flow"

    def flow_tick(ts: int, snap: dict[str, Any]) -> dict[str, Any]:
        return run_hlp_flow_liq_paper_tick(None, state_dir=flow, now_ms=ts, universe_override=universe, onchain_snapshot=snap)["state"]

    assert len(flow_tick(t0, onchain)["positions"]) == 8
    stale = flow_tick(t0 + 3 * H, onchain)
    assert len(stale["positions"]) == 8 and stale["signal_snapshot"]["feed_gap"] is True
    # A fresh snapshot without signals is a real "no targets".
    assert flow_tick(t0 + 4 * H, {"ts_ms": t0 + 4 * H, "h5_events": []})["positions"] == []


def test_funding_of_hours_without_a_quote_is_accrued_later(tmp_path: Path) -> None:
    t0 = _ms(2026, 12, 1)
    rng = random.Random(3)
    universe = {
        f"C{i}": {
            "mark_px": 1.0, "oracle_px": 1.0, "prev_day_px": 1.0 + rng.gauss(0.0, 0.02), "funding_h": 2e-5,
            "funding_apr_pct": rng.gauss(5.0, 20.0), "day_vol_usd": 5e7, "oi_usd": 5e7,
        }
        for i in range(30)
    }  # fmt: skip

    def tick(k: float, feed: dict[str, Any]) -> dict[str, Any]:
        return run_crowding_fade_paper_tick(None, state_dir=tmp_path, now_ms=t0 + int(k * H), universe=feed)["state"]

    def funding(state: dict[str, Any]) -> dict[str, float]:
        return {p["coin"]: p["last_funding_ms"] for p in state["positions"]}

    tick(0, universe)
    gap = tick(1, {})
    assert gap["cum_funding_usd"] == 0.0 and set(funding(gap).values()) == {t0}
    shorts = {c: {**v, "funding_h": 2e-5 if any(p["coin"] == c and p["qty"] < 0 for p in gap["positions"]) else 0.0} for c, v in universe.items()}
    back = tick(2, shorts)
    short_ntl = sum(p["notional_usd"] for p in gap["positions"] if p["qty"] < 0)
    assert back["cum_funding_usd"] == pytest.approx(short_ntl * 2e-5 * 2.0, rel=1e-3)


def test_hip3_tradfi_mm_friday_tick_flattens_and_does_not_requote(tmp_path: Path) -> None:
    book = {"levels": [[{"px": "139.9", "sz": "12"}], [{"px": "140.1", "sz": "8"}]]}
    snaps = [{"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 140.0, "day_ntl_vlm": 5e6, "book": book}]
    # The hourly job runs at :28. Friday 2026-12-18 19:28 ET == Saturday 00:28 UTC.
    friday = _ms(2026, 12, 19, 0, 28)
    swept = [{**snaps[0], "traded_range": (138.0, 142.0)}]
    run_hip3_tradfi_mm_paper_tick(None, state_dir=tmp_path, now_ms=friday - 2 * H, market_snapshots=snaps)
    before = run_hip3_tradfi_mm_paper_tick(None, state_dir=tmp_path, now_ms=friday - H, market_snapshots=swept)["state"]
    assert before["positions"]
    state = run_hip3_tradfi_mm_paper_tick(None, state_dir=tmp_path, now_ms=friday, market_snapshots=snaps)["state"]
    assert state["ny_session"] != "WEEKEND"
    assert state["positions"] == {} and state["resting_quotes"] == {}


def test_onchain_event_study_uses_signal_direction() -> None:
    spec = importlib.util.spec_from_file_location("oes", ROOT / "scripts/analytics/run_hl_onchain_event_study.py")
    assert spec is not None and spec.loader is not None
    oes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oes)
    rng = np.random.default_rng(0)
    side = rng.choice([-1.0, 1.0], 400)
    size = rng.uniform(1e6, 9e6, 400)
    ret = side * size / 1e5  # price always goes to the wall
    h2 = pd.DataFrame(
        {"weighted_near_usd": size, "cascade_bias": np.where(side > 0, "upside_squeeze", "downside_cascade"), "ret_1h_bps": ret}
    )
    h6 = pd.DataFrame({"max_disloc_bps": np.abs(ret), "mark_vs_oracle_bps": ret, "ret_1h_bps": ret})
    for fam, df in (("H2", h2), ("H6", h6)):
        hour = oes.compute_family_study(df, signal_candidates=oes.HYPOTHESIS_FILES[fam][1])["horizons"]["1h"]
        assert hour["hit_rate_pct"] == 100.0 and hour["ic"] == pytest.approx(1.0), fam


# --------------------------------------------------------------------------------------------------- forward paper
_SPECS = {s.candidate_id: s for s in load_goal100_catalog()[1]}


def _snap(**kw: Any) -> MarketSnapshot:
    base: dict[str, Any] = {
        "marks": {}, "funding_hourly": {}, "perp_daily": pd.DataFrame(), "venue_daily": pd.DataFrame(), "venue_health": {},
    }  # fmt: skip
    return MarketSnapshot(**{**base, **kw})


def _step(spec: Any, prev: dict[str, Any], snap: MarketSnapshot, now: pd.Timestamp, weights: dict[str, float] | None) -> tuple[Any, Any]:
    return fp._step_goal100_candidate(
        spec, prev, snap, pd.DataFrame(), {}, now=now.to_pydatetime(), now_ms=int(now.timestamp() * 1000), signal_fn=lambda *a, **k: weights
    )


def test_forward_paper_description_comes_from_the_spec(tmp_path: Path) -> None:
    spec = _SPECS["W2_W2_A07__cmd_metals_energy_p2p3_trend"]
    stale = {
        **fp._pending_goal100_doc(spec), "target_phase": "P3_MACRO_CRISIS", "label_en": "cut…", "tier": "OLD", "rank": 99,
        "venues": ["x"], "rebalance_hours": 1, "target_cycles": 99, "nav_usd": 26_000.0, "rebalance_cycles": 3,
    }  # fmt: skip
    doc, _ = _step(spec, stale, _snap(), pd.Timestamp("2026-12-24T08:50Z"), None)
    out = tmp_path / fp.PAPER_DIR_NAME
    out.mkdir()
    (out / fp.STATE_FILE_NAME).write_text(json.dumps({"candidates": [stale]}), encoding="utf-8")
    row = next(c for c in fp.build_forward_paper_view(tmp_path)["candidates"] if c["candidate_id"] == spec.candidate_id)
    for got in (doc, row):
        assert (got["target_phase"], got["label_en"], got["tier"], got["rank"]) == (spec.target_phase, spec.label_en, spec.tier, spec.rank)
        assert (got["rebalance_hours"], got["target_cycles"], list(got["venues"])) == (spec.rebalance_hours, spec.target_cycles, list(spec.venues))
        assert got["nav_usd"] == 26_000.0 and got["rebalance_cycles"] == 3  # running state is kept


class _FakeYahoo:
    """Serves split- and dividend-adjusted closes the way Yahoo does, as of ``now``."""

    def __init__(self, raw: dict[str, pd.Series], events: dict[str, list[tuple[pd.Timestamp, str, float]]]) -> None:
        self.raw, self.events, self.now, self.fail = raw, events, pd.Timestamp("2026-01-01", tz="UTC"), False
        self.calls: list[tuple[str, str]] = []

    def __enter__(self) -> _FakeYahoo:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def _limited(self, url: str) -> httpx.Response:
        return httpx.Response(429, request=httpx.Request("GET", url))

    def post(self, url: str, **_kw: Any) -> httpx.Response:
        return self._limited(url)

    def get(self, url: str, params: dict[str, Any], **_kw: Any) -> httpx.Response:
        if self.fail:
            return self._limited(url)
        ticker = url.rsplit("/", 1)[1]
        self.calls.append((ticker, params["range"]))
        close = self.raw[ticker][self.raw[ticker].index < self.now.floor("D")].copy()
        adj = close.copy()
        for day, kind, value in self.events.get(ticker, []):
            if day > close.index[-1]:
                continue
            if kind == "split":
                adj[adj.index < day] /= value
                close[close.index < day] /= value
            else:
                adj[adj.index < day] *= 1.0 - value / close[close.index < day].iloc[-1]
        if params["range"] == "10d":
            adj, close = adj.tail(10), close.tail(10)
        quote = {k: list(close) for k in ("open", "high", "low", "close")} | {"volume": [1e6] * len(close)}
        result = {
            "timestamp": [int((d + pd.Timedelta(hours=14)).timestamp()) for d in adj.index],
            "indicators": {"quote": [quote], "adjclose": [{"adjclose": list(adj)}]},
        }
        return httpx.Response(200, json={"chart": {"result": [result]}}, request=httpx.Request("GET", url))


def test_split_and_dividend_keep_history_and_nav_continuous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = pd.bdate_range("2026-03-02", "2026-12-23", tz="UTC")
    split, exdiv = days[-6], days[-3]
    nvda = pd.Series(1000.0, index=days)
    nvda[nvda.index >= split] /= 10.0
    bil = pd.Series(100.0, index=days)
    bil[bil.index >= exdiv] -= 0.5
    yahoo = _FakeYahoo({"NVDA": nvda, "BIL": bil}, {"NVDA": [(split, "split", 10.0)], "BIL": [(exdiv, "div", 0.5)]})
    monkeypatch.setattr(mf, "make_client", lambda **_kw: yahoo)

    spec = _SPECS["W1_W1_A08__rates_bil_bkln_carry"]
    doc: dict[str, Any] = {}
    df = pd.DataFrame()
    for t in pd.date_range(days[-10] + pd.Timedelta(hours=1), days[-1] + pd.Timedelta(hours=25), freq="8h"):
        yahoo.now = t
        df, marks, health = mf.fetch_yf_daily_cached(tmp_path, ["NVDA", "BIL"], now_utc=t.to_pydatetime())
        assert health["status"] == "ok"
        doc, _ = _step(spec, doc, _snap(yf_daily=df, yf_marks=marks), t, {"yf:NVDA": 0.5, "yf:BIL": 0.4} if not doc else None)
    # Prices never moved apart from the split and the dividend, which pays for its own price drop: NAV loses the fee only.
    fee = 0.9 * 25_000.0 * spec.taker_fee_bps / 1e4
    assert doc["nav_usd"] == pytest.approx(25_000.0 - fee, abs=1.0)
    assert doc["positions"]["yf:BIL"] == pytest.approx(100.0 / 0.995, rel=1e-3)
    assert doc["positions"]["yf:NVDA"] == pytest.approx(125.0, rel=1e-3)
    for ticker in ("NVDA", "BIL"):
        series = df[df["ticker"] == ticker].sort_values("day")["close"]
        assert series.pct_change().abs().max() < 1e-6, ticker  # no false jump anywhere in the history
    # The full history was reloaded once per event, not on every refresh.
    assert sum(1 for tk, rng in yahoo.calls if tk == "NVDA" and rng == "2y") == 2


def test_failed_refresh_is_not_ok_and_does_not_block_the_next_try(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeYahoo({}, {})
    client.fail = True
    monkeypatch.setattr(mf, "make_client", lambda **_kw: client)
    days = pd.date_range("2026-01-01", "2026-12-10", tz="UTC")
    tickers, coins = ["SPY", "QQQ", "^VIX"], ["BTC", "ETH", "SOL"]
    bar = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 100.0, "volume": 1.0}
    pd.DataFrame([{"day": d, "ticker": t, **bar} for t in tickers for d in days]).to_parquet(tmp_path / mf.YF_CACHE_NAME)
    pd.DataFrame([{"day": d, "coin": c, **bar, "quote_vol": 1.0, "num_trades": 1.0} for c in coins for d in days]).to_parquet(
        tmp_path / mf.HL_EXT_1D_CACHE_NAME
    )
    for stamp in ("2026-12-24T08:50", "2026-12-24T12:50"):
        now = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
        _, _, yf = mf.fetch_yf_daily_cached(tmp_path, tickers, now_utc=now)
        _, hl = mf.fetch_hl_ext_daily_cached(tmp_path, coins, now_utc=now)
        for health in (yf, hl):
            assert health["cached"] is False and health["errors"] == 3 and health["status"] == "down"
    assert not (tmp_path / mf.YF_META_NAME).exists() and not (tmp_path / mf.HL_EXT_1D_META_NAME).exists()


def test_hl_cex_volume_share_values_upbit_in_usd() -> None:
    rng = np.random.default_rng(1)
    days = pd.date_range("2026-06-01", "2026-12-23", tz="UTC")
    coins = list(load_goal100_catalog()[0]["bn_22"])
    ext, venue = [], []
    for i, coin in enumerate(coins):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, len(days))))
        hl = 1e8 * np.exp(rng.normal(0.0, 0.1, len(days)))
        usd = 1e8 * np.exp(rng.normal(0.0, 0.1, len(days)))
        upbit = 1e7 * np.exp(rng.normal(0.0, 0.1, len(days)))
        if i < 11:
            hl[-30:] *= 2.0  # the HL share really grew
        else:
            upbit[-30:] /= 4.0  # only the small Upbit turnover fell
        for d, p, h, u, k in zip(days, px, hl, usd, upbit, strict=True):
            ext.append({"day": d, "coin": coin, "open": p, "high": p, "low": p, "close": p, "volume": 1.0, "quote_vol": h})
            venue.append({"day": d, "venue": "coinbase", "coin": coin, "volume": u / p, "quote_vol": u})
            venue.append({"day": d, "venue": "upbit", "coin": coin, "volume": k / p, "quote_vol": k * 1400.0})
    regime = pd.DataFrame({"phase": ["P1_CALM_TREND"], "phase_hyst3": ["P1_CALM_TREND"], "vix_ts": [0.9]}, index=[days[-1]])
    w = compute_goal100_target_weights(
        _SPECS["W4_W4_A05__hl_bn_vol_share_p1"], _snap(hl_ext_daily=pd.DataFrame(ext), venue_daily=pd.DataFrame(venue)),
        regime, {}, as_of_utc=pd.Timestamp("2026-12-24T08:50Z"),
    )  # fmt: skip
    assert w
    assert min(w.get(c, 0.0) for c in coins[:11]) > max(w.get(c, 0.0) for c in coins[11:])


def test_xfund_spread_scales_cex_rate_by_its_interval() -> None:
    rng = np.random.default_rng(3)
    coins = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "WIF", "ENA"]
    days = pd.date_range("2026-10-20", "2026-12-23", tz="UTC")
    base = rng.normal(0.0, 0.02, len(days))
    perp = pd.DataFrame(
        [
            {"day": d, "coin": c, "close": x, "quote_vol": 1e8}
            for c in coins
            for d, x in zip(days, 100.0 * np.exp(np.cumsum(base + rng.normal(0.0, 0.01, len(days)))), strict=True)
        ]
    )
    hours = pd.date_range("2026-12-23", "2026-12-24T08:00", freq="h", tz="UTC")
    hl = pd.DataFrame([{"hour_utc": h, "coin": c, "funding_rate": 1.25e-5 * (1 + rng.normal(0, 0.05))} for c in coins for h in hours])
    cex = []
    for c in coins:
        step = 4 if c in ("WIF", "ENA") else 8  # same funding per hour everywhere, two coins settle every 4h
        for t in pd.date_range("2026-12-23", "2026-12-24T08:00", freq=f"{step}h", tz="UTC"):
            cex.append({"time_utc": t + pd.Timedelta(milliseconds=3), "coin": c, "funding_rate": 1e-4 * step / 8 * (1 + rng.normal(0, 0.05))})
    w = compute_xfund_spread_24h_weights(perp, hl, pd.DataFrame(cex), as_of_utc=pd.Timestamp("2026-12-24T08:50Z"))
    assert w is not None
    others = max(abs(v) for c, v in w.items() if c not in ("WIF", "ENA"))
    assert max(abs(w.get("WIF", 0.0)), abs(w.get("ENA", 0.0))) <= others


@pytest.mark.parametrize(
    ("cid", "days"),
    [("W1_W1_A01__fts_bn_carry_voladj_1d", 7), ("W5_W5_A08__sg07_us_tb_p1_bn", 14), ("W2_W2_A03__p2_lps_asia_10d_rev", 10)],
)
def test_signal_window_follows_the_spec(cid: str, days: int) -> None:
    rng = np.random.default_rng(4)
    as_of = pd.Timestamp("2026-12-24T08:50Z")
    coins = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK"]
    daily = pd.date_range("2026-10-01", "2026-12-23", tz="UTC")
    bars = pd.date_range("2026-12-03", "2026-12-23T20:00", freq="4h", tz="UTC")
    hours = pd.date_range("2026-12-03", "2026-12-23T23:00", freq="h", tz="UTC")

    def walk(n: int) -> np.ndarray:
        return 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))

    ext = pd.DataFrame([{"day": d, "coin": c, "close": p, "quote_vol": 1e8} for c in coins for d, p in zip(daily, walk(len(daily)), strict=True)])
    b4 = pd.DataFrame([{"bar_utc": t, "coin": c, "close": p, "quote_vol": 1e6} for c in coins for t, p in zip(bars, walk(len(bars)), strict=True)])
    fund = pd.DataFrame([{"hour_utc": h, "coin": c, "funding_rate": rng.normal(0.0, 1e-5)} for c in coins for h in hours])
    phase = _SPECS[cid].params["phase_gate"][0]
    regime = pd.DataFrame({"phase": [phase], "phase_hyst3": [phase], "vix_ts": [0.9]}, index=[daily[-1]])

    def weights(b4_df: pd.DataFrame, fund_df: pd.DataFrame) -> dict[str, float] | None:
        snap = _snap(hl_ext_daily=ext, hl_perp_4h=b4_df, hl_funding_hourly=fund_df)
        return compute_goal100_target_weights(_SPECS[cid], snap, regime, {}, as_of_utc=as_of)

    base = weights(b4, fund)
    assert base
    # Rewriting everything older than the declared window (and one bar of margin) must not matter.
    cut = as_of.floor("D") - pd.Timedelta(days=days) - pd.Timedelta(hours=8)
    old_b4, old_fund = b4.copy(), fund.copy()
    old_b4.loc[old_b4["bar_utc"] < cut, "close"] = rng.uniform(50.0, 150.0, int((old_b4["bar_utc"] < cut).sum()))
    old_fund.loc[old_fund["hour_utc"] < cut, "funding_rate"] = rng.normal(0.0, 1e-3, int((old_fund["hour_utc"] < cut).sum()))
    assert weights(old_b4, old_fund) == base


def test_gate_ignores_cycles_without_a_trade(tmp_path: Path) -> None:
    def row(day: int, nav: float, turnover: float, active: int) -> dict[str, Any]:
        return {"ts_ms": _ms(2026, 11, 1) + day * DAY, "candidate_id": "X", "nav_usd": nav, "turnover_usd": turnover,
                "active_positions": active, "rebalanced": True}  # fmt: skip

    flat = [row(d, 25_000.0, 0.0, 0) for d in range(12)]
    gains = [25_000.0 * 1.01 ** (d + 1) * (1.0 + 0.001 * (d % 2)) for d in range(6)]
    ticks = pd.DataFrame(flat + [row(12 + d, nav, 1_000.0, 1) for d, nav in enumerate(gains)])
    stats = fp._compute_metrics_from_ticks(ticks, "X", tmp_path / "none.parquet")
    assert stats["traded_cycles"] == 6
    ready = {**stats, "corr_with_pap": 0.0, "target_cycles": 10, "rebalance_cycles": 18}
    assert fp._evaluate_gate(ready) is False
    assert fp._evaluate_gate({**ready, "traded_cycles": 10}) is True
    # The idle fortnight before the first trade is not part of the Sharpe.
    only = fp._compute_metrics_from_ticks(ticks.iloc[11:], "X", tmp_path / "none.parquet")
    assert stats["ann_sharpe"] == only["ann_sharpe"]


def test_breadth_ignores_coins_that_left_the_universe() -> None:
    days = pd.date_range("2026-06-01", "2026-12-23", tz="UTC")
    rows = [{"day": d, "coin": "BTC" if i == 0 else f"A{i}", "close": 100.0 * math.exp(0.004 * k)} for i in range(20) for k, d in enumerate(days)]
    rows += [{"day": d, "coin": f"DEAD{i}", "close": 100.0} for i in range(20) for d in days[:120]]
    panel = build_live_regime_panel(
        pd.DataFrame(columns=["day", "ticker", "close"]), pd.DataFrame(rows), None, as_of_utc=pd.Timestamp("2026-12-24T08:50Z")
    )
    assert panel["crypto_breadth_20d"].iloc[-1] == pytest.approx(1.0)
    assert panel["phase"].iloc[-1] == "P4_SPEC_ROTATION"


# ------------------------------------------------------------------------------------------------ strategy sandbox
def _market(hours: int, *, n: int = 8, seed: int = 0) -> af.WideMarket:
    rng = np.random.default_rng(seed)
    coins = ["BTC"] + [f"C{i}" for i in range(n - 1)]
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, (hours, n)), axis=0))
    start = _ms(2026, 9, 2, 5)
    frames = [
        pd.DataFrame(
            {"hour_ms": start + np.arange(hours) * H, "coin": c, "hl_close": close[:, j], "hl_open": close[:, j], "hl_high": close[:, j],
             "hl_low": close[:, j], "hl_notional_usd": 1e7, "hl_rate_h": 0.0, "hl_fund_next": 0.0}
        )
        for j, c in enumerate(coins)
    ]  # fmt: skip
    return af.build_wide_market(pd.concat(frames))


_BODY = "import numpy as np\nimport pandas as pd\n{top}\ndef generate_weights(view, config):\n    {body}\n    return view.hl_close * 0.0\n"


@pytest.mark.parametrize(
    ("top", "body"),
    [
        ("", "pd.io.common.os.listdir('.')"),
        ("", "np.lib.npyio.os"),
        ("import dataclasses", "dataclasses.sys.modules"),
        ("from collections import _sys", "pass"),
        ("from pandas import io", "pass"),
        ("from numpy import *", "pass"),
        ("", "x = pd\n    x.io"),
        ("", "(lambda m: m)(np)"),
        ("", "np.load('market_in.npz')"),
        ("", "pd.read_csv('x.csv')"),
        ("", "view.hl_close.to_pickle('x')"),
        ("", "view.hl_close.eval('BTC')"),
        ("", "view.hl_close.to_numpy().ctypes"),
        ("", "(i for i in ()).gi_frame.f_back"),
        ("", "().__class__"),
        ("", "__builtins__['__import__']('pandas')"),
        ("", "match view:\n        case dict(__class__=c):\n            pass"),
    ],
)
def test_sandbox_rejects_ways_out_through_allowed_packages(top: str, body: str) -> None:
    with pytest.raises(ss.StrategySandboxError):
        ss.validate_strategy_source(_BODY.format(top=top, body=body))


def test_sandbox_runtime_guard_stops_calls_the_ast_check_cannot_see(tmp_path: Path) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n", encoding="utf-8")
    market = _market(60)
    # A method picked by a string is invisible to the AST check.
    write = _BODY.format(top="", body=f"view.hl_close.apply('to_csv', path_or_buf={str(tmp_path / 'out.csv')!r})")
    with pytest.raises(ss.StrategySandboxError, match="sandbox denies open"):
        ss.run_strategy_on_wide_market(write, market)
    assert not (tmp_path / "out.csv").exists()

    probes = {
        "read": f"open({str(secret)!r}).read()",
        "listdir": f"os.listdir({str(tmp_path)!r})",
        "spawn": "subprocess.run(['true'])",
        "socket": "socket.socket().connect(('127.0.0.1', 9))",
        "libc": "ctypes.CDLL(None).getpid()",
        "remove": f"os.remove({str(secret)!r})",
    }
    code = (
        "import ctypes, os, socket, subprocess, sys\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "from hl_quant import strategy_sandbox as ss\n"
        "ss.install_runtime_guard()\n"
        f"for name, src in {probes!r}.items():\n"
        "    try:\n        exec(src)\n        print(name, 'ALLOWED')\n"
        "    except PermissionError:\n        print(name, 'denied')\n"
        "import scipy.stats\nprint('lazy import', scipy.stats.rankdata([2, 1]).tolist())\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True).stdout
    assert "ALLOWED" not in out and out.count("denied") == len(probes)
    assert "lazy import [2.0, 1.0]" in out
    assert secret.is_file()


def test_sandbox_input_holds_no_future_returns(tmp_path: Path) -> None:
    market = _market(60)
    path = tmp_path / "in.npz"
    ss._write_wide_market_npz(path, market)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"hours", *ss.VIEW_FIELDS}
        # Row t holds the close of t-1: the return of the bar being decided cannot be computed from it.
        np.testing.assert_allclose(data["hl_close"][1:], market.hl_close.to_numpy()[:-1])
        assert np.isnan(data["hl_close"][0]).all()


_MEMORY_MODEL = """
import numpy as np
import pandas as pd
def generate_weights(view, config):
    r = view.hl_close.pct_change().fillna(0.0).to_numpy()
    out, prev = np.zeros_like(r), np.zeros(r.shape[1])
    for t in range(1, len(r)):
        want = -(r[t] - r[t].mean())
        want = want / max(np.abs(want).sum(), 1e-12)
        if np.abs(prev).sum() < 1e-9:
            prev = want * 0.9
        out[t] = prev
    return pd.DataFrame(out, index=view.hours, columns=view.coins)
"""


def test_pool_history_starts_on_a_fixed_week_and_study_reports_start_dependence() -> None:
    window = hw.MIN_HISTORY_HOURS + hw.HISTORY_ANCHOR_HOURS
    long = _market(window + 30)
    entry = SimpleNamespace(source=_MEMORY_MODEL, config={})
    prices = {c: 1.0 for c in long.coins}
    books = []
    for end in (window, window + 1, window + 2):
        live = ss.slice_market(long, end, start_idx=end - window)
        start = hw.anchored_start(live.hours)
        assert len(live.hours) - start >= hw.MIN_HISTORY_HOURS
        assert int(live.hours[start]) % (hw.HISTORY_ANCHOR_HOURS * H) == 0
        books.append(next(evaluate_signals([entry], live, prices, min_assets=4, timeout=60.0, budget=60.0)).weights)
    assert books[0] and books[0] == books[1] == books[2]
    # Too little history to cut: the window is left as it is.
    assert hw.anchored_start(long.hours[: hw.MIN_HISTORY_HOURS]) == 0

    report, _, _ = ss.evaluate_strategy_full(_MEMORY_MODEL, long, truncation_hours=0, deep_gates=ss.DeepQualityGates())
    assert report.deep_metrics["live_window_l1_gap"] > 0.5
