"""Regressions for the XS findings of the audit of 24 December 2026."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hl_quant import hl_xs_meta_combiner as xmc
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.alpha.xsec.config import DATA_GAP_HOLD_HOURS
from hl_quant.apps.xsec.netting import allocate_netted_costs, execute_netted_batches
from hl_quant.hl_diagnostics_doctor import compute_config_hash
from hl_quant.scheduler import WorkerScheduler
from tests.micro_alpha_patching import patch_micro_alpha
from tests.synthetic_xs import make_synthetic_market
from tests.test_live_stop_watch import _write_breach

HOUR_MS = 3_600_000
T0 = (1_796_500_000_000 // HOUR_MS) * HOUR_MS
SLOT_MS = 5 * 60_000  # the combiner's :05 slot
_CTXS, _CANDLES, _FUNDING = make_synthetic_market(T0 + 40 * HOUR_MS, n_hours=840)

Market = tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]


def _live_configs() -> dict[str, xsec.XSecAlphaConfig]:
    """The configs the combiner runs on prod, without the reserve yield (it is read from other artifacts)."""
    cfgs = xmc._build_sleeve_configs(None, realistic_alo_fill=True)
    return {sid: replace(cfg, idle_cash_lending_apr_pct=0.0) for sid, cfg in cfgs.items()}


CFGS = _live_configs()


def _market(now_ms: int) -> Market:
    """One continuous market as it is known at ``now_ms``."""
    candles = {c: [r for r in rows if r["t"] + HOUR_MS <= now_ms] for c, rows in _CANDLES.items()}
    funding = {c: [r for r in rows if r["time"] <= now_ms] for c, rows in _FUNDING.items()}
    ctxs = {
        c: {**ctx, "mark_px": float(candles[c][-1]["c"]), "funding_hourly": 0.0, "impact_spread_bps": 4.0}
        for c, ctx in _CTXS.items()
    }
    return ctxs, candles, funding


def _tick(state_dir: Path, cfg: xsec.XSecAlphaConfig, now_ms: int, market: Market, **kwargs: Any) -> dict[str, Any]:
    ctxs, candles, funding = market
    return xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": False},
        **kwargs,
    )


def _slot(tick: int, cfg: xsec.XSecAlphaConfig) -> int:
    return T0 + SLOT_MS + int(tick * cfg.rebalance_interval_hours * HOUR_MS)


def _signed(state: dict[str, Any], coin: str) -> float:
    return float((state["positions"].get(coin) or {}).get("signed_notional_usd", 0.0))


def _build_book(state_dir: Path, cfg: xsec.XSecAlphaConfig, *, ticks: int = 3) -> tuple[dict[str, Any], str]:
    """Run a few ordinary ticks; return the state and its largest leg other than the BTC hedge."""
    state: dict[str, Any] = {}
    for tick in range(ticks):
        now = _slot(tick, cfg)
        state = _tick(state_dir, cfg, now, _market(now))["state"]
    victim = max((c for c in state["positions"] if c != "BTC"), key=lambda c: abs(_signed(state, c)))
    return state, victim


# --------------------------------------------------------------------- held coin, failed history load


def _lose_history(market: Market, coin: str, how: str) -> None:
    _, candles, _ = market
    if how == "last_bar":  # HTTP 429: the disk cache without the last closed bar
        candles[coin] = candles[coin][:-1]
    elif how == "nothing":  # no cache either
        candles.pop(coin)
    else:
        candles[coin] = [r for i, r in enumerate(candles[coin]) if i % 2]


@pytest.mark.parametrize("how", ["last_bar", "nothing", "gaps"])
@pytest.mark.parametrize("sid", sorted(CFGS))
def test_failed_history_load_does_not_close_a_held_leg(tmp_path: Path, sid: str, how: str) -> None:
    cfg = CFGS[sid]
    before, victim = _build_book(tmp_path / "book", cfg)
    _build_book(tmp_path / "control", cfg)
    now = _slot(3, cfg)
    market = _market(now)
    _lose_history(market, victim, how)
    res = _tick(tmp_path / "book", cfg, now, market)
    control = _tick(tmp_path / "control", cfg, now, _market(now))

    state = res["state"]
    assert res["tick"]["did_rebalance"] is True
    assert not [t for t in res["trades"] if t["coin"] == victim]
    assert _signed(state, victim) * _signed(before, victim) > 0
    assert state["last_signal_meta"]["data_gap_held"] == [victim]
    assert victim in state["last_signal_meta"]["rejected"]
    assert state["post_fill_neutrality"]["ok"], state["post_fill_neutrality"]
    assert state["latent_target_weights"][victim] == before["latent_target_weights"][victim]
    assert victim in control["state"]["positions"]
    after = _tick(tmp_path / "book", cfg, _slot(4, cfg), _market(_slot(4, cfg)))["state"]
    assert "data_gap_since_ms" not in after
    if cfg.rebalance_interval_hours == 1.0:
        # The EMA kept the coin: with the history back the leg is where it would have been anyway. (The 6h
        # ensemble book turns over too much in one step on this market to compare.)
        usual = _tick(tmp_path / "control", cfg, _slot(4, cfg), _market(_slot(4, cfg)))["state"]
        assert _signed(after, victim) == pytest.approx(_signed(usual, victim), rel=0.1)


def test_held_leg_without_history_closes_after_the_limit(tmp_path: Path) -> None:
    cfg = CFGS["xs_funding_vr_paper"]
    _, victim = _build_book(tmp_path, cfg)
    held_hours = 0
    for tick in range(3, 3 + int(DATA_GAP_HOLD_HOURS) + 3):
        now = _slot(tick, cfg)
        market = _market(now)
        market[1].pop(victim)
        res = _tick(tmp_path, cfg, now, market)
        assert res["state"]["post_fill_neutrality"]["ok"]
        if any(t["coin"] == victim for t in res["trades"]):
            break
        held_hours += 1
    assert held_hours == int(DATA_GAP_HOLD_HOURS)
    assert victim not in res["state"]["latent_target_weights"]


@pytest.mark.parametrize("field, value", [("oi_usd", 1e6), ("day_vol_usd", 1e6), ("impact_spread_bps", 500.0)])
def test_real_universe_exit_still_closes_a_leg_without_history(tmp_path: Path, field: str, value: float) -> None:
    cfg = CFGS["xs_funding_shock_paper"]
    _, victim = _build_book(tmp_path, cfg)
    now = _slot(3, cfg)
    market = _market(now)
    market[1].pop(victim)
    market[0][victim][field] = value
    state = _tick(tmp_path, cfg, now, market)["state"]
    assert victim not in state["latent_target_weights"]
    assert "data_gap_held" not in state["last_signal_meta"]


def test_hard_stop_and_drawdown_cut_still_apply_to_a_leg_without_history(tmp_path: Path) -> None:
    cfg = CFGS["xs_funding_shock_paper"]
    before, victim = _build_book(tmp_path / "stop", cfg)
    now = _slot(3, cfg)
    market = _market(now)
    market[1].pop(victim)
    market[0][victim]["mark_px"] *= 0.8 if _signed(before, victim) > 0 else 1.2
    stopped = _tick(tmp_path / "stop", cfg, now, market)
    assert victim not in stopped["state"]["positions"]
    assert [t["exit_reason"] for t in stopped["trades"] if t["coin"] == victim] == ["per_coin_stop_loss"]

    _build_book(tmp_path / "dd", cfg)
    path = tmp_path / "dd" / "state.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["hwm_equity_usd"] = doc["equity_usd"] / (1.0 - (cfg.dd_half_leverage_pct + 1.0) / 100.0)
    path.write_text(json.dumps(doc), encoding="utf-8")
    market = _market(now)
    market[1].pop(victim)
    cut = _tick(tmp_path / "dd", cfg, now, market)["state"]
    assert abs(_signed(cut, victim)) < 0.75 * abs(_signed(before, victim))
    assert cut["post_fill_neutrality"]["ok"]


def test_new_entry_without_history_is_still_refused() -> None:
    cfg = CFGS["xs_funding_shock_paper"]
    now = _slot(0, cfg)
    market = _market(now)
    market[1]["SOL"] = market[1]["SOL"][:-1]
    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=market[0],
        candles_by_coin=market[1],
        funding_by_coin=market[2],
        now_ms=now,
        cfg=cfg,
        prev_weights={"SOL": 0.05, "ETH": -0.05},
    )
    assert weights and "SOL" not in weights
    assert meta["rejected"]["SOL"] == "stale_candle_endpoint"


def test_combiner_keeps_the_leg_in_every_book(tmp_path: Path) -> None:
    def run(tick: int, lost: str | None = None) -> dict[str, dict[str, Any]]:
        now = T0 + SLOT_MS + tick * HOUR_MS
        ctxs, candles, funding = market = _market(now)
        if lost:
            _lose_history(market, lost, "last_bar")
        xmc.run_xs_meta_combiner_tick(
            data_root=tmp_path,
            now_ms=now,
            sleeve_configs=CFGS,
            live_ctxs=ctxs,
            candles_by_coin=candles,
            funding_by_coin=funding,
            btc_dvol_snap={"ok": False},
        )
        return {
            sid: json.loads((tmp_path / folder / "state.json").read_text(encoding="utf-8"))
            for sid, folder, _ in xmc.XS_SLEEVE_SPECS
        }

    for tick in range(3):
        before = run(tick)
    after = run(3, lost="SOL")
    hourly = [sid for sid, cfg in CFGS.items() if cfg.rebalance_interval_hours == 1.0]
    held = [sid for sid in hourly if abs(_signed(before[sid], "SOL")) > 0]
    assert held
    for sid in held:
        assert after[sid]["positions"]["SOL"]["qty"] == before[sid]["positions"]["SOL"]["qty"]
        assert after[sid]["post_fill_neutrality"]["ok"]


# --------------------------------------------------------------------------------------- soft trim


def _move_against(market: Market, state: dict[str, Any], coin: str, sigmas: float, cfg: xsec.XSecAlphaConfig) -> None:
    """Mark ``coin`` at a loss of ``sigmas`` of its stop horizon (3 trims the leg, 4.5 closes it)."""
    from hl_quant.alpha.xsec.risk import _estimate_coin_horizon_sigma_bps

    pos = state["positions"][coin]
    sigma = _estimate_coin_horizon_sigma_bps(
        coin, pos, candles_by_coin=market[1], sig_meta=None, now_ms=int(market[1][coin][-1]["T"]) + 1, cfg=cfg
    )
    assert sigma is not None
    btc_ret = market[0]["BTC"]["mark_px"] / pos["entry_btc_px"] - 1.0
    side = 1.0 if pos["qty"] > 0 else -1.0
    market[0][coin]["mark_px"] = pos["entry_px"] * (1.0 + pos["btc_beta"] * btc_ret - side * sigmas * sigma / 1e4)


def _trim_config(sid: str) -> xsec.XSecAlphaConfig:
    # The synthetic coins hardly move, so only the vol-scaled thresholds are left to act.
    return replace(CFGS[sid], soft_trim_min_bps=1.0, hard_stop_min_bps=1.0)


@pytest.mark.parametrize("sid", ["xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper"])
def test_soft_trim_cuts_in_full_on_a_rebalance_and_is_not_bought_back(tmp_path: Path, sid: str) -> None:
    cfg = _trim_config(sid)
    before, coin = _build_book(tmp_path, cfg)
    market = _market(_slot(3, cfg))
    _move_against(market, before, coin, 3.5, cfg)
    res = _tick(tmp_path, cfg, _slot(3, cfg), market)
    trims = [t for t in res["trades"] if t["coin"] == coin]
    assert [t["exit_reason"] for t in trims] == ["per_coin_soft_trim"]
    kept = abs(res["state"]["positions"][coin]["qty"])
    assert kept <= 0.5 * abs(before["positions"][coin]["qty"]) * 1.001
    assert res["state"]["post_fill_neutrality"]["ok"]

    gross = res["state"]["gross_leverage"]
    state = res["state"]
    for tick in (4, 5, 6):
        market = _market(_slot(tick, cfg))
        _move_against(market, state, coin, 2.0, cfg)  # still losing: the unchanged signal must not refill the leg
        state = _tick(tmp_path, cfg, _slot(tick, cfg), market)["state"]
        assert abs(state["positions"][coin]["qty"]) <= kept * (1.0 + 1e-9)
        limit = kept * market[0][coin]["mark_px"] / state["equity_usd"]
        assert abs(state["latent_target_weights"][coin]) <= limit * 1.01
        assert state["post_fill_neutrality"]["ok"]
        assert state["gross_leverage"] > 0.8 * gross  # one smaller cap does not shrink the whole book


def test_soft_trim_limit_ends_at_break_even(tmp_path: Path) -> None:
    cfg = _trim_config("xs_funding_shock_paper")
    before, coin = _build_book(tmp_path, cfg)
    market = _market(_slot(3, cfg))
    _move_against(market, before, coin, 3.5, cfg)
    state = _tick(tmp_path, cfg, _slot(3, cfg), market)["state"]
    kept = abs(state["positions"][coin]["qty"])
    assert state["positions"][coin]["soft_trim_applied"] is True

    market = _market(_slot(4, cfg))
    _move_against(market, state, coin, -3.0, cfg)  # back in profit
    pos = _tick(tmp_path, cfg, _slot(4, cfg), market)["state"]["positions"][coin]
    assert "soft_trim_applied" not in pos and "soft_trim_max_qty" not in pos
    for tick in range(5, 12):
        market = _market(_slot(tick, cfg))
        _move_against(market, {"positions": {coin: pos}}, coin, -3.0, cfg)
        pos = _tick(tmp_path, cfg, _slot(tick, cfg), market)["state"]["positions"][coin]
    assert abs(pos["qty"]) > kept


def test_soft_trim_between_rebalances_holds_too(tmp_path: Path) -> None:
    cfg = _trim_config("xs_funding_shock_paper")
    before, coin = _build_book(tmp_path, cfg)
    late = _slot(2, cfg) + 25 * 60_000
    market = _market(late)
    _move_against(market, before, coin, 3.5, cfg)
    trimmed_px = market[0][coin]["mark_px"]
    state = _tick(tmp_path, cfg, late, market, exit_only=True)["state"]
    kept = abs(state["positions"][coin]["qty"])
    assert kept == pytest.approx(0.5 * abs(before["positions"][coin]["qty"]), rel=1e-6)
    market = _market(_slot(3, cfg))
    market[0][coin]["mark_px"] = trimmed_px
    state = _tick(tmp_path, cfg, _slot(3, cfg), market)["state"]
    assert abs(state["positions"][coin]["qty"]) <= kept * (1.0 + 1e-9)


# ------------------------------------------------------------------------------- cost of urgent exits


def _taker_cost(cfg: xsec.XSecAlphaConfig, notional: float, impact_bps: float) -> float:
    return notional * (cfg.taker_fee_bps + max(cfg.min_slippage_bps, 0.5 * impact_bps)) / 1e4


@pytest.mark.parametrize("exit_only", [False, True])
def test_a_stop_pays_the_taker_price(tmp_path: Path, exit_only: bool) -> None:
    cfg = CFGS["xs_funding_shock_paper"]
    before, coin = _build_book(tmp_path, cfg)
    now = _slot(3, cfg)
    market = _market(now)
    market[0][coin]["mark_px"] *= 0.8 if _signed(before, coin) > 0 else 1.2
    res = _tick(tmp_path, cfg, now, market, exit_only=exit_only)
    (close,) = [t for t in res["trades"] if t["coin"] == coin]
    assert close["exit_reason"] == "per_coin_stop_loss"
    assert close["cost_usd"] == pytest.approx(_taker_cost(cfg, close["notional_usd"], 4.0), rel=1e-3)
    passive = [t for t in res["trades"] if t["coin"] != coin]
    assert passive and all(t["cost_usd"] < _taker_cost(cfg, t["notional_usd"], 4.0) for t in passive)


def test_combiner_charges_a_stop_as_taker() -> None:
    from hl_quant import hl_portfolio_netting as pn

    def intent(sid: str, delta: float, **kwargs: Any) -> pn.SleeveOrderIntent:
        return pn.SleeveOrderIntent("i", sid, "hypercore", "SOL", 0.0, -delta, delta, **kwargs)

    ctxs = {"SOL": {"impact_spread_bps": 4.0}}
    sid = "xs_funding_shock_paper"
    costs = {}
    for urgency in ("batch_hourly", "immediate"):
        intents = [intent(sid, -5_000.0, urgency=urgency)]
        batch = pn.execute_pretrade_netted_batch(intents, mid_prices={"SOL": 100.0})
        overrides, naive, external = allocate_netted_costs(intents, batch, ctxs=ctxs, cfgs=CFGS)
        costs[urgency] = overrides[sid]["SOL"]["cost_usd"]
        assert naive == pytest.approx(external) == pytest.approx(costs[urgency], abs=1e-3)
    assert costs["immediate"] == pytest.approx(_taker_cost(CFGS[sid], 5_000.0, 4.0))
    assert costs["batch_hourly"] < costs["immediate"]


# ------------------------------------------------------------------------ netting with sleeves outside the fund


def test_live_sleeve_gets_no_discount_from_a_sleeve_the_fund_does_not_hold(tmp_path: Path) -> None:
    from hl_quant import hl_portfolio_netting as pn
    from hl_quant.portfolio.xs_netting import ACTIVE_V5_CORE_XS_SLEEVES

    assert {"xs_clv_pressure_paper", "xs_funding_vr_paper"} <= ACTIVE_V5_CORE_XS_SLEEVES
    assert not {"xsec_alpha_paper", "xs_session_vol_paper", "xs_funding_shock_paper"} & ACTIVE_V5_CORE_XS_SLEEVES

    def costs(deltas: dict[str, float]) -> tuple[dict[str, float], dict[str, Any], float]:
        intents = [pn.SleeveOrderIntent("i", sid, "hypercore", "ETH", d, 0.0, d) for sid, d in deltas.items()]
        batch, overrides, _naive, external = execute_netted_batches(
            intents,
            mid_prices={"ETH": 2_000.0},
            batch_id="xs_meta:1",
            ctxs={"ETH": {"impact_spread_bps": 4.0}},
            cfgs=CFGS,
        )
        return {sid: o["ETH"]["cost_usd"] for sid, o in overrides.items()}, batch, external

    alone, _, _ = costs({"xs_clv_pressure_paper": -3_000.0})
    crossed, batch, external = costs({"xs_clv_pressure_paper": -3_000.0, "xs_session_vol_paper": 3_000.0})
    assert alone["xs_clv_pressure_paper"] > 0.5
    assert crossed["xs_clv_pressure_paper"] == pytest.approx(alone["xs_clv_pressure_paper"])
    assert external == pytest.approx(sum(crossed.values()), abs=1e-3)
    assert batch["internal_matched_one_way_usd"] == 0.0
    # Two real orders on one coin: both reach the order ledger.
    assert xmc._record_netted_batch_to_order_ledger(
        tmp_path, ts_ms=1, batch_id="xs_meta:1", allocations=batch["allocations"], mid_prices={"ETH": 2_000.0}
    ) == 2
    ids = {a["batch_id"] for a in batch["allocations"]}
    assert len(ids) == 2

    # Sleeves of the fund still cross each other at mid.
    inside, batch, _ = costs({"xs_clv_pressure_paper": -3_000.0, "xs_funding_vr_paper": 3_000.0})
    assert set(inside.values()) == {0.0}
    assert batch["netting_efficiency_pct"] == 100.0


# --------------------------------------------------------------------------------------- live stop watch


def _stop_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], exit_codes: list[int]
) -> WorkerScheduler:
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    monkeypatch.setenv("HL_XS_META_INCLUDE_PROMOTED_POOL", "true")

    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        calls.append(Path(cmd[1]).name)
        return exit_codes.pop(0) if exit_codes else 0

    return WorkerScheduler(data_dir=tmp_path, runner=runner, telegram_enabled=False, dependency_wait_s={})


def _watch(worker: WorkerScheduler, at: datetime) -> list[str]:
    now_ms = int(at.timestamp() * 1000)
    _write_breach(worker, now_ms, ["hl_xs_funding_shock_paper"])
    return worker.check_live_stops_once(now_ms=now_ms)


def test_failed_stop_tick_is_retried_in_a_minute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    worker = _stop_worker(tmp_path, monkeypatch, calls, [1, 0])
    t0 = datetime(2027, 1, 5, 10, 25, tzinfo=timezone.utc)
    attempts = [m for m in range(20) if _watch(worker, t0 + timedelta(minutes=m))]
    # 10:25 fails, 10:26 works, then the usual 15-minute pause holds.
    assert attempts == [0, 1, 16]


def test_stop_tick_skipped_by_a_busy_lock_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    worker = _stop_worker(tmp_path, monkeypatch, calls, [])
    t0 = datetime(2027, 1, 5, 10, 25, tzinfo=timezone.utc)
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_acquire_process_lock", lambda _name: None)  # another process runs the combiner
        _watch(worker, t0)
    assert calls == []
    _watch(worker, t0 + timedelta(minutes=1))
    assert calls == ["run_hl_xs_sleeve_exit_only_tick.py"]


def test_stop_tick_never_takes_the_slot_of_the_hourly_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hl_quant.scheduling.runner as runner_mod

    clock = {"now": datetime(2027, 1, 5, 10, 5, 5, tzinfo=timezone.utc)}

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return clock["now"]

    monkeypatch.setattr(runner_mod, "datetime", Clock)
    calls: list[str] = []
    worker = _stop_worker(tmp_path, monkeypatch, calls, [])
    worker.jobs = [j for j in worker.jobs if j.name == "xs_meta_combiner"]

    def poll(at: datetime) -> None:
        clock["now"] = at
        for job, _slot in worker.collect_due_jobs(at):
            worker.run_job(job)

    poll(clock["now"])
    calls.clear()
    clock["now"] = at = datetime(2027, 1, 5, 11, 5, 5, tzinfo=timezone.utc)  # five seconds past the slot
    assert _watch(worker, at) == []
    poll(at + timedelta(seconds=5))
    assert calls == ["run_hl_xs_meta_combiner_tick.py"]
    # The batch has started: a later breach is handled as usual.
    clock["now"] = at = at + timedelta(minutes=20)
    assert _watch(worker, at) == ["xs_funding_shock_paper"]


# ---------------------------------------------------------------------------- stop-or-hold measurement


@pytest.mark.parametrize("minute, exit_only", [(5, False), (30, True), (50, True)])
def test_stop_or_hold_measures_the_stops_of_an_hourly_book(tmp_path: Path, minute: int, exit_only: bool) -> None:
    cfg = replace(CFGS["xs_funding_shock_paper"], use_vol_scaled_soft_trim=False)
    before, coin = _build_book(tmp_path, cfg)
    path = tmp_path / "state.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    pos = doc["positions"][coin]
    pos["opened_ms"] = doc["stop_forward"]["start_ms"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    cfg = replace(cfg, stale_loser_hours=0.5)  # same rule, reached without 48 hours of ticks
    doc["config_hash"] = doc["stop_forward"]["config_hash"] = compute_config_hash(asdict(cfg))
    path.write_text(json.dumps(doc), encoding="utf-8")

    stop_ms = T0 + 3 * HOUR_MS + minute * 60_000
    market = _market(stop_ms)
    side = 1.0 if _signed(before, coin) > 0 else -1.0
    btc_ret = market[0]["BTC"]["mark_px"] / pos["entry_btc_px"] - 1.0
    market[0][coin]["mark_px"] = pos["entry_px"] * (1.0 + pos["btc_beta"] * btc_ret - side * 0.09)
    report = _tick(tmp_path, cfg, stop_ms, market, exit_only=exit_only)["state"]["stop_forward"]
    assert (report["incremental_closes"], report["excluded"], report["pending"]) == (1, 0, 1)
    for hour in range(1, 25):
        now = T0 + (3 + hour) * HOUR_MS + SLOT_MS
        report = _tick(tmp_path, cfg, now, _market(now))["state"]["stop_forward"]
    # Later stops of other legs may still be pending; none of them lost its series.
    assert (report["completed"], report["censored"]) == (1, 0)


# --------------------------------------------------------------------------------------------- micro alpha


class _InfoApi:
    """Hyperliquid ``/info`` with case-sensitive coins and settlements stamped 76 ms past the hour."""

    def __init__(self, listed: str, settle_ms: list[int]) -> None:
        self.listed = listed
        self.settle_ms = settle_ms
        self.asked: list[str] = []

    def __enter__(self) -> _InfoApi:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def post(self, _url: str, json: dict[str, Any], **_kwargs: Any) -> Any:
        body: Any = []
        if json["type"] == "metaAndAssetCtxs":
            ctx = {"markPx": "0.01", "funding": "0.0008", "openInterest": "9e9", "impactPxs": ["0.00999", "0.01001"]}
            body = [{"universe": [{"name": self.listed}]}, [ctx]]
        else:
            req = json.get("req", json)
            self.asked.append(req["coin"])
            if req["coin"] == self.listed and json["type"] == "fundingHistory":
                body = [
                    {"coin": self.listed, "fundingRate": "0.0008", "time": t}
                    for t in self.settle_ms
                    if req["startTime"] <= t <= req["endTime"]
                ]
            elif req["coin"] == self.listed and json["type"] == "candleSnapshot":
                body = [{"t": req["startTime"] + i * HOUR_MS, "c": 1.0 + 0.01 * (i % 3)} for i in range(30)]
        return SimpleNamespace(status_code=200, json=lambda: body)


@pytest.fixture
def micro_cli(monkeypatch: pytest.MonkeyPatch) -> Any:
    from scripts.analytics import run_hl_micro_alpha_paper_tick as cli

    patch_micro_alpha(monkeypatch, "_API_NAMES", {}, cli=cli)
    return cli


def test_micro_alpha_counts_only_settlements_after_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, micro_cli: Any
) -> None:
    api = _InfoApi("PENDLE", [T0 + h * HOUR_MS + 76 for h in range(-3, 1)])
    patch_micro_alpha(monkeypatch, "make_client", lambda **_kwargs: api, cli=micro_cli)
    entry = {"coin": "PENDLE", "opened_ms": T0 - 210_000, "beta_hedged": False}  # :56:30, one settlement ahead
    (tmp_path / "state.json").write_text(json.dumps({"settlement_positions": {"PENDLE": entry}}), encoding="utf-8")
    settled = micro_cli._fetch_settled_funding_bps_for_open_positions(tmp_path, T0 + 15 * 60_000)
    assert settled == pytest.approx({"PENDLE": 8.0})


def test_micro_alpha_asks_the_api_for_the_listed_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, micro_cli: Any
) -> None:
    api = _InfoApi("kPEPE", [T0 + 76])
    patch_micro_alpha(monkeypatch, "make_client", lambda **_kwargs: api, cli=micro_cli)
    marks, funding_bps, oi_usd, _impact = micro_cli._fetch_live_hl_market_context()
    assert set(marks) == set(funding_bps) == {"KPEPE"}  # the ledger key stays upper case
    micro_cli._resolve_live_l1_bbo_spreads(
        data_root=tmp_path, live_funding_bps=funding_bps, live_oi_usd=oi_usd, impact_spread_bps={}, http_client=api
    )
    micro_cli._fetch_live_settlement_micro_rows(
        marks, funding_bps, oi_usd, now_ms=T0, min_abs_apr_pct=50.0, min_oi_usd=1e6
    )
    assert micro_cli._fetch_candle_returns(api, "KPEPE", T0 - 30 * HOUR_MS, T0)
    entry = {"coin": "KPEPE", "opened_ms": T0 - 210_000, "beta_hedged": False}
    (tmp_path / "state.json").write_text(json.dumps({"settlement_positions": {"KPEPE": entry}}), encoding="utf-8")
    settled = micro_cli._fetch_settled_funding_bps_for_open_positions(tmp_path, T0 + 15 * 60_000)
    assert settled == pytest.approx({"KPEPE": 8.0})
    assert len(api.asked) >= 5 and set(api.asked) == {"kPEPE"}


# ----------------------------------------------------------------------------------------- stale funding


@pytest.mark.parametrize("sid", ["xs_funding_shock_paper", "xsec_alpha_paper"])
@pytest.mark.parametrize("lost_hours", [30, None])
def test_stale_funding_keeps_a_held_leg_and_opens_nothing(tmp_path: Path, sid: str, lost_hours: int | None) -> None:
    cfg = CFGS[sid]
    before, victim = _build_book(tmp_path, cfg)
    now = _slot(3, cfg)
    market = _market(now)
    market[2][victim] = market[2][victim][:-lost_hours] if lost_hours else []
    res = _tick(tmp_path, cfg, now, market)
    meta = res["state"]["last_signal_meta"]
    assert meta["rejected"][victim] == "stale_funding_history"
    assert meta["data_gap_held"] == [victim]
    assert not [t for t in res["trades"] if t["coin"] == victim]
    weights, _ = xsec.compute_xsec_target_weights(
        live_ctxs=market[0], candles_by_coin=market[1], funding_by_coin=market[2], now_ms=now, cfg=cfg
    )
    assert weights and victim not in weights


def test_funding_of_two_weeks_ago_is_not_the_last_eight_hours(tmp_path: Path) -> None:
    cfg = CFGS["xs_funding_shock_paper"]
    before, _ = _build_book(tmp_path, cfg)
    now = _slot(3, cfg)
    market = _market(now)
    old = {c: rows[:-268] for c, rows in market[2].items()}
    res = _tick(tmp_path, cfg, now, (market[0], market[1], old))
    assert res["tick"]["did_rebalance"] is False
    assert res["state"]["positions"].keys() == before["positions"].keys()


def test_history_cut_short_by_a_failed_page_is_not_cached_as_fresh(tmp_path: Path) -> None:
    from hl_quant.apps.xsec.market import _fetch_paginated_funding_history

    end = T0 + SLOT_MS

    class Client:
        broken = True
        calls = 0

        def post(self, _url: str, json: dict[str, Any], **_kwargs: Any) -> Any:
            self.calls += 1
            if self.broken and self.calls == 2:
                return SimpleNamespace(status_code=429, json=lambda: None)
            first = -(-json["startTime"] // HOUR_MS)
            rows = [{"time": h * HOUR_MS + 36, "fundingRate": "0.00001"} for h in range(first, end // HOUR_MS + 1)]
            return SimpleNamespace(status_code=200, json=lambda: rows[:500])

    client: Any = Client()
    cut = _fetch_paginated_funding_history(client, "ETH", end - 768 * HOUR_MS, end, cache_dir=tmp_path)
    assert end - cut[-1]["time"] > 200 * HOUR_MS
    client.broken = False
    later = end + 5 * 60_000  # inside the 10-minute cache TTL
    full = _fetch_paginated_funding_history(client, "ETH", end - 768 * HOUR_MS, later, cache_dir=tmp_path)
    assert later - full[-1]["time"] < HOUR_MS
    calls = client.calls
    _fetch_paginated_funding_history(client, "ETH", end - 768 * HOUR_MS, later, cache_dir=tmp_path)
    assert client.calls == calls  # a complete history is served from the cache as before


def test_ensemble_leaves_out_a_coin_without_funding() -> None:
    from hl_quant.hl_rl_alpha_ensemble import compute_rl_alpha_ensemble_snapshot

    now = _slot(0, CFGS["xsec_alpha_paper"])
    _, candles, funding = _market(now)
    coins = sorted(candles)

    def weights(rates: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
        return compute_rl_alpha_ensemble_snapshot(candles, rates, eligible_coins=coins, now_ms=now).weights

    full = weights(funding)
    assert full["SOL"]
    assert "SOL" not in weights({**funding, "SOL": []})
    assert "SOL" not in weights({**funding, "SOL": funding["SOL"][:500]})
    # One late settlement is not an outage.
    late = weights({**funding, "SOL": funding["SOL"][:-1]})
    assert late["SOL"] * full["SOL"] > 0
    # BTC stays the beta benchmark even without its own funding.
    assert weights({**funding, "BTC": []}).keys() >= full.keys() - {"BTC"}


# ------------------------------------------------------------------------------- promoted pool, --exit-only


def test_exit_only_of_the_pool_keeps_legs_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant import hl_promoted_alpha_pool_paper as pap
    from scripts.analytics import run_hl_promoted_alpha_pool_tick as cli

    ctxs = {c: dict(mark_px=100.0, impact_spread_bps=4.0, oi_usd=5e7, day_vol_usd=5e7) for c in ("ETH", "SOL")}
    model = {"ETH": 0.08, "SOL": -0.08}, {"betas": {"ETH": 1.0, "SOL": 1.0}}
    monkeypatch.setattr(xsec, "compute_xsec_target_weights", lambda **_kwargs: model)
    cfg = pap.default_promoted_alpha_pool_config(idle_cash_lending_apr_pct=0.0)

    def tick(now_ms: int, **kwargs: Any) -> dict[str, Any]:
        return pap.run_promoted_alpha_pool_paper_tick(
            state_dir=tmp_path, cfg=cfg, now_ms=now_ms, live_ctxs=ctxs, candles_by_coin={}, **kwargs
        )["state"]["positions"]

    assert set(tick(T0)) == {"ETH", "SOL"}
    assert set(tick(T0 + HOUR_MS, exit_only=True)) == {"ETH", "SOL"}
    help_text = inspect.signature(cli.main).parameters["exit_only"].default.help
    assert "close all" not in help_text and "keeps open positions" in help_text


# ----------------------------------------------------------------------- history window of the promoted pool

POOL_WINDOW_HOURS = 672 + 24 + 168  # the longest model lookback, a day of slack, a week for the UTC anchor


@pytest.mark.parametrize("through_combiner", [False, True])
def test_pool_history_leaves_a_week_for_the_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, through_combiner: bool
) -> None:
    from hl_quant import hl_promoted_alpha_pool_paper as pap

    asked: list[int] = []

    def fetch(*_args: Any, lookback_hours: int, **_kwargs: Any) -> Market:
        asked.append(lookback_hours)
        return {}, {}, {}

    monkeypatch.setattr(xsec, "fetch_xsec_live_inputs", fetch)
    if through_combiner:
        xmc.run_xs_meta_combiner_tick(
            data_root=tmp_path, now_ms=T0, include_promoted_pool=True, btc_dvol_snap={"ok": False}
        )
    else:
        cfg = pap.default_promoted_alpha_pool_config()
        xsec.run_xsec_alpha_paper_tick(state_dir=tmp_path / "pool", cfg=cfg, now_ms=T0, btc_dvol_snap={"ok": False})
    assert asked == [POOL_WINDOW_HOURS]


def test_shared_cache_covers_the_longest_history_window(tmp_path: Path) -> None:
    from hl_quant.apps.xsec.market import _fetch_paginated_funding_history, fetch_hypercore_candles_cached

    class Client:
        def __init__(self) -> None:
            self.hours_asked: list[float] = []

        def post(self, _url: str, json: dict[str, Any], **_kwargs: Any) -> Any:
            req = json.get("req", json)
            self.hours_asked.append((req["endTime"] - req["startTime"]) / HOUR_MS)
            hours = range(-(-req["startTime"] // HOUR_MS), req["endTime"] // HOUR_MS + 1)
            if json["type"] == "fundingHistory":
                rows: list[dict[str, Any]] = [{"time": h * HOUR_MS + 36, "fundingRate": "0"} for h in hours][:500]
            else:
                rows = [{"t": h * HOUR_MS, "c": "1"} for h in hours][:5000]
            return SimpleNamespace(status_code=200, json=lambda: rows)

    window_ms = POOL_WINDOW_HOURS * HOUR_MS
    for name, fetch in (("candles", fetch_hypercore_candles_cached), ("funding", _fetch_paginated_funding_history)):
        client: Any = Client()
        cache_dir = tmp_path / name
        fetch(client, "ETH", T0 + SLOT_MS - window_ms, T0 + SLOT_MS, cache_dir=cache_dir)
        # A book with a short window writes the same file and must not cut the history of the pool.
        later = T0 + SLOT_MS + HOUR_MS
        fetch(client, "ETH", later - 192 * HOUR_MS, later, cache_dir=cache_dir)
        client.hours_asked.clear()
        later += HOUR_MS
        rows = fetch(client, "ETH", later - window_ms, later, cache_dir=cache_dir)
        assert len(rows) >= POOL_WINDOW_HOURS, name
        assert client.hours_asked and max(client.hours_asked) < 6, (name, client.hours_asked)
