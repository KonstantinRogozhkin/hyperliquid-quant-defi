"""Regressions for the XS and promoted-pool findings of the audit of 25 December 2026."""

from __future__ import annotations

from dataclasses import asdict, replace
import importlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_promoted_alpha_pool as pool
from hl_quant import hl_xs_meta_combiner as xmc
from hl_quant import strategy_sandbox as ss
from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.alpha.xsec.projection import _project_dollar_and_beta_neutral
from hl_quant.apps.xsec.book_params import book_params
from hl_quant.apps.xsec.market import fetch_hypercore_candles_cached, funding_fetch_requirements
from hl_quant.common import strategy_guard
from hl_quant.common.config_loader import load_scheduler_param_defaults
from hl_quant.hl_diagnostics_doctor import compute_config_hash
from hl_quant.hl_promoted_alpha_pool_paper import default_promoted_alpha_pool_config
from hl_quant.hl_xsec_alpha_paper import compute_xsec_target_weights, run_xsec_alpha_paper_tick
from hl_quant.live_stop_watch import book_config, scan_books
from hl_quant.portfolio.pool_models import MODEL_UNIVERSE_FILE, daily_model_universe
from hl_quant.portfolio.xs_netting import ACTIVE_V5_CORE_XS_SLEEVES
from hl_quant.scheduler import WorkerScheduler
from hl_quant.scheduling.specs import _apply_optional_v2_scheduler_jobs, build_job_specs
from tests.synthetic_xs import make_synthetic_market
from tests.test_live_stop_watch import NOW_MS, _marks, _state, _write_state
from tests.test_promoted_alpha_pool import CLV_8FEAT_STRATEGY, _make_synthetic_live_inputs, _write_model_bundle

REPO = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------- neutral projection under tight caps


def _basket(seed: int, n: int = 18) -> tuple[dict[str, float], dict[str, float]]:
    rng = np.random.default_rng(seed)
    coins = ["BTC", *(f"C{i:02d}" for i in range(n - 1))]
    raw = dict(zip(coins, rng.normal(size=n).tolist(), strict=True))
    betas = dict(zip(coins, [1.0, *rng.uniform(0.6, 1.6, size=n - 1).tolist()], strict=True))
    return raw, betas


def _project(raw: dict[str, float], betas: dict[str, float], caps: dict[str, float]) -> dict[str, float]:
    out = _project_dollar_and_beta_neutral(
        raw,
        betas,
        target_gross=1.5,
        max_single_weight=0.12,
        btc_beta_neutralize=True,
        allow_btc_hedge=True,
        per_coin_caps=caps,
    )
    assert abs(sum(out.values())) < 1e-4
    assert abs(sum(w * betas[c] for c, w in out.items())) < 1e-4
    assert all(abs(w) <= caps[c] + 1e-9 for c, w in out.items())
    return out


def _gross(weights: dict[str, float]) -> float:
    return sum(abs(w) for w in weights.values())


@pytest.mark.parametrize("seed", range(8))
def test_one_tight_leg_does_not_shrink_the_whole_book(seed: int) -> None:
    raw, betas = _basket(seed)
    caps = dict(zip(raw, np.random.default_rng(100 + seed).uniform(0.04, 0.12, size=len(raw)).tolist(), strict=True))
    full = _gross(_project(raw, betas, caps))
    for tight in raw.keys() - {"BTC"}:
        # The leg goes, and at most as much on the other side of the book: under a fifth of it.
        assert _gross(_project(raw, betas, {**caps, tight: 0.005})) > 0.8 * full, tight


@pytest.mark.parametrize("seed", range(8))
def test_a_coin_with_no_room_gets_no_weight(seed: int) -> None:
    raw, betas = _basket(seed, n=8)
    out = _project(raw, betas, {**dict.fromkeys(raw, 0.13), "C03": 0.0})
    assert "C03" not in out


# --------------------------------------------------------------------- one set of scheduler parameters for the books

BOOK_JOBS = {
    "xsec_alpha_paper": ("run_hl_xsec_alpha_paper_tick", "hl_quant.hl_xsec_alpha_paper", "run_xsec_alpha_paper_tick"),
    "xs_funding_shock_paper": (
        "run_hl_xs_funding_shock_paper_tick",
        "hl_quant.hl_xs_funding_shock_paper",
        "run_xs_funding_shock_paper_tick",
    ),
    "xs_session_vol_paper": (
        "run_hl_xs_session_vol_paper_tick",
        "hl_quant.hl_xs_session_vol_paper",
        "run_xs_session_vol_paper_tick",
    ),
    "xs_clv_pressure_paper": (
        "run_hl_xs_clv_pressure_paper_tick",
        "hl_quant.hl_xs_clv_pressure_paper",
        "run_xs_clv_pressure_paper_tick",
    ),
    "xs_funding_vr_paper": (
        "run_hl_xs_funding_vr_paper_tick",
        "hl_quant.hl_xs_funding_vr_paper",
        "run_xs_funding_vr_paper_tick",
    ),
    "promoted_alpha_pool_paper": (
        "run_hl_promoted_alpha_pool_tick",
        "hl_quant.hl_promoted_alpha_pool_paper",
        "run_promoted_alpha_pool_paper_tick",
    ),
}
ALL_SPECS = (*xmc.XS_SLEEVE_SPECS, xmc.PROMOTED_POOL_SLEEVE_SPEC)


class _Captured(Exception):
    pass


def _standalone_job_config(sid: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> XSecAlphaConfig:
    """The config the standalone job builds from its real argv."""
    script, module, runner = BOOK_JOBS[sid]
    seen: list[XSecAlphaConfig] = []

    def capture(*_args: object, cfg: XSecAlphaConfig, **_kwargs: object) -> None:
        seen.append(cfg)
        raise _Captured

    monkeypatch.setattr(importlib.import_module(module), runner, capture)
    argv = {j.name: j for j in build_job_specs()}[sid].build_command(REPO, tmp_path, False)
    result = CliRunner().invoke(importlib.import_module(f"scripts.analytics.{script}").app, argv[2:])
    assert isinstance(result.exception, _Captured), result.output
    return seen[0]


@pytest.mark.parametrize("sid", sorted(BOOK_JOBS))
def test_combiner_and_standalone_job_build_the_same_config(
    sid: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in [k for k in os.environ if k.startswith("HL_")]:
        monkeypatch.delenv(key)
    combiner = xmc._build_sleeve_configs(None, specs=ALL_SPECS)
    assert compute_config_hash(asdict(combiner[sid])) == compute_config_hash(
        asdict(_standalone_job_config(sid, tmp_path, monkeypatch))
    )
    # Every parameter reaches the running book from the environment, and both builders read it alike.
    for step, (field, name) in enumerate(book_params(sid).items()):
        value = 1.01 + step / 100
        monkeypatch.setenv(name, str(value))
        assert getattr(xmc._build_sleeve_configs(None, specs=ALL_SPECS)[sid], field) == value, name
        assert getattr(_standalone_job_config(sid, tmp_path, monkeypatch), field) == value, name


def test_book_params_come_from_the_versioned_profile() -> None:
    names = {name for sid in BOOK_JOBS for name in book_params(sid).values()}
    in_code = {f"HL_XSEC_ALPHA_{gate}" for gate in ("MIN_OI_USD", "MIN_VOL_USD", "MAX_IMPACT_BPS")}
    profile = {n for n in load_scheduler_param_defaults() if n.startswith(("HL_XS", "HL_PROMOTED_POOL"))}
    assert names - in_code == profile


def test_stop_tick_and_stop_watch_use_the_combiner_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_XS_FSHOCK_MAX_IMPACT_BPS", "11")
    combiner = xmc._build_sleeve_configs(None)["xs_funding_shock_paper"]
    assert combiner.max_impact_spread_bps == 11.0
    assert book_config("xs_funding_shock_paper") == combiner


def test_a_parameter_that_is_not_a_number_stops_the_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_XS_CLV_GROSS_LEV", "1,25")
    with pytest.raises(ValueError, match="HL_XS_CLV_GROSS_LEV"):
        xmc._build_sleeve_configs(None)


def test_a_bad_parameter_of_one_book_keeps_the_live_stops_of_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_XS_CLV_GROSS_LEV", "1,25")
    books = ["xs_clv_pressure_paper", "xs_funding_shock_paper"]
    for sid in books:
        _write_state(tmp_path, f"hl_{sid}", _state())
    hits = scan_books(
        tmp_path,
        _marks({"SOL": 195.0, "BTC": 100_000.0}),
        now_ms=NOW_MS,
        job_names=books,
        next_slot_ms=lambda _n: NOW_MS + 30 * 60_000,
        last_trigger_ms={},
        is_running=lambda _n: False,
    )
    assert [name for name, _ in hits] == ["xs_funding_shock_paper"]


# --------------------------------------------------------------------- one broken book, one lost row, one open bar

HOUR_MS = 3_600_000
T0 = (1_798_000_000_000 // HOUR_MS) * HOUR_MS
_CTXS, _CANDLES, _FUNDING = make_synthetic_market(T0 + 30 * HOUR_MS, n_hours=840)


def _market(now_ms: int) -> dict[str, Any]:
    """One continuous market as it is known at ``now_ms``."""
    candles = {c: [r for r in rows if r["t"] + HOUR_MS <= now_ms] for c, rows in _CANDLES.items()}
    return {
        "live_ctxs": {
            c: {**ctx, "mark_px": float(candles[c][-1]["c"]), "funding_hourly": 0.0, "impact_spread_bps": 4.0}
            for c, ctx in _CTXS.items()
        },
        "candles_by_coin": candles,
        "funding_by_coin": {c: [r for r in rows if r["time"] <= now_ms] for c, rows in _FUNDING.items()},
        "btc_dvol_snap": {"ok": False},
    }


def _last_tick(root: Path, sid: str) -> int:
    return int(json.loads((root / f"hl_{sid}" / "state.json").read_text())["last_tick_ms"])


def test_broken_book_outside_the_fund_does_not_stop_the_books_of_the_fund(tmp_path: Path) -> None:
    now = T0 + 5 * 60_000
    xmc.run_xs_meta_combiner_tick(data_root=tmp_path, now_ms=now, **_market(now))
    (tmp_path / "hl_xs_session_vol_paper" / "state.json").write_text('{"broken', encoding="utf-8")

    now += HOUR_MS
    result = xmc.run_xs_meta_combiner_tick(data_root=tmp_path, now_ms=now, **_market(now))
    assert "error" in result["sleeve_results"]["xs_session_vol_paper"]
    assert ACTIVE_V5_CORE_XS_SLEEVES
    for sid in ACTIVE_V5_CORE_XS_SLEEVES:
        assert _last_tick(tmp_path, sid) == now
    # The job itself still fails, so the broken book is seen.
    script = importlib.import_module("scripts.analytics.run_hl_xs_meta_combiner_tick")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xmc, "run_xs_meta_combiner_tick", lambda *_a, **_k: result)
        assert CliRunner().invoke(script.app, ["--data-root", str(tmp_path)]).exit_code == 2

    # A book the fund holds is not skipped in silence.
    (tmp_path / "hl_xs_funding_shock_paper" / "state.json").write_text('{"broken', encoding="utf-8")
    now += HOUR_MS
    with pytest.raises(ValueError):
        xmc.run_xs_meta_combiner_tick(data_root=tmp_path, now_ms=now, **_market(now))


@pytest.mark.parametrize(("exit_code", "runs"), [(2, 1), (1, 2)])
def test_broken_book_outside_the_fund_does_not_tick_the_fund_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int, runs: int
) -> None:
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")
    job = {j.name: j for j in _apply_optional_v2_scheduler_jobs(build_job_specs())}["xs_meta_combiner"]
    calls: list[list[str]] = []

    def runner(cmd: list[str], _env: dict[str, str], _timeout_s: float) -> int:
        calls.append(cmd)
        return exit_code

    sched = WorkerScheduler(
        data_dir=tmp_path, jobs=[job], telegram_enabled=False, runner=runner, readonly_retry_delay_s=0.0
    )
    # A batch that failed as a whole is retried; one whose fund books have ticked is not.
    assert sched.run_job(job) == exit_code
    assert len(calls) == runs
    assert sched._run_entry(job)["state"] == "failed"


@pytest.mark.parametrize("lost", ["row", "impact_spread", "price"])
@pytest.mark.parametrize("sid", ["xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper"])
def test_one_incomplete_exchange_list_keeps_the_leg_and_its_average(tmp_path: Path, sid: str, lost: str) -> None:
    cfg = replace(xmc._build_sleeve_configs(None)[sid], idle_cash_lending_apr_pct=0.0)
    state: dict[str, Any] = {}
    for tick in range(3):
        now = T0 + tick * HOUR_MS + 5 * 60_000
        state = run_xsec_alpha_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=now, **_market(now))["state"]
    signed = {c: p["signed_notional_usd"] for c, p in state["positions"].items() if c != "BTC"}
    victim = max(signed, key=lambda c: abs(signed[c]))
    latent = state["latent_target_weights"][victim]

    now += HOUR_MS
    market = _market(now)
    if lost == "row":
        market["live_ctxs"].pop(victim)
    else:
        market["live_ctxs"][victim][{"impact_spread": "impact_spread_bps", "price": "mark_px"}[lost]] = (
            None if lost == "impact_spread" else 0.0
        )
    result = run_xsec_alpha_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=now, **market)
    assert result["tick"]["did_rebalance"] is True
    assert not [t for t in result["trades"] if t["coin"] == victim]
    assert result["state"]["latent_target_weights"][victim] == latent
    assert result["state"]["data_gap_since_ms"] == {victim: now}

    now += HOUR_MS
    after = run_xsec_alpha_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=now, **_market(now))["state"]
    assert after["positions"][victim]["signed_notional_usd"] * signed[victim] > 0.0
    assert "data_gap_since_ms" not in after


def test_candle_cache_of_the_previous_hour_is_not_fresh(tmp_path: Path) -> None:
    """The stat-arb monitor stores the open 16:00 bar at 16:59; at 17:05 the books need its real close."""
    hour = T0
    bars = [{"t": hour - i * HOUR_MS, "c": "100.0"} for i in range(80, 0, -1)]
    price = {"open_bar": "105.9"}
    calls: list[int] = []

    def answer(request: httpx.Request) -> httpx.Response:
        req = json.loads(request.content)["req"]
        calls.append(req["startTime"])
        rows = [*bars, {"t": hour, "c": price["open_bar"]}]
        return httpx.Response(200, json=[r for r in rows if req["startTime"] <= r["t"] <= req["endTime"]])

    with httpx.Client(transport=httpx.MockTransport(answer)) as client:

        def close_at(now_ms: int) -> str:
            rows = fetch_hypercore_candles_cached(client, "BTC", hour - 72 * HOUR_MS, now_ms, cache_dir=tmp_path)
            return next(r["c"] for r in rows if r["t"] == hour)

        assert close_at(hour + 59 * 60_000) == "105.9"
        price["open_bar"] = "106.0"  # the last minute of the hour
        assert close_at(hour + 65 * 60_000) == "106.0"
        seen = len(calls)
        assert close_at(hour + 66 * 60_000) == "106.0"
        assert len(calls) == seen  # within the hour the cache still answers


# --------------------------------------------------------------------- promoted pool: import check


def test_source_check_never_runs_a_forbidden_module(monkeypatch: pytest.MonkeyPatch) -> None:
    imported: list[str] = []
    real = importlib.import_module

    def spy(name: str, package: str | None = None) -> Any:
        imported.append(name)
        return real(name, package)

    monkeypatch.setattr(strategy_guard.importlib, "import_module", spy)
    body = "\ndef generate_weights(market, config):\n    return market.hl_close * 0.0\n"
    for bad in ("numpy.f2py.__main__", "scipy.__main__", "numpy.testing", "pandas.io.common"):
        with pytest.raises(strategy_guard.StrategySandboxError, match="forbidden module access"):
            strategy_guard.validate_strategy_source(f"import {bad}{body}")
        assert bad not in imported

    monkeypatch.setattr(strategy_guard.importlib, "import_module", lambda _name: sys.exit(2))
    with pytest.raises(strategy_guard.StrategySandboxError, match="exits on import"):
        strategy_guard.validate_strategy_source(f"import numpy{body}")


# --------------------------------------------------------------------- promoted pool: live record of the models

DAY_MS = 24 * HOUR_MS


def _registry(tmp_path: Path, n_models: int = 1) -> Path:
    reg_dir = tmp_path / "registry"
    models = [
        _write_model_bundle(
            reg_dir,
            public_id=f"hl_model{i}",
            name=f"model_{i}",
            direction="funding_shock",
            source=f"{CLV_8FEAT_STRATEGY}\n# {i}\n",
        )
        for i in range(n_models)
    ]
    (reg_dir / "registry.json").write_text(json.dumps({"models": models}), encoding="utf-8")
    return reg_dir


def _evaluate(tmp_path: Path, reg_dir: Path, inputs: tuple[Any, ...], coins: list[str]) -> Any:
    now_ms, _, candles, funding = inputs
    return pool.evaluate_promoted_alpha_pool_snapshot(
        candles, funding, eligible_coins=coins, now_ms=now_ms, registry_dir=reg_dir, state_dir=tmp_path / "state"
    )


def _tracker(tmp_path: Path) -> dict[str, dict[str, Any]]:
    return json.loads((tmp_path / "state" / "model_tracker.json").read_text())["models"]


def test_hourly_liquidity_filter_does_not_change_what_the_models_see(tmp_path: Path) -> None:
    reg_dir = _registry(tmp_path)
    first, second = _make_synthetic_live_inputs(hours=60), _make_synthetic_live_inputs(hours=61)
    assert first[0] // DAY_MS == second[0] // DAY_MS
    coins = sorted(first[2])
    thin = "INJ"
    _evaluate(tmp_path, reg_dir, first, coins)
    assert thin in _tracker(tmp_path)["hl_model0"]["last_weights"]
    # One hour later its 24h volume is just under the floor: the model keeps the pair, the book does not trade it.
    snap = _evaluate(tmp_path, reg_dir, second, [c for c in coins if c != thin])
    assert snap.coins_used == len(coins)
    assert thin in _tracker(tmp_path)["hl_model0"]["last_weights"]

    now_ms, ctxs, candles, funding = _make_synthetic_live_inputs(hours=240)
    ctxs[thin]["day_vol_usd"] = 1_900_000.0
    state = tmp_path / "book"
    state.mkdir()
    (state / MODEL_UNIVERSE_FILE).write_text(
        json.dumps({"day": now_ms // DAY_MS, "coins": coins, "last_passed_ms": dict.fromkeys(coins, now_ms)})
    )
    weights, meta = compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        now_ms=now_ms,
        cfg=default_promoted_alpha_pool_config(registry_dir=str(reg_dir)),
        state_dir=state,
    )
    assert weights and thin not in weights
    assert meta["rejected"][thin].startswith("vol<")
    # The market fetch keeps loading the history of a coin of the day whatever its volume is.
    (state / "model_tracker.json").unlink()
    required, _ = funding_fetch_requirements({}, state, default_promoted_alpha_pool_config())
    assert thin in required


def test_model_universe_changes_once_a_day_and_forgets_a_coin_that_stays_out(tmp_path: Path) -> None:
    def seen(hour: int, passed: list[str]) -> list[str]:
        return daily_model_universe(tmp_path, passed, 20_000 * DAY_MS + hour * HOUR_MS)

    assert seen(5, ["BTC", "ETH", "XPL"]) == ["BTC", "ETH", "XPL"]
    assert seen(6, ["BTC", "ETH"]) == ["BTC", "ETH", "XPL"]
    assert seen(7, ["BTC", "ETH", "NEW"]) == ["BTC", "ETH", "XPL"]
    # NEW joins at midnight whatever its volume is then, so its history must already be loaded for that tick.
    required, _ = funding_fetch_requirements({}, tmp_path, default_promoted_alpha_pool_config())
    assert set(required) >= {"BTC", "ETH", "NEW", "XPL"}
    assert seen(24, ["BTC", "ETH"]) == ["BTC", "ETH", "NEW", "XPL"]
    assert seen(47, ["BTC", "ETH"]) == ["BTC", "ETH", "NEW", "XPL"]
    assert seen(48, ["BTC", "ETH"]) == ["BTC", "ETH"]


def _roll(rec: dict[str, Any], hours: int, *, held: bool, rng: np.random.Generator) -> dict[str, Any]:
    entry = _model_entry()
    now_ms = int(rec.get("last_tick_ms") or 1_796_800_000_000)
    prices = dict(rec.get("last_prices") or {"BTC": 60_000.0, "ETH": 2_000.0, "SOL": 100.0})
    for _ in range(hours):
        now_ms += HOUR_MS
        prices["BTC"] *= 1.0 + float(rng.normal(0.0, 0.005))
        prices["ETH"] *= 1.0 + float(rng.normal(0.002 if held else 0.0, 0.001))
        rec = pool._update_model_tracker_entry(
            rec,
            entry=entry,
            new_weights={"ETH": 0.5, "SOL": -0.5} if held else {},
            latest_prices=prices,
            latest_rates={"ETH": 0.0, "SOL": 0.0},
            funding_by_coin={
                c: [{"time": now_ms // HOUR_MS * HOUR_MS, "fundingRate": 0.0}] for c in ("ETH", "SOL")
            },
            now_ms=now_ms,
            policy=pool.PromotedAlphaPolicy(),
            runtime_error=None,
        )
    return rec


def _model_entry() -> pool.PromotedAlphaEntry:
    return pool.PromotedAlphaEntry(
        "hl_idle", "idle", "dir", "hl_single_venue", "shadow", "active", "a" * 64, "2026-12-25", "test", "dummy"
    )


def test_hours_without_a_position_are_no_live_proof() -> None:
    rng = np.random.default_rng(3)
    idle = _roll(_roll(_roll({}, 20, held=False, rng=rng), 9, held=True, rng=rng), 160, held=False, rng=rng)
    assert idle["live_hours"] >= 168.0 and idle["live_tstat"] >= 1.0
    assert idle["live_effective_hours"] <= 10.0 and idle["obs_count"] <= 10
    assert idle["effective_tier"] == "shadow"
    # The same edge held through the whole week does graduate.
    assert _roll({}, 170, held=True, rng=rng)["effective_tier"] in {"sandbox", "core"}


def test_tracker_follows_the_model_at_its_own_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg_dir = _registry(tmp_path, 2)
    inputs = _make_synthetic_live_inputs(hours=60)
    gross = {"# 0": 0.05, "# 1": 3.0}

    def run(source: str, market: Any, **_kwargs: Any) -> Any:
        frame = market.hl_close * 0.0
        size = next(v for k, v in gross.items() if k in source)
        frame.iloc[-1] = 0.0
        frame.iloc[-1, :2] = [size / 2, -size / 2]
        return frame, "hl_single_venue"

    monkeypatch.setattr(ss, "run_strategy_on_wide_market", run)
    snap = _evaluate(tmp_path, reg_dir, inputs, sorted(inputs[2]))
    tracked = {pid: sum(abs(w) for w in rec["last_weights"].values()) for pid, rec in _tracker(tmp_path).items()}
    # Research judged the 0.05 book at 0.05; only leverage above 1.0 is cut.
    assert tracked["hl_model0"] == pytest.approx(0.05, abs=1e-6)
    assert tracked["hl_model1"] == pytest.approx(1.0, abs=1e-6)
    # The ensemble still gives each model an equal share of capital.
    assert sum(abs(w) for w in snap.weights.values()) == pytest.approx(1.0, abs=1e-6)


def test_broken_sandbox_does_not_quarantine_every_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg_dir = _registry(tmp_path, 6)
    real = ss.run_strategy_on_wide_market
    _evaluate(tmp_path, reg_dir, inputs := _make_synthetic_live_inputs(hours=60), sorted(inputs[2]))
    before = _tracker(tmp_path)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise ss.StrategySandboxError("strategy execution timed out after 15.0s")

    monkeypatch.setattr(ss, "run_strategy_on_wide_market", broken)
    for hours in (61, 62, 63):
        snap = _evaluate(tmp_path, reg_dir, inputs := _make_synthetic_live_inputs(hours=hours), sorted(inputs[2]))
        assert {m["deferred_reason"] for m in snap.model_summaries} == {"sandbox"}
    assert _tracker(tmp_path) == before
    monkeypatch.setattr(ss, "run_strategy_on_wide_market", real)
    snap = _evaluate(tmp_path, reg_dir, inputs := _make_synthetic_live_inputs(hours=64), sorted(inputs[2]))
    assert snap.active_models == 6 and snap.quarantined_models == 0
