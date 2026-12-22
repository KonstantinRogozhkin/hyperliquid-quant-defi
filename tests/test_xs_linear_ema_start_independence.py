"""The target book of an XS sleeve must follow its signal, not the date the sleeve was started."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hl_quant import hl_xs_funding_shock_paper as xsfs
from hl_quant import hl_xs_funding_vr_paper as xfvr
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.alpha.xsec.config import with_linear_ema
from hl_quant.apps.xsec.signals import compute_xsec_target_weights
from tests.synthetic_xs import make_synthetic_market

HOUR = 3_600_000
T0 = 1_796_400_000_000 // HOUR * HOUR
COINS = ["BTC", *(f"C{i:02d}" for i in range(13))]
WARMUP_H = 200
SHOCK = xsfs.default_xs_funding_shock_config()
# Same signal as the live sleeve on shorter windows and a faster EMA, to keep the replay short.
VR = replace(
    xfvr.default_xs_funding_vr_config(), nfrc_lookback_hours=120, var_ratio_lookback_hours=72, weight_ema_alpha=0.08
)


@pytest.fixture(scope="module")
def market() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    n = WARMUP_H + 160
    btc = rng.normal(0, 0.004, n)
    candles, funding = {}, {}
    for coin in COINS:
        px = 100.0 * np.exp(np.cumsum(btc if coin == "BTC" else btc + rng.normal(0, 0.008, n)))
        rate = np.convolve(rng.normal(0, 2e-5, n + 7), np.ones(8) / 8, mode="valid")
        candles[coin] = [{"t": T0 + i * HOUR, "h": p * 1.002, "l": p * 0.998, "c": p, "v": 1e6} for i, p in enumerate(px)]
        funding[coin] = [{"time": T0 + (i + 1) * HOUR, "fundingRate": r} for i, r in enumerate(rate)]
    return {"candles": candles, "funding": funding, "n": n}


def _replay(
    market: dict[str, Any], cfg: xsec.XSecAlphaConfig, start: int, prev: dict[str, float] | None = None
) -> tuple[np.ndarray, dict[str, float]]:
    """Hourly target weights from ``start`` to the end of the sample; returns the last book and its state."""
    weights: dict[str, float] = {}
    for i in range(start, market["n"]):
        lo = i - WARMUP_H + 1
        candles = {c: rows[lo : i + 1] for c, rows in market["candles"].items()}
        ctxs = {
            c: {"mark_px": rows[-1]["c"], "oi_usd": 5e7, "day_vol_usd": 5e7, "impact_spread_bps": 5.0}
            for c, rows in candles.items()
        }
        weights, meta = compute_xsec_target_weights(
            live_ctxs=ctxs,
            candles_by_coin=candles,
            funding_by_coin={c: rows[lo : i + 1] for c, rows in market["funding"].items()},
            now_ms=T0 + (i + 1) * HOUR + 300_000,
            cfg=cfg,
            prev_weights=prev,
            equity_usd=50_000.0,
        )
        assert weights, meta
        prev = meta.get("latent_weights", weights)
    return np.array([weights.get(c, 0.0) for c in COINS]), dict(prev or {})


@pytest.mark.parametrize("cfg", [SHOCK, VR], ids=["funding_shock", "funding_vr"])
def test_linear_ema_book_does_not_depend_on_the_start_date(market: dict[str, Any], cfg: xsec.XSecAlphaConfig) -> None:
    linear = with_linear_ema(cfg)
    early, _ = _replay(market, linear, WARMUP_H)
    late, _ = _replay(market, linear, WARMUP_H + 40)
    # The strongest start effect there is: the same day with every position reversed.
    first, _ = _replay({**market, "n": WARMUP_H + 41}, cfg, WARMUP_H + 40)
    opposite = {c: -float(w) for c, w in zip(COINS, first, strict=True)}
    reversed_start, _ = _replay(market, linear, WARMUP_H + 40, opposite)

    gross = np.abs(early).sum()
    assert gross > 0.1
    assert np.abs(early - late).sum() < 0.01 * gross
    assert np.abs(early - reversed_start).sum() < 0.01 * gross
    assert abs(early.sum()) < 1e-6  # still dollar-neutral

    # The live EMA fails the same check: this is the defect the shadow book is there to measure.
    live, _ = _replay(market, cfg, WARMUP_H)
    live_reversed, _ = _replay(market, cfg, WARMUP_H + 40, opposite)
    assert np.abs(live - live_reversed).sum() > 0.5 * np.abs(live).sum()


def test_paper_tick_keeps_the_unprojected_average_as_state(tmp_path: Path) -> None:
    now = 1_796_500_000_000
    linear = with_linear_ema(SHOCK)

    def tick(ts: int, seed: int) -> dict[str, Any]:
        ctxs, candles, funding = make_synthetic_market(ts, n_hours=300, seed_offset=seed)
        return xsec.run_xsec_alpha_paper_tick(
            state_dir=tmp_path, cfg=linear, now_ms=ts, live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding
        )["state"]

    before = tick(now, 0)["latent_target_weights"]
    ctxs, candles, funding = make_synthetic_market(now + HOUR, n_hours=300, seed_offset=40)
    fresh, _ = compute_xsec_target_weights(
        live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding, now_ms=now + HOUR, cfg=linear, equity_usd=50_000.0
    )
    state = tick(now + HOUR, 40)
    after = state["latent_target_weights"]
    a = SHOCK.weight_ema_alpha
    assert set(after) <= set(before) | set(fresh)
    for coin in set(before) | set(fresh):
        assert after.get(coin, 0.0) == pytest.approx(a * fresh.get(coin, 0.0) + (1 - a) * before.get(coin, 0.0), abs=2e-6)
    assert "latent_weights" not in state["last_signal_meta"]


def test_linear_ema_is_opt_in_and_leaves_live_configs_alone() -> None:
    linear = with_linear_ema(SHOCK)
    assert "linear_target_ema" not in asdict(SHOCK)
    assert {k: v for k, v in asdict(linear).items() if k != "linear_target_ema"} == asdict(SHOCK)
    assert xsfs.default_xs_funding_shock_config() == SHOCK


def _step(market: dict[str, Any], cfg: xsec.XSecAlphaConfig, **kw: Any) -> tuple[dict[str, float], dict[str, Any]]:
    i = WARMUP_H
    candles = {c: rows[: i + 1] for c, rows in market["candles"].items()}
    ctxs = {
        c: {"mark_px": rows[-1]["c"], "oi_usd": 5e7, "day_vol_usd": 5e7, "impact_spread_bps": 5.0}
        for c, rows in candles.items()
    }
    funding = {c: rows[: i + 1] for c, rows in market["funding"].items()}
    return compute_xsec_target_weights(
        live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding, now_ms=T0 + (i + 1) * HOUR + 300_000,
        cfg=cfg, equity_usd=50_000.0, **kw,
    )


def test_a_dropped_coin_leaves_the_average_and_the_book(market: dict[str, Any]) -> None:
    linear = with_linear_ema(SHOCK)
    _, meta = _step(market, linear)
    prev = meta["latent_weights"]
    coin = max((c for c in prev if c != "BTC"), key=lambda c: abs(prev[c]))
    weights, meta = _step(market, linear, prev_weights=prev, cooldown_coins={coin})
    assert coin not in weights and coin not in meta["latent_weights"]
    assert abs(sum(weights.values())) < 1e-6
    assert sum(map(abs, weights.values())) <= sum(map(abs, meta["latent_weights"].values())) + 1e-9


def test_a_defensive_gross_cut_limits_the_output_but_not_the_average(market: dict[str, Any]) -> None:
    linear = with_linear_ema(SHOCK)
    prev = _step(market, linear)[1]["latent_weights"]
    for state in (None, prev):  # the first tick and a running average
        full, full_meta = _step(market, linear, prev_weights=state)
        half, half_meta = _step(market, linear, prev_weights=state, effective_gross_leverage=0.5)
        assert half_meta["latent_weights"] == full_meta["latent_weights"]
        assert sum(map(abs, half.values())) <= 0.5 + 1e-9 < sum(map(abs, full.values()))


def test_the_flag_switches_the_linear_ema_off(market: dict[str, Any]) -> None:
    prev, _ = _step(market, SHOCK)
    prev = {c: -w for c, w in prev.items()}
    off, meta = _step(market, replace(with_linear_ema(SHOCK), linear_target_ema=False), prev_weights=prev)
    assert "latent_weights" not in meta
    assert off == _step(market, SHOCK, prev_weights=prev)[0]


def test_books_that_cancel_out_close_the_basket_and_restart_the_average(tmp_path: Path) -> None:
    now = 1_796_500_000_000
    linear = with_linear_ema(SHOCK)

    def tick(ts: int) -> dict[str, Any]:
        ctxs, candles, funding = make_synthetic_market(ts, n_hours=300)
        return xsec.run_xsec_alpha_paper_tick(
            state_dir=tmp_path, cfg=linear, now_ms=ts, live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding
        )["state"]

    assert tick(now)["positions"]
    ts = now + HOUR
    ctxs, candles, funding = make_synthetic_market(ts, n_hours=300)
    fresh, _ = compute_xsec_target_weights(
        live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding, now_ms=ts, cfg=linear, equity_usd=50_000.0
    )
    a = SHOCK.weight_ema_alpha
    path = tmp_path / "state.json"
    state = json.loads(path.read_text())
    state["latent_target_weights"] = {c: -w * a / (1 - a) for c, w in fresh.items()}
    path.write_text(json.dumps(state))

    cancelled = tick(ts)
    assert cancelled["last_signal_meta"]["reason"] == "linear_ema_cancelled"
    assert not cancelled["positions"]
    assert cancelled["latent_target_weights"] == {}
    assert tick(ts + HOUR)["positions"]
