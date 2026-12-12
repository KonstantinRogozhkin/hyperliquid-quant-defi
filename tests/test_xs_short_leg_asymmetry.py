"""Regression tests for opt-in xs short-leg asymmetry controls (alt-index neutrality, vol-parity, short vol cap)."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.hl_promoted_alpha_pool_paper import default_promoted_alpha_pool_config
from hl_quant.hl_xs_clv_pressure_paper import default_xs_clv_pressure_config
from hl_quant.hl_xs_funding_shock_paper import default_xs_funding_shock_config
from hl_quant.hl_xs_funding_vr_paper import default_xs_funding_vr_config
from hl_quant.hl_xs_session_vol_paper import default_xs_session_vol_config

HOUR_MS = 3_600_000
T0 = 1_796_256_000_000  # exact UTC hour

# Alt-index loading (gamma) per coin: high-gamma "meme" alts vs low-gamma majors.
GAMMAS = {
    "BTC": 0.0,
    "ETH": 0.6,
    "XRP": 0.5,
    "BNB": 0.4,
    "LINK": 0.8,
    "AAVE": 0.9,
    "ZEC": 0.7,
    "ADA": 0.6,
    "SOL": 1.2,
    "HYPE": 1.4,
    "SUI": 1.6,
    "NEAR": 1.5,
    "DOGE": 1.7,
    "XMR": 2.0,
}
BETAS = {c: (1.0 if c == "BTC" else 1.0 + 0.05 * (i % 4)) for i, c in enumerate(GAMMAS)}


def _make_alt_factor_market(
    *,
    n_hours: int = 220,
    seed: int = 7,
    shock_last_24h: dict[str, float] | None = None,
    vol_burst_last_24h: dict[str, float] | None = None,
) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Synthetic 1h market with a BTC factor plus an equal-weight alt-index factor."""
    rng = np.random.default_rng(seed)
    base_hour = ((T0 // HOUR_MS) - n_hours) * HOUR_MS
    btc_r = rng.normal(0.0, 0.006, size=n_hours)
    alt_f = rng.normal(0.0, 0.008, size=n_hours)
    shocks = shock_last_24h or {}
    bursts = vol_burst_last_24h or {}
    ctxs: dict[str, dict] = {}
    candles: dict[str, list[dict]] = {}
    for coin, gamma in GAMMAS.items():
        idio_sd = 0.0 if coin == "BTC" else 0.004 + 0.002 * gamma
        idio = rng.normal(0.0, 1.0, size=n_hours) * idio_sd
        if coin in bursts:
            idio[-24:] = rng.normal(0.0, bursts[coin], size=24)
        rets = BETAS[coin] * btc_r + gamma * alt_f + idio
        if coin in shocks:
            rets[-24:] += shocks[coin] / 24.0
        px = 100.0 * np.exp(np.cumsum(rets))
        candles[coin] = [
            {"t": base_hour + i * HOUR_MS, "T": base_hour + (i + 1) * HOUR_MS - 1, "c": float(px[i])}
            for i in range(n_hours)
        ]
        ctxs[coin] = {
            "mark_px": float(px[-1]),
            "oracle_px": float(px[-1]),
            "oi_usd": 2_000_000_000.0 if coin == "BTC" else 60_000_000.0,
            "day_vol_usd": 5_000_000_000.0 if coin == "BTC" else 50_000_000.0,
            "funding_hourly": 0.0000125,
            "impact_spread_bps": 3.0,
        }
    return ctxs, candles


def _cfg(**overrides: object) -> xsec.XSecAlphaConfig:
    base = xsec.XSecAlphaConfig(
        target_gross_leverage=1.5,
        max_single_coin_weight=0.25,
        max_effective_coin_weight=0.25,
        max_coin_daily_vol_risk_pct=0.0,
        min_active_coins=8,
    )
    return replace(base, **overrides)


# Reversal shorts the 24h winners: pump the high-gamma alts so the short leg is alt-index heavy.
ALT_HEAVY_SHOCKS = {"XMR": 0.10, "DOGE": 0.09, "SUI": 0.08, "NEAR": 0.07, "ETH": -0.06, "BNB": -0.06, "XRP": -0.05}


def _weights(cfg: xsec.XSecAlphaConfig, **market_kw: object) -> tuple[dict[str, float], dict]:
    ctxs, candles = _make_alt_factor_market(**market_kw)  # type: ignore[arg-type]
    w, meta = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=None, now_ms=T0, cfg=cfg
    )
    assert w, meta
    return w, meta


def _true_net_alt_beta(w: dict[str, float]) -> float:
    return sum(v * GAMMAS[c] for c, v in w.items())


def test_new_flags_default_off_everywhere() -> None:
    cfgs = [
        xsec.XSecAlphaConfig(),
        xsec.default_rl_alpha_ensemble_config(),
        default_xs_session_vol_config(),
        default_xs_clv_pressure_config(),
        default_xs_funding_vr_config(),
        default_xs_funding_shock_config(),
        default_promoted_alpha_pool_config(),
    ]
    for cfg in cfgs:
        assert cfg.alt_index_neutralize is False
        assert cfg.vol_parity_legs is False
        assert cfg.max_short_coin_vol_24h_daily == 0.0
    names = {f.name for f in fields(xsec.XSecAlphaConfig)}
    assert {"alt_index_neutralize", "vol_parity_legs", "max_short_coin_vol_24h_daily"} <= names


def test_flags_off_sizing_is_unchanged_and_meta_has_no_new_keys() -> None:
    w_default, meta = _weights(_cfg(), shock_last_24h=ALT_HEAVY_SHOCKS)
    # Explicit empty controls through the projector must give the identical legacy result.
    ctxs, candles = _make_alt_factor_market(shock_last_24h=ALT_HEAVY_SHOCKS)
    w_again, _ = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=None,
        now_ms=T0,
        cfg=_cfg(alt_index_neutralize=False, vol_parity_legs=False, max_short_coin_vol_24h_daily=0.0),
    )
    assert w_again == w_default
    for key in ("net_alt_index_beta", "leg_vol_long", "leg_vol_short", "short_vol_capped_coins"):
        assert key not in meta


def test_legacy_projector_path_is_bit_identical_without_controls() -> None:
    raw = {f"C{i}": (1.0 if i % 3 else -1.5) * (i + 1) for i in range(10)}
    betas = {f"C{i}": 0.7 + 0.08 * i for i in range(10)}
    kw = dict(target_gross=1.5, max_single_weight=0.2, btc_beta_neutralize=True, allow_btc_hedge=False)
    legacy = xsec._project_dollar_and_beta_neutral(raw, betas, **kw)  # type: ignore[arg-type]
    explicit_none = xsec._project_dollar_and_beta_neutral(
        raw, betas, extra_neutral_loadings=None, short_side_caps=None, **kw  # type: ignore[arg-type]
    )
    assert legacy == explicit_none


def test_alt_index_neutralize_removes_alt_factor_exposure() -> None:
    w_base, _ = _weights(_cfg(), shock_last_24h=ALT_HEAVY_SHOCKS)
    w_alt, meta = _weights(_cfg(alt_index_neutralize=True), shock_last_24h=ALT_HEAVY_SHOCKS)

    # Baseline: short leg carries the high-gamma pumpers -> materially short the alt index.
    assert _true_net_alt_beta(w_base) < -0.15
    # Flag on: neutral to the (estimated) alt index, still dollar- and BTC-beta-neutral, same gross.
    assert abs(meta["net_alt_index_beta"]) < 1e-6
    assert abs(_true_net_alt_beta(w_alt)) < 0.5 * abs(_true_net_alt_beta(w_base))
    assert abs(sum(w_alt.values())) < 1e-6
    assert abs(meta["net_btc_beta"]) < 1e-6
    assert sum(abs(v) for v in w_alt.values()) == pytest.approx(1.5, abs=1e-6)
    assert max(abs(v) for v in w_alt.values()) <= 0.25 + 1e-9


def test_compute_alt_index_betas_recovers_loadings() -> None:
    rng = np.random.default_rng(3)
    n = 400
    f = rng.normal(0.0, 0.01, size=n)
    true = {"A": 0.4, "B": 0.8, "C": 1.0, "D": 1.3, "E": 1.6}
    resid = {c: {i * HOUR_MS: g * f[i] + rng.normal(0.0, 0.002) for i in range(n)} for c, g in true.items()}
    got = xsec._compute_alt_index_betas(resid)
    mean_g = float(np.mean(list(true.values())))
    for c, g in true.items():
        assert got[c] == pytest.approx(g / mean_g, abs=0.08)
    assert xsec._compute_alt_index_betas({"A": resid["A"], "B": resid["B"]}) == {}


def test_vol_parity_legs_equalises_leg_vol() -> None:
    w_base, _ = _weights(_cfg(), shock_last_24h=ALT_HEAVY_SHOCKS)
    w_vp, meta = _weights(_cfg(vol_parity_legs=True), shock_last_24h=ALT_HEAVY_SHOCKS)
    assert meta["leg_vol_long"] == pytest.approx(meta["leg_vol_short"], rel=1e-4)
    assert abs(sum(w_vp.values())) < 1e-6
    assert abs(meta["net_btc_beta"]) < 1e-6
    assert w_vp != w_base


def test_short_vol_cap_forbids_shorting_high_vol_coin() -> None:
    market = dict(shock_last_24h={**ALT_HEAVY_SHOCKS, "XMR": 0.25}, vol_burst_last_24h={"XMR": 0.03})
    w_base, meta_base = _weights(_cfg(), **market)
    assert w_base.get("XMR", 0.0) < 0.0  # reversal shorts the pumped, now-volatile coin
    v24_xmr = meta_base["vols_24h_daily"]["XMR"]
    assert v24_xmr > 0.10

    w_cap, meta_cap = _weights(_cfg(max_short_coin_vol_24h_daily=0.10), **market)
    assert w_cap.get("XMR", 0.0) >= 0.0
    assert "XMR" in meta_cap["short_vol_capped_coins"]
    for c in meta_cap["short_vol_capped_coins"]:
        assert w_cap.get(c, 0.0) >= 0.0
    assert abs(sum(w_cap.values())) < 1e-6
    assert abs(meta_cap["net_btc_beta"]) < 1e-6
    assert meta_cap["leg_vol_short"] < meta_base["vols"]["XMR"] * abs(w_base["XMR"]) + sum(
        -v * meta_base["vols"][c] for c, v in w_base.items() if v < 0.0 and c != "XMR"
    )


def test_projector_extra_loading_and_asymmetric_short_caps() -> None:
    coins = [f"C{i}" for i in range(12)]
    raw = {c: float(np.sin(i + 1)) for i, c in enumerate(coins)}
    betas = {c: 0.8 + 0.05 * i for i, c in enumerate(coins)}
    gam = {c: 0.3 + 0.15 * i for i, c in enumerate(coins)}
    short_caps = {"C3": 0.05, "C9": 0.0}
    out = xsec._project_dollar_and_beta_neutral(
        raw,
        betas,
        target_gross=1.2,
        max_single_weight=0.2,
        btc_beta_neutralize=True,
        allow_btc_hedge=False,
        extra_neutral_loadings={"alt": gam},
        short_side_caps=short_caps,
    )
    assert out
    assert abs(sum(out.values())) < 1e-9
    assert abs(sum(w * betas[c] for c, w in out.items())) < 1e-9
    assert abs(sum(w * gam[c] for c, w in out.items())) < 1e-9
    assert max(abs(w) for w in out.values()) <= 0.2 + 1e-9
    assert out.get("C3", 0.0) >= -0.05 - 1e-9
    assert out.get("C9", 0.0) >= 0.0
    assert sum(abs(w) for w in out.values()) <= 1.2 + 1e-9


def test_projector_zero_short_cap_on_every_short_candidate_degrades_gracefully() -> None:
    raw = {"A": 1.0, "B": 0.5, "C": -0.5, "D": -1.0}
    betas = {c: 1.0 for c in raw}
    out = xsec._project_dollar_and_beta_neutral(
        raw,
        betas,
        target_gross=1.0,
        max_single_weight=0.5,
        btc_beta_neutralize=False,
        allow_btc_hedge=False,
        short_side_caps={c: 0.0 for c in raw},
    )
    # No coin may be short -> a dollar-neutral basket is impossible -> flat, never net long.
    assert all(w >= 0.0 for w in out.values())
    assert abs(sum(out.values())) < 1e-9
