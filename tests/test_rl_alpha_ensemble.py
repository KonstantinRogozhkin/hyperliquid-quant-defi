"""Tests for the native ResearchLAB 4-champion neutral alpha ensemble & live integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cex_dex
from hl_quant import hl_xs_meta_combiner as xmc
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.hl_rl_alpha_ensemble import (
    MS_PER_HOUR,
    RLAlphaEnsembleConfig,
    compute_crowded_shock_rev12_weights,
    compute_divergence_activity_staggered_weights,
    compute_funding_breadth_risk_weights,
    compute_funding_factor_residual_weights,
    compute_rl_alpha_ensemble_snapshot,
    compute_rl_alpha_ensemble_weights,
)


def _make_synthetic_market(
    n_hours: int = 520,
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "AVAX", "LINK", "ARB", "OP", "DOGE", "SUI", "INJ", "APT", "TIA"),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_ms = 1_790_000_000_000 - (1_790_000_000_000 % MS_PER_HOUR)
    idx = pd.Index([base_ms + i * MS_PER_HOUR for i in range(n_hours)], name="hour_ms")

    btc_ret = rng.normal(0.0, 0.006, size=n_hours)
    close_cols: dict[str, np.ndarray] = {}
    rate_cols: dict[str, np.ndarray] = {}
    notional_cols: dict[str, np.ndarray] = {}

    for j, coin in enumerate(coins):
        beta_true = 1.0 if coin == "BTC" else 0.7 + 0.08 * j
        idio = rng.normal(0.0, 0.008, size=n_hours)
        # Inject mild crowded-shock mean reversion + persistent funding dispersion
        r_series = beta_true * btc_ret + idio
        px = 100.0 * np.exp(np.cumsum(r_series))
        close_cols[coin] = px
        f_base = 0.00002 * (j - len(coins) / 2.0) / len(coins)
        f_noise = rng.normal(0.0, 0.00004, size=n_hours)
        rate_cols[coin] = f_base + 0.0015 * np.tanh(idio * 40.0) + f_noise
        notional_cols[coin] = np.exp(rng.normal(15.5 + 0.1 * (len(coins) - j), 0.35, size=n_hours))

    return (
        pd.DataFrame(close_cols, index=idx),
        pd.DataFrame(rate_cols, index=idx),
        pd.DataFrame(notional_cols, index=idx),
    )


def test_rl_alpha_ensemble_strict_causality_two_prefix() -> None:
    close, rate, notional = _make_synthetic_market(n_hours=520)
    cfg = RLAlphaEnsembleConfig(target_gross=1.5, max_single_coin_weight=0.15)
    w_full, diag = compute_rl_alpha_ensemble_weights(close, rate, notional, config=cfg)

    assert diag["active_components"] == 4
    assert diag["bars_used"] == 520
    assert diag["coins_used"] == 12

    for cut in (280, 400):
        w_pref, _ = compute_rl_alpha_ensemble_weights(
            close.iloc[:cut], rate.iloc[:cut], notional.iloc[:cut], config=cfg
        )
        max_diff = float((w_full.iloc[:cut] - w_pref).abs().max().max())
        assert max_diff < 1e-12, f"Lookahead leak detected at T={cut}: max_abs_diff={max_diff}"


def test_rl_alpha_ensemble_neutrality_and_bounds() -> None:
    close, rate, notional = _make_synthetic_market(n_hours=520)
    cfg = RLAlphaEnsembleConfig(target_gross=1.5, max_single_coin_weight=0.15)
    w_df, _ = compute_rl_alpha_ensemble_weights(close, rate, notional, config=cfg)

    # Active rows after warmup (uniform max_w prescaling preserves exact dollar+beta neutrality)
    tail = w_df.iloc[240:]
    assert float(tail.abs().sum(axis=1).mean()) > 0.30
    assert float(tail.sum(axis=1).abs().max()) < 1e-10
    assert float(tail.abs().max().max()) <= cfg.max_single_coin_weight + 1e-9
    assert float(tail.abs().sum(axis=1).max()) <= cfg.target_gross + 1e-9

    # Check exact causal BTC-beta neutrality on final bar
    ret = np.log(close).diff()
    btc = ret["BTC"]
    beta = ret.rolling(168, min_periods=48).cov(btc).div(btc.rolling(168, min_periods=48).var(), axis=0).clip(-2.0, 5.0)
    beta["BTC"] = 1.0
    beta = beta.ewm(halflife=24, adjust=False).mean().fillna(1.0)
    last_beta_exp = float((w_df.iloc[-1] * beta.iloc[-1]).sum())
    assert abs(last_beta_exp) < 1e-4


def test_individual_rl_champions_and_edge_cases() -> None:
    close, rate, notional = _make_synthetic_market(n_hours=450)
    for fn in (
        compute_crowded_shock_rev12_weights,
        compute_funding_breadth_risk_weights,
        compute_funding_factor_residual_weights,
        compute_divergence_activity_staggered_weights,
    ):
        w = fn(close, rate, notional)
        assert w.shape == close.shape
        assert np.isfinite(w.to_numpy()).all()
        assert float(w.sum(axis=1).abs().max()) < 1e-9
        assert float(w.abs().sum(axis=1).iloc[-1]) > 0.0

    # Missing BTC falls back cleanly to equal-weighted market benchmark
    no_btc = [c for c in close.columns if c != "BTC"]
    w_nobtc, diag_nobtc = compute_rl_alpha_ensemble_weights(close[no_btc], rate[no_btc], notional[no_btc])
    assert np.isfinite(w_nobtc.to_numpy()).all()
    assert diag_nobtc["active_components"] >= 1

    # Too few assets returns zeros cleanly
    tiny = close.iloc[:, :3]
    w_tiny, diag_tiny = compute_rl_alpha_ensemble_weights(tiny, rate.iloc[:, :3], notional.iloc[:, :3])
    assert float(w_tiny.abs().sum().sum()) == 0.0
    assert diag_tiny["reason"] == "insufficient_universe"


def test_xsec_alpha_paper_and_meta_combiner_rl_ensemble_integration() -> None:
    close, rate, notional = _make_synthetic_market(n_hours=440)
    now_ms = int(close.index[-1]) + MS_PER_HOUR + 10_000
    coins = list(close.columns)

    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}
    live_ctxs: dict[str, dict[str, Any]] = {}
    for c in coins:
        c_rows: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        for ts_ms in close.index:
            px = float(close.loc[ts_ms, c])
            vol = float(notional.loc[ts_ms, c]) / max(px, 1e-6)
            c_rows.append(
                {
                    "t": int(ts_ms),
                    "T": int(ts_ms) + MS_PER_HOUR - 1,
                    "o": str(px),
                    "h": str(px * 1.005),
                    "l": str(px * 0.995),
                    "c": str(px),
                    "v": str(vol),
                }
            )
            f_rows.append({"time": int(ts_ms), "fundingRate": str(float(rate.loc[ts_ms, c]))})
        candles_by_coin[c] = c_rows
        funding_by_coin[c] = f_rows
        live_ctxs[c] = {
            "mark_px": float(close[c].iloc[-1]),
            "oracle_px": float(close[c].iloc[-1]),
            "oi_usd": 50_000_000.0,
            "day_vol_usd": 50_000_000.0,
            "funding_hourly": float(rate[c].iloc[-1]),
            "impact_spread_bps": 2.0,
        }

    snap = compute_rl_alpha_ensemble_snapshot(
        candles_by_coin,
        funding_by_coin,
        eligible_coins=coins,
        now_ms=now_ms,
    )
    assert snap.active_components == 4
    assert len(snap.weights) >= 8
    assert len(snap.alpha_bps_by_coin) == len(snap.weights)

    cfg = xsec.default_rl_alpha_ensemble_config()
    assert cfg.use_rl_alpha_ensemble is True
    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=live_ctxs,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
        now_ms=now_ms,
        cfg=cfg,
        equity_usd=50_000.0,
    )
    assert meta["used_rl_alpha_ensemble"] is True
    assert meta["rl_ensemble_active_components"] == 4
    assert len(weights) >= 8
    assert abs(meta["net_dollar_exposure"]) < 1e-4
    assert abs(meta["net_btc_beta"]) < 0.02

    # Missing funding history is supported by the public target-weight API.
    optional = dict(live_ctxs=live_ctxs, candles_by_coin=candles_by_coin, now_ms=now_ms, cfg=cfg, equity_usd=50_000.0)
    assert xsec.compute_xsec_target_weights(**optional, funding_by_coin=None) == xsec.compute_xsec_target_weights(
        **optional, funding_by_coin={}
    )

    # Meta-combiner uses RL ensemble for xsec_alpha_paper and requests >= 432h lookback
    cfgs = xmc._build_sleeve_configs(None)
    assert cfgs["xsec_alpha_paper"].use_rl_alpha_ensemble is True
    _, req_lb = xmc._compute_shared_fetch_cfg(cfgs)
    assert req_lb >= 432

    # BTC beta-hedge leg must never be rejected by stop_loss_cooldown when btc_beta_neutralize=True
    weights_cd, meta_cd = xsec.compute_xsec_target_weights(
        live_ctxs=live_ctxs,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
        now_ms=now_ms,
        cfg=cfg,
        equity_usd=50_000.0,
        cooldown_coins={"BTC"},
    )
    assert meta_cd["rejected"].get("BTC") != "stop_loss_cooldown"
    assert len(weights_cd) >= 8


def test_cex_dex_paper_force_exits_open_blacklisted_coin(tmp_path: Path) -> None:
    """Any already-open blacklisted coin (e.g. legacy FARTCOIN) must close immediately on next tick."""
    state_dir = tmp_path / "hl_cex_dex_paper"
    state_dir.mkdir(parents=True, exist_ok=True)
    now_ms = 1_796_660_000_000
    state_payload = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "free_cash_usd": 92_000.0,
        "last_tick_ms": now_ms - 3_600_000,
        "positions": {
            "FARTCOIN": {
                "coin": "FARTCOIN",
                "cex_venue": "bybit",
                "direction": "Short HL / Long BYBIT",
                "hl_sign": -1.0,
                "leg_notional_usd": 8_000.0,
                "hl_margin_usd": 4_000.0,
                "cex_margin_usd": 4_000.0,
                "entry_hl_mark_px": 1.0,
                "entry_cex_mark_px": 1.0,
                "last_hl_mark_px": 1.0,
                "last_cex_mark_px": 1.0,
                "opened_ms": now_ms - 7_200_000,
                "last_accrual_ms": now_ms - 3_600_000,
                "entry_spread_apr_pct": 40.0,
                "live_spread_apr_pct": 35.0,
                "ewma_spread_apr_pct": 38.0,
                "cum_funding_usd": 10.0,
                "cum_costs_usd": 5.0,
            }
        },
    }
    (state_dir / "state.json").write_text(json.dumps(state_payload), encoding="utf-8")

    hl_q = cds.DexMarketQuote(
        dex="hyperliquid",
        coin="FARTCOIN",
        raw_symbol="FARTCOIN",
        mark_px=1.0,
        funding_rate_h=0.0001,
        funding_apr_pct=87.6,
        day_vol_usd=20_000_000.0,
        oi_usd=20_000_000.0,
        spread_bps=2.0,
    )
    bybit_q = cds.DexMarketQuote(
        dex="bybit",
        coin="FARTCOIN",
        raw_symbol="FARTCOINUSDT",
        mark_px=1.0,
        funding_rate_h=0.00001,
        funding_apr_pct=8.76,
        day_vol_usd=20_000_000.0,
        oi_usd=20_000_000.0,
        spread_bps=2.0,
    )
    cfg = cex_dex.CexDexPaperConfig(
        enforce_canonical_blacklist=True,
        blacklisted_coins=("FARTCOIN",),
    )
    res = cex_dex.run_cex_dex_paper_tick(
        client=None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        hl_quotes={"FARTCOIN": hl_q},
        cex_quotes_by_venue={"bybit": {"FARTCOIN": bybit_q}},
        book_fetcher=lambda *_a, **_k: None,
        settled_funding_fetcher=lambda *_a, **_k: None,
        exit_only=True,
    )
    assert "FARTCOIN" not in res["state"]["positions"]
    trades_df = pd.read_parquet(state_dir / "trades.parquet")
    closed = trades_df[(trades_df["action"] == "CLOSE") & (trades_df["coin"] == "FARTCOIN")]
    assert len(closed) == 1
    assert str(closed.iloc[0]["reason"]) == "blacklisted_coin"


def test_unified_portfolio_two_venue_carry_weight_accounting(tmp_path: Path) -> None:
    """Two-venue hedged carry sleeves count both legs (2x HL leg) in yield_target active weight."""
    import scripts.analytics.run_hl_unified_portfolio_tick as upt

    paper_root = tmp_path / "paper"
    (paper_root / "hl_cex_dex_paper").mkdir(parents=True)
    (paper_root / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "positions": {"XPL": {"leg_notional_usd": 8_000.0, "ewma_spread_apr_pct": 50.0}},
            }
        ),
        encoding="utf-8",
    )
    sw, sapr, _ = upt._extract_yield_target_sleeve_inputs(
        paper_root,
        {"hl_cex_dex_paper": {"XPL": -15_000.0}, "hl_xs_funding_vr_paper": {"ETH": 10_000.0}},
        250_000.0,
        now_ms=1_796_660_000_000,
    )
    # Two-venue carry: single-leg carry weight $15k / $250k = 0.06 (matching single-leg spread_apr_pct without 2x doubling)
    assert sw["hl_cex_dex_paper"] == pytest.approx(0.06, rel=1e-6)
    # Single-venue XS: $10k / $250k = 0.04
    assert sw["hl_xs_funding_vr_paper"] == pytest.approx(0.04, rel=1e-6)
    assert sapr["hl_cex_dex_paper"] > 0.0
