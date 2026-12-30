"""Regression tests for Subagent 2A audit fixes across forward_paper."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.forward_paper import (
    C3_4V_VENUES,
    compute_c3_target_weights,
    run_forward_paper_tick,
)
from hl_quant.alpha.forward_paper import market_feeds as mf_mod
from hl_quant.alpha.forward_paper import venues as venues_mod
from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
from hl_quant.alpha.forward_paper.goal100_signals import compute_goal100_target_weights
from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
from hl_quant.alpha.forward_paper.super_alpha_signals import compute_super_alpha_target_weights
from hl_quant.alpha.forward_paper.tracker import _step_goal100_candidate
from hl_quant.alpha.forward_paper.venues import MarketSnapshot


def _base_crypto_snapshot(
    *,
    days: int = 80,
    end_day: str = "2026-12-21",
    coins: list[str] | None = None,
    seed: int = 11,
) -> tuple[MarketSnapshot, pd.Timestamp]:
    rng = np.random.default_rng(seed)
    as_of = pd.Timestamp(f"{end_day}T12:00:00Z")
    idx = pd.date_range(end=pd.Timestamp(end_day, tz="UTC"), periods=days, freq="D")
    coin_list = coins or ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "LTC", "ARB", "OP", "SUI", "UNI"]
    perp_rows = []
    venue_rows = []
    cex_rows = []
    hl_fr_rows = []
    for c_i, coin in enumerate(coin_list):
        px = 50.0 + c_i * 5.0
        for d in idx:
            px *= float(np.exp(rng.normal(0.0, 0.025)))
            qvol = float(rng.uniform(1e6, 5e6))
            perp_rows.append(
                {
                    "day": d,
                    "coin": coin,
                    "open": px * 0.99,
                    "high": px * 1.03,
                    "low": px * 0.97,
                    "close": px,
                    "volume": qvol / px,
                    "quote_vol": qvol,
                    "num_trades": 500.0,
                }
            )
            for v in ("coinbase", "kraken", "bitfinex"):
                venue_rows.append({"day": d, "venue": v, "coin": coin, "volume": 1000.0, "quote_vol": float(1000.0 * px * rng.uniform(0.8, 1.2))})
            cex_rows.append({"time_utc": d, "coin": coin, "funding_rate": float(rng.uniform(0.0001, 0.0004)), "venue": "binance"})
            hl_fr_rows.append({"hour_utc": d, "coin": coin, "funding_rate": float(rng.uniform(0.00005, 0.0003)), "premium": 0.0})

    perp_df = pd.DataFrame(perp_rows)
    venue_df = pd.DataFrame(venue_rows)
    cex_df = pd.DataFrame(cex_rows)
    hl_fr_df = pd.DataFrame(hl_fr_rows)
    bars_4h = pd.date_range(end=as_of - pd.Timedelta(hours=4), periods=120, freq="4h")
    b4_rows = []
    for coin in coin_list:
        px = 20.0
        for ts in bars_4h:
            px *= float(np.exp(rng.normal(0.0, 0.015)))
            b4_rows.append({"bar_utc": ts, "coin": coin, "close": px, "volume": 1000.0, "quote_vol": px * 1000.0})
    b4_df = pd.DataFrame(b4_rows)
    marks = {c: float(perp_df[perp_df["coin"] == c]["close"].iloc[-1]) for c in coin_list}
    snap = MarketSnapshot(
        marks=marks,
        funding_hourly={c: 0.0001 for c in coin_list},
        perp_daily=perp_df,
        venue_daily=venue_df,
        venue_health={"hyperliquid": {"status": "ok"}},
        hl_funding_hourly=hl_fr_df,
        hl_perp_4h=b4_df,
        cex_funding_8h=cex_df,
        hl_all_marks=marks,
        hl_all_funding_hourly={c: 0.0001 for c in coin_list},
    )
    return snap, as_of


def test_sa2_uw_real_parquet_schemas_mp4_and_mp6() -> None:
    _, specs = load_super_alpha_catalog()
    by_id = {s.candidate_id: s for s in specs}
    rng = np.random.default_rng(19)
    as_of = pd.Timestamp("2026-12-21T12:00:00Z")
    days = pd.date_range("2026-09-01", "2026-12-21", freq="D", tz="UTC")
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AMD", "TSLA"]

    yf_rows = []
    yf_marks = {}
    for tk in tickers:
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(days))))
        for d, p in zip(days, px, strict=True):
            yf_rows.append({"day": d, "ticker": tk, "open": float(p), "high": float(p * 1.01), "low": float(p * 0.99), "close": float(p), "volume": 1e6})
        yf_marks[f"yf:{tk}"] = float(px[-1])

    # Real production UW parquet column names from uw_feed.py / uw_feed_extras.py.
    uw_tables = {
        "darkpool": pd.DataFrame(
            [
                {
                    "ticker": tk,
                    "date": d.strftime("%Y-%m-%d"),
                    "n_prints": 100.0,
                    "total_size": 10_000.0,
                    "total_premium": 1_000_000.0,
                    "net_ask_bid_premium": float(rng.uniform(-400_000.0, 400_000.0)),
                    "ask_share": float(rng.uniform(0.2, 0.8)),
                }
                for d in days[-70:]
                for tk in tickers
            ]
        ),
        "greek_exposure": pd.DataFrame(
            [
                {
                    "ticker": tk,
                    "date": d.strftime("%Y-%m-%d"),
                    "call_charm": float(rng.normal(0.0, 1.0)),
                    "put_charm": float(rng.normal(0.0, 1.0)),
                    "call_vanna": float(rng.normal(0.0, 1.0)),
                    "put_vanna": float(rng.normal(0.0, 1.0)),
                }
                for d in days[-70:]
                for tk in tickers
            ]
        ),
        "borrow": pd.DataFrame(
            [
                {
                    "ticker": tk,
                    "date": d.strftime("%Y-%m-%d"),
                    "short_shares_available_last": float(rng.uniform(1e5, 5e5)),
                    "fee_rate_mean": float(rng.uniform(0.002, 0.03)),
                    "fee_rate_last": float(rng.uniform(0.002, 0.03)),
                }
                for d in days[-70:]
                for tk in tickers
            ]
        ),
        "options_volume": pd.DataFrame(
            [
                {
                    "ticker": tk,
                    "date": d.strftime("%Y-%m-%d"),
                    "bullish_premium": float(rng.uniform(1e5, 5e5)),
                    "bearish_premium": float(rng.uniform(1e5, 5e5)),
                }
                for d in days[-30:]
                for tk in tickers
            ]
        ),
    }

    snap = MarketSnapshot(
        marks={},
        funding_hourly={},
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        yf_daily=pd.DataFrame(yf_rows),
        yf_marks=yf_marks,
    )
    regime_df = pd.DataFrame({"phase": ["P1_CALM_TREND"]}, index=[as_of.floor("D")])

    w_mp4 = compute_super_alpha_target_weights(by_id["SA2_UW_MP4_ORTHO"], snap, regime_df, uw_tables, as_of_utc=as_of)
    w_mp6 = compute_super_alpha_target_weights(by_id["SA2_UW_MP6_LOWTO"], snap, regime_df, uw_tables, as_of_utc=as_of)
    assert w_mp4 is not None and len(w_mp4) >= 6
    assert w_mp6 is not None and len(w_mp6) >= 6

    # Changing borrow/greek real columns must change weights (confirming they are actually consumed).
    br_mod = uw_tables["borrow"].copy()
    br_mod.loc[br_mod["ticker"] == "NVDA", "fee_rate_mean"] = 1.5
    w_mp6_br = compute_super_alpha_target_weights(
        by_id["SA2_UW_MP6_LOWTO"], snap, regime_df, {**uw_tables, "borrow": br_mod}, as_of_utc=as_of
    )
    assert w_mp6_br is not None and w_mp6_br["yf:NVDA"] < w_mp6["yf:NVDA"]

    gk_mod = uw_tables["greek_exposure"].copy()
    gk_mod.loc[gk_mod["ticker"] == "AAPL", "call_vanna"] = 1000.0
    w_mp6_gk = compute_super_alpha_target_weights(
        by_id["SA2_UW_MP6_LOWTO"], snap, regime_df, {**uw_tables, "greek_exposure": gk_mod}, as_of_utc=as_of
    )
    assert w_mp6_gk is not None and w_mp6_gk != w_mp6

    # Changing real borrow availability column must affect SA2_UW_MP4_ORTHO.
    br_avail = uw_tables["borrow"].copy()
    br_avail.loc[br_avail["ticker"] == "MSFT", "short_shares_available_last"] = np.linspace(5e5, 1e3, int((br_avail["ticker"] == "MSFT").sum()))
    w_mp4_br = compute_super_alpha_target_weights(
        by_id["SA2_UW_MP4_ORTHO"], snap, regime_df, {**uw_tables, "borrow": br_avail}, as_of_utc=as_of
    )
    assert w_mp4_br is not None and w_mp4_br != w_mp4


def test_sa2_ward_cluster_rv_does_not_cancel_cl_mean() -> None:
    _, specs = load_super_alpha_catalog()
    base_spec = next(s for s in specs if s.candidate_id == "SA2_WARD_CLUSTER_RV")
    snap, as_of = _base_crypto_snapshot(days=75, seed=23)
    regime_df = pd.DataFrame({"phase": ["P1_CALM_TREND"]}, index=[as_of.floor("D")])

    spec_inter_only = replace(base_spec, params={**base_spec.params, "inter_weight": 1.0, "intra_weight": 0.0})
    spec_intra_only = replace(base_spec, params={**base_spec.params, "inter_weight": 0.0, "intra_weight": 1.0})
    spec_balanced = replace(base_spec, params={**base_spec.params, "inter_weight": 0.5, "intra_weight": 0.5})

    w_inter = compute_super_alpha_target_weights(spec_inter_only, snap, regime_df, {}, as_of_utc=as_of)
    w_intra = compute_super_alpha_target_weights(spec_intra_only, snap, regime_df, {}, as_of_utc=as_of)
    w_bal = compute_super_alpha_target_weights(spec_balanced, snap, regime_df, {}, as_of_utc=as_of)

    assert w_inter and w_intra and w_bal
    # Inter-cluster and intra-cluster components must produce genuinely distinct weights.
    assert w_inter != w_intra
    assert w_bal != w_intra
    assert w_bal != w_inter


def test_delta_neutral_carry_legs_and_staking_yield_accrual() -> None:
    _, sa2_specs = load_super_alpha_catalog()
    _, g100_specs = load_goal100_catalog()
    uc_spec = next(s for s in sa2_specs if s.candidate_id == "SA2_L1_UNIFIED_CARRY")
    lst_spec = next(s for s in g100_specs if s.candidate_id == "W1_W1_A09__lst_combo_carry_dyn_hl")

    snap, as_of = _base_crypto_snapshot(days=45, coins=["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK"])
    snap = replace(
        snap,
        marks={"BTC": 100.0, "ETH": 2000.0, "SOL": 100.0, "XRP": 1.0, "DOGE": 0.2, "ADA": 0.5, "AVAX": 30.0, "LINK": 15.0},
        hl_all_marks={"BTC": 100.0, "ETH": 2000.0, "SOL": 100.0, "XRP": 1.0, "DOGE": 0.2, "ADA": 0.5, "AVAX": 30.0, "LINK": 15.0},
        funding_hourly={c: 0.0002 for c in snap.marks},
        hl_all_funding_hourly={c: 0.0002 for c in snap.marks},
        lst_apy={"ETH": 0.04, "SOL": 0.07},
    )
    regime_df = pd.DataFrame({"phase": ["P1_CALM_TREND"]}, index=[as_of.floor("D")])

    w_uc = compute_super_alpha_target_weights(uc_spec, snap, regime_df, {}, as_of_utc=as_of)
    assert w_uc is not None and w_uc
    assert abs(sum(w_uc.values())) < 1e-5
    assert sum(abs(v) for v in w_uc.values()) <= 1.0001
    assert any(k.startswith("spot:") for k in w_uc)

    w_lst = compute_goal100_target_weights(lst_spec, snap, regime_df, {}, as_of_utc=as_of)
    assert w_lst == {"ETH": -0.25, "lst:ETH": 0.25, "SOL": -0.25, "lst:SOL": 0.25}

    # Step tracker for lst_carry: double ETH & SOL price with zero funding -> price_pnl ~ 0, staking_pnl > 0.
    t0 = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    t0_ms = int(t0.timestamp() * 1000.0)
    zero_fund = {c: 0.0 for c in snap.marks}
    snap_t0 = replace(snap, funding_hourly=zero_fund, hl_all_funding_hourly=zero_fund)
    doc0, _ = _step_goal100_candidate(lst_spec, {}, snap_t0, regime_df, {}, now=t0, now_ms=t0_ms)
    assert "lst:ETH" in doc0["positions"] and "ETH" in doc0["positions"]

    t1 = t0 + timedelta(hours=24)
    t1_ms = int(t1.timestamp() * 1000.0)
    doubled_marks = {c: px * 2.0 for c, px in snap_t0.marks.items()}
    snap_t1 = replace(snap_t0, marks=doubled_marks, hl_all_marks=doubled_marks)
    doc1, tick1 = _step_goal100_candidate(lst_spec, doc0, snap_t1, regime_df, {}, now=t1, now_ms=t1_ms)
    assert abs(tick1["price_pnl_usd"]) < 1e-2  # Directional move fully hedged!
    assert tick1["funding_pnl_usd"] > 1.0  # Staking APY accrued on lst:ETH and lst:SOL!
    assert doc1["nav_usd"] > doc0["nav_usd"]

    # Step tracker for SA2_L1_UNIFIED_CARRY: double prices, positive funding -> price_pnl ~ 0, funding accrued ONLY on short perp.
    u_doc0, _ = _step_goal100_candidate(
        uc_spec,
        {},
        snap,
        regime_df,
        {},
        now=t0,
        now_ms=t0_ms,
        signal_fn=compute_super_alpha_target_weights,
    )
    snap_u1 = replace(snap, marks=doubled_marks, hl_all_marks=doubled_marks)
    u_doc1, u_tick1 = _step_goal100_candidate(
        uc_spec,
        u_doc0,
        snap_u1,
        regime_df,
        {},
        now=t1,
        now_ms=t1_ms,
        signal_fn=compute_super_alpha_target_weights,
    )
    assert abs(u_tick1["price_pnl_usd"]) < 1e-2
    assert u_tick1["funding_pnl_usd"] > 0.0
    assert u_doc1["nav_usd"] > u_doc0["nav_usd"]


def test_strict_causality_goal100_and_sa2_semivar() -> None:
    _, g100_specs = load_goal100_catalog()
    _, sa2_specs = load_super_alpha_catalog()
    g_by_id = {s.candidate_id: s for s in g100_specs}
    s_by_id = {s.candidate_id: s for s in sa2_specs}

    snap, as_of = _base_crypto_snapshot(days=90, seed=31)
    snap = replace(snap, lst_apy={"ETH": 0.04, "SOL": 0.07})
    regime_df = pd.DataFrame({"phase": ["P1_CALM_TREND"]}, index=[as_of.floor("D")])

    # 1. lst_carry ignores funding rows >= cutoff_day.
    lst_spec = g_by_id["W1_W1_A09__lst_combo_carry_dyn_hl"]
    base_lst = compute_goal100_target_weights(lst_spec, snap, regime_df, {}, as_of_utc=as_of)
    hf_future = pd.concat(
        [
            snap.hl_funding_hourly,
            pd.DataFrame([{"hour_utc": as_of, "coin": "ETH", "funding_rate": -10.0, "premium": 0.0}] * 24),
        ],
        ignore_index=True,
    )
    assert compute_goal100_target_weights(lst_spec, replace(snap, hl_funding_hourly=hf_future), regime_df, {}, as_of_utc=as_of) == base_lst

    # 2. carry_voladj ignores funding rows >= cutoff_day.
    cv_spec = next(s for s in g100_specs if s.params.get("mode") == "carry_voladj")
    base_cv = compute_goal100_target_weights(cv_spec, snap, regime_df, {}, as_of_utc=as_of)
    assert compute_goal100_target_weights(cv_spec, replace(snap, hl_funding_hourly=hf_future), regime_df, {}, as_of_utc=as_of) == base_cv

    # 3. venue_breadth & hl_cex_vol_share ignore venue_daily rows >= cutoff_day.
    vb_spec = next(s for s in g100_specs if s.params.get("mode") == "venue_breadth")
    vs_spec = next(s for s in g100_specs if s.params.get("mode") == "hl_cex_vol_share")
    vd_future = pd.concat(
        [
            snap.venue_daily,
            pd.DataFrame(
                [
                    {"day": as_of.floor("D"), "venue": "coinbase", "coin": "BTC", "volume": 1e9, "quote_vol": 1e12},
                    {"day": as_of.floor("D"), "venue": "coinbase", "coin": "ETH", "volume": 1e9, "quote_vol": 1e12},
                ]
            ),
        ],
        ignore_index=True,
    )
    assert compute_goal100_target_weights(vb_spec, replace(snap, venue_daily=vd_future), regime_df, {}, as_of_utc=as_of) == compute_goal100_target_weights(
        vb_spec, snap, regime_df, {}, as_of_utc=as_of
    )
    assert compute_goal100_target_weights(vs_spec, replace(snap, venue_daily=vd_future), regime_df, {}, as_of_utc=as_of) == compute_goal100_target_weights(
        vs_spec, snap, regime_df, {}, as_of_utc=as_of
    )

    # 4. sa2_4h_semivar_ob7 ignores live intraday hl_all_funding_hourly and >= cutoff_day hl_funding_hourly.
    sv_spec = s_by_id["SA2_4H_SEMIVAR_OB7"]
    base_sv = compute_super_alpha_target_weights(sv_spec, snap, regime_df, {}, as_of_utc=as_of)
    assert base_sv
    mut_live_fr = {c: (99.0 if c == "BTC" else -99.0) for c in snap.hl_all_funding_hourly}
    assert (
        compute_super_alpha_target_weights(
            sv_spec,
            replace(snap, hl_all_funding_hourly=mut_live_fr, hl_funding_hourly=hf_future),
            regime_df,
            {},
            as_of_utc=as_of,
        )
        == base_sv
    )


def test_sa2_dvol_vrp_alts_preserves_scale_and_picks_liquid_alts() -> None:
    _, sa2_specs = load_super_alpha_catalog()
    spec = next(s for s in sa2_specs if s.candidate_id == "SA2_DVOL_VRP_ALTS")

    coins = ["BTC", "ETH", "AAA_ILLIQ", "BBB_ILLIQ"] + [f"ZLIQ{i:02d}" for i in range(18)]
    snap, as_of = _base_crypto_snapshot(days=90, coins=coins, seed=55)
    # Force AAA_ILLIQ and BBB_ILLIQ to tiny volume, ZLIQ* to huge volume.
    perp = snap.perp_daily.copy()
    perp.loc[perp["coin"].isin(["AAA_ILLIQ", "BBB_ILLIQ"]), "quote_vol"] = 100.0
    perp.loc[perp["coin"].str.startswith("ZLIQ"), "quote_vol"] = 5e8

    # Construct dvol = rv21 + controlled spread so z60 is guaranteed strictly inside (0.1, 0.9).
    close_btc = perp[(perp["coin"] == "BTC") & (perp["day"] < as_of.floor("D"))].sort_values("day").set_index("day")["close"]
    rv21 = close_btc.pct_change(fill_method=None).rolling(21, min_periods=10).std(ddof=1) * np.sqrt(365.0) * 100.0
    rv21_valid = rv21.dropna().tail(65)
    spread = np.linspace(-2.0, 2.0, len(rv21_valid))
    spread[-1] = 0.75
    dvol_df = pd.DataFrame({"day": rv21_valid.index, "currency": "BTC", "close": rv21_valid.to_numpy(dtype=float) + spread})
    dvol_s = dvol_df.set_index("day")["close"]
    vrp = (dvol_s - rv21.reindex(dvol_s.index)).dropna()
    z60 = float((vrp.iloc[-1] - vrp.tail(60).mean()) / (vrp.tail(60).std(ddof=1) or 1.0))
    expected_gross = float(abs(np.clip(z60 / 1.5, -1.0, 1.0)))
    assert 0.05 < expected_gross < 0.90

    snap_dv = replace(snap, perp_daily=perp, deribit_dvol=dvol_df)
    regime_df = pd.DataFrame({"phase": ["P1_CALM_TREND"]}, index=[as_of.floor("D")])
    w = compute_super_alpha_target_weights(spec, snap_dv, regime_df, {}, as_of_utc=as_of)
    assert w is not None and w
    actual_gross = sum(abs(v) for v in w.values())
    assert actual_gross == pytest.approx(expected_gross, abs=1e-3)
    assert "AAA_ILLIQ" not in w
    assert "BBB_ILLIQ" not in w
    assert sum(1 for k in w if k.startswith("ZLIQ")) == 18

    # Flat VRP at exact 60d mean (|scale| < 1e-6) must return explicit flat {}.
    spread_flat = spread.copy()
    spread_flat[-1] = float(np.mean(spread_flat[-60:-1]))
    dvol_flat = pd.DataFrame({"day": rv21_valid.index, "currency": "BTC", "close": rv21_valid.to_numpy(dtype=float) + spread_flat})
    assert compute_super_alpha_target_weights(spec, replace(snap, perp_daily=perp, deribit_dvol=dvol_flat), regime_df, {}, as_of_utc=as_of) == {}


def test_cex_funding_cache_keep_days_60(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    old_ts = pd.Timestamp("2026-11-05T00:00:00Z")  # 46 days old (> 7d, < 60d)
    cex_cache = tmp_path / "cex_funding_cache.parquet"
    pd.DataFrame([{"time_utc": old_ts, "coin": "BTC", "funding_rate": 0.0001, "venue": "binance"}]).to_parquet(cex_cache, index=False)

    monkeypatch.setattr(venues_mod, "_fetch_hl_all_contexts", lambda client: ({"BTC": 100.0}, {"BTC": 0.0}, {"BTC": 1e8}))
    monkeypatch.setattr(venues_mod, "_fetch_hl_perp_daily", lambda *a, **kw: pd.DataFrame(columns=["day", "coin", "close", "volume", "quote_vol"]))
    monkeypatch.setattr(venues_mod, "_fetch_hl_funding_history", lambda *a, **kw: (pd.DataFrame(), {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "_fetch_hl_perp_4h", lambda *a, **kw: (pd.DataFrame(), {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "_fetch_bybit_perp_snapshot", lambda *a, **kw: ({}, {}, {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "_fetch_hl_hip3_contexts", lambda *a, **kw: ({}, {}, {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "fetch_hl_ext_daily_cached", lambda *a, **kw: (pd.DataFrame(), {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "fetch_hl_ext_4h_cached", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(venues_mod, "fetch_yf_daily_cached", lambda *a, **kw: (pd.DataFrame(), {}, {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "fetch_lst_carry_snapshot", lambda *a, **kw: {})
    monkeypatch.setattr(
        venues_mod,
        "_fetch_cex_funding_8h",
        lambda *a, **kw: (
            pd.DataFrame([{"time_utc": pd.Timestamp("2026-12-21T00:00:00Z"), "coin": "BTC", "funding_rate": 0.0002, "venue": "binance"}]),
            {"status": "ok"},
        ),
    )
    monkeypatch.setattr(venues_mod, "_fetch_deribit_dvol", lambda *a, **kw: (pd.DataFrame(), {"status": "ok"}))
    monkeypatch.setattr(venues_mod, "_fetch_coinbase_coin", lambda *a, **kw: [])
    monkeypatch.setattr(venues_mod, "_fetch_kraken_coin", lambda *a, **kw: [])
    monkeypatch.setattr(venues_mod, "_fetch_upbit_coin", lambda *a, **kw: [])
    monkeypatch.setattr(venues_mod, "_fetch_bitfinex_coin", lambda *a, **kw: [])

    snap = venues_mod.fetch_market_snapshot(tmp_path / "venue_cache.parquet", now_utc=now, coins=("BTC",))
    assert old_ts in set(pd.to_datetime(snap.cex_funding_8h["time_utc"], utc=True))
    assert len(snap.cex_funding_8h) == 2


def test_corrupt_ticks_parquet_quarantined_and_c3_no_nan_warning(tmp_path: Path) -> None:
    out_dir = tmp_path / "hl_forward_paper"
    out_dir.mkdir(parents=True, exist_ok=True)
    ticks_path = out_dir / "ticks.parquet"
    ticks_path.write_bytes(b"NOT_A_VALID_PARQUET_FILE")

    snap, _ = _base_crypto_snapshot(days=50, end_day="2026-12-21")
    t0 = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    run_forward_paper_tick(tmp_path, now_utc=t0, fetcher=lambda _p, _n: snap)

    quarantined = list(out_dir.glob("ticks.parquet.corrupt.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == b"NOT_A_VALID_PARQUET_FILE"
    rebuilt = pd.read_parquet(ticks_path)
    assert not rebuilt.empty

    # c3_signal: all-NaN venue volumes must emit zero RuntimeWarning.
    empty_venues = pd.DataFrame(columns=["day", "venue", "coin", "volume", "quote_vol"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w = compute_c3_target_weights(empty_venues, snap.perp_daily, venues=C3_4V_VENUES, as_of_utc=pd.Timestamp(t0))
    assert w == {}
    assert not [x for x in caught if "All-NaN slice" in str(x.message)]


def test_market_feeds_timeout_does_not_block_executor_shutdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def _slow_fetch(_client: object, _ticker: str, *, cold: bool) -> list[dict[str, object]]:
        release.wait(timeout=60.0)
        return []

    monkeypatch.setattr(mf_mod, "_fetch_one_yf", _slow_fetch)
    t0 = time.monotonic()
    try:
        _, _, health = mf_mod.fetch_yf_daily_cached(
            tmp_path,
            ("AAPL",),
            now_utc=datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc),
            max_fetch_s=0.1,  # clamped to 5.0 inside fetch_yf_daily_cached
            max_workers=1,
        )
        elapsed = time.monotonic() - t0
        # Before fix, executor shutdown(wait=True) would block for the full 60 s of the hung fetch.
        assert elapsed < 20.0
        assert health["cached"] is False
    finally:
        release.set()
