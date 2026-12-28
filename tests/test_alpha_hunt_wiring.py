"""Regression tests for the alpha_hunt_v1 forward-paper tracks and the Cboe SKEW refresh."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.forward_paper.alpha_hunt_catalog import ALPHA_HUNT_GROUP, load_alpha_hunt_catalog
from hl_quant.alpha.forward_paper.alpha_hunt_signals import compute_alpha_hunt_target_weights
from hl_quant.alpha.forward_paper.goal100_catalog import all_required_yf_tickers
from hl_quant.alpha.forward_paper.tracker import (
    _persist_latest_cboe_skew,
    _step_goal100_candidate,
    build_forward_paper_view,
)
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.portfolio.cboe_skew_filter import read_latest_cboe_skew


def test_alpha_hunt_catalog_purity_and_skew_ticker() -> None:
    universes, specs = load_alpha_hunt_catalog()
    assert len(specs) == 6
    assert len({s.candidate_id for s in specs}) == 6
    assert all(s.group == ALPHA_HUNT_GROUP for s in specs)
    assert len(universes["alts_vs_btc"]) >= 8
    assert "^SKEW" in all_required_yf_tickers()

    forbidden = {"torch", "mlx", "lightgbm", "xgboost", "catboost"}
    for name in ("alpha_hunt_catalog.py", "alpha_hunt_signals.py"):
        tree = ast.parse((Path("src/hl_quant/alpha/forward_paper") / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden


def test_alpha_hunt_adapters_causality_neutrality_and_missing_feeds() -> None:
    _, specs = load_alpha_hunt_catalog()
    by_id = {s.candidate_id: s for s in specs}
    as_of = pd.Timestamp("2026-12-20T12:00:00Z")
    rng = np.random.default_rng(7)

    coins = ["BTC", "ETH", "SOL", "DOGE", "XRP", "NEAR", "SUI", "AVAX", "LINK", "AAVE", "ARB", "OP"]
    bars = pd.date_range("2026-12-01", "2026-12-21", freq="4h", tz="UTC")
    b4_rows = []
    for c in coins:
        px = 50.0
        for ts in bars:
            px *= float(np.exp(rng.normal(0.0, 0.015)))
            b4_rows.append({"bar_utc": ts, "coin": c, "close": px, "volume": 5e4, "quote_vol": 5e5})
    b4_df = pd.DataFrame(b4_rows)

    days = pd.date_range("2026-11-01", "2026-12-21", freq="D", tz="UTC")
    v_rows = []
    for c in coins[:8]:
        for d in days:
            v_rows.append({"day": d, "venue": "coinbase", "coin": c, "quote_vol": float(rng.uniform(1e6, 2e6))})
            v_rows.append({"day": d, "venue": "kraken", "coin": c, "quote_vol": float(rng.uniform(5e5, 1e6))})
            v_rows.append({"day": d, "venue": "upbit", "coin": c, "quote_vol": float(rng.uniform(8e5, 2.5e6))})
    v_df = pd.DataFrame(v_rows)

    hip_tks = ["NVDA", "AAPL", "MSFT", "TSLA", "COIN", "MSTR", "AMD", "META"]
    ov_rows = []
    for d in days:
        for tk in (*hip_tks, "MARA", "RIOT", "HOOD", "CLSK", "IREN"):
            ov_rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "ticker": tk,
                "call_volume": float(rng.uniform(1000, 5000)),
                "put_volume": float(rng.uniform(1000, 5000)),
            })
    ov_df = pd.DataFrame(ov_rows)

    snap = MarketSnapshot(
        marks={c: 100.0 for c in coins},
        funding_hourly={c: 0.0 for c in coins},
        perp_daily=pd.DataFrame(),
        venue_daily=v_df,
        venue_health={},
        hl_perp_4h=b4_df,
        hip3_marks={f"xyz:{t}": 150.0 for t in hip_tks},
    )

    # 1. C3 BTC-resid MR (neutral + strictly causal)
    w_c3 = compute_alpha_hunt_target_weights(by_id["AH1_C3_BTC_RESID_MR_24H"], snap, pd.DataFrame(), {}, as_of_utc=as_of)
    assert w_c3 is not None and abs(sum(w_c3.values())) < 1e-4

    # 2. C2 Inst vs Upbit
    w_c2 = compute_alpha_hunt_target_weights(by_id["AH1_C2_INST_VS_UPBIT_48H"], snap, pd.DataFrame(), {}, as_of_utc=as_of)
    assert w_c2 is not None and abs(sum(w_c2.values())) < 1e-4

    # 3. D2 UW call imbalance fade (neutral + None when UW missing + causal against day >= as_of_day)
    assert compute_alpha_hunt_target_weights(by_id["AH1_D2_UW_CALLIMB_FADE_ALTS"], snap, pd.DataFrame(), {}, as_of_utc=as_of) is None
    w_d2 = compute_alpha_hunt_target_weights(by_id["AH1_D2_UW_CALLIMB_FADE_ALTS"], snap, pd.DataFrame(), {"options_volume": ov_df}, as_of_utc=as_of)
    assert w_d2 is not None and abs(sum(w_d2.values())) < 1e-4

    # 4. E2 HIP-3 options call/put imbalance (xyz: prefix + causal)
    assert compute_alpha_hunt_target_weights(by_id["AH1_E2_HIP3_OPT_CP_OI_5D"], snap, pd.DataFrame(), {}, as_of_utc=as_of) is None
    w_e2 = compute_alpha_hunt_target_weights(by_id["AH1_E2_HIP3_OPT_CP_OI_5D"], snap, pd.DataFrame(), {"options_volume": ov_df}, as_of_utc=as_of)
    assert w_e2 is not None and all(k.startswith("xyz:") for k in w_e2) and abs(sum(w_e2.values())) < 1e-4

    # Perturbing day >= as_of_day must NOT change D2 or E2 weights
    ov_pert = ov_df.copy()
    ov_pert.loc[ov_pert["date"] >= "2026-12-20", "call_volume"] = 1e9
    assert compute_alpha_hunt_target_weights(by_id["AH1_D2_UW_CALLIMB_FADE_ALTS"], snap, pd.DataFrame(), {"options_volume": ov_pert}, as_of_utc=as_of) == w_d2
    assert compute_alpha_hunt_target_weights(by_id["AH1_E2_HIP3_OPT_CP_OI_5D"], snap, pd.DataFrame(), {"options_volume": ov_pert}, as_of_utc=as_of) == w_e2


def test_persist_latest_cboe_skew_is_strictly_prior_day_and_view_includes_ah1(tmp_path: Path) -> None:
    yf_df = pd.DataFrame([
        {"day": pd.Timestamp("2026-12-18", tz="UTC"), "ticker": "^SKEW", "close": 141.5},
        {"day": pd.Timestamp("2026-12-19", tz="UTC"), "ticker": "^SKEW", "close": 149.2},
        {"day": pd.Timestamp("2026-12-20", tz="UTC"), "ticker": "^SKEW", "close": 199.9},  # same-day ignored
    ])
    _persist_latest_cboe_skew(tmp_path, yf_df, as_of_day=pd.Timestamp("2026-12-20", tz="UTC"))
    assert read_latest_cboe_skew(tmp_path) == pytest.approx(149.2)

    view = build_forward_paper_view(tmp_path)
    assert len(view["candidates"]) == 131
    ah_rows = [r for r in view["candidates"] if r.get("group") == ALPHA_HUNT_GROUP]
    assert len(ah_rows) == 6


def test_short_only_weak_alts_anti_squeeze_and_causality() -> None:
    _, specs = load_alpha_hunt_catalog()
    by_id = {s.candidate_id: s for s in specs}
    as_of = pd.Timestamp("2026-12-20T12:00:00Z")
    rng = np.random.default_rng(11)

    coins = ["BTC", "ETH", "SOL", "DOGE", "XRP", "NEAR", "SUI", "AVAX", "LINK", "AAVE", "SQUEEZE_NEG", "PUMP_24H"]
    bars = pd.date_range("2026-12-01", "2026-12-21", freq="4h", tz="UTC")
    rows = []
    for c in coins:
        px = 100.0
        for ts in bars:
            ret = float(rng.normal(0.0, 0.015))
            if c == "PUMP_24H" and ts >= pd.Timestamp("2026-12-19T12:00:00Z") and ts < as_of:
                ret = 0.06  # > +20% 24h pump
            px *= float(np.exp(ret))
            rows.append({"bar_utc": ts, "coin": c, "close": px, "volume": 1e5, "quote_vol": 2e6})
    b4 = pd.DataFrame(rows)

    funding = {c: 0.00001 for c in coins}
    funding["SQUEEZE_NEG"] = -0.0002  # deeply negative funding -> filtered out

    snap = MarketSnapshot(
        marks={c: 100.0 for c in coins},
        funding_hourly=funding,
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        hl_perp_4h=b4,
        bybit_marks={},
        bybit_funding_hourly={},
    )

    spec_so = by_id["AH1_SHORT_ONLY_WEAK_ALTS_24H"]
    w = compute_alpha_hunt_target_weights(spec_so, snap, pd.DataFrame(), {}, as_of_utc=as_of)
    assert w is not None and len(w) >= 5
    assert all(v < 0.0 for v in w.values())
    assert "BTC" not in w and "ETH" not in w
    assert "SQUEEZE_NEG" not in w
    assert "PUMP_24H" not in w
    assert all(abs(v) <= float(spec_so.params["max_weight"]) + 1e-6 for v in w.values())

    # Future bar >= cutoff must not change weights
    b4_pert = b4.copy()
    b4_pert.loc[b4_pert["bar_utc"] >= as_of.floor("4h"), "close"] *= 5.0
    snap_pert = MarketSnapshot(
        marks=snap.marks,
        funding_hourly=funding,
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        hl_perp_4h=b4_pert,
        bybit_marks={},
        bybit_funding_hourly={},
    )
    assert compute_alpha_hunt_target_weights(spec_so, snap_pert, pd.DataFrame(), {}, as_of_utc=as_of) == w

    # Hybrid Bybit NMR hedge returns None without bybit:NMR
    spec_nmr = by_id["AH1_NMR_PORTABLE_ALPHA_HEDGE_24H"]
    assert compute_alpha_hunt_target_weights(spec_nmr, snap, pd.DataFrame(), {}, as_of_utc=as_of) is None

    # With bybit:NMR present, weights include -0.60 bybit:NMR and -0.40 HL weak alts
    snap_bb = MarketSnapshot(
        marks=snap.marks,
        funding_hourly=funding,
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        hl_perp_4h=b4,
        bybit_marks={"bybit:NMR": 7.10},
        bybit_funding_hourly={"bybit:NMR": 0.0000125},
    )
    w_nmr = compute_alpha_hunt_target_weights(spec_nmr, snap_bb, pd.DataFrame(), {}, as_of_utc=as_of)
    assert w_nmr is not None
    assert w_nmr["bybit:NMR"] == pytest.approx(-0.60)
    hl_sum = sum(v for k, v in w_nmr.items() if k != "bybit:NMR")
    assert hl_sum == pytest.approx(-0.40, abs=1e-4)
    assert all(v < 0.0 for v in w_nmr.values())


def test_bybit_nmr_short_accrues_price_and_funding_pnl() -> None:
    from datetime import datetime, timezone

    _, specs = load_alpha_hunt_catalog()
    spec_nmr = next(s for s in specs if s.candidate_id == "AH1_NMR_PORTABLE_ALPHA_HEDGE_24H")
    t0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 20, 16, 0, tzinfo=timezone.utc)
    t0_ms = int(t0.timestamp() * 1000)
    t1_ms = int(t1.timestamp() * 1000)

    # Start with a short position of -100 NMR at $10.00 ($1,000 short notional)
    prev = {
        "candidate_id": spec_nmr.candidate_id,
        "nav_usd": 10_000.0,
        "maker_nav_usd": 10_000.0,
        "positions": {"bybit:NMR": -100.0},
        "last_marks": {"bybit:NMR": 10.0},
        "last_tick_ms": t0_ms,
        "last_rebalance_ms": t0_ms,
        "funding_pnl_usd": 0.0,
        "fees_paid_usd": 0.0,
        "maker_fees_paid_usd": 0.0,
    }
    snap = MarketSnapshot(
        marks={},
        funding_hourly={},
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        bybit_marks={"bybit:NMR": 9.0},  # -10% drop -> +$100 profit on short
        bybit_funding_hourly={"bybit:NMR": 0.0001},  # positive funding -> shorts receive $0.36 over 4h
    )
    doc, _row = _step_goal100_candidate(spec_nmr, prev, snap, pd.DataFrame(), {}, now=t1, now_ms=t1_ms)
    assert doc["funding_pnl_usd"] == pytest.approx(0.36, abs=1e-4)
    assert doc["nav_usd"] == pytest.approx(10_100.36, abs=1e-2)
    assert "spot:bybit:NMR" not in doc.get("last_marks", {})
    assert "lst:bybit:NMR" not in doc.get("last_marks", {})


def test_short_only_regime_scaling_uses_live_datetime_index_and_nmr_closes_rejected_hl() -> None:
    from hl_quant.alpha.forward_paper.regime import build_live_regime_panel

    _, specs = load_alpha_hunt_catalog()
    by_id = {s.candidate_id: s for s in specs}
    as_of = pd.Timestamp("2026-12-20T12:00:00Z")
    rng = np.random.default_rng(19)

    coins = ["BTC", "ETH", *[f"ALT{i}" for i in range(18)]]
    bars = pd.date_range("2026-12-01", "2026-12-21", freq="4h", tz="UTC")
    rows = []
    for c in coins:
        px = 100.0
        for ts in bars:
            px *= float(np.exp(rng.normal(0.0, 0.012)))
            rows.append({"bar_utc": ts, "coin": c, "close": px, "volume": 1e5, "quote_vol": 2e6})
    b4 = pd.DataFrame(rows)

    yf_days = pd.date_range("2026-12-01", "2026-12-20", freq="D", tz="UTC")
    yf_crisis = pd.DataFrame(
        [{"day": d, "ticker": "^VIX", "close": 35.0} for d in yf_days]
        + [{"day": d, "ticker": "^VIX3M", "close": 28.0} for d in yf_days]
    )
    yf_calm = pd.DataFrame(
        [{"day": d, "ticker": "^VIX", "close": 14.0} for d in yf_days]
        + [{"day": d, "ticker": "^VIX3M", "close": 17.0} for d in yf_days]
    )
    reg_crisis = build_live_regime_panel(yf_crisis, pd.DataFrame(), None, as_of_utc=as_of)
    reg_calm = build_live_regime_panel(yf_calm, pd.DataFrame(), None, as_of_utc=as_of)
    assert isinstance(reg_crisis.index, pd.DatetimeIndex)
    assert "day" not in reg_crisis.columns

    snap = MarketSnapshot(
        marks={c: 100.0 for c in coins},
        funding_hourly={c: 0.00001 for c in coins},
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        hl_perp_4h=b4,
        bybit_marks={"bybit:NMR": 7.10},
        bybit_funding_hourly={"bybit:NMR": 0.0000125},
    )
    spec_so = by_id["AH1_SHORT_ONLY_WEAK_ALTS_24H"]
    w_crisis = compute_alpha_hunt_target_weights(spec_so, snap, reg_crisis, {}, as_of_utc=as_of)
    w_calm = compute_alpha_hunt_target_weights(spec_so, snap, reg_calm, {}, as_of_utc=as_of)
    assert w_crisis is not None and w_calm is not None
    assert abs(sum(w_crisis.values())) == pytest.approx(1.00, abs=1e-4)
    assert abs(sum(w_calm.values())) == pytest.approx(0.50, abs=1e-4)

    # When anti-squeeze filters reject the entire HL basket, hybrid returns explicit bybit:NMR-only target (not None)
    snap_all_squeeze = MarketSnapshot(
        marks=snap.marks,
        funding_hourly={c: -0.0002 for c in coins},
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        hl_perp_4h=b4,
        bybit_marks={"bybit:NMR": 7.10},
        bybit_funding_hourly={"bybit:NMR": 0.0000125},
    )
    spec_nmr = by_id["AH1_NMR_PORTABLE_ALPHA_HEDGE_24H"]
    w_nmr_only = compute_alpha_hunt_target_weights(spec_nmr, snap_all_squeeze, reg_calm, {}, as_of_utc=as_of)
    assert w_nmr_only == {"bybit:NMR": -0.60}

    # Stale candle history (missing latest expected closed 4h bar) must skip rebalance (return None)
    b4_stale = b4[b4["bar_utc"] < as_of.floor("4h") - pd.Timedelta(hours=4)].copy()
    snap_stale = MarketSnapshot(
        marks=snap.marks,
        funding_hourly=snap.funding_hourly,
        perp_daily=pd.DataFrame(),
        venue_daily=pd.DataFrame(),
        venue_health={},
        hl_perp_4h=b4_stale,
        bybit_marks={"bybit:NMR": 7.10},
        bybit_funding_hourly={"bybit:NMR": 0.0000125},
    )
    assert compute_alpha_hunt_target_weights(spec_so, snap_stale, reg_calm, {}, as_of_utc=as_of) is None
    assert compute_alpha_hunt_target_weights(spec_nmr, snap_stale, reg_calm, {}, as_of_utc=as_of) is None
