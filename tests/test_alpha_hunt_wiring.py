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
from hl_quant.alpha.forward_paper.tracker import _persist_latest_cboe_skew, build_forward_paper_view
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.portfolio.cboe_skew_filter import read_latest_cboe_skew


def test_alpha_hunt_catalog_purity_and_skew_ticker() -> None:
    universes, specs = load_alpha_hunt_catalog()
    assert len(specs) == 4
    assert len({s.candidate_id for s in specs}) == 4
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
    assert len(view["candidates"]) == 127
    ah_rows = [r for r in view["candidates"] if r.get("group") == ALPHA_HUNT_GROUP]
    assert len(ah_rows) == 4
