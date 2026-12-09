"""Offline unit & CI gate tests for the daily-replenished Promoted Neutral Alpha Pool."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from hl_quant import hl_promoted_alpha_pool as pool
from hl_quant import hl_promoted_alpha_pool_paper as pap
from hl_quant import strategy_sandbox as ss
from hl_quant.api.app import create_app

HOUR_MS = 3_600_000

CLV_8FEAT_STRATEGY = """
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    rng = (market.hl_high - market.hl_low).replace(0.0, np.nan)
    clv = ((market.hl_close - market.hl_low) / rng).fillna(0.5)
    sig = -(clv - 0.5).ewm(halflife=12, adjust=False).mean()
    demeaned = sig.sub(sig.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
    w = (demeaned.div(abs_sum, axis=0).fillna(0.0) * 0.85).clip(-0.15, 0.15)
    return w.sub(w.mean(axis=1), axis=0)
"""

PREMIUM_8FEAT_STRATEGY = """
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    avg_trade = (market.hl_notional / market.hl_trades.replace(0.0, np.nan)).fillna(0.0)
    basis_wedge = (market.hl_premium - market.hl_rate_h).fillna(0.0)
    sig = -basis_wedge.ewm(halflife=24, adjust=False).mean() + np.log1p(avg_trade.clip(lower=0.0)) * 1e-4
    demeaned = sig.sub(sig.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
    w = (demeaned.div(abs_sum, axis=0).fillna(0.0) * 0.85).clip(-0.15, 0.15)
    return w.sub(w.mean(axis=1), axis=0)
"""


def _write_model_bundle(
    reg_dir: Path,
    *,
    public_id: str,
    name: str,
    direction: str,
    source: str,
    tier: str = "shadow",
    status: str = "active",
    stage_verified: str = "forward_1d_passed",
    sha_override: str | None = None,
) -> dict[str, Any]:
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    mdir = reg_dir / "models" / public_id
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "strategy.py").write_text(source, encoding="utf-8")
    (mdir / "config.json").write_text("{}\n", encoding="utf-8")
    (mdir / "manifest.json").write_text(
        json.dumps(
            {
                "public_id": public_id,
                "name": name,
                "direction": direction,
                "code_sha256": sha_override or sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "public_id": public_id,
        "name": name,
        "direction": direction,
        "venue_mode": "hl_single_venue",
        "tier": tier,
        "status": status,
        "code_sha256": sha_override or sha,
        "promoted_at_utc": "2026-12-09T12:00:00Z",
        "stage_verified": stage_verified,
        "metrics": {
            "t0_stressed_sharpe": 3.1,
            "t0_lag1h_sharpe": 2.9,
            "oou_stressed_sharpe": 1.6,
            "btc_corr": 0.03,
            "novelty_deg": 68.5,
        },
    }


def _make_synthetic_live_inputs(
    *,
    hours: int = 240,
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "ARB", "DOGE", "AVAX", "LINK", "SUI", "OP", "INJ"),
    seed: int = 17,
) -> tuple[int, dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    rng = np.random.default_rng(seed)
    base_ts = 1_760_000_000_000 - (1_760_000_000_000 % HOUR_MS)
    now_ms = base_ts + hours * HOUR_MS + 600_000

    live_ctxs: dict[str, dict[str, Any]] = {}
    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}

    btc_noise = rng.normal(0.0, 0.004, size=hours)
    for c_idx, coin in enumerate(coins):
        if coin == "BTC":
            rets = btc_noise
            base_px = 60_000.0
        else:
            idio = rng.normal(0.0, 0.006, size=hours)
            rets = 0.7 * btc_noise + idio
            base_px = 10.0 + c_idx * 5.0

        closes = base_px * np.exp(np.cumsum(rets))
        opens = closes * (1.0 + rng.normal(0.0, 0.002, size=hours))
        highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.003, size=hours)))
        lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.003, size=hours)))
        vols = (5_000_000.0 / closes) * (1.0 + rng.uniform(0.0, 0.5, size=hours))
        trades = 800.0 + rng.integers(50, 400, size=hours)
        rates = rng.normal(0.00005 * (1 if c_idx % 2 == 0 else -1), 0.00004, size=hours)
        prems = rates * 1.5 + rng.normal(0.0, 0.00008, size=hours)

        c_rows: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        for t in range(hours):
            t0 = base_ts + t * HOUR_MS
            c_rows.append(
                {
                    "t": t0,
                    "T": t0 + HOUR_MS - 1,
                    "o": float(opens[t]),
                    "h": float(highs[t]),
                    "l": float(lows[t]),
                    "c": float(closes[t]),
                    "v": float(vols[t]),
                    "n": int(trades[t]),
                }
            )
            f_rows.append(
                {
                    "time": t0,
                    "fundingRate": float(rates[t]),
                    "premium": float(prems[t]),
                }
            )
        candles_by_coin[coin] = c_rows
        funding_by_coin[coin] = f_rows
        last_c = float(closes[-1])
        live_ctxs[coin] = {
            "coin": coin,
            "mark_px": last_c,
            "mid_px": last_c,
            "oracle_px": last_c,
            "oi_usd": 25_000_000.0,
            "day_vol_usd": 40_000_000.0,
            "impact_spread_bps": 4.0,
            "funding_rate_h": float(rates[-1]),
            "premium": float(prems[-1]),
        }
    return now_ms, live_ctxs, candles_by_coin, funding_by_coin


def test_repo_promoted_alpha_registry_passes_integrity_causality_and_neutrality() -> None:
    """CI Gate: every promoted model committed under config/promoted_alphas/ must pass SHA256, AST, causality & neutrality."""
    reg = pool.load_promoted_alpha_registry(pool.DEFAULT_REGISTRY_DIR)
    assert reg.integrity_errors == (), f"Registry integrity errors: {reg.integrity_errors}"

    if not reg.models:
        return

    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=240)
    market = pool.build_live_8feat_wide_market(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        append_decision_bar=False,
    )
    assert market is not None

    for entry in reg.models:
        assert "ResearchLAB" not in entry.source
        assert "BackTesterv2" not in entry.source
        if entry.status == "retired":
            continue
        report, _, _ = ss.evaluate_strategy_full(
            entry.source,
            market,
            config=entry.config,
            mode=entry.venue_mode,
            truncation_hours=48,
            timeout_seconds=20.0,
        )
        assert report.anti_leakage_ok is True, f"{entry.public_id} failed anti-leakage: {report.gate_reasons}"
        assert report.neutrality_ok is True, f"{entry.public_id} failed neutrality: {report.neutrality_violations}"


def test_promoted_alpha_pool_paper_tick_end_to_end(tmp_path: Path) -> None:
    reg_dir = tmp_path / "promoted_alphas"
    m1 = _write_model_bundle(
        reg_dir,
        public_id="hl_clv001",
        name="clv_test_v1",
        direction="intraday_structure",
        source=CLV_8FEAT_STRATEGY,
        tier="shadow",
    )
    m2 = _write_model_bundle(
        reg_dir,
        public_id="hl_prm002",
        name="premium_test_v1",
        direction="basis_microstructure",
        source=PREMIUM_8FEAT_STRATEGY,
        tier="sandbox",
        stage_verified="forward_7d_passed",
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-09T18:00:00Z",
                "last_replenished_date_utc": "2026-12-09",
                "models": [m1, m2],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    state_dir = tmp_path / "hl_promoted_alpha_pool_paper"
    now_ms, ctxs, candles, funding = _make_synthetic_live_inputs(hours=240)
    cfg = pap.default_promoted_alpha_pool_config(registry_dir=str(reg_dir))

    res1 = pap.run_promoted_alpha_pool_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        force_rebalance=True,
    )
    assert res1["skipped"] is False
    st1 = res1["state"]
    assert int(st1["rebalance_count"]) >= 1
    assert int(st1["last_tick_ms"]) == now_ms
    assert (state_dir / "state.json").is_file()
    assert (state_dir / "pool_summary.json").is_file()
    assert (state_dir / "model_tracker.json").is_file()
    assert len(st1["positions"]) >= 4

    sig_meta = st1["last_signal_meta"]
    assert sig_meta["used_promoted_alpha_pool"] is True
    assert sig_meta["promoted_pool_models_total"] == 2
    assert sig_meta["promoted_pool_active_models"] == 2
    assert sig_meta["promoted_pool_quarantined_models"] == 0
    assert sig_meta["promoted_pool_last_replenished_date_utc"] == "2026-12-09"

    summary = json.loads((state_dir / "pool_summary.json").read_text(encoding="utf-8"))
    assert summary["active_models"] == 2
    assert summary["tier_counts"]["shadow"] == 1
    assert summary["tier_counts"]["sandbox"] == 1
    assert sum(m["ensemble_share"] for m in summary["models"]) == pytest.approx(1.0, abs=1e-3)

    # Advance 1 hour and confirm per-model live_hours increments cleanly
    res2 = pap.run_promoted_alpha_pool_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms + HOUR_MS,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        force_rebalance=True,
    )
    assert res2["skipped"] is False
    assert int(res2["state"]["last_tick_ms"]) == now_ms + HOUR_MS
    summary2 = json.loads((state_dir / "pool_summary.json").read_text(encoding="utf-8"))
    assert all(m["live_hours"] >= 0.9 for m in summary2["models"])


def test_registry_fail_closed_security_and_auto_quarantine(tmp_path: Path) -> None:
    reg_dir = tmp_path / "promoted_alphas"
    good = _write_model_bundle(
        reg_dir,
        public_id="hl_good01",
        name="good_clv",
        direction="intraday_structure",
        source=CLV_8FEAT_STRATEGY,
    )
    tampered = _write_model_bundle(
        reg_dir,
        public_id="hl_tamp02",
        name="tampered",
        direction="intraday_structure",
        source=CLV_8FEAT_STRATEGY,
        sha_override="0" * 64,
    )
    evil_ast = _write_model_bundle(
        reg_dir,
        public_id="hl_evil03",
        name="evil_import",
        direction="intraday_structure",
        source="import os\ndef generate_weights(market, config): return market.hl_close * 0\n",
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "models": [
                    good,
                    tampered,
                    evil_ast,
                    {**good, "public_id": "../escape"},
                ],
            }
        ),
        encoding="utf-8",
    )

    reg = pool.load_promoted_alpha_registry(reg_dir)
    assert [m.public_id for m in reg.models] == ["hl_good01"]
    assert any("sha256_mismatch" in e for e in reg.integrity_errors)
    assert any("ast_rejected" in e for e in reg.integrity_errors)
    assert any("invalid_public_id" in e for e in reg.integrity_errors)

    # Seed tracker with a -7.5% drawdown over 80 live hours -> must auto-quarantine
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "model_tracker.json").write_text(
        json.dumps(
            {
                "models": {
                    "hl_good01": {
                        "equity": 0.925,
                        "hwm": 1.0,
                        "live_hours": 80.0,
                        "live_max_dd_pct": -7.5,
                        "last_tick_ms": 0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=200)
    snap = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        registry_dir=reg_dir,
        state_dir=state_dir,
    )
    assert snap.quarantined_models == 1
    assert snap.active_models == 0
    assert snap.weights == {}
    assert snap.model_summaries[0]["quarantined"] is True
    assert "live_dd_breach" in str(snap.model_summaries[0]["quarantine_reason"])


def test_api_promoted_alphas_and_prometheus_metrics(tmp_path: Path) -> None:
    pool_dir = tmp_path / "hl_promoted_alpha_pool_paper"
    pool_dir.mkdir(parents=True, exist_ok=True)
    (pool_dir / "state.json").write_text(
        json.dumps({"equity_usd": 51_250.0, "starting_capital_usd": 50_000.0, "total_return_pct": 2.5}),
        encoding="utf-8",
    )
    (pool_dir / "pool_summary.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": "2026-12-09T19:00:00Z",
                "last_replenished_date_utc": "2026-12-09",
                "total_models": 8,
                "active_models": 7,
                "quarantined_models": 1,
                "retired_models": 0,
                "tier_counts": {"shadow": 5, "sandbox": 2, "core": 0},
                "internal_netting_pct": 41.2,
                "models": [],
            }
        ),
        encoding="utf-8",
    )

    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    resp = client.get("/api/v1/promoted-alphas")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["source"] == "live_pool_summary"
    assert body["total_models"] == 8
    assert body["active_models"] == 7
    assert body["quarantined_models"] == 1
    assert body["internal_netting_pct"] == pytest.approx(41.2)
    assert body["sleeve_equity_usd"] == pytest.approx(51_250.0)

    m_resp = client.get("/metrics")
    assert m_resp.status_code == 200
    text = m_resp.text
    assert "hl_promoted_alpha_pool_models_count 8" in text
    assert "hl_promoted_alpha_pool_active_models 7" in text
    assert "hl_promoted_alpha_pool_quarantined_models 1" in text
    assert "hl_promoted_alpha_pool_internal_netting_pct 41.2" in text
