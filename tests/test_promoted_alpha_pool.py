"""Offline unit & CI gate tests for the daily-replenished Promoted Neutral Alpha Pool."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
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


def _proof(reg_dir: Path, public_id: str) -> str:
    reg = pool.load_promoted_alpha_registry(reg_dir)
    return pool._proof_hash(next(m for m in reg.models if m.public_id == public_id), reg.policy)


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


@pytest.mark.parametrize("directory", list(dict.fromkeys((pool.DEFAULT_REGISTRY_DIR, pool.resolve_registry_dir()))),
                         ids=lambda path: path.name)
def test_repo_promoted_alpha_registry_passes_integrity_causality_and_neutrality(directory: Path) -> None:
    """CI Gate: every promoted model committed under config/promoted_alphas/ must pass SHA256, AST, causality & neutrality."""
    # A staged promotion may use an interpreter installed in another checkout.
    assert (directory / "registry.json").is_file()
    reg = pool.load_promoted_alpha_registry(directory)
    assert reg.integrity_errors == (), f"Registry integrity errors: {reg.integrity_errors}"

    if not reg.models:
        return

    # 30-day synthetic window (720h) across all 26 mature live $2M+ coins exercises XS, pair, sector & cluster models.
    live_26 = (
        "AAVE", "ADA", "ALGO", "AVAX", "BNB", "BTC", "DOGE", "ENA", "ETH", "HYPE",
        "LINK", "LTC", "MON", "NEAR", "SOL", "STRK", "SUI", "TAO", "UNI", "WLD",
        "XMR", "XPL", "XRP", "ZEC", "ZRO", "kPEPE",
    )
    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=720, coins=live_26)
    # Add realistic deterministic slow per-coin funding, premium & range cycles so all signal families activate.
    for c_idx, coin in enumerate(live_26):
        phase = 0.73 * (c_idx + 1)
        for t, frow in enumerate(funding[coin]):
            frow["fundingRate"] = float(frow["fundingRate"]) + 0.00012 * float(np.sin(2.0 * np.pi * t / 360.0 + phase))
            frow["premium"] = float(frow["fundingRate"]) * 4.0 + 0.0002 * float(np.sin(2.0 * np.pi * t / 168.0 + phase))
        for t, crow in enumerate(candles[coin]):
            spread_mult = 1.0 + 0.006 * max(0.0, float(np.sin(2.0 * np.pi * t / 336.0 + phase)))
            crow["h"] = float(crow["h"]) * spread_mult
            crow["l"] = float(crow["l"]) / spread_mult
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
    # A much stronger in-sample Sharpe must not buy a larger ensemble share.
    m2["metrics"]["t0_lag1h_sharpe"] = 6.0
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
    # Offline registry_tier ("sandbox") cannot bypass 48h live proof: both models start at effective_tier="shadow".
    assert summary["tier_counts"]["shadow"] == 2
    assert summary["tier_counts"]["sandbox"] == 0
    by_pid = {m["public_id"]: m for m in summary["models"]}
    assert by_pid["hl_prm002"]["registry_tier"] == "sandbox"
    assert by_pid["hl_prm002"]["effective_tier"] == "shadow"
    assert sum(m["ensemble_share"] for m in summary["models"]) == pytest.approx(1.0, abs=1e-3)
    assert [m["ensemble_share"] for m in summary["models"]] == pytest.approx([0.5, 0.5], abs=1e-3)

    # Advance 1 hour with a newly closed bar and confirm live_hours increments cleanly.
    _, ctxs, candles, funding = _make_synthetic_live_inputs(hours=241)
    for rows in funding.values():
        rows.append({"time": now_ms // HOUR_MS * HOUR_MS + HOUR_MS, "fundingRate": 0.0})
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

    # Between 4-hourly rebalances the models are still evaluated, so the summary and the
    # tracker keep pace with ticks.parquet and admission is not suspended as stale/mismatched.
    _, ctxs, candles, funding = _make_synthetic_live_inputs(hours=242)
    for rows in funding.values():
        rows.append({"time": now_ms // HOUR_MS * HOUR_MS + 2 * HOUR_MS, "fundingRate": 0.0})
    rebalances = int(res2["state"]["rebalance_count"])
    res3 = pap.run_promoted_alpha_pool_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms + 2 * HOUR_MS,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert res3["skipped"] is False
    assert int(res3["state"]["rebalance_count"]) == rebalances
    summary3 = json.loads((state_dir / "pool_summary.json").read_text(encoding="utf-8"))
    assert summary3["updated_at_utc"] != summary2["updated_at_utc"]
    assert all(m["live_hours"] >= 1.9 for m in summary3["models"])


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
                        "code_sha256": reg.models[0].code_sha256,
                        "proof_hash": _proof(reg_dir, "hl_good01"),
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


def test_funding_alignment_stable_with_and_without_current_hour_settlement() -> None:
    """Historical funding & premium features must not shift when current-hour settlement arrives."""
    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=60)
    coins = sorted(candles.keys())

    # Baseline without current-hour settlement row
    m_without = pool.build_live_8feat_wide_market(
        candles,
        funding,
        eligible_coins=coins,
        now_ms=now_ms,
        append_decision_bar=True,
    )
    assert m_without is not None

    # Add the current hour's settlement (timestamp == latest closed candle open + 1h <= now_ms)
    funding_with_current = {c: list(rows) for c, rows in funding.items()}
    next_hr = int(candles["BTC"][-1]["t"]) + HOUR_MS
    assert next_hr <= now_ms
    for c in coins:
        funding_with_current[c].append({"time": next_hr, "fundingRate": 0.0099, "premium": 0.0199})

    m_with = pool.build_live_8feat_wide_market(
        candles,
        funding_with_current,
        eligible_coins=coins,
        now_ms=now_ms,
        append_decision_bar=True,
    )
    assert m_with is not None

    # Every historical closed bar must match identically (no -1h shift!)
    np.testing.assert_allclose(
        m_without.hl_rate_h.iloc[:-1].to_numpy(),
        m_with.hl_rate_h.iloc[:-1].to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        m_without.hl_premium.iloc[:-1].to_numpy(),
        m_with.hl_premium.iloc[:-1].to_numpy(),
        equal_nan=True,
    )
    assert m_with.hl_rate_h.iloc[-1].isna().all()
    assert m_with.hl_premium.iloc[-1].isna().all()


def test_ineligible_dropped_holding_is_marked_before_exit(tmp_path: Path) -> None:
    """A held coin dropped from eligible_coins must still realize its exit mark loss and trigger DD quarantine."""
    reg_dir = tmp_path / "promoted_alphas"
    m1 = _write_model_bundle(
        reg_dir,
        public_id="hl_drop01",
        name="drop_mark_test",
        direction="intraday_structure",
        source=CLV_8FEAT_STRATEGY,
    )
    (reg_dir / "registry.json").write_text(
        json.dumps({"schema": "hl_promoted_alpha_registry_v1", "models": [m1]}),
        encoding="utf-8",
    )

    now_ms, live_ctxs, candles, funding = _make_synthetic_live_inputs(hours=60)
    # Force DOGE's latest closed candle to 80.0 (down 20% from previous mark 100.0)
    candles["DOGE"][-1]["c"] = 80.0
    candles["ARB"][-1]["c"] = 10.0

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "model_tracker.json").write_text(
        json.dumps(
            {
                "models": {
                    "hl_drop01": {
                        "proof_hash": _proof(reg_dir, "hl_drop01"),
                        "code_sha256": m1["code_sha256"],
                        "equity": 1.0,
                        "hwm": 1.0,
                        "live_hours": 75.0,
                        "live_max_dd_pct": 0.0,
                        "last_tick_ms": now_ms - HOUR_MS,
                        "last_weights": {"DOGE": 0.5, "ARB": -0.5},
                        "last_prices": {"DOGE": 100.0, "ARB": 10.0, "BTC": candles["BTC"][-2]["c"]},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    # Remove DOGE from eligible_coins (e.g., failed liquidity filter or stop-loss cooldown)
    eligible_without_doge = [c for c in sorted(candles.keys()) if c != "DOGE"]
    snap = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=eligible_without_doge,
        now_ms=now_ms,
        registry_dir=reg_dir,
        state_dir=state_dir,
        live_ctxs=live_ctxs,
    )
    # 50% long DOGE falling 100 -> 80 = -10% return, breaching -6% DD limit after 75h -> quarantined!
    assert snap.quarantined_models == 1
    assert snap.active_models == 0
    assert "DOGE" not in snap.weights
    summary = snap.model_summaries[0]
    assert summary["quarantined"] is True
    assert "live_dd_breach" in str(summary["quarantine_reason"])
    assert summary["live_max_dd_pct"] <= -9.5


def test_quarantined_registry_entries_do_not_consume_max_active_slots(tmp_path: Path) -> None:
    """Registry-quarantined models placed before healthy models must not exhaust max_active_models."""
    reg_dir = tmp_path / "promoted_alphas"
    q1 = _write_model_bundle(
        reg_dir, public_id="hl_quar01", name="q1", direction="intraday_structure", source=CLV_8FEAT_STRATEGY, status="quarantined"
    )
    q2 = _write_model_bundle(
        reg_dir, public_id="hl_quar02", name="q2", direction="intraday_structure", source=CLV_8FEAT_STRATEGY, status="quarantined"
    )
    q3 = _write_model_bundle(
        reg_dir, public_id="hl_quar03", name="q3", direction="intraday_structure", source=CLV_8FEAT_STRATEGY, status="quarantined"
    )
    a1 = _write_model_bundle(
        reg_dir, public_id="hl_actv01", name="a1", direction="intraday_structure", source=CLV_8FEAT_STRATEGY, status="active"
    )
    a2 = _write_model_bundle(
        reg_dir, public_id="hl_actv02", name="a2", direction="basis_microstructure", source=PREMIUM_8FEAT_STRATEGY, status="active"
    )
    waiting = _write_model_bundle(
        reg_dir, public_id="hl_wait01", name="waiting", direction="basis_microstructure", source=PREMIUM_8FEAT_STRATEGY
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "policy": {"max_active_models": 2},
                "models": [q1, q2, q3, a1, a2, waiting],
            }
        ),
        encoding="utf-8",
    )

    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=120)
    snap = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        registry_dir=reg_dir,
        state_dir=tmp_path / "hl_promoted_alpha_pool_paper",
    )
    assert snap.quarantined_models == 3
    assert snap.active_models == 2
    assert len(snap.weights) >= 4
    by_id = {m["public_id"]: m for m in snap.model_summaries}
    assert by_id["hl_actv01"]["active_signal"] is True
    assert by_id["hl_actv02"]["active_signal"] is True
    assert by_id["hl_quar01"]["quarantined"] is True
    assert by_id["hl_wait01"]["capacity_excluded"] is True
    assert by_id["hl_wait01"]["active_signal"] is False
    view = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert view["source"] == "live_pool_summary"
    assert "registry_pending_tick" not in view["integrity_errors"]
    assert "evaluation_incomplete" not in view["integrity_errors"]
    assert len(view["models"]) == 6
    # The public view shows a proof-hash prefix: a full 64-hex hash is redacted as a private key.
    from hl_quant.api.sanitization import sanitize_json

    expected_prefix = _proof(reg_dir, "hl_actv01")[:12]
    public_by_id = {m["public_id"]: m for m in sanitize_json(view)["models"]}
    assert public_by_id["hl_actv01"]["proof_hash"] == expected_prefix
    assert all("REDACTED" not in str(m.get("proof_hash")) for m in public_by_id.values())


def test_eval_budget_checkpoints_errors_and_skips_runtime_quarantined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budget exhaustion defers remaining models cleanly, while runtime-quarantined models stop burning budget."""
    reg_dir = tmp_path / "promoted_alphas"
    bad = _write_model_bundle(
        reg_dir, public_id="hl_slow01", name="slow_bad", direction="intraday_structure", source=CLV_8FEAT_STRATEGY
    )
    good = _write_model_bundle(
        reg_dir, public_id="hl_fast02", name="fast_good", direction="basis_microstructure", source=PREMIUM_8FEAT_STRATEGY
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "policy": {"quarantine_max_runtime_errors": 2, "per_model_timeout_seconds": 5.0},
                "models": [bad, good],
            }
        ),
        encoding="utf-8",
    )

    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=60)
    state_dir = tmp_path / "state"
    real_run = ss.run_strategy_on_wide_market

    # Simulate a monotonic clock that exhausts the 2s budget immediately after the first failing call.
    clock = [100.0]
    calls: list[str] = []

    def fake_monotonic() -> float:
        return clock[0]

    def fake_run(source: str, market: Any, **kwargs: Any) -> Any:
        if source == CLV_8FEAT_STRATEGY:
            calls.append("bad")
            clock[0] += 3.0
            raise ss.StrategySandboxError("strategy execution timed out after 5s")
        calls.append("good")
        return real_run(source, market, **kwargs)

    monkeypatch.setattr(pool.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(ss, "run_strategy_on_wide_market", fake_run)

    # Tick 1: bad fails (consec_errs=1) and consumes budget -> good is deferred without runtime error
    snap1 = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        registry_dir=reg_dir,
        state_dir=state_dir,
        eval_budget_seconds=2.0,
    )
    assert calls == ["bad"]
    by_id1 = {m["public_id"]: m for m in snap1.model_summaries}
    assert by_id1["hl_fast02"].get("budget_deferred") is True
    tracker1 = json.loads((state_dir / "model_tracker.json").read_text(encoding="utf-8"))
    assert tracker1["models"]["hl_slow01"]["consecutive_runtime_errors"] == 1

    # Tick 2: bad fails a 2nd time -> hits quarantine_max_runtime_errors == 2 and is checkpointed
    _, _, candles, funding = _make_synthetic_live_inputs(hours=61)
    snap2 = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms + HOUR_MS,
        registry_dir=reg_dir,
        state_dir=state_dir,
        eval_budget_seconds=2.0,
    )
    assert snap2.quarantined_models == 1
    tracker2 = json.loads((state_dir / "model_tracker.json").read_text(encoding="utf-8"))
    assert tracker2["models"]["hl_slow01"]["consecutive_runtime_errors"] == 2
    assert tracker2["models"]["hl_slow01"]["quarantined"] is True

    # Tick 3: bad is ALREADY runtime-quarantined on the same code SHA -> skipped (0s budget!) so good runs cleanly!
    calls.clear()
    _, _, candles, funding = _make_synthetic_live_inputs(hours=62)
    snap3 = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms + 2 * HOUR_MS,
        registry_dir=reg_dir,
        state_dir=state_dir,
        eval_budget_seconds=2.0,
    )
    assert calls == ["good"]
    assert snap3.quarantined_models == 1
    assert snap3.active_models == 1
    assert len(snap3.weights) >= 4


def test_tracker_realized_funding_interval_and_flat_entry_cost(tmp_path: Path) -> None:
    """Per-model tracker must sum realized funding inside (prev_ms, now_ms] and charge entry cost from flat."""
    reg_dir = tmp_path / "promoted_alphas"
    m1 = _write_model_bundle(
        reg_dir, public_id="hl_fund01", name="fund_accrual", direction="intraday_structure", source=CLV_8FEAT_STRATEGY
    )
    (reg_dir / "registry.json").write_text(
        json.dumps({"schema": "hl_promoted_alpha_registry_v1", "models": [m1]}),
        encoding="utf-8",
    )
    reg = pool.load_promoted_alpha_registry(reg_dir)
    entry = reg.models[0]

    # 1. Flat -> nonzero initial entry (prev_ms == 0) must charge unit-gross entry cost (5 bps -> equity 0.9995)
    t0 = 1_760_000_000_000 - (1_760_000_000_000 % HOUR_MS) + 600_000  # HH:10
    rec_init = pool._update_model_tracker_entry(
        {},
        entry=entry,
        new_weights={"ETH": 0.5, "SOL": -0.5},
        latest_prices={"ETH": 2000.0, "SOL": 100.0, "BTC": 60000.0},
        latest_rates={"ETH": 0.0, "SOL": 0.0},
        funding_by_coin={},
        now_ms=t0,
        policy=reg.policy,
        runtime_error=None,
    )
    assert rec_init["equity"] == pytest.approx(0.9995, abs=1e-6)
    assert rec_init["live_hours"] == 0.0

    # 2. Multi-hour holding gap across 3 distinct settlements: must sum ACTUAL interval settlements, not latest*3
    t1 = t0 + 3 * HOUR_MS
    base_hr = (t0 // HOUR_MS) * HOUR_MS
    funding_rows = {
        "ETH": [
            {"time": base_hr, "fundingRate": 0.0500},  # before prev_ms (must NOT be accrued)
            {"time": base_hr + HOUR_MS, "fundingRate": 0.0100},  # crossed #1
            {"time": base_hr + 2 * HOUR_MS, "fundingRate": 0.0200},  # crossed #2
            {"time": base_hr + 3 * HOUR_MS, "fundingRate": 0.0300},  # crossed #3
        ],
        "SOL": [
            {"time": base_hr + HOUR_MS, "fundingRate": 0.0},
            {"time": base_hr + 2 * HOUR_MS, "fundingRate": 0.0},
            {"time": base_hr + 3 * HOUR_MS, "fundingRate": 0.0},
        ],
    }
    # Flat prices and unchanged weights -> turnover == 0, price_pnl == 0; ETH long 0.5 pays -(0.5 * (0.01+0.02+0.03)) = -0.03
    rec_hold = pool._update_model_tracker_entry(
        rec_init,
        entry=entry,
        new_weights={"ETH": 0.5, "SOL": -0.5},
        latest_prices={"ETH": 2000.0, "SOL": 100.0, "BTC": 60000.0},
        latest_rates={"ETH": 0.0999, "SOL": 0.0},  # bogus fallback rate that would produce -0.14985 if used!
        funding_by_coin=funding_rows,
        now_ms=t1,
        policy=reg.policy,
        runtime_error=None,
    )
    expected_eq = 0.9995 * (1.0 - 0.03)
    assert rec_hold["equity"] == pytest.approx(expected_eq, abs=1e-5)

    # 3. Re-entry from flat after 1 hour must charge 5 bps cost AND record in ret_hist + live_hours
    rec_flat = {
        **rec_hold,
        "last_weights": {},
        "last_tick_ms": t1,
        "equity": 1.0,
        "hwm": 1.0,
        "ret_hist": [],
        "btc_hist": [],
        "dt_hist": [],
    }
    rec_reenter = pool._update_model_tracker_entry(
        rec_flat,
        entry=entry,
        new_weights={"ETH": 0.5, "SOL": -0.5},
        latest_prices={"ETH": 2000.0, "SOL": 100.0, "BTC": 60000.0},
        latest_rates={"ETH": 0.0, "SOL": 0.0},
        funding_by_coin={},
        now_ms=t1 + HOUR_MS,
        policy=reg.policy,
        runtime_error=None,
    )
    assert rec_reenter["equity"] == pytest.approx(0.9995, abs=1e-6)
    assert rec_reenter["ret_hist"] == [pytest.approx(-0.0005, abs=1e-6)]

    # 4. Consecutive flat -> flat hourly interval must record zero return, BTC return, and elapsed live_hours
    rec_flat_hold = pool._update_model_tracker_entry(
        {**rec_flat, "last_prices": {"BTC": 60000.0}, "live_hours": 10.0},
        entry=entry,
        new_weights={},
        latest_prices={"ETH": 2000.0, "SOL": 100.0, "BTC": 60600.0},
        latest_rates={"ETH": 0.0, "SOL": 0.0},
        funding_by_coin={},
        now_ms=t1 + HOUR_MS,
        policy=reg.policy,
        runtime_error=None,
    )
    assert rec_flat_hold["equity"] == pytest.approx(1.0, abs=1e-6)
    assert rec_flat_hold["live_hours"] == pytest.approx(11.0, abs=1e-3)
    assert rec_flat_hold["ret_hist"] == [pytest.approx(0.0, abs=1e-8)]
    assert rec_flat_hold["btc_hist"] == [pytest.approx(0.01, abs=1e-6)]
    assert rec_flat_hold["dt_hist"] == [pytest.approx(1.0, abs=1e-4)]

    # 5. Live-context fallback for dropped coin must read production `funding_hourly` key
    px_fb, rate_fb = pool._extract_latest_coin_mark(
        "PEPE",
        candles_by_coin={},
        funding_by_coin={},
        live_ctxs={"PEPE": {"mark_px": 0.012, "funding_hourly": 0.00025}},
        now_ms=t1,
    )
    assert px_fb == pytest.approx(0.012)
    assert rate_fb == pytest.approx(0.00025)


def test_promoted_alphas_view_immediately_supersedes_stale_empty_pool_summary(tmp_path: Path) -> None:
    """When a daily promotion deploys new models before the next :12 worker tick, API/overview/metrics must show them immediately."""
    reg_dir = tmp_path / "promoted_alphas"
    m1 = _write_model_bundle(
        reg_dir,
        public_id="hl_fresh1",
        name="fresh_promoted_v1",
        direction="funding_shock",
        source=CLV_8FEAT_STRATEGY,
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-09T21:18:10Z",
                "last_replenished_date_utc": "2026-12-09",
                "models": [m1],
            }
        ),
        encoding="utf-8",
    )

    # Simulate stale 0-model pool_summary.json written before the new promotion deploy
    pool_dir = tmp_path / "hl_promoted_alpha_pool_paper"
    pool_dir.mkdir(parents=True, exist_ok=True)
    (pool_dir / "state.json").write_text(json.dumps({"equity_usd": 50_000.0, "total_return_pct": 0.0}), encoding="utf-8")
    (pool_dir / "pool_summary.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": "2026-12-09T21:12:04Z",
                "registry_updated_at_utc": "2026-12-09T00:00:00Z",
                "last_replenished_date_utc": None,
                "total_models": 0,
                "active_models": 0,
                "quarantined_models": 0,
                "retired_models": 0,
                "tier_counts": {"shadow": 0, "sandbox": 0, "core": 0},
                "models": [],
            }
        ),
        encoding="utf-8",
    )

    view = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert view["source"] == "registry_synced_pending_tick"
    assert view["total_models"] == 1
    # Newly registered model has not been evaluated by a worker tick yet -> live active_models stays 0
    assert view["active_models"] == 0
    assert view["tier_counts"] == {"shadow": 1, "sandbox": 0, "core": 0}
    assert view["last_replenished_date_utc"] == "2026-12-09"
    assert view["sleeve_equity_usd"] == pytest.approx(50_000.0)
    assert [m["public_id"] for m in view["models"]] == ["hl_fresh1"]

    # Adding a second model while first already has live signal preserves active_models=1 (not 2)
    m2 = _write_model_bundle(
        reg_dir,
        public_id="hl_fresh2",
        name="fresh_promoted_v2",
        direction="funding_shock",
        source=CLV_8FEAT_STRATEGY,
    )
    (pool_dir / "pool_summary.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": "2026-12-09T21:19:00Z",
                "registry_updated_at_utc": "2026-12-09T21:18:10Z",
                "total_models": 1,
                "active_models": 1,
                "internal_netting_pct": 18.5,
                "models": [
                    {
                        "public_id": "hl_fresh1",
                        "code_sha256": m1["code_sha256"][:12],
                        "proof_hash": _proof(reg_dir, m1["public_id"]),
                        "quarantined": False,
                        "active_signal": True,
                        "ensemble_share": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-09T21:25:00Z",
                "last_replenished_date_utc": "2026-12-09",
                "models": [m1, m2],
            }
        ),
        encoding="utf-8",
    )
    view_partial = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert view_partial["source"] == "registry_synced_pending_tick"
    assert view_partial["total_models"] == 2
    assert view_partial["active_models"] == 1
    assert view_partial["internal_netting_pct"] == pytest.approx(18.5)

    # Retirement in a newer registry must override prior quarantine & zero out active/netting fields
    (pool_dir / "pool_summary.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": "2026-12-09T22:12:04Z",
                "registry_updated_at_utc": "2026-12-09T21:18:10+00:00",
                "total_models": 1,
                "active_models": 0,
                "quarantined_models": 1,
                "internal_netting_pct": 25.0,
                "models": [
                    {
                        "public_id": "hl_fresh1",
                        "code_sha256": m1["code_sha256"][:12],
                        "proof_hash": _proof(reg_dir, m1["public_id"]),
                        "quarantined": True,
                        "quarantine_reason": "dd",
                        "active_signal": True,
                        "ensemble_share": 0.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m1_retired = {**m1, "status": "retired"}
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-10T06:15:00Z",
                "last_replenished_date_utc": "2026-12-10",
                "models": [m1_retired],
            }
        ),
        encoding="utf-8",
    )
    view_retired = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert view_retired["source"] == "registry_synced_pending_tick"
    assert view_retired["retired_models"] == 1
    assert view_retired["quarantined_models"] == 0
    assert view_retired["active_models"] == 0
    assert view_retired["internal_netting_pct"] == 0.0
    assert view_retired["models"][0]["status"] == "retired"
    assert view_retired["models"][0]["quarantined"] is False
    assert view_retired["models"][0]["active_signal"] is False
    assert view_retired["models"][0]["ensemble_share"] == 0.0

    # Emptying the registry with a newer updated_at_utc must supersede stale populated summary
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-11T06:15:00Z",
                "last_replenished_date_utc": "2026-12-11",
                "models": [],
            }
        ),
        encoding="utf-8",
    )
    view_empty = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert view_empty["source"] == "registry_synced_pending_tick"
    assert view_empty["total_models"] == 0
    assert view_empty["models"] == []
    assert view_empty["internal_netting_pct"] == 0.0
    assert view_empty["graduation"]["stage"] == "shadow"
    assert view_empty["graduation"]["cap_weight"] == 0.0


def test_per_model_tier_ladder_shadow_to_sandbox_7d_to_core_14d_fail_closed() -> None:
    """Per-model live tracker promotes shadow -> sandbox at 168h+ (t >= 1) and -> core at 336h+
    (Bonferroni t over 25 models), failing closed on weak metrics."""
    pol = pool.PromotedAlphaPolicy()
    assert pol.live_promote_sandbox_min_hours == 168
    assert pol.live_promote_core_min_hours == 336
    assert pool.core_tstat_threshold(pol) == pytest.approx(2.878, abs=1e-3)
    entry = pool.PromotedAlphaEntry(
        public_id="hl_grad01",
        name="grad_model_v1",
        direction="funding_shock",
        venue_mode="hl_single_venue",
        tier="shadow",
        status="active",
        code_sha256="a" * 64,
        promoted_at_utc="2026-12-09T00:00:00Z",
        stage_verified="forward_1d_passed",
        source=CLV_8FEAT_STRATEGY,
    )
    rng = np.random.default_rng(123)
    base_ms = 1_796_800_000_000
    base_weights = {"BTC": 0.5, "ETH": -0.5}

    def _run_hours(n_hours: int, *, drift: float, flat_btc: bool = False) -> dict[str, Any]:
        rec: dict[str, Any] = {}
        px_btc = 100.0
        px_eth = 100.0
        for h in range(n_hours + 1):
            ts = base_ms + h * 3_600_000
            if h > 0:
                btc_step = 0.0 if flat_btc else float(rng.normal(0.0, 0.004))
                # Strategy is long BTC / short ETH; add positive alpha drift independent of BTC
                eth_step = btc_step - (drift + float(rng.normal(0.0, 0.0012)))
                px_btc *= 1.0 + btc_step
                px_eth *= 1.0 + eth_step
            rec = pool._update_model_tracker_entry(
                rec,
                entry=entry,
                new_weights=base_weights,
                latest_prices={"BTC": px_btc, "ETH": px_eth},
                latest_rates={"BTC": 0.0, "ETH": 0.0},
                funding_by_coin={c: [{"time": ts // 3_600_000 * 3_600_000, "fundingRate": 0}] for c in base_weights},
                now_ms=ts,
                policy=pol,
                runtime_error=None,
            )
        return rec

    # 1. At 50h (< 168h): a strong record is still shadow (the old 48h gate promoted here)
    r50 = _run_hours(50, drift=0.0012)
    assert r50["live_tstat"] is not None and r50["live_tstat"] > 1.0
    assert r50["effective_tier"] == "shadow"

    # 2. At 170h with flat BTC (live_btc_corr is None): fail closed -> stays shadow
    r170_flat_btc = _run_hours(170, drift=0.0012, flat_btc=True)
    assert r170_flat_btc["live_btc_corr"] is None
    assert r170_flat_btc["effective_tier"] == "shadow"

    # 3. At 170h with positive drift, finite low BTC corr, low DD -> promotes to sandbox
    r170_ok = _run_hours(170, drift=0.0012)
    assert r170_ok["quarantined"] is False
    assert r170_ok["live_tstat"] >= 1.0
    assert r170_ok["live_btc_corr"] is not None and abs(r170_ok["live_btc_corr"]) <= 0.20
    assert r170_ok["effective_tier"] == "sandbox"

    # 4. At 340h with strong positive drift -> promotes to core
    r340_ok = _run_hours(340, drift=0.0012)
    assert r340_ok["quarantined"] is False
    assert r340_ok["live_tstat"] >= pool.core_tstat_threshold(pol)
    assert r340_ok["live_btc_corr"] is not None and abs(r340_ok["live_btc_corr"]) <= 0.15
    assert r340_ok["effective_tier"] == "core"

    # 5. Sparse outage ticks (3 ticks spaced 24h apart -> live_hours=48h, obs=2) must NOT promote
    rec_sparse: dict[str, Any] = {}
    for idx in range(3):
        rec_sparse = pool._update_model_tracker_entry(
            rec_sparse,
            entry=entry,
            new_weights=base_weights,
            latest_prices={"BTC": 100.0 + idx * 1.0, "ETH": 100.0 - idx * 0.5},
            latest_rates={"BTC": 0.0, "ETH": 0.0},
            now_ms=base_ms + idx * 24 * 3_600_000,
            policy=pol,
            runtime_error=None,
        )
    assert rec_sparse["effective_tier"] == "shadow"


def test_promoted_pool_graduation_yaml_and_autopilot_config_defaults() -> None:
    """autopilot.yaml declares promoted_alpha_pool_graduation defaults and AutopilotConfig loads them."""
    from hl_quant import hl_autopilot as ap

    pol = pool.load_promoted_pool_graduation_policy()
    assert pol.sandbox_weight_cap == pytest.approx(0.06)
    assert pol.core_weight_cap == pytest.approx(0.15)
    assert pol.sandbox_min_hours == pytest.approx(168.0)
    assert pol.core_min_hours == pytest.approx(336.0)
    assert pol.sandbox_min_tstat == pytest.approx(1.5)
    assert pol.core_min_tstat == pytest.approx(2.0)
    assert pol.min_active_models == 3
    assert pol.sandbox_min_models == 2
    assert pol.core_min_models == 3

    cfg = ap.AutopilotConfig()
    assert cfg.promoted_pool_sandbox_weight_cap == pytest.approx(0.06)
    assert cfg.promoted_pool_core_weight_cap == pytest.approx(0.15)
    assert cfg.promoted_pool_sandbox_min_hours == pytest.approx(168.0)
    assert cfg.promoted_pool_core_min_hours == pytest.approx(336.0)
    assert cfg.promoted_pool_sandbox_min_tstat == pytest.approx(1.5)
    assert cfg.promoted_pool_core_min_tstat == pytest.approx(2.0)
    assert "promoted_alpha_pool_paper" in ap.XS_MOMENTUM_CLUSTER_SLEEVES


def test_autopilot_tiered_graduation_shadow_zero_sandbox_6pct_core_15pct_and_fail_closed() -> None:
    """Autopilot keeps Shadow at 0%, unlocks <=6% in Sandbox (48h+), <=15% in Core (168h+), and fails closed."""
    from hl_quant import hl_autopilot as ap

    rng = np.random.default_rng(77)

    def _steady_rets(n: int, mean: float = 0.0005, sd: float = 0.0012) -> tuple[list[float], list[float]]:
        r = (mean + rng.normal(0.0, sd, size=n)).tolist()
        return r, [1.0] * n

    def _pool_summary(tiers: list[str], *, integrity_errors: list[str] | None = None) -> dict[str, Any]:
        return {
            "active_models": len(tiers),
            "quarantined_models": 0,
            "integrity_errors": list(integrity_errors or []),
            "models": [
                {
                    "public_id": f"hl_m{i}",
                    "effective_tier": tier,
                    "status": "active",
                    "quarantined": False,
                    "active_signal": True,
                }
                for i, tier in enumerate(tiers)
            ],
        }

    sp_rets, sp_dts = _steady_rets(180, mean=0.00012, sd=0.0003)
    sa_rets, sa_dts = _steady_rets(180, mean=0.00025, sd=0.0008)
    base_sleeves: dict[str, dict[str, Any]] = {
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 4,
            "deployed_frac": 0.80,
            "apr_pct": 10.0,
            "returns": sp_rets,
            "returns_dt_hours": sp_dts,
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 103_000.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 3,
            "deployed_frac": 0.70,
            "returns": sa_rets,
            "returns_dt_hours": sa_dts,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 10.0},
    }

    # 1. Shadow (< 48h or all models still shadow) -> strictly 0% even with enforce_readiness_caps=False
    r20, dt20 = _steady_rets(20, mean=0.0008, sd=0.0010)
    pap_shadow = {
        "active": True,
        "equity_usd": 50_600.0,
        "starting_capital_usd": 50_000.0,
        "positions_count": 8,
        "deployed_frac": 0.55,
        "net_btc_beta": 0.04,
        "trailing_dd_pct": 0.4,
        "returns": r20,
        "returns_dt_hours": dt20,
        "pool_summary": _pool_summary(["shadow", "shadow", "shadow", "shadow"]),
    }
    cfg_no_rd = ap.AutopilotConfig(enforce_readiness_caps=False, use_ledoit_wolf_shrinkage=True)
    w_shadow = ap.compute_autopilot_target_weights(
        {**base_sleeves, "promoted_alpha_pool_paper": pap_shadow}, cta_active=False, cfg=cfg_no_rd
    )
    assert w_shadow["promoted_alpha_pool_paper"] == 0.0

    # 2. Sandbox (7d+, 2 sandbox + 2 shadow active models, positive equity, t>=1.5, DD<4%, |beta|<=0.20)
    r56, dt56 = _steady_rets(180, mean=0.0008, sd=0.0010)
    pap_sandbox = {
        "active": True,
        "equity_usd": 51_400.0,
        "starting_capital_usd": 50_000.0,
        "positions_count": 8,
        "deployed_frac": 0.55,
        "net_btc_beta": 0.05,
        "trailing_dd_pct": 0.8,
        "readiness_tier": "observation",  # generic <7d analytics tier must NOT zero out graduated Sandbox!
        "readiness_cap_weight": 0.0,
        "returns": r56,
        "returns_dt_hours": dt56,
        "pool_summary": _pool_summary(["sandbox", "sandbox", "shadow", "shadow"]),
    }
    cfg_rd = ap.AutopilotConfig(enforce_readiness_caps=True, use_ledoit_wolf_shrinkage=True)
    w_sandbox = ap.compute_autopilot_target_weights(
        {**base_sleeves, "promoted_alpha_pool_paper": pap_sandbox}, cta_active=False, cfg=cfg_rd
    )
    assert 0.01 <= w_sandbox["promoted_alpha_pool_paper"] <= 0.06 + 1e-6

    # 3. Fail-closed checks on Sandbox: underwater equity, missing BTC beta, high DD, or integrity error -> 0%
    for bad_override in (
        {"equity_usd": 49_950.0},
        {"net_btc_beta": None},
        {"net_btc_beta": 0.35},
        {"trailing_dd_pct": 4.2},
        {"trailing_dd_pct": float("nan")},
        {"pool_summary": _pool_summary(["sandbox", "sandbox", "shadow"], integrity_errors=["sha_mismatch:hl_m0"])},
        {"pool_summary": _pool_summary(["sandbox", "shadow", "shadow"])},  # only 1 sandbox model (< 2)
    ):
        w_bad = ap.compute_autopilot_target_weights(
            {**base_sleeves, "promoted_alpha_pool_paper": {**pap_sandbox, **bad_override}},
            cta_active=False,
            cfg=cfg_no_rd,
        )
        assert w_bad["promoted_alpha_pool_paper"] == 0.0, f"Expected 0.0 for {bad_override}, got {w_bad['promoted_alpha_pool_paper']}"

    # 4. Core (14d+, 3 core models, t>=2, DD<3.5%, |beta|<=0.15) -> unlocks up to 15% (> 6% Sandbox cap!)
    r180, dt180 = _steady_rets(360, mean=0.0010, sd=0.0010)
    pap_core = {
        "active": True,
        "equity_usd": 55_500.0,
        "starting_capital_usd": 50_000.0,
        "positions_count": 10,
        "deployed_frac": 0.60,
        "net_btc_beta": 0.03,
        "trailing_dd_pct": 0.6,
        "returns": r180,
        "returns_dt_hours": dt180,
        "pool_summary": _pool_summary(["core", "core", "core", "sandbox"]),
    }
    w_core = ap.compute_autopilot_target_weights(
        {**base_sleeves, "promoted_alpha_pool_paper": pap_core}, cta_active=False, cfg=cfg_no_rd
    )
    assert 0.06 < w_core["promoted_alpha_pool_paper"] <= 0.15 + 1e-6

    # 5. Respects max_xs_cluster_weight when combined with other XS sleeves
    cfg_cluster = ap.AutopilotConfig(
        enforce_readiness_caps=False,
        use_ledoit_wolf_shrinkage=True,
        max_xs_cluster_weight=0.10,
    )
    w_cluster = ap.compute_autopilot_target_weights(
        {**base_sleeves, "promoted_alpha_pool_paper": pap_core}, cta_active=False, cfg=cfg_cluster
    )
    assert sum(w_cluster[k] for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES) <= 0.10 + 1e-6


def test_autopilot_tick_graduation_demotion_scoped_remediation_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end Autopilot tick allocates graduated pool, demotes immediately on breach inside cooldown, and emits metrics."""
    from hl_quant import hl_autopilot as ap

    rng = np.random.default_rng(99)
    n_ticks = 360  # past the 14-day Core minimum
    now = int(pool.time.time() * 1000)
    base_ms = now - (n_ticks + 1) * HOUR_MS
    reg_dir = tmp_path / "registry"
    # Synthetic graduation must see its own four models even inside a promotion job.
    monkeypatch.setenv("HL_PROMOTED_ALPHAS_DIR", str(reg_dir))
    registry_rows = [
        _write_model_bundle(
            reg_dir, public_id=f"hl_core_{i}", name=f"core_alpha_{i}", direction="funding_shock",
            source=CLV_8FEAT_STRATEGY + f"\n# {i}", stage_verified="forward_7d_passed",
        )
        for i in range(4)
    ]
    (reg_dir / "registry.json").write_text(json.dumps({"models": registry_rows}))

    # Seed spot_perp_paper + promoted_alpha_pool_paper on disk
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    sp_eqs = [100_000.0]
    for _ in range(n_ticks):
        sp_eqs.append(sp_eqs[-1] * (1.0 + 0.0001 + float(rng.normal(0.0, 0.0002))))
    pd.DataFrame(
        [{"tick_ms": base_ms + i * 3_600_000, "equity_usd": e} for i, e in enumerate(sp_eqs)]
    ).to_parquet(sp_dir / "ticks.parquet", index=False)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": sp_eqs[-1],
                "positions": {"BTC": {"notional_usd": 20_000.0}},
                "hlp_reserve_usd": 0.0,
            }
        ),
        encoding="utf-8",
    )

    pap_dir = tmp_path / "hl_promoted_alpha_pool_paper"
    pap_dir.mkdir(parents=True)
    pap_eqs = [50_000.0]
    for _ in range(n_ticks):
        pap_eqs.append(pap_eqs[-1] * (1.0 + 0.0009 + float(rng.normal(0.0, 0.0008))))
    pd.DataFrame(
        [{"tick_ms": base_ms + i * 3_600_000, "equity_usd": e} for i, e in enumerate(pap_eqs)]
    ).to_parquet(pap_dir / "ticks.parquet", index=False)
    (pap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": pap_eqs[-1],
                "total_return_pct": round((pap_eqs[-1] / 50_000.0 - 1.0) * 100.0, 4),
                "margin_locked_usd": 28_000.0,
                "gross_notional_usd": 75_000.0,
                "gross_leverage": 1.5,
                "net_btc_beta": 0.02,
                "positions": {"BTC": {"notional_usd": 10_000.0}, "ETH": {"notional_usd": -10_000.0}},
            }
        ),
        encoding="utf-8",
    )
    core_models = [
        {
            "public_id": f"hl_core_{i}",
            "code_sha256": registry_rows[i]["code_sha256"][:12],
            "proof_hash": _proof(reg_dir, registry_rows[i]["public_id"]),
            "name": f"core_alpha_{i}",
            "direction": "funding_shock",
            "registry_tier": "shadow",
            "effective_tier": "core",
            "stage_verified": "forward_7d_passed",
            "status": "active",
            "quarantined": False,
            "active_signal": True,
            "ensemble_share": 0.25,
            "live_hours": 180.0,
        }
        for i in range(4)
    ]
    (pap_dir / "pool_summary.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": pool._fmt_iso_utc(now - HOUR_MS),
                "last_replenished_date_utc": "2026-12-09",
                "total_models": 4,
                "active_models": 4,
                "quarantined_models": 0,
                "retired_models": 0,
                "tier_counts": {"shadow": 0, "sandbox": 0, "core": 4},
                "internal_netting_pct": 48.0,
                "models": core_models,
            }
        ),
        encoding="utf-8",
    )

    ap_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        enforce_readiness_caps=False,
        enable_scoped_cap_remediation=True,
        min_rebalance_interval_hours=72.0,
        use_ledoit_wolf_shrinkage=True,
        max_directional_weight=0.0,
    )
    t1_ms = base_ms + (n_ticks + 1) * 3_600_000
    res1 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t1_ms,
        daily_closes={},
    )
    st1 = res1["state"]
    w1 = st1["actual_weights"].get("promoted_alpha_pool_paper", 0.0)
    assert 0.06 < w1 <= 0.15 + 1e-4
    grad1 = st1["risk_telemetry"]["promoted_alpha_pool_graduation"]
    assert grad1["stage"] == "core"
    assert grad1["cap_weight_pct"] == pytest.approx(15.0)

    # Check API + Prometheus metrics reflect Core graduation (stage=2, cap=15%)
    app = create_app(data_root=tmp_path)
    client = TestClient(app)
    api_resp = client.get("/api/v1/promoted-alphas")
    assert api_resp.status_code == 200
    api_body = api_resp.json()
    assert api_body["graduation"]["stage"] == "core"
    assert api_body["graduation"]["cap_weight_pct"] == pytest.approx(15.0)
    assert api_body["graduation"]["autopilot_actual_weight_pct"] == pytest.approx(round(w1 * 100.0, 2), abs=0.05)

    metrics_txt = client.get("/metrics").text
    assert "hl_promoted_alpha_pool_graduation_stage 2" in metrics_txt
    assert "hl_promoted_alpha_pool_autopilot_cap_pct 15" in metrics_txt

    # Now simulate degradation 2h later (well inside 72h rebalance cooldown): models quarantined -> Shadow (0%)
    quar_models = [{**m, "quarantined": True, "active_signal": False, "status": "quarantined"} for m in core_models]
    (pap_dir / "pool_summary.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": pool._fmt_iso_utc(now),
                "last_replenished_date_utc": "2026-12-09",
                "total_models": 4,
                "active_models": 0,
                "quarantined_models": 4,
                "retired_models": 0,
                "tier_counts": {"shadow": 0, "sandbox": 0, "core": 0},
                "internal_netting_pct": 0.0,
                "models": quar_models,
            }
        ),
        encoding="utf-8",
    )
    res2 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t1_ms + 2 * 3_600_000,
        daily_closes={},
    )
    st2 = res2["state"]
    assert st2["actual_weights"].get("promoted_alpha_pool_paper", 0.0) == pytest.approx(0.0, abs=1e-4)
    assert st2["risk_telemetry"]["promoted_alpha_pool_graduation"]["stage"] == "shadow"
    assert st2["risk_telemetry"]["promoted_alpha_pool_graduation"]["cap_weight_pct"] == pytest.approx(0.0)
    metrics_txt_after = client.get("/metrics").text
    assert "hl_promoted_alpha_pool_graduation_stage 0" in metrics_txt_after
    assert "hl_promoted_alpha_pool_autopilot_cap_pct 0" in metrics_txt_after


def test_shadow_models_isolated_from_capital_when_graduated_and_telemetry_return_fallback(tmp_path: Path) -> None:
    """Graduated sandbox/core models take 100% of ensemble weight while shadow newcomers stay isolated at 0% share."""
    reg_dir = tmp_path / "promoted_alphas"
    g1 = _write_model_bundle(
        reg_dir,
        public_id="hl_grad_a",
        name="grad_a",
        direction="intraday_structure",
        source=CLV_8FEAT_STRATEGY,
        tier="sandbox",
        stage_verified="forward_7d_passed",
    )
    g2 = _write_model_bundle(
        reg_dir,
        public_id="hl_grad_b",
        name="grad_b",
        direction="basis_microstructure",
        source=PREMIUM_8FEAT_STRATEGY,
        tier="core",
        stage_verified="forward_14d_passed",
    )
    sh = _write_model_bundle(
        reg_dir,
        public_id="hl_new_sh",
        name="fresh_shadow_newcomer",
        direction="funding_shock",
        source=CLV_8FEAT_STRATEGY,
        tier="core",  # Even if registry claims core, 0h live must NOT bypass 48h live proof!
        stage_verified="forward_1d_passed",
    )
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-10T10:00:00Z",
                "last_replenished_date_utc": "2026-12-10",
                "models": [g1, g2, sh],
            }
        ),
        encoding="utf-8",
    )

    now_ms, live_ctxs, candles, funding = _make_synthetic_live_inputs(hours=120)
    state_dir = tmp_path / "hl_promoted_alpha_pool_paper"
    state_dir.mkdir(parents=True, exist_ok=True)

    for rows in funding.values():
        rows.append({"time": now_ms // HOUR_MS * HOUR_MS, "fundingRate": 0.0})
    # Seed g1 and g2 with 56h of clean profitable live history (earning live sandbox tier);
    # seed sh with an outdated code_sha256 to prove code changes reset live history back to 0h shadow!
    rng = np.random.default_rng(515)
    btc_hist = rng.normal(0.0, 0.004, size=180).tolist()
    ret_hist = (0.0012 + rng.normal(0.0, 0.0010, size=180)).tolist()
    dt_hist = [1.0] * 180
    prev_ts = now_ms - HOUR_MS
    prev_px = {c: float(candles[c][-2]["c"]) for c in candles}
    (state_dir / "model_tracker.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_tracker_v1",
                "models": {
                    "hl_grad_a": {
                        "code_sha256": g1["code_sha256"],
                        "proof_hash": _proof(reg_dir, g1["public_id"]),
                        "equity": 1.06,
                        "hwm": 1.06,
                        "live_hours": 180.0,
                        "live_max_dd_pct": -0.4,
                        "last_tick_ms": prev_ts,
                        "last_weights": {"BTC": 0.5, "ETH": -0.5},
                        "last_prices": prev_px,
                        "ret_hist": ret_hist,
                        "btc_hist": btc_hist,
                        "dt_hist": dt_hist,
                    },
                    "hl_grad_b": {
                        "code_sha256": g2["code_sha256"],
                        "proof_hash": _proof(reg_dir, g2["public_id"]),
                        "equity": 1.07,
                        "hwm": 1.07,
                        "live_hours": 180.0,
                        "live_max_dd_pct": -0.5,
                        "last_tick_ms": prev_ts,
                        "last_weights": {"SOL": 0.5, "ARB": -0.5},
                        "last_prices": prev_px,
                        "ret_hist": ret_hist,
                        "btc_hist": btc_hist,
                        "dt_hist": dt_hist,
                    },
                    "hl_new_sh": {
                        "code_sha256": "f" * 64,  # stale hash -> must reset live proof on code change!
                        "equity": 1.15,
                        "hwm": 1.15,
                        "live_hours": 200.0,
                        "live_max_dd_pct": -0.3,
                        "last_tick_ms": prev_ts,
                        "last_weights": {"BTC": 0.5, "ETH": -0.5},
                        "last_prices": prev_px,
                        "ret_hist": ret_hist,
                        "btc_hist": btc_hist,
                        "dt_hist": dt_hist,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    snap = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        registry_dir=reg_dir,
        state_dir=state_dir,
        live_ctxs=live_ctxs,
    )
    assert snap.shadow_isolated_from_capital is True
    assert snap.active_models == 3
    assert snap.capital_eligible_models == 2
    by_id = {m["public_id"]: m for m in snap.model_summaries}
    assert by_id["hl_grad_a"]["effective_tier"] == "sandbox"
    assert by_id["hl_grad_b"]["effective_tier"] == "sandbox"
    assert by_id["hl_new_sh"]["effective_tier"] == "shadow"
    assert by_id["hl_new_sh"]["live_hours"] == 0.0
    assert by_id["hl_new_sh"]["active_signal"] is True
    # Shadow newcomer receives 0% of capital ensemble while graduated models split 100%
    assert by_id["hl_new_sh"]["ensemble_share"] == 0.0
    assert by_id["hl_grad_a"]["ensemble_share"] > 0.0
    assert by_id["hl_grad_b"]["ensemble_share"] > 0.0
    assert by_id["hl_grad_a"]["ensemble_share"] + by_id["hl_grad_b"]["ensemble_share"] == pytest.approx(1.0, abs=1e-3)

    # Also verify build_promoted_alphas_view computes sleeve_total_return_pct when state.json omits total_return_pct
    (state_dir / "state.json").write_text(
        json.dumps({"starting_capital_usd": 50_000.0, "equity_usd": 49_657.1738}),
        encoding="utf-8",
    )
    view = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert view["sleeve_total_return_pct"] == pytest.approx(-0.6857, abs=1e-3)
    assert view["shadow_isolated_from_capital"] is True
    assert view["capital_eligible_models"] == 2



def test_pool_checks_are_authoritative_and_fail_closed() -> None:
    def check(n: int = 4, limit: float = 0.25, **changes: Any) -> dict[str, Any]:
        doc = {
            "policy": {"max_single_model_share": limit},
            "models": [
                {"active_signal": True, "effective_tier": "sandbox", "ensemble_share": round(1 / n, 4)}
                for _ in range(n)
            ],
        }
        state = dict(
            equity_usd=50_100, starting_capital_usd=50_000, net_btc_beta=0.1, positions_count=10,
            sleeve_obs_count=200, sleeve_live_hours=200, sleeve_sharpe=12.0, trailing_dd_pct=1.0,
        )
        return pool.evaluate_promoted_pool_graduation(doc, {**state, **changes})

    assert check()["stage"] == "sandbox"
    assert check(6, 1 / 6)["stage"] == "sandbox"  # Legacy 0.1667 persisted for every share.
    assert check(6, 0.1666)["stage"] == "shadow"  # One serialized increment above the cap.
    assert check(4, 0.2499)["stage"] == "shadow"
    for gate, result in [
        ("concentration", check(1)),
        ("equity", check(epoch_start_equity_usd=50_200)),
        ("clean_obs", check(sleeve_obs_count=None)),
        ("btc_beta", check(net_btc_beta=None)),
        ("positions", check(positions_count=0)),
        ("drawdown", check(trailing_dd_pct=4.0)),
        ("drawdown", check(trailing_dd_pct=None)),
        ("live_hours", check(sleeve_live_hours=80, sleeve_obs_count=80)),  # the old 48h gate passed this
        ("evidence", check(sleeve_sharpe=1.5)),  # t = 0.23 after 200h
    ]:
        assert result["stage"] == "shadow"
        assert result["cap_weight"] == 0
        checks = result["gate_results"]
        assert not checks[gate]
        assert result["progress_pct"] == round(100 * sum(checks.values()) / len(checks), 1) < 99


def test_market_gap_keeps_prior_tracker_and_blocks_reused_proof(tmp_path: Path) -> None:
    reg_dir = tmp_path / "reg"
    model = _write_model_bundle(
        reg_dir, public_id="hl_test", name="test", direction="funding_shock", source=CLV_8FEAT_STRATEGY, tier="core"
    )
    retired = _write_model_bundle(
        reg_dir, public_id="hl_old", name="old", direction="funding_shock",
        source=PREMIUM_8FEAT_STRATEGY, status="retired",
    )
    model["metrics"]["fwd_1d_return"] = -0.0125
    (reg_dir / "registry.json").write_text(json.dumps({"models": [model, retired]}))
    state = tmp_path / "hl_promoted_alpha_pool_paper"
    state.mkdir()
    now, _, c, f = _make_synthetic_live_inputs(hours=60)
    previous = {"code_sha256": model["code_sha256"], "last_weights": {"BTC": 0.2}, "live_hours": 15.0}
    path = state / "model_tracker.json"
    path.write_text(json.dumps({"models": {"hl_test": previous}}))
    snap = pool.evaluate_promoted_alpha_pool_snapshot(
        c, f, eligible_coins=list(c)[:6], now_ms=now, registry_dir=reg_dir, state_dir=state, min_assets=8,
    )
    assert snap.weights == {}
    assert snap.model_summaries[0]["deferred_reason"] == "market"
    assert snap.model_summaries[0]["effective_tier"] == "shadow"
    assert json.loads(path.read_text())["models"]["hl_test"] == previous
    view = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert len(view["models"]) == view["total_models"] == 2
    assert view["models"][-1]["status"] == "retired"
    assert view["models"][-1]["forward_1d_return_pct"] is None
    assert view["models"][0]["forward_1d_return_pct"] == -1.25
    assert "evaluation_incomplete" in view["integrity_errors"]
    assert "pool_ticks_stale" in view["integrity_errors"]
    assert not view["graduation"]["gate_results"]["integrity"]
    stale = pool.evaluate_promoted_alpha_pool_snapshot(
        c, f, eligible_coins=list(c), now_ms=now + HOUR_MS, registry_dir=reg_dir, state_dir=state,
    )
    assert stale.model_summaries[0]["deferred_reason"] == "market"
    assert json.loads(path.read_text())["models"]["hl_test"] == previous
    # Replacing the source without moving the timestamp must not inherit the previous live proof.
    model = _write_model_bundle(
        reg_dir, public_id="hl_test", name="test", direction="funding_shock", source=CLV_8FEAT_STRATEGY + "\n# v2"
    )
    (reg_dir / "registry.json").write_text(json.dumps({"models": [model, retired]}))
    pending = pool.build_promoted_alphas_view(tmp_path, registry_dir=reg_dir)
    assert "registry_pending_tick" in pending["integrity_errors"]
    assert pending["models"][0]["live_hours"] == 0.0


def test_parallel_sandbox_preserves_order_and_limits_fanout(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    now, _, c, f = _make_synthetic_live_inputs(hours=60)
    market = pool.build_live_8feat_wide_market(c, f, eligible_coins=list(c), now_ms=now)
    assert market is not None
    entries = [m for m in pool.load_promoted_alpha_registry().models if m.status == "active"][:4]
    barrier = threading.Barrier(2, timeout=3)
    threads = set()

    def run(source: str, market: Any, **kwargs: Any) -> Any:
        threads.add(threading.get_ident())
        barrier.wait()
        df = market.hl_close.copy()
        df.iloc[-1, :] = 0
        idx = next(i for i, entry in enumerate(entries) if entry.source == source)
        df.iloc[-1, idx] = 1
        return df, "hl_single_venue"

    monkeypatch.setattr(ss, "run_strategy_on_wide_market", run)
    results = list(pool.evaluate_signals(
        entries, market, {coin: 1.0 for coin in c}, min_assets=8, timeout=10, budget=60,
    ))
    assert len(threads) == 2
    assert [max(r.weights, key=r.weights.__getitem__) for r in results] == list(market.coins[:4])
    assert all(abs(sum(r.weights.values())) < 1e-9 for r in results)


def test_pool_epoch_equity_is_shared_and_cannot_be_cleared(tmp_path: Path) -> None:
    from hl_quant.autopilot.caps import _evaluate_promoted_pool_for_autopilot
    from hl_quant.autopilot.config import AutopilotConfig

    (tmp_path / "state.json").write_text(json.dumps({"config_hash": "current"}))
    path = tmp_path / "ticks.parquet"
    pd.DataFrame({
        "tick_ms": np.arange(11) * HOUR_MS,
        "config_hash": ["old"] * 6 + ["current"] * 5,
        "equity_usd": [50_000] * 6 + [52_000, 52_100, 51_500, 51_600, 51_000],
    }).to_parquet(path)
    metrics = pool._read_sleeve_tick_metrics(path)
    assert metrics["epoch_start_equity_usd"] == 52_000
    metrics.update(clean_live_hours=360, obs_count=360, sharpe=12.0)
    summary = {
        "models": [{"active_signal": True, "effective_tier": "core"} for _ in range(4)],
        "graduation": {"epoch_start_equity_usd": None},
    }
    state = {"starting_capital_usd": 50_000, "equity_usd": 51_000, "net_btc_beta": 0.0, "positions_count": 6}
    decision = pool.evaluate_promoted_pool_graduation(summary, state, tick_metrics=metrics)
    assert decision["blocking_reasons"] == ["equity_not_above_epoch_start"]
    info = {**state, "pool_summary": summary, "pool_tick_metrics": metrics, "epoch_start_equity_usd": 52_000}
    metrics["epoch_start_equity_usd"] = None
    result = _evaluate_promoted_pool_for_autopilot(info, AutopilotConfig())
    assert result["stage"] == "shadow"
    assert result["blocking_reasons"] == ["equity_not_above_epoch_start"]
    info.update(equity_usd=53_000, pool_state_evidence={"net_btc_beta": None})
    assert "btc_beta_unavailable" in _evaluate_promoted_pool_for_autopilot(info, AutopilotConfig())["blocking_reasons"]


@pytest.mark.parametrize("quarantine", [True, False])
def test_pool_data_gap_cannot_suppress_quarantine_exit(tmp_path: Path, quarantine: bool) -> None:
    from hl_quant.hl_xsec_alpha_paper import compute_xsec_target_weights

    reg_dir = tmp_path / "reg"
    active = _write_model_bundle(
        reg_dir, public_id="hl_active", name="active", direction="funding_shock", source=CLV_8FEAT_STRATEGY,
    )
    models = [active]
    if quarantine:
        models.append(_write_model_bundle(
            reg_dir, public_id="hl_bad", name="bad", direction="funding_shock",
            source=PREMIUM_8FEAT_STRATEGY, status="quarantined",
        ))
    (reg_dir / "registry.json").write_text(json.dumps({"models": models}))
    now, ctx, c, f = _make_synthetic_live_inputs(hours=240)
    weights, meta = compute_xsec_target_weights(
        live_ctxs=ctx, candles_by_coin=c, funding_by_coin=f, now_ms=now + HOUR_MS,
        cfg=pap.default_promoted_alpha_pool_config(registry_dir=str(reg_dir)),
        prev_weights={"ETH": 0.5, "SOL": -0.5}, state_dir=tmp_path / "state",
    )
    assert not weights
    assert meta["intentional_flatten"] is quarantine
    assert meta["promoted_pool_quarantined_models"] == int(quarantine)


def test_tracker_keeps_raw_tail_and_restarts_after_config_only_change() -> None:
    from dataclasses import replace

    entry = pool.PromotedAlphaEntry(
        "same", "test", "dir", "hl_single_venue", "shadow", "active",
        "a" * 64, "2026-12-12", "test", "dummy", config={"lookback": 1},
    )
    policy = pool.PromotedAlphaPolicy()
    ts = 499000 * HOUR_MS
    w = {"X": 0.5, "Y": -0.5}
    rec = {"last_tick_ms": ts, "last_weights": w, "last_prices": {"X": 100, "Y": 100, "BTC": 100},
           "live_hours": 36, "code_sha256": entry.code_sha256, "equity": 1.0,
           "proof_hash": pool._proof_hash(entry, policy), "proof_version": 3}
    args: dict[str, Any] = dict(new_weights=w, latest_prices={"X": 30, "Y": 100, "BTC": 100},
        latest_rates={"X": -0.1}, now_ms=ts+HOUR_MS, policy=policy, runtime_error=None)
    loss = pool._update_model_tracker_entry(rec, entry=entry, **args)
    assert loss["equity"] == pytest.approx(0.65)
    assert loss["ret_hist"] == [-0.35]
    assert loss["live_max_dd_pct"] == -35
    assert loss["funding_unconfirmed_count"] == 2
    assert loss["live_hours"] == 36
    gain = pool._update_model_tracker_entry(rec, entry=entry, **{**args,
        "latest_prices":{"X": 170, "Y": 100, "BTC": 100}})
    assert gain["ret_hist"] == [0.35]
    changed = pool._update_model_tracker_entry(rec, entry=replace(entry, config={"lookback": 2}), **args)
    assert changed["effective_tier"] == "shadow"
    assert not changed["live_hours"] and not changed["ret_hist"]
    assert changed["proof_hash"] != rec["proof_hash"]
    clustered = np.repeat([0.02, -0.01], 24)
    assert pool._risk_scale(clustered) > np.std(clustered, ddof=1)


def test_evaluate_signals_serializes_wide_market_npz_once_per_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    import stat

    now, _, candles, funding = _make_synthetic_live_inputs(hours=60)
    market = pool.build_live_8feat_wide_market(candles, funding, eligible_coins=sorted(candles), now_ms=now)
    assert market is not None

    entries = [
        pool.PromotedAlphaEntry(
            f"hl_m{i}",
            f"model_{i}",
            "rev",
            "hl_single_venue",
            "shadow",
            "active",
            "b" * 64,
            "2026-12-13",
            "test",
            PREMIUM_8FEAT_STRATEGY if i % 2 == 0 else CLV_8FEAT_STRATEGY,
            config={"lookback": 6 + i},
        )
        for i in range(3)
    ]
    prices = {coin: 100.0 for coin in candles}

    # Unbatched reference weights (direct per-model sandbox runs)
    ref_frames = [
        ss.run_strategy_on_wide_market(entry.source, market, config=entry.config, timeout_seconds=15.0)[0]
        for entry in entries
    ]

    write_calls: list[Path] = []
    real_write = ss._write_wide_market_npz

    def counted_write(target_npz: Path, mkt: Any) -> None:
        write_calls.append(target_npz)
        real_write(target_npz, mkt)

    monkeypatch.setattr(ss, "_write_wide_market_npz", counted_write)

    with ss.shared_wide_market_npz(market) as outer_npz:
        assert outer_npz.is_file()
        assert (outer_npz.stat().st_mode & 0o777) == stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
        # Nested batch reuses the exact same read-only archive without rewriting
        results = list(
            pool.evaluate_signals(entries, market, prices, min_assets=4, timeout=15.0, budget=45.0)
        )
        assert outer_npz.is_file()

    assert not outer_npz.exists()
    assert len(write_calls) == 1
    assert len(results) == 3
    for res, frame in zip(results, ref_frames, strict=True):
        assert res.error is None and res.deferred is None
        vals = frame.loc[market.hours[-1]].reindex(market.coins).to_numpy(dtype=float, copy=True)
        vals -= float(vals.mean())
        expected = {
            str(c): float(w)
            for c, w in zip(market.coins, vals / max(1.0, float(np.sum(np.abs(vals)))), strict=True)
            if abs(w) > 1e-6
        }
        assert res.weights == pytest.approx(expected)



def _pool_ticks(path: Path, equities: list[float], *, start_ms: int = 1_796_000_000_000) -> Path:
    pd.DataFrame(
        {
            "tick_ms": [start_ms + i * pool.MS_PER_HOUR for i in range(len(equities))],
            "equity_usd": equities,
            "open_positions": [5] * len(equities),
        }
    ).to_parquet(path, index=False)
    return path


def test_pool_drawdown_forgets_a_recovered_scar_only_after_the_window(tmp_path: Path) -> None:
    """The pool changes membership daily: an all-time maximum drawdown latched it forever."""
    window_h = pool.DRAWDOWN_WINDOW_MS // pool.MS_PER_HOUR
    scar = [50_000.0] * 24 + [47_800.0] * 24  # -4.4% from the 50k peak
    recovered = [50_300.0] * (window_h + 1)
    metrics = pool._read_sleeve_tick_metrics(_pool_ticks(tmp_path / "a.parquet", scar + recovered))
    assert metrics["trailing_dd_pct"] == pytest.approx(0.0)

    # Inside the window the old drawdown still counts.
    metrics = pool._read_sleeve_tick_metrics(_pool_ticks(tmp_path / "b.parquet", scar + recovered[:48]))
    assert metrics["trailing_dd_pct"] == pytest.approx(4.4, abs=1e-6)

    # An unrecovered loss is never forgiven by waiting: current drawdown from the all-time peak.
    flat_below = [48_000.0] * (window_h + 1)
    metrics = pool._read_sleeve_tick_metrics(_pool_ticks(tmp_path / "c.parquet", scar + flat_below))
    assert metrics["trailing_dd_pct"] == pytest.approx(4.0, abs=1e-6)


def test_pool_graduation_drawdown_uses_windowed_tick_metrics_not_all_time_returns() -> None:
    doc = {
        "policy": {"max_single_model_share": 0.25},
        "models": [{"active_signal": True, "effective_tier": "sandbox", "ensemble_share": 0.25} for _ in range(4)],
    }
    state = dict(
        equity_usd=50_400, starting_capital_usd=50_000, net_btc_beta=0.1, positions_count=10,
        sleeve_obs_count=400, sleeve_live_hours=400, sleeve_sharpe=1.5,
        returns=[-0.044] + [0.0] * 30 + [0.05],  # all-time scar of 4.4%, since recovered
    )
    windowed = pool.evaluate_promoted_pool_graduation(doc, state, tick_metrics={"trailing_dd_pct": 0.5})
    assert windowed["gate_results"]["drawdown"]
    # Without windowed tick metrics the returns replay stays the fail-closed fallback.
    fallback = pool.evaluate_promoted_pool_graduation(doc, state)
    assert not fallback["gate_results"]["drawdown"]


def test_policy_thresholds_never_restart_live_evidence_and_registry_cannot_loosen_them() -> None:
    """A daily registry PR changing an admission threshold used to rehash every model's proof."""
    from dataclasses import replace

    entry = pool.PromotedAlphaEntry(
        "same", "test", "dir", "hl_single_venue", "shadow", "active",
        "a" * 64, "2026-12-12", "test", "dummy", config={"lookback": 1},
    )
    base = pool.PromotedAlphaPolicy()
    stricter = replace(base, live_promote_sandbox_min_sharpe=0.9, total_eval_budget_seconds=120.0, max_active_models=30)
    assert pool._proof_hash(entry, base) == pool._proof_hash(entry, stricter)
    assert pool._proof_hash(entry, base) != pool._proof_hash(entry, replace(base, tracker_turnover_cost_bps=7.0))

    # A pre-v3 record (whole policy hashed) keeps its evidence while the code and direction match.
    legacy = {"proof_hash": "f" * 64, "code_sha256": entry.code_sha256, "direction": "dir", "live_hours": 77.0}
    assert pool._same_proof(legacy, entry, base)
    assert not pool._same_proof({**legacy, "code_sha256": "b" * 64}, entry, base)
    assert not pool._same_proof({**legacy, "direction": "other"}, entry, base)
    assert not pool._same_proof({**legacy, "proof_version": 3}, entry, base)

    loose = pool.PromotedAlphaPolicy.from_mapping(
        {
            "live_promote_sandbox_min_hours": 48,
            "live_promote_core_min_hours": 168,
            "live_promote_sandbox_min_tstat": 0.0,
            "live_promote_core_min_tstat": 0.5,
            "live_promote_core_family_alpha": 0.5,
            "max_direction_share": 0.05,
        }
    )
    assert loose.live_promote_sandbox_min_hours == 168
    assert loose.live_promote_core_min_hours == 336
    assert loose.live_promote_sandbox_min_tstat == 1.0
    assert loose.live_promote_core_min_tstat == 2.0
    assert loose.live_promote_core_family_alpha == 0.05
    assert loose.max_direction_share == 0.20
    assert pool.live_tstat(4.0, 8760 / 4) == pytest.approx(2.0)
    assert pool.live_tstat(None, 100.0) is None


def test_one_signal_family_never_takes_more_than_its_capital_share() -> None:
    raw = {f"rev{i}": 1.0 for i in range(6)} | {"mom": 1.0, "fund": 1.0, "oi": 1.0, "basis": 1.0}
    directions = {f"rev{i}": "xs_reversal" for i in range(6)} | {
        "mom": "residual_momentum", "fund": "funding_shock", "oi": "oi_imbalance", "basis": "basis_microstructure"
    }
    shares = pool._cap_direction_shares(
        pool._cap_and_normalize_shares(raw, max_share=0.25), directions=directions, max_direction_share=0.30, max_share=0.25
    )
    assert sum(shares.values()) == pytest.approx(1.0)
    assert sum(shares[f"rev{i}"] for i in range(6)) == pytest.approx(0.30, abs=1e-6)
    assert max(shares.values()) <= 0.25 + 1e-9
    # Two families cannot both stay under 30%: the cap lifts to an equal split.
    two = pool._cap_direction_shares(
        {k: 0.2 for k in "abcde"},
        directions={"a": "x", "b": "x", "c": "x", "d": "y", "e": "y"}, max_direction_share=0.30, max_share=0.25,
    )
    assert sum(v for k, v in two.items() if k in "abc") == pytest.approx(0.5, abs=1e-5)
    # Infeasible together (one model of "y" may hold at most 25%): the per-model caps alone stand.
    infeasible = {k: 0.25 for k in "abcd"}
    assert pool._cap_direction_shares(
        infeasible, directions={"a": "x", "b": "x", "c": "x", "d": "y"}, max_direction_share=0.30, max_share=0.25,
    ) == infeasible


def test_tracker_evidence_accumulates_past_720h_without_core_deadlock() -> None:
    """Cumulative tracker buffer > 720h lets a realistic Sharpe ~3-4 model clear Bonferroni Core."""
    pol = pool.PromotedAlphaPolicy(max_active_models=12)
    entry = pool.PromotedAlphaEntry(
        public_id="hl_long001",
        name="long_track_v1",
        direction="whale_ats_flow",
        venue_mode="hl_single_venue",
        tier="shadow",
        status="active",
        code_sha256="c" * 64,
        promoted_at_utc="2026-12-18T00:00:00Z",
        stage_verified="multi_era_540d_oou_passed",
        source=CLV_8FEAT_STRATEGY,
        pinned=True,
    )
    # 3000h (~125 days) of realistic Sharpe ~4.8 hourly returns with zero BTC correlation:
    # Under the old 720h ring buffer, eff_live_hours capped at 720h so tstat capped at ~1.38 (< 2.64).
    # With the 8760h evidence buffer, 3000h reaches tstat ~2.8 and clears Core cleanly.
    rng = np.random.default_rng(7)
    n_obs = 3000
    raw = rng.normal(0.0, 1.0, size=n_obs)
    raw = (raw - raw.mean()) / raw.std(ddof=1)
    # Exact hourly Sharpe = 4.8 / sqrt(8760) ~= 0.0513 -> mu = 0.000205, sd = 0.0040
    r_arr = 0.000205 + 0.0040 * raw
    b_raw = rng.normal(0.0, 0.0050, size=n_obs)
    b_arr = b_raw - (np.dot(r_arr - r_arr.mean(), b_raw - b_raw.mean()) / np.dot(r_arr - r_arr.mean(), r_arr - r_arr.mean())) * (r_arr - r_arr.mean())
    rets = [round(float(x), 8) for x in r_arr]
    dts = [1.0] * n_obs

    base_ms = 1_796_000_000_000
    seed_rec = {
        "public_id": entry.public_id,
        "code_sha256": entry.code_sha256,
        "proof_hash": pool._proof_hash(entry, pol),
        "proof_version": pool._PROOF_VERSION,
        "last_tick_ms": base_ms,
        "last_weights": {"ETH": 0.5, "SOL": -0.5},
        "last_prices": {"BTC": 100_000.0, "ETH": 3_000.0, "SOL": 200.0},
        "equity": 1.35,
        "hwm": 1.35,
        "live_hours": float(n_obs),
        "live_max_dd_pct": -1.2,
        "ret_hist": rets,
        "btc_hist": [round(float(x), 8) for x in b_arr],
        "dt_hist": dts,
    }
    updated = pool._update_model_tracker_entry(
        seed_rec,
        entry=entry,
        new_weights={"ETH": 0.5, "SOL": -0.5},
        latest_prices={"BTC": 100_100.0, "ETH": 3_003.0, "SOL": 200.0},
        latest_rates={"BTC": 0.0, "ETH": 0.0, "SOL": 0.0},
        funding_by_coin={
            "ETH": [{"time": base_ms + HOUR_MS, "fundingRate": 0.0}],
            "SOL": [{"time": base_ms + HOUR_MS, "fundingRate": 0.0}],
        },
        now_ms=base_ms + HOUR_MS,
        policy=pol,
        runtime_error=None,
    )
    assert len(updated["ret_hist"]) == n_obs + 1
    assert updated["obs_count"] == n_obs + 1
    assert updated["live_effective_hours"] > 720.0
    from hl_quant.portfolio.promoted_pool_allocation import score_models_for_ensemble

    assert score_models_for_ensemble(["m"], {"m": updated})["m"] > 1
    pending = {**updated, "live_effective_hours": 12}
    assert score_models_for_ensemble(["m"], {"m": pending})["m"] == 1
    assert updated["live_tstat"] is not None
    assert updated["live_tstat"] >= pool.core_tstat_threshold(pol)
    assert updated["effective_tier"] == "core"


def test_pinned_curated_models_take_priority_slots_and_keep_proof_hash(tmp_path: Path) -> None:
    """Pinned curated entries must precede unpinned auto-entries under max_active_models without rehashing proof."""
    reg_dir = tmp_path / "promoted_alphas"
    m_auto_1 = _write_model_bundle(reg_dir, public_id="hl_auto001", name="auto_1", direction="xs_reversal", source=CLV_8FEAT_STRATEGY)
    m_auto_2 = _write_model_bundle(reg_dir, public_id="hl_auto002", name="auto_2", direction="funding_shock", source=CLV_8FEAT_STRATEGY)
    m_curated = _write_model_bundle(reg_dir, public_id="hl_cur001", name="curated_1", direction="whale_ats_flow", source=CLV_8FEAT_STRATEGY)
    m_curated["pinned"] = True

    # Place pinned model AFTER two unpinned models under max_active_models=2.
    (reg_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema": "hl_promoted_alpha_registry_v1",
                "updated_at_utc": "2026-12-18T14:20:00Z",
                "policy": {"max_active_models": 2},
                "models": [m_auto_1, m_auto_2, m_curated],
            }
        ),
        encoding="utf-8",
    )
    reg = pool.load_promoted_alpha_registry(reg_dir)
    by_id_entry = {e.public_id: e for e in reg.models}
    assert by_id_entry["hl_cur001"].pinned is True
    assert by_id_entry["hl_auto001"].pinned is False

    # Toggling pinned must never alter proof_hash (live evidence belongs to code/config/direction).
    from dataclasses import replace

    assert pool._proof_hash(by_id_entry["hl_cur001"], reg.policy) == pool._proof_hash(
        replace(by_id_entry["hl_cur001"], pinned=False), reg.policy
    )

    now_ms, live_ctxs, candles, funding = _make_synthetic_live_inputs(hours=96)
    snap = pool.evaluate_promoted_alpha_pool_snapshot(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        registry_dir=reg_dir,
        state_dir=tmp_path / "state",
        live_ctxs=live_ctxs,
    )
    by_pid = {row["public_id"]: row for row in snap.model_summaries}
    assert by_pid["hl_cur001"]["pinned"] is True
    assert by_pid["hl_cur001"].get("capacity_excluded") is not True
    assert by_pid["hl_cur001"]["active_signal"] is True
    assert by_pid["hl_auto002"].get("capacity_excluded") is True


def test_promoted_alpha_pool_default_lookback_and_curated_registry_contract() -> None:
    """Default pool covers 21d signals on the $2M+ live HyperCore universe and carries 51 pinned orthogonal alphas."""
    from hl_quant.alpha.xsec.config import DEFAULT_XS_BLACKLISTED_COINS

    cfg = pap.default_promoted_alpha_pool_config()
    assert cfg.rl_ensemble_lookback_hours == 672
    assert cfg.min_oi_usd == pytest.approx(2_000_000.0)
    assert cfg.min_day_vol_usd == pytest.approx(2_000_000.0)
    reg = pool.load_promoted_alpha_registry()
    assert reg.integrity_errors == ()
    active = [m for m in reg.models if m.status == "active"]
    assert len(active) == 67
    assert all(m.pinned for m in active)
    assert reg.policy.max_active_models == 67
    assert reg.policy.max_ensemble_models == 48
    dir_counts: dict[str, int] = {}
    for m in active:
        dir_counts[m.direction] = dir_counts.get(m.direction, 0) + 1
    assert len(dir_counts) >= 60
    # Every direction stays well under the 30% direction cap (<= 2 / 51 = 3.9%) so no model is down-weighted
    assert max(dir_counts.values()) <= 2
    live_26 = {
        "AAVE", "ADA", "ALGO", "AVAX", "BNB", "BTC", "DOGE", "ENA", "ETH", "HYPE",
        "LINK", "LTC", "MON", "NEAR", "SOL", "STRK", "SUI", "TAO", "UNI", "WLD",
        "XMR", "XPL", "XRP", "ZEC", "ZRO", "kPEPE",
    }
    blacklisted = set(DEFAULT_XS_BLACKLISTED_COINS)
    for m in active:
        cfg_coins: set[str] = set()
        for key in ("coin_a", "coin_b"):
            val = m.config.get(key)
            if isinstance(val, str) and val:
                cfg_coins.add(val)
        for key in ("leg_a", "leg_b", "sec_a", "sec_b", "factors"):
            val = m.config.get(key)
            if isinstance(val, list):
                cfg_coins.update(str(c) for c in val if c)
        assert not (cfg_coins & blacklisted), f"{m.public_id} references blacklisted coins: {cfg_coins & blacklisted}"
        assert cfg_coins <= live_26, f"{m.public_id} references non-LIVE_26 coins: {cfg_coins - live_26}"
    core_seed_ids = {
        "hl_curated_whale_ats_v1",
        "hl_curated_parkinson_eff_v1",
        "hl_curated_downside_beta_v1",
        "hl_curated_signed_jump_v1",
        "hl_curated_range_expand_v1",
        "hl_curated_low_kurtosis_v1",
        "hl_curated_carry_vol_v1",
    }
    assert core_seed_ids.issubset({m.public_id for m in active})


def test_promoted_alpha_pool_95_models_execute_and_are_strictly_causal() -> None:
    """All 51 active deduplicated & orthogonal models run cleanly through evaluate_signals on a 672h 24-coin WideMarket."""
    import time

    from hl_quant import promoted_evaluation as pe

    reg = pool.load_promoted_alpha_registry()
    active = [m for m in reg.models if m.status == "active"]
    assert len(active) == 67

    live_24 = (
        "AAVE", "ADA", "ALGO", "AVAX", "BNB", "BTC", "DOGE", "ENA", "ETH", "HYPE",
        "LINK", "LTC", "NEAR", "SOL", "STRK", "SUI", "TAO", "UNI", "WLD", "XMR",
        "XRP", "ZEC", "ZRO", "kPEPE",
    )
    now_ms, live_ctxs, candles, funding = _make_synthetic_live_inputs(hours=672, coins=live_24, seed=42)
    # Add deterministic slow per-coin funding, premium & range cycles so all signal families activate reliably.
    for c_idx, coin in enumerate(live_24):
        phase = 0.73 * (c_idx + 1)
        for t, frow in enumerate(funding[coin]):
            frow["fundingRate"] = float(frow["fundingRate"]) + 0.00012 * float(np.sin(2.0 * np.pi * t / 360.0 + phase))
            frow["premium"] = float(frow["fundingRate"]) * 4.0 + 0.0002 * float(np.sin(2.0 * np.pi * t / 168.0 + phase))
        for t, crow in enumerate(candles[coin]):
            spread_mult = 1.0 + 0.006 * max(0.0, float(np.sin(2.0 * np.pi * t / 336.0 + phase)))
            crow["h"] = float(crow["h"]) * spread_mult
            crow["l"] = float(crow["l"]) / spread_mult
    market = pool.build_live_8feat_wide_market(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        append_decision_bar=False,
    )
    assert market is not None
    prices = {c: float(live_ctxs[c]["mark_px"]) for c in live_24}

    t0 = time.monotonic()
    results = list(
        pe.evaluate_signals(
            active,
            market,
            prices,
            min_assets=8,
            timeout=15.0,
            budget=180.0,
        )
    )
    elapsed = time.monotonic() - t0
    assert len(results) == 67
    errors = [(m.public_id, r.error) for m, r in zip(active, results, strict=True) if r.error]
    deferred = [(m.public_id, r.deferred) for m, r in zip(active, results, strict=True) if r.deferred]
    assert errors == [], f"Unexpected sandbox errors: {errors}"
    assert deferred == [], f"Unexpected deferred models: {deferred}"
    assert elapsed < 120.0, f"67-model dispatch too slow ({elapsed:.1f}s vs 180s budget)"

    active_firing = 0
    for m, r in zip(active, results, strict=True):
        if r.weights:
            active_firing += 1
            assert all(np.isfinite(w) for w in r.weights.values()), m.public_id
            assert abs(sum(r.weights.values())) < 1e-6, m.public_id
            assert 0.0 < sum(abs(w) for w in r.weights.values()) <= 1.0 + 1e-5, m.public_id  # its own size, at most 1.0
    # On 672h market, at least 55 of the 67 models fire active signals simultaneously
    assert active_firing >= 55, f"Too few models fired active weights: {active_firing}/67"


def test_promoted_alpha_pool_default_coin_cap_is_095_pct_nav_safe() -> None:
    """At 35% V3 PAP sleeve weight, max_single_coin_weight=0.095 keeps worst coin at 3.325% < 3.5% coin_cap."""
    cfg = pap.default_promoted_alpha_pool_config()
    assert cfg.max_single_coin_weight == pytest.approx(0.095)
    assert 0.35 * cfg.max_single_coin_weight < 0.035


@pytest.mark.parametrize(
    ("shares", "expected_ok"),
    [
        ([1.0], False),
        ([0.5, 0.5], True),
        ([0.6, 0.4], False),
        ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], True),
        ([0.3333, 0.3333, 0.3334], True),
        ([0.40, 0.30, 0.30], False),
        ([0.25, 0.25, 0.25, 0.25], True),
        ([0.26, 0.25, 0.25, 0.24], False),
    ],
)
def test_graduation_concentration_gate_allows_equal_split_for_n2_and_n3(
    shares: list[float], expected_ok: bool
) -> None:
    """n=2 (0.50) and n=3 (0.3333/0.3334) equal splits pass without deadlock; skewed splits and n=1 fail."""
    models = [
        {
            "public_id": f"m{i}",
            "status": "active",
            "quarantined": False,
            "capacity_excluded": False,
            "active_signal": True,
            "effective_tier": "sandbox",
            "ensemble_share": s,
        }
        for i, s in enumerate(shares)
    ]
    res = pool.evaluate_promoted_pool_graduation(
        {
            "integrity_errors": [],
            "policy": {"max_single_model_share": 0.25},
            "models": models,
        },
        {
            "equity_usd": 52_000.0,
            "starting_capital_usd": 50_000.0,
            "positions_count": 6,
            "net_btc_beta": 0.02,
            "trailing_dd_pct": 0.5,
        },
        policy=pool.PromotedPoolGraduationPolicy(sandbox_min_models=2, min_active_models=2),
    )
    assert res["gate_results"]["concentration"] is expected_ok
    if expected_ok:
        assert "invalid_model_allocation" not in res["blocking_reasons"]
    else:
        assert "invalid_model_allocation" in res["blocking_reasons"]


def test_prune_correlated_models_drops_twins_and_opposing_signals() -> None:
    from hl_quant.portfolio.promoted_pool_allocation import prune_correlated_models

    units = {
        "m_best": {"BTC": 0.5, "ETH": -0.5},
        "m_twin": {"BTC": 0.48, "ETH": -0.52},      # high positive cosine -> dropped
        "m_anti": {"BTC": -0.49, "ETH": 0.51},      # high negative cosine -> dropped
        "m_ortho": {"SOL": 0.5, "DOGE": -0.5},      # orthogonal -> kept
        "m_corr_ret": {"AVAX": 0.5, "LINK": -0.5},  # high return corr with m_best -> dropped
    }
    tracker = {
        "m_best": {"obs_count": 30, "live_tstat": 2.0, "live_sharpe": 2.5, "returns_history": [0.01 if i % 2 == 0 else -0.01 for i in range(30)]},
        "m_corr_ret": {"obs_count": 30, "live_tstat": 1.0, "live_sharpe": 1.2, "returns_history": [0.01 if i % 2 == 0 else -0.01 for i in range(30)]},
        "m_ortho": {"obs_count": 30, "live_tstat": 1.5, "live_sharpe": 1.8, "returns_history": [0.01 if i % 3 == 0 else -0.005 for i in range(30)]},
    }
    selected, stats = prune_correlated_models(
        units, tracker, max_pair_return_corr=0.45, max_pair_signal_cosine=0.55, max_selected=16, min_corr_obs=24
    )
    assert selected == ["m_best", "m_ortho"]
    assert stats["pruned_cosine"] == 2
    assert stats["pruned_corr"] == 1


def test_prune_correlated_models_skips_short_noisy_return_corr_below_72_obs() -> None:
    """Default min_corr_obs=72 skips noisy return correlation below 72h while keeping cosine twin pruning."""
    from hl_quant.portfolio.promoted_pool_allocation import prune_correlated_models

    units = {
        "m_best": {"BTC": 0.5, "ETH": -0.5},
        "m_twin": {"BTC": 0.49, "ETH": -0.51},
        "m_short_corr": {"AVAX": 0.5, "LINK": -0.5},
    }
    short_tracker = {
        "m_best": {"obs_count": 30, "live_tstat": 2.0, "live_sharpe": 2.5, "returns_history": [0.01 if i % 2 == 0 else -0.01 for i in range(30)]},
        "m_short_corr": {"obs_count": 30, "live_tstat": 1.0, "live_sharpe": 1.2, "returns_history": [0.01 if i % 2 == 0 else -0.01 for i in range(30)]},
    }
    sel_short, st_short = prune_correlated_models(units, short_tracker, max_pair_return_corr=0.45, max_pair_signal_cosine=0.55, max_selected=16)
    assert sel_short == ["m_best", "m_short_corr"]
    assert st_short["pruned_cosine"] == 1
    assert st_short["pruned_corr"] == 0

    long_tracker = {
        "m_best": {"obs_count": 80, "live_tstat": 2.0, "live_sharpe": 2.5, "returns_history": [0.01 if i % 2 == 0 else -0.01 for i in range(80)]},
        "m_short_corr": {"obs_count": 80, "live_tstat": 1.0, "live_sharpe": 1.2, "returns_history": [0.01 if i % 2 == 0 else -0.01 for i in range(80)]},
    }
    sel_long, st_long = prune_correlated_models(units, long_tracker, max_pair_return_corr=0.45, max_pair_signal_cosine=0.55, max_selected=16)
    assert sel_long == ["m_best"]
    assert st_long["pruned_corr"] == 1


def test_score_models_for_ensemble_shrinkage_after_warmup() -> None:
    from hl_quant.portfolio.promoted_pool_allocation import score_models_for_ensemble

    tracker = {
        "warm_pos": {"effective_live_hours": 100.0, "obs_count": 30, "live_tstat": 1.5},
        "warm_neg": {"effective_live_hours": 100.0, "obs_count": 30, "live_tstat": -1.2},
        "cold": {"effective_live_hours": 12.0, "obs_count": 10, "live_tstat": -2.0},
    }
    scores = score_models_for_ensemble(["warm_pos", "warm_neg", "cold"], tracker, min_live_hours=72.0)
    assert scores["warm_pos"] == pytest.approx(2.5)
    assert scores["warm_neg"] == pytest.approx(0.25)
    assert scores["cold"] == pytest.approx(1.0)


def test_core_tstat_threshold_uses_effective_ensemble_size() -> None:
    pol = pool.PromotedAlphaPolicy(max_active_models=95, max_ensemble_models=16)
    thr = pool.core_tstat_threshold(pol)
    assert 2.6 < thr < 2.85


def test_graduation_reports_shadow_models_unisolated_separately() -> None:
    models = [
        {
            "public_id": f"m{i}",
            "status": "active",
            "quarantined": False,
            "capacity_excluded": False,
            "active_signal": True,
            "effective_tier": "shadow",
            "ensemble_share": 0.25,
        }
        for i in range(4)
    ]
    res = pool.evaluate_promoted_pool_graduation(
        {"integrity_errors": [], "policy": {"max_single_model_share": 0.25}, "models": models},
        {"equity_usd": 52_000.0, "starting_capital_usd": 50_000.0, "positions_count": 6, "net_btc_beta": 0.02, "trailing_dd_pct": 0.5},
        policy=pool.PromotedPoolGraduationPolicy(sandbox_min_models=2, min_active_models=2),
    )
    assert res["gate_results"]["concentration"] is False
    assert "shadow_models_unisolated" in res["blocking_reasons"]
    assert "invalid_model_allocation" not in res["blocking_reasons"]


def test_cap_counts_only_orthogonal_overflow() -> None:
    from hl_quant.portfolio.promoted_pool_allocation import prune_correlated_models

    units = {"a": {"BTC": 1}, "b": {"BTC": -1}, "c": {"ETH": 1}, "d": {"ETH": 1}, "e": {"SOL": 1}}
    kept, stats = prune_correlated_models(units, {}, max_selected=1)
    expanded, _ = prune_correlated_models(units, {}, max_selected=5)
    assert kept == expanded[:1] == ["a"]
    assert stats["pruned_cosine"] == 2
    assert stats["pruned_cap"] == len(expanded) - len(kept) == 2
