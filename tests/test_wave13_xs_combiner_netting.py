"""Tests for Track 2: XS Meta-Combiner, Pre-Trade Netting, Beta-Neutrality & Separated Slippage."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_xs_meta_combiner as xsmc
from hl_quant import hl_xsec_alpha_paper as xsec


def _make_synthetic_market(
    now_ms: int,
    *,
    coins: list[str] | None = None,
    n_hours: int = 800,
    seed_offset: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build deterministic synthetic HyperCore market inputs for 5-sleeve XS testing."""
    universe = coins or [
        "BTC",
        "ETH",
        "SOL",
        "ARB",
        "OP",
        "AVAX",
        "DOGE",
        "LINK",
        "SUI",
        "APT",
        "TIA",
        "INJ",
        "SEI",
        "NEAR",
    ]
    hour_ms = 3_600_000
    end_h = (now_ms // hour_ms) * hour_ms
    start_h = end_h - (n_hours - 1) * hour_ms

    ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}

    for idx, coin in enumerate(universe):
        base_px = 50_000.0 if coin == "BTC" else 100.0 + idx * 15.0
        px = base_px
        c_rows: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        for h_i in range(n_hours):
            t_open = start_h + h_i * hour_ms
            t_close = t_open + hour_ms - 1
            # Deterministic varied returns + intrabar range for CLV/Vol-Surge/VR/Reversal
            btc_wave = 0.004 * math.sin((h_i + seed_offset) * 0.17)
            alt_wave = 0.006 * math.cos((h_i + seed_offset) * (0.11 + 0.02 * idx) + idx)
            ret = btc_wave if coin == "BTC" else (0.9 + 0.1 * (idx % 4)) * btc_wave + alt_wave
            # Give recent 24h strong cross-sectional dispersion
            if h_i >= n_hours - 24:
                ret += (0.003 if idx % 2 == 0 else -0.003) * (1.0 + 0.1 * (idx % 5))
            o_px = px
            c_px = max(0.5, o_px * math.exp(ret))
            spread_amp = 0.005 * max(o_px, c_px)
            # Bias CLV high for even coins, low for odd coins
            if idx % 2 == 0:
                h_px = max(o_px, c_px) + 0.2 * spread_amp
                l_px = min(o_px, c_px) - 1.2 * spread_amp
            else:
                h_px = max(o_px, c_px) + 1.2 * spread_amp
                l_px = min(o_px, c_px) - 0.2 * spread_amp
            vol_mult = 2.2 if (idx % 3 == 0 and h_i >= n_hours - 12) else 1.0
            c_rows.append(
                {
                    "t": t_open,
                    "T": t_close,
                    "o": f"{o_px:.6f}",
                    "h": f"{h_px:.6f}",
                    "l": f"{l_px:.6f}",
                    "c": f"{c_px:.6f}",
                    "v": f"{(100_000.0 * vol_mult / max(c_px, 1.0)):.4f}",
                }
            )
            f_rate = 0.000015 * math.sin((h_i + seed_offset) * 0.23 + idx)
            if h_i >= n_hours - 8:
                f_rate += 0.00008 if idx % 2 == 0 else -0.00008
            f_rows.append({"time": t_open, "fundingRate": f"{f_rate:.8f}"})
            px = c_px

        ctxs[coin] = {
            "mark_px": px,
            "oracle_px": px * (1.0 + (0.0004 if idx % 2 == 0 else -0.0004)),
            "mid_px": px,
            "oi_usd": 40_000_000.0,
            "day_vol_usd": 60_000_000.0,
            "impact_spread_bps": 4.0 + (idx % 3) * 2.0,
            "funding_hourly": float(f_rows[-1]["fundingRate"]),
        }
        candles[coin] = c_rows
        funding[coin] = f_rows
    return ctxs, candles, funding


# ---------------------------------------------------------------------------
# 1. btc_beta staleness & single-leg loophole
# ---------------------------------------------------------------------------


def test_btc_beta_refreshes_on_non_rebalance_and_deadband_ticks(tmp_path: Path) -> None:
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms, n_hours=300)
    state_dir = tmp_path / "hl_xsec_alpha_paper"
    cfg = xsec.XSecAlphaConfig(rebalance_interval_hours=12.0, weight_ema_alpha=1.0)

    # First tick opens positions
    res1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert not res1["skipped"]
    positions = res1["state"]["positions"]
    assert len(positions) >= 4
    first_coin = next(c for c in positions if c != "BTC")

    # Corrupt btc_beta on disk to simulate stale stored beta
    state_path = state_dir / "state.json"
    st = json.loads(state_path.read_text(encoding="utf-8"))
    st["positions"][first_coin]["btc_beta"] = 2.95
    state_path.write_text(json.dumps(st), encoding="utf-8")

    # Non-rebalance tick (+1h < 12h) with candles supplied -> must refresh stale btc_beta
    t2 = now_ms + 3_600_000
    ctxs2, candles2, funding2 = _make_synthetic_market(t2, n_hours=300, seed_offset=5)
    res2 = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t2,
        live_ctxs=ctxs2,
        candles_by_coin=candles2,
        funding_by_coin=funding2,
    )
    refreshed_beta = res2["state"]["positions"][first_coin]["btc_beta"]
    assert refreshed_beta != pytest.approx(2.95, abs=1e-3)


def test_single_leg_drift_recenter_closes_loophole(tmp_path: Path) -> None:
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms, n_hours=300)
    state_dir = tmp_path / "hl_xsec_single_leg"
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = xsec.XSecAlphaConfig(rebalance_interval_hours=12.0)

    # Seed a single naked $5,000 ETH leg (10% of $50k equity > 2.5%) with recent rebalance
    eth_px = ctxs["ETH"]["mark_px"]
    seed_state = {
        "strategy": cfg.strategy_id,
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "last_tick_ms": now_ms - 3_600_000,
        "last_rebalance_ms": now_ms - 3_600_000,
        "positions": {
            "ETH": {
                "coin": "ETH",
                "side": "long",
                "qty": 5_000.0 / eth_px,
                "entry_px": eth_px,
                "last_mark_px": eth_px,
                "notional_usd": 5_000.0,
                "signed_notional_usd": 5_000.0,
                "margin_locked_usd": 5_000.0 / 3.0,
                "opened_ms": now_ms - 3_600_000,
                "last_accrual_ms": now_ms - 3_600_000,
                "cum_cost_usd": 0.0,
                "cum_funding_usd": 0.0,
                "cum_price_pnl_usd": 0.0,
                "btc_beta": 1.0,
            }
        },
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert res["tick"]["did_drift_recenter"] is True
    assert abs(res["state"]["net_delta_pct"]) <= 2.5


# ---------------------------------------------------------------------------
# 2. Separated slippage & ALO maker cost breakdown + CLI defaults
# ---------------------------------------------------------------------------


def test_alo_vs_taker_slippage_breakdown_and_trade_rows(tmp_path: Path) -> None:
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms, n_hours=300)
    # Set uniform impact_spread_bps = 4.0 -> ALO slippage = min(1.5, 0.25 * 4.0) = 1.0 bps; Taker = max(1.5, 2.0) = 2.0 bps
    for c in ctxs.values():
        c["impact_spread_bps"] = 4.0

    res_alo = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "alo",
        cfg=xsec.XSecAlphaConfig(use_maker_alo=True, weight_ema_alpha=1.0),
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    res_taker = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "taker",
        cfg=xsec.XSecAlphaConfig(use_maker_alo=False, weight_ema_alpha=1.0),
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )

    assert len(res_alo["trades"]) > 0
    tr_alo = res_alo["trades"][0]
    assert tr_alo["slippage_bps"] == pytest.approx(1.0)
    assert tr_alo["entry_fee_usd"] > 0.0
    assert tr_alo["entry_slippage_usd"] > 0.0
    assert tr_alo["exit_fee_usd"] == 0.0
    assert tr_alo["exit_slippage_usd"] == 0.0
    assert tr_alo["cost_usd"] == pytest.approx(tr_alo["entry_fee_usd"] + tr_alo["entry_slippage_usd"], abs=1e-3)

    tr_taker = res_taker["trades"][0]
    assert tr_taker["slippage_bps"] == pytest.approx(2.0)
    assert tr_taker["cost_usd"] == pytest.approx(tr_taker["entry_fee_usd"] + tr_taker["entry_slippage_usd"], abs=1e-3)
    assert res_alo["tick"]["tick_costs_usd"] < res_taker["tick"]["tick_costs_usd"]


def test_cli_defaults_clv_deadband_and_margin_buffer_share() -> None:
    import inspect
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    scripts = [
        "scripts/analytics/run_hl_xsec_alpha_paper_tick.py",
        "scripts/analytics/run_hl_xs_funding_shock_paper_tick.py",
        "scripts/analytics/run_hl_xs_session_vol_paper_tick.py",
        "scripts/analytics/run_hl_xs_clv_pressure_paper_tick.py",
        "scripts/analytics/run_hl_xs_funding_vr_paper_tick.py",
    ]
    for rel in scripts:
        spec = importlib.util.spec_from_file_location("cli_mod", root / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sig = inspect.signature(mod.main)
        assert "margin_buffer_share" in sig.parameters
        assert sig.parameters["margin_buffer_share"].default.default == pytest.approx(0.05)
        if rel.endswith("run_hl_xs_clv_pressure_paper_tick.py"):
            assert sig.parameters["rebalance_deadband_frac"].default.default == pytest.approx(0.06)


# ---------------------------------------------------------------------------
# 3. Synchronous XS Meta-Combiner & Autopilot Netting Snapshot Integration
# ---------------------------------------------------------------------------


def test_xs_meta_combiner_shared_fetch_internal_crossing_and_ledgers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms, n_hours=800)

    fetch_calls = {"count": 0}

    def fake_fetch(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        fetch_calls["count"] += 1
        return ctxs, candles, funding

    monkeypatch.setattr(xsec, "fetch_xsec_live_inputs", fake_fetch)

    data_root = tmp_path / "paper"
    res = xsmc.run_xs_meta_combiner_tick(
        data_root=data_root,
        now_ms=now_ms,
        btc_dvol_snap={"ok": True, "btc_dvol": 52.0, "btc_dvol_24h_ratio": 1.01},
    )
    # Exactly ONE shared HyperCore market fetch across all 5 sleeves
    assert fetch_calls["count"] == 1

    st = res["state"]
    assert st["strategy"] == "xs_meta_combiner"
    assert st["gross_flow_usd"] > 0.0
    assert st["net_flow_usd"] <= st["gross_flow_usd"]
    assert st["pretrade_netting_efficiency_pct"] >= 0.0
    assert st["naive_cost_usd"] >= st["external_cost_usd"]

    # All 5 per-sleeve ledgers committed atomically
    for _sid, folder, _factory in xsmc.XS_SLEEVE_SPECS:
        s_dir = data_root / folder
        assert (s_dir / "state.json").is_file()
        assert (s_dir / "ticks.parquet").is_file()
        assert (s_dir / "trades.parquet").is_file()
        trades_df = pd.read_parquet(s_dir / "trades.parquet")
        assert "entry_slippage_usd" in trades_df.columns
        assert "exit_slippage_usd" in trades_df.columns
        assert "slippage_bps" in trades_df.columns

    # Meta-combiner state persisted
    mc_path = data_root / "hl_xs_meta_combiner" / "state.json"
    assert mc_path.is_file()

    # Autopilot netting snapshot incorporates fresh hl_xs_meta_combiner/state.json telemetry
    ap_state = {
        "equity_usd": 250_000.0,
        "sleeve_allocations_usd": {
            "xsec_alpha_paper": 50_000.0,
            "xs_funding_shock_paper": 50_000.0,
            "xs_session_vol_paper": 50_000.0,
            "xs_clv_pressure_paper": 50_000.0,
            "xs_funding_vr_paper": 50_000.0,
        },
    }
    snap = pn.build_autopilot_netting_snapshot(data_root, ap_state, now_ms=now_ms)
    assert "xs_meta_combiner_netting" in snap
    assert snap["xs_meta_combiner_netting"]["gross_flow_usd"] == pytest.approx(st["gross_flow_usd"])
    assert snap["pretrade_estimated_fee_savings_usd"] >= st["fee_savings_usd"]


def test_apply_xsec_alpha_fills_prefers_fresh_betas_over_stale_sig_betas(tmp_path: Path) -> None:
    """Drift-recentering ticks must persist fresh_betas rather than stale sig_betas on zero-delta and resized legs."""
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms, n_hours=400)
    cfg = xsec.XSecAlphaConfig(strategy_id="xsec_alpha_paper")
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    s_dir.mkdir(parents=True, exist_ok=True)
    # Seed state with stale sig_betas in last_signal_meta and existing ETH (zero-delta) + SOL (resized) positions
    seed_state = {
        "strategy": cfg.strategy_id,
        "equity_usd": 100_000.0,
        "peak_equity_usd": 100_000.0,
        "last_rebalance_ms": now_ms - 60_000,
        "last_signal_meta": {"betas": {"ETH": 0.42, "SOL": 0.55}},
        "positions": {
            "ETH": {
                "coin": "ETH",
                "side": "long",
                "qty": 2000.0 / float(ctxs["ETH"]["mark_px"]),
                "entry_px": float(ctxs["ETH"]["mark_px"]),
                "last_mark_px": float(ctxs["ETH"]["mark_px"]),
                "notional_usd": 2000.0,
                "signed_notional_usd": 2000.0,
                "btc_beta": 0.42,
                "opened_ms": now_ms - 3_600_000,
                "last_accrual_ms": now_ms - 60_000,
            },
            "SOL": {
                "coin": "SOL",
                "side": "short",
                "qty": -1500.0 / float(ctxs["SOL"]["mark_px"]),
                "entry_px": float(ctxs["SOL"]["mark_px"]),
                "last_mark_px": float(ctxs["SOL"]["mark_px"]),
                "notional_usd": 1500.0,
                "signed_notional_usd": -1500.0,
                "btc_beta": 0.55,
                "opened_ms": now_ms - 3_600_000,
                "last_accrual_ms": now_ms - 60_000,
            },
        },
    }
    (s_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

    plan = xsec.plan_xsec_alpha_tick_intents(
        state_dir=s_dir,
        cfg=cfg,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        now_ms=now_ms,
    )
    # Simulate a drift-recentering tick where ETH has zero delta and SOL is resized
    plan["fresh_betas"] = {"ETH": 1.37, "SOL": 1.64}
    plan["exec_valid_coins"] = ["ETH", "SOL"]
    plan["exec_planned_targets"] = {"ETH": 2000.0, "SOL": -2500.0}
    plan["did_drift_recenter"] = True
    plan["did_rebalance"] = False

    res = xsec.apply_xsec_alpha_fills(plan)
    positions = res["state"]["positions"]
    assert positions["ETH"]["btc_beta"] == pytest.approx(1.37)
    assert positions["SOL"]["btc_beta"] == pytest.approx(1.64)

