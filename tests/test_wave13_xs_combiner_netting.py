"""Tests for Track 2: XS Meta-Combiner, Pre-Trade Netting, Beta-Neutrality & Separated Slippage."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_xs_meta_combiner as xsmc
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.alpha.xsec.config import LinearEmaXSecConfig, SelectivePAPConfig, with_linear_ema
from hl_quant.hl_diagnostics_doctor import compute_config_hash
from tests.synthetic_xs import make_synthetic_market as _make_synthetic_market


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
    # Shown next to the fund's own estimate, never added to it: both net the same XS orders.
    assert snap["xs_meta_combiner_netting"]["fee_savings_usd"] == pytest.approx(st["fee_savings_usd"], abs=1e-3)
    assert snap["pretrade_estimated_fee_savings_usd"] == snap["pretrade_net_deltas"]["estimated_fee_savings_usd"]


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



def test_shared_fetch_retries_oldest_late_hour_after_close_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    h = 3_600_000
    ts = 500000*h + 300_000
    ctxs, candles, rates = _make_synthetic_market(ts, n_hours=800)
    root = tmp_path / "paper"
    paths = [root / spec[1] / "state.json" for spec in xsmc.XS_SLEEVE_SPECS[:2]]
    for path, delay, notional in zip(paths, [6, 12], [200, -100], strict=True):
        path.parent.mkdir(parents=True)
        item = {"hour": ts//h-delay, "notional": notional, "opened_ms": ts-15*h, "estimate": 0.1}
        path.write_text(json.dumps({"positions": {}, "pending_funding": {"CLOSED": [item]}}))

    calls = []

    def fake_fetch(*args: Any, **kwargs: Any):
        calls.append(kwargs)
        rows = [{"time": (ts//h-delay)*h, "fundingRate": 0.01} for delay in (6, 12)]
        return ctxs, candles, {**rates, "CLOSED": rows}

    monkeypatch.setattr(xsec, "fetch_xsec_live_inputs", fake_fetch)
    for i in (0, 1):
        xsmc.run_xs_meta_combiner_tick(data_root=root, now_ms=ts+i*h, btc_dvol_snap={"ok": False}, exit_only=True)
        assert len(calls) == i + 1
        for path, expected in zip(paths, [-2.0, 1.0], strict=True):
            state = json.loads(path.read_text())
            assert state["cum_late_closed_funding_usd"] == expected
            assert not state["pending_funding"]
    assert calls[0]["funding_retry_ms"] == {"CLOSED": (ts//h-12)*h-300_000}
    assert "CLOSED" in calls[0]["extra_coins"]
    assert "CLOSED" not in calls[1]["funding_retry_ms"]


def test_delisted_pending_model_fetches_only_history_without_reentering_universe(tmp_path: Path):
    import httpx
    from hl_quant.apps.xsec.market import funding_fetch_requirements

    now = 500000 * 3_600_000
    model = {"pending_funding": {"OLD": [{"hour": 499994}]}}
    (tmp_path / "model_tracker.json").write_text(json.dumps({"models": {"m": model}}))
    cfg = xsec.XSecAlphaConfig(use_promoted_alpha_pool=True)
    coins, starts = funding_fetch_requirements({}, tmp_path, cfg)
    assert coins == ["OLD"]
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if body["type"] == "metaAndAssetCtxs":
            return httpx.Response(200, json=[{"universe": [{"name": "TINY"}, {"name": "OLD", "isDelisted": True}]},
                                             [{"markPx": "1"}, {"markPx": "2"}]])
        return httpx.Response(200, json=[{"time": 499994 * 3_600_000, "fundingRate": "0.003"}])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ctxs, candles, history = xsec.fetch_xsec_live_inputs(
            client, now_ms=now, cfg=cfg, extra_coins=coins, funding_retry_ms=starts,
        )
    assert [r["type"] for r in calls] == ["metaAndAssetCtxs", "fundingHistory"]
    assert calls[1]["coin"] == "OLD"
    assert "OLD" not in ctxs and "OLD" not in candles
    assert history["OLD"][0]["fundingRate"] == "0.003"


def test_pending_time_stop_fetches_history_outside_signal_panel_once(tmp_path: Path) -> None:
    import httpx

    from hl_quant.apps.xsec.market import StopFunding, funding_fetch_requirements

    hour = 3_600_000
    now = 500_000 * hour + 300_000
    state = {"stop_forward_pending": [{"coin": "TINY", "start_ms": now - 24 * hour}]}
    specs = xsmc.XS_SLEEVE_SPECS[:2]
    configs = {sid: factory() for sid, _, factory in specs}
    for _, folder, _ in specs:
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "state.json").write_text(json.dumps(state))
    scheduled = StopFunding(now)
    coins, retries = xsmc._shared_funding_requirements(tmp_path, specs, configs, scheduled, {})
    assert not coins and not retries
    assert scheduled.starts == {"TINY": (500_000 - 23) * hour - 300_000}
    cfg = xsec.XSecAlphaConfig()
    early = StopFunding(now - hour)
    funding_fetch_requirements(state, tmp_path, cfg, stop_funding=early)
    assert not early.starts
    single = StopFunding(now)
    funding_fetch_requirements(state, tmp_path, cfg, stop_funding=single)
    assert single.starts == scheduled.starts
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if body["type"] == "metaAndAssetCtxs":
            return httpx.Response(200, json=[{"universe": [{"name": "TINY"}]}, [{"markPx": "1"}]])
        return httpx.Response(200, json=[
            {"time": (500_000 - i) * hour, "fundingRate": "0.003"} for i in range(24)
        ])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ctxs, candles, history = xsec.fetch_xsec_live_inputs(
            client, now_ms=now, cfg=cfg, extra_coins=coins, funding_retry_ms=retries, stop_funding=scheduled,
        )
    assert [r["type"] for r in calls] == ["metaAndAssetCtxs", "fundingHistory"]
    assert calls[1]["coin"] == "TINY"
    assert "TINY" in ctxs and "TINY" not in candles and "TINY" not in history
    assert len(scheduled.rows["TINY"]) == 24


def test_rebalance_shadows_trade_less_on_live_inputs_without_touching_live_sleeves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shadow books of the funding core: the live config standalone and a 4h rebalance, same data."""
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms, n_hours=800)
    monkeypatch.setattr(xsec, "fetch_xsec_live_inputs", lambda *a, **k: (ctxs, candles, funding))
    dvol = {"ok": True, "btc_dvol": 52.0, "btc_dvol_24h_ratio": 1.01}

    plain, shadowed = tmp_path / "plain", tmp_path / "shadowed"
    xsmc.run_xs_meta_combiner_tick(data_root=plain, now_ms=now_ms, btc_dvol_snap=dvol)
    res = xsmc.run_xs_meta_combiner_tick(data_root=shadowed, now_ms=now_ms, btc_dvol_snap=dvol, rebalance_shadows=True)

    # The live sleeves are identical with and without the shadows.
    for _sid, folder, _factory in xsmc.XS_SLEEVE_SPECS:
        assert json.loads((plain / folder / "state.json").read_text()) == json.loads(
            (shadowed / folder / "state.json").read_text()
        )
    shadows = res["state"]["rebalance_shadow"]
    assert set(shadows) == {
        f"{sid}__{variant}" for sid in xsmc.ACTIVE_FUNDING_CORE_SLEEVES for variant in ("baseline", "slow4h", "linear_ema")
    } | {"xs_funding_vr_paper__nfrc_linear"}
    for key, row in shadows.items():
        assert "error" not in row, key
        assert row["equity_usd"] > 0
        sid, variant = key.split("__")
        assert (xsmc.rebalance_shadow_dir(shadowed, sid, variant) / "state.json").is_file()
    persisted = json.loads((shadowed / "hl_xs_meta_combiner" / "state.json").read_text())
    assert persisted["rebalance_shadow"] == shadows


def test_slow_shadow_keeps_the_ema_time_constant_and_widens_the_deadband() -> None:
    cfg = xsmc.XS_SLEEVE_SPECS[1][2]()  # xs_funding_shock_paper: hourly, alpha 0.08, deadband 0.03
    slow = xsmc.rebalance_shadow_configs(cfg)["slow4h"]
    assert slow.rebalance_interval_hours == 4.0
    assert (1 - slow.weight_ema_alpha) == pytest.approx((1 - cfg.weight_ema_alpha) ** 4, abs=1e-6)
    assert slow.rebalance_deadband_frac == pytest.approx(2 * cfg.rebalance_deadband_frac)
    assert xsmc.rebalance_shadow_configs(cfg)["baseline"] == cfg


def test_linear_ema_shadow_differs_from_the_baseline_only_in_the_ema() -> None:
    cfg = replace(xsmc.XS_SLEEVE_SPECS[1][2](), enable_realistic_alo_fill_model=True)
    variants = xsmc.rebalance_shadow_configs(cfg)
    linear = variants["linear_ema"]
    assert isinstance(linear, LinearEmaXSecConfig)
    assert {k: v for k, v in asdict(linear).items() if k != "linear_target_ema"} == asdict(variants["baseline"])
    assert linear.enable_realistic_alo_fill_model
    assert compute_config_hash(asdict(linear)) != compute_config_hash(asdict(cfg))
    with pytest.raises(TypeError):
        with_linear_ema(SelectivePAPConfig())


def test_nfrc_shadow_drops_the_variance_ratio_and_changes_nothing_else() -> None:
    cfg = xsmc._build_sleeve_configs(None, specs=xsmc.XS_SLEEVE_SPECS, realistic_alo_fill=True)["xs_funding_vr_paper"]
    variants = xsmc.rebalance_shadow_configs(cfg)
    nfrc, linear = variants["nfrc_linear"], variants["linear_ema"]
    assert isinstance(nfrc, LinearEmaXSecConfig)
    assert (nfrc.nfrc_weight, nfrc.var_ratio_weight) == (1.0, 0.0)
    signal = {"nfrc_weight", "var_ratio_weight"}
    assert {k: v for k, v in asdict(nfrc).items() if k not in signal} == {
        k: v for k, v in asdict(linear).items() if k not in signal
    }
    # The live book is the ``baseline`` config: its hash, and with it the book, does not change.
    assert compute_config_hash(asdict(variants["baseline"])) == "6eab5c851504"
    # A book without both signals gets no such variant.
    shock = xsmc.XS_SLEEVE_SPECS[1][2]()
    assert set(xsmc.rebalance_shadow_configs(shock)) == {"baseline", "slow4h", "linear_ema"}
