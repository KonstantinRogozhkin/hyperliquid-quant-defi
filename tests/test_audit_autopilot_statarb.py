from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys

import pytest

from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_stat_arb_paper as sa

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts" / "analytics"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_hl_autopilot_tick as ap_cli  # noqa: E402
import run_hl_stat_arb_paper_tick as sa_cli  # noqa: E402


def test_hlp_lookthrough_caps_spot_perp_and_reallocates() -> None:
    sleeves = {
        "spot_perp_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 1.0,
            "internal_hlp_share": 0.50,
            "returns": [0.001] * 10,
        },
        "cross_dex_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 1.0,
            "returns": [0.001] * 10,
        },
        "stat_arb_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 1.0,
            "returns": [0.001] * 10,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(max_hlp_reserve_weight=0.10, max_single_sleeve_weight=0.40)
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["spot_perp_paper"] <= 0.20 + 1e-4
    look_through = w["hlp_savings_reserve"] + w["spot_perp_paper"] * 0.50
    assert look_through <= cfg.max_hlp_reserve_weight + 1e-4
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)


def test_liquidity_ladder_includes_spot_perp_internal_hlp_share() -> None:
    alloc = {
        "tier0_lending_reserve": 40_000.0,
        "hlp_savings_reserve": 5_000.0,
        "spot_perp_paper": 50_000.0,
    }
    sleeves = {
        "spot_perp_paper": {"deployed_frac": 1.0, "internal_hlp_share": 0.10},
    }
    ll = ap.compute_liquidity_ladder(alloc, sleeves, boros_locked_usd=0.0, cta_gross_leverage=1.0)
    assert ll["t4d_locked_usd"] == pytest.approx(10_000.0, abs=1e-2)
    assert ll["t1h_liquid_usd"] == pytest.approx(45_000.0, abs=1e-2)
    assert ll["t0_instant_usd"] == pytest.approx(40_000.0, abs=1e-2)


def test_observation_idle_sleeve_zeroed_and_all_idle_cash_swept() -> None:
    sleeves = {
        "spot_perp_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.70,
            "returns": [0.001] * 10,
        },
        "cross_dex_paper": {
            "active": True,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "readiness_tier": "Observation",
            "readiness_cap_weight": 0.0,
            "returns": [0.0] * 10,
        },
        "stat_arb_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.80,
            "returns": [0.001] * 10,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(
        enforce_readiness_caps=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["cross_dex_paper"] == 0.0
    # Even with deployed_frac >= 0.50 (0.70 and 0.80), idle cash is swept into tier0_lending_reserve
    assert w["tier0_lending_reserve"] > 0.25
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)


def test_cli_runner_defaults_for_autopilot_and_statarb() -> None:
    ap_sig = inspect.signature(ap_cli.main)
    assert ap_sig.parameters["enforce_readiness_caps"].default.default is True
    assert ap_sig.parameters["rebalance_deadband_pct"].default.default == 10.0
    assert ap_sig.parameters["min_rebalance_interval_hours"].default.default == 24.0
    assert ap_sig.parameters["idle_sleeve_max_deployed_frac"].default.default == 1.0
    assert ap_sig.parameters["cta_short_min_ann_vol"].default.default == 0.35
    assert ap_sig.parameters["cta_short_confirm_z"].default.default == -0.5
    assert ap_sig.parameters["cta_short_trailing_stop_pct"].default.default == 4.0

    sa_sig = inspect.signature(sa_cli.main)
    assert sa_sig.parameters["max_slots"].default.default == 6
    assert sa_sig.parameters["slot_equity_frac"].default.default == 0.12


def test_crisis_cta_short_confirmation_live_rebound_and_trailing_stop() -> None:
    # Low-vol gentle downtrend -> rejected when cta_short_min_ann_vol=0.35
    low_vol_down = [100.0 * (0.998**i) for i in range(60)]
    cfg_confirm = ap.AutopilotConfig(
        cta_short_min_ann_vol=0.35,
        cta_short_confirm_z=-0.5,
        cta_short_trailing_stop_pct=4.0,
    )
    snap_low = ap.compute_crisis_cta_weights({"BTC": low_vol_down}, cfg=cfg_confirm)
    assert snap_low["weights"].get("BTC", 0.0) == 0.0
    assert snap_low["assets"]["BTC"]["short_unconfirmed"] is True

    # High-vol downtrend -> confirmed short
    high_vol_down = []
    px = 100.0
    for i in range(60):
        px *= 0.96 if i % 2 == 0 else 1.015
        high_vol_down.append(px)
    snap_hi = ap.compute_crisis_cta_weights({"BTC": high_vol_down}, cfg=cfg_confirm)
    assert snap_hi["weights"].get("BTC", 0.0) < 0.0

    # Intraday live_marks rebound triggers rebound_guard_active and exits short
    snap_rebound = ap.compute_crisis_cta_weights(
        {"BTC": high_vol_down},
        prev_weights=snap_hi["weights"],
        cfg=cfg_confirm,
        live_marks={"BTC": high_vol_down[-4] * 1.25},
    )
    assert snap_rebound["weights"].get("BTC", 0.0) == 0.0
    assert snap_rebound["assets"]["BTC"]["rebound_guard_active"] is True

    # Per-leg trailing stop (4% above trough) exits short immediately
    trough = high_vol_down[-1] * 0.90
    snap_stop = ap.compute_crisis_cta_weights(
        {"BTC": high_vol_down},
        prev_weights=snap_hi["weights"],
        cfg=cfg_confirm,
        live_marks={"BTC": trough * 1.045},
        short_troughs={"BTC": trough},
    )
    assert snap_stop["weights"].get("BTC", 0.0) == 0.0
    assert snap_stop["assets"]["BTC"]["trailing_stop_guard_active"] is True


def test_pretrade_net_deltas_and_autopilot_cost_discount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    targets = {
        "spot_perp_paper": {"ETH": -10_000.0, "BTC": -5_000.0},
        "crisis_cta": {"ETH": 4_000.0},
    }
    cur = {"ETH": -2_000.0, "BTC": -5_000.0}
    res = pn.compute_pretrade_net_deltas(targets, cur, est_fee_bps=5.0)
    assert res["net_targets_by_coin"]["ETH"] == pytest.approx(-6_000.0)
    assert res["netted_offset_usd"] == pytest.approx(8_000.0)
    assert res["netting_cost_savings_bps"] > 0.0
    eth_order = next(o for o in res["netted_orders"] if o["coin"] == "ETH")
    assert eth_order["side"] == "SELL"
    assert eth_order["delta_usd"] == pytest.approx(-4_000.0)

    # Verify Autopilot discounts rebalance cost when netting_efficiency_pct > 0
    sleeves = {
        "spot_perp_paper": {"active": True, "equity_usd": 100_000.0, "positions_count": 2, "deployed_frac": 1.0, "returns": [0.001] * 10},
        "cross_dex_paper": {"active": True, "equity_usd": 100_000.0, "positions_count": 2, "deployed_frac": 1.0, "returns": [0.001] * 10},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    patch_autopilot(monkeypatch, "collect_desk_sleeve_metrics", lambda data_root, default_hlp_apr_pct=12.0, **kw: sleeves)

    def _run_once(eff_pct: float, sub: str) -> float:
        out_dir = tmp_path / sub
        cfg = ap.AutopilotConfig(rebalance_deadband_pct=3.0, rebalance_cost_bps=20.0)
        t0 = 1_796_000_000_000
        ap.run_autopilot_tick(data_root=tmp_path, state_dir=out_dir, cfg=cfg, now_ms=t0, daily_closes={"BTC": [60_000.0] * 30})
        st = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
        st["sleeve_allocations_usd"]["spot_perp_paper"] += 20_000.0
        st["sleeve_allocations_usd"]["cross_dex_paper"] -= 20_000.0
        st.setdefault("risk_telemetry", {})["netting_efficiency_pct"] = eff_pct
        (out_dir / "state.json").write_text(json.dumps(st), encoding="utf-8")
        prev_cum = float(st.get("cum_rebalance_cost_usd", 0.0))
        r = ap.run_autopilot_tick(
            data_root=tmp_path,
            state_dir=out_dir,
            cfg=cfg,
            now_ms=t0 + 2 * 3_600_000,
            daily_closes={"BTC": [60_000.0] * 30},
        )
        return float(r["state"]["cum_rebalance_cost_usd"]) - prev_cum

    cost_0 = _run_once(0.0, "ap0")
    cost_50 = _run_once(50.0, "ap50")
    assert cost_0 > 0.0
    # Prior-holdings netting_efficiency_pct must NOT discount unrelated rebalance turnover
    assert cost_50 == pytest.approx(cost_0, rel=1e-6)


def test_stat_arb_expanded_pairs_and_equity_proportional_sizing(tmp_path: Path) -> None:
    assert ("AAVE", "UNI") in sa.DEFAULT_PAIRS
    assert ("TAO", "RENDER") in sa.DEFAULT_PAIRS
    assert ("SUI", "SEI") in sa.DEFAULT_PAIRS
    assert ap.DEFAULT_BASE_WEIGHTS["stat_arb_paper"] == pytest.approx(0.22)

    # Create 6 disjoint pairs with |z| >= 2.0 to fill max_slots=6 at 12% equity per slot (~72% utilization)
    pairs = (
        ("ETH", "BTC"),
        ("AVAX", "LINK"),
        ("DOGE", "WIF"),
        ("ARB", "OP"),
        ("AAVE", "UNI"),
        ("TAO", "RENDER"),
    )
    candle_closes: dict[str, list[float]] = {}
    t_start = 1_795_000_000_000
    for a, b in pairs:
        candle_closes[a] = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(62)]
        candle_closes[b] = [100.0 for _ in range(62)]
        candle_closes[a][-1] = 99.4  # z ~ -3.0 (above -stop_z, below -entry_z=-2.0)

    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        max_slots=6,
        slot_equity_frac=0.12,
        per_leg_leverage=2.0,
        stop_z=20.0,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa",
        cfg=cfg,
        pairs=pairs,
        now_ms=t_start + 60 * 3_600_000,
        candle_closes=candle_closes,
        live_marks={c: vals[-1] for c, vals in candle_closes.items()},
        funding_rates_h={},
    )
    st = res["state"]
    assert len(st["positions"]) == 6
    locked = sum(p["margin_locked_usd"] for p in st["positions"].values())
    assert locked == pytest.approx(72_000.0, rel=0.02)
