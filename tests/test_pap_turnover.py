"""PAP rotation screening must preserve forced changes and final factor constraints."""

from dataclasses import asdict
from pathlib import Path

import pytest

from hl_quant import hl_promoted_alpha_pool_paper as pap, hl_xsec_alpha_paper as xsec
from hl_quant.alpha.xsec.config import MS_PER_HOUR
from hl_quant.apps.xsec.intents import build_intents
from hl_quant.apps.xsec.rebalance import RebalancePlan
from hl_quant.apps.xsec.valuation import Valuation


@pytest.mark.parametrize("selective,forced,expected", [(False, False, 4), (True, True, 4), (True, False, 2)])
def test_pap_discretionary_openings_only(tmp_path: Path, monkeypatch, selective, forced, expected):
    cfg = pap.default_promoted_alpha_pool_config(selective_rotations=selective, idle_cash_lending_apr_pct=0.0)
    assert ("minor_rotation_edge_cost_ratio" in asdict(cfg)) == selective
    now = 500_000 * MS_PER_HOUR
    ctxs = {c: dict(mark_px=100, impact_spread_bps=6, oi_usd=50e6, day_vol_usd=50e6) for c in "ABCD"}

    def model(*, now_ms, **kwargs):
        weights = {"A": 0.08, "B": -0.08}
        if now_ms > now:
            weights.update(C=0.02, D=-0.02)
        return weights, {
            "scores": {"A": 0.02, "B": -0.02, "C": 0.001, "D": -0.001},
            "vols": dict.fromkeys(ctxs, 0.01),
            "betas": dict.fromkeys(ctxs, 1.0),
        }

    monkeypatch.setattr(xsec, "compute_xsec_target_weights", model)
    kwargs = dict(state_dir=tmp_path, cfg=cfg, live_ctxs=ctxs, candles_by_coin={})
    first = pap.run_promoted_alpha_pool_paper_tick(now_ms=now, **kwargs)
    assert set(first["state"]["positions"]) == {"A", "B"}
    result = pap.run_promoted_alpha_pool_paper_tick(now_ms=now + 6 * MS_PER_HOUR, force_rebalance=forced, **kwargs)
    state = result["state"]
    assert len(state["positions"]) == expected
    assert state["post_fill_neutrality"]["ok"]
    assert state["latent_target_weights"]["C"] == pytest.approx(0.02)
    if expected == 2:
        assert result["tick"]["tick_costs_usd"] == 0
        assert state["last_signal_meta"]["pap_filtered_coins"] == ["C", "D"]
        assert state["last_signal_meta"]["pap_estimated_cost_saved_usd"] == pytest.approx(0.60, abs=0.0001)
    assert pap.run_promoted_alpha_pool_paper_tick(now_ms=now + 6 * MS_PER_HOUR, **kwargs)["skipped"]


@pytest.mark.parametrize("case", ["flip", "hedge", "beta", "dd", "dvol", "drift", "strong"])
def test_pap_never_blocks_close_or_increases_factor_risk(case):
    cfg = pap.default_promoted_alpha_pool_config(selective_rotations=True)
    held = {"A": 3500, "B": -3500, "C": -500, "D": 500}
    targets = {"A": 3000, "B": -3000, "C": 500, "D": -500}
    if case == "hedge":
        targets["BTC"] = targets.pop("D")
        targets["D"] = 0.0
    betas = dict.fromkeys(targets, 1.0)
    if case == "beta":
        # New entries offset the beta of the existing basket. Dropping both
        # would increase beta despite leaving net dollar exposure unchanged.
        betas.update(A=1.1, D=1.6)
    meta = dict(
        scores={"A": 1, "B": -1, "C": 0.01, "D": -0.01},
        vols=dict.fromkeys(targets, 0.01),
        dvol_guard={"active": case == "dvol"},
    )
    if case == "strong":
        meta["scores"].update(C=1, D=-1)
    val = Valuation(
        positions={c: {"signed_notional_usd": v} for c, v in held.items()},
        prev_equity=50_000,
        prev_swept=0,
        prev_last_idle_ms=0,
        eff_idle_apr_pct=0,
        tick_idle_yield_usd=0,
        btc_px_now=0,
        tick_price_pnl=0,
        tick_funding_pnl=0,
        tick_costs=0,
        trade_rows=[],
        closed_returns_bps=[],
        nav_guard_triggered=False,
        fresh_betas=betas,
        mid_equity=50_000,
        dd_cur=11 if case == "dd" else 0,
    )
    plan = RebalancePlan(True, case == "drift", True, False, 0, meta, dict(targets), list(targets))
    plan.allow_selective_rotation = True
    intents = build_intents(ts_ms=1, ctxs={}, cfg=cfg, valuation=val, rebalance=plan)
    expected = {**targets, "C": 0, "D": 0} if case == "flip" else targets
    assert plan.exec_planned_targets == expected
    assert {i.coin: i.target_signed_notional_usd for i in intents} == expected


def test_pap_stop_bypasses_discretionary_filter(monkeypatch, tmp_path):
    cfg = pap.default_promoted_alpha_pool_config(selective_rotations=True, idle_cash_lending_apr_pct=0.0)
    now = 500_000 * MS_PER_HOUR
    ctxs = {c: dict(mark_px=100, impact_spread_bps=6, oi_usd=50e6, day_vol_usd=50e6) for c in "ABCD"}
    monkeypatch.setattr(
        xsec,
        "compute_xsec_target_weights",
        lambda **_: ({"A": 0.08, "B": -0.08, "C": 0.08, "D": -0.08}, {"betas": dict.fromkeys(ctxs, 1.0)}),
    )
    kwargs = dict(state_dir=tmp_path, cfg=cfg, live_ctxs=ctxs, candles_by_coin={})
    pap.run_promoted_alpha_pool_paper_tick(now_ms=now, **kwargs)
    monkeypatch.setattr(
        "hl_quant.apps.xsec.intents.filter_minor_rotations", lambda *_: pytest.fail("filter ran during stop")
    )
    ctxs["A"]["mark_px"] = 80
    result = pap.run_promoted_alpha_pool_paper_tick(now_ms=now + 6 * MS_PER_HOUR, **kwargs)
    assert "A" not in result["state"]["positions"]
    assert result["state"]["stop_loss_triggers_count"] == 1
