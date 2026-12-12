"""Stale-loser time stop: legs held >= stale_loser_hours get a tighter hard stop (stale_loser_stop_bps)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_xs_funding_vr_paper as xfvr
from hl_quant import hl_xsec_alpha_paper as xsec
from tests.test_r2_xs_btc_residual_stops import _make_xs_market, _seed_xs_state

HOUR_MS = 3_600_000


def _eth_sol_positions(*, opened_ms: int, eth_entry: float, btc_entry: float) -> dict[str, dict[str, Any]]:
    common = {
        "entry_btc_px": btc_entry,
        "last_btc_px": btc_entry,
        "notional_usd": 10_000.0,
        "btc_beta": 1.0,
        "opened_ms": opened_ms,
        "cum_price_pnl_usd": 0.0,
        "cum_resid_price_pnl_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_cost_usd": 1.5,
    }
    return {
        "ETH": {
            **common,
            "coin": "ETH",
            "side": "long",
            "qty": 10_000.0 / eth_entry,
            "entry_px": eth_entry,
            "last_mark_px": eth_entry,
            "signed_notional_usd": 10_000.0,
        },
        "SOL": {
            **common,
            "coin": "SOL",
            "side": "short",
            "qty": -100.0,
            "entry_px": 100.0,
            "last_mark_px": 100.0,
            "signed_notional_usd": -10_000.0,
        },
    }


def _run(
    tmp_path: Path,
    *,
    name: str,
    age_hours: float,
    eth_loss_frac: float,
    cfg: xsec.XSecAlphaConfig,
) -> dict[str, Any]:
    t1 = 1_700_000_000_000
    t0 = t1 - HOUR_MS
    ctxs, _candles, fund = _make_xs_market(now_ms=t1, n_hours=80, seed=23)
    btc_px = 100_000.0
    eth_entry = 2_000.0
    ctxs["BTC"]["mark_px"] = btc_px
    ctxs["ETH"]["mark_px"] = eth_entry * (1.0 - eth_loss_frac)
    ctxs["SOL"]["mark_px"] = 100.0
    positions = _eth_sol_positions(
        opened_ms=int(t1 - age_hours * HOUR_MS), eth_entry=eth_entry, btc_entry=btc_px
    )
    for p in positions.values():
        p["last_accrual_ms"] = t0
    state_dir = tmp_path / name
    _seed_xs_state(state_dir, t0=t0, positions=positions, equity_usd=50_000.0)
    return xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin={},
        funding_by_coin=fund,
        exit_only=True,
    )


def _cfg(**overrides: Any) -> xsec.XSecAlphaConfig:
    base: dict[str, Any] = {
        "rebalance_interval_hours": 24.0,
        "max_tick_nav_jump_pct": 50.0,
        "idle_cash_lending_apr_pct": 0.0,
    }
    base.update(overrides)
    return xsec.XSecAlphaConfig(**base)


def test_defaults_enable_48h_600bps_stale_loser_stop_on_every_xs_sleeve() -> None:
    cfg = xsec.XSecAlphaConfig()
    assert cfg.stale_loser_hours == pytest.approx(48.0)
    assert cfg.stale_loser_stop_bps == pytest.approx(600.0)
    assert cfg.per_coin_stop_loss_bps == pytest.approx(1200.0)
    vr = xfvr.default_xs_funding_vr_config()
    assert vr.stale_loser_hours == pytest.approx(48.0)
    assert vr.stale_loser_stop_bps == pytest.approx(600.0)


def test_stale_leg_with_800bps_residual_loss_is_stopped(tmp_path: Path) -> None:
    res = _run(tmp_path, name="stale", age_hours=60.0, eth_loss_frac=0.08, cfg=_cfg())
    st = res["state"]
    assert "ETH" not in st["positions"]
    assert "SOL" in st["positions"]
    assert any(tr["coin"] == "ETH" and tr["exit_reason"] == "per_coin_stop_loss" for tr in res["trades"])
    assert st["stale_loser_stops_count"] == 1
    assert set(st["last_stale_loser_stops"]["coins"]) == {"ETH"}


def test_young_leg_with_same_loss_keeps_the_1200bps_stop(tmp_path: Path) -> None:
    res = _run(tmp_path, name="young", age_hours=10.0, eth_loss_frac=0.08, cfg=_cfg())
    st = res["state"]
    assert "ETH" in st["positions"]
    assert st.get("stop_loss_triggers_count", 0) == 0
    assert st.get("stale_loser_stops_count", 0) == 0


def test_stale_leg_with_small_loss_is_kept(tmp_path: Path) -> None:
    res = _run(tmp_path, name="stale_small", age_hours=120.0, eth_loss_frac=0.03, cfg=_cfg())
    assert "ETH" in res["state"]["positions"]
    assert res["state"].get("stale_loser_stops_count", 0) == 0


@pytest.mark.parametrize("overrides", [{"stale_loser_hours": 0.0}, {"stale_loser_stop_bps": 0.0}])
def test_stale_loser_stop_can_be_disabled(tmp_path: Path, overrides: dict[str, float]) -> None:
    res = _run(tmp_path, name="disabled", age_hours=60.0, eth_loss_frac=0.08, cfg=_cfg(**overrides))
    assert "ETH" in res["state"]["positions"]
    assert res["state"].get("stop_loss_triggers_count", 0) == 0


def test_stale_loser_stop_never_loosens_a_tighter_per_coin_stop(tmp_path: Path) -> None:
    # per_coin_stop_loss_bps=500 already binds for a young leg; the 600 bps stale stop must not loosen it.
    res = _run(
        tmp_path,
        name="tighter_base",
        age_hours=60.0,
        eth_loss_frac=0.055,
        cfg=_cfg(per_coin_stop_loss_bps=500.0, use_vol_scaled_soft_trim=False),
    )
    st = res["state"]
    assert "ETH" not in st["positions"]
    assert st.get("stale_loser_stops_count", 0) == 0
