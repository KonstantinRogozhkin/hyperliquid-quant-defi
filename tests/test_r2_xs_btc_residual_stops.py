"""Black-box acceptance & regression tests for R2: XS BTC-residual stops & A-B4..A-B12."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_rl_alpha_ensemble as rla
from hl_quant import hl_xs_clv_pressure_paper as xclv
from hl_quant import hl_xs_funding_shock_paper as xsfs
from hl_quant import hl_xs_funding_vr_paper as xfvr
from hl_quant import hl_xs_meta_combiner as xsmc
from hl_quant import hl_xs_session_vol_paper as xssv
from hl_quant import hl_xsec_alpha_paper as xsec
from scripts.analytics import run_hl_xsec_alpha_paper_tick as xsec_cli


def _make_xs_market(
    *,
    now_ms: int,
    n_hours: int = 200,
    seed: int = 101,
    btc_px_base: float = 100_000.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    rng = np.random.default_rng(seed)
    hour_ms = 3_600_000
    base_hour = ((now_ms // hour_ms) - n_hours) * hour_ms
    coins = ["BTC", "ETH", "SOL", "HYPE", "LINK", "AAVE", "SUI", "DOGE", "XRP", "BNB", "NEAR", "ZEC"]
    live_ctxs: dict[str, dict[str, Any]] = {}
    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}

    btc_r = rng.normal(0.0, 0.004, size=n_hours)
    for coin in coins:
        base = btc_px_base if coin == "BTC" else 100.0
        idio = np.zeros(n_hours) if coin == "BTC" else rng.normal(0.0, 0.004, size=n_hours)
        px = base * np.exp(np.cumsum(btc_r + idio))
        bars = []
        f_rows = []
        for i in range(n_hours):
            t_o = base_hour + i * hour_ms
            bars.append({"t": t_o, "T": t_o + hour_ms - 1, "c": float(px[i]), "h": float(px[i] * 1.002), "l": float(px[i] * 0.998), "o": float(px[i]), "v": 100_000.0})
            f_rows.append({"time": t_o + hour_ms, "fundingRate": 0.00001})
        candles_by_coin[coin] = bars
        funding_by_coin[coin] = f_rows
        live_ctxs[coin] = {
            "mark_px": float(px[-1]),
            "oracle_px": float(px[-1]),
            "oi_usd": 50_000_000.0 if coin != "BTC" else 2_000_000_000.0,
            "day_vol_usd": 40_000_000.0 if coin != "BTC" else 5_000_000_000.0,
            "funding_hourly": 0.00001,
            "impact_spread_bps": 4.0,
        }
    return live_ctxs, candles_by_coin, funding_by_coin


def _seed_xs_state(
    state_dir: Path,
    *,
    t0: int,
    positions: dict[str, dict[str, Any]],
    equity_usd: float = 50_000.0,
    last_rebalance_ms: int | None = None,
    config_hash: str | None = None,
) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    locked = sum(abs(float(p.get("signed_notional_usd", 0.0))) for p in positions.values()) / 3.0
    state: dict[str, Any] = {
        "starting_capital_usd": equity_usd,
        "equity_usd": equity_usd,
        "free_cash_usd": round(equity_usd - locked, 2),
        "margin_locked_usd": round(locked, 2),
        "hwm_equity_usd": equity_usd,
        "max_dd_pct": 0.0,
        "last_tick_ms": t0,
        "last_rebalance_ms": t0 if last_rebalance_ms is None else last_rebalance_ms,
        "rebalance_count": 1,
        "closed_trades_count": 0,
        "closed_trade_returns_bps": [],
        "positions": positions,
    }
    if config_hash:
        state["config_hash"] = config_hash
    (state_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def test_all_five_xs_sleeves_and_rl_ensemble_default_stop_loss_1200_bps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 5 XS sleeves & run_hl_xsec_alpha_paper_tick --rl-ensemble default to per_coin_stop_loss_bps = 1200.0 (A-B4)."""
    assert xsec.XSecAlphaConfig().per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert xsec.default_rl_alpha_ensemble_config().per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert xclv.default_xs_clv_pressure_config().per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert xsfs.default_xs_funding_shock_config().per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert xfvr.default_xs_funding_vr_config().per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert xssv.default_xs_session_vol_config().per_coin_stop_loss_bps == pytest.approx(1200.0)

    captured: dict[str, Any] = {}

    def _fake_run(_client: Any, *, state_dir: Path, cfg: xsec.XSecAlphaConfig, **_kwargs: Any) -> dict[str, Any]:
        captured["cfg"] = cfg
        return {
            "skipped": False,
            "summary": {
                "equity_usd": 50_000.0,
                "return_pct": 0.0,
                "net_pnl_usd": 0.0,
                "open_positions": 0,
                "gross_leverage": 0.0,
                "net_btc_beta": 0.0,
                "funding_pnl_usd": 0.0,
                "price_pnl_usd": 0.0,
                "costs_usd": 0.0,
                "reserve_yield_usd": 0.0,
                "max_dd_pct": 0.0,
                "rebalance_count": 0,
                "closed_trades_count": 0,
                "win_rate_pct": 0.0,
            },
        }

    monkeypatch.setattr(xsec, "run_xsec_alpha_paper_tick", _fake_run)
    runner = CliRunner()
    res = runner.invoke(
        xsec_cli.app,
        ["--state-dir", str(tmp_path / "xs_rl"), "--rl-ensemble"],
    )
    assert res.exit_code == 0, res.output
    cfg = captured["cfg"]
    assert cfg.use_rl_alpha_ensemble is True
    assert cfg.per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert cfg.target_gross_leverage == pytest.approx(1.8)
    assert cfg.rebalance_interval_hours == pytest.approx(6.0)
    assert cfg.weight_ema_alpha == pytest.approx(0.55)
    assert cfg.margin_buffer_share == pytest.approx(0.02)
    assert cfg.per_coin_stop_cooldown_hours == pytest.approx(4.0)


@pytest.mark.parametrize("btc_move_pct", [0.05, -0.05, 0.15, -0.15])
def test_btc_residual_stop_avoids_false_stop_on_hedged_btc_moves(tmp_path: Path, btc_move_pct: float) -> None:
    """When BTC and beta=1.0 alt move together (+5%/-5% or even +/-15%), residual loss ~0 -> NO false stop-out."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    ctxs, candles, fund = _make_xs_market(now_ms=t1, n_hours=80, seed=7)
    btc_entry = 100_000.0
    btc_now = btc_entry * (1.0 + btc_move_pct)
    eth_entry = 2_000.0
    eth_now = eth_entry * (1.0 + btc_move_pct)
    sol_entry = 100.0
    sol_now = sol_entry * (1.0 + btc_move_pct)

    ctxs["BTC"]["mark_px"] = btc_now
    ctxs["ETH"]["mark_px"] = eth_now
    ctxs["SOL"]["mark_px"] = sol_now

    # Long ETH and Short SOL (so whichever way BTC moves, one leg's RAW return is -500 or -1500 bps!)
    positions = {
        "ETH": {
            "coin": "ETH",
            "side": "long",
            "qty": 5.0,
            "entry_px": eth_entry,
            "last_mark_px": eth_entry,
            "entry_btc_px": btc_entry,
            "last_btc_px": btc_entry,
            "notional_usd": 10_000.0,
            "signed_notional_usd": 10_000.0,
            "btc_beta": 1.0,
            "opened_ms": t0,
            "last_accrual_ms": t0,
            "cum_price_pnl_usd": 0.0,
            "cum_resid_price_pnl_usd": 0.0,
            "cum_funding_usd": 0.0,
            "cum_cost_usd": 1.5,
        },
        "SOL": {
            "coin": "SOL",
            "side": "short",
            "qty": -100.0,
            "entry_px": sol_entry,
            "last_mark_px": sol_entry,
            "entry_btc_px": btc_entry,
            "last_btc_px": btc_entry,
            "notional_usd": 10_000.0,
            "signed_notional_usd": -10_000.0,
            "btc_beta": 1.0,
            "opened_ms": t0,
            "last_accrual_ms": t0,
            "cum_price_pnl_usd": 0.0,
            "cum_resid_price_pnl_usd": 0.0,
            "cum_funding_usd": 0.0,
            "cum_cost_usd": 1.5,
        },
    }
    state_dir = tmp_path / f"xs_btc_move_{btc_move_pct}"
    _seed_xs_state(state_dir, t0=t0, positions=positions, equity_usd=50_000.0)

    cfg = xsec.XSecAlphaConfig(
        rebalance_interval_hours=24.0,
        max_tick_nav_jump_pct=50.0,
        idle_cash_lending_apr_pct=0.0,
    )
    # Pass candles={} so fresh_betas don't overwrite pos["btc_beta"] = 1.0
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin={},
        funding_by_coin=fund,
        exit_only=True,
    )
    assert "ETH" in res["state"]["positions"]
    assert "SOL" in res["state"]["positions"]
    assert res["state"].get("stop_loss_triggers_count", 0) == 0


def test_btc_residual_stop_triggers_on_idiosyncratic_loss_and_backfills_legacy_entry_btc_px(
    tmp_path: Path,
) -> None:
    """-1250 bps idiosyncratic loss triggers per_coin_stop_loss; legacy missing entry_btc_px backfills safely."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    ctxs, candles, fund = _make_xs_market(now_ms=t1, n_hours=80, seed=19)
    # Set BTC candle bar at opened_ms (t0 - 2h) to 95_000.0
    btc_bars = candles["BTC"]
    opened_ms = int(btc_bars[-3]["t"])
    btc_bars[-3]["c"] = 95_000.0
    btc_now = 95_000.0
    ctxs["BTC"]["mark_px"] = btc_now

    # Legacy position missing entry_btc_px; ETH drops -12.5% (-1250 bps) while BTC is flat -> triggers stop
    eth_entry = 2_000.0
    eth_now = eth_entry * (1.0 - 0.125)
    ctxs["ETH"]["mark_px"] = eth_now
    ctxs["SOL"]["mark_px"] = 100.0

    positions = {
        "ETH": {
            "coin": "ETH",
            "side": "long",
            "qty": 5.0,
            "entry_px": eth_entry,
            "last_mark_px": eth_entry,
            # entry_btc_px intentionally omitted (legacy position)
            "notional_usd": 10_000.0,
            "signed_notional_usd": 10_000.0,
            "btc_beta": 1.0,
            "opened_ms": opened_ms,
            "last_accrual_ms": t0,
            "cum_price_pnl_usd": 0.0,
            "cum_funding_usd": 0.0,
            "cum_cost_usd": 1.5,
        },
        "SOL": {
            "coin": "SOL",
            "side": "short",
            "qty": -100.0,
            "entry_px": 100.0,
            "last_mark_px": 100.0,
            # Also missing entry_btc_px -> should survive and persist entry_btc_px=95000.0
            "notional_usd": 10_000.0,
            "signed_notional_usd": -10_000.0,
            "btc_beta": 1.0,
            "opened_ms": opened_ms,
            "last_accrual_ms": t0,
            "cum_price_pnl_usd": 0.0,
            "cum_funding_usd": 0.0,
            "cum_cost_usd": 1.5,
        },
    }
    state_dir = tmp_path / "xs_idio_stop"
    _seed_xs_state(state_dir, t0=t0, positions=positions, equity_usd=50_000.0)

    cfg = xsec.XSecAlphaConfig(
        rebalance_interval_hours=24.0,
        max_tick_nav_jump_pct=50.0,
        idle_cash_lending_apr_pct=0.0,
    )
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin={"BTC": btc_bars},
        funding_by_coin=fund,
        exit_only=True,
    )
    assert "ETH" not in res["state"]["positions"]
    assert res["state"]["stop_loss_triggers_count"] == 1
    assert any(tr["coin"] == "ETH" and tr["exit_reason"] == "per_coin_stop_loss" for tr in res["trades"])
    assert "SOL" in res["state"]["positions"]
    assert res["state"]["positions"]["SOL"]["entry_btc_px"] == pytest.approx(95_000.0)

    # Also verify fallback when candles["BTC"] is absent completely
    state_dir_nobtc = tmp_path / "xs_nobtc_candles"
    _seed_xs_state(
        state_dir_nobtc,
        t0=t0,
        positions={"SOL": dict(positions["SOL"])},
        equity_usd=50_000.0,
    )
    res_nb = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir_nobtc,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin={},
        funding_by_coin=fund,
        exit_only=True,
    )
    assert res_nb["state"]["positions"]["SOL"]["entry_btc_px"] == pytest.approx(btc_now)


def test_same_side_trim_scales_cum_fields_without_phantom_stop_or_distorted_return(tmp_path: Path) -> None:
    """A-B5: same-side trim scales cum_* proportionally without folding trim exit fee into surviving cum_cost_usd."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    ctxs, candles, fund = _make_xs_market(now_ms=t1, n_hours=80, seed=31)
    ctxs["BTC"]["mark_px"] = 100_000.0
    ctxs["ETH"]["mark_px"] = 105.0  # Profitable (+500 bps)
    ctxs["ETH"]["funding_hourly"] = 0.0
    ctxs["SOL"]["mark_px"] = 100.0
    fund_zero = {c: [] for c in ctxs}

    positions = {
        "ETH": {
            "coin": "ETH",
            "side": "long",
            "qty": 100.0,
            "entry_px": 100.0,
            "last_mark_px": 105.0,
            "entry_btc_px": 100_000.0,
            "last_btc_px": 100_000.0,
            "notional_usd": 10_500.0,
            "signed_notional_usd": 10_500.0,
            "btc_beta": 1.0,
            "opened_ms": t0 - 10 * 3_600_000,
            "last_accrual_ms": t0,
            "cum_price_pnl_usd": 500.0,
            "cum_resid_price_pnl_usd": 500.0,
            "cum_funding_usd": 20.0,
            "cum_cost_usd": 5.0,
            "cum_fee_usd": 3.0,
            "cum_slippage_usd": 2.0,
            "entry_fee_usd": 3.0,
            "entry_slippage_usd": 2.0,
        },
    }
    state_dir = tmp_path / "xs_trim_ab5"
    _seed_xs_state(state_dir, t0=t0, positions=positions, equity_usd=50_000.0)

    cfg = xsec.XSecAlphaConfig(
        use_maker_alo=False,
        taker_fee_bps=10.0,
        min_slippage_bps=5.0,
        idle_cash_lending_apr_pct=0.0,
        rebalance_interval_hours=24.0,
    )
    plan = xsec.plan_xsec_alpha_tick_intents(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin={},
        funding_by_coin=fund_zero,
        exit_only=True,
    )
    plan["exec_planned_targets"] = {"ETH": 1_050.0}  # 90% trim: 10_500 -> 1_050 (keep_ratio = 0.1)
    plan["exec_valid_coins"] = ["ETH"]
    plan["did_rebalance"] = True
    res = xsec.apply_xsec_alpha_fills(plan)
    pos_after = res["state"]["positions"]["ETH"]
    # keep_ratio = 0.1 -> cum_price_pnl = 50.0, cum_funding = 2.0, cum_cost = 0.5 (NOT polluted by trim exit fee!)
    assert pos_after["cum_price_pnl_usd"] == pytest.approx(50.0, abs=1e-3)
    assert pos_after["cum_resid_price_pnl_usd"] == pytest.approx(50.0, abs=1e-3)
    assert pos_after["cum_funding_usd"] == pytest.approx(2.0, abs=1e-3)
    assert pos_after["cum_cost_usd"] == pytest.approx(0.5, abs=1e-3)
    assert pos_after["net_pnl_usd"] == pytest.approx(51.5, abs=1e-3)

    # Subsequent tick with flat marks MUST NOT phantom stop-out ETH
    _seed_xs_state(
        state_dir,
        t0=t1,
        positions=res["state"]["positions"],
        equity_usd=res["state"]["equity_usd"],
        last_rebalance_ms=t1,
    )
    res_next = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=xsec.XSecAlphaConfig(rebalance_interval_hours=24.0, idle_cash_lending_apr_pct=0.0),
        now_ms=t1 + 3_600_000,
        live_ctxs=ctxs,
        candles_by_coin={},
        funding_by_coin=fund,
        exit_only=True,
    )
    assert "ETH" in res_next["state"]["positions"]
    assert res_next["state"].get("stop_loss_triggers_count", 0) == 0


def test_same_side_add_vwap_updates_entry_px_and_entry_btc_px(tmp_path: Path) -> None:
    """A-B6: same-side add updates entry_px & entry_btc_px by quantity-weighted VWAP."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000
    ctxs, _candles, fund = _make_xs_market(now_ms=t1, n_hours=80, seed=41)
    ctxs["BTC"]["mark_px"] = 120_000.0
    ctxs["ETH"]["mark_px"] = 200.0

    positions = {
        "ETH": {
            "coin": "ETH",
            "side": "long",
            "qty": 10.0,  # $2000 at cur_px=200
            "entry_px": 100.0,
            "last_mark_px": 200.0,
            "entry_btc_px": 80_000.0,
            "last_btc_px": 120_000.0,
            "notional_usd": 2_000.0,
            "signed_notional_usd": 2_000.0,
            "btc_beta": 1.0,
            "opened_ms": t0,
            "last_accrual_ms": t0,
            "cum_price_pnl_usd": 1_000.0,
            "cum_resid_price_pnl_usd": 500.0,
            "cum_funding_usd": 0.0,
            "cum_cost_usd": 1.0,
        }
    }
    state_dir = tmp_path / "xs_add_ab6"
    _seed_xs_state(state_dir, t0=t0, positions=positions, equity_usd=50_000.0)

    cfg = xsec.XSecAlphaConfig(idle_cash_lending_apr_pct=0.0, rebalance_interval_hours=24.0)
    plan = xsec.plan_xsec_alpha_tick_intents(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin={},
        funding_by_coin=fund,
        exit_only=True,
    )
    plan["exec_planned_targets"] = {"ETH": 6_000.0}  # new_qty = 30.0 (+20.0 added at cur_px=200, btc=120k)
    plan["exec_valid_coins"] = ["ETH"]
    plan["did_rebalance"] = True
    res = xsec.apply_xsec_alpha_fills(plan)
    pos_after = res["state"]["positions"]["ETH"]
    # VWAP entry_px = (10*100 + 20*200) / 30 = 5000 / 30 = 166.6667
    # VWAP entry_btc_px = (10*80000 + 20*120000) / 30 = 3_200_000 / 30 = 106666.6667
    assert pos_after["entry_px"] == pytest.approx((10.0 * 100.0 + 20.0 * 200.0) / 30.0, rel=1e-6)
    assert pos_after["entry_btc_px"] == pytest.approx((10.0 * 80_000.0 + 20.0 * 120_000.0) / 30.0, rel=1e-6)


def test_rl_alpha_ensemble_epoch_hour_schedule_invariance_and_00_funding_alignment() -> None:
    """A-B7 & A-B8: UTC epoch-hour schedule invariant to window start; :00 funding alignment preserved."""
    rng = np.random.default_rng(77)
    n_hours = 1800
    hour_ms = 3_600_000
    t_start = (1_700_000_000_000 // hour_ms) * hour_ms
    idx_full = pd.date_range(pd.Timestamp(t_start, unit="ms", tz="UTC"), periods=n_hours, freq="1h")
    coins = ["BTC", "ETH", "SOL", "HYPE", "LINK", "AAVE", "SUI", "DOGE"]

    btc_r = rng.normal(0.0, 0.005, size=n_hours)
    close_cols = {}
    rate_cols = {}
    ntl_cols = {}
    for j, c in enumerate(coins):
        r_c = btc_r + (0.0 if c == "BTC" else rng.normal(0.0, 0.006, size=n_hours))
        close_cols[c] = 100.0 * np.exp(np.cumsum(r_c))
        rate_cols[c] = rng.normal(0.0001 * (j - 3.5), 0.0002, size=n_hours)
        ntl_cols[c] = np.full(n_hours, 25_000_000.0)

    close_df = pd.DataFrame(close_cols, index=idx_full)
    rate_df = pd.DataFrame(rate_cols, index=idx_full)
    ntl_df = pd.DataFrame(ntl_cols, index=idx_full)

    # Shift window start by 5 hours (so positional bar indices shift, but UTC epoch_hours stay identical)
    shift = 5
    # Verify Champion #1 (rolling windows only, exact UTC epoch_hours % rebal_h == 0) is non-trivial & invariant
    w_c1_full = rla.compute_crowded_shock_rev12_weights(close_df, rate_df, ntl_df)
    w_c1_shift = rla.compute_crowded_shock_rev12_weights(
        close_df.iloc[shift:], rate_df.iloc[shift:], ntl_df.iloc[shift:]
    )
    assert w_c1_full.abs().to_numpy().max() > 0.05
    assert np.allclose(w_c1_full.iloc[-10:].to_numpy(), w_c1_shift.iloc[-10:].to_numpy(), atol=1e-9)

    # Verify Champion #2 (funding breadth risk) produces non-zero weights & consistent DatetimeIndex across units
    w_c2_full = rla.compute_funding_breadth_risk_weights(close_df, rate_df, ntl_df)
    assert w_c2_full.abs().to_numpy().max() > 0.05
    for unit in ("s", "ms", "us", "ns"):
        idx_u = idx_full.as_unit(unit)
        eh_u = rla._index_epoch_hours(idx_u)
        assert np.array_equal(eh_u, rla._index_epoch_hours(idx_full))
        w_u = rla.compute_funding_breadth_risk_weights(
            close_df.set_axis(idx_u, axis=0),
            rate_df.set_axis(idx_u, axis=0),
            ntl_df.set_axis(idx_u, axis=0),
        )
        assert np.allclose(w_u.to_numpy(), w_c2_full.to_numpy(), atol=1e-12)

    # Verify Champion #4 (staggered cohorts at epoch_hours % hold_h == phase) rebalances on exact same UTC timestamps
    w_c4_full = rla.compute_divergence_activity_staggered_weights(close_df, rate_df, ntl_df)
    w_c4_shift = rla.compute_divergence_activity_staggered_weights(
        close_df.iloc[shift:], rate_df.iloc[shift:], ntl_df.iloc[shift:]
    )
    chg_full = w_c4_full.iloc[-48:].diff().abs().sum(axis=1) > 1e-8
    chg_shift = w_c4_shift.iloc[-48:].diff().abs().sum(axis=1) > 1e-8
    assert len(chg_full.index[chg_full]) > 0
    assert list(chg_full.index[chg_full]) == list(chg_shift.index[chg_shift])
    # And full ensemble is non-trivial & matches on tail within tiny EWM warmup decay
    w_full, _ = rla.compute_rl_alpha_ensemble_weights(close_df, rate_df, ntl_df)
    w_shifted, _ = rla.compute_rl_alpha_ensemble_weights(
        close_df.iloc[shift:], rate_df.iloc[shift:], ntl_df.iloc[shift:]
    )
    assert w_full.abs().to_numpy().max() > 0.05
    assert np.allclose(w_full.iloc[-1].to_numpy(), w_shifted.iloc[-1].to_numpy(), atol=0.01)

    # A-B8: _build_live_wide_frames maps :00 funding settlement at now_ms = XX:05:00 onto closed (XX-1):00 candle
    now_ms = t_start + 10 * hour_ms + 300_000  # 10:05:00
    candles_by_coin: dict[str, list[dict[str, Any]]] = {"ETH": [], "BTC": []}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {"ETH": [], "BTC": []}
    for i in range(10):
        t_o = t_start + i * hour_ms
        t_settle = t_o + hour_ms  # :00 settlement at end of bar
        for c in ("BTC", "ETH"):
            candles_by_coin[c].append({"t": t_o, "T": t_o + hour_ms - 1, "c": 100.0 + i, "v": 1000.0})
            funding_by_coin[c].append({"time": t_settle, "fundingRate": 0.0005 if (i == 9 and c == "ETH") else 0.0001})

    c_df, r_df, _n_df = rla._build_live_wide_frames(
        candles_by_coin, funding_by_coin, eligible_coins=["BTC", "ETH"], now_ms=now_ms
    )
    last_bar_open = t_start + 9 * hour_ms
    assert last_bar_open in c_df.index
    assert r_df.loc[last_bar_open, "ETH"] == pytest.approx(0.0005)


def test_xs_rebalance_cron_jitter_tolerance_and_exit_only_stop_recenter_and_dust_delta(
    tmp_path: Path,
) -> None:
    """A-B9 (cron jitter), A-B10 (exit_only stop-loss trim-only recenter), A-B11 (_suppress_dust_resizes 0.75%)."""
    # A-B9: rebalance_interval_hours=6.0 triggers at 6h - 4m (inside 5m jitter tolerance)
    t0 = 1_700_000_000_000
    t_jitter = t0 + 6 * 3_600_000 - 240_000  # 5h56m
    ctxs, candles, fund = _make_xs_market(now_ms=t_jitter, n_hours=190, seed=55)
    state_dir_j = tmp_path / "xs_jitter"
    _seed_xs_state(state_dir_j, t0=t0, positions={}, equity_usd=50_000.0, last_rebalance_ms=t0)
    cfg_j = xsec.XSecAlphaConfig(rebalance_interval_hours=6.0, idle_cash_lending_apr_pct=0.0)
    res_j = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir_j,
        cfg=cfg_j,
        now_ms=t_jitter,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=fund,
    )
    assert res_j["state"]["rebalance_count"] == 2

    # A-B10: exit_only=True stop-loss triggers trim-only recenter on surviving legs (never expands/opens)
    t1 = t0 + 3_600_000
    ctxs_sl, _c_sl, fund_sl = _make_xs_market(now_ms=t1, n_hours=80, seed=61)
    ctxs_sl["BTC"]["mark_px"] = 100_000.0
    ctxs_sl["ETH"]["mark_px"] = 85.0   # -1500 bps -> stopped out!
    ctxs_sl["SOL"]["mark_px"] = 100.0
    ctxs_sl["HYPE"]["mark_px"] = 100.0

    pos_sl = {
        "ETH": {
            "coin": "ETH", "side": "long", "qty": 100.0, "entry_px": 100.0, "last_mark_px": 100.0,
            "entry_btc_px": 100_000.0, "last_btc_px": 100_000.0,
            "notional_usd": 10_000.0, "signed_notional_usd": 10_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 0.0, "cum_funding_usd": 0.0, "cum_cost_usd": 1.0,
        },
        "HYPE": {
            "coin": "HYPE", "side": "long", "qty": 100.0, "entry_px": 100.0, "last_mark_px": 100.0,
            "entry_btc_px": 100_000.0, "last_btc_px": 100_000.0,
            "notional_usd": 10_000.0, "signed_notional_usd": 10_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 0.0, "cum_funding_usd": 0.0, "cum_cost_usd": 1.0,
        },
        "SOL": {
            "coin": "SOL", "side": "short", "qty": -200.0, "entry_px": 100.0, "last_mark_px": 100.0,
            "entry_btc_px": 100_000.0, "last_btc_px": 100_000.0,
            "notional_usd": 20_000.0, "signed_notional_usd": -20_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 0.0, "cum_funding_usd": 0.0, "cum_cost_usd": 1.0,
        },
    }
    state_dir_sl = tmp_path / "xs_exit_only_recenter"
    _seed_xs_state(state_dir_sl, t0=t0, positions=pos_sl, equity_usd=50_000.0, last_rebalance_ms=t0)
    res_sl = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir_sl,
        cfg=xsec.XSecAlphaConfig(rebalance_interval_hours=24.0, max_tick_nav_jump_pct=50.0, idle_cash_lending_apr_pct=0.0),
        now_ms=t1,
        live_ctxs=ctxs_sl,
        candles_by_coin={},
        funding_by_coin=fund_sl,
        exit_only=True,
    )
    assert "ETH" not in res_sl["state"]["positions"]
    # Surviving SOL short ($20k) vs HYPE long ($10k) was unbalanced by $10k (20% of $50k equity) -> SOL must trim down!
    sol_after = abs(res_sl["state"]["positions"]["SOL"]["signed_notional_usd"])
    hype_after = abs(res_sl["state"]["positions"]["HYPE"]["signed_notional_usd"])
    assert sol_after < 20_000.0
    assert hype_after <= 10_000.0 + 1e-6  # exit_only never expands existing legs
    assert abs(res_sl["state"]["positions"]["SOL"]["signed_notional_usd"] + res_sl["state"]["positions"]["HYPE"]["signed_notional_usd"]) / res_sl["state"]["equity_usd"] <= 0.025

    # A-B11: _suppress_dust_resizes respects 0.75% net delta (does NOT suppress a $30 delta when post-suppress net > 0.75% * eq)
    eq_ab11 = 10_000.0  # 0.75% = $75; 2.0% = $200
    pos_ab11 = {
        "ETH": {"signed_notional_usd": 5_000.0, "btc_beta": 1.0},
        "SOL": {"signed_notional_usd": -4_900.0, "btc_beta": 1.0},  # net = +100 (1.0% > 0.75%)
    }
    planned_ab11 = {
        "ETH": 4_960.0,   # -$40 resize (< $50 min_rebalance_notional_usd)
        "SOL": -4_940.0,  # -$40 resize (< $50) -> net becomes +20 (0.2% <= 0.75%)
    }
    out_ab11 = xsec._suppress_dust_resizes(
        planned_ab11,
        pos_ab11,
        min_rebalance_notional_usd=50.0,
        equity_usd=eq_ab11,
        max_net_dollar_frac=0.0075,
        betas={"ETH": 1.0, "SOL": 1.0},
        max_net_beta=0.05,
    )
    # Must keep at least enough of the dust resizes so |net| / eq <= 0.75% ($75)
    net_after = abs(out_ab11["ETH"] + out_ab11["SOL"])
    assert net_after <= 0.0075 * eq_ab11 + 1e-6


def test_xs_meta_combiner_combined_target_weights_and_cost_reconciliation(tmp_path: Path) -> None:
    """A-B12: hl_xs_meta_combiner emits combined_target_weights and reconciles external_fee_usd vs external_cost_usd."""
    t0 = 1_700_000_000_000
    ctxs, candles, fund = _make_xs_market(now_ms=t0, n_hours=420, seed=88)
    data_root = tmp_path / "paper"

    # Give each of the 5 sleeves clean synthetic config with enough bars (use non-rl for xsec_alpha to avoid long warmup issues or keep rl)
    sleeve_cfgs = {
        "xsec_alpha_paper": xsec.XSecAlphaConfig(strategy_id="xsec_alpha_paper", starting_capital_usd=50_000.0),
        "xs_funding_shock_paper": xsfs.default_xs_funding_shock_config(),
        "xs_session_vol_paper": xssv.default_xs_session_vol_config(),
        "xs_clv_pressure_paper": xclv.default_xs_clv_pressure_config(),
        "xs_funding_vr_paper": xfvr.default_xs_funding_vr_config(),
    }
    res = xsmc.run_xs_meta_combiner_tick(
        data_root=data_root,
        now_ms=t0,
        sleeve_configs=sleeve_cfgs,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=fund,
        force_rebalance=True,
    )
    meta_st = res["state"]
    assert "combined_target_weights" in meta_st
    assert isinstance(meta_st["combined_target_weights"], dict)
    assert len(meta_st["combined_target_weights"]) > 0

    # Reconcile external_fee_usd and external_cost_usd across allocations vs batch summary
    allocs = res["batch"].get("allocations") or []
    sum_alloc_fee = sum(float(a.get("external_fee_usd", 0.0)) for a in allocs)
    sum_alloc_cost = sum(float(a.get("external_cost_usd", 0.0)) for a in allocs)
    assert meta_st["external_fee_usd"] == pytest.approx(sum_alloc_fee, abs=1e-3)
    assert meta_st["external_cost_usd"] == pytest.approx(sum_alloc_cost, abs=1e-3)
    assert meta_st["external_cost_usd"] >= meta_st["external_fee_usd"] - 1e-6

    # Persisted state.json matches returned meta_state
    persisted = json.loads((data_root / "hl_xs_meta_combiner" / "state.json").read_text(encoding="utf-8"))
    assert persisted["combined_target_weights"] == meta_st["combined_target_weights"]
