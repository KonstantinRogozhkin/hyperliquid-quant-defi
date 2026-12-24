"""Regression tests for standalone paper engine accounting, durability, and bounds fixes."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import httpx
import pandas as pd
import pytest

from hl_quant import hl_hyperevm_defi as defi
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick
from hl_quant.apps.crowding_fade import CrowdingFadeConfig, run_crowding_fade_paper_tick
from hl_quant.apps.hip3_equity_rv import Hip3EquityRvConfig, run_hip3_equity_rv_paper_tick
from hl_quant.apps.hip3_tradfi_mm import Hip3TradfiMmConfig, run_hip3_tradfi_mm_paper_tick
from hl_quant.apps.hlp_flow_liq import HlpFlowLiqConfig, run_hlp_flow_liq_paper_tick
from hl_quant.apps.hlp_flow_liq import config as hlp_flow_config
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.apps.options_vrp.pricing import OptionQuote


def _corrupt_and_verify_tick_preservation(ticks_dir: Path, run_fn) -> None:
    ticks_path = ticks_dir / "ticks.parquet"
    assert ticks_path.is_file()
    corrupt_bytes = b"not-a-valid-parquet-file-payload"
    ticks_path.write_bytes(corrupt_bytes)
    run_fn()
    backups = list(ticks_dir.glob("ticks.parquet.corrupt.*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == corrupt_bytes
    df = pd.read_parquet(ticks_path)
    assert len(df) == 1


def _sample_btc_chain(now_ms: int, *, spot: float = 50_000.0, iv_pct: float = 55.0) -> list[OptionQuote]:
    exp_ms = now_ms + 3 * 86_400_000
    return [
        OptionQuote("BTC-21DEC26-50000-C", "BTC", exp_ms, 50_000.0, "C", spot, iv_pct, 1200.0, 1180.0, 1220.0, 50.0, 3.0, 0.50),
        OptionQuote("BTC-21DEC26-50000-P", "BTC", exp_ms, 50_000.0, "P", spot, iv_pct, 1190.0, 1170.0, 1210.0, 50.0, 3.0, -0.50),
        OptionQuote("BTC-21DEC26-52000-C", "BTC", exp_ms, 52_000.0, "C", spot, iv_pct, 420.0, 410.0, 430.0, 60.0, 3.0, 0.22),
        OptionQuote("BTC-21DEC26-55000-C", "BTC", exp_ms, 55_000.0, "C", spot, iv_pct, 80.0, 75.0, 85.0, 40.0, 3.0, 0.05),
        OptionQuote("BTC-21DEC26-48000-P", "BTC", exp_ms, 48_000.0, "P", spot, iv_pct, 410.0, 400.0, 420.0, 60.0, 3.0, -0.22),
        OptionQuote("BTC-21DEC26-45000-P", "BTC", exp_ms, 45_000.0, "P", spot, iv_pct, 70.0, 65.0, 75.0, 40.0, 3.0, -0.05),
    ]


def _flat_closes(n: int = 40, base: float = 50_000.0) -> list[float]:
    return [base * (1.0 + (0.001 if i % 2 == 0 else -0.001)) for i in range(n)]


def _book(bid: float, ask: float, b_sz: float = 10.0, a_sz: float = 10.0) -> dict:
    return {
        "levels": [
            [{"px": str(bid), "sz": str(b_sz)}],
            [{"px": str(ask), "sz": str(a_sz)}],
        ]
    }


def test_options_vrp_defers_expiry_on_missing_spot_and_counts_condor_once(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(underlyings=("BTC",), starting_capital_usd=50_000.0, tier0_idle_apr_pct=10.0)
    d = tmp_path / "vrp"
    r1 = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        chains_by_coin={"BTC": _sample_btc_chain(t0)},
        closes_by_coin={"BTC": _flat_closes()},
    )
    assert len(r1["state"]["positions"]) == 4
    assert all(p["last_spot_px"] == 50_000.0 for p in r1["state"]["positions"])
    assert len({p["structure_id"] for p in r1["state"]["positions"]}) == 1

    # Complete outage past expiry with zero cached last_spot_px/hedges -> defer expiry instead of settling put at spot=0.
    state_path = d / "state.json"
    st = json.loads(state_path.read_text(encoding="utf-8"))
    for p in st["positions"]:
        p.pop("last_spot_px", None)
    st["perp_hedges"] = {}
    state_path.write_text(json.dumps(st), encoding="utf-8")

    t_exp = t0 + 3 * 86_400_000 + 60_000
    r_outage = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t_exp,
        chains_by_coin={"BTC": []},
        closes_by_coin={"BTC": []},
    )
    assert len(r_outage["state"]["positions"]) == 4
    assert r_outage["state"]["closed_condors_count"] == 0

    # Once spot recovers at expiry, 4-leg condor settles ONCE (closed_condors_count == 1, not 4).
    r_settled = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t_exp + 600_000,
        chains_by_coin={"BTC": []},
        closes_by_coin={"BTC": _flat_closes(base=50_000.0)},
    )
    assert r_settled["state"]["positions"] == []
    assert r_settled["state"]["closed_condors_count"] == 1


def test_options_vrp_idle_yield_caps_at_free_equity_and_accrues_perp_funding(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = OptionsVrpConfig(
        underlyings=("BTC",),
        starting_capital_usd=50_000.0,
        tier0_idle_apr_pct=10.0,
        delta_hedge_band_usd=100.0,
    )
    d = tmp_path / "vrp_idle"
    state = {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "cash_usd": 55_000.0,  # includes $5,000 short option premium liability
        "positions": [
            {
                "coin": "BTC",
                "regime": "short_vrp",
                "structure_id": "BTC:short_vrp:1",
                "instrument_name": "BTC-21DEC26-52000-C",
                "underlying": "BTC",
                "expiry_ms": t0 + 3 * 86_400_000,
                "strike": 52_000.0,
                "option_type": "C",
                "qty": -1.0,
                "entry_price_usd": 2_500.0,
                "mark_price_usd": 2_500.0,
                "last_spot_px": 50_000.0,
                "delta": 0.25,
            },
            {
                "coin": "BTC",
                "regime": "short_vrp",
                "structure_id": "BTC:short_vrp:1",
                "instrument_name": "BTC-21DEC26-55000-C",
                "underlying": "BTC",
                "expiry_ms": t0 + 3 * 86_400_000,
                "strike": 55_000.0,
                "option_type": "C",
                "qty": 1.0,
                "entry_price_usd": 0.0,
                "mark_price_usd": 0.0,
                "last_spot_px": 50_000.0,
                "delta": 0.05,
            },
            {
                "coin": "BTC",
                "regime": "short_vrp",
                "structure_id": "BTC:short_vrp:1",
                "instrument_name": "BTC-21DEC26-48000-P",
                "underlying": "BTC",
                "expiry_ms": t0 + 3 * 86_400_000,
                "strike": 48_000.0,
                "option_type": "P",
                "qty": -1.0,
                "entry_price_usd": 2_500.0,
                "mark_price_usd": 2_500.0,
                "last_spot_px": 50_000.0,
                "delta": -0.25,
            },
        ],
        "perp_hedges": {"BTC": {"qty": -0.5, "mark_px": 50_000.0}},
        "cum_premium_usd": 5_000.0,
        "cum_hedge_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "closed_condors_count": 0,
        "dd_stop_halted": False,
        "last_tick_ms": t0,
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

    # 1h later: est_equity = 55k - 5k = 50k; locked_margin = max(call_width=3k, put_risk=9.6k) + hedge(25k/3) = 17933.33
    # free_cash = 32066.67 (NOT 55,000!). Short hedge (-0.5 BTC @ $50k) with +0.001/hr funding earns +$25.
    res = run_options_vrp_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        chains_by_coin={"BTC": []},
        closes_by_coin={"BTC": [50_000.0] * 40},
        funding_rates_by_coin={"BTC": 0.001},
    )
    st = res["state"]
    expected_locked = max(3_000.0, 48_000.0 * 0.20) + (25_000.0 / 3.0)
    expected_idle = (50_000.0 - expected_locked) * 0.10 / 8_760.0
    assert st["cum_idle_yield_usd"] == pytest.approx(expected_idle, abs=1e-3)
    assert st["cum_hedge_pnl_usd"] == pytest.approx(25.0, abs=1e-3)


def test_hip3_tradfi_mm_accounting_identity_fee_not_waived_and_mark_to_mid(tmp_path: Path) -> None:
    reg_ms = int(datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = Hip3TradfiMmConfig(
        starting_capital_usd=50_000.0,
        target_edge_bps=1.0,
        maker_fee_bps=5.0,  # exceeds gross half-spread capture -> must STILL charge fee from cash
        tier0_idle_apr_pct=10.0,
    )
    d = tmp_path / "mm"
    snaps1 = [
        {"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 100.0, "day_ntl_vlm": 5_000_000.0, "book": _book(99.99, 100.01, 15.0, 5.0)},
    ]
    placed = run_hip3_tradfi_mm_paper_tick(None, state_dir=d, cfg=cfg, now_ms=reg_ms, market_snapshots=snaps1)["state"]
    assert placed["positions"] == {} and placed["cum_costs_usd"] == 0.0
    # The next tick finds the quote traded through.
    r1 = run_hip3_tradfi_mm_paper_tick(
        None, state_dir=d, cfg=cfg, now_ms=reg_ms + 600_000, market_snapshots=[{**snaps1[0], "traded_range": (99.0, 100.5)}]
    )
    s1 = r1["state"]
    assert s1["cum_costs_usd"] > s1["cum_spread_pnl_usd"] > 0.0
    assert s1["equity_usd"] - s1["cum_idle_yield_usd"] < 50_000.0
    assert s1["equity_usd"] == pytest.approx(
        s1["starting_capital_usd"] + s1["cum_spread_pnl_usd"] + s1["cum_inventory_pnl_usd"] + s1["cum_idle_yield_usd"] - s1["cum_costs_usd"],
        abs=1e-3,
    )

    # Tick 2: mark_px stays 100.0, book mid shifts up to 101.0 (+$1/share on long inventory)
    # -> mark-to-mid PnL must be booked into cash / cum_inv AND identity must still hold!
    snaps2 = [
        {"symbol": "xyz:NVDA", "dex": "xyz", "mark_px": 100.0, "day_ntl_vlm": 5_000_000.0, "book": _book(100.99, 101.01, 12.0, 8.0)},
    ]
    r2 = run_hip3_tradfi_mm_paper_tick(None, state_dir=d, cfg=cfg, now_ms=reg_ms + 600_000 + 3_600_000, market_snapshots=snaps2)
    s2 = r2["state"]
    assert s2["cum_inventory_pnl_usd"] > 0.5
    assert s2["equity_usd"] == pytest.approx(
        s2["starting_capital_usd"] + s2["cum_spread_pnl_usd"] + s2["cum_inventory_pnl_usd"] + s2["cum_idle_yield_usd"] - s2["cum_costs_usd"],
        abs=1e-3,
    )

    # Idle yield must deduct locked margin (gross / max_gross_leverage)
    prev_gross = abs(s1["positions"]["xyz:NVDA"]["qty"] * s1["positions"]["xyz:NVDA"]["mark_px"])
    expected_free = max(0.0, s1["cash_usd"] - prev_gross / cfg.max_gross_leverage)
    assert s2["cum_idle_yield_usd"] - s1["cum_idle_yield_usd"] == pytest.approx(expected_free * 0.10 / 8_760.0, abs=1e-3)


def test_hip3_equity_rv_flattens_on_empty_targets_and_deducts_locked_margin(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = Hip3EquityRvConfig(
        starting_capital_usd=50_000.0,
        target_gross_leverage=2.0,
        rebalance_interval_hours=1.0,
        tier0_idle_apr_pct=10.0,
    )
    d = tmp_path / "eqrv"
    ctx = {
        "xyz:NVDA": {"mark_px": 100.0, "oracle_px": 100.0, "funding_h": 0.0, "funding_apr_pct": 0.0, "day_vol_usd": 10e6, "oi_usd": 50e6},
    }
    state = {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "cash_usd": 50_000.0,
        "positions": [
            {
                "coin": "xyz:NVDA",
                "cluster": "semis",
                "side": "long",
                "qty": 400.0,
                "entry_px": 100.0,
                "mark_px": 100.0,
                "notional_usd": 40_000.0,
                "signed_notional_usd": 40_000.0,
                "weight": 0.8,
                "net_pnl_usd": 0.0,
            }
        ],
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "rebalance_count": 1,
        "last_rebalance_ms": t0,
        "dd_stop_halted": False,
        "last_tick_ms": t0,
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

    # The feed works but one symbol is no cluster => targets == {}; rebalance is due => flatten xyz:NVDA.
    res = run_hip3_equity_rv_paper_tick(
        None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, market_ctx=ctx, closes_by_sym={"xyz:NVDA": [100.0] * 30}
    )
    st = res["state"]
    assert st["positions"] == []
    assert st["rebalance_count"] == 2
    expected_idle = (50_000.0 - 40_000.0 / 2.0) * 0.10 / 8_760.0
    assert st["cum_idle_yield_usd"] == pytest.approx(expected_idle, abs=1e-3)


def test_crowding_fade_flattens_on_empty_targets_when_crash_guard_blocks_all(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CrowdingFadeConfig(starting_capital_usd=50_000.0, rebalance_interval_hours=1.0)
    d = tmp_path / "cf"
    univ = {
        f"C{i}": {
            "mark_px": 0.70,
            "oracle_px": 0.70,
            "prev_day_px": 1.00,  # -30% crash across every coin -> crash guard blocks all longs => targets == {}
            "funding_h": 0.0,
            "funding_apr_pct": 0.0,
            "day_vol_usd": 100e6,
            "oi_usd": 50e6,
        }
        for i in range(6)
    }
    state = {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "cash_usd": 50_000.0,
        "positions": [
            {
                "coin": "C0",
                "side": "long",
                "qty": 10_000.0,
                "entry_px": 0.70,
                "mark_px": 0.70,
                "notional_usd": 7_000.0,
                "signed_notional_usd": 7_000.0,
                "net_pnl_usd": 0.0,
            }
        ],
        "oi_history_by_coin": {},
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "rebalance_count": 1,
        "last_rebalance_ms": t0,
        "dd_stop_halted": False,
        "last_tick_ms": t0,
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

    res = run_crowding_fade_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, universe=univ)
    assert res["state"]["positions"] == []
    assert res["state"]["rebalance_count"] == 2


def test_cex_dex_basis_pauses_funding_on_stale_quote_and_deducts_margin_for_idle(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = CexDexBasisConfig(starting_capital_usd=50_000.0, per_leg_leverage=3.0, tier0_idle_apr_pct=10.0)
    d = tmp_path / "basis"
    state = {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "cash_usd": 50_000.0,
        "positions": [
            {
                "coin": "BTC",
                "cex_venue": "binance",
                "direction": "short_hl_long_cex",
                "entry_basis_bps": 25.0,
                "live_basis_bps": 25.0,
                "live_basis_fx_bps": 25.0,
                "hl_apr_pct": 60.0,
                "cex_apr_pct": 0.0,
                "notional_usd": 30_000.0,
                "hours_held": 1.0,
                "opened_ms": t0 - 3_600_000,
                "net_pnl_usd": 0.0,
            }
        ],
        "cum_basis_pnl_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "closed_pairs_count": 0,
        "dd_stop_halted": False,
        "last_tick_ms": t0,
        "pending_signals": {},
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

    # Missing CEX quote -> no phantom funding accrual, quote_stale=True, idle yield only on free equity
    res = run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, hl_quotes={}, cex_quotes={})
    st = res["state"]
    assert st["cum_funding_usd"] == 0.0
    assert st["positions"][0]["quote_stale"] is True
    expected_idle = (50_000.0 - 30_000.0 * 2.0 / 3.0) * 0.10 / 8_760.0
    assert st["cum_idle_yield_usd"] == pytest.approx(expected_idle, abs=1e-3)


def test_hlp_flow_liq_config_paths_and_idle_yield_margin_deduction(tmp_path: Path) -> None:
    assert hlp_flow_config.DEFAULT_ONCHAIN_SNAPSHOT_PATH == "data/paper/hl_onchain_events/latest_snapshot.json"
    assert hlp_flow_config.DEFAULT_HLP_HEDGE_SNAPSHOT_PATH == "data/paper/hl_hlp_hedge/snapshot.json"

    t0 = int(datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = HlpFlowLiqConfig(starting_capital_usd=50_000.0, target_gross_leverage=2.0, tier0_idle_apr_pct=10.0)
    d = tmp_path / "hlp_flow"
    state = {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "cash_usd": 50_000.0,
        "positions": [
            {
                "coin": "BTC",
                "qty": 0.5,
                "mark_px": 60_000.0,
                "notional_usd": 30_000.0,
                "signed_notional_usd": 30_000.0,
                "side": "long",
                "net_pnl_usd": 0.0,
            }
        ],
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "rebalance_count": 1,
        "last_rebalance_ms": t0,
        "dd_stop_halted": False,
        "last_tick_ms": t0,
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

    univ = {"BTC": {"mark_px": 60_000.0, "funding_apr_pct": 0.0, "day_vol_usd": 500e6, "oi_usd": 200e6}}
    res = run_hlp_flow_liq_paper_tick(None, state_dir=d, cfg=cfg, now_ms=t0 + 3_600_000, universe_override=univ)
    expected_idle = (50_000.0 - 30_000.0 / 2.0) * 0.10 / 8_760.0
    assert res["state"]["cum_idle_yield_usd"] == pytest.approx(expected_idle, abs=1e-3)


def test_all_six_engines_preserve_corrupt_ticks_parquet(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)

    d_vrp = tmp_path / "vrp"
    run_options_vrp_paper_tick(None, state_dir=d_vrp, now_ms=t0, chains_by_coin={}, closes_by_coin={})
    _corrupt_and_verify_tick_preservation(
        d_vrp, lambda: run_options_vrp_paper_tick(None, state_dir=d_vrp, now_ms=t0 + 600_000, chains_by_coin={}, closes_by_coin={})
    )

    d_mm = tmp_path / "mm"
    run_hip3_tradfi_mm_paper_tick(None, state_dir=d_mm, now_ms=t0, market_snapshots=[])
    _corrupt_and_verify_tick_preservation(
        d_mm, lambda: run_hip3_tradfi_mm_paper_tick(None, state_dir=d_mm, now_ms=t0 + 600_000, market_snapshots=[])
    )

    d_rv = tmp_path / "rv"
    run_hip3_equity_rv_paper_tick(None, state_dir=d_rv, now_ms=t0, market_ctx={}, closes_by_sym={})
    _corrupt_and_verify_tick_preservation(
        d_rv, lambda: run_hip3_equity_rv_paper_tick(None, state_dir=d_rv, now_ms=t0 + 600_000, market_ctx={}, closes_by_sym={})
    )

    d_cf = tmp_path / "cf"
    run_crowding_fade_paper_tick(None, state_dir=d_cf, now_ms=t0, universe={})
    _corrupt_and_verify_tick_preservation(
        d_cf, lambda: run_crowding_fade_paper_tick(None, state_dir=d_cf, now_ms=t0 + 600_000, universe={})
    )

    d_cb = tmp_path / "cb"
    run_cex_dex_basis_paper_tick(None, state_dir=d_cb, now_ms=t0, hl_quotes={}, cex_quotes={})
    _corrupt_and_verify_tick_preservation(
        d_cb, lambda: run_cex_dex_basis_paper_tick(None, state_dir=d_cb, now_ms=t0 + 600_000, hl_quotes={}, cex_quotes={})
    )

    d_hf = tmp_path / "hf"
    run_hlp_flow_liq_paper_tick(None, state_dir=d_hf, now_ms=t0, universe_override={})
    _corrupt_and_verify_tick_preservation(
        d_hf, lambda: run_hlp_flow_liq_paper_tick(None, state_dir=d_hf, now_ms=t0 + 600_000, universe_override={})
    )


def test_micro_alpha_h2_stop_loss_charges_taker_fee_and_nav_guard_restores_seen(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    cfg = ma.MicroAlphaPaperConfig(
        starting_capital_usd=10_000.0,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        max_tick_nav_jump_pct=5.0,
        h2_bounce_enabled=True,
    )
    d = tmp_path / "ma"
    d.mkdir(parents=True, exist_ok=True)
    snap = {"observed_at_ms": t0, "liquidation_clusters": [], "funding_microstructure": []}

    # 1. H2 bounce stop_loss charges taker_fee_bps (4.5 bps), NOT maker_fee_bps (1.5 bps).
    state = ma._load_or_init_state(d / "state.json", cfg)
    state["last_tick_ms"] = t0 - 600_000
    state["positions"] = {
        "ETH": {
            "coin": "ETH",
            "side": "long",
            "status": "open",
            "notional_usd": 10_000.0,
            "qty": 5.0,
            "entry_px": 2_000.0,
            "mark_px": 2_000.0,
            "tp_px": 2_100.0,
            "sl_px": 1_990.0,
            "hours_held": 0.5,
            "opened_ms": t0 - 1_800_000,
            "cum_pnl_usd": 0.0,
            "cum_cost_usd": 0.0,
        }
    }
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")

    res = ma.run_micro_alpha_paper_tick(
        state_dir=d,
        cfg=cfg,
        now_ms=t0,
        snapshot=snap,
        live_marks={"ETH": 1_985.0},
        live_funding_hourly_bps={"ETH": 0.0},
    )
    close_row = next(tr for tr in res["trades"] if tr["action"] == "CLOSE" and tr["sleeve"] == "h2_bounce")
    assert close_row["reason"] == "stop_loss"
    assert close_row["cost_usd"] == pytest.approx(10_000.0 * 4.5e-4, abs=1e-4)

    # 2. NAV-guard rollback restores seen_settlement_keys so rolled-back settlements can retry.
    d2 = tmp_path / "ma_nav"
    d2.mkdir(parents=True, exist_ok=True)
    settle_cfg = ma.MicroAlphaPaperConfig(
        starting_capital_usd=10_000.0,
        max_tick_nav_jump_pct=1.0,
        h2_bounce_enabled=False,
        settlement_beta_hedge=False,
        settlement_slot_notional_usd=5_000.0,
        settlement_min_oi_usd=1_000_000.0,
        settlement_min_capture_1m_bps=1.0,
        settlement_min_capture_5m_bps=1.0,
        settlement_min_snr=0.0,
        settlement_max_spread_bps=0.0,
        settlement_spread_ev_mult=0.0,
        enforce_settlement_entry_window=False,
        settlement_fail_closed_missing_residual_vol=False,
    )
    t_settle = int(datetime(2026, 12, 18, 12, 58, tzinfo=timezone.utc).timestamp() * 1000)
    st2 = ma._load_or_init_state(d2 / "state.json", settle_cfg)
    st2["last_tick_ms"] = t_settle - 3_600_000
    st2["seen_settlement_keys"] = ["PRIOR:123"]
    # Existing position suffers huge mark jump to trip NAV guard in the same tick that opens a settlement
    st2["positions"] = {
        "BTC": {
            "coin": "BTC",
            "side": "long",
            "status": "open",
            "notional_usd": 5_000.0,
            "qty": 0.1,
            "entry_px": 50_000.0,
            "last_px": 50_000.0,
            "tp_px": 60_000.0,
            "sl_px": 40_000.0,
            "hours_held": 0.5,
            "opened_ms": t_settle - 1_800_000,
            "cum_pnl_usd": 0.0,
            "cum_cost_usd": 0.0,
        }
    }
    (d2 / "state.json").write_text(json.dumps(st2), encoding="utf-8")
    snap2 = {
        "observed_at_ms": t_settle,
        "liquidation_clusters": [],
        "funding_microstructure": [
            {
                "coin": "SOL",
                "mark_px": 200.0,
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": 10.0,
                "funding_apr_pct": 876.0,
                "net_capture_1m_bps": 6.0,
                "net_capture_5m_bps": 6.0,
                "side": "short",
            }
        ],
    }
    res2 = ma.run_micro_alpha_paper_tick(
        state_dir=d2,
        cfg=settle_cfg,
        now_ms=t_settle,
        snapshot=snap2,
        live_marks={"BTC": 60_000.0, "SOL": 200.0},
        live_funding_hourly_bps={"BTC": 0.0, "SOL": 10.0},
    )
    assert res2["state"]["nav_guard_triggers"] >= 1
    assert res2["state"]["seen_settlement_keys"] == ["PRIOR:123"]
    assert res2["state"]["settlement_positions"] == {}


def test_hyperevm_slippage_bounded_strictly_below_10000_bps() -> None:
    assert defi._combine_leg_slippage_bps(9999.0, 7.5) == 9999.0
    assert defi._combine_leg_slippage_bps(5.0, 1.2) == pytest.approx(6.2, abs=0.01)

    pool = defi.PoolSpec(
        dex="PRJX V3",
        label="UETH/USDT0 30bp",
        pool_address="0x1111111111111111111111111111111111111111",
        base_symbol="UETH",
        quote_symbol="USDT0",
        core_base_perp="ETH",
        core_quote_perp=None,
        fee_bps=30.0,
    )
    # Construct sqrtPriceX96 & liquidity so virtual_depth_usd ~= 14,512.4 USD (matches production UETH/USDT0 30bp).
    eth_px = 3000.0
    sqrt_x96 = int(math.sqrt(eth_px * 1e-12) * (1 << 96))
    sqrt_p = float(sqrt_x96) / float(1 << 96)
    target_x_human = 14_512.4 / eth_px
    liq_raw = int(target_x_human * (10**18) * sqrt_p)

    slot0_hex = "0x" + hex(sqrt_x96)[2:].rjust(64, "0") + "0" * 64
    t0_hex = "0x" + defi.HYPEREVM_TOKENS["UETH"][0][2:].rjust(64, "0")
    t1_hex = "0x" + defi.HYPEREVM_TOKENS["USDT0"][0][2:].rjust(64, "0")

    def rpc_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        data = body["params"][0]["data"]
        if data == defi.SEL_SLOT0:
            res = slot0_hex
        elif data == defi.SEL_LIQUIDITY:
            res = hex(liq_raw)
        elif data == defi.SEL_TOKEN0:
            res = t0_hex
        elif data == defi.SEL_TOKEN1:
            res = t1_hex
        else:
            res = "0x0"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": res})

    perps = {"ETH": {"coin": "ETH", "mid_px": eth_px, "mark_px": eth_px}}
    with httpx.Client(transport=httpx.MockTransport(rpc_handler)) as client:
        rows = defi.scan_hyperevm_vs_hypercore_arb(client, perps, {}, pools=(pool,))
    assert len(rows) == 1
    row = rows[0]
    assert row.virtual_depth_usd == pytest.approx(14_512.4, rel=1e-2)
    assert 0.0 <= row.slippage_5k_bps < 10_000.0
    assert 0.0 <= row.slippage_25k_bps < 10_000.0
    assert 0.0 <= row.slippage_100k_bps < 10_000.0
    assert row.executable is False
