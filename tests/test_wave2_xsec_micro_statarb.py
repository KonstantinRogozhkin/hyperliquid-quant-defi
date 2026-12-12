"""Focused regression tests for Wave 1-3 fixes & yield upgrades in XSec, Micro-Alpha, and Stat-Arb."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import inspect
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.data.market_data_bus import (
    BookSnapshot,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.hl_strategy_updates import build_strategy_detail_payload
from hl_quant.hl_telemetry_diagnostics import _extract_strategy_trades

ISO_Z_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _load_script(rel_path: str, module_name: str):
    root = Path(__file__).resolve().parents[1]
    path = root / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ts_utc(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, ss, tzinfo=timezone.utc).timestamp() * 1000)


# ===========================================================================
# 1. Micro-Alpha (H1 + Opportunity #6): Real L1 BBO, Maker ALO EV, Idle Window
# ===========================================================================


def test_micro_alpha_resolves_real_l1_bbo_from_bus_then_l2book_then_impact_fallback(tmp_path: Path) -> None:
    mod = _load_script("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_wave2_bbo")
    now_ms = _ts_utc(2026, 12, 8, 12, 56, 30)
    data_root = tmp_path / "paper"

    # Seed fresh hl_market_data_bus/snapshot.json with real L1 BBO for BUSCOIN (1.0 bps)
    bus_store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus_snap = MarketDataSnapshot(
        seq=1,
        ts_ms=now_ms - 5_000,
        bbo_by_coin={"BUSCOIN": (99.995, 100.005, now_ms - 5_000)},
        books_by_coin={
            "BOOKBUS": BookSnapshot(
                coin="BOOKBUS",
                best_bid=19.998,
                best_ask=20.002,
                bid_sz1=500.0,
                ask_sz1=500.0,
                bid_usd1=10_000.0,
                ask_usd1=10_000.0,
                top5_depth_usd=50_000.0,
                mid_px=20.0,
                spread_bps=2.0,
                imbalance5=0.0,
                ts_ms=now_ms - 5_000,
            )
        },
        recent_trades_by_coin={},
        oracle_by_coin={},
        funding_by_coin={},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )
    bus_store.publish(bus_snap)

    fetched_l2: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["type"] == "l2Book"
        coin = str(body["coin"]).upper()
        fetched_l2.append(coin)
        if coin == "L2COIN":
            # Real L1 BBO = 1.5 bps (vs 14.0 bps $50k impactPxs!)
            return httpx.Response(
                200,
                json={
                    "coin": "L2COIN",
                    "time": now_ms,
                    "levels": [
                        [{"px": "99.9925", "sz": "200.0", "n": 4}],
                        [{"px": "100.0075", "sz": "200.0", "n": 4}],
                    ],
                },
            )
        return httpx.Response(500, json={"error": "unavailable"})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        bbo_map, src_map, l2_books = mod._resolve_live_l1_bbo_spreads(
            data_root=data_root,
            live_funding_bps={
                "BUSCOIN": 5.0,  # 438% APR -> in bus, zero network call!
                "BOOKBUS": 4.0,  # 350% APR -> in bus books_by_coin, zero network call!
                "L2COIN": 6.0,   # 525% APR -> missing from bus, fetched via l2Book
                "FAILCOIN": 3.0, # 262% APR -> l2Book fails -> explicit impact_fallback
                "LOWFUND": 0.1,  # 8.76% APR < 50% -> skipped from l2Book, uses impact_fallback
            },
            live_oi_usd={
                "BUSCOIN": 20e6,
                "BOOKBUS": 20e6,
                "L2COIN": 20e6,
                "FAILCOIN": 20e6,
                "LOWFUND": 20e6,
            },
            impact_spread_bps={
                "BUSCOIN": 12.0,
                "BOOKBUS": 15.0,
                "L2COIN": 14.0,
                "FAILCOIN": 16.0,
                "LOWFUND": 18.0,
            },
            now_ms=now_ms,
            min_abs_apr_pct=50.0,
            allow_network_l2=True,
            max_l2_fetches=8,
            http_client=client,
        )

    assert "BUSCOIN" not in fetched_l2
    assert "BOOKBUS" not in fetched_l2
    assert "LOWFUND" not in fetched_l2
    assert set(fetched_l2) == {"L2COIN", "FAILCOIN"}
    assert bbo_map["BUSCOIN"] == pytest.approx(1.0, abs=0.05)
    assert src_map["BUSCOIN"] == "market_data_bus"
    assert bbo_map["BOOKBUS"] == pytest.approx(2.0, abs=0.05)
    assert src_map["BOOKBUS"] == "market_data_bus"
    assert bbo_map["L2COIN"] == pytest.approx(1.5, abs=0.05)
    assert src_map["L2COIN"] == "l2_book"
    assert "L2COIN" in l2_books
    assert bbo_map["FAILCOIN"] == pytest.approx(16.0, abs=0.05)
    assert src_map["FAILCOIN"] == "impact_fallback"
    assert bbo_map["LOWFUND"] == pytest.approx(18.0, abs=0.05)
    assert src_map["LOWFUND"] == "impact_fallback"


def test_micro_alpha_maker_alo_ev_gate_uses_real_l1_bbo_and_scales_impact_fallback(tmp_path: Path) -> None:
    ts_entry = _ts_utc(2026, 12, 8, 12, 56, 30)
    cfg = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        enable_economic_spread_gate=True,
        settlement_use_maker_alo=True,
        settlement_max_spread_bps=25.0,
        settlement_spread_ev_mult=2.0,
        settlement_wide_spread_scale_bps=10.0,
        settlement_wide_spread_slot_scale=0.50,
        settlement_alo_rt_cost_bps=3.0,
        settlement_slot_notional_usd=6_000.0,
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_1m_bps=1.0,
        settlement_min_capture_5m_bps=1.0,
        settlement_min_abs_apr_pct=50.0,
        settlement_beta_hedge=False,
        settlement_enable_residual_vol_sizing=False,
        settlement_min_snr=0.0,
        h2_bounce_enabled=False,
    )

    def _row(coin: str, fund_bps: float) -> dict[str, Any]:
        return {
            "coin": coin,
            "mark_px": 100.0,
            "open_interest_usd": 20_000_000.0,
            "funding_hourly_bps": fund_bps,
            "receiver_side": "short",
            "net_capture_1m_bps": fund_bps - 3.0,
            "net_capture_5m_bps": fund_bps - 3.0,
            "round_trip_maker_bps": 3.0,
        }

    # Previously, 14 bps $50k impactPxs demanded 2*(14+3)=34 bps/h (~2,978% APR) and rejected 10 bps/h (876% APR)!
    # With real L1 BBO = 1.2 bps (bus), ALO EV hurdle is 2*(0.6+3.0)=7.2 bps/h -> 10 bps/h ENTERS cleanly!
    # With impact_fallback = 16 bps (L2 unavailable), ALO scales $50k impact by 0.25 -> 4.0 bps -> hurdle 2*(4+3)=14 bps/h:
    #   - FBPASS (16 bps/h) passes!
    #   - FBDEAD (80 bps raw impact) is still blocked by extreme-illiquidity hard cap!
    rows = [
        _row("BUSOK", 10.0),
        _row("FBPASS", 16.0),
        _row("FBDEAD", 40.0),
    ]
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_l1_ev",
        cfg=cfg,
        now_ms=ts_entry,
        live_funding_micro_rows=rows,
        live_marks={"BUSOK": 100.0, "FBPASS": 100.0, "FBDEAD": 100.0},
        live_funding_hourly_bps={"BUSOK": 10.0, "FBPASS": 16.0, "FBDEAD": 40.0},
        live_oi_usd={"BUSOK": 20e6, "FBPASS": 20e6, "FBDEAD": 20e6},
        live_bbo_spread_bps={"BUSOK": 1.2, "FBPASS": 16.0, "FBDEAD": 80.0},
        live_impact_spread_bps={"BUSOK": 14.0, "FBPASS": 16.0, "FBDEAD": 80.0},
        live_bbo_source_by_coin={"BUSOK": "market_data_bus", "FBPASS": "impact_fallback", "FBDEAD": "impact_fallback"},
    )
    pos = res["state"]["settlement_positions"]
    assert set(pos.keys()) == {"BUSOK", "FBPASS"}
    assert pos["BUSOK"]["bbo_source"] == "market_data_bus"
    assert pos["BUSOK"]["bbo_spread_bps"] == pytest.approx(1.2)
    assert pos["BUSOK"]["impact_spread_bps"] == pytest.approx(14.0)
    assert pos["BUSOK"]["notional_usd"] == pytest.approx(6_000.0)
    assert pos["FBPASS"]["bbo_source"] == "impact_fallback"
    rejs = res["state"].get("recent_gate_rejections") or []
    assert any(r["symbol"] == "FBDEAD" and r["reason_raw"] == "wide_spread_hard_cap" for r in rejs)


def test_micro_alpha_suppresses_false_timing_gate_on_idle_post_settlement_ticks(tmp_path: Path) -> None:
    ts_post_15 = _ts_utc(2026, 12, 8, 13, 15, 0)
    ts_mid_45 = _ts_utc(2026, 12, 8, 13, 45, 0)
    snap_post = {
        "observed_at_ms": ts_post_15,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "SOL",
                "mark_px": 150.0,
                "open_interest_usd": 40_000_000.0,
                "funding_hourly_bps": 10.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 8.0,
                "net_capture_5m_bps": 8.0,
            }
        ],
    }
    cfg_no_h2 = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        h2_bounce_enabled=False,
    )
    res_idle = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_idle_post",
        cfg=cfg_no_h2,
        now_ms=ts_post_15,
        snapshot=snap_post,
        live_marks={"SOL": 150.0},
        live_funding_hourly_bps={"SOL": 10.0},
        live_oi_usd={"SOL": 40e6},
        live_bbo_spread_bps={"SOL": 1.5},
    )
    assert res_idle["state"]["settlement_positions"] == {}
    assert res_idle["state"]["gate_rejections"].get("timing_gate", 0) == 0
    assert res_idle["state"].get("recent_gate_rejections") == []

    # Outside entry window in the second half of the hour (:45) still logs outside_entry_window
    res_mid = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_mid_45",
        cfg=cfg_no_h2,
        now_ms=ts_mid_45,
        snapshot={**snap_post, "observed_at_ms": ts_mid_45},
        live_marks={"SOL": 150.0},
        live_funding_hourly_bps={"SOL": 10.0},
        live_oi_usd={"SOL": 40e6},
        live_bbo_spread_bps={"SOL": 1.5},
    )
    assert res_mid["state"]["gate_rejections"].get("timing_gate", 0) == 1
    assert any(r["reason_raw"] == "outside_entry_window" for r in res_mid["state"]["recent_gate_rejections"])


# ===========================================================================
# 2. XSec Alpha (Opportunity #1 + H7 + M9)
# ===========================================================================


def _make_candles_with_vol(
    now_ms: int,
    *,
    base_px: float,
    hourly_vol: float,
    n_hours: int = 120,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    end_h = ((now_ms // xsec.MS_PER_HOUR) - 1) * xsec.MS_PER_HOUR
    start_h = end_h - (n_hours - 1) * xsec.MS_PER_HOUR
    # Build alternating +/- hourly_vol log-returns for exact predictable volatility
    px = base_px
    bars: list[dict[str, Any]] = []
    for i in range(n_hours):
        t = start_h + i * xsec.MS_PER_HOUR
        if i > 0:
            step = hourly_vol if (i % 2 == 0) else -hourly_vol
            step += float(rng.normal(0.0, hourly_vol * 0.05))
            px = px * math.exp(step)
        bars.append({"t": t, "o": px, "h": px * 1.002, "l": px * 0.998, "c": px, "v": 1_000.0})
    return bars


def _seed_xsec_state(state_dir: Path, *, t0: int, positions: dict[str, dict[str, Any]], equity_usd: float = 50_000.0) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    st = {
        "starting_capital_usd": equity_usd,
        "equity_usd": equity_usd,
        "hwm_equity_usd": equity_usd,
        "positions": positions,
        "last_tick_ms": t0,
        "last_rebalance_ms": t0,
        "stop_loss_cooldowns": {},
        "stop_loss_triggers_count": 0,
        "soft_trim_triggers_count": 0,
        "closed_trades_count": 0,
        "closed_trade_returns_bps": [],
    }
    (state_dir / "state.json").write_text(json.dumps(st, indent=2), encoding="utf-8")


def test_xsec_vol_scaled_soft_trim_at_3sigma_hard_stop_at_45sigma_and_neutrality(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 8, 0, 0, 0)
    t1 = t0 + xsec.MS_PER_HOUR
    t2 = t1 + xsec.MS_PER_HOUR
    t3 = t2 + xsec.MS_PER_HOUR

    # Constant hourly vol = 0.008 -> 12h horizon sigma = 0.008 * sqrt(12) * 1e4 ~= 277.1 bps
    # -> soft trim (3.0*sigma) ~= -831 bps, hard stop (4.5*sigma) ~= -1247 bps
    btc_bars = _make_candles_with_vol(t3, base_px=90_000.0, hourly_vol=0.0001, n_hours=120, seed=1)
    candles = {
        "BTC": btc_bars,
        "SOL": _make_candles_with_vol(t3, base_px=100.0, hourly_vol=0.008, n_hours=120, seed=2),
        "ETH": _make_candles_with_vol(t3, base_px=3_000.0, hourly_vol=0.008, n_hours=120, seed=3),
        "AVAX": _make_candles_with_vol(t3, base_px=40.0, hourly_vol=0.008, n_hours=120, seed=4),
        "LINK": _make_candles_with_vol(t3, base_px=20.0, hourly_vol=0.008, n_hours=120, seed=5),
    }

    def _ctxs(sol_px: float) -> dict[str, dict[str, Any]]:
        return {
            "BTC": {"mark_px": 90_000.0, "oi_usd": 5e8, "day_vol_usd": 5e8, "impact_spread_bps": 1.0},
            "SOL": {"mark_px": sol_px, "oi_usd": 1e8, "day_vol_usd": 1e8, "impact_spread_bps": 2.0},
            "ETH": {"mark_px": 3_000.0, "oi_usd": 2e8, "day_vol_usd": 2e8, "impact_spread_bps": 1.5},
            "AVAX": {"mark_px": 40.0, "oi_usd": 8e7, "day_vol_usd": 8e7, "impact_spread_bps": 2.0},
            "LINK": {"mark_px": 20.0, "oi_usd": 8e7, "day_vol_usd": 8e7, "impact_spread_bps": 2.0},
        }

    # Balanced 4-coin book: +$8k SOL, +$8k ETH, -$8k AVAX (worse PnL), -$8k LINK (better PnL)
    positions = {
        "SOL": {
            "coin": "SOL", "side": "long", "qty": 80.0, "entry_px": 100.0, "last_mark_px": 100.0,
            "entry_btc_px": 90_000.0, "last_btc_px": 90_000.0,
            "notional_usd": 8_000.0, "signed_notional_usd": 8_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 0.0, "cum_funding_usd": 0.0,
            "cum_cost_usd": 2.4, "net_pnl_usd": -2.4,
        },
        "ETH": {
            "coin": "ETH", "side": "long", "qty": 8_000.0 / 3_000.0, "entry_px": 3_000.0, "last_mark_px": 3_000.0,
            "entry_btc_px": 90_000.0, "last_btc_px": 90_000.0,
            "notional_usd": 8_000.0, "signed_notional_usd": 8_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 0.0, "cum_funding_usd": 0.0,
            "cum_cost_usd": 2.4, "net_pnl_usd": -2.4,
        },
        "AVAX": {
            "coin": "AVAX", "side": "short", "qty": -200.0, "entry_px": 40.0, "last_mark_px": 40.0,
            "entry_btc_px": 90_000.0, "last_btc_px": 90_000.0,
            "notional_usd": 8_000.0, "signed_notional_usd": -8_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": -120.0, "cum_funding_usd": 0.0,
            "cum_cost_usd": 2.4, "net_pnl_usd": -122.4,
        },
        "LINK": {
            "coin": "LINK", "side": "short", "qty": -400.0, "entry_px": 20.0, "last_mark_px": 20.0,
            "entry_btc_px": 90_000.0, "last_btc_px": 90_000.0,
            "notional_usd": 8_000.0, "signed_notional_usd": -8_000.0, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 150.0, "cum_funding_usd": 0.0,
            "cum_cost_usd": 2.4, "net_pnl_usd": 147.6,
        },
    }
    state_dir = tmp_path / "xs_vol_trim"
    _seed_xsec_state(state_dir, t0=t0, positions=positions, equity_usd=50_000.0)
    cfg = xsec.XSecAlphaConfig(
        rebalance_interval_hours=12.0,
        per_coin_stop_loss_bps=1200.0,
        use_vol_scaled_soft_trim=True,
        soft_trim_sigma=3.0,
        hard_stop_sigma=4.5,
        soft_trim_fraction=0.50,
        max_tick_nav_jump_pct=50.0,
        idle_cash_lending_apr_pct=0.0,
    )

    # Tick 1: SOL drops -9.5% (-950 bps): breaches -3.0*sigma (~-831 bps) but NOT -4.5*sigma (~-1247 bps)
    r1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=_ctxs(90.5),
        candles_by_coin=candles,
        funding_by_coin={},
        exit_only=True,
    )
    assert "SOL" in r1["state"]["positions"]
    assert r1["state"]["positions"]["SOL"]["soft_trim_applied"] is True
    assert r1["state"]["positions"]["SOL"]["notional_usd"] == pytest.approx(8_000.0 * 0.905 * 0.5, rel=0.02)
    assert r1["state"]["soft_trim_triggers_count"] == 1
    assert r1["state"]["stop_loss_triggers_count"] == 0
    assert "SOL" not in r1["state"]["stop_loss_cooldowns"]
    sol_tr1 = [tr for tr in r1["trades"] if tr["coin"] == "SOL"]
    assert len(sol_tr1) == 1
    assert sol_tr1[0]["action"] == "PARTIAL_CLOSE"
    assert sol_tr1[0]["exit_reason"] == "per_coin_soft_trim"
    # Worst opposite-side short (AVAX) trimmed proportionally to preserve INV-08 neutrality
    assert abs(r1["state"]["net_delta_pct"]) <= 2.0
    avax_tr1 = [tr for tr in r1["trades"] if tr["coin"] == "AVAX"]
    assert len(avax_tr1) == 1
    assert avax_tr1[0]["action"] == "PARTIAL_CLOSE"
    assert avax_tr1[0]["exit_reason"] == "stop_loss_neutrality_trim"

    # Tick 2: SOL stays at -10.0% (-1000 bps) -> must NOT soft-trim twice!
    r2 = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t2,
        live_ctxs=_ctxs(90.0),
        candles_by_coin=candles,
        funding_by_coin={},
        exit_only=True,
    )
    assert "SOL" in r2["state"]["positions"]
    assert r2["state"]["soft_trim_triggers_count"] == 1
    assert not any(tr["coin"] == "SOL" for tr in r2["trades"])

    # Tick 3: SOL drops to -14.0% (-1400 bps <= -4.5*sigma) -> FULL hard stop-loss + cooldown + INV-08 preserved!
    r3 = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t3,
        live_ctxs=_ctxs(86.0),
        candles_by_coin=candles,
        funding_by_coin={},
        exit_only=True,
    )
    assert "SOL" not in r3["state"]["positions"]
    assert r3["state"]["stop_loss_triggers_count"] == 1
    assert "SOL" in r3["state"]["stop_loss_cooldowns"]
    assert any(tr["coin"] == "SOL" and tr["action"] == "CLOSE" and tr["exit_reason"] == "per_coin_stop_loss" for tr in r3["trades"])
    assert abs(r3["state"]["net_delta_pct"]) <= 2.0


def _high_vol_four_coin_book(t0: int) -> dict[str, dict[str, Any]]:
    def _leg(coin: str, qty: float, px: float) -> dict[str, Any]:
        signed = qty * px
        return {
            "coin": coin, "side": "long" if qty > 0 else "short", "qty": qty, "entry_px": px, "last_mark_px": px,
            "entry_btc_px": 90_000.0, "last_btc_px": 90_000.0,
            "notional_usd": abs(signed), "signed_notional_usd": signed, "btc_beta": 1.0,
            "opened_ms": t0, "last_accrual_ms": t0, "cum_price_pnl_usd": 0.0, "cum_funding_usd": 0.0,
            "cum_cost_usd": 2.4, "net_pnl_usd": -2.4,
        }

    return {
        "SOL": _leg("SOL", 80.0, 100.0),
        "ETH": _leg("ETH", 8_000.0 / 3_000.0, 3_000.0),
        "AVAX": _leg("AVAX", -200.0, 40.0),
        "LINK": _leg("LINK", -400.0, 20.0),
    }


@pytest.mark.parametrize(
    "base_cfg",
    [
        pytest.param(xsec.XSecAlphaConfig(rebalance_interval_hours=12.0), id="xsec_default"),
        pytest.param(xsec.default_rl_alpha_ensemble_config(), id="xsec_rl_ensemble"),
    ],
)
def test_xsec_default_1200bps_stop_is_hard_ceiling_for_high_vol_coins(
    tmp_path: Path, base_cfg: xsec.XSecAlphaConfig
) -> None:
    """Default per_coin_stop_loss_bps=1200 must cap the vol-scaled stop, not defer to hard_stop_max_bps=2400.

    Regression: with the default 1200 bps the vol-scaled hard stop (4.5*sigma, capped at 2400 bps) replaced the
    1200 bps ceiling, so high-vol coins rode -1300..-2000 bps losses before closing (Dec 2026 live paper stops).
    """
    import dataclasses

    t0 = _ts_utc(2026, 12, 8, 0, 0, 0)
    t1 = t0 + xsec.MS_PER_HOUR
    # hourly vol 2% -> 12h sigma ~= 693 bps -> vol soft trim = 1600 bps (cap), vol hard stop = 2400 bps (cap)
    candles = {
        "BTC": _make_candles_with_vol(t1, base_px=90_000.0, hourly_vol=0.0001, n_hours=120, seed=1),
        "SOL": _make_candles_with_vol(t1, base_px=100.0, hourly_vol=0.02, n_hours=120, seed=2),
        "ETH": _make_candles_with_vol(t1, base_px=3_000.0, hourly_vol=0.02, n_hours=120, seed=3),
        "AVAX": _make_candles_with_vol(t1, base_px=40.0, hourly_vol=0.02, n_hours=120, seed=4),
        "LINK": _make_candles_with_vol(t1, base_px=20.0, hourly_vol=0.02, n_hours=120, seed=5),
    }
    ctxs = {
        "BTC": {"mark_px": 90_000.0, "oi_usd": 5e8, "day_vol_usd": 5e8, "impact_spread_bps": 1.0},
        "SOL": {"mark_px": 86.5, "oi_usd": 1e8, "day_vol_usd": 1e8, "impact_spread_bps": 2.0},
        "ETH": {"mark_px": 3_000.0, "oi_usd": 2e8, "day_vol_usd": 2e8, "impact_spread_bps": 1.5},
        "AVAX": {"mark_px": 40.0, "oi_usd": 8e7, "day_vol_usd": 8e7, "impact_spread_bps": 2.0},
        "LINK": {"mark_px": 20.0, "oi_usd": 8e7, "day_vol_usd": 8e7, "impact_spread_bps": 2.0},
    }
    state_dir = tmp_path / "xs_stop_ceiling"
    _seed_xsec_state(state_dir, t0=t0, positions=_high_vol_four_coin_book(t0), equity_usd=50_000.0)
    assert base_cfg.per_coin_stop_loss_bps == pytest.approx(1200.0)
    assert base_cfg.hard_stop_max_bps > base_cfg.per_coin_stop_loss_bps
    cfg = dataclasses.replace(base_cfg, max_tick_nav_jump_pct=50.0, idle_cash_lending_apr_pct=0.0)

    # SOL -13.5% (-1350 bps residual): beyond the 1200 bps ceiling, well inside the 1600/2400 bps vol-scaled band.
    r1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin={},
        exit_only=True,
    )
    st = r1["state"]
    assert "SOL" not in st["positions"]
    assert st["stop_loss_triggers_count"] == 1
    assert "SOL" in st["stop_loss_cooldowns"]
    assert any(
        tr["coin"] == "SOL" and tr["action"] == "CLOSE" and tr["exit_reason"] == "per_coin_stop_loss"
        for tr in r1["trades"]
    )
    assert abs(st["net_delta_pct"]) <= 2.0


def test_xsec_relative_dvol_guard_ratio_panic_and_missing_baseline_fallback(tmp_path: Path) -> None:
    now_ms = _ts_utc(2026, 12, 8, 12, 0, 0)
    coins = ["BTC", "ETH", "SOL", "AVAX", "LINK", "ARB", "OP", "SUI", "DOGE", "NEAR"]
    ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}
    for idx, c in enumerate(coins):
        base = 90_000.0 if c == "BTC" else (10.0 + idx * 5.0)
        bars = _make_candles_with_vol(now_ms, base_px=base, hourly_vol=0.008, n_hours=200, seed=100 + idx)
        # Differentiate final 24h returns so xsec signal is non-degenerate
        bars[-1]["c"] = bars[-25]["c"] * (1.0 + (0.04 if idx % 2 == 0 else -0.04))
        candles[c] = bars
        ctxs[c] = {
            "mark_px": bars[-1]["c"],
            "oi_usd": 50_000_000.0,
            "day_vol_usd": 50_000_000.0,
            "impact_spread_bps": 2.0,
            "funding_hourly": 0.0001,
        }
        funding[c] = []

    cfg = xsec.XSecAlphaConfig(
        enable_dvol_spike_guard=True,
        dvol_spike_level=65.0,
        dvol_spike_24h_ratio=1.15,
        dvol_spike_ratio_min_level=48.0,
        dvol_extreme_panic_level=95.0,
        use_relative_dvol_guard=True,
        dvol_spike_gross_scale=0.40,
        weight_ema_alpha=1.0,
        min_active_coins=8,
    )

    # 1. Steady elevated DVOL=75.0 with calm 24h ratio=1.02 <= 1.15 -> MUST NOT false-throttle!
    r_plateau = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "dv_plateau",
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 75.0, "btc_dvol_24h_ratio": 1.02},
    )
    assert r_plateau["state"]["dvol_guard"]["active"] is False
    assert r_plateau["state"]["dvol_guard"]["mode"] == "relative_24h"
    assert r_plateau["state"]["dvol_guard"]["gross_scale"] == pytest.approx(1.0)

    # 2. Sudden 24h spike (DVOL=60.0 >= 48.0 AND ratio=1.18 > 1.15) -> 0.40x cut!
    r_spike = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "dv_spike",
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 60.0, "btc_dvol_24h_ratio": 1.18},
    )
    assert r_spike["state"]["dvol_guard"]["active"] is True
    assert r_spike["state"]["dvol_guard"]["gross_scale"] == pytest.approx(0.40)

    # 3. Extreme panic (DVOL=96.0 > 95.0 even with flat ratio=1.01) -> 0.40x cut!
    r_panic = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "dv_panic",
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 96.0, "btc_dvol_24h_ratio": 1.01},
    )
    assert r_panic["state"]["dvol_guard"]["active"] is True
    assert r_panic["state"]["dvol_guard"]["gross_scale"] == pytest.approx(0.40)

    # 4. Missing 24h baseline (ratio=None, DVOL=72.0 > static cap 65.0) -> graceful static fallback!
    r_missing = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "dv_missing_ratio",
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        btc_dvol_snap={"ok": True, "btc_dvol": 72.0, "btc_dvol_24h_ratio": None},
    )
    assert r_missing["state"]["dvol_guard"]["active"] is True
    assert r_missing["state"]["dvol_guard"]["mode"] == "static_fallback"


def test_xsec_h7_partial_realized_pnl_timeline_parity_and_m9_iso8601_z_timestamps(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_xsec_alpha_paper"
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = xsec.XSecAlphaConfig(
        starting_capital_usd=100_000.0,
        per_leg_margin_leverage=3.0,
        maker_fee_bps=1.5,
        min_slippage_bps=1.5,
        use_maker_alo=True,
        idle_cash_lending_apr_pct=0.0,
    )
    t0 = _ts_utc(2026, 12, 8, 10, 0, 0)
    t1 = t0 + xsec.MS_PER_HOUR
    t2 = t1 + xsec.MS_PER_HOUR
    t3 = t2 + xsec.MS_PER_HOUR

    def _apply(ts_ms: int, state: dict[str, Any], positions: dict[str, Any], px_pepe: float, targets: dict[str, float]) -> dict[str, Any]:
        ctxs = {
            "kPEPE": {"mark_px": px_pepe, "impact_spread_bps": 2.0, "oi_usd": 5e7, "day_vol_usd": 5e7},
            "SOL": {"mark_px": 100.0, "impact_spread_bps": 2.0, "oi_usd": 5e7, "day_vol_usd": 5e7},
        }
        plan = {
            "skipped": False,
            "ts_ms": ts_ms,
            "state_dir": state_dir,
            "state_path": state_dir / "state.json",
            "ticks_path": state_dir / "ticks.parquet",
            "trades_path": state_dir / "trades.parquet",
            "cfg": cfg,
            "state": state,
            "positions": positions,
            "ctxs": ctxs,
            "sig_meta": {"betas": {"kPEPE": 1.0, "SOL": 1.0}, "vols": {"kPEPE": 0.015, "SOL": 0.010}},
            "fresh_betas": {"kPEPE": 1.0, "SOL": 1.0},
            "exec_planned_targets": targets,
            "exec_valid_coins": list(targets.keys()),
            "did_rebalance": True,
            "did_drift_recenter": False,
            "dd_cur": 0.0,
            "dt_hours": 1.0,
            "prev_equity": float(state["equity_usd"]),
            "prev_swept": 0.0,
            "prev_last_idle_ms": ts_ms - xsec.MS_PER_HOUR,
            "eff_idle_apr_pct": 0.0,
            "tick_price_pnl": 0.0,
            "tick_funding_pnl": 0.0,
            "tick_idle_yield_usd": 0.0,
            "tick_costs": 0.0,
            "rebal_turnover_usd": 0.0,
            "trade_rows": [],
            "closed_returns_bps": [],
            "nav_guard_triggered": False,
            "build_sha": "wave2test",
            "cfg_hash": "cfgwave2",
            "stopped_coins": {},
            "btc_px_now": 90_000.0,
            "intents": [],
        }
        return xsec.apply_xsec_alpha_fills(plan)

    init_st: dict[str, Any] = {"starting_capital_usd": 100_000.0, "equity_usd": 100_000.0, "hwm_equity_usd": 100_000.0, "positions": {}}
    # Tick 0: OPEN kPEPE (+$10k) & SOL (-$10k)
    r0 = _apply(t0, init_st, {}, 0.0100, {"kPEPE": 10_000.0, "SOL": -10_000.0})
    pepe0 = r0["state"]["positions"]["kPEPE"]
    assert ISO_Z_RE.match(pepe0["opened_at"])
    assert ISO_Z_RE.match(r0["tick"]["observed_at_utc"])
    assert "+00:00" not in r0["tick"]["observed_at_utc"]

    # Tick 1: Simulate -$100 price PnL & +$4 funding, then 40% PARTIAL_CLOSE ($10k -> $6k)
    pepe0["cum_price_pnl_usd"] = -100.0
    pepe0["cum_funding_usd"] = 4.0
    pepe0["net_pnl_usd"] = round(-100.0 + 4.0 - pepe0["cum_cost_usd"], 4)
    r1 = _apply(t1, r0["state"], r0["state"]["positions"], 0.0099, {"kPEPE": 6_000.0, "SOL": -6_000.0})
    pepe1 = r1["state"]["positions"]["kPEPE"]
    assert pepe1["partial_realized_pnl_usd"] < 0.0
    assert pepe1["partial_realized_fees_usd"] > 0.0
    assert pepe1["partial_realized_funding_usd"] == pytest.approx(1.6, abs=0.01)
    assert any(s.get("event") == "PARTIAL_CLOSE" for s in pepe1["timeline_snapshots"])
    trim_row1 = next(tr for tr in r1["trades"] if tr["coin"] == "kPEPE" and tr["action"] == "PARTIAL_CLOSE")
    assert ISO_Z_RE.match(trim_row1["timestamp_utc"])

    # Tick 2: Another -$50 loss & +$2 funding on remaining leg, then 2nd PARTIAL_CLOSE ($6k -> $3k)
    pepe1["cum_price_pnl_usd"] = round(pepe1["cum_price_pnl_usd"] - 50.0, 4)
    pepe1["cum_funding_usd"] = round(pepe1["cum_funding_usd"] + 2.0, 4)
    pepe1["net_pnl_usd"] = round(pepe1["cum_price_pnl_usd"] + pepe1["cum_funding_usd"] - pepe1["cum_cost_usd"], 4)
    r2 = _apply(t2, r1["state"], r1["state"]["positions"], 0.0098, {"kPEPE": 3_000.0, "SOL": -3_000.0})
    pepe2 = r2["state"]["positions"]["kPEPE"]
    assert sum(1 for s in pepe2["timeline_snapshots"] if s.get("event") == "PARTIAL_CLOSE") == 2

    # Tick 3: Final -$30 loss & +$1 funding, then full CLOSE
    pepe2["cum_price_pnl_usd"] = round(pepe2["cum_price_pnl_usd"] - 30.0, 4)
    pepe2["cum_funding_usd"] = round(pepe2["cum_funding_usd"] + 1.0, 4)
    pepe2["net_pnl_usd"] = round(pepe2["cum_price_pnl_usd"] + pepe2["cum_funding_usd"] - pepe2["cum_cost_usd"], 4)
    r3 = _apply(t3, r2["state"], r2["state"]["positions"], 0.0097, {"kPEPE": 0.0, "SOL": 0.0})
    close_row = next(tr for tr in r3["trades"] if tr["coin"] == "kPEPE" and tr["action"] == "CLOSE")
    assert ISO_Z_RE.match(close_row["opened_at"])
    assert ISO_Z_RE.match(close_row["closed_at"])

    # Verify M9 on persisted ticks.parquet
    ticks_df = pd.read_parquet(state_dir / "ticks.parquet")
    assert all(ISO_Z_RE.match(str(v)) for v in ticks_df["observed_at_utc"].tolist())

    # Verify H7 exact parity between trade_timelines.json final snapshot AND /api/v1/trades (_extract_strategy_trades)!
    tl_doc = json.loads((state_dir / "trade_timelines.json").read_text(encoding="utf-8"))
    pepe_tl = next(v for v in tl_doc["trades"].values() if v["pair"] == "kPEPE")
    final_snap = pepe_tl["snapshots"][-1]
    assert sum(1 for s in pepe_tl["snapshots"] if s.get("event") == "PARTIAL_CLOSE") == 2

    closed_api_rows, _ = _extract_strategy_trades(data_root, "xsec_alpha_paper")
    pepe_api = next(r for r in closed_api_rows if r["pair"] == "kPEPE")
    assert final_snap["net_pnl_usd"] == pytest.approx(pepe_api["net_pnl_usd"], abs=0.01)
    assert final_snap["cum_funding_usd"] == pytest.approx(pepe_api["funding_pnl_usd"], abs=0.01)
    assert abs(final_snap["cum_fees_usd"]) == pytest.approx(abs(pepe_api["round_trip_cost_usd"]), abs=0.01)


# ===========================================================================
# 3. Stat-Arb (Opportunity #9 + L5)
# ===========================================================================


def _ar1_series(base: float, phi: float, n: int, shock_last: float, prev_shock: float = 0.0, seed: int = 11) -> list[float]:
    rng = np.random.default_rng(seed)
    x = 0.0
    spreads: list[float] = []
    for _ in range(n - 2):
        x = phi * x + float(rng.normal(0.0, 0.004))
        spreads.append(x)
    spreads.append(prev_shock)
    spreads.append(shock_last)
    return [base * math.exp(s) for s in spreads]


def test_stat_arb_cli_defaults_min_half_life_3_5_and_partial_probe_flags() -> None:
    mod = _load_script("scripts/analytics/run_hl_stat_arb_paper_tick.py", "run_hl_sa_wave2_cli")
    sig = inspect.signature(mod.main)
    assert sig.parameters["min_half_life_hours"].default.default == pytest.approx(3.5)
    assert sig.parameters["partial_entry_on_unconfirmed_z_hook_fraction"].default.default == pytest.approx(0.40)
    assert sig.parameters["partial_entry_min_abs_z"].default.default == pytest.approx(2.5)


def test_stat_arb_partial_probe_entry_on_unconfirmed_z_hook_and_3_5h_half_life(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 8, 12, 0, 0)
    # Build stationary oscillating pairs with ~4h half-life (phi = exp(-ln(2)/4.2) ~= 0.848)
    # Pair 1 (HIGHZ/BTC): |z| ~= 2.60 (accelerating from -1.5 -> -2.60, unconfirmed hook) -> enters at 40% probe!
    # Pair 2 (LOWZ/BTC):  |z| ~= 2.20 (accelerating from -1.0 -> -2.20, < 2.5 min) -> rejected with z_hook_unconfirmed!
    # Pair 3 (RUNAWAY/BTC): |z| ~= 2.95 (>= max_entry_z=2.75, unconfirmed hook) -> rejected with z_hook_unconfirmed!
    btc_flat = [90_000.0] * 80
    osc_base = [100.0 * (1.0 + (0.005 if i % 2 == 0 else -0.005)) for i in range(78)]
    # Craft exact target z-scores: std ~= 0.005 -> -2.60z ~= -0.0138, -2.20z ~= -0.0114, -2.95z ~= -0.0160
    highz_s = osc_base + [100.0 * (1.0 - 0.007), 100.0 * (1.0 - 0.0138)]
    lowz_s = osc_base + [100.0 * (1.0 - 0.005), 100.0 * (1.0 - 0.0114)]
    runaway_s = osc_base + [100.0 * (1.0 - 0.010), 100.0 * (1.0 - 0.0160)]

    # Verify crafted z-scores land in exact buckets
    z_hi = sa.compute_pair_zscore(highz_s, btc_flat, lookback=60)[0]
    z_lo = sa.compute_pair_zscore(lowz_s, btc_flat, lookback=60)[0]
    z_run = sa.compute_pair_zscore(runaway_s, btc_flat, lookback=60)[0]
    assert 2.5 <= abs(z_hi) < 2.75, f"Unexpected z_hi={z_hi}"
    assert 2.0 <= abs(z_lo) < 2.5, f"Unexpected z_lo={z_lo}"
    assert 2.75 <= abs(z_run) < 3.25, f"Unexpected z_run={z_run}"

    closes = {"BTC": btc_flat, "HIGHZ": highz_s, "LOWZ": lowz_s, "RUNAWAY": runaway_s}
    books = {
        c: ([(closes[c][-1] * 0.9999, 100_000.0)], [(closes[c][-1] * 1.0001, 100_000.0)])
        for c in closes
    }

    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=10_000.0,
        entry_z=2.0,
        max_entry_z=2.75,
        hook_confirmed_max_entry_z=3.25,
        stop_z=3.1,
        require_z_hook_confirmation=True,
        max_entry_z_accel=0.0,
        partial_entry_on_unconfirmed_z_hook_fraction=0.40,
        partial_entry_min_abs_z=2.5,
        enable_vol_scaled_sizing=False,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        min_tp_cost_mult=1.0,
    )
    res = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_probe",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HIGHZ", "BTC"), ("LOWZ", "BTC"), ("RUNAWAY", "BTC")),
        candle_closes=closes,
        live_marks={c: closes[c][-1] for c in closes},
        l2_books=books,
    )
    pos = res["state"]["positions"]
    assert "HIGHZ/BTC" in pos
    assert "LOWZ/BTC" not in pos
    assert "RUNAWAY/BTC" not in pos
    hi_pos = pos["HIGHZ/BTC"]
    assert hi_pos["z_hook_partial_probe"] is True
    assert hi_pos["partial_probe_fraction"] == pytest.approx(0.40)
    assert hi_pos["notional_a_usd"] == pytest.approx(4_000.0, rel=1e-3)
    open_tr = next(tr for tr in res["trades_this_tick"] if tr["pair"] == "HIGHZ/BTC" and tr["action"] == "OPEN")
    assert "z_hook_partial_probe(40%)" in open_tr["reason"]

    rejs = res["state"].get("recent_gate_rejections") or []
    assert any(r["symbol"] == "LOWZ/BTC" and r["reason_raw"] == "z_hook_unconfirmed" for r in rejs)
    assert any(r["symbol"] == "RUNAWAY/BTC" and r["reason_raw"] == "z_hook_unconfirmed" for r in rejs)


def test_stat_arb_l5_cum_price_pnl_usd_and_exit_only_overview_strategies_sync(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_stat_arb_paper"
    t0 = _ts_utc(2026, 12, 8, 10, 0, 0)
    t1 = t0 + 3_600_000
    t2 = t1 + 15 * 60_000

    osc_a = [100.0 * (1.0 + (0.005 if i % 2 == 0 else -0.005)) for i in range(58)] + [100.0 * 0.985, 100.0 * 0.988]
    flat_b = [100.0] * 60
    closes0 = {"AAA": osc_a, "BBB": flat_b, "BTC": [90_000.0] * 60}
    books0 = {
        c: ([(closes0[c][-1] * 0.9999, 100_000.0)], [(closes0[c][-1] * 1.0001, 100_000.0)])
        for c in closes0
    }
    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=10_000.0,
        entry_z=2.0,
        exit_z=0.10,
        stop_z=3.5,
        enable_vol_scaled_sizing=False,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.5,
        idle_cash_lending_apr_pct=0.0,
    )

    # Tick 0: Open Long AAA / Short BBB
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        data_root=data_root,
        cfg=cfg,
        now_ms=t0,
        pairs=(("AAA", "BBB"),),
        candle_closes=closes0,
        live_marks={"AAA": osc_a[-1], "BBB": 100.0, "BTC": 90_000.0},
        funding_rates_h={"AAA": -0.0002, "BBB": 0.0003},
        l2_books=books0,
    )
    assert "AAA/BBB" in r0["state"]["positions"]
    assert r0["state"]["cum_price_pnl_usd"] == pytest.approx(0.0)
    assert r0["state"]["summary"]["equity_usd"] == pytest.approx(r0["state"]["equity_usd"])

    # Tick 1 (+1h): AAA rises slightly (+$40 price PnL) + positive funding (+$5) -> verify cum_price_pnl_usd separation
    px_a1 = osc_a[-1] * 1.004
    closes1 = {"AAA": osc_a[1:] + [px_a1], "BBB": flat_b, "BTC": [90_000.0] * 60}
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        data_root=data_root,
        cfg=cfg,
        now_ms=t1,
        pairs=(("AAA", "BBB"),),
        candle_closes=closes1,
        live_marks={"AAA": px_a1, "BBB": 100.0, "BTC": 90_000.0},
        funding_rates_h={"AAA": -0.0002, "BBB": 0.0003},
        l2_books=books0,
    )
    st1 = r1["state"]
    assert st1["cum_funding_usd"] > 0.0
    assert st1["cum_price_pnl_usd"] == pytest.approx(st1["cum_pair_pnl_usd"] - st1["cum_funding_usd"], abs=1e-3)
    assert st1["summary"]["cum_price_pnl_usd"] == pytest.approx(st1["cum_price_pnl_usd"], abs=1e-3)
    p1 = st1["positions"]["AAA/BBB"]
    assert p1["cum_price_pnl_usd"] == pytest.approx(p1["cum_pair_pnl_usd"] - p1["cum_funding_usd"], abs=1e-3)

    # Tick 2 (+15m exit_only): AAA moves by +$12.88 with ZERO trades -> state.json, summary, ticks.parquet, AND /strategies MUST match!
    px_a2 = px_a1 * (1.0 + 12.88 / float(p1["notional_a_usd"]))
    closes2 = {"AAA": closes1["AAA"][:-1] + [px_a2], "BBB": flat_b, "BTC": [90_000.0] * 60}
    r2 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        data_root=data_root,
        cfg=cfg,
        now_ms=t2,
        pairs=(("AAA", "BBB"),),
        candle_closes=closes2,
        live_marks={"AAA": px_a2, "BBB": 100.0, "BTC": 90_000.0},
        funding_rates_h={"AAA": -0.0002, "BBB": 0.0003},
        l2_books=books0,
        exit_only=True,
    )
    assert r2["exit_only"] is True
    assert r2["trades_this_tick"] == []
    st2 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    ticks_df = pd.read_parquet(state_dir / "ticks.parquet")
    assert st2["equity_usd"] > st1["equity_usd"] + 10.0
    assert st2["summary"]["equity_usd"] == pytest.approx(st2["equity_usd"], abs=0.01)
    assert float(ticks_df["equity_usd"].iloc[-1]) == pytest.approx(st2["equity_usd"], abs=0.01)

    # End-to-end parity: /api/v1/strategies/stat_arb_paper summary vs state.json (/overview) -> $0.00 lag!
    detail = build_strategy_detail_payload(data_root, "stat_arb_paper")
    assert detail is not None
    assert detail["summary"]["equity_usd"] == pytest.approx(st2["equity_usd"], abs=0.01)
