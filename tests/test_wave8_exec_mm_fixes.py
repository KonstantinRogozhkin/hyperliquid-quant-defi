from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex


def _make_acct(
    equity: float = 10_000.0,
    free_margin: float = 8_000.0,
    positions_sz: dict[str, float] | None = None,
    open_orders: list[dict[str, Any]] | None = None,
    now_ms: int = 1_700_000_000_000,
) -> ex.AccountSnapshot:
    return ex.AccountSnapshot(
        equity_usd=equity,
        free_margin_usd=free_margin,
        positions_sz=dict(positions_sz or {}),
        open_orders=list(open_orders or []),
        observed_at_ms=now_ms,
    )


def test_hwm_never_decreases_on_restart_or_normal_ticks(tmp_path: Path) -> None:
    hwm_path = tmp_path / "hl_testnet_hwm.json"
    ex.save_high_water_mark(hwm_path, 1_000.0, net_external_flow_usd=1_000.0, last_equity_usd=1_000.0)
    assert ex.load_high_water_mark(hwm_path) == pytest.approx(1_000.0)

    # Normal tick or restart passing a lower equity must NEVER re-anchor HWM downward
    ex.save_high_water_mark(hwm_path, 920.0, net_external_flow_usd=1_000.0, last_equity_usd=920.0)
    assert ex.load_high_water_mark(hwm_path) == pytest.approx(1_000.0)

    # Higher equity ratchets HWM upward monotonically
    ex.save_high_water_mark(hwm_path, 1_080.0, net_external_flow_usd=1_000.0, last_equity_usd=1_080.0)
    assert ex.load_high_water_mark(hwm_path) == pytest.approx(1_080.0)

    # execute_rebalance_cycle preserves max(prev_hwm, current_equity) and triggers drawdown kill-switch
    now_ms = 1_700_000_000_000
    acct_dd = _make_acct(equity=980.0, free_margin=980.0, now_ms=now_ms)
    meta = {"BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=20)}
    bbo = {"BTC": (50_000.0, 50_010.0, now_ms)}
    res = ex.execute_rebalance_cycle(
        acct_dd,
        {"BTC": 0.2},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=ex.RiskLimits(max_drawdown_pct=5.0),
        high_water_mark_usd=1_080.0,
        now_ms=now_ms,
    )
    assert res["high_water_mark_usd"] == pytest.approx(1_080.0)
    assert res["status"] == "kill_switch_triggered"
    assert any(v.startswith("drawdown_limit:") for v in res["violations"])


def test_illiquid_testnet_traps_and_thin_l2_rejected() -> None:
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    limits = ex.RiskLimits.strict_testnet_alo()
    traps = ("WLFI", "TRUMP", "SKY", "XMR", "LIT", "VVV")
    for coin in traps:
        assert coin in limits.blocked_coins

    now_ms = 1_700_000_000_000
    meta = {c: ex.AssetSpec(c, sz_decimals=2, max_leverage=10) for c in ("BTC", "ETH", *traps)}
    bbo = {
        "BTC": (50_000.0, 50_005.0, now_ms),
        "ETH": (3_000.0, 3_001.0, now_ms),
        "WLFI": (1.0, 1.0005, now_ms),
        "TRUMP": (10.0, 10.005, now_ms),
        "SKY": (0.1, 0.10005, now_ms),
        "XMR": (150.0, 150.05, now_ms),
        "LIT": (1.0, 1.0005, now_ms),
        "VVV": (5.0, 5.002, now_ms),
    }
    depth = {c: (50_000.0, 50_000.0) for c in bbo}
    # Crossed/zero book must also be rejected by L2 liquidity filters
    bad_l2 = ex.evaluate_testnet_l2_liquidity_filters(
        {"BAD_ZERO": (0.0, 10.0, now_ms), "BAD_CROSSED": (10.5, 10.0, now_ms)},
        limits,
        book_depth_usd={"BAD_ZERO": (10_000.0, 10_000.0), "BAD_CROSSED": (10_000.0, 10_000.0)},
    )
    assert "testnet_l2_spread_exceeded" in bad_l2["BAD_ZERO"]
    assert "testnet_l2_spread_exceeded" in bad_l2["BAD_CROSSED"]

    acct = _make_acct(equity=10_000.0, free_margin=9_000.0, now_ms=now_ms)
    weights = {"BTC": 0.15, "ETH": -0.15, **{c: 0.05 for c in traps}}
    res = ex.execute_rebalance_cycle(
        acct,
        weights,
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        book_depth_usd=depth,
        reference_px={c: 0.5 * (v[0] + v[1]) for c, v in bbo.items()},
        now_ms=now_ms,
    )
    placed_coins = {o["coin"] for o in res["orders"]}
    assert placed_coins.isdisjoint(set(traps))
    assert "surveillance_meta" in res
    assert res["surveillance_meta"]["algo_id"]


class _PartialSecondLegAdapter:
    """Mock adapter where leg_a ALO fills immediately, leg_b ALO rests unfilled, and IOC fills."""

    def __init__(self, acct_ref: dict[str, ex.AccountSnapshot]) -> None:
        self.acct_ref = acct_ref
        self.bulk_alo_batches: list[list[ex.PlannedOrder]] = []
        self.ioc_orders: list[ex.PlannedOrder] = []
        self.cancelled: list[dict[str, Any]] = []

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        if any(o.tif != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires pure ALO batch")
        self.bulk_alo_batches.append(list(orders))
        out: list[dict[str, Any]] = []
        for idx, o in enumerate(orders):
            if o.coin == "SOL":
                # Simulate full ALO fill on leg_a (SOL)
                cur = self.acct_ref["acct"]
                pos = dict(cur.positions_sz)
                pos["SOL"] = pos.get("SOL", 0.0) + (o.sz if o.side == "buy" else -o.sz)
                self.acct_ref["acct"] = _make_acct(
                    equity=cur.equity_usd,
                    free_margin=cur.free_margin_usd,
                    positions_sz=pos,
                    open_orders=cur.open_orders,
                    now_ms=cur.observed_at_ms,
                )
                out.append({"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"oid": 100 + idx}}]}}})
            else:
                # Simulate resting unfilled ALO on leg_b (BTC)
                cur = self.acct_ref["acct"]
                oo = list(cur.open_orders) + [{"coin": o.coin, "oid": 200 + idx, "reduceOnly": o.reduce_only}]
                self.acct_ref["acct"] = _make_acct(
                    equity=cur.equity_usd,
                    free_margin=cur.free_margin_usd,
                    positions_sz=cur.positions_sz,
                    open_orders=oo,
                    now_ms=cur.observed_at_ms,
                )
                out.append({"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 200 + idx}}]}}})
        return out

    def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        return self.place_bulk_alo_orders([order])[0]

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.ioc_orders.append(order)
        cur = self.acct_ref["acct"]
        pos = dict(cur.positions_sz)
        pos[order.coin] = pos.get(order.coin, 0.0) + (order.sz if order.side == "buy" else -order.sz)
        self.acct_ref["acct"] = _make_acct(
            equity=cur.equity_usd,
            free_margin=cur.free_margin_usd,
            positions_sz=pos,
            open_orders=cur.open_orders,
            now_ms=cur.observed_at_ms,
        )
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"oid": 900}}]}}}

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.cancelled.extend(open_orders)
        cancel_oids = {o.get("oid") for o in open_orders}
        cur = self.acct_ref["acct"]
        self.acct_ref["acct"] = _make_acct(
            equity=cur.equity_usd,
            free_margin=cur.free_margin_usd,
            positions_sz=cur.positions_sz,
            open_orders=[o for o in cur.open_orders if o.get("oid") not in cancel_oids],
            now_ms=cur.observed_at_ms,
        )
        return [{"status": "ok"}]


def test_two_leg_sequential_bounded_ioc_hedge_fallback() -> None:
    now_ms = 1_700_000_000_000
    acct_ref = {"acct": _make_acct(equity=10_000.0, free_margin=9_000.0, now_ms=now_ms)}
    adapter = _PartialSecondLegAdapter(acct_ref)
    meta = {
        "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=10),
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=20),
    }
    bbo = {
        "SOL": (100.0, 100.05, now_ms),
        "BTC": (50_000.0, 50_005.0, now_ms),
    }
    surviving = [
        ex.PlannedOrder(coin="SOL", side="buy", limit_px=100.0, sz=5.0, notional_usd=500.0, reduce_only=False, tif="Alo"),
        ex.PlannedOrder(coin="BTC", side="sell", limit_px=50_005.0, sz=0.01, notional_usd=500.0, reduce_only=False, tif="Alo"),
    ]
    limits = ex.RiskLimits(two_leg_sequential_mode=True, two_leg_first_leg_timeout_s=1.0, ioc_chase_slippage_bps=5.0)
    submitted, placed, meta_out = ex._execute_two_leg_sequential(
        adapter,
        surviving,
        [],
        account=acct_ref["acct"],
        meta=meta,
        bbo=bbo,
        limits=limits,
        order_liquidity_key=lambda o: (1, 100.0 if o.coin == "SOL" else 10_000.0),
        fetch_account_fn=lambda: acct_ref["acct"],
        now_ms=now_ms,
        poll_interval_s=0.0,
        sleep_fn=lambda _: None,
    )
    # Pure-ALO batches must never contain IOC orders
    assert all(all(o.tif == "Alo" for o in batch) for batch in adapter.bulk_alo_batches)
    # Separate canonical IOC hedge order submitted when unhedged delta > 1.5% of slot notional
    assert len(adapter.ioc_orders) == 1
    assert adapter.ioc_orders[0].coin == "BTC"
    assert adapter.ioc_orders[0].tif == "Ioc"
    assert any(ev.get("phase") == "ioc_hedge_completion_fallback" for ev in meta_out["events"])
    assert len(submitted) == len(placed)


def test_tradfi_hip3_exempt_from_btc_dvol_halt() -> None:
    assert mm.is_crypto_dvol_sensitive_coin("xyz:CRCL") is False
    assert mm.is_crypto_dvol_sensitive_coin("io:SKHX") is False
    assert mm.is_crypto_dvol_sensitive_coin("para:SP500") is False
    assert mm.is_crypto_dvol_sensitive_coin("BTC") is True
    assert mm.is_crypto_dvol_sensitive_coin("xyz:MSTR") is True

    assert mm.evaluate_dvol_mm_guard(90.0, coin="xyz:CRCL") == (False, 1.0, 1.0, None)
    halted, _, _, reason = mm.evaluate_dvol_mm_guard(90.0, coin="BTC")
    assert halted is True and reason is not None and reason.startswith("btc_dvol_halt:")

    book = mm.L2BookSnapshot(
        coin="xyz:CRCL",
        observed_ms=1_700_000_000_000,
        best_bid=99.95,
        best_ask=100.05,
        bid_sz1=20.0,
        ask_sz1=20.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=10.0,
    )
    dec = mm.compute_as_quotes(
        book,
        mm.AssetSpec(coin="xyz:CRCL", sz_decimals=2, max_leverage=10),
        inventory_sz=0.0,
        sigma_tau_bps=5.0,
        params=mm.ASParams(),
        btc_dvol=95.0,
    )
    assert dec.halt_reason is None
    assert dec.bid_px is not None and dec.ask_px is not None


def test_discover_mm_target_coins_enforces_min_r2_ok() -> None:
    selected = mm.discover_mm_target_coins(
        None,
        include_hip3_growth=True,
        include_mid_liq_alts=False,
        r2_fit_by_coin={"xyz:NVDA": 0.82, "io:SKHX": 0.0, "io:DRAM": 0.25},
        min_r2_ok=0.5,
    )
    assert "io:SKHX" not in selected
    assert "io:DRAM" not in selected
    assert all(
        {"xyz:NVDA": 0.82, "io:SKHX": 0.0, "io:DRAM": 0.25}.get(c, 1.0) >= 0.5
        for c in selected
    )


def test_tkan_inference_p99_us_and_real_quote_lifetimes_ms(tmp_path: Path) -> None:
    coin = "xyz:NVDA"
    # Fit a tiny pure-NumPy T-KAN forecaster
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "imbalance5": rng.uniform(-0.5, 0.5, size=n),
            "microprice_edge_bps": rng.uniform(-1.0, 1.0, size=n),
            "book_spread_bps": np.full(n, 6.0),
            "depth_ratio": rng.uniform(-0.3, 0.3, size=n),
        }
    )
    fc = tkan.TemporalKANSplineForecaster()
    X, feat_names = fc.build_lagged_matrix(df)
    y = rng.normal(0.0, 0.5, size=n)
    fc.fit(X, y, feature_names=feat_names)

    t0 = 1_700_000_000_000
    params = mm.ASParams.retargeted_hip3_growth(hip3_growth_only=True)
    # Tick 1: initial quote placement at t0
    mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(99.97, 20.0), (99.95, 20.0)], [(100.03, 20.0), (100.05, 20.0)])},
        now_ms=t0,
        tkan_forecasters={coin: fc},
    )
    # Tick 2: 12,000 ms later with mid move -> requote measures actual 12,000.0 ms lifetime (not 350.0)
    res2 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=(coin,),
        params=params,
        snapshots={coin: ([(100.47, 20.0), (100.45, 20.0)], [(100.53, 20.0), (100.55, 20.0)])},
        now_ms=t0 + 12_000,
        tkan_forecasters={coin: fc},
    )
    s2 = res2["summaries"][coin]
    assert s2["tkan_inference_p99_us"] is not None
    assert math.isfinite(float(s2["tkan_inference_p99_us"])) and float(s2["tkan_inference_p99_us"]) > 0.0
    assert s2["quote_lifetimes_ms"] == [12_000.0]
    assert s2["quote_lifetime_p50_ms"] == pytest.approx(12_000.0)
