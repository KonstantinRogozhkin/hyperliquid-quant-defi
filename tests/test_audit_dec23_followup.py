"""Regressions of the 2026-12-23 fund audit, part two: Phemex funding, feed outages, windowed P&L, leg chasing."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import cex_perp_public as cex
from hl_quant import hl_testnet_executor as ex
from hl_quant.apps.crowding_fade.engine import CrowdingFadeConfig, run_crowding_fade_paper_tick
from hl_quant.apps.hip3_equity_rv.engine import DEFAULT_CLUSTERS, Hip3EquityRvConfig, run_hip3_equity_rv_paper_tick
from hl_quant.apps.testnet_executor import core as executor_core
from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path

HOUR_MS = 3_600_000
T0 = 1_797_984_000_000


# --------------------------------------------------------------------------- Phemex


@pytest.mark.parametrize("products_ok", [True, False])
def test_phemex_rate_is_annualized_by_the_contract_interval(products_ok: bool) -> None:
    def ticker(symbol: str, rate: str) -> dict[str, str]:
        return {"symbol": symbol, "markRp": "1.0", "fundingRateRr": rate, "openInterestRv": "1000", "turnoverRv": "5000"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/public/products":
            rows = [{"symbol": "ONDOUSDT", "fundingInterval": 14400}, {"symbol": "BTCUSDT", "fundingInterval": 28800}]
            return httpx.Response(200 if products_ok else 503, json={"data": {"perpProductsV2": rows}})
        return httpx.Response(200, json={"result": [ticker("ONDOUSDT", "0.0001"), ticker("BTCUSDT", "0.0001")]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        quotes = cex.fetch_phemex_live_quotes(client)
    assert (quotes["BTC"].funding_interval_h, quotes["BTC"].funding_apr_pct) == (8.0, pytest.approx(10.95))
    if products_ok:
        assert quotes["ONDO"].funding_interval_h == 4.0
        assert quotes["ONDO"].funding_apr_pct == pytest.approx(21.9)
        assert quotes["ONDO"].funding_rate_h == pytest.approx(0.0001 / 4.0)
    else:  # an unreadable product list keeps the common 8-hour interval
        assert quotes["ONDO"].funding_interval_h == 8.0


# --------------------------------------------------------------------------- feed outages


def _universe(ts: int) -> dict[str, dict[str, float]]:
    return {
        f"C{i}": {"mark_px": 10.0 + i, "oracle_px": 10.0 + i * 0.99, "prev_day_px": 10.0 + i * 1.02,
                  "funding_h": 1e-5 * (i - 5), "funding_apr_pct": 8.76 * (i - 5), "day_vol_usd": 200e6, "oi_usd": 80e6}
        for i in range(12)
    }


def test_crowding_fade_keeps_its_book_through_a_feed_outage(tmp_path: Path) -> None:
    cfg = CrowdingFadeConfig()
    step = int(cfg.rebalance_interval_hours * HOUR_MS)
    opened = run_crowding_fade_paper_tick(None, state_dir=tmp_path, cfg=cfg, now_ms=T0, universe=_universe(T0))["state"]
    assert opened["positions"]
    out = run_crowding_fade_paper_tick(None, state_dir=tmp_path, cfg=cfg, now_ms=T0 + step, universe={})["state"]
    assert len(out["positions"]) == len(opened["positions"])
    assert out["cum_costs_usd"] == opened["cum_costs_usd"]
    assert out["last_rebalance_ms"] == T0 and out["crowding_snapshot"]["feed_gap"] is True
    # The overdue rebalance runs on the first tick with data.
    back = run_crowding_fade_paper_tick(
        None, state_dir=tmp_path, cfg=cfg, now_ms=T0 + step + HOUR_MS, universe=_universe(T0)
    )["state"]
    assert back["last_rebalance_ms"] == T0 + step + HOUR_MS


@pytest.mark.parametrize("lost", ["everything", "all candles", "candles of one held symbol"])
def test_hip3_equity_rv_keeps_its_book_through_a_feed_outage(tmp_path: Path, lost: str) -> None:
    cfg = Hip3EquityRvConfig(enable_uw_earnings_blackout=False)
    syms = sorted({s for group in DEFAULT_CLUSTERS.values() for s in group})
    ctx = {
        s: {"mark_px": 100.0, "oracle_px": 100.0 + (i % 5) * 0.05, "funding_h": 1e-6 * (i % 7),
            "funding_apr_pct": 0.876 * (i % 7), "day_vol_usd": 50e6, "oi_usd": 50e6}
        for i, s in enumerate(syms)
    }
    closes = {s: [100.0 + ((h * (i + 3)) % 7) * 0.05 for h in range(40)] for i, s in enumerate(syms)}
    opened = run_hip3_equity_rv_paper_tick(
        None, state_dir=tmp_path, cfg=cfg, now_ms=T0, market_ctx=ctx, closes_by_sym=closes
    )["state"]
    held = [p["coin"] for p in opened["positions"]]
    assert held
    bad_ctx = {} if lost == "everything" else ctx
    bad_closes = {**closes, held[0]: []} if lost.startswith("candles of") else {s: [] for s in syms}
    out = run_hip3_equity_rv_paper_tick(
        None, state_dir=tmp_path, cfg=cfg, now_ms=T0 + int(cfg.rebalance_interval_hours * HOUR_MS),
        market_ctx=bad_ctx, closes_by_sym=bad_closes,
    )["state"]
    assert sorted(p["coin"] for p in out["positions"]) == sorted(held)
    assert out["last_rebalance_ms"] == T0 and out["signal_snapshot"]["feed_gap"] is True


# --------------------------------------------------------------------------- windowed sleeve P&L


def test_window_pnl_uses_the_capital_held_at_the_time(tmp_path: Path) -> None:
    """A sleeve loses 10% on $50k, is cut to $5k and then recovers 2%; cash earns 5% APR."""
    ap, xs = tmp_path / "hl_autopilot", tmp_path / "hl_xs_clv_pressure_paper"
    ap.mkdir()
    xs.mkdir()
    child, cash, held = 100.0, 200_000.0, 50_000.0
    fund, sleeve, cuts = [], [], []
    for h in range(0, 49):
        ts = T0 + h * HOUR_MS
        ret = -0.10 if h == 30 else (0.02 if h == 40 else 0.0)
        child *= 1.0 + ret
        held *= 1.0 + ret
        cash *= 1.0 + 0.05 / 8760.0 if h else 1.0
        nav = cash + held
        if h in (0, 32):
            before = {"xs_clv_pressure_paper": held / nav, "tier0_lending_reserve": cash / nav}
            if h == 32:
                cash, held = cash + held - 5_000.0, 5_000.0
            after = {"xs_clv_pressure_paper": held / nav, "tier0_lending_reserve": cash / nav}
            cuts.append({"tick_ms": ts, "gross_equity_usd": nav, "before_weights_json": json.dumps(before),
                         "after_weights_json": json.dumps(after), "turnover_usd": 0.0, "cost_usd": 0.0, "reason": "x"})
        fund.append({"tick_ms": ts, "equity_usd": nav, "gross_equity_usd": nav, "net_equity_usd": nav,
                     "tier0_lending_apr_pct": 5.0, "rebalance_cost_usd": 0.0})
        sleeve.append({"tick_ms": ts, "equity_usd": child})
    pd.DataFrame(fund).to_parquet(ap / "ticks.parquet", index=False)
    pd.DataFrame(cuts).to_parquet(ap / "rebalances.parquet", index=False)
    pd.DataFrame(sleeve).to_parquet(xs / "ticks.parquet", index=False)
    (ap / "state.json").write_text(
        json.dumps({
            "starting_capital_usd": 250_000.0, "gross_equity_usd": nav, "net_equity_usd": nav, "last_tick_ms": ts,
            "sleeves": [
                {"name": "xs_clv_pressure_paper", "allocation_usd": held, "actual_weight_pct": held / nav * 100},
                {"name": "tier0_lending_reserve", "allocation_usd": cash, "actual_weight_pct": cash / nav * 100},
            ],
            "sleeve_allocations_usd": {"xs_clv_pressure_paper": held, "tier0_lending_reserve": cash},
        }),
        encoding="utf-8",
    )
    out = build_autopilot_attribution_payload(tmp_path, window="24h", now_ms=ts)
    by_sleeve = {s["sleeve"]: s["pnl_window_usd"] for s in out["sleeves"]}
    # Today's $5.1k times the window return would report about -$450 instead.
    assert by_sleeve["xs_clv_pressure_paper"] == pytest.approx(-5_000.0 + 100.0, abs=1.0)
    assert by_sleeve["tier0_lending_reserve"] == pytest.approx(fund[-1]["equity_usd"] - fund[23]["equity_usd"] + 4_900.0, abs=1.0)
    rec = out["reconciliation"]
    assert rec["window_sum_sleeve_pnl_usd"] == pytest.approx(rec["window_pnl_usd"], abs=1.0)
    assert rec["window_unattributed_pnl_usd"] == pytest.approx(0.0, abs=1.0)


# --------------------------------------------------------------------------- leg chasing goes through the ledger


PX = {"BTC": 50_000.0, "ETH": 2_000.0}


class _FakeTestnet:
    """Testnet double: the ETH hedge leg rests instead of filling, everything else fills at once."""

    mode = "testnet_live"
    api_url = ex.TESTNET_API_URL
    is_agent_wallet = True

    def __init__(self) -> None:
        self.pos: dict[str, float] = {}
        self.open: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []
        self.oid = 100

    def _reply(self, order: Any, status: dict[str, Any]) -> dict[str, Any]:
        body = {"status": "ok", "response": {"data": {"statuses": [status]}}}
        return {"mode": self.mode, "order": order.to_dict(), "response": body}

    def place_ioc_order(self, order: Any) -> dict[str, Any]:
        self.oid += 1
        sign = 1 if order.side == "buy" else -1
        self.pos[order.coin] = round(self.pos.get(order.coin, 0.0) + sign * order.sz, 8)
        self.fills.append({"coin": order.coin, "side": "B" if sign > 0 else "A", "px": str(order.limit_px),
                           "sz": str(order.sz), "time": int(time.time() * 1000), "oid": self.oid, "tid": self.oid,
                           "cloid": order.cloid, "fee": "0.01"})
        return self._reply(order, {"filled": {"oid": self.oid, "totalSz": str(order.sz), "avgPx": str(order.limit_px)}})

    def place_alo_order(self, order: Any) -> dict[str, Any]:
        if order.coin != "ETH" or order.reduce_only:
            return self.place_ioc_order(order)
        self.oid += 1
        self.open.append({"coin": "ETH", "oid": self.oid, "side": "B" if order.side == "buy" else "A",
                          "sz": str(order.sz), "limitPx": str(order.limit_px), "cloid": order.cloid})
        return self._reply(order, {"resting": {"oid": self.oid}})

    def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
        return [self.place_alo_order(o) for o in orders]

    def cancel_all_open_orders(self, orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        gone = {o["oid"] for o in orders}
        self.open = [o for o in self.open if o["oid"] not in gone]
        body = {"status": "ok", "response": {"data": {"statuses": ["success"]}}}
        return [{"mode": self.mode, "coin": o["coin"], "oid": o["oid"], "response": body} for o in orders]

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        return {"mode": self.mode, "response": {"status": "ok"}}

    def account(self) -> ex.AccountSnapshot:
        held = {c: q for c, q in self.pos.items() if abs(q) > 1e-12}
        return ex.AccountSnapshot(
            equity_usd=586.0, free_margin_usd=500.0, positions_sz=held, open_orders=list(self.open),
            observed_at_ms=int(time.time() * 1000), position_notional_usd={c: q * PX[c] for c, q in held.items()},
            position_entry_px=dict(PX), recent_fills=list(self.fills),
        )


def test_chased_leg_is_in_the_ledger_and_does_not_halt_the_next_cycle(tmp_path: Path) -> None:
    fake, weights = _FakeTestnet(), {"BTC": 0.2, "ETH": -0.2}
    meta = {"BTC": ex.AssetSpec("BTC", 5, 40), "ETH": ex.AssetSpec("ETH", 4, 25)}
    limits = ex.RiskLimits(
        max_entry_oracle_dev_pct=1, min_entry_top5_depth_usd=0, min_entry_depth_order_mult=0, max_post_trade_net_delta_pct=0
    )

    def bbo() -> dict[str, tuple[float, float, int]]:
        now = int(time.time() * 1000)
        return {c: (p * (1 - 1e-5), p * (1 + 1e-5), now) for c, p in PX.items()}

    def cycle() -> dict[str, Any]:
        return executor_core.run_executor_with_v2_core(
            account=fake.account(), target_weights=weights, meta=meta, bbo=bbo(), adapter=fake, limits=limits,  # type: ignore[arg-type]
            data_root=tmp_path, execute_testnet=True, strategy_id="xs_core", reference_px=dict(PX),
        )

    assert cycle()["placed_count"] == 2
    with executor_core.ledger_tracked_adapter(fake, data_root=tmp_path, strategy_id="xs_core") as (adapter, tracked):  # type: ignore[arg-type]
        assert tracked is True
        chased = ex.reconcile_unhedged_leg_imbalance(
            adapter, meta, weights, fetch_account_fn=fake.account, fetch_bbo_fn=lambda _c: bbo(),
            fetch_reference_px_fn=lambda: dict(PX), limits=limits, leg_chase_timeout_s=0.0, max_unhedged_leg_usd=25.0,
            initial_bbo=bbo(),
        )
    assert chased["status"] == "chased_ioc"
    with OrderLedger(default_order_ledger_path(tmp_path), read_only=True) as ledger:
        assert ledger.get_net_positions(venue="testnet_live") == pytest.approx(fake.pos)
    assert cycle()["execution_core"]["boot_halted"] is False


def test_unavailable_ledger_still_allows_reducing_risk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_a: Any, **_k: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(executor_core, "OrderLedger", broken)
    fake = _FakeTestnet()
    with executor_core.ledger_tracked_adapter(fake, data_root=tmp_path, strategy_id="x") as (adapter, tracked):  # type: ignore[arg-type]
        assert adapter is fake and tracked is False
