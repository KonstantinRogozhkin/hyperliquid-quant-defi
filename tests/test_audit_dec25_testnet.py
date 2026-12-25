"""Regressions of the 2026-12-25 audit: circuit breaker inputs, Testnet execution, its audit log and reports."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Any

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_liquidation_and_funding_alpha as liq
from hl_quant import hl_onchain_event_alpha as oea
from hl_quant import hl_payback as pb
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_reconciliation as rec
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.api.app import _read_testnet_audit_tail, collect_artifact_freshness
from hl_quant.apps.testnet_executor.config import _load_h6_stressed_coins
from hl_quant.apps.testnet_executor.leg_audit import leg_audit_record
from hl_quant.execution.fund_halt import fund_entry_halt
from hl_quant.hl_activity_log import build_activity_log_payload
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.portfolio.neutrality import Neutrality
from hl_quant.storage.order_ledger import OrderEventType, OrderLedger, default_order_ledger_path
from scripts.analytics import run_hl_testnet_executor as runner
from tests.test_audit_dec24_execution import LIMITS, FakeTestnet

T0 = 1_798_128_000_000
MIN = 60_000
BTC_CRASH = {"coin": "BTC", "alert": True, "stress_type": "CRASH_BOOK_STRESS", "day_vol_usd": 2e9}


def _write(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- H6 feed of the circuit breaker


def _scan(root: Path, ts_ms: int, *events: dict[str, Any]) -> Path:
    return _write(root / "hl_onchain_events" / "latest_snapshot.json", {"ts_ms": ts_ms, "h6_events": list(events)})


def _codes(root: Path, now_ms: int, *, fund: bool = True) -> str:
    cb.evaluate_global_circuit_breaker(root, now_ms=now_ms)
    return cb.is_entries_halted(root, now_ms=now_ms, fund=fund)[1]


def test_a_stopped_stress_scan_stops_entries_until_it_is_back(tmp_path: Path) -> None:
    _scan(tmp_path, T0)
    assert _codes(tmp_path, T0 + 44 * MIN) == ""
    late = T0 + 46 * MIN
    assert _codes(tmp_path, late) == _codes(tmp_path, late, fund=False) == "h6_feed_stale"
    # A book that renews the evaluation by itself gets the same answer: the evaluation is new, its data is not.
    assert fund_entry_halt(tmp_path, late + 60 * MIN) == "h6_feed_stale"
    # No pause afterwards: the outage was ours, not the market's.
    back = late + 90 * MIN
    _scan(tmp_path, back)
    assert _codes(tmp_path, back) == _codes(tmp_path, back, fund=False) == ""


@pytest.mark.parametrize("doc", ['{"ts_ms": 17', {"h6_events": []}, "[]"])
def test_an_unreadable_stress_scan_is_not_a_calm_market(tmp_path: Path, doc: Any) -> None:
    _write(tmp_path / "hl_onchain_events" / "latest_snapshot.json", doc)
    assert _codes(tmp_path, T0) == "h6_feed_stale"


def test_a_missing_scan_file_is_a_desk_without_the_scan(tmp_path: Path) -> None:
    assert _codes(tmp_path, T0) == ""


def test_an_outage_of_the_scan_neither_shortens_nor_restarts_a_market_pause(tmp_path: Path) -> None:
    _scan(tmp_path, T0, BTC_CRASH)
    assert _codes(tmp_path, T0) == "h6_critical_stress"
    assert _codes(tmp_path, T0 + 50 * MIN) == "h6_critical_stress,h6_feed_stale"
    _scan(tmp_path, T0 + 55 * MIN)
    assert _codes(tmp_path, T0 + 55 * MIN) == "h6_critical_stress"
    assert _codes(tmp_path, T0 + 61 * MIN) == _codes(tmp_path, T0 + 61 * MIN, fund=False) == ""


def test_an_old_alert_is_reported_as_a_dead_scan(tmp_path: Path) -> None:
    """It used to hold the fund as a market stress for as long as the scan was down."""
    path = _scan(tmp_path, T0, BTC_CRASH)
    assert _codes(tmp_path, T0 + 3 * 24 * 60 * MIN) == "h6_feed_stale"
    assert _load_h6_stressed_coins(path) == set()
    assert _load_h6_stressed_coins(_scan(tmp_path, int(time.time() * 1000), BTC_CRASH)) == {"BTC"}


def _perp(px: float, *, mid_bps: float = 0.0, oracle_gap_bps: float = 0.0, funding_apr_pct: float = 0.0, vol: float = 2e9) -> dict[str, float]:
    return {
        "mark_px": px, "mid_px": px * (1 + mid_bps / 1e4), "oracle_px": px / (1 + oracle_gap_bps / 1e4),
        "funding_hourly": funding_apr_pct / 100 / 24 / 365, "day_vol_usd": vol,
    }


def _liq_snap() -> liq.LiquidationAndFundingAlphaSnapshot:
    return liq.LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=T0, whales_scanned=60, whales_with_positions=30, liq_positions_count=0, clusters=[], funding_micro=[]
    )


def _evm_snap() -> evm.HyperEVMDefiSnapshot:
    chain = evm.HyperEVMChainHealth(
        chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=80.0, l1_block_number=1, usdt0_per_usdc=1.0,
        usdt0_peg_discount_bps=0.0, stable_peg_source="test",
    )
    return evm.HyperEVMDefiSnapshot(
        observed_at_ms=T0, chain=chain, evm_arb=[], l1_read_oracles=[], spot_perp_basis=[], vaults=[], extreme_funding=[]
    )


def _vault(coin: str, usd: float) -> dict[str, Any]:
    return {
        "marginSummary": {"accountValue": "150000000"},
        "assetPositions": [{"position": {"coin": coin, "szi": str(usd / 100), "positionValue": str(abs(usd)), "unrealizedPnl": "0"}}],
    }


def _onchain_tick(root: Path, now_ms: int, perps: dict[str, Any], **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"liq_snap": _liq_snap(), "evm_snap": _evm_snap(), "hlp_child_states": [_vault("ETH", 1.5e6)], "hlp_tvl_usd": 1.5e8}
    marks = {c: p["mark_px"] for c, p in perps.items()}
    return oea.run_onchain_event_tick(
        state_dir=root / "hl_onchain_events", now_ms=now_ms, perps_raw=perps, mark_prices=marks, evm_snapshot_max_age_sec=0,
        **{**args, **kw},
    )


@pytest.mark.parametrize("dead", ["evm_snap", "hlp_child_states", "liq_snap"])
def test_market_stress_reaches_the_breaker_when_another_source_of_the_scan_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead: str
) -> None:
    def down(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("source down")

    monkeypatch.setattr(evm, "run_hyperevm_defi_scan", down)
    monkeypatch.setattr(oea, "fetch_hlp_vault_telemetry", down)
    monkeypatch.setattr(liq, "run_liquidation_and_funding_alpha_scan", down)
    calm = {"BTC": _perp(100.0), "ETH": _perp(100.0)}
    _onchain_tick(tmp_path, T0, calm)
    path = tmp_path / "hl_onchain_events" / "latest_snapshot.json"
    os.utime(path, (time.time() - 3_600, time.time() - 3_600))
    crash = {**calm, "BTC": _perp(100.0, mid_bps=-120.0)}
    with pytest.raises(RuntimeError):  # the job still fails and reports itself
        _onchain_tick(tmp_path, T0 + 60 * MIN, crash, **{dead: None})
    assert _codes(tmp_path, T0 + 61 * MIN) == "h6_critical_stress"
    snap = json.loads(path.read_text())
    assert snap["ts_ms"] == T0 and snap["h5_events"][0]["coin"] == "ETH"  # the other parts keep their own age
    assert collect_artifact_freshness(tmp_path)["onchain_events"]["is_stale"] is True  # and the monitor sees a late scan


@pytest.mark.parametrize("coin", ["BTC", "ETH", "SOL", "HYPE"])
def test_a_lasting_gap_from_the_oracle_in_a_major_stays_a_stress(tmp_path: Path, coin: str) -> None:
    """After minutes of a gap the funding goes past 150% APR; that used to turn the alarm into "crowded funding"."""
    for minute, apr in ((0, 0.0), (15, -900.0), (30, -3230.0), (45, -3230.0)):
        _onchain_tick(tmp_path, T0 + minute * MIN, {coin: _perp(100.0, oracle_gap_bps=-60.0, funding_apr_pct=apr)})
        doc = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + minute * MIN)
        assert doc["fund"]["reasons"][0]["code"] == "h6_critical_stress"
        assert doc["fund"]["cooldown_until_ms"] == T0 + (minute + 60) * MIN


def test_a_small_coin_keeps_its_crowded_funding_discount(tmp_path: Path) -> None:
    row = _onchain_tick(tmp_path, T0, {"INIT": _perp(1.0, oracle_gap_bps=-60.0, funding_apr_pct=-494.0, vol=2e7)})["h6_events"][0]
    assert (row["stress_type"], row["alert"]) == ("CROWDED_FUNDING_BASIS", False)


def test_a_silent_hlp_vault_keeps_the_last_skew_instead_of_reporting_none(tmp_path: Path) -> None:
    perps = {"BTC": _perp(100.0), "ETH": _perp(100.0)}
    _onchain_tick(tmp_path, T0, perps)
    kept = _onchain_tick(tmp_path, T0 + 15 * MIN, perps, hlp_child_states=[])
    assert [(r["coin"], r["ts_ms"], r["hlp_net_usd"]) for r in kept["h5_events"]] == [("ETH", T0, 1.5e6)]
    assert kept["total_logged"]["h5"] == 1  # a kept row is not a new observation
    empty = {"marginSummary": {"accountValue": "150000000"}, "assetPositions": []}
    assert _onchain_tick(tmp_path, T0 + 30 * MIN, perps, hlp_child_states=[empty])["h5_events"] == []
    _onchain_tick(tmp_path, T0 + 45 * MIN, perps)
    assert _onchain_tick(tmp_path, T0 + 106 * MIN, perps, hlp_child_states=[])["h5_events"] == []  # an hour is the limit


# --------------------------------------------------------------------------- Testnet executor

PX = {"BTC": 50_000.0, "ETH": 2_000.0, "SOL": 100.0, "AAVE": 100.0}
META = {c: ex.AssetSpec(c, dec, 25) for c, dec in {"BTC": 5, "ETH": 4, "SOL": 2, "AAVE": 2}.items()}
CROSS = "Post only order would have immediately matched, bbo was {bid:.0f}@{ask:.0f}. asset=3"


def _now() -> int:
    return int(time.time() * 1000)


class Exchange(FakeTestnet):
    """Testnet double with its own prices: PnL follows them, and an IOC may be refused or half filled."""

    def __init__(self, pos: dict[str, float], px: dict[str, float] | None = None, *, ioc_share: dict[str, float] | None = None, **kw: Any) -> None:
        super().__init__(pos, **kw)
        self.px, self.entry, self.ioc_share = dict(px or PX), dict(px or PX), ioc_share or {}
        self.orders: list[Any] = []
        self.leverage_calls: list[str] = []
        self.leverage_ok = True

    def place_ioc_order(self, order: Any) -> dict[str, Any]:
        self.orders.append(order)
        share = self.ioc_share.get(order.coin, 1.0) if order.tif == "Ioc" else 1.0
        if share <= 0.0:
            return self._reply(order, {"error": "Order could not immediately match against any resting orders. asset=0"})
        sz = round(order.sz * share, 8)
        self.fill(order.coin, order.side, sz, order.limit_px, cloid=order.cloid)
        return self._reply(order, {"filled": {"oid": self.oid, "totalSz": str(sz), "avgPx": str(order.limit_px)}})

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        self.leverage_calls.append(coin)
        return {"mode": self.mode, "response": {"status": "ok" if self.leverage_ok else "err"}}

    def net_usd(self) -> float:
        return sum(q * self.px[c] for c, q in self.pos.items())

    def account(self) -> ex.AccountSnapshot:
        held = {c: q for c, q in self.pos.items() if abs(q) > 1e-12}
        pnl = {c: q * (self.px[c] - self.entry[c]) for c, q in held.items()}
        return ex.AccountSnapshot(
            equity_usd=586.0 + sum(pnl.values()), free_margin_usd=500.0, positions_sz=held, open_orders=list(self.open),
            observed_at_ms=_now(), position_notional_usd={c: q * self.px[c] for c, q in held.items()},
            position_entry_px=dict(self.entry), position_unrealized_pnl_usd=pnl, recent_fills=list(self.fills),
        )

    def bbo(self) -> dict[str, tuple[float, float, int]]:
        return {c: (p * (1 - 1e-5), p * (1 + 1e-5), _now()) for c, p in self.px.items()}


def _run_cli(root: Path, mp: pytest.MonkeyPatch, fake: Exchange, book: dict[str, float], *, watchdog: bool = False) -> Any:
    """The real CLI with production flags against ``fake``; ``book`` is the only signal, dollar-neutral as in production."""
    legs = {c: {"signed_notional_usd": w * 1e5} for c, w in book.items()}
    state = _write(root / "hl_xs_funding_shock_paper" / "state.json",
                   {"equity_usd": 1e5, "positions": legs, "post_fill_neutrality": {"limits": {"dollar": 0.0075}}})

    def ctxs(vol: float, oi: float) -> dict[str, risk.AssetCtx]:
        return {c: risk.AssetCtx(p, p, 5.0, 0.0, vol, oi) for c, p in fake.px.items()}

    mp.setenv("HL_TESTNET_PRIVATE_KEY", "x")
    mp.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    mp.setenv("HL_TESTNET_MAX_ALT_WEIGHT", "0.08")
    mp.setenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "mainnet")
    mp.setattr(runner, "_load_dotenv", lambda _p: None)
    mp.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *_a, **_k: fake)
    mp.setattr(ex, "fetch_testnet_meta", lambda _c: META)
    mp.setattr(ex, "fetch_testnet_account", lambda *_a, **_k: fake.account())
    mp.setattr(ex, "fetch_testnet_book_tops_and_depth", lambda *_a, **_k: (fake.bbo(), {c: (1e5, 1e5) for c in fake.px}))
    mp.setattr(ex, "fetch_testnet_book_tops", lambda *_a, **_k: fake.bbo())
    mp.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {c: 5.0 for c in fake.px})
    mp.setattr(ex, "is_funding_settlement_blackout", lambda *_a, **_k: False)
    mp.setattr(risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs(3e5, 2e5))
    mp.setattr(risk, "fetch_mainnet_asset_ctxs", lambda *_a, **_k: ctxs(9e8, 5e8))
    mp.setattr(pta, "fetch_all_user_ledger_updates", lambda *_a, **_k: [])
    none = str(root / "none.json")
    fake.orders.clear()
    return CliRunner().invoke(runner.app, [
        "--execute-testnet", "--signal-source", "xs_funding_shock+xs_funding_vr", "--xs-funding-shock-state-json", str(state),
        "--xs-funding-vr-state-json", none, "--micro-alpha-state-json", none, "--xs-meta-combiner-state-json", none,
        "--audit-log", str(root / "hl_testnet_audit.jsonl"), "--hwm-state", str(root / "hwm.json"),
        "--mm-audit-log", str(root / "mm.jsonl"), "--onchain-events-json", none, "--min-entry-top5-depth-usd", "500",
        "--max-major-oracle-dev-pct", "0.35", "--max-entry-spread-bps", "15", "--allow-coins", ",".join(fake.px), "--neutralize-net",
        *(["--watchdog-only"] if watchdog else ["--two-leg-sequential", "--leg-chase-timeout-s", "0"]),
    ])


def _doc(res: Any) -> dict[str, Any]:
    return json.JSONDecoder().raw_decode(res.output[res.output.index("{\n"):])[0]


def _audit(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "hl_testnet_audit.jsonl").read_text().splitlines()]


def test_a_stopped_coin_does_not_make_the_executor_buy_its_naked_hedge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    book = {"BTC": 0.12, "ETH": -0.20, "SOL": 0.15, "AAVE": -0.07}
    fake = Exchange({"BTC": 0.00141, "ETH": -0.0586, "SOL": 0.88, "AAVE": -0.41})
    fake.px["ETH"] = 2_180.0  # the short loses more than 1.5% of equity
    stop = _doc(_run_cli(tmp_path, monkeypatch, fake, book))
    assert stop["coin_stop_loss_triggered"] == ["ETH"] and "ETH" not in stop["target_weights"]
    assert abs(sum(stop["target_weights"].values())) <= 0.0075 + 1e-9
    for watchdog in (True, False, True, False):  # the cooldown lasts for six cycles
        _run_cli(tmp_path, monkeypatch, fake, book, watchdog=watchdog)
        assert fake.orders == [] and abs(fake.net_usd()) < 0.01 * 586.0


def test_targets_that_cannot_be_neutralized_are_not_chased_either(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Neutrality, "trim", lambda *_a, **_k: None)
    book = {"BTC": 0.12, "ETH": -0.20, "SOL": 0.15, "AAVE": -0.07}
    fake = Exchange({"BTC": 0.00141, "ETH": -0.0586, "SOL": 0.88, "AAVE": -0.41})
    fake.px["ETH"] = 2_180.0
    for watchdog, trades in ((False, True), (True, False), (False, False)):
        _run_cli(tmp_path, monkeypatch, fake, book, watchdog=watchdog)
        assert bool(fake.orders) is trades and all(o.reduce_only for o in fake.orders)
        assert abs(fake.net_usd()) < 0.03 * 586.0


def test_leg_reconciliation_of_a_neutral_book_ignores_the_net_of_its_targets() -> None:
    """Whatever zeroes a target after the neutralization, the missing dollars are not bought back at market."""
    fake = Exchange({"BTC": 0.0012, "AAVE": -0.6})
    kwargs: dict[str, Any] = {
        "fetch_account_fn": fake.account, "fetch_bbo_fn": lambda _c: fake.bbo(), "limits": LIMITS, "leg_chase_timeout_s": 0.0,
        "max_residual_delta_pct_nav": 1.5, "sleep_fn": lambda _s: None,
    }
    out = ex.reconcile_unhedged_leg_imbalance(fake, META, {"BTC": 0.2, "AAVE": -0.1}, expected_net_weight=0.0, **kwargs)  # type: ignore[arg-type]
    assert out["status"] == "hedged" and fake.orders == []
    ex.reconcile_unhedged_leg_imbalance(fake, META, {"BTC": 0.2, "AAVE": -0.1}, **kwargs)  # type: ignore[arg-type]
    assert [o.coin for o in fake.orders] == ["BTC"]  # the default is unchanged: the net of the targets


@pytest.mark.parametrize("watchdog", [False, True])
@pytest.mark.parametrize("broken", ["read_only_file", "unopenable"])
def test_drawdown_flatten_works_without_the_order_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watchdog: bool, broken: str
) -> None:
    ledger = default_order_ledger_path(tmp_path)
    ledger.parent.mkdir(parents=True)
    if broken == "unopenable":
        ledger.mkdir()  # works for root too, unlike a permission bit
    else:
        with OrderLedger(ledger):
            pass
        ledger.chmod(0o444)
        if os.access(ledger, os.W_OK):
            pytest.skip("root ignores file permissions")
    _write(tmp_path / "hwm.json", {"high_water_mark_usd": 640.0, "net_external_flow_usd": 0.0, "last_equity_usd": 586.0})
    fake = Exchange({"BTC": 0.00234, "ETH": -0.0586})
    res = _run_cli(tmp_path, monkeypatch, fake, {"BTC": 0.2, "ETH": -0.2}, watchdog=watchdog)
    doc = _doc(res)
    assert (doc["status"], doc["derisk_mode"], doc["ledger_unavailable"]) == ("kill_switch_triggered", "flatten", True)
    assert all(abs(q) < 1e-9 for q in fake.pos.values())
    assert _audit(tmp_path)[-1]["derisk_mode"] == "flatten"
    assert res.exit_code == 1  # the worker still reports the broken ledger


@pytest.mark.parametrize("watchdog", [False, True])
def test_without_the_ledger_a_healthy_account_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watchdog: bool) -> None:
    default_order_ledger_path(tmp_path).mkdir(parents=True)
    fake = Exchange({"BTC": 0.00234, "ETH": -0.0586})
    res = _run_cli(tmp_path, monkeypatch, fake, {"BTC": 0.05, "ETH": -0.05}, watchdog=watchdog)  # targets ask for a trim
    assert fake.orders == [] and res.exit_code == 1 and _doc(res)["ledger_unavailable"] is True


def test_without_the_ledger_a_coin_that_left_the_paper_books_keeps_its_hedge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The normal cycle closes such a coin and replaces the hedge; without the ledger nothing may be opened."""
    default_order_ledger_path(tmp_path).mkdir(parents=True)
    fake = Exchange({"BTC": 0.00234, "ETH": -0.0586})
    _run_cli(tmp_path, monkeypatch, fake, {"BTC": 0.05, "AAVE": -0.05})
    assert fake.orders == [] and abs(fake.net_usd()) < 1.0


def _tail(path: Path, limit: int) -> list[str]:
    return path.read_text().splitlines()[-limit:] if path.is_file() else []


def test_leg_orders_and_a_naked_position_reach_the_audit_log_and_the_feed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """24 December: the cycle said "ok, one BTC order" while an IOC had bought ETH and the watchdog sold it 12 minutes later."""
    fake = Exchange({"BTC": 0.0012, "ETH": -0.03})
    book = {"BTC": 0.1, "ETH": -0.1}
    assert _doc(_run_cli(tmp_path, monkeypatch, fake, book))["status"] == "ok"
    before = len(_audit(tmp_path))
    fake.fill("BTC", "buy", 0.0012, PX["BTC"])  # the short leg is gone from under the book
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda *_a, **_k: fake.account())
    fake.ioc_share["BTC"] = 0.5
    doc = _doc(_run_cli(tmp_path, monkeypatch, fake, book, watchdog=True))
    sent = [o for o in fake.orders if o.tif == "Ioc"]
    assert sent and doc["leg_reconciliation"]["actions"]
    legs = [r for r in _audit(tmp_path)[before:] if r.get("event") == "leg_reconciliation"]
    assert len(legs) == 1 and legs[0]["placed_count"] == len(legs[0]["orders"]) == len(fake.orders)
    assert legs[0]["status"] == ("ok" if doc["post_fill_neutrality"]["ok"] else "neutrality_review")
    assert "equity_usd" not in legs[0]
    # Its orders are ours for the attribution, and the feed names them.
    assert {f["oid"] for f in fake.fills[-len(fake.orders):]} <= pta.extract_audit_oids(tmp_path / "hl_testnet_audit.jsonl")
    event = max(build_activity_log_payload(tmp_path, tail_fn=_tail)["events"], key=lambda e: e["ts_ms"])
    assert event["level"] == "warn" and "BTC -$" in event["detail_ru"]
    # The dashboards still show the cycle as the last one, and the high-water mark does not drop to zero.
    recent = _read_testnet_audit_tail(tmp_path)
    assert (recent[0]["event"], "event" in recent[1]) == ("leg_reconciliation", False)
    assert recent[0]["high_water_mark_usd"] == pytest.approx(586.0)
    metrics = render_prometheus_metrics({"testnet_audit_recent": [{**recent[0], "status": "neutrality_review"}, *recent[1:]]})
    assert "\nhl_testnet_last_cycle_ok 1\n" in metrics


def test_a_kill_switch_stays_the_last_word_of_the_audit_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One leg of the flatten has filled and the other still rests: that is not a "neutrality review"."""

    class HalfFlat(Exchange):
        def place_ioc_order(self, order: Any) -> dict[str, Any]:
            return self._reply(order, {"resting": {"oid": 7}}) if order.coin == "ETH" else super().place_ioc_order(order)

    _write(tmp_path / "hwm.json", {"high_water_mark_usd": 640.0, "net_external_flow_usd": 0.0, "last_equity_usd": 586.0})
    fake = HalfFlat({"BTC": 0.00234, "ETH": -0.0586})
    doc = _doc(_run_cli(tmp_path, monkeypatch, fake, {"BTC": 0.2, "ETH": -0.2}))
    assert fake.pos["ETH"] and doc["post_fill_neutrality"]["ok"] is False
    assert [r["status"] for r in _audit(tmp_path)] == ["kill_switch_triggered"]


def _leg_record(**kw: Any) -> dict[str, Any] | None:
    result = {"mode": "testnet_live", "status": "ok", "post_fill_neutrality": {"ok": kw.pop("ok", True)}}
    return leg_audit_record(result, kw.pop("legs", None), watchdog=kw.pop("watchdog", False), hwm_usd=640.0, now_ms=T0)


def test_the_second_audit_record_appears_only_when_it_says_something_new() -> None:
    assert _leg_record() is None and _leg_record(legs={"status": "hedged", "actions": []}) is None
    assert _leg_record(ok=False, watchdog=True) is None  # not every 15 minutes
    review = _leg_record(ok=False)
    assert review is not None and review["status"] == "neutrality_review" and review["orders"] == []


def test_the_second_audit_record_does_not_break_the_flatten_streak(tmp_path: Path) -> None:
    flat = {"mode": "testnet_live", "status": "kill_switch_triggered", "derisk_mode": "flatten", "violations": ["drawdown_limit:9%"]}
    log = tmp_path / "hl_testnet_audit.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in ({**flat, "ts_ms": T0}, {**(_leg_record(ok=False) or {}), "ts_ms": T0 + MIN})))
    hwm, moved = ex.reanchor_hwm_after_flatten(
        tmp_path / "hwm.json", log, stored_hwm=640.0, oracle_equity_usd=586.0, gross_notional_usd=0.0, now_ms=T0 + 300 * MIN
    )
    assert (hwm, moved) == (586.0, True)


@pytest.mark.parametrize(("side", "px", "bid", "sent"), [("sell", 49_118.0, 49_123.0, 49_134.0), ("buy", 49_140.0, 49_123.0, 49_123.0)])
def test_post_only_retry_joins_the_book_that_rejected_the_order(side: str, px: float, bid: float, sent: float) -> None:
    """Production, 25 December 00:10: SELL 49118, then 49119, both rejected at 49123@49134 and the cycle was lost."""
    prices: list[float] = []

    class Adapter:
        def place_alo_order(self, order: Any) -> dict[str, Any]:
            prices.append(order.limit_px)
            crosses = order.limit_px <= bid if side == "sell" else order.limit_px >= bid + 11
            status = {"error": CROSS.format(bid=bid, ask=bid + 11)} if crosses else {"resting": {"oid": 1}}
            return {"order": order.to_dict(), "response": {"status": "ok", "response": {"data": {"statuses": [status]}}}}

    order = ex.PlannedOrder(coin="BTC", side=side, limit_px=px, sz=0.00031, notional_usd=15.23)
    reply = ex._submit_alo_orders(Adapter(), [order], meta=META)[0]
    assert prices == [px, sent] and "resting" in str(reply["response"])


@pytest.mark.parametrize(("side", "px", "sent"), [("sell", 100.0, 100.01), ("buy", 105.0, 104.99)])
def test_post_only_retry_does_not_leave_the_front_of_a_wide_book(side: str, px: float, sent: float) -> None:
    """When one tick is enough the order stays the best quote: at the far side of 100@105 it would never fill."""
    prices: list[float] = []

    class Adapter:
        def place_alo_order(self, order: Any) -> dict[str, Any]:
            prices.append(order.limit_px)
            status = {"error": CROSS.format(bid=100.0, ask=105.0)} if len(prices) == 1 else {"resting": {"oid": 1}}
            return {"order": order.to_dict(), "response": {"status": "ok", "response": {"data": {"statuses": [status]}}}}

    ex._submit_alo_orders(Adapter(), [ex.PlannedOrder(coin="SOL", side=side, limit_px=px, sz=1.0, notional_usd=px)], meta=META)
    assert prices == [px, pytest.approx(sent)]


def _two_legs(fake: Exchange, leg_a: list[Any], leg_b: list[Any]) -> dict[str, Any]:
    clock = iter(range(10_000))
    _, _, meta = ex._execute_two_leg_sequential(
        fake, leg_a + leg_b, [], account=fake.account(), meta=META, bbo=fake.bbo(), limits=LIMITS,
        order_liquidity_key=lambda o: (1, 1.0 if o in leg_a else 2.0), fetch_account_fn=fake.account,
        fetch_bbo_fn=lambda _c: fake.bbo(), reference_px=dict(PX), sleep_fn=lambda _s: None, monotonic_fn=lambda: float(next(clock)),
    )
    return meta


def test_a_rejected_unwind_passes_its_whole_size_to_the_next_coin() -> None:
    """The sold leg never fills and the first bought coin cannot be sold back: the second one takes all that is left."""
    fake = Exchange({"AAVE": 2.0}, ioc_share={"ETH": 0.0, "SOL": 0.0}, resting=("ETH",))
    leg_a = [ex.PlannedOrder("SOL", "buy", 100.0, 2.0, 200.0), ex.PlannedOrder("AAVE", "buy", 100.0, 3.0, 300.0)]
    meta = _two_legs(fake, leg_a, [ex.PlannedOrder("ETH", "sell", 2_000.0, 0.25, 500.0)])
    closes = [(o.coin, round(o.sz * PX[o.coin])) for o in fake.orders if o.reduce_only]
    assert closes == [("SOL", 200), ("AAVE", 500)] and fake.net_usd() == pytest.approx(200.0)  # what SOL refused stays
    assert [e["coin"] for e in meta["events"] if e["phase"] == "ioc_reduce_unhedged_fallback"] == ["SOL", "AAVE"]


def _fallback(fake: Exchange, *, depth: dict[str, float]) -> list[str]:
    """Naked SOL that cannot be unwound (no book for it): only the BTC / ETH hedge is left."""
    limits = replace(LIMITS, min_entry_top5_depth_usd=5_000.0)
    ex.reconcile_unhedged_leg_imbalance(
        fake, META, {}, fetch_account_fn=fake.account, limits=limits, leg_chase_timeout_s=0.0, max_residual_delta_pct_nav=1.5,  # type: ignore[arg-type]
        fetch_bbo_fn=lambda _c: {c: q for c, q in fake.bbo().items() if c in ("BTC", "ETH")}, enable_beta_hedge_fallback=True,
        fetch_book_depth_fn=lambda _c: {c: (d, d) for c, d in depth.items()}, sleep_fn=lambda _s: None,
    )
    return [o.coin for o in fake.orders]


def test_the_beta_hedge_needs_depth_and_leverage() -> None:
    deep = {"BTC": 1e5, "ETH": 1e5}
    ok = Exchange({"SOL": 1.2})
    assert _fallback(ok, depth=deep) == ["BTC"] and ok.leverage_calls == ["BTC"]  # not at the exchange default of 20x
    assert _fallback(Exchange({"SOL": 1.2}), depth={**deep, "BTC": 50.0}) == ["ETH"]
    refused = Exchange({"SOL": 1.2})
    refused.leverage_ok = False
    assert _fallback(refused, depth=deep) == [] and refused.leverage_calls == ["BTC", "ETH"]


def test_an_empty_cycle_names_the_reason_for_every_target(tmp_path: Path) -> None:
    fake = Exchange({"BTC": 0.00234, "ETH": -0.0585})
    summary = ex.execute_rebalance_cycle(
        fake.account(), {"BTC": 0.2, "ETH": -0.2, "SOL": 0.05, "AAVE": -0.05}, META, fake.bbo(), fake, limits=LIMITS,  # type: ignore[arg-type]
        blocked_entry_coins={"SOL"}, audit_log_path=tmp_path / "audit.jsonl", data_root=tmp_path, reference_px=dict(PX),
    )
    assert summary["orders"] == []
    assert summary["idle_targets"] == {
        "AAVE": "other_leg", "BTC": "below_min_order:$0.20", "ETH": "below_min_order:$0.20", "SOL": "blocked:entry_filter",
    }
    assert json.loads((tmp_path / "audit.jsonl").read_text())["idle_targets"] == summary["idle_targets"]


# --------------------------------------------------------------------------- reconciliation and reports


def _reconcile(root: Path, mp: pytest.MonkeyPatch, fake: Exchange) -> dict[str, Any]:
    """The 15-minute check right after a risk probe: the probe has already copied the exchange positions."""
    acct = fake.account()
    rows = [{"coin": c, "szi": q, "mark_px": fake.px[c], "notional_usd": q * fake.px[c]} for c, q in acct.positions_sz.items()]
    _write(root / "hl_testnet_risk" / "latest.json", {"observed_at_ms": _now(), "equity_usd": acct.equity_usd, "per_coin": rows})
    mp.setattr(ex, "fetch_testnet_account", lambda *_a, **_k: fake.account())
    mp.setattr(rec, "external_flow_since_snapshot", lambda *_a, **_k: (0.0, "applied"))
    return rec.run_reconciliation_tick(httpx.Client(), data_root=root, account_address="0x" + "2" * 40)


def test_reconciliation_compares_the_exchange_with_the_order_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Exchange({})
    _run_cli(tmp_path, monkeypatch, fake, {"BTC": 0.1, "ETH": -0.1})
    with OrderLedger(default_order_ledger_path(tmp_path)) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING, cloid="0xresting", oid=900, venue="testnet_live", strategy_id="xs", coin="ETH",
            side="sell", order_sz=0.0293, limit_px=PX["ETH"],
        )
    before = default_order_ledger_path(tmp_path).read_bytes()
    assert _reconcile(tmp_path, monkeypatch, fake)["ok"] is True
    # A resting order of ours that filled between two cycles is not a drift, although the ledger has not read it yet.
    fake.fill("ETH", "sell", 0.0293, PX["ETH"], cloid="0xresting")
    assert _reconcile(tmp_path, monkeypatch, fake)["ok"] is True
    # A trade past the ledger stays a drift for as long as it is there, not only until the next risk probe.
    fake.fill("BTC", "sell", 0.01, PX["BTC"], cloid="0xforeign")
    for _ in range(2):
        report = _reconcile(tmp_path, monkeypatch, fake)
        assert report["ok"] is False and report["breaches"] == ["boot_position_drift:BTC:500.00"]
    assert default_order_ledger_path(tmp_path).read_bytes() == before  # the check only reads


def test_paper_books_in_the_ledger_do_not_vouch_for_a_testnet_position(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with OrderLedger(default_order_ledger_path(tmp_path)) as ledger:
        ledger.record_fill(cloid="p1", venue="paper_xs_netted", strategy_id="xs", coin="AAVE", side="buy", fill_sz=3.0, fill_px=100.0)
        ledger.record_fill(cloid="t1", venue="testnet_live", strategy_id="xs", coin="BTC", side="buy", fill_sz=0.001, fill_px=5e4)
    assert rec._latest_live_executor_known_coins(tmp_path) == {"BTC"}


def _alo_log(root: Path) -> Path:
    """112 orders of November and seven of the last week: one filled, five unfilled, one market hedge."""
    def rec_(ts_ms: int, oid: int, tif: str = "Alo") -> dict[str, Any]:
        order = {"coin": "BTC", "side": "buy", "limit_px": 5e4, "sz": 0.001, "notional_usd": 50.0, "tif": tif}
        reply = {"status": "ok", "response": {"data": {"statuses": [{"filled" if tif == "Ioc" else "resting": {"oid": oid}}]}}}
        return {"ts_ms": ts_ms, "mode": "testnet_live", "orders": [{"mode": "testnet_live", "order": order, "response": reply}]}

    day = 86_400_000
    rows = [rec_(T0 - 25 * day, i) for i in range(100)] + [rec_(T0 - day, 200 + i) for i in range(6)] + [rec_(T0 - day, 300, "Ioc")]
    return _write(root / "audit.jsonl", "".join(json.dumps(r) + "\n" for r in rows))


def _attribution(root: Path, **kw: Any) -> pta.PostTradeAttribution:
    fills = [
        {"coin": "BTC", "px": "50000", "sz": "0.001", "side": "B", "fee": "0", "closedPnl": "0", "oid": oid, "time": T0 - 1_000}
        for oid in [*range(80), 200, 300]
    ]
    snap = {
        "account_address": "0xT", "observed_at_ms": T0, "fills": fills, "funding": [], "open_orders": [], "all_mids": {"BTC": 5e4},
        "ledger_updates": [{"time": T0 - 28 * 86_400_000, "delta": {"type": "deposit", "usdc": "1000.0"}}],
        "clearinghouse": {"marginSummary": {"accountValue": "940.0"}, "withdrawable": "940.0", "assetPositions": []},
        "spot": {"balances": []},
    }
    return pta.compute_post_trade_attribution(snap, audit_log_path=_alo_log(root), **kw)


def test_alo_fill_rate_has_a_week_of_its_own_and_ignores_market_hedges(tmp_path: Path) -> None:
    attr = _attribution(tmp_path)
    assert attr.real_alo_fill_rate_pct == pytest.approx(81 / 106 * 100, abs=0.06)
    assert (attr.alo_fill_rate_7d_pct, attr.alo_orders_7d) == (pytest.approx(16.7), 6)
    assert "76.4% за всё время, 16.7% за 7 дней (ордеров: 6)" in pta.format_attribution_markdown(attr)
    assert "ALO Fill 76% за всё время, 17% за 7 дней" in pta.format_attribution_telegram_rich_html(attr)


@pytest.mark.parametrize("shared_week", [True, False])
def test_testnet_and_paper_are_compared_over_a_common_week_only(tmp_path: Path, shared_week: bool) -> None:
    """Testnet counts from 26 November, the paper book from 5 December: their lifetime returns are not a difference."""
    paper, day = tmp_path / "hl_xs_funding_shock_paper", 86_400_000
    _write(paper / "state.json", {"starting_capital_usd": 100_000.0})
    start = T0 - (20 if shared_week else 3) * day
    ticks = [(t, 100_000.0 + 7_000.0 * (t - start) / (T0 - start)) for t in range(start, T0 + 1, day // 4)]
    pd.DataFrame(ticks, columns=["tick_ms", "equity_usd"]).to_parquet(paper / "ticks.parquet")
    history = tmp_path / "equity_history.parquet"
    pd.DataFrame([{"ts_ms": T0 - 7 * day, "equity_usd": 939.0, "net_external_flow_usd": 1_000.0}]).to_parquet(history)
    attr = _attribution(tmp_path, paper_dir=paper, equity_history_path=history)
    cmp, text = attr.paper_comparison or {}, pta.format_attribution_markdown(attr)
    assert cmp["testnet_return_pct"] == pytest.approx(-6.0) and cmp["paper_return_pct"] == pytest.approx(7.0)
    if shared_week:
        week = attr.windowed_attribution["7d"]
        assert cmp["tracking_diff_pct"] == pytest.approx(week["testnet_return_pct"] - week["paper_return_pct"], abs=1e-3)
        assert -3.0 < cmp["tracking_diff_pct"] < -1.0 and "За общие 7 дней" in text
    else:
        assert cmp["tracking_diff_pct"] is None and "Общего периода для сравнения нет" in text


@pytest.mark.parametrize(("signal", "said"), [("xs_funding_shock", "Нет сопоставимых"), ("xs_funding_shock+xs_funding_vr", "Сравнивать не с чем")])
def test_go_live_reconciliation_names_the_real_obstacle(signal: str, said: str) -> None:
    bridge = {"total_tracking_diff_bps": 1.0, "window_applied": True, "data_completeness": {"comparable_sources": False}}
    gate = pb._build_go_live_gate([], [], [], {"reconciliation": {"ok": True}, "attribution": {"signal_source": signal}}, reconciliation_bridge=bridge)
    row = next(c for c in gate["criteria"] if c["id"] == "reconciliation_clean")
    assert row["passed"] is False and row["actual_ru"].startswith(said)
