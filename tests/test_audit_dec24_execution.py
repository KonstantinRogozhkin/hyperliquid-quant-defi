"""Regressions of the 2026-12-24 fund audit: Testnet execution, OrderLedger, reconciliation, circuit breaker."""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_reconciliation as rec
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner
from hl_quant.apps.testnet_executor import core as executor_core
from hl_quant.apps.testnet_executor.ack_drift import acknowledge_position_drift
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path
from scripts.analytics import run_hl_reconciliation_tick as recon_cli
from scripts.analytics import run_hl_testnet_ack_drift as ack_cli
from scripts.analytics import run_hl_testnet_executor as runner
from scripts.analytics import run_hl_testnet_risk_probe as probe_cli

PX = {"BTC": 50_000.0, "ETH": 2_000.0}
META = {"BTC": ex.AssetSpec("BTC", 5, 40), "ETH": ex.AssetSpec("ETH", 4, 25), "AAVE": ex.AssetSpec("AAVE", 2, 10)}
LIMITS = ex.RiskLimits(
    max_entry_oracle_dev_pct=1, min_entry_top5_depth_usd=0, min_entry_depth_order_mult=0, max_post_trade_net_delta_pct=0
)


def _now() -> int:
    return int(time.time() * 1000)


class FakeTestnet:
    """Testnet double with a $586 account: orders fill at once, except on coins listed in ``resting``."""

    mode = "testnet_live"
    api_url = ex.TESTNET_API_URL
    is_agent_wallet = True

    def __init__(self, pos: dict[str, float] | None = None, *, resting: tuple[str, ...] = ()) -> None:
        self.pos: dict[str, float] = dict(pos or {})
        self.resting = resting
        self.open: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []
        self.sent: list[tuple[str, str, str, bool]] = []
        self.oid = 100

    def _reply(self, order: Any, status: dict[str, Any]) -> dict[str, Any]:
        body = {"status": "ok", "response": {"data": {"statuses": [status]}}}
        return {"mode": self.mode, "order": order.to_dict(), "response": body}

    def fill(self, coin: str, side: str, sz: float, px: float, *, cloid: str | None = None) -> None:
        self.oid += 1
        sign = 1 if side == "buy" else -1
        self.pos[coin] = round(self.pos.get(coin, 0.0) + sign * sz, 8)
        self.fills.append({"coin": coin, "side": "B" if sign > 0 else "A", "px": str(px), "sz": str(sz),
                           "time": _now(), "oid": self.oid, "tid": self.oid, "cloid": cloid, "fee": "0.01"})

    def place_ioc_order(self, order: Any) -> dict[str, Any]:
        self.sent.append((order.coin, order.side, order.tif, order.reduce_only))
        self.fill(order.coin, order.side, order.sz, order.limit_px, cloid=order.cloid)
        return self._reply(order, {"filled": {"oid": self.oid, "totalSz": str(order.sz), "avgPx": str(order.limit_px)}})

    def place_alo_order(self, order: Any) -> dict[str, Any]:
        if order.coin not in self.resting or order.reduce_only:
            return self.place_ioc_order(order)
        self.sent.append((order.coin, order.side, order.tif, order.reduce_only))
        self.oid += 1
        self.open.append({"coin": order.coin, "oid": self.oid, "side": "B" if order.side == "buy" else "A",
                          "sz": str(order.sz), "limitPx": str(order.limit_px), "cloid": order.cloid,
                          "reduceOnly": order.reduce_only})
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
            observed_at_ms=_now(), position_notional_usd={c: q * PX.get(c, 100.0) for c, q in held.items()},
            position_entry_px={**PX, "AAVE": 100.0}, recent_fills=list(self.fills),
        )


def _bbo(spread_bps: dict[str, float] | None = None, px: dict[str, float] | None = None) -> dict[str, tuple[float, float, int]]:
    now, wide = _now(), spread_bps or {}
    return {c: (p * (1 - wide.get(c, 0.2) / 2e4), p * (1 + wide.get(c, 0.2) / 2e4), now) for c, p in (px or PX).items()}


def _core_cycle(fake: FakeTestnet, root: Path, weights: dict[str, float], **kwargs: Any) -> dict[str, Any]:
    return executor_core.run_executor_with_v2_core(
        account=fake.account(), target_weights=weights, meta=META, bbo=_bbo(), adapter=fake,  # type: ignore[arg-type]
        limits=kwargs.pop("limits", LIMITS), data_root=root, execute_testnet=True, strategy_id="xs_core",
        reference_px=dict(PX), **kwargs,
    )


# --------------------------------------------------------------------------- entry filter vs held legs


def _run_live_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeTestnet, *, spread_bps: dict[str, float] | None = None,
    mainnet_fails: bool = False, extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    """One ``--execute-testnet`` cycle of the real CLI with +20% BTC / -20% ETH targets and a fake exchange."""
    state = tmp_path / "xs" / "state.json"
    state.parent.mkdir(exist_ok=True)
    legs = {"BTC": {"signed_notional_usd": 20_000}, "ETH": {"signed_notional_usd": -20_000}}
    state.write_text(json.dumps({"equity_usd": 100_000, "positions": legs}))

    def mainnet(*_a: Any, **_k: Any) -> dict[str, risk.AssetCtx]:
        if mainnet_fails:
            raise httpx.ReadTimeout("mainnet /info timed out")
        return {c: risk.AssetCtx(p, p, 5.0, 0.0, 9e8, 5e8) for c, p in PX.items()}

    def quotes(*_a: Any, **_k: Any) -> dict[str, tuple[float, float, int]]:
        return _bbo(spread_bps)

    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "x")
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    monkeypatch.setenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "mainnet")
    monkeypatch.setattr(runner, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *_a, **_k: fake)
    monkeypatch.setattr(ex, "fetch_testnet_meta", lambda _c: {c: META[c] for c in PX})
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda *_a, **_k: fake.account())
    monkeypatch.setattr(ex, "fetch_testnet_book_tops_and_depth", lambda *_a, **_k: (quotes(), {c: (1e5, 1e5) for c in PX}))
    monkeypatch.setattr(ex, "fetch_testnet_book_tops", quotes)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {c: 5.0 for c in PX})
    monkeypatch.setattr(ex, "is_funding_settlement_blackout", lambda *_a, **_k: False)
    # Real Testnet volumes: a few hundred thousand dollars even for BTC.
    monkeypatch.setattr(
        risk, "fetch_testnet_asset_ctxs", lambda _c: {c: risk.AssetCtx(p, p, 5.0, 0.0, 3e5, 2e5) for c, p in PX.items()}
    )
    monkeypatch.setattr(risk, "fetch_mainnet_asset_ctxs", mainnet)
    monkeypatch.setattr(pta, "fetch_all_user_ledger_updates", lambda *_a, **_k: [])
    res = CliRunner().invoke(runner.app, [
        "--execute-testnet", "--signal-source", "xs_funding_shock+xs_funding_vr",
        "--xs-funding-shock-state-json", str(state), "--xs-funding-vr-state-json", str(tmp_path / "none.json"),
        "--micro-alpha-state-json", str(tmp_path / "none.json"), "--xs-meta-combiner-state-json", str(tmp_path / "none.json"),
        "--audit-log", str(tmp_path / "hl_testnet_audit.jsonl"), "--hwm-state", str(tmp_path / "hwm.json"),
        "--mm-audit-log", str(tmp_path / "mm.jsonl"), "--onchain-events-json", str(tmp_path / "none.json"),
        "--min-entry-top5-depth-usd", "500", "--max-major-oracle-dev-pct", "0.35", "--max-entry-spread-bps", "15",
        "--leg-chase-timeout-s", "0", *extra,
    ])
    if res.exception is not None:
        raise res.exception
    return json.JSONDecoder().raw_decode(res.output[res.output.index("{\n"):])[0]


HEDGED = {"BTC": 0.00234, "ETH": -0.0586}  # 20% / -20% of the $586 account


def test_wide_spread_on_a_held_leg_does_not_close_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeTestnet(HEDGED)
    out = _run_live_cli(tmp_path, monkeypatch, fake, spread_bps={"ETH": 20.0})
    assert out["execution_core"]["registry_rejected"] == {"ETH": "impact>15.0bp"}
    assert fake.sent == [] and fake.pos == HEDGED


def test_failed_mainnet_read_blocks_entries_but_keeps_the_book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held = FakeTestnet(HEDGED)
    # A cap of one coin would drop ETH if the ranking still ran on Testnet volumes.
    _run_live_cli(tmp_path, monkeypatch, held, mainnet_fails=True, extra=("--max-active-coins", "1"))
    assert held.sent == [] and held.pos == HEDGED
    flat = FakeTestnet()
    _run_live_cli(tmp_path / "xs", monkeypatch, flat, mainnet_fails=True)
    assert flat.sent == []


def test_ineligible_hedge_leg_also_holds_back_the_opposite_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping only the ETH target used to open BTC alone: EXEC-10 read the one-sided book as intended."""
    fake = FakeTestnet()
    _run_live_cli(tmp_path, monkeypatch, fake, spread_bps={"ETH": 20.0})
    assert fake.sent == [] and fake.pos == {}


def test_mainnet_context_read_retries_transport_errors_but_not_client_errors() -> None:
    calls: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        if len(calls) == 2:
            return httpx.Response(429)
        row = {"markPx": "2000", "oraclePx": "2000", "funding": "0", "dayNtlVlm": "9e8", "openInterest": "1000"}
        return httpx.Response(200, json=[{"universe": [{"name": "ETH"}]}, [row]])

    with httpx.Client(transport=httpx.MockTransport(flaky)) as client:
        assert risk.fetch_mainnet_asset_ctxs(client, retry_delay_s=0.0)["ETH"].day_ntl_vlm_usd == 9e8
    assert len(calls) == 3
    calls.clear()

    def forbidden(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(403)

    with httpx.Client(transport=httpx.MockTransport(forbidden)) as client, pytest.raises(httpx.HTTPStatusError):
        risk.fetch_mainnet_asset_ctxs(client, retry_delay_s=0.0)
    assert len(calls) == 1


# --------------------------------------------------------------------------- leg chase


def _chase(fake: FakeTestnet, weights: dict[str, float], px: dict[str, float], **kwargs: Any) -> dict[str, Any]:
    return ex.reconcile_unhedged_leg_imbalance(
        fake, META, weights, fetch_account_fn=fake.account, fetch_bbo_fn=lambda _c: _bbo(px=px),  # type: ignore[arg-type]
        fetch_reference_px_fn=lambda: dict(px), limits=kwargs.pop("limits", LIMITS), leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=25.0, initial_bbo=_bbo(px=px), **kwargs,
    )


def test_leg_chase_skips_coins_blocked_by_the_entry_filters() -> None:
    weights, px = {"AAVE": 0.08, "BTC": 0.10, "ETH": -0.18}, {**PX, "AAVE": 100.0}
    fake = FakeTestnet({"ETH": -0.0295})  # the ETH leg filled, both longs are missing
    out = _chase(fake, weights, px, blocked_entry_coins={"AAVE"}, enable_beta_hedge_fallback=True)
    assert out["actions"] and "AAVE" not in fake.pos
    # A blocked BTC is not a fallback hedge either: the filled leg is unwound instead.
    fake = FakeTestnet({"ETH": -0.0295})
    _chase(fake, weights, px, blocked_entry_coins={"AAVE", "BTC"}, enable_beta_hedge_fallback=True)
    assert {(coin, ro) for coin, _side, _tif, ro in fake.sent} == {("ETH", True)}


def test_rebalance_cycle_reports_its_entry_blocked_coins(tmp_path: Path) -> None:
    out = _core_cycle(FakeTestnet(), tmp_path, {"BTC": 0.1, "ETH": -0.1}, blocked_entry_coins={"BTC"})
    assert out["entry_blocked_coins"] == ["BTC"]


def test_leg_chase_respects_max_child_usd() -> None:
    fake = FakeTestnet({"ETH": -0.0586})
    limits = ex.RiskLimits(
        max_entry_oracle_dev_pct=1, min_entry_top5_depth_usd=0, min_entry_depth_order_mult=0, max_child_usd=50.0
    )
    out = _chase(fake, {"BTC": 0.2, "ETH": -0.2}, PX, limits=limits)
    children = [a["order"]["notional_usd"] for a in out["actions"]]
    assert out["status"] == "chased_ioc" and len(children) == 2 and max(children) <= 50.5


@pytest.mark.parametrize(("value", "uses_core"), [("enabled", True), ("tru", True), ("off", False), ("0", False)])
def test_misspelled_execution_core_flag_keeps_the_order_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, uses_core: bool
) -> None:
    monkeypatch.setenv("HL_USE_EXECUTION_CORE", value)
    out = _run_live_cli(tmp_path, monkeypatch, FakeTestnet(HEDGED))
    assert ("execution_core" in out) is uses_core


# --------------------------------------------------------------------------- OrderLedger opening balance and drift


def _ledger_positions(root: Path) -> dict[str, float]:
    with OrderLedger(default_order_ledger_path(root), read_only=True) as ledger:
        return ledger.get_net_positions(venue="testnet_live")


def _halted(out: dict[str, Any]) -> bool:
    return bool(out["execution_core"]["boot_halted"])


@pytest.mark.parametrize("corrupt", [False, True])
def test_new_or_quarantined_ledger_takes_the_open_book_as_its_opening_balance(tmp_path: Path, corrupt: bool) -> None:
    fake = FakeTestnet({"BTC": 0.0010, "ETH": -0.0250})
    if corrupt:
        path = default_order_ledger_path(tmp_path)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"garbage" * 1000)
    first = _core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2})
    assert first["placed_count"] == 2 and not _halted(first)
    assert [row["coin"] for row in first["execution_core"]["position_baseline"]] == ["BTC", "ETH"]
    assert _ledger_positions(tmp_path) == pytest.approx(fake.pos)
    # The second cycle used to read the pre-ledger position as drift and stop entries for good.
    second = _core_cycle(fake, tmp_path, {"BTC": 0.1, "ETH": -0.1})
    assert not _halted(second) and second["execution_core"]["position_baseline"] == []
    assert not _halted(_core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2}))


def test_baseline_leaves_market_maker_coins_alone(tmp_path: Path) -> None:
    _core_cycle(FakeTestnet({"BTC": 0.0010, "ETH": -0.0250}), tmp_path, {"ETH": -0.0853}, foreign_coins={"BTC"})
    assert set(_ledger_positions(tmp_path)) == {"ETH"}


@pytest.mark.parametrize("flat_ledger", [False, True])
def test_ledger_with_history_never_accepts_an_unknown_position_by_itself(tmp_path: Path, flat_ledger: bool) -> None:
    fake = FakeTestnet()
    _core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2})
    if flat_ledger:
        _core_cycle(fake, tmp_path, {"BTC": 0.0, "ETH": 0.0})
        assert _ledger_positions(tmp_path) == {}
    fake.pos["BTC"] = 0.0050  # a manual trade
    for _ in range(2):
        out = _core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2})
        assert _halted(out) and out["execution_core"]["position_baseline"] == []
        assert all(reduce_only for *_x, reduce_only in fake.sent[4 if flat_ledger else 2:])


def test_operator_acknowledges_a_drift_that_nothing_else_clears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, flat, hedged = FakeTestnet(), {"BTC": 0.0, "ETH": 0.0}, {"BTC": 0.2, "ETH": -0.2}
    _core_cycle(fake, tmp_path, hedged)
    fake.pos["ETH"] = round(fake.pos["ETH"] + 0.03, 8)  # liquidated / closed by hand: no fill of ours explains it
    for weights in (hedged, flat, flat, hedged):
        assert _halted(_core_cycle(fake, tmp_path, weights))  # even the flat account stays blocked

    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda *_a: fake.account())
    monkeypatch.setattr(risk, "fetch_testnet_asset_ctxs", lambda _c: {c: risk.AssetCtx(p, p, 0.0) for c, p in PX.items()})
    cli = CliRunner()
    before = _ledger_positions(tmp_path)
    preview = json.loads(cli.invoke(ack_cli.app, ["--data-root", str(tmp_path)]).output)
    assert preview["status"] == "preview"
    assert [(d["coin"], d["diff_usd"]) for d in preview["differences"]] == [("ETH", pytest.approx(60.0))]
    assert cli.invoke(ack_cli.app, ["--data-root", str(tmp_path), "--confirm"]).exit_code != 0  # no reason given
    assert _ledger_positions(tmp_path) == before and _halted(_core_cycle(fake, tmp_path, hedged))

    res = cli.invoke(ack_cli.app, ["--data-root", str(tmp_path), "--confirm", "--reason", "liquidated on 24 Dec"])
    done = json.loads(res.output)
    assert done["status"] == "acknowledged" and done["remaining_breaches"] == []
    assert done["corrected"][0]["reason"] == "operator_ack: liquidated on 24 Dec"
    out = _core_cycle(fake, tmp_path, hedged)
    assert not _halted(out) and out["placed_count"] == 2
    assert not _halted(_core_cycle(fake, tmp_path, hedged))


def test_acknowledgement_counts_a_known_fill_once(tmp_path: Path) -> None:
    """The fill of a resting own order is ingested as a fill, not written into the correction as well."""
    fake = FakeTestnet(resting=("ETH",))
    _core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2})
    order = fake.open.pop()
    fake.fill("ETH", "sell", float(order["sz"]), 2000.0, cloid=order["cloid"])
    fake.pos["BTC"] = 0.0050
    out = acknowledge_position_drift(
        data_root=tmp_path, fetch_account_fn=fake.account, asset_ctxs={}, reason="manual BTC trade", confirm=True
    )
    assert [row["coin"] for row in out["corrected"]] == ["BTC"]
    assert _ledger_positions(tmp_path) == pytest.approx(fake.pos)
    assert not _halted(_core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2}))


def test_watchdog_unwind_on_an_unused_ledger_starts_from_the_open_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeTestnet({"BTC": 0.0040, "ETH": -0.0586})  # +$83 net: the watchdog sheds the excess
    _run_live_cli(tmp_path, monkeypatch, fake, extra=("--watchdog-only",))
    assert fake.sent and all(reduce_only for *_x, reduce_only in fake.sent)
    assert _ledger_positions(tmp_path) == pytest.approx(fake.pos)


# --------------------------------------------------------------------------- unknown order status, failed account reads

TWO_LEG = ex.RiskLimits(
    max_entry_oracle_dev_pct=1, min_entry_top5_depth_usd=0, min_entry_depth_order_mult=0, max_post_trade_net_delta_pct=0,
    two_leg_sequential_mode=True, two_leg_first_leg_timeout_s=0.3, two_leg_second_leg_timeout_s=0.1,
)


def _two_leg_cycle(fake: FakeTestnet, root: Path, fetch_account: Any = None) -> dict[str, Any]:
    return _core_cycle(
        fake, root, {"BTC": 0.2, "ETH": -0.2}, limits=TWO_LEG, book_depth_usd={"BTC": (1e6, 1e6), "ETH": (5e5, 5e5)},
        fetch_account_fn=fetch_account or fake.account, fetch_bbo_fn=lambda _c: _bbo(), two_leg_poll_interval_s=0.05,
        audit_log_path=root / "hl_testnet_audit.jsonl",
    )


class LostReply(FakeTestnet):
    """The exchange processes the batch (or not, with ``arrives=False``) but the HTTP reply never comes back."""

    arrives = True

    def place_bulk_alo_orders(self, orders: list[Any]) -> list[dict[str, Any]]:
        if self.arrives:
            super().place_bulk_alo_orders(orders)
        raise httpx.ReadTimeout("read timed out")


def test_first_leg_with_a_lost_reply_is_found_and_cancelled(tmp_path: Path) -> None:
    fake = LostReply(resting=("BTC", "ETH"))
    out = _two_leg_cycle(fake, tmp_path)
    event = out["two_leg_sequential"]["events"][0]
    assert event["phase"] == "first_leg_unfilled_cancelled" and event["first_leg_cancel_unconfirmed"] is False
    assert fake.open == [] and fake.pos == {}
    assert not _halted(_two_leg_cycle(FakeTestnet(), tmp_path))  # the ledger knows the order was cancelled


def test_first_leg_that_never_showed_up_is_reported_as_unconfirmed(tmp_path: Path) -> None:
    fake = LostReply()
    fake.arrives = False
    event = _two_leg_cycle(fake, tmp_path)["two_leg_sequential"]["events"][0]
    assert event["first_leg_cancel_unconfirmed"] is True and event["first_leg_coins"] == ["ETH"]


@pytest.mark.parametrize("fails_for_good", [False, True])
def test_failed_account_poll_never_leaves_the_first_leg_in_the_book(tmp_path: Path, fails_for_good: bool) -> None:
    fake, calls = FakeTestnet(resting=("BTC", "ETH")), [0]

    def flaky() -> ex.AccountSnapshot:
        calls[0] += 1
        if calls[0] == 4 or (fails_for_good and calls[0] > 4):
            raise httpx.HTTPStatusError(
                "429", request=httpx.Request("POST", "http://x"), response=httpx.Response(429)
            )
        return fake.account()

    out = _two_leg_cycle(fake, tmp_path, flaky)
    event = out["two_leg_sequential"]["events"][0]
    assert fake.open == [] and fake.pos == {}
    assert event["phase"] == ("aborted" if fails_for_good else "first_leg_unfilled_cancelled")
    assert event["first_leg_cancel_unconfirmed"] is fails_for_good  # hands the coin over to the leg reconciliation
    assert (tmp_path / "hl_testnet_audit.jsonl").is_file()


def test_single_error_for_a_whole_batch_rejects_every_order(tmp_path: Path) -> None:
    from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter

    class Sdk:
        base_url = ex.TESTNET_API_URL

        def bulk_orders(self, _reqs: Any) -> dict[str, Any]:
            status = {"error": "Insufficient margin to place order. asset=3"}
            return {"status": "ok", "response": {"type": "order", "data": {"statuses": [status]}}}

    sdk = ex.HyperliquidTestnetSDKAdapter.__new__(ex.HyperliquidTestnetSDKAdapter)
    sdk.api_url, sdk._exchange, sdk.is_agent_wallet = ex.TESTNET_API_URL, Sdk(), True  # type: ignore[assignment]
    with OrderLedger(tmp_path / "ledger.sqlite3") as ledger:
        venue = TestnetExecutorVenueAdapter(sdk, ledger=ledger, strategy_id="x")
        recs = venue.place_bulk_alo_orders([ex.PlannedOrder(c, "buy", p, 50.0 / p, 50.0) for c, p in PX.items()])
        assert not any(ex._order_record_succeeded(r) for r in recs)
        assert ledger.get_open_orders() == []
        assert ledger.reconcile_on_boot([], {}, recent_fills=[], venue="testnet_live", mark_prices={}).ok


@pytest.mark.parametrize(("exchange_btc", "ok"), [(0.0, True), (0.001, False)])
def test_reduce_only_order_dropped_by_the_exchange_is_not_lost_in_flight(
    tmp_path: Path, exchange_btc: float, ok: bool
) -> None:
    with OrderLedger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.append_event("ORDER_SUBMITTED", cloid="0xabc", venue="testnet_live", strategy_id="x", coin="BTC",
                            side="sell", reduce_only=True, oid=1, limit_px=50_000.0, order_sz=0.001)
        rep = ledger.reconcile_on_boot([], {"BTC": exchange_btc}, venue="testnet_live", mark_prices=PX)
    assert rep.ok is ok and (rep.reconciled_cancelled == ["0xabc"]) is ok


# --------------------------------------------------------------------------- reconciliation and circuit breaker


def _probe(root: Path, fake: FakeTestnet, now_ms: int) -> None:
    snap = risk.build_risk_snapshot(
        fake.account(), high_water_mark_usd=586.0, asset_ctxs={c: risk.AssetCtx(p, p, 5.0) for c, p in PX.items()},
        book_sides={c: "two_sided" for c in fake.pos}, now_ms=now_ms,
    )
    path = root / "hl_testnet_risk" / "latest.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({**snap, "observed_at_ms": now_ms}))


def _reconcile(root: Path, fake: FakeTestnet, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda *_a, **_k: fake.account())
    monkeypatch.setattr(pta, "fetch_all_user_ledger_updates", lambda *_a, **_k: [])
    with httpx.Client() as client:
        return rec.run_reconciliation_tick(client, data_root=root, account_address="0x" + "1" * 40)


@pytest.mark.parametrize("own", [True, False])
def test_own_fill_after_the_snapshot_is_not_a_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own: bool) -> None:
    fake = FakeTestnet(resting=("ETH",))
    _core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2})  # BTC filled, the ETH ALO order rests
    _probe(tmp_path, fake, _now() - 7 * 60_000)
    fake.fills.clear()
    order = fake.open.pop()
    fake.fill("ETH", "sell", float(order["sz"]), 2000.0, cloid=order["cloid"] if own else None)
    report = _reconcile(tmp_path, fake, monkeypatch)
    assert report["ok"] is own and report["own_fills_since_snapshot"] == int(own)
    cb.evaluate_global_circuit_breaker(tmp_path)
    assert cb.is_entries_halted(tmp_path)[0] is not own


def test_watchdog_close_after_the_snapshot_is_not_a_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeTestnet()
    _core_cycle(fake, tmp_path, {"BTC": 0.2, "ETH": -0.2})
    _probe(tmp_path, fake, _now() - 7 * 60_000)
    fake.fills.clear()
    _core_cycle(fake, tmp_path, {"BTC": 0.0, "ETH": 0.0})
    assert not any(fake.pos.values())
    report = _reconcile(tmp_path, fake, monkeypatch)
    assert report["ok"] is True and report["own_fills_since_snapshot"] == 2


def test_circuit_breaker_is_evaluated_while_testnet_is_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_a: Any, **_k: Any) -> Any:
        raise httpx.ConnectError("testnet down")

    monkeypatch.setattr(ex, "fetch_testnet_account", down)
    monkeypatch.setattr(probe_cli, "_load_dotenv", lambda _p: None)
    events = tmp_path / "hl_onchain_events" / "latest_snapshot.json"
    events.parent.mkdir()
    probe_args = ["--hwm-state", str(tmp_path / "hwm.json"), "--output-json", str(tmp_path / "hl_testnet_risk/latest.json")]
    jobs = ((recon_cli.app, ["--data-root", str(tmp_path)]), (probe_cli.app, probe_args))
    for address in ("0x" + "2" * 40, ""):
        monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", address)
        for app, args in jobs:
            events.write_text(json.dumps({"h6_events": []}))
            cb.clear_circuit_breaker(tmp_path)
            events.write_text(json.dumps({"h6_events": [{"coin": "BTC", "alert": True, "stress_type": "CRASH_BOOK_STRESS"}]}))
            CliRunner().invoke(app, args)
            assert cb.is_entries_halted(tmp_path) == (True, "h6_critical_stress")


def test_stale_circuit_breaker_evaluation_stops_entries(tmp_path: Path) -> None:
    t0 = _now()
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0)
    assert cb.is_entries_halted(tmp_path, now_ms=t0 + 40 * 60_000) == (False, "")
    assert cb.is_entries_halted(tmp_path, now_ms=t0 + 50 * 60_000) == (True, "stale_circuit_breaker_evaluation")
    runner_like = SimpleNamespace(data_root=tmp_path, _cb_stat_cache=None)
    check = LowLatencyExecutionRunner._check_circuit_breaker
    assert check(runner_like, t0) == (False, "")  # type: ignore[arg-type]
    assert check(runner_like, t0 + 50 * 60_000)[0] is True  # type: ignore[arg-type]  # the unchanged file is not cached for good
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 50 * 60_000)
    assert cb.is_entries_halted(tmp_path, now_ms=t0 + 51 * 60_000) == (False, "")


def test_testnet_drift_stops_testnet_but_not_the_fund(tmp_path: Path) -> None:
    """Owner's decision of 2026-12-24: a Testnet position drift must not hold back the fund's rebalancing."""
    import inspect
    import json

    from hl_quant.autopilot import tick as autopilot_tick
    from hl_quant.hl_circuit_breaker import evaluate_global_circuit_breaker, is_entries_halted

    now = 1_798_128_000_000
    fund = frozenset({"reconciliation_drift"})
    assert 'ignore=frozenset({"reconciliation_drift"})' in inspect.getsource(autopilot_tick)

    (tmp_path / "hl_reconciliation").mkdir()
    (tmp_path / "hl_reconciliation" / "latest.json").write_text(json.dumps({"ok": False, "breaches": ["pos_drift:ETH"]}))
    evaluate_global_circuit_breaker(tmp_path, now_ms=now)
    assert is_entries_halted(tmp_path, now_ms=now) == (True, "reconciliation_drift")
    assert is_entries_halted(tmp_path, now_ms=now, ignore=fund) == (False, "")
    # An old evaluation still halts the fund, and so does any other reason next to the drift.
    assert is_entries_halted(tmp_path, now_ms=now + 3_600_000, ignore=fund)[0]
    (tmp_path / "hl_testnet_risk").mkdir()
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(json.dumps({"drawdown_pct": 11.0, "kill_switch_drawdown_pct": 5.0}))
    evaluate_global_circuit_breaker(tmp_path, now_ms=now)
    halted, codes = is_entries_halted(tmp_path, now_ms=now, ignore=fund)
    assert halted and "drawdown_kill_switch" in codes
