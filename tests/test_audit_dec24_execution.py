"""Regressions of the 2026-12-24 fund audit: Testnet execution, OrderLedger, reconciliation, circuit breaker."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.apps.testnet_executor import core as executor_core
from scripts.analytics import run_hl_testnet_executor as runner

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
