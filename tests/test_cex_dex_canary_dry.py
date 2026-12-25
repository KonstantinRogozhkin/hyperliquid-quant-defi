"""Dry-run canary of CEX x DEX: it plans, watches and journals orders, and there is no way for it to send one."""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant.apps.cex_dex_canary import CanaryContract, load_contract, run_canary_tick
from hl_quant.apps.cex_dex_canary.contract import CanaryContractError
from hl_quant.apps.cex_dex_canary.engine import JOURNAL, STOP_FILE, clear_halt
from hl_quant.apps.cex_dex_canary.market import BYBIT, HYPERLIQUID, MarketDataGap, OrderSendingDisabled, PublicDataTransport, PublicMarket
from hl_quant.apps.cex_dex_canary.report import summarize, wilson_interval

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/hl_quant/apps/cex_dex_canary"
CONFIG = ROOT / "config/strategies/cex_dex_canary.yaml"
T0 = 1_798_200_000_000
MIN = 60_000


class Exchanges:
    """Both venues behind a mock transport, with a clock that only ``sleep`` moves."""

    def __init__(self) -> None:
        self.now = T0
        self.mid = {HYPERLIQUID: 100.0, BYBIT: 100.0}
        self.prints: dict[str, list[tuple[int, float]]] = {HYPERLIQUID: [], BYBIT: []}
        self.down: set[str] = set()
        self.moves: list[tuple[int, str, float]] = []  # (at_ms, venue, new mid), applied as time passes
        self.requests: list[httpx.Request] = []

    def sleep(self, seconds: float) -> None:
        self.now += int(seconds * 1000)
        for at, venue, mid in [m for m in self.moves if m[0] <= self.now]:
            self.mid[venue] = mid
            self.prints[venue].append((at, mid))
        self.moves = [m for m in self.moves if m[0] > self.now]

    def market(self) -> PublicMarket:
        return PublicMarket(httpx.MockTransport(self._answer), clock_ms=lambda: self.now)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        venue = BYBIT if "bybit" in request.url.host else HYPERLIQUID
        if venue in self.down:
            return httpx.Response(503)
        bid, ask = self.mid[venue] - 0.01, self.mid[venue] + 0.01
        if venue == BYBIT:
            result: dict[str, Any]
            if request.url.path.endswith("orderbook"):
                result = {"b": [[str(bid), "1000"]], "a": [[str(ask), "1000"]]}
            elif request.url.path.endswith("recent-trade"):
                result = {"list": [{"price": str(p), "time": str(t)} for t, p in self.prints[BYBIT]]}
            else:
                result = {"list": [{"status": "Trading", "lotSizeFilter": {"qtyStep": "0.01", "minNotionalValue": "5"}}]}
            return httpx.Response(200, json={"retCode": 0, "result": result})
        kind = json.loads(request.content)["type"]
        if kind == "meta":
            return httpx.Response(200, json={"universe": [{"name": c, "szDecimals": 2} for c in ("ETH", "SOL", "HYPE", "XRP")]})
        if kind == "recentTrades":
            return httpx.Response(200, json=[{"px": str(p), "time": t} for t, p in self.prints[HYPERLIQUID]])
        return httpx.Response(200, json={"levels": [[{"px": str(bid), "sz": "1000"}], [{"px": str(ask), "sz": "1000"}]]})


class Desk:
    def __init__(self, root: Path, **limits: Any) -> None:
        self.root, self.ex = root, Exchanges()
        self.contract = replace(load_contract(CONFIG), **limits)
        self.pairs: dict[str, dict[str, Any]] = {}

    def paper(self, coin: str, *, short_hl: bool = True, venue: str = "bybit", age_min: float = 1.0, funding: float = 0.0) -> None:
        self.pairs[coin] = {
            "coin": coin, "cex_venue": venue, "cex_raw_symbol": f"{coin}USDT", "short_hl": short_hl, "leg_notional_usd": 9_000.0,
            "opened_ms": self.ex.now - int(age_min * MIN), "cum_funding_usd": funding, "entry_one_way_fee_bps": 4.0,
            "entry_exec_slip_bps": 0.95, "est_exit_cost_usd": 4.5,
        }  # fmt: skip

    def tick(self, *, after_min: float = 0.0, paper_age_min: float = 1.0, breaker: dict[str, Any] | None = None) -> dict[str, Any]:
        self.ex.now += int(after_min * MIN)
        paper_path = self.root / "hl_cex_dex_paper/state.json"
        paper_path.parent.mkdir(parents=True, exist_ok=True)
        paper_path.write_text(json.dumps({"last_tick_ms": self.ex.now - int(paper_age_min * MIN), "positions": self.pairs}))
        (self.root / "circuit_breaker.json").write_text(json.dumps(breaker or {"tripped": False, "severity": "ok"}))
        with self.ex.market() as market:
            return run_canary_tick(
                state_dir=self.root / "canary", paper_state_path=paper_path, breaker_path=self.root / "circuit_breaker.json",
                contract=self.contract, market=market, sleep=self.ex.sleep,
            )  # fmt: skip

    def journal(self, event: str) -> list[dict[str, Any]]:
        path = self.root / "canary" / JOURNAL
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if r["event"] == event]


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


# --------------------------------------------------------------------------- nothing can be sent


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("POST", "https://api.hyperliquid.xyz/exchange", {"action": {"type": "order"}}),
        ("POST", "https://api.hyperliquid.xyz/info", {"type": "order"}),
        ("POST", "https://api.hyperliquid.xyz/info", {"type": "meta", "signature": {}}),
        ("POST", "https://api.bybit.com/v5/order/create", {"symbol": "ETHUSDT"}),
        ("GET", "https://api.bybit.com/v5/order/realtime", None),
        ("POST", "https://api.bybit.com/v5/market/orderbook", {}),
        ("GET", "https://api.bybit.com/v5/account/wallet-balance", None),
        ("GET", "http://api.bybit.com/v5/market/orderbook", None),
        ("GET", "https://api.binance.com/fapi/v1/order", None),
    ],
)
def test_transport_blocks_everything_but_public_market_data(method: str, url: str, body: Any) -> None:
    reached: list[str] = []
    inner = httpx.MockTransport(lambda r: reached.append(str(r.url)) or httpx.Response(200, json={}))
    with httpx.Client(transport=PublicDataTransport(inner)) as client, pytest.raises(OrderSendingDisabled):
        client.request(method, url, json=body)
    assert reached == []


def test_transport_blocks_a_public_path_that_carries_credentials() -> None:
    inner = httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    with httpx.Client(transport=PublicDataTransport(inner)) as client, pytest.raises(OrderSendingDisabled):
        client.get("https://api.bybit.com/v5/market/orderbook", headers={"X-BAPI-API-KEY": "k"})


def test_package_has_no_signing_key_or_order_code() -> None:
    allowed = {
        "__future__", "collections", "collections.abc", "dataclasses", "decimal", "fractions", "json", "math", "pathlib", "typing", "httpx",
        "hl_quant.alpha.carry.cex_dex.models", "hl_quant.common.config_loader", "hl_quant.common.degradation", "hl_quant.common.http", "hl_quant.common.io",
        "hl_quant.common.jsonl_log", "hl_quant.common.num", "hl_quant.common.parquet", "hl_quant.execution.fund_halt",
    }  # fmt: skip
    script = ROOT / "scripts/analytics/run_hl_cex_dex_canary_dry_tick.py"
    for path in [*sorted(PACKAGE.glob("*.py")), script]:
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                own = name.startswith("hl_quant.apps.cex_dex_canary")
                assert own or name in allowed or (path == script and name in {"sys", "time", "typer"}), f"{path.name} imports {name}"
        for word in ("/exchange", "/v5/order", "hmac", "eth_account", "environ", "getenv", "PRIVATE_KEY", "API_SECRET"):
            assert word not in source, f"{path.name} mentions {word}"


def test_every_journal_row_says_it_was_not_sent_and_only_public_urls_were_called(desk: Desk) -> None:
    desk.paper("ETH")
    desk.tick()
    rows = [json.loads(line) for line in (desk.root / "canary" / JOURNAL).read_text().splitlines()]
    assert rows and all(r["sent"] is False and r["mode"] == "dry_run" for r in rows)
    assert {(r.method, r.url.path) for r in desk.ex.requests} <= {
        ("POST", "/info"), ("GET", "/v5/market/orderbook"), ("GET", "/v5/market/recent-trade"), ("GET", "/v5/market/instruments-info"),
    }  # fmt: skip


# --------------------------------------------------------------------------- limits


def test_repo_limits_stay_at_250_usd_per_venue_and_dry_run() -> None:
    contract = load_contract(CONFIG)
    assert contract.mode == "dry_run" and contract.capital_usd == 500.0
    assert contract.leg_notional_usd * contract.max_pairs / contract.capital_per_venue_usd <= 2.0
    assert "INIT" not in contract.allowed_coins


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "live"}, {"capital_per_venue_usd": 251.0}, {"leg_notional_usd": 201.0}, {"max_pairs": 4}, {"max_leverage": 2.5},
        {"max_drawdown_pct": 16.0}, {"allowed_coins": ()}, {"leg_notional_usd": float("nan")}, {"capital_per_venue_usd": 200.0},
        {"hedge_after_s": 300.0},
    ],
)  # fmt: skip
def test_limits_above_the_ceilings_are_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(CanaryContractError):
        replace(load_contract(CONFIG), **change)


def test_unknown_key_in_the_limits_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("mode: dry_run\nallowed_coins: [ETH]\nextra_limit: 1\n")
    with pytest.raises(CanaryContractError, match="unknown keys"):
        load_contract(path)
    path.write_text("mode: dry_run\nallowed_coins: [ETH]\napi_url: https://example.com\n")
    with pytest.raises(ValueError, match="api_url"):  # the shared loader refuses endpoints in config files
        load_contract(path)


# --------------------------------------------------------------------------- order life cycle


def test_both_legs_fill_as_makers_only_when_the_market_goes_through_them(desk: Desk) -> None:
    desk.paper("ETH", short_hl=True)
    # We sell on Hyperliquid at 100.01 and buy on Bybit at 99.99.
    desk.ex.moves = [(T0 + 20_000, HYPERLIQUID, 100.05), (T0 + 22_000, BYBIT, 99.95)]
    state = desk.tick()["state"]
    (hl_order, bybit_order) = desk.journal("order_planned")
    assert (hl_order["side"], hl_order["limit_px"], hl_order["tif"]) == ("sell", 100.01, "post_only")
    assert (bybit_order["side"], bybit_order["limit_px"], bybit_order["qty"]) == ("buy", 99.99, hl_order["qty"])
    assert hl_order["notional_usd"] == pytest.approx(150.0, rel=0.01)
    (result,) = desk.journal("pair_result")
    assert result["outcome"] == "maker_maker"
    # Fees 1.5 + 2.0 bps, minus the half spread of 1 bp earned on each side.
    assert result["cost_bps"] == pytest.approx(3.5 - 2.0, abs=0.01) and result["paper_cost_bps"] == pytest.approx(4.95)
    assert state["pairs"]["ETH"]["entry_px"] == {HYPERLIQUID: 100.01, BYBIT: 99.99}


def test_a_touch_is_not_a_fill_and_the_open_is_missed(desk: Desk) -> None:
    desk.paper("ETH")
    desk.ex.prints = {HYPERLIQUID: [(T0 + 5_000, 100.01)], BYBIT: [(T0 + 5_000, 99.99)]}
    state = desk.tick()["state"]
    assert desk.journal("pair_result")[0]["outcome"] == "missed"
    assert state["pairs"] == {} and state["equity_usd"] == 500.0


def test_a_lone_filled_leg_is_hedged_by_crossing_after_ten_seconds(desk: Desk) -> None:
    desk.paper("ETH")
    desk.ex.moves = [(T0 + 20_000, BYBIT, 99.90)]
    desk.tick()
    (result,) = desk.journal("pair_result")
    hl, bybit = result["legs"]
    assert result["outcome"] == "maker_taker" and (hl["how"], bybit["how"]) == ("taker", "maker")
    assert 10.0 <= hl["wait_s"] - bybit["wait_s"] <= 16.0
    assert hl["cost_bps"] == pytest.approx(4.5 + 1.0, abs=0.01)  # taker fee plus half the spread


def test_no_book_for_the_hedge_leaves_the_leg_unhedged_and_halts(desk: Desk) -> None:
    desk.paper("ETH")
    desk.ex.moves = [(T0 + 8_000, BYBIT, 99.90)]
    sleep = desk.ex.sleep

    def _break_after_fill(seconds: float) -> None:
        sleep(seconds)
        if desk.ex.now >= T0 + 12_000:
            desk.ex.down = {HYPERLIQUID}

    desk.ex.sleep = _break_after_fill  # type: ignore[method-assign]
    state = desk.tick()["state"]
    assert desk.journal("pair_result")[0]["outcome"] == "unhedged"
    assert state["halted"] and state["halt_reason"] == "unhedged_leg:ETH" and state["pairs"] == {}
    # The Bybit leg bought at 99.99 is sold into its book (99.89) at once, and the loss is on the account.
    (closed,) = desk.journal("naked_leg_closed")
    assert (closed["venue"], closed["side"], closed["fill_px"]) == (BYBIT, "sell", 99.89) and state["naked_legs"] == {}
    qty, fees = 1.5, 1.5 * (99.99 * 2.0 + 99.89 * 5.5) / 1e4
    assert state["realized_pnl_usd"] == pytest.approx(-0.10 * qty - fees, abs=1e-3)
    assert state["equity_usd"] == pytest.approx(500.0 + state["realized_pnl_usd"], abs=1e-6)


@pytest.mark.parametrize("action", ["open", "close"])
def test_a_leg_without_its_hedge_stays_on_the_book_until_it_is_closed(desk: Desk, action: str) -> None:
    """Both venues go dark right after one leg was filled: the other tick by tick marks the lone leg and closes it."""
    if action == "close":
        _opened(desk)
        desk.pairs.clear()
        desk.ex.now += 30 * MIN
    else:
        desk.paper("ETH")
    start, sleep = desk.ex.now, desk.ex.sleep
    # The Hyperliquid order is filled: a short on open, its buyback on close.
    desk.ex.moves = [(start + 8_000, HYPERLIQUID, 100.10 if action == "open" else 99.90)]

    def _dark_after_fill(seconds: float) -> None:
        sleep(seconds)
        if desk.ex.now >= start + 16_000:
            desk.ex.down = {HYPERLIQUID, BYBIT} if action == "open" else {BYBIT}

    desk.ex.sleep = _dark_after_fill  # type: ignore[method-assign]
    state = desk.tick()["state"]
    assert desk.journal("pair_result")[-1]["outcome"] == "unhedged"
    (leg,) = state["naked_legs"].values()
    left = HYPERLIQUID if action == "open" else BYBIT
    assert (leg["venue"], leg["side"], state["pairs"], state["halted"]) == (left, -1 if action == "open" else 1, {}, True)

    desk.ex.sleep = sleep  # type: ignore[method-assign]
    desk.tick(after_min=30)
    assert desk.journal("naked_leg_open") and not desk.journal("naked_leg_closed")
    desk.ex.down, desk.ex.mid = set(), {HYPERLIQUID: 90.0, BYBIT: 90.0}
    state = desk.tick(after_min=30)["state"]
    (closed,) = desk.journal("naked_leg_closed")
    # Ten dollars a coin: a gain for the short left on Hyperliquid, a loss for the long left on Bybit.
    assert closed["pnl_usd"] == pytest.approx((1 if action == "open" else -1) * 10.0 * leg["qty"], abs=0.4)
    assert state["naked_legs"] == {} and state["equity_usd"] == pytest.approx(500.0 + state["realized_pnl_usd"], abs=1e-6)


def test_the_gain_of_a_leg_left_alone_is_not_forgotten_while_its_venue_is_dark(desk: Desk) -> None:
    """Ten dollars up: Hyperliquid books the loss of its short, and the equal gain on Bybit still counts."""
    _opened(desk)
    desk.pairs.clear()
    desk.ex.now += 30 * MIN
    desk.ex.mid = {HYPERLIQUID: 110.0, BYBIT: 110.0}
    start, sleep = desk.ex.now, desk.ex.sleep
    desk.ex.moves = [(start + 8_000, HYPERLIQUID, 109.90)]

    def _bybit_dark(seconds: float) -> None:
        sleep(seconds)
        desk.ex.down = {BYBIT} if desk.ex.now >= start + 16_000 else set()

    desk.ex.sleep = _bybit_dark  # type: ignore[method-assign]
    state = desk.tick()["state"]
    (leg,) = state["naked_legs"].values()
    assert (leg["venue"], leg["open_pnl_usd"]) == (BYBIT, pytest.approx(10.0 * leg["qty"], abs=0.1))
    assert state["equity_usd"] == pytest.approx(500.0, abs=0.3)


def test_blind_session_is_not_counted_as_a_missed_order(desk: Desk) -> None:
    desk.paper("ETH")
    sleep = desk.ex.sleep

    def _down(seconds: float) -> None:
        sleep(seconds)
        desk.ex.down = {HYPERLIQUID, BYBIT}

    desk.ex.sleep = _down  # type: ignore[method-assign]
    state = desk.tick()["state"]
    assert desk.journal("pair_result")[0]["outcome"] == "no_data"
    assert state["summary"]["pair_sessions"] == 0


def _opened(desk: Desk, coin: str = "ETH", **paper: Any) -> dict[str, Any]:
    desk.paper(coin, **paper)
    now = desk.ex.now
    desk.ex.moves = [(now + 6_000, HYPERLIQUID, 100.05), (now + 6_000, BYBIT, 99.95)]
    state = desk.tick()["state"]
    assert coin in state["pairs"]
    desk.ex.mid = {HYPERLIQUID: 100.0, BYBIT: 100.0}
    desk.ex.prints = {HYPERLIQUID: [], BYBIT: []}
    return state


def test_pair_closes_when_the_paper_pair_is_gone_and_crosses_at_the_deadline(desk: Desk) -> None:
    _opened(desk, funding=2.0)
    desk.pairs["ETH"]["cum_funding_usd"] = 8.0  # the $9000 paper leg earned $6 since then
    held = desk.tick(after_min=30)["state"]
    assert held["pairs"]["ETH"]["funding_usd"] == pytest.approx(6.0 * 150.0 / 9_000.0, rel=0.01)
    desk.pairs.clear()
    state = desk.tick(after_min=30)["state"]
    result = desk.journal("pair_result")[-1]
    assert (result["action"], result["outcome"], result["took_s"]) == ("close", "taker_taker", 120.0)
    assert all(o["reduce_only"] for o in desk.journal("order_planned")[-2:])
    assert result["paper_cost_bps"] == pytest.approx(5.0)  # $4.5 on a $9000 leg
    # Sold at 100.01 and bought back at 100.01, bought at 99.99 and sold at 99.99: the prices cancel out.
    fees_bps = (1.5 + 2.0) + (4.5 + 5.5)
    assert state["pairs"] == {} and state["realized_pnl_usd"] == pytest.approx(0.1 - 150.0 * fees_bps / 1e4, abs=0.002)
    assert state["equity_usd"] == pytest.approx(500.0 + state["realized_pnl_usd"])


def test_flipped_paper_pair_is_closed_first(desk: Desk) -> None:
    _opened(desk, short_hl=True)
    desk.paper("ETH", short_hl=False)
    desk.tick(after_min=30)
    assert desk.journal("pair_result")[-1]["action"] == "close"


# --------------------------------------------------------------------------- what is not traded


def test_signals_outside_the_contract_are_skipped_once_with_a_reason(desk: Desk) -> None:
    desk.paper("INIT")
    desk.paper("SOL", age_min=60)
    desk.paper("ZEC", venue="okx")
    desk.tick()
    desk.tick(after_min=30)
    assert [(r["coin"], r["reason"]) for r in desk.journal("signal_skipped")] == [("INIT", "coin_not_allowed"), ("SOL", "signal_too_old")]
    assert desk.journal("order_planned") == []


def test_no_more_than_max_pairs_and_the_newest_signals_win(tmp_path: Path) -> None:
    desk = Desk(tmp_path, max_pairs=2)
    for age, coin in enumerate(("ETH", "SOL", "HYPE"), start=1):
        desk.paper(coin, age_min=age)
    desk.tick()
    assert {r["coin"] for r in desk.journal("order_planned")} == {"ETH", "SOL"}
    assert [(r["coin"], r["reason"]) for r in desk.journal("signal_skipped")] == [("HYPE", "no_free_slot")]


def test_stale_paper_state_trades_in_neither_direction(desk: Desk) -> None:
    _opened(desk)
    desk.pairs.clear()
    desk.paper("SOL")
    state = desk.tick(after_min=30, paper_age_min=90)["state"]
    assert set(state["pairs"]) == {"ETH"} and state["paper_fresh"] is False


def test_second_run_within_five_minutes_is_a_duplicate(desk: Desk) -> None:
    desk.tick()
    assert desk.tick()["status"] == "duplicate_tick_skipped"


# --------------------------------------------------------------------------- emergency stop


@pytest.mark.parametrize("cause", ["stop_file", "global_circuit_breaker", "max_drawdown", "venue_margin"])
def test_emergency_stop_flattens_at_once_and_latches(desk: Desk, cause: str) -> None:
    _opened(desk)
    breaker = None
    if cause == "stop_file":
        (desk.root / "canary" / STOP_FILE).touch()
    elif cause == "global_circuit_breaker":
        breaker = {"tripped": True, "severity": "halted"}
    elif cause == "max_drawdown":
        desk.ex.mid = {HYPERLIQUID: 160.0, BYBIT: 100.0}  # short on Hyperliquid loses ~$90 of $500
    else:
        desk.ex.mid = {HYPERLIQUID: 190.0, BYBIT: 190.0}  # hedged in total, but one deposit is more than half gone
    state = desk.tick(after_min=30, breaker=breaker)["state"]
    assert state["halted"] and state["halt_reason"].startswith(cause) and state["pairs"] == {}
    close = desk.journal("pair_result")[-1]
    assert (close["action"], close["outcome"], close["took_s"]) == ("close", "taker_taker", 0.0)
    assert desk.journal("order_planned")[-1]["tif"] == "ioc"

    # Latched: a new signal is ignored until somebody clears the halt by hand.
    (desk.root / "canary" / STOP_FILE).unlink(missing_ok=True)
    desk.ex.mid = {HYPERLIQUID: 100.0, BYBIT: 100.0}
    planned = len(desk.journal("order_planned"))
    desk.paper("SOL")
    assert desk.tick(after_min=30)["state"]["halted"]
    assert len(desk.journal("order_planned")) == planned
    assert not clear_halt(desk.root / "canary", reason=" ")
    assert clear_halt(desk.root / "canary", reason="checked by hand")
    desk.paper("SOL")
    desk.tick(after_min=30)
    assert len(desk.journal("order_planned")) == planned + 2


@pytest.mark.parametrize(
    "breaker",
    [
        '{"tripped": true, "severity": "degraded", "reasons": [{"code": "h6_critical_stress"}]}',
        "{broken",
    ],
)
def test_a_pause_of_the_fund_stops_new_pairs_and_keeps_the_open_ones(desk: Desk, breaker: str) -> None:
    """The books stop on every trip of the breaker and on a file they cannot read; the canary opened through both."""
    _opened(desk)
    desk.paper("SOL")
    path = desk.root / "circuit_breaker.json"
    write, planned = Path.write_text, len(desk.journal("order_planned"))

    def _keep(self: Path, text: str, *args: Any, **kw: Any) -> int:
        return write(self, breaker if self == path else text, *args, **kw)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "write_text", _keep)
        state = desk.tick(after_min=30)["state"]
    assert set(state["pairs"]) == {"ETH"} and not state["halted"] and state["entry_halt"]
    assert len(desk.journal("order_planned")) == planned and len(desk.journal("entries_paused")) == 1
    desk.paper("SOL")
    assert desk.tick(after_min=30)["state"]["entry_halt"] == ""
    assert len(desk.journal("order_planned")) == planned + 2


def test_no_pair_above_the_leverage_of_what_is_left_of_a_deposit(desk: Desk) -> None:
    """A $105 loss on one venue leaves $145: a second $150 leg would make it more than 2x there."""
    _opened(desk)
    desk.ex.mid = {HYPERLIQUID: 170.0, BYBIT: 170.0}
    desk.paper("SOL")
    state = desk.tick(after_min=30)["state"]
    assert set(state["pairs"]) == {"ETH"} and not state["halted"]
    assert [r["reason"] for r in desk.journal("signal_skipped")] == [f"venue_leverage:{HYPERLIQUID}"]


def test_an_interrupted_session_leaves_its_orders_and_is_not_repeated(desk: Desk) -> None:
    desk.paper("ETH")
    sleep = desk.ex.sleep

    def _killed(seconds: float) -> None:
        sleep(seconds)
        raise KeyboardInterrupt

    desk.ex.sleep = _killed  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        desk.tick()
    assert len(desk.journal("order_planned")) == 2
    desk.ex.sleep = sleep  # type: ignore[method-assign]
    state = desk.tick(after_min=30)["state"]
    assert [r["coin"] for r in desk.journal("session_interrupted")] == ["ETH"]
    assert len(desk.journal("order_planned")) == 2 and state["pairs"] == {} and state["working"] == []


def test_the_last_coupon_comes_from_the_closed_paper_trade(desk: Desk) -> None:
    """The paper pair closed 12 minutes after a settlement of -$9: the canary last saw its funding before it."""
    _opened(desk, funding=2.0)
    opened_ms = desk.pairs["ETH"]["opened_ms"]
    desk.pairs.clear()
    trade = {"action": "CLOSE", "coin": "ETH", "cex_venue": "bybit", "funding_pnl_usd": -7.0}
    old = {**trade, "tick_ms": opened_ms - MIN, "funding_pnl_usd": 50.0}
    trades = desk.root / "hl_cex_dex_paper/trades.parquet"
    pd.DataFrame([old, {**trade, "tick_ms": opened_ms + 20 * MIN}]).to_parquet(trades)
    state = desk.tick(after_min=30)["state"]
    fees = 150.0 * ((1.5 + 2.0) + (4.5 + 5.5)) / 1e4
    assert state["realized_pnl_usd"] == pytest.approx(-9.0 * 150.0 / 9_000.0 - fees, abs=0.005)


# --------------------------------------------------------------------------- report


def test_summary_counts_fills_by_venue_and_leaves_halt_exits_out(desk: Desk) -> None:
    _opened(desk)
    (desk.root / "canary" / STOP_FILE).touch()
    summary = desk.tick(after_min=30)["state"]["summary"]
    assert summary["pair_sessions"] == 1 and summary["outcomes"] == {"maker_maker": 1}
    assert summary["both_legs_maker"]["share_pct"] == 100.0
    assert summary["maker_share_by_venue"][BYBIT]["n"] == 1
    assert summary["mean_cost_minus_paper_bps"] == pytest.approx(1.5 - 4.95, abs=0.01)
    assert summarize([])["both_legs_maker"]["share_pct"] is None


def test_wilson_interval_is_wide_for_few_sessions() -> None:
    low, high = wilson_interval(8, 10) or (0.0, 0.0)
    assert low == pytest.approx(0.49, abs=0.01) and high == pytest.approx(0.94, abs=0.01)
    assert wilson_interval(0, 0) is None


def test_market_refuses_a_crossed_or_empty_book() -> None:
    crossed = httpx.MockTransport(lambda r: httpx.Response(200, json={"levels": [[{"px": "101", "sz": "1"}], [{"px": "100", "sz": "1"}]]}))
    with PublicMarket(crossed, clock_ms=lambda: T0) as market, pytest.raises(MarketDataGap):
        market.book(HYPERLIQUID, "ETH")


def test_contract_type_is_frozen() -> None:
    with pytest.raises(AttributeError):
        load_contract(CONFIG).max_pairs = 9  # type: ignore[misc]
    assert isinstance(load_contract(CONFIG), CanaryContract)
