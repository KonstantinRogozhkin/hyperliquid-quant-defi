"""Offline replay of the Testnet rebalance cycle and the leg reconciliation against a scripted exchange.

A scenario is a plain JSON-serializable dict: account, targets, book, limits, starting files and the exchange's
answers (fill, partial fill, rejection, lost reply, unconfirmed cancel, failed account read, moving or stale
book, breaker tripped mid-cycle). :func:`run_spec` replays it with a virtual clock and renders everything the
executor did, in order: each adapter call with its arguments, each market / account read, each pause, the
result (key order included), log records, every file left behind and every ``OrderLedger`` row.

The scenarios live in ``executor_scenarios.py``. Used by ``test_executor_golden.py`` (committed snapshots) and by
``executor_golden_mutate.py`` (thousands of random scenarios, old code against new code). Only names of the
``hl_quant.hl_testnet_executor`` entry point are used, so the same scenarios run on both sides of a refactor.
No network, no SDK, no key: the fake exchange is an in-memory object.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import json
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

import pytest

from hl_quant import hl_testnet_executor as ex
from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter
from hl_quant.execution.testnet.leg_reconcile.context import LegReconcileAborted
from hl_quant.portfolio.neutrality import Neutrality
from hl_quant.storage.order_ledger import OrderLedger

T0_MS = 1_796_000_000_000  # 53:20 of an hour: outside the funding windows
ROOT_TOKEN = "<ROOT>"
Spec = dict[str, Any]

META: dict[str, dict[str, Any]] = {
    "BTC": {"sz_decimals": 5, "max_leverage": 40},
    "ETH": {"sz_decimals": 4, "max_leverage": 25},
    "SOL": {"sz_decimals": 2, "max_leverage": 20},
    "HYPE": {"sz_decimals": 2, "max_leverage": 10},
    "DOGE": {"sz_decimals": 0, "max_leverage": 10},
    "ISO": {"sz_decimals": 1, "max_leverage": 3, "only_isolated": True, "margin_mode": "onlyIsolated"},
    "WLFI": {"sz_decimals": 0, "max_leverage": 3},
}
MIDS = {"BTC": 100_000.0, "ETH": 2_500.0, "SOL": 150.0, "HYPE": 40.0, "DOGE": 0.2, "ISO": 12.0, "WLFI": 0.15}
_ALO_RAISES = frozenset({"raise", "lost", "lost_fill"})


class Clock:
    """Virtual time: only pauses and exchange calls move it."""

    def __init__(self, now_ms: int) -> None:
        self.start_ms = now_ms
        self.elapsed_s = 0.0

    def time(self) -> float:
        return self.start_ms / 1000.0 + self.elapsed_s

    def monotonic(self) -> float:
        return 500.0 + self.elapsed_s

    def now_ms(self) -> int:
        return self.start_ms + int(round(self.elapsed_s * 1000.0))


class ScriptedExchange:
    """In-memory exchange with the surface of the SDK adapter; its answers come from ``spec['venue']``."""

    mode = "testnet_live"

    def __init__(self, spec: Spec, clock: Clock, calls: list[Any], root: Path) -> None:
        self.api_url = ex.TESTNET_API_URL
        self.is_agent_wallet = True
        self.spec = spec
        self.v: dict[str, Any] = spec.get("venue") or {}
        self.clock = clock
        self.calls = calls
        self.root = root
        acct = spec["account"]
        self.positions: dict[str, float] = {c: float(s) for c, s in (acct.get("positions") or {}).items()}
        self.open_orders: list[dict[str, Any]] = [dict(o) for o in acct.get("open_orders") or []]
        self.leverage: dict[str, tuple[str, int]] = {c: (m, int(n)) for c, (m, n) in (acct.get("leverage") or {}).items()}
        self.overrides: dict[str, Any] = {}
        self.book: dict[str, list[Any]] = {c: list(q) for c, q in (spec.get("book") or {}).items()}
        self.oid = 9_000
        self.n = {"alo": 0, "ioc": 0, "cancel": 0, "leverage": 0, "account": 0, "bbo": 0, "ref": 0, "depth": 0}
        # (visible from this account read, coin, signed size)
        self.pending: list[tuple[int, str, float]] = [(int(at), c, float(sz)) for at, c, sz in self.v.get("pending") or []]

    # ------------------------------------------------------------------ helpers

    def _next(self, kind: str, default: Any) -> Any:
        script = self.v.get(kind) or []
        i = self.n[kind]
        self.n[kind] = i + 1
        return script[i] if i < len(script) else self.v.get(f"{kind}_default", default)

    def _apply(self, order: ex.PlannedOrder, sz: float) -> float:
        """Move the position by a fill; a reduce-only order never flips it."""
        signed = sz if order.side == "buy" else -sz
        cur = self.positions.get(order.coin, 0.0)
        if order.reduce_only:
            if signed * cur >= 0.0:
                return 0.0
            signed = max(signed, -cur) if signed < 0.0 else min(signed, -cur)
        self.positions[order.coin] = round(cur + signed, 9)
        return abs(signed)

    def _rest(self, order: ex.PlannedOrder, oid: int, sz: float) -> None:
        self.open_orders.append(
            {
                "coin": order.coin,
                "oid": oid,
                "side": "B" if order.side == "buy" else "A",
                "limitPx": str(order.limit_px),
                "sz": str(round(sz, 9)),
                "reduceOnly": order.reduce_only,
            }
        )

    @staticmethod
    def _env(status: Any) -> dict[str, Any]:
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [status]}}}

    def _alo(self, order: ex.PlannedOrder) -> tuple[dict[str, Any], str | None]:
        rule = self._next("alo", "rest")
        name, arg = (rule[0], rule[1:]) if isinstance(rule, list) else (rule, [])
        self.oid += 1
        oid = self.oid
        status: Any = {"resting": {"oid": oid}}
        if name in ("rest", "lost"):
            self._rest(order, oid, order.sz)
        elif name in ("fill", "lost_fill"):
            self._apply(order, order.sz)
        elif name == "taken":
            done = self._apply(order, order.sz)
            status = {"filled": {"oid": oid, "totalSz": str(done), "avgPx": str(order.limit_px)}}
        elif name == "part":
            done = self._apply(order, round(order.sz * float(arg[0]), 6))
            self._rest(order, oid, order.sz - done)
        elif name == "later":  # fills only from the N-th next account read on
            self._rest(order, oid, order.sz)
            part = round(order.sz * float(arg[1]), 6)
            self.pending.append((self.n["account"] + int(arg[0]), order.coin, part if order.side == "buy" else -part))
        elif name == "cross":
            bid, ask = self.book[order.coin][:2] if order.coin in self.book else (order.limit_px, order.limit_px)
            status = {"error": f"Post only order would have immediately matched, bbo was {bid}@{ask}. asset=1"}
        elif name == "reject":
            status = {"error": "Insufficient margin to place order. asset=1"}
        env = self._env(status)
        if name == "err":
            env = {"status": "err", "response": "Too many cumulative requests sent"}
        return {"mode": self.mode, "order": order.to_dict(), "response": env}, name if name in _ALO_RAISES else None

    # ------------------------------------------------------------------ adapter surface

    def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.calls.append(["place_alo_order", order.to_dict()])
        rec, raised = self._alo(order)
        if raised:
            raise TimeoutError(f"reply lost: {raised}")
        return rec

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        self.calls.append(["place_bulk_alo_orders", [o.to_dict() for o in orders]])
        done = [self._alo(o) for o in orders]
        raised = next((r for _, r in done if r), None)
        if raised:
            raise TimeoutError(f"reply lost: {raised}")
        return [rec for rec, _ in done]

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.calls.append(["place_ioc_order", order.to_dict()])
        rule = self._next("ioc", "fill")
        name, arg = (rule[0], rule[1:]) if isinstance(rule, list) else (rule, [])
        self.oid += 1
        env: dict[str, Any]
        if name == "raise":
            raise ConnectionError("connection reset")
        if name in ("fill", "lost", "part"):
            done = self._apply(order, order.sz if name != "part" else round(order.sz * float(arg[0]), 6))
            if name == "lost":
                raise TimeoutError("reply lost")
            env = self._env({"filled": {"oid": self.oid, "totalSz": str(done), "avgPx": str(order.limit_px)}})
        elif name == "lag":  # the reply reports a fill the account shows only two reads later
            self.pending.append((self.n["account"] + 2, order.coin, order.sz if order.side == "buy" else -order.sz))
            env = self._env({"filled": {"oid": self.oid, "totalSz": str(order.sz), "avgPx": str(order.limit_px)}})
        elif name == "silent":  # accepted, but the reply names no statuses
            self._apply(order, order.sz)
            env = {"status": "ok", "response": {"type": "order"}}
        elif name == "err":
            env = {"status": "err", "response": "User or API Wallet does not exist."}
        else:
            env = self._env({"error": "Order could not immediately match against any resting orders. asset=1"})
        return {"mode": self.mode, "order": {**order.to_dict(), "tif": "Ioc"}, "response": env}

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.calls.append(["cancel_all_open_orders", [dict(o) for o in open_orders], {"fast": fast}])
        rule = self._next("cancel", "ok")
        if rule == "raise":
            raise ConnectionError("connection reset")
        reqs = [{"coin": str(o.get("coin") or ""), "oid": o.get("oid")} for o in open_orders]
        oids = {r["oid"] for r in reqs}
        if rule == "err":
            return [{"mode": self.mode, "fast": fast, "requests": reqs, "response": {"status": "err", "response": "Too many requests"}}]
        if rule == "race":  # filled just before the cancel arrived
            for o in [o for o in self.open_orders if o.get("oid") in oids]:
                sign = 1.0 if o["side"] == "B" else -1.0
                self.positions[o["coin"]] = round(self.positions.get(o["coin"], 0.0) + sign * float(o["sz"]), 9)
        if rule != "noop":
            self.open_orders = [o for o in self.open_orders if o.get("oid") not in oids]
        if rule == "lost":
            raise TimeoutError("reply lost")
        status: Any = {"error": "Order was never placed, already canceled, or filled."} if rule == "race" else "success"
        env = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": [status for _ in reqs]}}}
        return [{"mode": self.mode, "fast": fast, "bulk_count": len(reqs), "requests": reqs, "response": env}]

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        self.calls.append(["set_leverage", coin, leverage, {"is_cross": is_cross}])
        rule = self._next("leverage", "ok")
        if rule == "raise":
            raise ConnectionError("connection reset")
        if rule == "err":
            return {"mode": self.mode, "coin": coin, "leverage": leverage, "is_cross": is_cross,
                    "response": {"status": "err", "response": "Cannot decrease leverage"}}
        self.leverage[coin] = ("cross" if is_cross else "isolated", leverage)
        return {"mode": self.mode, "coin": coin, "leverage": leverage, "is_cross": is_cross, "response": {"status": "ok"}}

    # ------------------------------------------------------------------ reads

    def snapshot(self) -> ex.AccountSnapshot:
        acct = {**self.spec["account"], **self.overrides}
        held = {c: s for c, s in self.positions.items() if abs(s) > 1e-12}
        notional = {c: s * self._mid(c) for c, s in held.items()} if acct.get("with_notional", True) else {}
        return ex.AccountSnapshot(
            equity_usd=float(acct["equity_usd"]),
            free_margin_usd=float(acct.get("free_margin_usd", acct["equity_usd"])),
            positions_sz=held,
            open_orders=[dict(o) for o in self.open_orders],
            observed_at_ms=self.clock.now_ms(),
            position_leverage=dict(self.leverage),
            position_notional_usd=notional,
            position_entry_px={c: float(p) for c, p in (acct.get("entry_px") or {}).items()},
            position_unrealized_pnl_usd={c: float(p) for c, p in (acct.get("upnl") or {}).items()},
            perps_equity_usd=acct.get("perps_equity_usd"),
            is_unified=bool(acct.get("is_unified", True)),
            spot_usdc_usd=float(acct.get("spot_usdc_usd", 0.0)),
        )

    def _mid(self, coin: str) -> float:
        q = self.book.get(coin)
        return 0.5 * (float(q[0]) + float(q[1])) if q else MIDS[coin]

    def fetch_account(self) -> ex.AccountSnapshot:
        i = self.n["account"]
        self.n["account"] = i + 1
        self.calls.append(["fetch_account", i])
        self.clock.elapsed_s += float(self.v.get("read_s", 0.0))
        if i in (self.v.get("account_fail") or []):
            raise ConnectionError("account read failed")
        for at, coin, signed in [p for p in self.pending if p[0] <= i]:
            self.positions[coin] = round(self.positions.get(coin, 0.0) + signed, 9)
            self._shrink_resting(coin, signed)
            self.pending.remove((at, coin, signed))
        self.overrides.update((self.v.get("account_at") or {}).get(str(i)) or {})
        if self.v.get("breaker_at") == i:
            write_breaker(self.root, self.clock.now_ms())
        return self.snapshot()

    def _shrink_resting(self, coin: str, signed: float) -> None:
        side = "B" if signed > 0 else "A"
        for o in list(self.open_orders):
            if o["coin"] == coin and o["side"] == side and not o.get("reduceOnly"):
                left = round(float(o["sz"]) - abs(signed), 9)
                if left <= 1e-9:
                    self.open_orders.remove(o)
                else:
                    o["sz"] = str(left)
                return

    def fetch_bbo(self, coins: list[str]) -> dict[str, tuple[float, float, int]]:
        i = self.n["bbo"]
        self.n["bbo"] = i + 1
        self.calls.append(["fetch_bbo", i, list(coins)])
        self.clock.elapsed_s += float(self.v.get("read_s", 0.0))
        if i in (self.v.get("bbo_fail") or []):
            raise ConnectionError("book read failed")
        for coin, moves in (self.v.get("drift_bps") or {}).items():
            if coin in self.book and i < len(moves):
                k = 1.0 + float(moves[i]) / 1e4
                self.book[coin] = [round(float(self.book[coin][0]) * k, 8), round(float(self.book[coin][1]) * k, 8), 0]
        gone = (self.v.get("bbo_gone") or {}).get(str(i)) or []
        age = int((self.v.get("bbo_age_ms") or {}).get(str(i), 0))
        return {
            c: (float(self.book[c][0]), float(self.book[c][1]), self.clock.now_ms() - age)
            for c in coins
            if c in self.book and c not in gone
        }

    def fetch_reference_px(self) -> dict[str, float]:
        i = self.n["ref"]
        self.n["ref"] = i + 1
        self.calls.append(["fetch_reference_px", i])
        if i in (self.v.get("ref_fail") or []):
            raise ConnectionError("oracle read failed")
        return {**(self.spec.get("reference_px") or {}), **((self.v.get("ref_at") or {}).get(str(i)) or {})}

    def fetch_book_depth(self, coins: list[str]) -> dict[str, tuple[float, float]]:
        i = self.n["depth"]
        self.n["depth"] = i + 1
        self.calls.append(["fetch_book_depth", i, list(coins)])
        if i in (self.v.get("depth_fail") or []):
            raise ConnectionError("depth read failed")
        depth = {**(self.spec.get("depth") or {}), **((self.v.get("depth_at") or {}).get(str(i)) or {})}
        return {c: (float(depth[c][0]), float(depth[c][1])) for c in coins if c in depth}

    def sleep(self, seconds: float) -> None:
        self.calls.append(["sleep", seconds])
        self.clock.elapsed_s += float(seconds)


class SingleOrderExchange(ScriptedExchange):
    """The same exchange behind an adapter without a bulk endpoint."""

    place_bulk_alo_orders = property()  # type: ignore[assignment]  # ``hasattr`` is False


class NoIocExchange(ScriptedExchange):
    """The same exchange behind an adapter that cannot send IOC orders."""

    place_ioc_order = property()  # type: ignore[assignment]


def write_breaker(root: Path, now_ms: int, *, tripped: bool = True, age_ms: int = 0) -> None:
    payload = {
        "tripped": tripped,
        "severity": "critical" if tripped else "ok",
        "manual_ack_required": tripped,
        "reasons": [{"source": "testnet_risk", "code": "drawdown_limit"}] if tripped else [],
        "evaluated_at_ms": now_ms - age_ms,
        "cooldown_until_ms": now_ms + 3_600_000 if tripped else 0,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "circuit_breaker.json").write_text(json.dumps(payload), encoding="utf-8")


# --------------------------------------------------------------------------- rendering


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.out: list[list[str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("hl_quant"):
            self.out.append([record.name, record.levelname, record.getMessage()])


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return {"__set__": sorted(_plain(v) for v in value)}
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": repr(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"__repr__": repr(value)}


def _texts(root: Path) -> dict[str, str]:
    paths = (p for p in root.rglob("*") if p.is_file() and ".sqlite" not in p.name)
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in sorted(paths)}


def _files(root: Path, before: dict[str, str], *, raw: bool) -> dict[str, Any]:
    """Files the executor created or changed; untouched inputs are left out."""
    out: dict[str, Any] = {}
    for rel, text in _texts(root).items():
        if before.get(rel) == text:
            continue
        if raw or not text.strip():
            out[rel] = text
        elif rel.endswith(".jsonl"):
            out[rel] = [json.loads(line) for line in text.splitlines()]
        else:
            out[rel] = json.loads(text)
    return out


def _ledger_rows(path: Path) -> list[list[Any]]:
    if not path.is_file():
        return []
    con = sqlite3.connect(path)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(order_events)")]
        rows = [list(r) for r in con.execute("SELECT * FROM order_events ORDER BY seq")]
    finally:
        con.close()
    return [cols, *rows] if rows else []


# --------------------------------------------------------------------------- replay


def _build_adapter(spec: Spec, venue: ScriptedExchange, root: Path) -> tuple[Any, OrderLedger | None]:
    kind = spec.get("adapter", "exchange")
    if kind == "dry_run":
        return ex.DryRunAdapter(), None
    if kind == "ledger":
        ledger = OrderLedger(root / "ledger.sqlite", synchronous="OFF")
        return TestnetExecutorVenueAdapter(venue, ledger=ledger, strategy_id="golden"), ledger
    return venue, None


def _cycle(spec: Spec, adapter: Any, venue: ScriptedExchange, root: Path, clock: Clock) -> dict[str, Any]:
    kw = dict(spec.get("cycle") or {})
    book = {c: (float(q[0]), float(q[1]), clock.start_ms - int(q[2])) for c, q in (spec.get("book") or {}).items()}
    for name in ("foreign_coins", "foreign_order_oids", "blocked_entry_coins"):
        if name in kw:
            kw[name] = set(kw[name])
    if "xs_constraints" in kw:
        kw["xs_constraints"] = Neutrality(**kw["xs_constraints"])
    if "book_tops" in kw:
        # A row of four is the extended form with top-of-book sizes instead of a timestamp.
        kw["book_tops"] = {
            c: tuple(q) if len(q) == 4 else (q[0], q[1], clock.start_ms - int(q[2])) for c, q in kw["book_tops"].items()
        }
    if "pair_controller" in kw:
        kw["pair_controller"] = ex.PairExecutionController.from_pair_groups(**kw["pair_controller"])
    if kw.pop("audit", True):
        kw["audit_log_path"] = root / "hl_testnet_audit.jsonl"
    if kw.pop("data_root", False):
        kw["data_root"] = root
    if kw.pop("own_cooldowns", False):
        kw["stop_loss_cooldowns_path"] = root / "own_cooldowns.json"
    if kw.pop("own_pair_state", False):
        kw["pair_controller_state_path"] = root / "own_pairs.json"
    without = kw.pop("without", [])
    if kw.pop("fetchers", False):
        kw.update(
            fetch_account_fn=venue.fetch_account,
            fetch_bbo_fn=venue.fetch_bbo,
            fetch_reference_px_fn=venue.fetch_reference_px,
            fetch_book_depth_fn=venue.fetch_book_depth,
        )
        for name in without:
            kw.pop(name)
    if spec.get("depth") is not None:
        kw["book_depth_usd"] = {c: (float(d[0]), float(d[1])) for c, d in spec["depth"].items()}
    if spec.get("reference_px") is not None:
        kw["reference_px"] = dict(spec["reference_px"])
    return ex.execute_rebalance_cycle(
        venue.snapshot(),
        dict(spec["targets"]),
        _meta(spec),
        book,
        adapter,
        limits=ex.RiskLimits(**_limits(spec)),
        now_ms=clock.start_ms,
        sleep_fn=venue.sleep,
        monotonic_fn=clock.monotonic,
        **kw,
    )


def _reconcile(spec: Spec, adapter: Any, venue: ScriptedExchange, clock: Clock, targets: dict[str, float]) -> dict[str, Any]:
    kw = dict(spec.get("reconcile") or {})
    for name in ("foreign_coins", "blocked_entry_coins", "cancel_unconfirmed_coins"):
        if name in kw:
            kw[name] = set(kw[name])
    if "residual_hedge_fallback_coins" in kw:
        kw["residual_hedge_fallback_coins"] = tuple(kw["residual_hedge_fallback_coins"])
    if kw.pop("with_initial_bbo", False):
        kw["initial_bbo"] = {
            c: (float(q[0]), float(q[1]), clock.start_ms - int(q[2])) for c, q in (spec.get("book") or {}).items()
        }
    if kw.pop("with_reference", True):
        kw["fetch_reference_px_fn"] = venue.fetch_reference_px
    if kw.pop("with_depth", True):
        kw["fetch_book_depth_fn"] = venue.fetch_book_depth
    return ex.reconcile_unhedged_leg_imbalance(
        adapter,
        _meta(spec),
        dict(targets),
        fetch_account_fn=venue.fetch_account,
        fetch_bbo_fn=venue.fetch_bbo,
        limits=ex.RiskLimits(**_limits(spec)) if not kw.pop("default_limits", False) else None,
        sleep_fn=venue.sleep,
        monotonic_fn=clock.monotonic,
        **kw,
    )


def _limits(spec: Spec) -> dict[str, Any]:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in (spec.get("limits") or {}).items()}


def _meta(spec: Spec) -> dict[str, ex.AssetSpec]:
    return {c: ex.AssetSpec(coin=c, **META[c]) for c in spec.get("meta") or list(META)}


EXCHANGES: dict[str, type[ScriptedExchange]] = {"single": SingleOrderExchange, "no_ioc": NoIocExchange}


def run_spec(spec: Spec, root: Path, mp: pytest.MonkeyPatch, *, raw: bool = False) -> dict[str, Any]:
    """Replay one scenario; ``raw`` keeps file contents as text (byte comparison on one machine)."""
    root.mkdir(parents=True, exist_ok=True)
    clock = Clock(int(spec.get("now_ms", T0_MS)))
    mp.setattr(time, "time", clock.time)
    mp.setenv("HL_BUILD_SHA", "golden")
    for rel, payload in (spec.get("files") or {}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    if spec.get("breaker"):
        write_breaker(root, clock.start_ms, **(spec["breaker"] if isinstance(spec["breaker"], dict) else {}))
    before = _texts(root)
    calls: list[Any] = []
    venue = EXCHANGES.get(spec.get("adapter", ""), ScriptedExchange)(spec, clock, calls, root)
    adapter, ledger = _build_adapter(spec, venue, root)
    logs = _Records()
    logger = logging.getLogger("hl_quant")
    old_level = logger.level
    logger.addHandler(logs)
    logger.setLevel(logging.INFO)
    out: dict[str, Any] = {}

    def attempt(name: str, fn: Callable[[], Any]) -> Any:
        calls.append([name])
        try:
            out[name] = result = fn()
        except Exception as exc:  # noqa: BLE001 - what escapes the executor is part of its behaviour
            out[name] = {"raised": f"{type(exc).__name__}: {exc}"}
            if isinstance(exc, LegReconcileAborted):
                out[name]["outcome"] = exc.outcome
            return None
        return result

    try:
        kind = spec.get("kind", "cycle")
        result = attempt("cycle", lambda: _cycle(spec, adapter, venue, root, clock)) if kind != "reconcile" else None
        if kind == "reconcile":
            attempt("reconcile", lambda: _reconcile(spec, adapter, venue, clock, spec["targets"]))
        elif kind == "chain" and result is not None:
            events = (result.get("two_leg_sequential") or {}).get("events") or []
            unconfirmed = sorted({c for e in events if e.get("first_leg_cancel_unconfirmed") for c in e.get("first_leg_coins") or []})
            leg = {**(spec.get("reconcile") or {}), **({"cancel_unconfirmed_coins": unconfirmed} if unconfirmed else {})}
            if result.get("entry_blocked_coins"):
                leg["blocked_entry_coins"] = result["entry_blocked_coins"]
            attempt("reconcile", lambda: _reconcile({**spec, "reconcile": leg}, adapter, venue, clock, result["target_weights"]))
    finally:
        logger.removeHandler(logs)
        logger.setLevel(old_level)
        if ledger is not None:
            ledger.close()
    if isinstance(adapter, ex.DryRunAdapter):
        out["dry_run"] = {"placed": adapter.placed, "cancelled": adapter.cancelled, "leverage": adapter.leverage_updates}
    out["left_on_exchange"] = {"positions": venue.positions, "open_orders": venue.open_orders}
    rendered = {
        "calls": calls,
        **out,
        "logs": logs.out,
        "files": _files(root, before, raw=raw),
        "ledger": _ledger_rows(root / "ledger.sqlite"),
    }
    text = json.dumps(_plain(rendered), ensure_ascii=False)
    return json.loads(text.replace(json.dumps(str(root), ensure_ascii=False)[1:-1], ROOT_TOKEN))


@contextlib.contextmanager
def patched() -> Any:
    with pytest.MonkeyPatch.context() as mp:
        yield mp
