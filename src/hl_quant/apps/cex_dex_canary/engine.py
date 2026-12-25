"""One dry-run tick: follow the paper sleeve's Bybit pairs at canary size and record what the orders would have done.

Reads ``hl_cex_dex_paper/state.json`` and public market data, writes ``orders.jsonl`` and ``state.json`` in its own
folder. Nothing here signs a request, reads a key or knows an order endpoint; see ``market.PublicDataTransport``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hl_quant.apps.cex_dex_canary.contract import DRY_RUN, VENUE, CanaryContract
from hl_quant.apps.cex_dex_canary.market import BYBIT, HYPERLIQUID, Book, MarketDataGap, PublicMarket
from hl_quant.apps.cex_dex_canary.orders import TAKER, PairPlan, common_qty, fee_bps, plan_pair
from hl_quant.apps.cex_dex_canary.report import summarize
from hl_quant.apps.cex_dex_canary.session import PairResult, run_sessions
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.jsonl_log import append_jsonl, read_jsonl_tail
from hl_quant.common.num import as_float
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.execution.fund_halt import fund_entry_halt

JOURNAL = "orders.jsonl"
STOP_FILE = "STOP"
MIN_TICK_INTERVAL_MS = 5 * 60_000
# The paper sleeve ticks every 30 minutes; two missed ticks mean its signals are no longer current.
MAX_PAPER_AGE_MS = 75 * 60_000
# A venue that lost this share of its deposit is close to a one-sided liquidation at 2x.
MIN_VENUE_EQUITY_SHARE = 0.5
_JOURNAL_MAX_BYTES = 20 * 1024 * 1024
_SUMMARY_EVENTS = 5_000


def _new_state(contract: CanaryContract) -> dict[str, Any]:
    return {
        "mode": DRY_RUN,
        "capital_usd": contract.capital_usd,
        "equity_usd": contract.capital_usd,
        "peak_equity_usd": contract.capital_usd,
        "realized_pnl_usd": 0.0,
        "venue_pnl_usd": {HYPERLIQUID: 0.0, BYBIT: 0.0},
        "pairs": {},
        "naked_legs": {},
        "working": [],
        "interrupted": {},
        "skipped": {},
        "entry_halt": "",
        "halted": False,
        "halt_reason": "",
        "last_tick_ms": 0,
    }


def _paper_pairs(paper: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Open Bybit pairs of the paper sleeve, by coin."""
    positions = paper.get("positions")
    rows = positions.values() if isinstance(positions, dict) else ()
    return {str(p["coin"]): p for p in rows if isinstance(p, dict) and p.get("coin") and str(p.get("cex_venue")).lower() == VENUE}


def _leg_signs(pair: Mapping[str, Any]) -> dict[str, float]:
    hl = -1.0 if pair["short_hl"] else 1.0
    return {HYPERLIQUID: hl, BYBIT: -hl}


def _venue_pnl(pair: Mapping[str, Any], prices: Mapping[str, float]) -> dict[str, float]:
    return {v: sign * pair["qty"] * (prices[v] - pair["entry_px"][v]) for v, sign in _leg_signs(pair).items()}


def _scaled_funding(pair: Mapping[str, Any], paper_funding_usd: float | None) -> float:
    """Funding of the paper pair since our entry, scaled to our size: both hold the same two contracts."""
    if paper_funding_usd is None or pair["paper_leg_usd"] <= 0.0:
        return float(pair["funding_usd"])
    share = pair["leg_usd"] / pair["paper_leg_usd"]
    return (paper_funding_usd - pair["paper_funding_ref_usd"]) * share


def _same_paper_pair(pair: Mapping[str, Any], source: Mapping[str, Any] | None) -> bool:
    return (
        source is not None
        and bool(source.get("short_hl")) == pair["short_hl"]
        and int(as_float(source.get("opened_ms"))) == pair["paper_opened_ms"]
    )


def _funding_of_closed_pair(trades_path: Path, coin: str, pair: Mapping[str, Any]) -> float | None:
    """Funding of a closed paper pair: the last coupon before the close is only in its journal row."""
    df = read_parquet_cached(trades_path)
    if df is None or not {"action", "coin", "cex_venue", "tick_ms", "funding_pnl_usd"} <= set(df.columns):
        return None
    closes = df[(df["action"] == "CLOSE") & (df["coin"] == coin) & (df["cex_venue"] == VENUE) & (df["tick_ms"] > pair["paper_opened_ms"])]
    return None if closes.empty else as_float(closes["funding_pnl_usd"].iloc[0])


def _books(market: PublicMarket, coin: str, symbol: str) -> dict[str, Book]:
    return {HYPERLIQUID: market.book(HYPERLIQUID, coin), BYBIT: market.book(BYBIT, symbol)}


def _halt_reason(state: Mapping[str, Any], contract: CanaryContract, *, state_dir: Path, breaker: Mapping[str, Any]) -> str:
    if (state_dir / STOP_FILE).exists():
        return "stop_file"
    if breaker.get("tripped") and breaker.get("severity") == "halted":
        return "global_circuit_breaker"
    if state["peak_equity_usd"] - state["equity_usd"] >= contract.capital_usd * contract.max_drawdown_pct / 100.0:
        return "max_drawdown"
    floor = contract.capital_per_venue_usd * (MIN_VENUE_EQUITY_SHARE - 1.0)
    for venue in state["venue_pnl_usd"]:
        if _venue_equity(state, contract, venue) - contract.capital_per_venue_usd <= floor:
            return f"venue_margin:{venue}"
    return ""


def _venue_equity(state: Mapping[str, Any], contract: CanaryContract, venue: str) -> float:
    open_pnl = sum(p["open_pnl_usd"].get(venue, 0.0) for p in state["pairs"].values())
    naked = sum(leg["open_pnl_usd"] for leg in state["naked_legs"].values() if leg["venue"] == venue)
    return contract.capital_per_venue_usd + state["venue_pnl_usd"][venue] + open_pnl + naked


def _venue_notional(state: Mapping[str, Any], venue: str) -> float:
    """What the open legs of the venue are worth at the last marks."""
    pairs = sum(p["qty"] * p["entry_px"][venue] + _leg_signs(p)[venue] * p["open_pnl_usd"][venue] for p in state["pairs"].values())
    return pairs + sum(leg["qty"] * leg["entry_px"] for leg in state["naked_legs"].values() if leg["venue"] == venue)


def _revalue(state: dict[str, Any], contract: CanaryContract) -> None:
    open_pnl = sum(sum(p["open_pnl_usd"].values()) + p["funding_usd"] - p["fees_usd"] for p in state["pairs"].values())
    open_pnl += sum(leg["open_pnl_usd"] - leg["fees_usd"] for leg in state["naked_legs"].values())
    state["equity_usd"] = round(contract.capital_usd + state["realized_pnl_usd"] + open_pnl, 6)
    state["peak_equity_usd"] = max(state["peak_equity_usd"], state["equity_usd"])


def _mark_pairs(state: dict[str, Any], market: PublicMarket, paper: Mapping[str, Mapping[str, Any]], *, trades_path: Path) -> None:
    for coin, pair in state["pairs"].items():
        source = paper.get(coin)
        if source is not None and _same_paper_pair(pair, source):
            funding: float | None = as_float(source.get("cum_funding_usd"))
        else:
            source, funding = None, _funding_of_closed_pair(trades_path, coin, pair)
        pair["funding_usd"] = round(_scaled_funding(pair, funding), 6)
        if source is not None and as_float(source.get("leg_notional_usd")) > 0.0:
            pair["paper_exit_cost_bps"] = round(as_float(source.get("est_exit_cost_usd")) / as_float(source["leg_notional_usd"]) * 1e4, 4)
        try:
            books = _books(market, coin, pair["bybit_symbol"])
        except MarketDataGap:
            pair["mark_gaps"] = pair.get("mark_gaps", 0) + 1
            continue
        pair["open_pnl_usd"] = {v: round(x, 6) for v, x in _venue_pnl(pair, {v: b.mid for v, b in books.items()}).items()}


def _plan_closes(
    state: Mapping[str, Any], market: PublicMarket, paper: Mapping[str, Mapping[str, Any]], *, halted: bool, now_ms: int
) -> tuple[list[PairPlan], list[dict[str, Any]]]:
    plans, gaps = [], []
    for coin, pair in state["pairs"].items():
        if _same_paper_pair(pair, paper.get(coin)) and not halted:
            continue
        try:
            books = _books(market, coin, pair["bybit_symbol"])
        except MarketDataGap as exc:
            gaps.append({"event": "close_postponed", "coin": coin, "detail": str(exc)})
            continue
        plans.append(
            plan_pair(
                pair_id=pair["pair_id"], coin=coin, bybit_symbol=pair["bybit_symbol"], action="close",
                urgency="now" if halted else "must_fill", reason=state["halt_reason"] if halted else "paper_closed",
                short_hl=pair["short_hl"], qty=pair["qty"], books=books, placed_ms=now_ms,
                paper_cost_bps=pair.get("paper_exit_cost_bps"),
            )
        )  # fmt: skip
    return plans, gaps


def _plan_opens(
    state: dict[str, Any], contract: CanaryContract, market: PublicMarket, paper: Mapping[str, Mapping[str, Any]], *, now_ms: int
) -> tuple[list[PairPlan], list[dict[str, Any]]]:
    plans: list[PairPlan] = []
    skipped: list[dict[str, Any]] = []
    planned_usd = 0.0

    def _skip(coin: str, opened_ms: int, reason: str) -> None:
        # One row per paper pair: the same signal is seen at every tick while it stays open.
        if state["skipped"].get(coin) != opened_ms:
            state["skipped"][coin] = opened_ms
            skipped.append({"event": "signal_skipped", "coin": coin, "reason": reason, "paper_opened_ms": opened_ms})

    for coin, source in sorted(paper.items(), key=lambda item: -as_float(item[1].get("opened_ms"))):
        opened_ms = int(as_float(source.get("opened_ms")))
        if coin in state["pairs"] or state["interrupted"].get(coin) == opened_ms:
            continue
        if coin not in contract.allowed_coins:
            _skip(coin, opened_ms, "coin_not_allowed")
            continue
        if now_ms - opened_ms > contract.max_signal_age_min * 60_000:
            _skip(coin, opened_ms, "signal_too_old")
            continue
        if len(state["pairs"]) + len(plans) >= contract.max_pairs:
            _skip(coin, opened_ms, "no_free_slot")
            continue
        symbol = str(source.get("cex_raw_symbol") or f"{coin}USDT")
        try:
            rules = market.lot_rules(coin, symbol)
            books = _books(market, coin, symbol)
        except MarketDataGap as exc:
            skipped.append({"event": "open_postponed", "coin": coin, "detail": str(exc)})
            continue
        qty = common_qty(contract.leg_notional_usd, books[HYPERLIQUID].mid, rules)
        if qty is None:
            _skip(coin, opened_ms, "lot_too_coarse")
            continue
        # The contract checks the leverage of full deposits; a venue that lost money has room for less.
        over = next(
            (
                venue
                for venue, book in books.items()
                if _venue_notional(state, venue) + planned_usd + float(qty) * book.mid
                > _venue_equity(state, contract, venue) * contract.max_leverage
            ),
            None,
        )
        if over is not None:
            _skip(coin, opened_ms, f"venue_leverage:{over}")
            continue
        planned_usd += contract.leg_notional_usd
        fee, slip = source.get("entry_one_way_fee_bps"), source.get("entry_exec_slip_bps")
        plans.append(
            plan_pair(
                pair_id=f"{coin}@{VENUE}:{opened_ms // 1000}", coin=coin, bybit_symbol=symbol, action="open",
                urgency="patient", reason="paper_opened", short_hl=bool(source.get("short_hl")), qty=qty, books=books,
                placed_ms=now_ms, paper_cost_bps=None if fee is None else as_float(fee) + as_float(slip),
            )
        )  # fmt: skip
    return plans, skipped


def _keep_naked_leg(state: dict[str, Any], result: PairResult) -> None:
    """Book a pair of which one leg only was filled: the leg left without its hedge stays on the book until it is closed."""
    plan = result.plan
    done = next(leg for leg in plan.legs if leg.filled)
    fee, naked, entry_px, fees_usd = done.fee_usd(), done, float(done.fill_px or 0.0), done.fee_usd()
    side, open_pnl = done.side, 0.0
    if plan.action == "close":
        pair = state["pairs"].pop(plan.coin)
        pnl = _leg_signs(pair)[done.venue] * pair["qty"] * (entry_px - pair["entry_px"][done.venue])
        state["realized_pnl_usd"] = round(state["realized_pnl_usd"] + pnl - fee + pair["funding_usd"] - pair["fees_usd"], 6)
        state["venue_pnl_usd"][done.venue] = round(state["venue_pnl_usd"][done.venue] + pnl, 6)
        naked = next(leg for leg in plan.legs if not leg.filled)
        entry_px, fees_usd, side = pair["entry_px"][naked.venue], 0.0, -naked.side
        open_pnl = pair["open_pnl_usd"][naked.venue]  # the last mark holds until its venue has a book again
    state["venue_pnl_usd"][done.venue] = round(state["venue_pnl_usd"][done.venue] - fee, 6)
    state["naked_legs"][f"{plan.pair_id}:{naked.venue}"] = {
        "coin": plan.coin, "venue": naked.venue, "symbol": naked.symbol, "side": side, "qty": naked.qty,
        "entry_px": entry_px, "fees_usd": round(fees_usd, 6), "open_pnl_usd": open_pnl, "since_ms": result.finished_ms,
    }  # fmt: skip


def _flatten_naked_legs(state: dict[str, Any], market: PublicMarket) -> list[dict[str, Any]]:
    """Mark every leg that lost its hedge and take it off at the market; without a book it waits for the next tick."""
    rows: list[dict[str, Any]] = []
    for key, leg in list(state["naked_legs"].items()):
        row = {"coin": leg["coin"], "venue": leg["venue"], "side": "sell" if leg["side"] > 0 else "buy", "qty": leg["qty"]}
        try:
            price, enough = market.book(leg["venue"], leg["symbol"]).cross(-leg["side"], leg["qty"])
        except MarketDataGap as exc:
            rows.append({"event": "naked_leg_open", **row, "detail": str(exc)})
            continue
        pnl = leg["side"] * leg["qty"] * (price - leg["entry_px"])
        leg["open_pnl_usd"] = round(pnl, 6)
        if not enough:
            rows.append({"event": "naked_leg_open", **row, "detail": "book_too_thin"})
            continue
        fee = leg["qty"] * price * fee_bps(leg["venue"], TAKER) / 1e4
        state["venue_pnl_usd"][leg["venue"]] = round(state["venue_pnl_usd"][leg["venue"]] + pnl - fee, 6)
        state["realized_pnl_usd"] = round(state["realized_pnl_usd"] + pnl - fee - leg["fees_usd"], 6)
        del state["naked_legs"][key]
        rows.append({"event": "naked_leg_closed", **row, "fill_px": price, "pnl_usd": round(pnl - fee - leg["fees_usd"], 6)})
    return rows


def _settle_interrupted(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Orders of a tick that never finished: their result is unknown, so the signal is not taken a second time.

    An interrupted close leaves the pair on the book, and this tick plans it again (reduce-only).
    """
    rows = []
    for order in state["working"]:
        rows.append({"event": "session_interrupted", **order})
        if order["action"] == "open":
            state["interrupted"][order["coin"]] = order["paper_opened_ms"]
    state["working"] = []
    return rows


def _apply(state: dict[str, Any], result: PairResult, paper: Mapping[str, Mapping[str, Any]]) -> None:
    plan = result.plan
    if result.outcome == "unhedged":
        _keep_naked_leg(state, result)
    if not result.filled:
        return
    prices = {leg.venue: float(leg.fill_px or 0.0) for leg in plan.legs}
    fees = {leg.venue: leg.fee_usd() for leg in plan.legs}
    if plan.action == "open":
        source = paper[plan.coin]
        hl, bybit = plan.legs
        state["pairs"][plan.coin] = {
            "pair_id": plan.pair_id,
            "bybit_symbol": bybit.symbol,
            "short_hl": plan.short_hl,
            "qty": hl.qty,
            "leg_usd": round(hl.qty * prices[HYPERLIQUID], 6),
            "entry_px": prices,
            "open_pnl_usd": {HYPERLIQUID: 0.0, BYBIT: 0.0},
            "fees_usd": round(sum(fees.values()), 6),
            "funding_usd": 0.0,
            "opened_ms": result.finished_ms,
            "paper_opened_ms": int(as_float(source.get("opened_ms"))),
            "paper_leg_usd": as_float(source.get("leg_notional_usd")),
            "paper_funding_ref_usd": as_float(source.get("cum_funding_usd")),
            "paper_exit_cost_bps": None,
        }
        for venue, fee in fees.items():
            state["venue_pnl_usd"][venue] -= fee
        return
    pair = state["pairs"].pop(plan.coin)
    pnl = _venue_pnl(pair, prices)
    for venue in pnl:
        state["venue_pnl_usd"][venue] = round(state["venue_pnl_usd"][venue] + pnl[venue] - fees[venue], 6)
    state["realized_pnl_usd"] = round(
        state["realized_pnl_usd"] + sum(pnl.values()) + pair["funding_usd"] - pair["fees_usd"] - sum(fees.values()), 6
    )


def _result_row(result: PairResult) -> dict[str, Any]:
    plan = result.plan
    return {
        "event": "pair_result",
        "pair_id": plan.pair_id,
        "coin": plan.coin,
        "action": plan.action,
        "reason": plan.reason,
        "outcome": result.outcome,
        "took_s": round((result.finished_ms - plan.placed_ms) / 1000.0, 1),
        "slip_over_limit": result.slip_over_limit,
        "cost_bps": round(result.cost_bps(), 4) if result.filled else None,
        "paper_cost_bps": plan.paper_cost_bps,
        "legs": [
            {
                "venue": leg.venue, "how": leg.how, "fill_px": leg.fill_px, "limit_px": leg.limit_px, "arrival_mid": leg.arrival_mid,
                "wait_s": None if leg.filled_ms is None else round((leg.filled_ms - plan.placed_ms) / 1000.0, 1),
                "cost_bps": round(leg.cost_bps(), 4) if leg.filled else None,
                "cross_slip_bps": None if leg.cross_slip_bps is None else round(leg.cross_slip_bps, 4),
                "looks": leg.looks,
            }
            for leg in plan.legs
        ],
    }  # fmt: skip


def run_canary_tick(
    *,
    state_dir: Path,
    paper_state_path: Path,
    breaker_path: Path,
    contract: CanaryContract,
    market: PublicMarket,
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    """Run one tick. ``market`` supplies the clock, ``sleep`` the waiting, so tests need neither."""
    state_dir.mkdir(parents=True, exist_ok=True)
    state = {**_new_state(contract), **(read_json_safe(state_dir / "state.json") or {})}
    now_ms = market.now_ms()
    if now_ms - int(state["last_tick_ms"]) < MIN_TICK_INTERVAL_MS:
        return {"status": "duplicate_tick_skipped", "state": state}

    paper_doc = read_json_safe(paper_state_path) or {}
    paper_fresh = 0 <= now_ms - int(as_float(paper_doc.get("last_tick_ms"))) <= MAX_PAPER_AGE_MS
    paper = _paper_pairs(paper_doc)
    rows: list[dict[str, Any]] = []

    def _write(events: list[dict[str, Any]]) -> None:
        stamped = [{"ts_ms": now_ms, "mode": DRY_RUN, "sent": False, **row} for row in events]
        if stamped:
            append_jsonl(state_dir / JOURNAL, stamped, max_bytes=_JOURNAL_MAX_BYTES, keep=5)
        rows.extend(stamped)

    journal = _settle_interrupted(state)
    _mark_pairs(state, market, paper, trades_path=paper_state_path.parent / "trades.parquet")
    journal += _flatten_naked_legs(state, market)
    _revalue(state, contract)
    if not state["halted"]:
        reason = _halt_reason(state, contract, state_dir=state_dir, breaker=read_json_safe(breaker_path) or {})
        if reason:
            state.update(halted=True, halt_reason=reason)
            journal.append({"event": "halt", "reason": reason})

    # Without fresh signals the book stays as it is: an old file is no reason to trade in either direction.
    plans: list[PairPlan] = []
    if state["halted"] or paper_fresh:
        plans, notes = _plan_closes(state, market, paper, halted=state["halted"], now_ms=now_ms)
        journal += notes
    # Any stop of the fund's books stops new pairs here too; only a full halt (above) closes the open ones.
    entry_halt = fund_entry_halt(breaker_path.parent, now_ms)
    if entry_halt != state["entry_halt"]:
        journal.append({"event": "entries_paused" if entry_halt else "entries_resumed", "reason": entry_halt or state["entry_halt"]})
    state["entry_halt"] = entry_halt
    if paper_fresh and not state["halted"] and not entry_halt:
        opens, notes = _plan_opens(state, contract, market, paper, now_ms=now_ms)
        plans += opens
        journal += notes
    for plan in plans:
        journal += [{"event": "order_planned", "pair_id": plan.pair_id, "coin": plan.coin, "action": plan.action, **row} for row in plan.order_rows()]

    _write(journal)
    if plans:
        # On disk before the two-minute wait: a deploy in the middle of it must leave a trace of the orders.
        state["working"] = [
            {"pair_id": p.pair_id, "coin": p.coin, "action": p.action, "paper_opened_ms": int(as_float((paper.get(p.coin) or {}).get("opened_ms")))}
            for p in plans
        ]  # fmt: skip
        write_json_atomic(state_dir / "state.json", {**state, "last_tick_ms": now_ms})

    journal = []
    for result in run_sessions(plans, market, contract, sleep=sleep):
        journal.append(_result_row(result))
        if result.outcome == "unhedged" and not state["halted"]:
            state.update(halted=True, halt_reason=f"unhedged_leg:{result.plan.coin}")
            journal.append({"event": "halt", "reason": state["halt_reason"]})
        _apply(state, result, paper)
    state["working"] = []
    journal += _flatten_naked_legs(state, market)
    _revalue(state, contract)
    _write(journal)

    state.update(
        mode=DRY_RUN,
        last_tick_ms=now_ms,
        paper_fresh=paper_fresh,
        paper_bybit_pairs=sorted(paper),
        summary=summarize(read_jsonl_tail(state_dir / JOURNAL, max_lines=_SUMMARY_EVENTS)),
    )
    write_json_atomic(state_dir / "state.json", state)
    return {"status": "ok", "state": state, "events": rows}


def clear_halt(state_dir: Path, *, reason: str) -> bool:
    """Lift a latched halt by hand. The reason goes to the journal.

    Whoever clears it is expected to have evened out the deposits, so the result so far is split between the venues.
    """
    state = read_json_safe(state_dir / "state.json")
    if not state or not state.get("halted") or not reason.strip():
        return False
    was = state.get("halt_reason")
    half = round(as_float(state.get("realized_pnl_usd")) / 2.0, 6)
    state.update(
        halted=False, halt_reason="", peak_equity_usd=state.get("equity_usd", 0.0), venue_pnl_usd={HYPERLIQUID: half, BYBIT: half}
    )
    append_jsonl(
        state_dir / JOURNAL, [{"event": "halt_cleared", "mode": DRY_RUN, "sent": False, "was": was, "reason": reason.strip()}],
        max_bytes=_JOURNAL_MAX_BYTES, keep=5,
    )  # fmt: skip
    write_json_atomic(state_dir / "state.json", state)
    return True
