"""Order-level reference for composite Testnet executions. Never an account return or a launch gate."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded
from hl_quant.common.jsonl_log import iter_jsonl_reverse
from hl_quant.common.num import opt_finite_float
from hl_quant.execution.order_replies import extract_hl_order_statuses

_DAY = 86_400_000
_COUNTS = ("cycles", "legacy_cycles", "other_source_cycles", "no_order_cycles", "idle_targets",
           "attempts", "rejected", "accepted", "resting", "partial", "unfilled", "fills", "unknown")
_MONEY = ("requested_usd", "filled_at_mid_usd", "paper_mark_usd", "live_mark_net_usd",
          "price_effect_usd", "quantity_effect_usd", "fee_usd", "net_difference_usd", "price_cost_bps")


def public_shadow(raw: Any) -> dict[str, Any] | None:
    """Only publish known aggregate fields. No account, coin, raw response or identifier."""
    if not isinstance(raw, dict):
        return None
    return {
        "fills_complete": raw.get("fills_complete") is True,
        **{k: opt_finite_float(raw.get(k)) for k in (*_COUNTS, *_MONEY, "as_of_ms", "account_funding_usd")},
    }


def _num(x: Any, *, positive: bool = False) -> float:
    val = opt_finite_float(x)
    if val is None or isinstance(x, bool) or (positive and val <= 0):
        raise ValueError("missing numeric observation")
    return val


def _window(rows: list[dict[str, Any]], snap: dict[str, Any], source: str, days: int) -> dict[str, Any]:
    # Exchange reads are sequential. Use the last millisecond before *starting* fills,
    # and exclude cycles still in flight then, even if their decision was earlier.
    end = min(int(snap["fills_cutoff_ms"]), int(snap["observed_at_ms"]))
    start = end - days * _DAY
    counts = dict.fromkeys(_COUNTS, 0)
    amounts = dict.fromkeys(_MONEY, 0.0)
    orders: dict[tuple[str, int], tuple[int, dict[str, Any], Any, bool]] = {}
    for row in rows:
        if row.get("mode") != "testnet_live" or row.get("watchdog_reduce_only") or "orders" not in row:
            continue
        ref = row.get("execution_reference") or {}
        stamp = int(ref.get("decision_ms", row["ts_ms"]))
        if not start < stamp <= end or int(row["ts_ms"]) > end:
            continue
        if not ref:
            counts["legacy_cycles"] += 1
            continue
        if not source or ref.get("signal_source") != source:
            counts["other_source_cycles"] += 1
            continue
        counts["cycles"] += 1
        counts["idle_targets"] += len(row.get("idle_targets") or {})
        counts["no_order_cycles"] += int(not row["orders"])
        for item in row["orders"]:
            counts["attempts"] += 1
            response = item.get("response")
            if item.get("status_unknown"):
                counts["unknown"] += 1
                continue
            if isinstance(response, dict) and response.get("status") == "err" and response.get("response"):
                counts["rejected"] += 1
                continue
            statuses, err = extract_hl_order_statuses(response)
            if err or len(statuses) != 1 or not isinstance(statuses[0], dict):
                counts["unknown"] += 1
                continue
            state = statuses[0]
            if state.get("error"):
                counts["rejected"] += 1
                continue
            order = item.get("order") or {}
            coin = order.get("coin")
            oid = (state.get("filled") or state.get("resting") or {}).get("oid")
            if not coin or not isinstance(oid, int) or oid <= 0 or (coin, oid) in orders or item.get("prev_oid"):
                counts["unknown"] += 1
                continue
            counts["accepted"] += 1
            orders[coin, oid] = (stamp, order, ref["arrival_mids"].get(coin), "filled" in state)

    by_order: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    seen: dict[tuple[str, int, int], dict[str, Any]] = {}
    for f in snap["fills"]:
        key = (f.get("coin"), f.get("oid"))
        if key not in orders or int(f["time"]) > end:
            continue
        tid = f.get("tid")
        if not isinstance(tid, int) or tid <= 0:
            counts["unknown"] += 1
            continue
        identity = (*key, tid)
        if identity in seen:
            counts["unknown"] += int(seen[identity] != f)
            continue
        seen[identity] = f
        by_order[key].append(f)

    resting = {(o["coin"], o["oid"]) for o in snap["open_orders"]}
    for key, (stamp, order, arrival, immediate) in orders.items():
        try:
            mid = _num(arrival, positive=True)
            mark = _num(snap["all_mids"].get(key[0]), positive=True)
            qty = _num(order["sz"], positive=True)
            sign = {"buy": 1, "sell": -1}[order["side"]]
            done = price = fee = 0.0
            for f in by_order[key]:
                if (not stamp <= int(f["time"]) <= end or f["side"] != ("B" if sign > 0 else "A")
                        or f.get("feeToken") != "USDC"):
                    raise ValueError("ambiguous fill")
                sz = _num(f["sz"], positive=True)
                done += sz
                price += sign * sz * (mid - _num(f["px"], positive=True))
                fee += _num(f["fee"])
            if done > qty * (1 + 1e-9) or (immediate and done == 0):
                raise ValueError("inconsistent fill size")
        except (KeyError, ValueError, TypeError, OverflowError):
            counts["unknown"] += 1
            continue
        counts["fills"] += len(by_order[key])
        counts["resting"] += int(key in resting)
        counts["partial"] += int(0 < done < qty * (1 - 1e-9))
        counts["unfilled"] += int(done == 0)
        amounts["requested_usd"] += qty * mid
        amounts["filled_at_mid_usd"] += done * mid
        amounts["paper_mark_usd"] += sign * qty * (mark - mid)
        amounts["live_mark_net_usd"] += sign * done * (mark - mid) + price - fee
        amounts["price_effect_usd"] += price
        amounts["quantity_effect_usd"] += sign * (done - qty) * (mark - mid)
        amounts["fee_usd"] += fee
    amounts["net_difference_usd"] = amounts["live_mark_net_usd"] - amounts["paper_mark_usd"]
    funded = snap.get("funding")
    funding = None
    if isinstance(funded, list):
        funding = sum(_num(f["delta"]["usdc"]) for f in funded if start < int(f["time"]) <= end)
    valid = bool(orders) and not counts["unknown"] and snap.get("fills_complete") is True
    result: dict[str, Any] = {**counts, "as_of_ms": end, "account_funding_usd": funding}
    result["fills_complete"] = snap.get("fills_complete") is True
    if not result["fills_complete"]:
        result["unfilled"] = result["partial"] = None
    result.update({k: val if valid else None for k, val in amounts.items()})
    filled = amounts["filled_at_mid_usd"]
    result["price_cost_bps"] = -1e4 * amounts["price_effect_usd"] / filled if valid and filled else None
    return result


def execution_shadow(audit: Path, snap: dict[str, Any], source: str) -> dict[str, Any]:
    """Report the observed order cohort, including still resting orders. Gaps never imply a zero cost."""
    try:
        rows = list(iter_jsonl_reverse(audit, max_bytes=16 * 1024 * 1024))
        return {name: _window(rows, snap, source, days) for name, days in (("24h", 1), ("7d", 7))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        note_degraded(__name__, "execution_shadow", exc)
        return {}
