"""V6 only. Observe existing signals without writing to their tracker or granting them promotion."""

from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

import httpx
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
from hl_quant.alpha.forward_paper.tracker import _evaluate_gate
from hl_quant.apps.shadow_ledger import commit_shadow_tick, load_shadow_state, trade_row
from hl_quant.common.http import make_client
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.v6_books import PRIVATE
from hl_quant.hl_circuit_breaker import is_entries_halted
from hl_quant.portfolio.coin_risk import CoinRisk, load_coin_risk
from hl_quant.storage.paper_ledger import serialized_tick

HOUR = 3_600_000
CANDIDATES = {"ward": "SA2_WARD_CLUSTER_RV", "wick": "SA2_LIQ_WICK_48H"}


def confirmed(client: httpx.Client, coin: str, now: int) -> bool:
    """A filled long liquidation on the same underlying in the preceding 48h, not a resting wall."""
    if not re.fullmatch("[A-Z][A-Z0-9]{0,15}", coin):
        return False
    contract = f"{coin}_USDT"
    try:
        response = client.get(
            "https://api.gateio.ws/api/v4/futures/usdt/liq_orders",
            params={"contract": contract, "limit": 100, "to": now // 1000},
        )
        response.raise_for_status()
        return any(
            isinstance(row, dict)
            and row.get("contract") == contract
            and 0 <= now - as_int(row.get("time")) * 1000 <= 48 * HOUR
            and as_float(row.get("size")) > 0
            and as_float(row.get("order_size")) < 0
            and as_float(row.get("fill_price")) > 0
            for row in response.json()
        )
    except (ValueError, TypeError, httpx.HTTPError):
        return False


def weights(kind: str, doc: dict[str, Any], risk: CoinRisk, client: httpx.Client, now: int) -> dict[str, float]:
    nav = as_float(doc.get("nav_usd"))
    if nav <= 0:
        return {}
    raw = {
        c: as_float(q) * as_float(doc["last_marks"].get(c)) / nav
        for c, q in doc["positions"].items()
        if c in risk.returns and np.isfinite(risk.returns[c][-60:]).sum() >= 30
    }
    if kind == "ward":
        # Remove each correlation cluster's directional bet. Ignore singletons.
        if len(raw) < 4:
            return {}
        history = np.nan_to_num(np.array([risk.returns[c][-60:] for c in raw]))
        history -= history.mean(axis=1, keepdims=True)
        history /= np.maximum(np.linalg.norm(history, axis=1, keepdims=True), 1e-9)
        labels = fcluster(linkage(history, method="ward"), t=min(6, len(raw) // 2), criterion="maxclust")
        w = np.array(list(raw.values()))
        for group in set(labels):
            w[labels == group] -= w[labels == group].mean()
        target = dict(zip(raw, w.tolist(), strict=True))
    else:
        if "BTC" not in risk.returns:
            return {}
        btc = risk.returns["BTC"][-60:]
        target = {}
        hedge = 0.0
        for coin in sorted(raw, key=lambda c: -raw[c])[:8]:
            if coin == "BTC" or raw[coin] <= 0:
                continue
            y = risk.returns[coin][-60:]
            ok = np.isfinite(btc) & np.isfinite(y)
            if ok.sum() < 30 or btc[ok].var() < 1e-10 or not confirmed(client, coin, now):
                continue
            beta = float(np.cov(y[ok], btc[ok], ddof=0)[0, 1] / btc[ok].var())
            if 0 < beta <= 3:
                target[coin] = raw[coin]
                hedge += raw[coin] * beta
        target["BTC"] = -hedge
    scale = max(1.0, sum(abs(v) for v in target.values()))
    return {c: v / scale for c, v in target.items() if abs(v) > 1e-6}


@serialized_tick
def mark_signal(
    *, state_dir: Path, market: dict[str, Any], now: int, target: dict[str, float], admitted: bool, signal_ms: int
) -> None:
    """Value old quantities first. New trades pay 6 bp per side. Carry is a snapshot APR estimate."""
    old = load_shadow_state(state_dir / "state.json") or {}
    last = as_int(old.get("last_tick_ms"))
    if last >= now:
        return
    equity = as_float(old.get("equity_usd"), 50_000.0)
    held = old.get("positions", {})
    mids, rates = market["mids"], market["funding"]
    if any(as_float(mids.get(c)) <= 0 or c not in rates for c in held):
        raise ValueError("Missing V6 marks or funding")
    attribution = dict(old.get("net_by_coin_usd") or {})
    accrual = 0.0
    for c, pos in held.items():
        move = pos["qty"] * (mids[c] - pos["last_mark_px"])
        carry = -pos["signed_notional_usd"] * rates[c] / 100 * (now - last) / HOUR / 8760
        equity += move
        accrual += carry
        attribution[c] = attribution.get(c, 0.0) + move + carry
    equity += accrual
    if equity <= 0:
        raise ValueError("Nonpositive V6 book equity")
    if not admitted or any(as_float(mids.get(c)) <= 0 or c not in rates for c in target):
        target = {}
    positions = {}
    trades = []
    cost = 0.0
    for c in sorted(set(held) | set(target)):
        previous = held.get(c, {})
        before = as_float(previous.get("qty"))
        qty = target.get(c, 0.0) * equity / mids[c]
        if qty and before * qty > 0 and abs(qty - before) < abs(before) * 0.01:
            qty = before
        if qty != before:
            fee = abs(qty - before) * mids[c] * 0.0006
            cost += fee
            attribution[c] = attribution.get(c, 0.0) - fee
            trades.append(trade_row(now, "REBALANCE", c, cost_usd=fee, reason="v6", qty=qty - before, px=mids[c]))
        if qty:
            positions[c] = {
                "coin": c,
                "qty": qty,
                "last_mark_px": mids[c],
                "signed_notional_usd": qty * mids[c],
                "notional_usd": abs(qty * mids[c]),
                "side": "long" if qty > 0 else "short",
                "opened_ms": previous["opened_ms"] if before * qty > 0 else now,
            }
    equity -= cost
    amounts = [p["signed_notional_usd"] for p in positions.values()]
    gross = sum(abs(x) for x in amounts)
    state = {
        "equity_usd": equity,
        "starting_capital_usd": 50_000,
        "last_tick_ms": now,
        "positions": positions,
        "cum_costs_usd": as_float(old.get("cum_costs_usd")) + cost,
        "gross_notional_usd": gross,
        "net_dollar_exposure_usd": sum(amounts),
        "gross_leverage": gross / equity,
        "cum_funding_usd": as_float(old.get("cum_funding_usd")) + accrual,
        "net_by_coin_usd": attribution,
        "admitted": admitted,
        "signal_ms": signal_ms,
    }
    commit_shadow_tick(state_dir, state, tick={"tick_ms": now, "equity_usd": equity, "costs_usd": cost}, trades=trades)


def advance_inputs(root: Path, market: dict[str, Any], now: int) -> None:
    """After all portfolio ticks, prepare isolated research books for the NEXT snapshot."""
    from hl_quant.apps.v6_basis import advance_basis

    path = root / PRIVATE / "status.json"
    if as_int((read_json_safe(path) or {}).get("ts_ms")) >= now:
        return
    status: dict[str, Any] = {"ts_ms": now}
    source = read_json_safe(root / "hl_forward_paper/state.json") or {}
    docs = {d["candidate_id"]: d for d in source.get("candidates", [])}
    specs = {s.candidate_id: s for s in load_super_alpha_catalog()[1]}
    risk = load_coin_risk(root, now)
    with make_client(timeout=3.0) as client:
        for kind, cid in CANDIDATES.items():
            doc = docs.get(cid, {})
            spec = specs[cid]
            signal_ms = as_int(doc.get("last_rebalance_ms"))
            admitted = bool(
                doc.get("gate_ready") is True
                and _evaluate_gate(doc)
                and as_int(doc.get("signal_version")) == spec.signal_version
                and as_int(doc.get("traded_cycles")) >= spec.target_cycles
                and not doc.get("funding_unpaid_since_ms")
                and 0 <= now - as_int(doc.get("last_tick_ms")) <= 4 * HOUR
                and 0 <= now - signal_ms <= spec.rebalance_hours * HOUR
                and not is_entries_halted(root, now_ms=int(time.time() * 1000), fund=True)[0]
            )
            try:
                target = weights(kind, doc, risk, client, now) if admitted else {}
                mark_signal(
                    state_dir=root / PRIVATE / kind,
                    market=market,
                    now=now,
                    target=target,
                    admitted=admitted,
                    signal_ms=signal_ms,
                )
                state = read_json_safe(root / PRIVATE / kind / "state.json") or {}
                net = as_float(state.get("equity_usd")) - 50_000
                status[kind] = {
                    "admitted": admitted,
                    "without_funding_usd": net - as_float(state.get("cum_funding_usd")),
                    "without_best_coin_usd": net - max([0.0, *(state.get("net_by_coin_usd") or {}).values()]),
                    "cycles": as_int(doc.get("traded_cycles")),
                    "required": spec.target_cycles,
                    "targets": len(target),
                }
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                status[kind] = {"error": type(exc).__name__}
        try:
            advance_basis(root, client)
            basis = read_json_safe(root / PRIVATE / "basis/state.json") or {}
            status["basis"] = {
                "ok": True,
                "closed": as_int(basis.get("closed_pairs_count")),
                "pairs": len(basis.get("positions") or []),
                "after_double_costs_usd": as_float(basis.get("cum_basis_pnl_usd"))
                + as_float(basis.get("cum_funding_usd"))
                - 2 * as_float(basis.get("cum_costs_usd")),
            }
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, httpx.HTTPError) as exc:
            status["basis"] = {"error": type(exc).__name__}
    for label, key in (("breakout", "W2_W2_A04__broad_breakout_ats_hl65_14d"), ("hysteresis", "SA2_XV_FUND_HYST")):
        doc = docs.get(key, {})
        status[label] = {
            "cycles": as_int(doc.get("traded_cycles")),
            "required": as_int(doc.get("target_cycles")),
            "gate_ready": doc.get("gate_ready") is True,
        }
    try:
        from hl_quant.apps.v6_evidence import nfrc_evidence

        status["nfrc"] = nfrc_evidence(root, now)
    except (OSError, ValueError, StopIteration, TypeError, KeyError, AttributeError) as exc:
        status["nfrc"] = {"error": type(exc).__name__}
    write_json_atomic(path, status)
