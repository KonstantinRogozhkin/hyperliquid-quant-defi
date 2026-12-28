"""Live P&L ledger of the Avellaneda–Stoikov market maker on its own Hyperliquid Testnet sub-account.

The MM quotes on a dedicated sub-account so that its ``scheduleCancel`` dead man's switch and its
reduce-only flatten never touch the rebalance executor's orders or positions on the master account.

P&L is read from the exchange, never simulated:

* equity      = perp ``marginSummary.accountValue`` + spot USDC ``total``;
* net flows   = deposits / sub-account / internal transfers in minus out (``userNonFundingLedgerUpdates``);
  spot<->perp class transfers stay inside the account and are ignored;
* live P&L    = equity - net flows;
* per-coin fill stats come from ``userFillsByTime`` (fee, ``closedPnl``, maker share).

A drawdown of the live P&L from its peak, measured against net flows, latches ``halted``: the runner
refuses to quote until an operator clears it (``reset_halt``). Every query is hard-pinned to Testnet.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

import httpx

from hl_quant.common.state_io import exclusive_directory
from hl_quant.execution.mm_ledger_helpers import (
    account_equity_usd_by_mode as account_equity_usd,
    checked_spot_state,
    fetch_user_abstraction as _fetch_user_abstraction,
    read_latch_for_update,
    read_ledger_halted as _read_ledger_halted,
)
from hl_quant.hl_testnet_executor import TESTNET_INFO_URL

LEDGER_FILE = "ledger.json"
TICKS_FILE = "ticks.parquet"
DEFAULT_MAX_DRAWDOWN_PCT = 5.0
MAX_TICK_ROWS = 20_000
MM_SLEEVE_ID = "mm_as_sleeve"

InfoPost = Callable[[dict[str, Any]], Any]


def is_evm_address(value: str | None) -> bool:
    addr = str(value or "").strip()
    return addr.startswith("0x") and len(addr) == 42 and all(ch in "0123456789abcdefABCDEF" for ch in addr[2:])


@dataclass(frozen=True, slots=True)
class MmTestnetAccount:
    """Where the live MM quotes and which env var holds the signing key.

    ``vault_address`` is set only in sub-account mode (the master key signs for the sub-account).
    """

    address: str
    key_env: str
    vault_address: str | None
    origin: str


def resolve_mm_testnet_account(env: Mapping[str, str] | None = None) -> tuple[MmTestnetAccount | None, str]:
    """The MM's own Testnet account, or ``(None, reason)``.

    1. Dedicated wallet: ``HL_MM_TESTNET_ACCOUNT_ADDRESS`` signed by ``HL_MM_TESTNET_PRIVATE_KEY``.
    2. Sub-account of the executor's master: see :func:`resolve_mm_subaccount`, signed by
       ``HL_TESTNET_PRIVATE_KEY`` with ``vaultAddress``.

    Either way the address must differ from ``HL_TESTNET_ACCOUNT_ADDRESS``: ``scheduleCancel`` and the
    exit flatten are account-wide and would otherwise hit the rebalance executor.
    """
    src = os.environ if env is None else env
    master = str(src.get("HL_TESTNET_ACCOUNT_ADDRESS", "") or "").strip()
    own = str(src.get("HL_MM_TESTNET_ACCOUNT_ADDRESS", "") or "").strip()
    if own:
        if not is_evm_address(own):
            return None, "invalid address in HL_MM_TESTNET_ACCOUNT_ADDRESS"
        if master and master.lower() == own.lower():
            return None, "HL_MM_TESTNET_ACCOUNT_ADDRESS equals HL_TESTNET_ACCOUNT_ADDRESS (MM needs its own account)"
        if not str(src.get("HL_MM_TESTNET_PRIVATE_KEY", "") or "").strip():
            return None, "missing HL_MM_TESTNET_PRIVATE_KEY"
        return MmTestnetAccount(own, "HL_MM_TESTNET_PRIVATE_KEY", None, "HL_MM_TESTNET_ACCOUNT_ADDRESS"), "own_account"
    sub, reason = resolve_mm_subaccount(src)
    if sub is None:
        return None, f"{reason} (or HL_MM_TESTNET_ACCOUNT_ADDRESS)" if reason.startswith("missing") else reason
    if not (master and str(src.get("HL_TESTNET_PRIVATE_KEY", "") or "").strip()):
        return None, "sub-account mode needs HL_TESTNET_PRIVATE_KEY and HL_TESTNET_ACCOUNT_ADDRESS"
    return MmTestnetAccount(sub, "HL_TESTNET_PRIVATE_KEY", sub, reason), "sub_account"


def resolve_mm_subaccount(env: Mapping[str, str] | None = None) -> tuple[str | None, str]:
    """The MM sub-account address and where it came from, or ``(None, reason)``.

    ``HL_MM_TESTNET_SUBACCOUNT`` wins; otherwise ``HL_TESTNET_SUBACCOUNTS_JSON["mm_as_sleeve"]``.
    The address must be a valid EVM address and must differ from ``HL_TESTNET_ACCOUNT_ADDRESS``:
    quoting on the master account would let the MM's account-wide ``scheduleCancel`` cancel the
    rebalance executor's resting orders.
    """
    src = os.environ if env is None else env
    addr = str(src.get("HL_MM_TESTNET_SUBACCOUNT", "") or "").strip()
    origin = "HL_MM_TESTNET_SUBACCOUNT"
    if not addr:
        raw = str(src.get("HL_TESTNET_SUBACCOUNTS_JSON", "") or "").strip()
        if raw:
            try:
                parsed = json.loads(raw)
            except ValueError:
                return None, "invalid HL_TESTNET_SUBACCOUNTS_JSON"
            if isinstance(parsed, dict):
                addr = str(parsed.get(MM_SLEEVE_ID) or "").strip()
                origin = f"HL_TESTNET_SUBACCOUNTS_JSON[{MM_SLEEVE_ID}]"
    if not addr:
        return None, "missing HL_MM_TESTNET_SUBACCOUNT"
    if not is_evm_address(addr):
        return None, f"invalid address in {origin}"
    master = str(src.get("HL_TESTNET_ACCOUNT_ADDRESS", "") or "").strip()
    if master and master.lower() == addr.lower():
        return None, f"{origin} equals HL_TESTNET_ACCOUNT_ADDRESS (MM needs its own sub-account)"
    return addr, origin


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _testnet_post(client: httpx.Client) -> InfoPost:
    def _post(body: dict[str, Any]) -> Any:
        resp = client.post(TESTNET_INFO_URL, json=body)
        resp.raise_for_status()
        return resp.json()

    return _post


def net_flow_usd(updates: list[dict[str, Any]], address: str) -> float:
    """External USDC into the account minus out of it, from ``userNonFundingLedgerUpdates``."""
    me = address.lower()
    total = 0.0
    for upd in updates:
        delta = upd.get("delta") if isinstance(upd, dict) else None
        if not isinstance(delta, dict):
            continue
        kind = str(delta.get("type") or "")
        if kind == "deposit":
            total += _f(delta.get("usdc"))
        elif kind == "withdraw":
            total -= _f(delta.get("usdc")) + _f(delta.get("fee"))
        elif kind in ("subAccountTransfer", "internalTransfer", "send"):
            amount = _f(delta.get("usdc", delta.get("usdcValue", delta.get("amount"))))
            if kind == "send" and str(delta.get("token") or "USDC").upper() != "USDC":
                continue
            dest = str(delta.get("destination") or "").lower()
            src = str(delta.get("user") or "").lower()
            if dest == me and src != me:
                total += amount
            elif src == me and dest != me:
                total -= amount + _f(delta.get("fee"))
    return total


FILLS_PAGE_LIMIT = 2000


def summarize_fills(
    fills: list[dict[str, Any]],
    prev: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-coin live fill stats (count, notional, fees, realized ``closedPnl``, maker share), added onto ``prev``."""
    out: dict[str, dict[str, Any]] = {
        str(k): {
            "coin": str(k),
            "fills_count": int(_f(v.get("fills_count"))),
            "maker_fills_count": int(_f(v.get("maker_fills_count"))),
            "notional_usd": _f(v.get("notional_usd")),
            "fees_usd": _f(v.get("fees_usd")),
            "closed_pnl_usd": _f(v.get("closed_pnl_usd")),
        }
        for k, v in (prev or {}).items()
        if isinstance(v, dict)
    }
    for fl in fills:
        if not isinstance(fl, dict):
            continue
        coin = str(fl.get("coin") or "").strip()
        if not coin:
            continue
        px = _f(fl.get("px"))
        sz = abs(_f(fl.get("sz")))
        row = out.setdefault(
            coin,
            {
                "coin": coin,
                "fills_count": 0,
                "maker_fills_count": 0,
                "notional_usd": 0.0,
                "fees_usd": 0.0,
                "closed_pnl_usd": 0.0,
            },
        )
        row["fills_count"] += 1
        if fl.get("crossed") is False:
            row["maker_fills_count"] += 1
        row["notional_usd"] += px * sz
        row["fees_usd"] += _f(fl.get("fee"))
        row["closed_pnl_usd"] += _f(fl.get("closedPnl"))
    for row in out.values():
        n = int(row["fills_count"])
        row["maker_share_pct"] = round(100.0 * row["maker_fills_count"] / n, 2) if n else 0.0
        row["net_pnl_usd"] = round(row["closed_pnl_usd"] - row["fees_usd"], 6)
        for key in ("notional_usd", "fees_usd", "closed_pnl_usd"):
            row[key] = round(float(row[key]), 6)
    return out


def _read_ledger(out_dir: Path) -> dict[str, Any]:
    path = out_dir / LEDGER_FILE
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def is_halted(out_dir: Path) -> tuple[bool, str]:
    return _read_ledger_halted(out_dir / LEDGER_FILE)


def reset_halt(out_dir: Path, *, now_ms: int) -> dict[str, Any]:
    """Operator action: clear the latched drawdown halt and re-anchor the peak at the current P&L."""
    with exclusive_directory(out_dir):  # a running job (``mm_testnet_halted.refresh_ledger``) would write the halt back
        doc = _read_ledger(out_dir)
        doc["halted"] = False
        doc["halt_reason"] = ""
        doc["peak_pnl_usd"] = _f(doc.get("pnl_usd"))
        doc["halt_reset_at_ms"] = int(now_ms)
        _atomic_write_json(out_dir / LEDGER_FILE, doc)
    return doc


def _append_tick(out_dir: Path, row: dict[str, Any]) -> None:
    import pandas as pd

    path = out_dir / TICKS_FILE
    frames = []
    if path.is_file():
        try:
            frames.append(pd.read_parquet(path))
        except Exception:
            frames = []
    frames.append(pd.DataFrame([row]))
    df = pd.concat(frames, ignore_index=True).tail(MAX_TICK_ROWS)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def update_mm_testnet_ledger(
    out_dir: Path,
    *,
    address: str,
    now_ms: int,
    post: InfoPost | None = None,
    client: httpx.Client | None = None,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
    user_abstraction: str | None = None,
) -> dict[str, Any]:
    """Read the sub-account from Testnet, update ``ledger.json`` and append a ``ticks.parquet`` row.

    Raises on an unreadable account: a ledger tick on missing data would book a fake P&L jump.
    """
    if not is_evm_address(address):
        raise ValueError("MM sub-account address must be a 0x EVM address")
    owns = post is None and client is None
    http = client if client is not None else (httpx.Client(timeout=15.0) if post is None else None)
    try:
        q = post if post is not None else _testnet_post(http)  # type: ignore[arg-type]
        perp = q({"type": "clearinghouseState", "user": address})
        if not isinstance(perp, dict) or not isinstance(perp.get("marginSummary"), dict):
            raise RuntimeError("clearinghouseState unavailable for MM sub-account")
        abstraction = _fetch_user_abstraction(q, address, override=user_abstraction)
        spot = q({"type": "spotClearinghouseState", "user": address})
        updates = q({"type": "userNonFundingLedgerUpdates", "user": address, "startTime": 0})
        if not isinstance(updates, list):
            raise RuntimeError("userNonFundingLedgerUpdates unavailable for MM sub-account")
        prev = _read_ledger(out_dir)
        watermark = int(prev.get("fills_watermark_ms") or 0)
        seen_at_watermark = {str(t) for t in prev.get("fills_watermark_tids") or []}
        fills: list[dict[str, Any]] = []
        start = watermark
        for _ in range(50):
            page = q({"type": "userFillsByTime", "user": address, "startTime": start, "aggregateByTime": False})
            if not isinstance(page, list):
                raise RuntimeError("userFillsByTime unavailable for MM sub-account")
            page = [f for f in page if isinstance(f, dict)]
            fills.extend(page)
            if len(page) < FILLS_PAGE_LIMIT:
                break
            start = max(int(_f(f.get("time"))) for f in page)
    finally:
        if owns and http is not None:
            http.close()

    flows = net_flow_usd([u for u in updates if isinstance(u, dict)], address)
    spot = checked_spot_state(spot, user_abstraction=abstraction, net_flows_usd=flows)
    equity = account_equity_usd(perp, spot, user_abstraction=abstraction)
    pnl = equity - flows
    open_positions = [
        ap.get("position")
        for ap in perp.get("assetPositions") or []
        if isinstance(ap, dict) and isinstance(ap.get("position"), dict) and _f(ap["position"].get("szi")) != 0.0
    ]
    # Pages overlap at their boundary millisecond: de-duplicate on the trade id, and skip fills
    # already counted at the previous watermark.
    new_fills: dict[str, dict[str, Any]] = {}
    for fl in fills:
        tid = str(fl.get("tid") if fl.get("tid") is not None else f"{fl.get('time')}:{fl.get('oid')}:{fl.get('sz')}")
        t = int(_f(fl.get("time")))
        if t < watermark or (t == watermark and tid in seen_at_watermark):
            continue
        new_fills[tid] = fl
    prev_coins = prev.get("summaries") if isinstance(prev.get("summaries"), dict) else None
    coins = summarize_fills(list(new_fills.values()), prev_coins)
    if new_fills:
        new_watermark = max(int(_f(f.get("time"))) for f in new_fills.values())
        tids_at_wm = {k for k, f in new_fills.items() if int(_f(f.get("time"))) == new_watermark}
        if new_watermark == watermark:
            tids_at_wm |= seen_at_watermark
    else:
        new_watermark, tids_at_wm = watermark, seen_at_watermark
    fills_count = sum(int(r["fills_count"]) for r in coins.values())
    fees = sum(float(r["fees_usd"]) for r in coins.values())

    prev_pnl = _f(prev.get("pnl_usd"), pnl) if prev else pnl
    peak = max(_f(prev.get("peak_pnl_usd"), pnl) if prev else pnl, pnl)
    base = max(flows, 1.0)
    dd_pct = max(0.0, (peak - pnl) / base * 100.0)
    halted, halt_reason = read_latch_for_update(out_dir / LEDGER_FILE, now_ms=now_ms)
    if not halted and flows > 0.0 and dd_pct >= float(max_drawdown_pct):
        halted = True
        halt_reason = f"drawdown {dd_pct:.2f}% >= {float(max_drawdown_pct):.2f}% of net flows"

    doc = {
        "mode": "testnet_live",
        "sleeve_id": MM_SLEEVE_ID,
        "inception_ms": int(prev.get("inception_ms") or now_ms),
        "observed_at_ms": int(now_ms),
        "observed_at_utc": datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "equity_usd": round(equity, 6),
        "net_flows_usd": round(flows, 6),
        "pnl_usd": round(pnl, 6),
        "return_pct": round(pnl / base * 100.0, 6) if flows > 0.0 else 0.0,
        "peak_pnl_usd": round(peak, 6),
        "drawdown_pct": round(dd_pct, 6),
        "max_drawdown_pct": float(max_drawdown_pct),
        "halted": halted,
        "halt_reason": halt_reason,
        "fills_count": fills_count,
        "fees_usd": round(fees, 6),
        "fills_watermark_ms": int(new_watermark),
        "fills_watermark_tids": sorted(tids_at_wm),
        "open_positions_count": len(open_positions),
        "summaries": coins,
    }
    _atomic_write_json(out_dir / LEDGER_FILE, doc)
    _append_tick(
        out_dir,
        {
            "tick_ms": int(now_ms),
            "observed_at_utc": doc["observed_at_utc"],
            "equity_usd": doc["equity_usd"],
            "net_flows_usd": doc["net_flows_usd"],
            "pnl_usd": doc["pnl_usd"],
            "tick_pnl_usd": round(pnl - prev_pnl, 6),
            "fills_count": fills_count,
            "fees_usd": doc["fees_usd"],
            "drawdown_pct": doc["drawdown_pct"],
            "halted": halted,
        },
    )
    return doc
