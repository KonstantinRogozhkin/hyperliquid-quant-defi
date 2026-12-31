"""Architecture v2.1/v2.2 compact summaries read strictly from worker-exported atomic JSON files."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.order_ledger_files import ORDER_LEDGER_SUMMARY, SHADOW_LEDGER_SUMMARY
from hl_quant.telemetry.core import _int_opt, _num, _read_optional_json


V2_ARCHITECTURE_ARTIFACT_PATHS: dict[str, str] = {
    "order_ledger": ORDER_LEDGER_SUMMARY,
    "market_data_bus": "hl_market_data_bus/snapshot.json",
    "low_latency_runner": "hl_low_latency_runner/state.json",
}
# Production runs the market-data daemon with --snapshot-dir hl_live_marks; the shared bus path stays empty there.
LIVE_MARKS_SNAPSHOT_PATH = "hl_live_marks/snapshot.json"


def _snapshot_ts_ms(doc: dict[str, Any]) -> int | None:
    ts_ms = _int_opt(doc.get("ts_ms"))
    return ts_ms if ts_ms is not None else _int_opt(doc.get("observed_at_ms"))


def read_v2_architecture_summary(
    data_root: Path | str,
    *,
    json_reader: Callable[[Path], dict[str, Any] | None] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Read compact Architecture v2.1/v2.2 summaries strictly from worker-exported atomic JSON files.

    Never imports or opens SQLite files so ``backend`` remains strictly safe on ``/app/data:ro``.
    """
    root = Path(data_root)
    reader = json_reader or _read_optional_json
    now = now_utc or datetime.now(tz=timezone.utc)

    # 1. OrderLedger atomic JSON summary (never open .sqlite3!): the executor and the daemon write one ledger,
    # each to its own file. The later export knows more of it.
    ledger_docs = [reader(root / rel) for rel in (ORDER_LEDGER_SUMMARY, SHADOW_LEDGER_SUMMARY)]
    ledger_doc = max((d for d in ledger_docs if isinstance(d, dict)), key=lambda d: _snapshot_ts_ms(d) or 0, default=None)
    if isinstance(ledger_doc, dict):
        open_orders_cnt = _int_opt(ledger_doc.get("open_orders_count"))
        if open_orders_cnt is None:
            raw_oo = ledger_doc.get("open_orders")
            open_orders_cnt = len(raw_oo) if isinstance(raw_oo, list) else 0
        net_pos_cnt = _int_opt(ledger_doc.get("net_positions_count"))
        if net_pos_cnt is None:
            raw_np = ledger_doc.get("net_positions")
            net_pos_cnt = len(raw_np) if isinstance(raw_np, dict) else 0
        last_rec = ledger_doc.get("last_reconciliation")
        if isinstance(last_rec, dict):
            raw_ok = last_rec.get("ok")
            last_recon_ok: bool | None = bool(raw_ok) if isinstance(raw_ok, bool) else None
            raw_breaches = last_rec.get("breaches")
            if isinstance(raw_breaches, list):
                breaches_cnt = len(raw_breaches)
            else:
                breaches_cnt = _int_opt(last_rec.get("breaches_count")) or 0
        else:
            raw_ok = ledger_doc.get("last_reconciliation_ok")
            last_recon_ok = bool(raw_ok) if isinstance(raw_ok, bool) else None
            breaches_cnt = _int_opt(ledger_doc.get("last_reconciliation_breaches_count")) or 0
        order_ledger_summary: dict[str, Any] = {
            "present": True,
            "observed_at_ms": _int_opt(ledger_doc.get("observed_at_ms")),
            "total_events": _int_opt(ledger_doc.get("total_events")) or 0,
            "open_orders_count": open_orders_cnt,
            "net_positions_count": net_pos_cnt,
            "last_reconciliation_ok": last_recon_ok,
            "last_reconciliation_breaches_count": breaches_cnt,
        }
    else:
        order_ledger_summary = {
            "present": False,
            "observed_at_ms": None,
            "total_events": 0,
            "open_orders_count": 0,
            "net_positions_count": 0,
            "last_reconciliation_ok": None,
            "last_reconciliation_breaches_count": 0,
        }

    # 2. MarketDataBus snapshot (compact summary only; never dump raw trade arrays or books): the freshest
    # of the daemon's two possible stores.
    md_docs = [reader(root / rel) for rel in (LIVE_MARKS_SNAPSHOT_PATH, V2_ARCHITECTURE_ARTIFACT_PATHS["market_data_bus"])]
    md_doc = max((d for d in md_docs if isinstance(d, dict)), key=lambda d: _snapshot_ts_ms(d) or 0, default=None)
    if isinstance(md_doc, dict):
        coins_cnt = _int_opt(md_doc.get("coins_count"))
        if coins_cnt is None:
            coins_set: set[str] = set()
            for map_key in ("books_by_coin", "bbo_by_coin", "oracle_by_coin"):
                m = md_doc.get(map_key)
                if isinstance(m, dict):
                    coins_set.update(str(k) for k in m.keys())
            coins_cnt = len(coins_set)
        raw_stale = md_doc.get("stale_coins")
        stale_list = [str(c) for c in raw_stale if c is not None] if isinstance(raw_stale, list) else []
        stale_cnt = _int_opt(md_doc.get("stale_coins_count"))
        if stale_cnt is None:
            stale_cnt = len(stale_list)
        market_data_summary: dict[str, Any] = {
            "present": True,
            "seq": _int_opt(md_doc.get("seq")) or 0,
            "ts_ms": _snapshot_ts_ms(md_doc),
            "ws_connected": bool(md_doc.get("ws_connected", False)),
            "reconnect_count": _int_opt(md_doc.get("reconnect_count")) or 0,
            "dropped_messages": _int_opt(md_doc.get("dropped_messages")) or 0,
            "coins_count": coins_cnt,
            "stale_coins_count": stale_cnt,
            "stale_coins": stale_list,
        }
    else:
        market_data_summary = {
            "present": False,
            "seq": 0,
            "ts_ms": None,
            "ws_connected": False,
            "reconnect_count": 0,
            "dropped_messages": 0,
            "coins_count": 0,
            "stale_coins_count": 0,
            "stale_coins": [],
        }

    # 3. LowLatencyExecutionRunner state
    ll_doc = reader(root / V2_ARCHITECTURE_ARTIFACT_PATHS["low_latency_runner"])
    if isinstance(ll_doc, dict):
        tick_doc = (
            ll_doc["last_tick"]
            if isinstance(ll_doc.get("last_tick"), dict)
            else dict_or_empty(ll_doc.get("last_report"))
        )
        ll_obs_ms = _int_opt(ll_doc.get("observed_at_ms"))
        if ll_obs_ms is None:
            ll_obs_ms = _int_opt(ll_doc.get("ts_ms"))
        if ll_obs_ms is None:
            ll_obs_ms = _int_opt(tick_doc.get("ts_ms"))
        halted = bool(ll_doc["halted"]) if "halted" in ll_doc else bool(tick_doc.get("halted", False))
        raw_halt_reason = ll_doc.get("halt_reason")
        if raw_halt_reason is None:
            raw_halt_reason = tick_doc.get("halt_reason")
        halt_reason = str(raw_halt_reason) if raw_halt_reason is not None else None
        raw_status = ll_doc.get("status")
        status_str = str(raw_status) if raw_status is not None else ("halted" if halted else "ok")
        mm_ref = _int_opt(ll_doc.get("mm_quotes_refreshed"))
        if mm_ref is None:
            mm_ref = _int_opt(tick_doc.get("mm_quotes_refreshed")) or 0
        stale_canc = _int_opt(ll_doc.get("stale_quotes_cancelled"))
        if stale_canc is None:
            stale_canc = _int_opt(tick_doc.get("stale_quotes_cancelled")) or 0
        cyc_lat = _num(ll_doc.get("cycle_latency_us"))
        if cyc_lat is None:
            cyc_lat = _num(tick_doc.get("cycle_latency_us"))
        aq_cnt = _int_opt(ll_doc.get("active_quotes_count"))
        if aq_cnt is None:
            raw_aq = ll_doc.get("active_quotes")
            aq_cnt = len(raw_aq) if isinstance(raw_aq, (dict, list)) else 0
        low_latency_summary: dict[str, Any] = {
            "present": True,
            "observed_at_ms": ll_obs_ms,
            "status": status_str,
            "halted": halted,
            "halt_reason": halt_reason,
            "mm_quotes_refreshed": mm_ref,
            "stale_quotes_cancelled": stale_canc,
            "cycle_latency_us": cyc_lat,
            "active_quotes_count": aq_cnt,
        }
    else:
        low_latency_summary = {
            "present": False,
            "observed_at_ms": None,
            "status": None,
            "halted": False,
            "halt_reason": None,
            "mm_quotes_refreshed": 0,
            "stale_quotes_cancelled": 0,
            "cycle_latency_us": None,
            "active_quotes_count": 0,
        }

    return {
        "observed_at_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "order_ledger": order_ledger_summary,
        "market_data_bus": market_data_summary,
        "low_latency_runner": low_latency_summary,
    }
