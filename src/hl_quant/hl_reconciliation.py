"""Live Exchange Reconciliation Monitor (Local Ledger vs Hyperliquid Testnet Clearinghouse).

Compares local executor/risk-probe position & equity state against live exchange
``clearinghouseState`` and flags position or equity drift above configurable thresholds.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import httpx

from hl_quant.common import make_client, read_json_safe, write_json_atomic

TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def reconcile_ledger_vs_exchange(
    local_positions: dict[str, float],
    local_equity_usd: float,
    exchange_positions: dict[str, float],
    exchange_equity_usd: float,
    *,
    max_pos_drift_usd: float = 25.0,
    max_eq_drift_pct: float = 1.0,
) -> dict[str, Any]:
    """Compare signed coin notional positions ($) and equity ($) between local ledger and exchange."""
    all_coins = sorted(set(local_positions) | set(exchange_positions))
    coin_drifts: list[dict[str, Any]] = []
    total_pos_drift_usd = 0.0
    breaches: list[str] = []

    for coin in all_coins:
        loc_v = _f(local_positions.get(coin))
        ex_v = _f(exchange_positions.get(coin))
        drift = abs(ex_v - loc_v)
        total_pos_drift_usd += drift
        coin_drifts.append(
            {
                "coin": coin,
                "local_notional_usd": round(loc_v, 2),
                "exchange_notional_usd": round(ex_v, 2),
                "drift_usd": round(drift, 2),
            }
        )
        if drift > max_pos_drift_usd:
            breaches.append(f"pos_drift:{coin}=${drift:.2f}>${max_pos_drift_usd:.2f}")

    eq_base = max(abs(exchange_equity_usd), abs(local_equity_usd), 1.0)
    equity_drift_usd = abs(exchange_equity_usd - local_equity_usd)
    equity_drift_pct = (
        (equity_drift_usd / eq_base) * 100.0
        if (abs(exchange_equity_usd) > 1e-9 or abs(local_equity_usd) > 1e-9)
        else 0.0
    )
    if exchange_equity_usd < 0.0:
        breaches.append(f"negative_exchange_equity:${exchange_equity_usd:.2f}")
    if equity_drift_pct > max_eq_drift_pct:
        breaches.append(f"equity_drift:{equity_drift_pct:.2f}%>{max_eq_drift_pct:.2f}%")

    return {
        "ok": len(breaches) == 0,
        "breaches": breaches,
        "total_pos_drift_usd": round(total_pos_drift_usd, 2),
        "local_equity_usd": round(local_equity_usd, 2),
        "exchange_equity_usd": round(exchange_equity_usd, 2),
        "equity_drift_usd": round(equity_drift_usd, 2),
        "equity_drift_pct": round(equity_drift_pct, 3),
        "coin_drifts": coin_drifts,
    }


def _extract_exchange_state_with_marks(ch: dict[str, Any]) -> tuple[dict[str, float], float, dict[str, float]]:
    ms = ch.get("marginSummary") or ch.get("crossMarginSummary") or {}
    eq = _f(ms.get("accountValue"))
    pos_map: dict[str, float] = {}
    mark_map: dict[str, float] = {}
    for ap in ch.get("assetPositions") or []:
        p = (ap.get("position") if isinstance(ap, dict) else None) or {}
        coin = str(p.get("coin") or "").strip()
        if not coin:
            continue
        szi = _f(p.get("szi"))
        pval = _f(p.get("positionValue"))
        epx = _f(p.get("entryPx"))
        signed_ntl = math.copysign(abs(pval) if pval != 0.0 else abs(szi * epx), szi) if szi != 0.0 else 0.0
        if abs(szi) > 1e-12:
            m_px = (abs(pval) / abs(szi)) if abs(pval) > 0.0 else abs(epx)
            if m_px > 0.0:
                mark_map[coin] = m_px
        if abs(signed_ntl) >= 0.01:
            pos_map[coin] = signed_ntl
    return pos_map, eq, mark_map


def _extract_exchange_state(ch: dict[str, Any]) -> tuple[dict[str, float], float]:
    pos_map, eq, _ = _extract_exchange_state_with_marks(ch)
    return pos_map, eq


def _extract_orphan_coins(rec: dict[str, Any]) -> set[str]:
    raw_orph = rec.get("orphan_positions")
    out: set[str] = set()
    if isinstance(raw_orph, dict):
        out = {str(k) for k, v in raw_orph.items() if k and abs(_f(v)) > 1e-12}
    elif isinstance(raw_orph, list):
        for op in raw_orph:
            if isinstance(op, dict) and op.get("coin"):
                out.add(str(op["coin"]))
            elif isinstance(op, str) and op:
                out.add(op)
    return out


def _extract_order_record_coins(od: Any) -> set[str]:
    out: set[str] = set()
    if not isinstance(od, dict):
        return out
    if od.get("coin"):
        out.add(str(od["coin"]))
    nested = od.get("order")
    if isinstance(nested, dict) and nested.get("coin"):
        out.add(str(nested["coin"]))
    reqs = od.get("requests")
    if isinstance(reqs, list):
        for req in reqs:
            if isinstance(req, dict):
                if req.get("coin"):
                    out.add(str(req["coin"]))
                req_ord = req.get("order")
                if isinstance(req_ord, dict) and req_ord.get("coin"):
                    out.add(str(req_ord["coin"]))
    return out


def _is_live_audit_record(rec: dict[str, Any]) -> bool:
    top_mode = str(rec.get("mode") or "").strip()
    if top_mode == "testnet_live":
        return True
    if top_mode == "dry_run":
        return False
    # Legacy executor audit rows omitted top-level ``mode`` and tagged ``mode == 'testnet_live'`` per order/leverage item.
    for od in rec.get("orders") or []:
        if isinstance(od, dict) and str(od.get("mode") or "") == "testnet_live":
            return True
    for lu in rec.get("leverage_updates") or []:
        if isinstance(lu, dict) and str(lu.get("mode") or "") == "testnet_live":
            return True
    return False


def _read_order_ledger_known_coins(data_root: Path) -> set[str]:
    from hl_quant.order_ledger import OrderLedger, default_order_ledger_path

    ledger_path = default_order_ledger_path(data_root)
    if not ledger_path.is_file():
        return set()
    try:
        with OrderLedger(ledger_path, read_only=True) as ledger:
            return ledger.get_known_coins()
    except (sqlite3.Error, OSError):
        return set()


def _latest_live_executor_known_coins(data_root: Path) -> set[str] | None:
    """Return coins owned by live executor/MM audit ledgers, or None if no live audit exists."""
    ledger_coins = _read_order_ledger_known_coins(data_root)
    audit_path = data_root / "hl_testnet_audit.jsonl"
    if not audit_path.is_file():
        return set(ledger_coins) if ledger_coins else None
    live_records: list[dict[str, Any]] = []
    try:
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            rec = json.loads(line_s)
            if isinstance(rec, dict) and _is_live_audit_record(rec):
                live_records.append(rec)
    except Exception:
        return set(ledger_coins) if ledger_coins else None
    if not live_records:
        return set(ledger_coins) if ledger_coins else None
    latest_live = live_records[-1]
    known: set[str] = set()
    # 1. Any coin submitted or targeted by any historical live executor cycle remains executor-known.
    #    Handles both DryRunAdapter (top-level ``coin``) and HyperliquidTestnetSDKAdapter (nested ``order.coin``),
    #    legacy top_mode=None live rows, and ``surveillance_meta.pre_trade_bbo``.
    for rec in live_records:
        for od in rec.get("orders") or []:
            if isinstance(od, dict) and str(od.get("mode") or "") != "dry_run":
                known.update(_extract_order_record_coins(od))
        for lu in rec.get("leverage_updates") or []:
            if isinstance(lu, dict) and str(lu.get("mode") or "") != "dry_run" and lu.get("coin"):
                known.add(str(lu["coin"]))
        for c, w in (rec.get("target_weights") or {}).items():
            if abs(_f(w)) > 1e-9:
                known.add(str(c))
        for c in rec.get("foreign_coins") or []:
            if c:
                known.add(str(c))
        if "target_weights" not in rec and "positions_sz" not in rec:
            rec_orphs = _extract_orphan_coins(rec)
            surv_meta = rec.get("surveillance_meta")
            pre_bbo = surv_meta.get("pre_trade_bbo") if isinstance(surv_meta, dict) else None
            if isinstance(pre_bbo, dict):
                for c_bbo in pre_bbo:
                    c_str = str(c_bbo)
                    if c_str and c_str not in rec_orphs:
                        known.add(c_str)
    # 2. Held inventory persisted by execute_rebalance_cycle when target_weights is omitted.
    latest_orphans = _extract_orphan_coins(latest_live)
    has_targets_field = "target_weights" in latest_live
    for c, sz in (latest_live.get("positions_sz") or {}).items():
        c_str = str(c)
        if abs(_f(sz)) > 1e-12 and c_str not in latest_orphans and not has_targets_field:
            known.add(c_str)
    # 3. Active signal-source targets (XS composite core / stat_arb / metamodel) and MM coins.
    try:
        from hl_quant import hl_testnet_executor as ex

        mm_state = data_root / "hl_metamodel" / "state.json"
        sa_state = data_root / "hl_stat_arb_paper" / "state.json"
        sp_state = data_root / "hl_spot_perp_paper" / "state.json"
        xs_fshock_state = data_root / "hl_xs_funding_shock_paper" / "state.json"
        xs_fvr_state = data_root / "hl_xs_funding_vr_paper" / "state.json"
        micro_state = data_root / "hl_micro_alpha_paper" / "state.json"
        xs_meta_state = data_root / "hl_xs_meta_combiner" / "state.json"
        if any(
            p.is_file()
            for p in (mm_state, sa_state, sp_state, xs_fshock_state, xs_fvr_state, micro_state, xs_meta_state)
        ):
            active_targets = ex.resolve_executor_target_weights(
                mm_state,
                None,
                stat_arb_state_json=sa_state,
                spot_perp_state_json=sp_state,
                xs_funding_shock_state_json=xs_fshock_state,
                xs_funding_vr_state_json=xs_fvr_state,
                micro_alpha_state_json=micro_state,
                xs_meta_combiner_state_json=xs_meta_state,
            )
            for c_t, w_t in (active_targets or {}).items():
                if abs(_f(w_t)) > 1e-9 and str(c_t) not in latest_orphans:
                    known.add(str(c_t))
    except Exception:
        pass
    for raw_mm_c in os.environ.get("HL_MM_COINS", "").split(","):
        if raw_mm_c.strip():
            known.add(raw_mm_c.strip())
    mm_audit = data_root / "hl_mm_testnet" / "mm_audit.jsonl"
    if mm_audit.is_file():
        try:
            for line in mm_audit.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    mrec = json.loads(line)
                    if isinstance(mrec, dict) and str(mrec.get("mode") or "") != "dry_run":
                        known.update(_extract_order_record_coins(mrec))
        except Exception:
            pass
    if ledger_coins:
        known.update(ledger_coins)
    return known


def _external_flow_since_snapshot(
    client: httpx.Client,
    *,
    data_root: Path,
    account_address: str,
) -> tuple[float, str]:
    """Net external USDC flow on the exchange ledger after the risk-probe equity snapshot.

    Returns ``(flow_usd, status)``; status is ``applied``, ``no_snapshot`` or ``ledger_unavailable``
    (flow 0: without the ledger the comparison stays unadjusted, as before).
    """
    risk = read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {}
    snap_ms = int(_f(risk.get("observed_at_ms")))
    if snap_ms <= 0:
        return 0.0, "no_snapshot"
    from hl_quant import hl_post_trade_attribution as pta

    try:
        rows = pta.fetch_all_user_ledger_updates(client, account_address, start_time_ms=snap_ms + 1)
    except Exception:  # noqa: BLE001 - read-only monitor: fall back to the unadjusted comparison
        return 0.0, "ledger_unavailable"
    rows = [r for r in rows if isinstance(r, dict) and int(_f(r.get("time"))) > snap_ms]
    flow = pta.net_external_usdc_flow_usd(rows, account_address)
    return (float(flow) if flow is not None else 0.0), "applied"


def _own_fills_since_snapshot(data_root: Path, fills: list[dict[str, Any]] | None) -> dict[str, list[tuple[float, float, float]]]:
    """``{coin: [(signed_sz, px, fee_usd)]}`` of our own fills after the risk-probe snapshot.

    The snapshot is about 7 minutes older than the exchange state it is compared with, so an ordinary fill of
    a resting ALO order looks like a ledger drift and halts entries across the whole fund. Only fills of orders
    in the ``OrderLedger`` count: a manual trade or a liquidation has no such order and stays a drift.
    """
    snap = read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {}
    snap_ms = int(_f(snap.get("observed_at_ms")))
    recent = [f for f in fills or [] if isinstance(f, dict) and int(_f(f.get("time"))) > snap_ms]
    if snap_ms <= 0 or not recent:
        return {}
    from hl_quant.order_ledger import OrderLedger, default_order_ledger_path

    ledger_path = default_order_ledger_path(data_root)
    if not ledger_path.is_file():
        return {}
    out: dict[str, list[tuple[float, float, float]]] = {}
    try:
        with OrderLedger(ledger_path, read_only=True) as ledger:
            for fill in recent:
                sz, px = _f(fill.get("sz")), _f(fill.get("px"))
                oid = int(_f(fill.get("oid"))) or None
                if sz > 0.0 and px > 0.0 and ledger.tracks_order(cloid=fill.get("cloid"), oid=oid):
                    signed = sz if str(fill.get("side") or "").upper() in {"B", "BUY"} else -sz
                    out.setdefault(str(fill.get("coin") or ""), []).append((signed, px, _f(fill.get("fee"))))
    except (sqlite3.Error, OSError):
        return {}
    return out


def run_reconciliation_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    account_address: str = "",
    now_ms: int | None = None,
    clearinghouse_state: dict[str, Any] | None = None,
    local_positions: dict[str, float] | None = None,
    local_equity_usd: float | None = None,
    max_pos_drift_usd: float = 25.0,
    max_eq_drift_pct: float = 1.0,
    info_url: str = TESTNET_INFO_URL,
) -> dict[str, Any]:
    """Run one reconciliation check and persist ``data_root / hl_reconciliation / latest.json``."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    _ = info_url

    ex_marks: dict[str, float] = {}
    flow_adj_usd = 0.0
    flow_adj_status = "not_applied"
    own_fills: dict[str, list[tuple[float, float, float]]] = {}
    if clearinghouse_state is None:
        if not account_address:
            raise ValueError("account_address is required when clearinghouse_state is not provided")
        from hl_quant import hl_testnet_executor as ex

        own_client = client is None
        http_client = client or make_client(timeout=20.0, retries=2)
        try:
            acct = ex.fetch_testnet_account(http_client, account_address)
            ex_pos = {str(k): float(v) for k, v in acct.position_notional_usd.items()}
            ex_eq = float(acct.equity_usd)
            for c_k, sz_v in acct.positions_sz.items():
                if abs(float(sz_v)) > 1e-12 and c_k in acct.position_notional_usd:
                    ex_marks[str(c_k)] = abs(float(acct.position_notional_usd[c_k])) / abs(float(sz_v))
            own_fills = _own_fills_since_snapshot(data_root, acct.recent_fills)
            if local_equity_usd is None:
                flow_adj_usd, flow_adj_status = _external_flow_since_snapshot(
                    http_client, data_root=data_root, account_address=account_address
                )
        finally:
            if own_client:
                http_client.close()
    else:
        ex_pos, ex_eq, ex_marks = _extract_exchange_state_with_marks(clearinghouse_state)

    caller_supplied_local = local_positions is not None
    if local_positions is None or local_equity_usd is None:
        risk = read_json_safe(data_root / "hl_testnet_risk" / "latest.json") or {}
        raw_loc_eq = _f(risk.get("equity_usd"))
        eq_mtm_adj = 0.0
        loc_p: dict[str, float] = {}
        per_coin = risk.get("per_coin")
        rows_iter: list[tuple[str, dict[str, Any]]] = []
        if isinstance(per_coin, list):
            rows_iter = [(str(r["coin"]), r) for r in per_coin if isinstance(r, dict) and r.get("coin")]
        elif isinstance(per_coin, dict):
            rows_iter = [(str(c), r) for c, r in per_coin.items() if isinstance(r, dict)]
        snapshot_coins = {c for c, _ in rows_iter}
        rows_iter.extend((c, {"szi": 0.0}) for c in sorted(own_fills) if c not in snapshot_coins)
        for c_name, row in rows_iter:
            has_szi = row.get("szi") is not None
            szi_loc = _f(row.get("szi"))
            mark_loc = _f(row.get("mark_px"))
            if has_szi and c_name in own_fills:
                # A position closed since the snapshot has no exchange mark left: its last fill is the price.
                mark_now = ex_marks.get(c_name) or own_fills[c_name][-1][1]
                loc_p[c_name] = (szi_loc + sum(sz for sz, _, _ in own_fills[c_name])) * mark_now
                eq_mtm_adj += sum(sz * (mark_now - px) - fee for sz, px, fee in own_fills[c_name])
                if mark_loc > 0.0:
                    eq_mtm_adj += szi_loc * (mark_now - mark_loc)
            elif has_szi and c_name in ex_marks and ex_marks[c_name] > 0.0:
                # Re-price local base quantity szi at contemporaneous exchange mark so 7-minute
                # market moves never trigger false pos_drift / equity_drift halts.
                loc_p[c_name] = szi_loc * ex_marks[c_name]
                if mark_loc > 0.0:
                    eq_mtm_adj += szi_loc * (ex_marks[c_name] - mark_loc)
            else:
                loc_p[c_name] = _f(row.get("signed_notional_usd", row.get("notional_usd")))
        if local_positions is None:
            local_positions = loc_p
        if local_equity_usd is None:
            # Deposits/withdrawals/transfers after the risk-probe snapshot moved exchange equity
            # but not the snapshot: carry them over so moving capital between own wallets is not
            # reported as an equity drift (which trips the global circuit breaker).
            local_equity_usd = raw_loc_eq + eq_mtm_adj + flow_adj_usd

    report = reconcile_ledger_vs_exchange(
        local_positions,
        float(local_equity_usd),
        ex_pos,
        ex_eq,
        max_pos_drift_usd=max_pos_drift_usd,
        max_eq_drift_pct=max_eq_drift_pct,
    )
    if not caller_supplied_local:
        known_exec_coins = _latest_live_executor_known_coins(data_root)
        if known_exec_coins is not None:
            for ex_c, ex_ntl in sorted(ex_pos.items()):
                if abs(ex_ntl) > max_pos_drift_usd and ex_c not in known_exec_coins:
                    report["breaches"].append(f"untracked_exchange_position:{ex_c}=${abs(ex_ntl):.2f}")
            report["ok"] = len(report["breaches"]) == 0
    report["local_equity_flow_adjust_usd"] = round(flow_adj_usd, 2)
    report["local_equity_flow_adjust_status"] = flow_adj_status
    report["own_fills_since_snapshot"] = sum(len(rows) for rows in own_fills.values())
    report["observed_at_ms"] = ts_ms
    report["observed_at_utc"] = obs_utc
    write_json_atomic(data_root / "hl_reconciliation" / "latest.json", report)
    return report
