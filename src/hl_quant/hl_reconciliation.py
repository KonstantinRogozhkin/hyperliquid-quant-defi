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
import time
from typing import Any

import httpx

TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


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


def _latest_live_executor_known_coins(data_root: Path) -> set[str] | None:
    """Return coins owned by live executor/MM audit ledgers, or None if no live audit exists."""
    audit_path = data_root / "hl_testnet_audit.jsonl"
    if not audit_path.is_file():
        return None
    live_records: list[dict[str, Any]] = []
    try:
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            rec = json.loads(line_s)
            if isinstance(rec, dict) and str(rec.get("mode") or "") == "testnet_live":
                live_records.append(rec)
    except Exception:
        return None
    if not live_records:
        return None
    latest_live = live_records[-1]
    known: set[str] = set()
    # 1. Any coin submitted by any historical live executor cycle remains executor-known until closed.
    for rec in live_records:
        for od in rec.get("orders") or []:
            if isinstance(od, dict) and od.get("coin"):
                known.add(str(od["coin"]))
        for c, w in (rec.get("target_weights") or {}).items():
            if abs(_f(w)) > 1e-9:
                known.add(str(c))
    # 2. Held inventory persisted by execute_rebalance_cycle (excluding flagged unquoted orphans,
    #    where orphan_positions is persisted as a {coin: sz} dict or list).
    raw_orph = latest_live.get("orphan_positions")
    latest_orphans: set[str] = set()
    if isinstance(raw_orph, dict):
        latest_orphans = {str(k) for k, v in raw_orph.items() if k and abs(_f(v)) > 1e-12}
    elif isinstance(raw_orph, list):
        for op in raw_orph:
            if isinstance(op, dict) and op.get("coin"):
                latest_orphans.add(str(op["coin"]))
            elif isinstance(op, str) and op:
                latest_orphans.add(op)
    has_targets_field = "target_weights" in latest_live
    for c, sz in (latest_live.get("positions_sz") or {}).items():
        c_str = str(c)
        if abs(_f(sz)) > 1e-12 and c_str not in latest_orphans and not has_targets_field:
            known.add(c_str)
    for c in latest_live.get("foreign_coins") or []:
        if c:
            known.add(str(c))
    mm_audit = data_root / "hl_mm_testnet" / "mm_audit.jsonl"
    if mm_audit.is_file():
        try:
            for line in mm_audit.read_text(encoding="utf-8").splitlines()[-200:]:
                if line.strip():
                    mrec = json.loads(line)
                    if isinstance(mrec, dict) and mrec.get("coin"):
                        known.add(str(mrec["coin"]))
        except Exception:
            pass
    return known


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
    if clearinghouse_state is None:
        if not account_address:
            raise ValueError("account_address is required when clearinghouse_state is not provided")
        from hl_quant import hl_testnet_executor as ex

        own_client = client is None
        http_client = client or httpx.Client(timeout=20.0)
        try:
            acct = ex.fetch_testnet_account(http_client, account_address)
            ex_pos = {str(k): float(v) for k, v in acct.position_notional_usd.items()}
            ex_eq = float(acct.equity_usd)
            for c_k, sz_v in acct.positions_sz.items():
                if abs(float(sz_v)) > 1e-12 and c_k in acct.position_notional_usd:
                    ex_marks[str(c_k)] = abs(float(acct.position_notional_usd[c_k])) / abs(float(sz_v))
        finally:
            if own_client:
                http_client.close()
    else:
        ex_pos, ex_eq, ex_marks = _extract_exchange_state_with_marks(clearinghouse_state)

    caller_supplied_local = local_positions is not None
    if local_positions is None or local_equity_usd is None:
        risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        raw_loc_eq = _f(risk.get("equity_usd"))
        eq_mtm_adj = 0.0
        loc_p: dict[str, float] = {}
        per_coin = risk.get("per_coin")
        rows_iter: list[tuple[str, dict[str, Any]]] = []
        if isinstance(per_coin, list):
            rows_iter = [(str(r["coin"]), r) for r in per_coin if isinstance(r, dict) and r.get("coin")]
        elif isinstance(per_coin, dict):
            rows_iter = [(str(c), r) for c, r in per_coin.items() if isinstance(r, dict)]
        for c_name, row in rows_iter:
            has_szi = row.get("szi") is not None
            szi_loc = _f(row.get("szi"))
            mark_loc = _f(row.get("mark_px"))
            if has_szi and c_name in ex_marks and ex_marks[c_name] > 0.0:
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
            local_equity_usd = raw_loc_eq + eq_mtm_adj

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
    report["observed_at_ms"] = ts_ms
    report["observed_at_utc"] = obs_utc
    _write_json_atomic(data_root / "hl_reconciliation" / "latest.json", report)
    return report
