"""Order ids and coins recorded in the JSONL audit logs of the executor and the market maker."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from hl_quant.execution.order_replies import extract_hl_order_statuses
from hl_quant.risk.precision import safe_int


def load_logged_order_coins(
    audit_log_path: Path | None,
    *,
    min_ts_ms: int | None = None,
    max_age_ms: int | None = 24 * 3_600_000,
    now_ms: int | None = None,
) -> set[str]:
    """Collect recent coin symbols recorded in a live MM JSONL audit log (skipping dry-run & stale records).

    Window: the log is read backwards (incl. rotated generations) only until a record older than
    ``cutoff - 15 min`` - the slack absorbs out-of-order ``ts_ms`` of concurrent MM writers; records
    inside the cutoff are filtered exactly as before. Without any cutoff, every retained record counts.
    """
    from hl_quant.common.jsonl_log import iter_jsonl_reverse

    coins: set[str] = set()
    if audit_log_path is None or not audit_log_path.is_file():
        return coins
    cutoff_ms: int | None = None
    if min_ts_ms is not None:
        cutoff_ms = int(min_ts_ms)
    elif max_age_ms is not None and max_age_ms > 0:
        ref_now = int(now_ms if now_ms is not None else time.time() * 1000)
        cutoff_ms = ref_now - int(max_age_ms)
    for rec in iter_jsonl_reverse(audit_log_path):
        scan_ts = safe_int(rec.get("ts_ms"))
        if cutoff_ms is not None and scan_ts is not None and scan_ts < cutoff_ms - 900_000:
            break
        if rec.get("mode") == "dry_run":
            continue
        if cutoff_ms is not None:
            rec_ts = safe_int(rec.get("ts_ms"))
            if rec_ts is None:
                if min_ts_ms is not None:
                    continue
            elif rec_ts < cutoff_ms:
                continue
        c = str(rec.get("coin") or "").strip()
        if c:
            coins.add(c)
    return coins


def load_logged_order_oids(audit_log_path: Path | None) -> set[int]:
    """Collect every order id recorded in a JSONL audit log (MM ``mm_audit.jsonl`` or executor log).

    Handles both executor records (``orders[].response`` / ``orders[].oid``) and flat MM records
    (top-level ``oid``); dry-run records are skipped because their ids are simulated.
    Window: the newest ``MM_AUDIT_LOG.scan_bytes()`` (``HL_AUDIT_OID_SCAN_MB``, 16 MiB ~ 1.5 days of
    MM events; the whole executor log) across rotated generations. A resting MM order's id is logged
    at its last placement/modify, and the DMS + exit cleanup cancel MM orders when a session ends.
    """
    from hl_quant.common.jsonl_log import MM_AUDIT_LOG, iter_jsonl_reverse

    oids: set[int] = set()
    if audit_log_path is None or not audit_log_path.is_file():
        return oids

    def _add(raw: Any) -> None:
        try:
            oid = int(raw)
        except (TypeError, ValueError):
            return
        if oid > 0:
            oids.add(oid)

    for rec in iter_jsonl_reverse(audit_log_path, max_bytes=MM_AUDIT_LOG.scan_bytes()):
        if rec.get("mode") == "dry_run":
            continue
        if rec.get("oid") is not None:
            _add(rec.get("oid"))
        for ord_rec in rec.get("orders") or []:
            if not isinstance(ord_rec, dict) or ord_rec.get("mode") == "dry_run":
                continue
            if ord_rec.get("oid") is not None:
                _add(ord_rec.get("oid"))
            statuses, err_msg = extract_hl_order_statuses(ord_rec.get("response") or {})
            if err_msg is not None:
                continue
            for st in statuses:
                if not isinstance(st, dict):
                    continue
                for key in ("resting", "filled"):
                    if isinstance(st.get(key), dict):
                        _add(st[key].get("oid"))
    return oids
