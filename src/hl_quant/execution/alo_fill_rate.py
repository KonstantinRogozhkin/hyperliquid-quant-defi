"""How many passive (post-only) orders of the Testnet executor were really filled, from its audit log."""

from __future__ import annotations

from pathlib import Path

from hl_quant.common.io import dict_or_empty
from hl_quant.common.jsonl_log import iter_jsonl_reverse
from hl_quant.common.num import as_float
from hl_quant.execution.order_replies import extract_hl_order_statuses


def count_audit_alo_fills(
    audit_log_path: Path | None,
    *,
    filled_oids: set[int],
    resting_oids: set[int],
    fill_by_oid_vol: dict[int, float],
    observed_at_ms: int = 0,
    min_ts_ms: int | None = None,
    resting_grace_ms: int = 3_600_000,
) -> tuple[float, int]:
    """``(filled, attempts)`` of passive orders, without fresh still-resting ones and passive orphan-unwind cycles.

    ``filled`` is a sum of filled shares, so a half-filled order adds 0.5.

    * Orders placed within ``resting_grace_ms`` of ``observed_at_ms`` that are still resting on the
      book have not completed their execution window yet (e.g. ``:22`` attribution running 10m after
      ``:10`` rebalance) and are excluded from the denominator.
    * Passive ``orphan_unwind_only`` cycles on empty/1-sided Testnet books are excluded.
    * Rejected ALO orders carrying ``order.tif == 'Alo'`` count in the denominator as unfilled attempts.
    * Market hedges (``tif == 'Ioc'``) fill by design and say nothing about passive orders: not counted.
    * When ``order.notional_usd > 0`` is logged, partial fills receive proportional credit ``<= 1.0``.
    """
    if audit_log_path is None or not audit_log_path.is_file():
        return 0.0, 0
    oid_meta: dict[int, tuple[int, float]] = {}  # oid -> (rec_ts_ms, target_notional_usd)
    rejected_alo = 0
    for rec in iter_jsonl_reverse(audit_log_path):
        if rec.get("mode") == "dry_run":
            continue
        rec_ts = int(rec.get("ts_ms") or 0)
        if min_ts_ms is not None and 0 < rec_ts < min_ts_ms:
            continue
        if rec.get("derisk_mode") == "orphan_unwind_only":
            continue
        orphan_coins = set((rec.get("orphan_positions") or {}).keys()) if isinstance(rec.get("orphan_positions"), dict) else set()
        skipped_unquoted = {str(c) for c in (rec.get("skipped_unquoted_coins") or []) if c}
        for ord_rec in rec.get("orders") or []:
            if not isinstance(ord_rec, dict) or ord_rec.get("mode") == "dry_run":
                continue
            ord_info = dict_or_empty(ord_rec.get("order"))
            ord_coin = str(ord_info.get("coin") or "")
            if ord_coin and (ord_coin in orphan_coins or ord_coin in skipped_unquoted) and bool(ord_info.get("reduce_only")):
                continue
            target_ntl = as_float(ord_info.get("notional_usd"))
            if str(ord_info.get("tif") or "Alo").lower() != "alo":
                continue
            resp = ord_rec.get("response") or {}
            statuses, err_msg = extract_hl_order_statuses(resp)
            if err_msg is not None:
                if ord_info:
                    rejected_alo += 1
                continue
            for st in statuses:
                if not isinstance(st, dict):
                    continue
                if st.get("error"):
                    if ord_info:
                        rejected_alo += 1
                    continue
                for key in ("resting", "filled"):
                    if key in st and isinstance(st[key], dict) and "oid" in st[key]:
                        oid = int(st[key]["oid"])
                        oid_meta[oid] = (rec_ts, target_ntl)

    attempts = rejected_alo
    numer = 0.0
    for oid, (rec_ts, target_ntl) in oid_meta.items():
        is_fresh_resting = (
            oid in resting_oids
            and oid not in filled_oids
            and rec_ts > 0
            and observed_at_ms > 0
            and 0 <= (observed_at_ms - rec_ts) < resting_grace_ms
        )
        if is_fresh_resting:
            continue
        attempts += 1
        if oid in filled_oids:
            if target_ntl > 0.0 and oid in fill_by_oid_vol:
                numer += min(1.0, max(0.0, fill_by_oid_vol[oid] / target_ntl))
            else:
                numer += 1.0
    return numer, attempts
