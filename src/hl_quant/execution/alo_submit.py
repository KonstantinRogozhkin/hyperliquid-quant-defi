"""Send a batch of post-only orders, with one passive retry of those the book has moved through.

Moved out of ``hl_testnet_executor``, which re-exports it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from hl_quant.execution.order_replies import (
    _bbo_from_post_only_rejection,
    _is_post_only_cross_rejection,
    _unknown_status_record,
)
from hl_quant.risk.precision import _size_within_cap, _step_order_passive_one_tick
from hl_quant.risk.violations import AssetSpec, PlannedOrder, RiskLimits


def _submit_alo_orders(
    adapter: Any,
    orders: list[PlannedOrder],
    *,
    meta: dict[str, AssetSpec] | None = None,
    limits: RiskLimits | None = None,
    retry_post_only_cross: bool = True,
) -> list[dict[str, Any]]:
    """Submit pure ALO batch via ``place_bulk_alo_orders`` when available, with one pure-ALO retry on post-only crosses.

    The retry steps one tick away. When that would still cross the book the exchange named in the rejection (a
    faster move), it joins the own side of that book instead.

    With ``limits``, a repriced entry stays within ``max_child_usd``, and one whose price left the entry band
    (``max_entry_oracle_dev_pct``) is not repeated: the quote it was approved on is gone, the next cycle plans anew.
    """
    if not orders:
        return []

    def _submit_once(batch: list[PlannedOrder]) -> list[dict[str, Any]]:
        if hasattr(adapter, "place_bulk_alo_orders"):
            try:
                resps = adapter.place_bulk_alo_orders(batch)
                if isinstance(resps, list) and len(resps) == len(batch):
                    return resps
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                return [_unknown_status_record(o, err_str) for o in batch]
        out_single: list[dict[str, Any]] = []
        for o in batch:
            try:
                out_single.append(adapter.place_alo_order(o))
            except Exception as exc:
                out_single.append(_unknown_status_record(o, f"{type(exc).__name__}: {exc}"))
        return out_single

    resps = _submit_once(orders)
    if retry_post_only_cross and len(resps) == len(orders):
        retry_indices: list[int] = []
        retry_batch: list[PlannedOrder] = []
        for idx, (ord_i, resp_i) in enumerate(zip(orders, resps, strict=True)):
            if isinstance(resp_i, dict) and _is_post_only_cross_rejection(resp_i):
                stepped = _step_order_passive_one_tick(ord_i, (meta or {}).get(ord_i.coin))
                if stepped is not None:
                    bid, ask = _bbo_from_post_only_rejection(resp_i) or (0.0, 0.0)
                    if 0.0 < bid < ask and (stepped.limit_px >= ask if ord_i.side == "buy" else stepped.limit_px <= bid):
                        touch = bid if ord_i.side == "buy" else ask
                        stepped = replace(stepped, limit_px=touch, notional_usd=round(ord_i.sz * touch, 2))
                    if limits is not None and not ord_i.reduce_only:
                        band_pct = float(limits.max_entry_oracle_dev_pct)
                        if band_pct > 0.0 and abs(stepped.limit_px / ord_i.limit_px - 1.0) * 100.0 > band_pct:
                            continue
                        spec_i = (meta or {}).get(ord_i.coin)
                        sz_i = _size_within_cap(
                            stepped.sz, stepped.limit_px, float(limits.max_child_usd), spec_i.sz_decimals if spec_i else 2
                        )
                        if sz_i <= 0.0:
                            continue
                        stepped = replace(stepped, sz=sz_i, notional_usd=round(sz_i * stepped.limit_px, 2))
                    retry_indices.append(idx)
                    retry_batch.append(stepped)
        if retry_batch:
            retry_resps = _submit_once(retry_batch)
            for idx, r_new in zip(retry_indices, retry_resps, strict=False):
                resps[idx] = r_new
    return resps
