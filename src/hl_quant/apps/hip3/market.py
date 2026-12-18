"""Realized per-leg funding settlements (``fundingHistory``) for open pairs."""

from __future__ import annotations

from typing import Any

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import persistence_clock as pc


def settled_funding_by_position(
    client: Any,
    positions: dict[str, dict[str, Any]],
    symbols_of: Any,
    prev_ms: int,
    ts_ms: int,
    *,
    cap_hours: float | None = None,
    info_url: str = hip3.HL_INFO_URL,
) -> dict[Any, float]:
    """Realized ``fundingHistory`` rate sums per ``(start, symbol)`` and ``symbol``.

    ``symbols_of(pos)`` yields the HL symbols to fetch for a position. Symbols missing from the
    result (no history / unsupported) fall back to the snapshot rate in the caller.
    """
    if client is None or prev_ms <= 0 or not positions:
        return {}
    from hl_quant.hl_spot_perp_arb import fetch_settled_funding_sum

    by_start: dict[int, set[str]] = {}
    for pos in positions.values():
        start = pc.position_accrual_start_ms(pos, prev_ms)
        if cap_hours is not None and cap_hours > 0:
            # Same window as the snapshot-rate fallback used for the other leg (dt_cap_h), so equal
            # legs keep cancelling after a long gap.
            start = max(start, ts_ms - int(cap_hours * 3_600_000))
        if start > 0 and (ts_ms // 3_600_000) - (start // 3_600_000) > 0:
            by_start.setdefault(start, set()).update(str(s) for s in symbols_of(pos) if s)
    out: dict[Any, float] = {}
    for start, syms in by_start.items():
        try:
            fetched = fetch_settled_funding_sum(
                client, sorted(syms), start + 1, ts_ms, info_url=info_url, max_window_hours=cap_hours
            )
            for sym, val in fetched.items():
                out[sym] = val
                out[(start, sym)] = val
        except Exception:  # noqa: BLE001 - fall back to snapshot-rate accrual
            continue
    return out
