"""Entry-gate helpers shared by the carry paper sleeves: snapshot lookups and the signed spread record.

Pure entry math lives in ``hl_quant.alpha.carry.entry_gates``.
"""

from __future__ import annotations

from pathlib import Path

from hl_quant.autopilot.reserve_yield import resolve_live_reserve_benchmark_apr
from hl_quant.persistence_clock import MIN_GAP_HOURS, MS_PER_HOUR


def resolve_soft_persistence_tier0_roe_floor_pct(
    eff_idle_apr_pct: float,
    data_root: Path,
    *,
    fallback_floor_pct: float = 7.0,
) -> float:
    """Return strict Tier-0 ROE floor (%) for soft-persistence starter entries (INV-04 guard)."""
    tier0_apr = float(eff_idle_apr_pct) if eff_idle_apr_pct > 0.0 else 0.0
    if tier0_apr <= 0.0:
        tier0_apr = float(
            resolve_live_reserve_benchmark_apr(
                data_root,
                default_tier0_apr_pct=fallback_floor_pct,
            )[0]
        )
    return max(tier0_apr, float(fallback_floor_pct))


def reserve_benchmark_apr(
    *,
    benchmark_apr_pct: float,
    idle_cash_lending_apr_pct: float | None,
    data_root: Path,
) -> float:
    """The ROE-excess hurdle's reserve benchmark: the configured APR, else live max(Tier-0, HLP)."""
    return (
        float(benchmark_apr_pct)
        if benchmark_apr_pct > 0.0
        else resolve_live_reserve_benchmark_apr(
            data_root,
            default_tier0_apr_pct=(
                float(idle_cash_lending_apr_pct)
                if idle_cash_lending_apr_pct is not None and idle_cash_lending_apr_pct > 0.0
                else 10.42
            ),
        )[2]
    )


def record_signed_spread(
    ewma_by_key: dict[str, float],
    history_by_key: dict[str, list[list[float]]],
    *,
    key: str,
    opposite_key: str,
    apr_pct: float,
    ewma_weight: float,
    now_ms: int,
    min_spacing_ms: int,
    window: int,
    prev_tick_ms: int = 0,
) -> bool:
    """Advance the spread EWMA and history of a pair whose direction ``key`` earns ``apr_pct`` now.

    The scanners always report the direction with the positive spread, so a pair that flips every few hours
    used to read as a steady shelf in both. The pair has one signed series, stored under ``key`` and, negated,
    under ``opposite_key`` once that direction has been reported too. Returns whether it had a record already.

    ``ewma_weight`` covers the time since the book's previous tick, ``prev_tick_ms``. A pair that was not in the scan
    then (its volume fell below the floor) is weighted by the age of its own last point instead, and after
    ``MIN_GAP_HOURS`` of silence it starts over: what it earned last week says nothing about today.
    """
    own, opposite = history_by_key.get(key) or [], history_by_key.get(opposite_key) or []
    # State written before 24 December 2026 holds only the positive ticks of each direction: merge them.
    signed = {ts: -apr for ts, apr in opposite} | {ts: apr for ts, apr in own}
    series = [[ts, signed[ts]] for ts in sorted(signed)]
    prev = ewma_by_key.get(key)
    if opposite_key in ewma_by_key and (prev is None or (opposite and (not own or opposite[-1][0] > own[-1][0]))):
        prev = -ewma_by_key[opposite_key]
    if series and 0 < prev_tick_ms < now_ms:
        age_ms = now_ms - series[-1][0]
        if age_ms > MIN_GAP_HOURS * MS_PER_HOUR:
            prev, series = None, []
        elif series[-1][0] + min_spacing_ms < prev_tick_ms:  # the previous tick would have added a point
            ewma_weight = 1.0 - (1.0 - ewma_weight) ** (age_ms / (now_ms - prev_tick_ms))
    ewma = round(apr_pct if prev is None else ewma_weight * apr_pct + (1.0 - ewma_weight) * float(prev), 4)
    if not series or (now_ms - int(series[-1][0])) >= max(1, min_spacing_ms):
        series.append([float(now_ms), round(apr_pct, 4)])
    series = series[-window:]
    ewma_by_key[key], history_by_key[key] = ewma, series
    if opposite_key in ewma_by_key:
        ewma_by_key[opposite_key], history_by_key[opposite_key] = -ewma, [[ts, -apr] for ts, apr in series]
    return prev is not None
