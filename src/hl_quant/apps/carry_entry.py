"""Entry-gate helpers shared by the carry paper sleeves: snapshot lookups and the signed spread record.

Pure entry math lives in ``hl_quant.alpha.carry.entry_gates``.
"""

from __future__ import annotations

from pathlib import Path

from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr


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
) -> bool:
    """Advance the spread EWMA and history of a pair whose direction ``key`` earns ``apr_pct`` now.

    The scanners always report the direction with the positive spread, so the opposite one must be fed
    ``-apr_pct``: otherwise a pair that flips every few hours reads as a steady shelf. The opposite key is
    kept only after it has been the reported one, and a direction reported for the first time starts from
    the negated record of its opposite. Returns whether the direction already had a record.
    """
    warmed = key in ewma_by_key or opposite_key in ewma_by_key
    if key not in ewma_by_key and opposite_key in ewma_by_key:
        ewma_by_key[key] = -ewma_by_key[opposite_key]
        history_by_key[key] = [[ts, -apr] for ts, apr in history_by_key.get(opposite_key) or []]
    for k, apr in ((key, apr_pct), (opposite_key, -apr_pct)):
        prev = ewma_by_key.get(k)
        if prev is None and k != key:
            continue
        ewma_by_key[k] = round(apr if prev is None else ewma_weight * apr + (1.0 - ewma_weight) * float(prev), 4)
        hist = history_by_key.setdefault(k, [])
        if not hist or (now_ms - int(hist[-1][0])) >= max(1, min_spacing_ms):
            hist.append([float(now_ms), round(apr, 4)])
            del hist[:-window]
    return warmed
