"""Entry-gate lookups shared by the carry paper sleeves that read snapshots (``alpha`` stays pure).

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
