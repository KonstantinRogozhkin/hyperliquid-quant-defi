"""Uninvested Crisis-CTA collateral, split into the part swept into Tier-0 lending and idle cash."""

from __future__ import annotations

from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float as _f, opt_finite_float as _opt_f


def cta_idle_cash_and_swept_tier0(ap: dict[str, Any] | None, alloc_usd: float) -> tuple[float, float]:
    """Split uninvested ``crisis_cta`` allocation into ``(swept_tier0_usd, unswept_idle_cash_usd)``.

    When ``enable_cta_collateral_yield`` is active (evidenced by ``idle_collateral_swept_share``,
    ``collateral_yield_enabled``, or positive ``cum_collateral_yield_usd``), up to 90% of uninvested
    CTA collateral earns live Tier-0 lending yield rather than sitting as 0% idle cash.
    """
    alloc = max(0.0, _f(alloc_usd))
    if alloc <= 0.0:
        return 0.0, 0.0
    cta_st = ap["cta_state"] if isinstance(ap, dict) and isinstance(ap.get("cta_state"), dict) else {}
    cta_w = dict_or_empty(cta_st.get("weights"))
    cta_gross = min(1.0, sum(abs(_f(w)) for w in cta_w.values()))
    uninvested_frac = max(0.0, 1.0 - cta_gross)
    if uninvested_frac <= 0.0:
        return 0.0, 0.0
    explicit_swept = _opt_f(cta_st.get("idle_collateral_swept_share"))
    if explicit_swept is not None:
        swept_frac = min(uninvested_frac, max(0.0, explicit_swept))
    elif bool(cta_st.get("collateral_yield_enabled")) or _f(cta_st.get("cum_collateral_yield_usd")) > 0.0:
        swept_frac = min(uninvested_frac, 0.90)
    else:
        swept_frac = 0.0
    swept_usd = alloc * swept_frac
    unswept_usd = alloc * max(0.0, uninvested_frac - swept_frac)
    return swept_usd, unswept_usd
