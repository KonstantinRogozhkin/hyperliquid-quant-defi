"""Beta to the hedge coin, 18-minute residual volatility and the slot scale it implies."""

from __future__ import annotations

import math

from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig
from hl_quant.common.num import as_float


def compute_beta_and_residual_vol_18m_bps(
    coin_rets: dict[int, float],
    hedge_rets: dict[int, float],
    *,
    bar_minutes: float = 60.0,
    horizon_minutes: float = 18.0,
    min_samples: int = 24,
    hedged: bool = True,
) -> tuple[float | None, float | None]:
    """Compute OLS beta vs hedge coin and 18-minute empirical exposure volatility (bps).

    When ``hedged=True`` (default), returns ``(clamped_beta, residual_vol_18m_bps)`` where
    volatility is measured on ``r_coin - beta * r_hedge``; preserves non-positive empirical
    ``raw_beta`` so ``run_micro_alpha_paper_tick`` fails closed instead of falling back to
    ``default_beta=1.0``. When ``hedged=False`` (``--no-beta-hedge``), measures the actual
    unhedged 18-minute volatility of ``r_coin`` so sizing and SNR gates reflect true risk.
    """
    req_n = max(2, int(min_samples))
    scale_horizon = math.sqrt(max(1.0, float(horizon_minutes)) / max(1.0, float(bar_minutes)))
    common_ts = sorted(set(coin_rets.keys()) & set(hedge_rets.keys()))
    raw_beta: float | None = None
    clamped_beta: float | None = None
    xs: list[float] = []
    ys: list[float] = []
    if len(common_ts) >= req_n:
        xs = [float(hedge_rets[t]) for t in common_ts]
        ys = [float(coin_rets[t]) for t in common_ts]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        var_x = sum((x - mx) ** 2 for x in xs)
        if var_x > 1e-12 and math.isfinite(var_x):
            cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
            cand_beta = cov_xy / var_x
            if math.isfinite(cand_beta):
                raw_beta = cand_beta
                if raw_beta > 0.0:
                    clamped_beta = round(max(0.5, min(2.5, raw_beta)), 4)

    if not hedged:
        if len(coin_rets) < req_n:
            return (clamped_beta if clamped_beta is not None else (round(raw_beta, 4) if raw_beta is not None else None)), None
        vals = [float(coin_rets[t]) for t in sorted(coin_rets.keys())]
        m_v = sum(vals) / len(vals)
        var_v = sum((v - m_v) ** 2 for v in vals) / max(1, len(vals) - 1)
        out_beta = clamped_beta if clamped_beta is not None else (round(raw_beta, 4) if raw_beta is not None else None)
        if not math.isfinite(var_v) or var_v <= 0.0:
            return out_beta, None
        uvol_bps = round(math.sqrt(var_v) * scale_horizon * 1e4, 2)
        return out_beta, (uvol_bps if (math.isfinite(uvol_bps) and uvol_bps > 0.0) else None)

    if raw_beta is None:
        return None, None
    if raw_beta <= 0.0:
        return round(raw_beta, 4), None
    assert clamped_beta is not None
    resids = [y - clamped_beta * x for x, y in zip(xs, ys, strict=True)]
    m_res = sum(resids) / len(resids)
    var_res = sum((e - m_res) ** 2 for e in resids) / max(1, len(resids) - 1)
    if not math.isfinite(var_res) or var_res <= 0.0:
        return clamped_beta, None
    rvol_bps = round(math.sqrt(var_res) * scale_horizon * 1e4, 2)
    return clamped_beta, (rvol_bps if (math.isfinite(rvol_bps) and rvol_bps > 0.0) else None)


def compute_settlement_residual_vol_scale(
    residual_vol_18m_bps: float | None,
    cfg: MicroAlphaPaperConfig,
) -> float:
    """Scale ``:00`` settlement notional inversely to 18-minute hedged residual volatility."""
    if not cfg.settlement_enable_residual_vol_sizing:
        return 1.0
    lo = max(0.05, min(1.0, as_float(cfg.settlement_min_vol_scale, 0.25)))
    hi = max(lo, as_float(cfg.settlement_max_vol_scale, 1.0))
    if residual_vol_18m_bps is None or not math.isfinite(residual_vol_18m_bps) or residual_vol_18m_bps <= 1e-8:
        return round(lo, 4)
    target = as_float(cfg.settlement_target_residual_vol_18m_bps, 35.0)
    if target <= 0.0:
        return 1.0
    return round(max(lo, min(hi, target / float(residual_vol_18m_bps))), 4)
