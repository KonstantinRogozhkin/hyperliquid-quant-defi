"""Optional minor-rotation filter for the PAP paper basket."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.alpha.xsec.config import SelectivePAPConfig
from hl_quant.alpha.xsec.features import _compute_one_way_cost_bps
from hl_quant.apps.xsec.factor_limits import factor_limits
from hl_quant.apps.xsec.rebalance import RebalancePlan
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float
from hl_quant.portfolio.neutrality import Neutrality


def filter_minor_rotations(
    cfg: SelectivePAPConfig, ctxs: dict[str, dict[str, Any]], valuation: Valuation, rebalance: RebalancePlan
) -> None:
    """Keep the ordinary plan unless the alternative saves both turnover and fees at no higher factor exposure."""
    targets = rebalance.exec_planned_targets
    meta = rebalance.sig_meta
    if (
        not cfg.use_promoted_alpha_pool
        or not targets
        or not valuation.positions
        or not rebalance.did_rebalance
        or rebalance.did_drift_recenter
        or rebalance.drift_recenter_needed
        or valuation.dd_cur >= cfg.dd_half_leverage_pct
        or dict_or_empty(meta.get("dvol_guard")).get("active")
        or meta.get("intentional_flatten")
    ):
        return
    held = {c: as_float(p.get("signed_notional_usd")) for c, p in valuation.positions.items()}
    scores = dict_or_empty(meta.get("scores"))
    vols = dict_or_empty(meta.get("vols"))
    peak = max((abs(as_float(v)) for v in scores.values()), default=0.0)
    if not peak:
        return
    # Leave planned resizes, exits and BTC unchanged during the second projection.
    adjustable = {c: v for c, v in targets.items() if c != "BTC" and v and held.get(c, 0.0) * v <= 0}
    candidate = dict(adjustable)
    costs = {}
    skipped = []
    for coin, target in adjustable.items():
        impact = as_float((ctxs.get(coin) or {}).get("impact_spread_bps"), cfg.max_impact_spread_bps)
        costs[coin] = _compute_one_way_cost_bps(cfg, impact)[2]
        if abs(target) >= cfg.rebalance_deadband_frac * valuation.mid_equity:
            continue
        # PAP scores are signed, netted weights. Express conviction relative to
        # the strongest leg before applying the existing XSec 5%-of-sigma proxy.
        aligned = max(0.0, as_float(scores.get(coin)) * math.copysign(1, target)) / peak
        edge_bps = aligned * as_float(vols.get(coin)) * math.sqrt(max(1.0, cfg.rebalance_interval_hours)) * 1e4 * 0.05
        if edge_bps < cfg.minor_rotation_edge_cost_ratio * 2 * costs[coin]:
            candidate[coin] = 0.0
            skipped.append(coin)
    if not skipped:
        return

    frozen = {c: v for c, v in held.items() if c not in targets}
    guard = factor_limits(cfg, meta, valuation.positions, valuation.fresh_betas, set(held) | set(targets))
    baseline = guard.check({**targets, **frozen}, valuation.mid_equity)
    if not baseline["ok"]:
        return
    strict = Neutrality({k: abs(v) for k, v in baseline["exposures"].items()}, guard.loadings)
    fixed = {**frozen, **{c: v for c, v in targets.items() if c not in adjustable}}
    trimmed = strict.trim(candidate, fixed, valuation.mid_equity, cfg.min_position_notional_usd)
    if trimmed is None:
        return
    # All adjustable legs start flat or cross zero. Smaller absolute targets
    # therefore reduce turnover one-for-one, including on reversals.
    saved = {c: abs(v) - abs(trimmed[c]) for c, v in adjustable.items()}
    savings = sum(v * costs[c] for c, v in saved.items()) / 1e4
    if sum(saved.values()) > 1e-6 and savings > 1e-6:
        rebalance.exec_planned_targets = {**targets, **trimmed}
        meta["pap_filtered_coins"] = sorted(skipped)
        meta["pap_estimated_cost_saved_usd"] = round(savings, 6)
