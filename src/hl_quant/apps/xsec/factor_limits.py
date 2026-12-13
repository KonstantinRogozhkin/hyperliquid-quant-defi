"""One last projection after all per-coin exceptions and the basket fill simulation."""

from __future__ import annotations

from typing import Any

from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.apps.xsec.rebalance import RebalancePlan
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.portfolio.neutrality import Neutrality


def factor_limits(
    cfg: XSecAlphaConfig,
    meta: dict[str, Any],
    positions: dict[str, dict[str, Any]],
    betas: dict[str, float],
    coins: set[str],
) -> Neutrality:
    delta = cfg.max_post_deadband_net_delta_frac
    limits = {"dollar": min(delta, 0.02) if delta > 0 else 0.02}
    loadings: dict[str, dict[str, float]] = {}
    if cfg.btc_beta_neutralize and cfg.max_post_deadband_net_beta > 0:
        limits["btc_beta"] = cfg.max_post_deadband_net_beta
        loadings["btc_beta"] = {
            c: round(
                as_float(
                    betas.get(c),
                    as_float((meta.get("betas") or {}).get(c), as_float(positions.get(c, {}).get("btc_beta"), 1.0)),
                ),
                4,
            )
            for c in coins
        }
    for key, enabled in (("alt_index_beta", cfg.alt_index_neutralize), ("leg_vol_parity", cfg.vol_parity_legs)):
        if not enabled:
            continue
        # Numerical slack only for the two equality constraints, one ppm of NAV.
        limits[key] = 1e-6
        field = (meta.get("extra_neutral_loadings") or {}).get(key, {})
        mapping = {}
        for c in coins:
            value = opt_finite_float(field.get(c, positions.get(c, {}).get(key)))
            if key == "alt_index_beta" and c == "BTC":
                value = 0.0
            if value is not None:
                mapping[c] = value
        loadings[key] = mapping
    return Neutrality(limits, loadings)


def enforce_final_targets(cfg: XSecAlphaConfig, valuation: Valuation, rebalance: RebalancePlan) -> None:
    targets = rebalance.exec_planned_targets
    if targets is None:
        return
    held = {c: as_float(p.get("signed_notional_usd")) for c, p in valuation.positions.items()}
    valid = set(rebalance.exec_valid_coins)
    frozen = {c: v for c, v in held.items() if c not in valid}
    planned = {c: targets.get(c, 0.0) for c in sorted(valid)}
    guard = factor_limits(cfg, rebalance.sig_meta, valuation.positions, valuation.fresh_betas, valid | set(held))
    trimmed = guard.trim(planned, frozen, valuation.mid_equity, cfg.min_position_notional_usd)
    if trimmed is None:
        # Keep exits available even when a frozen or unmeasured holding prevents a full hedge.
        trimmed = {
            c: v
            if v * held.get(c, 0.0) > 0 and abs(v) <= abs(held[c])
            else held.get(c, 0.0)
            if v * held.get(c, 0.0) > 0
            else 0.0
            for c, v in planned.items()
        }
    rebalance.exec_planned_targets = trimmed


def record_fill_exposures(
    state: dict[str, Any],
    cfg: XSecAlphaConfig,
    meta: dict[str, Any],
    positions: dict[str, dict[str, Any]],
    equity: float,
) -> None:
    guard = factor_limits(
        cfg, meta, positions, {c: as_float(p.get("btc_beta"), 1.0) for c, p in positions.items()}, set(positions)
    )
    for key, mapping in guard.loadings.items():
        for c, v in mapping.items():
            positions[c][key] = v
    actual = {c: as_float(p.get("signed_notional_usd")) for c, p in positions.items()}
    state["post_fill_neutrality"] = guard.check(actual, equity)
