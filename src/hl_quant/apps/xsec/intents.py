from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from hl_quant.alpha.xsec.config import SelectivePAPConfig, XSecAlphaConfig
from hl_quant.alpha.xsec.features import estimate_passive_alo_fill_probability
from hl_quant.alpha.xsec.risk import _apply_opposite_leg_neutrality_trim
from hl_quant.apps.xsec.factor_limits import enforce_final_targets
from hl_quant.apps.xsec.pap_turnover import filter_minor_rotations
from hl_quant.apps.xsec.rebalance import RebalancePlan
from hl_quant.apps.xsec.valuation import Valuation
from hl_quant.common.num import as_float
from hl_quant.hl_portfolio_netting import SleeveOrderIntent


def build_intents(
    *,
    ts_ms: int,
    ctxs: dict[str, dict[str, Any]],
    cfg: XSecAlphaConfig,
    valuation: Valuation,
    rebalance: RebalancePlan,
    stopped: Collection[str] = (),
    soft_trimmed: Mapping[str, Mapping[str, float]] | None = None,
) -> list[SleeveOrderIntent]:
    """Turn the planned targets into order intents.

    ``stopped`` coins hit their hard stop and exit in full; ``soft_trimmed`` coins give up their ``trim_frac``
    in full. Neither waits in the passive queue, the same as on a stop-only tick.
    """
    held = {c: as_float(p.get("signed_notional_usd"), 0.0) for c, p in valuation.positions.items()}
    urgent = {c: 0.0 for c in stopped} | {
        c: held.get(c, 0.0) * (1.0 - float(t["trim_frac"])) for c, t in (soft_trimmed or {}).items() if c not in stopped
    }
    if (
        rebalance.exec_planned_targets is not None
        and cfg.use_maker_alo
        and cfg.enable_realistic_alo_fill_model
        and rebalance.did_rebalance
        and (not rebalance.did_drift_recenter)
        and any(abs(v) > 1e-6 for v in rebalance.exec_planned_targets.values())
    ):
        # Uniform basket passive ALO fill damping (<100% fill) preserves exact convex dollar/BTC-beta neutrality.
        traded_imps = [
            max(0.0, as_float((ctxs.get(c) or {}).get("impact_spread_bps"), 4.0))
            for c in rebalance.exec_valid_coins
            if abs(rebalance.exec_planned_targets.get(c, 0.0) - urgent.get(c, held.get(c, 0.0))) > 1e-6
        ]
        if traded_imps:
            p_basket = sum(estimate_passive_alo_fill_probability(iv) for iv in traded_imps) / len(traded_imps)
            damped_targets: dict[str, float] = {}
            for c in rebalance.exec_valid_coins:
                tgt_c = rebalance.exec_planned_targets.get(c, 0.0)
                # The urgent part of a stop or a soft trim is filled already; the passive queue starts from there.
                cur_c = urgent.get(c, held.get(c, 0.0))
                blended_c = cur_c + p_basket * (tgt_c - cur_c)
                if abs(blended_c) < cfg.min_position_notional_usd:
                    blended_c = 0.0 if abs(tgt_c) < cfg.min_position_notional_usd else tgt_c
                damped_targets[c] = round(blended_c, 4)
            if any(c in damped_targets for c in urgent):
                # The rest of the basket filled only in part, so the urgent exit leaves its hedge uncovered.
                _apply_opposite_leg_neutrality_trim(
                    damped_targets,
                    valuation.positions,
                    locked_coins=set(urgent),
                    equity_usd=valuation.mid_equity,
                    frozen_net_dollar_usd=sum(
                        as_float(p.get("signed_notional_usd"), 0.0)
                        for c, p in valuation.positions.items()
                        if c not in damped_targets
                    ),
                    cfg=cfg,
                )
            rebalance.exec_planned_targets = damped_targets

    enforce_final_targets(cfg, valuation, rebalance)
    if rebalance.allow_selective_rotation and isinstance(cfg, SelectivePAPConfig):
        filter_minor_rotations(cfg, ctxs, valuation, rebalance)
    intents: list[SleeveOrderIntent] = []
    if rebalance.exec_planned_targets is not None:
        for coin in rebalance.exec_valid_coins:
            raw_target_ntl = rebalance.exec_planned_targets.get(coin, 0.0)
            cur_pos = valuation.positions.get(coin)
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0) if cur_pos else 0.0
            delta_ntl = raw_target_ntl - cur_signed_ntl
            if abs(delta_ntl) > 1e-6:
                intents.append(
                    SleeveOrderIntent(
                        intent_id=f"{cfg.strategy_id}:{ts_ms}:{coin}",
                        sleeve_id=cfg.strategy_id,
                        venue="hypercore",
                        coin=coin,
                        target_signed_notional_usd=raw_target_ntl,
                        current_signed_notional_usd=cur_signed_ntl,
                        delta_usd=delta_ntl,
                        urgency="immediate" if coin in urgent else "batch_hourly",
                        max_slip_bps=cfg.max_impact_spread_bps,
                        tif="Alo" if cfg.use_maker_alo and coin not in urgent else "Ioc",
                        ts_ms=ts_ms,
                    )
                )
    return intents
