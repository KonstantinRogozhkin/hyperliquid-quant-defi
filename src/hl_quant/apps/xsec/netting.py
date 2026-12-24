"""Cost netting of the cross-sectional sleeves that trade in one combiner batch."""

from __future__ import annotations

from typing import Any

from hl_quant import hl_portfolio_netting as pn
from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.alpha.xsec.features import _compute_one_way_cost_bps
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.portfolio.xs_netting import ACTIVE_V5_CORE_XS_SLEEVES


def allocate_netted_costs(
    intents: list[pn.SleeveOrderIntent],
    batch_res: dict[str, Any],
    *,
    ctxs: dict[str, dict[str, Any]],
    cfgs: dict[str, XSecAlphaConfig],
) -> tuple[dict[str, dict[str, dict[str, float]]], float, float]:
    """Compute pro-rata external ALO fee & slippage overrides per ``(sleeve_id, coin)``."""
    # Map (sleeve_id, coin) -> signed delta
    intent_deltas: dict[tuple[str, str], float] = {}
    urgent: set[tuple[str, str]] = set()
    for it in intents:
        key = (str(it.sleeve_id), str(it.coin))
        intent_deltas[key] = intent_deltas.get(key, 0.0) + as_float(it.delta_usd)
        if it.urgency == "immediate":
            urgent.add(key)

    naive_cost_usd = 0.0
    for (sid, coin), d_usd in intent_deltas.items():
        cfg_s = cfgs[sid]
        c_ctx = ctxs.get(coin) or {}
        imp_opt = opt_finite_float(c_ctx.get("impact_spread_bps"))
        imp_bps = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else cfg_s.max_impact_spread_bps
        _, _, one_way_bps = _compute_one_way_cost_bps(cfg_s, imp_bps, urgent=(sid, coin) in urgent)
        naive_cost_usd += abs(d_usd) * (one_way_bps * 1e-4)

    fee_overrides: dict[str, dict[str, dict[str, float]]] = {}
    actual_ext_cost_usd = 0.0
    default_cfg = cfgs["xsec_alpha_paper"]

    for alloc in batch_res.get("allocations") or []:
        coin = str(alloc.get("coin") or "")
        ext_net = as_float(alloc.get("external_net_delta_usd"), 0.0)
        ext_abs = abs(ext_net)
        gross_buy = as_float(alloc.get("gross_buy_usd"), 0.0)
        gross_sell = as_float(alloc.get("gross_sell_usd"), 0.0)
        dom_total = gross_buy if ext_net > 0.0 else gross_sell
        per_sleeve = alloc.get("per_sleeve_fills") or {}

        c_ctx = ctxs.get(coin) or {}
        imp_opt = opt_finite_float(c_ctx.get("impact_spread_bps"))
        ref_cfg = default_cfg
        for sid in per_sleeve:
            if sid in cfgs:
                ref_cfg = cfgs[sid]
                break
        imp_bps = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else ref_cfg.max_impact_spread_bps

        for sid, fill_info in per_sleeve.items():
            d_usd = as_float(fill_info.get("filled_usd"), 0.0)
            cfg_s = cfgs.get(sid, ref_cfg)
            imp_bps_s = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else cfg_s.max_impact_spread_bps
            fee_bps_s, slip_bps_s, _ = _compute_one_way_cost_bps(cfg_s, imp_bps_s, urgent=(sid, coin) in urgent)
            is_dominant = (ext_net > 0.0 and d_usd > 0.0) or (ext_net < 0.0 and d_usd < 0.0)
            if is_dominant and ext_abs > 1e-9 and dom_total > 1e-9:
                share = abs(d_usd) / dom_total
                alloc_fee = ext_abs * (fee_bps_s * 1e-4) * share
                alloc_slip = ext_abs * (slip_bps_s * 1e-4) * share
                eff_slip_bps = slip_bps_s * (ext_abs / dom_total)
            else:
                alloc_fee = 0.0
                alloc_slip = 0.0
                eff_slip_bps = 0.0
            alloc_cost = alloc_fee + alloc_slip
            actual_ext_cost_usd += alloc_cost
            fee_overrides.setdefault(sid, {})[coin] = {
                "fee_usd": round(alloc_fee, 6),
                "slippage_usd": round(alloc_slip, 6),
                "cost_usd": round(alloc_cost, 6),
                "slippage_bps": round(eff_slip_bps, 4),
            }

    return fee_overrides, round(naive_cost_usd, 4), round(actual_ext_cost_usd, 4)


def execute_netted_batches(
    intents: list[pn.SleeveOrderIntent],
    *,
    mid_prices: dict[str, float],
    batch_id: str,
    ctxs: dict[str, dict[str, Any]],
    cfgs: dict[str, XSecAlphaConfig],
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, float]]], float, float]:
    """Net the sleeves the live fund may hold and the other sleeves in two separate batches.

    A quarantined or sandbox sleeve is not a counterparty the fund has: crossed with it, a live sleeve would
    book trades at zero cost that the fund pays for in full.
    """
    batches: list[dict[str, Any]] = []
    overrides: dict[str, dict[str, dict[str, float]]] = {}
    naive_usd = external_usd = 0.0
    for suffix, in_fund in (("", True), (":outside_fund", False)):
        group = [it for it in intents if (it.sleeve_id in ACTIVE_V5_CORE_XS_SLEEVES) is in_fund]
        gross_usd = sum(abs(as_float(it.delta_usd)) for it in group)
        fee_bps = (
            sum(float(cfgs[it.sleeve_id].base_fee_bps) * abs(as_float(it.delta_usd)) for it in group if it.sleeve_id in cfgs)
            / max(gross_usd, 1e-9)
            if group
            else float(cfgs["xsec_alpha_paper"].base_fee_bps)
        )
        batch = pn.execute_pretrade_netted_batch(
            group, mid_prices=mid_prices, external_fee_bps=fee_bps, batch_id=f"{batch_id}{suffix}"
        )
        group_overrides, naive, external = allocate_netted_costs(group, batch, ctxs=ctxs, cfgs=cfgs)
        batches.append(batch)
        overrides.update(group_overrides)
        naive_usd += naive
        external_usd += external

    def total(key: str) -> float:
        return round(sum(as_float(b.get(key)) for b in batches), 4)

    gross = total("gross_intent_volume_usd")
    cancelled = total("internal_cancelled_volume_usd")
    merged = {
        "batch_id": batch_id,
        "gross_intent_volume_usd": gross,
        "internal_matched_one_way_usd": total("internal_matched_one_way_usd"),
        "internal_cancelled_volume_usd": cancelled,
        "external_net_volume_usd": total("external_net_volume_usd"),
        "netting_efficiency_pct": round(cancelled / gross * 100.0, 2) if gross > 1e-9 else 0.0,
        "external_fee_usd": total("external_fee_usd"),
        "total_fee_saved_usd": total("total_fee_saved_usd"),
        "allocations": [alloc for b in batches for alloc in b["allocations"]],
    }
    return merged, overrides, round(naive_usd, 4), round(external_usd, 4)
