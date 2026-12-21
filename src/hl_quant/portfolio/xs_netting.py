"""Pure helpers for V5 graduated XS target vectors and pre-rounding cross-sleeve netting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

from hl_quant.common.config_loader import default_config_root, load_yaml_config
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, xsec_engine_ids


def _load_active_v5_core_xs_sleeves() -> frozenset[str]:
    doc = load_yaml_config(default_config_root() / "portfolios" / "autopilot.yaml")
    selection = doc.get("selection") if isinstance(doc, dict) else None
    raw_allowed = selection.get("allowed") if isinstance(selection, dict) else None
    allowed = frozenset(str(s) for s in (raw_allowed or ()))
    return frozenset(
        sid
        for sid in xsec_engine_ids()
        if sid in allowed and not STRATEGY_REGISTRY.get(sid).experimental
    )


ACTIVE_V5_CORE_XS_SLEEVES: frozenset[str] = _load_active_v5_core_xs_sleeves()


def _finite_float(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _normalize_target_weights(net_by_coin_usd: Mapping[str, float], total_eq_usd: float) -> dict[str, float]:
    if total_eq_usd <= 1.0:
        return {}
    return {
        cn: round(ntl / total_eq_usd, 6)
        for cn, ntl in sorted(net_by_coin_usd.items())
        if abs(ntl / total_eq_usd) > 1e-6
    }


def build_xs_combiner_target_vectors(
    active_specs: Sequence[tuple[str, str, Any]],
    committed_states: Mapping[str, Mapping[str, Any]],
    cfgs: Mapping[str, Any],
    *,
    funding_core_sleeves: frozenset[str],
    v5_core_sleeves: frozenset[str] = ACTIVE_V5_CORE_XS_SLEEVES,
) -> dict[str, dict[str, float]]:
    """Aggregate normalized per-coin target weights for all XS sleeves, funding core, and V5 core."""
    total_xs_eq = 0.0
    net_by_coin_usd: dict[str, float] = {}
    core_xs_eq = 0.0
    core_net_by_coin_usd: dict[str, float] = {}
    v5_xs_eq = 0.0
    v5_net_by_coin_usd: dict[str, float] = {}

    for sid, _folder, _factory in active_specs:
        st_s = committed_states.get(sid) or {}
        eq_s = _finite_float(st_s.get("equity_usd"), 0.0)
        is_core_s = sid in funding_core_sleeves
        is_v5_s = sid in v5_core_sleeves
        if eq_s > 0.0:
            total_xs_eq += eq_s
            if is_core_s:
                core_xs_eq += eq_s
            if is_v5_s:
                v5_xs_eq += eq_s
        pos_map = st_s.get("positions")
        if isinstance(pos_map, Mapping):
            for coin_p, p_obj in pos_map.items():
                if not isinstance(p_obj, Mapping):
                    continue
                cn = str(coin_p).strip()
                s_ntl = _finite_float(p_obj.get("signed_notional_usd"), 0.0)
                if cn and abs(s_ntl) > 1e-6:
                    net_by_coin_usd[cn] = net_by_coin_usd.get(cn, 0.0) + s_ntl
                    if is_core_s:
                        core_net_by_coin_usd[cn] = core_net_by_coin_usd.get(cn, 0.0) + s_ntl
                    if is_v5_s:
                        v5_net_by_coin_usd[cn] = v5_net_by_coin_usd.get(cn, 0.0) + s_ntl

    if total_xs_eq <= 1.0:
        total_xs_eq = sum(max(0.0, _finite_float(getattr(c, "starting_capital_usd", 0.0))) for c in cfgs.values())
    if core_xs_eq <= 1.0:
        core_xs_eq = sum(
            max(0.0, _finite_float(getattr(c, "starting_capital_usd", 0.0)))
            for sid_c, c in cfgs.items()
            if sid_c in funding_core_sleeves
        )
    if v5_xs_eq <= 1.0:
        v5_xs_eq = sum(
            max(0.0, _finite_float(getattr(c, "starting_capital_usd", 0.0)))
            for sid_c, c in cfgs.items()
            if sid_c in v5_core_sleeves
        )

    return {
        "combined_target_weights": _normalize_target_weights(net_by_coin_usd, total_xs_eq),
        "active_core_target_weights": _normalize_target_weights(core_net_by_coin_usd, core_xs_eq),
        "v5_core_target_weights": _normalize_target_weights(v5_net_by_coin_usd, v5_xs_eq),
    }


def compute_v5_core_pre_rounding_netting(
    intents: Iterable[Any],
    *,
    core_sleeves: frozenset[str] = ACTIVE_V5_CORE_XS_SLEEVES,
    taker_fee_bps: float = 6.0,
    maker_alo_fee_bps: float = 4.1,
) -> dict[str, Any]:
    """Compute pre-rounding bilateral netting and ALO maker savings strictly over V5 core XS sleeves.

    Non-core and quarantined sleeves are excluded so they never contribute phantom crossing credit.
    """
    taker_bps = max(0.0, _finite_float(taker_fee_bps, 6.0))
    alo_bps = max(0.0, _finite_float(maker_alo_fee_bps, 4.1))
    by_coin: dict[str, list[float]] = {}
    participating: set[str] = set()

    for it in intents:
        if isinstance(it, Mapping):
            sid = str(it.get("sleeve_id") or "").strip()
            coin = str(it.get("coin") or "").strip()
            delta = _finite_float(it.get("delta_usd"), 0.0)
        else:
            sid = str(getattr(it, "sleeve_id", "") or "").strip()
            coin = str(getattr(it, "coin", "") or "").strip()
            delta = _finite_float(getattr(it, "delta_usd", 0.0), 0.0)
        if sid not in core_sleeves or not coin or abs(delta) <= 1e-6:
            continue
        participating.add(sid)
        slot = by_coin.setdefault(coin, [0.0, 0.0])
        if delta > 0.0:
            slot[0] += delta
        else:
            slot[1] += -delta

    gross_vol = 0.0
    matched_one_way = 0.0
    ext_net_vol = 0.0
    for gross_buy, gross_sell in by_coin.values():
        matched = min(gross_buy, gross_sell)
        gross_vol += gross_buy + gross_sell
        matched_one_way += matched
        ext_net_vol += abs(gross_buy - gross_sell)

    cancelled_vol = 2.0 * matched_one_way
    eff_pct = round((cancelled_vol / gross_vol) * 100.0, 2) if gross_vol > 1e-9 else 0.0
    taker_unnetted_cost = gross_vol * (taker_bps / 1e4)
    taker_netted_cost = ext_net_vol * (taker_bps / 1e4)
    alo_netted_cost = ext_net_vol * (alo_bps / 1e4)
    netting_savings = max(0.0, taker_unnetted_cost - taker_netted_cost)
    alo_maker_savings = max(0.0, taker_netted_cost - alo_netted_cost)
    total_savings = max(0.0, taker_unnetted_cost - alo_netted_cost)

    return {
        "core_sleeves": sorted(core_sleeves),
        "participating_sleeves": sorted(participating),
        "gross_intent_volume_usd": round(gross_vol, 2),
        "external_net_volume_usd": round(ext_net_vol, 2),
        "internal_matched_one_way_usd": round(matched_one_way, 2),
        "internal_cancelled_volume_usd": round(cancelled_vol, 2),
        "netting_efficiency_pct": eff_pct,
        "taker_fee_bps": round(taker_bps, 4),
        "maker_alo_fee_bps": round(alo_bps, 4),
        "taker_unnetted_cost_usd": round(taker_unnetted_cost, 4),
        "alo_netted_cost_usd": round(alo_netted_cost, 4),
        "netting_savings_usd": round(netting_savings, 4),
        "alo_maker_savings_usd": round(alo_maker_savings, 4),
        "total_cost_savings_usd": round(total_savings, 4),
    }


__all__ = [
    "ACTIVE_V5_CORE_XS_SLEEVES",
    "build_xs_combiner_target_vectors",
    "compute_v5_core_pre_rounding_netting",
]
