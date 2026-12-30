"""``/api/v1/risk/stress`` payload builder and venue margin headroom.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import round_shown
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _opt_f, _read_json
from hl_quant.diagnostics.telemetry.lookthrough import (
    _CARRY_STRESS_SLEEVES,
    _DISPERSION_STRESS_SLEEVES,
    _XSEC_ENGINE_SLEEVES,
    _allocate_external_venue_equity,
    _autopilot_allocation_map,
    _compute_lookthrough_metrics,
    _compute_sleeve_locked_usd,
    _extract_cta_net_btc_usd,
    _extract_ex_ante_sleeve_btc_beta,
    _extract_hip3_leg_venues,
    _is_non_crypto_symbol,
)
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.yield_stack_mix import loop_depeg_scenarios, stack_depeg_scenarios


def _compute_venue_margin_headroom(data_root: Path, overview: dict[str, Any] | None) -> dict[str, float]:
    ov = overview or {}
    headroom: dict[str, float] = {}
    venue_locked: dict[str, float] = {}
    venue_equity: dict[str, float] = {}

    ap_raw = ov["autopilot"] if isinstance(ov.get("autopilot"), dict) else _read_json(portfolio_store(data_root).state)
    ap = (
        normalize_autopilot_state(ap_raw, ticks_path=portfolio_store(data_root).ticks)
        if isinstance(ap_raw, dict)
        else None
    )
    alloc_map = _autopilot_allocation_map(ap)
    has_autopilot = bool(alloc_map)

    for strat, folder in _STRATEGY_FOLDERS.items():
        st = ov[strat] if isinstance(ov.get(strat), dict) else _read_json(data_root / folder / "state.json")
        if not isinstance(st, dict):
            continue
        eq = max(_f(st.get("equity_usd")), 0.0)
        if eq <= 0.0:
            continue
        if has_autopilot:
            alloc_u = alloc_map.get(strat, 0.0)
            if alloc_u <= 0.0:
                continue
            scale = alloc_u / eq
            eff_eq = alloc_u
        else:
            scale = 1.0
            eff_eq = eq

        positions = dict_or_empty(st.get("positions"))
        if strat in {"cross_dex_paper", "cex_dex_paper"}:
            hl_l = 0.0
            ext_locked: dict[str, float] = {}
            seen_ext: list[str] = []
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                v = str(p.get("cex_venue") or p.get("other_dex") or "").strip().lower()
                leg_m = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd")))) * 0.5
                hl_l += max(0.0, _f(p.get("hl_margin_usd"), leg_m)) * scale
                if v:
                    external_margin = _f(p.get("cex_margin_usd"), _f(p.get("other_margin_usd"), leg_m))
                    ext_locked[v] = ext_locked.get(v, 0.0) + max(0.0, external_margin) * scale
                    if v not in seen_ext:
                        seen_ext.append(v)
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + hl_l
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + (eff_eq * 0.5)
            ext_eq_pool = eff_eq * 0.5
            for v, v_l in ext_locked.items():
                venue_locked[v] = venue_locked.get(v, 0.0) + v_l
            if seen_ext:
                ext_eq_alloc = _allocate_external_venue_equity(strat, st, seen_ext, ext_eq_pool)
                for v, v_eq in ext_eq_alloc.items():
                    venue_equity[v] = venue_equity.get(v, 0.0) + v_eq
        elif strat == "hip3_paper":
            hip3_v_locked: dict[str, float] = {}
            seen_hip3_ext: list[str] = []
            hl_legs = 0
            ext_legs = 0
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                pm = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd")))) * scale
                v1, v2 = _extract_hip3_leg_venues(p)
                hip3_v_locked[v1] = hip3_v_locked.get(v1, 0.0) + pm * 0.5
                hip3_v_locked[v2] = hip3_v_locked.get(v2, 0.0) + pm * 0.5
                for vv in (v1, v2):
                    if vv == "hyperliquid":
                        hl_legs += 1
                    else:
                        ext_legs += 1
                        if vv not in seen_hip3_ext:
                            seen_hip3_ext.append(vv)
            if not seen_hip3_ext:
                locked_h = sum(hip3_v_locked.values())
                if locked_h <= 0.0:
                    locked_h = _compute_sleeve_locked_usd(strat, st) * scale
                venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + locked_h
                venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + eff_eq
            else:
                for vv, vl in hip3_v_locked.items():
                    venue_locked[vv] = venue_locked.get(vv, 0.0) + vl
                tot_legs = hl_legs + ext_legs
                hl_share = (hl_legs / tot_legs) if tot_legs > 0 else 0.5
                venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + (eff_eq * hl_share)
                ext_eq_alloc = _allocate_external_venue_equity(strat, st, seen_hip3_ext, eff_eq * (1.0 - hl_share))
                for vv, v_eq in ext_eq_alloc.items():
                    venue_equity[vv] = venue_equity.get(vv, 0.0) + v_eq
        else:
            locked = _compute_sleeve_locked_usd(strat, st) * scale
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + locked
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + eff_eq

    if has_autopilot and isinstance(ap, dict):
        cta_alloc = alloc_map.get("crisis_cta", 0.0)
        if cta_alloc > 0.0:
            cta_st = dict_or_empty(ap.get("cta_state"))
            cta_w = dict_or_empty(cta_st.get("weights"))
            cta_gross = sum(abs(_f(w)) for w in cta_w.values()) if cta_w else max(0.0, _f(cta_st.get("gross_leverage")))
            cta_locked = min(cta_alloc, cta_alloc * min(1.0, cta_gross))
            venue_locked["hyperliquid"] = venue_locked.get("hyperliquid", 0.0) + cta_locked
            venue_equity["hyperliquid"] = venue_equity.get("hyperliquid", 0.0) + cta_alloc

    for v, eq_v in venue_equity.items():
        if eq_v > 0:
            used_pct = min(100.0, (venue_locked.get(v, 0.0) / eq_v) * 100.0)
            headroom[v] = round(max(0.0, 100.0 - used_pct), 2)
    return headroom


def build_risk_stress_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/risk/stress`` scenario & margin headroom report."""
    ov = overview or {}
    ap = ov["autopilot"] if isinstance(ov.get("autopilot"), dict) else _read_json(portfolio_store(data_root).state)
    ap_norm = normalize_autopilot_state(ap, ticks_path=portfolio_store(data_root).ticks) if isinstance(ap, dict) else {}
    raw_eq = _opt_f((ap_norm or {}).get("gross_equity_usd"))
    master_eq = raw_eq if (raw_eq is not None and raw_eq > 0.0) else 250_000.0
    alloc_map = _autopilot_allocation_map(ap_norm if isinstance(ap_norm, dict) else None)
    has_autopilot = bool(alloc_map)

    headroom = _compute_venue_margin_headroom(data_root, ov)
    lookthrough = _compute_lookthrough_metrics(data_root, ap_st=ap_norm, overview=ov, analytics=analytics)
    net_btc_beta = _f(lookthrough.get("net_btc_beta"))
    if abs(net_btc_beta) <= 1e-9:
        # Fallback to ex-ante BTC beta / net BTC exposure from sleeve states + crisis_cta when OLS beta is 0 or absent
        ex_ante_beta_sum = 0.0
        if has_autopilot and master_eq > 0.0:
            for sname, alloc_u in alloc_map.items():
                if alloc_u <= 0.0 or sname not in _STRATEGY_FOLDERS:
                    continue
                s_doc = ov[sname] if isinstance(ov.get(sname), dict) else _read_json(data_root / _STRATEGY_FOLDERS[sname] / "state.json")
                b_ex = _extract_ex_ante_sleeve_btc_beta(sname, s_doc)
                if b_ex is not None:
                    ex_ante_beta_sum += (alloc_u / master_eq) * b_ex
        elif master_eq > 0.0:
            for sname, folder in _STRATEGY_FOLDERS.items():
                s_doc = ov[sname] if isinstance(ov.get(sname), dict) else _read_json(data_root / folder / "state.json")
                if not isinstance(s_doc, dict):
                    continue
                s_eq = _f(s_doc.get("equity_usd"))
                b_ex = _extract_ex_ante_sleeve_btc_beta(sname, s_doc)
                if b_ex is not None and s_eq > 0.0:
                    ex_ante_beta_sum += (s_eq / master_eq) * b_ex
        cta_alloc_fb = alloc_map.get("crisis_cta", _f(((ap_norm or {}).get("sleeve_allocations_usd") or {}).get("crisis_cta")))
        cta_btc_usd_fb = _extract_cta_net_btc_usd(ap_norm if isinstance(ap_norm, dict) else None, cta_alloc_fb)
        if abs(cta_btc_usd_fb) > 1e-6 and master_eq > 0.0:
            ex_ante_beta_sum += cta_btc_usd_fb / master_eq
        if abs(ex_ante_beta_sum) > 1e-9:
            net_btc_beta = round(ex_ante_beta_sum, 4)
            if isinstance(lookthrough, dict):
                lookthrough["net_btc_beta"] = net_btc_beta

    hlp_pct = _f(lookthrough.get("lookthrough_hlp_pct")) / 100.0
    tier0_pct = _f(lookthrough.get("lookthrough_tier0_pct")) / 100.0
    hyperevm_pct = _f(lookthrough.get("lookthrough_hyperevm_pct")) / 100.0
    hlp_usd = master_eq * hlp_pct
    tier0_usd = master_eq * tier0_pct
    hyperevm_usd = master_eq * hyperevm_pct

    # Directional crypto-alt exposure from CTA non-BTC crypto weights (exclude TradFi / FX / Commodities / Metals / Equities)
    cta_w = ((ap_norm or {}).get("cta_state") or {}).get("weights") if isinstance((ap_norm or {}).get("cta_state"), dict) else {}
    cta_alloc = alloc_map.get("crisis_cta", _f(((ap_norm or {}).get("sleeve_allocations_usd") or {}).get("crisis_cta")))
    alt_net_usd = sum(
        _f(w) * cta_alloc
        for c, w in (cta_w or {}).items()
        if str(c).strip().upper() != "BTC" and not _is_non_crypto_symbol(str(c))
    )

    # Net altcoins of the XS books and the promoted pool, scaled to the fund's money in each of them (overlay included)
    overlay_usd = dict_or_empty((ap_norm or {}).get("portable_alpha_overlay_usd"))
    for x_strat in sorted(_XSEC_ENGINE_SLEEVES):
        s_doc = ov[x_strat] if isinstance(ov.get(x_strat), dict) else _read_json(data_root / _STRATEGY_FOLDERS[x_strat] / "state.json")
        s_eq = _f(s_doc.get("equity_usd")) if isinstance(s_doc, dict) else 0.0
        if not isinstance(s_doc, dict) or s_eq <= 0.0:
            continue
        x_scale = (alloc_map.get(x_strat, 0.0) + max(0.0, _f(overlay_usd.get(x_strat)))) / s_eq if has_autopilot else 1.0
        alt_net_usd += x_scale * sum(
            _f(p.get("signed_notional_usd"))
            for coin, p in dict_or_empty(s_doc.get("positions")).items()
            if isinstance(p, dict)
            and str(p.get("coin") or coin).strip().upper() != "BTC"
            and not _is_non_crypto_symbol(str(p.get("coin") or coin))
        )

    # Actual Autopilot-scaled open carry notional across carry sleeves (replaces hardcoded 25% * master_eq)
    carry_notional_usd = 0.0
    for c_strat in _CARRY_STRESS_SLEEVES:
        folder = _STRATEGY_FOLDERS.get(c_strat)
        if not folder:
            continue
        s_doc = ov[c_strat] if isinstance(ov.get(c_strat), dict) else _read_json(data_root / folder / "state.json")
        if not isinstance(s_doc, dict):
            continue
        s_eq = _f(s_doc.get("equity_usd"))
        if has_autopilot:
            alloc_u = alloc_map.get(c_strat, 0.0)
            if alloc_u <= 0.0 or s_eq <= 0.0:
                continue
            c_scale = alloc_u / s_eq
        else:
            c_scale = 1.0
        pos_map = dict_or_empty(s_doc.get("positions"))
        sleeve_ntl = 0.0
        for p in pos_map.values():
            if not isinstance(p, dict):
                continue
            ntl = max(
                0.0,
                _f(
                    p.get("leg_notional_usd")
                    or p.get("hl_notional_usd")
                    or p.get("perp_notional_usd")
                    or p.get("spot_notional_usd")
                    or p.get("notional_usd")
                ),
            )
            sleeve_ntl += ntl
        carry_notional_usd += sleeve_ntl * c_scale

    # Autopilot-scaled gross notional across XSec & Stat-Arb dispersion-sensitive sleeves
    xsec_statarb_gross_notional_usd = 0.0
    xsec_statarb_alloc_usd = 0.0
    for d_strat in _DISPERSION_STRESS_SLEEVES:
        folder = _STRATEGY_FOLDERS.get(d_strat)
        if not folder:
            continue
        s_doc = ov[d_strat] if isinstance(ov.get(d_strat), dict) else _read_json(data_root / folder / "state.json")
        if has_autopilot:
            alloc_u = alloc_map.get(d_strat, 0.0)
            if alloc_u <= 0.0:
                continue
            xsec_statarb_alloc_usd += alloc_u
            if not isinstance(s_doc, dict):
                continue
            s_eq = _f(s_doc.get("equity_usd"))
            if s_eq <= 0.0:
                continue
            d_scale = alloc_u / s_eq
        else:
            if not isinstance(s_doc, dict):
                continue
            s_eq = _f(s_doc.get("equity_usd"))
            if s_eq > 0.0:
                xsec_statarb_alloc_usd += s_eq
            d_scale = 1.0
        pos_map = dict_or_empty(s_doc.get("positions"))
        sleeve_gross = 0.0
        for p in pos_map.values():
            if not isinstance(p, dict):
                continue
            if d_strat == "stat_arb_paper":
                ntl_a = abs(_f(p.get("notional_a_usd")))
                ntl_b = abs(_f(p.get("notional_b_usd")))
                if ntl_a > 0.0 or ntl_b > 0.0:
                    sleeve_gross += ntl_a + ntl_b
                else:
                    long_n = abs(_f(p.get("long_notional_usd")))
                    short_n = abs(_f(p.get("short_notional_usd")))
                    if long_n > 0.0 or short_n > 0.0:
                        sleeve_gross += long_n + short_n
                    else:
                        leg_n = abs(_f(p.get("leg_notional_usd")))
                        if leg_n > 0.0:
                            sleeve_gross += 2.0 * leg_n
                        else:
                            sleeve_gross += abs(_f(p.get("gross_notional_usd") or p.get("notional_usd")))
            elif d_strat == "listing_short_paper":
                coin_n = abs(_f(p.get("notional_usd")))
                btc_px = _f(p.get("last_btc_px"), _f(p.get("btc_entry_px")))
                btc_n = abs(_f(p.get("btc_size")) * btc_px) if btc_px > 0.0 else 0.0
                sleeve_gross += coin_n + btc_n
            else:
                sleeve_gross += abs(_f(p.get("signed_notional_usd") or p.get("notional_usd")))
        if sleeve_gross <= 0.0:
            sleeve_gross = max(0.0, _f(s_doc.get("gross_notional_usd")))
        if sleeve_gross <= 0.0 and d_strat == "stat_arb_paper" and s_eq > 0.0:
            gross_lev = max(0.0, _f(s_doc.get("gross_leverage")))
            if gross_lev > 0.0:
                sleeve_gross = gross_lev * s_eq
        xsec_statarb_gross_notional_usd += sleeve_gross * d_scale

    scenarios = [
        {
            "scenario": "btc_down_20",
            "label": "BTC -20% Spot Shock",
            "portfolio_pnl_usd": round_shown(master_eq * net_btc_beta * (-0.20) - hlp_usd * 0.03, 2),
            "notes": "Portfolio BTC beta MTM + estimated 3% HLP inventory adverse drawdown",
        },
        {
            "scenario": "btc_up_20",
            "label": "BTC +20% Spot Shock",
            "portfolio_pnl_usd": round_shown(master_eq * net_btc_beta * (+0.20) - hlp_usd * 0.02, 2),
            "notes": "Portfolio BTC beta MTM + estimated 2% HLP short-squeeze inventory impact",
        },
        {
            "scenario": "alts_down_35",
            "label": "Alts -35% De-risking",
            "portfolio_pnl_usd": round_shown(alt_net_usd * (-0.35) - hlp_usd * 0.04, 2),
            "notes": "Net crypto-alt exposure of CTA, XS books and the promoted pool (everything but BTC; no TradFi/FX/commodities/equities) + HLP tail inventory shock",
        },
        {
            "scenario": "funding_inversion_neg50",
            "label": "Funding Inversion (-50% APR for 7d)",
            "portfolio_pnl_usd": round_shown(-carry_notional_usd * (0.50 * (7.0 / 365.0)), 2),
            "carry_notional_usd": round(carry_notional_usd, 2),
            "notes": "7-day negative carry bleed on Autopilot-scaled open carry notional before persistence exits flatten inverted pairs",
        },
        {
            "scenario": "hlp_4d_lockup_squeeze",
            "label": "HLP 4-Day Lockup Liquidity Squeeze",
            "portfolio_pnl_usd": round_shown(-hlp_usd * 0.02, 2),
            "immediate_illiquid_usd": round(hlp_usd, 2),
            "notes": "HLP redemptions gated for 4 days; immediate liquidity depends on Tier-0 + idle cash",
        },
        {
            "scenario": "usdt0_depeg_neg1",
            "label": "USDT0 / Stable Depeg (-1%)",
            "portfolio_pnl_usd": round_shown(-(tier0_usd + hyperevm_usd) * 0.01, 2),
            "notes": "1% haircut on Tier-0 lending + HyperEVM yield stack stablecoin reserves",
        },
    ]
    if xsec_statarb_gross_notional_usd > 0.0 or xsec_statarb_alloc_usd > 0.0:
        scenarios.append(
            {
                "scenario": "xsec_statarb_dispersion_shock",
                "label": "XSec & Stat-Arb Dispersion Shock (-5% Gross)",
                "portfolio_pnl_usd": round_shown(-xsec_statarb_gross_notional_usd * 0.05, 2),
                "dispersion_gross_notional_usd": round(xsec_statarb_gross_notional_usd, 2),
                "notes": "Simultaneous idiosyncratic dispersion / correlation breakdown hurting XSec & Stat-Arb long/short legs (-5% of Autopilot-scaled gross notional)",
            }
        )
    held_mix = dict_or_empty((ap or {}).get("yield_stack_held_mix"))
    held_lots = dict_or_empty((ap or {}).get("yield_stack_held_lots"))
    stack_usd = max(0.0, _f(alloc_map.get("hyperevm_yield_stack")))
    scenarios.extend(loop_depeg_scenarios(held_mix, held_lots, stack_usd))
    scenarios.extend(stack_depeg_scenarios(held_mix, held_lots, stack_usd))
    for sc in scenarios:
        sc["portfolio_pnl_pct"] = round_shown(sc["portfolio_pnl_usd"] / master_eq * 100.0, 2) if master_eq > 0 else 0.0

    return {
        "master_equity_usd": round(master_eq, 2),
        "venue_margin_headroom_pct": headroom,
        "lookthrough": lookthrough,
        "scenarios": scenarios,
    }
