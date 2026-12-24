"""Tier / venue taxonomy, Autopilot look-through of venues and tiers, sleeve cash vs swept Tier-0.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

import math
from typing import Any

from hl_quant.common.num import as_float as _f


TIER_HLP = "HLP Vault"
TIER_LENDING = "Stablecoin Lending (Tier-0)"
TIER_CASH = "Cash / USDC"
TIER_GOLD = "Gold RWA"
TIER_CTA_CRYPTO = "Crypto - Directional CTA"
# Engine-specific bucket names that describe the same risk; merged so one risk = one row.
_CANONICAL_TIER = {
    "HLP Vault Reserve": TIER_HLP,
    "HLP / USDC Reserve": TIER_HLP,
    "Free USDC Buffer": TIER_CASH,
    "Cash (HIP-3 sleeve)": TIER_CASH,
    "Cash / HLP (Spot+Perp sleeve)": TIER_CASH,
    "Cash (CTA sleeve)": TIER_CASH,
    "Cash (Cross-DEX sleeve)": TIER_CASH,
    "Cash (Metamodel sleeve)": TIER_CASH,
}
_GOLD_COINS = {"PAXG", "XAUT", "XAUT0"}


def canonical_tier(label: str) -> str:
    return _CANONICAL_TIER.get(str(label), str(label))


_SLEEVE_TIER_LABEL = {
    "tier0_lending_reserve": TIER_LENDING,
    "hlp_savings_reserve": TIER_HLP,
    "hyperevm_yield_stack": "HyperEVM Yield Stack",
    "crisis_cta": "Crypto - Directional CTA",
    "cross_dex_paper": "Crypto - Cross-DEX Neutral",
    "cex_dex_paper": "Crypto - CEXxDEX Neutral",
    "stat_arb_paper": "Crypto - Stat-Arb Neutral",
    "metamodel_paper": "Crypto - Multi-Factor Neutral",
    "mm_as_sleeve": "Crypto - Market Making (AS)",
    "hip3_paper": "US Equities / HIP-3 Builders",
    "boros_paper": "Crypto - Boros Fixed Funding",
    "micro_alpha_paper": "Crypto - Event-Driven / Directional-Tilted",
    "xsec_alpha_paper": "Crypto - Cross-Sectional Neutral",
    "xs_funding_shock_paper": "Crypto - Cross-Sectional Funding Shock",
    "xs_session_vol_paper": "Crypto - Cross-Sectional Session/Vol",
    "xs_clv_pressure_paper": "Crypto - Cross-Sectional CLV Pressure",
    "xs_funding_vr_paper": "Crypto - Cross-Sectional Funding-Vol/VR",
    "promoted_alpha_pool_paper": "Crypto - Cross-Sectional Promoted Pool",
    "listing_short_paper": "Crypto - New-Listing Shorts",
}

VENUE_HLP = "HyperCore HLP Vault"
VENUE_LENDING = "HyperEVM Lending (Morpho/Felix)"
_CANONICAL_VENUE = {
    "HyperCore HLP / USDC": VENUE_HLP,
    "HyperCore HLP Vault": VENUE_HLP,
    "HLP Vault Reserve": VENUE_HLP,
    "HyperEVM Lending (Morpho/Felix)": VENUE_LENDING,
    "Pendle Boros Margin": "Pendle Boros",
    "Free USDC Reserve": TIER_CASH,
    "Free USDC Buffer": TIER_CASH,
    "Idle USDC Buffer": TIER_CASH,
    "Cash (HIP-3 sleeve)": TIER_CASH,
    "Cash / HLP (Spot+Perp sleeve)": TIER_CASH,
    "Cash (CTA sleeve)": TIER_CASH,
    "Cash (Cross-DEX sleeve)": TIER_CASH,
    "Cash (Metamodel sleeve)": TIER_CASH,
}
_SLEEVE_VENUE_LABEL = {
    "tier0_lending_reserve": VENUE_LENDING,
    "hlp_savings_reserve": VENUE_HLP,
    "hyperevm_yield_stack": "HyperEVM Yield Stack",
    "crisis_cta": "HyperCore Perp (CTA)",
    "cross_dex_paper": "HL x Lighter/Extended",
    "cex_dex_paper": "HL x OKX/Bybit/Binance",
    "stat_arb_paper": "HyperCore Perp (Stat-Arb)",
    "metamodel_paper": "HL x CEX",
    "mm_as_sleeve": "HyperCore MM (Avellaneda-Stoikov)",
    "hip3_paper": "HIP-3 Builders",
    "spot_perp_paper": "HyperCore",
    "boros_paper": "Pendle Boros",
    "micro_alpha_paper": "HyperCore Perp (Micro-Alpha)",
    "xsec_alpha_paper": "HyperCore Perp (XSec Alpha)",
    "xs_funding_shock_paper": "HyperCore Perp (XS Funding-Shock)",
    "xs_session_vol_paper": "HyperCore Perp (XS Session/Vol)",
    "xs_clv_pressure_paper": "HyperCore Perp (XS CLV-14)",
    "xs_funding_vr_paper": "HyperCore Perp (XS Funding-VR)",
    "promoted_alpha_pool_paper": "HyperCore Perp (Promoted Pool)",
    "listing_short_paper": "HyperCore Perp (Listing Shorts)",
}


def canonical_venue(label: str) -> str:
    return _CANONICAL_VENUE.get(str(label), str(label))


def _cxd_locked_margin(cxd_doc: dict[str, Any]) -> float:
    locked_pos = sum(
        _f(p.get("margin_locked_usd"))
        if p.get("margin_locked_usd") is not None
        else (
            _f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))
            + _f(p.get("cex_notional_usd"), _f(p.get("leg_notional_usd")))
        )
        / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
        for p in (cxd_doc.get("positions") or {}).values()
        if isinstance(p, dict)
    )
    if locked_pos > 0.0:
        return locked_pos
    cxd_v = (cxd_doc.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
    return sum(
        max(0.0, _f(amt))
        for v, amt in cxd_v.items()
        if canonical_venue(str(v)) not in (TIER_CASH, VENUE_LENDING, VENUE_HLP)
    )


def _boros_locked_margin(boros_doc: dict[str, Any]) -> float:
    locked = max(0.0, _f(boros_doc.get("margin_locked_usd"), _f(boros_doc.get("collateral_used_usd"))))
    if locked > 0.0:
        return locked
    return sum(
        max(
            0.0,
            _f(
                p.get("margin_locked_usd"),
                _f(p.get("collateral_posted_usd"), _f(p.get("boros_margin_usd"), _f(p.get("notional_usd")))),
            ),
        )
        for p in (boros_doc.get("positions") or {}).values()
        if isinstance(p, dict)
    )


def _micro_alpha_locked_margin(ma_doc: dict[str, Any]) -> float:
    locked = max(0.0, _f(ma_doc.get("margin_locked_usd")))
    if locked > 0.0:
        return locked
    tot = 0.0
    for p in (ma_doc.get("positions") or {}).values():
        if isinstance(p, dict) and p.get("status") == "open":
            m = max(0.0, _f(p.get("margin_locked_usd")))
            tot += m if m > 0.0 else max(0.0, _f(p.get("notional_usd"))) * 0.25
    for sp_pos in (ma_doc.get("settlement_positions") or {}).values():
        if isinstance(sp_pos, dict):
            m = max(0.0, _f(sp_pos.get("margin_locked_usd")))
            if m > 0.0:
                tot += m
            else:
                ntl = max(0.0, _f(sp_pos.get("notional_usd")))
                h_ntl = max(0.0, _f(sp_pos.get("hedge_notional_usd"))) if bool(sp_pos.get("beta_hedged")) else 0.0
                tot += (ntl + h_ntl) * 0.25
    return tot


def _autopilot_look_through_venues(
    ap: dict[str, Any],
    sp: dict[str, Any] | None,
    h3: dict[str, Any] | None,
    cd: dict[str, Any] | None = None,
    mm: dict[str, Any] | None = None,
    cxd: dict[str, Any] | None = None,
    sa: dict[str, Any] | None = None,
    boros: dict[str, Any] | None = None,
    micro_alpha: dict[str, Any] | None = None,
    xsec_alpha: dict[str, Any] | None = None,
    xs_funding_shock: dict[str, Any] | None = None,
    xs_session_vol: dict[str, Any] | None = None,
    xs_clv_pressure: dict[str, Any] | None = None,
    xs_funding_vr: dict[str, Any] | None = None,
    books: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, float]:
    """Venue USD breakdown of the Autopilot NAV with deployed-vs-idle sleeve look-through."""
    out: dict[str, float] = {}

    def _add(label: str, usd: float) -> None:
        if usd > 0:
            key = canonical_venue(label)
            out[key] = round(out.get(key, 0.0) + usd, 2)

    def _add_sleeve_unallocated(st_doc: dict[str, Any], eq_val: float, locked_val: float, rem_usd: float) -> None:
        if rem_usd <= 0.0 or eq_val <= 0.0:
            return
        cash_info = extract_sleeve_cash_and_sweep(st_doc, eq=eq_val, locked=locked_val, tier0_apr=0.0)
        swept_val = max(0.0, _f(cash_info.get("tier0_swept_usd")))
        avail = max(0.0, eq_val - locked_val)
        if swept_val > 0.0 and avail > 0.0:
            swept_share = min(1.0, swept_val / avail)
            _add(VENUE_LENDING, rem_usd * swept_share)
            _add(TIER_CASH, rem_usd * (1.0 - swept_share))
        else:
            _add(TIER_CASH, rem_usd)

    for sleeve, alloc_raw in (ap.get("sleeve_allocations_usd") or {}).items():
        alloc = _f(alloc_raw)
        if alloc <= 0:
            continue
        if sleeve == "spot_perp_paper" and sp:
            sp_eq = _f(sp.get("equity_usd"))
            venues = (sp.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
            if sp_eq > 0 and venues:
                scale = alloc / sp_eq
                used = 0.0
                for v, amt in venues.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    _add(str(v), part)
                _add(TIER_CASH, alloc - used)
                continue
        if sleeve == "hip3_paper" and h3:
            h3_eq = _f(h3.get("equity_usd"))
            locked = sum(_f(p.get("margin_locked_usd")) for p in (h3.get("positions") or {}).values() if isinstance(p, dict))
            if h3_eq > 0:
                frac = min(1.0, max(0.0, locked / h3_eq))
                _add(_SLEEVE_VENUE_LABEL["hip3_paper"], alloc * frac)
                _add_sleeve_unallocated(h3, h3_eq, locked, alloc * (1.0 - frac))
                continue
        if sleeve == "cross_dex_paper" and cd:
            cd_eq = _f(cd.get("equity_usd"))
            locked_cd = sum(
                _f(p.get("margin_locked_usd"))
                if p.get("margin_locked_usd") is not None
                else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
                for p in (cd.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if cd_eq > 0:
                frac = min(1.0, max(0.0, locked_cd / cd_eq))
                _add(_SLEEVE_VENUE_LABEL["cross_dex_paper"], alloc * frac)
                _add_sleeve_unallocated(cd, cd_eq, locked_cd, alloc * (1.0 - frac))
                continue
        if sleeve == "cex_dex_paper" and cxd:
            cxd_eq = _f(cxd.get("equity_usd"))
            cxd_venues = (cxd.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
            if cxd_eq > 0 and cxd_venues:
                scale = alloc / cxd_eq
                used = 0.0
                for v, amt in cxd_venues.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    _add(str(v), part)
                locked_cxd = sum(max(0.0, _f(amt)) for amt in cxd_venues.values())
                _add_sleeve_unallocated(cxd, cxd_eq, locked_cxd, alloc - used)
                continue
            if cxd_eq > 0:
                locked_cxd = _cxd_locked_margin(cxd)
                frac = min(1.0, max(0.0, locked_cxd / cxd_eq))
                _add(_SLEEVE_VENUE_LABEL["cex_dex_paper"], alloc * frac)
                _add_sleeve_unallocated(cxd, cxd_eq, locked_cxd, alloc * (1.0 - frac))
                continue
        if sleeve == "stat_arb_paper" and sa:
            sa_eq = _f(sa.get("equity_usd"))
            locked_sa = sum(
                _f(p.get("margin_locked_usd"))
                for p in (sa.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if sa_eq > 0:
                frac = min(1.0, max(0.0, locked_sa / sa_eq))
                _add(_SLEEVE_VENUE_LABEL["stat_arb_paper"], alloc * frac)
                _add_sleeve_unallocated(sa, sa_eq, locked_sa, alloc * (1.0 - frac))
                continue
        if sleeve == "boros_paper" and boros:
            b_eq = _f(boros.get("equity_usd"))
            if b_eq > 0:
                locked_b = _boros_locked_margin(boros)
                frac = min(1.0, max(0.0, locked_b / b_eq))
                _add(_SLEEVE_VENUE_LABEL["boros_paper"], alloc * frac)
                _add_sleeve_unallocated(boros, b_eq, locked_b, alloc * (1.0 - frac))
                continue
        if sleeve == "micro_alpha_paper" and micro_alpha:
            ma_eq = _f(micro_alpha.get("equity_usd"))
            if ma_eq > 0:
                locked_ma = _micro_alpha_locked_margin(micro_alpha)
                frac = min(1.0, max(0.0, locked_ma / ma_eq))
                _add(_SLEEVE_VENUE_LABEL["micro_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated(micro_alpha, ma_eq, locked_ma, alloc * (1.0 - frac))
                continue
        if sleeve == "xsec_alpha_paper" and xsec_alpha:
            xs_eq = _f(xsec_alpha.get("equity_usd"))
            if xs_eq > 0:
                locked_xs = max(0.0, _f(xsec_alpha.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xs / xs_eq))
                _add(_SLEEVE_VENUE_LABEL["xsec_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated(xsec_alpha, xs_eq, locked_xs, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_funding_shock_paper" and xs_funding_shock:
            xsfs_eq = _f(xs_funding_shock.get("equity_usd"))
            if xsfs_eq > 0:
                locked_xsfs = max(0.0, _f(xs_funding_shock.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfs / xsfs_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_funding_shock_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_funding_shock, xsfs_eq, locked_xsfs, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_session_vol_paper" and xs_session_vol:
            xssv_eq = _f(xs_session_vol.get("equity_usd"))
            if xssv_eq > 0:
                locked_xssv = max(0.0, _f(xs_session_vol.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xssv / xssv_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_session_vol_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_session_vol, xssv_eq, locked_xssv, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_clv_pressure_paper" and xs_clv_pressure:
            xsclv_eq = _f(xs_clv_pressure.get("equity_usd"))
            if xsclv_eq > 0:
                locked_xsclv = max(0.0, _f(xs_clv_pressure.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsclv / xsclv_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_clv_pressure_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_clv_pressure, xsclv_eq, locked_xsclv, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_funding_vr_paper" and xs_funding_vr:
            xsfvr_eq = _f(xs_funding_vr.get("equity_usd"))
            if xsfvr_eq > 0:
                locked_xsfvr = max(0.0, _f(xs_funding_vr.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfvr / xsfvr_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_funding_vr_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_funding_vr, xsfvr_eq, locked_xsfvr, alloc * (1.0 - frac))
                continue
        if sleeve == "metamodel_paper" and mm:
            mm_gross = sum(
                metamodel_position_gross(p)
                for p in (mm.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            frac = min(1.0, max(0.0, mm_gross / 2.0))
            _add(_SLEEVE_VENUE_LABEL["metamodel_paper"], alloc * frac)
            _add(TIER_CASH, alloc * (1.0 - frac))
            continue
        if sleeve == "crisis_cta":
            from hl_quant.hl_telemetry_diagnostics import _cta_idle_cash_and_swept_tier0

            weights = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
            gross_w = sum(abs(_f(w)) for w in weights.values() if abs(_f(w)) > 0)
            frac = min(1.0, max(0.0, gross_w))
            _add(_SLEEVE_VENUE_LABEL["crisis_cta"], alloc * frac)
            cta_swept_t0, cta_unswept_cash = _cta_idle_cash_and_swept_tier0(ap, alloc)
            if cta_swept_t0 > 0.0:
                _add(VENUE_LENDING, cta_swept_t0)
            if cta_unswept_cash > 0.0:
                _add(TIER_CASH, cta_unswept_cash)
            continue
        # Any other book the caller read (the promoted pool, listing shorts): margin deployed, the rest idle.
        book = (books or {}).get(str(sleeve))
        if book and (book_eq := _f(book.get("equity_usd"))) > 0:
            locked_book = max(0.0, _f(book.get("margin_locked_usd")))
            frac = min(1.0, locked_book / book_eq)
            _add(_SLEEVE_VENUE_LABEL.get(str(sleeve), str(sleeve)), alloc * frac)
            _add_sleeve_unallocated(book, book_eq, locked_book, alloc * (1.0 - frac))
            continue
        _add(_SLEEVE_VENUE_LABEL.get(str(sleeve), str(sleeve)), alloc)
    return out


def _autopilot_look_through_tiers(
    ap: dict[str, Any],
    sp: dict[str, Any] | None,
    h3: dict[str, Any] | None,
    cd: dict[str, Any] | None = None,
    mm: dict[str, Any] | None = None,
    sa: dict[str, Any] | None = None,
    cxd: dict[str, Any] | None = None,
    boros: dict[str, Any] | None = None,
    micro_alpha: dict[str, Any] | None = None,
    xsec_alpha: dict[str, Any] | None = None,
    xs_funding_shock: dict[str, Any] | None = None,
    xs_session_vol: dict[str, Any] | None = None,
    xs_clv_pressure: dict[str, Any] | None = None,
    xs_funding_vr: dict[str, Any] | None = None,
    books: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, float]:
    """Asset-tier USD breakdown of the Autopilot NAV (sums to its sleeve allocations)."""
    out: dict[str, float] = {}

    def _add(label: str, usd: float) -> None:
        if usd > 0:
            key = canonical_tier(label)
            out[key] = round(out.get(key, 0.0) + usd, 2)

    def _add_sleeve_unallocated_tier(
        st_doc: dict[str, Any], eq_val: float, locked_val: float, rem_usd: float, cash_label: str
    ) -> None:
        if rem_usd <= 0.0 or eq_val <= 0.0:
            return
        cash_info = extract_sleeve_cash_and_sweep(st_doc, eq=eq_val, locked=locked_val, tier0_apr=0.0)
        swept_val = max(0.0, _f(cash_info.get("tier0_swept_usd")))
        avail = max(0.0, eq_val - locked_val)
        if swept_val > 0.0 and avail > 0.0:
            swept_share = min(1.0, swept_val / avail)
            _add(TIER_LENDING, rem_usd * swept_share)
            _add(cash_label, rem_usd * (1.0 - swept_share))
        else:
            _add(cash_label, rem_usd)

    for sleeve, alloc_raw in (ap.get("sleeve_allocations_usd") or {}).items():
        alloc = _f(alloc_raw)
        if alloc <= 0:
            continue
        if sleeve == "spot_perp_paper" and sp:
            sp_eq = _f(sp.get("equity_usd"))
            tiers = (sp.get("risk_telemetry") or {}).get("asset_tier_breakdown_usd") or {}
            if sp_eq > 0 and tiers:
                scale = alloc / sp_eq
                used = 0.0
                for t, amt in tiers.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    _add(str(t), part)
                _add("Cash / HLP (Spot+Perp sleeve)", alloc - used)
                continue
        if sleeve == "hip3_paper" and h3:
            h3_eq = _f(h3.get("equity_usd"))
            locked = sum(_f(p.get("margin_locked_usd")) for p in (h3.get("positions") or {}).values() if isinstance(p, dict))
            if h3_eq > 0:
                frac = min(1.0, max(0.0, locked / h3_eq))
                _add(_SLEEVE_TIER_LABEL["hip3_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(h3, h3_eq, locked, alloc * (1.0 - frac), "Cash (HIP-3 sleeve)")
                continue
        if sleeve == "cross_dex_paper" and cd:
            cd_eq = _f(cd.get("equity_usd"))
            locked_cd = sum(
                _f(p.get("margin_locked_usd"))
                if p.get("margin_locked_usd") is not None
                else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
                for p in (cd.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if cd_eq > 0:
                frac = min(1.0, max(0.0, locked_cd / cd_eq))
                _add(_SLEEVE_TIER_LABEL["cross_dex_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(cd, cd_eq, locked_cd, alloc * (1.0 - frac), "Cash (Cross-DEX sleeve)")
                continue
        if sleeve == "cex_dex_paper" and cxd:
            cxd_eq = _f(cxd.get("equity_usd"))
            cxd_venues = (cxd.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
            if cxd_eq > 0 and cxd_venues:
                scale = alloc / cxd_eq
                used = 0.0
                for v, amt in cxd_venues.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    cv = canonical_venue(str(v))
                    if cv == VENUE_LENDING:
                        _add(TIER_LENDING, part)
                    elif cv == VENUE_HLP:
                        _add(TIER_HLP, part)
                    elif cv == TIER_CASH:
                        _add(TIER_CASH, part)
                    else:
                        _add(_SLEEVE_TIER_LABEL["cex_dex_paper"], part)
                locked_cxd = sum(max(0.0, _f(amt)) for amt in cxd_venues.values())
                _add_sleeve_unallocated_tier(cxd, cxd_eq, locked_cxd, alloc - used, TIER_CASH)
                continue
            if cxd_eq > 0:
                locked_cxd = _cxd_locked_margin(cxd)
                frac = min(1.0, max(0.0, locked_cxd / cxd_eq))
                _add(_SLEEVE_TIER_LABEL["cex_dex_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(cxd, cxd_eq, locked_cxd, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "stat_arb_paper" and sa:
            sa_eq = _f(sa.get("equity_usd"))
            locked_sa = sum(
                _f(p.get("margin_locked_usd"))
                for p in (sa.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if sa_eq > 0:
                frac = min(1.0, max(0.0, locked_sa / sa_eq))
                _add(_SLEEVE_TIER_LABEL["stat_arb_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(sa, sa_eq, locked_sa, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "boros_paper" and boros:
            b_eq = _f(boros.get("equity_usd"))
            if b_eq > 0:
                locked_b = _boros_locked_margin(boros)
                frac = min(1.0, max(0.0, locked_b / b_eq))
                _add(_SLEEVE_TIER_LABEL["boros_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(boros, b_eq, locked_b, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "micro_alpha_paper" and micro_alpha:
            ma_eq = _f(micro_alpha.get("equity_usd"))
            if ma_eq > 0:
                locked_ma = _micro_alpha_locked_margin(micro_alpha)
                frac = min(1.0, max(0.0, locked_ma / ma_eq))
                _add(_SLEEVE_TIER_LABEL["micro_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(micro_alpha, ma_eq, locked_ma, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xsec_alpha_paper" and xsec_alpha:
            xs_eq = _f(xsec_alpha.get("equity_usd"))
            if xs_eq > 0:
                locked_xs = max(0.0, _f(xsec_alpha.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xs / xs_eq))
                _add(_SLEEVE_TIER_LABEL["xsec_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xsec_alpha, xs_eq, locked_xs, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_funding_shock_paper" and xs_funding_shock:
            xsfs_eq = _f(xs_funding_shock.get("equity_usd"))
            if xsfs_eq > 0:
                locked_xsfs = max(0.0, _f(xs_funding_shock.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfs / xsfs_eq))
                _add(_SLEEVE_TIER_LABEL["xs_funding_shock_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_funding_shock, xsfs_eq, locked_xsfs, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_session_vol_paper" and xs_session_vol:
            xssv_eq = _f(xs_session_vol.get("equity_usd"))
            if xssv_eq > 0:
                locked_xssv = max(0.0, _f(xs_session_vol.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xssv / xssv_eq))
                _add(_SLEEVE_TIER_LABEL["xs_session_vol_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_session_vol, xssv_eq, locked_xssv, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_clv_pressure_paper" and xs_clv_pressure:
            xsclv_eq = _f(xs_clv_pressure.get("equity_usd"))
            if xsclv_eq > 0:
                locked_xsclv = max(0.0, _f(xs_clv_pressure.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsclv / xsclv_eq))
                _add(_SLEEVE_TIER_LABEL["xs_clv_pressure_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_clv_pressure, xsclv_eq, locked_xsclv, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_funding_vr_paper" and xs_funding_vr:
            xsfvr_eq = _f(xs_funding_vr.get("equity_usd"))
            if xsfvr_eq > 0:
                locked_xsfvr = max(0.0, _f(xs_funding_vr.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfvr / xsfvr_eq))
                _add(_SLEEVE_TIER_LABEL["xs_funding_vr_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_funding_vr, xsfvr_eq, locked_xsfvr, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "metamodel_paper" and mm:
            mm_gross = sum(
                metamodel_position_gross(p)
                for p in (mm.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            # Each 2-leg neutral unit (HL + CEX) at 2x per-leg margin locks ~50% of gross notional as cash margin.
            frac = min(1.0, max(0.0, mm_gross / 2.0))
            _add(_SLEEVE_TIER_LABEL["metamodel_paper"], alloc * frac)
            _add("Cash (Metamodel sleeve)", alloc * (1.0 - frac))
            continue
        if sleeve == "crisis_cta":
            # Look through CTA weights (fractions of the CTA allocation): gold shorts are not crypto,
            # and the unlevered remainder of the sleeve is idle cash, not directional exposure.
            weights = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
            abs_w = {str(c).upper(): abs(_f(w)) for c, w in weights.items() if abs(_f(w)) > 0}
            gross_w = sum(abs_w.values())
            # Levered CTA (gross > 1x) cannot exceed the sleeve's NAV in a concentration table:
            # scale the whole asset mix proportionally (order-independent), no residual cash.
            scale = alloc * (1.0 / gross_w if gross_w > 1.0 else 1.0)
            used = 0.0
            for coin, w in abs_w.items():
                exp = w * scale
                used += exp
                if coin in _GOLD_COINS:
                    cta_tier = TIER_GOLD
                elif ":" in coin or coin in {"NVDA", "MU", "TSLA", "AAPL", "COIN", "MSTR"}:
                    cta_tier = "Equities RWA (HIP-3 CTA)"
                else:
                    cta_tier = TIER_CTA_CRYPTO
                _add(cta_tier, exp)
            from hl_quant.hl_telemetry_diagnostics import _cta_idle_cash_and_swept_tier0

            cta_swept_t0, cta_unswept_cash = _cta_idle_cash_and_swept_tier0(ap, alloc)
            uninvested_rem = max(0.0, alloc - used)
            swept_part = min(uninvested_rem, cta_swept_t0)
            if swept_part > 0.0:
                _add(TIER_LENDING, swept_part)
            cash_part = max(0.0, uninvested_rem - swept_part)
            if cash_part > 0.0:
                _add("Cash (CTA sleeve)", cash_part)
            continue
        book = (books or {}).get(str(sleeve))
        if book and (book_eq := _f(book.get("equity_usd"))) > 0:
            locked_book = max(0.0, _f(book.get("margin_locked_usd")))
            frac = min(1.0, locked_book / book_eq)
            _add(_SLEEVE_TIER_LABEL.get(str(sleeve), str(sleeve)), alloc * frac)
            _add_sleeve_unallocated_tier(book, book_eq, locked_book, alloc * (1.0 - frac), TIER_CASH)
            continue
        _add(_SLEEVE_TIER_LABEL.get(str(sleeve), str(sleeve)), alloc)
    return out


def metamodel_position_gross(pos: dict[str, Any]) -> float:
    """Gross weight of one metamodel position: |HL| + sum of |per-venue CEX legs|.

    ``cex_weight`` is the *signed* sum of the venue legs, so opposing Bybit/Binance legs would
    cancel; it is used only for legacy states without ``cex_legs``.
    """
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_gross = sum(abs(_f(w)) for w in legs.values())
    else:
        cex_gross = abs(_f(pos.get("cex_weight")))
    return abs(_f(pos.get("hl_weight"))) + cex_gross



def extract_sleeve_cash_and_sweep(
    st: dict[str, Any],
    *,
    eq: float,
    locked: float,
    tier0_apr: float,
) -> dict[str, Any]:
    """Extract unified HLP/Tier-0 swept cash, reserve yield, and uninvested idle cash drag for any paper sleeve."""
    eq_v = max(0.0, _f(eq))
    locked_v = max(0.0, _f(locked))
    hlp_res = max(0.0, _f(st.get("hlp_reserve_usd")))
    avail_cash = max(0.0, eq_v - locked_v - hlp_res)

    explicit_swept = 0.0
    has_explicit_swept_key = False
    for key in (
        "swept_treasury_usd",
        "swept_to_treasury_usd",
        "pooled_treasury_usd",
        "tier0_reserve_usd",
        "reserve_swept_usd",
        "idle_cash_swept_usd",
    ):
        if key in st and st.get(key) is not None:
            val = _f(st.get(key), -1.0)
            if val >= 0.0:
                has_explicit_swept_key = True
                if val > explicit_swept:
                    explicit_swept = val

    reserve_yield_usd = max(
        0.0,
        _f(st.get("reserve_yield_usd")),
        _f(st.get("idle_cash_yield_usd")),
        _f(st.get("cum_idle_yield_usd")),
        _f(st.get("cum_tier0_lending_yield_usd")),
    )
    reserve_apr_pct = max(
        0.0,
        _f(st.get("reserve_apr_pct")),
        _f(st.get("treasury_lending_apr_pct")),
        _f(st.get("idle_cash_lending_apr_pct")),
    )
    if st.get("reserve_sweep_enabled") is not None:
        sweep_enabled = bool(st.get("reserve_sweep_enabled"))
    else:
        sweep_enabled = bool(
            explicit_swept > 0.0
            or reserve_yield_usd > 0.0
            or reserve_apr_pct > 0.0
            or bool(st.get("in_centralized_treasury"))
        )

    if explicit_swept > 0.0:
        tier0_swept = min(avail_cash, explicit_swept)
    elif sweep_enabled and not has_explicit_swept_key:
        hot_buf = max(0.0, _f(st.get("margin_buffer_usd")))
        raw_idle = st.get("idle_cash_usd")
        raw_free_col = st.get("free_collateral_usd")
        if raw_idle is not None and math.isfinite(_f(raw_idle, float("nan"))):
            swept_cand = max(0.0, _f(raw_idle))
        elif raw_free_col is not None and math.isfinite(_f(raw_free_col, float("nan"))):
            swept_cand = max(0.0, _f(raw_free_col))
        else:
            swept_cand = max(0.0, avail_cash - hot_buf)
        tier0_swept = min(avail_cash, swept_cand)
    else:
        tier0_swept = 0.0

    residual_after_sweep = max(0.0, avail_cash - tier0_swept)
    raw_free = st.get("free_cash_usd")
    free_opt = _f(raw_free, float("nan")) if raw_free is not None else float("nan")
    if math.isfinite(free_opt):
        if tier0_swept > 0.0:
            uninvested = min(max(0.0, free_opt), residual_after_sweep)
        else:
            uninvested = max(0.0, free_opt)
    else:
        uninvested = residual_after_sweep

    eff_reserve_apr = reserve_apr_pct if reserve_apr_pct > 0.0 else (tier0_apr if tier0_swept > 0.0 else 0.0)
    uninvested_pct = round((uninvested / eq_v) * 100.0, 2) if eq_v > 0.0 else 0.0
    foregone_daily = round(uninvested * (tier0_apr / 100.0) / 365.0, 4)
    return {
        "hlp_reserve_usd": round(hlp_res, 2),
        "tier0_swept_usd": round(tier0_swept, 2),
        "hlp_or_tier0_swept_usd": round(hlp_res + tier0_swept, 2),
        "uninvested_cash_usd": round(uninvested, 2),
        "uninvested_cash_pct": uninvested_pct,
        "deployed_usd": round(locked_v, 2),
        "foregone_tier0_yield_usd_per_day": foregone_daily,
        "idle_cash_drag_usd_per_day": foregone_daily,
        "reserve_sweep_enabled": bool(sweep_enabled or tier0_swept > 0.0 or hlp_res > 0.0),
        "reserve_apr_pct": round(eff_reserve_apr, 2),
        "reserve_yield_usd": round(reserve_yield_usd, 4),
    }
