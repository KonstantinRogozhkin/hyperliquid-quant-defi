"""Capital Efficiency, Yield-Bearing Perp Margin Collateral & Portfolio Stress Audit.

Models haircut-adjusted collateral yield on actively locked perpetual futures margin
without double-counting idle Tier-0 swept reserves or HLP vault capital:

- **HyperCore Perp Margin Pool** (``stat_arb_paper``, ``xsec_alpha_paper``,
  ``micro_alpha_paper``, ``crisis_cta`` locked leg):
  - ``USDH`` / Tokenized T-Bills (``USTB``/``USYC``): 4% collateral haircut (96% credit).
  - ``sUSDe`` yield margin: 15% collateral haircut (85% credit), hard-capped at
    ``<= max_susde_nav_share`` (default 15% of total portfolio NAV) and automatically
    de-risked if stressed maintenance-margin coverage falls below ``min_stressed_mmr_coverage``.
- **External CEX Margin Pool** (``cex_dex_paper`` CEX half of locked margin):
  - ``Binance BFUSD`` / ``Bybit USDe`` / ``OKX USDG``: 5% collateral haircut (95% credit),
    0% borrow cost.

Also provides deterministic 3-regime (Bear / Base / Bull) and 4-stress-scenario
(``-35%`` Flash Crash, JELLYJELLY ``-5%`` HLP shock, ``-5%`` ``sUSDe`` depeg,
``-4%`` Stat-Arb/XSec quant-quake) portfolio verification audits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

HOURS_PER_YEAR = 8_760.0
HARD_MAX_SUSDE_NAV_SHARE = 0.15  # Hard institutional ceiling on portfolio-wide sUSDe exposure (<= 15% NAV)

HYPERCORE_MARGIN_SLEEVES = frozenset(
    {
        "stat_arb_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "micro_alpha_paper",
        "crisis_cta",
    }
)
CEX_MARGIN_SLEEVES = frozenset({"cex_dex_paper"})


def _f(v: object, default: float = 0.0) -> float:
    if isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


@dataclass(frozen=True, slots=True)
class YieldCollateralConfig:
    """Configuration for haircutted yield-bearing perp margin collateral."""

    usdh_tbill_apr_pct: float = 2.55  # Honest live HyperCore native USDC earn / T-Bill benchmark
    usdh_tbill_haircut: float = 0.04
    susde_apr_pct: float = 5.14  # Honest live Ethena sUSDe benchmark (hard-capped <= 15% NAV)
    susde_haircut: float = 0.15
    susde_target_hc_share: float = 0.50  # Up to 50% of HyperCore locked margin before NAV cap
    max_susde_nav_share: float = 0.15  # Hard portfolio-wide cap on sUSDe exposure (<= 15% NAV)
    cex_yield_margin_apr_pct: float = 7.0  # Binance BFUSD / Bybit USDe / OKX USDG
    cex_yield_margin_haircut: float = 0.05
    cex_leg_margin_share: float = 0.50  # Half of CEXxDEX locked margin sits on CEX venue
    maintenance_margin_rate: float = 0.025  # 2.5% cross-margin MMR
    stress_susde_depeg_pct: float = 0.05  # -5% simultaneous sUSDe depeg stress
    stress_active_dd_pct: float = 0.045  # -4.5% simultaneous active sleeve drawdown stress
    min_stressed_mmr_coverage: float = 4.0  # Require >= 4.0x MMR coverage under simultaneous stress
    soft_margin_util_cap: float = 0.55  # De-risk sUSDe above 55% total margin utilization
    hard_margin_util_cap: float = 0.70  # Hard risk-entry circuit-breaker ceiling

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class YieldCollateralLayerResult:
    """Computed haircutted collateral allocation, stress guard state, and per-sleeve yield."""

    portfolio_nav_usd: float
    total_locked_margin_usd: float
    margin_utilization_pct: float
    hc_locked_margin_usd: float
    recycled_hc_margin_usd: float
    net_hc_collateral_margin_usd: float
    cex_locked_margin_usd: float
    usdh_tbill_usd: float
    susde_usd: float
    cex_yield_margin_usd: float
    raw_collateral_usd: float
    post_haircut_margin_credit_usd: float
    effective_haircut_pct: float
    est_gross_notional_usd: float
    maintenance_margin_usd: float
    stressed_margin_credit_usd: float
    stressed_mmr_coverage_x: float
    liquidation_guard_active: bool
    hard_margin_cap_breached: bool
    blended_margin_yield_apr_pct: float
    portfolio_incremental_apr_pct: float
    per_sleeve_incremental_apr_pct: dict[str, float]
    per_sleeve_locked_margin_usd: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_yield_collateral_layer(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    portfolio_nav_usd: float | None = None,
    cta_idle_collateral_share: float = 0.0,
    cta_gross_leverage: float = 0.0,
    freed_hc_margin_usd: float = 0.0,
    cfg: YieldCollateralConfig = YieldCollateralConfig(),
) -> YieldCollateralLayerResult:
    """Compute haircutted yield-bearing margin allocation and liquidation stress guard.

    Strictly operates ONLY on actively locked perp margin (``alloc_usd[s] * deployed_frac``
    for perp sleeves, and ``alloc_usd["crisis_cta"] * (1 - cta_idle_collateral_share)``
    for CTA), minus any ``freed_hc_margin_usd`` recycled into Tier-0 lending via cross-sleeve
    margin netting, so NO dollar ever earns both collateral yield and Tier-0 lending yield.
    """
    nav = max(
        _f(portfolio_nav_usd, 0.0) if portfolio_nav_usd is not None else sum(max(0.0, _f(v)) for v in alloc_usd.values()),
        1.0,
    )

    hc_locked_by_sleeve: dict[str, float] = {}
    cex_locked_by_sleeve: dict[str, float] = {}
    all_locked_by_sleeve: dict[str, float] = {}
    est_gross_notional = 0.0

    for s_name, raw_alloc in alloc_usd.items():
        s_alloc = max(0.0, _f(raw_alloc))
        if s_alloc <= 0.0:
            continue
        info = sleeves.get(s_name) or {}
        if s_name == "crisis_cta":
            idle_sh = max(0.0, min(1.0, _f(cta_idle_collateral_share, 0.0)))
            locked_u = s_alloc * max(0.0, 1.0 - idle_sh)
            lev_u = max(0.0, _f(cta_gross_leverage, 0.0))
            if locked_u > 0.0:
                hc_locked_by_sleeve[s_name] = locked_u
                all_locked_by_sleeve[s_name] = locked_u
            est_gross_notional += s_alloc * lev_u
        elif s_name in HYPERCORE_MARGIN_SLEEVES:
            dep_f = max(0.0, min(1.0, _f(info.get("deployed_frac"), 0.0)))
            locked_u = s_alloc * dep_f
            lev_u = max(dep_f, _f(info.get("leverage"), dep_f * 2.0))
            if locked_u > 0.0:
                hc_locked_by_sleeve[s_name] = locked_u
                all_locked_by_sleeve[s_name] = locked_u
            est_gross_notional += s_alloc * lev_u
        elif s_name in CEX_MARGIN_SLEEVES:
            dep_f = max(0.0, min(1.0, _f(info.get("deployed_frac"), 0.0)))
            locked_u = s_alloc * dep_f
            lev_u = max(dep_f, _f(info.get("leverage"), dep_f * 2.0))
            if locked_u > 0.0:
                cex_locked_by_sleeve[s_name] = locked_u
                all_locked_by_sleeve[s_name] = locked_u
            est_gross_notional += s_alloc * lev_u
        elif s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
            dep_f = max(0.0, min(1.0, _f(info.get("deployed_frac"), 0.0)))
            locked_u = s_alloc * dep_f
            if locked_u > 0.0:
                all_locked_by_sleeve[s_name] = locked_u

    hc_locked = sum(hc_locked_by_sleeve.values())
    cex_locked = sum(cex_locked_by_sleeve.values())
    total_locked = sum(all_locked_by_sleeve.values())
    # Deduct standing cross-sleeve freed margin recycled into Tier-0 so no dollar earns both
    # perp-margin collateral yield AND Tier-0 lending yield.
    recycled_hc = min(max(0.0, _f(freed_hc_margin_usd, 0.0)), 0.50 * hc_locked)
    net_hc_locked = max(0.0, hc_locked - recycled_hc)
    hc_retain_mult = (net_hc_locked / hc_locked) if hc_locked > 1e-9 else 0.0
    net_hc_locked_by_sleeve = {k: v * hc_retain_mult for k, v in hc_locked_by_sleeve.items()}

    eff_total_locked = max(0.0, total_locked - recycled_hc)
    margin_util = eff_total_locked / nav
    hard_cap_breached = margin_util > max(0.05, float(cfg.hard_margin_util_cap))

    # 1. Proposed collateral split before stress check (hard ceiling HARD_MAX_SUSDE_NAV_SHARE = 15% NAV)
    susde_cap_usd = max(0.0, min(HARD_MAX_SUSDE_NAV_SHARE, float(cfg.max_susde_nav_share))) * nav
    susde_target_sh = max(0.0, min(1.0, float(cfg.susde_target_hc_share)))
    susde_usd = min(net_hc_locked * susde_target_sh, susde_cap_usd)
    usdh_usd = max(0.0, net_hc_locked - susde_usd)
    cex_leg_sh = max(0.0, min(1.0, float(cfg.cex_leg_margin_share)))
    cex_yield_usd = cex_locked * cex_leg_sh
    cex_hl_side_usd = max(0.0, cex_locked - cex_yield_usd)

    # 2. Liquidation buffer stress guard (simultaneous -5% sUSDe depeg + -4.5% active drawdown)
    usdh_h = max(0.0, min(0.50, float(cfg.usdh_tbill_haircut)))
    susde_h = max(0.0, min(0.50, float(cfg.susde_haircut)))
    cex_h = max(0.0, min(0.50, float(cfg.cex_yield_margin_haircut)))
    mmr_rate = max(0.005, float(cfg.maintenance_margin_rate))
    mmr_usd = est_gross_notional * mmr_rate

    def _eval_stress(s_usd: float, u_usd: float) -> tuple[float, float, float]:
        # Pool backing perp margin = locked yield-collateral + unencumbered reserve cash on HyperCore
        # For conservative single-pool stress, measure post-haircut credit of perp margin pool + reserve buffer
        unencumbered_buf = max(0.0, nav - eff_total_locked) * 0.25
        credit = (
            u_usd * (1.0 - usdh_h)
            + s_usd * (1.0 - susde_h)
            + cex_yield_usd * (1.0 - cex_h)
            + cex_hl_side_usd
            + unencumbered_buf
        )
        stress_loss = s_usd * max(0.0, float(cfg.stress_susde_depeg_pct)) + eff_total_locked * max(
            0.0, float(cfg.stress_active_dd_pct)
        )
        stressed_credit = max(0.0, credit - stress_loss)
        cov = (stressed_credit / mmr_usd) if mmr_usd > 1e-6 else 99.0
        return credit, stressed_credit, cov

    credit_usd, stressed_credit_usd, stressed_cov = _eval_stress(susde_usd, usdh_usd)
    liquidation_guard_active = bool(
        margin_util > max(0.05, float(cfg.soft_margin_util_cap))
        or (mmr_usd > 1e-6 and stressed_cov < max(1.0, float(cfg.min_stressed_mmr_coverage)))
    )
    if liquidation_guard_active and susde_usd > 0.0:
        # Automatically de-risk sUSDe into lower-haircut USDH/T-Bills when stress buffer tightens
        usdh_usd = net_hc_locked
        susde_usd = 0.0
        credit_usd, stressed_credit_usd, stressed_cov = _eval_stress(susde_usd, usdh_usd)

    raw_yield_collat = usdh_usd + susde_usd + cex_yield_usd
    hc_yield_apr = (
        (usdh_usd * max(0.0, float(cfg.usdh_tbill_apr_pct)) + susde_usd * max(0.0, float(cfg.susde_apr_pct)))
        / net_hc_locked
        if net_hc_locked > 1e-6
        else 0.0
    )
    # Only the CEX half of CEXxDEX locked margin earns BFUSD/USDe; the HL half earns USDH/T-Bill rate
    cex_pool_apr = (
        cex_leg_sh * max(0.0, float(cfg.cex_yield_margin_apr_pct))
        + (1.0 - cex_leg_sh) * max(0.0, float(cfg.usdh_tbill_apr_pct))
        if cex_locked > 1e-6
        else 0.0
    )

    per_sleeve_inc_apr: dict[str, float] = {}
    total_annual_yield_usd = 0.0
    for s_name, locked_u in net_hc_locked_by_sleeve.items():
        s_alloc = max(1e-6, _f(alloc_usd.get(s_name)))
        annual_u = locked_u * (hc_yield_apr / 100.0)
        total_annual_yield_usd += annual_u
        per_sleeve_inc_apr[s_name] = round((annual_u / s_alloc) * 100.0, 4)
    for s_name, locked_u in cex_locked_by_sleeve.items():
        s_alloc = max(1e-6, _f(alloc_usd.get(s_name)))
        annual_u = locked_u * (cex_pool_apr / 100.0)
        total_annual_yield_usd += annual_u
        per_sleeve_inc_apr[s_name] = round((annual_u / s_alloc) * 100.0, 4)

    eligible_locked_tot = net_hc_locked + cex_locked
    blended_margin_apr = (total_annual_yield_usd / eligible_locked_tot * 100.0) if eligible_locked_tot > 1e-6 else 0.0
    portfolio_inc_apr = (total_annual_yield_usd / nav) * 100.0
    eff_haircut_pct = (
        ((usdh_usd * usdh_h + susde_usd * susde_h + cex_yield_usd * cex_h) / raw_yield_collat * 100.0)
        if raw_yield_collat > 1e-6
        else 0.0
    )

    return YieldCollateralLayerResult(
        portfolio_nav_usd=round(nav, 2),
        total_locked_margin_usd=round(eff_total_locked, 2),
        margin_utilization_pct=round(margin_util * 100.0, 2),
        hc_locked_margin_usd=round(hc_locked, 2),
        recycled_hc_margin_usd=round(recycled_hc, 2),
        net_hc_collateral_margin_usd=round(net_hc_locked, 2),
        cex_locked_margin_usd=round(cex_locked, 2),
        usdh_tbill_usd=round(usdh_usd, 2),
        susde_usd=round(susde_usd, 2),
        cex_yield_margin_usd=round(cex_yield_usd, 2),
        raw_collateral_usd=round(raw_yield_collat, 2),
        post_haircut_margin_credit_usd=round(credit_usd, 2),
        effective_haircut_pct=round(eff_haircut_pct, 2),
        est_gross_notional_usd=round(est_gross_notional, 2),
        maintenance_margin_usd=round(mmr_usd, 2),
        stressed_margin_credit_usd=round(stressed_credit_usd, 2),
        stressed_mmr_coverage_x=round(min(99.0, stressed_cov), 2),
        liquidation_guard_active=liquidation_guard_active,
        hard_margin_cap_breached=hard_cap_breached,
        blended_margin_yield_apr_pct=round(blended_margin_apr, 4),
        portfolio_incremental_apr_pct=round(portfolio_inc_apr, 4),
        per_sleeve_incremental_apr_pct=per_sleeve_inc_apr,
        per_sleeve_locked_margin_usd={k: round(v, 2) for k, v in all_locked_by_sleeve.items()},
    )


def run_portfolio_regime_and_stress_audit(
    *,
    nav_usd: float = 250_000.0,
    hlp_weight: float = 0.25,
    susde_nav_share: float = 0.15,
    usdh_nav_share: float = 0.18,
    tier0_nav_share: float = 0.17,
    cex_yield_nav_share: float = 0.15,
    ext_split_nav_share: float = 0.10,
    stat_arb_gross_x: float = 0.80,
    xsec_alpha_gross_x: float = 0.45,
    cex_dex_gross_x: float = 0.40,
    hip3_gross_x: float = 0.20,
    cross_dex_gross_x: float = 0.15,
    micro_alpha_gross_x: float = 0.10,
    cta_gross_x: float = 0.15,  # User-authorized 10% NAV directional cap @ 1.5x internal lev
    live_alpha_haircut: float = 0.72,
    netting_uplift_apr_pct: float = 1.10,
    mgmt_fee_active_pct: float = 1.0,
    perf_fee_excess_pct: float = 10.0,
    rebal_drag_apr_pct: float = 0.25,
) -> dict[str, Any]:
    """Deterministic 3-regime (Bear/Base/Bull) & adversarial stress portfolio verification audit.

    Uses live-haircutted empirically backtested sleeve yields, honest live collateral rates
    (HyperCore native earn 2.55%, sUSDe 5.14%), the user-authorized ``<= 10%`` Crisis-CTA v3
    directional cap (``0.15x`` gross), ``<= 15%`` ``sUSDe`` cap, and Tier-0 alpha-only
    performance fee hurdle.
    """
    nav = max(1.0, _f(nav_usd, 250_000.0))
    hc = max(0.1, min(1.0, _f(live_alpha_haircut, 0.72)))
    eff_susde_w = min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, _f(susde_nav_share)))
    eff_usdh_w = max(0.0, _f(usdh_nav_share)) + max(0.0, _f(susde_nav_share) - eff_susde_w)

    # Regime assumptions: (base_rates, sleeve_gross_apr_before_haircut)
    regime_specs: dict[str, dict[str, Any]] = {
        "bear": {
            "tier0": 4.8,
            "hlp_net": 9.2,
            "usdh": 2.55,
            "susde": 5.14,
            "cex_margin": 4.5,
            "ext_split": 2.4,
            "stat_arb": 9.5,
            "xsec_alpha": 10.0,
            "cex_dex": 4.8,
            "hip3": 7.5,
            "cross_dex": 5.5,
            "micro_alpha": 10.0,
            "cta": 22.0,
            "netting_scale": 0.80,
        },
        "base": {
            "tier0": 5.8,
            "hlp_net": 13.5,
            "usdh": 2.55,
            "susde": 5.14,
            "cex_margin": 7.0,
            "ext_split": 2.9,
            "stat_arb": 13.5,
            "xsec_alpha": 13.5,
            "cex_dex": 9.8,
            "hip3": 10.8,
            "cross_dex": 8.8,
            "micro_alpha": 14.0,
            "cta": 16.5,
            "netting_scale": 1.00,
        },
        "bull": {
            "tier0": 8.5,
            "hlp_net": 17.3,
            "usdh": 3.5,
            "susde": 11.0,
            "cex_margin": 11.5,
            "ext_split": 4.25,
            "stat_arb": 16.5,
            "xsec_alpha": 17.0,
            "cex_dex": 17.5,
            "hip3": 13.0,
            "cross_dex": 14.5,
            "micro_alpha": 20.0,
            "cta": 16.0,
            "netting_scale": 1.15,
        },
    }

    active_gross_x = (
        stat_arb_gross_x
        + xsec_alpha_gross_x
        + cex_dex_gross_x
        + hip3_gross_x
        + cross_dex_gross_x
        + micro_alpha_gross_x
        + cta_gross_x
    )
    active_margin_share = min(0.55, max(0.10, active_gross_x / 4.5))

    regimes_out: dict[str, dict[str, float]] = {}
    for r_name, spec in regime_specs.items():
        base_apr = (
            hlp_weight * spec["hlp_net"]
            + eff_susde_w * spec["susde"]
            + eff_usdh_w * spec["usdh"]
            + tier0_nav_share * spec["tier0"]
            + cex_yield_nav_share * spec["cex_margin"]
            + ext_split_nav_share * spec["ext_split"]
        )
        overlay_apr = hc * (
            stat_arb_gross_x * spec["stat_arb"]
            + xsec_alpha_gross_x * spec["xsec_alpha"]
            + cex_dex_gross_x * spec["cex_dex"]
            + hip3_gross_x * spec["hip3"]
            + cross_dex_gross_x * spec["cross_dex"]
            + micro_alpha_gross_x * spec["micro_alpha"]
            + cta_gross_x * spec["cta"]
        )
        netting_apr = netting_uplift_apr_pct * spec["netting_scale"]
        gross_apr = base_apr + overlay_apr + netting_apr
        mgmt_drag = active_margin_share * max(0.0, float(mgmt_fee_active_pct))
        pre_perf_apr = gross_apr - mgmt_drag - max(0.0, float(rebal_drag_apr_pct))
        excess_over_tier0 = max(0.0, pre_perf_apr - spec["tier0"])
        perf_drag = excess_over_tier0 * (max(0.0, float(perf_fee_excess_pct)) / 100.0)
        total_drag = mgmt_drag + max(0.0, float(rebal_drag_apr_pct)) + perf_drag
        net_apr = gross_apr - total_drag
        regimes_out[r_name] = {
            "base_collateral_apr_pct": round(base_apr, 2),
            "active_overlay_apr_pct": round(overlay_apr, 2),
            "netting_uplift_apr_pct": round(netting_apr, 2),
            "gross_apr_pct": round(gross_apr, 2),
            "fee_and_rebal_drag_apr_pct": round(total_drag, 2),
            "fee_drag_share_of_gross_pct": round((total_drag / gross_apr * 100.0), 2) if gross_apr > 0 else 0.0,
            "net_apr_pct": round(net_apr, 2),
            "daily_net_usd": round(nav * (net_apr / 100.0) / 365.0, 2),
            "excess_over_tier0_apr_pct": round(net_apr - spec["tier0"], 2),
        }

    # 4 Deterministic Adversarial Stress Scenarios (instantaneous / 1-week NAV shock %)
    s1_flash_crash_pct = (
        -hlp_weight * 6.0  # HLP delta-hedged shock
        - (stat_arb_gross_x + xsec_alpha_gross_x) * 1.5
        - (cex_dex_gross_x + cross_dex_gross_x + hip3_gross_x) * 1.1
        + cta_gross_x * 12.0  # Crisis-CTA short convexity offset
    )
    s1_wrongfoot_crash_pct = (
        -hlp_weight * 6.0
        - (stat_arb_gross_x + xsec_alpha_gross_x) * 1.5
        - (cex_dex_gross_x + cross_dex_gross_x + hip3_gross_x) * 1.1
        - cta_gross_x * 8.0  # Worst-case wrong-footed CTA stopped at 3*ATR (~-12% of sleeve = -8% of gross)
    )
    s2_hlp_toxic_pct = -hlp_weight * 5.0 - 0.50
    s3_susde_depeg_pct = -eff_susde_w * 5.0 - cex_dex_gross_x * 2.0 - 0.80
    s4_quant_quake_pct = -(stat_arb_gross_x + xsec_alpha_gross_x) * 4.0
    s5_sideways_chop_cta_pct = -(cta_gross_x / 1.5) * 15.0  # Full-year -15% CTA whipsaw drawdown

    # Stressed MMR coverage under S3 (sUSDe -5% depeg + -4.5% active DD)
    hc_gross_notional = nav * (stat_arb_gross_x + xsec_alpha_gross_x + micro_alpha_gross_x + cta_gross_x)
    hc_pool_credit = nav * (tier0_nav_share * 1.0 + eff_usdh_w * 0.96 + eff_susde_w * 0.85)
    hc_mmr = max(1.0, hc_gross_notional * 0.025)
    stressed_hc_credit = max(0.0, hc_pool_credit - nav * (eff_susde_w * 0.05 + 0.045))
    stressed_mmr_cov = round(stressed_hc_credit / hc_mmr, 2)

    stresses_out = {
        "S1_flash_crash_35pct": {
            "nav_impact_pct": round(s1_flash_crash_pct, 2),
            "nav_impact_usd": round(nav * s1_flash_crash_pct / 100.0, 2),
            "survives_10pct_limit": abs(s1_flash_crash_pct) < 10.0,
        },
        "S1b_wrongfoot_crash_35pct": {
            "nav_impact_pct": round(s1_wrongfoot_crash_pct, 2),
            "nav_impact_usd": round(nav * s1_wrongfoot_crash_pct / 100.0, 2),
            "survives_10pct_limit": abs(s1_wrongfoot_crash_pct) < 10.0,
        },
        "S2_hlp_toxic_flow_5pct": {
            "nav_impact_pct": round(s2_hlp_toxic_pct, 2),
            "nav_impact_usd": round(nav * s2_hlp_toxic_pct / 100.0, 2),
            "survives_10pct_limit": abs(s2_hlp_toxic_pct) < 10.0,
        },
        "S3_susde_depeg_5pct": {
            "nav_impact_pct": round(s3_susde_depeg_pct, 2),
            "nav_impact_usd": round(nav * s3_susde_depeg_pct / 100.0, 2),
            "stressed_mmr_coverage_x": stressed_mmr_cov,
            "survives_10pct_limit": abs(s3_susde_depeg_pct) < 10.0 and stressed_mmr_cov >= 4.0,
        },
        "S4_quant_quake_4pct": {
            "nav_impact_pct": round(s4_quant_quake_pct, 2),
            "nav_impact_usd": round(nav * s4_quant_quake_pct / 100.0, 2),
            "survives_10pct_limit": abs(s4_quant_quake_pct) < 10.0,
        },
        "S5_sideways_chop_cta_15pct": {
            "nav_impact_pct": round(s5_sideways_chop_cta_pct, 2),
            "nav_impact_usd": round(nav * s5_sideways_chop_cta_pct / 100.0, 2),
            "survives_10pct_limit": abs(s5_sideways_chop_cta_pct) < 10.0,
        },
    }

    return {
        "nav_usd": round(nav, 2),
        "total_gross_leverage_x": round(active_gross_x + hlp_weight, 3),
        "active_perp_gross_leverage_x": round(active_gross_x, 3),
        "susde_nav_share_capped": round(eff_susde_w, 4),
        "live_alpha_haircut": round(hc, 3),
        "regimes": regimes_out,
        "stress_tests": stresses_out,
        "all_stresses_passed": all(bool(v["survives_10pct_limit"]) for v in stresses_out.values()),
    }
