"""Capital Efficiency & Yield-Bearing Perp Margin Collateral.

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
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hl_quant.common.num import as_float
from hl_quant.domain.strategy_registry import margin_pool_sleeves

HOURS_PER_YEAR = 8_760.0
HARD_MAX_SUSDE_NAV_SHARE = 0.15  # Hard institutional ceiling on portfolio-wide sUSDe exposure (<= 15% NAV)

HYPERCORE_MARGIN_SLEEVES = margin_pool_sleeves("hypercore")
CEX_MARGIN_SLEEVES = margin_pool_sleeves("cex")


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
        as_float(portfolio_nav_usd, 0.0) if portfolio_nav_usd is not None else sum(max(0.0, as_float(v)) for v in alloc_usd.values()),
        1.0,
    )

    hc_locked_by_sleeve: dict[str, float] = {}
    cex_locked_by_sleeve: dict[str, float] = {}
    all_locked_by_sleeve: dict[str, float] = {}
    est_gross_notional = 0.0

    for s_name, raw_alloc in alloc_usd.items():
        s_alloc = max(0.0, as_float(raw_alloc))
        if s_alloc <= 0.0:
            continue
        info = sleeves.get(s_name) or {}
        if s_name == "crisis_cta":
            idle_sh = max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))
            locked_u = s_alloc * max(0.0, 1.0 - idle_sh)
            lev_u = max(0.0, as_float(cta_gross_leverage, 0.0))
            if locked_u > 0.0:
                hc_locked_by_sleeve[s_name] = locked_u
                all_locked_by_sleeve[s_name] = locked_u
            est_gross_notional += s_alloc * lev_u
        elif s_name in HYPERCORE_MARGIN_SLEEVES:
            dep_f = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
            locked_u = s_alloc * dep_f
            lev_u = max(dep_f, as_float(info.get("leverage"), dep_f * 2.0))
            if locked_u > 0.0:
                hc_locked_by_sleeve[s_name] = locked_u
                all_locked_by_sleeve[s_name] = locked_u
            est_gross_notional += s_alloc * lev_u
        elif s_name in CEX_MARGIN_SLEEVES:
            dep_f = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
            locked_u = s_alloc * dep_f
            lev_u = max(dep_f, as_float(info.get("leverage"), dep_f * 2.0))
            if locked_u > 0.0:
                cex_locked_by_sleeve[s_name] = locked_u
                all_locked_by_sleeve[s_name] = locked_u
            est_gross_notional += s_alloc * lev_u
        elif s_name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
            dep_f = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
            locked_u = s_alloc * dep_f
            if locked_u > 0.0:
                all_locked_by_sleeve[s_name] = locked_u

    hc_locked = sum(hc_locked_by_sleeve.values())
    cex_locked = sum(cex_locked_by_sleeve.values())
    total_locked = sum(all_locked_by_sleeve.values())
    # Deduct standing cross-sleeve freed margin recycled into Tier-0 so no dollar earns both
    # perp-margin collateral yield AND Tier-0 lending yield.
    recycled_hc = min(max(0.0, as_float(freed_hc_margin_usd, 0.0)), 0.50 * hc_locked)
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
        s_alloc = max(1e-6, as_float(alloc_usd.get(s_name)))
        annual_u = locked_u * (hc_yield_apr / 100.0)
        total_annual_yield_usd += annual_u
        per_sleeve_inc_apr[s_name] = round((annual_u / s_alloc) * 100.0, 4)
    for s_name, locked_u in cex_locked_by_sleeve.items():
        s_alloc = max(1e-6, as_float(alloc_usd.get(s_name)))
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
