"""Outlier-robust expected APR for xs sleeves, young-sleeve sandbox cap and the xs cluster cap.

Prod 2026-12-11: ``xs_funding_shock_paper`` earned almost all of its PnL on trades opened on a single
day, yet the cumulative-return annualization (75% cap, 72h half-life) ranked it first and kept it at
its ceiling weight. All xs sleeves trade the same LIQ30 universe, so the cluster also needs a
combined cap.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.caps import _compute_sleeve_hard_cap
from hl_quant.autopilot.expected_returns import robust_xs_expected_apr_pct
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config

TIER0_APR = 5.5
ROBUST = dict(enable_robust_xs_expected_apr=True, xs_young_sleeve_min_days=14.0)


def _sleeve(daily: list[float], *, positions: int = 6, deployed: float = 0.6) -> dict[str, Any]:
    """Paper sleeve whose daily returns are spread over six 4h ticks per day."""
    rets: list[float] = []
    dts: list[float] = []
    growth = 1.0
    for r in daily:
        rets += [r / 6.0] * 6
        dts += [4.0] * 6
        growth *= 1.0 + r
    return {
        "active": True,
        "equity_usd": 50_000.0 * growth,
        "starting_capital_usd": 50_000.0,
        "positions_count": positions,
        "deployed_frac": deployed,
        "trailing_dd_pct": 0.3,
        "days_tracked": len(daily),
        "elapsed_days": float(len(daily)),
        "returns": rets,
        "returns_dt_hours": dts,
        "daily_returns": {f"2026-11-{i + 1:02d}": r for i, r in enumerate(daily)},
    }


def _flat(n: int, amp: float = 0.0002) -> list[float]:
    return [amp * (-1) ** i for i in range(n)]


SPIKE_DAYS = [0.15] + _flat(11)  # one +15% day, flat afterwards


def _spike_portfolio() -> dict[str, dict[str, Any]]:
    return {
        "xs_funding_shock_paper": _sleeve(SPIKE_DAYS),
        "spot_perp_paper": {**_sleeve([0.0003 + 0.0005 * (-1) ** i for i in range(12)]), "apr_pct": 12.0, "deployed_frac": 0.8},
        "cex_dex_paper": {**_sleeve([0.0003 + 0.0004 * (-1) ** i for i in range(12)]), "apr_pct": 10.0},
        "tier0_lending_reserve": {"active": True, "apr_pct": TIER0_APR},
        "hlp_savings_reserve": {"active": True, "apr_pct": 8.0},
    }


def _apr(name: str, sleeves: dict[str, dict[str, Any]], cfg: ap.AutopilotConfig) -> float:
    return ap.estimate_sleeve_expected_apr_pct(name, sleeves, cfg=cfg, tier0_apr_pct=TIER0_APR)


def test_single_spike_day_does_not_inflate_xs_expected_apr() -> None:
    sleeves = {"xs_funding_shock_paper": _sleeve(SPIKE_DAYS)}
    legacy = ap.AutopilotConfig()
    robust = replace(legacy, **ROBUST)

    # Legacy: cum_ret * HOURS_PER_YEAR / tot_h, capped at 75% and barely shrunk after 72h.
    assert _apr("xs_funding_shock_paper", sleeves, legacy) > 40.0
    # Robust: the spike is winsorized and trimmed, the flat days carry no edge over the reserve.
    assert _apr("xs_funding_shock_paper", sleeves, robust) <= TIER0_APR + 0.5

    s_info = sleeves["xs_funding_shock_paper"]
    est = robust_xs_expected_apr_pct(
        "xs_funding_shock_paper", s_info["returns"], s_info["returns_dt_hours"], res_apr=TIER0_APR, cfg=robust
    )
    assert est is not None
    diag = est[1]
    assert diag["days"] == 12.0
    assert diag["clipped_days"] >= 1.0
    assert diag["trimmed_days"] == 2.0


def test_robust_estimator_keeps_consistent_edge_and_ranks_losers_below_reserve() -> None:
    robust = replace(ap.AutopilotConfig(), **ROBUST)
    steady = _sleeve([0.002 + 0.0003 * (-1) ** i for i in range(30)])  # ~73% APR, very low noise
    loser = _sleeve([-0.002 + 0.001 * (-1) ** i for i in range(20)])
    noisy_positive = _sleeve([0.0005 + 0.01 * (-1) ** i for i in range(20)])  # +18% APR mean, t-stat < 1
    sleeves = {
        "xs_funding_vr_paper": steady,
        "xs_session_vol_paper": loser,
        "xs_clv_pressure_paper": noisy_positive,
    }
    steady_apr = _apr("xs_funding_vr_paper", sleeves, robust)
    assert TIER0_APR + 5.0 < steady_apr <= 45.0
    assert _apr("xs_session_vol_paper", sleeves, robust) < TIER0_APR
    assert _apr("xs_clv_pressure_paper", sleeves, robust) == pytest.approx(TIER0_APR, abs=0.01)

    # Shrinkage half-life never drops below 14 days: 20 days of evidence carry < 60% weight.
    est = robust_xs_expected_apr_pct(
        "xs_session_vol_paper", loser["returns"], loser["returns_dt_hours"], res_apr=TIER0_APR, cfg=replace(robust, xs_expected_apr_half_life_days=3.0)
    )
    assert est is not None and est[1]["w_obs"] < 0.6

    # Under one day of history there is no estimate.
    short = _sleeve([0.01])
    assert robust_xs_expected_apr_pct("xs_funding_vr_paper", short["returns"][:5], short["returns_dt_hours"][:5], res_apr=TIER0_APR, cfg=robust) is None

    # Non-xs event sleeves keep the legacy estimator.
    sa = {"stat_arb_paper": _sleeve(SPIKE_DAYS)}
    assert _apr("stat_arb_paper", sa, robust) == _apr("stat_arb_paper", sa, ap.AutopilotConfig())


def test_spike_sleeve_does_not_receive_ceiling_weight() -> None:
    sleeves = _spike_portfolio()
    legacy = ap.AutopilotConfig(
        use_ledoit_wolf_shrinkage=True,
        carry_tilt_strength=2.5,
        max_xs_funding_shock_weight=0.20,
        max_single_sleeve_weight=0.25,
        max_tier0_reserve_weight=0.15,
        max_hlp_reserve_weight=0.05,
        max_yield_stack_weight=0.0,
    )
    w_legacy = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=legacy)
    # Regression baseline: excess clipped from the capped carry sleeves flows into the spike sleeve.
    assert w_legacy["xs_funding_shock_paper"] == pytest.approx(0.20, abs=1e-4)

    w_robust = ap.compute_autopilot_target_weights(
        sleeves, cta_active=True, cfg=replace(legacy, enable_robust_xs_expected_apr=True)
    )
    assert w_robust["xs_funding_shock_paper"] < 0.10
    assert sum(w_robust.values()) == pytest.approx(1.0, abs=1e-4)
    # The freed weight parks in the reserves, not in another risk sleeve.
    assert w_robust["tier0_lending_reserve"] > w_legacy["tier0_lending_reserve"]
    assert w_robust["spot_perp_paper"] <= 0.25 + 1e-9
    assert w_robust["cex_dex_paper"] <= 0.25 + 1e-9


def test_young_xs_sleeve_is_capped_at_sandbox_until_14_days() -> None:
    young = {"xs_funding_shock_paper": _sleeve([0.01] * 8)}
    mature = {"xs_funding_shock_paper": _sleeve([0.01] * 20)}
    cfg = ap.AutopilotConfig(max_xs_funding_shock_weight=0.25, max_single_sleeve_weight=0.30, **ROBUST)

    def cap(sleeves: dict[str, dict[str, Any]], c: ap.AutopilotConfig) -> float:
        return _compute_sleeve_hard_cap(
            "xs_funding_shock_paper", sleeves, cfg=c, internal_hlp_share=0.0, sa_confirmed=False, ma_confirmed=False
        )

    assert cap(young, cfg) == pytest.approx(0.10)
    assert cap(mature, cfg) == pytest.approx(0.25)
    assert cap(young, replace(cfg, xs_young_sleeve_min_days=0.0)) == pytest.approx(0.25)
    # The young cap also binds the optimizer output.
    sleeves = {
        **young,
        "spot_perp_paper": {**_sleeve([0.0003] * 8), "apr_pct": 12.0},
        "tier0_lending_reserve": {"active": True, "apr_pct": TIER0_APR},
    }
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert w["xs_funding_shock_paper"] <= 0.10 + 1e-9


def _prod_cfg() -> ap.AutopilotConfig:
    args = build_autopilot_cli_args_from_config(environ={})

    def val(flag: str) -> float:
        return float(args[args.index(flag) + 1])

    assert "--enable-robust-xs-expected-apr" in args
    return ap.AutopilotConfig(
        use_ledoit_wolf_shrinkage=True,
        carry_tilt_strength=val("--carry-tilt-strength"),
        min_xs_funding_shock_weight=val("--min-xs-funding-shock-weight"),
        min_xs_funding_vr_weight=val("--min-xs-funding-vr-weight"),
        max_xs_funding_shock_weight=val("--max-xs-funding-shock-weight"),
        max_xs_funding_vr_weight=val("--max-xs-funding-vr-weight"),
        max_xs_cluster_weight=val("--max-xs-cluster-weight"),
        enable_robust_xs_expected_apr=True,
        xs_expected_apr_z=val("--xs-expected-apr-z"),
        xs_expected_apr_half_life_days=val("--xs-expected-apr-half-life-days"),
        xs_young_sleeve_min_days=val("--xs-young-sleeve-min-days"),
        xs_young_sleeve_weight_cap=val("--xs-young-sleeve-weight-cap"),
    )


def test_prod_yaml_enables_xs_cluster_cap_and_robust_estimator() -> None:
    args = build_autopilot_cli_args_from_config(environ={})
    assert 0.15 <= float(args[args.index("--max-xs-cluster-weight") + 1]) <= 0.20
    assert float(args[args.index("--xs-expected-apr-half-life-days") + 1]) >= 14.0
    assert float(args[args.index("--xs-young-sleeve-min-days") + 1]) == 14.0
    off = build_autopilot_cli_args_from_config(environ={"HL_AP_ENABLE_ROBUST_XS_EXPECTED_APR": "false"})
    assert "--no-robust-xs-expected-apr" in off


def test_xs_cluster_cap_holds_in_optimizer_and_post_ewma() -> None:
    cfg = _prod_cfg()
    cap = cfg.max_xs_cluster_weight
    strong = [0.0015 + 0.0002 * (-1) ** i for i in range(30)]
    sleeves = {
        "xs_funding_shock_paper": _sleeve(strong),
        "xs_funding_vr_paper": _sleeve([r * 0.9 for r in strong]),
        "xsec_alpha_paper": _sleeve([r * 0.8 for r in strong]),
        "spot_perp_paper": {**_sleeve([0.0003] * 30), "apr_pct": 12.0, "deployed_frac": 0.8},
        "tier0_lending_reserve": {"active": True, "apr_pct": TIER0_APR},
        "hlp_savings_reserve": {"active": True, "apr_pct": 8.0},
    }
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    w_uncapped = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=replace(cfg, max_xs_cluster_weight=0.0))
    xs_sum = sum(w.get(k, 0.0) for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES)
    assert sum(w_uncapped.get(k, 0.0) for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES) > cap + 0.02
    assert xs_sum <= cap + 1e-9
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)

    over_ewma = {
        "xs_funding_shock_paper": 0.10,
        "xs_funding_vr_paper": 0.07,
        "promoted_alpha_pool_paper": 0.015,
        "spot_perp_paper": 0.20,
        "tier0_lending_reserve": 0.565,
        "crisis_cta": 0.05,
    }
    post = ap._enforce_post_ewma_hard_caps(over_ewma, sleeves, cfg=cfg, internal_hlp_share=0.0)
    assert sum(post.get(k, 0.0) for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES) <= cap + 1e-9
    assert sum(post.values()) == pytest.approx(1.0, abs=1e-4)
