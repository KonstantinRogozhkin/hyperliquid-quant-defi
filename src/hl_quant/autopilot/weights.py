"""``compute_autopilot_target_weights`` and projection caps.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.alpha.cta.crisis_cta import _is_cta_regime_active as _is_cta_regime_active
from hl_quant.portfolio.bayes_cusum import CusumDecayState as CusumDecayState
from hl_quant.portfolio.capacity_shortfall import (
    compute_dynamic_idle_floor_release as compute_dynamic_idle_floor_release,
)
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS as SLEEVE_RISK_CLUSTERS,
    _enforce_xs_cluster_cap_on_weights as _enforce_xs_cluster_cap_on_weights,
    _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol,
    _solve_erc_tilt_scores as _solve_erc_tilt_scores,
    _trim_rounded_xs_cluster_overflow as _trim_rounded_xs_cluster_overflow,
    ledoit_wolf_shrink_corr as ledoit_wolf_shrink_corr,
    ledoit_wolf_shrink_cov as ledoit_wolf_shrink_cov,
)
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.config import (
    AutopilotConfig,
    DEFAULT_BASE_WEIGHTS,
    SLEEVE_CATEGORY,
    _EVENT_ALPHA_SLEEVES,
    _XSEC_ALPHA_SLEEVES,
)
from hl_quant.autopilot.sleeve_quality import (
    _compute_shrunk_sleeve_quality_scores,
    _evaluate_sleeve_cusum_for_autopilot,
    _is_flat_underwater_stat_arb,
    _resolve_cusum_alpha_brake,
    _resolve_dynamic_idle_floor_release,
    _sleeve_graduation_baseline_equity_usd,
    _sleeve_health_baseline_equity_usd,
)
from hl_quant.autopilot.caps import (
    _compute_sleeve_hard_cap,
    _evaluate_promoted_pool_for_autopilot,
    _extract_readiness_meta,
    _is_14d_track_confirmed,
    _is_boros_sandbox_eligible,
    _is_negative_itd_observation_sleeve,
)
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap
from hl_quant.autopilot.expected_returns import estimate_sleeve_expected_apr_pct


def _xs_lacks_robust_edge(name: str, est_apr_pct: float, tier0_apr_pct: float, cfg: AutopilotConfig) -> bool:
    """True when a robust-estimated xs sleeve shows no edge over Tier-0 and must not absorb overflow weight.

    Event sleeves normally take Tier-0 overflow even at a sub-reserve estimate (they sit flat between
    trades). With ``enable_robust_xs_expected_apr`` an xs estimate at or below Tier-0 already means
    "no statistically supported edge", so overflow goes to reserves instead of the correlated cluster.
    """
    return (
        bool(cfg.enable_robust_xs_expected_apr)
        and name in _XSEC_ALPHA_SLEEVES
        and est_apr_pct <= tier0_apr_pct + 1e-9
    )


def compute_autopilot_target_weights(
    sleeves: dict[str, dict[str, Any]],
    *,
    cta_active: bool = True,
    cfg: AutopilotConfig = AutopilotConfig(),
    daily_returns: dict[str, Any] | None = None,
    go_live_gate: dict[str, Any] | None = None,
    prev_hlp_weight: float = 0.0,
    hlp_lockup_active: bool = False,
    locked_hlp_weight: float = 0.0,
    btc_dvol: float | None = None,
    daily_closes: dict[str, list[float]] | None = None,
    enable_dynamic_idle_floor_release: bool | None = None,
    idle_floor_release_telemetry_out: dict[str, Any] | None = None,
    enable_cusum_alpha_brake: bool | None = None,
    cusum_decay_telemetry_out: dict[str, Any] | None = None,
    now_ms: int | None = None,
    protected_floors_out: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute Neutral-Autopilot-style target weights honoring hard risk & diversification bounds."""
    if cfg.enable_cta_regime_gate and not _is_cta_regime_active(daily_closes, cfg=cfg, btc_dvol=btc_dvol):
        cta_active = False
    cta_w = cfg.max_directional_weight if cta_active else 0.0
    mn_candidates = [
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
    ]

    eligible_mn: list[str] = []
    sharpe_map: dict[str, float] = {}
    vol_map: dict[str, float] = {}
    rets_map: dict[str, list[float]] = {}
    dts_map: dict[str, list[float] | None] = {}

    for name in mn_candidates:
        info = sleeves.get(name)
        if not info or not info.get("active"):
            continue
        rets = list(info.get("returns") or [])
        dts = list(info.get("returns_dt_hours") or []) or None
        if not rets:
            dr_in = (
                daily_returns.get(name)
                if isinstance(daily_returns, dict) and name in daily_returns
                else info.get("daily_returns")
            )
            if isinstance(dr_in, dict) and dr_in:
                rets = [as_float(v) for _, v in sorted(dr_in.items())]
                dts = [24.0] * len(rets)
            elif isinstance(dr_in, pd.Series) and not dr_in.empty:
                rets = [as_float(v) for v in dr_in.dropna().tolist()]
                dts = [24.0] * len(rets)
            elif isinstance(dr_in, (list, tuple)) and dr_in:
                rets = [as_float(v) for v in dr_in]
                dts = [24.0] * len(rets)
        rets_map[name] = rets
        dts_map[name] = dts
        sh, vol = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
        sharpe_map[name] = sh
        vol_map[name] = vol
        if name == "metamodel_paper":
            # Observation-only safeguard: allocate only if proven live positive Sharpe over >= 2x opt window
            if len(rets) < max(12, cfg.min_history_ticks_for_opt) or sh < cfg.min_metamodel_sharpe:
                continue
        if name == "mm_as_sleeve":
            m60_raw = info.get("avg_markout_60s_bps")
            m60_bad = m60_raw is not None and as_float(m60_raw, 0.0) <= 0.0
            mm_eq_v = as_float(info.get("equity_usd"), 0.0)
            mm_st_v = as_float(info.get("starting_capital_usd"), 0.0)
            mm_unprofitable = mm_st_v > 0.0 and mm_eq_v < mm_st_v
            if (
                int(as_float(info.get("fills_count"))) < cfg.min_mm_fills_for_alloc
                or as_float(info.get("avg_markout_bps")) <= 0.0
                or m60_bad
                or mm_unprofitable
            ):
                continue
        if cfg.exclude_zero_payback_underwater_sleeves and name in (
            "spot_perp_paper",
            "cross_dex_paper",
            "cex_dex_paper",
            "hip3_paper",
            "boros_paper",
        ):
            closed_cnt = as_int(info.get("closed_pairs_count"), 0)
            raw_paid = info.get("payback_achieved_count")
            paid_cnt = as_int(raw_paid, 0) if raw_paid is not None else None
            s_eq_v = as_float(info.get("equity_usd"), 0.0)
            s_start_v = as_float(info.get("starting_capital_usd"), 0.0)
            if closed_cnt >= 5 and paid_cnt is not None and paid_cnt == 0 and s_start_v > 0.0 and s_eq_v < s_start_v:
                continue
        if cfg.exclude_negative_active_alpha_spot_perp and name == "spot_perp_paper":
            sp_closed = as_int(info.get("closed_pairs_count", info.get("closed_trades_count")), 0)
            if info.get("active_net_pnl_usd") is not None:
                sp_active_pnl = as_float(info.get("active_net_pnl_usd"), 0.0)
            else:
                sp_active_pnl = (
                    as_float(info.get("cum_funding_usd"), 0.0)
                    + as_float(info.get("cum_basis_mtm_usd", info.get("cum_basis_usd")), 0.0)
                    - as_float(info.get("cum_costs_usd", info.get("cum_fees_usd")), 0.0)
                )
            if sp_closed >= 5 and sp_active_pnl < 0.0:
                continue
        if name == "boros_paper" and cfg.boros_min_closed_trades > 0:
            b_closed = as_int(info.get("closed_pairs_count", info.get("closed_trades_count")), 0)
            b_eq_v = as_float(info.get("equity_usd"), 0.0)
            b_start_v = _sleeve_graduation_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
            b_full_proven = b_closed >= cfg.boros_min_closed_trades and (b_start_v <= 0.0 or b_eq_v > b_start_v)
            if not b_full_proven and not _is_boros_sandbox_eligible(info, cfg):
                continue
        if name == "hip3_paper" and cfg.hip3_min_closed_trades > 0:
            h3_closed = as_int(info.get("closed_pairs_count", info.get("closed_trades_count")), 0)
            h3_eq_v = as_float(info.get("equity_usd"), 0.0)
            h3_start_v = _sleeve_graduation_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
            if h3_closed < cfg.hip3_min_closed_trades or (h3_start_v > 0.0 and h3_eq_v <= h3_start_v):
                continue
        if name == "promoted_alpha_pool_paper":
            pap_grad = _evaluate_promoted_pool_for_autopilot(info, cfg)
            if float(pap_grad["cap_weight"]) <= 0.0:
                continue
        rc_val, tier, has_rd_meta = _extract_readiness_meta(info)
        if cfg.enforce_readiness_caps or has_rd_meta:
            pos_cnt = int(as_float(info.get("positions_count"), 0.0))
            if cfg.enforce_readiness_caps and name in ("boros_paper", "micro_alpha_paper"):
                ticks_cnt = int(as_float(info.get("ticks"), len(rets)))
                if pos_cnt == 0 and ticks_cnt == 0:
                    continue
            is_obs = (
                tier == "observation"
                or (rc_val is not None and float(rc_val) <= 0.0)
                or (cfg.enforce_readiness_caps and "obs" in SLEEVE_CATEGORY.get(name, "").lower())
            )
            if is_obs:
                boros_sandbox_obs = name == "boros_paper" and _is_boros_sandbox_eligible(info, cfg)
                pap_grad_obs = (
                    name == "promoted_alpha_pool_paper"
                    and float(_evaluate_promoted_pool_for_autopilot(info, cfg)["cap_weight"]) > 0.0
                )
                ma_healthy_obs = (
                    name == "micro_alpha_paper"
                    and cfg.min_micro_alpha_weight > 0.0
                    and not _is_negative_itd_observation_sleeve(info)
                    and as_float(info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                    and as_float(info.get("equity_usd"), 0.0) >= as_float(info.get("starting_capital_usd"), 1e18) * 0.98
                )
                sa_healthy_obs = (
                    name == "stat_arb_paper"
                    and cfg.enforce_readiness_caps
                    and not _is_negative_itd_observation_sleeve(info)
                    and (cfg.min_stat_arb_weight > 0.0 or cfg.enable_go_live_gate_scaling)
                    and (pos_cnt > 0 or as_float(info.get("equity_usd")) > as_float(info.get("starting_capital_usd"), 1e18))
                    and as_float(info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct
                )
                if not sa_healthy_obs and not ma_healthy_obs and not boros_sandbox_obs and not pap_grad_obs:
                    if pos_cnt == 0 or tier == "observation" or (rc_val is not None and float(rc_val) <= 0.0):
                        continue
        eligible_mn.append(name)

    hlp_yield_floor_margin = (
        max(0.25, cfg.hlp_yield_floor_exit_hysteresis_pct)
        if prev_hlp_weight >= cfg.hlp_deposit_min_delta_weight
        else 0.25
    )

    def _split_reserve(total_res_w: float, *, sp_w: float = 0.0, sp_hlp_share: float = 0.0) -> tuple[float, float, float]:
        res = max(0.0, total_res_w)
        t0_info_s = sleeves.get("tier0_lending_reserve") or {}
        t0_apr_s = as_float(t0_info_s.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        hlp_apr_s = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct)
        ys_healthy_s = bool(t0_info_s.get("yield_stack_healthy", False))
        ys_apr_s = as_float(t0_info_s.get("yield_stack_apr_pct"), 0.0)
        ys_eligible = (
            cfg.max_yield_stack_weight > 0.0
            and ys_healthy_s
            and ys_apr_s > max(cfg.yield_stack_min_apr_pct, t0_apr_s)
        )
        hlp_eligible = not (cfg.enable_dynamic_reserve_yield_floor and t0_apr_s > hlp_apr_s + hlp_yield_floor_margin)
        direct_cap = (
            min(cfg.target_hlp_reserve_weight, max(0.0, cfg.max_hlp_reserve_weight - sp_w * sp_hlp_share))
            if hlp_eligible
            else 0.0
        )
        avail = max(0.0, res - cfg.min_tier0_reserve_weight)
        if ys_eligible:
            ys_cap = _effective_yield_stack_cap(cfg, t0_info_s)
            ys_blended_s, _ = _compute_yield_stack_blended_apr(cfg, t0_info_s, ys_cap)
            if cfg.enable_yield_stack_priority_sweep and ys_blended_s > hlp_apr_s:
                ys_w = min(ys_cap, avail)
                rem_after_ys = max(0.0, avail - ys_w)
                hlp_w = min(direct_cap, rem_after_ys)
            else:
                tot_cap = direct_cap + ys_cap
                if avail > 0.0 and tot_cap > 1e-9:
                    hlp_w = min(direct_cap, avail * (direct_cap / tot_cap))
                    ys_w = min(ys_cap, avail * (ys_cap / tot_cap))
                    leftover = max(0.0, avail - hlp_w - ys_w)
                    if leftover > 1e-9:
                        if hlp_w < direct_cap:
                            add_h = min(leftover, direct_cap - hlp_w)
                            hlp_w += add_h
                            leftover -= add_h
                        if leftover > 1e-9 and ys_w < ys_cap:
                            add_y = min(leftover, ys_cap - ys_w)
                            ys_w += add_y
                else:
                    hlp_w = 0.0
                    ys_w = 0.0
            tier0_w = max(0.0, res - hlp_w - ys_w)
            return tier0_w, hlp_w, ys_w
        if not hlp_eligible:
            return res, 0.0, 0.0
        hlp_w = min(direct_cap, avail)
        tier0_w = max(0.0, res - hlp_w)
        return tier0_w, hlp_w, 0.0

    if not eligible_mn:
        tier0_w, hlp_w, ys_w = _split_reserve(1.0 - cta_w)
        res_empty = {
            "spot_perp_paper": 0.0,
            "cross_dex_paper": 0.0,
            "cex_dex_paper": 0.0,
            "stat_arb_paper": 0.0,
            "hip3_paper": 0.0,
            "boros_paper": 0.0,
            "micro_alpha_paper": 0.0,
            "xsec_alpha_paper": 0.0,
            "xs_funding_shock_paper": 0.0,
            "xs_session_vol_paper": 0.0,
            "xs_clv_pressure_paper": 0.0,
            "xs_funding_vr_paper": 0.0,
            "promoted_alpha_pool_paper": 0.0,
            "mm_as_sleeve": 0.0,
            "metamodel_paper": 0.0,
            "tier0_lending_reserve": round(tier0_w, 4),
            "hlp_savings_reserve": round(hlp_w, 4),
            "crisis_cta": round(cta_w, 4),
        }
        if ys_w > 0.005:
            res_empty["hyperevm_yield_stack"] = round(ys_w, 4)
        elif ys_w > 0.0:
            res_empty["tier0_lending_reserve"] = round(tier0_w + ys_w, 4)
        return res_empty

    # Reserve share: at least target_reserve_weight (and never below min_reserve_weight or min_tier0_reserve_weight),
    # growing automatically if few market-neutral sleeves are active so single-sleeve cap holds.
    eff_reserve_floor = max(cfg.target_reserve_weight, cfg.min_reserve_weight, cfg.min_tier0_reserve_weight)
    max_mn_total = min(1.0 - cta_w - eff_reserve_floor, len(eligible_mn) * cfg.max_single_sleeve_weight)
    mn_budget = max(0.0, max_mn_total)
    reserve_w = max(cfg.min_reserve_weight, cfg.min_tier0_reserve_weight, 1.0 - cta_w - mn_budget)

    eff_gate = go_live_gate if isinstance(go_live_gate, dict) else (
        sleeves.get("_go_live_gate") if isinstance(sleeves.get("_go_live_gate"), dict) else None
    )
    sa_confirmed = _is_14d_track_confirmed(
        "stat_arb_paper", sleeves.get("stat_arb_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    ma_confirmed = _is_14d_track_confirmed(
        "micro_alpha_paper", sleeves.get("micro_alpha_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )

    shrunk_quality_scores = _compute_shrunk_sleeve_quality_scores(sleeves)

    def _sleeve_prior(name: str) -> float:
        if name == "stat_arb_paper":
            sa_info = sleeves.get("stat_arb_paper") or {}
            sa_pos = as_int(sa_info.get("positions_count"), 0)
            sa_dep = max(0.0, as_float(sa_info.get("deployed_frac"), 0.0))
            sa_eq = as_float(sa_info.get("equity_usd"), 0.0)
            sa_start = as_float(sa_info.get("starting_capital_usd"), 0.0)
            sa_rets = rets_map.get("stat_arb_paper") or []
            sa_neg_perf = (sa_start > 0.0 and sa_eq < sa_start) or (
                len(sa_rets) >= 3 and sharpe_map.get("stat_arb_paper", 0.0) < 0.0
            )
            if sa_pos == 0 and sa_dep <= 0.05 and sa_neg_perf:
                if _is_flat_underwater_stat_arb(sa_info, cfg=cfg):
                    return 0.0
                return max(cfg.min_stat_arb_weight, 0.01)
        if cfg.enable_go_live_gate_scaling:
            if name == "stat_arb_paper":
                base_p = cfg.stat_arb_post_gate_target_weight if sa_confirmed else cfg.stat_arb_pre_gate_cap_weight
                return base_p * shrunk_quality_scores.get(name, 1.0)
            if name == "micro_alpha_paper":
                base_p = cfg.micro_alpha_post_gate_target_weight if ma_confirmed else cfg.micro_alpha_pre_gate_cap_weight
                return base_p * shrunk_quality_scores.get(name, 1.0)
        base_prior = max(DEFAULT_BASE_WEIGHTS.get(name, 0.15), 0.05)
        if SLEEVE_RISK_CLUSTERS.get(name) == "xs_momentum_cluster":
            return base_prior * shrunk_quality_scores.get(name, 1.0)
        return base_prior

    # Check if >= 2 sleeves have enough live tick history (and calendar days) for shrinkage risk-parity optimization
    with_hist: list[str] = []
    for n in eligible_mn:
        rets_n = rets_map.get(n) or []
        dts_n = dts_map.get(n) or []
        hist_days = (sum(float(d) for d in dts_n) / 24.0) if dts_n else (len(rets_n) / 6.0)
        if len(rets_n) >= cfg.min_history_ticks_for_opt and (cfg.min_risk_parity_days <= 0.0 or hist_days >= cfg.min_risk_parity_days):
            with_hist.append(n)
    raw: dict[str, float] = {}
    if len(with_hist) >= 2:
        shrunk_vol_map: dict[str, float] = {}
        if cfg.use_ledoit_wolf_shrinkage:
            # Prefer UTC-aligned daily returns so sleeves running on 1h/4h/15m cadences are never
            # stacked row-by-row on mismatched timestamps; fall back to raw tick returns only when
            # daily_returns are unavailable (e.g. minimal unit-test fixtures).
            lw_dr_map: dict[str, Any] = {}
            for n in with_hist:
                dr_v = (
                    daily_returns.get(n)
                    if isinstance(daily_returns, dict) and n in daily_returns
                    else sleeves[n].get("daily_returns")
                )
                if dr_v is not None and len(dr_v) >= 2:
                    lw_dr_map[n] = dr_v
            shrunk_cov: np.ndarray | None = None
            if len(lw_dr_map) >= 2:
                dr_df = pd.DataFrame(lw_dr_map).dropna(how="all")
                if len(dr_df) >= 2:
                    # Include all with_hist columns so newly launched sleeves with <2 daily return rows
                    # receive cluster-prior correlations instead of collapsing to 0.0 false diversification.
                    dr_full = dr_df.reindex(columns=with_hist)
                    corr_dict, _ = ledoit_wolf_shrink_corr(
                        dr_full,
                        sleeve_names=list(with_hist),
                    )
                    r_lw = np.eye(len(with_hist), dtype=float)
                    for ii, ni in enumerate(with_hist):
                        for jj, nj in enumerate(with_hist):
                            if ni in corr_dict and nj in corr_dict.get(ni, {}):
                                r_lw[ii, jj] = float(corr_dict[ni][nj])
                    vols_vec = np.asarray([max(0.01, float(vol_map.get(n, 0.05))) for n in with_hist], dtype=float)
                    shrunk_cov = r_lw * np.outer(vols_vec, vols_vec)
            if shrunk_cov is None:
                min_len = min(len(sleeves[n].get("returns") or []) for n in with_hist)
                if min_len >= 2:
                    mat = np.column_stack([np.asarray((sleeves[n].get("returns") or [])[-min_len:], dtype=float) for n in with_hist])
                    shrunk_cov, _ = ledoit_wolf_shrink_cov(mat)
            if shrunk_cov is not None:
                inv_cov = np.linalg.pinv(shrunk_cov + np.eye(len(with_hist)) * 1e-8)
                ones = np.ones(len(with_hist), dtype=float)
                raw_mv = np.maximum(inv_cov @ ones, 0.0)
                if float(np.sum(raw_mv)) > 1e-12:
                    raw_mv = raw_mv / float(np.sum(raw_mv))
                    for idx_w, n_w in enumerate(with_hist):
                        shrunk_vol_map[n_w] = float(raw_mv[idx_w])
        opt_sleeves = [n for n in eligible_mn if n in with_hist and int(sleeves[n].get("positions_count", 0) or 0) > 0]
        tier0_ref_apr = max(0.0, as_float((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), 10.0))
        tilts_map = {}
        for n in opt_sleeves:
            base_tilt = max(0.25, min(2.5, 1.0 + 0.25 * sharpe_map[n]))
            if cfg.carry_tilt_strength > 0.0:
                est_apr_n = estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=tier0_ref_apr)
                excess_apr_n = est_apr_n - tier0_ref_apr
                carry_mult = max(0.35, min(2.25, 1.0 + float(cfg.carry_tilt_strength) * (excess_apr_n / 10.0)))
                base_tilt = max(0.25, min(3.0, base_tilt * carry_mult))
            tilts_map[n] = base_tilt
        erc_scores = dict(tilts_map)
        if not cfg.use_ledoit_wolf_shrinkage and len(opt_sleeves) >= 2:
            dr_map: dict[str, Any] = {}
            for n in opt_sleeves:
                dr_val = (
                    daily_returns.get(n)
                    if isinstance(daily_returns, dict) and n in daily_returns
                    else sleeves[n].get("daily_returns")
                )
                if dr_val is not None and len(dr_val) > 0:
                    dr_map[n] = dr_val
            if len(dr_map) >= 2:
                from hl_quant import hl_analytics_risk as _ar

                corr_res = _ar.compute_shrunk_correlation_matrix(dr_map)
                corr_ids = corr_res.get("ids") or []
                corr_mat = corr_res.get("corr_matrix") or []
                r_full = np.eye(len(opt_sleeves), dtype=float)
                idx_by_name = {n: idx for idx, n in enumerate(opt_sleeves)}
                for ci, ni in enumerate(corr_ids):
                    for cj, nj in enumerate(corr_ids):
                        if ni in idx_by_name and nj in idx_by_name:
                            r_full[idx_by_name[ni], idx_by_name[nj]] = float(corr_mat[ci][cj])
                tilts_vec = np.asarray([tilts_map[n] for n in opt_sleeves], dtype=float)
                x_vec = _solve_erc_tilt_scores(r_full, tilts_vec)
                erc_scores = {n: float(x_vec[idx]) for idx, n in enumerate(opt_sleeves)}

        for n in eligible_mn:
            prior = _sleeve_prior(n)
            if n in opt_sleeves:
                if n in shrunk_vol_map:
                    raw[n] = 0.5 * prior + 0.5 * (shrunk_vol_map[n] * tilts_map[n])
                else:
                    inv_vol = min(1.0 / max(vol_map[n], 0.02), 25.0)
                    score = min(inv_vol * erc_scores[n], 25.0 * tilts_map[n])
                    raw[n] = 0.5 * prior + 0.5 * (score / 20.0)
            else:
                raw[n] = prior
    else:
        for n in eligible_mn:
            raw[n] = _sleeve_prior(n)

    internal_hlp_share = max(0.0, min(1.0, as_float((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))

    # Opt-in CUSUM alpha-decay brake (default False): evaluates one-sided Page CUSUM per active sleeve
    # and smoothly scales down raw weight, cap, and floor by ``budget_scale`` on ``warn`` / ``quarantine``.
    eff_cusum_alpha_brake = _resolve_cusum_alpha_brake(cfg, enable_cusum_alpha_brake)
    cusum_states: dict[str, CusumDecayState] = {}
    cusum_scale_by_sleeve: dict[str, float] = {}
    if eff_cusum_alpha_brake:
        for n in eligible_mn:
            s_inf = sleeves.get(n) or {}
            cs = _evaluate_sleeve_cusum_for_autopilot(
                n,
                s_inf,
                returns=rets_map.get(n) or [],
                dt_hours=dts_map.get(n) or [],
                cfg=cfg,
            )
            cusum_states[n] = cs
            if cs.status in {"warn", "quarantine"} and cs.budget_scale < 1.0 - 1e-9:
                cusum_scale_by_sleeve[n] = max(0.0, min(1.0, float(cs.budget_scale)))
        for n, b_scale in cusum_scale_by_sleeve.items():
            if n in raw:
                raw[n] = max(0.0, float(raw[n]) * b_scale)

    # Normalize & iteratively water-fill clip to per-sleeve cap (preserving already-capped sleeves)
    def _sleeve_cap(name: str) -> float:
        base_cap = _compute_sleeve_hard_cap(
            name,
            sleeves,
            cfg=cfg,
            internal_hlp_share=internal_hlp_share,
            sa_confirmed=sa_confirmed,
            ma_confirmed=ma_confirmed,
        )
        if name in cusum_scale_by_sleeve:
            return base_cap * cusum_scale_by_sleeve[name]
        return base_cap

    tot = sum(raw.values()) or 1.0
    mn_weights = {n: raw[n] / tot * mn_budget for n in eligible_mn}
    capped: set[str] = set()
    # Robust xs sleeves without an edge over Tier-0 keep their own optimizer share but never absorb
    # excess clipped from capped sleeves (that excess goes to the reserves instead).
    xs_no_edge_mn: set[str] = set()
    if cfg.enable_robust_xs_expected_apr:
        t0_apr_wf = as_float(
            (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), cfg.default_tier0_lending_apr_pct
        )
        xs_no_edge_mn = {
            n
            for n in eligible_mn
            if n in _XSEC_ALPHA_SLEEVES
            and _xs_lacks_robust_edge(
                n, estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=t0_apr_wf), t0_apr_wf, cfg
            )
        }
    for _ in range(12):
        # 1) Clip sleeves breaching their individual hard cap first (monotonic decrease only).
        over = [n for n, w in mn_weights.items() if n not in capped and w > _sleeve_cap(n) + 1e-9]
        ind_excess = 0.0
        for n in over:
            cap_n = _sleeve_cap(n)
            if mn_weights[n] > cap_n:
                ind_excess += mn_weights[n] - cap_n
                mn_weights[n] = cap_n
                capped.add(n)
        # 2) Then trim the combined XS risk cluster if needed; scaling XS weights down preserves
        # individual caps while locking XS sleeves from absorbing redistributed excess.
        xs_excess = (
            _enforce_xs_cluster_cap_on_weights(
                mn_weights,
                max_xs_cluster_weight=cfg.max_xs_cluster_weight,
                quality_scores=shrunk_quality_scores,
            )
            if cfg.max_xs_cluster_weight > 0.0
            else 0.0
        )
        if xs_excess > 1e-9:
            capped.update(n for n in mn_weights if SLEEVE_RISK_CLUSTERS.get(n) == "xs_momentum_cluster")
        excess = ind_excess + xs_excess
        if excess <= 1e-9:
            break
        under = [
            n
            for n in mn_weights
            if n not in capped and n not in cusum_scale_by_sleeve and n not in xs_no_edge_mn and raw.get(n, 0.0) > 0.0
        ]
        if not under:
            reserve_w += excess
            break
        u_sum = sum(mn_weights[n] for n in under)
        for n in under:
            share = (mn_weights[n] / u_sum) if u_sum > 0 else (1.0 / len(under))
            mn_weights[n] += excess * share

    tier0_w, hlp_w, ys_w_init = _split_reserve(
        reserve_w, sp_w=mn_weights.get("spot_perp_paper", 0.0), sp_hlp_share=internal_hlp_share
    )
    final = {
        "spot_perp_paper": 0.0,
        "cross_dex_paper": 0.0,
        "cex_dex_paper": 0.0,
        "stat_arb_paper": 0.0,
        "hip3_paper": 0.0,
        "boros_paper": 0.0,
        "micro_alpha_paper": 0.0,
        "xsec_alpha_paper": 0.0,
        "xs_funding_shock_paper": 0.0,
        "xs_session_vol_paper": 0.0,
        "xs_clv_pressure_paper": 0.0,
        "xs_funding_vr_paper": 0.0,
        "promoted_alpha_pool_paper": 0.0,
        "mm_as_sleeve": 0.0,
        "metamodel_paper": 0.0,
        "tier0_lending_reserve": tier0_w,
        "hlp_savings_reserve": hlp_w,
        "crisis_cta": cta_w,
    }
    if ys_w_init > 0.005:
        final["hyperevm_yield_stack"] = ys_w_init
    elif ys_w_init > 0.0:
        final["tier0_lending_reserve"] += ys_w_init
    for n, w in mn_weights.items():
        final[n] = w

    def _is_healthy_sleeve(s_name: str, eq_mult: float = 0.98) -> bool:
        s_inf = sleeves.get(s_name) or {}
        if _is_negative_itd_observation_sleeve(s_inf):
            return False
        return as_float(s_inf.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
            as_float(s_inf.get("equity_usd"), 1.0) >= _sleeve_health_baseline_equity_usd(s_inf, 1.0) * eq_mult
        )

    eff_dynamic_idle_floor_release = _resolve_dynamic_idle_floor_release(
        cfg, enable_dynamic_idle_floor_release
    )
    dynamic_floor_specs_base: list[tuple[str, float, float]] = []
    if cfg.min_stat_arb_weight > 0.0 and "stat_arb_paper" in eligible_mn:
        req_sa_dyn = (
            max(cfg.min_stat_arb_weight, cfg.stat_arb_post_gate_target_weight)
            if sa_confirmed
            else cfg.min_stat_arb_weight
        )
        dynamic_floor_specs_base.append(
            ("stat_arb_paper", min(req_sa_dyn, _sleeve_cap("stat_arb_paper")), 0.98)
        )
    if cfg.min_micro_alpha_weight > 0.0 and "micro_alpha_paper" in eligible_mn:
        req_ma_dyn = (
            max(cfg.min_micro_alpha_weight, cfg.micro_alpha_post_gate_target_weight)
            if ma_confirmed
            else cfg.min_micro_alpha_weight
        )
        dynamic_floor_specs_base.append(
            ("micro_alpha_paper", min(req_ma_dyn, _sleeve_cap("micro_alpha_paper")), 0.98)
        )
    if cfg.min_healthy_cex_dex_weight > 0.0 and "cex_dex_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            ("cex_dex_paper", min(cfg.min_healthy_cex_dex_weight, _sleeve_cap("cex_dex_paper")), 0.99)
        )
    if cfg.min_healthy_cross_dex_weight > 0.0 and "cross_dex_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            ("cross_dex_paper", min(cfg.min_healthy_cross_dex_weight, _sleeve_cap("cross_dex_paper")), 0.99)
        )
    if cfg.min_xs_funding_shock_weight > 0.0 and "xs_funding_shock_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_funding_shock_paper",
                min(cfg.min_xs_funding_shock_weight, _sleeve_cap("xs_funding_shock_paper")),
                0.98,
            )
        )
    if cfg.min_xs_session_vol_weight > 0.0 and "xs_session_vol_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_session_vol_paper",
                min(cfg.min_xs_session_vol_weight, _sleeve_cap("xs_session_vol_paper")),
                0.98,
            )
        )
    if cfg.min_xs_clv_pressure_weight > 0.0 and "xs_clv_pressure_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_clv_pressure_paper",
                min(cfg.min_xs_clv_pressure_weight, _sleeve_cap("xs_clv_pressure_paper")),
                0.98,
            )
        )
    if cfg.min_xs_funding_vr_weight > 0.0 and "xs_funding_vr_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            (
                "xs_funding_vr_paper",
                min(cfg.min_xs_funding_vr_weight, _sleeve_cap("xs_funding_vr_paper")),
                0.98,
            )
        )
    if cfg.min_xsec_alpha_weight > 0.0 and "xsec_alpha_paper" in eligible_mn:
        dynamic_floor_specs_base.append(
            ("xsec_alpha_paper", min(cfg.min_xsec_alpha_weight, _sleeve_cap("xsec_alpha_paper")), 0.98)
        )
    if cusum_scale_by_sleeve:
        dynamic_floor_specs_base = [
            (
                s_name,
                min(s_fl * cusum_scale_by_sleeve[s_name], _sleeve_cap(s_name))
                if s_name in cusum_scale_by_sleeve
                else s_fl,
                eq_m,
            )
            for s_name, s_fl, eq_m in dynamic_floor_specs_base
        ]

    dynamic_adjusted_floors: dict[str, float] = {}
    dynamic_released_by_sleeve: dict[str, float] = {}
    dynamic_released_total_w = 0.0
    idle_released_sleeves: set[str] = set()
    idle_floor_reallocated_w = 0.0
    event_driven_grace_sleeves: tuple[str, ...] = ("micro_alpha_paper",)
    grace_window_ms = 2 * 3_600_000
    eff_now_ms_idle = int(now_ms) if now_ms is not None else int(time.time() * 1000)

    def _is_event_driven_grace_exempt(s_name: str, eq_m: float) -> bool:
        if s_name not in event_driven_grace_sleeves or not _is_healthy_sleeve(s_name, eq_m):
            return False
        s_inf = sleeves.get(s_name) or {}
        if "last_tick_ms" in s_inf or "observed_at_ms" in s_inf:
            lt_ms = as_int(s_inf.get("last_tick_ms", s_inf.get("observed_at_ms")), 0)
            return lt_ms > 0 and (eff_now_ms_idle - lt_ms) <= grace_window_ms
        return True

    if eff_dynamic_idle_floor_release and dynamic_floor_specs_base:
        raw_base_floors = {
            s_name: s_fl
            for s_name, s_fl, eq_m in dynamic_floor_specs_base
            if s_fl > 0.0 and _is_healthy_sleeve(s_name, eq_m) and not _is_event_driven_grace_exempt(s_name, eq_m)
        }
        dep_by_floor_sleeve = {
            k: max(0.0, min(1.0, as_float((sleeves.get(k) or {}).get("deployed_frac"), 0.0)))
            for k in raw_base_floors
        }
        pos_by_floor_sleeve = {
            k: max(0, as_int((sleeves.get(k) or {}).get("positions_count"), 0))
            for k in raw_base_floors
        }
        idle_rel = compute_dynamic_idle_floor_release(
            raw_base_floors,
            dep_by_floor_sleeve,
            pos_by_floor_sleeve,
        )
        dynamic_adjusted_floors = dict(idle_rel.get("adjusted_floors") or {})
        dynamic_released_by_sleeve = dict(idle_rel.get("released_by_sleeve") or {})
        dynamic_released_total_w = float(idle_rel.get("released_total_weight") or 0.0)
        idle_released_sleeves = {
            k for k, v in dynamic_released_by_sleeve.items() if float(v) > 1e-9
        }

    idle_sweep_on = cfg.enable_idle_sleeve_hlp_sweep or cfg.enable_idle_sleeve_lending_sweep
    total_res_now = final["tier0_lending_reserve"] + final["hlp_savings_reserve"] + final.get("hyperevm_yield_stack", 0.0)
    if idle_sweep_on and total_res_now < cfg.max_idle_reserve_weight:
        t0_info_sweep = sleeves.get("tier0_lending_reserve") or {}
        t0_apr_sweep = as_float(
            t0_info_sweep.get("apr_pct"),
            cfg.default_tier0_lending_apr_pct,
        )
        hlp_apr_sweep = as_float(
            (sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"),
            cfg.default_hlp_apr_pct,
        )
        ys_cap_sweep = _effective_yield_stack_cap(cfg, t0_info_sweep)
        ys_blended_sweep, _ = _compute_yield_stack_blended_apr(cfg, t0_info_sweep, ys_cap_sweep)
        ys_sweep_eligible = (
            cfg.enable_yield_stack_priority_sweep
            and ys_cap_sweep > 0.0
            and bool(t0_info_sweep.get("yield_stack_healthy", False))
            and ys_blended_sweep > max(cfg.yield_stack_min_apr_pct, t0_apr_sweep)
            and ys_blended_sweep > hlp_apr_sweep
        )
        hlp_sweep_eligible = cfg.enable_idle_sleeve_hlp_sweep and not (
            cfg.enable_dynamic_reserve_yield_floor and t0_apr_sweep > hlp_apr_sweep + hlp_yield_floor_margin
        )
        room = max(0.0, cfg.max_idle_reserve_weight - total_res_now)
        for n in sorted(
            mn_weights.keys(),
            key=lambda k: max(0.0, min(1.0, as_float(sleeves.get(k, {}).get("deployed_frac"), 1.0))),
        ):
            if room <= 1e-6:
                break
            dep_f = max(0.0, min(1.0, as_float(sleeves.get(n, {}).get("deployed_frac"), 1.0)))
            s_pos_cnt = int(as_float(sleeves.get(n, {}).get("positions_count"), 0.0))
            flat_carry_zero_ok = (
                cfg.enable_yield_stack_priority_sweep
                and s_pos_cnt == 0
                and (dep_f <= 1e-6 or n == "spot_perp_paper")
                and n in ("spot_perp_paper", "hip3_paper", "cross_dex_paper", "boros_paper")
            ) or (n == "stat_arb_paper" and _is_flat_underwater_stat_arb(sleeves.get(n), cfg=cfg))
            min_retained = 0.0 if flat_carry_zero_ok else max(0.01, final[n] * dep_f)
            if n == "stat_arb_paper" and cfg.min_stat_arb_weight > 0.0:
                if _is_healthy_sleeve("stat_arb_paper", 0.98):
                    sa_fl_sw = dynamic_adjusted_floors.get(
                        "stat_arb_paper", min(cfg.min_stat_arb_weight, _sleeve_cap("stat_arb_paper"))
                    )
                    min_retained = max(min_retained, sa_fl_sw)
            elif n == "micro_alpha_paper" and cfg.min_micro_alpha_weight > 0.0:
                if _is_healthy_sleeve("micro_alpha_paper", 0.98):
                    # Micro-Alpha holds only :56:30..:15:00 UTC and is flat at :40 UTC when Autopilot runs,
                    # while sweeping its own idle cash internally into Tier-0. Retain its healthy floor.
                    ma_fl_sw = dynamic_adjusted_floors.get(
                        "micro_alpha_paper", min(cfg.min_micro_alpha_weight, _sleeve_cap("micro_alpha_paper"))
                    )
                    min_retained = max(min_retained, ma_fl_sw)
            elif n == "cex_dex_paper" and cfg.min_healthy_cex_dex_weight > 0.0:
                if _is_healthy_sleeve("cex_dex_paper", 0.99):
                    cx_fl_sw = dynamic_adjusted_floors.get(
                        "cex_dex_paper", min(cfg.min_healthy_cex_dex_weight, _sleeve_cap("cex_dex_paper"))
                    )
                    if cfg.sweep_all_idle_cash and dep_f < 0.35:
                        margin_budget_frac = min(1.0, max(0.15, dep_f * 1.35))
                        cx_fl_sw = min(cx_fl_sw, max(0.01, cfg.min_healthy_cex_dex_weight * margin_budget_frac))
                    elif cfg.sweep_all_idle_cash and dep_f < 0.65:
                        cx_est_apr = estimate_sleeve_expected_apr_pct(
                            "cex_dex_paper", sleeves, cfg=cfg, tier0_apr_pct=t0_apr_sweep
                        )
                        passive_bench_apr = max(t0_apr_sweep, ys_blended_sweep if ys_sweep_eligible else 0.0)
                        if cx_est_apr < passive_bench_apr:
                            cx_fl_sw = min(cx_fl_sw, max(0.01, final[n] * min(1.0, dep_f * 1.25)))
                    min_retained = max(min_retained, cx_fl_sw)
            elif n == "cross_dex_paper" and cfg.min_healthy_cross_dex_weight > 0.0:
                if _is_healthy_sleeve("cross_dex_paper", 0.99):
                    cd_fl_sw = dynamic_adjusted_floors.get(
                        "cross_dex_paper", min(cfg.min_healthy_cross_dex_weight, _sleeve_cap("cross_dex_paper"))
                    )
                    if cfg.sweep_all_idle_cash and dep_f < 0.35:
                        margin_budget_frac = min(1.0, max(0.15, dep_f * 1.35))
                        cd_fl_sw = min(cd_fl_sw, max(0.01, cfg.min_healthy_cross_dex_weight * margin_budget_frac))
                    min_retained = max(min_retained, cd_fl_sw)
            elif n in (
                "xsec_alpha_paper",
                "xs_funding_shock_paper",
                "xs_session_vol_paper",
                "xs_clv_pressure_paper",
                "xs_funding_vr_paper",
                "promoted_alpha_pool_paper",
            ):
                xs_info = sleeves.get(n) or {}
                xs_healthy = _is_healthy_sleeve(n, 0.98)
                xs_floor_cfg = {
                    "xsec_alpha_paper": cfg.min_xsec_alpha_weight,
                    "xs_funding_shock_paper": cfg.min_xs_funding_shock_weight,
                    "xs_session_vol_paper": cfg.min_xs_session_vol_weight,
                    "xs_clv_pressure_paper": cfg.min_xs_clv_pressure_weight,
                    "xs_funding_vr_paper": cfg.min_xs_funding_vr_weight,
                    "promoted_alpha_pool_paper": 0.0,
                }[n]
                if xs_healthy:
                    if xs_floor_cfg > 0.0:
                        xs_fl_sw = dynamic_adjusted_floors.get(n, min(xs_floor_cfg, _sleeve_cap(n)))
                        min_retained = max(min_retained, xs_fl_sw)
                    # Margin-leveraged XS baskets (1.5x gross at 3x per-leg) structurally hold ~50% equity
                    # as perp margin and ~50% as maintenance/Tier-0 collateral buffer; do not strip active XS sleeves.
                    if int(as_float(xs_info.get("positions_count"), 0.0)) > 0 and dep_f >= 0.35:
                        min_retained = max(min_retained, final[n])
            if (cfg.sweep_all_idle_cash or dep_f < cfg.idle_sleeve_max_deployed_frac or flat_carry_zero_ok) and final[n] > min_retained:
                sweep_frac = 1.0 if (cfg.sweep_all_idle_cash or flat_carry_zero_ok) else cfg.idle_sleeve_sweep_fraction
                eff_idle_frac = 1.0 if flat_carry_zero_ok else (1.0 - dep_f)
                sweep_w = min(room, final[n] * eff_idle_frac * sweep_frac, final[n] - min_retained)
                if sweep_w > 0.005:
                    final[n] -= sweep_w
                    rem_sweep = sweep_w
                    if ys_sweep_eligible:
                        cur_ys_sw = final.get("hyperevm_yield_stack", 0.0)
                        ys_add_sw = min(rem_sweep, max(0.0, ys_cap_sweep - cur_ys_sw))
                        if ys_add_sw > 1e-6:
                            final["hyperevm_yield_stack"] = cur_ys_sw + ys_add_sw
                            rem_sweep -= ys_add_sw
                    sp_after = final["spot_perp_paper"]
                    direct_hlp_cap_now = (
                        0.0
                        if cfg.target_hlp_reserve_weight <= 0.0
                        else max(0.0, cfg.max_hlp_reserve_weight - sp_after * internal_hlp_share)
                    )
                    if rem_sweep > 1e-6 and hlp_sweep_eligible and final["hlp_savings_reserve"] < direct_hlp_cap_now:
                        hlp_add = min(rem_sweep, max(0.0, direct_hlp_cap_now - final["hlp_savings_reserve"]))
                        final["hlp_savings_reserve"] += hlp_add
                        rem_sweep -= hlp_add
                    if rem_sweep > 1e-6:
                        final["tier0_lending_reserve"] += rem_sweep
                    room -= sweep_w

    # Look-through HLP cap: cap spot_perp_paper if w_sp * internal_hlp_share > max_hlp_reserve_weight,
    # then cap direct HLP so direct HLP + spot_perp_w * internal_hlp_share <= max_hlp_reserve_weight.
    if internal_hlp_share > 1e-6 and final["spot_perp_paper"] * internal_hlp_share > cfg.max_hlp_reserve_weight:
        sp_cap = cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6)
        excess_sp = final["spot_perp_paper"] - sp_cap
        final["spot_perp_paper"] = sp_cap
        final["tier0_lending_reserve"] += excess_sp
    direct_hlp_cap = max(0.0, cfg.max_hlp_reserve_weight - final["spot_perp_paper"] * internal_hlp_share)
    if final["hlp_savings_reserve"] > direct_hlp_cap:
        excess_hlp = final["hlp_savings_reserve"] - direct_hlp_cap
        final["hlp_savings_reserve"] = direct_hlp_cap
        final["tier0_lending_reserve"] += excess_hlp

    # Optional look-through master Tier-0 floor (when child sleeves already sweep >= 25% NAV to T+0 Tier-0)
    eff_min_master_tier0 = float(cfg.min_tier0_reserve_weight)
    if cfg.min_lookthrough_tier0_weight > 0.0:
        child_swept_t0_est = sum(
            max(0.0, final.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
            for sk in eligible_mn
        )
        eff_min_master_tier0 = max(
            0.0,
            min(cfg.min_tier0_reserve_weight, cfg.min_lookthrough_tier0_weight - child_swept_t0_est),
        )

    # Controlled HyperEVM Yield Stack (<= effective single-protocol/total cap) from idle treasury cash above eff_min_master_tier0
    if cfg.max_yield_stack_weight > 0.0:
        t0_info = sleeves.get("tier0_lending_reserve") or {}
        ys_healthy = bool(t0_info.get("yield_stack_healthy", False))
        ys_apr = as_float(t0_info.get("yield_stack_apr_pct"), 0.0)
        t0_apr = as_float(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        eff_ys_cap_tr = _effective_yield_stack_cap(cfg, t0_info)
        if ys_healthy and ys_apr > max(cfg.yield_stack_min_apr_pct, t0_apr) and eff_ys_cap_tr > 0.0:
            idle_treasury = max(0.0, final["tier0_lending_reserve"] - eff_min_master_tier0)
            cur_ys_w = final.get("hyperevm_yield_stack", 0.0)
            ys_add = min(max(0.0, eff_ys_cap_tr - cur_ys_w), idle_treasury)
            if ys_add > 0.005 or (cur_ys_w > 0.0 and ys_add > 1e-6):
                final["tier0_lending_reserve"] -= ys_add
                final["hyperevm_yield_stack"] = cur_ys_w + ys_add

    # Pre-compute healthy protected floors across all active MN sleeves so floor enforcement never cannibalizes
    # another healthy floor-configured sleeve (fixes xsec_alpha & xs_funding_shock starvation to 1.0%).
    floor_specs: list[tuple[str, float, float]] = [
        (s_name, dynamic_adjusted_floors.get(s_name, s_fl), eq_m)
        for s_name, s_fl, eq_m in dynamic_floor_specs_base
    ]

    protected_floors: dict[str, float] = {
        s_name: s_fl for s_name, s_fl, eq_m in floor_specs if s_fl > 0.0 and _is_healthy_sleeve(s_name, eq_m)
    }
    if cfg.max_xs_cluster_weight > 0.0:
        xs_floor_keys = [k for k in protected_floors if SLEEVE_RISK_CLUSTERS.get(k) == "xs_momentum_cluster"]
        xs_floor_sum = sum(protected_floors[k] for k in xs_floor_keys)
        if xs_floor_sum > cfg.max_xs_cluster_weight + 1e-9:
            xs_fl_scale = cfg.max_xs_cluster_weight / xs_floor_sum
            for k in xs_floor_keys:
                protected_floors[k] *= xs_fl_scale
            floor_specs = [
                (sn, protected_floors[sn] if sn in xs_floor_keys else sfl, eqm)
                for sn, sfl, eqm in floor_specs
            ]
    allow_hlp_floor_fallback = bool(
        cfg.enable_yield_stack_priority_sweep
        or cfg.min_xs_funding_shock_weight > 0.0
        or cfg.min_xs_session_vol_weight > 0.0
        or cfg.min_xs_clv_pressure_weight > 0.0
        or cfg.min_xs_funding_vr_weight > 0.0
        or cfg.min_xsec_alpha_weight > 0.0
    )
    for s_name, s_floor, _eq_m in floor_specs:
        if s_name not in protected_floors:
            continue
        if final.get(s_name, 0.0) < s_floor - 1e-6:
            need_s = s_floor - final.get(s_name, 0.0)
            take_t0 = min(need_s, max(0.0, final["tier0_lending_reserve"] - eff_min_master_tier0))
            final["tier0_lending_reserve"] -= take_t0
            final[s_name] = final.get(s_name, 0.0) + take_t0
            need_s -= take_t0
            if need_s > 1e-6:
                donors_mn = [
                    (
                        n,
                        max(
                            0.0,
                            final.get(n, 0.0)
                            - max(
                                0.0
                                if (
                                    cfg.enable_yield_stack_priority_sweep
                                    and (
                                        (
                                            int(as_float((sleeves.get(n) or {}).get("positions_count"), 0.0)) == 0
                                            and n in ("spot_perp_paper", "hip3_paper", "cross_dex_paper", "boros_paper")
                                        )
                                        or (
                                            n == "stat_arb_paper"
                                            and _is_flat_underwater_stat_arb(sleeves.get(n), cfg=cfg)
                                        )
                                    )
                                )
                                else 0.01,
                                protected_floors.get(n, 0.0),
                            ),
                        ),
                    )
                    for n in eligible_mn
                    if n != s_name
                ]
                donors_mn = [(n, avail_n) for n, avail_n in donors_mn if avail_n > 1e-6]
                donor_tot = sum(avail_n for _, avail_n in donors_mn)
                if donor_tot > 1e-6:
                    take_mn = min(need_s, donor_tot)
                    for n, avail_n in donors_mn:
                        cut = min(avail_n, take_mn * (avail_n / donor_tot))
                        final[n] -= cut
                        final[s_name] = final.get(s_name, 0.0) + cut
                        need_s -= cut
            locked_hlp_floor = max(0.0, float(locked_hlp_weight)) if hlp_lockup_active else 0.0
            if need_s > 1e-6 and allow_hlp_floor_fallback and final.get("hlp_savings_reserve", 0.0) > locked_hlp_floor + 1e-6:
                take_hlp = min(need_s, final["hlp_savings_reserve"] - locked_hlp_floor)
                final["hlp_savings_reserve"] -= take_hlp
                final[s_name] = final.get(s_name, 0.0) + take_hlp
                need_s -= take_hlp
            if need_s > 1e-6 and allow_hlp_floor_fallback and final.get("hyperevm_yield_stack", 0.0) > 1e-6:
                take_ys = min(need_s, final["hyperevm_yield_stack"])
                final["hyperevm_yield_stack"] -= take_ys
                final[s_name] = final.get(s_name, 0.0) + take_ys
                need_s -= take_ys

    # Dynamic idle-floor release reallocation: route unused weight from empty (<5% deployed, 0 positions)
    # floor-configured sleeves into active deployed carry/MN sleeves and yield-collateral reserves.
    if eff_dynamic_idle_floor_release and idle_released_sleeves:
        freed_total = 0.0
        for s_name in sorted(idle_released_sleeves):
            adj_fl = dynamic_adjusted_floors.get(s_name, 0.0)
            if final.get(s_name, 0.0) > adj_fl + 1e-6:
                freed_s = final[s_name] - adj_fl
                final[s_name] = adj_fl
                freed_total += freed_s
        if freed_total > 1e-6:
            idle_floor_reallocated_w = freed_total
            rem_freed = freed_total
            _carry_pref = {"spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper"}
            t0_info_rel = sleeves.get("tier0_lending_reserve") or {}
            t0_apr_rel = as_float(t0_info_rel.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
            active_recipients = [
                n
                for n in eligible_mn
                if n not in idle_released_sleeves
                and n not in cusum_scale_by_sleeve
                and (
                    as_int((sleeves.get(n) or {}).get("positions_count"), 0) > 0
                    or as_float((sleeves.get(n) or {}).get("deployed_frac"), 0.0) >= 0.05
                )
            ]
            active_recipients.sort(
                key=lambda n: (
                    min(1.0, max(0.20, as_float((sleeves.get(n) or {}).get("deployed_frac"), 0.0) * 1.35))
                    * max(0.0, estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=t0_apr_rel) - t0_apr_rel),
                    1 if n in _carry_pref else 0,
                    final.get(n, 0.0),
                ),
                reverse=True,
            )
            for n in active_recipients:
                if rem_freed <= 1e-6:
                    break
                if _xs_lacks_robust_edge(
                    n, estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=t0_apr_rel), t0_apr_rel, cfg
                ):
                    continue
                cap_n = _sleeve_cap(n)
                dep_n = max(0.0, min(1.0, as_float((sleeves.get(n) or {}).get("deployed_frac"), 0.0)))
                if cfg.sweep_all_idle_cash and n in _carry_pref and dep_n < 0.35:
                    cap_n = min(cap_n, max(final.get(n, 0.0), cap_n * min(1.0, max(0.15, dep_n * 1.35))))
                room_n = max(0.0, cap_n - final.get(n, 0.0))
                if cfg.max_xs_cluster_weight > 0.0 and SLEEVE_RISK_CLUSTERS.get(n) == "xs_momentum_cluster":
                    xs_tot = sum(
                        final.get(xk, 0.0)
                        for xk in eligible_mn
                        if SLEEVE_RISK_CLUSTERS.get(xk) == "xs_momentum_cluster"
                    )
                    room_n = min(room_n, max(0.0, cfg.max_xs_cluster_weight - xs_tot))
                if room_n > 1e-6:
                    add_n = min(rem_freed, room_n)
                    final[n] = final.get(n, 0.0) + add_n
                    rem_freed -= add_n
            if rem_freed > 1e-6 and cfg.max_yield_stack_weight > 0.0:
                eff_ys_cap_rel = _effective_yield_stack_cap(cfg, t0_info_rel)
                ys_apr_rel = as_float(t0_info_rel.get("yield_stack_apr_pct"), 0.0)
                if (
                    bool(t0_info_rel.get("yield_stack_healthy", False))
                    and ys_apr_rel > max(cfg.yield_stack_min_apr_pct, t0_apr_rel)
                    and eff_ys_cap_rel > 0.0
                ):
                    cur_ys_rel = final.get("hyperevm_yield_stack", 0.0)
                    ys_add_rel = min(rem_freed, max(0.0, eff_ys_cap_rel - cur_ys_rel))
                    if ys_add_rel > 1e-6:
                        final["hyperevm_yield_stack"] = cur_ys_rel + ys_add_rel
                        rem_freed -= ys_add_rel
            if rem_freed > 1e-6:
                final["tier0_lending_reserve"] += rem_freed

    # Recompute look-through master Tier-0 floor AFTER donor reallocations so trimming a child
    # sleeve that held swept Tier-0 cash cannot leave look-through Tier-0 below the floor.
    if cfg.min_lookthrough_tier0_weight > 0.0:
        for _ in range(3):
            child_swept_t0_post = sum(
                max(0.0, final.get(sk, 0.0)) * max(0.0, min(1.0, as_float((sleeves.get(sk) or {}).get("swept_share"), 0.0)))
                for sk in eligible_mn
            )
            eff_min_master_tier0 = max(
                0.0,
                min(cfg.min_tier0_reserve_weight, cfg.min_lookthrough_tier0_weight - child_swept_t0_post),
            )
            shortfall_t0 = eff_min_master_tier0 - final.get("tier0_lending_reserve", 0.0)
            if shortfall_t0 <= 1e-6:
                break
            pulled_t0 = 0.0
            for passive_k in ("hyperevm_yield_stack", "hlp_savings_reserve"):
                if shortfall_t0 <= 1e-6:
                    break
                p_floor = max(0.0, float(locked_hlp_weight)) if (passive_k == "hlp_savings_reserve" and hlp_lockup_active) else 0.0
                avail_p = max(0.0, final.get(passive_k, 0.0) - p_floor)
                if avail_p > 1e-6:
                    take_p = min(shortfall_t0, avail_p)
                    final[passive_k] = final.get(passive_k, 0.0) - take_p
                    final["tier0_lending_reserve"] += take_p
                    shortfall_t0 -= take_p
                    pulled_t0 += take_p
            if shortfall_t0 > 1e-6 and eligible_mn:
                # Prefer trimming excess unprotected MN sleeves (lowest swept_share first so each unit maximizes look-through lift)
                mn_excess = [
                    (
                        n,
                        max(0.0, final.get(n, 0.0) - protected_floors.get(n, 0.0)),
                        max(0.0, min(1.0, as_float((sleeves.get(n) or {}).get("swept_share"), 0.0))),
                    )
                    for n in eligible_mn
                ]
                for n, avail_n, _sw in sorted(mn_excess, key=lambda x: x[2]):
                    if shortfall_t0 <= 1e-6:
                        break
                    if avail_n > 1e-6:
                        take_n = min(shortfall_t0, avail_n)
                        final[n] -= take_n
                        final["tier0_lending_reserve"] += take_n
                        shortfall_t0 -= take_n
                        pulled_t0 += take_n
            if shortfall_t0 > 1e-6 and protected_floors:
                prot_tot = sum(max(0.0, final.get(n, 0.0)) for n in protected_floors)
                if prot_tot > 1e-6:
                    take_pr = min(shortfall_t0, prot_tot)
                    for n in protected_floors:
                        cur_n = max(0.0, final.get(n, 0.0))
                        cut_n = min(cur_n, take_pr * (cur_n / prot_tot))
                        final[n] = cur_n - cut_n
                        final["tier0_lending_reserve"] += cut_n
                        shortfall_t0 -= cut_n
                        pulled_t0 += cut_n
            if pulled_t0 <= 1e-9:
                break

    # Enforce Tier-0 reserve ceiling (JIT Margin Sweep) when max_tier0_reserve_weight < 1.0
    eff_tier0_cap = max(eff_min_master_tier0, cfg.max_tier0_reserve_weight)
    if cfg.max_tier0_reserve_weight < 1.0 and final["tier0_lending_reserve"] > eff_tier0_cap + 1e-6:
        excess_t0 = final["tier0_lending_reserve"] - eff_tier0_cap
        final["tier0_lending_reserve"] = eff_tier0_cap
        t0_info_cap = sleeves.get("tier0_lending_reserve") or {}
        t0_apr_cap = as_float(t0_info_cap.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        hlp_apr_cap = as_float((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct)
        hlp_inflow_cap = min(cfg.target_hlp_reserve_weight, direct_hlp_cap)
        hlp_room = max(0.0, hlp_inflow_cap - final["hlp_savings_reserve"])
        hlp_eligible_cap = (
            (not cfg.enable_dynamic_reserve_yield_floor or hlp_apr_cap >= t0_apr_cap - hlp_yield_floor_margin)
            and hlp_room > 1e-6
        )
        cur_ys = final.get("hyperevm_yield_stack", 0.0)
        eff_ys_cap_t0 = _effective_yield_stack_cap(cfg, t0_info_cap)
        ys_apr_cap, _ = _compute_yield_stack_blended_apr(cfg, t0_info_cap, max(eff_ys_cap_t0, cur_ys, 0.05))
        ys_beats_t0 = (not cfg.enable_dynamic_reserve_yield_floor) or (
            ys_apr_cap > max(cfg.yield_stack_min_apr_pct, t0_apr_cap)
        )
        ys_room = max(0.0, eff_ys_cap_t0 - cur_ys)
        ys_eligible_cap = (
            eff_ys_cap_t0 > 0.0
            and bool(t0_info_cap.get("yield_stack_healthy", False))
            and ys_beats_t0
            and ys_room > 1e-6
        )
        if cfg.enable_yield_stack_priority_sweep and ys_eligible_cap and ys_apr_cap > hlp_apr_cap and excess_t0 > 1e-6:
            add_ys = min(excess_t0, ys_room)
            final["hyperevm_yield_stack"] = cur_ys + add_ys
            excess_t0 -= add_ys
            if hlp_eligible_cap and excess_t0 > 1e-6:
                add_hlp = min(excess_t0, hlp_room)
                final["hlp_savings_reserve"] += add_hlp
                excess_t0 -= add_hlp
        elif hlp_eligible_cap and ys_eligible_cap and excess_t0 > 1e-6:
            hlp_tgt_w = max(1e-9, cfg.target_hlp_reserve_weight)
            ys_tgt_w = max(1e-9, eff_ys_cap_t0)
            tot_tgt_w = hlp_tgt_w + ys_tgt_w
            add_hlp = min(hlp_room, excess_t0 * (hlp_tgt_w / tot_tgt_w))
            add_ys = min(ys_room, excess_t0 * (ys_tgt_w / tot_tgt_w))
            rem_ex = max(0.0, excess_t0 - add_hlp - add_ys)
            if rem_ex > 1e-6:
                if add_hlp < hlp_room:
                    more_h = min(rem_ex, hlp_room - add_hlp)
                    add_hlp += more_h
                    rem_ex -= more_h
                if rem_ex > 1e-6 and add_ys < ys_room:
                    more_y = min(rem_ex, ys_room - add_ys)
                    add_ys += more_y
                    rem_ex -= more_y
            final["hlp_savings_reserve"] += add_hlp
            final["hyperevm_yield_stack"] = cur_ys + add_ys
            excess_t0 = rem_ex
        else:
            if hlp_eligible_cap and excess_t0 > 1e-6:
                add_hlp = min(excess_t0, hlp_room)
                final["hlp_savings_reserve"] += add_hlp
                excess_t0 -= add_hlp
            if ys_eligible_cap and excess_t0 > 1e-6:
                add_ys = min(excess_t0, ys_room)
                final["hyperevm_yield_stack"] = cur_ys + add_ys
                excess_t0 -= add_ys
        if excess_t0 > 1e-6 and eligible_mn:
            est_apr_by_mn = {
                k: estimate_sleeve_expected_apr_pct(k, sleeves, cfg=cfg, tier0_apr_pct=t0_apr_cap)
                for k in eligible_mn
            }
            for n in sorted(eligible_mn, key=lambda k: (est_apr_by_mn[k], final.get(k, 0.0)), reverse=True):
                if excess_t0 <= 1e-6:
                    break
                if n in idle_released_sleeves or n in cusum_scale_by_sleeve:
                    continue
                if n not in _EVENT_ALPHA_SLEEVES and est_apr_by_mn[n] < t0_apr_cap:
                    continue
                if _xs_lacks_robust_edge(n, est_apr_by_mn[n], t0_apr_cap, cfg):
                    continue
                cap_n = _sleeve_cap(n)
                room_n = max(0.0, cap_n - final[n])
                if cfg.max_xs_cluster_weight > 0.0 and SLEEVE_RISK_CLUSTERS.get(n) == "xs_momentum_cluster":
                    xs_cur_tot = sum(
                        final.get(xk, 0.0)
                        for xk in eligible_mn
                        if SLEEVE_RISK_CLUSTERS.get(xk) == "xs_momentum_cluster"
                    )
                    room_n = min(room_n, max(0.0, cfg.max_xs_cluster_weight - xs_cur_tot))
                if room_n > 1e-6:
                    add_n = min(excess_t0, room_n)
                    final[n] += add_n
                    excess_t0 -= add_n
        if excess_t0 > 1e-6:
            final["tier0_lending_reserve"] += excess_t0

    if cfg.max_xs_cluster_weight > 0.0:
        xs_post_excess = _enforce_xs_cluster_cap_on_weights(
            final,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=shrunk_quality_scores,
        )
        if xs_post_excess > 1e-9:
            final["tier0_lending_reserve"] += xs_post_excess

    # Preserve HLP target cap under all paths; active 96h lockup is enforced on actual/planned execution weights.

    # Clean final sum == 1.0 (absorb rounding residual in tier0_lending_reserve unless that breaches min_tier0_reserve_weight)
    s_tot = sum(final.values()) or 1.0
    final = {k: round(v / s_tot, 4) for k, v in final.items()}
    if cfg.max_xs_cluster_weight > 0.0:
        xs_round_trim = _trim_rounded_xs_cluster_overflow(
            final,
            max_xs_cluster_weight=cfg.max_xs_cluster_weight,
            quality_scores=shrunk_quality_scores,
        )
        if xs_round_trim > 0.0:
            final["tier0_lending_reserve"] = round(final["tier0_lending_reserve"] + xs_round_trim, 4)
    diff = round(1.0 - sum(final.values()), 4)
    if diff != 0.0:
        cand_tier0 = round(final["tier0_lending_reserve"] + diff, 4)
        if cand_tier0 >= eff_min_master_tier0 - 1e-9 or not eligible_mn:
            final["tier0_lending_reserve"] = cand_tier0
        else:
            non_xs_mn = [
                n for n in eligible_mn if cfg.max_xs_cluster_weight <= 0.0 or SLEEVE_RISK_CLUSTERS.get(n) != "xs_momentum_cluster"
            ]
            fallback_pool = non_xs_mn if non_xs_mn else eligible_mn
            if diff < 0.0:
                rem_diff = -diff
                for pool in (fallback_pool, eligible_mn):
                    for cand_n in sorted(
                        pool,
                        key=lambda n: final.get(n, 0.0) - protected_floors.get(n, 0.0),
                        reverse=True,
                    ):
                        if rem_diff <= 1e-9:
                            break
                        hr_n = max(0.0, round(final.get(cand_n, 0.0) - protected_floors.get(cand_n, 0.0), 4))
                        if hr_n > 0.0:
                            cut_n = min(rem_diff, hr_n)
                            final[cand_n] = round(final.get(cand_n, 0.0) - cut_n, 4)
                            rem_diff = round(rem_diff - cut_n, 4)
                    if rem_diff <= 1e-9:
                        break
                if rem_diff > 1e-9:
                    largest_mn = max(fallback_pool, key=lambda n: final.get(n, 0.0))
                    final[largest_mn] = round(max(0.0, final[largest_mn] - rem_diff), 4)
            else:
                cap_pool = [n for n in fallback_pool if final.get(n, 0.0) + diff <= _sleeve_cap(n) + 1e-9]
                target_pool = cap_pool if cap_pool else fallback_pool
                largest_mn = max(target_pool, key=lambda n: final.get(n, 0.0))
                final[largest_mn] = round(max(0.0, final[largest_mn] + diff), 4)
    if protected_floors_out is not None:
        protected_floors_out.clear()
        protected_floors_out.update(
            {k: round(float(v), 6) for k, v in protected_floors.items() if float(v) > 0.0}
        )
    if idle_floor_release_telemetry_out is not None:
        idle_floor_release_telemetry_out.clear()
        idle_floor_release_telemetry_out.update(
            {
                "enabled": bool(eff_dynamic_idle_floor_release),
                "adjusted_floors": {
                    k: round(float(v), 6) for k, v in sorted(dynamic_adjusted_floors.items())
                },
                "released_total_weight": round(float(dynamic_released_total_w), 6),
                "released_by_sleeve": {
                    k: round(float(v), 6) for k, v in sorted(dynamic_released_by_sleeve.items())
                },
                "reallocated_weight": round(float(idle_floor_reallocated_w), 6),
            }
        )
    if cusum_decay_telemetry_out is not None:
        cusum_decay_telemetry_out.clear()
        cusum_decay_telemetry_out.update(
            {
                "enabled": bool(eff_cusum_alpha_brake),
                "braked_sleeves": sorted(cusum_scale_by_sleeve.keys()),
                "quarantined_sleeves": sorted(
                    k for k, st in cusum_states.items() if st.status == "quarantine"
                ),
                "warn_sleeves": sorted(
                    k for k, st in cusum_states.items() if st.status == "warn"
                ),
                "budget_scales": {
                    k: round(float(v), 6) for k, v in sorted(cusum_scale_by_sleeve.items())
                },
                "sleeves": {k: st.to_dict() for k, st in sorted(cusum_states.items())},
            }
        )
    return final


# --------------------------------------------------------------------------- Master Tick Engine


def _build_projection_caps(
    weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    internal_hlp_share: float,
    cusum_budget_scales: dict[str, float] | None = None,
) -> dict[str, float]:
    """Build per-key upper weight caps for capped-simplex projection."""
    eff_gate = sleeves.get("_go_live_gate") if isinstance(sleeves.get("_go_live_gate"), dict) else None
    sa_confirmed = _is_14d_track_confirmed(
        "stat_arb_paper", sleeves.get("stat_arb_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    ma_confirmed = _is_14d_track_confirmed(
        "micro_alpha_paper", sleeves.get("micro_alpha_paper") or {}, cfg=cfg, go_live_gate=eff_gate
    )
    non_sleeve_keys = {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
        "crisis_cta",
    }
    caps: dict[str, float] = {
        "crisis_cta": max(0.0, float(cfg.max_directional_weight)),
        "hyperevm_yield_stack": _effective_yield_stack_cap(cfg, sleeves.get("tier0_lending_reserve") or {}),
    }
    for k in weights:
        if k not in non_sleeve_keys:
            cap_k = _compute_sleeve_hard_cap(
                k,
                sleeves,
                cfg=cfg,
                internal_hlp_share=internal_hlp_share,
                sa_confirmed=sa_confirmed,
                ma_confirmed=ma_confirmed,
            )
            if cusum_budget_scales and k in cusum_budget_scales:
                cap_k *= max(0.0, min(1.0, as_float(cusum_budget_scales[k], 1.0)))
            caps[k] = cap_k
    if internal_hlp_share > 1e-6 and "spot_perp_paper" in weights:
        sp_hlp_cap = cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6)
        caps["spot_perp_paper"] = min(caps.get("spot_perp_paper", sp_hlp_cap), sp_hlp_cap)
    return caps
