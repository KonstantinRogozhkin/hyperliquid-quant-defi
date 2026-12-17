"""Market-neutral sleeve eligibility, reserve splitting, and shrinkage risk-parity score helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.caps import (
    _evaluate_promoted_pool_for_autopilot,
    _extract_readiness_meta,
    _is_boros_sandbox_eligible,
    _is_negative_itd_observation_sleeve,
)
from hl_quant.autopilot.config import (
    AutopilotConfig,
    DEFAULT_BASE_WEIGHTS,
    SLEEVE_CATEGORY,
)
from hl_quant.autopilot.expected_returns import estimate_sleeve_expected_apr_pct
from hl_quant.autopilot.sleeve_quality import (
    _is_flat_underwater_stat_arb,
    _sleeve_graduation_baseline_equity_usd,
)
from hl_quant.autopilot.yield_stack import (
    _compute_yield_stack_blended_apr,
    _effective_yield_stack_cap,
)
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.strategy_registry import carry_stress_ids
from hl_quant.portfolio.projection import (
    SLEEVE_RISK_CLUSTERS,
    _sleeve_sharpe_and_vol,
    _solve_erc_tilt_scores,
    ledoit_wolf_shrink_corr,
    ledoit_wolf_shrink_cov,
)


def _select_eligible_mn_sleeves(
    mn_candidates: list[str],
    sleeves: dict[str, dict[str, Any]],
    *,
    daily_returns: dict[str, Any] | None,
    cfg: AutopilotConfig,
) -> tuple[
    list[str],
    dict[str, float],
    dict[str, float],
    dict[str, list[float]],
    dict[str, list[float] | None],
]:
    """Filter market-neutral candidates by track-record, payback, and readiness gates."""
    eligible_mn: list[str] = []
    sharpe_map: dict[str, float] = {}
    vol_map: dict[str, float] = {}
    rets_map: dict[str, list[float]] = {}
    dts_map: dict[str, list[float] | None] = {}
    carry_payback_sleeves = carry_stress_ids()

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
        if cfg.exclude_zero_payback_underwater_sleeves and name in carry_payback_sleeves:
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

    return eligible_mn, sharpe_map, vol_map, rets_map, dts_map


def _split_autopilot_reserve(
    total_res_w: float,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    hlp_yield_floor_margin: float,
    sp_w: float = 0.0,
    sp_hlp_share: float = 0.0,
) -> tuple[float, float, float]:
    """Split reserve weight across Tier-0 Lending, HLP Savings, and HyperEVM Yield Stack."""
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


def _compute_raw_mn_optimizer_scores(
    eligible_mn: list[str],
    sleeves: dict[str, dict[str, Any]],
    *,
    daily_returns: dict[str, Any] | None,
    cfg: AutopilotConfig,
    rets_map: dict[str, list[float]],
    dts_map: dict[str, list[float] | None],
    sharpe_map: dict[str, float],
    vol_map: dict[str, float],
    shrunk_quality_scores: dict[str, float],
    sa_confirmed: bool,
    ma_confirmed: bool,
) -> dict[str, float]:
    """Blend sleeve priors with Ledoit-Wolf / ERC inverse-volatility risk-parity tilts."""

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
        if len(rets_n) >= cfg.min_history_ticks_for_opt and (
            cfg.min_risk_parity_days <= 0.0 or hist_days >= cfg.min_risk_parity_days
        ):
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
                    mat = np.column_stack(
                        [np.asarray((sleeves[n].get("returns") or [])[-min_len:], dtype=float) for n in with_hist]
                    )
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
        tilts_map: dict[str, float] = {}
        prior_mult_map: dict[str, float] = {}
        for n in opt_sleeves:
            # Tilt on Sharpe in excess of Tier-0: a sleeve accruing mostly its swept reserve has a tiny
            # vol and a large raw Sharpe even while it earns less than the reserve itself.
            excess_sharpe = (
                _sleeve_sharpe_and_vol(rets_map[n], dt_hours=dts_map.get(n), rf_apr=tier0_ref_apr / 100.0)[0]
                if n in rets_map
                else sharpe_map[n]
            )
            base_tilt = max(0.25, min(2.5, 1.0 + 0.25 * excess_sharpe))
            if cfg.carry_tilt_strength > 0.0:
                est_apr_n = estimate_sleeve_expected_apr_pct(n, sleeves, cfg=cfg, tier0_apr_pct=tier0_ref_apr)
                excess_apr_n = est_apr_n - tier0_ref_apr
                carry_mult = max(0.35, min(2.25, 1.0 + float(cfg.carry_tilt_strength) * (excess_apr_n / 10.0)))
                base_tilt = max(0.25, min(3.0, base_tilt * carry_mult))
                # The fixed prior is half of the raw score and blind to returns: a sleeve expected to earn
                # below Tier-0 keeps it only in proportion (fully gone at -10% / strength excess, -4% at 2.5),
                # so a low-vol sub-reserve book (HIP-3 3.6% vs 7.25%) no longer holds a strategic 7% slot.
                prior_mult_map[n] = max(0.0, min(1.0, 1.0 + float(cfg.carry_tilt_strength) * (excess_apr_n / 10.0)))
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
                from hl_quant.analytics.performance import compute_shrunk_correlation_matrix

                corr_res = compute_shrunk_correlation_matrix(dr_map)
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
            prior = _sleeve_prior(n) * prior_mult_map.get(n, 1.0)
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

    return raw
