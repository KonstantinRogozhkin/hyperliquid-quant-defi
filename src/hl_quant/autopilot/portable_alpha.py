"""Portable-alpha overlay: realized vol, overlay metrics and ``compute_portable_alpha_overlay``.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.portfolio.projection import _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.config import (
    AutopilotConfig,
    HOURS_PER_YEAR,
    PORTABLE_ALPHA_ELIGIBLE_SLEEVES,
    _PORTABLE_ALPHA_VOL_FLOOR_PCT,
)
from hl_quant.autopilot.caps import _extract_readiness_meta, fixed_sleeve_cap
from hl_quant.autopilot.expected_returns import estimate_sleeve_expected_apr_pct, estimate_sleeve_obs_days_and_vol_pct
from hl_quant.autopilot.sleeve_quality import _sleeve_health_baseline_equity_usd


def _compute_realized_portfolio_ann_vol_pct(
    ticks_path: Path,
    cur_equity_usd: float,
    now_ms: int,
    *,
    lookback_days: int = 30,
) -> float | None:
    """Compute causal annualized realized portfolio volatility (%) from ``ticks.parquet`` + current tick.

    Prefers daily close-to-close returns once >= 5 UTC calendar days are present (preventing
    intraday noise bias), and falls back to cadence-normalized tick returns once >= 12 ticks span
    at least 12 hours. Returns ``None`` during cold start so callers rely on ex-ante estimates.
    """
    if not ticks_path.is_file() or not math.isfinite(cur_equity_usd) or cur_equity_usd <= 0.0:
        return None
    try:
        df = pd.read_parquet(ticks_path)
    except Exception:
        return None
    if df.empty or "tick_ms" not in df.columns or "equity_usd" not in df.columns:
        return None
    cutoff_ms = int(now_ms) - max(7, int(lookback_days)) * 86_400_000
    rows: list[tuple[int, float]] = []
    has_ng = "nav_guard_triggered" in df.columns
    for rec in df.to_dict(orient="records"):
        if has_ng:
            ng_v = rec.get("nav_guard_triggered")
            if ng_v is not None and bool(pd.notna(ng_v)) and bool(ng_v):
                continue
        t_ms = as_int(rec.get("tick_ms"), 0)
        eq_v = as_float(rec.get("equity_usd"), 0.0)
        if cutoff_ms <= t_ms < int(now_ms) and eq_v > 0.0 and math.isfinite(eq_v):
            rows.append((t_ms, eq_v))
    rows.append((int(now_ms), float(cur_equity_usd)))
    rows.sort(key=lambda kv: kv[0])
    if len(rows) < 5:
        return None

    # Deduplicate identical timestamps keeping latest equity
    dedup: list[tuple[int, float]] = []
    for t_ms, eq_v in rows:
        if dedup and dedup[-1][0] == t_ms:
            dedup[-1] = (t_ms, eq_v)
        else:
            dedup.append((t_ms, eq_v))

    # 1. Daily UTC close-to-close volatility once >= 5 distinct calendar days exist
    daily_closes: dict[int, float] = {}
    for t_ms, eq_v in dedup:
        daily_closes[int(t_ms // 86_400_000)] = eq_v
    if len(daily_closes) >= 5:
        day_keys = sorted(daily_closes.keys())
        day_rets: list[float] = []
        for idx in range(1, len(day_keys)):
            prev_eq = daily_closes[day_keys[idx - 1]]
            cur_eq = daily_closes[day_keys[idx]]
            gap_d = max(1, day_keys[idx] - day_keys[idx - 1])
            if prev_eq > 0.0:
                r = (cur_eq / prev_eq) - 1.0
                if math.isfinite(r):
                    day_rets.append(r / math.sqrt(float(gap_d)))
        if len(day_rets) >= 4:
            mean_r = sum(day_rets) / len(day_rets)
            var_r = sum((r - mean_r) ** 2 for r in day_rets) / (len(day_rets) - 1)
            vol_pct = math.sqrt(max(0.0, var_r)) * math.sqrt(365.0) * 100.0
            if math.isfinite(vol_pct):
                return round(min(200.0, max(0.0, vol_pct)), 3)

    # 2. Sub-daily fallback once >= 12 ticks span >= 12 hours
    span_h = (dedup[-1][0] - dedup[0][0]) / 3_600_000.0
    if len(dedup) >= 12 and span_h >= 12.0:
        norm_rets: list[float] = []
        for idx in range(1, len(dedup)):
            dt_h = (dedup[idx][0] - dedup[idx - 1][0]) / 3_600_000.0
            prev_eq = dedup[idx - 1][1]
            cur_eq = dedup[idx][1]
            if dt_h >= 0.25 and prev_eq > 0.0:
                r = (cur_eq / prev_eq) - 1.0
                if math.isfinite(r):
                    norm_rets.append(r / math.sqrt(dt_h))
        if len(norm_rets) >= 8:
            mean_r = sum(norm_rets) / len(norm_rets)
            var_r = sum((r - mean_r) ** 2 for r in norm_rets) / (len(norm_rets) - 1)
            vol_pct = math.sqrt(max(0.0, var_r)) * math.sqrt(HOURS_PER_YEAR) * 100.0
            if math.isfinite(vol_pct):
                return round(min(200.0, max(0.0, vol_pct)), 3)
    return None


def _evaluate_portable_alpha_overlay_metrics(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    overlay_usd: dict[str, float],
    portfolio_nav_usd: float,
    cfg: AutopilotConfig = AutopilotConfig(),
    yield_collat_cfg: Any | None = None,
    cta_idle_collateral_share: float = 0.0,
    cta_gross_leverage: float = 0.0,
    freed_hc_margin_usd: float = 0.0,
) -> dict[str, Any]:
    """Evaluate Portable Alpha telemetry metrics for an exact realized ``overlay_usd`` map.

    Shared by ``compute_portable_alpha_overlay`` and the ``deadband_held=True`` branch so
    ``per_sleeve_overlay_margin_usd``, ``ex_ante_port_vol_pct``, ``zero_netting_margin_util_pct``,
    ``zero_netting_stressed_mmr_x``, and ``liquid_tier0_share_pct`` always stay consistent with
    the persisted ``overlay_usd`` (guaranteeing ``set(per_sleeve_overlay_margin_usd) == set(overlay_usd)``).
    """
    from hl_quant.hl_capital_efficiency import (
        CEX_MARGIN_SLEEVES,
        HARD_MAX_SUSDE_NAV_SHARE,
        HYPERCORE_MARGIN_SLEEVES,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    nav = max(as_float(portfolio_nav_usd, 0.0), 1.0)
    yc_cfg = (
        yield_collat_cfg
        if isinstance(yield_collat_cfg, YieldCollateralConfig)
        else YieldCollateralConfig(
            usdh_tbill_apr_pct=cfg.yield_collateral_usdh_apr_pct,
            susde_apr_pct=cfg.yield_collateral_susde_apr_pct,
            cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
            max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
        )
    )
    phys_w: dict[str, float] = {
        str(k): max(0.0, as_float(v)) / nav for k, v in alloc_usd.items() if as_float(v) > 0.0
    }
    ov_u: dict[str, float] = {
        str(k): round(max(0.0, as_float(v)), 2)
        for k, v in (overlay_usd or {}).items()
        if round(max(0.0, as_float(v)), 2) > 0.0
    }
    ov_w: dict[str, float] = {k: u / nav for k, u in ov_u.items()}

    def _sleeve_margin_frac(s_name: str, *, conservative_for_overlay: bool = False) -> float:
        info = sleeves.get(s_name) or {}
        if s_name == "crisis_cta":
            return max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))))
        dep_live = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
        if conservative_for_overlay and s_name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
            floor_m = 0.45 if s_name == "stat_arb_paper" else 0.50
            return max(dep_live, floor_m)
        return dep_live

    def _sleeve_ann_vol_pct(s_name: str) -> float:
        floor_v = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(s_name, 0.0)
        info = sleeves.get(s_name) or {}
        rets = [float(r) for r in (info.get("returns") or []) if isinstance(r, (int, float)) and math.isfinite(float(r))]
        dts = info.get("returns_dt_hours")
        if len(rets) >= 6:
            _, vol_dec = _sleeve_sharpe_and_vol(rets, dt_hours=dts if isinstance(dts, list) and len(dts) == len(rets) else None)
            return max(floor_v, min(40.0, vol_dec * 100.0))
        return floor_v

    def _port_ex_ante_vol_pct(eff_w: dict[str, float]) -> float:
        risk_keys = [k for k, w in eff_w.items() if w > 1e-6 and k != "tier0_lending_reserve"]
        if not risk_keys:
            return 0.0
        var_sum = 0.0
        vols = {k: _sleeve_ann_vol_pct(k) / 100.0 for k in risk_keys}
        for i, ki in enumerate(risk_keys):
            wi = eff_w[ki] * vols[ki]
            var_sum += wi * wi
            for kj in risk_keys[i + 1 :]:
                wj = eff_w[kj] * vols[kj]
                if ki in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and kj in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
                    corr = 0.15
                elif "crisis_cta" in (ki, kj):
                    corr = -0.10
                else:
                    corr = 0.05
                var_sum += 2.0 * corr * wi * wj
        return math.sqrt(max(0.0, var_sum)) * 100.0

    ov_tot_w = sum(ov_w.values())
    ov_tot_u = round(sum(ov_u.values()), 2)
    eff_w = dict(phys_w)
    for k, w in ov_w.items():
        eff_w[k] = eff_w.get(k, 0.0) + w
    ex_ante_vol = round(_port_ex_ante_vol_pct(eff_w), 3)
    per_sl_ov_margin_u = {
        k: round(ov_u[k] * _sleeve_margin_frac(k, conservative_for_overlay=False), 2)
        for k in ov_u
    }
    w_hlp = phys_w.get("hlp_savings_reserve", 0.0)
    w_ys = phys_w.get("hyperevm_yield_stack", 0.0)
    w_t0_master = phys_w.get("tier0_lending_reserve", 0.0)
    m_hc_phys = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in sorted(HYPERCORE_MARGIN_SLEEVES)
    )
    m_hc_ov = sum(
        ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in ov_w
    )
    m_cex = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in CEX_MARGIN_SLEEVES
    )
    m_other_locked = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in phys_w
        if k not in HYPERCORE_MARGIN_SLEEVES
        and k not in CEX_MARGIN_SLEEVES
        and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    child_swept_t0 = 0.0
    c_dead = 0.0
    for k, wk in phys_w.items():
        if k in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
            continue
        dep_k = _sleeve_margin_frac(k, conservative_for_overlay=False)
        if k == "crisis_cta":
            sw_k = max(0.0, min(1.0 - dep_k, as_float(cta_idle_collateral_share, 0.0)))
        else:
            sw_k = max(0.0, min(1.0 - dep_k, as_float((sleeves.get(k) or {}).get("swept_share"), 0.0)))
        child_swept_t0 += wk * sw_k
        c_dead += wk * max(0.0, 1.0 - dep_k - sw_k)
    m_hc_raw = m_hc_phys + m_hc_ov
    m_hc_freed = min(0.50 * m_hc_raw, max(0.0, as_float(freed_hc_margin_usd, 0.0)) / nav)
    m_hc_net = max(0.0, m_hc_raw - m_hc_freed)
    t0_liq = w_t0_master + child_swept_t0 + m_hc_freed - m_hc_ov
    part_sum_pct = round((w_hlp + w_ys + m_hc_net + m_cex + m_other_locked + c_dead + t0_liq) * 100.0, 4)

    zero_net_m_phys = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in phys_w
        if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    zero_net_m_ov = sum(
        ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=True)
        for k in ov_w
    )
    eff_alloc_check = {k: max(0.0, as_float(alloc_usd.get(k))) + ov_u.get(k, 0.0) for k in sorted(set(alloc_usd) | set(ov_u))}
    ce_zero_net = compute_yield_collateral_layer(
        eff_alloc_check,
        sleeves,
        portfolio_nav_usd=nav,
        cta_idle_collateral_share=cta_idle_collateral_share,
        cta_gross_leverage=cta_gross_leverage,
        freed_hc_margin_usd=0.0,
        cfg=yc_cfg,
    )
    return {
        "active": ov_tot_w > 1e-4,
        "overlay_total_weight_pct": round(ov_tot_w * 100.0, 2),
        "overlay_total_usd": ov_tot_u,
        "overlay_weights": {k: round(ov_w[k], 6) for k in ov_u},
        "overlay_usd": ov_u,
        "per_sleeve_overlay_margin_usd": per_sl_ov_margin_u,
        "ex_ante_port_vol_pct": ex_ante_vol,
        "zero_netting_margin_util_pct": round((zero_net_m_phys + zero_net_m_ov) * 100.0, 2),
        "zero_netting_stressed_mmr_x": round(ce_zero_net.stressed_mmr_coverage_x, 2),
        "partition_check_sum_pct": part_sum_pct,
        "liquid_tier0_share_pct": round(t0_liq * 100.0, 2),
    }


def compute_portable_alpha_overlay(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    portfolio_nav_usd: float,
    portfolio_dd_pct: float = 0.0,
    cfg: AutopilotConfig = AutopilotConfig(),
    yield_collat_cfg: Any | None = None,
    cta_idle_collateral_share: float = 0.0,
    cta_gross_leverage: float = 0.0,
    freed_hc_margin_usd: float = 0.0,
    cb_halted: bool = False,
    portfolio_ann_vol_pct: float | None = None,
    cusum_budget_scales: dict[str, float] | None = None,
    tier0_apr_pct: float | None = None,
) -> dict[str, Any]:
    """Compute gated vol-targeted Portable Alpha Overlay on unified HyperCore cross-margin sleeves.

    Enforces four hard invariants:
      1. Physical Collateral Partition conservation (``sum == 100.00%`` NAV), keeping ``>= 5%``
         liquid T+0 cash buffer even at ``0%`` cross-sleeve netting.
      2. Unfunded overlay increments accrue ONLY excess trading alpha minus Tier-0 opportunity
         cost of incremental margin (zero double-counting of Tier-0 / collateral yields).
      3. Multi-governor auto-throttle: Vol Cap (``<= portable_alpha_target_port_vol_pct``),
         DD Brake (ramps ``1 -> 0`` across ``dd_brake_start..dd_brake_zero``), 0%-Netting Margin
         Cap (``<= portable_alpha_zero_netting_margin_cap``), and Stressed MMR Floor
         (``>= portable_alpha_min_stressed_mmr_x`` at ``0%`` netting).
      4. Management fee remains strictly bounded on physical NAV (never inflated by overlay).
    """
    from hl_quant.hl_capital_efficiency import (
        CEX_MARGIN_SLEEVES,
        HARD_MAX_SUSDE_NAV_SHARE,
        HYPERCORE_MARGIN_SLEEVES,
        YieldCollateralConfig,
        compute_yield_collateral_layer,
    )

    nav = max(as_float(portfolio_nav_usd, 0.0), 1.0)
    yc_cfg = (
        yield_collat_cfg
        if isinstance(yield_collat_cfg, YieldCollateralConfig)
        else YieldCollateralConfig(
            usdh_tbill_apr_pct=cfg.yield_collateral_usdh_apr_pct,
            susde_apr_pct=cfg.yield_collateral_susde_apr_pct,
            cex_yield_margin_apr_pct=cfg.yield_collateral_cex_margin_apr_pct,
            max_susde_nav_share=min(HARD_MAX_SUSDE_NAV_SHARE, max(0.0, float(cfg.yield_collateral_max_susde_nav_share))),
        )
    )
    phys_w: dict[str, float] = {
        str(k): max(0.0, as_float(v)) / nav for k, v in alloc_usd.items() if as_float(v) > 0.0
    }

    def _sleeve_margin_frac(s_name: str, *, conservative_for_overlay: bool = False) -> float:
        info = sleeves.get(s_name) or {}
        if s_name == "crisis_cta":
            return max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))))
        dep_live = max(0.0, min(1.0, as_float(info.get("deployed_frac"), 0.0)))
        if conservative_for_overlay and s_name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
            floor_m = 0.45 if s_name == "stat_arb_paper" else 0.50
            return max(dep_live, floor_m)
        return dep_live

    def _sleeve_ann_vol_pct(s_name: str) -> float:
        floor_v = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(s_name, 0.0)
        info = sleeves.get(s_name) or {}
        rets = [float(r) for r in (info.get("returns") or []) if isinstance(r, (int, float)) and math.isfinite(float(r))]
        dts = info.get("returns_dt_hours")
        if len(rets) >= 6:
            _, vol_dec = _sleeve_sharpe_and_vol(rets, dt_hours=dts if isinstance(dts, list) and len(dts) == len(rets) else None)
            return max(floor_v, min(40.0, vol_dec * 100.0))
        return floor_v

    def _port_ex_ante_vol_pct(eff_w: dict[str, float]) -> float:
        risk_keys = [k for k, w in eff_w.items() if w > 1e-6 and k != "tier0_lending_reserve"]
        if not risk_keys:
            return 0.0
        var_sum = 0.0
        vols = {k: _sleeve_ann_vol_pct(k) / 100.0 for k in risk_keys}
        for i, ki in enumerate(risk_keys):
            wi = eff_w[ki] * vols[ki]
            var_sum += wi * wi
            for kj in risk_keys[i + 1 :]:
                wj = eff_w[kj] * vols[kj]
                if ki in PORTABLE_ALPHA_ELIGIBLE_SLEEVES and kj in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
                    corr = 0.15
                elif "crisis_cta" in (ki, kj):
                    corr = -0.10
                else:
                    corr = 0.05
                var_sum += 2.0 * corr * wi * wj
        return math.sqrt(max(0.0, var_sum)) * 100.0

    def _build_result(
        ov_w: dict[str, float],
        *,
        dd_mult: float,
        vol_mult: float,
        margin_mult: float,
        mmr_mult: float,
        gov_mult: float,
        reason: str,
    ) -> dict[str, Any]:
        ov_u = {k: round(w * nav, 2) for k, w in ov_w.items() if w > 1e-5}
        ov_tot_w = sum(ov_w.values())
        ov_tot_u = round(sum(ov_u.values()), 2)
        eff_w = dict(phys_w)
        for k, w in ov_w.items():
            eff_w[k] = eff_w.get(k, 0.0) + w
        ex_ante_vol = round(_port_ex_ante_vol_pct(eff_w), 3)
        per_sl_ov_margin_u = {
            k: round(ov_u[k] * _sleeve_margin_frac(k, conservative_for_overlay=False), 2)
            for k in ov_u
        }
        # Exact Invariant 1 physical collateral partition (at live deployed_frac)
        w_hlp = phys_w.get("hlp_savings_reserve", 0.0)
        w_ys = phys_w.get("hyperevm_yield_stack", 0.0)
        w_t0_master = phys_w.get("tier0_lending_reserve", 0.0)
        m_hc_phys = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in sorted(HYPERCORE_MARGIN_SLEEVES)
        )
        m_hc_ov = sum(
            ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in ov_w
        )
        m_cex = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in CEX_MARGIN_SLEEVES
        )
        m_other_locked = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in phys_w
            if k not in HYPERCORE_MARGIN_SLEEVES
            and k not in CEX_MARGIN_SLEEVES
            and k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
        child_swept_t0 = 0.0
        c_dead = 0.0
        for k, wk in phys_w.items():
            if k in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
                continue
            dep_k = _sleeve_margin_frac(k, conservative_for_overlay=False)
            if k == "crisis_cta":
                sw_k = max(0.0, min(1.0 - dep_k, as_float(cta_idle_collateral_share, 0.0)))
            else:
                sw_k = max(0.0, min(1.0 - dep_k, as_float((sleeves.get(k) or {}).get("swept_share"), 0.0)))
            child_swept_t0 += wk * sw_k
            c_dead += wk * max(0.0, 1.0 - dep_k - sw_k)
        m_hc_raw = m_hc_phys + m_hc_ov
        m_hc_freed = min(0.50 * m_hc_raw, max(0.0, as_float(freed_hc_margin_usd, 0.0)) / nav)
        m_hc_net = max(0.0, m_hc_raw - m_hc_freed)
        t0_liq = w_t0_master + child_swept_t0 + m_hc_freed - m_hc_ov
        part_sum_pct = round((w_hlp + w_ys + m_hc_net + m_cex + m_other_locked + c_dead + t0_liq) * 100.0, 4)

        # Conservative 0%-netting margin utilization (live physical deployed_frac + conservative margin floors for overlay)
        zero_net_m_phys = sum(
            phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
            for k in phys_w
            if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        )
        zero_net_m_ov = sum(
            ov_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=True)
            for k in ov_w
        )
        eff_alloc_check = {k: max(0.0, as_float(alloc_usd.get(k))) + ov_u.get(k, 0.0) for k in sorted(set(alloc_usd) | set(ov_u))}
        ce_zero_net = compute_yield_collateral_layer(
            eff_alloc_check,
            sleeves,
            portfolio_nav_usd=nav,
            cta_idle_collateral_share=cta_idle_collateral_share,
            cta_gross_leverage=cta_gross_leverage,
            freed_hc_margin_usd=0.0,
            cfg=yc_cfg,
        )
        return {
            "enabled": bool(cfg.enable_portable_alpha_overlay),
            "active": ov_tot_w > 1e-4,
            "reason": reason,
            "overlay_total_weight_pct": round(ov_tot_w * 100.0, 2),
            "overlay_total_usd": ov_tot_u,
            "overlay_weights": {k: round(v, 6) for k, v in ov_w.items() if v > 1e-5},
            "overlay_usd": ov_u,
            "per_sleeve_overlay_margin_usd": per_sl_ov_margin_u,
            "governor_mult": round(gov_mult, 4),
            "vol_governor_mult": round(vol_mult, 4),
            "dd_brake_mult": round(dd_mult, 4),
            "zero_netting_margin_mult": round(margin_mult, 4),
            "mmr_guard_mult": round(mmr_mult, 4),
            # Snap float noise first: a value on a rounding tie must not depend on the platform's last ulp.
            "portfolio_dd_pct": round(round(max(0.0, as_float(portfolio_dd_pct, 0.0)), 9), 3),
            "ex_ante_port_vol_pct": ex_ante_vol,
            "target_port_vol_pct": round(float(cfg.portable_alpha_target_port_vol_pct), 2),
            "zero_netting_margin_util_pct": round((zero_net_m_phys + zero_net_m_ov) * 100.0, 2),
            "zero_netting_stressed_mmr_x": round(ce_zero_net.stressed_mmr_coverage_x, 2),
            "partition_check_sum_pct": part_sum_pct,
            "liquid_tier0_share_pct": round(t0_liq * 100.0, 2),
        }

    if (
        not cfg.enable_portable_alpha_overlay
        or cb_halted
        or cfg.max_portable_alpha_overlay_weight <= 1e-6
        or portfolio_nav_usd <= 1.0
    ):
        r_off = "circuit_breaker_halted" if cb_halted else ("disabled" if not cfg.enable_portable_alpha_overlay else "zero_cap")
        return _build_result({}, dd_mult=0.0, vol_mult=0.0, margin_mult=0.0, mmr_mult=0.0, gov_mult=0.0, reason=r_off)

    # Identify healthy eligible HyperCore sleeves
    eligible_phys: dict[str, float] = {}
    for s_name in PORTABLE_ALPHA_ELIGIBLE_SLEEVES:
        w_p = phys_w.get(s_name, 0.0)
        if w_p <= 0.005:
            continue
        # No record, no judgement: an empty one would read as a healthy sleeve.
        if not (s_info := sleeves.get(s_name)) or not s_info.get("active", True):
            continue
        dd_s = as_float(s_info.get("trailing_dd_pct"), 0.0)
        eq_s = as_float(s_info.get("equity_usd"), 1.0)
        life_st_s = as_float(s_info.get("starting_capital_usd"), 1.0)
        st_s = _sleeve_health_baseline_equity_usd(s_info, life_st_s)
        _rc_s, tier_lc_s, _has_rd_s = _extract_readiness_meta(s_info)
        is_fixed_approved = fixed_sleeve_cap(s_name, cfg) is not None
        if s_name == "promoted_alpha_pool_paper" and (
            isinstance(s_info.get("pool_tick_metrics"), dict)
            or isinstance(s_info.get("graduation"), dict)
            or "active_models" in s_info
        ):
            from hl_quant.autopilot.caps import _evaluate_promoted_pool_for_autopilot

            if float(_evaluate_promoted_pool_for_autopilot(s_info, cfg)["cap_weight"]) <= 0.0:
                continue
        if dd_s >= cfg.sleeve_dd_warn_pct or (st_s > 0.0 and eq_s < st_s) or (tier_lc_s == "observation" and not is_fixed_approved):
            continue
        if cusum_budget_scales is not None and as_float(cusum_budget_scales.get(s_name), 1.0) < 0.75:
            continue
        closed_cnt_s = max(
            as_int(s_info.get("closed_pairs_count"), 0),
            as_int(s_info.get("closed_trades_count"), 0),
        )
        est_obs_days_s = estimate_sleeve_obs_days_and_vol_pct(s_name, sleeves)[0]
        obs_days_s = est_obs_days_s if est_obs_days_s > 0.0 else as_float(s_info.get("obs_days"), 0.0)
        if (
            obs_days_s < 1.0
            and (closed_cnt_s < 5 or as_float(s_info.get("epoch_start_equity_usd"), 0.0) > 0.0)
            and life_st_s > 0.0
            and eq_s < life_st_s * 0.99
        ):
            continue
        if tier0_apr_pct is not None and (
            closed_cnt_s >= 5
            or obs_days_s >= 1.0
            or dd_s >= 0.5
        ):
            est_s_apr = estimate_sleeve_expected_apr_pct(
                s_name,
                sleeves,
                cfg=cfg,
                tier0_apr_pct=float(tier0_apr_pct),
            )
            min_res_apr = min(float(tier0_apr_pct), as_float(s_info.get("reserve_apr_pct"), float(tier0_apr_pct)))
            if est_s_apr < min_res_apr - 1e-6:
                continue
        eligible_phys[s_name] = w_p

    if not eligible_phys:
        return _build_result({}, dd_mult=1.0, vol_mult=1.0, margin_mult=1.0, mmr_mult=1.0, gov_mult=0.0, reason="no_eligible_sleeves")

    tot_elig_w = sum(eligible_phys.values())
    max_ov_cap = max(0.0, min(0.35, float(cfg.max_portable_alpha_overlay_weight)))
    max_single_ov = max(0.01, min(0.20, float(cfg.portable_alpha_max_single_sleeve_weight)))
    max_phys_ratio = max(0.10, min(1.0, float(cfg.portable_alpha_max_phys_ratio)))
    raw_ov_w: dict[str, float] = {}
    for s_name, w_p in eligible_phys.items():
        # Per-sleeve overlay strictly bounded at <= max_phys_ratio * physical weight and <= max_single_ov NAV
        raw_ov_w[s_name] = min(max_ov_cap * (w_p / tot_elig_w), max_phys_ratio * w_p, max_single_ov)
    raw_sum = sum(raw_ov_w.values())
    if raw_sum <= 1e-6:
        return _build_result({}, dd_mult=1.0, vol_mult=1.0, margin_mult=1.0, mmr_mult=1.0, gov_mult=0.0, reason="zero_raw_overlay")
    # If per-sleeve caps left budget unused and other sleeves have room, water-fill once
    if raw_sum < max_ov_cap - 1e-6:
        room_map = {
            s_name: max(0.0, min(max_phys_ratio * eligible_phys[s_name], max_single_ov) - raw_ov_w[s_name])
            for s_name in raw_ov_w
        }
        tot_room = sum(room_map.values())
        if tot_room > 1e-6:
            add_tot = min(max_ov_cap - raw_sum, tot_room)
            for s_name, rm in room_map.items():
                raw_ov_w[s_name] += add_tot * (rm / tot_room)

    # Governor 1: Portfolio Drawdown Brake (linear 1 -> 0 over [dd_start, dd_zero])
    dd_cur = max(0.0, as_float(portfolio_dd_pct, 0.0))
    dd_start = max(0.0, float(cfg.portable_alpha_dd_brake_start_pct))
    dd_zero = max(dd_start + 0.05, float(cfg.portable_alpha_dd_brake_zero_pct))
    if dd_cur <= dd_start:
        dd_mult = 1.0
    elif dd_cur >= dd_zero:
        dd_mult = 0.0
    else:
        dd_mult = max(0.0, min(1.0, (dd_zero - dd_cur) / (dd_zero - dd_start)))

    # Governor 2: Ex-ante / Realized Portfolio Volatility Cap
    ex_base_vol = _port_ex_ante_vol_pct(phys_w)
    full_w_cand = dict(phys_w)
    for k, w in raw_ov_w.items():
        full_w_cand[k] = full_w_cand.get(k, 0.0) + w
    ex_full_vol = _port_ex_ante_vol_pct(full_w_cand)
    vol_scale_obs = (
        max(1.0, as_float(portfolio_ann_vol_pct, 0.0) / max(ex_base_vol, 1e-4))
        if (portfolio_ann_vol_pct is not None and as_float(portfolio_ann_vol_pct, 0.0) > ex_base_vol)
        else 1.0
    )
    eff_base_vol = ex_base_vol * vol_scale_obs
    eff_full_vol = ex_full_vol * vol_scale_obs
    vol_target = max(0.5, float(cfg.portable_alpha_target_port_vol_pct))
    if eff_full_vol <= vol_target:
        vol_mult = 1.0
    elif eff_base_vol >= vol_target:
        vol_mult = 0.0
    else:
        vol_mult = max(0.0, min(1.0, (vol_target - eff_base_vol) / max(eff_full_vol - eff_base_vol, 1e-4)))

    # Governor 3: Zero-Netting Hard Margin Cap (<= 45% NAV) + >= 5% Liquid T+0 Buffer
    m_phys_zero_net = sum(
        phys_w.get(k, 0.0) * _sleeve_margin_frac(k, conservative_for_overlay=False)
        for k in phys_w
        if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    m_ov_zero_net = sum(
        raw_ov_w[k] * _sleeve_margin_frac(k, conservative_for_overlay=True)
        for k in raw_ov_w
    )
    avail_t0_zero_net = phys_w.get("tier0_lending_reserve", 0.0) + sum(
        phys_w.get(k, 0.0)
        * (
            max(0.0, min(1.0, as_float(cta_idle_collateral_share, 0.0)))
            if k == "crisis_cta"
            else max(0.0, min(1.0, as_float((sleeves.get(k) or {}).get("swept_share"), 0.0)))
        )
        for k in phys_w
        if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    margin_cap = max(0.05, min(0.65, float(cfg.portable_alpha_zero_netting_margin_cap)))
    max_ov_margin_room = max(0.0, min(margin_cap - m_phys_zero_net, avail_t0_zero_net - 0.05))
    margin_mult = min(1.0, max_ov_margin_room / max(m_ov_zero_net, 1e-6)) if m_ov_zero_net > 1e-6 else 0.0

    # Governor 4: Stressed MMR Coverage Floor (>= 8.0x at 0% netting)
    pre_mmr_mult = max(0.0, min(1.0, dd_mult, vol_mult, margin_mult))
    min_mmr_x = max(4.0, float(cfg.portable_alpha_min_stressed_mmr_x))

    def _mmr_ok(scale: float) -> bool:
        test_alloc = dict(alloc_usd)
        for k, w in raw_ov_w.items():
            test_alloc[k] = max(0.0, as_float(test_alloc.get(k))) + w * scale * nav
        ce_t = compute_yield_collateral_layer(
            test_alloc,
            sleeves,
            portfolio_nav_usd=nav,
            cta_idle_collateral_share=cta_idle_collateral_share,
            cta_gross_leverage=cta_gross_leverage,
            freed_hc_margin_usd=0.0,
            cfg=yc_cfg,
        )
        return (
            not ce_t.liquidation_guard_active
            and not ce_t.hard_margin_cap_breached
            and ce_t.stressed_mmr_coverage_x >= min_mmr_x
        )

    if pre_mmr_mult <= 1e-6:
        mmr_mult = 1.0 if _mmr_ok(0.0) else 0.0
    elif _mmr_ok(pre_mmr_mult):
        mmr_mult = 1.0
    elif not _mmr_ok(0.0):
        mmr_mult = 0.0
    else:
        lo, hi = 0.0, pre_mmr_mult
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if _mmr_ok(mid):
                lo = mid
            else:
                hi = mid
        mmr_mult = max(0.0, min(1.0, lo / max(pre_mmr_mult, 1e-6)))

    gov_mult = max(0.0, min(1.0, dd_mult, vol_mult, margin_mult, pre_mmr_mult * mmr_mult))
    final_ov_w = {k: w * gov_mult for k, w in raw_ov_w.items() if w * gov_mult > 1e-5}
    if gov_mult >= 0.999:
        reason = "full_target"
    elif dd_mult <= gov_mult + 1e-6 and dd_mult < 1.0:
        reason = "dd_brake_throttled" if gov_mult > 0.0 else "dd_brake_halted"
    elif vol_mult <= gov_mult + 1e-6 and vol_mult < 1.0:
        reason = "vol_cap_throttled" if gov_mult > 0.0 else "vol_cap_halted"
    elif margin_mult <= gov_mult + 1e-6 and margin_mult < 1.0:
        reason = "zero_netting_margin_cap"
    else:
        reason = "mmr_guard_throttled" if gov_mult > 0.0 else "mmr_guard_halted"
    return _build_result(
        final_ov_w,
        dd_mult=dd_mult,
        vol_mult=vol_mult,
        margin_mult=margin_mult,
        mmr_mult=mmr_mult,
        gov_mult=gov_mult,
        reason=reason,
    )
