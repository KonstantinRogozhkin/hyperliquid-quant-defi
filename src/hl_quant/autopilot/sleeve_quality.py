"""Regime summary, CUSUM alpha-decay brake, shrunk quality scores, config epochs and bleeding-sleeve clamps.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.tick_history import _numeric_column, _ordered_ticks
from hl_quant.log_safety import safe_exc_summary
from hl_quant.portfolio.bayes_cusum import (
    CusumDecayState as CusumDecayState,
    evaluate_cusum_alpha_decay as evaluate_cusum_alpha_decay,
)
from hl_quant.portfolio.regimes import (
    classify_market_regime as classify_market_regime,
    extract_canonical_regime_features as extract_canonical_regime_features,
)
from hl_quant.portfolio.projection import _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol
from hl_quant.common.num import as_float, as_int
from hl_quant.common.parquet import read_parquet_file
from hl_quant.autopilot.config import AutopilotConfig, logger
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap


def _build_autopilot_smart_regime_summary(
    data_root: Path,
    *,
    btc_dvol: float | None,
    cta_snap: dict[str, Any] | None = None,
    closes_map: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Compute canonical Smart Autopilot 4-regime posterior summary."""
    features = extract_canonical_regime_features(
        data_root,
        btc_dvol_override=btc_dvol,
        cta_snap=cta_snap,
        closes_map=closes_map,
    )
    posterior = classify_market_regime(features)
    return {
        "features": features.to_dict(),
        "regime": posterior.to_dict(),
    }


def _resolve_dynamic_idle_floor_release(
    cfg: AutopilotConfig,
    override: bool | None = None,
) -> bool:
    """Resolve opt-in dynamic idle-floor release (explicit override > config > env > False)."""
    if override is not None:
        return bool(override)
    if bool(cfg.enable_dynamic_idle_floor_release):
        return True
    raw_env = os.environ.get("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", "").strip().lower()
    return raw_env in {"1", "true", "yes", "on"}


def _resolve_cusum_alpha_brake(
    cfg: AutopilotConfig,
    override: bool | None = None,
) -> bool:
    """Resolve opt-in CUSUM alpha-decay brake (explicit override > config > env > False)."""
    if override is not None:
        return bool(override)
    if bool(cfg.enable_cusum_alpha_brake):
        return True
    raw_env = os.environ.get("HL_AP_ENABLE_CUSUM_BRAKE", "").strip().lower()
    return raw_env in {"1", "true", "yes", "on"}


def _aggregate_subblock_returns(
    returns: list[float] | tuple[float, ...] | np.ndarray,
    dt_hours: list[float] | tuple[float, ...] | None = None,
    *,
    target_block_hours: float = 4.0,
) -> list[float]:
    """Aggregate sub-4h/hourly tick returns into ~4h blocks so Page CUSUM ARL0 stays cadence-invariant."""
    clean_r = [float(v) for v in returns if not isinstance(v, bool) and math.isfinite(float(v))]
    if not clean_r or not dt_hours or len(dt_hours) != len(returns) or len(clean_r) < 24:
        return clean_r
    clean_dt: list[float] = []
    for v, dt_v in zip(returns, dt_hours, strict=True):
        if isinstance(v, bool) or not math.isfinite(float(v)):
            continue
        d_f = as_float(dt_v, 0.0)
        clean_dt.append(d_f if d_f > 0.0 else 1.0)
    if len(clean_dt) != len(clean_r):
        return clean_r
    sorted_dt = sorted(clean_dt)
    med_dt = sorted_dt[len(sorted_dt) // 2]
    tgt_h = max(1.0, float(target_block_hours))
    if med_dt >= 0.65 * tgt_h:
        return clean_r
    blocks: list[float] = []
    acc_r = 0.0
    acc_h = 0.0
    for r_v, d_v in zip(clean_r, clean_dt, strict=True):
        acc_r += r_v
        acc_h += d_v
        if acc_h >= tgt_h - 1e-6:
            blocks.append(acc_r)
            acc_r = 0.0
            acc_h = 0.0
    if acc_h >= 0.5 * tgt_h:
        blocks.append(acc_r)
    return blocks if len(blocks) >= 8 else clean_r


def standardize_returns_for_cusum(
    returns: list[float] | tuple[float, ...] | np.ndarray,
    *,
    max_obs: int = 168,
    vol_floor: float = 0.001,
    dt_hours: list[float] | tuple[float, ...] | None = None,
    target_block_hours: float = 4.0,
) -> list[float]:
    """Standardize raw tick/hourly returns around 0.0 using robust MAD/std scale with floor.

    Centering at 0.0 (rather than sample mean) preserves persistent downward drift so one-sided
    Page CUSUM detects steady alpha bleed, while ``vol_floor`` (default 10 bps = 0.001) prevents
    flat carry sleeves from dividing by zero or false-triggering on dust ticks. When ``dt_hours``
    indicates hourly/sub-4h cadence, aggregates into ~4h blocks first so hourly sleeves do not
    suffer 4x faster false quarantine alarms.
    """
    eff_returns = (
        _aggregate_subblock_returns(returns, dt_hours, target_block_hours=target_block_hours)
        if dt_hours is not None
        else returns
    )
    arr = np.asarray(
        [float(v) for v in eff_returns if not isinstance(v, bool) and math.isfinite(float(v))],
        dtype=np.float64,
    )
    if arr.size == 0:
        return []
    limit = max(1, int(max_obs))
    if arr.size > limit:
        arr = arr[-limit:]
    med = float(np.median(arr))
    mad_sigma = 1.4826 * float(np.median(np.abs(arr - med)))
    std_r = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    robust_vol = max(
        mad_sigma if math.isfinite(mad_sigma) else 0.0,
        std_r if math.isfinite(std_r) else 0.0,
    )
    scale = max(robust_vol, float(vol_floor), 1e-4)
    return [float(r / scale) for r in arr.tolist()]


def _evaluate_sleeve_cusum_for_autopilot(
    sleeve_id: str,
    s_inf: Mapping[str, Any] | None,
    *,
    returns: list[float] | None = None,
    dt_hours: list[float] | None = None,
    cfg: AutopilotConfig | None = None,
) -> CusumDecayState:
    """Evaluate Page CUSUM with hourly-to-4h cadence normalization and positive-epoch quarantine guard.

    Prevents a net-profitable low-drawdown hourly sleeve (e.g. ``xs_funding_vr`` +$554 ITD) from being
    falsely slashed by 90% (``quarantine_cap_scale = 0.10``) on routine 4-6h intraday noise, while
    preserving full ``0.10x`` quarantine for underwater/bleeding sleeves and explicit synthetic z-series.
    """
    info = s_inf or {}
    z_src = info.get("standardized_returns") or (
        None if bool(info.get("cusum_z_from_ticks", False)) else info.get("cusum_z_returns")
    )
    explicit_z = isinstance(z_src, (list, tuple)) and len(z_src) > 0
    if explicit_z:
        z_rets = [float(v) for v in z_src if not isinstance(v, bool) and math.isfinite(float(v))]  # type: ignore[union-attr]
    else:
        raw_r = returns if returns is not None else (info.get("returns") or [])
        raw_dt = dt_hours if dt_hours is not None else (info.get("dt_hours") or info.get("returns_dt_hours"))
        eff_dt = list(raw_dt) if isinstance(raw_dt, (list, tuple)) else None
        z_rets = standardize_returns_for_cusum(raw_r, dt_hours=eff_dt)
    cs = evaluate_cusum_alpha_decay(sleeve_id, z_rets)
    if not explicit_z and cs.status == "quarantine":
        base_eq = _sleeve_health_baseline_equity_usd(dict(info), as_float(info.get("starting_capital_usd"), 0.0))
        cur_eq = as_float(info.get("equity_usd"), base_eq)
        dd_warn = float(cfg.sleeve_dd_warn_pct) if cfg is not None else 2.0
        dd_cur = max(0.0, as_float(info.get("trailing_dd_pct"), 0.0))
        if base_eq > 0.0 and cur_eq >= base_eq * 1.001 and dd_cur < dd_warn:
            return CusumDecayState(
                sleeve_id=cs.sleeve_id,
                cusum_stat=cs.cusum_stat,
                observations=cs.observations,
                status="warn",
                budget_scale=max(0.65, float(cs.budget_scale)),
                quarantine_required=False,
            )
    return cs


def _compute_shrunk_sleeve_quality_scores(
    sleeves: Mapping[str, Mapping[str, Any]],
    *,
    prior_days: float = 21.0,
) -> dict[str, float]:
    """Compute small-sample Empirical-Bayes shrunk quality scores in ``[0.25, 1.85]``.

    At ~13 days of live history, ``w_rel = 13 / (13 + 21) = 0.38`` shrinks 62% toward ``1.0``
    so short-window luck (e.g. ``xs_funding_shock``) tilts allocation prudently without
    corner-concentrating 100% of the XS cluster before Sharpe becomes statistically reliable.
    """
    scores: dict[str, float] = {}
    tau_d = max(1.0, float(prior_days))
    for name, raw_info in sleeves.items():
        if not isinstance(raw_info, Mapping) or name.startswith("_"):
            continue
        info = dict(raw_info)
        base_eq = _sleeve_health_baseline_equity_usd(info, as_float(info.get("starting_capital_usd"), 0.0))
        cur_eq = as_float(info.get("equity_usd"), base_eq)
        rets = [float(v) for v in (info.get("returns") or []) if not isinstance(v, bool) and math.isfinite(float(v))]
        raw_dts = info.get("dt_hours") or info.get("returns_dt_hours")
        dts = (
            [max(0.0, as_float(d, 0.0)) for d in raw_dts]
            if isinstance(raw_dts, (list, tuple)) and len(raw_dts) == len(rets)
            else []
        )
        hist_days = (sum(dts) / 24.0) if dts else max(0.0, as_float(info.get("days_tracked"), 0.0))
        cum_ret = ((cur_eq / base_eq) - 1.0) if (base_eq > 0.0 and cur_eq > 0.0) else 0.0
        if hist_days <= 0.0 and abs(cum_ret) > 1e-6 and rets:
            hist_days = max(1.0, len(rets) / 6.0)
        if hist_days <= 0.0 or (abs(cum_ret) <= 1e-6 and not dts):
            scores[name] = 1.0
            continue
        w_rel = hist_days / (hist_days + tau_d)
        ann_ret = cum_ret * (365.0 / max(7.0, hist_days))
        raw_sh = _sleeve_sharpe_and_vol(rets, dt_hours=dts if dts else None)[0] if len(rets) >= 6 else 0.0
        dd_pct = max(0.0, as_float(info.get("trailing_dd_pct"), 0.0))
        q_obs = (
            1.0
            + 1.8 * max(-0.40, min(0.50, ann_ret))
            + 0.15 * max(-2.0, min(2.5, raw_sh))
            - 0.12 * dd_pct
        )
        blended_q = (1.0 - w_rel) * 1.0 + w_rel * q_obs
        if bool(info.get("fee_churn_warning", False)):
            blended_q *= 0.50
        scores[name] = round(max(0.25, min(1.85, blended_q)), 6)
    return scores


def _slice_current_config_epoch(
    df: pd.DataFrame,
    sleeve_dir: Path,
    *,
    min_epoch_ticks: int = 1,
) -> pd.DataFrame:
    """When ``ticks.parquet`` spans multiple ``config_hash`` epochs, return the trailing block matching ``state.json``.

    Falls back to the full unsliced ``df`` when the trailing block has fewer than ``min_epoch_ticks`` rows
    so a brand-new 1-tick cosmetic config change never zeroes CUSUM or trailing DD history.
    """
    if df is None or df.empty or "config_hash" not in df.columns:
        return df
    state_p = Path(sleeve_dir) / "state.json"
    if not state_p.is_file():
        return df
    try:
        st = json.loads(state_p.read_text(encoding="utf-8"))
    except Exception:
        return df
    if not isinstance(st, dict):
        return df
    cur_hash = str(st.get("config_hash") or "").strip()
    if not cur_hash:
        return df
    hashes = df["config_hash"].fillna("").astype(str).str.strip().tolist()
    distinct = {h for h in hashes if h}
    if len(distinct) <= 1 or cur_hash not in distinct:
        return df
    # Distinguish discrete config epoch upgrades from per-tick dynamic-parameter hash churn
    # (e.g., carry sleeves whose config_hash embeds live borrow/FX rates and flips nearly every tick).
    if len(hashes) >= 6:
        tail_h = hashes[-min(len(hashes), 20) :]
        tail_transitions = sum(1 for i in range(1, len(tail_h)) if tail_h[i] != tail_h[i - 1])
        if tail_transitions / max(1, len(tail_h) - 1) >= 0.45:
            return df
    # Find contiguous trailing block matching cur_hash
    start_idx = len(hashes)
    while start_idx > 0 and hashes[start_idx - 1] == cur_hash:
        start_idx -= 1
    if start_idx >= len(hashes):
        return df
    sliced = df.iloc[start_idx:].copy()
    if len(sliced) < max(1, int(min_epoch_ticks)):
        return df
    return sliced


def _read_sleeve_epoch_start_equity_usd(ticks_path: Path) -> float | None:
    """Return the starting equity of the active ``config_hash`` epoch when an epoch transition occurred."""
    path = Path(ticks_path)
    if not path.is_file():
        return None
    try:
        df = read_parquet_file(path)
    except Exception:
        return None
    return _epoch_start_equity_from_ticks(df, path)


def _epoch_start_equity_from_ticks(df: pd.DataFrame, path: Path) -> float | None:
    """Resolve the same configuration baseline from a snapshot already read by the pool."""
    if df is None or df.empty or "config_hash" not in df.columns:
        return None
    try:
        work = _ordered_ticks(df)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        work = df
        logger.warning("autopilot_epoch_ts_normalize_failed path=%s: %s", path, safe_exc_summary(exc))
    sliced = _slice_current_config_epoch(work, path.parent, min_epoch_ticks=4)
    if sliced is None or sliced.empty or len(sliced) >= len(work):
        return None
    for cand in ("equity_usd", "net_equity_usd"):
        if cand not in sliced.columns:
            continue
        series = _numeric_column(sliced, cand).dropna().to_numpy(dtype=np.float64)
        series = series[np.isfinite(series) & (series > 0.0)]
        if series.size >= 1:
            return float(series[0])
    return None


def _sleeve_health_baseline_equity_usd(s_info: dict[str, Any] | None, default: float = 1.0) -> float:
    """Return epoch-aware baseline equity for sleeve health checks (epoch start if upgraded, else starting_capital)."""
    if not isinstance(s_info, dict):
        return float(default)
    ep_eq = as_float(s_info.get("epoch_start_equity_usd"), 0.0)
    if ep_eq > 0.0:
        return ep_eq
    return as_float(s_info.get("starting_capital_usd"), default)


def _sleeve_graduation_baseline_equity_usd(s_info: dict[str, Any] | None, default: float = 1.0) -> float:
    """Baseline equity for closed-trade graduation gates (``hip3_min_closed_trades`` / ``boros_min_closed_trades``).

    When a sleeve had legacy pre-upgrade losses (``ep_eq <= start_cap``), uses ``ep_eq`` so the upgraded
    epoch is judged fairly from its upgrade baseline. When the sleeve was ALREADY profitable before a
    minor config deploy (``ep_eq > start_cap``), keeps ``start_cap`` as long as the new epoch has not
    drawn down >=1%, preventing a 1-bp post-deploy MTM wiggle from revoking graduation.
    """
    if not isinstance(s_info, dict):
        return float(default)
    start_cap = as_float(s_info.get("starting_capital_usd"), default)
    ep_eq = as_float(s_info.get("epoch_start_equity_usd"), 0.0)
    if ep_eq > 0.0:
        cur_eq = as_float(s_info.get("equity_usd"), ep_eq)
        if start_cap > 0.0 and ep_eq > start_cap and cur_eq >= ep_eq * 0.99:
            return start_cap
        return ep_eq
    return start_cap


def _is_flat_underwater_stat_arb(s_info: dict[str, Any] | None, *, cfg: AutopilotConfig) -> bool:
    """Return True when stat_arb_paper is completely flat (0 positions, 0% deployed), underwater, and has 0% floor."""
    if not cfg.enable_yield_stack_priority_sweep or cfg.min_stat_arb_weight > 0.0:
        return False
    if not isinstance(s_info, dict):
        return False
    pos_cnt = as_int(s_info.get("positions_count"), 0)
    dep_f = max(0.0, min(1.0, as_float(s_info.get("deployed_frac"), 0.0)))
    eq_v = as_float(s_info.get("equity_usd"), 0.0)
    start_v = as_float(s_info.get("starting_capital_usd"), 0.0)
    return pos_cnt == 0 and dep_f <= 1e-6 and start_v > 0.0 and 0.0 < eq_v < start_v


def _clamp_bleeding_sleeve_increases(
    target_weights: dict[str, float],
    actual_weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    cusum_budget_scales: dict[str, float] | None = None,
    tier0_apr_pct: float = 4.0,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Block upward target allocations into sleeves currently in CUSUM decay or underwater DD warning.

    Preserves downward trims (allowing bleeding sleeves to unwind cleanly) and routes prevented
    increases into healthy HyperEVM Yield Stack (up to its effective cap) and Tier-0 Lending Reserve
    so total portfolio weights stay conserved at 1.0.

    Sleeves sized by a fixed-target profile (``cfg.fixed_sleeve_caps``) are left alone: their hard cap
    already applies the drawdown brake (half at warn, zero at stop), and clamping them to the weight
    they held before the profile would keep a sleeve below its approved target for as long as it stays
    underwater, with the difference parked in Tier-0.
    """
    non_alpha = {"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta"}
    fixed = {key for key, _ in cfg.fixed_sleeve_caps}
    out = dict(target_weights)
    blocked: dict[str, dict[str, Any]] = {}
    freed_w = 0.0
    cusum_map = cusum_budget_scales or {}

    for k, tgt_v in list(out.items()):
        if k in non_alpha or k in fixed:
            continue
        act_v = max(0.0, as_float(actual_weights.get(k), 0.0))
        tgt_f = max(0.0, as_float(tgt_v, 0.0))
        if tgt_f <= act_v + 1e-6:
            continue
        reasons: list[str] = []
        c_scale = as_float(cusum_map.get(k), 1.0)
        if k in cusum_map and c_scale < 1.0 - 1e-9:
            reasons.append(f"cusum(scale={c_scale:.2f})")
        if cfg.enable_sleeve_dd_brake:
            s_inf = sleeves.get(k) or {}
            dd_v = as_float(s_inf.get("trailing_dd_pct"), 0.0)
            eq_v = as_float(s_inf.get("equity_usd"), 0.0)
            base_v = _sleeve_health_baseline_equity_usd(s_inf, 0.0)
            if dd_v >= cfg.sleeve_dd_warn_pct and base_v > 0.0 and 0.0 < eq_v < base_v * 0.98:
                reasons.append(f"underwater_dd(dd={dd_v:.2f}%,eq={eq_v:.0f}<{base_v * 0.98:.0f})")
        if reasons:
            cut = tgt_f - act_v
            out[k] = round(act_v, 4)
            freed_w += cut
            blocked[k] = {
                "from_target_w": round(tgt_f, 4),
                "clamped_to_w": round(act_v, 4),
                "blocked_delta_w": round(cut, 4),
                "reasons": reasons,
            }

    if freed_w <= 1e-6:
        return out, blocked

    cur_t0 = max(0.0, as_float(out.get("tier0_lending_reserve"), 0.0))
    if cur_t0 < cfg.min_tier0_reserve_weight - 1e-6:
        t0_topup = min(freed_w, cfg.min_tier0_reserve_weight - cur_t0)
        out["tier0_lending_reserve"] = round(cur_t0 + t0_topup, 4)
        freed_w -= t0_topup

    t0_info = sleeves.get("tier0_lending_reserve") or {}
    eff_ys_cap = _effective_yield_stack_cap(cfg, t0_info)
    ys_cur = max(0.0, as_float(out.get("hyperevm_yield_stack"), 0.0))
    ys_blended, _ = _compute_yield_stack_blended_apr(cfg, t0_info, max(eff_ys_cap, ys_cur, 0.05))
    if (
        freed_w > 1e-6
        and cfg.max_yield_stack_weight > 0.0
        and eff_ys_cap > ys_cur + 1e-6
        and bool(t0_info.get("yield_stack_healthy", False))
        and ys_blended > max(cfg.yield_stack_min_apr_pct, tier0_apr_pct)
    ):
        ys_add = min(freed_w, eff_ys_cap - ys_cur)
        if ys_add > 0.005 or (ys_cur > 0.0 and ys_add > 1e-6):
            out["hyperevm_yield_stack"] = round(ys_cur + ys_add, 4)
            freed_w -= ys_add
    if freed_w > 1e-6:
        out["tier0_lending_reserve"] = round(max(0.0, as_float(out.get("tier0_lending_reserve"), 0.0)) + freed_w, 4)

    diff = round(1.0 - sum(out.values()), 4)
    if abs(diff) > 0.0:
        t0_adj = round(as_float(out.get("tier0_lending_reserve"), 0.0) + diff, 4)
        if t0_adj >= 0.0:
            out["tier0_lending_reserve"] = t0_adj
        elif "hyperevm_yield_stack" in out and as_float(out.get("hyperevm_yield_stack"), 0.0) + diff >= 0.0:
            out["hyperevm_yield_stack"] = round(as_float(out.get("hyperevm_yield_stack"), 0.0) + diff, 4)
    return out, blocked
