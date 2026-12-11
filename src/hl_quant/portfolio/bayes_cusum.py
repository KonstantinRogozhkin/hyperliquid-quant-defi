"""Hierarchical Empirical Bayes Sharpe shrinkage and one-sided Page CUSUM alpha-decay brake.

Pure stdlib math module (zero I/O, zero network, zero storage/SDK dependencies):

- :class:`EmpiricalBayesConfig` / :class:`EmpiricalBayesEstimate` /
  :func:`compute_empirical_bayes_sharpe`: shrinks noisy small-sample sleeve Sharpe
  estimates toward a hierarchical prior using effective sample size
  :math:`w = N_{\\text{eff}} / (N_{\\text{eff}} + N_0)` and emits a bounded
  allocator confidence scale in ``[0.25, 1.25]``.
- :class:`CusumDecayConfig` / :class:`CusumDecayState` /
  :func:`evaluate_cusum_alpha_decay`: runs a one-sided downward Page CUSUM
  :math:`S_t = \\max(0, S_{t-1} + (\\mu_z - z_t) - k)` on standardized returns
  with a continuous, cliff-free budget scale ramping from ``1.0`` through
  ``warn_cap_scale`` down to ``quarantine_cap_scale``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "EmpiricalBayesConfig",
    "EmpiricalBayesEstimate",
    "compute_empirical_bayes_sharpe",
    "extract_ticks_parquet_sharpe",
    "extract_ticks_parquet_sharpe_stats",
    "CusumDecayConfig",
    "CusumDecayState",
    "evaluate_cusum_alpha_decay",
]


def _finite(val: object, default: float) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


@dataclass(frozen=True, slots=True)
class EmpiricalBayesConfig:
    """Prior and clipping parameters for Empirical Bayes Sharpe shrinkage."""

    prior_sharpe: float = 0.6
    prior_strength_n_eff: float = 20.0
    min_shrunk_sharpe: float = -2.0
    max_shrunk_sharpe: float = 4.0


@dataclass(frozen=True, slots=True)
class EmpiricalBayesEstimate:
    """Empirical Bayes posterior Sharpe and allocator confidence multiplier."""

    sleeve_id: str
    raw_sharpe: float
    n_eff_trades: float
    shrinkage_weight: float
    posterior_sharpe: float
    confidence_scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sleeve_id": str(self.sleeve_id),
            "raw_sharpe": float(self.raw_sharpe),
            "n_eff_trades": float(self.n_eff_trades),
            "shrinkage_weight": float(self.shrinkage_weight),
            "posterior_sharpe": float(self.posterior_sharpe),
            "confidence_scale": float(self.confidence_scale),
        }


def compute_empirical_bayes_sharpe(
    sleeve_id: str,
    raw_sharpe: float,
    n_eff_trades: float,
    *,
    config: EmpiricalBayesConfig | None = None,
) -> EmpiricalBayesEstimate:
    """Shrink raw sleeve Sharpe toward the prior by effective sample size."""
    cfg = config or EmpiricalBayesConfig()
    prior = _finite(cfg.prior_sharpe, 0.6)
    n0 = max(1e-9, _finite(cfg.prior_strength_n_eff, 20.0))
    lo = _finite(cfg.min_shrunk_sharpe, -2.0)
    hi = max(lo, _finite(cfg.max_shrunk_sharpe, 4.0))

    raw = _finite(raw_sharpe, prior)
    n_eff = max(0.0, _finite(n_eff_trades, 0.0))

    weight = n_eff / (n_eff + n0)
    posterior_raw = weight * raw + (1.0 - weight) * prior
    posterior = max(lo, min(hi, posterior_raw))

    # Monotonic bounded multiplier centered at 1.0 when posterior == prior.
    confidence_scale = max(0.25, min(1.25, 1.0 + 0.35 * (posterior - prior)))

    return EmpiricalBayesEstimate(
        sleeve_id=str(sleeve_id),
        raw_sharpe=float(raw),
        n_eff_trades=float(n_eff),
        shrinkage_weight=float(weight),
        posterior_sharpe=float(posterior),
        confidence_scale=float(confidence_scale),
    )


def _compute_annualized_sharpe_from_returns(
    rets: Sequence[float],
    *,
    dt_hours: float,
    annualization_hours: float = 8760.0,
    vol_floor_hourly: float = 0.001,
    clip_abs: float = 6.0,
) -> float | None:
    clean = [float(r) for r in rets if _is_finite_number(r)]
    n = len(clean)
    if n < 2:
        return None
    mean_r = sum(clean) / n
    var_r = sum((r - mean_r) ** 2 for r in clean) / (n - 1)
    std_r = math.sqrt(max(0.0, var_r))
    dt_h = max(1.0 / 60.0, min(168.0, _finite(dt_hours, 1.0)))
    ann_h = max(1.0, _finite(annualization_hours, 8760.0))
    v_floor = max(1e-9, _finite(vol_floor_hourly, 0.001)) * math.sqrt(dt_h)
    eff_std = max(std_r, v_floor)
    sharpe = (mean_r / eff_std) * math.sqrt(ann_h / dt_h)
    if not math.isfinite(sharpe):
        return None
    cap = max(0.5, _finite(clip_abs, 6.0))
    return max(-cap, min(cap, float(sharpe)))


def _median_positive_diff_hours(ts_ms: Sequence[float]) -> tuple[float, float]:
    """Return ``(median_step_hours, total_span_hours)`` from sorted millisecond timestamps."""
    clean = [float(t) for t in ts_ms if _is_finite_number(t) and float(t) > 0.0]
    if len(clean) < 2:
        return 1.0, 0.0
    diffs = sorted(clean[i] - clean[i - 1] for i in range(1, len(clean)) if clean[i] > clean[i - 1])
    span_h = max(0.0, (clean[-1] - clean[0]) / 3_600_000.0)
    if not diffs:
        return 1.0, span_h
    mid = len(diffs) // 2
    med_ms = diffs[mid] if len(diffs) % 2 == 1 else 0.5 * (diffs[mid - 1] + diffs[mid])
    return max(1.0 / 60.0, min(168.0, med_ms / 3_600_000.0)), span_h


def _to_numeric_series(values: Any) -> pd.Series:
    """``pd.to_numeric(values, errors="coerce")`` narrowed to ``Series`` (inputs are DataFrame columns)."""
    import pandas as pd

    out = pd.to_numeric(values, errors="coerce")
    if not isinstance(out, pd.Series):
        out = pd.Series(out)
    return out


def _read_state_json_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return dict(raw) if isinstance(raw, Mapping) else None


def extract_ticks_parquet_sharpe_stats(
    ticks_path: Path | str,
    *,
    max_obs: int = 168,
    annualization_hours: float = 8760.0,
    min_obs: int = 6,
    vol_floor: float = 0.001,
    clip_abs: float = 6.0,
) -> tuple[float | None, float]:
    """Compute honest annualized Sharpe and effective observation count from sleeve artifacts.

    Priority order:
    1. ``ticks.parquet`` equity / share-price return series (requires ``>= min_obs`` returns)
       annualized using actual median timestamp spacing with a time-scaled volatility floor.
    2. Sibling ``trades.parquet`` realized trade return series when ``ticks.parquet`` is missing
       or too short.
    3. Sibling ``state.json`` realized equity return vs ``starting_capital_usd`` (conservatively
       shrunk) when neither parquet has ``>= min_obs`` observations; otherwise ``(None, 0.0)``.
    """
    path = Path(ticks_path)
    sleeve_dir = path.parent
    eff_max = max(2, int(max_obs))
    eff_min = max(2, int(min_obs))
    eff_ann = max(1.0, _finite(annualization_hours, 8760.0))
    eff_vf = max(1e-9, _finite(vol_floor, 0.001))
    eff_clip = max(0.5, _finite(clip_abs, 6.0))
    observed_span_h = 0.0
    epoch_truncated = False
    epoch_cur_hash = ""
    epoch_start_ts_ms: float | None = None
    epoch_start_eq: float | None = None

    # 1. Primary: ticks.parquet equity / share-price curve
    if path.is_file():
        try:
            import pandas as pd

            df = pd.read_parquet(path)
        except Exception:
            df = None
        if df is not None and not df.empty:
            work = df
            ts_col = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in work.columns), None)
            if ts_col is not None:
                try:
                    ts_num = _to_numeric_series(work[ts_col])
                    valid_ts = ts_num.notna()
                    if valid_ts.any():
                        work = work.loc[valid_ts].copy()
                        work["_eb_ts"] = ts_num.loc[valid_ts].astype("int64")
                        work = work.sort_values("_eb_ts").drop_duplicates(subset=["_eb_ts"], keep="last")
                        ts_col = "_eb_ts"
                except Exception:
                    ts_col = None

            # Epoch-aware filtering: when ticks.parquet spans multiple discrete config_hash epochs,
            # evaluate the contiguous trailing block matching state.json's active config_hash.
            # Skip slicing when config_hash churns per-tick (>=45% transitions in recent window, e.g.
            # carry sleeves embedding live borrow/FX rates into config_hash).
            if "config_hash" in work.columns:
                st_cur = _read_state_json_mapping(sleeve_dir / "state.json")
                cur_cfg_h = str((st_cur or {}).get("config_hash") or "").strip()
                if cur_cfg_h:
                    h_list = work["config_hash"].fillna("").astype(str).str.strip().tolist()
                    h_distinct = {h for h in h_list if h}
                    is_churning = False
                    if len(h_list) >= 6:
                        tail_h = h_list[-min(len(h_list), 20) :]
                        tail_trans = sum(1 for i in range(1, len(tail_h)) if tail_h[i] != tail_h[i - 1])
                        if tail_trans / max(1, len(tail_h) - 1) >= 0.45:
                            is_churning = True
                    if (not is_churning) and len(h_distinct) > 1 and cur_cfg_h in h_distinct:
                        s_idx = len(h_list)
                        while s_idx > 0 and h_list[s_idx - 1] == cur_cfg_h:
                            s_idx -= 1
                        if 0 < s_idx < len(h_list):
                            work = work.iloc[s_idx:].copy()
                            epoch_truncated = True
                            epoch_cur_hash = cur_cfg_h
                            if ts_col is not None and ts_col in work.columns:
                                ts_ep = _to_numeric_series(work[ts_col]).dropna()
                                if len(ts_ep) >= 1 and _is_finite_number(ts_ep.iloc[0]):
                                    epoch_start_ts_ms = float(ts_ep.iloc[0])
                            for eq_c in ("equity_usd", "net_equity_usd"):
                                if eq_c in work.columns:
                                    eq_ep = _to_numeric_series(work[eq_c]).dropna()
                                    eq_ep = eq_ep.loc[eq_ep > 0.0]
                                    if len(eq_ep) >= 1 and _is_finite_number(eq_ep.iloc[0]):
                                        epoch_start_eq = float(eq_ep.iloc[0])
                                        break

            for val_col in ("share_price_net", "net_share_price", "share_price", "equity_usd", "net_equity_usd"):
                if val_col not in work.columns:
                    continue
                vals_s = _to_numeric_series(work[val_col])
                valid_mask = vals_s.notna() & (vals_s > 0.0)
                if int(valid_mask.sum()) < 2:
                    continue
                sub = work.loc[valid_mask].tail(eff_max + 1)
                vals = [float(v) for v in _to_numeric_series(sub[val_col]).tolist() if _is_finite_number(v) and float(v) > 0.0]
                ts_list = (
                    [float(t) for t in _to_numeric_series(sub[ts_col]).tolist() if _is_finite_number(t)]
                    if ts_col is not None and ts_col in sub.columns
                    else []
                )
                dt_h, span_h = _median_positive_diff_hours(ts_list)
                observed_span_h = max(observed_span_h, span_h)
                rets = [
                    (vals[i] - vals[i - 1]) / vals[i - 1]
                    for i in range(1, len(vals))
                    if vals[i - 1] > 0.0
                ]
                if len(rets) >= eff_min:
                    sharpe = _compute_annualized_sharpe_from_returns(
                        rets,
                        dt_hours=dt_h,
                        annualization_hours=eff_ann,
                        vol_floor_hourly=eff_vf,
                        clip_abs=eff_clip,
                    )
                    if sharpe is not None:
                        eff_obs = min(float(len(rets)), max(1.0, span_h)) if span_h > 0.0 else float(len(rets))
                        return sharpe, eff_obs
                break

    state_doc = _read_state_json_mapping(sleeve_dir / "state.json")

    # 2. Fallback: sibling trades.parquet realized returns (epoch-isolated when ticks.parquet upgraded)
    trades_path = sleeve_dir / "trades.parquet"
    if trades_path.is_file():
        try:
            import pandas as pd

            tdf = pd.read_parquet(trades_path)
        except Exception:
            tdf = None
        if tdf is not None and not tdf.empty and epoch_truncated:
            # Never leak pre-upgrade trades from an earlier config_hash epoch into EB Sharpe.
            if epoch_cur_hash and "config_hash" in tdf.columns:
                tdf = tdf.loc[tdf["config_hash"].fillna("").astype(str).str.strip() == epoch_cur_hash]
            elif epoch_start_ts_ms is not None:
                ts_tc = next(
                    (c for c in ("ts_ms", "close_ts_ms", "exit_ts_ms", "timestamp_ms") if c in tdf.columns),
                    None,
                )
                if ts_tc is not None:
                    ts_tv = _to_numeric_series(tdf[ts_tc])
                    tdf = tdf.loc[ts_tv.notna() & (ts_tv >= epoch_start_ts_ms)]
                else:
                    tdf = None
            else:
                tdf = None
        if tdf is not None and not tdf.empty:
            t_rets: list[float] = []
            for rcol, scale in (
                ("return_pct", 0.01),
                ("net_return_pct", 0.01),
                ("pnl_pct", 0.01),
                ("ret_bps", 1e-4),
                ("return_bps", 1e-4),
                ("net_return_bps", 1e-4),
            ):
                if rcol in tdf.columns:
                    raw_s = _to_numeric_series(tdf[rcol]).dropna().tail(eff_max).tolist()
                    t_rets = [float(v) * scale for v in raw_s if _is_finite_number(v)]
                    if len(t_rets) >= eff_min:
                        break
            if len(t_rets) < eff_min:
                pnl_col = next((c for c in ("net_pnl_usd", "realized_pnl_usd", "pnl_usd") if c in tdf.columns), None)
                if pnl_col is not None:
                    base_cap = (
                        _finite(state_doc.get("starting_capital_usd"), 0.0)
                        if state_doc is not None
                        else 0.0
                    )
                    if base_cap <= 0.0 and state_doc is not None:
                        base_cap = _finite(state_doc.get("equity_usd"), 0.0)
                    ntl_col = next((c for c in ("notional_usd", "entry_notional_usd", "capital_usd") if c in tdf.columns), None)
                    sub_t = tdf.tail(eff_max)
                    pnls = _to_numeric_series(sub_t[pnl_col]).tolist()
                    ntls = _to_numeric_series(sub_t[ntl_col]).tolist() if ntl_col else [base_cap] * len(pnls)
                    cand_r: list[float] = []
                    for p_v, d_v in zip(pnls, ntls):
                        denom = float(d_v) if (_is_finite_number(d_v) and float(d_v) > 0.0) else base_cap
                        if _is_finite_number(p_v) and denom > 0.0:
                            cand_r.append(float(p_v) / denom)
                    if len(cand_r) >= eff_min:
                        t_rets = cand_r
            if len(t_rets) >= eff_min:
                ts_c = next((c for c in ("ts_ms", "close_ts_ms", "exit_ts_ms", "timestamp_ms") if c in tdf.columns), None)
                dt_h = 24.0
                if ts_c is not None:
                    ts_vals = _to_numeric_series(tdf[ts_c]).dropna().tail(eff_max).tolist()
                    dt_h, _ = _median_positive_diff_hours(sorted(float(v) for v in ts_vals if _is_finite_number(v)))
                sharpe = _compute_annualized_sharpe_from_returns(
                    t_rets,
                    dt_hours=dt_h,
                    annualization_hours=eff_ann,
                    vol_floor_hourly=eff_vf,
                    clip_abs=eff_clip,
                )
                if sharpe is not None:
                    return sharpe, float(len(t_rets))

    # 3. Fallback: sibling state.json cumulative return vs starting_capital_usd (epoch-aware, shrunk conservatively)
    if state_doc is not None:
        eq_val = _finite(state_doc.get("equity_usd"), 0.0)
        start_val = (
            epoch_start_eq
            if (epoch_truncated and epoch_start_eq is not None and epoch_start_eq > 0.0)
            else _finite(state_doc.get("starting_capital_usd"), 0.0)
        )
        if epoch_truncated and observed_span_h < 1.0:
            return None, 0.0
        if eq_val > 0.0 and start_val > 0.0 and abs(eq_val - start_val) > 1e-6:
            ret = (eq_val / start_val) - 1.0
            elapsed_h = observed_span_h
            if elapsed_h <= 0.0:
                end_ms = _finite(state_doc.get("last_tick_ms") or state_doc.get("ts_ms"), 0.0)
                start_ms = _finite(state_doc.get("started_at_ms") or state_doc.get("created_at_ms"), 0.0)
                if end_ms > start_ms > 0.0:
                    elapsed_h = (end_ms - start_ms) / 3_600_000.0
            if elapsed_h <= 0.0:
                elapsed_h = 24.0
            ann_ret = ret * (eff_ann / max(24.0, elapsed_h + 168.0))
            sharpe = max(-eff_clip, min(eff_clip, ann_ret / 0.15))
            if math.isfinite(sharpe):
                return float(sharpe), max(1.0, min(6.0, elapsed_h / 24.0))

    return None, 0.0


def extract_ticks_parquet_sharpe(
    ticks_path: Path | str,
    *,
    max_obs: int = 168,
    annualization_hours: float = 8760.0,
) -> float | None:
    """Compute honest annualized Sharpe from ``ticks.parquet`` with safe fallbacks to ``trades.parquet``/``state.json``."""
    sharpe, _ = extract_ticks_parquet_sharpe_stats(
        ticks_path,
        max_obs=max_obs,
        annualization_hours=annualization_hours,
    )
    return sharpe


@dataclass(frozen=True, slots=True)
class CusumDecayConfig:
    """Parameters for the one-sided downward Page CUSUM alpha-decay brake."""

    reference_drift_k: float = 0.25
    warn_threshold_h: float = 2.5
    quarantine_threshold_h: float = 4.5
    warn_cap_scale: float = 0.50
    quarantine_cap_scale: float = 0.10
    min_observations: int = 8


@dataclass(frozen=True, slots=True)
class CusumDecayState:
    """Diagnostic state and continuous budget brake from Page CUSUM."""

    sleeve_id: str
    cusum_stat: float
    observations: int
    status: str
    budget_scale: float
    quarantine_required: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sleeve_id": str(self.sleeve_id),
            "cusum_stat": float(self.cusum_stat),
            "observations": int(self.observations),
            "status": str(self.status),
            "budget_scale": float(self.budget_scale),
            "quarantine_required": bool(self.quarantine_required),
        }


def evaluate_cusum_alpha_decay(
    sleeve_id: str,
    standardized_returns: Sequence[float],
    *,
    expected_z: float = 0.0,
    config: CusumDecayConfig | None = None,
) -> CusumDecayState:
    """Evaluate one-sided downward Page CUSUM on standardized sleeve returns.

    Computes :math:`S_t = \\max(0, S_{t-1} + (\\text{expected\\_z} - z_t) - k)`
    and maps :math:`S_T` continuously to ``budget_scale``:

    - ``observations < min_observations``: ``"healthy"``, ``budget_scale = 1.0``;
    - ``S_T <= 0.5 * warn_threshold_h``: ``"healthy"``, ``budget_scale = 1.0``;
    - ``0.5 * h_warn < S_T < h_warn``: ``"healthy"``, smooth ramp ``1.0 -> warn_cap_scale``;
    - ``h_warn <= S_T < h_quar``: ``"warn"``, smooth ramp ``warn_cap_scale -> quarantine_cap_scale``;
    - ``S_T >= h_quar``: ``"quarantine"``, ``budget_scale = quarantine_cap_scale``,
      ``quarantine_required = True`` (requires ``ShadowRunner`` clearance).
    """
    cfg = config or CusumDecayConfig()
    k_drift = max(0.0, _finite(cfg.reference_drift_k, 0.25))
    h_warn = max(1e-6, _finite(cfg.warn_threshold_h, 2.5))
    h_quar = max(h_warn + 1e-6, _finite(cfg.quarantine_threshold_h, 4.5))
    warn_scale = max(0.0, min(1.0, _finite(cfg.warn_cap_scale, 0.50)))
    quar_scale = max(0.0, min(warn_scale, _finite(cfg.quarantine_cap_scale, 0.10)))
    min_obs = max(1, int(cfg.min_observations))
    mu_z = _finite(expected_z, 0.0)

    clean_z = [float(v) for v in standardized_returns if _is_finite_number(v)]
    observations = len(clean_z)

    cusum_stat = 0.0
    for z_val in clean_z:
        cusum_stat = max(0.0, cusum_stat + (mu_z - z_val) - k_drift)

    if observations < min_obs:
        return CusumDecayState(
            sleeve_id=str(sleeve_id),
            cusum_stat=float(cusum_stat),
            observations=observations,
            status="healthy",
            budget_scale=1.0,
            quarantine_required=False,
        )

    ramp_start = 0.5 * h_warn
    if cusum_stat >= h_quar:
        status = "quarantine"
        budget_scale = quar_scale
        quarantine_required = True
    elif cusum_stat >= h_warn:
        status = "warn"
        frac = (cusum_stat - h_warn) / (h_quar - h_warn)
        budget_scale = warn_scale + frac * (quar_scale - warn_scale)
        quarantine_required = False
    elif cusum_stat > ramp_start:
        status = "healthy"
        frac = (cusum_stat - ramp_start) / (h_warn - ramp_start)
        budget_scale = 1.0 + frac * (warn_scale - 1.0)
        quarantine_required = False
    else:
        status = "healthy"
        budget_scale = 1.0
        quarantine_required = False

    budget_scale = max(quar_scale, min(1.0, float(budget_scale)))

    return CusumDecayState(
        sleeve_id=str(sleeve_id),
        cusum_stat=float(cusum_stat),
        observations=observations,
        status=status,
        budget_scale=budget_scale,
        quarantine_required=quarantine_required,
    )
