"""Probabilistic 4-regime soft classifier and regime-blended covariance/alpha helpers.

Implements an interpretable, strictly deterministic soft market-regime model for
the Smart Autopilot allocator using pure NumPy + stdlib (zero I/O or black-box ML):

- :data:`REGIME_NAMES`: canonical 4-state market-regime tuple;
- :class:`RegimeFeatures`: observable market stress & funding cross-section inputs;
- :class:`RegimePosterior`: normalized posterior probabilities, dominant regime,
  covariance stress multiplier, and smooth per-family alpha multipliers;
- :func:`classify_market_regime`: temperature-controlled softmax over interpretable
  z-score logits;
- :func:`blend_regime_covariance`: convex mixture :math:`\\Sigma = \\sum_r p_r \\Sigma_r`
  with stressed correlation inflation, guaranteed symmetric positive semidefinite;
- :func:`blend_regime_alpha`: smooth family-level alpha scaling by posterior weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "REGIME_NAMES",
    "SLEEVE_FAMILIES",
    "RegimeFeatures",
    "RegimePosterior",
    "extract_canonical_regime_features",
    "classify_market_regime",
    "blend_regime_covariance",
    "blend_regime_alpha",
]

REGIME_NAMES: tuple[str, ...] = (
    "calm_positive_carry",
    "negative_funding_squeeze",
    "vol_shock_deleveraging",
    "low_vol_chop",
)

SLEEVE_FAMILIES: tuple[str, ...] = (
    "carry",
    "xs",
    "mm",
    "crisis_cta",
    "yield_reserve",
)

# Regime-conditional covariance variance multiplier (~1.0 calm up to ~2.2 vol shock).
_REGIME_COV_STRESS: dict[str, float] = {
    "calm_positive_carry": 1.00,
    "negative_funding_squeeze": 1.55,
    "vol_shock_deleveraging": 2.20,
    "low_vol_chop": 1.10,
}

# Regime-conditional off-diagonal correlation inflation toward 1.0 (convex PSD mix).
_REGIME_CORR_INFLATION: dict[str, float] = {
    "calm_positive_carry": 0.00,
    "negative_funding_squeeze": 0.25,
    "vol_shock_deleveraging": 0.45,
    "low_vol_chop": 0.05,
}

# Regime-conditional alpha multipliers by sleeve family.
_REGIME_FAMILY_MULTIPLIERS: dict[str, dict[str, float]] = {
    "calm_positive_carry": {
        "carry": 1.15,
        "xs": 1.05,
        "mm": 0.95,
        "crisis_cta": 0.70,
        "yield_reserve": 0.90,
    },
    "negative_funding_squeeze": {
        "carry": 0.45,
        "xs": 0.95,
        "mm": 1.05,
        "crisis_cta": 1.25,
        "yield_reserve": 1.15,
    },
    "vol_shock_deleveraging": {
        "carry": 0.35,
        "xs": 0.50,
        "mm": 1.30,
        "crisis_cta": 1.45,
        "yield_reserve": 1.35,
    },
    "low_vol_chop": {
        "carry": 0.75,
        "xs": 0.65,
        "mm": 1.10,
        "crisis_cta": 0.65,
        "yield_reserve": 1.25,
    },
}


def _finite(val: object, default: float) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


@dataclass(frozen=True, slots=True)
class RegimeFeatures:
    """Observable market volatility, funding, and liquidation features."""

    btc_dvol: float = 55.0
    median_funding_apr_pct: float = 8.0
    funding_dispersion_apr_pct: float = 12.0
    cross_sectional_vol_pct: float = 45.0
    liquidation_impulse_z: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "btc_dvol": float(self.btc_dvol),
            "median_funding_apr_pct": float(self.median_funding_apr_pct),
            "funding_dispersion_apr_pct": float(self.funding_dispersion_apr_pct),
            "cross_sectional_vol_pct": float(self.cross_sectional_vol_pct),
            "liquidation_impulse_z": float(self.liquidation_impulse_z),
        }


@dataclass(frozen=True, slots=True)
class RegimePosterior:
    """Normalized 4-regime posterior and smooth risk/alpha blend parameters."""

    probabilities: dict[str, float]
    dominant_regime: str
    cov_stress_multiplier: float
    sleeve_alpha_multipliers: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "probabilities": {k: float(v) for k, v in self.probabilities.items()},
            "dominant_regime": str(self.dominant_regime),
            "cov_stress_multiplier": float(self.cov_stress_multiplier),
            "sleeve_alpha_multipliers": {
                k: float(v) for k, v in self.sleeve_alpha_multipliers.items()
            },
        }


def _compute_regime_logits(features: RegimeFeatures) -> np.ndarray:
    """Compute interpretable z-score logits ordered by :data:`REGIME_NAMES`."""
    dvol = max(0.0, _finite(features.btc_dvol, 55.0))
    funding = _finite(features.median_funding_apr_pct, 8.0)
    disp = max(0.0, _finite(features.funding_dispersion_apr_pct, 12.0))
    xvol = max(0.0, _finite(features.cross_sectional_vol_pct, 45.0))
    liq_z = max(-4.0, min(8.0, _finite(features.liquidation_impulse_z, 0.0)))

    dvol_z = (dvol - 55.0) / 15.0
    fund_z = (funding - 6.0) / 10.0
    disp_z = (disp - 10.0) / 8.0
    # Crypto cross-sectional vol baseline (~60% +/- 20%) clipped to [-3.0, 2.0] so normal altcoin
    # volatility in a calm market (liq_z=0, calm BTC DVOL) never forces vol_shock_deleveraging.
    xvol_z = min(max((xvol - 60.0) / 20.0, -3.0), 2.0)
    # Separate low-vol-chop anchor (~45% +/- 15%) so healthy 45%-60% crypto vol stays calm_positive_carry.
    xvol_low_z = min(max((xvol - 45.0) / 15.0, -3.0), 2.0)

    logit_calm_carry = (
        0.90 * min(fund_z, 3.0)
        + 0.45 * min(disp_z, 2.5)
        - 0.85 * max(0.0, dvol_z)
        - 0.35 * max(0.0, xvol_z)
        - 1.10 * max(0.0, liq_z)
        + 0.60
    )
    logit_neg_squeeze = (
        -1.35 * ((funding + 4.0) / 10.0)
        + 0.40 * min(max(0.0, disp_z), 3.0)
        + 0.35 * max(0.0, liq_z)
        - 0.35 * max(0.0, liq_z - 2.0)
        - 0.25 * max(0.0, dvol_z - 1.5)
    )
    healthy_pos_carry_damp = (
        0.55 * min(max(0.0, (funding - 5.0) / 5.0), 1.5)
        if liq_z <= 0.0
        else 0.0
    )
    logit_vol_shock = (
        1.25 * max(0.0, dvol_z)
        + 1.35 * max(0.0, liq_z)
        + 0.45 * max(0.0, xvol_z)
        - healthy_pos_carry_damp
        - 0.90
    )
    logit_low_vol_chop = (
        -1.10 * dvol_z
        - 0.75 * xvol_low_z
        - 0.60 * disp_z
        - 0.55 * (abs(funding) / 8.0)
        - 0.90 * max(0.0, liq_z)
        + 0.40
    )
    return np.array(
        [logit_calm_carry, logit_neg_squeeze, logit_vol_shock, logit_low_vol_chop],
        dtype=float,
    )


def classify_market_regime(
    features: RegimeFeatures,
    *,
    temperature: float = 1.0,
) -> RegimePosterior:
    """Classify market state into a smooth 4-regime probability posterior."""
    temp = max(1e-6, _finite(temperature, 1.0))
    logits = _compute_regime_logits(features) / temp
    shifted = logits - float(np.max(logits))
    exp_vals = np.exp(shifted)
    probs_arr = exp_vals / float(np.sum(exp_vals))

    # Enforce strict finite [0, 1] bounds and exact unit sum.
    probs_arr = np.clip(probs_arr, 0.0, 1.0)
    total = float(np.sum(probs_arr))
    probs_arr = probs_arr / total if total > 0.0 else np.full(len(REGIME_NAMES), 1.0 / len(REGIME_NAMES))

    probabilities = {name: float(probs_arr[i]) for i, name in enumerate(REGIME_NAMES)}
    dominant_idx = int(np.argmax(probs_arr))
    dominant_regime = REGIME_NAMES[dominant_idx]

    # Absorb tiny float residual on the dominant entry so sum(probabilities.values()) == 1.0.
    residual = 1.0 - sum(probabilities.values())
    if residual != 0.0:
        probabilities[dominant_regime] = max(0.0, min(1.0, probabilities[dominant_regime] + residual))

    funding_v = _finite(features.median_funding_apr_pct, 8.0)
    liq_z_v = max(-4.0, min(8.0, _finite(features.liquidation_impulse_z, 0.0)))
    healthy_carry_relief = (
        max(0.0, min(1.0, (funding_v - 3.0) / 4.0))
        * max(0.0, min(1.0, 1.0 - max(0.0, liq_z_v)))
    )
    vol_shock_carry_mult = (
        _REGIME_FAMILY_MULTIPLIERS["vol_shock_deleveraging"]["carry"]
        + 0.50 * healthy_carry_relief
    )
    cov_stress = sum(
        probabilities[r] * _REGIME_COV_STRESS[r] for r in REGIME_NAMES
    )
    sleeve_multipliers = {
        fam: float(
            sum(
                probabilities[r]
                * (
                    vol_shock_carry_mult
                    if (r == "vol_shock_deleveraging" and fam == "carry")
                    else _REGIME_FAMILY_MULTIPLIERS[r][fam]
                )
                for r in REGIME_NAMES
            )
        )
        for fam in SLEEVE_FAMILIES
    }

    return RegimePosterior(
        probabilities=probabilities,
        dominant_regime=dominant_regime,
        cov_stress_multiplier=float(cov_stress),
        sleeve_alpha_multipliers=sleeve_multipliers,
    )


def _normalized_posterior_weights(posterior: RegimePosterior) -> dict[str, float]:
    raw = {r: max(0.0, _finite(posterior.probabilities.get(r, 0.0), 0.0)) for r in REGIME_NAMES}
    total = sum(raw.values())
    if total <= 0.0:
        u = 1.0 / len(REGIME_NAMES)
        return {r: u for r in REGIME_NAMES}
    return {r: v / total for r, v in raw.items()}


def _project_psd(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 0.0)
    psd = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (psd + psd.T)


def blend_regime_covariance(
    base_cov: np.ndarray,
    posterior: RegimePosterior,
) -> np.ndarray:
    """Blend base covariance with regime-stressed correlation-inflated matrices.

    Computes :math:`\\Sigma = \\sum_r p_r \\Sigma_r` where each regime matrix
    :math:`\\Sigma_r` scales variance by :math:`s_r` and inflates correlations via a
    convex combination with the all-ones rank-1 matrix :math:`\\mathbf{1}\\mathbf{1}^\\top`,
    preserving symmetry and positive semidefiniteness.
    """
    arr = np.asarray(base_cov, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"base_cov must be a square 2D array, got shape {arr.shape}")
    n = arr.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=float)

    clean = np.where(np.isfinite(arr), arr, 0.0)
    base_psd = _project_psd(clean)

    diag = np.maximum(np.diag(base_psd), 0.0)
    std = np.sqrt(diag)
    outer_std = np.outer(std, std)
    with np.errstate(divide="ignore", invalid="ignore"):
        base_corr = np.where(outer_std > 0.0, base_psd / outer_std, 0.0)
    np.fill_diagonal(base_corr, np.where(std > 0.0, 1.0, 0.0))
    base_corr = np.clip(0.5 * (base_corr + base_corr.T), -1.0, 1.0)

    ones = np.ones((n, n), dtype=float)
    weights = _normalized_posterior_weights(posterior)

    blended = np.zeros((n, n), dtype=float)
    for regime in REGIME_NAMES:
        p_r = weights[regime]
        if p_r <= 0.0:
            continue
        stress_r = _REGIME_COV_STRESS[regime]
        rho_r = _REGIME_CORR_INFLATION[regime]
        corr_r = (1.0 - rho_r) * base_corr + rho_r * ones
        np.fill_diagonal(corr_r, np.where(std > 0.0, 1.0, 0.0))
        sigma_r = stress_r * (outer_std * corr_r)
        blended += p_r * sigma_r

    return _project_psd(blended)


def blend_regime_alpha(
    base_alpha_by_family: Mapping[str, float],
    posterior: RegimePosterior,
) -> dict[str, float]:
    """Scale base family alphas smoothly by regime posterior multipliers."""
    mults = posterior.sleeve_alpha_multipliers
    blended: dict[str, float] = {}
    for family, alpha in base_alpha_by_family.items():
        key = str(family)
        a_val = _finite(alpha, 0.0)
        mult = _finite(mults.get(key, mults.get(key.lower(), 1.0)), 1.0)
        blended[key] = float(a_val * mult)
    return blended


# --------------------------------------------------------------------------- Canonical Feature Extractor


_MAJOR_CRYPTO_COINS: frozenset[str] = frozenset({"BTC", "ETH", "SOL"})


def _opt_finite(val: object) -> float | None:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_json_mapping_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return dict(raw) if isinstance(raw, Mapping) else None


def extract_canonical_regime_features(
    data_root: Path | str,
    *,
    btc_dvol_override: float | None = None,
    cta_snap: Mapping[str, Any] | None = None,
    closes_map: Mapping[str, Any] | None = None,
    market_snapshot_path: Path | None = None,
) -> RegimeFeatures:
    """Single canonical market-regime feature extractor shared by Autopilot and UnifiedPortfolio.

    Guarantees identical ``RegimeFeatures`` (and therefore identical ``vol_shock_deleveraging``
    posteriors) across ``hl_autopilot.py`` and ``run_hl_unified_portfolio_tick.py``.
    """
    root = Path(data_root)
    defaults = RegimeFeatures()
    ap_doc = _read_json_mapping_safe(root / "hl_autopilot" / "state.json")

    # 1. BTC DVOL (explicit live override > MM queue summary/state > Autopilot > Low-Latency Runner)
    btc_dvol = _opt_finite(btc_dvol_override)
    if btc_dvol is not None and btc_dvol <= 0.0:
        btc_dvol = None
    if btc_dvol is None:
        for rel_path in (
            "hl_mm_paper_queue/summary.json",
            "hl_mm_paper_queue/state.json",
            "hl_autopilot/state.json",
            "hl_low_latency_runner/state.json",
        ):
            doc = ap_doc if rel_path == "hl_autopilot/state.json" else _read_json_mapping_safe(root / rel_path)
            if doc is None:
                continue
            rt_sub = doc.get("risk_telemetry") if isinstance(doc.get("risk_telemetry"), Mapping) else {}
            cta_sub = doc.get("cta_state") if isinstance(doc.get("cta_state"), Mapping) else {}
            for cand in (doc.get("btc_dvol"), rt_sub.get("btc_dvol"), cta_sub.get("btc_dvol")):
                v = _opt_finite(cand)
                if v is not None and v > 0.0:
                    btc_dvol = v
                    break
            if btc_dvol is not None:
                break

    # 2. Median funding APR (%) & robust cross-sectional funding dispersion (%)
    # Strictly prioritize HyperCore crypto perps (excluding ':' TradFi/HIP-3 outliers).
    funding_aprs: list[float] = []
    bus_path = market_snapshot_path if market_snapshot_path is not None else (root / "hl_market_data_bus" / "snapshot.json")
    bus_raw = _read_json_mapping_safe(bus_path)
    if bus_raw is not None:
        for map_key in ("funding_apr_by_coin", "funding_rates_apr_pct"):
            fmap = bus_raw.get(map_key)
            if isinstance(fmap, Mapping):
                for coin_k, val in fmap.items():
                    if ":" in str(coin_k):
                        continue
                    fv = _opt_finite(val)
                    if fv is not None:
                        funding_aprs.append(fv)
        raw_ctxs = bus_raw.get("asset_ctxs") or bus_raw.get("ctxs")
        if isinstance(raw_ctxs, Mapping) and not funding_aprs:
            for coin_k, ctx in raw_ctxs.items():
                if ":" in str(coin_k) or not isinstance(ctx, Mapping):
                    continue
                fv = _opt_finite(ctx.get("funding_apr_pct"))
                if fv is None:
                    fr_h = _opt_finite(ctx.get("funding_rate_h", ctx.get("funding")))
                    if fr_h is not None:
                        fv = fr_h * 8760.0 * 100.0
                if fv is not None:
                    funding_aprs.append(fv)
        raw_books = bus_raw.get("books_by_coin")
        if isinstance(raw_books, Mapping) and not funding_aprs:
            for coin_k, bk in raw_books.items():
                if ":" in str(coin_k) or not isinstance(bk, Mapping):
                    continue
                fv = _opt_finite(bk.get("funding_apr_pct"))
                if fv is not None:
                    funding_aprs.append(fv)
    if not funding_aprs:
        seen_crypto: dict[str, float] = {}
        cx_snap = _read_json_mapping_safe(root / "hl_cex_dex_paper" / "snapshot.json")
        if cx_snap is not None and isinstance(cx_snap.get("all_spread_rates"), list):
            for row in cx_snap["all_spread_rates"]:
                if isinstance(row, Mapping):
                    coin_k = str(row.get("coin") or "")
                    if not coin_k or ":" in coin_k or coin_k in seen_crypto:
                        continue
                    fv = _opt_finite(row.get("hl_apr_pct"))
                    if fv is not None:
                        seen_crypto[coin_k] = fv
        sp_snap = _read_json_mapping_safe(root / "hl_spot_perp_paper" / "snapshot.json")
        if sp_snap is not None and isinstance(sp_snap.get("opportunities"), list):
            for row in sp_snap["opportunities"]:
                if isinstance(row, Mapping):
                    coin_k = str(row.get("base_symbol") or "")
                    fv = _opt_finite(row.get("funding_apr_pct"))
                    if fv is not None:
                        if coin_k and ":" not in coin_k:
                            seen_crypto.setdefault(coin_k, fv)
                        elif not coin_k:
                            funding_aprs.append(fv)
        if seen_crypto:
            funding_aprs.extend(seen_crypto.values())
    if not funding_aprs:
        cta_fmap: Mapping[str, Any] | None = None
        if isinstance(cta_snap, Mapping) and isinstance(cta_snap.get("funding_apr_by_coin"), Mapping):
            cta_fmap = cta_snap["funding_apr_by_coin"]
        elif ap_doc is not None and isinstance(ap_doc.get("cta_state"), Mapping):
            raw_ap_fmap = ap_doc["cta_state"].get("funding_apr_by_coin")
            if isinstance(raw_ap_fmap, Mapping):
                cta_fmap = raw_ap_fmap
        if cta_fmap is not None:
            for coin_k, val in cta_fmap.items():
                if ":" in str(coin_k):
                    continue
                fv = _opt_finite(val)
                if fv is not None:
                    funding_aprs.append(fv)
    if not funding_aprs:
        for hip3_rel in ("hl_hip3_arb/snapshot.json", "hl_hip3/snapshot.json"):
            h_snap = _read_json_mapping_safe(root / hip3_rel)
            if h_snap is not None and isinstance(h_snap.get("top_tradfi_markets"), list):
                for row in h_snap["top_tradfi_markets"]:
                    if isinstance(row, Mapping):
                        fv = _opt_finite(row.get("funding_apr_pct"))
                        if fv is not None:
                            funding_aprs.append(fv)
                break

    if funding_aprs:
        arr_f = np.asarray(funding_aprs, dtype=float)
        median_funding = float(np.median(arr_f))
        if len(arr_f) >= 2:
            clipped_f = np.clip(arr_f, -100.0, 100.0)
            std_f = float(np.std(clipped_f))
            if len(clipped_f) >= 4:
                q75, q25 = np.percentile(clipped_f, [75.0, 25.0])
                iqr_std = float((q75 - q25) / 1.3489795)
                funding_disp = min(std_f, iqr_std) if iqr_std > 0.0 else std_f
            else:
                funding_disp = std_f
        else:
            funding_disp = defaults.funding_dispersion_apr_pct
    else:
        median_funding = defaults.median_funding_apr_pct
        funding_disp = defaults.funding_dispersion_apr_pct

    # 3. Cross-sectional annualized volatility (%) — anchor on BTC/ETH/SOL majors first.
    xvol_pct: float | None = None
    cta_assets_src: Mapping[str, Any] | None = None
    if isinstance(cta_snap, Mapping) and isinstance(cta_snap.get("assets"), Mapping):
        cta_assets_src = cta_snap["assets"]
    elif ap_doc is not None and isinstance(ap_doc.get("cta_state"), Mapping):
        raw_assets = ap_doc["cta_state"].get("assets")
        if isinstance(raw_assets, Mapping):
            cta_assets_src = raw_assets
    if cta_assets_src is not None:
        major_vols: list[float] = []
        crypto_vols: list[float] = []
        for sym, meta in cta_assets_src.items():
            sym_s = str(sym).strip()
            if ":" in sym_s or not isinstance(meta, Mapping):
                continue
            av = _opt_finite(meta.get("ann_vol_pct"))
            if av is not None and av > 0.0:
                clipped_av = max(5.0, min(250.0, av))
                crypto_vols.append(clipped_av)
                if sym_s.upper() in _MAJOR_CRYPTO_COINS:
                    major_vols.append(clipped_av)
        if major_vols:
            xvol_pct = float(np.median(major_vols))
        elif crypto_vols:
            xvol_pct = float(np.median(crypto_vols))
    if xvol_pct is None:
        cal_doc = _read_json_mapping_safe(root / "hl_mm_calibration" / "calibration.json")
        if cal_doc is not None:
            major_cal: list[float] = []
            crypto_cal: list[float] = []
            all_cal: list[float] = []
            ann_scale = 1e-4 * math.sqrt(31_536_000.0) * 100.0
            for sym, row in cal_doc.items():
                if isinstance(row, Mapping):
                    sig1s = _opt_finite(row.get("empirical_sigma_1s_bps"))
                    if sig1s is not None and sig1s > 0.0:
                        v_ann = max(5.0, min(250.0, sig1s * ann_scale))
                        all_cal.append(v_ann)
                        sym_s = str(sym).strip()
                        if ":" not in sym_s:
                            crypto_cal.append(v_ann)
                            if sym_s.upper() in _MAJOR_CRYPTO_COINS:
                                major_cal.append(v_ann)
            chosen_cal = major_cal or crypto_cal or all_cal
            if chosen_cal:
                xvol_pct = float(np.median(chosen_cal))
    if xvol_pct is None and isinstance(closes_map, Mapping):
        major_cl: list[float] = []
        all_cl: list[float] = []
        for sym, pts in closes_map.items():
            if isinstance(pts, list) and len(pts) >= 10:
                arr = np.asarray([_finite(x, 0.0) for x in pts[-21:]], dtype=float)
                arr = arr[arr > 0.0]
                if len(arr) >= 10:
                    rets = np.diff(np.log(arr))
                    if len(rets) >= 5:
                        cv = max(5.0, min(250.0, float(np.std(rets)) * math.sqrt(365.0) * 100.0))
                        all_cl.append(cv)
                        if str(sym).strip().upper() in _MAJOR_CRYPTO_COINS:
                            major_cl.append(cv)
        chosen_cl = major_cl or all_cl
        if chosen_cl:
            xvol_pct = float(np.median(chosen_cl))
    if xvol_pct is None and ap_doc is not None and isinstance(ap_doc.get("risk_telemetry"), Mapping):
        v = _opt_finite(ap_doc["risk_telemetry"].get("realized_ann_vol_pct"))
        if v is not None and v > 0.0:
            xvol_pct = v

    # 4. Liquidation impulse z-score from hl_liq_funding_alpha/snapshot.json
    liq_z: float | None = None
    liq_snap = _read_json_mapping_safe(root / "hl_liq_funding_alpha" / "snapshot.json")
    if liq_snap is not None:
        summary_sub = liq_snap.get("summary") if isinstance(liq_snap.get("summary"), Mapping) else {}
        for cand in (
            liq_snap.get("liquidation_impulse_z"),
            liq_snap.get("liq_impulse_z"),
            liq_snap.get("impulse_z"),
            liq_snap.get("cascade_z"),
            liq_snap.get("z_score"),
            summary_sub.get("liquidation_impulse_z"),
            summary_sub.get("liq_impulse_z"),
        ):
            v = _opt_finite(cand)
            if v is not None:
                liq_z = v
                break

    return RegimeFeatures(
        btc_dvol=btc_dvol if btc_dvol is not None else defaults.btc_dvol,
        median_funding_apr_pct=median_funding,
        funding_dispersion_apr_pct=funding_disp,
        cross_sectional_vol_pct=xvol_pct if xvol_pct is not None else defaults.cross_sectional_vol_pct,
        liquidation_impulse_z=liq_z if liq_z is not None else defaults.liquidation_impulse_z,
    )
