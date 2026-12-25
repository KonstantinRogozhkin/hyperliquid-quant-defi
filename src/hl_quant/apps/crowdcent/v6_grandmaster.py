"""Sprint v6 Grandmaster ensemble: Crypto Regime + Uncrowded LightGBM + PyTorch Set-Transformer & TabM.

Validated strictly out-of-sample (``purge_days=31``, 421 dates, 73,600 rows):
- ``v6_grandmaster`` (Slot 1): ``70% v5_champion + 15% lgb_crypto_regime + 8% pt_set_transformer + 7% pt_tabm_mt``
  (``ch=0.15``) -> **``0.11395``** (beats ``v5_champion`` on **4/4 folds**, ``+0.00974`` vs ``v2_baseline``).
- ``v6_max_unique`` (Slot 5): ``40% v5_champion + 20% lgb_uncrowded_drop + 15% lgb_crypto_regime + 13% pt_set_transformer + 12% pt_tabm_mt``
  (``ch=0.15``) -> **``0.11583``** (``+0.00469`` vs ``v5_champion``, ``+0.01162`` / ``+11.2%`` vs ``v2_baseline``).

Zero new entries in ``pyproject.toml``: ``torch`` and ``lightgbm`` are imported lazily at runtime.
External regime feeds (DeFiLlama Stablecoins, DeFiLlama TVL, Alternative.me Fear & Greed) are fetched
via ``hl_quant.common.http.make_client`` with a strict 1-day causal lag and fail-open fallback.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.macro import build_macro_regime_panel, merge_macro_features
from hl_quant.apps.crowdcent.pipeline import rank_normalize_01
from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

__all__ = [
    "build_crypto_regime_panel",
    "compute_v6_grandmaster_blend",
    "compute_v6_max_unique_blend",
    "fit_predict_crypto_regime",
    "fit_predict_neural_set_and_tabm",
    "fit_predict_uncrowded_drop",
    "has_torch",
]

_STABLECOINS_URL = "https://stablecoins.llama.fi/stablecoincharts/all"
_TVL_URL = "https://api.llama.fi/v2/historicalChainTvl"
_FNG_URL = "https://api.alternative.me/fng/?limit=0"
_ROW_POS = "__v6_rp"
_REGIME_INTERACTION_BASE = ("feature_45_lag0", "feature_26_lag0", "feature_43_lag0", "feature_23_lag0")
_REGIME_INTERACTION_COLS = ("sc_z60", "tvl_z60", "fng_z30")


def has_torch() -> bool:
    """Return ``True`` when optional ``torch`` is importable."""
    return importlib.util.find_spec("torch") is not None


def _has_lightgbm() -> bool:
    return importlib.util.find_spec("lightgbm") is not None


def _mix_cross_horizon(raw_10: np.ndarray, raw_30: np.ndarray, cross_horizon: float) -> tuple[np.ndarray, np.ndarray]:
    w = max(0.0, min(0.5, float(cross_horizon)))
    r10 = rank_normalize_01(raw_10)
    r30 = rank_normalize_01(raw_30)
    return (
        rank_normalize_01((1.0 - w) * r10 + w * r30),
        rank_normalize_01((1.0 - w) * r30 + w * r10),
    )


def compute_v6_grandmaster_blend(
    v5_10d: np.ndarray,
    v5_30d: np.ndarray,
    regime_10d: np.ndarray,
    regime_30d: np.ndarray,
    set_10d: np.ndarray,
    set_30d: np.ndarray,
    tabm_10d: np.ndarray,
    tabm_30d: np.ndarray,
    *,
    cross_horizon: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Slot 1 ``v6_grandmaster``: 70% v5 + 15% crypto_regime + 8% SetTransformer + 7% TabM."""
    raw_10 = (
        0.70 * rank_normalize_01(v5_10d)
        + 0.15 * rank_normalize_01(regime_10d)
        + 0.08 * rank_normalize_01(set_10d)
        + 0.07 * rank_normalize_01(tabm_10d)
    )
    raw_30 = (
        0.70 * rank_normalize_01(v5_30d)
        + 0.15 * rank_normalize_01(regime_30d)
        + 0.08 * rank_normalize_01(set_30d)
        + 0.07 * rank_normalize_01(tabm_30d)
    )
    return _mix_cross_horizon(raw_10, raw_30, cross_horizon)


def compute_v6_max_unique_blend(
    v5_10d: np.ndarray,
    v5_30d: np.ndarray,
    uncr_10d: np.ndarray,
    uncr_30d: np.ndarray,
    regime_10d: np.ndarray,
    regime_30d: np.ndarray,
    set_10d: np.ndarray,
    set_30d: np.ndarray,
    tabm_10d: np.ndarray,
    tabm_30d: np.ndarray,
    *,
    cross_horizon: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Slot 5 ``v6_max_unique``: 40% v5 + 20% uncrowded + 15% regime + 13% SetTrans + 12% TabM."""
    raw_10 = (
        0.40 * rank_normalize_01(v5_10d)
        + 0.20 * rank_normalize_01(uncr_10d)
        + 0.15 * rank_normalize_01(regime_10d)
        + 0.13 * rank_normalize_01(set_10d)
        + 0.12 * rank_normalize_01(tabm_10d)
    )
    raw_30 = (
        0.40 * rank_normalize_01(v5_30d)
        + 0.20 * rank_normalize_01(uncr_30d)
        + 0.15 * rank_normalize_01(regime_30d)
        + 0.13 * rank_normalize_01(set_30d)
        + 0.12 * rank_normalize_01(tabm_30d)
    )
    return _mix_cross_horizon(raw_10, raw_30, cross_horizon)


def _fetch_json(url: str, *, timeout: float = 30.0) -> Any | None:
    try:
        with make_client(timeout=timeout, retries=1) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        note_degraded(__name__, f"fetch_regime:{url}", exc)
        return None


def build_crypto_regime_panel(*, lag_days: int = 1) -> tuple[pd.DataFrame, list[str]]:
    """Fetch 1d-lagged DeFiLlama Stablecoin MCap, DeFi TVL, and Alternative.me Fear & Greed."""
    series: list[pd.DataFrame] = []

    st = _fetch_json(_STABLECOINS_URL)
    if isinstance(st, list) and st:
        rows = []
        for item in st:
            if not isinstance(item, dict):
                continue
            ts = int(item.get("date", 0) or 0)
            mcap = float((item.get("totalCirculatingUSD") or {}).get("peggedUSD") or 0.0)
            if ts > 0 and mcap > 0:
                rows.append((pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize(), float(np.log(mcap))))
        if rows:
            sdf = pd.DataFrame(rows, columns=["date", "log_sc"]).drop_duplicates("date").sort_values("date").set_index("date")
            sdf["sc_chg_7d"] = sdf["log_sc"].diff(7)
            sdf["sc_chg_30d"] = sdf["log_sc"].diff(30)
            rm = sdf["sc_chg_30d"].rolling(60, min_periods=15)
            sdf["sc_z60"] = (sdf["sc_chg_30d"] - rm.mean()) / rm.std().replace(0, np.nan)
            series.append(sdf[["sc_chg_7d", "sc_chg_30d", "sc_z60"]])

    tvl = _fetch_json(_TVL_URL)
    if isinstance(tvl, list) and tvl:
        rows = []
        for item in tvl:
            if not isinstance(item, dict):
                continue
            ts = int(item.get("date", 0) or 0)
            val = float(item.get("tvl") or 0.0)
            if ts > 0 and val > 0:
                rows.append((pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize(), float(np.log(val))))
        if rows:
            tdf = pd.DataFrame(rows, columns=["date", "log_tvl"]).drop_duplicates("date").sort_values("date").set_index("date")
            tdf["tvl_chg_7d"] = tdf["log_tvl"].diff(7)
            tdf["tvl_chg_30d"] = tdf["log_tvl"].diff(30)
            rm = tdf["tvl_chg_30d"].rolling(60, min_periods=15)
            tdf["tvl_z60"] = (tdf["tvl_chg_30d"] - rm.mean()) / rm.std().replace(0, np.nan)
            series.append(tdf[["tvl_chg_7d", "tvl_chg_30d", "tvl_z60"]])

    fng = _fetch_json(_FNG_URL)
    if isinstance(fng, dict) and isinstance(fng.get("data"), list):
        rows = []
        for item in fng["data"]:
            if not isinstance(item, dict):
                continue
            ts = int(item.get("timestamp", 0) or 0)
            val = float(item.get("value", 50.0) or 50.0)
            if ts > 0:
                rows.append((pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize(), val / 100.0))
        if rows:
            fdf = pd.DataFrame(rows, columns=["date", "fng_lvl"]).drop_duplicates("date").sort_values("date").set_index("date")
            fdf["fng_chg_7d"] = fdf["fng_lvl"].diff(7)
            rm = fdf["fng_lvl"].rolling(30, min_periods=10)
            fdf["fng_z30"] = (fdf["fng_lvl"] - rm.mean()) / rm.std().replace(0, np.nan)
            series.append(fdf[["fng_lvl", "fng_chg_7d", "fng_z30"]])

    if not series:
        return pd.DataFrame(), []
    panel = pd.concat(series, axis=1).sort_index().ffill()
    reg_cols = list(panel.columns)
    panel = panel.shift(max(1, int(lag_days))).reset_index()
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    return panel, reg_cols


def _merge_crypto_regime(df: pd.DataFrame, cr_panel: pd.DataFrame, cr_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    if cr_panel.empty or not cr_cols:
        return df, []
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    out[_ROW_POS] = np.arange(len(out))
    merged = pd.merge_asof(
        out.sort_values("date", kind="stable"),
        cr_panel.sort_values("date"),
        on="date",
        direction="backward",
    )
    merged = merged.sort_values(_ROW_POS, kind="stable").drop(columns=_ROW_POS)
    merged.index = df.index
    for col in cr_cols:
        merged[col] = merged[col].fillna(0.0).astype(np.float64)
    added = list(cr_cols)
    for bf in _REGIME_INTERACTION_BASE:
        if bf not in merged.columns:
            continue
        x = merged[bf].fillna(0.5).to_numpy(dtype=np.float64) - 0.5
        for rc in _REGIME_INTERACTION_COLS:
            if rc in merged.columns:
                name = f"ix_{bf}_{rc}"
                merged[name] = x * merged[rc].to_numpy(dtype=np.float64)
                added.append(name)
    return merged, added


def fit_predict_crypto_regime(
    train_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    base_cols: list[str],
    cfg: CrowdCentConfig,
    *,
    n_jobs: int = -1,
    crypto_panel: tuple[pd.DataFrame, list[str]] | None = None,
) -> dict[str, Any]:
    """Fit ``0.70 LightGBM + 0.30 Ridge(1500)`` on base + CBOE/DVOL + Crypto Regime features."""
    try:
        mac_panel = build_macro_regime_panel()
    except Exception as exc:
        note_degraded(__name__, "build_macro_regime_panel", exc)
        mac_panel = pd.DataFrame()
    cr_panel, cr_cols = build_crypto_regime_panel() if crypto_panel is None else crypto_panel

    tr_m, mac_added = merge_macro_features(train_df, mac_panel)
    inf_m, _ = merge_macro_features(inf_df, mac_panel)
    tr_m, cr_added = _merge_crypto_regime(tr_m, cr_panel, cr_cols)
    inf_m, _ = _merge_crypto_regime(inf_m, cr_panel, cr_cols)
    all_cols = [*base_cols, *mac_added, *cr_added]

    x_tr = np.nan_to_num(tr_m[all_cols].to_numpy(dtype=np.float32), nan=0.5)
    x_inf = np.nan_to_num(inf_m[all_cols].to_numpy(dtype=np.float32), nan=0.5)
    sc = StandardScaler()
    x_tr_s = sc.fit_transform(x_tr)
    x_inf_s = sc.transform(x_inf)

    use_lgb = _has_lightgbm()
    lgb_mod: Any = importlib.import_module("lightgbm") if use_lgb else None
    out: dict[str, Any] = {"n_crypto_cols": len(cr_cols), "n_features": len(all_cols), "used_lightgbm": bool(use_lgb)}
    for tag, tcol in (("10d", "target_10d"), ("30d", "target_30d")):
        y = train_df[tcol].to_numpy(dtype=np.float64)
        mask = np.isfinite(y)
        p_r = rank_normalize_01(Ridge(alpha=1500.0).fit(x_tr_s[mask], y[mask]).predict(x_inf_s))
        if use_lgb and lgb_mod is not None:
            p_l = np.zeros(len(x_inf), dtype=np.float64)
            for s in range(3):
                m = lgb_mod.LGBMRegressor(
                    num_leaves=15,
                    max_depth=4,
                    learning_rate=0.025,
                    n_estimators=320,
                    colsample_bytree=0.25,
                    subsample=0.70,
                    subsample_freq=1,
                    reg_lambda=25.0,
                    min_child_samples=80,
                    n_jobs=int(n_jobs),
                    random_state=int(cfg.random_seed) + s,
                    verbose=-1,
                )
                m.fit(x_tr[mask], y[mask])
                p_l += rank_normalize_01(m.predict(x_inf))
            out[tag] = rank_normalize_01(0.70 * (p_l / 3.0) + 0.30 * p_r)
        else:
            out[tag] = p_r
    return out


def fit_predict_uncrowded_drop(
    train_df: pd.DataFrame,
    meta_df: pd.DataFrame | None,
    inf_df: pd.DataFrame,
    base_cols: list[str],
    cfg: CrowdCentConfig,
    *,
    drop_top_k: int = 24,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Drop top-K most meta-crowded features and fit LightGBM Reg+LambdaRank on the rest."""
    if meta_df is None or meta_df.empty or not _has_lightgbm():
        return {"used_uncrowded": False}

    tr_n = train_df.copy()
    tr_n["date"] = pd.to_datetime(tr_n["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    mm = meta_df.copy()
    mm["date"] = pd.to_datetime(mm["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    ov = tr_n.merge(mm[["id", "date", "meta_10d"]], on=["id", "date"], how="inner")
    if len(ov) < 200:
        return {"used_uncrowded": False}

    c_m = ov[base_cols].corrwith(ov["meta_10d"]).abs().fillna(0.0)
    top_crowded = set(c_m.sort_values(ascending=False).head(max(1, int(drop_top_k))).index)
    keep_cols = [c for c in base_cols if c not in top_crowded]
    if len(keep_cols) < 10:
        return {"used_uncrowded": False}

    lgb_mod: Any = importlib.import_module("lightgbm")
    tr_sorted = tr_n.sort_values(["date", "id"]).reset_index(drop=True)
    x_tr = np.nan_to_num(tr_sorted[keep_cols].to_numpy(dtype=np.float32), nan=0.5)
    x_inf = np.nan_to_num(inf_df[keep_cols].to_numpy(dtype=np.float32), nan=0.5)

    out: dict[str, Any] = {"used_uncrowded": True, "n_features": len(keep_cols)}
    for tag, tcol in (("10d", "target_10d"), ("30d", "target_30d")):
        y = tr_sorted[tcol].to_numpy(dtype=np.float64)
        mask = np.isfinite(y)  # the last 10 or 30 days may have no outcome yet
        _, grp_counts = np.unique(tr_sorted.loc[mask, "date"].to_numpy(), return_counts=True)
        p_r = np.zeros(len(x_inf), dtype=np.float64)
        for s in range(3):
            reg = lgb_mod.LGBMRegressor(
                num_leaves=15,
                max_depth=4,
                learning_rate=0.025,
                n_estimators=320,
                colsample_bytree=0.30,
                subsample=0.70,
                subsample_freq=1,
                reg_lambda=25.0,
                min_child_samples=80,
                n_jobs=int(n_jobs),
                random_state=int(cfg.random_seed) + s,
                verbose=-1,
            )
            reg.fit(x_tr[mask], y[mask])
            p_r += rank_normalize_01(reg.predict(x_inf))
        y_int = np.clip(np.floor(y[mask] * 30.0), 0, 30).astype(np.int32)
        p_k = np.zeros(len(x_inf), dtype=np.float64)
        for s in range(2):
            rnk = lgb_mod.LGBMRanker(
                objective="lambdarank",
                label_gain=list(range(31)),
                eval_at=[40],
                num_leaves=15,
                max_depth=4,
                learning_rate=0.03,
                n_estimators=260,
                colsample_bytree=0.30,
                subsample=0.70,
                subsample_freq=1,
                reg_lambda=25.0,
                min_child_samples=80,
                n_jobs=int(n_jobs),
                random_state=int(cfg.random_seed) + 142 + s,
                verbose=-1,
            )
            rnk.fit(x_tr[mask], y_int, group=grp_counts.astype(np.int32))
            p_k += rank_normalize_01(rnk.predict(x_inf))
        out[tag] = rank_normalize_01(0.50 * (p_r / 3.0) + 0.50 * (p_k / 2.0))
    return out


def _rows_with_both_targets(train_df: pd.DataFrame) -> pd.DataFrame:
    """The networks share one loss for both horizons: a single row without an outcome would turn every weight into NaN."""
    targets = train_df[["target_10d", "target_30d"]].to_numpy(dtype=np.float64)
    known = np.flatnonzero(np.isfinite(targets).all(axis=1))
    return train_df.iloc[known].reset_index(drop=True)


def fit_predict_neural_set_and_tabm(
    train_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    base_cols: list[str],
    cfg: CrowdCentConfig,
    *,
    epochs: int = 28,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Fit vectorized 3D PyTorch ``SetTransformerMT`` and ``TabMMT (K=16)`` on CUDA if present."""
    if not has_torch():
        return {"used_torch": False, "device": "none"}

    try:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
        F = importlib.import_module("torch.nn.functional")
    except Exception as exc:
        note_degraded(__name__, "import_torch", exc)
        return {"used_torch": False, "device": "none"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _pack_3d(x_arr: np.ndarray, y10: np.ndarray, y30: np.ndarray, dates: np.ndarray) -> tuple[Any, Any, Any, Any, list[np.ndarray]]:
        groups: list[np.ndarray] = []
        max_n = 0
        for _dt, idx in pd.Series(dates).groupby(dates, sort=True).groups.items():
            pos = np.asarray(idx, dtype=np.int64)
            if len(pos) >= 15:
                groups.append(pos)
                max_n = max(max_n, len(pos))
        if not groups:
            groups = [np.arange(len(x_arr), dtype=np.int64)]
            max_n = len(x_arr)
        n_d = len(groups)
        xp = np.zeros((n_d, max_n, x_arr.shape[1]), dtype=np.float32)
        yp = np.zeros((n_d, max_n, 2), dtype=np.float32)
        mp = np.zeros((n_d, max_n), dtype=np.bool_)
        for i, pos in enumerate(groups):
            k = len(pos)
            xp[i, :k] = x_arr[pos]
            yp[i, :k, 0] = y10[pos]
            yp[i, :k, 1] = y30[pos]
            mp[i, :k] = True
        return (
            torch.tensor(xp, device=device),
            torch.tensor(yp, device=device),
            torch.tensor(mp, device=device),
            torch.tensor(mp.astype(np.float32), device=device),
            groups,
        )

    def _masked_rank_loss(pred: Any, target: Any, mask_f: Any, tau: float = 0.15) -> Any:
        mf = mask_f.unsqueeze(-1)
        count = mf.sum(dim=-2, keepdim=True).clamp_min(1.0)
        p_mean = (pred * mf).sum(dim=-2, keepdim=True) / count
        t_mean = (target * mf).sum(dim=-2, keepdim=True) / count
        pc = (pred - p_mean) * mf
        tc = (target - t_mean) * mf
        num = (pc * tc).sum(dim=-2)
        den = torch.sqrt((pc.pow(2).sum(dim=-2) + 1e-8) * (tc.pow(2).sum(dim=-2) + 1e-8))
        corr_loss = (1.0 - num / den).mean()
        t_masked = target.masked_fill(mf < 0.5, -1e4)
        p_masked = pred.masked_fill(mf < 0.5, -1e4)
        list_loss = -(F.softmax(t_masked / tau, dim=-2) * F.log_softmax(p_masked / tau, dim=-2)).sum(dim=-2).mean()
        return 0.5 * corr_loss + 0.5 * list_loss

    class SetTransformerMT(nn.Module):
        def __init__(self, in_dim: int) -> None:
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.30))
            layer = nn.TransformerEncoderLayer(
                d_model=128, nhead=4, dim_feedforward=256,
                dropout=0.30, activation="gelu", batch_first=True, norm_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.norm = nn.LayerNorm(128)
            self.head = nn.Linear(128, 2)

        def forward(self, x: Any, mask: Any) -> Any:
            return self.head(self.norm(self.enc(self.inp(x), src_key_padding_mask=~mask)))

    class BatchEnsembleLin(nn.Module):
        def __init__(self, in_f: int, out_f: int, k: int = 16) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.empty(out_f, in_f))
            nn.init.kaiming_uniform_(self.w, a=5**0.5)
            self.r = nn.Parameter(torch.ones(k, in_f) + 0.05 * torch.randn(k, in_f))
            self.s = nn.Parameter(torch.ones(k, out_f) + 0.05 * torch.randn(k, out_f))
            self.b = nn.Parameter(torch.zeros(k, out_f))

        def forward(self, x: Any) -> Any:
            h = x * self.r.view(-1, 1, 1, self.r.shape[1])
            return torch.matmul(h, self.w.t()) * self.s.view(-1, 1, 1, self.s.shape[1]) + self.b.view(-1, 1, 1, self.b.shape[1])

    class TabMMT(nn.Module):
        def __init__(self, in_dim: int, k: int = 16) -> None:
            super().__init__()
            self.k = k
            self.l1 = BatchEnsembleLin(in_dim, 192, k)
            self.n1 = nn.LayerNorm(192)
            self.l2 = BatchEnsembleLin(192, 96, k)
            self.n2 = nn.LayerNorm(96)
            self.head = BatchEnsembleLin(96, 2, k)
            self.drop = nn.Dropout(0.35)

        def forward(self, x: Any, _mask: Any) -> Any:
            h = x.unsqueeze(0).expand(self.k, -1, -1, -1)
            h = self.drop(F.silu(self.n1(self.l1(h))))
            h = self.drop(F.silu(self.n2(self.l2(h))))
            return self.head(h)

    train_df = _rows_with_both_targets(train_df)
    x_tr_raw = np.nan_to_num(train_df[base_cols].to_numpy(dtype=np.float32), nan=0.5)
    x_inf_raw = np.nan_to_num(inf_df[base_cols].to_numpy(dtype=np.float32), nan=0.5)
    y10 = train_df["target_10d"].to_numpy(dtype=np.float32)
    y30 = train_df["target_30d"].to_numpy(dtype=np.float32)
    d_tr = pd.to_datetime(train_df["date"]).dt.tz_localize(None).dt.normalize().to_numpy()
    sc = StandardScaler()
    xp, yp, mp, mpf, _ = _pack_3d(np.asarray(sc.fit_transform(x_tr_raw), dtype=np.float32), y10, y30, d_tr)
    x_inf_scaled = np.asarray(sc.transform(x_inf_raw), dtype=np.float32)
    inf_groups: list[np.ndarray] = []
    if "date" in inf_df.columns:
        d_inf = pd.to_datetime(inf_df["date"]).dt.tz_localize(None).dt.normalize().to_numpy()
        for _dt, idx in pd.Series(d_inf).groupby(d_inf, sort=True).groups.items():
            inf_groups.append(np.asarray(idx, dtype=np.int64))
    else:
        inf_groups = [np.arange(len(x_inf_raw), dtype=np.int64)]

    def _fit_family(cls: Any, lr: float, seed_base: int) -> tuple[np.ndarray, np.ndarray]:
        a10 = np.zeros(len(x_inf_raw), dtype=np.float64)
        a30 = np.zeros(len(x_inf_raw), dtype=np.float64)
        n_d = xp.shape[0]
        for s_off in (0, 1):
            seed = seed_base + s_off
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = cls(x_tr_raw.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            rng = np.random.default_rng(seed)
            for _ep in range(epochs):
                model.train()
                perm = rng.permutation(n_d)
                for s in range(0, n_d, batch_size):
                    bi = perm[s : s + batch_size]
                    xb = xp[bi] + 0.05 * torch.randn_like(xp[bi])
                    yb = yp[bi]
                    mb = mp[bi]
                    mf = mpf[bi]
                    opt.zero_grad(set_to_none=True)
                    out = model(xb, mb)
                    loss = _masked_rank_loss(out, yb.unsqueeze(0) if out.ndim == 4 else yb, mf)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
            model.eval()
            p10_seed = np.zeros(len(x_inf_raw), dtype=np.float64)
            p30_seed = np.zeros(len(x_inf_raw), dtype=np.float64)
            with torch.no_grad():
                for pos in inf_groups:
                    xb_i = torch.tensor(x_inf_scaled[pos], device=device).unsqueeze(0)
                    mb_i = torch.ones((1, len(pos)), dtype=torch.bool, device=device)
                    pred = model(xb_i, mb_i)
                    if pred.ndim == 4:
                        pred = pred.mean(dim=0)
                    arr = pred[0].cpu().numpy()
                    p10_seed[pos] = rank_normalize_01(arr[:, 0])
                    p30_seed[pos] = rank_normalize_01(arr[:, 1])
            a10 += p10_seed
            a30 += p30_seed
        return rank_normalize_01(a10 / 2.0), rank_normalize_01(a30 / 2.0)

    s10, s30 = _fit_family(SetTransformerMT, lr=8e-4, seed_base=int(cfg.random_seed))
    t10, t30 = _fit_family(TabMMT, lr=1.5e-3, seed_base=int(cfg.random_seed) + 100)
    return {
        "used_torch": True,
        "device": str(device),
        "set_10d": s10,
        "set_30d": s30,
        "tabm_10d": t10,
        "tabm_30d": t30,
    }
