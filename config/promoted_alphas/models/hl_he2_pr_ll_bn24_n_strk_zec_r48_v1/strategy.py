import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Helium Wave-2 Pair (STRK/ZEC, ll_btc_ntl_24, sign=-1, rebal=48h, beta336+BTC zero-sum)."""
    C = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    coin_a = str(config.get("coin_a", "STRK"))
    coin_b = str(config.get("coin_b", "ZEC"))
    if coin_a not in C.columns or coin_b not in C.columns or len(C) == 0:
        return out

    sign_dir = float(config.get("sign", -1))
    rebal_h = max(1, int(config.get("rebal_h", 48)))
    sm_h = int(config.get("smooth_h", 12))
    z_win_h = int(config.get("z_window_h", 336))
    beta_h = int(config.get("beta_h", 336))
    max_w = float(config.get("max_coin_w", 0.24))
    gross_raw = float(config.get("target_gross_raw", 0.48))

    idx_vals = np.asarray(C.index, dtype=np.int64)
    bar_h = max(1, int(round(float(np.median(np.diff(idx_vals))) / 3_600_000.0))) if len(idx_vals) >= 2 else 1
    def wb(h):
        return max(1, int(round(h / bar_h)))
    def mp(h, frac=0.35, lo=4):
        return max(lo, int(round(wb(h) * frac)))

    ntl_z = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    lret = np.log(C).diff().clip(-0.4, 0.4)
    ra, rb = lret[coin_a], lret[coin_b]
    beta = (ra.rolling(wb(beta_h), min_periods=wb(96)).cov(rb) / rb.rolling(wb(beta_h), min_periods=wb(96)).var().clip(lower=1e-12)).clip(0.3, 2.5).shift(1).fillna(1.0)
    ntl = ntl_z.where(ntl_z > 0.0)
    sh = np.log((ntl["BTC"].rolling(wb(24), min_periods=mp(24, 0.5, 2)).mean().clip(lower=0.0) + 1.0) / (ntl["BTC"].rolling(wb(336), min_periods=mp(336, 0.3, 12)).mean().clip(lower=0.0) + 1.0))
    mu = sh.rolling(wb(336), min_periods=mp(336, 0.3, 12)).mean()
    sd_l = sh.rolling(wb(336), min_periods=mp(336, 0.3, 12)).std().clip(lower=1e-6)
    shock = ((sh - mu) / sd_l).clip(-4.0, 4.0).shift(wb(24))
    rl = lret["BTC"]
    vl = rl.rolling(wb(336), min_periods=wb(96)).var().clip(lower=1e-12)
    ba = pd.Series(1.0, index=C.index) if coin_a == "BTC" else (lret[coin_a].rolling(wb(336), min_periods=wb(96)).cov(rl) / vl).clip(-0.5, 3.0).shift(1).fillna(1.0)
    bb = pd.Series(1.0, index=C.index) if coin_b == "BTC" else (lret[coin_b].rolling(wb(336), min_periods=wb(96)).cov(rl) / vl).clip(-0.5, 3.0).shift(1).fillna(1.0)
    spread = shock * (ba - bb)
    sm = spread.rolling(wb(sm_h), min_periods=max(1, wb(sm_h) // 2)).mean() if sm_h > 0 else spread
    sd_z = spread.rolling(wb(z_win_h), min_periods=wb(96)).std().clip(lower=1e-8)
    z = (sm / sd_z).clip(-4.0, 4.0)
    pos = (np.sign(z) * sign_dir).where(np.isfinite(z) & (z.abs() > 1e-9), 0.0)
    epoch_h = (idx_vals // 3_600_000) if (len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000) else np.arange(len(C), dtype=np.int64)
    step_mask = pd.Series((epoch_h % rebal_h) == 0, index=C.index)
    pos_s = pos.where(step_mask).ffill().fillna(0.0)
    beta_s = beta.where(step_mask).ffill().fillna(1.0)
    valid_pair = view.hl_notional[coin_a].notna() & view.hl_notional[coin_b].notna() & (C[coin_a] > 0.0) & (C[coin_b] > 0.0)
    if bar_h == 1:
        valid_pair = valid_pair & (ntl_z[coin_a] > 0.0) & (ntl_z[coin_b] > 0.0)
    pos_s = pos_s.where(valid_pair, 0.0)
    if coin_a == "BTC" or coin_b == "BTC" or "BTC" not in C.columns:
        out[coin_a] = max_w * pos_s
        out[coin_b] = -max_w * pos_s
    else:
        wa0 = pos_s / (1.0 + beta_s)
        wb0 = -pos_s * beta_s / (1.0 + beta_s)
        wc0 = -(wa0 + wb0)
        g = (wa0.abs() + wb0.abs() + wc0.abs()).replace(0.0, np.nan)
        out[coin_a] = (gross_raw * wa0 / g).fillna(0.0)
        out[coin_b] = (gross_raw * wb0 / g).fillna(0.0)
        out["BTC"] = (gross_raw * wc0 / g).fillna(0.0)
    return out.fillna(0.0)
