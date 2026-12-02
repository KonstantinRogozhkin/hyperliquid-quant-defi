"""Zero-Beta Statistical Arbitrage Paper Engine (HyperCore Pairs Mean-Reversion).

Orthogonal alpha sleeve (modeled on Neutral Trade's Stat-Arb / Hachiko vaults):
trades cointegrated HyperCore perp pairs using 60-bar log-price ratio rolling z-score,
completely independent of perp funding rates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection, update_position_excursion

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 3_600_000
DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("ETH", "BTC"),
    ("SOL", "SUI"),
    ("AVAX", "LINK"),
    ("HYPE", "SOL"),
    ("DOGE", "WIF"),
    ("ARB", "OP"),
    ("AAVE", "UNI"),
    ("TAO", "RENDER"),
    ("SUI", "SEI"),
)


@dataclass(frozen=True, slots=True)
class StatArbPaperConfig:
    starting_capital_usd: float = 100_000.0
    slot_notional_usd: float = 10_000.0
    slot_equity_frac: float = 0.0  # > 0 sizes each leg notional as cur_eq * slot_equity_frac
    per_leg_leverage: float = 2.0
    max_slots: int = 4
    lookback_bars: int = 60
    entry_z: float = 2.0
    max_entry_z: float = 0.0  # Optional upper z-score cap (0 disables) to skip runaway trends near stop_z
    exit_z: float = 0.5
    stop_z: float = 3.5
    stop_cooldown_hours: float = 0.0  # > 0 blocks re-entering a pair for N hours after a stop_z exit
    min_half_life_hours: float = 0.0  # > 0 requires OU AR(1) half-life >= min hours
    max_half_life_hours: float = 0.0  # > 0 requires mean-reverting slope (beta < 0) and half-life <= max hours
    use_beta_neutral_sizing: bool = False  # Kalman hedge ratio beta in [0.5, 2.0] for spread & leg sizing
    enable_stationarity_filter: bool = False  # Require (adf_tstat <= max_adf_tstat or hurst <= max_hurst)
    max_adf_tstat: float = -2.86
    max_hurst: float = 0.45
    accrue_funding: bool = True  # Accrue hourly HL perp funding on both pair legs when quotes are available
    max_funding_drag_share: float = 0.0  # > 0 skips entries if negative net funding over half-life eats > share of expected edge
    max_adverse_funding_apr_pct: float = 0.0  # > 0 skips entries if annualized net funding drag > N% APR
    time_stop_half_life_mult: float = 0.0  # > 0 exits when hours_held > mult * entry_half_life_hours
    max_hold_hours: float = 168.0
    one_way_cost_bps: float = 4.0
    min_cash_buffer_share: float = 0.20
    max_tick_nav_jump_pct: float = 6.0
    blacklisted_pairs: tuple[str, ...] = ()
    max_loss_bps: float = 0.0
    min_take_profit_roe_bps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


def _load_or_init_state(state_path: Path, cfg: StatArbPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("starting_capital_usd", cfg.starting_capital_usd)
        st.setdefault("equity_usd", cfg.starting_capital_usd)
        st.setdefault("free_cash_usd", cfg.starting_capital_usd)
        st.setdefault("positions", {})
        st.setdefault("pair_cooldowns_ms", {})
        st.setdefault("cum_pair_pnl_usd", 0.0)
        st.setdefault("cum_funding_usd", 0.0)
        st.setdefault("cum_costs_usd", 0.0)
        st.setdefault("closed_pairs_count", 0)
        st.setdefault("payback_achieved_count", 0)
        st.setdefault("nav_guard_triggers", 0)
        st.setdefault("last_tick_ms", 0)
        st.setdefault("gate_rejections", {})
        st.setdefault("recent_gate_rejections", [])
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "free_cash_usd": cfg.starting_capital_usd,
        "positions": {},
        "pair_cooldowns_ms": {},
        "cum_pair_pnl_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_costs_usd": 0.0,
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "last_tick_ms": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _fetch_hourly_closes_by_ts(
    client: httpx.Client,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
) -> dict[str, dict[int, float]]:
    """Fetch closed hourly bars keyed by open timestamp ``t`` (excluding the incomplete current hour)."""
    current_hour_ms = (now_ms // 3_600_000) * 3_600_000
    start_ms = current_hour_ms - (lookback_bars + 8) * 3_600_000
    out: dict[str, dict[int, float]] = {}
    for coin in sorted(coins):
        try:
            resp = client.post(
                info_url,
                json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
            )
            if resp.status_code != 200 or not isinstance(resp.json(), list):
                continue
            by_ts: dict[int, float] = {}
            for b in resp.json():
                if not isinstance(b, dict):
                    continue
                t_val = int(_f(b.get("t"), -1.0))
                c_val = _f(b.get("c"))
                if 0 <= t_val < current_hour_ms and c_val > 0.0:
                    by_ts[t_val] = c_val
            if by_ts:
                sorted_ts = sorted(by_ts.keys())[-lookback_bars:]
                out[coin] = {t: by_ts[t] for t in sorted_ts}
        except Exception:
            continue
    return out


def _fetch_hourly_closes(
    client: httpx.Client,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[float]]:
    by_ts = _fetch_hourly_closes_by_ts(
        client, coins, lookback_bars=lookback_bars, now_ms=now_ms, info_url=info_url
    )
    return {coin: [ts_map[t] for t in sorted(ts_map.keys())] for coin, ts_map in by_ts.items()}


def compute_kalman_hedge_ratio(
    series_a: list[float] | np.ndarray,
    series_b: list[float] | np.ndarray,
    *,
    lookback: int = 60,
    process_noise: float = 1e-4,
    obs_noise: float = 1e-3,
    min_beta: float = 0.5,
    max_beta: float = 2.0,
) -> float:
    """Estimate rolling OLS + 2D Kalman filter hedge ratio ``beta`` in ``log(A) ~ alpha + beta * log(B)``."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return 1.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)) or np.any(a <= 0.0) or np.any(b <= 0.0):
        return 1.0
    la = np.log(a)
    lb = np.log(b)

    w0 = min(20, max(10, n // 2))
    lb0 = lb[:w0]
    la0 = la[:w0]
    lb_dev = lb0 - float(np.mean(lb0))
    denom = float(np.dot(lb_dev, lb_dev))
    beta0 = float(np.dot(lb_dev, la0 - float(np.mean(la0))) / denom) if denom > 1e-12 else 1.0
    if not math.isfinite(beta0):
        beta0 = 1.0
    beta0 = max(min_beta, min(max_beta, beta0))
    alpha0 = float(np.mean(la0)) - beta0 * float(np.mean(lb0))

    theta = np.array([alpha0, beta0], dtype=float)
    cov_p = np.eye(2, dtype=float) * 1e-2
    q_mat = np.diag([process_noise, process_noise])
    eye2 = np.eye(2, dtype=float)

    for t in range(w0, n):
        h_vec = np.array([1.0, lb[t]], dtype=float)
        p_pred = cov_p + q_mat
        err = float(la[t] - (theta[0] + theta[1] * lb[t]))
        s_val = float(h_vec @ p_pred @ h_vec) + obs_noise
        if s_val <= 1e-15 or not math.isfinite(s_val):
            continue
        kalman_g = (p_pred @ h_vec) / s_val
        theta = theta + kalman_g * err
        cov_p = (eye2 - np.outer(kalman_g, h_vec)) @ p_pred

    beta = float(theta[1])
    if not math.isfinite(beta):
        return 1.0
    return round(max(min_beta, min(max_beta, beta)), 6)


def compute_adf_tstat(spread: list[float] | np.ndarray) -> float | None:
    """Compute pure-NumPy Augmented Dickey-Fuller t-statistic (with intercept, 1 lag) on ``spread``."""
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 15:
        return None
    dy = np.diff(arr)
    y_lag = arr[:-1]
    if len(arr) >= 20:
        dep = dy[1:]
        x_mat = np.column_stack([np.ones(len(dep)), y_lag[1:], dy[:-1]])
    else:
        dep = dy
        x_mat = np.column_stack([np.ones(len(dep)), y_lag])
    if len(dep) <= x_mat.shape[1] + 1:
        return None
    try:
        coeff, _, _, _ = np.linalg.lstsq(x_mat, dep, rcond=None)
        resid = dep - x_mat @ coeff
        dof = max(len(dep) - x_mat.shape[1], 1)
        s2 = float(np.dot(resid, resid)) / float(dof)
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        se_gamma = math.sqrt(max(s2 * float(xtx_inv[1, 1]), 1e-18))
        t_stat = float(coeff[1]) / se_gamma
        return t_stat if math.isfinite(t_stat) else None
    except Exception:
        return None


def compute_hurst_exponent(spread: list[float] | np.ndarray, *, max_lag: int = 16) -> float | None:
    """Compute pure-NumPy lagged-volatility Hurst exponent ``H`` on ``spread`` (< 0.5 implies mean reversion)."""
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 20:
        return None
    hi = min(max_lag, n // 2)
    if hi < 4:
        return None
    lags = list(range(2, hi + 1))
    taus: list[float] = []
    valid_lags: list[int] = []
    for lag in lags:
        diffs = arr[lag:] - arr[:-lag]
        sd = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0
        if sd > 1e-12 and math.isfinite(sd):
            taus.append(sd)
            valid_lags.append(lag)
    if len(valid_lags) < 3:
        return 0.0
    try:
        slope = float(np.polyfit(np.log(valid_lags), np.log(taus), 1)[0])
        if not math.isfinite(slope):
            return None
        return max(0.0, min(1.0, slope))
    except Exception:
        return None


def compute_pair_zscore(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> tuple[float | None, float, float]:
    """Compute rolling spread z-score ``(log(A) - beta * log(B) - mean) / std`` across aligned trailing bars."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None, 0.0, 0.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None, 0.0, 0.0
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    mu = float(np.mean(ratio[:-1]))
    sd = float(np.std(ratio[:-1], ddof=1))
    if sd <= 1e-8 or not math.isfinite(sd):
        return None, mu, 0.0
    z = float((ratio[-1] - mu) / sd)
    return (z if math.isfinite(z) else None), mu, sd


def compute_pair_half_life_hours(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> float | None:
    """Estimate discrete OU AR(1) mean-reversion half-life in hours; returns None if trending (beta >= 0)."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    hist = ratio[:-1] if len(ratio) > 20 else ratio
    y_lag = hist[:-1] - float(np.mean(hist[:-1]))
    dy = np.diff(hist)
    denom = float(np.dot(y_lag, y_lag))
    if denom <= 1e-12:
        return None
    beta = float(np.dot(y_lag, dy) / denom)
    if not math.isfinite(beta) or beta >= -1e-6:
        return None
    phi = 1.0 + beta
    if phi <= 1e-6:
        return 1.0
    hl_h = -math.log(2.0) / math.log(phi)
    return hl_h if (math.isfinite(hl_h) and hl_h > 0.0) else None


def run_stat_arb_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: StatArbPaperConfig = StatArbPaperConfig(),
    now_ms: int | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    candle_closes: dict[str, list[float]] | None = None,
    live_marks: dict[str, float] | None = None,
    funding_rates_h: dict[str, float] | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, Any]:
    """Run one idempotent hourly tick of the HyperCore Stat-Arb Pairs Paper sleeve."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"
    snap_path = state_dir / "snapshot.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = int(state.get("last_tick_ms", 0) or 0)
    last_clamped_ms = int(state.get("last_clamped_ms", 0) or 0)
    if prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms // 3_600_000) == (prev_ms // 3_600_000) or (ts_ms - prev_ms) < 60_000):
        return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}
    if bool(state.get("nav_guard_pending_ms")) and last_clamped_ms > 0 and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000):
        return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}

    need_coins = {c for a, b in pairs for c in (a, b)}
    own_client = client is None and (candle_closes is None or live_marks is None)
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    closes_by_ts: dict[str, dict[int, float]] | None = None
    try:
        if candle_closes is None:
            assert http_client is not None
            closes_by_ts = _fetch_hourly_closes_by_ts(
                http_client, need_coins, lookback_bars=cfg.lookback_bars, now_ms=ts_ms, info_url=info_url
            )
            closes_map = {
                coin: [ts_map[t] for t in sorted(ts_map.keys())] for coin, ts_map in closes_by_ts.items()
            }
        else:
            closes_map = {str(k): list(v) for k, v in candle_closes.items()}

        rates_h: dict[str, float] = {str(k): float(v) for k, v in (funding_rates_h or {}).items()}
        if live_marks is None:
            assert http_client is not None
            hl_q = cds.fetch_hyperliquid_quotes(http_client, info_url=info_url)
            marks = {c: q.mark_px for c, q in hl_q.items() if q.mark_px > 0.0}
            if funding_rates_h is None:
                rates_h = {c: float(q.funding_rate_h) for c, q in hl_q.items()}
        else:
            marks = {str(k): float(v) for k, v in live_marks.items() if float(v) > 0.0}
    finally:
        if own_client and http_client is not None:
            http_client.close()

    for c, vals in closes_map.items():
        if c not in marks and vals:
            marks[c] = float(vals[-1])

    # Build z-score & OU half-life signals for all pairs
    signals: list[dict[str, Any]] = []
    sig_by_pair: dict[str, dict[str, Any]] = {}
    for a, b in pairs:
        if closes_by_ts is not None:
            ts_a = closes_by_ts.get(a) or {}
            ts_b = closes_by_ts.get(b) or {}
            common_ts = sorted(ts_a.keys() & ts_b.keys())
            if a in marks and b in marks and marks[a] > 0.0 and marks[b] > 0.0:
                hist_ts = common_ts[-(max(1, cfg.lookback_bars - 1)):]
                sa = [ts_a[t] for t in hist_ts] + [marks[a]]
                sb = [ts_b[t] for t in hist_ts] + [marks[b]]
            else:
                hist_ts = common_ts[-cfg.lookback_bars:]
                sa = [ts_a[t] for t in hist_ts]
                sb = [ts_b[t] for t in hist_ts]
        else:
            sa = list(closes_map.get(a) or [])
            sb = list(closes_map.get(b) or [])
            if a in marks and sa:
                sa = sa[:-1] + [marks[a]]
            if b in marks and sb:
                sb = sb[:-1] + [marks[b]]
        hedge_beta = (
            compute_kalman_hedge_ratio(sa, sb, lookback=cfg.lookback_bars)
            if cfg.use_beta_neutral_sizing
            else 1.0
        )
        z, mu, sd = compute_pair_zscore(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
        hl_h = compute_pair_half_life_hours(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
        n_sp = min(len(sa), len(sb), cfg.lookback_bars)
        adf_tstat: float | None = None
        hurst_val: float | None = None
        if n_sp >= 20:
            arr_a = np.asarray(sa[-n_sp:], dtype=float)
            arr_b = np.asarray(sb[-n_sp:], dtype=float)
            if np.all(arr_a > 0.0) and np.all(arr_b > 0.0):
                spread_arr = np.log(arr_a) - hedge_beta * np.log(arr_b)
                adf_tstat = compute_adf_tstat(spread_arr)
                hurst_val = compute_hurst_exponent(spread_arr)
        pair_id = f"{a}/{b}"
        row = {
            "pair": pair_id,
            "coin_a": a,
            "coin_b": b,
            "px_a": marks.get(a, 0.0),
            "px_b": marks.get(b, 0.0),
            "zscore": round(z, 3) if z is not None else None,
            "half_life_hours": round(hl_h, 2) if hl_h is not None else None,
            "hedge_beta": round(hedge_beta, 4),
            "adf_tstat": round(adf_tstat, 3) if adf_tstat is not None else None,
            "hurst": round(hurst_val, 3) if hurst_val is not None else None,
            "mean_log_ratio": round(mu, 6),
            "std_log_ratio": round(sd, 6),
        }
        signals.append(row)
        sig_by_pair[pair_id] = row

    prev_equity = float(state.get("equity_usd", cfg.starting_capital_usd))
    free_cash = float(state.get("free_cash_usd", prev_equity))
    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    pair_cooldowns_ms: dict[str, int] = {
        str(k): int(v) for k, v in (state.get("pair_cooldowns_ms") or {}).items() if v
    }
    positions_backup = {k: dict(v) for k, v in positions.items()}
    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    # 1. MTM open positions & accrue directional funding
    tick_mtm_usd = 0.0
    tick_funding_usd = 0.0
    tick_costs_usd = 0.0
    trade_rows: list[dict[str, Any]] = []
    for pair_id, pos in positions.items():
        ca = str(pos.get("coin_a") or "")
        cb_coin = str(pos.get("coin_b") or "")
        px_a = marks.get(ca, 0.0)
        px_b = marks.get(cb_coin, 0.0)
        if px_a <= 0.0 or px_b <= 0.0:
            continue
        p0_a = _f(pos.get("last_px_a"), px_a)
        p0_b = _f(pos.get("last_px_b"), px_b)
        sign_a = _f(pos.get("sign_a"), 1.0)  # +1 = Long A / Short B; -1 = Short A / Long B
        ntl_a = _f(pos.get("notional_a_usd"), cfg.slot_notional_usd)
        ntl_b = _f(pos.get("notional_b_usd"), cfg.slot_notional_usd)
        pnl_a = sign_a * ntl_a * ((px_a - p0_a) / p0_a) if p0_a > 0 else 0.0
        pnl_b = (-sign_a) * ntl_b * ((px_b - p0_b) / p0_b) if p0_b > 0 else 0.0
        p_start = int(pos.get("last_accrual_ms") or prev_ms)
        pos_dt_h = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
        fund_pnl = 0.0
        if cfg.accrue_funding and rates_h and pos_dt_h > 0.0:
            fund_a = (-sign_a) * ntl_a * float(rates_h.get(ca, 0.0)) * pos_dt_h
            fund_b = sign_a * ntl_b * float(rates_h.get(cb_coin, 0.0)) * pos_dt_h
            fund_pnl = fund_a + fund_b
        pair_pnl = pnl_a + pnl_b + fund_pnl
        pos["last_accrual_ms"] = ts_ms
        pos["last_px_a"] = px_a
        pos["last_px_b"] = px_b
        pos["notional_a_usd"] = round(max(1.0, ntl_a * (px_a / p0_a)) if p0_a > 0 else ntl_a, 4)
        pos["notional_b_usd"] = round(max(1.0, ntl_b * (px_b / p0_b)) if p0_b > 0 else ntl_b, 4)
        # Preserve signed cross-margin equity contribution so negative pair MTM is never floored to 0.
        pos["margin_locked_usd"] = round(_f(pos.get("margin_locked_usd")) + pair_pnl, 4)
        pos["hours_held"] = round(_f(pos.get("hours_held")) + pos_dt_h, 2)
        pos["cum_funding_usd"] = round(_f(pos.get("cum_funding_usd")) + fund_pnl, 4)
        pos["cum_pair_pnl_usd"] = round(_f(pos.get("cum_pair_pnl_usd")) + pair_pnl, 4)
        pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - _f(pos.get("cum_cost_usd")), 4)
        update_position_excursion(pos, notional_usd=0.5 * (pos["notional_a_usd"] + pos["notional_b_usd"]), pnl_usd=pos["net_pnl_usd"])
        tick_mtm_usd += pair_pnl
        tick_funding_usd += fund_pnl

    # 2. NAV Sanity Guard
    raw_ret_pct = (tick_mtm_usd / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = state.get("nav_guard_pending_ms")
    nav_guard_pending: int | None = int(pending_raw) if pending_raw else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    nav_guard_pending_ret: float | None = float(pending_ret_raw) if pending_ret_raw is not None else None
    nav_guard_triggered = False
    nav_guard_reason = ""
    jump_exceeded = prev_equity > 0 and cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = nav_guard_pending_ret is None or (
            (raw_ret_pct * nav_guard_pending_ret) > 0.0
            and abs(raw_ret_pct - nav_guard_pending_ret)
            <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
        )
        if confirmed:
            nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted; accepted"
            jump_exceeded = False
            nav_guard_pending = None
            nav_guard_pending_ret = None
        else:
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 6)
    elif not jump_exceeded:
        nav_guard_pending = None
        nav_guard_pending_ret = None
    if jump_exceeded:
        if nav_guard_pending is None:
            nav_guard_pending = ts_ms
        if nav_guard_pending_ret is None:
            nav_guard_pending_ret = round(raw_ret_pct, 6)
        nav_guard_triggered = True
        nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded +/-{cfg.max_tick_nav_jump_pct:.1f}% guard"
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1
        positions = positions_backup
        tick_mtm_usd = 0.0
        tick_funding_usd = 0.0

    # 3. Exits (cross-margin liquidation, mean reversion, stop-z, max hold)
    closed_this_tick: set[str] = set()
    if not nav_guard_triggered:
        post_mtm_eq = free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values())
        net_coin_notional: dict[str, float] = {}
        for p in positions.values():
            ca_n = str(p.get("coin_a") or "").strip()
            cb_n = str(p.get("coin_b") or "").strip()
            sgn_a = 1.0 if _f(p.get("sign_a"), 1.0) >= 0.0 else -1.0
            if ca_n:
                net_coin_notional[ca_n] = net_coin_notional.get(ca_n, 0.0) + sgn_a * _f(p.get("notional_a_usd"))
            if cb_n:
                net_coin_notional[cb_n] = net_coin_notional.get(cb_n, 0.0) - sgn_a * _f(p.get("notional_b_usd"))
        post_mtm_net_gross = sum(abs(v) for v in net_coin_notional.values())
        acct_liquidated = bool(positions) and post_mtm_net_gross > 0.0 and post_mtm_eq <= 0.025 * post_mtm_net_gross
        for pair_id in list(positions.keys()):
            pos = positions[pair_id]
            sig = sig_by_pair.get(pair_id) or {}
            z = sig.get("zscore")
            sign_a = _f(pos.get("sign_a"), 1.0)
            exit_reason = ""
            entry_hl = _f(pos.get("entry_half_life_hours"))
            hours_held = _f(pos.get("hours_held"))
            avg_leg_ntl = max(0.5 * (_f(pos.get("notional_a_usd")) + _f(pos.get("notional_b_usd"))), 1.0)
            net_pnl_bps = (_f(pos.get("net_pnl_usd")) / avg_leg_ntl) * 1e4
            gross_pnl_bps = (_f(pos.get("cum_pair_pnl_usd")) / avg_leg_ntl) * 1e4
            if acct_liquidated:
                exit_reason = "cross_margin_liquidation"
            elif hours_held >= cfg.max_hold_hours:
                exit_reason = "max_hold"
            elif cfg.max_loss_bps > 0.0 and net_pnl_bps <= -cfg.max_loss_bps:
                exit_reason = f"stop_loss_bps({net_pnl_bps:+.1f}bps)"
            elif cfg.time_stop_half_life_mult > 0.0 and entry_hl > 0.0 and hours_held > cfg.time_stop_half_life_mult * entry_hl:
                exit_reason = f"time_stop({hours_held:.1f}h>{cfg.time_stop_half_life_mult:.1f}x{entry_hl:.1f}h)"
            elif z is not None:
                if abs(float(z)) >= cfg.stop_z:
                    exit_reason = f"stop_z({z:+.2f})"
                elif (sign_a > 0 and float(z) >= -cfg.exit_z) or (sign_a < 0 and float(z) <= cfg.exit_z):
                    if cfg.min_take_profit_roe_bps <= 0.0 or gross_pnl_bps >= cfg.min_take_profit_roe_bps or abs(float(z)) <= 0.1:
                        exit_reason = f"mean_reverted({z:+.2f})"
            if exit_reason:
                leg_ntl = 0.5 * (_f(pos.get("notional_a_usd")) + _f(pos.get("notional_b_usd")))
                exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
                tick_costs_usd += exit_cost
                released = _f(pos.get("margin_locked_usd")) - exit_cost
                free_cash = round(free_cash + released, 4)
                tot_cost = _f(pos.get("cum_cost_usd")) + exit_cost
                gross_pnl = _f(pos.get("cum_pair_pnl_usd"))
                paid_back = gross_pnl >= tot_cost
                state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
                if paid_back:
                    state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "CLOSE",
                        "pair": pair_id,
                        "notional_usd": round(leg_ntl, 2),
                        "cost_usd": round(exit_cost, 4),
                        "round_trip_cost_usd": round(tot_cost, 4),
                        "hours_held": round(_f(pos.get("hours_held")), 2),
                        "final_net_pnl_usd": round(gross_pnl - tot_cost, 4),
                        "funding_pnl_usd": round(_f(pos.get("cum_funding_usd")), 4),
                        "mae_bps": pos.get("mae_bps"),
                        "mfe_bps": pos.get("mfe_bps"),
                        "paid_back": paid_back,
                        "reason": exit_reason,
                    }
                )
                del positions[pair_id]
                closed_this_tick.add(pair_id)
                if (exit_reason.startswith("stop_z") or exit_reason.startswith("stop_loss_bps")) and cfg.stop_cooldown_hours > 0.0:
                    pair_cooldowns_ms[pair_id] = ts_ms + int(cfg.stop_cooldown_hours * 3_600_000)

        # Prune expired cooldowns
        pair_cooldowns_ms = {k: v for k, v in pair_cooldowns_ms.items() if v > ts_ms}

        # 4. New Entries on |z| >= entry_z
        cur_eq = free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values())
        min_free = cur_eq * cfg.min_cash_buffer_share
        blacklisted_set = {str(p).strip().upper() for p in cfg.blacklisted_pairs if str(p).strip()}
        ranked = sorted((s for s in signals if s["zscore"] is not None), key=lambda r: -abs(float(r["zscore"])))
        for s in ranked:
            if len(positions) >= cfg.max_slots:
                break
            pair_id = s["pair"]
            z = float(s["zscore"])
            if pair_id in positions or pair_id in closed_this_tick or abs(z) < cfg.entry_z:
                continue
            if pair_id.strip().upper() in blacklisted_set:
                record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="other", detail="blacklisted_pair")
                continue
            if cfg.min_take_profit_roe_bps > 0.0:
                est_conv_bps = max(0.0, (abs(z) - cfg.exit_z) * float(s.get("std_log_ratio") or 0.0) * 1e4)
                if est_conv_bps < cfg.min_take_profit_roe_bps:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=pair_id,
                        venue="hyperliquid",
                        apr_pct=0.0,
                        reason="roe_hurdle",
                        detail=f"est_conv={est_conv_bps:.1f}bps<{cfg.min_take_profit_roe_bps:.1f}",
                    )
                    continue
            if ts_ms < int(pair_cooldowns_ms.get(pair_id, 0) or 0):
                record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="cooldown", detail=f"z={z:+.2f}")
                continue
            if cfg.max_entry_z > 0.0 and abs(z) >= cfg.max_entry_z:
                record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="spread_gate", detail=f"max_z={z:+.2f}")
                continue
            hl_val = s.get("half_life_hours")
            if cfg.max_half_life_hours > 0.0:
                if hl_val is None or float(hl_val) > cfg.max_half_life_hours or float(hl_val) < cfg.min_half_life_hours:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="persistence", detail=f"hl={hl_val}")
                    continue
            adf_val = s.get("adf_tstat")
            hurst_v = s.get("hurst")
            if cfg.enable_stationarity_filter:
                adf_ok = adf_val is not None and float(adf_val) <= cfg.max_adf_tstat
                hurst_ok = hurst_v is not None and float(hurst_v) <= cfg.max_hurst
                if not (adf_ok or hurst_ok):
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="persistence", detail="stationarity_fail")
                    continue
            if s["px_a"] <= 0.0 or s["px_b"] <= 0.0:
                continue
            base_slot_ntl = (
                round(cur_eq * cfg.slot_equity_frac, 4)
                if cfg.slot_equity_frac > 0.0
                else cfg.slot_notional_usd
            )
            hedge_beta = max(0.5, min(2.0, _f(s.get("hedge_beta"), 1.0))) if cfg.use_beta_neutral_sizing else 1.0
            notional_a = round((2.0 * base_slot_ntl) / (1.0 + hedge_beta), 4) if cfg.use_beta_neutral_sizing else base_slot_ntl
            notional_b = round(hedge_beta * notional_a, 4) if cfg.use_beta_neutral_sizing else base_slot_ntl
            pair_margin = (notional_a + notional_b) / max(cfg.per_leg_leverage, 1.0)
            if free_cash - pair_margin < min_free:
                record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="margin_cap", detail="free_cash_low")
                continue
            # z < -entry_z -> A cheap vs B -> Long A / Short B (+1); z > +entry_z -> Short A / Long B (-1)
            sign_a = 1.0 if z < 0.0 else -1.0
            if rates_h and (cfg.max_funding_drag_share > 0.0 or cfg.max_adverse_funding_apr_pct > 0.0):
                rate_a = float(rates_h.get(s["coin_a"], 0.0))
                rate_b = float(rates_h.get(s["coin_b"], 0.0))
                net_fund_usd_h = (-sign_a) * notional_a * rate_a + sign_a * notional_b * rate_b
                avg_leg_ntl = max(0.5 * (notional_a + notional_b), 1.0)
                net_rate_h = net_fund_usd_h / avg_leg_ntl
                net_fund_apr_pct = net_rate_h * 8760.0 * 100.0
                if cfg.max_adverse_funding_apr_pct > 0.0 and net_fund_apr_pct < -cfg.max_adverse_funding_apr_pct:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=net_fund_apr_pct, reason="roe_hurdle", detail=f"fund_apr={net_fund_apr_pct:.1f}%")
                    continue
                if cfg.max_funding_drag_share > 0.0 and net_rate_h < 0.0:
                    est_conv_bps = max(20.0, (abs(z) - cfg.exit_z) * float(s.get("std_log_ratio") or 0.0) * 1e4)
                    horizon_h = min(cfg.max_hold_hours, float(hl_val or 24.0))
                    if abs(net_rate_h) * horizon_h * 1e4 > cfg.max_funding_drag_share * est_conv_bps:
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=net_fund_apr_pct, reason="roe_hurdle", detail="funding_drag_share")
                        continue
            net_by_coin: dict[str, float] = {}
            for op in positions.values():
                oa = str(op.get("coin_a") or "")
                ob = str(op.get("coin_b") or "")
                osign = _f(op.get("sign_a"), 1.0)
                if oa:
                    net_by_coin[oa] = net_by_coin.get(oa, 0.0) + osign * abs(_f(op.get("notional_a_usd")))
                if ob:
                    net_by_coin[ob] = net_by_coin.get(ob, 0.0) - osign * abs(_f(op.get("notional_b_usd")))
            offset_a = min(notional_a, max(0.0, -sign_a * net_by_coin.get(s["coin_a"], 0.0)))
            offset_b = min(notional_b, max(0.0, sign_a * net_by_coin.get(s["coin_b"], 0.0)))
            netted_offset = offset_a + offset_b
            fee_savings = round(netted_offset * (cfg.one_way_cost_bps / 1e4), 4)
            entry_cost = max(0.0, (notional_a + notional_b) - netted_offset) * (cfg.one_way_cost_bps / 1e4)
            if fee_savings > 0.0:
                state["cum_netted_fee_savings_usd"] = round(_f(state.get("cum_netted_fee_savings_usd")) + fee_savings, 4)
            tick_costs_usd += entry_cost
            free_cash = round(free_cash - pair_margin - entry_cost, 4)
            positions[pair_id] = {
                "pair": pair_id,
                "coin_a": s["coin_a"],
                "coin_b": s["coin_b"],
                "sign_a": sign_a,
                "direction": f"Long {s['coin_a']} / Short {s['coin_b']}" if sign_a > 0 else f"Short {s['coin_a']} / Long {s['coin_b']}",
                "notional_a_usd": notional_a,
                "notional_b_usd": notional_b,
                "entry_hedge_beta": round(hedge_beta, 4),
                "entry_hurst": round(float(hurst_v), 4) if hurst_v is not None else None,
                "entry_adf_tstat": round(float(adf_val), 4) if adf_val is not None else None,
                "entry_half_life_hours": round(float(hl_val), 2) if hl_val is not None else None,
                "margin_locked_usd": round(pair_margin, 4),
                "last_px_a": s["px_a"],
                "last_px_b": s["px_b"],
                "entry_z": round(z, 3),
                "cum_cost_usd": round(entry_cost, 4),
                "cum_pair_pnl_usd": 0.0,
                "net_pnl_usd": round(-entry_cost, 4),
                "hours_held": 0.0,
                "opened_ms": ts_ms,
                "last_accrual_ms": ts_ms,
                "opened_at_utc": obs_utc,
            }
            trade_rows.append(
                {
                    "tick_ms": ts_ms,
                    "observed_at_utc": obs_utc,
                    "action": "OPEN",
                    "pair": pair_id,
                    "notional_usd": cfg.slot_notional_usd,
                    "cost_usd": round(entry_cost, 4),
                    "netted_fee_savings_usd": fee_savings,
                    "final_net_pnl_usd": round(-entry_cost, 4),
                    "paid_back": False,
                    "reason": f"z={z:+.2f}",
                }
            )

    locked_total = sum(_f(p.get("margin_locked_usd")) for p in positions.values())
    equity_usd = round(free_cash + locked_total, 2)
    gross_ntl = sum(_f(p.get("notional_a_usd")) + _f(p.get("notional_b_usd")) for p in positions.values())
    state.update(
        {
            "equity_usd": equity_usd,
            "free_cash_usd": round(free_cash, 2),
            "positions": positions,
            "pair_cooldowns_ms": pair_cooldowns_ms,
            "cum_pair_pnl_usd": round(_f(state.get("cum_pair_pnl_usd")) + tick_mtm_usd, 4),
            "cum_funding_usd": round(_f(state.get("cum_funding_usd")) + tick_funding_usd, 4),
            "cum_costs_usd": round(_f(state.get("cum_costs_usd")) + tick_costs_usd, 4),
            "last_tick_ms": prev_ms if nav_guard_triggered else ts_ms,
            "observed_at_utc": obs_utc,
            "nav_guard_pending_ms": nav_guard_pending if nav_guard_triggered else None,
            "nav_guard_pending_ret_pct": nav_guard_pending_ret if nav_guard_triggered else None,
            "last_clamped_ms": ts_ms if nav_guard_triggered else 0,
            "risk_telemetry": {
                "gross_leverage": round(gross_ntl / max(equity_usd, 1.0), 3),
                "open_pairs": len(positions),
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
            },
        }
    )

    _append_parquet(
        ticks_path,
        [
            {
                "tick_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "equity_usd": equity_usd,
                "free_cash_usd": round(free_cash, 2),
                "open_pairs": len(positions),
                "tick_mtm_usd": round(tick_mtm_usd, 4),
                "tick_costs_usd": round(tick_costs_usd, 4),
                "nav_guard_triggered": nav_guard_triggered,
            }
        ],
    )
    if trade_rows:
        _append_parquet(trades_path, trade_rows)
    _write_json_atomic(snap_path, {"observed_at_ms": ts_ms, "observed_at_utc": obs_utc, "signals": signals})
    _write_json_atomic(state_path, state)
    return {"status": "ok", "state": state, "trades_this_tick": trade_rows, "signals": signals}
