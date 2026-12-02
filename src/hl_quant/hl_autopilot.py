"""Multi-Strategy "Autopilot" Master Portfolio Allocator with Deadband Rebalancing & <=5% Crisis-CTA Sleeve.

Inspired by Neutral Trade's *Neutral Autopilot* master vault:
- **Market-Neutral Core (80–85%):** aggregates live/paper desk sleeves (``spot_perp_paper``,
  ``cross_dex_paper``, ``hip3_paper``, plus Sharpe-gated ``metamodel_paper``) with shrinkage
  inverse-volatility risk-parity weighting and per-sleeve concentration caps (<= 40%).
- **Liquidity Reserve Floor (>= 10%):** HLP / USDC Savings buffer so margin swings never force
  emergency unwinds.
- **Directional Crisis-Alpha CTA Sleeve (hard cap <= 5.0%):** low-turnover multi-horizon
  time-series momentum (10d/20d/40d TSMOM) over HyperCore majors + Gold RWA (``BTC, ETH, SOL,
  HYPE, PAXG``) with volatility targeting and signal deadband — designed to deliver negative
  correlation during bear drawdowns when funding compresses.
- **Deadband Rebalancing:** avoids burning 5 bps execution drag on tiny weight drifts; only
  rebalances when ``max(|actual_w - target_w|) >= rebalance_deadband_pct`` or a hard risk limit
  is breached.
- **Institutional NAV Hygiene:** Gross vs Net-of-Fee High-Water Mark (HWM) share-price tracking
  plus a **Bounded NAV Sanity Guard** (circuit breaker against anomalous upstream ticks).

100% read-only against Hyperliquid public APIs; zero live orders placed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from hl_quant import hl_spot_perp_arb as spa

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 3_600_000
HOURS_PER_YEAR = 8760.0
CTA_UNIVERSE: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE", "PAXG")

DEFAULT_BASE_WEIGHTS: dict[str, float] = {
    "spot_perp_paper": 0.30,
    "cross_dex_paper": 0.20,
    "stat_arb_paper": 0.22,
    "hip3_paper": 0.20,
    "boros_paper": 0.08,
    "micro_alpha_paper": 0.04,
    "tier0_lending_reserve": 0.10,
    "hlp_savings_reserve": 0.05,
    "crisis_cta": 0.05,
    "metamodel_paper": 0.00,
}

SLEEVE_CATEGORY: dict[str, str] = {
    "spot_perp_paper": "Market Neutral",
    "cross_dex_paper": "Market Neutral",
    "cex_dex_paper": "Market Neutral (CEXxDEX)",
    "stat_arb_paper": "Market Neutral (Stat-Arb)",
    "hip3_paper": "Market Neutral",
    "boros_paper": "MN",
    "micro_alpha_paper": "MN",
    "mm_as_sleeve": "Market Making (AS)",
    "metamodel_paper": "Market Neutral (Obs)",
    "tier0_lending_reserve": "Savings / Tier-0 Lending",
    "hlp_savings_reserve": "HLP Reserve (<=10%)",
    "hyperevm_yield_stack": "HyperEVM Yield Stack (<=12%)",
    "crisis_cta": "Directional CTA",
}


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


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


@dataclass(frozen=True, slots=True)
class AutopilotConfig:
    starting_capital_usd: float = 250_000.0
    max_single_sleeve_weight: float = 0.40
    min_reserve_weight: float = 0.10
    target_reserve_weight: float = 0.15
    min_tier0_reserve_weight: float = 0.10
    max_hlp_reserve_weight: float = 0.10
    target_hlp_reserve_weight: float = 0.05
    max_directional_weight: float = 0.05  # Neutral Autopilot hard cap: <= 5% Directional CTA
    rebalance_deadband_pct: float = 3.0  # Rebalance only if max sleeve drift >= 3.0%
    min_rebalance_interval_hours: float = 0.0  # Optional cooldown between non-breach deadband rebalances
    max_rebalance_payback_days: float = 0.0  # > 0 skips fee-charging non-breach rebalances if carry uplift payback > N days
    min_rebalance_gain_to_cost_ratio: float = 0.0  # > 0 requires 30d expected carry gain > N * rebalance cost
    target_weight_ewma_alpha: float = 1.0  # < 1.0 applies EWMA smoothing to non-initial, non-breach target weights
    rebalance_cost_bps: float = 5.0  # Realistic HL reallocation cost
    min_metamodel_sharpe: float = 0.50  # Keep observation-only metamodel at 0% unless live Sharpe >= 0.50
    min_history_ticks_for_opt: int = 6
    cta_target_ann_vol: float = 0.15
    cta_max_leverage: float = 1.5
    cta_max_asset_weight: float = 0.45
    cta_weight_deadband: float = 0.04
    # A flat asset opens once its vol-scaled target reaches this size even if it is inside the
    # deadband (otherwise targets of 4-8% never trade from 0 and 3/5 assets stay dead forever);
    # a sign flip always trades.
    cta_min_open_weight: float = 0.02
    cta_funding_cost_apr_pct: float = 10.0  # conservative perp carry charged on |CTA gross| exposure
    cta_turnover_cost_bps: float = 5.0
    mgmt_fee_annual_pct: float = 1.0  # Model Neutral Autopilot 1% annual management fee
    perf_fee_pct: float = 10.0  # Model performance fee above HWM
    # Performance fee ACCRUES every tick (reversible liability in net NAV) and is CRYSTALLIZED
    # (paid, HWM reset) only once per period: "quarter" or "month".
    perf_fee_crystallization: str = "quarter"
    max_tick_nav_jump_pct: float = 4.0  # Bounded NAV sanity guard
    # A second invocation within this window (scheduler retry, manual re-run) is a no-op instead of
    # booking another tick with dt ~ 0 on top of an already persisted state.
    min_tick_spacing_min: float = 10.0
    # Longest interval time-based accruals (mgmt fee, HLP yield, CTA carry) cover after an outage.
    max_accrual_hours: float = 168.0
    default_hlp_apr_pct: float = 12.0
    default_tier0_lending_apr_pct: float = 5.0
    tier0_lending_min_tvl_usd: float = 1_000_000.0
    # Optional idle-sleeve sweep (parks part of undeployed flat-sleeve cash in HLP <=10% + Tier-0 Lending)
    enable_idle_sleeve_hlp_sweep: bool = False
    enable_idle_sleeve_lending_sweep: bool = False
    idle_sleeve_sweep_fraction: float = 0.50
    idle_sleeve_max_deployed_frac: float = 0.50  # Sweep undeployed cash from sleeves with deployed_frac < threshold
    sweep_all_idle_cash: bool = False  # When True, sweeps all (1 - deployed_frac) child-sleeve idle cash
    max_idle_reserve_weight: float = 0.65
    enforce_readiness_caps: bool = False
    max_mm_sleeve_weight: float = 0.15
    min_mm_fills_for_alloc: int = 10
    enable_cta_hip3_equities: bool = True
    cta_hip3_equity_symbols: tuple[str, ...] = ("NVDA", "MU")
    enable_sleeve_dd_brake: bool = True
    # Citadel-style crowded-short squeeze guard (haircuts short CTA leg when z <= -3.0 and funding <= -25% APR)
    enable_cta_squeeze_guard: bool = True
    cta_squeeze_z_threshold: float = -3.0
    cta_squeeze_funding_apr_threshold: float = -25.0
    cta_squeeze_short_haircut: float = 0.50
    cta_oversold_30d_ret_threshold: float = -0.20
    cta_oversold_short_scale: float = 0.50
    cta_rebound_vol_mult: float = 1.5
    cta_short_min_ann_vol: float = 0.0  # > 0 requires ann_vol >= threshold to open/hold CTA shorts
    cta_short_confirm_z: float = 0.0  # < 0 requires tsmom_zscore <= threshold to open/hold CTA shorts
    cta_short_trailing_stop_pct: float = 0.0  # > 0 exits CTA shorts if price rebounds >= N% from trough
    min_risk_parity_days: float = 0.0  # > 0 requires >= N calendar days of tick history before risk-parity
    max_yield_stack_weight: float = 0.0  # > 0 sweeps idle treasury cash into healthy HyperEVM Yield Stack
    yield_stack_min_apr_pct: float = 5.8
    yield_stack_max_peg_discount_bps: float = 50.0
    yield_stack_min_liq_buffer_pct: float = 20.0
    sleeve_dd_warn_pct: float = 2.0
    sleeve_dd_stop_pct: float = 4.0
    use_ledoit_wolf_shrinkage: bool = False
    min_stat_arb_weight: float = 0.0
    max_tier0_reserve_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metamodel_position_gross(pos: dict[str, Any]) -> float:
    """|HL| + sum |per-venue CEX legs| (``cex_weight`` is a signed net; legacy fallback only)."""
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_gross = sum(abs(_f(w)) for w in legs.values())
    else:
        cex_gross = abs(_f(pos.get("cex_weight")))
    return abs(_f(pos.get("hl_weight"))) + cex_gross


# --------------------------------------------------------------------------- Crisis-Alpha CTA Sleeve


def _post_info_with_retry(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.5,
) -> httpx.Response | None:
    """POST to Hyperliquid Info API with bounded retries on HTTP 429/5xx or transport errors."""
    last_resp: httpx.Response | None = None
    for attempt in range(max_attempts):
        try:
            resp = client.post(url, json=payload)
            last_resp = resp
            if resp.status_code not in (429, 500, 502, 503, 504):
                return resp
        except httpx.HTTPError:
            pass
        if attempt + 1 < max_attempts:
            time.sleep(base_delay_s * (attempt + 1))
    return last_resp


def fetch_hypercore_daily_closes_with_dates(
    client: httpx.Client,
    coins: tuple[str, ...] = CTA_UNIVERSE,
    *,
    lookback_days: int = 90,
    now_ms: int | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch daily ``[{date, close}]`` bars from HyperCore ``candleSnapshot`` for CTA & benchmarks."""
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = end_ms - (lookback_days + 5) * 86_400_000
    out: dict[str, list[dict[str, Any]]] = {}
    for coin in coins:
        try:
            r = _post_info_with_retry(
                client,
                info_url,
                {
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1d", "startTime": start_ms, "endTime": end_ms},
                },
            )
            if r is None or r.status_code != 200:
                continue
            bars = r.json() or []
            if not isinstance(bars, list):
                continue
            pts: list[dict[str, Any]] = []
            for b in bars:
                if not isinstance(b, dict):
                    continue
                c_px = _f(b.get("c"))
                close_ms = int(_f(b.get("T"))) if b.get("T") is not None else 0
                open_ms = int(_f(b.get("t")))
                # Drop today's still-forming 1d candle (`T > end_ms`) so 20d vol & TSMOM use completed UTC days.
                if close_ms > end_ms:
                    continue
                t_ms = close_ms or open_ms
                if c_px > 0 and t_ms > 0:
                    d_str = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                    pts.append({"date": d_str, "close": c_px})
            if pts:
                out[coin] = pts[-lookback_days:]
        except Exception:
            continue
    return out


def fetch_hypercore_daily_closes(
    client: httpx.Client,
    coins: tuple[str, ...] = CTA_UNIVERSE,
    *,
    lookback_days: int = 60,
    now_ms: int | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[float]]:
    """Fetch strictly completed daily closes (up to ``lookback_days``) from HyperCore ``candleSnapshot``."""
    dated = fetch_hypercore_daily_closes_with_dates(
        client, coins, lookback_days=lookback_days, now_ms=now_ms, info_url=info_url
    )
    return {c: [float(p["close"]) for p in pts] for c, pts in dated.items() if pts}


def compute_tsmom_signal_with_zscore(closes: list[float]) -> tuple[float, float, float]:
    """Return ``(signal_in_minus1_plus1, ann_realized_vol, mean_zscore)`` from causal 10d/20d/40d TSMOM."""
    arr = np.asarray([c for c in closes if math.isfinite(c) and c > 0], dtype=float)
    if len(arr) < 12:
        return 0.0, 0.50, 0.0
    rets = np.diff(np.log(arr))
    vol_win = min(20, len(rets))
    daily_vol = float(np.std(rets[-vol_win:], ddof=1)) if vol_win >= 2 else 0.03
    daily_vol = max(daily_vol, 0.005)
    ann_vol = daily_vol * math.sqrt(365.0)

    horizons = [h for h in (10, 20, 40) if len(arr) > h]
    scores: list[float] = []
    z_vals: list[float] = []
    for h in horizons:
        log_r = math.log(arr[-1] / arr[-1 - h])
        # Risk-adjusted momentum z-score mapped smoothly via tanh to [-1, +1]
        z = log_r / (daily_vol * math.sqrt(float(h)))
        z_vals.append(z)
        scores.append(math.tanh(0.8 * z))
    sig = float(np.mean(scores)) if scores else 0.0
    mean_z = float(np.mean(z_vals)) if z_vals else 0.0
    return round(sig, 4), round(ann_vol, 4), round(mean_z, 4)


def compute_tsmom_signal(closes: list[float]) -> tuple[float, float]:
    """Return ``(signal_in_minus1_plus1, ann_realized_vol)`` from causal 10d/20d/40d TSMOM."""
    sig, ann_vol, _ = compute_tsmom_signal_with_zscore(closes)
    return sig, ann_vol


def _load_local_funding_apr_map(data_root: Path | None) -> dict[str, float]:
    """Load latest per-coin funding APR (%) from local desk snapshots without network calls."""
    if data_root is None:
        return {}
    out: dict[str, float] = {}
    sp_snap = _read_json(data_root / "hl_spot_perp_paper" / "snapshot.json") or {}
    for row in (sp_snap.get("opportunities") or []):
        if isinstance(row, dict) and row.get("base_symbol") and "funding_apr_pct" in row:
            out[str(row["base_symbol"]).upper()] = _f(row.get("funding_apr_pct"))
    hip3_snap = (
        _read_json(data_root / "hl_hip3_arb" / "snapshot.json")
        or _read_json(data_root / "hl_hip3" / "snapshot.json")
        or {}
    )
    for m in (hip3_snap.get("top_tradfi_markets") or []):
        if isinstance(m, dict):
            fs = str(m.get("full_symbol") or "")
            bs = str(m.get("base_symbol") or "").upper()
            f_apr = _f(m.get("funding_apr_pct"))
            if fs:
                out[fs] = f_apr
            if bs and bs not in out:
                out[bs] = f_apr
    oc_snap = _read_json(data_root / "hl_onchain_events" / "latest_snapshot.json") or {}
    if isinstance(oc_snap.get("funding_rates_apr_pct"), dict):
        for c_k, v_apr in oc_snap["funding_rates_apr_pct"].items():
            ck_str = str(c_k)
            if ck_str and ck_str not in out:
                out[ck_str] = _f(v_apr)
    return out


def compute_crisis_cta_weights(
    daily_closes: dict[str, list[float]],
    *,
    prev_weights: dict[str, float] | None = None,
    cfg: AutopilotConfig = AutopilotConfig(),
    funding_apr_by_coin: dict[str, float] | None = None,
    live_marks: dict[str, float] | None = None,
    short_troughs: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute volatility-targeted low-turnover TSMOM CTA weights with signal deadband & squeeze guard."""
    prev = dict(prev_weights or {})
    fund_map = dict(funding_apr_by_coin or {})
    marks_map = dict(live_marks or {})
    troughs_in = dict(short_troughs or {})
    raw_weights: dict[str, float] = {}
    asset_details: dict[str, dict[str, Any]] = {}
    cur_px_map: dict[str, float] = {}
    n_valid = 0

    squeeze_coins: set[str] = set()
    oversold_coins: set[str] = set()
    rebound_coins: set[str] = set()
    trailing_stop_coins: set[str] = set()
    for coin, closes in sorted(daily_closes.items()):
        if not closes:
            continue
        arr = np.asarray([c for c in closes if math.isfinite(c) and c > 0], dtype=float)
        sig, ann_vol, mean_z = compute_tsmom_signal_with_zscore(closes)
        daily_vol = max(ann_vol / math.sqrt(365.0), 0.005)
        live_px = _f(marks_map.get(coin))
        cur_px = live_px if live_px > 0.0 else float(arr[-1])
        cur_px_map[coin] = cur_px
        ret_30d = ((float(arr[-1]) / float(arr[-31])) - 1.0) if len(arr) > 30 else 0.0
        ret_3d = math.log(cur_px / float(arr[-4])) if len(arr) > 3 else 0.0
        # Per-asset risk-parity contribution scaled toward cta_target_ann_vol
        raw_w = sig * (cfg.cta_target_ann_vol / max(ann_vol, 0.08))
        short_unconfirmed = False
        if raw_w < 0.0:
            if cfg.cta_short_min_ann_vol > 0.0 and ann_vol < cfg.cta_short_min_ann_vol:
                short_unconfirmed = True
            if cfg.cta_short_confirm_z != 0.0 and mean_z > cfg.cta_short_confirm_z:
                short_unconfirmed = True
            if short_unconfirmed:
                raw_w = 0.0
        base_coin = coin.split(":", 1)[-1].upper()
        f_apr = fund_map.get(coin, fund_map.get(base_coin))
        squeeze_active = bool(
            cfg.enable_cta_squeeze_guard
            and raw_w < 0.0
            and mean_z <= cfg.cta_squeeze_z_threshold
            and f_apr is not None
            and float(f_apr) <= cfg.cta_squeeze_funding_apr_threshold
        )
        oversold_active = bool(raw_w < 0.0 and len(arr) > 30 and ret_30d < cfg.cta_oversold_30d_ret_threshold)
        rebound_active = bool(
            raw_w < 0.0
            and len(arr) > 3
            and ret_3d > cfg.cta_rebound_vol_mult * daily_vol * math.sqrt(3.0)
        )
        prev_w_c = float(prev.get(coin, 0.0))
        prev_trough = _f(troughs_in.get(coin))
        trough_px = min(prev_trough, cur_px) if prev_trough > 0.0 else cur_px
        trailing_stop_active = bool(
            prev_w_c < -1e-9
            and cfg.cta_short_trailing_stop_pct > 0.0
            and trough_px > 0.0
            and ((cur_px / trough_px) - 1.0) * 100.0 >= cfg.cta_short_trailing_stop_pct
        )
        if squeeze_active:
            squeeze_coins.add(coin)
        if oversold_active:
            oversold_coins.add(coin)
        if rebound_active:
            rebound_coins.add(coin)
        if trailing_stop_active:
            trailing_stop_coins.add(coin)
        raw_weights[coin] = raw_w
        asset_details[coin] = {
            "coin": coin,
            "last_close": round(float(closes[-1]), 6),
            "tsmom_signal": sig,
            "tsmom_zscore": mean_z,
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "short_unconfirmed": short_unconfirmed,
            "squeeze_guard_active": squeeze_active,
            "oversold_guard_active": oversold_active,
            "rebound_guard_active": rebound_active,
            "trailing_stop_guard_active": trailing_stop_active,
        }
        n_valid += 1

    # Preserve any currently held CTA coin whose daily bars transiently failed to fetch
    held_missing = sorted(c for c, pw in prev.items() if abs(float(pw)) > 1e-9 and c not in raw_weights)
    n_valid_eff = max(n_valid, len(set(raw_weights) | set(held_missing)))

    if n_valid_eff == 0:
        return {
            "weights": {},
            "gross_leverage": 0.0,
            "net_exposure": 0.0,
            "turnover": 0.0,
            "assets": {},
        }

    # Normalize across universe so equal-risk sum targets cta_target_ann_vol, capped cleanly;
    # apply crowded-short squeeze haircut AFTER per-asset cap so capped shorts actually de-risk.
    scale = 1.0 / math.sqrt(float(n_valid_eff))
    haircut = min(1.0, max(0.0, float(cfg.cta_squeeze_short_haircut)))
    oversold_scale = min(1.0, max(0.0, float(cfg.cta_oversold_short_scale)))
    target_w: dict[str, float] = {}
    for coin, rw in raw_weights.items():
        w = max(-cfg.cta_max_asset_weight, min(cfg.cta_max_asset_weight, rw * scale))
        if coin in squeeze_coins and w < 0.0:
            w *= 1.0 - haircut
        if coin in oversold_coins and w < 0.0:
            w *= oversold_scale
        if coin in rebound_coins and w < 0.0:
            w = 0.0
        if coin in trailing_stop_coins and w < 0.0:
            w = 0.0
        target_w[coin] = w

    gross = sum(abs(w) for w in target_w.values()) + sum(abs(float(prev[c])) for c in held_missing)
    if gross > cfg.cta_max_leverage and gross > 0 and target_w:
        avail_gross = max(0.0, cfg.cta_max_leverage - sum(abs(float(prev[c])) for c in held_missing))
        cur_tw_gross = sum(abs(w) for w in target_w.values())
        if cur_tw_gross > avail_gross and cur_tw_gross > 0:
            f = avail_gross / cur_tw_gross
            target_w = {c: w * f for c, w in target_w.items()}

    # Apply CTA deadband vs previous weights to suppress micro-churn
    final_w: dict[str, float] = {}
    unchanged_coins: set[str] = set()
    turnover = 0.0
    for coin, tw in target_w.items():
        pw = float(prev.get(coin, 0.0))
        opens_flat = abs(pw) < 1e-9 and abs(tw) >= cfg.cta_min_open_weight
        closes_flat = abs(pw) >= 1e-9 and abs(tw) < cfg.cta_min_open_weight
        flips_sign = pw * tw < 0.0
        if closes_flat:
            final_w[coin] = 0.0
        elif abs(tw - pw) < cfg.cta_weight_deadband and not opens_flat and not flips_sign:
            final_w[coin] = pw
            unchanged_coins.add(coin)
        else:
            final_w[coin] = round(tw, 4)

    for coin in held_missing:
        pw = float(prev[coin])
        final_w[coin] = pw
        unchanged_coins.add(coin)
        target_w[coin] = round(pw, 4)
        asset_details[coin] = {
            "coin": coin,
            "last_close": 0.0,
            "tsmom_signal": 0.0,
            "ann_vol_pct": 0.0,
        }

    # Deadband can keep stale (larger) weights alongside new ones; re-enforce the leverage cap.
    gross_db = sum(abs(w) for w in final_w.values())
    if gross_db > cfg.cta_max_leverage + 1e-9:
        f = cfg.cta_max_leverage / gross_db
        final_w = {c: round(w * f, 4) for c, w in final_w.items()}
        unchanged_coins.clear()

    for coin, fw in final_w.items():
        pw = float(prev.get(coin, 0.0))
        if coin not in unchanged_coins:
            turnover += abs(fw - pw)
        asset_details[coin]["weight"] = round(fw, 4)
        asset_details[coin]["target_weight"] = round(target_w[coin], 4)

    out_weights = {
        c: (pw if c in unchanged_coins else fw)
        for c, fw in final_w.items()
        for pw in [float(prev.get(c, 0.0))]
        if abs(pw if c in unchanged_coins else fw) > 1e-9
    }
    updated_troughs: dict[str, float] = {}
    for c, w_out in out_weights.items():
        if w_out < -1e-9:
            c_px = cur_px_map.get(c) or _f(marks_map.get(c))
            prev_t = _f(troughs_in.get(c))
            if c_px > 0.0:
                updated_troughs[c] = round(min(prev_t, c_px) if prev_t > 0.0 else c_px, 6)
            elif prev_t > 0.0:
                updated_troughs[c] = prev_t
    gross_final = round(sum(abs(w) for w in out_weights.values()), 4)
    net_final = round(sum(out_weights.values()), 4)
    return {
        "weights": {c: round(w, 6) if c in unchanged_coins else w for c, w in out_weights.items()},
        "unchanged_coins": sorted(unchanged_coins),
        "short_troughs": updated_troughs,
        "gross_leverage": gross_final,
        "net_exposure": net_final,
        "turnover": round(turnover, 4),
        "assets": asset_details,
    }


# --------------------------------------------------------------------------- Sleeve Readers & Weight Optimizer


def _read_sleeve_tick_returns(ticks_path: Path, eq_col: str = "equity_usd") -> list[float]:
    """Raw per-tick sleeve returns (see :func:`_read_sleeve_tick_returns_with_dt` for intervals)."""
    return _read_sleeve_tick_returns_with_dt(ticks_path, eq_col)[0]


def _read_sleeve_tick_returns_with_dt(ticks_path: Path, eq_col: str = "equity_usd") -> tuple[list[float], list[float]]:
    """``(returns, interval_hours)`` per tick; intervals are ``[]`` when the ticks carry no timestamp.

    Raw returns are kept together with their interval so the optimizer can normalize drift by
    elapsed time (sum r / sum dt) and volatility by sqrt(dt) separately — a single transformed
    series makes the annualized mean (and Sharpe) depend on tick cadence or downtime.
    """
    if not ticks_path.is_file():
        return [], []
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty or eq_col not in df.columns:
            return [], []
        work = df.copy()
        if "nav_guard_triggered" in work.columns:
            clamped = work["nav_guard_triggered"].fillna(False).astype(bool)
            work = work[~clamped]
        ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in work.columns), None)
        if ts_col is not None:
            work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
            work = work.dropna(subset=["_ts"]).sort_values("_ts", kind="stable")
            work = work.drop_duplicates(subset=["_ts"], keep="last")
        work["_eq"] = pd.to_numeric(work[eq_col], errors="coerce")
        work = work.dropna(subset=["_eq"])
        work = work[work["_eq"] > 0]
        if len(work) < 2:
            return [], []
        eq = work["_eq"].to_numpy(dtype=float)
        rets = np.diff(eq) / eq[:-1]
        if ts_col is None:
            return [float(r) for r in rets if math.isfinite(r)], []
        ts_arr = work["_ts"].to_numpy(dtype=float)
        dt_h = np.clip(np.diff(ts_arr) / 3_600_000.0, 0.5, 48.0)
        pairs = [(float(r), float(d)) for r, d in zip(rets, dt_h, strict=False) if math.isfinite(r) and math.isfinite(d)]
        return [r for r, _ in pairs], [d for _, d in pairs]
    except Exception:
        return [], []


def _read_sleeve_trailing_dd_pct(ticks_path: Path) -> float:
    """Compute trailing drawdown (%) from peak equity in a sleeve's ``ticks.parquet``."""
    if not ticks_path.is_file():
        return 0.0
    try:
        df = pd.read_parquet(ticks_path)
        if df.empty:
            return 0.0
        eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in df.columns), None)
        if eq_col is None:
            return 0.0
        work = df.copy()
        if "nav_guard_triggered" in work.columns:
            work = work[~work["nav_guard_triggered"].fillna(False).astype(bool)]
        eq = pd.to_numeric(work[eq_col], errors="coerce").dropna()
        eq = eq[eq > 0]
        if len(eq) < 2:
            return 0.0
        peak = float(eq.max())
        cur = float(eq.iloc[-1])
        return round(max(0.0, (peak - cur) / peak * 100.0), 3) if peak > 0 else 0.0
    except Exception:
        return 0.0


def compute_liquidity_ladder(
    alloc_usd: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    boros_locked_usd: float = 0.0,
    cta_gross_leverage: float = 1.0,
) -> dict[str, Any]:
    """Classify Autopilot NAV into T+0 instant, T+1h liquid, and T+4d locked liquidity buckets."""
    total_usd = sum(max(0.0, _f(v)) for v in alloc_usd.values())
    if total_usd <= 0.0:
        return {
            "t0_instant_usd": 0.0,
            "t0_instant_pct": 0.0,
            "t1h_liquid_usd": 0.0,
            "t1h_liquid_pct": 0.0,
            "t4d_locked_usd": 0.0,
            "t4d_locked_pct": 0.0,
            "total_usd": 0.0,
        }
    t0_usd = max(0.0, _f(alloc_usd.get("tier0_lending_reserve")))
    for k, amt in alloc_usd.items():
        val = max(0.0, _f(amt))
        if val <= 0.0 or k in ("tier0_lending_reserve", "hlp_savings_reserve"):
            continue
        if k == "crisis_cta":
            dep = min(1.0, max(0.0, float(cta_gross_leverage)))
        else:
            dep = min(1.0, max(0.0, _f((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
        t0_usd += val * (1.0 - dep)
    hlp_usd = max(0.0, _f(alloc_usd.get("hlp_savings_reserve")))
    sp_usd = max(0.0, _f(alloc_usd.get("spot_perp_paper")))
    sp_internal_hlp_share = max(0.0, min(1.0, _f((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))
    t4d_usd = hlp_usd + sp_usd * sp_internal_hlp_share + min(max(0.0, float(boros_locked_usd)), sp_usd * (1.0 - sp_internal_hlp_share))
    t4d_usd = min(t4d_usd, max(0.0, total_usd - t0_usd))
    t1h_usd = max(0.0, total_usd - t0_usd - t4d_usd)
    return {
        "t0_instant_usd": round(t0_usd, 2),
        "t0_instant_pct": round(t0_usd / total_usd * 100.0, 2),
        "t1h_liquid_usd": round(t1h_usd, 2),
        "t1h_liquid_pct": round(t1h_usd / total_usd * 100.0, 2),
        "t4d_locked_usd": round(t4d_usd, 2),
        "t4d_locked_pct": round(t4d_usd / total_usd * 100.0, 2),
        "total_usd": round(total_usd, 2),
    }


def collect_desk_sleeve_metrics(
    data_root: Path,
    *,
    default_hlp_apr_pct: float = 12.0,
    default_tier0_lending_apr_pct: float = 5.0,
    tier0_lending_min_tvl_usd: float = 1_000_000.0,
) -> dict[str, dict[str, Any]]:
    """Read live state, equity, leverage, and return history for every desk sleeve under ``data_root``."""
    out: dict[str, dict[str, Any]] = {}

    # 1. Spot + Perp (+ 10% HLP)
    sp_st = _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    sp_rets, sp_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_spot_perp_paper" / "ticks.parquet")
    if sp_st:
        rt = sp_st.get("risk_telemetry") or {}
        sp_eq = max(_f(sp_st.get("equity_usd"), 100_000.0), 1.0)
        sp_free = max(0.0, _f(sp_st.get("free_cash_usd"), sp_eq if not (sp_st.get("positions") or {}) else 0.0))
        sp_hlp_usd = max(0.0, _f(sp_st.get("hlp_reserve_usd"), 0.0))
        out["spot_perp_paper"] = {
            "active": True,
            "equity_usd": sp_eq,
            "starting_capital_usd": _f(sp_st.get("starting_capital_usd"), 100_000.0),
            "apr_pct": _f(sp_st.get("blended_portfolio_apr_pct"), 0.0),
            "leverage": _f(rt.get("gross_leverage"), 1.25),
            "net_exposure_frac": _f(rt.get("net_delta_pct")) / 100.0,
            "positions_count": len(sp_st.get("positions") or {}),
            "deployed_frac": round(min(1.0, max(0.0, 1.0 - sp_free / sp_eq)), 6),
            "internal_hlp_share": round(min(1.0, max(0.0, sp_hlp_usd / sp_eq)), 6),
            "venue_breakdown_usd": dict(rt.get("venue_breakdown_usd") or {}),
            "returns": sp_rets,
            "returns_dt_hours": sp_rets_dt,
            "venue": "HyperCore",
        }

    # 2. Cross-DEX Paper v2 (HL x Lighter x Extended)
    cd_st = _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    cd_rets, cd_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_cross_dex_paper" / "ticks.parquet")
    if cd_st:
        cd_pos = cd_st.get("positions") or {}
        cd_eq = max(_f(cd_st.get("equity_usd"), 50_000.0), 1.0)
        cd_gross = sum(
            (
                max(0.0, _f(p.get("hl_notional_usd"))) + max(0.0, _f(p.get("other_notional_usd")))
                if p.get("hl_notional_usd") is not None and p.get("other_notional_usd") is not None
                else 2.0 * max(0.0, _f(p.get("leg_notional_usd")))
            )
            for p in cd_pos.values()
            if isinstance(p, dict)
        )
        cd_locked = sum(
            _f(p.get("margin_locked_usd"))
            if p.get("margin_locked_usd") is not None
            else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
            for p in cd_pos.values()
            if isinstance(p, dict)
        )
        cd_net_usd = sum(
            (1.0 if _f(p.get("hl_sign"), -1.0 if "short hl" in str(p.get("direction") or "").lower() else 1.0) > 0 else -1.0)
            * (_f(p.get("hl_notional_usd")) - _f(p.get("other_notional_usd")))
            for p in cd_pos.values()
            if isinstance(p, dict) and p.get("hl_notional_usd") is not None and p.get("other_notional_usd") is not None
        )
        out["cross_dex_paper"] = {
            "active": True,
            "equity_usd": cd_eq,
            "starting_capital_usd": _f(cd_st.get("starting_capital_usd"), 50_000.0),
            "leverage": round(cd_gross / cd_eq, 3),
            "net_exposure_frac": round(cd_net_usd / cd_eq, 6),
            "positions_count": len(cd_pos),
            "deployed_frac": round(min(1.0, max(0.0, cd_locked / cd_eq)), 6),
            "returns": cd_rets,
            "returns_dt_hours": cd_rets_dt,
            "venue": "HL x Lighter/Extended",
        }

    # 2b. CEX x DEX Multi-Venue Paper (HL x OKX/Bybit/Binance)
    cxd_st = _read_json(data_root / "hl_cex_dex_paper" / "state.json")
    cxd_rets, cxd_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_cex_dex_paper" / "ticks.parquet")
    if cxd_st:
        cxd_rt = cxd_st.get("risk_telemetry") or {}
        cxd_pos = cxd_st.get("positions") or {}
        cxd_eq = max(_f(cxd_st.get("equity_usd"), 100_000.0), 1.0)
        cxd_free = max(0.0, _f(cxd_st.get("free_cash_usd"), cxd_eq if not cxd_pos else 0.0))
        out["cex_dex_paper"] = {
            "active": True,
            "equity_usd": cxd_eq,
            "starting_capital_usd": _f(cxd_st.get("starting_capital_usd"), 100_000.0),
            "leverage": _f(cxd_rt.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(cxd_pos),
            "deployed_frac": round(min(1.0, max(0.0, 1.0 - cxd_free / cxd_eq)), 6),
            "venue_breakdown_usd": dict(cxd_rt.get("venue_breakdown_usd") or {}),
            "returns": cxd_rets,
            "returns_dt_hours": cxd_rets_dt,
            "venue": "HL x OKX/Bybit/Binance",
        }

    # 2c. Zero-Beta Stat-Arb Pairs Paper (HyperCore mean-reversion)
    sa_st = _read_json(data_root / "hl_stat_arb_paper" / "state.json")
    sa_rets, sa_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_stat_arb_paper" / "ticks.parquet")
    if sa_st:
        sa_rt = sa_st.get("risk_telemetry") or {}
        sa_pos = sa_st.get("positions") or {}
        sa_eq = max(_f(sa_st.get("equity_usd"), 100_000.0), 1.0)
        sa_free = max(0.0, _f(sa_st.get("free_cash_usd"), sa_eq if not sa_pos else 0.0))
        out["stat_arb_paper"] = {
            "active": True,
            "equity_usd": sa_eq,
            "starting_capital_usd": _f(sa_st.get("starting_capital_usd"), 100_000.0),
            "leverage": _f(sa_rt.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(sa_pos),
            "deployed_frac": round(min(1.0, max(0.0, 1.0 - sa_free / sa_eq)), 6),
            "returns": sa_rets,
            "returns_dt_hours": sa_rets_dt,
            "trailing_dd_pct": _read_sleeve_trailing_dd_pct(data_root / "hl_stat_arb_paper" / "ticks.parquet"),
            "venue": "HyperCore Stat-Arb",
        }

    # 3. HIP-3 Cross-Builder Split-Margin Paper
    h3_st = _read_json(data_root / "hl_hip3_paper" / "state.json")
    h3_rets, h3_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_hip3_paper" / "ticks.parquet")
    if h3_st:
        h3_pos = h3_st.get("positions") or {}
        h3_eq = max(_f(h3_st.get("equity_usd"), 50_000.0), 1.0)
        h3_gross = sum(
            (
                max(0.0, _f(p.get("short_notional_usd"))) + max(0.0, _f(p.get("long_notional_usd")))
                if p.get("short_notional_usd") is not None and p.get("long_notional_usd") is not None
                else 2.0 * max(0.0, _f(p.get("leg_notional_usd")))
            )
            for p in h3_pos.values()
            if isinstance(p, dict)
        )
        h3_locked = sum(_f(p.get("margin_locked_usd")) for p in h3_pos.values() if isinstance(p, dict))
        h3_net_usd = sum(
            _f(p.get("long_notional_usd")) - _f(p.get("short_notional_usd"))
            for p in h3_pos.values()
            if isinstance(p, dict) and (p.get("long_notional_usd") is not None or p.get("short_notional_usd") is not None)
        )
        out["hip3_paper"] = {
            "active": True,
            "equity_usd": h3_eq,
            "starting_capital_usd": _f(h3_st.get("starting_capital_usd"), 50_000.0),
            "leverage": round(h3_gross / h3_eq, 3),
            "net_exposure_frac": round(h3_net_usd / h3_eq, 6),
            "positions_count": len(h3_pos),
            "deployed_frac": round(min(1.0, max(0.0, h3_locked / h3_eq)), 6),
            "returns": h3_rets,
            "returns_dt_hours": h3_rets_dt,
            "venue": "HIP-3 Builders",
        }

    # 4. Metamodel Paper (Observation-only unless positive live OOS Sharpe)
    mm_st = _read_json(data_root / "hl_metamodel" / "state.json")
    mm_rets, mm_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_metamodel" / "ticks.parquet")
    if mm_st:
        mm_pos = mm_st.get("positions") or {}
        mm_lev = sum(_metamodel_position_gross(p) for p in mm_pos.values() if isinstance(p, dict))
        out["metamodel_paper"] = {
            "active": True,
            "equity_usd": _f(mm_st.get("equity_usd"), 100_000.0),
            "starting_capital_usd": _f(mm_st.get("starting_capital_usd"), 100_000.0),
            "leverage": round(mm_lev, 3),
            "net_exposure_frac": round(
                sum(_f(p.get("hl_weight")) + _f(p.get("cex_weight")) for p in mm_pos.values() if isinstance(p, dict)), 6
            ),
            "positions_count": len(mm_pos),
            "deployed_frac": round(min(1.0, max(0.0, mm_lev / 2.0)), 6),
            "returns": mm_rets,
            "returns_dt_hours": mm_rets_dt,
            "venue": "HL x CEX",
        }

    # 4b. Orthogonal Avellaneda-Stoikov Market Making sleeve (optional, gated by fills & positive markout)
    mm_as_doc = _read_json(data_root / "hl_mm_testnet" / "summary.json")
    mm_as_rets, mm_as_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_mm_testnet" / "ticks.parquet")
    if isinstance(mm_as_doc, dict) and isinstance(mm_as_doc.get("summaries"), dict):
        summaries = mm_as_doc["summaries"]
        tot_fills = 0
        w_markout = 0.0
        tot_pnl = 0.0
        for s_val in summaries.values():
            if not isinstance(s_val, dict):
                continue
            f_cnt = int(_f(s_val.get("fills_count")))
            tot_fills += f_cnt
            markout_val = _f(
                s_val.get("vw_markout_5s_bps", s_val.get("avg_markout_5s_bps", s_val.get("avg_markout_bps")))
            )
            w_markout += f_cnt * markout_val
            tot_pnl += _f(s_val.get("net_pnl_usd"))
        avg_markout = (w_markout / tot_fills) if tot_fills > 0 else 0.0
        mm_base_cap = max(_f(mm_as_doc.get("starting_capital_usd"), 10_000.0), 1.0)
        mm_eq = _f(mm_as_doc.get("equity_usd"), mm_base_cap + tot_pnl)
        out["mm_as_sleeve"] = {
            "active": True,
            "equity_usd": max(mm_eq, 1.0),
            "starting_capital_usd": mm_base_cap,
            "leverage": 1.0,
            "net_exposure_frac": 0.0,
            "positions_count": len(summaries),
            "fills_count": tot_fills,
            "avg_markout_bps": round(avg_markout, 3),
            "deployed_frac": 1.0,
            "returns": mm_as_rets,
            "returns_dt_hours": mm_as_rets_dt,
            "venue": "HyperCore MM (Avellaneda-Stoikov)",
        }

    # 4c. Pendle Boros YU Paper
    boros_st = _read_json(data_root / "hl_boros_paper" / "state.json")
    boros_rets, boros_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_boros_paper" / "ticks.parquet")
    if boros_st:
        b_pos = boros_st.get("positions") or {}
        b_eq = max(_f(boros_st.get("equity_usd"), 100_000.0), 1.0)
        b_collat = _f(boros_st.get("collateral_used_usd"), 0.0)
        b_dep = round(min(1.0, max(0.0, b_collat / b_eq)), 6) if "collateral_used_usd" in boros_st else (1.0 if b_pos else 0.0)
        out["boros_paper"] = {
            "active": True,
            "equity_usd": b_eq,
            "starting_capital_usd": _f(boros_st.get("starting_capital_usd"), 100_000.0),
            "leverage": _f(boros_st.get("gross_leverage"), 1.0),
            "net_exposure_frac": 0.0,
            "positions_count": len(b_pos),
            "ticks": int(_f(boros_st.get("ticks_count", boros_st.get("ticks")), len(boros_rets))),
            "deployed_frac": b_dep,
            "returns": boros_rets,
            "returns_dt_hours": boros_rets_dt,
            "venue": "Pendle Boros",
        }

    # 4d. Micro-Alpha (:00 + H2) Paper
    ma_st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    ma_rets, ma_rets_dt = _read_sleeve_tick_returns_with_dt(data_root / "hl_micro_alpha_paper" / "ticks.parquet")
    if ma_st:
        ma_pos = ma_st.get("positions") or {}
        ma_spos = ma_st.get("settlement_positions") or {}
        ma_eq = max(_f(ma_st.get("equity_usd"), 100_000.0), 1.0)
        ma_ntl = _f(ma_st.get("gross_notional_usd"), 0.0)
        if ma_ntl <= 0.0 and (ma_pos or ma_spos):
            ma_ntl = sum(
                max(0.0, _f(p.get("notional_usd")))
                for p in ma_pos.values()
                if isinstance(p, dict) and p.get("status") == "open"
            ) + sum(
                max(0.0, _f(p.get("notional_usd")))
                for p in ma_spos.values()
                if isinstance(p, dict)
            )
        ma_dep = round(min(1.0, max(0.0, ma_ntl / ma_eq)), 6) if (ma_ntl > 0.0 or "gross_notional_usd" in ma_st) else (1.0 if (ma_pos or ma_spos) else 0.0)
        ma_signed_ntl = sum(
            (1.0 if str(p.get("side") or "long").lower() == "long" else -1.0) * max(0.0, _f(p.get("notional_usd")))
            for p in ma_pos.values()
            if isinstance(p, dict) and p.get("status") == "open"
        ) + sum(
            (1.0 if str(p.get("side") or "short").lower() == "long" else -1.0) * max(0.0, _f(p.get("notional_usd")))
            for p in ma_spos.values()
            if isinstance(p, dict)
        )
        out["micro_alpha_paper"] = {
            "active": True,
            "equity_usd": ma_eq,
            "starting_capital_usd": _f(ma_st.get("starting_capital_usd"), 100_000.0),
            "leverage": _f(ma_st.get("gross_leverage"), 1.0),
            "net_exposure_frac": round(ma_signed_ntl / ma_eq, 6),
            "positions_count": len(ma_pos) + len(ma_spos),
            "ticks": int(_f(ma_st.get("ticks_count", ma_st.get("ticks")), len(ma_rets))),
            "deployed_frac": ma_dep,
            "returns": ma_rets,
            "returns_dt_hours": ma_rets_dt,
            "venue": "HyperCore Micro-Alpha",
        }

    # 5. Live HLP & Tier-0 Stable Lending Reserve benchmark APRs
    ys = _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    ys_inputs = (ys.get("inputs") or {}) if isinstance(ys, dict) else {}

    hlp_apr = default_hlp_apr_pct
    if sp_st and _f(sp_st.get("hlp_apr_pct")) != 0.0:
        hlp_apr = _f(sp_st.get("hlp_apr_pct"))
    elif _f(ys_inputs.get("hlp_apr_pct")) != 0.0:
        hlp_apr = _f(ys_inputs.get("hlp_apr_pct"))
    else:
        fh = _read_json(data_root / "hl_frontier_history" / "latest_summary.json")
        if fh and _f(fh.get("hlp_apr_pct")) != 0.0:
            hlp_apr = _f(fh.get("hlp_apr_pct"))
        else:
            oc = _read_json(data_root / "hl_onchain_events" / "latest_snapshot.json")
            if oc and _f(oc.get("hlp_apr_pct")) != 0.0:
                hlp_apr = _f(oc.get("hlp_apr_pct"))

    tier0_candidates: list[float] = []
    morpho_apy = _f(ys_inputs.get("morpho_feusd_apy_pct"))
    morpho_tvl = ys_inputs.get("morpho_feusd_tvl_usd")
    if morpho_apy > 0.0 and (morpho_tvl is None or _f(morpho_tvl) >= tier0_lending_min_tvl_usd):
        tier0_candidates.append(min(25.0, morpho_apy))
    for apy_key, tvl_key in (
        ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
        ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
    ):
        cand_apy = _f(ys_inputs.get(apy_key))
        cand_tvl = ys_inputs.get(tvl_key)
        if cand_apy > 0.0 and (cand_tvl is None or _f(cand_tvl) >= tier0_lending_min_tvl_usd):
            tier0_candidates.append(min(25.0, cand_apy))
    tier0_apr = max(tier0_candidates) if tier0_candidates else default_tier0_lending_apr_pct

    # HyperEVM Yield Stack health & net APR (gated by hl_hyperevm_defi peg & frontier_persistence LTV/health)
    evm_snap = _read_json(data_root / "hl_hyperevm_defi" / "snapshot.json") or {}
    fh_snap = _read_json(data_root / "hl_frontier_history" / "latest_summary.json") or {}
    evm_chain = (evm_snap.get("chain") or {}) if isinstance(evm_snap.get("chain"), dict) else evm_snap
    peg_disc_bps = abs(_f(evm_chain.get("usdt0_peg_discount_bps"), 0.0))
    peg_healthy = peg_disc_bps <= 50.0
    if evm_snap.get("peg_healthy") is False or fh_snap.get("peg_healthy") is False or fh_snap.get("evm_healthy") is False or fh_snap.get("ltv_breach") is True:
        peg_healthy = False
    ys_strategies = [
        s for s in ((ys.get("strategies") or []) if isinstance(ys, dict) else [])
        if isinstance(s, dict)
        and str(s.get("rate_type") or "").lower() != "benchmark"
        and _f(s.get("net_deposit_apr_pct"), 0.0) > 0.0
        and (s.get("liq_buffer_pct") is None or _f(s.get("liq_buffer_pct"), 0.0) >= 20.0)
    ]
    ys_apr = max((_f(s.get("net_deposit_apr_pct")) for s in ys_strategies), default=0.0)
    ys_healthy = bool(peg_healthy and ys_strategies and ys_apr > 0.0)

    out["tier0_lending_reserve"] = {
        "active": True,
        "apr_pct": round(tier0_apr, 2),
        "yield_stack_apr_pct": round(ys_apr, 2),
        "yield_stack_healthy": ys_healthy,
        "leverage": 1.0,
        "deployed_frac": 1.0,
        "returns": [],
        "venue": "HyperEVM Lending (Morpho/Felix)",
    }
    out["hlp_savings_reserve"] = {
        "active": True,
        "apr_pct": round(hlp_apr, 2),
        "leverage": 1.0,
        "deployed_frac": 1.0,
        "returns": [],
        "venue": "HyperCore HLP Vault",
    }
    _ticks_by_sleeve = {
        "spot_perp_paper": data_root / "hl_spot_perp_paper" / "ticks.parquet",
        "cross_dex_paper": data_root / "hl_cross_dex_paper" / "ticks.parquet",
        "cex_dex_paper": data_root / "hl_cex_dex_paper" / "ticks.parquet",
        "hip3_paper": data_root / "hl_hip3_paper" / "ticks.parquet",
        "boros_paper": data_root / "hl_boros_paper" / "ticks.parquet",
        "micro_alpha_paper": data_root / "hl_micro_alpha_paper" / "ticks.parquet",
        "metamodel_paper": data_root / "hl_metamodel" / "ticks.parquet",
        "mm_as_sleeve": data_root / "hl_mm_testnet" / "ticks.parquet",
    }
    for s_name, t_path in _ticks_by_sleeve.items():
        if s_name in out and "trailing_dd_pct" not in out[s_name]:
            out[s_name]["trailing_dd_pct"] = _read_sleeve_trailing_dd_pct(t_path)
    return out


def ledoit_wolf_shrink_cov(returns_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrink sample covariance toward its diagonal target using Ledoit-Wolf (2004).

    Applies a short-sample floor ``delta >= max(0.5, 1 - T / 14)`` when ``T < 14``
    so 4-5 day windows cannot produce degenerate 0.999+ cross-sleeve collinearity.
    """
    x = np.asarray(returns_matrix, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        return np.zeros((0, 0), dtype=float), 1.0
    t_obs, p_dim = x.shape
    if t_obs < 2:
        diag_var = np.ones(p_dim, dtype=float) * 1e-4
        return np.diag(diag_var), 1.0

    xc = x - np.mean(x, axis=0, keepdims=True)
    sample_cov = (xc.T @ xc) / float(t_obs)
    diag_target = np.diag(np.diag(sample_cov))

    # Ledoit-Wolf optimal shrinkage toward diagonal target F = diag(S)
    x2 = xc * xc
    phi_mat = (x2.T @ x2) / float(t_obs) - sample_cov * sample_cov
    # Exclude diagonal from pi_hat / gamma_hat since target matches diagonal
    np.fill_diagonal(phi_mat, 0.0)
    pi_hat = float(np.sum(phi_mat))
    diff_mat = sample_cov - diag_target
    gamma_hat = float(np.sum(diff_mat * diff_mat))
    if gamma_hat <= 1e-18 or not math.isfinite(gamma_hat):
        delta = 1.0
    else:
        kappa = pi_hat / gamma_hat
        delta = max(0.0, min(1.0, kappa / float(t_obs)))
    if t_obs < 14:
        delta = max(delta, max(0.5, 1.0 - float(t_obs) / 14.0))
    shrunk = (1.0 - delta) * sample_cov + delta * diag_target
    return shrunk, round(delta, 4)


def ledoit_wolf_shrink_corr(returns_df: pd.DataFrame) -> tuple[dict[str, dict[str, float]], float]:
    """Compute a Ledoit-Wolf shrunk correlation matrix from a DataFrame of sleeve returns."""
    if returns_df is None or returns_df.empty or returns_df.shape[1] < 2:
        return {}, 1.0
    clean = returns_df.dropna(how="any")
    if len(clean) < 2:
        clean = returns_df.fillna(0.0)
    if len(clean) < 2:
        return {}, 1.0
    cols = [str(c) for c in clean.columns]
    shrunk_cov, delta = ledoit_wolf_shrink_cov(clean.to_numpy(dtype=float))
    stds = np.sqrt(np.maximum(np.diag(shrunk_cov), 1e-18))
    denom = np.outer(stds, stds)
    corr_mat = np.divide(shrunk_cov, denom, out=np.eye(len(cols)), where=denom > 1e-18)
    np.fill_diagonal(corr_mat, 1.0)
    corr_mat = np.clip(corr_mat, -1.0, 1.0)
    out: dict[str, dict[str, float]] = {}
    for i, c1 in enumerate(cols):
        out[c1] = {}
        for j, c2 in enumerate(cols):
            val = float(corr_mat[i, j])
            if math.isfinite(val):
                out[c1][c2] = round(val, 4)
    return out, delta


def _sleeve_sharpe_and_vol(
    rets: list[float],
    *,
    periods_per_year: float = 2190.0,
    dt_hours: list[float] | None = None,
) -> tuple[float, float]:
    """Annualized Sharpe and volatility from sleeve tick returns.

    With ``dt_hours`` (irregular ticks): drift = sum(r) / sum(dt) per hour and volatility =
    std(r / sqrt(dt)) per sqrt-hour, each annualized over 8760 h, so neither depends on tick
    cadence. Without it, returns are treated as regular 4h ticks (2190 = 365 * 6).
    """
    if len(rets) < 3:
        return 0.0, 0.05
    arr = np.asarray(rets, dtype=float)
    if dt_hours is not None and len(dt_hours) == len(rets):
        dts = np.maximum(np.asarray(dt_hours, dtype=float), 1e-6)
        hours_per_year = 8760.0
        mean_h = float(arr.sum() / dts.sum())
        resid = (arr - mean_h * dts) / np.sqrt(dts)
        vol = float(np.std(resid, ddof=1)) * math.sqrt(hours_per_year)
        mean = mean_h * hours_per_year
        if vol <= 1e-8:
            return 0.0, 0.05
        return mean / vol, max(vol, 0.01)
    vol = float(np.std(arr, ddof=1)) * math.sqrt(periods_per_year)
    mean = float(np.mean(arr)) * periods_per_year
    if vol <= 1e-8:
        return 0.0, 0.05
    return mean / vol, max(vol, 0.01)


def compute_autopilot_target_weights(
    sleeves: dict[str, dict[str, Any]],
    *,
    cta_active: bool = True,
    cfg: AutopilotConfig = AutopilotConfig(),
) -> dict[str, float]:
    """Compute Neutral-Autopilot-style target weights honoring hard risk & diversification bounds."""
    cta_w = cfg.max_directional_weight if cta_active else 0.0
    mn_candidates = [
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "mm_as_sleeve",
        "metamodel_paper",
    ]

    eligible_mn: list[str] = []
    sharpe_map: dict[str, float] = {}
    vol_map: dict[str, float] = {}

    for name in mn_candidates:
        info = sleeves.get(name)
        if not info or not info.get("active"):
            continue
        rets = list(info.get("returns") or [])
        dts = list(info.get("returns_dt_hours") or []) or None
        sh, vol = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
        sharpe_map[name] = sh
        vol_map[name] = vol
        if name == "metamodel_paper":
            # Observation-only safeguard: allocate only if proven live positive Sharpe over >= 2x opt window
            if len(rets) < max(12, cfg.min_history_ticks_for_opt) or sh < cfg.min_metamodel_sharpe:
                continue
        if name == "mm_as_sleeve":
            if (
                int(_f(info.get("fills_count"))) < cfg.min_mm_fills_for_alloc
                or _f(info.get("avg_markout_bps")) <= 0.0
            ):
                continue
        if cfg.enforce_readiness_caps:
            pos_cnt = int(_f(info.get("positions_count"), 0.0))
            if name in ("boros_paper", "micro_alpha_paper"):
                ticks_cnt = int(_f(info.get("ticks"), len(rets)))
                if pos_cnt == 0 and ticks_cnt == 0:
                    continue
            tier = str(info.get("readiness_tier") or "").strip().lower()
            rc_val = info.get("readiness_cap_weight")
            is_obs = (
                tier == "observation"
                or (rc_val is not None and float(rc_val) <= 0.0)
                or "obs" in SLEEVE_CATEGORY.get(name, "").lower()
            )
            if is_obs and pos_cnt == 0:
                if not (name == "stat_arb_paper" and cfg.min_stat_arb_weight > 0.0):
                    continue
        eligible_mn.append(name)

    def _split_reserve(total_res_w: float) -> tuple[float, float]:
        res = max(0.0, total_res_w)
        hlp_cap = min(cfg.max_hlp_reserve_weight, cfg.target_hlp_reserve_weight)
        hlp_w = min(hlp_cap, max(0.0, res - cfg.min_tier0_reserve_weight))
        tier0_w = max(0.0, res - hlp_w)
        return tier0_w, hlp_w

    if not eligible_mn:
        tier0_w, hlp_w = _split_reserve(1.0 - cta_w)
        return {
            "spot_perp_paper": 0.0,
            "cross_dex_paper": 0.0,
            "cex_dex_paper": 0.0,
            "stat_arb_paper": 0.0,
            "hip3_paper": 0.0,
            "boros_paper": 0.0,
            "micro_alpha_paper": 0.0,
            "mm_as_sleeve": 0.0,
            "metamodel_paper": 0.0,
            "tier0_lending_reserve": round(tier0_w, 4),
            "hlp_savings_reserve": round(hlp_w, 4),
            "crisis_cta": round(cta_w, 4),
        }

    # Reserve share: at least target_reserve_weight (and never below min_reserve_weight or min_tier0_reserve_weight),
    # growing automatically if few market-neutral sleeves are active so single-sleeve cap holds.
    eff_reserve_floor = max(cfg.target_reserve_weight, cfg.min_reserve_weight, cfg.min_tier0_reserve_weight)
    max_mn_total = min(1.0 - cta_w - eff_reserve_floor, len(eligible_mn) * cfg.max_single_sleeve_weight)
    mn_budget = max(0.0, max_mn_total)
    reserve_w = max(cfg.min_reserve_weight, cfg.min_tier0_reserve_weight, 1.0 - cta_w - mn_budget)

    # Check if >= 2 sleeves have enough live tick history (and calendar days) for shrinkage risk-parity optimization
    with_hist: list[str] = []
    for n in eligible_mn:
        rets_n = sleeves[n].get("returns") or []
        dts_n = sleeves[n].get("returns_dt_hours") or []
        hist_days = (sum(float(d) for d in dts_n) / 24.0) if dts_n else (len(rets_n) / 6.0)
        if len(rets_n) >= cfg.min_history_ticks_for_opt and (cfg.min_risk_parity_days <= 0.0 or hist_days >= cfg.min_risk_parity_days):
            with_hist.append(n)
    raw: dict[str, float] = {}
    if len(with_hist) >= 2:
        shrunk_vol_map: dict[str, float] = {}
        if cfg.use_ledoit_wolf_shrinkage:
            min_len = min(len(sleeves[n].get("returns") or []) for n in with_hist)
            if min_len >= 2:
                mat = np.column_stack([np.asarray((sleeves[n].get("returns") or [])[-min_len:], dtype=float) for n in with_hist])
                shrunk_cov, _ = ledoit_wolf_shrink_cov(mat)
                inv_cov = np.linalg.pinv(shrunk_cov + np.eye(len(with_hist)) * 1e-8)
                ones = np.ones(len(with_hist), dtype=float)
                raw_mv = np.maximum(inv_cov @ ones, 0.0)
                if float(np.sum(raw_mv)) > 1e-12:
                    raw_mv = raw_mv / float(np.sum(raw_mv))
                    for idx_w, n_w in enumerate(with_hist):
                        shrunk_vol_map[n_w] = float(raw_mv[idx_w])
        for n in eligible_mn:
            prior = max(DEFAULT_BASE_WEIGHTS.get(n, 0.15), 0.05)
            pos_cnt = int(sleeves[n].get("positions_count", 0) or 0)
            if n in with_hist and pos_cnt > 0:
                if n in shrunk_vol_map:
                    tilt = max(0.25, min(2.5, 1.0 + 0.25 * sharpe_map[n]))
                    raw[n] = 0.5 * prior + 0.5 * (shrunk_vol_map[n] * tilt)
                else:
                    inv_vol = min(1.0 / max(vol_map[n], 0.02), 25.0)
                    # Positive Sharpe multiplier (0.25 floor if slightly negative so diversification survives noise)
                    tilt = max(0.25, min(2.5, 1.0 + 0.25 * sharpe_map[n]))
                    raw[n] = 0.5 * prior + 0.5 * (inv_vol * tilt / 20.0)
            else:
                raw[n] = prior
    else:
        for n in eligible_mn:
            raw[n] = max(DEFAULT_BASE_WEIGHTS.get(n, 0.15), 0.05)

    internal_hlp_share = max(0.0, min(1.0, _f((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))

    # Normalize & iteratively water-fill clip to per-sleeve cap (preserving already-capped sleeves)
    def _sleeve_cap(name: str) -> float:
        base_cap = cfg.max_single_sleeve_weight
        if name == "mm_as_sleeve":
            base_cap = min(base_cap, cfg.max_mm_sleeve_weight)
        elif name == "boros_paper":
            base_cap = min(base_cap, 0.10)
        elif name == "micro_alpha_paper":
            base_cap = min(base_cap, 0.05)
        if name == "spot_perp_paper" and internal_hlp_share > 1e-6:
            base_cap = min(base_cap, cfg.max_hlp_reserve_weight / max(internal_hlp_share, 1e-6))
        if cfg.enforce_readiness_caps:
            rc = sleeves.get(name, {}).get("readiness_cap_weight")
            if rc is not None:
                base_cap = min(base_cap, max(0.0, float(rc)))
        if cfg.enable_sleeve_dd_brake:
            dd = _f(sleeves.get(name, {}).get("trailing_dd_pct"))
            if dd >= cfg.sleeve_dd_stop_pct:
                base_cap = 0.0
            elif dd >= cfg.sleeve_dd_warn_pct:
                base_cap = base_cap * 0.5
        return base_cap

    tot = sum(raw.values()) or 1.0
    mn_weights = {n: raw[n] / tot * mn_budget for n in eligible_mn}
    capped: set[str] = set()
    for _ in range(10):
        over = [n for n, w in mn_weights.items() if n not in capped and w > _sleeve_cap(n) + 1e-9]
        if not over:
            break
        excess = sum(mn_weights[n] - _sleeve_cap(n) for n in over)
        for n in over:
            mn_weights[n] = _sleeve_cap(n)
            capped.add(n)
        under = [n for n in mn_weights if n not in capped]
        if not under:
            reserve_w += excess
            break
        u_sum = sum(mn_weights[n] for n in under)
        for n in under:
            share = (mn_weights[n] / u_sum) if u_sum > 0 else (1.0 / len(under))
            mn_weights[n] += excess * share

    tier0_w, hlp_w = _split_reserve(reserve_w)
    final = {
        "spot_perp_paper": 0.0,
        "cross_dex_paper": 0.0,
        "cex_dex_paper": 0.0,
        "stat_arb_paper": 0.0,
        "hip3_paper": 0.0,
        "boros_paper": 0.0,
        "micro_alpha_paper": 0.0,
        "mm_as_sleeve": 0.0,
        "metamodel_paper": 0.0,
        "tier0_lending_reserve": tier0_w,
        "hlp_savings_reserve": hlp_w,
        "crisis_cta": cta_w,
    }
    for n, w in mn_weights.items():
        final[n] = w

    idle_sweep_on = cfg.enable_idle_sleeve_hlp_sweep or cfg.enable_idle_sleeve_lending_sweep
    total_res_now = final["tier0_lending_reserve"] + final["hlp_savings_reserve"]
    if idle_sweep_on and total_res_now < cfg.max_idle_reserve_weight:
        room = max(0.0, cfg.max_idle_reserve_weight - total_res_now)
        for n in sorted(
            mn_weights.keys(),
            key=lambda k: max(0.0, min(1.0, _f(sleeves.get(k, {}).get("deployed_frac"), 1.0))),
        ):
            if room <= 1e-6:
                break
            dep_f = max(0.0, min(1.0, _f(sleeves.get(n, {}).get("deployed_frac"), 1.0)))
            min_retained = max(0.01, final[n] * dep_f)
            if n == "stat_arb_paper" and cfg.min_stat_arb_weight > 0.0:
                sa_info = sleeves.get("stat_arb_paper") or {}
                sa_healthy = _f(sa_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
                    _f(sa_info.get("equity_usd"), 1.0) >= _f(sa_info.get("starting_capital_usd"), 1.0) * 0.98
                )
                if sa_healthy:
                    min_retained = max(min_retained, min(cfg.min_stat_arb_weight, _sleeve_cap("stat_arb_paper")))
            if (cfg.sweep_all_idle_cash or dep_f < cfg.idle_sleeve_max_deployed_frac) and final[n] > min_retained:
                sweep_frac = 1.0 if cfg.sweep_all_idle_cash else cfg.idle_sleeve_sweep_fraction
                sweep_w = min(room, final[n] * (1.0 - dep_f) * sweep_frac, final[n] - min_retained)
                if sweep_w > 0.005:
                    final[n] -= sweep_w
                    sp_after = final["spot_perp_paper"]
                    direct_hlp_cap_now = max(0.0, cfg.max_hlp_reserve_weight - sp_after * internal_hlp_share)
                    if cfg.enable_idle_sleeve_hlp_sweep and final["hlp_savings_reserve"] < direct_hlp_cap_now:
                        hlp_add = min(sweep_w, max(0.0, direct_hlp_cap_now - final["hlp_savings_reserve"]))
                        final["hlp_savings_reserve"] += hlp_add
                        final["tier0_lending_reserve"] += max(0.0, sweep_w - hlp_add)
                    else:
                        final["tier0_lending_reserve"] += sweep_w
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

    # Controlled HyperEVM Yield Stack (<= max_yield_stack_weight) from idle treasury cash above min_tier0_reserve_weight
    if cfg.max_yield_stack_weight > 0.0:
        t0_info = sleeves.get("tier0_lending_reserve") or {}
        ys_healthy = bool(t0_info.get("yield_stack_healthy", False))
        ys_apr = _f(t0_info.get("yield_stack_apr_pct"), 0.0)
        t0_apr = _f(t0_info.get("apr_pct"), cfg.default_tier0_lending_apr_pct)
        if ys_healthy and ys_apr > max(cfg.yield_stack_min_apr_pct, t0_apr):
            idle_treasury = max(0.0, final["tier0_lending_reserve"] - cfg.min_tier0_reserve_weight)
            ys_w = min(cfg.max_yield_stack_weight, idle_treasury)
            if ys_w > 0.005:
                final["tier0_lending_reserve"] -= ys_w
                final["hyperevm_yield_stack"] = ys_w

    # Enforce healthy stat_arb_paper minimum allocation floor when configured
    if cfg.min_stat_arb_weight > 0.0 and "stat_arb_paper" in eligible_mn:
        sa_info = sleeves.get("stat_arb_paper") or {}
        sa_healthy = _f(sa_info.get("trailing_dd_pct")) < cfg.sleeve_dd_stop_pct and (
            _f(sa_info.get("equity_usd"), 1.0) >= _f(sa_info.get("starting_capital_usd"), 1.0) * 0.98
        )
        sa_floor = min(cfg.min_stat_arb_weight, _sleeve_cap("stat_arb_paper"))
        if sa_healthy and final["stat_arb_paper"] < sa_floor - 1e-6:
            need_sa = sa_floor - final["stat_arb_paper"]
            take_t0 = min(need_sa, max(0.0, final["tier0_lending_reserve"] - cfg.min_tier0_reserve_weight))
            final["tier0_lending_reserve"] -= take_t0
            final["stat_arb_paper"] += take_t0
            need_sa -= take_t0
            if need_sa > 1e-6:
                other_mn = [n for n in eligible_mn if n != "stat_arb_paper" and final.get(n, 0.0) > 0.01]
                other_tot = sum(final[n] for n in other_mn)
                if other_tot > 1e-6:
                    for n in other_mn:
                        cut = min(final[n] - 0.01, need_sa * (final[n] / other_tot))
                        final[n] -= cut
                        final["stat_arb_paper"] += cut

    # Enforce Tier-0 reserve ceiling (JIT Margin Sweep) when max_tier0_reserve_weight < 1.0
    eff_tier0_cap = max(cfg.min_tier0_reserve_weight, cfg.max_tier0_reserve_weight)
    if cfg.max_tier0_reserve_weight < 1.0 and final["tier0_lending_reserve"] > eff_tier0_cap + 1e-6:
        excess_t0 = final["tier0_lending_reserve"] - eff_tier0_cap
        final["tier0_lending_reserve"] = eff_tier0_cap
        hlp_room = max(0.0, direct_hlp_cap - final["hlp_savings_reserve"])
        if hlp_room > 1e-6 and excess_t0 > 1e-6:
            add_hlp = min(excess_t0, hlp_room)
            final["hlp_savings_reserve"] += add_hlp
            excess_t0 -= add_hlp
        if cfg.max_yield_stack_weight > 0.0 and excess_t0 > 1e-6:
            t0_info = sleeves.get("tier0_lending_reserve") or {}
            if bool(t0_info.get("yield_stack_healthy", False)):
                cur_ys = final.get("hyperevm_yield_stack", 0.0)
                ys_room = max(0.0, cfg.max_yield_stack_weight - cur_ys)
                if ys_room > 1e-6:
                    add_ys = min(excess_t0, ys_room)
                    final["hyperevm_yield_stack"] = cur_ys + add_ys
                    excess_t0 -= add_ys
        if excess_t0 > 1e-6 and eligible_mn:
            for n in sorted(eligible_mn, key=lambda k: -final.get(k, 0.0)):
                if excess_t0 <= 1e-6:
                    break
                cap_n = _sleeve_cap(n)
                room_n = max(0.0, cap_n - final[n])
                if room_n > 1e-6:
                    add_n = min(excess_t0, room_n)
                    final[n] += add_n
                    excess_t0 -= add_n
        if excess_t0 > 1e-6:
            final["tier0_lending_reserve"] += excess_t0

    # Clean final sum == 1.0 (absorb rounding residual in tier0_lending_reserve unless that breaches min_tier0_reserve_weight)
    s_tot = sum(final.values()) or 1.0
    final = {k: round(v / s_tot, 4) for k, v in final.items()}
    diff = round(1.0 - sum(final.values()), 4)
    if diff != 0.0:
        cand_tier0 = round(final["tier0_lending_reserve"] + diff, 4)
        if cand_tier0 >= cfg.min_tier0_reserve_weight - 1e-9 or not eligible_mn:
            final["tier0_lending_reserve"] = cand_tier0
        else:
            largest_mn = max(eligible_mn, key=lambda n: final.get(n, 0.0))
            final[largest_mn] = round(max(0.0, final[largest_mn] + diff), 4)
    return final


# --------------------------------------------------------------------------- Master Tick Engine


def _fee_period_key(ts_ms: int, mode: str) -> str:
    d = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if mode == "month":
        return f"{d.year}-{d.month:02d}"
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def _load_or_init_autopilot_state(state_path: Path, cfg: AutopilotConfig) -> dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("sleeve_allocations_usd", {})
        st.setdefault("last_sleeve_equities", {})
        st.setdefault("cta_state", {"weights": {}, "last_closes": {}, "cum_pnl_usd": 0.0, "cum_cost_usd": 0.0})
        st.setdefault("rebalances_count", 0)
        st.setdefault("nav_guard_triggers", 0)
        st.setdefault("cum_tier0_lending_yield_usd", 0.0)
        st.setdefault("tier0_lending_first_ts_ms", 0)
        st.setdefault("sleeve_cum_pnl_usd", {})
        st.setdefault("rebalance_reasons", {})
        st.setdefault("cum_turnover_usd", 0.0)
        alloc = st.get("sleeve_allocations_usd")
        if (
            isinstance(alloc, dict)
            and "hlp_savings_reserve" in alloc
            and "tier0_lending_reserve" not in alloc
        ):
            old_hlp = max(0.0, _f(alloc.get("hlp_savings_reserve")))
            tot = sum(max(0.0, _f(v)) for v in alloc.values())
            if tot <= 0.0:
                tot = max(1.0, _f(st.get("gross_equity_usd"), cfg.starting_capital_usd))
            hlp_cap_usd = round(tot * cfg.max_hlp_reserve_weight, 2)
            new_hlp = round(min(old_hlp, hlp_cap_usd), 2)
            new_tier0 = round(max(0.0, old_hlp - new_hlp), 2)
            alloc["hlp_savings_reserve"] = new_hlp
            alloc["tier0_lending_reserve"] = new_tier0
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "gross_equity_usd": cfg.starting_capital_usd,
        "net_equity_usd": cfg.starting_capital_usd,
        "gross_share_price": 1.0,
        "net_share_price": 1.0,
        "hwm_net_share_price": 1.0,
        "gross_return_pct": 0.0,
        "net_return_pct": 0.0,
        "cum_mgmt_fee_usd": 0.0,
        "cum_perf_fee_usd": 0.0,
        "cum_rebalance_cost_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "tier0_lending_first_ts_ms": 0,
        "last_tick_ms": 0,
        "sleeve_allocations_usd": {},
        "last_sleeve_equities": {},
        "cta_state": {
            "weights": {},
            "last_closes": {},
            "cum_pnl_usd": 0.0,
            "cum_cost_usd": 0.0,
        },
        "rebalances_count": 0,
        "nav_guard_triggers": 0,
        "sleeve_cum_pnl_usd": {},
        "rebalance_reasons": {},
        "cum_turnover_usd": 0.0,
    }


def _heal_legacy_single_period_perf_fee(
    state: dict[str, Any],
    *,
    ticks_path: Path,
    state_path: Path,
    cfg: AutopilotConfig,
) -> None:
    """One-time self-heal for persistent ``hl-data`` ledgers that accrued pre-PR37 intra-tick perf fees.

    If Autopilot uses quarterly/monthly crystallization, has not yet run this migration, and zero
    period boundaries have ever been crossed (all recorded ticks lie in one period, e.g. ``2026-Q4``,
    or no ticks exist yet while ``gross_share_price < 1.0`` and ``hwm_net_share_price <= 1.005``),
    any persisted ``cum_perf_fee_usd > 0`` / ratcheted ``hwm_net_share_price > 1.0`` came from legacy
    per-tick crystallization and is refunded into ``pre_perf_net_equity_usd`` / ``net_equity_usd``.
    """
    if state.get("perf_fee_migrated_v2"):
        return
    cryst_mode = str(cfg.perf_fee_crystallization or state.get("perf_fee_crystallization") or "quarter").lower()
    if cryst_mode not in ("quarter", "month"):
        state["perf_fee_migrated_v2"] = True
        return
    legacy_fee = max(0.0, _f(state.get("cum_perf_fee_usd")))
    cur_hwm = _f(state.get("hwm_net_share_price"), 1.0)
    if legacy_fee <= 0.0 and cur_hwm <= 1.0:
        state["perf_fee_migrated_v2"] = True
        return

    distinct_periods: set[str] = set()
    last_ms = int(state.get("last_tick_ms", 0) or 0)
    if last_ms > 0:
        distinct_periods.add(_fee_period_key(last_ms, cryst_mode))
    ticks_df: pd.DataFrame | None = None
    if ticks_path.is_file():
        try:
            ticks_df = pd.read_parquet(ticks_path)
            ts_col = next((c for c in ("tick_ms", "ts_ms") if c in ticks_df.columns), None)
            if ts_col is not None:
                for raw_t in pd.to_numeric(ticks_df[ts_col], errors="coerce").dropna().tolist():
                    if int(raw_t) > 0:
                        distinct_periods.add(_fee_period_key(int(raw_t), cryst_mode))
        except Exception:
            ticks_df = None

    single_period_verified = (ticks_df is not None and len(distinct_periods) <= 1) or (
        ticks_df is None
        and len(distinct_periods) <= 1
        and _f(state.get("gross_share_price"), 1.0) < 1.0
        and cur_hwm <= 1.005
    )
    if not single_period_verified:
        state["perf_fee_migrated_v2"] = True
        return

    start_cap_m = max(1.0, _f(state.get("starting_capital_usd"), cfg.starting_capital_usd))
    cur_accrued = max(0.0, _f(state.get("accrued_perf_fee_usd")))
    cur_net = _f(state.get("net_equity_usd"), start_cap_m)
    raw_pre_perf = _f(state.get("pre_perf_net_equity_usd"), cur_net + cur_accrued)
    healed_pre_perf = round(raw_pre_perf + legacy_fee, 4)
    healed_accrued = (
        round(max(0.0, (healed_pre_perf / start_cap_m - 1.0) * start_cap_m * (cfg.perf_fee_pct / 100.0)), 4)
        if cfg.perf_fee_pct > 0
        else 0.0
    )
    healed_net = round(healed_pre_perf - healed_accrued, 2)
    healed_net_share = round(healed_net / start_cap_m, 6)

    state.update(
        {
            "cum_perf_fee_usd": 0.0,
            "hwm_net_share_price": 1.0,
            "pre_perf_net_equity_usd": healed_pre_perf,
            "accrued_perf_fee_usd": healed_accrued,
            "net_equity_usd": healed_net,
            "net_share_price": healed_net_share,
            "net_return_pct": round((healed_net_share - 1.0) * 100.0, 4),
            "perf_fee_migrated_v2": True,
        }
    )
    if ticks_df is not None and not ticks_df.empty and legacy_fee > 0.0 and "net_equity_usd" in ticks_df.columns:
        try:
            fixed_df = ticks_df.copy()
            net_series = pd.to_numeric(fixed_df["net_equity_usd"], errors="coerce")
            eq_col_name = "equity_usd" if "equity_usd" in fixed_df.columns else ("gross_equity_usd" if "gross_equity_usd" in fixed_df.columns else None)
            eq_series = pd.to_numeric(fixed_df[eq_col_name], errors="coerce") if eq_col_name else net_series
            perf_rate = max(0.0, float(cfg.perf_fee_pct) / 100.0)
            if "perf_fee_usd" in fixed_df.columns:
                cum_deducted = pd.to_numeric(fixed_df["perf_fee_usd"], errors="coerce").fillna(0.0).clip(lower=0.0).cumsum()
                fixed_df["perf_fee_usd"] = 0.0
            else:
                fee_gap = (eq_series - net_series).clip(lower=0.0).fillna(0.0)
                run_max_eq = eq_series.cummax().fillna(start_cap_m)
                est_peak_fee = ((run_max_eq - start_cap_m + 0.01).clip(lower=0.0) * perf_rate).where(
                    run_max_eq > start_cap_m, 0.0
                )
                raw_ded = np.minimum(legacy_fee, np.minimum(fee_gap, est_peak_fee))
                cum_deducted = np.minimum(fee_gap, pd.Series(raw_ded, index=fixed_df.index, dtype=float).cummax())
            pre_perf_col = net_series + cum_deducted
            accrued_col = ((pre_perf_col - start_cap_m).clip(lower=0.0) * perf_rate) if perf_rate > 0.0 else 0.0
            healed_col = (pre_perf_col - accrued_col).round(2)
            fixed_df["net_equity_usd"] = healed_col
            if "net_share_price" in fixed_df.columns:
                fixed_df["net_share_price"] = (healed_col / start_cap_m).round(6)
            if "net_return_pct" in fixed_df.columns:
                fixed_df["net_return_pct"] = ((healed_col / start_cap_m - 1.0) * 100.0).round(4)
            tmp_tp = ticks_path.with_name(f".{ticks_path.name}.{os.getpid()}.{time.time_ns()}.tmp.parquet")
            fixed_df.to_parquet(tmp_tp, index=False)
            tmp_tp.replace(ticks_path)
        except Exception:
            pass
    if state_path.is_file():
        _write_json_atomic(state_path, state)


def run_autopilot_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    state_dir: Path | None = None,
    cfg: AutopilotConfig = AutopilotConfig(),
    now_ms: int | None = None,
    daily_closes: dict[str, list[float]] | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, Any]:
    """Run one idempotent Neutral-Autopilot multi-strategy portfolio tick with deadband rebalancing."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out_dir = state_dir or (data_root / "hl_autopilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    ticks_path = out_dir / "ticks.parquet"
    rebal_path = out_dir / "rebalances.parquet"

    state = _load_or_init_autopilot_state(state_path, cfg)
    _heal_legacy_single_period_perf_fee(state, ticks_path=ticks_path, state_path=state_path, cfg=cfg)
    if _f(state.get("cum_turnover_usd")) <= 0.0 and rebal_path.is_file():
        try:
            _rdf = pd.read_parquet(rebal_path)
            if not _rdf.empty:
                _t_sum = 0.0
                for _rec in _rdf.to_dict(orient="records"):
                    _tu = _rec.get("turnover_usd")
                    if _tu is not None and math.isfinite(_f(_tu, float("nan"))):
                        _t_sum += max(0.0, _f(_tu))
                    else:
                        _t_sum += max(0.0, (_f(_rec.get("turnover_pct")) / 100.0) * _f(_rec.get("gross_equity_usd")))
                if _t_sum > 0.0:
                    state["cum_turnover_usd"] = round(_t_sum, 2)
        except Exception:
            pass
    last_ms = int(state.get("last_tick_ms", 0) or 0)
    if last_ms <= 0:
        state["sleeve_pnl_backfill_v1"] = True
    elif not state.get("sleeve_pnl_backfill_v1"):
        try:
            from hl_quant.hl_telemetry_diagnostics import _reconstruct_historical_sleeve_pnl

            _reb_df = pd.read_parquet(rebal_path) if rebal_path.is_file() else None
            _hist_pnl = _reconstruct_historical_sleeve_pnl(data_root, state, _reb_df)
            _cur_spnl = dict(state.get("sleeve_cum_pnl_usd") or {})
            for _sk, _sv in _hist_pnl.items():
                if abs(_f(_cur_spnl.get(_sk))) < 1e-6 and abs(_sv) >= 1e-6:
                    _cur_spnl[_sk] = round(_sv, 4)
            state["sleeve_cum_pnl_usd"] = _cur_spnl
            state["sleeve_pnl_backfill_v1"] = True
        except Exception:
            pass
    last_clamped_ms = int(state.get("last_clamped_ms", 0) or 0)
    if last_ms > 0 and cfg.min_tick_spacing_min > 0 and 0 <= ts_ms - last_ms < cfg.min_tick_spacing_min * 60_000:
        return {"state": state, "status": "duplicate_tick_skipped"}
    if (
        bool(state.get("nav_guard_pending_ms"))
        and last_clamped_ms > 0
        and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
    if cfg.default_tier0_lending_apr_pct == 5.0 and cfg.tier0_lending_min_tvl_usd == 1_000_000.0:
        sleeves = collect_desk_sleeve_metrics(data_root, default_hlp_apr_pct=cfg.default_hlp_apr_pct)
        if cfg.default_hlp_apr_pct == 0.0 and not (data_root / "hl_hyperevm_yield_stack" / "snapshot.json").is_file():
            if "tier0_lending_reserve" in sleeves:
                sleeves["tier0_lending_reserve"]["apr_pct"] = 0.0
    else:
        sleeves = collect_desk_sleeve_metrics(
            data_root,
            default_hlp_apr_pct=cfg.default_hlp_apr_pct,
            default_tier0_lending_apr_pct=cfg.default_tier0_lending_apr_pct,
            tier0_lending_min_tvl_usd=cfg.tier0_lending_min_tvl_usd,
        )

    if cfg.enforce_readiness_caps:
        try:
            from hl_quant import hl_analytics_risk as _ar

            analytics_payload = _ar.build_desk_analytics_payload(data_root)
            _id_to_sleeve = {
                "spot_perp": "spot_perp_paper",
                "cross_dex": "cross_dex_paper",
                "cex_dex_paper": "cex_dex_paper",
                "stat_arb_paper": "stat_arb_paper",
                "hip3_paper": "hip3_paper",
                "boros_paper": "boros_paper",
                "micro_alpha_paper": "micro_alpha_paper",
                "metamodel": "metamodel_paper",
            }
            for s_row in (
                analytics_payload.get("leaderboard")
                or analytics_payload.get("strategy_readiness")
                or analytics_payload.get("strategies")
                or []
            ):
                if not isinstance(s_row, dict):
                    continue
                sl_name = _id_to_sleeve.get(str(s_row.get("id") or ""))
                rd = s_row.get("readiness") if isinstance(s_row.get("readiness"), dict) else s_row
                if sl_name and sl_name in sleeves and isinstance(rd, dict):
                    if rd.get("recommended_cap_weight_pct") is not None:
                        sleeves[sl_name]["readiness_cap_weight"] = max(
                            0.0, float(rd["recommended_cap_weight_pct"]) / 100.0
                        )
                    if rd.get("tier") is not None:
                        sleeves[sl_name]["readiness_tier"] = str(rd["tier"])
        except Exception:
            pass

    own_client = client is None and daily_closes is None
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    live_marks: dict[str, float] = {}
    try:
        if daily_closes is None:
            assert http_client is not None
            # Fetch >=370 completed UTC days so `hl_benchmarks/daily_closes.json` covers full YTD & 1Y,
            # while CTA TSMOM slices the trailing 60 completed daily closes below.
            cta_coins: list[str] = list(CTA_UNIVERSE)
            if cfg.enable_cta_hip3_equities and cfg.cta_hip3_equity_symbols:
                h3_snap = _read_json(data_root / "hl_hip3_arb" / "snapshot.json") or {}
                h3_opps = (
                    (h3_snap.get("cross_builder_opps") or h3_snap.get("opportunities"))
                    if isinstance(h3_snap, dict)
                    else None
                )
                want_eq = {s.upper() for s in cfg.cta_hip3_equity_symbols}
                if isinstance(h3_opps, list):
                    for o in h3_opps:
                        if not isinstance(o, dict):
                            continue
                        bs = str(o.get("base_symbol") or "").upper()
                        ss = str(o.get("short_symbol") or "")
                        if bs in want_eq and ss and ss not in cta_coins:
                            cta_coins.append(ss)
            dated_bars = fetch_hypercore_daily_closes_with_dates(
                http_client, tuple(cta_coins), lookback_days=370, now_ms=ts_ms, info_url=info_url
            )
            if dated_bars:
                bench_path = data_root / "hl_benchmarks" / "daily_closes.json"
                existing_bench_doc = _read_json(bench_path) or {}
                existing_benchmarks = (
                    existing_bench_doc.get("benchmarks")
                    if isinstance(existing_bench_doc.get("benchmarks"), dict)
                    else {}
                )
                merged_benchmarks = {**existing_benchmarks, **dated_bars}
                _write_json_atomic(
                    bench_path,
                    {"updated_at_utc": obs_utc, "benchmarks": merged_benchmarks},
                )
            closes_map = {c: [float(p["close"]) for p in pts[-60:]] for c, pts in dated_bars.items() if pts}
            try:
                m_resp = _post_info_with_retry(http_client, info_url, {"type": "allMids"})
                if m_resp is not None and m_resp.status_code == 200 and isinstance(m_resp.json(), dict):
                    for k, v in m_resp.json().items():
                        px = _f(v)
                        if px > 0:
                            live_marks[str(k)] = px
                builder_dexes = sorted({c.split(":", 1)[0] for c in cta_coins if ":" in c})
                for bdex in builder_dexes:
                    b_resp = _post_info_with_retry(http_client, info_url, {"type": "allMids", "dex": bdex})
                    if b_resp is not None and b_resp.status_code == 200 and isinstance(b_resp.json(), dict):
                        for k, v in b_resp.json().items():
                            px = _f(v)
                            if px > 0:
                                live_marks[str(k)] = px
            except Exception:
                pass
        else:
            closes_map = dict(daily_closes)
    finally:
        if own_client and http_client is not None:
            http_client.close()

    prev_ms = int(state.get("last_tick_ms", 0))
    prior_deferred_hours = max(0.0, _f(state.get("nav_guard_deferred_hours")))
    dt_hours = max(0.0, min(cfg.max_accrual_hours, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
    # Time-based accruals (HLP reserve yield, CTA perp carry, mgmt fee) skipped by a NAV-guard clamp
    # are carried forward and applied on the next accepted tick instead of being lost.
    accrual_hours = min(cfg.max_accrual_hours, dt_hours + prior_deferred_hours)
    prev_gross = float(state.get("gross_equity_usd", cfg.starting_capital_usd))
    prev_net = float(state.get("net_equity_usd", cfg.starting_capital_usd))
    start_cap = float(state.get("starting_capital_usd", cfg.starting_capital_usd))

    from hl_quant.hl_circuit_breaker import is_entries_halted
    from hl_quant.hl_portfolio_netting import build_autopilot_netting_snapshot

    cb_halted, cb_halt_reason = is_entries_halted(data_root, now_ms=ts_ms)

    # 1. Update Crisis-Alpha CTA sleeve MTM & target weights
    cta_state = dict(state.get("cta_state") or {})
    prev_cta_w: dict[str, float] = dict(cta_state.get("weights") or {})
    prev_cta_px: dict[str, float] = dict(cta_state.get("last_closes") or {})
    raw_prev_qty = cta_state.get("positions_qty")
    prev_cta_qty: dict[str, float] = (
        {str(k): _f(v) for k, v in raw_prev_qty.items()} if isinstance(raw_prev_qty, dict) else {}
    )
    cta_alloc_prev = max(0.0, _f((state.get("sleeve_allocations_usd") or {}).get("crisis_cta")))

    # Mark with the live mid; if it is unavailable this tick, hold the previous mark (zero return)
    # instead of falling back to a daily close that differs from the live mark the last tick used
    # (which booked a phantom PnL that reversed on the next tick).
    offline_closes = daily_closes is not None
    cta_mark_map = {
        c: float(
            vals[-1]
            if offline_closes  # explicit closes supplied (simulation / backfill): mark with them
            else (live_marks.get(c) or (_f(prev_cta_px.get(c)) if _f(prev_cta_px.get(c)) > 0 else vals[-1]))
        )
        for c, vals in closes_map.items()
        if vals
    }
    for coin in set(prev_cta_w) | set(prev_cta_qty):
        if coin not in cta_mark_map:
            px_live = _f(live_marks.get(coin)) or _f(prev_cta_px.get(coin))
            if px_live > 0:
                cta_mark_map[coin] = float(px_live)

    cta_tick_ret = 0.0
    cta_px_pnl_usd = 0.0
    eff_prev_cta_qty: dict[str, float] = {}
    drifted_cta_w: dict[str, float] = {}
    if prev_ms > 0 and (prev_cta_w or prev_cta_qty):
        for coin in sorted(set(prev_cta_w) | set(prev_cta_qty)):
            p0 = _f(prev_cta_px.get(coin))
            p1 = _f(cta_mark_map.get(coin)) or p0
            if coin in prev_cta_qty:
                q_c = prev_cta_qty[coin]
            elif cta_alloc_prev > 0 and p0 > 0:
                q_c = (cta_alloc_prev * _f(prev_cta_w.get(coin))) / p0
            else:
                q_c = 0.0
            eff_prev_cta_qty[coin] = q_c
            if cta_alloc_prev > 0 and p1 > 0 and p0 > 0:
                cta_px_pnl_usd += q_c * (p1 - p0)
        if cta_alloc_prev > 0:
            cta_tick_ret = cta_px_pnl_usd / cta_alloc_prev
            cta_mtm_val = max(cta_alloc_prev + cta_px_pnl_usd, 1e-9)
            for coin, q_c in eff_prev_cta_qty.items():
                p1 = _f(cta_mark_map.get(coin)) or _f(prev_cta_px.get(coin))
                if abs(q_c) > 1e-12 and p1 > 0:
                    drifted_cta_w[coin] = (q_c * p1) / cta_mtm_val
        else:
            for coin, w in prev_cta_w.items():
                p1 = cta_mark_map.get(coin, 0.0)
                p0 = _f(prev_cta_px.get(coin))
                if p1 > 0 and p0 > 0:
                    cta_tick_ret += float(w) * ((p1 - p0) / p0)

    cta_prev_ref = drifted_cta_w if (prev_ms > 0 and drifted_cta_w) else prev_cta_w
    cta_funding_map = _load_local_funding_apr_map(data_root)
    prev_short_troughs = cta_state.get("short_troughs") if isinstance(cta_state.get("short_troughs"), dict) else {}
    cta_snap = compute_crisis_cta_weights(
        closes_map,
        prev_weights=cta_prev_ref,
        cfg=cfg,
        funding_apr_by_coin=cta_funding_map,
        live_marks=live_marks,
        short_troughs=prev_short_troughs,
    )
    if cb_halted:
        clamped_w: dict[str, float] = {}
        unchanged_cb = set(cta_snap.get("unchanged_coins") or [])
        for coin in sorted(set(cta_snap["weights"]) | set(cta_prev_ref)):
            pw = float(cta_prev_ref.get(coin, 0.0))
            tw = float(cta_snap["weights"].get(coin, 0.0))
            if abs(pw) <= 1e-12:
                nw = 0.0
            elif pw * tw < 0.0:
                nw = 0.0
            elif abs(tw) > abs(pw):
                nw = pw
                unchanged_cb.add(coin)
            else:
                nw = tw
            if abs(nw) > 1e-12:
                clamped_w[coin] = round(nw, 6)
        cta_snap["weights"] = clamped_w
        cta_snap["turnover"] = round(
            sum(abs(clamped_w.get(c, 0.0) - float(cta_prev_ref.get(c, 0.0))) for c in set(clamped_w) | set(cta_prev_ref)),
            6,
        )
        cta_snap["gross_leverage"] = round(sum(abs(v) for v in clamped_w.values()), 6)
        cta_snap["net_exposure"] = round(sum(clamped_w.values()), 6)
        cta_snap["unchanged_coins"] = sorted(unchanged_cb)
    cta_turnover_cost_ret = cta_snap["turnover"] * (cfg.cta_turnover_cost_bps / 1e4)
    # Signed perp carry on the exposure held over the elapsed interval:
    # on Hyperliquid, a long (w > 0) pays positive funding (+w * apr), while a short (w < 0) receives
    # positive funding (+w * apr < 0 cost = positive carry). Fall back to conservative gross cost only
    # when live funding is unavailable for that coin.
    signed_prev_w: dict[str, float] = {}
    if eff_prev_cta_qty and cta_alloc_prev > 0:
        for c, q in eff_prev_cta_qty.items():
            signed_prev_w[c] = (q * _f(prev_cta_px.get(c))) / cta_alloc_prev
    else:
        for c, w in prev_cta_w.items():
            signed_prev_w[c] = float(w)
    cta_funding_ret = 0.0
    for c, sw in signed_prev_w.items():
        if abs(sw) <= 1e-12:
            continue
        if c in cta_funding_map:
            cta_funding_ret += sw * (float(cta_funding_map[c]) / 100.0 / HOURS_PER_YEAR) * accrual_hours
        else:
            cta_funding_ret += abs(sw) * (cfg.cta_funding_cost_apr_pct / 100.0 / HOURS_PER_YEAR) * accrual_hours
    cta_cost_ret = cta_turnover_cost_ret + cta_funding_ret
    cta_net_ret = cta_tick_ret - cta_cost_ret
    new_last_closes = dict(cta_mark_map)
    for coin, w in prev_cta_w.items():
        if abs(float(w)) > 1e-9 and coin not in new_last_closes:
            preserved_px = _f(live_marks.get(coin)) or _f(prev_cta_px.get(coin))
            if preserved_px > 0:
                new_last_closes[coin] = preserved_px
    for coin, a_det in cta_snap["assets"].items():
        sig_close = _f(a_det.get("last_close")) or _f(prev_cta_px.get(coin)) or _f(new_last_closes.get(coin))
        if _f(a_det.get("last_close")) <= 0 and sig_close > 0:
            a_det["last_close"] = round(sig_close, 6)
        mark_val = _f(cta_mark_map.get(coin)) or _f(new_last_closes.get(coin)) or sig_close
        a_det["mark_px"] = round(mark_val, 6)

    # 2. Compute target master weights (hedge-gate HLP cap > 0.10 via hl_hlp_hedge/snapshot.json)
    eff_max_hlp_weight = cfg.max_hlp_reserve_weight
    if eff_max_hlp_weight > 0.10:
        hlp_hedge_snap = _read_json(data_root / "hl_hlp_hedge" / "snapshot.json")
        nd_raw = (
            hlp_hedge_snap.get("hlp_net_directional_pct", hlp_hedge_snap.get("net_delta_pct"))
            if isinstance(hlp_hedge_snap, dict)
            else None
        )
        if nd_raw is None or abs(_f(nd_raw, 999.0)) > 5.0:
            eff_max_hlp_weight = 0.10
    eff_cfg = (
        cfg
        if eff_max_hlp_weight == cfg.max_hlp_reserve_weight
        else replace(cfg, max_hlp_reserve_weight=eff_max_hlp_weight)
    )
    target_weights = compute_autopilot_target_weights(
        sleeves,
        cta_active=any(abs(float(w)) > 1e-9 for w in cta_snap["weights"].values()),
        cfg=eff_cfg,
    )

    alloc_usd: dict[str, float] = dict(state.get("sleeve_allocations_usd") or {})
    last_eq_map: dict[str, float] = dict(state.get("last_sleeve_equities") or {})
    is_initial = prev_ms == 0 or not alloc_usd

    sleeve_tick_pnl: dict[str, float] = {}
    nav_guard_triggered = False
    nav_guard_reason = ""

    cta_entry_cost = 0.0
    if is_initial:
        if cb_halted:
            alloc_usd = {
                k: (round(prev_gross, 2) if k == "tier0_lending_reserve" else 0.0)
                for k in target_weights
            }
        else:
            alloc_usd = {k: round(prev_gross * w, 2) for k, w in target_weights.items()}
            # Opening the CTA book is not free: charge its entry turnover cost on the bootstrap tick.
            cta_entry_cost = round(alloc_usd.get("crisis_cta", 0.0) * cta_turnover_cost_ret, 4)
            if cta_entry_cost > 0:
                alloc_usd["crisis_cta"] = round(alloc_usd["crisis_cta"] - cta_entry_cost, 4)
                cta_state["cum_cost_usd"] = round(float(cta_state.get("cum_cost_usd", 0.0)) + cta_entry_cost, 4)
        for name, info_s in sleeves.items():
            if name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta") and "equity_usd" in info_s:
                last_eq_map[name] = float(info_s["equity_usd"])
    else:
        # Accrue sleeve-level returns onto existing allocations
        raw_pnl_total = 0.0
        provisional_alloc = dict(alloc_usd)
        provisional_last_eq_map = dict(last_eq_map)
        for name, cur_alloc in alloc_usd.items():
            if cur_alloc <= 0:
                sleeve_tick_pnl[name] = 0.0
                continue
            r = 0.0
            if name == "tier0_lending_reserve":
                tier0_apr = _f(
                    (sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
                    cfg.default_tier0_lending_apr_pct,
                )
                r = (tier0_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hlp_savings_reserve":
                hlp_apr = _f(sleeves["hlp_savings_reserve"].get("apr_pct"), cfg.default_hlp_apr_pct)
                r = (hlp_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "hyperevm_yield_stack":
                ys_apr = _f((sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_apr_pct"), 0.0)
                r = (ys_apr / 100.0 / HOURS_PER_YEAR) * accrual_hours
            elif name == "crisis_cta":
                r = cta_net_ret
            elif name in sleeves:
                cur_eq = float(sleeves[name]["equity_usd"])
                prev_s_eq = _f(last_eq_map.get(name), cur_eq)
                r = (cur_eq - prev_s_eq) / prev_s_eq if prev_s_eq > 0 else 0.0
                provisional_last_eq_map[name] = cur_eq
            pnl = cur_alloc * r
            sleeve_tick_pnl[name] = round(pnl, 4)
            provisional_alloc[name] = max(0.0, cur_alloc + pnl)
            raw_pnl_total += pnl

        # Keep equity baselines fresh for zero-allocated sleeves too, so a later allocation
        # into them does not credit Autopilot with returns earned before it held the sleeve.
        for name, info_s in sleeves.items():
            if (
                name not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
                and "equity_usd" in info_s
                and _f(alloc_usd.get(name)) <= 0
            ):
                provisional_last_eq_map[name] = float(info_s["equity_usd"])
        # Bounded NAV Sanity Guard: clamp a jump once; if it persists on a tick >= 1h later, accept it.
        # Baselines (sleeve equities, CTA closes) are not advanced on a clamp, so the accepting tick
        # credits the full move; without confirmation a genuine jump froze NAV and rebalancing forever.
        pending_raw = state.get("nav_guard_pending_ms")
        nav_guard_pending: int | None = int(pending_raw) if pending_raw else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        nav_guard_pending_ret: float | None = float(pending_ret_raw) if pending_ret_raw is not None else None
        raw_ret_pct = (raw_pnl_total / prev_gross * 100.0) if prev_gross > 0 else 0.0
        jump_exceeded = (
            prev_gross > 0
            and cfg.max_tick_nav_jump_pct > 0.0
            and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct
        )
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
            confirmed = nav_guard_pending_ret is None or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
            if confirmed:
                nav_guard_reason = (
                    f"Master NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                    "accepted as genuine"
                )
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
        state["nav_guard_pending_ms"] = nav_guard_pending if jump_exceeded else None
        state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret if jump_exceeded else None
        state["last_clamped_ms"] = ts_ms if jump_exceeded else 0
        state["nav_guard_deferred_hours"] = round(accrual_hours, 6) if jump_exceeded else 0.0
        if jump_exceeded:
            nav_guard_triggered = True
            nav_guard_reason = (
                f"Master NAV jump {raw_ret_pct:+.2f}% exceeded "
                f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; skipping MTM & rebalance"
            )
            state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1
            sleeve_tick_pnl = {k: 0.0 for k in alloc_usd}
        else:
            alloc_usd = provisional_alloc
            last_eq_map = provisional_last_eq_map
            cta_state["cum_pnl_usd"] = round(float(cta_state.get("cum_pnl_usd", 0.0)) + cta_alloc_prev * cta_tick_ret, 4)
            cta_state["cum_cost_usd"] = round(float(cta_state.get("cum_cost_usd", 0.0)) + cta_alloc_prev * cta_cost_ret, 4)

    # 3. Deadband Rebalance check
    gross_before_rebal = sum(alloc_usd.values())
    actual_weights = {
        k: round(alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
    }

    internal_hlp_share = max(0.0, min(1.0, _f((sleeves.get("spot_perp_paper") or {}).get("internal_hlp_share"), 0.0)))
    total_res_w = (
        actual_weights.get("tier0_lending_reserve", 0.0)
        + actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("hyperevm_yield_stack", 0.0)
    )
    actual_look_through_hlp = (
        actual_weights.get("hlp_savings_reserve", 0.0)
        + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share
    )
    hard_breach = (
        actual_weights.get("crisis_cta", 0.0) > eff_cfg.max_directional_weight + 0.005
        or total_res_w < eff_cfg.min_reserve_weight - 0.02
        or actual_weights.get("tier0_lending_reserve", 0.0) < eff_cfg.min_tier0_reserve_weight - 0.02
        or actual_look_through_hlp > eff_cfg.max_hlp_reserve_weight + 0.005
    )

    prev_targets = state.get("target_weights")
    if (
        isinstance(prev_targets, dict)
        and prev_targets
        and 0.0 < cfg.target_weight_ewma_alpha < 1.0
        and not is_initial
        and not hard_breach
    ):
        alpha = cfg.target_weight_ewma_alpha
        all_keys = list(dict.fromkeys([*target_weights.keys(), *prev_targets.keys()]))
        blended = {
            k: (
                0.0
                if _f(target_weights.get(k), 0.0) <= 0.0
                else alpha * _f(target_weights.get(k), 0.0) + (1.0 - alpha) * _f(prev_targets.get(k), 0.0)
            )
            for k in all_keys
        }
        b_tot = sum(blended.values())
        if b_tot > 0.0:
            target_weights = {k: round(v / b_tot, 4) for k, v in blended.items()}
            b_diff = round(1.0 - sum(target_weights.values()), 4)
            if b_diff != 0.0:
                fix_k = "tier0_lending_reserve" if "tier0_lending_reserve" in target_weights else max(target_weights, key=lambda x: target_weights[x])
                target_weights[fix_k] = round(max(0.0, target_weights[fix_k] + b_diff), 4)
            actual_weights = {
                k: round(alloc_usd.get(k, 0.0) / max(gross_before_rebal, 1.0), 4) for k in target_weights
            }

    max_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - target_weights[k]) * 100.0 for k in target_weights), default=0.0), 3
    )
    last_rebal_ms = int(state.get("last_rebalance_ms", 0) or 0)
    rebal_cooldown_ok = (
        cfg.min_rebalance_interval_hours <= 0.0
        or last_rebal_ms <= 0
        or ((ts_ms - last_rebal_ms) / 3_600_000.0) >= cfg.min_rebalance_interval_hours
    )

    def _est_sleeve_apr_pct(k_name: str) -> float:
        if k_name == "crisis_cta":
            return -2.0
        if k_name == "hyperevm_yield_stack":
            return _f((sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_apr_pct"), 0.0)
        s_info = sleeves.get(k_name) or {}
        if s_info.get("apr_pct") is not None and _f(s_info.get("apr_pct")) > 0.0:
            return _f(s_info.get("apr_pct"))
        dep = max(0.0, min(1.0, _f(s_info.get("deployed_frac"), 0.0)))
        pos_c = int(_f(s_info.get("positions_count"), 0.0))
        return dep * 12.0 if pos_c > 0 else 0.0

    # Do not discount rebalance costs using prior-holdings overlap; only current signed order deltas determine real netting savings.
    netting_cost_mult = 1.0

    rebal_payback_ok = True
    if (
        not is_initial
        and not hard_breach
        and (cfg.max_rebalance_payback_days > 0.0 or cfg.min_rebalance_gain_to_cost_ratio > 0.0)
        and max_drift_pct >= cfg.rebalance_deadband_pct
    ):
        est_traded_turn = 0.5 * sum(
            abs(target_weights[k] - actual_weights.get(k, 0.0))
            * max(0.0, min(1.0, _f((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
            for k in target_weights
            if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
        )
        est_cost = gross_before_rebal * est_traded_turn * (cfg.rebalance_cost_bps / 1e4) * netting_cost_mult
        if est_cost > 0.01:
            cur_daily_c = sum(
                gross_before_rebal * actual_weights.get(k, 0.0) * (_est_sleeve_apr_pct(k) / 100.0) / 365.0
                for k in target_weights
            )
            new_daily_c = sum(
                gross_before_rebal * target_weights[k] * (_est_sleeve_apr_pct(k) / 100.0) / 365.0
                for k in target_weights
            )
            uplift_d = new_daily_c - cur_daily_c
            payback_ok = (
                (uplift_d > 0.0 and (est_cost / uplift_d) <= cfg.max_rebalance_payback_days)
                if cfg.max_rebalance_payback_days > 0.0
                else True
            )
            gain_ratio_ok = (
                (30.0 * uplift_d > cfg.min_rebalance_gain_to_cost_ratio * est_cost)
                if cfg.min_rebalance_gain_to_cost_ratio > 0.0
                else True
            )
            rebal_payback_ok = payback_ok and gain_ratio_ok

    should_rebalance = (not nav_guard_triggered) and (
        (is_initial and not cb_halted)
        or ((not cb_halted) and rebal_cooldown_ok and rebal_payback_ok and max_drift_pct >= cfg.rebalance_deadband_pct)
        or hard_breach
    )

    rebal_cost_usd = 0.0
    rebal_turnover = 0.0
    rebal_reason = ""
    if should_rebalance:
        eff_target_weights = dict(target_weights)
        if cb_halted and hard_breach and not is_initial:
            # Never increase trading-sleeve allocations while circuit breaker is halted
            trading_keys = (
                "spot_perp_paper",
                "cross_dex_paper",
                "cex_dex_paper",
                "stat_arb_paper",
                "hip3_paper",
                "boros_paper",
                "micro_alpha_paper",
                "mm_as_sleeve",
                "metamodel_paper",
                "crisis_cta",
            )
            freed_w = 0.0
            for tk in trading_keys:
                capped_tk = min(eff_target_weights.get(tk, 0.0), actual_weights.get(tk, 0.0))
                freed_w += max(0.0, eff_target_weights.get(tk, 0.0) - capped_tk)
                eff_target_weights[tk] = capped_tk
            eff_target_weights["hlp_savings_reserve"] = min(
                eff_target_weights.get("hlp_savings_reserve", 0.0),
                max(0.0, eff_cfg.max_hlp_reserve_weight - eff_target_weights.get("spot_perp_paper", 0.0) * internal_hlp_share),
            )
            other_sum = sum(v for k, v in eff_target_weights.items() if k != "tier0_lending_reserve")
            eff_target_weights["tier0_lending_reserve"] = round(max(0.0, 1.0 - other_sum), 4)
        rebal_turnover = 0.5 * sum(abs(eff_target_weights[k] - actual_weights.get(k, 0.0)) for k in eff_target_weights)
        if is_initial:
            # Bootstrap = 100% turnover into the trading sleeves (sized off full initial gross capital).
            # HLP & Tier-0 lending are vault/lending deposits; the CTA entry cost was already charged above.
            fundable = sum(
                prev_gross * w
                for k, w in eff_target_weights.items()
                if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
            )
            rebal_cost_usd = round(fundable * (cfg.rebalance_cost_bps / 1e4), 4)
        else:
            # HLP/lending transfers and undeployed flat-sleeve cash carry 0 bps trading fee;
            # CTA turnover is already charged separately via cta_cost_ret.
            traded_turnover = 0.5 * sum(
                abs(eff_target_weights[k] - actual_weights.get(k, 0.0))
                * max(0.0, min(1.0, _f((sleeves.get(k) or {}).get("deployed_frac"), 1.0)))
                for k in eff_target_weights
                if k not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta")
            )
            rebal_cost_usd = round(
                gross_before_rebal * traded_turnover * (cfg.rebalance_cost_bps / 1e4) * netting_cost_mult, 4
            )
        if is_initial:
            base_eq = max(prev_gross - rebal_cost_usd, 1.0)
            alloc_usd = {k: round(base_eq * w, 2) for k, w in eff_target_weights.items()}
            if cta_entry_cost > 0 and "crisis_cta" in alloc_usd:
                alloc_usd["crisis_cta"] = round(max(0.0, alloc_usd["crisis_cta"] - cta_entry_cost), 4)
            post_eq = sum(alloc_usd.values())
        else:
            post_eq = max(gross_before_rebal - rebal_cost_usd, 1.0)
            alloc_usd = {k: round(post_eq * w, 2) for k, w in eff_target_weights.items()}
        before_weights_snap = dict(actual_weights)
        actual_weights = dict(eff_target_weights)
        if not is_initial:
            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
            state["last_rebalance_ms"] = ts_ms
            rebal_reason = "hard_limit_breach" if hard_breach else f"deadband_drift({max_drift_pct:.2f}%)"
            canon_rebal_reason = "cap_breach" if hard_breach else "weight_drift"
            rebal_reasons_map = dict(state.get("rebalance_reasons") or {})
            rebal_reasons_map[canon_rebal_reason] = int(rebal_reasons_map.get(canon_rebal_reason, 0) or 0) + 1
            state["rebalance_reasons"] = rebal_reasons_map
            turnover_usd = round(gross_before_rebal * rebal_turnover, 2)
            state["cum_turnover_usd"] = round(_f(state.get("cum_turnover_usd")) + turnover_usd, 2)
            _append_parquet(
                rebal_path,
                [
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "reason": rebal_reason,
                        "max_drift_pct": max_drift_pct,
                        "turnover_pct": round(rebal_turnover * 100.0, 2),
                        "turnover_usd": turnover_usd,
                        "cost_usd": rebal_cost_usd,
                        "gross_equity_usd": round(post_eq, 2),
                        "before_weights_json": json.dumps(before_weights_snap, sort_keys=True),
                        "after_weights_json": json.dumps(actual_weights, sort_keys=True),
                    }
                ],
            )

    gross_equity = round(sum(alloc_usd.values()), 2)
    gross_share = round(gross_equity / start_cap, 6) if start_cap > 0 else 1.0
    gross_ret_pct = round((gross_share - 1.0) * 100.0, 4)
    # ``max_drift_pct`` above is the PRE-rebalance drift that drove the decision; telemetry and the
    # HLAutopilotRiskLimitBreach alert must see the drift that remains AFTER this tick's rebalance.
    pre_rebalance_drift_pct = max_drift_pct
    post_drift_pct = round(
        max((abs(actual_weights.get(k, 0.0) - target_weights[k]) * 100.0 for k in target_weights), default=0.0), 3
    )

    # 4. Gross vs Net-of-Fee HWM Share Price Accounting
    # ``pre_perf_net`` = net NAV after management fees but before the (accrued) performance fee.
    # The perf fee accrues as a reversible liability each tick and is crystallized (paid, HWM reset)
    # only at the first tick of a new fee period. If the prior tick was NAV-guard clamped
    # (``prior_deferred_hours > 0``), apply the confirmed ``tick_gross_ret`` BEFORE crystallizing!
    tick_gross_ret = (gross_equity / prev_gross - 1.0) if prev_gross > 0 else 0.0
    hwm_share = float(state.get("hwm_net_share_price", 1.0))
    prev_accrued = float(state.get("accrued_perf_fee_usd", 0.0))
    prev_pre_perf = float(state.get("pre_perf_net_equity_usd", prev_net + prev_accrued))
    period_key = _fee_period_key(ts_ms, cfg.perf_fee_crystallization)
    prev_period = str(state.get("perf_fee_period") or period_key)
    eff_period_key = prev_period if nav_guard_triggered else period_key
    perf_fee_usd = 0.0  # crystallized this tick
    mgmt_hours = 0.0 if nav_guard_triggered else accrual_hours

    if nav_guard_triggered:
        mgmt_fee_usd = 0.0
        pre_perf_net = max(prev_pre_perf, 1.0)
        accrued_perf_fee_usd = round(prev_accrued, 4)
    elif prev_period != period_key and prior_deferred_hours > 0.0:
        # Prior tick in the old period was NAV-guard clamped: apply confirmed return BEFORE crystallizing!
        pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
        mgmt_fee_usd = (
            round(pre_fee * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
            if mgmt_hours > 0
            else 0.0
        )
        pre_perf_after_move = max(pre_fee - mgmt_fee_usd, 1.0)
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share_cryst = pre_perf_after_move / start_cap
            if cand_share_cryst > hwm_share:
                perf_fee_usd = round((cand_share_cryst - hwm_share) * start_cap * (cfg.perf_fee_pct / 100.0), 4)
        pre_perf_net = max(pre_perf_after_move - perf_fee_usd, 1.0)
        if perf_fee_usd > 0 and start_cap > 0:
            hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
        accrued_perf_fee_usd = 0.0
    else:
        cryst_clamped_by_loss = False
        if prev_period != period_key and prev_accrued > 0 and start_cap > 0:
            # Cap crystallized prior-period fee by post-boundary-move HWM excess so a boundary loss
            # never locks in a phantom performance fee, while new-period gains accrue in the new period.
            post_move_fee_base = prev_pre_perf * (1.0 + tick_gross_ret)
            est_mgmt = (
                round(post_move_fee_base * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
                if mgmt_hours > 0
                else 0.0
            )
            post_move_net = max(post_move_fee_base - est_mgmt, 1.0)
            max_cryst = max(
                0.0,
                round((post_move_net / start_cap - hwm_share) * start_cap * (cfg.perf_fee_pct / 100.0), 4),
            )
            accrued_r = round(prev_accrued, 4)
            perf_fee_usd = min(accrued_r, max_cryst)
            if perf_fee_usd > 0:
                if max_cryst < accrued_r:
                    # Boundary tick eroded part of prior-period gain: deduct capped fee from post-move net
                    # and ratchet HWM strictly to the post-loss net share (never the pre-loss peak!).
                    cryst_clamped_by_loss = True
                    mgmt_fee_usd = est_mgmt
                    pre_perf_net = max(post_move_net - perf_fee_usd, 1.0)
                    hwm_share = max(hwm_share, round(pre_perf_net / start_cap, 6))
                else:
                    prev_pre_perf = prev_pre_perf - perf_fee_usd
                    hwm_share = max(hwm_share, round(prev_pre_perf / start_cap, 6))
        if not cryst_clamped_by_loss:
            pre_fee = prev_pre_perf * (1.0 + tick_gross_ret)
            mgmt_fee_usd = (
                round(pre_fee * (cfg.mgmt_fee_annual_pct / 100.0 / HOURS_PER_YEAR) * mgmt_hours, 4)
                if mgmt_hours > 0
                else 0.0
            )
            pre_perf_net = max(pre_fee - mgmt_fee_usd, 1.0)
        accrued_perf_fee_usd = 0.0
        if cfg.perf_fee_pct > 0 and start_cap > 0:
            cand_share = pre_perf_net / start_cap
            if cand_share > hwm_share:
                accrued_perf_fee_usd = round((cand_share - hwm_share) * start_cap * (cfg.perf_fee_pct / 100.0), 4)

    net_equity = round(pre_perf_net - accrued_perf_fee_usd, 2)
    net_share = round(net_equity / start_cap, 6) if start_cap > 0 else 1.0
    net_ret_pct = round((net_share - 1.0) * 100.0, 4)

    # Update live CTA coin quantities & drifted MTM weights when not clamped
    unchanged_cta_set = set(cta_snap.get("unchanged_coins") or [])
    final_cta_usd = max(0.0, _f(alloc_usd.get("crisis_cta")))
    live_cta_gross_lev = float(cta_snap["gross_leverage"])
    live_cta_net_exp = float(cta_snap["net_exposure"])
    if not nav_guard_triggered:
        new_cta_qty: dict[str, float] = {}
        new_cta_weights: dict[str, float] = {}
        for coin, fw in cta_snap["weights"].items():
            px_c = _f(new_last_closes.get(coin)) or _f(prev_cta_px.get(coin))
            if abs(float(fw)) <= 1e-12 or px_c <= 0 or final_cta_usd <= 0:
                continue
            if not is_initial and not should_rebalance and coin in unchanged_cta_set and coin in eff_prev_cta_qty:
                q_c = eff_prev_cta_qty[coin]
            else:
                q_c = (final_cta_usd * float(fw)) / px_c
            new_cta_qty[coin] = q_c
            new_cta_weights[coin] = round((q_c * px_c) / final_cta_usd, 6)
        if final_cta_usd > 0 and new_cta_qty:
            live_cta_gross_lev = round(
                sum(abs(q * (_f(new_last_closes.get(c)) or _f(prev_cta_px.get(c)))) for c, q in new_cta_qty.items())
                / final_cta_usd,
                4,
            )
            live_cta_net_exp = round(
                sum(q * (_f(new_last_closes.get(c)) or _f(prev_cta_px.get(c))) for c, q in new_cta_qty.items())
                / final_cta_usd,
                4,
            )
        prev_leg_opened = cta_state.get("leg_opened_ms") if isinstance(cta_state.get("leg_opened_ms"), dict) else {}
        new_leg_opened: dict[str, int] = {}
        for coin, new_w in new_cta_weights.items():
            if abs(new_w) < 1e-4:
                continue
            old_w = _f(prev_cta_w.get(coin), 0.0)
            if abs(old_w) < 1e-4 or (old_w * new_w < 0):
                new_leg_opened[coin] = ts_ms
            elif coin in prev_leg_opened and int(prev_leg_opened[coin]) > 0:
                new_leg_opened[coin] = int(prev_leg_opened[coin])
            else:
                new_leg_opened[coin] = ts_ms
        cta_state["positions_qty"] = {c: round(q, 10) for c, q in new_cta_qty.items()}
        cta_state["weights"] = new_cta_weights
        cta_state["leg_opened_ms"] = new_leg_opened
        cta_state["last_closes"] = new_last_closes
        cta_state["gross_leverage"] = live_cta_gross_lev
        cta_state["net_exposure"] = live_cta_net_exp
        cta_state["short_troughs"] = cta_snap.get("short_troughs") or {}
        cta_state["assets"] = cta_snap["assets"]

    # 5. Consolidated Risk Telemetry (weighted leverage, 30D avg/max, look-through venue breakdown)
    prev_rt = state.get("risk_telemetry") if isinstance(state.get("risk_telemetry"), dict) else None
    if nav_guard_triggered and prev_rt:
        weighted_lev = round(_f(prev_rt.get("gross_leverage")), 3)
        venue_breakdown = {
            str(k): round(_f(v), 2)
            for k, v in (prev_rt.get("venue_breakdown_usd") or {}).items()
            if _f(v) > 0
        }
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ticks_path, weighted_lev, ts_ms)
        cta_dir_pct = round(_f(prev_rt.get("cta_directional_exposure_pct")), 3)
        net_dir_pct = round(_f(prev_rt.get("net_directional_exposure_pct")), 3)
    else:
        weighted_lev = 0.0
        venue_breakdown = {}

        def _add_venue(label: str, amount_usd: float) -> None:
            if amount_usd <= 0:
                return
            canon = "Cash / USDC" if label in ("Free USDC Reserve", "Free USDC Buffer") else label
            venue_breakdown[canon] = round(venue_breakdown.get(canon, 0.0) + amount_usd, 2)

        for k, usd in alloc_usd.items():
            if usd <= 0:
                continue
            w = usd / max(gross_equity, 1.0)
            if k == "crisis_cta":
                lev_k = float(cta_state.get("gross_leverage", live_cta_gross_lev))
                dep_frac = min(1.0, max(0.0, lev_k))
                _add_venue("HyperCore Perp (CTA)", usd * dep_frac)
                _add_venue("Cash / USDC", usd * (1.0 - dep_frac))
            elif k == "hyperevm_yield_stack":
                lev_k = 1.0
                _add_venue("HyperEVM Yield Stack", usd)
            elif k in sleeves:
                s_info = sleeves[k]
                lev_k = float(s_info.get("leverage", 1.0))
                venue_k = str(s_info.get("venue", "HyperCore"))
                sub_venues = s_info.get("venue_breakdown_usd")
                s_eq = _f(s_info.get("equity_usd"))
                if k in ("spot_perp_paper", "cex_dex_paper") and isinstance(sub_venues, dict) and sub_venues and s_eq > 0:
                    scale = usd / s_eq
                    used = 0.0
                    for sv_lbl, sv_amt in sub_venues.items():
                        part = max(0.0, _f(sv_amt)) * scale
                        used += part
                        _add_venue(str(sv_lbl), part)
                    _add_venue("Cash / USDC", usd - used)
                else:
                    dep_frac = min(1.0, max(0.0, _f(s_info.get("deployed_frac"), 1.0)))
                    _add_venue(venue_k, usd * dep_frac)
                    _add_venue("Cash / USDC", usd * (1.0 - dep_frac))
            else:
                lev_k = 1.0
                _add_venue("HyperCore", usd)
            weighted_lev += w * lev_k

        weighted_lev = round(weighted_lev, 3)
        lev_30d_avg, lev_30d_max = spa._compute_30d_leverage_stats(ticks_path, weighted_lev, ts_ms)
        cta_net_for_dir = float(cta_state.get("net_exposure", live_cta_net_exp))
        cta_dir_pct = round(actual_weights.get("crisis_cta", 0.0) * cta_net_for_dir * 100.0, 3)
        # Residual delta of the "neutral" sleeves (e.g. spot_perp spot-vs-perp drift) is directional too.
        sleeve_dir_pct = sum(
            actual_weights.get(k, 0.0) * _f(sleeves[k].get("net_exposure_frac"))
            for k in sleeves
            if k not in ("crisis_cta", "tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
        ) * 100.0
        net_dir_pct = round(cta_dir_pct + sleeve_dir_pct, 3)

    sleeve_summary = []
    for k in target_weights:
        sleeve_summary.append(
            {
                "name": k,
                "category": SLEEVE_CATEGORY.get(k, "Other"),
                "target_weight_pct": round(target_weights[k] * 100.0, 2),
                "actual_weight_pct": round(actual_weights.get(k, 0.0) * 100.0, 2),
                "drift_pct": round((actual_weights.get(k, 0.0) - target_weights[k]) * 100.0, 2),
                "allocation_usd": round(alloc_usd.get(k, 0.0), 2),
                "tick_pnl_usd": round(sleeve_tick_pnl.get(k, 0.0), 4),
            }
        )

    cum_tier0_yield = _f(state.get("cum_tier0_lending_yield_usd"))
    if (not is_initial) and (not nav_guard_triggered):
        cum_tier0_yield = round(cum_tier0_yield + max(0.0, _f(sleeve_tick_pnl.get("tier0_lending_reserve"))), 4)
    tier0_first_ms = int(state.get("tier0_lending_first_ts_ms") or 0)
    if tier0_first_ms <= 0 and _f(alloc_usd.get("tier0_lending_reserve")) > 0.0:
        tier0_first_ms = ts_ms

    sp_state_for_ll = _read_json(data_root / "hl_spot_perp_paper" / "state.json") or {}
    sp_eq_for_ll = max(_f(sp_state_for_ll.get("equity_usd"), 100_000.0), 1.0)
    sp_alloc_scale = max(0.0, _f(alloc_usd.get("spot_perp_paper"))) / sp_eq_for_ll
    boros_locked_usd = (
        sum(
            max(0.0, _f(p.get("boros_margin_usd")))
            for p in (sp_state_for_ll.get("positions") or {}).values()
            if isinstance(p, dict) and (p.get("rate_mode") == "boros_fixed" or p.get("boros_locked"))
        )
        * sp_alloc_scale
    )
    liquidity_ladder = compute_liquidity_ladder(
        alloc_usd,
        sleeves,
        boros_locked_usd=boros_locked_usd,
        cta_gross_leverage=float(cta_state.get("gross_leverage", live_cta_gross_lev)),
    )
    dd_brake_actions: dict[str, str] = {}
    if cfg.enable_sleeve_dd_brake:
        for s_name, s_info in sleeves.items():
            if s_name in ("tier0_lending_reserve", "hlp_savings_reserve"):
                continue
            dd_val = _f(s_info.get("trailing_dd_pct"))
            if dd_val >= cfg.sleeve_dd_stop_pct:
                dd_brake_actions[s_name] = f"stop({dd_val:.2f}%>={cfg.sleeve_dd_stop_pct:.1f}%)"
            elif dd_val >= cfg.sleeve_dd_warn_pct:
                dd_brake_actions[s_name] = f"halve({dd_val:.2f}%>={cfg.sleeve_dd_warn_pct:.1f}%)"

    look_through_hlp_weight_pct = round(
        (actual_weights.get("hlp_savings_reserve", 0.0) + actual_weights.get("spot_perp_paper", 0.0) * internal_hlp_share)
        * 100.0,
        2,
    )
    yield_stack_weight = round(actual_weights.get("hyperevm_yield_stack", 0.0), 4)
    yield_stack_apr_pct = round(_f((sleeves.get("tier0_lending_reserve") or {}).get("yield_stack_apr_pct"), 0.0), 2)

    state.update(
        {
            "gross_equity_usd": gross_equity,
            "equity_usd": gross_equity,  # Standard key for downstream analytics readers
            "net_equity_usd": net_equity,
            "gross_share_price": gross_share,
            "net_share_price": net_share,
            "hwm_net_share_price": hwm_share,
            "pre_perf_net_equity_usd": round(pre_perf_net, 4),
            "accrued_perf_fee_usd": accrued_perf_fee_usd,
            "perf_fee_period": eff_period_key,
            "perf_fee_crystallization": cfg.perf_fee_crystallization,
            "gross_return_pct": gross_ret_pct,
            "net_return_pct": net_ret_pct,
            "cum_mgmt_fee_usd": round(float(state.get("cum_mgmt_fee_usd", 0.0)) + mgmt_fee_usd, 4),
            "cum_perf_fee_usd": round(float(state.get("cum_perf_fee_usd", 0.0)) + perf_fee_usd, 4),
            "cum_rebalance_cost_usd": round(float(state.get("cum_rebalance_cost_usd", 0.0)) + rebal_cost_usd, 4),
            "cum_tier0_lending_yield_usd": cum_tier0_yield,
            "tier0_lending_first_ts_ms": tier0_first_ms,
            "last_tick_ms": ts_ms,
            "cta_marks_ts_ms": int(state.get("cta_marks_ts_ms") or prev_ms) if nav_guard_triggered else ts_ms,
            "observed_at_utc": obs_utc,
            "target_weights": target_weights,
            "actual_weights": actual_weights,
            "look_through_hlp_weight_pct": look_through_hlp_weight_pct,
            "yield_stack_weight": yield_stack_weight,
            "yield_stack_apr_pct": yield_stack_apr_pct,
            "sleeve_allocations_usd": alloc_usd,
            "last_sleeve_equities": last_eq_map,
            "sleeve_cum_pnl_usd": {
                k: round(_f((state.get("sleeve_cum_pnl_usd") or {}).get(k)) + _f(sleeve_tick_pnl.get(k)), 4)
                for k in (set(state.get("sleeve_cum_pnl_usd") or {}) | set(sleeve_tick_pnl) | set(alloc_usd))
            },
            "sleeve_pnl_backfill_v1": True,
            "rebalance_reasons": dict(state.get("rebalance_reasons") or {}),
            "cum_turnover_usd": round(_f(state.get("cum_turnover_usd")), 2),
            "sleeves": sleeve_summary,
            "cta_state": cta_state,
            "risk_telemetry": {
                "gross_leverage": weighted_lev,
                "leverage_30d_avg": lev_30d_avg,
                "leverage_30d_max": lev_30d_max,
                "net_directional_exposure_pct": net_dir_pct,
                "cta_directional_exposure_pct": cta_dir_pct,
                "directional_sleeve_pct": round(actual_weights.get("crisis_cta", 0.0) * 100.0, 2),
                "tier0_reserve_pct": round(actual_weights.get("tier0_lending_reserve", 0.0) * 100.0, 2),
                "hlp_reserve_pct": round(actual_weights.get("hlp_savings_reserve", 0.0) * 100.0, 2),
                "look_through_hlp_weight_pct": look_through_hlp_weight_pct,
                "yield_stack_weight": yield_stack_weight,
                "yield_stack_apr_pct": yield_stack_apr_pct,
                "reserve_sleeve_pct": round(
                    (
                        actual_weights.get("tier0_lending_reserve", 0.0)
                        + actual_weights.get("hlp_savings_reserve", 0.0)
                        + actual_weights.get("hyperevm_yield_stack", 0.0)
                    )
                    * 100.0,
                    2,
                ),
                "tier0_lending_apr_pct": round(
                    _f((sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), cfg.default_tier0_lending_apr_pct),
                    2,
                ),
                "hlp_reserve_apr_pct": round(
                    _f((sleeves.get("hlp_savings_reserve") or {}).get("apr_pct"), cfg.default_hlp_apr_pct),
                    2,
                ),
                "max_weight_drift_pct": post_drift_pct,
                "pre_rebalance_max_drift_pct": pre_rebalance_drift_pct,
                "rebalanced_this_tick": bool(should_rebalance and not is_initial),
                "rebalance_reason": rebal_reason,
                "venue_breakdown_usd": venue_breakdown,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
                "circuit_breaker_halted": cb_halted,
                "circuit_breaker_reason": cb_halt_reason,
                "liquidity_ladder": liquidity_ladder,
                "dd_brake_actions": dd_brake_actions,
            },
        }
    )

    netting_report = build_autopilot_netting_snapshot(
        data_root,
        state,
        now_ms=ts_ms,
        est_fee_bps=cfg.rebalance_cost_bps,
    )
    state["risk_telemetry"]["netting_efficiency_pct"] = netting_report.get("netting_efficiency_pct", 0.0)
    state["risk_telemetry"]["netting_fee_savings_usd"] = netting_report.get("estimated_fee_savings_usd", 0.0)

    # Append the tick row BEFORE persisting state: if anything fails in between, the retry re-runs
    # the same interval from the old state instead of leaving state ahead of ticks.parquet.
    _append_parquet(
        ticks_path,
        [
            {
                "tick_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "equity_usd": gross_equity,
                "net_equity_usd": net_equity,
                "gross_share_price": gross_share,
                "net_share_price": net_share,
                "gross_return_pct": gross_ret_pct,
                "net_return_pct": net_ret_pct,
                "gross_leverage": weighted_lev,
                "net_directional_exposure_pct": net_dir_pct,
                "cta_directional_exposure_pct": cta_dir_pct,
                "max_weight_drift_pct": post_drift_pct,
                "pre_rebalance_max_drift_pct": pre_rebalance_drift_pct,
                "rebalanced": bool(should_rebalance and not is_initial),
                "rebalance_cost_usd": rebal_cost_usd,
                "nav_guard_triggered": nav_guard_triggered,
            }
        ],
    )
    _write_json_atomic(state_path, state)
    return {"state": state}


def format_autopilot_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    lines = [
        f"# Hyperliquid Neutral Autopilot — Master Portfolio ({st.get('observed_at_utc', '')})",
        "",
        f"- **Gross Equity:** `${st['gross_equity_usd']:,.2f}` (`{st['gross_return_pct']:+.4f}%` · Share `${st['gross_share_price']:.4f}`)",
        f"- **Net Equity (1% mgmt / 10% HWM perf):** `${st['net_equity_usd']:,.2f}` (`{st['net_return_pct']:+.4f}%` · Share `${st['net_share_price']:.4f}`)",
        f"- **Risk:** Leverage `{rt.get('gross_leverage', 0):.2f}x` (30D avg `{rt.get('leverage_30d_avg', 0):.2f}x` / max `{rt.get('leverage_30d_max', 0):.2f}x`) · "
        f"CTA Cap `{rt.get('directional_sleeve_pct', 0):.2f}%` (Net Dir `{rt.get('net_directional_exposure_pct', 0):+.2f}%`) · "
        f"Reserve `{rt.get('reserve_sleeve_pct', 0):.2f}%` · Max Drift `{rt.get('max_weight_drift_pct', 0):.2f}%`",
        "",
        "| Sleeve | Category | Target % | Actual % | Drift % | Allocation | Tick PnL |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in st.get("sleeves") or []:
        lines.append(
            f"| **{s['name']}** | {s['category']} | {s['target_weight_pct']:.2f}% | {s['actual_weight_pct']:.2f}% | "
            f"{s['drift_pct']:+.2f}% | ${s['allocation_usd']:,.2f} | ${s['tick_pnl_usd']:+.2f} |"
        )
    cta_assets = (st.get("cta_state") or {}).get("assets") or {}
    if cta_assets:
        lines += [
            "",
            "## Crisis-Alpha Directional CTA Sleeve (TSMOM 10d/20d/40d, <= 5% Cap)",
            "",
            "| Asset | Close | TSMOM Signal | Ann Vol | Weight |",
            "|---|---:|---:|---:|---:|",
        ]
        for c, a in sorted(cta_assets.items()):
            px_s = f"${a['last_close']:,.2f}" if a["last_close"] >= 10.0 else f"${a['last_close']:.4f}"
            lines.append(
                f"| **{c}** | {px_s} | {a['tsmom_signal']:+.3f} | "
                f"{a['ann_vol_pct']:.1f}% | {a['weight']:+.2f} |"
            )
    return "\n".join(lines) + "\n"


def format_autopilot_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    return (
        f"<h1>🧭 Neutral Autopilot Master · {html.escape(str(st.get('observed_at_utc', '')))}</h1>"
        f"<p>Gross: <b>${st['gross_equity_usd']:,.2f}</b> ({st['gross_return_pct']:+.3f}%) · "
        f"Net HWM: <b>${st['net_equity_usd']:,.2f}</b> ({st['net_return_pct']:+.3f}%)</p>"
        f"<p>Lev: <b>{rt.get('gross_leverage', 0):.2f}x</b> · CTA: <b>{rt.get('directional_sleeve_pct', 0):.1f}%</b> "
        f"(dir {rt.get('net_directional_exposure_pct', 0):+.2f}%) · Reserve: <b>{rt.get('reserve_sleeve_pct', 0):.1f}%</b> · "
        f"Drift: {rt.get('max_weight_drift_pct', 0):.2f}%</p>"
    )
