"""Single-source-of-truth causal signal engine shared by backtest and live advisor."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping

import numpy as np
import pandas as pd

from hl_quant.apps.nmr_hedge.config import (
    BYBIT_RISK_SPECS,
    MAJOR_ASSETS,
    NmrHedgeConfig,
    risk_specs_for_venue,
)
from hl_quant.apps.nmr_hedge.margin import (
    estimate_short_liquidation_price,
    max_safe_short_qty,
    round_qty_step,
)

BARS_PER_DAY_4H = 6
_LEGACY_HORIZONS: tuple[tuple[int, float, float], ...] = (
    (7, 0.05, 0.30),
    (14, 0.08, 0.30),
    (30, 0.12, 0.25),
    (60, 0.18, 0.15),
)


@dataclass(frozen=True)
class SignalDecision:
    """Target positions computed strictly from data available at ``as_of_ms``."""

    as_of_ms: int
    as_of_utc: str
    nmr_hedge_mode: str
    nmr_mark_price: float
    nmr_target_short_qty: float
    nmr_target_notional_usd: float
    nmr_target_ratio: float
    nmr_raw_ratio: float
    nmr_capped_by_headroom: bool
    nmr_squeeze_throttled: bool
    nmr_funding_24h_apr_pct: float
    nmr_ema20: float
    nmr_liq_price_usd: float | None
    nmr_squeeze_mult_to_liq: float | None
    bear_cta_mode: str
    bear_cta_venue: str
    bear_regime: str
    bear_rv30: float
    bear_tsmom_avg: float
    bear_targets_short_qty: dict[str, float]
    bear_targets_notional_usd: dict[str, float]
    nmr_proxy_active: bool = False
    nmr_proxy_targets_short_qty: dict[str, float] = field(default_factory=lambda: {c: 0.0 for c in MAJOR_ASSETS})
    nmr_proxy_targets_notional_usd: dict[str, float] = field(default_factory=lambda: {c: 0.0 for c in MAJOR_ASSETS})
    bear_breadth_count: int = 0

    def bybit_target_signed_qty(self, bear_venue: str) -> dict[str, float]:
        out: dict[str, float] = {"NMR": -self.nmr_target_short_qty if self.nmr_target_short_qty > 0 else 0.0}
        for c in MAJOR_ASSETS:
            total_c = float(self.nmr_proxy_targets_short_qty.get(c, 0.0))
            if bear_venue == "bybit":
                total_c += float(self.bear_targets_short_qty.get(c, 0.0))
            out[c] = -total_c if total_c > 0.0 else 0.0
        return out

    def hl_target_signed_qty(self, bear_venue: str) -> dict[str, float]:
        if bear_venue != "hyperliquid":
            return {c: 0.0 for c in MAJOR_ASSETS}
        return {c: (-self.bear_targets_short_qty.get(c, 0.0) if self.bear_targets_short_qty.get(c, 0.0) > 0 else 0.0) for c in MAJOR_ASSETS}

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of_ms": self.as_of_ms,
            "as_of_utc": self.as_of_utc,
            "nmr_hedge_mode": self.nmr_hedge_mode,
            "nmr_mark_price": round(self.nmr_mark_price, 4),
            "nmr_target_short_qty": self.nmr_target_short_qty,
            "nmr_target_notional_usd": round(self.nmr_target_notional_usd, 2),
            "nmr_target_ratio": round(self.nmr_target_ratio, 4),
            "nmr_raw_ratio": round(self.nmr_raw_ratio, 4),
            "nmr_capped_by_headroom": self.nmr_capped_by_headroom,
            "nmr_squeeze_throttled": self.nmr_squeeze_throttled,
            "nmr_proxy_active": self.nmr_proxy_active,
            "nmr_proxy_targets_short_qty": dict(self.nmr_proxy_targets_short_qty),
            "nmr_proxy_targets_notional_usd": {k: round(v, 2) for k, v in self.nmr_proxy_targets_notional_usd.items()},
            "nmr_funding_24h_apr_pct": round(self.nmr_funding_24h_apr_pct, 2),
            "nmr_ema20": round(self.nmr_ema20, 4),
            "nmr_liq_price_usd": round(self.nmr_liq_price_usd, 3) if self.nmr_liq_price_usd is not None else None,
            "nmr_squeeze_mult_to_liq": (
                round(self.nmr_squeeze_mult_to_liq, 2) if self.nmr_squeeze_mult_to_liq is not None else None
            ),
            "bear_cta_mode": self.bear_cta_mode,
            "bear_cta_venue": self.bear_cta_venue,
            "bear_regime": self.bear_regime,
            "bear_breadth_count": self.bear_breadth_count,
            "bear_rv30": round(self.bear_rv30, 4),
            "bear_tsmom_avg": round(self.bear_tsmom_avg, 4),
            "bear_targets_short_qty": dict(self.bear_targets_short_qty),
            "bear_targets_notional_usd": {k: round(v, 2) for k, v in self.bear_targets_notional_usd.items()},
        }


def prepare_indicators_4h(
    close_4h: pd.DataFrame,
    funding_4h: pd.DataFrame,
    cfg: NmrHedgeConfig,
    *,
    high_4h: pd.DataFrame | None = None,
    low_4h: pd.DataFrame | None = None,
    hl_funding_4h: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal 4h indicators using only bars ``<= t`` (zero lookahead)."""
    idx = close_4h.index
    out = pd.DataFrame(index=idx)

    # Layer 1 (NMR): daily-equivalent EMA and 24h trailing funding APR (works for 4h or 8h settlement).
    nmr_c = close_4h["NMR"].astype(float).ffill()
    nmr_f = funding_4h["NMR"].reindex(idx).fillna(0.0).astype(float)
    out["nmr_close"] = nmr_c
    out["nmr_ema20"] = nmr_c.ewm(span=cfg.nmr_squeeze_ema_days * BARS_PER_DAY_4H, adjust=False).mean()
    out["nmr_fund_24h_apr_pct"] = nmr_f.rolling(BARS_PER_DAY_4H, min_periods=1).sum() * 365.0 * 100.0

    # Layer 2 (BTC/ETH/SOL): exact rv30 (daily-equivalent 30d returns) & EMA50/100 + ATR trail + TSMOM scores.
    # Computing daily returns at 24h spacing (6 x 4h bars) inside each 4h series keeps every bar strictly
    # causal and guarantees parity with daily-resampled rv30 from run_b1_crash_timing.py:287.
    maj_c = close_4h[list(MAJOR_ASSETS)].astype(float).ffill()
    maj_h = (high_4h[list(MAJOR_ASSETS)].astype(float).ffill() if high_4h is not None else maj_c)
    maj_l = (low_4h[list(MAJOR_ASSETS)].astype(float).ffill() if low_4h is not None else maj_c)
    maj_f = funding_4h[list(MAJOR_ASSETS)].reindex(idx).fillna(0.0).astype(float)
    if cfg.bear_cta_venue == "hyperliquid" and hl_funding_4h is not None:
        bear_maj_f = (
            hl_funding_4h.reindex(idx)
            .reindex(columns=list(MAJOR_ASSETS))
            .astype(float)
            .combine_first(maj_f)
            .fillna(0.0)
        )
    else:
        bear_maj_f = maj_f

    # Equal-weighted major 24h return series for rv30.
    maj_r1d = maj_c.pct_change(BARS_PER_DAY_4H).fillna(0.0).mean(axis=1)
    # 30-day rolling std of daily returns sampled on the 4h grid = 180 bars (strictly causal warmup: ffill, never bfill).
    rv30_raw = maj_r1d.rolling(30 * BARS_PER_DAY_4H, min_periods=10 * BARS_PER_DAY_4H).std() * math.sqrt(365.0)
    out["bear_rv30"] = rv30_raw.ffill().fillna(0.50).clip(lower=0.20, upper=2.00)

    n_bars = len(idx)
    tsmom_cols: list[pd.Series] = []
    for c in MAJOR_ASSETS:
        cc = maj_c[c]
        hh = maj_h[c]
        ll = maj_l[c]
        ff = maj_f[c]
        bf = bear_maj_f[c]
        out[f"{c}_close"] = cc
        ef = cc.ewm(span=cfg.bear_cta_ema_fast * BARS_PER_DAY_4H, adjust=False).mean()
        es = cc.ewm(span=cfg.bear_cta_ema_slow * BARS_PER_DAY_4H, adjust=False).mean()
        r30 = cc.pct_change(30 * BARS_PER_DAY_4H).fillna(0.0)
        f24_apr = ff.rolling(BARS_PER_DAY_4H, min_periods=1).sum() * 365.0 * 100.0
        bear_f24_apr = bf.rolling(BARS_PER_DAY_4H, min_periods=1).sum() * 365.0 * 100.0
        out[f"{c}_ema_fast"] = ef
        out[f"{c}_ema_slow"] = es
        out[f"{c}_ret30"] = r30
        out[f"{c}_fund_24h_apr_pct"] = f24_apr
        out[f"{c}_bear_fund_24h_apr_pct"] = bear_f24_apr

        # Daily-scale ATR on the 4h grid (strictly causal) for trailing crisis exits.
        h24 = hh.rolling(BARS_PER_DAY_4H, min_periods=1).max().to_numpy(dtype=np.float64)
        l24 = ll.rolling(BARS_PER_DAY_4H, min_periods=1).min().to_numpy(dtype=np.float64)
        c24_prev = cc.shift(BARS_PER_DAY_4H).fillna(cc.iloc[0]).to_numpy(dtype=np.float64)
        tr_1d = np.maximum(h24 - l24, np.maximum(np.abs(h24 - c24_prev), np.abs(l24 - c24_prev)))
        atr_1d = pd.Series(tr_1d, index=idx).ewm(span=cfg.bear_cta_atr_days * BARS_PER_DAY_4H, adjust=False).mean()
        out[f"{c}_atr_1d"] = atr_1d

        raw_sig = ((cc < ef) & (ef < es) & (r30 < cfg.bear_cta_ret30_thresh) & (bear_f24_apr >= -50.0)).to_numpy(dtype=bool)
        if cfg.bear_cta_atr_trail_mult <= 0.0:
            crisis_active = raw_sig.astype(np.float64)
        else:
            cc_np = cc.to_numpy(dtype=np.float64)
            ef_np = ef.to_numpy(dtype=np.float64)
            es_np = es.to_numpy(dtype=np.float64)
            bf_np = bear_f24_apr.to_numpy(dtype=np.float64)
            atr_np = atr_1d.to_numpy(dtype=np.float64)
            crisis_active = np.zeros(n_bars, dtype=np.float64)
            in_pos = False
            min_since_entry = math.inf
            for t in range(n_bars):
                if not in_pos:
                    if raw_sig[t]:
                        in_pos = True
                        min_since_entry = float(cc_np[t])
                else:
                    min_since_entry = min(min_since_entry, float(cc_np[t]))
                    stopped = float(cc_np[t]) > min_since_entry + cfg.bear_cta_atr_trail_mult * float(atr_np[t])
                    broken = (ef_np[t] >= es_np[t]) or (bf_np[t] < -50.0)
                    if stopped or broken:
                        in_pos = False
                        min_since_entry = math.inf
                crisis_active[t] = 1.0 if in_pos else 0.0
        out[f"{c}_crisis_active"] = crisis_active

        # Exact legacy B1_V4 multi-horizon TSMOM score (strictly causal at bar t).
        sc = pd.Series(0.0, index=idx)
        for h_days, scale_h, wt in _LEGACY_HORIZONS:
            rh = cc.pct_change(h_days * BARS_PER_DAY_4H).fillna(0.0)
            s_h = np.tanh((-rh / scale_h).clip(lower=0.0, upper=3.0))
            sc = sc + wt * s_h
        sc = sc.where(bear_f24_apr.abs() <= 300.0, 0.0)
        out[f"{c}_tsmom"] = sc
        tsmom_cols.append(sc)

    out["bear_tsmom_avg"] = pd.concat(tsmom_cols, axis=1).mean(axis=1)
    return out


def compute_target_positions_from_row(
    ind_row: Mapping[str, float],
    mark_prices: Mapping[str, float],
    cfg: NmrHedgeConfig,
    *,
    bybit_equity_usd: float,
    hl_equity_usd: float,
    current_nmr_short_qty: float = 0.0,
    as_of_ms: int = 0,
    as_of_utc: str = "",
) -> SignalDecision:
    """Compute exact token target quantities for both layers from one causal indicator row."""
    nmr_px = float(mark_prices.get("NMR", ind_row.get("nmr_close", 0.0)))
    nmr_ema20 = float(ind_row.get("nmr_ema20", nmr_px))
    nmr_f24_apr = float(ind_row.get("nmr_fund_24h_apr_pct", 0.0))
    nmr_spec = BYBIT_RISK_SPECS["NMR"]

    # --- Layer 1: Direct NMRUSDT token-matched short on Bybit UTA (with optional funding-gated proxy) ---
    raw_ratio = 0.0
    squeeze_throttled = False
    nmr_proxy_active = False
    nmr_proxy_qty: dict[str, float] = {c: 0.0 for c in MAJOR_ASSETS}
    nmr_proxy_usd: dict[str, float] = {c: 0.0 for c in MAJOR_ASSETS}
    if cfg.nmr_hedge_mode == "static":
        raw_ratio = cfg.nmr_base_hedge_ratio
    elif cfg.nmr_hedge_mode == "squeeze_graduated":
        if nmr_f24_apr < cfg.nmr_squeeze_funding_apr_trigger and nmr_px > nmr_ema20:
            raw_ratio = cfg.nmr_squeeze_min_ratio
            squeeze_throttled = True
        else:
            raw_ratio = cfg.nmr_base_hedge_ratio
    elif cfg.nmr_hedge_mode in ("funding_gated_proxy", "funding_gated_reserve"):
        if nmr_f24_apr >= cfg.nmr_funding_gate_min_apr_pct:
            raw_ratio = cfg.nmr_base_hedge_ratio
        else:
            raw_ratio = 0.0
            nmr_proxy_active = True

    reserve_mode = cfg.nmr_hedge_mode == "funding_gated_reserve"
    surplus_equity_usd = max(0.0, bybit_equity_usd - cfg.bybit_min_equity_floor_usd)
    raw_qty = round_qty_step(cfg.nmr_total_tokens * raw_ratio, nmr_spec.qty_step, nmr_spec.min_qty)
    safe_cap_qty = max_safe_short_qty(
        bybit_equity_usd,
        nmr_px,
        nmr_spec.mmr,
        cfg.bybit_min_squeeze_headroom_mult,
        nmr_spec.qty_step,
        nmr_spec.min_qty,
    )
    if reserve_mode:
        floor_cap_qty = max_safe_short_qty(
            surplus_equity_usd,
            nmr_px,
            nmr_spec.mmr,
            cfg.bybit_floor_headroom_mult,
            nmr_spec.qty_step,
            nmr_spec.min_qty,
        )
        effective_cap_qty = min(safe_cap_qty, floor_cap_qty)
    else:
        effective_cap_qty = safe_cap_qty

    if cfg.bybit_min_equity_floor_usd > 0.0 and bybit_equity_usd <= cfg.bybit_min_equity_floor_usd:
        nmr_qty = 0.0
        nmr_capped = raw_qty > 0.0 or nmr_proxy_active
        nmr_proxy_active = False
    elif nmr_proxy_active:
        nmr_qty = 0.0
        nmr_capped = False
        if reserve_mode:
            proxy_eq_cap = min(
                max(0.0, bybit_equity_usd) * cfg.nmr_proxy_max_equity_mult,
                surplus_equity_usd * cfg.bybit_reserve_proxy_surplus_mult,
            )
        else:
            proxy_eq_cap = max(0.0, bybit_equity_usd) * cfg.nmr_proxy_max_equity_mult
        proxy_notional = min(
            cfg.nmr_total_tokens * cfg.nmr_base_hedge_ratio * nmr_px,
            proxy_eq_cap,
        )
        cands = [c for c in MAJOR_ASSETS if float(ind_row.get(f"{c}_fund_24h_apr_pct", 0.0)) >= 0.0]
        if cands and proxy_notional > 0.0:
            per_usd = proxy_notional / float(len(cands))
            for c in cands:
                px = float(mark_prices.get(c, ind_row.get(f"{c}_close", 0.0)))
                spec = BYBIT_RISK_SPECS[c]
                q = round_qty_step(per_usd / px, spec.qty_step, spec.min_qty) if px > 0.0 else 0.0
                nmr_proxy_qty[c] = q
                nmr_proxy_usd[c] = q * px
    elif raw_qty <= 0.0:
        nmr_qty = 0.0
        nmr_capped = False
    elif reserve_mode:
        # Dual-constraint dynamic reserve: enforce both liquidation headroom and floor-surplus headroom
        # symmetrically (with token deadband handled in rebalance_venue_bar_4h to avoid micro-churn).
        nmr_capped = raw_qty > effective_cap_qty + 1e-12
        nmr_qty = min(raw_qty, effective_cap_qty)
    elif current_nmr_short_qty <= 1e-12:
        # Apply headroom cap strictly on fresh entry.
        nmr_capped = raw_qty > effective_cap_qty + 1e-12
        nmr_qty = min(raw_qty, effective_cap_qty)
    elif raw_qty > current_nmr_short_qty + 1e-12:
        # Apply headroom cap only to additions, never forcing a pro-cyclical cut mid-squeeze.
        max_target = max(current_nmr_short_qty, effective_cap_qty)
        nmr_capped = raw_qty > max_target + 1e-12
        nmr_qty = min(raw_qty, max_target)
    else:
        # Signal itself requested holding or reducing (e.g. squeeze_graduated).
        nmr_qty = raw_qty
        nmr_capped = False
    nmr_ratio = (nmr_qty / cfg.nmr_total_tokens) if cfg.nmr_total_tokens > 0.0 else 0.0
    nmr_notional = nmr_qty * nmr_px
    liq_px = estimate_short_liquidation_price(bybit_equity_usd, nmr_qty, nmr_px, nmr_spec.mmr) if nmr_qty > 0.0 else None
    liq_mult = (liq_px / nmr_px) if (liq_px is not None and nmr_px > 0.0) else None

    # --- Layer 2: Macro Bear CTA on isolated venue equity ---
    rv30 = max(0.20, min(2.00, float(ind_row.get("bear_rv30", 0.50))))
    tsmom_avg = float(ind_row.get("bear_tsmom_avg", 0.0))
    venue_specs = risk_specs_for_venue(cfg.bear_cta_venue)
    layer1_bybit_notional = nmr_notional + sum(nmr_proxy_usd.values())
    bear_eq = hl_equity_usd if cfg.bear_cta_venue == "hyperliquid" else max(0.0, bybit_equity_usd - layer1_bybit_notional * 0.5)
    bear_targets_qty: dict[str, float] = {c: 0.0 for c in MAJOR_ASSETS}
    bear_targets_usd: dict[str, float] = {c: 0.0 for c in MAJOR_ASSETS}
    bear_regime = "OFF"
    bear_breadth_count = 0

    if cfg.bear_cta_mode == "structural_crisis":
        active_coins: list[str] = []
        for c in MAJOR_ASSETS:
            if f"{c}_crisis_active" in ind_row:
                is_active = float(ind_row.get(f"{c}_crisis_active", 0.0)) >= 0.5
            else:
                cc = float(mark_prices.get(c, ind_row.get(f"{c}_close", 0.0)))
                ef = float(ind_row.get(f"{c}_ema_fast", cc))
                es = float(ind_row.get(f"{c}_ema_slow", cc))
                r30 = float(ind_row.get(f"{c}_ret30", 0.0))
                f24 = float(ind_row.get(f"{c}_bear_fund_24h_apr_pct", ind_row.get(f"{c}_fund_24h_apr_pct", 0.0)))
                is_active = cc < ef and ef < es and r30 < cfg.bear_cta_ret30_thresh and f24 >= -50.0
            if is_active:
                active_coins.append(c)
        bear_breadth_count = len(active_coins)
        if len(active_coins) >= cfg.bear_cta_min_breadth:
            bear_regime = "CRISIS_SHORT"
            strength = len(active_coins) / float(len(MAJOR_ASSETS))
            cap_usd = min(cfg.bear_cta_max_notional_usd, max(0.0, bear_eq))
            tot_usd = min(cap_usd, (cfg.bear_cta_target_vol_usd / rv30) * strength)
            per_usd = tot_usd / float(len(active_coins))
            for c in active_coins:
                px = float(mark_prices.get(c, ind_row.get(f"{c}_close", 0.0)))
                spec = venue_specs[c]
                q = round_qty_step(per_usd / px, spec.qty_step, spec.min_qty) if px > 0.0 else 0.0
                bear_targets_qty[c] = q
                bear_targets_usd[c] = q * px
        else:
            bear_regime = "FLAT"
    elif cfg.bear_cta_mode == "legacy_v4_audit":
        # Exact reproduction of B1_V4_voltarget_cta (run_b1_crash_timing.py:287-292) for audit comparison.
        vol_mult = min(2200.0, max(0.0, 720.0 / rv30))
        tot_usd = min(2200.0, max(0.0, tsmom_avg * vol_mult))
        if tot_usd > 0.0:
            bear_regime = "LEGACY_V4"
            per_usd = tot_usd / float(len(MAJOR_ASSETS))
            for c in MAJOR_ASSETS:
                px = float(mark_prices.get(c, ind_row.get(f"{c}_close", 0.0)))
                spec = venue_specs[c]
                q = round_qty_step(per_usd / px, spec.qty_step, spec.min_qty) if px > 0.0 else 0.0
                bear_targets_qty[c] = q
                bear_targets_usd[c] = q * px
        else:
            bear_regime = "FLAT"

    return SignalDecision(
        as_of_ms=int(as_of_ms),
        as_of_utc=as_of_utc,
        nmr_hedge_mode=cfg.nmr_hedge_mode,
        nmr_mark_price=nmr_px,
        nmr_target_short_qty=nmr_qty,
        nmr_target_notional_usd=nmr_notional,
        nmr_target_ratio=nmr_ratio,
        nmr_raw_ratio=raw_ratio,
        nmr_capped_by_headroom=nmr_capped,
        nmr_squeeze_throttled=squeeze_throttled,
        nmr_funding_24h_apr_pct=nmr_f24_apr,
        nmr_ema20=nmr_ema20,
        nmr_liq_price_usd=liq_px,
        nmr_squeeze_mult_to_liq=liq_mult,
        bear_cta_mode=cfg.bear_cta_mode,
        bear_cta_venue=cfg.bear_cta_venue,
        bear_regime=bear_regime,
        bear_rv30=rv30,
        bear_tsmom_avg=tsmom_avg,
        bear_targets_short_qty=bear_targets_qty,
        bear_targets_notional_usd=bear_targets_usd,
        nmr_proxy_active=nmr_proxy_active,
        nmr_proxy_targets_short_qty=nmr_proxy_qty,
        nmr_proxy_targets_notional_usd=nmr_proxy_usd,
        bear_breadth_count=bear_breadth_count,
    )
