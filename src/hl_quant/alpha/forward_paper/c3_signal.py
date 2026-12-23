"""Causal signal math for C3 multi-venue 48h spot-volume surge candidates.

Replicates the validated Track C signal:
- Per-venue daily ``log(volume)`` z-score over a trailing 42-day window (min 28 obs),
  strictly lagged by 1 completed UTC day (``shift(1)``), clipped to ``[-4, 4]``.
- Composite z-score = cross-venue median across available venues.
- Cross-sectional OLS neutralization vs constant, 28d BTC beta, 21d momentum, and
  7d funding rate; scaled to ``gross_target=0.80``, capped at ``max_weight=0.15``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_UNIVERSE: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "DOGE",
    "ADA",
    "AVAX",
    "LINK",
    "DOT",
    "LTC",
    "BCH",
    "UNI",
    "AAVE",
    "NEAR",
    "ATOM",
    "ARB",
    "OP",
    "SUI",
    "APT",
    "FIL",
    "TRX",
    "ALGO",
    "ETC",
    "HBAR",
    "INJ",
    "SEI",
    "TIA",
    "WIF",
    "BONK",
    "ENA",
    "CRV",
    "LDO",
)

C3_4V_VENUES: tuple[str, ...] = ("coinbase", "kraken", "upbit", "bitfinex")
C3_CBKRUP_VENUES: tuple[str, ...] = ("coinbase", "kraken", "upbit")


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    """Static definition of an isolated forward-paper C3 candidate."""

    candidate_id: str
    label_en: str
    label_ru: str
    venues: tuple[str, ...]
    rebalance_hours: int = 48
    gross_target: float = 0.80
    max_weight: float = 0.15
    min_coins: int = 6
    taker_fee_bps: float = 5.0
    maker_fee_bps: float = 1.5
    initial_capital_usd: float = 25_000.0
    target_cycles: int = 15
    signal_kind: str = "c3_spot_surge"


CANDIDATE_SPECS: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        candidate_id="C3_4v_comp_48h",
        label_en="4-Venue Spot Surge (CB+KR+UP+BF · 48h)",
        label_ru="Спот-всплеск 4 бирж (CB+KR+UP+BF · 48ч)",
        venues=C3_4V_VENUES,
    ),
    CandidateSpec(
        candidate_id="C3_cbkrup_48h",
        label_en="3-Venue Spot Surge (CB+KR+UP · 48h)",
        label_ru="Спот-всплеск 3 бирж (CB+KR+UP · 48ч)",
        venues=C3_CBKRUP_VENUES,
    ),
    CandidateSpec(
        candidate_id="UW_gex_beta_tilt_24h",
        label_en="UW Crypto-Proxy GEX Beta Tilt (24h · 50% Gross)",
        label_ru="UW GEX Beta-Тилт крипто-прокси (24ч · 50% gross)",
        venues=("unusual_whales", "hyperliquid"),
        rebalance_hours=24,
        gross_target=0.50,
        max_weight=0.10,
        min_coins=10,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=30,
        signal_kind="uw_gex_beta_tilt",
    ),
    CandidateSpec(
        candidate_id="Carry_rmom_48h",
        label_en="Carry-Aligned Residual Momentum + DVOL (48h)",
        label_ru="Кэрри × Остаточный импульс + DVOL (48ч)",
        venues=("hyperliquid", "deribit"),
        rebalance_hours=48,
        gross_target=1.00,
        max_weight=0.15,
        min_coins=8,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=15,
        signal_kind="carry_rmom_48h",
    ),
    CandidateSpec(
        candidate_id="HIP3_pead_opt_10d",
        label_en="HIP-3 Equities PEAD + Options/Darkpool (10d)",
        label_ru="HIP-3 Акции PEAD + Опционы/Даркпул (10д)",
        venues=("unusual_whales", "hyperliquid"),
        rebalance_hours=48,
        gross_target=1.00,
        max_weight=0.15,
        min_coins=6,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=15,
        signal_kind="hip3_pead_opt_10d",
    ),
    CandidateSpec(
        candidate_id="Xfund_spread_24h",
        label_en="Cross-Venue Funding Spread HL−CEX (24h)",
        label_ru="Межбиржевой спред фандинга HL−CEX (24ч)",
        venues=("hyperliquid", "binance"),
        rebalance_hours=24,
        gross_target=1.00,
        max_weight=0.15,
        min_coins=8,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=30,
        signal_kind="xfund_spread_24h",
    ),
    CandidateSpec(
        candidate_id="Cascade_absorb_24h",
        label_en="Liquidation Cascade Absorption (4h/24h hold)",
        label_ru="Поглощение каскадов ликвидаций (4ч/24ч)",
        venues=("hyperliquid",),
        rebalance_hours=4,
        gross_target=1.00,
        max_weight=0.25,
        min_coins=4,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=90,
        signal_kind="cascade_absorb_24h",
    ),
    CandidateSpec(
        candidate_id="UW_borrow_tilt_48h",
        label_en="UW Crypto-Proxy Borrow Fee Tilt (48h · 80% Gross)",
        label_ru="UW Borrow-Fee Beta-Тилт крипто-прокси (48ч · 80% gross)",
        venues=("unusual_whales", "hyperliquid"),
        rebalance_hours=48,
        gross_target=0.80,
        max_weight=0.10,
        min_coins=6,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=15,
        signal_kind="uw_borrow_tilt_48h",
    ),
    CandidateSpec(
        candidate_id="MV_carry_48h",
        label_en="4-Venue Spot Surge + Neg Funding Carry (48h)",
        label_ru="Спот-всплеск 4 бирж + Кэрри фандинга (48ч)",
        venues=C3_4V_VENUES + ("hyperliquid",),
        rebalance_hours=48,
        gross_target=1.00,
        max_weight=0.15,
        min_coins=6,
        taker_fee_bps=5.0,
        maker_fee_bps=1.5,
        initial_capital_usd=25_000.0,
        target_cycles=15,
        signal_kind="mv_carry_48h",
    ),
)


def _venue_volume_z(
    venue_df: pd.DataFrame,
    all_days: pd.Index,
    coins: Sequence[str],
    *,
    venue: str,
    window: int = 42,
    min_periods: int = 28,
) -> pd.DataFrame:
    """Compute strictly lagged daily log-volume z-score for one exchange."""
    if venue_df.empty:
        return pd.DataFrame(np.nan, index=all_days, columns=list(coins), dtype=float)
    pv = (
        venue_df.pivot_table(index="day", columns="coin", values="volume", aggfunc="last")
        .reindex(index=all_days, columns=list(coins))
        .astype(float)
    )
    pq = (
        venue_df.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last")
        .reindex(index=all_days, columns=list(coins))
        .astype(float)
    )
    min_quote = 1e7 if venue == "upbit" else 1e4
    pv = pv.where(pq >= min_quote)
    lv = pd.DataFrame(np.log(pv.where(pv > 0.0)), index=all_days, columns=list(coins), dtype=float)
    mu = lv.rolling(window, min_periods=min_periods).mean().shift(1)
    sd = lv.rolling(window, min_periods=min_periods).std().shift(1).replace(0.0, np.nan)
    return ((lv - mu) / sd).clip(-4.0, 4.0)


def _neutralize_row(
    raw_row: np.ndarray,
    beta_row: np.ndarray,
    mom_row: np.ndarray,
    fund_row: np.ndarray,
    valid_row: np.ndarray,
    coins: Sequence[str],
    *,
    min_coins: int = 6,
    gross_target: float = 0.80,
    max_weight: float = 0.15,
) -> dict[str, float]:
    """OLS-neutralize one cross-sectional signal row and scale to bounded gross exposure."""
    ok = valid_row & np.isfinite(raw_row) & np.isfinite(beta_row) & np.isfinite(mom_row) & np.isfinite(fund_row)
    idx = np.flatnonzero(ok)
    if len(idx) < min_coins:
        return {}
    y = raw_row[idx].astype(float)
    if float(np.nanstd(y)) < 1e-12:
        return {}
    x_cols = [np.ones(len(idx), dtype=float)]
    for factor in (beta_row[idx], mom_row[idx], fund_row[idx]):
        f = factor.astype(float)
        if float(np.nanstd(f)) > 1e-12:
            x_cols.append((f - float(np.mean(f))) / float(np.std(f)))
    x = np.column_stack(x_cols)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    resid = resid - float(np.mean(resid))
    abs_sum = float(np.sum(np.abs(resid)))
    if abs_sum < 1e-12:
        return {}
    w = resid * (gross_target / abs_sum)
    # Iteratively clip per-coin weight while preserving zero sum and gross target.
    for _ in range(4):
        w = np.clip(w, -max_weight, max_weight)
        w = w - float(np.mean(w))
        s = float(np.sum(np.abs(w)))
        if s > gross_target and s > 1e-12:
            w = w * (gross_target / s)
    return {str(coins[int(i)]): round(float(val), 6) for i, val in zip(idx, w, strict=True) if abs(val) > 1e-5}


def compute_c3_target_weights(
    venue_daily: pd.DataFrame,
    perp_daily: pd.DataFrame,
    *,
    venues: Sequence[str],
    as_of_utc: pd.Timestamp,
    funding_daily: pd.DataFrame | None = None,
    min_perp_quote_vol: float = 5_000_000.0,
    min_coins: int = 6,
    gross_target: float = 0.80,
    max_weight: float = 0.15,
) -> dict[str, float]:
    """Compute strictly causal target weights using only UTC days strictly before ``as_of_utc``."""
    cutoff_day = pd.Timestamp(as_of_utc).tz_convert("UTC").floor("D")
    if perp_daily.empty:
        return {}
    perp = perp_daily.copy()
    perp["day"] = pd.to_datetime(perp["day"], utc=True).dt.floor("D")
    perp = perp[perp["day"] < cutoff_day]
    if perp.empty:
        return {}

    close = perp.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index()
    qvol = perp.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close)
    all_days = close.index
    coins = sorted(str(c) for c in close.columns)
    close = close.reindex(index=all_days, columns=coins).astype(float)
    qvol = qvol.reindex(index=all_days, columns=coins).astype(float)

    if len(all_days) < 30:
        return {}

    sv = venue_daily.copy() if not venue_daily.empty else pd.DataFrame(columns=["day", "venue", "coin", "volume", "quote_vol"])
    if not sv.empty:
        sv["day"] = pd.to_datetime(sv["day"], utc=True).dt.floor("D")
        sv = sv[sv["day"] < cutoff_day]

    venue_mats: list[np.ndarray] = []
    for v in venues:
        sub = sv[sv["venue"] == v] if not sv.empty else sv
        z_df = _venue_volume_z(sub, all_days, coins, venue=v)
        venue_mats.append(z_df.to_numpy(dtype=float))
    if not venue_mats:
        return {}
    stacked = np.stack(venue_mats, axis=0)
    last_slice = stacked[:, -1, :]
    comp_last = np.full(last_slice.shape[1], np.nan, dtype=float)
    valid_cols = np.any(np.isfinite(last_slice), axis=0)
    if np.any(valid_cols):
        comp_last[valid_cols] = np.nanmedian(last_slice[:, valid_cols], axis=0)

    r1d = close.pct_change(fill_method=None)
    btc_series = r1d["BTC"] if "BTC" in r1d.columns else r1d.mean(axis=1)
    btc_var = btc_series.rolling(28, min_periods=14).var().replace(0.0, np.nan)
    beta_last = np.array(
        [float(r1d[c].rolling(28, min_periods=14).cov(btc_series).iloc[-1] / btc_var.iloc[-1]) if np.isfinite(btc_var.iloc[-1]) else np.nan for c in coins],
        dtype=float,
    )
    mom_last = close.pct_change(21, fill_method=None).iloc[-1].to_numpy(dtype=float)
    if funding_daily is not None and not funding_daily.empty:
        fd = funding_daily.copy()
        fd["day"] = pd.to_datetime(fd["day"], utc=True).dt.floor("D")
        fd = fd[fd["day"] < cutoff_day]
        f_piv = fd.pivot_table(index="day", columns="coin", values="funding_rate", aggfunc="sum").reindex(index=all_days, columns=coins).fillna(0.0)
        fund_last = f_piv.rolling(7, min_periods=1).mean().iloc[-1].to_numpy(dtype=float)
    else:
        fund_last = np.zeros(len(coins), dtype=float)

    valid_last = ((qvol.iloc[-1] >= min_perp_quote_vol) & close.iloc[-1].notna()).to_numpy(dtype=bool)
    return _neutralize_row(
        comp_last,
        beta_last,
        mom_last,
        fund_last,
        valid_last,
        coins,
        min_coins=min_coins,
        gross_target=gross_target,
        max_weight=max_weight,
    )
