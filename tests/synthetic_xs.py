"""Deterministic offline candles, funding and contexts for cross-sectional strategy tests."""

from __future__ import annotations

import math
from typing import Any


def make_synthetic_market(
    now_ms: int,
    *,
    coins: list[str] | None = None,
    n_hours: int = 800,
    seed_offset: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build deterministic synthetic HyperCore market inputs for 5-sleeve XS testing."""
    universe = coins or [
        "BTC",
        "ETH",
        "SOL",
        "ARB",
        "OP",
        "AVAX",
        "DOGE",
        "LINK",
        "SUI",
        "APT",
        "TIA",
        "INJ",
        "SEI",
        "NEAR",
    ]
    hour_ms = 3_600_000
    end_h = (now_ms // hour_ms) * hour_ms
    start_h = end_h - (n_hours - 1) * hour_ms

    ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}

    for idx, coin in enumerate(universe):
        base_px = 50_000.0 if coin == "BTC" else 100.0 + idx * 15.0
        px = base_px
        c_rows: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        for h_i in range(n_hours):
            t_open = start_h + h_i * hour_ms
            t_close = t_open + hour_ms - 1
            # Deterministic varied returns + intrabar range for CLV/Vol-Surge/VR/Reversal
            btc_wave = 0.004 * math.sin((h_i + seed_offset) * 0.17)
            alt_wave = 0.006 * math.cos((h_i + seed_offset) * (0.11 + 0.02 * idx) + idx)
            ret = btc_wave if coin == "BTC" else (0.9 + 0.1 * (idx % 4)) * btc_wave + alt_wave
            # Give recent 24h strong cross-sectional dispersion
            if h_i >= n_hours - 24:
                ret += (0.003 if idx % 2 == 0 else -0.003) * (1.0 + 0.1 * (idx % 5))
            o_px = px
            c_px = max(0.5, o_px * math.exp(ret))
            spread_amp = 0.005 * max(o_px, c_px)
            # Bias CLV high for even coins, low for odd coins
            if idx % 2 == 0:
                h_px = max(o_px, c_px) + 0.2 * spread_amp
                l_px = min(o_px, c_px) - 1.2 * spread_amp
            else:
                h_px = max(o_px, c_px) + 1.2 * spread_amp
                l_px = min(o_px, c_px) - 0.2 * spread_amp
            vol_mult = 2.2 if (idx % 3 == 0 and h_i >= n_hours - 12) else 1.0
            c_rows.append(
                {
                    "t": t_open,
                    "T": t_close,
                    "o": f"{o_px:.6f}",
                    "h": f"{h_px:.6f}",
                    "l": f"{l_px:.6f}",
                    "c": f"{c_px:.6f}",
                    "v": f"{(100_000.0 * vol_mult / max(c_px, 1.0)):.4f}",
                }
            )
            f_rate = 0.000015 * math.sin((h_i + seed_offset) * 0.23 + idx)
            if h_i >= n_hours - 8:
                f_rate += 0.00008 if idx % 2 == 0 else -0.00008
            f_rows.append({"time": t_open, "fundingRate": f"{f_rate:.8f}"})
            px = c_px

        ctxs[coin] = {
            "mark_px": px,
            "oracle_px": px * (1.0 + (0.0004 if idx % 2 == 0 else -0.0004)),
            "mid_px": px,
            "oi_usd": 40_000_000.0,
            "day_vol_usd": 60_000_000.0,
            "impact_spread_bps": 4.0 + (idx % 3) * 2.0,
            "funding_hourly": float(f_rows[-1]["fundingRate"]),
        }
        candles[coin] = c_rows
        funding[coin] = f_rows
    return ctxs, candles, funding
