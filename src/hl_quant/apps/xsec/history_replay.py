"""Replay a cross-sectional paper book over hourly history with the same engine that runs it live.

Every step calls ``run_xsec_alpha_paper_tick`` with the candles and funding known at that hour, so signals,
stops, cooldowns, deadbands and costs are the live ones. What history does not have is approximated: open
interest is today's value and the impact spread is constant. The coin list is today's too, so the result is
biased towards survivors. Idle cash earns nothing here, while live books lend it out.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.domain.share_history import simulate_hwm_net_series

HOUR_MS = 3_600_000
#: Longest signal lookback of the books (30 days of funding) plus a margin.
WARMUP_HOURS = 792
#: The tick runs shortly after the hour closes, as in production.
TICK_DELAY_MS = 5 * 60_000
#: A book whose equity has not moved for this many days at the end holds nothing: its drawdown limit stopped it.
STOPPED_DAYS = 7


@dataclass(frozen=True, slots=True)
class CoinHistory:
    """Closed hourly bars ``{t, h, l, c, v}`` by open time, funding by settlement hour, and today's OI."""

    bars: dict[int, dict[str, Any]]
    funding: dict[int, float]
    oi_usd: float


def coin_history(bars: list[list[float]], funding: list[list[float]], oi_usd: float) -> CoinHistory:
    """``bars`` are ``[t, h, l, c, v]`` rows, ``funding`` are ``[time, rate]`` rows."""
    return CoinHistory(
        bars={int(t): {"t": int(t), "h": h, "l": low, "c": c, "v": v} for t, h, low, c, v in bars},
        funding={round(t / HOUR_MS) * HOUR_MS: rate for t, rate in funding},
        oi_usd=oi_usd,
    )


def _utc_day(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def replay_book(
    cfg: XSecAlphaConfig,
    history: Mapping[str, CoinHistory],
    *,
    end_ms: int,
    start_ms: int | None = None,
    impact_spread_bps: float = 5.0,
) -> dict[str, Any]:
    """Run ``cfg`` hour by hour up to ``end_ms`` and return its daily net return curve and totals."""
    from hl_quant.hl_xsec_alpha_paper import run_xsec_alpha_paper_tick

    cfg = replace(cfg, idle_cash_lending_apr_pct=0.0)
    hours = sorted(history["BTC"].bars)
    first = WARMUP_HOURS if start_ms is None else max(WARMUP_HOURS, sum(1 for h in hours if h < start_ms))
    by_day: dict[str, float] = {}
    state: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(first, len(hours)):
            close_ms = hours[i] + HOUR_MS
            if close_ms > end_ms:
                break
            window = hours[i - WARMUP_HOURS : i + 1]
            ctxs, candles, funding = {}, {}, {}
            for coin, h in history.items():
                rows = [h.bars[t] for t in window if t in h.bars]
                # A coin joins once it has the whole window: no signals from a half-filled lookback.
                if len(rows) < WARMUP_HOURS or hours[i] not in h.bars:
                    continue
                day_vol = sum(r["c"] * r["v"] for r in rows[-24:])
                ctxs[coin] = {
                    "mark_px": rows[-1]["c"],
                    "oi_usd": h.oi_usd,
                    "day_vol_usd": day_vol,
                    "impact_spread_bps": impact_spread_bps,
                }
                candles[coin] = rows
                funding[coin] = [
                    {"time": t + HOUR_MS, "fundingRate": h.funding[t + HOUR_MS]} for t in window if t + HOUR_MS in h.funding
                ]
            res = run_xsec_alpha_paper_tick(
                state_dir=Path(tmp),
                cfg=cfg,
                now_ms=close_ms + TICK_DELAY_MS,
                live_ctxs=ctxs,
                candles_by_coin=candles,
                funding_by_coin=funding,
            )
            state = res["state"]
            by_day[_utc_day(hours[i])] = float(state["equity_usd"])
    return summarize(by_day, cfg.starting_capital_usd, state)


def summarize(by_day: Mapping[str, float], starting_capital_usd: float, state: Mapping[str, Any]) -> dict[str, Any]:
    """Daily curve in % after the same fund fees as the live book's net curve."""
    if not by_day:
        return {"dates": [], "return_pct": []}
    dates = sorted(by_day)
    day_before = datetime.fromtimestamp(
        datetime.fromisoformat(dates[0]).replace(tzinfo=timezone.utc).timestamp() - 86_400, tz=timezone.utc
    )
    dates = [day_before.strftime("%Y-%m-%d"), *dates]
    gross = [1.0, *(by_day[d] / starting_capital_usd for d in dates[1:])]
    net = simulate_hwm_net_series(dates, gross)
    daily = [b / a - 1.0 for a, b in zip(net, net[1:], strict=False)]
    mean = sum(daily) / len(daily)
    sd = math.sqrt(sum((x - mean) ** 2 for x in daily) / (len(daily) - 1)) if len(daily) > 1 else 0.0
    peak, max_dd = net[0], 0.0
    for x in net:
        peak = max(peak, x)
        max_dd = max(max_dd, 1.0 - x / peak)
    still = 0
    while still < len(gross) - 1 and gross[-1 - still] == gross[-2 - still]:
        still += 1
    return {
        "dates": dates,
        "return_pct": [round((x - 1.0) * 100.0, 3) for x in net],
        "sharpe": round(mean / sd * math.sqrt(365.0), 2) if sd > 0 else None,
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "costs_usd": round(float(state.get("cum_costs_usd") or 0.0), 2),
        "stopped_on": dates[len(dates) - still] if still >= STOPPED_DAYS else None,
        "stops": int(state.get("stop_loss_triggers_count") or 0),
    }
