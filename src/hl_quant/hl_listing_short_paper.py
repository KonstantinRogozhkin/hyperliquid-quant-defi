"""Read-only New-Listing Short Paper Sleeve (HyperCore main-dex perps, BTC-beta hedged).

Zero orders placed. Event-driven sleeve validated on every Hyperliquid main-dex perp listed
between 2024-10 and 2026-10 (78 listings, delisted included, daily bars + real funding):

- **Signal:** a freshly listed perp is shorted at the close of its first full UTC day
  (``entry_after_days=1``) **only if** its first-two-day notional volume is
  ``>= min_first_days_volume_usd`` ($20M). Thin listings (< $5M) are the squeeze source
  (-53% mean per 14d trade) and are skipped.
- **Hedge:** long BTC perp at ``btc_hedge_beta=1.5`` x listing notional (short new listings
  carry ~1.4 BTC beta, so beta-1 hedging leaves a hidden market short).
- **Exit:** ``hold_days=30`` time stop, catastrophe stop when mark >= entry x (1 + 100%),
  or delisting. No new entries while sleeve drawdown >= ``max_dd_halt_pct``.
- **Research evidence (2026-12-05, independently re-verified on live HL data):**
  - *No-stop baseline (`>= $20M`, 30d, beta-1.5):* 44 events, +19.0% mean (+30.7% median),
    hit 79.5%, t=2.24 (bootstrap P(mean<=0)=2.0%), all 3 years positive; single-trade tails
    down to -237.7% of notional.
  - *With implemented +100% catastrophe stop (`daily_high` trigger):* +10.8% mean (+26.5%
    median), hit 70.5%, t=1.30 (P(mean<=0)=9.6%), residual BTC beta -0.15. Stopping squeezes
    that later reversed turns 2024 (n=8) and 2026 (n=6) flat/negative on single-trade mean,
    while sequential $50k portfolio simulation (10% slot, max 6 slots, 25% DD halt) still
    produces +34.9% CAGR, Sharpe 1.25, MaxDD 20.8% (+29.8% CAGR / 1.09 Sharpe / 23.8% MaxDD
    with +5% extra stop slippage). Kept at 0% Autopilot allocation until 6+ live paper trades.

Accounting: equity = start + realized + unrealized (listing short + BTC hedge MTM) +
funding (short receives, hedge pays) - costs (taker + slippage both legs, both sides).
State is written atomically; duplicate invocations inside ``min_tick_spacing_minutes`` are
skipped (idempotent clock). Listings are discovered from ``meta`` universe diffs; the first
run only bootstraps the known universe (optionally seeded with ``seed_coins``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant.apps.entry_halt import stop_entries
from hl_quant.storage.paper_ledger import (
    commit_paper_tick,
    read_paper_state,
    serialized_tick,
)

STRATEGY_ID = "listing_short_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MINUTE_MS = 60_000
MAX_SKIP_LOG = 50
LISTING_LOOKBACK_DAYS = 60  # candle window used to locate the true listing day
_MAX_FUNDING_PAGES = 10  # up to 5,000 hourly settlements (~208d) per catch-up tick
_INTRAHOUR_INTERVAL_MS: dict[str, int] = {
    "1m": MINUTE_MS,
    "3m": 3 * MINUTE_MS,
    "5m": 5 * MINUTE_MS,
    "15m": 15 * MINUTE_MS,
    "30m": 30 * MINUTE_MS,
    "1h": HOUR_MS,
}
_MAX_CANDLES_PER_SNAPSHOT = 4_500


@dataclass(frozen=True, slots=True)
class ListingShortConfig:
    starting_capital_usd: float = 50_000.0
    slot_notional_frac: float = 0.10  # listing-short notional per slot as a share of equity
    max_slots: int = 6
    btc_hedge_beta: float = 1.5
    entry_after_days: int = 1  # enter at close of day N after the listing day (day 0 is partial)
    max_entry_lag_hours: float = 24.0  # skip if the entry window was missed by more than this
    min_first_days_volume_usd: float = 20_000_000.0
    hold_days: float = 30.0
    stop_loss_frac: float = 1.0  # catastrophe stop: mark/high >= entry * (1 + stop_loss_frac)
    stop_slippage_bps: float = 50.0  # conservative stop-execution slippage modeled above trigger (bps)
    use_intrahour_high_stop: bool = True  # check 15m/1m candle highs between ticks for intra-hour stop breaches
    intrahour_candle_interval: str = "15m"  # Hyperliquid candleSnapshot interval ("1m", "5m", "15m")
    max_missing_ticks: int = 3  # consecutive missing-market ticks before conservative stale_missing_exit
    missing_market_adverse_haircut_pct: float = 10.0  # adverse move (%) on unconfirmed stale exit / unsettleable delisting
    listing_cost_bps_per_side: float = 14.5  # 4.5 bps taker + ~10 bps slippage on a fresh book
    btc_cost_bps_per_side: float = 4.5
    max_dd_halt_pct: float = 25.0
    min_tick_spacing_minutes: float = 10.0
    enable_idle_cash_sweep: bool = False
    idle_cash_lending_apr_pct: float | None = None
    margin_buffer_share: float = 0.04


def default_listing_short_config(**overrides: Any) -> ListingShortConfig:
    return ListingShortConfig(**overrides)


@dataclass(slots=True)
class ListingPosition:
    coin: str
    entry_ms: int
    entry_px: float
    size: float  # base units shorted (positive number)
    notional_usd: float
    btc_entry_px: float
    btc_size: float  # BTC units held long as hedge
    day0_ms: int
    first_days_volume_usd: float
    funding_usd: float = 0.0
    cum_cost_usd: float = 0.0  # entry + exit costs; ``costs_usd`` before the ledger-key contract
    last_mark_px: float = 0.0
    last_btc_px: float = 0.0
    last_coin_funding_ms: int = 0
    last_btc_funding_ms: int = 0
    market_status: str = "active"  # "active" | "missing_market" | "confirmed_delisting" | "stale_missing_exit"
    missing_ticks: int = 0
    stale_price: bool = False
    last_active_tick_ms: int = 0
    last_stop_checked_ms: int = 0
    timeline_snapshots: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


_LISTING_POSITION_FIELDS: frozenset[str] = frozenset(f.name for f in fields(ListingPosition))


def _position_from_dict(raw: dict[str, Any]) -> ListingPosition:
    filtered = {k: v for k, v in raw.items() if k in _LISTING_POSITION_FIELDS}
    if "cum_cost_usd" not in filtered and "costs_usd" in raw:
        filtered["cum_cost_usd"] = raw["costs_usd"]  # position saved before the ledger-key contract
    return ListingPosition(**filtered)


# --------------------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------------------------


def _fmt_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def detect_new_listings(universe: list[dict[str, Any]], known_coins: dict[str, int], now_ms: int) -> list[str]:
    """Return live (non-delisted) coins in ``universe`` that are not yet in ``known_coins``."""
    out: list[str] = []
    for asset in universe:
        name = str((asset or {}).get("name") or "").strip()
        if not name or name in known_coins or bool(asset.get("isDelisted")):
            continue
        out.append(name)
    return out


def evaluate_listing_entry(
    daily_candles: list[dict[str, Any]],
    *,
    now_ms: int,
    cfg: ListingShortConfig,
    window_start_ms: int | None = None,
) -> dict[str, Any]:
    """Decide ``wait`` / ``enter`` / ``skip`` for a pending listing from its daily candles.

    Volume is the notional of days ``0..entry_after_days`` (base volume x close), which is fully
    known at the entry time (close of day ``entry_after_days``): the gate is causal. When the
    candles were requested from ``window_start_ms`` and the history already starts at that
    boundary, the coin traded before the window (re-listing / seeded old coin): it is skipped
    instead of mistaking the window edge for the listing day.
    """
    if not daily_candles:
        return {"action": "wait", "reason": "no_candles"}
    bars = sorted(daily_candles, key=lambda c: int(c.get("t", 0)))
    day0_ms = int(bars[0].get("t", 0))
    if window_start_ms is not None and day0_ms <= int(window_start_ms) + DAY_MS:
        return {"action": "skip", "reason": "not_fresh_listing", "day0_ms": day0_ms}
    entry_open_ms = day0_ms + (cfg.entry_after_days + 1) * DAY_MS
    if now_ms < entry_open_ms:
        return {"action": "wait", "reason": "before_entry_window", "day0_ms": day0_ms, "entry_open_ms": entry_open_ms}
    if now_ms > entry_open_ms + int(cfg.max_entry_lag_hours * HOUR_MS):
        return {"action": "skip", "reason": "stale_listing", "day0_ms": day0_ms}
    # Strictly causal day 0..entry_after_days slice (< entry_open_ms) so a missing day-1 bar
    # can never pull day-2 volume into the entry filter (zero look-ahead).
    by_t: dict[int, dict[str, Any]] = {}
    for c in bars:
        t_c = int(c.get("t", 0))
        if day0_ms <= t_c < entry_open_ms:
            by_t[t_c] = c
    first = [by_t[t] for t in sorted(by_t)]
    if len(first) < cfg.entry_after_days + 1:
        return {"action": "wait", "reason": "incomplete_first_days", "day0_ms": day0_ms}
    vol_usd = sum(_f(c.get("v")) * _f(c.get("c")) for c in first)
    if vol_usd < cfg.min_first_days_volume_usd:
        return {"action": "skip", "reason": "thin_listing", "day0_ms": day0_ms, "first_days_volume_usd": round(vol_usd, 2)}
    return {"action": "enter", "reason": "ok", "day0_ms": day0_ms, "first_days_volume_usd": round(vol_usd, 2)}


def position_mtm(pos: ListingPosition, mark_px: float, btc_px: float) -> float:
    """Unrealized price P&L of the short listing leg plus the long BTC hedge (USD)."""
    short_pnl = pos.size * (pos.entry_px - mark_px)
    hedge_pnl = pos.btc_size * (btc_px - pos.btc_entry_px)
    return short_pnl + hedge_pnl


def conservative_missing_exit_price(pos: ListingPosition, cfg: ListingShortConfig) -> float:
    """Conservative exit price when a market disappears unconfirmed or delists without settlement_px.

    Uses ``max(last_mark_px, entry_px)`` scaled up by ``missing_market_adverse_haircut_pct`` so an
    unconfirmed disappearance can never book phantom profit from a stale favourable mark and never
    erase an already-accrued adverse squeeze move.
    """
    last_px = pos.last_mark_px if pos.last_mark_px > 0.0 else pos.entry_px
    ref_px = max(last_px, pos.entry_px)
    haircut_mult = 1.0 + max(0.0, float(cfg.missing_market_adverse_haircut_pct)) / 100.0
    return ref_px * haircut_mult


def resolve_position_market_status(
    pos: ListingPosition,
    *,
    in_universe: bool,
    mark_px: float,
    is_confirmed_delisted: bool,
    cfg: ListingShortConfig,
) -> tuple[str, int, bool]:
    """Advance the explicit market-status state machine for an open listing-short position.

    Returns ``(market_status, missing_ticks, stale_price)``:
    - ``"confirmed_delisting"``: explicitly flagged ``isDelisted`` in meta or passed in ``delisted_coins``.
    - ``"active"``: present in live universe with positive mark; resets ``missing_ticks = 0``.
    - ``"missing_market"``: ticks ``1..max_missing_ticks - 1`` missing; holds with ``stale_price=True``.
    - ``"stale_missing_exit"``: ``missing_ticks >= max_missing_ticks``; forces conservative adverse exit.
    """
    if is_confirmed_delisted:
        return "confirmed_delisting", int(pos.missing_ticks), False
    if in_universe and mark_px > 0.0:
        return "active", 0, False
    next_missing = int(pos.missing_ticks) + 1
    limit = max(1, int(cfg.max_missing_ticks))
    if next_missing >= limit:
        return "stale_missing_exit", next_missing, True
    return "missing_market", next_missing, True


def compute_stop_execution_price(
    entry_px: float,
    *,
    cfg: ListingShortConfig,
    mark_px: float = 0.0,
    max_high_px: float = 0.0,
    trigger_open_px: float = 0.0,
) -> float:
    """Compute conservative short stop-loss fill price modeling stop slippage and gap-through opens.

    - Standard wick/cross breach: ``stop_trigger_px * (1 + stop_slippage_bps / 1e4)``.
    - Gap-up open above ``stop_trigger_px``: ``trigger_open_px * (1 + stop_slippage_bps / 1e4)``
      clamped up to ``max_high_px`` (never better than ``slipped_trigger_px``).
    - Snapshot-only breach (no intra-hour candle): ``max(slipped_trigger_px, mark_px)``.
    """
    stop_trigger_px = entry_px * (1.0 + cfg.stop_loss_frac)
    slip_mult = 1.0 + max(0.0, float(cfg.stop_slippage_bps)) / 1e4
    slipped_trigger_px = stop_trigger_px * slip_mult
    if trigger_open_px > stop_trigger_px:
        gap_fill_px = trigger_open_px * slip_mult
        if max_high_px > 0.0:
            gap_fill_px = min(gap_fill_px, max(max_high_px, slipped_trigger_px))
        return max(slipped_trigger_px, gap_fill_px)
    if max_high_px <= 0.0 and mark_px > stop_trigger_px:
        return max(slipped_trigger_px, mark_px)
    if trigger_open_px <= 0.0 and mark_px > slipped_trigger_px:
        return min(mark_px, max_high_px) if max_high_px > 0.0 else mark_px
    return slipped_trigger_px


def extract_intrahour_stop_signal(
    candles: list[dict[str, Any]],
    *,
    entry_px: float,
    entry_ms: int,
    window_start_ms: int,
    now_ms: int,
    cfg: ListingShortConfig,
) -> dict[str, Any]:
    """Scan intra-hour (1m/5m/15m) candles in ``[window_start_ms, now_ms]`` for worst high & stop trigger."""
    stop_trigger_px = entry_px * (1.0 + cfg.stop_loss_frac)
    valid_bars: list[tuple[int, dict[str, Any]]] = []
    for idx, c in enumerate(candles or []):
        if not isinstance(c, dict):
            continue
        has_t = c.get("t") is not None
        t_open = int(_f(c.get("t"), -1.0)) if has_t else -1
        t_close = int(_f(c.get("T"), -1.0)) if c.get("T") is not None else -1
        if has_t and t_open >= 0:
            if t_open > now_ms:
                continue
            if t_open < entry_ms:
                continue
            if t_close >= 0:
                if t_close <= window_start_ms:
                    continue
            elif t_open < window_start_ms:
                continue
        high_px = _f(c.get("h", c.get("high")))
        if high_px <= 0.0:
            continue
        sort_key = t_open if t_open >= 0 else idx
        valid_bars.append((sort_key, c))

    valid_bars.sort(key=lambda item: item[0])
    max_high_px = 0.0
    triggered = False
    trigger_ms: int | None = None
    trigger_open_px = 0.0
    trigger_high_px = 0.0
    trigger_close_px = 0.0
    latest_bar_end_ms = 0
    for _sk, bar in valid_bars:
        t_open_b = int(_f(bar.get("t"), -1.0)) if bar.get("t") is not None else -1
        t_close_b = int(_f(bar.get("T"), -1.0)) if bar.get("T") is not None else -1
        if t_close_b >= 0:
            bar_end_ms = t_close_b + 1
        elif t_open_b >= 0:
            bar_end_ms = t_open_b
        else:
            bar_end_ms = now_ms
        if bar_end_ms > latest_bar_end_ms:
            latest_bar_end_ms = bar_end_ms
        h_px = _f(bar.get("h", bar.get("high")))
        if h_px > max_high_px:
            max_high_px = h_px
        if not triggered and h_px >= stop_trigger_px:
            triggered = True
            trigger_ms = int(_f(bar.get("t"), 0.0)) if bar.get("t") is not None else None
            trigger_open_px = _f(bar.get("o", bar.get("open")))
            trigger_high_px = h_px
            trigger_close_px = _f(bar.get("c", bar.get("close")))

    return {
        "bars_checked": len(valid_bars),
        "max_high_px": max_high_px,
        "stop_trigger_px": stop_trigger_px,
        "triggered": triggered,
        "trigger_ms": trigger_ms,
        "trigger_open_px": trigger_open_px,
        "trigger_high_px": trigger_high_px,
        "trigger_close_px": trigger_close_px,
        "gap_through_stop": bool(triggered and trigger_open_px > stop_trigger_px),
        "latest_bar_end_ms": min(now_ms, latest_bar_end_ms) if latest_bar_end_ms > 0 else 0,
    }


def simulate_listing_short_minute_stop_replay(
    *,
    entry_px: float,
    entry_ms: int,
    candles: list[dict[str, Any]],
    cfg: ListingShortConfig | None = None,
    notional_usd: float = 10_000.0,
    btc_entry_px: float = 50_000.0,
    btc_candles: list[dict[str, Any]] | None = None,
    btc_exit_px: float | None = None,
    slippage_bps_grid: tuple[float, ...] | list[float] | None = None,
) -> dict[str, Any]:
    """Deterministic 1m/15m candle stop-loss replay & slippage stress-test helper for a listing short.

    Walks post-entry candles chronologically up to ``hold_days``, compares intra-bar high stop
    detection against naive hourly-close-only monitoring, and optionally evaluates PnL sensitivity
    across ``slippage_bps_grid``.
    """
    cfg = cfg or ListingShortConfig()
    if entry_px <= 0.0 or notional_usd <= 0.0 or btc_entry_px <= 0.0:
        raise ValueError("entry_px, notional_usd, and btc_entry_px must be strictly positive")

    horizon_ms = int(entry_ms) + int(cfg.hold_days * DAY_MS)
    bars = sorted(
        (c for c in (candles or []) if isinstance(c, dict) and int(_f(c.get("t"), -1.0)) >= int(entry_ms)),
        key=lambda c: int(_f(c.get("t"), 0.0)),
    )
    in_horizon = [c for c in bars if int(_f(c.get("t"), 0.0)) <= horizon_ms]
    stop_trigger_px = entry_px * (1.0 + cfg.stop_loss_frac)

    max_high_px = 0.0
    hourly_close_breached = False
    trigger_bar: dict[str, Any] | None = None
    last_bar: dict[str, Any] | None = None
    # Track exact hourly closing prices by UTC hour bucket (t // HOUR_MS) and explicit closing boundary (T + 1).
    hourly_bucket_last: dict[int, tuple[float, bool]] = {}
    for bar in in_horizon:
        h_px = _f(bar.get("h", bar.get("high")))
        c_px = _f(bar.get("c", bar.get("close")))
        t_ms = int(_f(bar.get("t"), 0.0))
        t_close_raw = bar.get("T")
        t_close_ms = int(_f(t_close_raw, -1.0)) if t_close_raw is not None else -1
        if h_px <= 0.0 and c_px <= 0.0:
            continue
        last_bar = bar
        if h_px > max_high_px:
            max_high_px = h_px
        if c_px > 0.0:
            h_bucket = t_ms // HOUR_MS
            at_hour_boundary = (
                ((t_close_ms + 1) % HOUR_MS == 0 or t_close_ms % HOUR_MS == 0)
                if t_close_ms >= 0
                else (t_ms % HOUR_MS == 0)
            )
            hourly_bucket_last[h_bucket] = (c_px, at_hour_boundary)
        if trigger_bar is None and cfg.use_intrahour_high_stop and h_px >= stop_trigger_px:
            trigger_bar = bar
        elif trigger_bar is None and (not cfg.use_intrahour_high_stop) and c_px >= stop_trigger_px:
            trigger_bar = bar

    if hourly_bucket_last:
        max_h_bucket = max(hourly_bucket_last)
        for h_b, (close_v, at_boundary) in hourly_bucket_last.items():
            # Every bucket strictly before the final hour is completed; the final bucket counts if it hits an hour boundary.
            if (h_b < max_h_bucket or at_boundary) and close_v >= stop_trigger_px:
                hourly_close_breached = True
                break

    if trigger_bar is not None:
        reason = "catastrophe_stop"
        exit_ms = int(_f(trigger_bar.get("t"), entry_ms))
        trig_open = _f(trigger_bar.get("o", trigger_bar.get("open")))
        trig_high = _f(trigger_bar.get("h", trigger_bar.get("high")))
        trig_close = _f(trigger_bar.get("c", trigger_bar.get("close")))
        exit_px = compute_stop_execution_price(
            entry_px,
            cfg=cfg,
            mark_px=trig_close,
            max_high_px=trig_high,
            trigger_open_px=trig_open,
        )
        gap_through_stop = trig_open > stop_trigger_px
    elif last_bar is not None:
        last_t = int(_f(last_bar.get("t"), entry_ms))
        reason = "hold_expiry" if last_t >= horizon_ms else "open_at_end"
        exit_ms = last_t
        trig_open = 0.0
        trig_high = 0.0
        trig_close = _f(last_bar.get("c", last_bar.get("close")), entry_px)
        exit_px = trig_close if trig_close > 0.0 else entry_px
        gap_through_stop = False
    else:
        reason = "no_bars"
        exit_ms = int(entry_ms)
        trig_open = 0.0
        trig_high = 0.0
        trig_close = entry_px
        exit_px = entry_px
        gap_through_stop = False

    resolved_btc_exit = btc_exit_px if (btc_exit_px is not None and btc_exit_px > 0.0) else btc_entry_px
    if btc_candles:
        btc_candidates = sorted(
            (b for b in btc_candles if isinstance(b, dict) and int(_f(b.get("t"), -1.0)) <= exit_ms),
            key=lambda b: int(_f(b.get("t"), 0.0)),
        )
        if btc_candidates:
            c_btc = _f(btc_candidates[-1].get("c", btc_candidates[-1].get("close")))
            if c_btc > 0.0:
                resolved_btc_exit = c_btc

    size = notional_usd / entry_px
    btc_size = cfg.btc_hedge_beta * notional_usd / btc_entry_px
    entry_cost = leg_costs_usd(notional_usd, btc_size * btc_entry_px, cfg)

    def _eval_exit(fill_px: float, eff_cfg: ListingShortConfig) -> dict[str, Any]:
        exit_cost = leg_costs_usd(size * fill_px, btc_size * resolved_btc_exit, eff_cfg)
        short_pnl = size * (entry_px - fill_px)
        hedge_pnl = btc_size * (resolved_btc_exit - btc_entry_px)
        price_pnl = short_pnl + hedge_pnl
        total_costs = entry_cost + exit_cost
        net_pnl = price_pnl - total_costs
        return {
            "exit_px": round(fill_px, 8),
            "short_pnl_usd": round(short_pnl, 2),
            "hedge_pnl_usd": round(hedge_pnl, 2),
            "price_pnl_usd": round(price_pnl, 2),
            "total_costs_usd": round(total_costs, 2),
            "net_pnl_usd": round(net_pnl, 2),
            "return_on_notional_pct": round(net_pnl / notional_usd * 100.0, 4),
        }

    base_eval = _eval_exit(exit_px, cfg)
    stress_rows: list[dict[str, Any]] = []
    if slippage_bps_grid:
        for slip_bps in slippage_bps_grid:
            s_cfg = ListingShortConfig(**{**asdict(cfg), "stop_slippage_bps": float(slip_bps)})
            s_fill = (
                compute_stop_execution_price(
                    entry_px,
                    cfg=s_cfg,
                    mark_px=trig_close,
                    max_high_px=trig_high,
                    trigger_open_px=trig_open,
                )
                if reason == "catastrophe_stop"
                else exit_px
            )
            stress_rows.append({"stop_slippage_bps": float(slip_bps), **_eval_exit(s_fill, s_cfg)})

    final_close_px = _f(last_bar.get("c", last_bar.get("close")), entry_px) if last_bar is not None else entry_px
    missed_by_hourly_close = bool(
        reason == "catastrophe_stop" and (not hourly_close_breached) and final_close_px < stop_trigger_px
    )
    return {
        "bars_replayed": len(in_horizon),
        "entry_px": entry_px,
        "entry_ms": int(entry_ms),
        "stop_trigger_px": round(stop_trigger_px, 8),
        "max_high_px": round(max_high_px, 8),
        "max_adverse_excursion_pct": round(((max_high_px / entry_px) - 1.0) * 100.0, 4) if max_high_px > 0.0 else 0.0,
        "exit_reason": reason,
        "exit_ms": exit_ms,
        "gap_through_stop": gap_through_stop,
        "missed_by_hourly_close_check": missed_by_hourly_close,
        "btc_entry_px": btc_entry_px,
        "btc_exit_px": resolved_btc_exit,
        "stop_slippage_bps": float(cfg.stop_slippage_bps),
        **base_eval,
        "slippage_stress": stress_rows,
    }


def exit_reason(
    pos: ListingPosition,
    *,
    mark_px: float,
    now_ms: int,
    delisted: bool,
    cfg: ListingShortConfig,
    max_high_px: float | None = None,
    market_status: str | None = None,
) -> str | None:
    if market_status == "confirmed_delisting":
        return "confirmed_delisting"
    if market_status == "stale_missing_exit":
        return "stale_missing_exit"
    if market_status == "missing_market":
        return None
    if delisted:
        return "delisted"
    stop_trigger_px = pos.entry_px * (1.0 + cfg.stop_loss_frac)
    if cfg.use_intrahour_high_stop and max_high_px is not None and max_high_px > 0.0 and max_high_px >= stop_trigger_px:
        return "catastrophe_stop"
    if mark_px > 0.0 and mark_px >= stop_trigger_px:
        return "catastrophe_stop"
    if now_ms - pos.entry_ms >= int(cfg.hold_days * DAY_MS):
        return "hold_expiry"
    return None


def leg_costs_usd(listing_notional: float, btc_notional: float, cfg: ListingShortConfig) -> float:
    return abs(listing_notional) * cfg.listing_cost_bps_per_side / 1e4 + abs(btc_notional) * cfg.btc_cost_bps_per_side / 1e4


# --------------------------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------------------------


def _info(client: httpx.Client, body: dict[str, Any], info_url: str) -> Any:
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.post(info_url, json=body)
            status = getattr(resp, "status_code", 200)
            if isinstance(status, int) and (status == 429 or 500 <= status < 600) and attempt < 2:
                time.sleep(0.5 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
                continue
            raise
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            status = exc.response.status_code if exc.response is not None else 0
            if (status == 429 or 500 <= status < 600) and attempt < 2:
                time.sleep(0.5 * (2**attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _fetch_universe_and_marks(client: httpx.Client, info_url: str) -> tuple[list[dict[str, Any]], dict[str, float]]:
    payload = _info(client, {"type": "metaAndAssetCtxs"}, info_url)
    meta, ctxs = payload[0], payload[1]
    universe = list(meta.get("universe") or [])
    marks: dict[str, float] = {}
    for asset, ctx in zip(universe, ctxs or [], strict=False):
        px = _f((ctx or {}).get("markPx"))
        if px > 0.0:
            marks[str(asset.get("name"))] = px
    return universe, marks


def _fetch_daily_candles(client: httpx.Client, coin: str, start_ms: int, end_ms: int, info_url: str) -> list[dict[str, Any]]:
    body = {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": int(start_ms), "endTime": int(end_ms)}}
    rows = _info(client, body, info_url)
    return rows if isinstance(rows, list) else []


def fetch_intrahour_candles(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    interval: str = "15m",
    info_url: str = HL_INFO_URL,
) -> list[dict[str, Any]]:
    """Fetch intra-hour (``1m``/``5m``/``15m``) candles from Hyperliquid ``candleSnapshot`` for stop monitoring.

    Automatically widens ``1m`` to ``15m`` if the span exceeds Hyperliquid's single-snapshot window
    (~3.1 days at 1m) so long catch-up ticks never silently truncate the start of the window.
    When ``start_ms`` is not aligned to a boundary of ``interval`` (e.g. a ``:38`` UTC entry inside
    a ``15m`` candle), bridges ``[start_ms, next_boundary)`` with ``1m`` candles so post-entry price
    action inside the overlapping coarse candle is checked without admitting pre-entry highs.
    """
    start_i = int(start_ms)
    end_i = int(end_ms)
    if end_i <= start_i:
        return []
    eff_interval = str(interval or "15m").strip()
    if eff_interval not in _INTRAHOUR_INTERVAL_MS:
        eff_interval = "15m"
    step_ms = _INTRAHOUR_INTERVAL_MS[eff_interval]
    span_ms = end_i - start_i
    if eff_interval == "1m" and span_ms > _MAX_CANDLES_PER_SNAPSHOT * MINUTE_MS:
        eff_interval = "15m"
        step_ms = _INTRAHOUR_INTERVAL_MS[eff_interval]

    combined: list[dict[str, Any]] = []
    coarse_start = start_i
    if eff_interval != "1m" and (start_i % step_ms) != 0:
        next_boundary = ((start_i // step_ms) + 1) * step_ms
        bridge_end = min(end_i, next_boundary)
        bridge_req_end = bridge_end - 1 if (end_i > next_boundary and bridge_end - 1 >= start_i) else bridge_end
        bridge_body = {
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": "1m", "startTime": start_i, "endTime": bridge_req_end},
        }
        bridge_rows = _info(client, bridge_body, info_url)
        if isinstance(bridge_rows, list):
            combined.extend(r for r in bridge_rows if isinstance(r, dict))
        coarse_start = next_boundary

    if end_i > coarse_start:
        req_start = max(0, (coarse_start // step_ms) * step_ms)
        body = {
            "type": "candleSnapshot",
            "req": {"coin": coin, "interval": eff_interval, "startTime": req_start, "endTime": end_i},
        }
        rows = _info(client, body, info_url)
        if isinstance(rows, list):
            combined.extend(r for r in rows if isinstance(r, dict))

    if len(combined) <= 1:
        return combined
    dedup: dict[tuple[int, int], dict[str, Any]] = {}
    for row in combined:
        t_k = int(_f(row.get("t"), -1.0))
        T_k = int(_f(row.get("T"), -1.0))
        dedup[(t_k, T_k)] = row
    return [dedup[k] for k in sorted(dedup)]


def _resolve_btc_price_at_ms(
    client: httpx.Client,
    target_ms: int,
    fallback_btc_px: float,
    *,
    interval: str = "15m",
    info_url: str = HL_INFO_URL,
    candle_highs_by_coin: dict[str, list[dict[str, Any]]] | None = None,
) -> float:
    """Resolve BTC perp price at a historical intrahour stop timestamp (falls back to ``fallback_btc_px``)."""
    eff_iv = str(interval or "15m").strip()
    step_ms = _INTRAHOUR_INTERVAL_MS.get(eff_iv, 15 * MINUTE_MS)
    bars: list[dict[str, Any]] = []
    if candle_highs_by_coin is not None and candle_highs_by_coin.get("BTC"):
        bars = list(candle_highs_by_coin.get("BTC") or [])
    else:
        win_lo = max(0, int(target_ms) - step_ms)
        win_hi = int(target_ms) + step_ms
        try:
            bars = fetch_intrahour_candles(client, "BTC", win_lo, win_hi, interval=eff_iv, info_url=info_url)
        except Exception:
            bars = []
    best_px = 0.0
    best_dist: int | None = None
    for b in bars:
        if not isinstance(b, dict):
            continue
        t_open = int(_f(b.get("t"), -1.0)) if b.get("t") is not None else -1
        t_close = int(_f(b.get("T"), -1.0)) if b.get("T") is not None else -1
        px = _f(b.get("o", b.get("open"))) or _f(b.get("c", b.get("close")))
        if px <= 0.0 or t_open < 0:
            continue
        if t_close >= 0 and t_open <= target_ms <= t_close:
            return px
        if t_open <= target_ms:
            dist = target_ms - t_open
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_px = px
    return best_px if best_px > 0.0 else fallback_btc_px


def funding_usd_per_unit(events: list[tuple[int, float]], hourly_opens: dict[int, float], fallback_px: float) -> float:
    """Sum ``rate x price at settlement`` over funding events (USD per 1 base unit, longs pay +rate).

    Each settlement is valued at the open of the hourly bar it settles into (HL funding settles on
    the hour), so booked funding does not depend on when the worker happens to tick.
    """
    total = 0.0
    for t_ms, rate in events:
        px = hourly_opens.get((int(t_ms) // HOUR_MS) * HOUR_MS, 0.0)
        total += rate * (px if px > 0.0 else fallback_px)
    return total


def _fetch_funding_usd_per_unit(
    client: httpx.Client, coin: str, start_ms: int, end_ms: int, fallback_px: float, info_url: str
) -> tuple[float, int]:
    """Fetch paginated hourly funding in ``(start_ms, end_ms]`` and return ``(usd_per_unit, max_event_ms)``."""
    if end_ms <= start_ms:
        return 0.0, 0
    dedup: dict[int, float] = {}
    cur = int(start_ms) + 1
    for _ in range(_MAX_FUNDING_PAGES):
        if cur > end_ms:
            break
        rows = _info(client, {"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": int(end_ms)}, info_url)
        if not isinstance(rows, list) or not rows:
            break
        max_page_t = 0
        for r in rows:
            if not isinstance(r, dict):
                continue
            t_r = int(r.get("time", 0))
            if t_r > max_page_t:
                max_page_t = t_r
            if start_ms < t_r <= end_ms:
                dedup[t_r] = _f(r.get("fundingRate"))
        if len(rows) < 500 or max_page_t < cur:
            break
        cur = max_page_t + 1
    if not dedup:
        return 0.0, 0
    events = sorted(dedup.items())
    min_ev_t, max_ev_t = events[0][0], events[-1][0]
    body = {
        "type": "candleSnapshot",
        "req": {
            "coin": coin,
            "interval": "1h",
            "startTime": (min_ev_t // HOUR_MS) * HOUR_MS,
            "endTime": ((max_ev_t // HOUR_MS) + 1) * HOUR_MS,
        },
    }
    try:
        bars = _info(client, body, info_url)
    except Exception:
        bars = []
    opens = {int(b.get("t", 0)): _f(b.get("o")) for b in (bars or []) if isinstance(b, dict)}
    return funding_usd_per_unit(events, opens, fallback_px), max_ev_t


def _load_state(path: Path, cfg: ListingShortConfig) -> dict[str, Any]:
    st = read_paper_state(path)
    if st is not None:
        # The ledger's cumulative cost was ``costs_usd`` before the ledger-key contract
        # (``hl_quant.domain.sleeve_pnl.SLEEVE_COSTS_KEY``); carry it over once.
        legacy = st.pop("costs_usd", None)
        if "cum_costs_usd" not in st and legacy is not None:
            st["cum_costs_usd"] = legacy
        return st
    return {
        "strategy_id": STRATEGY_ID,
        "starting_capital_usd": cfg.starting_capital_usd,
        "realized_pnl_usd": 0.0,
        "funding_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "last_tick_ms": 0,
        "last_funding_ms": 0,
        "bootstrapped": False,
        "known_coins": {},
        "pending": {},
        "positions": {},
        "skipped": [],
        "closed_trades_count": 0,
        "winning_trades_count": 0,
    }


# --------------------------------------------------------------------------------------------
# Tick
# --------------------------------------------------------------------------------------------


@serialized_tick
def run_listing_short_paper_tick(
    client: httpx.Client,
    *,
    state_dir: Path,
    cfg: ListingShortConfig | None = None,
    now_ms: int | None = None,
    force: bool = False,
    seed_coins: list[str] | None = None,
    info_url: str = HL_INFO_URL,
    candle_highs_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    candle_fetcher: Callable[[str, int, int], list[dict[str, Any]]] | None = None,
    delisted_coins: set[str] | None = None,
    settlement_prices: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one idempotent paper tick and persist ``state.json`` / ``ticks.parquet`` / ``trades.parquet``."""
    cfg = cfg or ListingShortConfig()
    ts = int(now_ms if now_ms is not None else time.time() * 1000)
    state_path = state_dir / "state.json"
    st = _load_state(state_path, cfg)
    prev_tick_ms = int(st.get("last_tick_ms") or 0)
    if not force and ts - prev_tick_ms < int(cfg.min_tick_spacing_minutes * 60_000):
        return {"skipped": True, "reason": "min_tick_spacing", "summary": st.get("summary") or {}}

    universe, marks = _fetch_universe_and_marks(client, info_url)
    meta_delisted = {str(a.get("name")) for a in universe if a.get("isDelisted")}
    confirmed_delisted = meta_delisted | ({str(c) for c in delisted_coins} if delisted_coins else set())
    settlement_map = {str(k): _f(v) for k, v in (settlement_prices or {}).items() if _f(v) > 0.0}
    live_names = {str(a.get("name")) for a in universe}
    btc_px = marks.get("BTC", 0.0)
    if btc_px <= 0.0:
        raise RuntimeError("BTC mark unavailable; refusing to tick without a hedge price")

    # The ledger's own initial capital wins over a (possibly different) CLI/scheduler default.
    start_cap = _f(st.get("starting_capital_usd"), cfg.starting_capital_usd) or cfg.starting_capital_usd
    known: dict[str, int] = {str(k): int(v) for k, v in (st.get("known_coins") or {}).items()}
    pending: dict[str, dict[str, Any]] = dict(st.get("pending") or {})
    positions: dict[str, ListingPosition] = {
        c: _position_from_dict(p) for c, p in (st.get("positions") or {}).items() if isinstance(p, dict)
    }
    skipped: list[dict[str, Any]] = list(st.get("skipped") or [])
    closed_trades_out: list[dict[str, Any]] = []
    open_trades_out: list[dict[str, Any]] = []
    from hl_quant.hl_telemetry_diagnostics import append_trade_timeline_snapshot, finalize_closed_position_timeline

    # 1) Discovery: bootstrap the known universe once, then diff for new listings.
    if not st.get("bootstrapped"):
        for a in universe:
            known.setdefault(str(a.get("name")), ts)
        st["bootstrapped"] = True
    else:
        for coin in detect_new_listings(universe, known, ts):
            known[coin] = ts
            pending[coin] = {"first_seen_ms": ts, "status": "pending"}
    for coin in seed_coins or []:
        if coin in live_names and coin not in confirmed_delisted and coin not in positions and coin not in pending:
            pending[coin] = {"first_seen_ms": ts, "status": "pending", "seeded": True}

    # 2) Market-status evaluation, intrahour stop detection, and stop-time-aligned funding & exits.
    # Resolve intrahour stop timestamps BEFORE accruing funding so a position stopped at e.g. 10:45
    # and discovered at 11:38 neither accrues the 11:00 funding settlement nor values its BTC hedge
    # at the later 11:38 BTC price.
    last_funding_ms = int(st.get("last_funding_ms") or 0)
    btc_funding_cache: dict[tuple[int, int], tuple[float, int]] = {}
    max_settled_ms = last_funding_ms

    for coin in list(positions):
        pos = positions[coin]
        live_mark = marks.get(coin, 0.0)
        m_status, next_missing, is_stale = resolve_position_market_status(
            pos,
            in_universe=(coin in live_names),
            mark_px=live_mark,
            is_confirmed_delisted=(coin in confirmed_delisted),
            cfg=cfg,
        )
        pos.market_status = m_status
        pos.missing_ticks = next_missing
        pos.stale_price = is_stale

        stop_sig: dict[str, Any] = {
            "bars_checked": 0,
            "max_high_px": 0.0,
            "stop_trigger_px": pos.entry_px * (1.0 + cfg.stop_loss_frac),
            "triggered": False,
            "trigger_ms": None,
            "trigger_open_px": 0.0,
            "trigger_high_px": 0.0,
            "trigger_close_px": 0.0,
            "gap_through_stop": False,
            "latest_bar_end_ms": 0,
        }
        if m_status == "active":
            win_start = max(pos.entry_ms, pos.last_stop_checked_ms or pos.last_active_tick_ms or prev_tick_ms)
            if pos.last_stop_checked_ms <= 0:
                # Anchor legacy positions before last_active_tick_ms advances so failed candle fetches retain win_start.
                pos.last_stop_checked_ms = win_start
            if not cfg.use_intrahour_high_stop:
                pos.last_stop_checked_ms = max(pos.last_stop_checked_ms, ts)
            elif ts <= win_start:
                pos.last_stop_checked_ms = max(pos.last_stop_checked_ms, ts)
            else:
                raw_candles: list[dict[str, Any]] = []
                if candle_highs_by_coin is not None:
                    raw_candles = list(candle_highs_by_coin.get(coin) or [])
                elif candle_fetcher is not None:
                    try:
                        raw_candles = list(candle_fetcher(coin, win_start, ts) or [])
                    except Exception:
                        raw_candles = []
                else:
                    try:
                        raw_candles = fetch_intrahour_candles(
                            client,
                            coin,
                            win_start,
                            ts,
                            interval=cfg.intrahour_candle_interval,
                            info_url=info_url,
                        )
                    except Exception:
                        raw_candles = []
                if raw_candles:
                    stop_sig = extract_intrahour_stop_signal(
                        raw_candles,
                        entry_px=pos.entry_px,
                        entry_ms=pos.entry_ms,
                        window_start_ms=win_start,
                        now_ms=ts,
                        cfg=cfg,
                    )
                    if stop_sig["bars_checked"] > 0:
                        covered_ms = int(stop_sig.get("latest_bar_end_ms") or 0)
                        if covered_ms > pos.last_stop_checked_ms:
                            pos.last_stop_checked_ms = min(ts, covered_ms)

        max_high_opt = stop_sig["max_high_px"] if stop_sig["max_high_px"] > 0.0 else None
        reason = exit_reason(
            pos,
            mark_px=live_mark,
            now_ms=ts,
            delisted=(coin in confirmed_delisted),
            cfg=cfg,
            max_high_px=max_high_opt,
            market_status=m_status,
        )

        # Effective exit time & BTC hedge valuation price (aligned with intrahour stop time when triggered).
        eff_exit_ms = ts
        eff_btc_exit_px = btc_px
        trig_ms_raw = stop_sig.get("trigger_ms")
        if (
            reason == "catastrophe_stop"
            and stop_sig["triggered"]
            and trig_ms_raw is not None
            and pos.entry_ms <= int(trig_ms_raw) < ts
        ):
            eff_exit_ms = int(trig_ms_raw)
            eff_btc_exit_px = _resolve_btc_price_at_ms(
                client,
                eff_exit_ms,
                btc_px,
                interval=cfg.intrahour_candle_interval,
                info_url=info_url,
                candle_highs_by_coin=candle_highs_by_coin,
            )

        # Accrue funding strictly through eff_exit_ms (never past an intrahour stop timestamp).
        coin_start = pos.last_coin_funding_ms or max(last_funding_ms, pos.entry_ms)
        btc_start = pos.last_btc_funding_ms or max(last_funding_ms, pos.entry_ms)
        pos.last_coin_funding_ms = coin_start
        pos.last_btc_funding_ms = btc_start
        fallback = pos.last_mark_px or pos.entry_px
        coin_is_live = coin in live_names and coin not in confirmed_delisted and live_mark > 0.0
        coin_usd, coin_max_t = (
            _fetch_funding_usd_per_unit(client, coin, coin_start, eff_exit_ms, fallback, info_url)
            if coin_is_live
            else (0.0, 0)
        )
        btc_cache_key = (btc_start, eff_exit_ms)
        if btc_cache_key not in btc_funding_cache:
            btc_funding_cache[btc_cache_key] = _fetch_funding_usd_per_unit(
                client, "BTC", btc_start, eff_exit_ms, pos.last_btc_px or pos.btc_entry_px, info_url
            )
        btc_usd, btc_max_t = btc_funding_cache[btc_cache_key]
        if coin_max_t > coin_start:
            pos.last_coin_funding_ms = coin_max_t
            max_settled_ms = max(max_settled_ms, coin_max_t)
        if btc_max_t > btc_start:
            pos.last_btc_funding_ms = btc_max_t
            max_settled_ms = max(max_settled_ms, btc_max_t)
        accrued = coin_usd * pos.size - btc_usd * pos.btc_size
        pos.funding_usd += accrued
        st["funding_pnl_usd"] = _f(st.get("funding_pnl_usd")) + accrued

        if reason is None:
            continue

        stop_triggered_by: str | None = None
        if reason == "catastrophe_stop":
            stop_triggered_by = "intrahour_high" if stop_sig["triggered"] else "mark_snapshot"
            exit_px = compute_stop_execution_price(
                pos.entry_px,
                cfg=cfg,
                mark_px=live_mark,
                max_high_px=stop_sig["trigger_high_px"] if stop_sig["triggered"] else 0.0,
                trigger_open_px=stop_sig["trigger_open_px"] if stop_sig["triggered"] else 0.0,
            )
            exit_px_source = f"stop_{stop_triggered_by}"
        elif reason == "confirmed_delisting":
            if coin in settlement_map:
                exit_px = settlement_map[coin]
                exit_px_source = "settlement_px"
            else:
                exit_px = conservative_missing_exit_price(pos, cfg)
                exit_px_source = "conservative_delisting_haircut"
        elif reason == "stale_missing_exit":
            exit_px = conservative_missing_exit_price(pos, cfg)
            exit_px_source = "missing_market_adverse_haircut"
        else:
            exit_px = live_mark if live_mark > 0.0 else (pos.last_mark_px or pos.entry_px)
            exit_px_source = "live_mark"

        exit_cost = leg_costs_usd(pos.size * exit_px, pos.btc_size * eff_btc_exit_px, cfg)
        price_pnl = position_mtm(pos, exit_px, eff_btc_exit_px)
        net = price_pnl + pos.funding_usd - pos.cum_cost_usd - exit_cost
        st["realized_pnl_usd"] = _f(st.get("realized_pnl_usd")) + price_pnl
        st["cum_costs_usd"] = _f(st.get("cum_costs_usd")) + exit_cost
        st["closed_trades_count"] = int(st.get("closed_trades_count") or 0) + 1
        st["winning_trades_count"] = int(st.get("winning_trades_count") or 0) + (1 if net > 0 else 0)
        tl_close_pos = {
            "opened_ms": pos.entry_ms,
            "timeline_snapshots": list(pos.timeline_snapshots),
        }
        finalize_closed_position_timeline(
            state_dir,
            strategy_id=STRATEGY_ID,
            pair=coin,
            pos=tl_close_pos,
            ts_ms=eff_exit_ms,
            exit_reason=reason,
            cum_funding_usd=round(pos.funding_usd, 4),
            cum_fees_usd=round(pos.cum_cost_usd + exit_cost, 4),
            net_pnl_usd=round(net, 4),
        )
        closed_trades_out.append(
            {
                "ts_ms": ts,
                "observed_at_utc": _fmt_utc(ts),
                "action": "CLOSE_SHORT",
                "coin": coin,
                "entry_ms": pos.entry_ms,
                "exit_ms": eff_exit_ms,
                "exit_reason": reason,
                "market_status": m_status,
                "missing_ticks": pos.missing_ticks,
                "stale_price": pos.stale_price,
                "exit_px_source": exit_px_source,
                "stop_triggered_by": stop_triggered_by,
                "max_intrahour_high_px": round(stop_sig["max_high_px"], 8) if stop_sig["max_high_px"] > 0.0 else None,
                "entry_px": pos.entry_px,
                "exit_px": round(exit_px, 8),
                "notional_usd": round(pos.notional_usd, 2),
                "btc_entry_px": pos.btc_entry_px,
                "btc_exit_px": eff_btc_exit_px,
                "price_pnl_usd": round(price_pnl, 2),
                "funding_usd": round(pos.funding_usd, 2),
                "cost_usd": round(exit_cost, 4),
                "entry_fee_usd": round(pos.cum_cost_usd, 4),
                "exit_fee_usd": round(exit_cost, 4),
                "round_trip_cost_usd": round(pos.cum_cost_usd + exit_cost, 4),
                "costs_usd": round(pos.cum_cost_usd + exit_cost, 2),
                "net_pnl_usd": round(net, 2),
                "final_net_pnl_usd": round(net, 2),
                "return_on_notional_pct": round(net / pos.notional_usd * 100.0, 3) if pos.notional_usd > 0 else 0.0,
                "first_days_volume_usd": pos.first_days_volume_usd,
            }
        )
        del positions[coin]
    st["last_funding_ms"] = max_settled_ms if positions else ts

    # Equity / drawdown before entries (entries are sized off current equity).
    def _valuation_mark(c: str, p: ListingPosition) -> float:
        if p.market_status == "missing_market" or p.stale_price:
            # Hold frozen at prior active mark (never fabricate phantom profit on a missing quote).
            return p.last_mark_px if p.last_mark_px > 0.0 else p.entry_px
        live_m = marks.get(c, 0.0)
        return live_m if live_m > 0.0 else (p.last_mark_px or p.entry_px)

    # Accrue Tier-0 lending yield on previously swept idle cash when enabled.
    idle_accrual: dict[str, Any] | None = None
    tick_idle_yield_usd = 0.0
    if cfg.enable_idle_cash_sweep or "swept_treasury_usd" in st:
        from hl_quant.autopilot.reserve_guard import reserve_guard
        from hl_quant.autopilot.reserve_yield import accrue_idle_cash_reserve_yield, resolve_live_reserve_benchmark_apr
        from hl_quant.portfolio.reserve_sweep import apply_idle_cash_reserve_sweep_to_state

        # Fixed rates are for deterministic simulations. Scheduled runs require
        # fresh protocol and peg observations and never earn a default rate.
        rate = cfg.idle_cash_lending_apr_pct
        if not cfg.enable_idle_cash_sweep:
            rate, reason = 0.0, "disabled"
        elif rate is None:
            guard = reserve_guard(state_dir.parent, ts)
            reason = guard.reason
            rate = 0.0 if guard.blocked else resolve_live_reserve_benchmark_apr(
                state_dir.parent, default_tier0_apr_pct=0.0
            )[0]
            if not guard.blocked and not rate > 0.0:
                reason = "rate_unavailable"
        else:
            reason = "fixed_rate"
        st["reserve_guard_reason"] = reason
        st["reserve_sweep_enabled"] = rate > 0.0
        prev_equity = _f(st.get("equity_usd"), start_cap)
        gross_open_before = sum(p.size * _valuation_mark(c, p) + p.btc_size * btc_px for c, p in positions.items())
        locked_before = min(max(0.0, prev_equity), gross_open_before / 3.0)
        idle_accrual = accrue_idle_cash_reserve_yield(
            st,
            now_ms=ts,
            locked_capital_usd=locked_before,
            equity_usd=prev_equity,
            reserve_apr_pct=rate,
            data_root=state_dir.parent,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.margin_buffer_share,
            dt_cap_hours=24.0,
            prev_tick_ms=prev_tick_ms,
            enabled=rate > 0.0,
        )
        # A fresh deposit or resumption after a guard must not earn retroactive yield.
        last_sweep_ms = int(idle_accrual["last_idle_accrual_ms"])
        if (
            idle_accrual["prev_swept_usd"] > 0
            and last_sweep_ms > 0
            and (cfg.idle_cash_lending_apr_pct is not None or ts - last_sweep_ms <= 2 * 3_600_000)
        ):
            tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])

    def _equity() -> tuple[float, float]:
        unreal = sum(position_mtm(p, _valuation_mark(c, p), btc_px) for c, p in positions.items())
        eq = (
            start_cap
            + _f(st.get("realized_pnl_usd"))
            + unreal
            + _f(st.get("funding_pnl_usd"))
            + _f(st.get("cum_idle_yield_usd"))
            + tick_idle_yield_usd
            - _f(st.get("cum_costs_usd"))
        )
        return eq, unreal

    equity, _ = _equity()
    hwm = max(_f(st.get("hwm_equity_usd"), start_cap), equity)
    cur_dd = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0
    halted = cur_dd >= cfg.max_dd_halt_pct

    # 4) Entries for pending listings.
    breaker_halt = stop_entries(st, state_dir, ts)
    opened_this_tick = 0
    for coin in list(pending):
        info = pending[coin]
        if coin in positions:
            pending.pop(coin, None)
            continue
        if coin in confirmed_delisted:
            skipped.append({"coin": coin, "ts_ms": ts, "reason": "delisted_before_entry"})
            pending.pop(coin, None)
            continue
        if coin not in live_names:
            miss_n = int(info.get("missing_ticks") or 0) + 1
            info["missing_ticks"] = miss_n
            info["status"] = "missing_market"
            if miss_n >= max(1, int(cfg.max_missing_ticks)):
                skipped.append({"coin": coin, "ts_ms": ts, "reason": "delisted_before_entry"})
                pending.pop(coin, None)
            continue
        info["missing_ticks"] = 0
        window_start = int(info.get("first_seen_ms", ts)) - LISTING_LOOKBACK_DAYS * DAY_MS
        candles = _fetch_daily_candles(client, coin, window_start, ts, info_url)
        decision = evaluate_listing_entry(candles, now_ms=ts, cfg=cfg, window_start_ms=window_start)
        if decision["action"] == "wait":
            info["status"] = decision["reason"]
            continue
        if decision["action"] == "skip":
            skipped.append({"coin": coin, "ts_ms": ts, **{k: v for k, v in decision.items() if k != "action"}})
            pending.pop(coin, None)
            continue
        if halted:
            skipped.append({"coin": coin, "ts_ms": ts, "reason": "sleeve_dd_halt", "dd_pct": round(cur_dd, 2)})
            pending.pop(coin, None)
            continue
        if len(positions) >= cfg.max_slots:
            skipped.append({"coin": coin, "ts_ms": ts, "reason": "slots_full"})
            pending.pop(coin, None)
            continue
        mark = marks.get(coin, 0.0)
        if breaker_halt or mark <= 0.0:  # the listing keeps its place until its own entry window closes
            info["status"] = "circuit_breaker" if breaker_halt else "no_mark"
            continue
        notional = max(0.0, equity) * cfg.slot_notional_frac
        if notional <= 0.0:
            skipped.append({"coin": coin, "ts_ms": ts, "reason": "non_positive_equity"})
            pending.pop(coin, None)
            continue
        size = notional / mark
        btc_size = cfg.btc_hedge_beta * notional / btc_px
        entry_cost = leg_costs_usd(notional, btc_size * btc_px, cfg)
        new_pos = ListingPosition(
            coin=coin,
            entry_ms=ts,
            entry_px=mark,
            size=size,
            notional_usd=notional,
            btc_entry_px=btc_px,
            btc_size=btc_size,
            day0_ms=int(decision.get("day0_ms", 0)),
            first_days_volume_usd=float(decision.get("first_days_volume_usd", 0.0)),
            cum_cost_usd=entry_cost,
            last_mark_px=mark,
            last_btc_px=btc_px,
            last_coin_funding_ms=ts,
            last_btc_funding_ms=ts,
            market_status="active",
            missing_ticks=0,
            stale_price=False,
            last_active_tick_ms=ts,
            last_stop_checked_ms=ts,
        )
        tl_open_pos: dict[str, Any] = {"opened_ms": ts, "timeline_snapshots": new_pos.timeline_snapshots}
        append_trade_timeline_snapshot(
            tl_open_pos,
            ts_ms=ts,
            cum_funding_usd=0.0,
            cum_fees_usd=round(entry_cost, 4),
            net_pnl_usd=round(-entry_cost, 4),
            event="open",
            px_long=btc_px,
            px_short=mark,
        )
        new_pos.timeline_snapshots = list(tl_open_pos.get("timeline_snapshots") or [])
        positions[coin] = new_pos
        open_trades_out.append(
            {
                "ts_ms": ts,
                "observed_at_utc": _fmt_utc(ts),
                "action": "OPEN",
                "coin": coin,
                "side": "short_listing/long_btc",
                "direction": "short_listing/long_btc",
                "entry_ms": ts,
                "opened_ms": ts,
                "entry_px": mark,
                "btc_entry_px": btc_px,
                "notional_usd": round(notional, 2),
                "hedge_notional_usd": round(btc_size * btc_px, 2),
                "cost_usd": round(entry_cost, 4),
                "entry_fee_usd": round(entry_cost, 4),
                "fee_usd": round(entry_cost, 4),
                "costs_usd": round(entry_cost, 2),
                "first_days_volume_usd": float(decision.get("first_days_volume_usd", 0.0)),
            }
        )
        st["cum_costs_usd"] = _f(st.get("cum_costs_usd")) + entry_cost
        opened_this_tick += 1
        pending.pop(coin, None)

    for coin, pos in positions.items():
        if pos.market_status == "active" and not pos.stale_price:
            live_m = marks.get(coin, 0.0)
            if live_m > 0.0:
                pos.last_mark_px = live_m
            elif pos.last_mark_px <= 0.0:
                pos.last_mark_px = pos.entry_px
            pos.last_active_tick_ms = ts
        elif pos.last_mark_px <= 0.0:
            pos.last_mark_px = pos.entry_px
        pos.last_btc_px = btc_px
        if pos.entry_ms < ts or not pos.timeline_snapshots:
            val_mark = _valuation_mark(coin, pos)
            pos_net = position_mtm(pos, val_mark, btc_px) + pos.funding_usd - pos.cum_cost_usd
            tl_tick_pos: dict[str, Any] = {"opened_ms": pos.entry_ms, "timeline_snapshots": pos.timeline_snapshots}
            append_trade_timeline_snapshot(
                tl_tick_pos,
                ts_ms=ts,
                cum_funding_usd=round(pos.funding_usd, 4),
                cum_fees_usd=round(pos.cum_cost_usd, 4),
                net_pnl_usd=round(pos_net, 4),
                event="open" if not pos.timeline_snapshots else None,
                px_long=btc_px,
                px_short=val_mark,
            )
            pos.timeline_snapshots = list(tl_tick_pos.get("timeline_snapshots") or [])

    equity, unreal = _equity()
    if idle_accrual is not None:
        # Lock conservative ~33% margin (3x perp) on open gross notional; sweep remaining idle USDC to Tier-0.
        gross_open_now = sum(p.size * _valuation_mark(c, p) + p.btc_size * btc_px for c, p in positions.items())
        locked_margin_usd = min(max(0.0, equity), gross_open_now / 3.0)
        st["margin_locked_usd"] = round(locked_margin_usd, 4)
        apply_idle_cash_reserve_sweep_to_state(
            st,
            now_ms=ts,
            locked_capital_usd=locked_margin_usd,
            equity_usd=max(0.0, equity),
            reserve_apr_pct=float(idle_accrual["reserve_apr_pct"]),
            tick_reserve_yield_usd=tick_idle_yield_usd,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.margin_buffer_share,
            prev_swept_usd=float(idle_accrual["prev_swept_usd"]),
            prev_last_idle_ms=int(idle_accrual["last_idle_accrual_ms"]),
            signal_triggered=(opened_this_tick > 0),
            nav_guard_triggered=False,
            enabled=st["reserve_sweep_enabled"],
        )
    hwm = max(hwm, equity)
    cur_dd = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0
    max_dd = max(_f(st.get("max_dd_pct")), cur_dd)
    gross = sum(p.size * p.last_mark_px + p.btc_size * btc_px for p in positions.values())
    # Signed net dollar exposure of the whole book: short listing legs (-) plus long BTC hedges (+).
    net_dollar = sum(p.btc_size * btc_px - p.size * p.last_mark_px for p in positions.values())
    net_delta_pct = net_dollar / equity * 100.0 if equity > 0 else 0.0
    closed = int(st.get("closed_trades_count") or 0)
    stale_positions_count = sum(1 for p in positions.values() if p.stale_price or p.market_status == "missing_market")
    summary = {
        "equity_usd": round(equity, 2),
        "starting_capital_usd": start_cap,
        "return_pct": round((equity - start_cap) / start_cap * 100.0, 4) if start_cap > 0 else 0.0,
        "net_pnl_usd": round(equity - start_cap, 2),
        "realized_pnl_usd": round(_f(st.get("realized_pnl_usd")), 2),
        "unrealized_pnl_usd": round(unreal, 2),
        "funding_pnl_usd": round(_f(st.get("funding_pnl_usd")), 2),
        "idle_yield_usd": round(_f(st.get("cum_idle_yield_usd")), 2),
        "costs_usd": round(_f(st.get("cum_costs_usd")), 2),
        "open_positions": len(positions),
        "stale_positions_count": stale_positions_count,
        "pending_listings": len(pending),
        "gross_notional_usd": round(gross, 2),
        "leverage": round(gross / equity, 4) if equity > 0 else 0.0,
        "net_dollar_exposure_usd": round(net_dollar, 2),
        "net_delta_pct": round(net_delta_pct, 4),
        "max_dd_pct": round(max_dd, 4),
        "current_dd_pct": round(cur_dd, 4),
        "share_price": round(equity / start_cap, 6) if start_cap > 0 else 1.0,
        "closed_trades_count": closed,
        "win_rate_pct": round(int(st.get("winning_trades_count") or 0) / closed * 100.0, 2) if closed else 0.0,
        "entries_halted": bool(cur_dd >= cfg.max_dd_halt_pct),
    }
    st.update(
        {
            "strategy_id": STRATEGY_ID,
            "mode": "paper",
            "config": asdict(cfg),
            "equity_usd": summary["equity_usd"],
            "starting_capital_usd": start_cap,
            "gross_notional_usd": summary["gross_notional_usd"],
            "net_dollar_exposure_usd": summary["net_dollar_exposure_usd"],
            "net_delta_pct": summary["net_delta_pct"],
            "hwm_equity_usd": round(hwm, 2),
            "max_dd_pct": summary["max_dd_pct"],
            "last_tick_ms": ts,
            "observed_at_utc": datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "known_coins": known,
            "pending": pending,
            "positions": {c: asdict(p) for c, p in positions.items()},
            "skipped": skipped[-MAX_SKIP_LOG:],
            "summary": summary,
        }
    )
    from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha

    build_sha = current_build_sha()
    cfg_hash = compute_config_hash(cfg)
    st["build_sha"] = build_sha
    st["config_hash"] = cfg_hash
    trades_to_persist = [*closed_trades_out, *open_trades_out]
    for tr_row in trades_to_persist:
        tr_row["build_sha"] = build_sha
        tr_row["config_hash"] = cfg_hash
    tick_row = {
        "ts_ms": ts,
        "equity_usd": summary["equity_usd"],
        "return_pct": summary["return_pct"],
        "open_positions": summary["open_positions"],
        "gross_notional_usd": summary["gross_notional_usd"],
        "net_dollar_exposure_usd": summary["net_dollar_exposure_usd"],
        "net_delta_pct": summary["net_delta_pct"],
        "funding_pnl_usd": summary["funding_pnl_usd"],
        "costs_usd": summary["costs_usd"],
        "current_dd_pct": summary["current_dd_pct"],
        "build_sha": build_sha,
        "config_hash": cfg_hash,
    }
    commit_paper_tick(state_dir, st, ticks=[tick_row], trades=trades_to_persist)
    return {"skipped": False, "summary": summary, "closed_trades": closed_trades_out}
