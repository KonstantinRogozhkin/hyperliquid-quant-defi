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

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import pandas as pd

STRATEGY_ID = "listing_short_paper"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MAX_SKIP_LOG = 50
LISTING_LOOKBACK_DAYS = 60  # candle window used to locate the true listing day
_MAX_FUNDING_PAGES = 10  # up to 5,000 hourly settlements (~208d) per catch-up tick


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
    stop_loss_frac: float = 1.0  # catastrophe stop: mark >= entry * (1 + stop_loss_frac)
    listing_cost_bps_per_side: float = 14.5  # 4.5 bps taker + ~10 bps slippage on a fresh book
    btc_cost_bps_per_side: float = 4.5
    max_dd_halt_pct: float = 25.0
    min_tick_spacing_minutes: float = 10.0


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
    costs_usd: float = 0.0
    last_mark_px: float = 0.0
    last_btc_px: float = 0.0
    last_coin_funding_ms: int = 0
    last_btc_funding_ms: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------------------------------------------------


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


def exit_reason(pos: ListingPosition, *, mark_px: float, now_ms: int, delisted: bool, cfg: ListingShortConfig) -> str | None:
    if delisted:
        return "delisted"
    if mark_px > 0.0 and mark_px >= pos.entry_px * (1.0 + cfg.stop_loss_frac):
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
    resp = client.post(info_url, json=body)
    resp.raise_for_status()
    return resp.json()


def _fetch_universe_and_marks(client: httpx.Client, info_url: str) -> tuple[list[dict[str, Any]], dict[str, float]]:
    payload = _info(client, {"type": "metaAndAssetCtxs"}, info_url)
    meta, ctxs = payload[0], payload[1]
    universe = list(meta.get("universe") or [])
    marks: dict[str, float] = {}
    for asset, ctx in zip(universe, ctxs or []):
        px = _f((ctx or {}).get("markPx"))
        if px > 0.0:
            marks[str(asset.get("name"))] = px
    return universe, marks


def _fetch_daily_candles(client: httpx.Client, coin: str, start_ms: int, end_ms: int, info_url: str) -> list[dict[str, Any]]:
    body = {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": int(start_ms), "endTime": int(end_ms)}}
    rows = _info(client, body, info_url)
    return rows if isinstance(rows, list) else []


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


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows)
    combined = pd.concat([pd.read_parquet(path), new], ignore_index=True) if path.is_file() else new
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


def _load_state(path: Path, cfg: ListingShortConfig) -> dict[str, Any]:
    if path.is_file():
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(st, dict):
                return st
        except Exception:
            pass
    return {
        "strategy_id": STRATEGY_ID,
        "starting_capital_usd": cfg.starting_capital_usd,
        "realized_pnl_usd": 0.0,
        "funding_pnl_usd": 0.0,
        "costs_usd": 0.0,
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


def run_listing_short_paper_tick(
    client: httpx.Client,
    *,
    state_dir: Path,
    cfg: ListingShortConfig | None = None,
    now_ms: int | None = None,
    force: bool = False,
    seed_coins: list[str] | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, Any]:
    """Run one idempotent paper tick and persist ``state.json`` / ``ticks.parquet`` / ``trades.parquet``."""
    cfg = cfg or ListingShortConfig()
    ts = int(now_ms if now_ms is not None else time.time() * 1000)
    state_path = state_dir / "state.json"
    st = _load_state(state_path, cfg)
    if not force and ts - int(st.get("last_tick_ms") or 0) < int(cfg.min_tick_spacing_minutes * 60_000):
        return {"skipped": True, "reason": "min_tick_spacing", "summary": st.get("summary") or {}}

    universe, marks = _fetch_universe_and_marks(client, info_url)
    delisted = {str(a.get("name")) for a in universe if a.get("isDelisted")}
    live_names = {str(a.get("name")) for a in universe}
    btc_px = marks.get("BTC", 0.0)
    if btc_px <= 0.0:
        raise RuntimeError("BTC mark unavailable; refusing to tick without a hedge price")

    # The ledger's own initial capital wins over a (possibly different) CLI/scheduler default.
    start_cap = _f(st.get("starting_capital_usd"), cfg.starting_capital_usd) or cfg.starting_capital_usd
    known: dict[str, int] = {str(k): int(v) for k, v in (st.get("known_coins") or {}).items()}
    pending: dict[str, dict[str, Any]] = dict(st.get("pending") or {})
    positions: dict[str, ListingPosition] = {
        c: ListingPosition(**p) for c, p in (st.get("positions") or {}).items() if isinstance(p, dict)
    }
    skipped: list[dict[str, Any]] = list(st.get("skipped") or [])
    trades_out: list[dict[str, Any]] = []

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
        if coin in live_names and coin not in delisted and coin not in positions and coin not in pending:
            pending[coin] = {"first_seen_ms": ts, "status": "pending", "seeded": True}

    # 2) Funding accrual since each position's last settled timestamp (short receives +rate, BTC hedge long pays +rate).
    # Per-position watermarks only advance to actual settled timestamps so a tick right after :00 (before HL indexes
    # the settlement) never permanently drops that hour's funding.
    last_funding_ms = int(st.get("last_funding_ms") or 0)
    btc_cache: dict[int, tuple[float, int]] = {}
    max_settled_ms = last_funding_ms
    for coin, pos in positions.items():
        coin_start = pos.last_coin_funding_ms or max(last_funding_ms, pos.entry_ms)
        btc_start = pos.last_btc_funding_ms or max(last_funding_ms, pos.entry_ms)
        pos.last_coin_funding_ms = coin_start
        pos.last_btc_funding_ms = btc_start
        fallback = pos.last_mark_px or pos.entry_px
        coin_usd, coin_max_t = (
            _fetch_funding_usd_per_unit(client, coin, coin_start, ts, fallback, info_url)
            if coin in live_names
            else (0.0, 0)
        )
        if btc_start not in btc_cache:
            btc_cache[btc_start] = _fetch_funding_usd_per_unit(
                client, "BTC", btc_start, ts, pos.last_btc_px or pos.btc_entry_px, info_url
            )
        btc_usd, btc_max_t = btc_cache[btc_start]
        if coin_max_t > coin_start:
            pos.last_coin_funding_ms = coin_max_t
            max_settled_ms = max(max_settled_ms, coin_max_t)
        if btc_max_t > btc_start:
            pos.last_btc_funding_ms = btc_max_t
            max_settled_ms = max(max_settled_ms, btc_max_t)
        accrued = coin_usd * pos.size - btc_usd * pos.btc_size
        pos.funding_usd += accrued
        st["funding_pnl_usd"] = _f(st.get("funding_pnl_usd")) + accrued
    st["last_funding_ms"] = max_settled_ms if positions else ts

    # 3) Exits.
    for coin in list(positions):
        pos = positions[coin]
        mark = marks.get(coin, pos.last_mark_px or pos.entry_px)
        reason = exit_reason(pos, mark_px=mark, now_ms=ts, delisted=(coin in delisted or coin not in live_names), cfg=cfg)
        if reason is None:
            continue
        exit_cost = leg_costs_usd(pos.size * mark, pos.btc_size * btc_px, cfg)
        price_pnl = position_mtm(pos, mark, btc_px)
        net = price_pnl + pos.funding_usd - pos.costs_usd - exit_cost
        st["realized_pnl_usd"] = _f(st.get("realized_pnl_usd")) + price_pnl
        st["costs_usd"] = _f(st.get("costs_usd")) + exit_cost
        st["closed_trades_count"] = int(st.get("closed_trades_count") or 0) + 1
        st["winning_trades_count"] = int(st.get("winning_trades_count") or 0) + (1 if net > 0 else 0)
        trades_out.append(
            {
                "ts_ms": ts,
                "action": "CLOSE_SHORT",
                "coin": coin,
                "entry_ms": pos.entry_ms,
                "exit_ms": ts,
                "exit_reason": reason,
                "entry_px": pos.entry_px,
                "exit_px": mark,
                "notional_usd": round(pos.notional_usd, 2),
                "btc_entry_px": pos.btc_entry_px,
                "btc_exit_px": btc_px,
                "price_pnl_usd": round(price_pnl, 2),
                "funding_usd": round(pos.funding_usd, 2),
                "costs_usd": round(pos.costs_usd + exit_cost, 2),
                "net_pnl_usd": round(net, 2),
                "final_net_pnl_usd": round(net, 2),
                "return_on_notional_pct": round(net / pos.notional_usd * 100.0, 3) if pos.notional_usd > 0 else 0.0,
                "first_days_volume_usd": pos.first_days_volume_usd,
            }
        )
        del positions[coin]

    # Equity / drawdown before entries (entries are sized off current equity).
    def _equity() -> tuple[float, float]:
        unreal = sum(position_mtm(p, marks.get(c, p.last_mark_px or p.entry_px), btc_px) for c, p in positions.items())
        eq = start_cap + _f(st.get("realized_pnl_usd")) + unreal + _f(st.get("funding_pnl_usd")) - _f(st.get("costs_usd"))
        return eq, unreal

    equity, _ = _equity()
    hwm = max(_f(st.get("hwm_equity_usd"), start_cap), equity)
    cur_dd = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0
    halted = cur_dd >= cfg.max_dd_halt_pct

    # 4) Entries for pending listings.
    for coin in list(pending):
        info = pending[coin]
        if coin in positions:
            pending.pop(coin, None)
            continue
        if coin in delisted or coin not in live_names:
            skipped.append({"coin": coin, "ts_ms": ts, "reason": "delisted_before_entry"})
            pending.pop(coin, None)
            continue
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
        if mark <= 0.0:
            info["status"] = "no_mark"
            continue
        notional = max(0.0, equity) * cfg.slot_notional_frac
        if notional <= 0.0:
            skipped.append({"coin": coin, "ts_ms": ts, "reason": "non_positive_equity"})
            pending.pop(coin, None)
            continue
        size = notional / mark
        btc_size = cfg.btc_hedge_beta * notional / btc_px
        entry_cost = leg_costs_usd(notional, btc_size * btc_px, cfg)
        positions[coin] = ListingPosition(
            coin=coin,
            entry_ms=ts,
            entry_px=mark,
            size=size,
            notional_usd=notional,
            btc_entry_px=btc_px,
            btc_size=btc_size,
            day0_ms=int(decision.get("day0_ms", 0)),
            first_days_volume_usd=float(decision.get("first_days_volume_usd", 0.0)),
            costs_usd=entry_cost,
            last_coin_funding_ms=ts,
            last_btc_funding_ms=ts,
        )
        st["costs_usd"] = _f(st.get("costs_usd")) + entry_cost
        pending.pop(coin, None)

    for coin, pos in positions.items():
        pos.last_mark_px = marks.get(coin, pos.last_mark_px or pos.entry_px)
        pos.last_btc_px = btc_px

    equity, unreal = _equity()
    hwm = max(hwm, equity)
    cur_dd = (hwm - equity) / hwm * 100.0 if hwm > 0 else 0.0
    max_dd = max(_f(st.get("max_dd_pct")), cur_dd)
    gross = sum(p.size * p.last_mark_px + p.btc_size * btc_px for p in positions.values())
    # Signed net dollar exposure of the whole book: short listing legs (-) plus long BTC hedges (+).
    net_dollar = sum(p.btc_size * btc_px - p.size * p.last_mark_px for p in positions.values())
    net_delta_pct = net_dollar / equity * 100.0 if equity > 0 else 0.0
    closed = int(st.get("closed_trades_count") or 0)
    summary = {
        "equity_usd": round(equity, 2),
        "starting_capital_usd": start_cap,
        "return_pct": round((equity - start_cap) / start_cap * 100.0, 4) if start_cap > 0 else 0.0,
        "net_pnl_usd": round(equity - start_cap, 2),
        "realized_pnl_usd": round(_f(st.get("realized_pnl_usd")), 2),
        "unrealized_pnl_usd": round(unreal, 2),
        "funding_pnl_usd": round(_f(st.get("funding_pnl_usd")), 2),
        "costs_usd": round(_f(st.get("costs_usd")), 2),
        "open_positions": len(positions),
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
    state_dir.mkdir(parents=True, exist_ok=True)
    _append_parquet(state_dir / "trades.parquet", trades_out)
    _append_parquet(
        state_dir / "ticks.parquet",
        [
            {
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
            }
        ],
    )
    _write_json_atomic(state_path, st)
    return {"skipped": False, "summary": summary, "closed_trades": trades_out}
