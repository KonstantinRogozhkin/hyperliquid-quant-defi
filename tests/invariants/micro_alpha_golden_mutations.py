"""Mutations of the recorded ``run_micro_alpha_paper_tick`` scenarios (used by ``carry_golden_mutate.py``).

The recorded calls mostly pass a hand-made ``snapshot`` and a few live maps; production reads the snapshot
from disk and passes every live map at once. A mutation therefore moves the clock through the ``:00``
settlement window, often switches to the production flags of the CLI, rewrites the snapshot rows, fills in or
damages the live maps (marks, funding, OI, spreads, L2 books, betas, residual vols, candle ranges), puts
resting / open bounce orders and settlement trades into the ledger, trips the circuit breaker, arms the NAV
guard, and sometimes leaves a committed but unpublished tick (``.pending-tick``) for the ledger to finish.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import json
import random
from typing import Any

from hl_quant.hl_micro_alpha_paper import MicroAlphaPaperConfig

M = 60_000
H = 60 * M
CALL = "run_micro_alpha_paper_tick"
NAN = {"__float__": "nan"}
SECONDS_IN_HOUR = (20, 95, 400, 640, 905, 1_300, 2_000, 2_700, 54 * 60 + 5, 56 * 60 + 30, 56 * 60 + 30, 59 * 60 + 50)
# What the CLI (and the scheduler) pass instead of the dataclass defaults.
PRODUCTION: dict[str, Any] = {
    "settlement_min_capture_5m_bps": 1.0,
    "settlement_min_abs_apr_pct": 50.0,
    "settlement_max_hold_minutes": 25.0,
    "settlement_post_hour_max_minutes": 20.0,
    "settlement_min_post_hour_close_minutes": 10.0,
    "min_tick_interval_ms": 120_000,
    "enforce_settlement_entry_window": True,
    "settlement_beta_hedge": True,
    "settlement_enable_residual_vol_sizing": True,
    "settlement_min_snr": 0.15,
    "settlement_fail_closed_missing_residual_vol": True,
    "h2_max_wall_dist_pct": 5.0,
    "reserve_sweep_enabled": True,
    "idle_cash_lending_apr_pct": 10.42,
    "margin_buffer_share": 0.04,
    "settlement_tier2_min_oi_usd": 5_000_000.0,
    "enable_economic_spread_gate": True,
    "enable_adaptive_l2_clip": True,
    "min_adaptive_clip_usd": 500.0,
    "min_adaptive_clip_scale": 0.08,
}
OPTIONAL_FIELDS: dict[str, tuple[Any, ...]] = {
    "bounce_margin_ratio": (None, 0.1, 0.5, 1.5),
    "reserve_sweep_enabled": (None, True, False),
    "enable_adaptive_l2_clip": (None, True, False),
}
SWITCHES = (
    "enforce_settlement_entry_window", "settlement_beta_hedge", "settlement_use_maker_alo", "enable_oi_scaled_clip_gate",
    "enable_economic_spread_gate", "settlement_enable_residual_vol_sizing", "settlement_short_positive_funding_only",
    "allow_long_negative_funding", "h2_bounce_enabled", "fail_closed_missing_bbo_spread",
    "settlement_fail_closed_missing_residual_vol", "use_live_reserve_benchmark",
)  # fmt: skip
TUNED: dict[str, tuple[float, ...]] = {
    "settlement_min_capture_5m_bps": (-50.0, 0.0, 1.0, 5.0),
    "settlement_min_abs_apr_pct": (0.0, 10.0, 50.0, 400.0),
    "settlement_min_pos_apr_pct": (0.0, 15.0, 200.0),
    "settlement_min_oi_usd": (0.0, 1e6, 1e7, 5e7),
    "settlement_tier2_min_oi_usd": (0.0, 1e6, 5e6),
    "settlement_tier2_max_spread_bps": (0.0, 2.0, 10.0),
    "settlement_alo_rt_cost_bps": (0.0, 1.75, 6.0),
    "settlement_min_net_funding_bps": (0.0, 0.5, 5.0),
    "settlement_stop_loss_bps": (0.0, 5.0, 40.0),
    "settlement_stop_loss_rvol_mult": (0.0, 0.5, 2.0),
    "settlement_min_snr": (0.0, 0.05, 0.15, 2.0),
    "settlement_spread_ev_mult": (0.0, 0.2, 2.0),
    "settlement_max_spread_bps": (0.0, 5.0, 25.0),
    "settlement_oi_scaled_max_slippage_bps": (0.0, 1.0, 5.0, 40.0),
    "settlement_max_clip_oi_share": (0.0, 1e-5, 0.0025),
    "settlement_max_hold_minutes": (0.0, 5.0, 25.0),
    "settlement_post_hour_max_minutes": (0.0, 5.0, 20.0),
    "settlement_min_post_hour_close_minutes": (0.0, 2.0, 10.0),
    "losing_coin_cooldown_hours": (0.0, 4.0),
    "max_tick_nav_jump_pct": (0.0, 0.05, 1.0, 8.0),
    "h2_min_wall_usd": (1e5, 5e6, 2.5e7),
    "h2_max_hold_hours": (0.0, 2.0, 12.0),
    "max_funding_age_minutes": (0.0, 75.0),
    "max_snapshot_age_hours": (0.0, 6.0),
    "min_free_cash_share": (0.0, 0.05, 0.9),
    "settlement_margin_ratio": (0.0, 0.25, 1.0),
    "settlement_default_beta": (-1.0, 0.0, 1.0),
    "idle_cash_lending_apr_pct": (0.0, 10.42),
    "min_tick_interval_ms": (0, 60_000, 120_000),
    "max_slots": (0, 1, 2, 6),
    "settlement_slot_notional_usd": (0.0, 400.0, 4_000.0, 90_000.0),
    "bounce_slot_notional_usd": (0.0, 3_500.0, 60_000.0),
}  # fmt: skip


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _coin(raw: Any) -> str:
    return str(raw or "").strip().upper()


def _bad(rng: random.Random) -> Any:
    return copy.deepcopy(rng.choice([None, "", "junk", "12.5", 0, -1.0, NAN, True]))


def _rows(snapshot: Any, name: str) -> list[dict[str, Any]]:
    """The mutable field dicts of the snapshot's clusters / funding rows (plain dicts or dataclasses)."""
    if not isinstance(snapshot, dict):
        return []
    rows = (snapshot["f"] if "__dc__" in snapshot else snapshot).get(name)
    return [r["f"] if "__dc__" in r else r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _set_clock(sc: dict[str, Any], rng: random.Random) -> int:
    old = int(sc["now_ms"])
    now = old + rng.choice([0, 0, 0, 1, 1, 2, 5, 30]) * H
    if rng.random() < 0.65:
        now = now // H * H + rng.choice(SECONDS_IN_HOUR) * 1000
    sc["now_ms"] = now
    sc["kwargs"]["now_ms"] = now
    snapshot = sc["kwargs"].get("snapshot")
    if isinstance(snapshot, dict) and rng.random() < 0.8:
        fields = snapshot["f"] if "__dc__" in snapshot else snapshot
        fields["observed_at_ms"] = now - rng.choice([0, 30_000, 2 * M, 30 * M, 100 * M, 9 * H])
        if rng.random() < 0.03:
            fields["observed_at_ms"] = _bad(rng)
    return now


def _mutate_cfg(kwargs: dict[str, Any], rng: random.Random) -> None:
    cfg = kwargs.get("cfg")
    if not isinstance(cfg, dict):
        defaults = {k: {"__tuple__": list(v)} if isinstance(v, tuple) else v for k, v in asdict(MicroAlphaPaperConfig()).items()}
        cfg = kwargs["cfg"] = {"__dc__": "hl_quant.hl_micro_alpha_paper:MicroAlphaPaperConfig", "f": defaults}
    f = cfg["f"]
    if rng.random() < 0.5:
        f.update(PRODUCTION)
    # A calm half of the mutations changes few settings, so that entries survive to the deep gates.
    rate = rng.choice([0.03, 0.15])
    for name in SWITCHES:
        if rng.random() < rate:
            f[name] = not f[name]
    for name, tuned in TUNED.items():
        if rng.random() < rate * 0.7:
            f[name] = rng.choice(tuned)
    for name, optional in OPTIONAL_FIELDS.items():
        if rng.random() < 0.15:
            f[name] = rng.choice(optional)
    for name, v in list(f.items()):
        if type(v) is float and rng.random() < rate * 0.2:
            f[name] = v * rng.choice([0.0, 0.5, 2.0])
    if rng.random() < 0.05:
        f["settlement_blocked_coins"] = {"__tuple__": ["hype", "XMR", ""]}


def _healthy_row(row: dict[str, Any], rng: random.Random) -> None:
    """Strong funding and capture on a liquid coin: such a row passes the first gates and tests the later ones."""
    sgn = rng.choice([1.0, 1.0, 1.0, -1.0])
    row["funding_hourly_bps"] = sgn * rng.choice([3.0, 12.0, 30.0])
    row["receiver_side"] = "short" if sgn > 0 else "long"
    row["open_interest_usd"] = rng.choice([2e6, 7e6, 6e7, 6e7])
    row["net_capture_1m_bps"] = rng.choice([2.0, 9.0, 28.0])
    row["net_capture_5m_bps"] = rng.choice([4.0, 11.0, 27.0])


def _mutate_rows(snapshot: Any, rng: random.Random) -> None:
    for row in _rows(snapshot, "funding_micro"):
        if rng.random() < 0.5:
            _healthy_row(row, rng)
        if rng.random() < 0.6:
            continue
        for k, v in list(row.items()):
            if rng.random() < 0.2 and _num(v):
                row[k] = v * rng.choice([-1.0, 0.0, 0.1, 0.5, 2.0, 5.0])
            elif rng.random() < 0.02:
                row[k] = _bad(rng)
        side = rng.random()
        if side < 0.15:
            row["receiver_side"] = rng.choice(["short", "long"])
        if rng.random() < 0.3:
            row["residual_vol_18m_bps"] = rng.choice([0.0, 8.0, 40.0, 400.0])
        if rng.random() < 0.2:
            row["beta_btc"] = rng.choice([-0.4, 0.0, 0.3, 1.2, 4.0])
        if rng.random() < 0.15:
            row["round_trip_maker_bps"] = rng.choice([1.75, 3.0, 9.0])
        if rng.random() < 0.15:
            row["hedge_coin"] = rng.choice(["ETH", "BTC", "sol"])
        if rng.random() < 0.15:
            row["l2_slip_bps"] = rng.choice([0.5, 3.0, 9.0, 60.0])
        if rng.random() < 0.15:
            row["bbo_spread_bps"] = rng.choice([0.2, 4.0, 30.0])
    for row in _rows(snapshot, "clusters"):
        for k, v in list(row.items()):
            if rng.random() < 0.15 and _num(v):
                row[k] = v * rng.choice([0.0, 0.3, 1.02, 0.97, 4.0, 30.0])
            elif rng.random() < 0.015:
                row[k] = _bad(rng)
        if rng.random() < 0.2:
            row[rng.choice(["long_liq_0_2_usd", "short_liq_0_2_usd"])] = rng.choice([3e7, 9e7])
        if rng.random() < 0.15:
            row[rng.choice(["nearest_long_dist_pct", "nearest_short_dist_pct"])] = rng.choice([None, 0.4, 2.5, 9.0])


def _book(mark: float, rng: random.Random) -> Any:
    half = mark * rng.choice([0.2, 1.0, 4.0, 20.0]) * 1e-4
    step = mark * rng.choice([0.5, 5.0, 30.0]) * 1e-4
    usd = rng.choice([60.0, 700.0, 5_000.0, 200_000.0])
    bids = [[mark - half - i * step, usd / mark] for i in range(rng.choice([1, 4, 12]))]
    asks = [[mark + half + i * step, usd / mark] for i in range(rng.choice([1, 4, 12]))]
    kind = rng.random()
    if kind < 0.08:
        bids, asks = asks, bids
    elif kind < 0.14:
        bids = []
    elif kind < 0.2:
        bids = [["x", 1.0], [mark - half], *bids]
    as_dicts = [[{"px": str(px), "sz": str(sz)} for px, sz in (lv for lv in side if len(lv) == 2)] for side in (bids, asks)]
    return rng.choice([{"levels": as_dicts}, {"bids": bids, "asks": asks}, {"__tuple__": [bids, asks]}, {"levels": [bids, asks]}, "junk"])


def _fill_live_maps(kwargs: dict[str, Any], rng: random.Random) -> dict[str, float]:
    """Rewrite or create the live maps of the call; returns the marks the ledger mutations are built around."""
    snapshot = kwargs.get("snapshot")
    base: dict[str, float] = {}
    funding: dict[str, float] = {}
    for row in [*_rows(snapshot, "clusters"), *_rows(snapshot, "funding_micro")]:
        if _coin(row.get("coin")) and _num(row.get("mark_px")) and row["mark_px"] > 0:
            base.setdefault(_coin(row["coin"]), float(row["mark_px"]))
        if _coin(row.get("coin")) and _num(row.get("funding_hourly_bps")):
            funding[_coin(row["coin"])] = float(row["funding_hourly_bps"])
    for coin, px in (kwargs.get("live_marks") or {}).items():
        if _num(px) and px > 0:
            base[_coin(coin)] = float(px)
    base = base or {"HYPE": 40.0}
    base.setdefault("BTC", 90_000.0)
    if rng.random() < 0.7:
        moves = [1.0, 1.0, 1.0005, 0.9995, 1.004, 0.996, 1.03, 0.97, 1.5, 0.6]
        kwargs["live_marks"] = {c: px * rng.choice(moves) for c, px in base.items() if rng.random() < 0.9}
        if rng.random() < 0.05:
            kwargs["live_marks"][rng.choice(sorted(base))] = _bad(rng)
    coins = [c for c in sorted(base) if rng.random() < 0.85]

    def fill(name: str, p: float, value: Any) -> None:
        if rng.random() < p:
            kwargs[name] = {(c.lower() if rng.random() < 0.05 else c): value(c) for c in coins}
            if coins and rng.random() < 0.05:
                kwargs[name][rng.choice(coins)] = _bad(rng)
        elif rng.random() < 0.1:
            kwargs[name] = rng.choice([None, {}, []])

    fill("live_funding_hourly_bps", 0.5, lambda c: funding.get(c, 0.5) * rng.choice([1.0, 1.0, 1.0, 1.0, 1.0, 1.4, 0.6, -1.0, 0.0]))
    fill("settled_funding_hourly_bps", 0.4, lambda c: funding.get(c, 0.5) * rng.choice([1.0, 1.0, 0.5, -1.0, 3.0]))
    fill("live_oi_usd", 0.35, lambda _c: rng.choice([4e5, 2e6, 7e6, 3e7, 3e7, 2e8]))
    fill("live_bbo_spread_bps", 0.55, lambda _c: rng.choice([0.0, 0.6, 0.6, 2.0, 2.0, 7.0, 14.0, 60.0]))
    fill("live_impact_spread_bps", 0.3, lambda _c: rng.choice([1.0, 12.0, 90.0]))
    fill("live_bbo_source_by_coin", 0.5, lambda _c: rng.choice(["market_data_bus", "l2_book", "impact_fallback", "impact_fallback"]))
    fill("live_betas", 0.5, lambda _c: rng.choice([-0.3, 0.0, 0.3, 0.9, 0.9, 1.4, 1.4, 4.0]))
    fill("live_residual_vol_18m_bps", 0.5, lambda _c: rng.choice([0.0, 6.0, 25.0, 45.0, 300.0]))
    fill("live_l2_books", 0.45, lambda c: _book(base[c], rng))
    fill("live_candle_ranges", 0.4, lambda c: rng.choice([
        {"__tuple__": [base[c] * 0.9, base[c] * 1.1]}, [base[c] * 0.97, base[c] * 1.03], {"__tuple__": [base[c], base[c] * 0.5]}, [1.0]]))
    if rng.random() < 0.3:
        rows = copy.deepcopy([r for r in _rows(snapshot, "funding_micro") if rng.random() < 0.7])
        for row in rows:
            row["net_capture_5m_bps"] = rng.choice([-2.0, 3.0, 12.0, 40.0])
            row["round_trip_maker_bps"] = rng.choice([1.75, 3.0])
        kwargs["live_funding_micro_rows"] = [*rows, *rng.choice([[], [], ["junk"], [{"coin": ""}]])]
    if rng.random() < 0.15:
        kwargs["enable_adaptive_l2_clip"] = rng.choice([True, True, False])
        kwargs["min_adaptive_clip_scale"] = rng.choice([None, 0.01, 0.1, 0.5])
        kwargs["min_adaptive_clip_usd"] = rng.choice([None, 0.0, 50.0, 1_500.0])
    if rng.random() < 0.2:
        kwargs["exit_only"] = not kwargs.get("exit_only", False)
    return base


def _bounce_position(coin: str, mark: float, rng: random.Random, now: int) -> dict[str, Any]:
    side = rng.choice(["long", "short"])
    sgn = 1.0 if side == "long" else -1.0
    limit = mark * (1.0 - sgn * rng.choice([-0.001, 0.0005, 0.02, 0.04]))
    ntl = rng.choice([3_500.0, 3_500.0, 60_000.0])
    hours = rng.choice([0.0, 1.0, 11.5, 40.0])
    pos: dict[str, Any] = {
        "coin": coin, "sleeve": "h2_bounce", "status": "resting_alo", "side": side, "notional_usd": ntl, "wall_usd": 4e7,
        "wall_dist_pct": 1.5, "bounce_offset_pct": 2.0, "limit_px": limit, "tp_px": limit * (1.0 + sgn * 0.0045),
        "sl_px": limit * (1.0 - sgn * 0.0035), "opened_ms": now - int(hours * H), "hours_held": hours, "cum_pnl_usd": 0.0,
        "cum_cost_usd": 0.0, "net_pnl_usd": 0.0,
    }  # fmt: skip
    if rng.random() < 0.6:
        last = limit * rng.choice([1.0, 1.001, 0.998])
        pos.update(status="open", entry_px=limit, last_px=last, qty=ntl / limit, cum_pnl_usd=rng.choice([0.0, 4.2, -7.0]), cum_cost_usd=0.525)
    if rng.random() < 0.5:
        pos["margin_locked_usd"] = round(ntl * 0.25, 2)
    return pos


def _settlement_position(coin: str, base: dict[str, float], rng: random.Random, now: int) -> dict[str, Any]:
    opened = now - rng.choice([40_000, 3 * M, 8 * M, 16 * M, 24 * M, 45 * M, 3 * H])
    ntl = rng.choice([400.0, 4_000.0, 4_000.0, 90_000.0])
    pos: dict[str, Any] = {
        "coin": coin, "side": rng.choice(["short", "short", "long"]), "notional_usd": ntl,
        "entry_mark_px": base[coin] * rng.choice([1.0, 1.001, 0.999, 1.02, 0.98]), "funding_hourly_bps": rng.choice([8.0, -8.0, 20.0, 0.4]),
        "entry_fee_usd": round(ntl * 1.5e-4, 4), "opened_ms": opened, "opened_snap_ms": rng.choice([0, opened, opened - M]),
        "settlement_hour_ms": rng.choice([0, (opened // H + 1) * H, (opened // H + 1) * H]), "exit_horizon_min": rng.choice([1, 5]),
        "entry_lead_sec": 45, "beta_hedged": False, "vol_scale": 1.0, "execution_mode": "maker_alo",
    }  # fmt: skip
    if rng.random() < 0.6:
        beta = rng.choice([0.5, 1.0, 1.7])
        pos.update(beta_hedged=True, beta_value=beta, hedge_coin="BTC", hedge_entry_px=base["BTC"] * rng.choice([1.0, 1.01, 0.99]),
                   hedge_notional_usd=round(ntl * beta, 2), hedge_funding_hourly_bps=rng.choice([0.1, -0.5]), unhedged_beta_usd=1.0)
    if rng.random() < 0.6:
        pos.update(residual_vol_18m_bps=rng.choice([10.0, 30.0]), snr=0.4, opened_lag_sec=-210.0, target_event_ts="2026-12-01 12:00 UTC")
    if rng.random() < 0.5:
        pos["margin_locked_usd"] = round(ntl * 0.25, 2)
    for key in ("funding_hourly_bps", "hedge_funding_hourly_bps", "entry_fee_usd", "beta_value", "entry_mark_px", "opened_ms"):
        if key in pos and rng.random() < 0.1:
            pos.pop(key)
    return pos


def _mutate_state(st: dict[str, Any], base: dict[str, float], rng: random.Random, now: int) -> None:
    def held(name: str) -> dict[str, Any]:
        rows = st.get(name)
        if not isinstance(rows, dict):
            rows = st[name] = {}
        return rows

    coins = sorted(base)
    for name, make in (("positions", lambda c: _bounce_position(c, base[c], rng, now)),
                       ("settlement_positions", lambda c: _settlement_position(c, base, rng, now))):
        rows = held(name)
        for coin in list(rows):
            if rng.random() < 0.15:
                rows.pop(coin)
            elif isinstance(rows[coin], dict):
                for k, v in list(rows[coin].items()):
                    if rng.random() < 0.06:
                        rows[coin][k] = v * rng.choice([0.5, 1.02, 0.98, 2.0]) if type(v) is float else rng.choice([v, v, None, "junk"])
        for coin in coins:
            if rng.random() < 0.35:
                rows[coin] = make(coin)
    st["last_tick_ms"] = rng.choice([now - M, now - 5 * M, now - 5 * M, now - H, now - H, now - 30 * H, 0])
    if rng.random() < 0.5:
        st["last_idle_accrual_ms"] = rng.choice([0, now - H, now + H])
    st["snapshot_observed_at_ms"] = rng.choice([0, now - H, now - 2 * H, now, now + H])
    if rng.random() < 0.2:
        st["nav_guard_pending_ms"] = now - rng.choice([10 * M, 2 * H])
        st["nav_guard_pending_ret_pct"] = rng.choice([None, 0.2, -0.2, 9.0, -9.0])
        st["last_clamped_ms"] = rng.choice([0, now - 10 * M, now - 2 * H])
    if rng.random() < 0.3:
        st["coin_loss_cooldown_until_ms"] = {rng.choice(coins): now + rng.choice([-H, H]), " ": 5, "BTC": None}
    if rng.random() < 0.3:
        st["seen_settlement_keys"] = [f"{c}:{(now // H + d) * H}" for c in coins for d in (0, 1) if rng.random() < 0.4]
    if rng.random() < 0.4:
        st["closed_trade_returns_bps"] = [rng.uniform(-20.0, 25.0) for _ in range(rng.choice([2, 6, 45]))]
    if rng.random() < 0.3:
        st.update(swept_treasury_usd=9_000.0, pooled_treasury_usd=9_000.0, cum_idle_yield_usd=3.5, reserve_sweep_enabled=True)
    if rng.random() < 0.2:
        st.update(unhedged_beta_sum_usd=120.0, unhedged_beta_samples=rng.choice([0, 4]))
    if rng.random() < 0.1:
        st.pop("cum_settlement_price_pnl_usd", None)
        st.update(cum_funding_usd=12.0, cum_settlement_capture_usd=7.0)
    if rng.random() < 0.15:
        st["summary"] = {}
    if rng.random() < 0.15:
        st["equity_usd"] = rng.choice([1_000.0, 24_000.0, 26_500.0, 0.0])
    for k in list(st):
        if k not in ("positions", "settlement_positions", "equity_usd") and rng.random() < 0.01:
            st[k] = rng.choice([None, "junk", -5.0, [], {}])


def _h2_events(base: dict[str, float], rng: random.Random, now: int) -> dict[str, Any]:
    rows: list[Any] = ["junk", {"coin": "", "mark_px": 1.0}]
    for coin, mark in sorted(base.items()):
        row: dict[str, Any] = {"coin": coin, "mark_px": mark * rng.choice([1.0, 1.01, 0.0]), "ts_ms": now - M, "cascade_bias": 0.2,
                               "long_0_5_usd": rng.choice([0.0, 4e7]), "short_0_5_usd": rng.choice([0.0, 0.0, 6e7])}
        if rng.random() < 0.5:
            row.update(long_liq_0_2_usd=3e7, long_liq_2_5_usd=1e7, short_liq_0_2_usd=1e6, short_liq_2_5_usd=None)
        if rng.random() < 0.5:
            row.update(nearest_long_dist_pct=1.2, nearest_short_dist_pct=None)
        else:
            row["nearest_wall_pct"] = rng.choice([None, 0.8, 2.0])
        rows.append(row)
    return {"observed_at_ms": now - rng.choice([0, 20 * M, 5 * H]), "h2_events": rng.choice([rows, rows, rows, [], None])}


def _put(files: dict[str, Any], rel: str, doc: Any) -> None:
    files[rel] = {"__text__": doc if isinstance(doc, str) else json.dumps(doc)}


def _plain(value: Any) -> Any:
    """Undo the scenario tags for data that goes into a JSON file instead of a keyword argument."""
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        if set(value) == {"__float__"}:
            return float(value["__float__"])
        if "__dc__" in value:
            return _plain(value["f"])
        return {k: _plain(v) for k, v in value.items()}
    return value


def _state_dir(sc: dict[str, Any]) -> str:
    """The ledger directory relative to the root, moved down when it has no parent inside the root."""
    rel = sc["kwargs"]["state_dir"]["__path__"]
    if rel in ("", "."):
        rel = "paper/hl_micro_alpha_paper"
        sc["kwargs"]["state_dir"] = {"__path__": rel}
        sc["files"] = {f"{rel}/{name}": spec for name, spec in sc["files"].items()}
    return rel


def _leave_pending_tick(files: dict[str, Any], rel: str, rng: random.Random) -> None:
    """A writer killed after the commit decision: the next tick must publish the staged files first."""
    pending = f"{rel}/.pending-tick"
    staged = ["state.json"]
    files[f"{pending}/state.json"] = files[f"{rel}/state.json"]
    ticks = files.get(f"{rel}/ticks.parquet")
    if ticks is not None and ticks["__parquet__"]["data"] and rng.random() < 0.7:
        table = copy.deepcopy(ticks)
        table["__parquet__"]["data"].append(table["__parquet__"]["data"][-1])
        files[f"{pending}/ticks.parquet"] = table
        staged.append("ticks.parquet")
    if rng.random() < 0.1:
        _put(files, f"{pending}/commit.json", {"state.json": "not the digest"})
    else:
        files[f"{pending}/commit.json"] = {"__commit__": staged}
    if ticks is None and rng.random() < 0.6:
        files.pop(f"{rel}/state.json")
    scratch = ".tmp-tick-dead"
    if rng.random() < 0.5:
        _put(files, f"{rel}/{scratch}/.hl-tick-writer", scratch)
        _put(files, f"{rel}/{scratch}/files/state.json", "{}")


def mutate(base_scenario: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    sc = copy.deepcopy(base_scenario)
    sc.pop("test", None)
    rel = _state_dir(sc)
    parent = rel.rpartition("/")[0]
    prefix = f"{parent}/" if parent else ""
    kwargs, files = sc["kwargs"], sc["files"]
    now = _set_clock(sc, rng)
    _mutate_cfg(kwargs, rng)
    if rng.random() < 0.7:
        if isinstance(kwargs.get("snapshot"), dict):  # plain rows accept the optional fields of the live scan
            kwargs["snapshot"] = _plain(kwargs["snapshot"])
        _mutate_rows(kwargs.get("snapshot"), rng)
    base = _fill_live_maps(kwargs, rng)

    snapshot = kwargs.get("snapshot")
    if isinstance(snapshot, dict) and rng.random() < 0.3:
        kwargs["snapshot"] = None
        name = rng.choice(["hl_liq_funding/latest.json", "hl_liq_funding_alpha/snapshot.json", "hl_liq_funding/snapshot.json"])
        _put(files, prefix + name, _plain(snapshot) if rng.random() < 0.95 else '{"observed_at_ms":')
        if rng.random() < 0.3:
            kwargs["snapshot_path"] = {"__path__": prefix + name}
    if rng.random() < 0.25:
        _put(files, f"{prefix}hl_onchain_events/latest_snapshot.json", _h2_events(base, rng, now) if rng.random() < 0.93 else "[]")
        if kwargs.get("snapshot") is not None:
            kwargs["onchain_snapshot_path"] = {"__path__": f"{prefix}hl_onchain_events/latest_snapshot.json"}
    if rng.random() < 0.12:
        reasons = rng.choice([[{"code": "h6_critical_stress"}], [{"code": "drawdown_kill_switch"}], []])
        _put(files, f"{prefix}circuit_breaker.json", {"tripped": True, "severity": "halted", "reasons": reasons, "evaluated_at_ms": now})
    if rng.random() < 0.2:
        _put(files, f"{prefix}hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now - H, "tier0_lending_apr_pct": rng.choice([0.0, 6.5, 12.25])})
    if rng.random() < 0.2:
        sc["env"]["HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP"] = rng.choice(["true", "false"])

    state_file = f"{rel}/state.json"
    if rng.random() < 0.85:
        try:
            st = json.loads(files[state_file]["__text__"]) if state_file in files else {"equity_usd": 25_000.0, "positions": {}}
        except ValueError:
            st = None
        if isinstance(st, dict):
            _mutate_state(st, base, rng, now)
            _put(files, state_file, json.dumps(st))
            if rng.random() < 0.1:
                _leave_pending_tick(files, rel, rng)
    elif rng.random() < 0.1:
        _put(files, state_file, rng.choice(["{", "[]", '{"equity_usd": "NaN", "positions": {}}']))
    return sc
