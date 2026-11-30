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

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 3_600_000
DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("ETH", "BTC"),
    ("SOL", "SUI"),
    ("AVAX", "LINK"),
    ("HYPE", "SOL"),
    ("DOGE", "WIF"),
    ("ARB", "OP"),
)


@dataclass(frozen=True, slots=True)
class StatArbPaperConfig:
    starting_capital_usd: float = 100_000.0
    slot_notional_usd: float = 10_000.0
    per_leg_leverage: float = 2.0
    max_slots: int = 4
    lookback_bars: int = 60
    entry_z: float = 2.0
    max_entry_z: float = 0.0  # Optional upper z-score cap (0 disables) to skip runaway trends near stop_z
    exit_z: float = 0.5
    stop_z: float = 3.5
    max_hold_hours: float = 168.0
    one_way_cost_bps: float = 4.0
    min_cash_buffer_share: float = 0.20
    max_tick_nav_jump_pct: float = 6.0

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
        st.setdefault("cum_pair_pnl_usd", 0.0)
        st.setdefault("cum_costs_usd", 0.0)
        st.setdefault("closed_pairs_count", 0)
        st.setdefault("payback_achieved_count", 0)
        st.setdefault("nav_guard_triggers", 0)
        st.setdefault("last_tick_ms", 0)
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "free_cash_usd": cfg.starting_capital_usd,
        "positions": {},
        "cum_pair_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "last_tick_ms": 0,
    }


def _fetch_hourly_closes(
    client: httpx.Client,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[float]]:
    start_ms = now_ms - (lookback_bars + 6) * 3_600_000
    out: dict[str, list[float]] = {}
    for coin in sorted(coins):
        try:
            resp = client.post(
                info_url,
                json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
            )
            if resp.status_code != 200 or not isinstance(resp.json(), list):
                continue
            closes = [_f(b.get("c")) for b in resp.json() if isinstance(b, dict) and _f(b.get("c")) > 0.0]
            if closes:
                out[coin] = closes[-lookback_bars:]
        except Exception:
            continue
    return out


def compute_pair_zscore(series_a: list[float], series_b: list[float], *, lookback: int = 60) -> tuple[float | None, float, float]:
    """Compute rolling log-ratio z-score ``(log(A/B) - mean) / std`` across aligned trailing bars."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None, 0.0, 0.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None, 0.0, 0.0
    ratio = np.log(a / b)
    mu = float(np.mean(ratio[:-1]))
    sd = float(np.std(ratio[:-1], ddof=1))
    if sd <= 1e-8 or not math.isfinite(sd):
        return None, mu, 0.0
    z = float((ratio[-1] - mu) / sd)
    return (z if math.isfinite(z) else None), mu, sd


def run_stat_arb_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: StatArbPaperConfig = StatArbPaperConfig(),
    now_ms: int | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    candle_closes: dict[str, list[float]] | None = None,
    live_marks: dict[str, float] | None = None,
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
    try:
        if candle_closes is None:
            assert http_client is not None
            closes_map = _fetch_hourly_closes(http_client, need_coins, lookback_bars=cfg.lookback_bars, now_ms=ts_ms, info_url=info_url)
        else:
            closes_map = {str(k): list(v) for k, v in candle_closes.items()}

        if live_marks is None:
            assert http_client is not None
            hl_q = cds.fetch_hyperliquid_quotes(http_client, info_url=info_url)
            marks = {c: q.mark_px for c, q in hl_q.items() if q.mark_px > 0.0}
        else:
            marks = {str(k): float(v) for k, v in live_marks.items() if float(v) > 0.0}
    finally:
        if own_client and http_client is not None:
            http_client.close()

    for c, vals in closes_map.items():
        if c not in marks and vals:
            marks[c] = float(vals[-1])

    # Build z-score signals for all pairs
    signals: list[dict[str, Any]] = []
    sig_by_pair: dict[str, dict[str, Any]] = {}
    for a, b in pairs:
        sa = list(closes_map.get(a) or [])
        sb = list(closes_map.get(b) or [])
        if a in marks and sa:
            sa = sa[:-1] + [marks[a]]
        if b in marks and sb:
            sb = sb[:-1] + [marks[b]]
        z, mu, sd = compute_pair_zscore(sa, sb, lookback=cfg.lookback_bars)
        pair_id = f"{a}/{b}"
        row = {
            "pair": pair_id,
            "coin_a": a,
            "coin_b": b,
            "px_a": marks.get(a, 0.0),
            "px_b": marks.get(b, 0.0),
            "zscore": round(z, 3) if z is not None else None,
            "mean_log_ratio": round(mu, 6),
            "std_log_ratio": round(sd, 6),
        }
        signals.append(row)
        sig_by_pair[pair_id] = row

    prev_equity = float(state.get("equity_usd", cfg.starting_capital_usd))
    free_cash = float(state.get("free_cash_usd", prev_equity))
    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    # 1. MTM open positions
    tick_mtm_usd = 0.0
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
        pair_pnl = pnl_a + pnl_b
        p_start = int(pos.get("last_accrual_ms") or prev_ms)
        pos_dt_h = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
        pos["last_accrual_ms"] = ts_ms
        pos["last_px_a"] = px_a
        pos["last_px_b"] = px_b
        pos["notional_a_usd"] = round(max(1.0, ntl_a * (px_a / p0_a)) if p0_a > 0 else ntl_a, 4)
        pos["notional_b_usd"] = round(max(1.0, ntl_b * (px_b / p0_b)) if p0_b > 0 else ntl_b, 4)
        pos["margin_locked_usd"] = round(max(0.0, _f(pos.get("margin_locked_usd")) + pair_pnl), 4)
        pos["hours_held"] = round(_f(pos.get("hours_held")) + pos_dt_h, 2)
        pos["cum_pair_pnl_usd"] = round(_f(pos.get("cum_pair_pnl_usd")) + pair_pnl, 4)
        pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - _f(pos.get("cum_cost_usd")), 4)
        tick_mtm_usd += pair_pnl

    # 2. NAV Sanity Guard
    raw_ret_pct = (tick_mtm_usd / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = state.get("nav_guard_pending_ms")
    nav_guard_pending: int | None = int(pending_raw) if pending_raw else None
    nav_guard_triggered = False
    nav_guard_reason = ""
    jump_exceeded = prev_equity > 0 and cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        jump_exceeded = False
        nav_guard_pending = None
    elif jump_exceeded:
        nav_guard_pending = nav_guard_pending or ts_ms
        nav_guard_triggered = True
        nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded +/-{cfg.max_tick_nav_jump_pct:.1f}% guard"
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1
        positions = positions_backup
        tick_mtm_usd = 0.0
    else:
        nav_guard_pending = None

    # 3. Exits (mean reversion, stop-z, max hold)
    closed_this_tick: set[str] = set()
    if not nav_guard_triggered:
        for pair_id in list(positions.keys()):
            pos = positions[pair_id]
            sig = sig_by_pair.get(pair_id) or {}
            z = sig.get("zscore")
            sign_a = _f(pos.get("sign_a"), 1.0)
            exit_reason = ""
            if _f(pos.get("hours_held")) >= cfg.max_hold_hours:
                exit_reason = "max_hold"
            elif z is not None:
                if abs(float(z)) >= cfg.stop_z:
                    exit_reason = f"stop_z({z:+.2f})"
                elif (sign_a > 0 and float(z) >= -cfg.exit_z) or (sign_a < 0 and float(z) <= cfg.exit_z):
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
                        "paid_back": paid_back,
                        "reason": exit_reason,
                    }
                )
                del positions[pair_id]
                closed_this_tick.add(pair_id)

        # 4. New Entries on |z| >= entry_z
        cur_eq = free_cash + sum(_f(p.get("margin_locked_usd")) for p in positions.values())
        min_free = cur_eq * cfg.min_cash_buffer_share
        ranked = sorted((s for s in signals if s["zscore"] is not None), key=lambda r: -abs(float(r["zscore"])))
        for s in ranked:
            if len(positions) >= cfg.max_slots:
                break
            pair_id = s["pair"]
            z = float(s["zscore"])
            if pair_id in positions or pair_id in closed_this_tick or abs(z) < cfg.entry_z:
                continue
            if cfg.max_entry_z > 0.0 and abs(z) >= cfg.max_entry_z:
                continue
            if s["px_a"] <= 0.0 or s["px_b"] <= 0.0:
                continue
            pair_margin = 2.0 * (cfg.slot_notional_usd / max(cfg.per_leg_leverage, 1.0))
            if free_cash - pair_margin < min_free:
                continue
            # z < -entry_z -> A cheap vs B -> Long A / Short B (+1); z > +entry_z -> Short A / Long B (-1)
            sign_a = 1.0 if z < 0.0 else -1.0
            net_by_coin: dict[str, float] = {}
            for op in positions.values():
                oa = str(op.get("coin_a") or "")
                ob = str(op.get("coin_b") or "")
                osign = _f(op.get("sign_a"), 1.0)
                if oa:
                    net_by_coin[oa] = net_by_coin.get(oa, 0.0) + osign * abs(_f(op.get("notional_a_usd")))
                if ob:
                    net_by_coin[ob] = net_by_coin.get(ob, 0.0) - osign * abs(_f(op.get("notional_b_usd")))
            offset_a = min(cfg.slot_notional_usd, max(0.0, -sign_a * net_by_coin.get(s["coin_a"], 0.0)))
            offset_b = min(cfg.slot_notional_usd, max(0.0, sign_a * net_by_coin.get(s["coin_b"], 0.0)))
            netted_offset = offset_a + offset_b
            fee_savings = round(netted_offset * (cfg.one_way_cost_bps / 1e4), 4)
            entry_cost = max(0.0, 2.0 * cfg.slot_notional_usd - netted_offset) * (cfg.one_way_cost_bps / 1e4)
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
                "notional_a_usd": cfg.slot_notional_usd,
                "notional_b_usd": cfg.slot_notional_usd,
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
            "cum_pair_pnl_usd": round(_f(state.get("cum_pair_pnl_usd")) + tick_mtm_usd, 4),
            "cum_costs_usd": round(_f(state.get("cum_costs_usd")) + tick_costs_usd, 4),
            "last_tick_ms": ts_ms,
            "observed_at_utc": obs_utc,
            "nav_guard_pending_ms": nav_guard_pending if nav_guard_triggered else None,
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
