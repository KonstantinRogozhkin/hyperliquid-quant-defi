"""Idempotent paper tick engine for Hyperliquid positioning crowding-fade alpha."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pandas as pd

from hl_quant.apps.crowding_fade.config import HL_INFO_URL, CrowdingFadeConfig
from hl_quant.apps.entry_halt import halt_note
from hl_quant.common.deadband import legs_held_by_deadband
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.execution.fund_halt import fund_entry_halt

HOURS_PER_YEAR = 8760.0


def _utc_label(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _zscore_clip(values: dict[str, float], clip: float = 3.0) -> dict[str, float]:
    if not values:
        return {}
    xs = list(values.values())
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / max(1, len(xs))
    std = math.sqrt(var)
    if std < 1e-12:
        return {k: 0.0 for k in values}
    return {k: max(-clip, min(clip, (v - mean) / std)) for k, v in values.items()}


def fetch_hl_positioning_universe(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
) -> dict[str, dict[str, float]]:
    """Fetch live Hyperliquid native perp positioning contexts in one POST."""
    out: dict[str, dict[str, float]] = {}
    try:
        resp = client.post(info_url, json={"type": "metaAndAssetCtxs"})
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2:
            return out
        meta, ctxs = payload[0], payload[1]
        for u, x in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
            if not isinstance(u, dict) or not isinstance(x, dict) or u.get("isDelisted"):
                continue
            coin = str(u.get("name") or "").strip().upper()
            mark = as_float(x.get("markPx"))
            if not coin or mark <= 0.0:
                continue
            ora = as_float(x.get("oraclePx"), mark)
            prev_px = as_float(x.get("prevDayPx"), mark)
            fund_h = as_float(x.get("funding"))
            vol = as_float(x.get("dayNtlVlm"))
            oi_usd = as_float(x.get("openInterest")) * mark
            out[coin] = {
                "mark_px": mark,
                "oracle_px": ora if ora > 0.0 else mark,
                "prev_day_px": prev_px if prev_px > 0.0 else mark,
                "funding_h": fund_h,
                "funding_apr_pct": fund_h * HOURS_PER_YEAR * 100.0,
                "day_vol_usd": vol,
                "oi_usd": oi_usd,
            }
    except Exception as exc:
        note_degraded(__name__, "fetch_hl_positioning_universe", exc)
    return out


def compute_crowding_fade_targets(
    universe: dict[str, dict[str, float]],
    oi_history: dict[str, list[list[float]]],
    cfg: CrowdingFadeConfig,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Compute dollar-neutral fade weights from funding, premium, OI crowding, and 24h return."""
    eligible = [
        (coin, ctx)
        for coin, ctx in universe.items()
        if ctx.get("mark_px", 0.0) > 0.0
        and ctx.get("day_vol_usd", 0.0) >= cfg.min_day_vol_usd
        and ctx.get("oi_usd", 0.0) >= cfg.min_oi_usd
    ]
    eligible.sort(key=lambda t: (-t[1]["day_vol_usd"], -t[1]["oi_usd"]))
    eligible = eligible[: max(4, cfg.universe_size)]
    if len(eligible) < 4:
        return {}, {}, {"universe_count": len(eligible), "active_legs": 0}

    funding_m: dict[str, float] = {}
    prem_m: dict[str, float] = {}
    oi_m: dict[str, float] = {}
    ret_m: dict[str, float] = {}
    for coin, ctx in eligible:
        mark = as_float(ctx.get("mark_px"))
        ora = as_float(ctx.get("oracle_px"), mark)
        prev_px = as_float(ctx.get("prev_day_px"), mark)
        oi_usd = max(as_float(ctx.get("oi_usd")), 1.0)

        funding_m[coin] = as_float(ctx.get("funding_apr_pct"))
        prem_m[coin] = (mark - ora) / max(ora, 1e-12) * 1e4
        hist = oi_history.get(coin) or []
        if len(hist) >= 6 and as_float(hist[0][1]) > 0.0 and (as_float(hist[-1][0]) - as_float(hist[0][0])) >= 6 * 3_600_000:
            oi_m[coin] = (oi_usd / as_float(hist[0][1])) - 1.0
        else:
            oi_m[coin] = 0.0
        ret_m[coin] = (mark / max(prev_px, 1e-12)) - 1.0

    has_oi_signal = any(abs(v) > 1e-12 for v in oi_m.values())
    zf = _zscore_clip(funding_m)
    zp = _zscore_clip(prem_m)
    zo = _zscore_clip(oi_m)
    zr = _zscore_clip(ret_m)
    if has_oi_signal:
        raw_scores = {
            c: 0.40 * zf[c] + 0.25 * zp[c] + 0.25 * zo[c] + 0.10 * zr[c]
            for c in funding_m
        }
    else:
        raw_scores = {
            c: 0.47 * zf[c] + 0.33 * zp[c] + 0.20 * zr[c]
            for c in funding_m
        }
    scores = {c: round(v, 4) for c, v in _zscore_clip(raw_scores).items()}

    # Filter out falling knives (longs) and parabolic squeezes without extreme funding (shorts)
    long_cands = sorted(
        (c for c in scores if ret_m[c] > cfg.long_crash_guard_ret_24h),
        key=lambda c: scores[c],
    )
    short_cands = sorted(
        (
            c
            for c in scores
            if ret_m[c] < cfg.short_squeeze_guard_ret_24h
            or funding_m[c] >= cfg.short_squeeze_override_funding_apr
        ),
        key=lambda c: -scores[c],
    )
    crash_filtered = sorted(c for c in scores if ret_m[c] <= cfg.long_crash_guard_ret_24h)
    k = min(
        cfg.max_side_legs,
        max(cfg.min_side_legs, len(eligible) // 4),
        len(long_cands),
        len(short_cands),
        len(eligible) // 2,
    )
    if k < 1:
        return {}, scores, {
            "universe_count": len(eligible),
            "active_legs": 0,
            "long_legs": 0,
            "short_legs": 0,
            "crash_filtered": crash_filtered,
        }

    shorts = short_cands[:k]
    short_set = set(shorts)
    longs = [c for c in long_cands if c not in short_set][:k]
    k = min(len(longs), len(shorts))
    if k < 1:
        return {}, scores, {
            "universe_count": len(eligible),
            "active_legs": 0,
            "long_legs": 0,
            "short_legs": 0,
            "crash_filtered": crash_filtered,
        }
    longs = longs[:k]
    shorts = shorts[:k]

    def _cap_side(coins: list[str], side_target: float, cap: float) -> dict[str, float]:
        raw = {c: max(0.25, abs(scores[c])) for c in coins}
        weights: dict[str, float] = {c: 0.0 for c in coins}
        remaining = set(coins)
        rem_budget = side_target
        while remaining and rem_budget > 1e-12:
            denom = sum(raw[c] for c in remaining)
            if denom <= 1e-12:
                eq = rem_budget / len(remaining)
                for c in remaining:
                    weights[c] = min(cap, eq)
                break
            capped_any = False
            for c in list(remaining):
                alloc = rem_budget * (raw[c] / denom)
                if alloc >= cap:
                    weights[c] = cap
                    rem_budget -= cap
                    remaining.remove(c)
                    capped_any = True
            if not capped_any:
                for c in remaining:
                    weights[c] = rem_budget * (raw[c] / denom)
                break
        return weights

    half_gross = min(cfg.target_gross_leverage / 2.0, k * cfg.max_single_weight)
    long_w = _cap_side(longs, half_gross, cfg.max_single_weight)
    short_w = _cap_side(shorts, half_gross, cfg.max_single_weight)
    balanced: dict[str, float] = {}
    for c, w in long_w.items():
        if w >= 1e-4:
            balanced[c] = round(w, 6)
    for c, w in short_w.items():
        if w >= 1e-4:
            balanced[c] = round(-w, 6)

    return balanced, scores, {
        "universe_count": len(eligible),
        "active_legs": len(balanced),
        "long_legs": len(longs),
        "short_legs": len(shorts),
        "crash_filtered": crash_filtered,
        "gross_weight": round(sum(abs(v) for v in balanced.values()), 4),
        "net_weight": round(sum(balanced.values()), 6),
    }


def _append_tick(ticks_path: Path, row: dict[str, Any]) -> None:
    new_df = pd.DataFrame([row])
    if ticks_path.is_file():
        try:
            old_df = pd.read_parquet(ticks_path)
            df = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["tick_ms"], keep="last")
        except Exception as exc:
            corrupt_path = ticks_path.with_name(f"{ticks_path.name}.corrupt.{int(time.time_ns())}")
            try:
                os.replace(ticks_path, corrupt_path)
            except OSError as rename_exc:
                note_degraded(__name__, "append_tick_quarantine_corrupt", rename_exc)
            note_degraded(__name__, "append_tick_read_parquet", exc)
            df = new_df
    else:
        df = new_df
    ticks_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ticks_path.with_name(
        f".{ticks_path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, ticks_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _init_state(cfg: CrowdingFadeConfig, ts_ms: int) -> dict[str, Any]:
    return {
        "strategy_id": cfg.strategy_id,
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "cash_usd": cfg.starting_capital_usd,
        "positions": [],
        "oi_history_by_coin": {},
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "rebalance_count": 0,
        "last_rebalance_ms": 0,
        "dd_stop_halted": False,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "crowding_snapshot": {},
    }


def run_crowding_fade_paper_tick(
    client: httpx.Client | None,
    *,
    state_dir: Path,
    cfg: CrowdingFadeConfig | None = None,
    now_ms: int | None = None,
    universe: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run one idempotent Hyperliquid positioning crowding-fade paper tick."""
    eff_cfg = cfg or CrowdingFadeConfig()
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"

    state = read_json_safe(state_path)
    if not isinstance(state, dict) or not state.get("starting_capital_usd"):
        state = _init_state(eff_cfg, ts_ms)
        prev_ms = ts_ms
        dt_hours = 0.0
        is_cold_start = True
    else:
        prev_ms = int(as_float(state.get("last_tick_ms"), float(ts_ms)))
        if ts_ms - prev_ms < eff_cfg.min_tick_interval_ms:
            return {"status": "duplicate_tick_skipped", "state": state}
        dt_hours = max(0.0, min(24.0, (ts_ms - prev_ms) / 3_600_000.0))
        is_cold_start = False

    eff_univ = universe if universe is not None else (fetch_hl_positioning_universe(client) if client is not None else {})
    oi_hist: dict[str, list[list[float]]] = {
        str(k): [[float(pt[0]), float(pt[1]), float(pt[2])] for pt in (v or []) if isinstance(pt, list) and len(pt) >= 3]
        for k, v in (state.get("oi_history_by_coin") or {}).items()
    }
    for coin, ctx in eff_univ.items():
        if ctx.get("day_vol_usd", 0.0) >= eff_cfg.min_day_vol_usd:
            series = oi_hist.setdefault(coin, [])
            series.append([float(ts_ms), round(as_float(ctx.get("oi_usd")), 2), round(as_float(ctx.get("mark_px")), 6)])
            if len(series) > eff_cfg.oi_history_window:
                del series[: -eff_cfg.oi_history_window]

    equity = as_float(state.get("equity_usd"), eff_cfg.starting_capital_usd)
    cum_funding = as_float(state.get("cum_funding_usd"), 0.0)
    cum_price_pnl = as_float(state.get("cum_price_pnl_usd"), 0.0)
    cum_costs = as_float(state.get("cum_costs_usd"), 0.0)
    cum_idle = as_float(state.get("cum_idle_yield_usd"), 0.0)
    rebal_cnt = int(as_float(state.get("rebalance_count"), 0.0))
    last_rebal_ms = int(as_float(state.get("last_rebalance_ms"), 0.0))

    if dt_hours > 0.0 and equity > 0.0:
        prev_gross = sum(abs(as_float(p.get("signed_notional_usd"), as_float(p.get("notional_usd")))) for p in (state.get("positions") or []))
        free_equity = max(0.0, equity - prev_gross / 3.0)
        idle_earn = free_equity * (eff_cfg.tier0_idle_apr_pct / 100.0) * (dt_hours / HOURS_PER_YEAR)
        equity += idle_earn
        cum_idle += idle_earn

    kept_positions: list[dict[str, Any]] = []
    pos_by_coin: dict[str, dict[str, Any]] = {}
    for pos in list(state.get("positions") or []):
        coin = str(pos.get("coin") or "").upper()
        qty = as_float(pos.get("qty"))
        prev_px = as_float(pos.get("mark_px"))
        if not coin or abs(qty) < 1e-12:
            continue
        ctx = eff_univ.get(coin)
        mark_px = as_float(ctx.get("mark_px"), prev_px) if ctx else prev_px
        fund_h = as_float(ctx.get("funding_h")) if ctx else 0.0
        # Without a quote the funding hours stay due and accrue on the next tick that has one.
        funded_ms = as_float(pos.get("last_funding_ms"), float(prev_ms))
        fund_hours = max(0.0, (ts_ms - funded_ms) / 3_600_000.0) if ctx else 0.0
        price_pnl = qty * (mark_px - prev_px) if prev_px > 0.0 else 0.0
        funding_pnl = -qty * mark_px * fund_h * fund_hours
        equity += price_pnl + funding_pnl
        cum_price_pnl += price_pnl
        cum_funding += funding_pnl
        signed_ntl = qty * mark_px
        updated = {
            **pos,
            "coin": coin,
            "side": "long" if qty > 0.0 else "short",
            "mark_px": round(mark_px, 6),
            "notional_usd": round(abs(signed_ntl), 4),
            "signed_notional_usd": round(signed_ntl, 4),
            "net_pnl_usd": round(as_float(pos.get("net_pnl_usd")) + price_pnl + funding_pnl, 4),
            "last_funding_ms": ts_ms if ctx else int(funded_ms),
        }
        kept_positions.append(updated)
        pos_by_coin[coin] = updated

    hwm = max(as_float(state.get("hwm_equity_usd"), eff_cfg.starting_capital_usd), equity)
    dd_pct = max(0.0, (hwm - equity) / max(hwm, 1.0) * 100.0)
    max_dd = max(as_float(state.get("max_drawdown_pct"), 0.0), dd_pct)
    halted = bool(state.get("dd_stop_halted")) or dd_pct >= eff_cfg.max_dd_stop_pct

    cost_rate = (eff_cfg.maker_fee_bps + eff_cfg.slippage_bps) / 1e4
    if halted and kept_positions:
        turnover = sum(as_float(p.get("notional_usd")) for p in kept_positions)
        fee = turnover * cost_rate
        equity -= fee
        cum_costs += fee
        kept_positions = []
        pos_by_coin = {}

    targets, scores, snap_meta = compute_crowding_fade_targets(eff_univ, oi_hist, eff_cfg)
    # A feed outage returns empty data, which must not read as "no targets, sell everything".
    # The rebalance waits for the next tick with data; its clock does not move.
    feed_gap = not eff_univ
    if feed_gap:
        snap_meta = {**snap_meta, "feed_gap": True}
    # A rebalance that may only sell would tilt the book, so the breaker holds the legs as they are.
    entry_halt = fund_entry_halt(state_dir.parent, ts_ms)
    rebal_due = (not halted) and (not entry_halt) and (not feed_gap) and (
        is_cold_start or (ts_ms - last_rebal_ms) >= eff_cfg.rebalance_interval_hours * 3_600_000.0
    )
    if rebal_due and (targets or pos_by_coin):
        next_positions: list[dict[str, Any]] = []
        held_coins = legs_held_by_deadband(
            {c: as_float(p.get("signed_notional_usd")) / max(equity, 1.0) for c, p in pos_by_coin.items()},
            targets,
            deadband=eff_cfg.rebalance_deadband_weight,
            max_net=eff_cfg.max_book_net_weight,
        )
        for coin in sorted(set(pos_by_coin) | set(targets)):
            cur_pos = pos_by_coin.get(coin)
            cur_ntl = as_float(cur_pos.get("signed_notional_usd")) if cur_pos else 0.0
            tgt_w = as_float(targets.get(coin))
            mark_px = as_float((eff_univ.get(coin) or {}).get("mark_px"), as_float((cur_pos or {}).get("mark_px")))
            if mark_px <= 0.0:
                continue
            if coin in held_coins and cur_pos is not None:
                next_positions.append(cur_pos)
                continue
            tgt_ntl = tgt_w * equity
            delta_ntl = tgt_ntl - cur_ntl
            fee = abs(delta_ntl) * cost_rate
            equity -= fee
            cum_costs += fee
            if abs(tgt_ntl) < 10.0:
                continue
            qty = tgt_ntl / mark_px
            next_positions.append(
                {
                    "coin": coin,
                    "side": "long" if qty > 0.0 else "short",
                    "qty": round(qty, 6),
                    "entry_px": round(mark_px, 6),
                    "mark_px": round(mark_px, 6),
                    "notional_usd": round(abs(tgt_ntl), 4),
                    "signed_notional_usd": round(tgt_ntl, 4),
                    "crowding_score": scores.get(coin, 0.0),
                    "net_pnl_usd": round(-fee, 4) if cur_pos is None else round(as_float(cur_pos.get("net_pnl_usd")) - fee, 4),
                    "last_funding_ms": int(as_float((cur_pos or {}).get("last_funding_ms"), float(ts_ms))),
                }
            )
        kept_positions = next_positions
        rebal_cnt += 1
        last_rebal_ms = ts_ms

    # ``net_weight`` above describes the targets; the book itself also holds the legs the deadband left alone.
    snap_meta = {
        **snap_meta,
        "book_net_weight": round(sum(as_float(p.get("signed_notional_usd")) for p in kept_positions) / max(equity, 1.0), 6),
        "book_gross_weight": round(sum(as_float(p.get("notional_usd")) for p in kept_positions) / max(equity, 1.0), 4),
    }
    start_eq = as_float(state.get("starting_capital_usd"), eff_cfg.starting_capital_usd)
    ret_pct = round((equity / max(start_eq, 1.0) - 1.0) * 100.0, 4)
    hwm = max(hwm, equity)
    new_state = {
        "strategy_id": eff_cfg.strategy_id,
        "starting_capital_usd": start_eq,
        "equity_usd": round(equity, 4),
        "hwm_equity_usd": round(hwm, 4),
        "share_price": round(equity / max(start_eq, 1.0), 6),
        "return_pct": ret_pct,
        "max_drawdown_pct": round(max_dd, 4),
        "cash_usd": round(equity, 4),
        "positions": kept_positions,
        "oi_history_by_coin": oi_hist,
        "cum_funding_usd": round(cum_funding, 4),
        "cum_price_pnl_usd": round(cum_price_pnl, 4),
        "cum_costs_usd": round(cum_costs, 4),
        "cum_idle_yield_usd": round(cum_idle, 4),
        "rebalance_count": rebal_cnt,
        "last_rebalance_ms": last_rebal_ms,
        "dd_stop_halted": halted,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "crowding_snapshot": snap_meta,
        **halt_note(state, entry_halt, ts_ms),
    }
    write_json_atomic(state_path, new_state)
    _append_tick(
        ticks_path,
        {
            "tick_ms": ts_ms,
            "equity_usd": round(equity, 4),
            "return_pct": ret_pct,
            "max_drawdown_pct": round(max_dd, 4),
            "open_legs": len(kept_positions),
            "dd_stop_halted": halted,
        },
    )
    return {"status": "ok", "state": new_state}
