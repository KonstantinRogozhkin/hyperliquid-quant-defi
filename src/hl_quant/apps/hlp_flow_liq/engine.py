"""Idempotent paper tick engine for HLP inventory skew & whale liquidation-wall alpha.

Combines three orthogonal Hyperliquid-native microstructure feeds already produced
by the scheduler without adding heavy exchange scraping:
  - H5 HLP inventory skew (`hl_onchain_events/latest_snapshot.json` -> `h5_events`,
    with fallback to `hl_hlp_hedge/snapshot.json` -> `recommended_hedges`).
  - H2 whale liquidation-wall magnet (`h2_events`: numeric `short_0_5_usd - long_0_5_usd`
    scaled by proximity `max(0, 1 - nearest_wall_pct / max_wall_distance_pct)`).
  - H6 book stress & `hlp_mm_pnl.mm_pnl_regime` safety gating (`TOXIC_INFORMED_FLOW`
    stands down to flat; `CRASH_BOOK_STRESS` coins are dampened).
"""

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

from hl_quant.apps.entry_halt import halt_note
from hl_quant.apps.hlp_flow_liq.config import HL_INFO_URL, HlpFlowLiqConfig
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.execution.fund_halt import fund_entry_halt

HOURS_PER_YEAR = 8760.0


def _utc_label(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _extract_ts_ms(doc: dict[str, Any] | None) -> int | None:
    if not isinstance(doc, dict):
        return None
    for key in ("observed_at_ms", "ts_ms", "snapshot_ts_ms"):
        val = opt_finite_float(doc.get(key))
        if val is not None and val > 0.0:
            return int(val)
    raw_iso = doc.get("observed_at_utc") or doc.get("generated_at_utc") or doc.get("ts_utc")
    if isinstance(raw_iso, str) and raw_iso.strip():
        try:
            txt = raw_iso.strip().replace("Z", "+00:00").replace(" UTC", "+00:00")
            dt = datetime.fromisoformat(txt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000.0)
        except ValueError:
            return None
    return None


def _is_fresh(doc: dict[str, Any] | None, max_age_ms: int, now_ms: int) -> bool:
    if not isinstance(doc, dict):
        return False
    ts = _extract_ts_ms(doc)
    if ts is None:
        return True
    return (now_ms - ts) <= max_age_ms


def fetch_hl_perp_universe(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
) -> dict[str, dict[str, float]]:
    """Fetch live Hyperliquid native perp mark prices, funding, OI, and 24h volume."""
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
            fund_h = as_float(x.get("funding"))
            vol = as_float(x.get("dayNtlVlm"))
            oi_usd = as_float(x.get("openInterest")) * mark
            out[coin] = {
                "mark_px": mark,
                "funding_apr_pct": fund_h * HOURS_PER_YEAR * 100.0,
                "day_vol_usd": vol,
                "oi_usd": oi_usd,
            }
    except Exception as exc:
        note_degraded(__name__, "fetch_hl_perp_universe", exc)
    return out


def _cap_side_weights(
    raw_by_coin: dict[str, float],
    side_target: float,
    cap: float,
) -> dict[str, float]:
    """Allocate `side_target` proportionally to `raw_by_coin`, enforcing `<= cap` per coin."""
    weights: dict[str, float] = {}
    remaining = {c: max(0.0, v) for c, v in raw_by_coin.items() if v > 0.0}
    rem_budget = side_target
    while remaining and rem_budget > 1e-12:
        denom = sum(remaining.values())
        if denom <= 1e-12:
            break
        capped_any = False
        for c in list(remaining):
            alloc = rem_budget * (remaining[c] / denom)
            if alloc >= cap:
                weights[c] = cap
                rem_budget -= cap
                del remaining[c]
                capped_any = True
        if not capped_any:
            for c, score in remaining.items():
                weights[c] = rem_budget * (score / denom)
            break
    return weights


def compute_hlp_flow_targets(
    universe: dict[str, dict[str, float]],
    onchain_doc: dict[str, Any] | None,
    hlp_hedge_doc: dict[str, Any] | None,
    cfg: HlpFlowLiqConfig,
    *,
    now_ms: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute exact dollar-neutral weights from HLP inventory skew and whale liq walls."""
    onchain_fresh = _is_fresh(onchain_doc, cfg.max_onchain_age_ms, now_ms)
    hedge_fresh = _is_fresh(hlp_hedge_doc, cfg.max_hlp_hedge_age_ms, now_ms)
    onchain = onchain_doc if (onchain_fresh and isinstance(onchain_doc, dict)) else {}
    hedge = hlp_hedge_doc if (hedge_fresh and isinstance(hlp_hedge_doc, dict)) else {}

    mm_pnl_raw = onchain.get("hlp_mm_pnl")
    mm_pnl: dict[str, Any] = mm_pnl_raw if isinstance(mm_pnl_raw, dict) else {}
    mm_regime = str(mm_pnl.get("mm_pnl_regime") or "CALM").strip().upper()
    meta: dict[str, Any] = {
        "mm_pnl_regime": mm_regime,
        "toxic_flow_standdown": False,
        "onchain_fresh": onchain_fresh,
        "hlp_hedge_fresh": hedge_fresh,
        "h5_signals": 0,
        "h2_signals": 0,
        "h6_stressed_coins": [],
        "active_legs": 0,
        "gross_weight": 0.0,
        "net_weight": 0.0,
    }
    if mm_regime == "TOXIC_INFORMED_FLOW":
        meta["toxic_flow_standdown"] = True
        return {}, meta

    eligible = {
        coin.upper(): ctx
        for coin, ctx in universe.items()
        if as_float(ctx.get("mark_px")) > 0.0
        and as_float(ctx.get("day_vol_usd")) >= cfg.min_day_vol_usd
        and as_float(ctx.get("oi_usd")) >= cfg.min_oi_usd
    }
    if len(eligible) < 2:
        return {}, meta

    # H5: HLP inventory skew (prefer real-time h5_events, fallback to recommended_hedges)
    h5_scores: dict[str, float] = {}
    for ev in onchain.get("h5_events") or []:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip().upper()
        if coin not in eligible:
            continue
        hlp_net = opt_finite_float(ev.get("hlp_net_usd"))
        tvl_share = opt_finite_float(ev.get("hlp_tvl_share_pct"))
        if hlp_net is None or hlp_net == 0.0:
            continue
        # Fade toxic retail flow absorbed by HLP: follow HLP's inventory direction
        mag = abs(tvl_share) / 5.0 if (tvl_share is not None and tvl_share != 0.0) else abs(hlp_net) / max(
            eligible[coin]["oi_usd"], 1.0
        )
        score = math.copysign(min(1.0, mag), hlp_net)
        if abs(score) > abs(h5_scores.get(coin, 0.0)):
            h5_scores[coin] = score

    if not h5_scores:
        for rec in hedge.get("recommended_hedges") or []:
            if not isinstance(rec, dict):
                continue
            coin = str(rec.get("coin") or "").strip().upper()
            if coin not in eligible:
                continue
            hlp_signed = opt_finite_float(rec.get("hlp_signed_notional_usd"))
            delta_pct = opt_finite_float(rec.get("hlp_delta_pct"))
            if hlp_signed is None or hlp_signed == 0.0:
                continue
            mag = abs(delta_pct) / 20.0 if (delta_pct is not None and delta_pct != 0.0) else abs(hlp_signed) / max(
                eligible[coin]["oi_usd"], 1.0
            )
            score = math.copysign(min(1.0, mag), hlp_signed)
            h5_scores[coin] = score

    # H2: whale liquidation-wall magnet (numeric only — never rely on localized RU strings)
    h2_scores: dict[str, float] = {}
    for ev in onchain.get("h2_events") or []:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip().upper()
        if coin not in eligible:
            continue
        long_wall = opt_finite_float(ev.get("long_0_5_usd")) or 0.0
        short_wall = opt_finite_float(ev.get("short_0_5_usd")) or 0.0
        nearest_pct = opt_finite_float(ev.get("nearest_wall_pct"))
        if nearest_pct is None or nearest_pct < 0.0:
            proximity = 0.25
        else:
            proximity = max(0.0, 1.0 - nearest_pct / max(cfg.max_wall_distance_pct, 0.1))
        if proximity <= 0.0:
            continue
        oi_usd = max(eligible[coin]["oi_usd"], 1.0)
        imbalance = (short_wall - long_wall) / oi_usd
        raw = max(-1.0, min(1.0, imbalance * 10.0)) * proximity
        if abs(raw) > abs(h2_scores.get(coin, 0.0)):
            h2_scores[coin] = raw

    # H6: crash book stress dampening
    stressed: set[str] = set()
    for ev in onchain.get("h6_events") or []:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip().upper()
        stress_type = str(ev.get("stress_type") or "").strip().upper()
        if coin and "CRASH" in stress_type:
            stressed.add(coin)

    meta["h5_signals"] = len(h5_scores)
    meta["h2_signals"] = len(h2_scores)
    meta["h6_stressed_coins"] = sorted(stressed)

    combined: dict[str, float] = {}
    for coin in set(h5_scores) | set(h2_scores):
        s = cfg.h5_weight * h5_scores.get(coin, 0.0) + cfg.h2_weight * h2_scores.get(coin, 0.0)
        if coin in stressed:
            s *= cfg.h6_stress_penalty
        if abs(s) >= cfg.min_signal_abs:
            combined[coin] = s

    longs_raw = {c: s for c, s in combined.items() if s > 0.0}
    shorts_raw = {c: -s for c, s in combined.items() if s < 0.0}
    if not longs_raw or not shorts_raw:
        return {}, meta

    max_side_cap = min(cfg.target_gross_leverage / 2.0, min(len(longs_raw), len(shorts_raw)) * cfg.max_single_weight)
    if max_side_cap <= 0.0:
        return {}, meta

    long_w = _cap_side_weights(longs_raw, max_side_cap, cfg.max_single_weight)
    short_w = _cap_side_weights(shorts_raw, max_side_cap, cfg.max_single_weight)
    side_actual = min(sum(long_w.values()), sum(short_w.values()))
    if side_actual <= 1e-6:
        return {}, meta
    long_scale = side_actual / max(sum(long_w.values()), 1e-12)
    short_scale = side_actual / max(sum(short_w.values()), 1e-12)

    balanced: dict[str, float] = {}
    for c, w in long_w.items():
        val = round(w * long_scale, 6)
        if val >= 1e-4:
            balanced[c] = val
    for c, w in short_w.items():
        val = round(-w * short_scale, 6)
        if abs(val) >= 1e-4:
            balanced[c] = val

    meta["active_legs"] = len(balanced)
    meta["gross_weight"] = round(sum(abs(v) for v in balanced.values()), 4)
    meta["net_weight"] = round(sum(balanced.values()), 6)
    return balanced, meta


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


def _init_state(cfg: HlpFlowLiqConfig, ts_ms: int) -> dict[str, Any]:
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
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "rebalance_count": 0,
        "last_rebalance_ms": 0,
        "dd_stop_halted": False,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "signal_snapshot": {},
    }


def run_hlp_flow_liq_paper_tick(
    client: httpx.Client | None,
    *,
    state_dir: Path,
    cfg: HlpFlowLiqConfig | None = None,
    now_ms: int | None = None,
    universe_override: dict[str, dict[str, float]] | None = None,
    onchain_snapshot: dict[str, Any] | None = None,
    hlp_hedge_snapshot: dict[str, Any] | None = None,
    onchain_path: Path | None = None,
    hlp_hedge_path: Path | None = None,
) -> dict[str, Any]:
    """Run one idempotent HLP inventory skew & whale liq-wall paper tick."""
    eff_cfg = cfg or HlpFlowLiqConfig()
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"

    state = read_json_safe(state_path)
    if not isinstance(state, dict) or not state.get("starting_capital_usd"):
        state = _init_state(eff_cfg, ts_ms)
        prev_ms = ts_ms
        dt_hours = 0.0
    else:
        prev_ms = int(as_float(state.get("last_tick_ms"), float(ts_ms)))
        if ts_ms - prev_ms < eff_cfg.min_tick_interval_ms:
            return {"status": "duplicate_tick_skipped", "state": state}
        dt_hours = max(0.0, min(24.0, (ts_ms - prev_ms) / 3_600_000.0))

    universe = (
        universe_override
        if universe_override is not None
        else (fetch_hl_perp_universe(client) if client is not None else {})
    )
    eff_onchain = (
        onchain_snapshot
        if onchain_snapshot is not None
        else (read_json_safe(onchain_path) if onchain_path is not None else None)
    )
    eff_hedge = (
        hlp_hedge_snapshot
        if hlp_hedge_snapshot is not None
        else (read_json_safe(hlp_hedge_path) if hlp_hedge_path is not None else None)
    )

    equity = as_float(state.get("equity_usd"), eff_cfg.starting_capital_usd)
    cum_funding = as_float(state.get("cum_funding_usd"), 0.0)
    cum_price_pnl = as_float(state.get("cum_price_pnl_usd"), 0.0)
    cum_costs = as_float(state.get("cum_costs_usd"), 0.0)
    cum_idle = as_float(state.get("cum_idle_yield_usd"), 0.0)
    rebal_cnt = int(as_float(state.get("rebalance_count"), 0.0))
    last_rebal_ms = int(as_float(state.get("last_rebalance_ms"), 0.0))

    # 1. Idle Tier-0 yield on free equity (minus estimated locked margin)
    if dt_hours > 0.0 and equity > 0.0:
        prev_gross = sum(
            abs(as_float(p.get("signed_notional_usd"), as_float(p.get("notional_usd"))))
            for p in (state.get("positions") or [])
        )
        locked_margin = prev_gross / max(eff_cfg.target_gross_leverage, 1.0)
        free_equity = max(0.0, equity - locked_margin)
        idle_earn = free_equity * (eff_cfg.tier0_idle_apr_pct / 100.0) * (dt_hours / HOURS_PER_YEAR)
        equity += idle_earn
        cum_idle += idle_earn

    # 2. Mark-to-market open positions & accrue hourly funding
    positions_map: dict[str, dict[str, Any]] = {}
    for pos in list(state.get("positions") or []):
        coin = str(pos.get("coin") or "").strip().upper()
        if not coin:
            continue
        qty = as_float(pos.get("qty"))
        prev_px = as_float(pos.get("mark_px"))
        ctx = universe.get(coin)
        mark_px = as_float(ctx.get("mark_px"), prev_px) if ctx else prev_px
        fund_apr = as_float(ctx.get("funding_apr_pct"), 0.0) if ctx else 0.0
        # Without a quote the funding hours stay due and accrue on the next tick that has one.
        funded_ms = as_float(pos.get("last_funding_ms"), float(prev_ms))
        fund_hours = max(0.0, (ts_ms - funded_ms) / 3_600_000.0) if ctx else 0.0

        price_pnl = qty * (mark_px - prev_px) if (prev_px > 0.0 and mark_px > 0.0) else 0.0
        # Long pays positive funding, short receives positive funding
        funding_pnl = -qty * mark_px * (fund_apr / 100.0) * (fund_hours / HOURS_PER_YEAR)
        equity += price_pnl + funding_pnl
        cum_price_pnl += price_pnl
        cum_funding += funding_pnl

        positions_map[coin] = {
            **pos,
            "coin": coin,
            "qty": round(qty, 8),
            "mark_px": round(mark_px, 6),
            "notional_usd": round(abs(qty * mark_px), 4),
            "signed_notional_usd": round(qty * mark_px, 4),
            "side": "long" if qty > 0.0 else "short",
            "funding_apr_pct": round(fund_apr, 2),
            "net_pnl_usd": round(as_float(pos.get("net_pnl_usd")) + price_pnl + funding_pnl, 4),
            "last_funding_ms": ts_ms if ctx else int(funded_ms),
        }

    hwm = max(as_float(state.get("hwm_equity_usd"), eff_cfg.starting_capital_usd), equity)
    dd_pct = max(0.0, (hwm - equity) / max(hwm, 1.0) * 100.0)
    max_dd = max(as_float(state.get("max_drawdown_pct"), 0.0), dd_pct)
    halted = bool(state.get("dd_stop_halted")) or dd_pct >= eff_cfg.max_dd_stop_pct

    cost_rate = (eff_cfg.maker_fee_bps + eff_cfg.slippage_bps) / 1e4

    # 3. Hard DD stop: flatten all open positions
    if halted and positions_map:
        for pos in positions_map.values():
            fee = abs(as_float(pos.get("signed_notional_usd"))) * cost_rate
            equity -= fee
            cum_costs += fee
        positions_map = {}

    # 4. Rebalance on schedule or immediately when toxic informed flow triggers stand-down
    targets, signal_meta = compute_hlp_flow_targets(universe, eff_onchain, eff_hedge, eff_cfg, now_ms=ts_ms)
    rebal_due = (last_rebal_ms == 0) or ((ts_ms - last_rebal_ms) >= int(eff_cfg.rebalance_interval_hours * 3_600_000))
    force_standdown = bool(signal_meta.get("toxic_flow_standdown")) and bool(positions_map)
    # A stopped on-chain job leaves an outdated snapshot. It must not read as "no targets, sell everything":
    # the book is held until the job is back, unless the HLP hedge fallback still gives targets.
    feed_gap = not targets and not signal_meta["onchain_fresh"]
    if feed_gap:
        signal_meta = {**signal_meta, "feed_gap": True}

    # A rebalance that may only sell would tilt the book, so the breaker holds the legs; the stand-down, which
    # has no targets at all, still closes them.
    entry_halt = fund_entry_halt(state_dir.parent, ts_ms)
    if not halted and not feed_gap and ((rebal_due and not entry_halt) or force_standdown):
        all_coins = set(positions_map) | set(targets)
        traded_any = False
        for coin in sorted(all_coins):
            ctx = universe.get(coin)
            if not ctx or as_float(ctx.get("mark_px")) <= 0.0:
                continue
            mark_px = as_float(ctx["mark_px"])
            cur_pos = positions_map.get(coin)
            cur_qty = as_float(cur_pos.get("qty")) if cur_pos else 0.0
            cur_w = (cur_qty * mark_px) / max(equity, 1.0)
            tgt_w = targets.get(coin, 0.0)
            if abs(tgt_w) < 1e-6:
                if abs(cur_qty) <= 1e-8:
                    continue
            elif abs(tgt_w - cur_w) < eff_cfg.rebalance_deadband_weight:
                continue

            tgt_qty = (tgt_w * equity) / mark_px
            delta_qty = tgt_qty - cur_qty
            fee = abs(delta_qty * mark_px) * cost_rate
            equity -= fee
            cum_costs += fee
            traded_any = True

            if abs(tgt_w) < 1e-6:
                positions_map.pop(coin, None)
            else:
                prev_net = as_float(cur_pos.get("net_pnl_usd")) if cur_pos else 0.0
                positions_map[coin] = {
                    "coin": coin,
                    "qty": round(tgt_qty, 8),
                    "mark_px": round(mark_px, 6),
                    "notional_usd": round(abs(tgt_qty * mark_px), 4),
                    "signed_notional_usd": round(tgt_qty * mark_px, 4),
                    "side": "long" if tgt_qty > 0.0 else "short",
                    "target_weight": round(tgt_w, 6),
                    "funding_apr_pct": round(as_float(ctx.get("funding_apr_pct")), 2),
                    "net_pnl_usd": round(prev_net - fee, 4),
                    "last_funding_ms": int(as_float((cur_pos or {}).get("last_funding_ms"), float(ts_ms))),
                }
        if traded_any:
            rebal_cnt += 1
            last_rebal_ms = ts_ms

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
        "positions": list(positions_map.values()),
        "cum_funding_usd": round(cum_funding, 4),
        "cum_price_pnl_usd": round(cum_price_pnl, 4),
        "cum_costs_usd": round(cum_costs, 4),
        "cum_idle_yield_usd": round(cum_idle, 4),
        "rebalance_count": rebal_cnt,
        "last_rebalance_ms": last_rebal_ms,
        "dd_stop_halted": halted,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "signal_snapshot": signal_meta,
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
            "open_legs": len(positions_map),
            "dd_stop_halted": halted,
        },
    )
    return {"status": "ok", "state": new_state}
