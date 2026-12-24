"""Idempotent paper tick engine for HIP-3 equity/RWA sector-neutral relative-value dispersion."""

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
from hl_quant.apps.hip3_equity_rv.config import DEFAULT_CLUSTERS, HL_INFO_URL, Hip3EquityRvConfig
from hl_quant.common.deadband import legs_held_by_deadband
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.data.uw_feed import check_earnings_blackout, load_uw_snapshot
from hl_quant.execution.fund_halt import fund_entry_halt

HOURS_PER_YEAR = 8760.0
MIN_CLOSES = 25  # a 24h return needs 25 hourly closes


def _base_symbol(sym: str) -> str:
    return str(sym or "").split(":", 1)[-1].strip().upper()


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


def fetch_hip3_xyz_market_ctx(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
) -> dict[str, dict[str, float]]:
    """Fetch live HIP-3 ``xyz`` market contexts from Hyperliquid Info API."""
    out: dict[str, dict[str, float]] = {}
    try:
        resp = client.post(info_url, json={"type": "metaAndAssetCtxs", "dex": "xyz"})
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2:
            return out
        meta, ctxs = payload[0], payload[1]
        for u, x in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
            if not isinstance(u, dict) or not isinstance(x, dict) or u.get("isDelisted"):
                continue
            sym = str(u.get("name") or "").strip()
            mark = as_float(x.get("markPx"))
            if not sym or mark <= 0.0:
                continue
            ora = as_float(x.get("oraclePx"), mark)
            fund_h = as_float(x.get("funding"))
            vol = as_float(x.get("dayNtlVlm"))
            oi = as_float(x.get("openInterest")) * mark
            out[sym] = {
                "mark_px": mark,
                "oracle_px": ora if ora > 0.0 else mark,
                "funding_h": fund_h,
                "funding_apr_pct": fund_h * HOURS_PER_YEAR * 100.0,
                "day_vol_usd": vol,
                "oi_usd": oi,
            }
    except Exception as exc:
        note_degraded(__name__, "fetch_hip3_xyz_market_ctx", exc)
    return out


def fetch_hip3_hourly_closes(
    client: httpx.Client,
    full_symbol: str,
    *,
    now_ms: int,
    lookback_hours: int = 80,
    info_url: str = HL_INFO_URL,
) -> list[float]:
    """Fetch hourly closes for a HIP-3 ``xyz:*`` ticker via ``candleSnapshot``."""
    start_ms = now_ms - max(30, lookback_hours) * 3_600_000
    try:
        resp = client.post(
            info_url,
            json={
                "type": "candleSnapshot",
                "req": {
                    "coin": full_symbol,
                    "interval": "1h",
                    "startTime": start_ms,
                    "endTime": now_ms,
                },
            },
        )
        resp.raise_for_status()
        bars = resp.json()
        if not isinstance(bars, list):
            return []
        closes: list[float] = []
        for b in bars:
            if isinstance(b, dict):
                c = as_float(b.get("c"))
                if c > 0.0:
                    closes.append(c)
        return closes
    except Exception as exc:
        note_degraded(__name__, f"fetch_hip3_hourly_closes:{full_symbol}", exc)
        return []


def compute_sector_neutral_targets(
    market_ctx: dict[str, dict[str, float]],
    closes_by_sym: dict[str, list[float]],
    cfg: Hip3EquityRvConfig,
    *,
    clusters: dict[str, tuple[str, ...]] | None = None,
    blackout_symbols: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute dollar- and cluster-neutral target weights from MR + funding dispersion."""
    eff_clusters = clusters or DEFAULT_CLUSTERS
    raw_by_cluster: dict[str, dict[str, float]] = {}
    cluster_meta: dict[str, Any] = {}
    symbol_cluster: dict[str, str] = {}

    for cname, syms in eff_clusters.items():
        ret6: dict[str, float] = {}
        ret24: dict[str, float] = {}
        basis_bps: dict[str, float] = {}
        fund: dict[str, float] = {}
        vol_h: dict[str, float] = {}
        for sym in syms:
            if blackout_symbols and sym in blackout_symbols:
                continue
            ctx = market_ctx.get(sym)
            closes = closes_by_sym.get(sym) or []
            if not ctx:
                continue
            mark = as_float(ctx.get("mark_px"))
            if mark <= 0.0 or as_float(ctx.get("day_vol_usd")) < cfg.min_day_vol_usd:
                continue
            if len(closes) < MIN_CLOSES or closes[-1] <= 0.0 or closes[-25] <= 0.0:
                continue
            r24 = (closes[-1] / closes[-25]) - 1.0
            h_rets = [
                (closes[i] / closes[i - 1]) - 1.0
                for i in range(max(1, len(closes) - 24), len(closes))
                if closes[i - 1] > 0.0
            ]
            # Earnings/gap-shock guard: skip extreme single-bar or 24h drift names
            if abs(r24) * 100.0 >= cfg.earnings_max_24h_ret_pct or (
                h_rets and max(abs(r) for r in h_rets) * 100.0 >= cfg.earnings_max_1h_ret_pct
            ):
                continue
            ora = as_float(ctx.get("oracle_px"), mark)
            ret6[sym] = (closes[-1] / closes[-7]) - 1.0 if len(closes) >= 7 and closes[-7] > 0.0 else r24
            ret24[sym] = r24
            basis_bps[sym] = ((mark - ora) / max(ora, 1e-12)) * 1e4 if ora > 0.0 else 0.0
            fund[sym] = as_float(ctx.get("funding_apr_pct"))
            mean_h = sum(h_rets) / max(1, len(h_rets))
            vol_h[sym] = max(0.002, math.sqrt(sum((r - mean_h) ** 2 for r in h_rets) / max(1, len(h_rets))))
            symbol_cluster[sym] = cname

        if len(ret24) < cfg.min_cluster_active_symbols:
            cluster_meta[cname] = {"active": False, "symbols": len(ret24)}
            continue

        z6 = _zscore_clip(ret6)
        z24 = _zscore_clip(ret24)
        zb = _zscore_clip(basis_bps)
        zf = _zscore_clip(fund)
        scores = {s: (-0.25 * z6[s] - 0.25 * z24[s] - 0.25 * zb[s] - 0.25 * zf[s]) / vol_h[s] for s in ret24}
        mean_s = sum(scores.values()) / len(scores)
        demeaned = {s: v - mean_s for s, v in scores.items()}
        abs_sum = sum(abs(v) for v in demeaned.values())
        if abs_sum < 1e-12:
            cluster_meta[cname] = {"active": False, "symbols": len(ret24)}
            continue
        raw_by_cluster[cname] = {s: v / abs_sum for s, v in demeaned.items()}
        cluster_meta[cname] = {"active": True, "symbols": len(ret24)}

    if not raw_by_cluster:
        return {}, {
            "clusters": cluster_meta,
            "active_clusters": 0,
            "symbol_cluster": symbol_cluster,
            "uw_earnings_blackouts": sorted(blackout_symbols or ()),
        }

    n_clusters = len(raw_by_cluster)
    scale = cfg.target_gross_leverage / n_clusters
    combined: dict[str, float] = {}
    for cname, cweights in raw_by_cluster.items():
        legs = {s: max(-cfg.max_single_weight, min(cfg.max_single_weight, w * scale)) for s, w in cweights.items()}
        # Clipping breaks the cluster's dollar neutrality: shrink its heavier side to the lighter one.
        longs = sum(v for v in legs.values() if v > 0.0)
        shorts = -sum(v for v in legs.values() if v < 0.0)
        side = min(longs, shorts)
        legs = {s: v * side / (longs if v > 0.0 else shorts) if v != 0.0 else 0.0 for s, v in legs.items()}
        cluster_meta[cname]["net_weight"] = round(sum(legs.values()), 6)
        # A symbol may sit in two clusters (XYZ100): its weights add up, one must not replace the other.
        for sym, w in legs.items():
            combined[sym] = combined.get(sym, 0.0) + w

    # Neutral clusters sum to a neutral book; one common factor sets the gross and keeps both.
    gross = sum(abs(v) for v in combined.values())
    if gross > 1e-12:
        factor = min(cfg.target_gross_leverage / gross, cfg.max_single_weight / max(abs(v) for v in combined.values()))
        combined = {k: round(v * factor, 6) for k, v in combined.items() if abs(v * factor) >= 1e-4}

    return combined, {
        "clusters": cluster_meta,
        "active_clusters": n_clusters,
        "symbol_cluster": symbol_cluster,
        "gross_weight": round(sum(abs(v) for v in combined.values()), 4),
        "net_weight": round(sum(combined.values()), 6),
        "uw_earnings_blackouts": sorted(blackout_symbols or ()),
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


def _init_state(cfg: Hip3EquityRvConfig, ts_ms: int) -> dict[str, Any]:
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
        "uw_earnings_blackouts": [],
    }


def run_hip3_equity_rv_paper_tick(
    client: httpx.Client | None,
    *,
    state_dir: Path,
    cfg: Hip3EquityRvConfig | None = None,
    now_ms: int | None = None,
    market_ctx: dict[str, dict[str, float]] | None = None,
    closes_by_sym: dict[str, list[float]] | None = None,
    uw_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one idempotent paper tick for the HIP-3 equity/RWA sector-neutral RV sleeve."""
    eff_cfg = cfg or Hip3EquityRvConfig()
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

    if market_ctx is not None:
        eff_ctx = market_ctx
    elif client is not None:
        eff_ctx = fetch_hip3_xyz_market_ctx(client)
    else:
        eff_ctx = {}

    all_syms = sorted({s for syms in DEFAULT_CLUSTERS.values() for s in syms})
    if closes_by_sym is not None:
        eff_closes = closes_by_sym
    elif client is not None:
        eff_closes = {
            s: fetch_hip3_hourly_closes(client, s, now_ms=ts_ms)
            for s in all_syms
            if s in eff_ctx and as_float(eff_ctx[s].get("day_vol_usd")) >= eff_cfg.min_day_vol_usd
        }
    else:
        eff_closes = {}

    equity = as_float(state.get("equity_usd"), eff_cfg.starting_capital_usd)
    cum_funding = as_float(state.get("cum_funding_usd"), 0.0)
    cum_price_pnl = as_float(state.get("cum_price_pnl_usd"), 0.0)
    cum_costs = as_float(state.get("cum_costs_usd"), 0.0)
    cum_idle = as_float(state.get("cum_idle_yield_usd"), 0.0)
    rebal_cnt = int(as_float(state.get("rebalance_count"), 0.0))
    last_rebal_ms = int(as_float(state.get("last_rebalance_ms"), 0.0))

    # 1. Idle Tier-0 yield accrual on free equity (minus estimated locked margin)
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

    # 2. Mark open positions & accrue funding
    kept_positions: list[dict[str, Any]] = []
    pos_by_coin: dict[str, dict[str, Any]] = {}
    for pos in list(state.get("positions") or []):
        coin = str(pos.get("coin") or "")
        qty = as_float(pos.get("qty"))
        prev_px = as_float(pos.get("mark_px"))
        if not coin or abs(qty) < 1e-12:
            continue
        ctx = eff_ctx.get(coin)
        mark_px = as_float(ctx.get("mark_px"), prev_px) if ctx else prev_px
        fund_h = as_float(ctx.get("funding_h")) if ctx else 0.0
        # Without a quote the funding hours stay due and accrue on the next tick that has one.
        funded_ms = as_float(pos.get("last_funding_ms"), float(prev_ms))
        fund_hours = max(0.0, (ts_ms - funded_ms) / 3_600_000.0) if ctx else 0.0
        fund_apr = as_float(ctx.get("funding_apr_pct")) if ctx else 0.0

        price_pnl = qty * (mark_px - prev_px) if prev_px > 0.0 else 0.0
        # Long pays positive funding; short receives positive funding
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
            "funding_apr_pct": round(fund_apr, 2),
            "last_funding_ms": ts_ms if ctx else int(funded_ms),
        }
        kept_positions.append(updated)
        pos_by_coin[coin] = updated

    hwm = max(as_float(state.get("hwm_equity_usd"), eff_cfg.starting_capital_usd), equity)
    dd_pct = max(0.0, (hwm - equity) / max(hwm, 1.0) * 100.0)
    max_dd = max(as_float(state.get("max_drawdown_pct"), 0.0), dd_pct)
    halted = bool(state.get("dd_stop_halted")) or dd_pct >= eff_cfg.max_dd_stop_pct

    # 3. Hard DD stop: flatten immediately
    if halted and kept_positions:
        fee = sum(as_float(p.get("notional_usd")) * eff_cfg.cost_rate(str(p.get("coin") or "")) for p in kept_positions)
        equity -= fee
        cum_costs += fee
        kept_positions = []
        pos_by_coin = {}

    # 4. Resolve proactive UW earnings blackout and rebalance when due
    eff_uw: dict[str, Any] | None = (
        uw_snapshot
        if uw_snapshot is not None
        else (load_uw_snapshot(state_dir.parent, now_ms=ts_ms) if eff_cfg.enable_uw_earnings_blackout else None)
    )
    blackout_syms: set[str] = set()
    if eff_cfg.enable_uw_earnings_blackout and isinstance(eff_uw, dict):
        for sym in sorted(set(all_syms) | set(pos_by_coin)):
            blocked, _ = check_earnings_blackout(
                eff_uw,
                _base_symbol(sym),
                ts_ms,
                days_before=eff_cfg.uw_earnings_days_before,
                days_after=eff_cfg.uw_earnings_days_after,
            )
            if blocked:
                blackout_syms.add(sym)

    targets, sig_meta = compute_sector_neutral_targets(
        eff_ctx,
        eff_closes,
        eff_cfg,
        blackout_symbols=blackout_syms,
    )
    open_blackout_coins = sorted(c for c in pos_by_coin if c in blackout_syms)
    # A feed outage returns empty or cut-off data, which must not read as "no targets, sell everything".
    # The rebalance waits for the next tick with data; its clock does not move.
    liquid = {s for s in all_syms if s in eff_ctx and as_float(eff_ctx[s].get("day_vol_usd")) >= eff_cfg.min_day_vol_usd}
    no_closes = {s for s in liquid if len(eff_closes.get(s) or []) < MIN_CLOSES}
    feed_gap = not eff_ctx or (bool(liquid) and no_closes == liquid) or bool(no_closes & (set(pos_by_coin) - blackout_syms))
    if feed_gap:
        sig_meta = {**sig_meta, "feed_gap": True}
    # A rebalance that may only sell would tilt the book, so the breaker holds the legs as they are.
    entry_halt = fund_entry_halt(state_dir.parent, ts_ms)
    rebal_due = (not halted) and (not entry_halt) and (not feed_gap) and (
        is_cold_start
        or bool(open_blackout_coins)
        or (ts_ms - last_rebal_ms) >= eff_cfg.rebalance_interval_hours * 3_600_000.0
    )
    if rebal_due and (targets or pos_by_coin):
        sym_cluster = sig_meta.get("symbol_cluster") or {}
        next_positions: list[dict[str, Any]] = []
        all_coins = sorted(set(pos_by_coin) | set(targets))
        held_coins = legs_held_by_deadband(
            {c: as_float(p.get("signed_notional_usd")) / max(equity, 1.0) for c, p in pos_by_coin.items()},
            targets,
            deadband=eff_cfg.rebalance_deadband_weight,
            max_net=eff_cfg.max_book_net_weight,
        ) - blackout_syms
        for coin in all_coins:
            cur_pos = pos_by_coin.get(coin)
            cur_ntl = as_float(cur_pos.get("signed_notional_usd")) if cur_pos else 0.0
            tgt_w = as_float(targets.get(coin))
            mark_px = as_float((eff_ctx.get(coin) or {}).get("mark_px"), as_float((cur_pos or {}).get("mark_px")))
            if mark_px <= 0.0:
                continue
            if coin in held_coins and cur_pos is not None:
                next_positions.append(cur_pos)
                continue
            tgt_ntl = tgt_w * equity
            delta_ntl = tgt_ntl - cur_ntl
            fee = abs(delta_ntl) * eff_cfg.cost_rate(coin)
            equity -= fee
            cum_costs += fee
            if abs(tgt_ntl) < 10.0:
                continue
            qty = tgt_ntl / mark_px
            fund_apr = as_float((eff_ctx.get(coin) or {}).get("funding_apr_pct"))
            next_positions.append(
                {
                    "coin": coin,
                    "cluster": str(sym_cluster.get(coin) or (cur_pos or {}).get("cluster") or ""),
                    "side": "long" if qty > 0.0 else "short",
                    "qty": round(qty, 6),
                    "entry_px": round(mark_px, 6),
                    "mark_px": round(mark_px, 6),
                    "notional_usd": round(abs(tgt_ntl), 4),
                    "signed_notional_usd": round(tgt_ntl, 4),
                    "weight": round(tgt_w, 6),
                    "net_pnl_usd": round(-fee, 4) if cur_pos is None else round(as_float(cur_pos.get("net_pnl_usd")) - fee, 4),
                    "funding_apr_pct": round(fund_apr, 2),
                    "last_funding_ms": int(as_float((cur_pos or {}).get("last_funding_ms"), float(ts_ms))),
                }
            )
        kept_positions = next_positions
        rebal_cnt += 1
        last_rebal_ms = ts_ms
    elif (not halted) and open_blackout_coins:
        remaining: list[dict[str, Any]] = []
        for pos in kept_positions:
            coin = str(pos.get("coin") or "")
            if coin in blackout_syms:
                fee = as_float(pos.get("notional_usd")) * eff_cfg.cost_rate(coin)
                equity -= fee
                cum_costs += fee
                continue
            remaining.append(pos)
        kept_positions = remaining

    # ``net_weight`` above describes the targets; the book itself also holds the legs the deadband left alone.
    sig_meta = {
        **sig_meta,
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
        "cum_funding_usd": round(cum_funding, 4),
        "cum_price_pnl_usd": round(cum_price_pnl, 4),
        "cum_costs_usd": round(cum_costs, 4),
        "cum_idle_yield_usd": round(cum_idle, 4),
        "rebalance_count": rebal_cnt,
        "last_rebalance_ms": last_rebal_ms,
        "dd_stop_halted": halted,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "signal_snapshot": sig_meta,
        "uw_earnings_blackouts": sorted(blackout_syms),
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
