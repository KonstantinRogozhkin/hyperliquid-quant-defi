"""Idempotent paper tick engine for pure cross-venue CEX vs Hyperliquid basis mean-reversion."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timezone
import math
from pathlib import Path
import statistics
from typing import Any

import httpx

from hl_quant import cex_perp_public as cpp
from hl_quant.apps.cex_dex_basis.config import HL_INFO_URL, CexDexBasisConfig
from hl_quant.apps.entry_halt import halt_note
from hl_quant.apps.shadow_ledger import commit_shadow_tick, leg_funding, load_shadow_state, trade_row
from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float
from hl_quant.execution.fund_halt import fund_entry_halt
from hl_quant.portfolio.accounting import cost_from_bps
from hl_quant.storage.paper_ledger import serialized_tick

HOURS_PER_YEAR = 8760.0

_VENUE_FETCHERS: dict[str, Callable[..., dict[str, Any]]] = {
    "binance": cpp.fetch_binance_live_quotes,
    "bybit": cpp.fetch_bybit_live_quotes,
    "okx": cpp.fetch_okx_live_quotes,
    "gate": cpp.fetch_gate_live_quotes,
    "bitget": cpp.fetch_bitget_live_quotes,
    "mexc": cpp.fetch_mexc_live_quotes,
    "kraken_futures": cpp.fetch_kraken_futures_live_quotes,
    "deribit_usdc": cpp.fetch_deribit_usdc_live_quotes,
    "phemex": cpp.fetch_phemex_live_quotes,
}


def _utc_label(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def fetch_hl_perp_quotes(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
) -> dict[str, dict[str, float]]:
    """Fetch native Hyperliquid perp mark prices, funding, OI, and 24h volume."""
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
            oi = as_float(x.get("openInterest")) * mark
            out[coin] = {
                "mark_px": mark,
                "funding_apr_pct": fund_h * HOURS_PER_YEAR * 100.0,
                "day_vol_usd": vol,
                "oi_usd": oi,
            }
    except Exception as exc:
        note_degraded(__name__, "fetch_hl_perp_quotes", exc)
    return out


def fetch_cex_quotes_map(
    client: httpx.Client,
    venues: tuple[str, ...],
    *,
    hl_coins: Iterable[str] = (),
    held_mexc_coins: Iterable[str] = (),
    mexc_cache_path: Path | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Fetch public live quotes from each configured CEX venue, isolating per-venue errors.

    MEXC serves the funding interval one symbol at a time, so it needs to know which coins matter.
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    for venue in venues:
        fetcher = _VENUE_FETCHERS.get(venue)
        if fetcher is None:
            continue
        try:
            raw = (
                fetcher(client, hl_coins=hl_coins or None, held_coins=held_mexc_coins, cache_path=mexc_cache_path)
                if venue == "mexc"
                else fetcher(client)
            )
        except Exception as exc:
            note_degraded(__name__, f"fetch_{venue}", exc)
            continue
        vmap: dict[str, dict[str, float]] = {}
        for sym, q in (raw or {}).items():
            mark = as_float(getattr(q, "mark_px", 0.0))
            if not (math.isfinite(mark) and mark > 0.0):
                continue
            vmap[str(sym).strip().upper()] = {
                "mark_px": mark,
                "funding_apr_pct": as_float(getattr(q, "funding_apr_pct", 0.0)),
                "day_vol_usd": as_float(getattr(q, "day_vol_usd", 0.0)),
                "oi_usd": as_float(getattr(q, "oi_usd", 0.0)),
                # Without the venue's funding interval the APR above assumes 8h: the mark is still good.
                "interval_verified": bool(getattr(q, "interval_verified", True)),
            }
        if vmap:
            out[venue] = vmap
    return out


def _init_state(cfg: CexDexBasisConfig, ts_ms: int) -> dict[str, Any]:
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
        "cum_basis_pnl_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "closed_pairs_count": 0,
        "dd_stop_halted": False,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "pending_signals": {},
        "basis_snapshot": {},
    }


def _pair_row(
    ts_ms: int, action: str, pos: dict[str, Any], hq: dict[str, float] | None, cq: dict[str, float] | None,
    *, fee: float, reason: str, exit_basis_bps: float | None = None,
) -> dict[str, Any]:
    """Journal line of one pair; ``hq`` and ``cq`` are the quotes of its two legs, None for a leg without one."""
    row = trade_row(
        ts_ms, action, str(pos.get("coin") or ""), cost_usd=fee, reason=reason,
        cex_venue=pos.get("cex_venue"), direction=pos.get("direction"), notional_usd=pos.get("notional_usd"),
        hl_px=hq["mark_px"] if hq else None, cex_px=cq["mark_px"] if cq else None,
        entry_hl_px=pos.get("entry_hl_px"), entry_cex_px=pos.get("entry_cex_px"),
        entry_basis_bps=pos.get("entry_basis_bps"), exit_basis_bps=exit_basis_bps, opened_ms=pos.get("opened_ms"),
    )
    if action != "CLOSE":
        return row
    net = as_float(pos.get("net_pnl_usd")) - fee
    row.update(hours_held=pos.get("hours_held"), final_net_pnl_usd=round(net, 4))
    if "cum_funding_usd" in pos and "cum_cost_usd" in pos:
        row["funding_pnl_usd"] = pos["cum_funding_usd"]
        row["round_trip_cost_usd"] = round(pos["cum_cost_usd"] + fee, 4)
        row["price_pnl_usd"] = round(net + row["round_trip_cost_usd"] - pos["cum_funding_usd"], 4)
    return row


@serialized_tick
def run_cex_dex_basis_paper_tick(
    client: httpx.Client | None,
    *,
    state_dir: Path,
    cfg: CexDexBasisConfig | None = None,
    entry_filter: Callable[[dict[str, Any]], bool] | None = None,
    now_ms: int | None = None,
    hl_quotes: dict[str, dict[str, float]] | None = None,
    cex_quotes: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Run one idempotent cross-venue basis dislocation mean-reversion paper tick."""
    eff_cfg = cfg or CexDexBasisConfig()
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    trades: list[dict[str, Any]] = []

    state = load_shadow_state(state_path)
    if state is None:
        state = _init_state(eff_cfg, ts_ms)
        dt_hours = 0.0
    else:
        prev_ms = int(as_float(state.get("last_tick_ms"), float(ts_ms)))
        if ts_ms - prev_ms < eff_cfg.min_tick_interval_ms:
            return {"status": "duplicate_tick_skipped", "state": state}
        dt_hours = max(0.0, min(24.0, (ts_ms - prev_ms) / 3_600_000.0))

    eff_hl = hl_quotes if hl_quotes is not None else (fetch_hl_perp_quotes(client) if client is not None else {})
    eff_cex = (
        cex_quotes
        if cex_quotes is not None
        else (
            fetch_cex_quotes_map(
                client,
                eff_cfg.enabled_venues,
                hl_coins=eff_hl.keys(),
                held_mexc_coins=[
                    str(p.get("coin") or "").upper()
                    for p in (state.get("positions") or [])
                    if str(p.get("cex_venue") or "") == "mexc"
                ],
                mexc_cache_path=state_dir.parent / "mexc_funding_cycle_cache.json",
            )
            if client is not None
            else {}
        )
    )

    equity = as_float(state.get("equity_usd"), eff_cfg.starting_capital_usd)
    cum_basis_pnl = as_float(state.get("cum_basis_pnl_usd"), 0.0)
    cum_funding = as_float(state.get("cum_funding_usd"), 0.0)
    cum_costs = as_float(state.get("cum_costs_usd"), 0.0)
    cum_idle = as_float(state.get("cum_idle_yield_usd"), 0.0)
    closed_cnt = int(as_float(state.get("closed_pairs_count"), 0.0))

    # 1. Idle Tier-0 yield on free unencumbered equity (minus estimated locked margin)
    if dt_hours > 0.0 and equity > 0.0:
        locked_margin = sum(
            as_float(p.get("notional_usd")) * 2.0 / max(eff_cfg.per_leg_leverage, 1.0)
            for p in (state.get("positions") or [])
        )
        free_equity = max(0.0, equity - locked_margin)
        idle_earn = free_equity * (eff_cfg.tier0_idle_apr_pct / 100.0) * (dt_hours / HOURS_PER_YEAR)
        equity += idle_earn
        cum_idle += idle_earn

    # 1b. Cross-sectional USDT/USDC FX basis bias per venue (applied only with >= fx_bias_min_coins liquid pairs)
    venue_fx_bias_bps: dict[str, float] = {}
    if eff_cfg.use_fx_normalized_basis:
        for venue, vmap in eff_cex.items():
            raw_bases: list[float] = []
            for coin, cq in vmap.items():
                hq = eff_hl.get(coin)
                if (
                    hq
                    and hq["oi_usd"] >= eff_cfg.min_hl_oi_usd
                    and cq["day_vol_usd"] >= eff_cfg.min_cex_vol_usd
                    and cq["mark_px"] > 0.0
                ):
                    raw_bases.append((hq["mark_px"] - cq["mark_px"]) / cq["mark_px"] * 1e4)
            venue_fx_bias_bps[venue] = statistics.median(raw_bases) if len(raw_bases) >= eff_cfg.fx_bias_min_coins else 0.0

    # 2. Mark open basis pairs & evaluate convergence / carry-extension / time-stop / stop-loss exits
    kept_positions: list[dict[str, Any]] = []
    for pos in list(state.get("positions") or []):
        coin = str(pos.get("coin") or "").upper()
        venue = str(pos.get("cex_venue") or "")
        direction = str(pos.get("direction") or "short_hl_long_cex")
        ntl = as_float(pos.get("notional_usd"))
        prev_basis = as_float(pos.get("live_basis_bps"))
        entry_basis = as_float(pos.get("entry_basis_bps"))
        opened_ms = int(as_float(pos.get("opened_ms"), float(ts_ms)))
        hours_held = max(0.0, (ts_ms - opened_ms) / 3_600_000.0)
        fx_bias = venue_fx_bias_bps.get(venue, 0.0)

        hq = eff_hl.get(coin)
        cq = (eff_cex.get(venue) or {}).get(coin)
        quotes_fresh = bool(hq and cq and cq["mark_px"] > 0.0)
        if quotes_fresh and hq is not None and cq is not None:
            live_basis = (hq["mark_px"] - cq["mark_px"]) / cq["mark_px"] * 1e4
            live_basis_fx = live_basis - fx_bias
            hl_apr = hq["funding_apr_pct"]
            cex_apr = cq["funding_apr_pct"] if cq.get("interval_verified", True) else as_float(pos.get("cex_apr_pct"))
        else:
            live_basis = prev_basis
            live_basis_fx = as_float(pos.get("live_basis_fx_bps"), live_basis - fx_bias)
            hl_apr = as_float(pos.get("hl_apr_pct"))
            cex_apr = as_float(pos.get("cex_apr_pct"))

        sign = 1.0 if direction == "short_hl_long_cex" else -1.0
        # Short HL / Long CEX profits when HL-CEX raw basis falls (prev_basis - live_basis > 0)
        d_basis_bps = sign * (prev_basis - live_basis)
        basis_pnl = ntl * (d_basis_bps / 1e4)
        fund_apr_diff = sign * (hl_apr - cex_apr)
        # Pause funding accrual when either leg quote is missing/stale to avoid phantom carry.
        funding_pnl = (
            ntl * (fund_apr_diff / 100.0) * (dt_hours / HOURS_PER_YEAR)
            if (quotes_fresh and dt_hours > 0.0)
            else 0.0
        )

        equity += basis_pnl + funding_pnl
        cum_basis_pnl += basis_pnl
        cum_funding += funding_pnl
        net_pnl = as_float(pos.get("net_pnl_usd")) + basis_pnl + funding_pnl

        adverse_widen = sign * (live_basis - entry_basis)
        carry_time_stop = hours_held >= eff_cfg.max_hold_hours or (
            hours_held >= eff_cfg.base_max_hold_hours and fund_apr_diff < eff_cfg.carry_extend_min_apr_pct
        )
        should_close = (
            (abs(live_basis_fx) <= eff_cfg.exit_basis_bps and fund_apr_diff < eff_cfg.carry_extend_min_apr_pct)
            or sign * live_basis_fx <= -eff_cfg.exit_basis_bps
            or carry_time_stop
            or adverse_widen >= eff_cfg.stop_loss_widen_bps
        )
        if should_close:
            exit_fee = cost_from_bps(ntl, eff_cfg.round_trip_cost_bps(venue) / 2.0)
            equity -= exit_fee
            cum_costs += exit_fee
            closed_cnt += 1
            closing = {**pos, "net_pnl_usd": net_pnl, "hours_held": round(hours_held, 2), **leg_funding(pos, funding_pnl)}
            reason = (
                "stop_loss_widen" if adverse_widen >= eff_cfg.stop_loss_widen_bps
                else "basis_reverted" if sign * live_basis_fx <= eff_cfg.exit_basis_bps
                else "max_hold"
            )
            trades.append(
                _pair_row(ts_ms, "CLOSE", closing, hq, cq, fee=exit_fee, reason=reason, exit_basis_bps=round(live_basis, 2))
            )
            continue

        kept_positions.append(
            {
                **pos,
                "coin": coin,
                "cex_venue": venue,
                "direction": direction,
                "live_basis_bps": round(live_basis, 2),
                "live_basis_fx_bps": round(live_basis_fx, 2),
                "hl_apr_pct": round(hl_apr, 2),
                "cex_apr_pct": round(cex_apr, 2),
                "quote_stale": not quotes_fresh,
                "hours_held": round(hours_held, 2),
                "net_pnl_usd": round(net_pnl, 4),
                **leg_funding(pos, funding_pnl),
            }
        )

    hwm = max(as_float(state.get("hwm_equity_usd"), eff_cfg.starting_capital_usd), equity)
    dd_pct = max(0.0, (hwm - equity) / max(hwm, 1.0) * 100.0)
    max_dd = max(as_float(state.get("max_drawdown_pct"), 0.0), dd_pct)
    halted = bool(state.get("dd_stop_halted")) or dd_pct >= eff_cfg.max_dd_stop_pct

    # 3. Hard DD stop: flatten all open basis pairs
    if halted and kept_positions:
        for pos in kept_positions:
            fee = cost_from_bps(
                as_float(pos.get("notional_usd")), eff_cfg.round_trip_cost_bps(str(pos.get("cex_venue") or "")) / 2.0
            )
            equity -= fee
            cum_costs += fee
            closed_cnt += 1
            coin = str(pos.get("coin") or "")
            cq = (eff_cex.get(str(pos.get("cex_venue") or "")) or {}).get(coin)
            trades.append(
                _pair_row(ts_ms, "CLOSE", pos, eff_hl.get(coin), cq, fee=fee, reason="dd_stop", exit_basis_bps=pos.get("live_basis_bps"))
            )
        kept_positions = []

    # 4. Scan new basis dislocations across all venues (FX-normalized basis + consensus + funding + persistence)
    cex_marks_by_coin: dict[str, list[float]] = {}
    for venue, vmap in eff_cex.items():
        fx_scale = 1.0 + venue_fx_bias_bps.get(venue, 0.0) / 1e4
        for coin, cq in vmap.items():
            if cq["mark_px"] > 0.0 and cq["day_vol_usd"] >= eff_cfg.min_cex_vol_usd:
                cex_marks_by_coin.setdefault(coin, []).append(cq["mark_px"] * fx_scale)
    median_cex_by_coin: dict[str, tuple[float, int]] = {
        coin: (statistics.median(marks), len(marks))
        for coin, marks in cex_marks_by_coin.items()
        if len(marks) >= eff_cfg.consensus_min_venues
    }

    raw_pending = state.get("pending_signals")
    prev_pending: dict[str, Any] = raw_pending if isinstance(raw_pending, dict) else {}
    new_pending: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    consensus_rejected = 0
    funding_rejected = 0
    persistence_pending = 0
    cost_rejected = 0
    persist_floor_bps = eff_cfg.entry_basis_bps * eff_cfg.persist_ratio
    held_coins = {str(p.get("coin") or "").upper() for p in kept_positions}
    for venue, vmap in eff_cex.items():
        fx_bias = venue_fx_bias_bps.get(venue, 0.0)
        fx_scale = 1.0 + fx_bias / 1e4
        for coin, cq in vmap.items():
            if coin in held_coins:
                continue
            hq = eff_hl.get(coin)
            if not hq or hq["oi_usd"] < eff_cfg.min_hl_oi_usd or cq["day_vol_usd"] < eff_cfg.min_cex_vol_usd:
                continue
            if cq["mark_px"] <= 0.0:
                continue
            raw_basis_bps = (hq["mark_px"] - cq["mark_px"]) / cq["mark_px"] * 1e4
            basis_bps = raw_basis_bps - fx_bias
            if abs(basis_bps) < persist_floor_bps or abs(basis_bps) > eff_cfg.max_entry_basis_bps:
                continue
            direction = "short_hl_long_cex" if basis_bps > 0.0 else "long_hl_short_cex"
            consensus_basis_bps: float | None = None
            consensus_venues = 1
            if eff_cfg.require_multi_venue_consensus:
                if coin not in median_cex_by_coin:
                    # One venue is no consensus: its price may simply be wrong (or the other feeds are down).
                    consensus_rejected += 1
                    continue
                median_px, n_venues = median_cex_by_coin[coin]
                consensus_venues = n_venues
                adj_cex_px = cq["mark_px"] * fx_scale
                venue_dev_bps = abs(adj_cex_px - median_px) / median_px * 1e4
                consensus_basis_bps = (hq["mark_px"] - median_px) / median_px * 1e4
                if (
                    venue_dev_bps > eff_cfg.max_venue_vs_median_bps
                    or abs(consensus_basis_bps) < eff_cfg.min_consensus_basis_bps
                    or basis_bps * consensus_basis_bps <= 0.0
                ):
                    consensus_rejected += 1
                    continue
            pkey = f"{venue}:{coin}"
            prev_info = prev_pending.get(pkey)
            if isinstance(prev_info, dict) and prev_info.get("direction") == direction:
                streak = int(as_float(prev_info.get("streak"), 0.0)) + 1
            else:
                streak = 1
            new_pending[pkey] = {"direction": direction, "streak": streak}
            if abs(basis_bps) < eff_cfg.entry_basis_bps:
                continue
            if not cq.get("interval_verified", True):
                funding_rejected += 1
                continue
            sign = 1.0 if direction == "short_hl_long_cex" else -1.0
            aligned_funding_apr = sign * (hq["funding_apr_pct"] - cq["funding_apr_pct"])
            if aligned_funding_apr < eff_cfg.min_aligned_funding_apr_pct:
                funding_rejected += 1
                continue
            raw_boost_bps = (aligned_funding_apr / 100.0) * (eff_cfg.funding_alignment_horizon_hours / HOURS_PER_YEAR) * 1e4
            funding_boost_bps = max(-eff_cfg.max_funding_boost_bps, min(eff_cfg.max_funding_boost_bps, raw_boost_bps))
            effective_score_bps = abs(basis_bps) + funding_boost_bps
            if effective_score_bps < eff_cfg.entry_basis_bps:
                funding_rejected += 1
                continue
            # The pair closes near exit_basis_bps: what is left has to pay for both legs, in and out.
            if effective_score_bps - eff_cfg.exit_basis_bps <= eff_cfg.round_trip_cost_bps(venue):
                cost_rejected += 1
                continue
            if eff_cfg.min_persist_ticks > 1 and streak < eff_cfg.min_persist_ticks:
                persistence_pending += 1
                continue
            candidates.append(
                {
                    "coin": coin,
                    "cex_venue": venue,
                    "direction": direction,
                    "basis_bps": basis_bps,
                    "raw_basis_bps": raw_basis_bps,
                    "effective_score_bps": effective_score_bps,
                    "aligned_funding_apr_pct": aligned_funding_apr,
                    "funding_boost_bps": funding_boost_bps,
                    "consensus_basis_bps": consensus_basis_bps,
                    "consensus_venues": consensus_venues,
                    "hl_apr_pct": hq["funding_apr_pct"],
                    "cex_apr_pct": cq["funding_apr_pct"],
                    "hl_oi_usd": hq["oi_usd"],
                }
            )
    candidates.sort(key=lambda c: (-c["effective_score_bps"], -abs(c["basis_bps"]), -c["hl_oi_usd"]))

    max_per_venue_slots = max(1, int(math.ceil(eff_cfg.max_slots * eff_cfg.max_single_cex_venue_share)))
    entry_halt = fund_entry_halt(state_dir.parent, ts_ms)
    if not halted and not entry_halt:
        venue_counts: dict[str, int] = {}
        for p in kept_positions:
            v = str(p.get("cex_venue") or "")
            venue_counts[v] = venue_counts.get(v, 0) + 1
        used_margin = sum(as_float(p.get("notional_usd")) * 2.0 / eff_cfg.per_leg_leverage for p in kept_positions)
        req_slot_margin = eff_cfg.slot_notional_usd * 2.0 / eff_cfg.per_leg_leverage
        for cand in candidates:
            if len(kept_positions) >= eff_cfg.max_slots:
                break
            if cand["coin"] in held_coins:
                continue
            if venue_counts.get(cand["cex_venue"], 0) >= max_per_venue_slots:
                continue
            if used_margin + req_slot_margin > equity * 0.85:
                break
            if entry_filter is not None and not entry_filter(cand):
                continue
            entry_fee = cost_from_bps(
                eff_cfg.slot_notional_usd, eff_cfg.round_trip_cost_bps(cand["cex_venue"]) / 2.0
            )
            equity -= entry_fee
            cum_costs += entry_fee
            hq, cq = eff_hl.get(cand["coin"]), (eff_cex.get(cand["cex_venue"]) or {}).get(cand["coin"])
            kept_positions.append(
                {
                    "coin": cand["coin"],
                    "cex_venue": cand["cex_venue"],
                    "entry_hl_px": hq["mark_px"] if hq else None,
                    "entry_cex_px": cq["mark_px"] if cq else None,
                    "direction": cand["direction"],
                    "entry_basis_bps": round(cand["raw_basis_bps"], 2),
                    "live_basis_bps": round(cand["raw_basis_bps"], 2),
                    "live_basis_fx_bps": round(cand["basis_bps"], 2),
                    "hl_apr_pct": round(cand["hl_apr_pct"], 2),
                    "cex_apr_pct": round(cand["cex_apr_pct"], 2),
                    "aligned_funding_apr_pct": round(cand["aligned_funding_apr_pct"], 2),
                    "funding_boost_bps": round(cand["funding_boost_bps"], 2),
                    "consensus_basis_bps": round(cand["consensus_basis_bps"], 2) if cand["consensus_basis_bps"] is not None else None,
                    "consensus_venues": int(cand["consensus_venues"]),
                    "notional_usd": eff_cfg.slot_notional_usd,
                    "hours_held": 0.0,
                    "opened_ms": ts_ms,
                    "net_pnl_usd": round(-entry_fee, 4),
                    "cum_funding_usd": 0.0,
                    "cum_cost_usd": round(entry_fee, 4),
                }
            )
            trades.append(_pair_row(ts_ms, "OPEN", kept_positions[-1], hq, cq, fee=entry_fee, reason="basis_entry"))
            held_coins.add(cand["coin"])
            venue_counts[cand["cex_venue"]] = venue_counts.get(cand["cex_venue"], 0) + 1
            used_margin += req_slot_margin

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
        "cum_basis_pnl_usd": round(cum_basis_pnl, 4),
        "cum_funding_usd": round(cum_funding, 4),
        "cum_costs_usd": round(cum_costs, 4),
        "cum_idle_yield_usd": round(cum_idle, 4),
        "closed_pairs_count": closed_cnt,
        "dd_stop_halted": halted,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "pending_signals": new_pending,
        "basis_snapshot": {
            "venues_active": len(eff_cex),
            "hl_symbols": len(eff_hl),
            "candidates_found": len(candidates),
            "consensus_rejected": consensus_rejected,
            "funding_rejected": funding_rejected,
            "persistence_pending": persistence_pending,
            "cost_rejected": cost_rejected,
            "fx_bias_bps_by_venue": {v: round(b, 2) for v, b in sorted(venue_fx_bias_bps.items())},
            "top_basis_bps": round(abs(candidates[0]["basis_bps"]), 2) if candidates else 0.0,
            "top_score_bps": round(candidates[0]["effective_score_bps"], 2) if candidates else 0.0,
        },
        **halt_note(state, entry_halt, ts_ms),
    }
    commit_shadow_tick(
        state_dir,
        new_state,
        trades=trades,
        tick={
            "tick_ms": ts_ms,
            "equity_usd": round(equity, 4),
            "return_pct": ret_pct,
            "max_drawdown_pct": round(max_dd, 4),
            "open_pairs": len(kept_positions),
            "dd_stop_halted": halted,
        },
    )
    return {"status": "ok", "state": new_state}
