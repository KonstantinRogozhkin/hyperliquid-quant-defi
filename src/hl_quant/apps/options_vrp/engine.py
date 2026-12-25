"""Idempotent paper tick engine for delta-hedged short-dated options VRP (Xanthas model)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import httpx

from hl_quant.apps.entry_halt import halt_note
from hl_quant.apps.options_vrp.config import OptionsVrpConfig
from hl_quant.apps.options_vrp.pricing import (
    HOURS_PER_YEAR,
    OptionQuote,
    bs_price_and_delta,
    compute_realized_vol_pct,
    fetch_deribit_option_chain,
    fetch_hl_hourly_closes,
)
from hl_quant.apps.shadow_ledger import commit_shadow_tick, load_shadow_state, read_history, trade_row
from hl_quant.common.degradation import note_degraded
from hl_quant.common.num import as_float
from hl_quant.diagnostics.standards import compute_config_hash
from hl_quant.execution.fund_halt import fund_entry_halt
from hl_quant.storage.paper_ledger import serialized_tick


# Source of ``perp_hedges[*].mark_px``: HL spot (see run_options_vrp_paper_tick). Older hedges have no ``px_src``.
HEDGE_PX_SRC = "hl"
# ``config_hash`` of legs and ticks written before the sleeve recorded one (condors of 16x NAV).
LEGACY_CONFIG_HASH = "before_config_hash"


def _utc_label(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _option_fee_usd(cfg: OptionsVrpConfig, qty: float, spot: float, option_px: float) -> float:
    """Deribit trade fee: a share of the underlying, never above ``option_fee_cap_frac`` of the option's price."""
    per_unit = min(spot * (cfg.option_fee_bps / 1e4), max(0.0, option_px) * cfg.option_fee_cap_frac)
    return abs(qty) * per_unit


def _option_row(ts_ms: int, pos: dict[str, Any], *, px: float, fee: float, reason: str, action: str = "CLOSE") -> dict[str, Any]:
    """Journal line of one option leg opened or closed at ``px``."""
    held, entry_px = as_float(pos.get("qty")), as_float(pos.get("entry_price_usd"))
    row = trade_row(
        ts_ms, action, str(pos.get("underlying") or ""), cost_usd=fee, reason=reason,
        instrument_name=pos.get("instrument_name"), structure_id=pos.get("structure_id"), regime=pos.get("regime"),
        qty=held if action == "OPEN" else -held, px=round(px, 4), entry_px=entry_px, entry_iv_pct=pos.get("entry_iv_pct"),
        notional_usd=round(abs(held) * as_float(pos.get("last_spot_px")), 2),
    )
    if action == "CLOSE":
        costs = fee + as_float(pos.get("entry_fee_usd"))  # 0 for a leg opened before the journal existed
        row["price_pnl_usd"], row["round_trip_cost_usd"] = round(held * (px - entry_px), 4), round(costs, 4)
        row["final_net_pnl_usd"] = round(held * (px - entry_px) - costs, 4)
    return row


def _lot_qty(cfg: OptionsVrpConfig, coin: str, qty: float) -> float:
    """``qty`` cut down to whole Deribit lots; 0 when the budget does not buy a single one."""
    lot = dict(cfg.option_lots).get(coin, 0.0)
    return round(math.floor(qty / lot + 1e-9) * lot, 4) if lot > 0.0 else round(qty, 4)


def _delivery_fee_usd(cfg: OptionsVrpConfig, qty: float, spot: float, intrinsic: float, expiry_ms: int) -> float:
    """Deribit fee for an option that expires in the money. Daily expiries, that is any day but Friday, are free."""
    if datetime.fromtimestamp(expiry_ms / 1000.0, tz=timezone.utc).weekday() != 4:
        return 0.0
    return abs(qty) * min(spot * (cfg.option_delivery_fee_bps / 1e4), intrinsic * cfg.option_fee_cap_frac)


def _exit_fill_px(pos: dict[str, Any], q: OptionQuote | None) -> float:
    """Price of closing a leg now: a long is sold at the bid, a short bought back at the ask.

    Without a quote, or without that side of it, the last mark is all there is.
    """
    mark = as_float(pos.get("mark_price_usd"), 0.0)
    if q is None:
        return mark
    side_px = q.bid_price_usd if as_float(pos.get("qty"), 0.0) > 0.0 else q.ask_price_usd
    return side_px or q.mark_price_usd or mark


def _is_tradable(q: OptionQuote, cfg: OptionsVrpConfig) -> bool:
    """Two-sided quote with a spread within ``max_bid_ask_spread_ratio`` of mark; only such legs are opened."""
    bid, ask = q.bid_price_usd or 0.0, q.ask_price_usd or 0.0
    if bid <= 0.0 or ask <= 0.0 or q.mark_price_usd <= 0.0:
        return False
    return (ask - bid) / q.mark_price_usd <= cfg.max_bid_ask_spread_ratio


def _front_expiry_quotes(quotes: list[OptionQuote], cfg: OptionsVrpConfig) -> list[OptionQuote]:
    """Quotes of the single 1-7 DTE expiry this tick trades.

    Daily expiries differ by many vol points (cheap weekends), so the gates must read IV and skew from the
    expiry that is sold, never from a mix. It is the nearest one an Iron Condor (else a straddle) can be built from.
    """
    by_expiry: dict[int, list[OptionQuote]] = {}
    for q in quotes:
        if cfg.min_dte_days <= q.dte_days <= cfg.max_dte_days:
            by_expiry.setdefault(q.expiry_ms, []).append(q)
    chains = [by_expiry[exp_ms] for exp_ms in sorted(by_expiry)]
    for select in (_select_iron_condor, _select_atm_straddle):
        for chain in chains:
            if select(chain, cfg) is not None:
                return chain
    return chains[0] if chains else []


def _select_iron_condor(
    quotes: list[OptionQuote],
    cfg: OptionsVrpConfig,
) -> dict[str, OptionQuote] | None:
    """Pick the best 1-7 DTE winged Iron Condor (~0.22Δ shorts + ~0.05Δ protective wings)."""
    elig = [
        q for q in quotes
        if cfg.min_dte_days <= q.dte_days <= cfg.max_dte_days
        and q.open_interest >= cfg.min_open_interest
        and _is_tradable(q, cfg)
    ]
    if not elig:
        return None
    expiries = sorted({q.expiry_ms for q in elig})
    for exp_ms in expiries:
        chain = [q for q in elig if q.expiry_ms == exp_ms]
        calls = sorted([q for q in chain if q.option_type == "C" and q.delta > 0.0], key=lambda q: abs(q.delta - cfg.short_delta_target))
        puts = sorted([q for q in chain if q.option_type == "P" and q.delta < 0.0], key=lambda q: abs(abs(q.delta) - cfg.short_delta_target))
        if not calls or not puts:
            continue
        short_c, short_p = calls[0], puts[0]
        wing_cs = sorted([q for q in chain if q.option_type == "C" and q.strike > short_c.strike], key=lambda q: abs(q.delta - cfg.wing_delta_target))
        wing_ps = sorted([q for q in chain if q.option_type == "P" and q.strike < short_p.strike], key=lambda q: abs(abs(q.delta) - cfg.wing_delta_target))
        if not wing_cs or not wing_ps:
            continue
        return {"short_c": short_c, "long_c": wing_cs[0], "short_p": short_p, "long_p": wing_ps[0]}
    return None


def _select_atm_straddle(
    quotes: list[OptionQuote],
    cfg: OptionsVrpConfig,
) -> dict[str, OptionQuote] | None:
    """Pick the best 1-7 DTE ATM long straddle (call + put closest to underlying spot)."""
    elig = [
        q
        for q in quotes
        if cfg.min_dte_days <= q.dte_days <= cfg.max_dte_days
        and q.open_interest >= cfg.min_open_interest
        and q.underlying_price > 0.0
        and _is_tradable(q, cfg)
    ]
    if not elig:
        return None
    for exp_ms in sorted({q.expiry_ms for q in elig}):
        chain = [q for q in elig if q.expiry_ms == exp_ms]
        calls_by_k = {q.strike: q for q in chain if q.option_type == "C"}
        puts_by_k = {q.strike: q for q in chain if q.option_type == "P"}
        common = sorted(set(calls_by_k) & set(puts_by_k), key=lambda k: abs(k - chain[0].underlying_price))
        if common:
            k0 = common[0]
            return {"long_c": calls_by_k[k0], "long_p": puts_by_k[k0]}
        if calls_by_k and puts_by_k:
            best_c = min(calls_by_k.values(), key=lambda q: abs(q.strike - q.underlying_price))
            best_p = min(puts_by_k.values(), key=lambda q: abs(q.strike - q.underlying_price))
            return {"long_c": best_c, "long_p": best_p}
    return None


def _rr25_skew_pct(quotes: list[OptionQuote], cfg: OptionsVrpConfig) -> float | None:
    """Compute front 1-7 DTE 25-delta Risk Reversal (put IV - call IV) in vol pts."""
    elig = [
        q
        for q in quotes
        if cfg.min_dte_days <= q.dte_days <= cfg.max_dte_days and q.open_interest >= cfg.min_open_interest
    ]
    puts = [q for q in elig if q.option_type == "P" and q.delta < 0.0]
    calls = [q for q in elig if q.option_type == "C" and q.delta > 0.0]
    if not puts or not calls:
        return None
    p25 = min(puts, key=lambda q: abs(abs(q.delta) - 0.25))
    c25 = min(calls, key=lambda q: abs(q.delta - 0.25))
    return round(p25.mark_iv_pct - c25.mark_iv_pct, 2)


def _select_skew_credit_spread(
    quotes: list[OptionQuote],
    cfg: OptionsVrpConfig,
    *,
    rr25: float,
) -> dict[str, OptionQuote] | None:
    """Pick a 25d/5d Bull Put (rr25 > 0) or Bear Call (rr25 < 0) credit spread."""
    elig = [
        q
        for q in quotes
        if cfg.min_dte_days <= q.dte_days <= cfg.max_dte_days
        and q.open_interest >= cfg.min_open_interest
        and q.underlying_price > 0.0
        and _is_tradable(q, cfg)
    ]
    for exp_ms in sorted({q.expiry_ms for q in elig}):
        chain = [q for q in elig if q.expiry_ms == exp_ms]
        if rr25 > 0.0:
            shorts = sorted([q for q in chain if q.option_type == "P" and q.delta < 0.0], key=lambda q: abs(abs(q.delta) - 0.25))
            if not shorts:
                continue
            sp = shorts[0]
            wings = sorted([q for q in chain if q.option_type == "P" and q.strike < sp.strike], key=lambda q: abs(abs(q.delta) - cfg.wing_delta_target))
            if wings:
                return {"short_leg": sp, "long_leg": wings[0]}
        else:
            shorts = sorted([q for q in chain if q.option_type == "C" and q.delta > 0.0], key=lambda q: abs(q.delta - 0.25))
            if not shorts:
                continue
            sc = shorts[0]
            wings = sorted([q for q in chain if q.option_type == "C" and q.strike > sc.strike], key=lambda q: abs(q.delta - cfg.wing_delta_target))
            if wings:
                return {"short_leg": sc, "long_leg": wings[0]}
    return None


def _atm_iv_pct(
    quotes: list[OptionQuote],
    cfg: OptionsVrpConfig,
    *,
    min_dte_days: float | None = None,
    max_dte_days: float | None = None,
) -> float | None:
    lo = cfg.min_dte_days if min_dte_days is None else min_dte_days
    hi = cfg.max_dte_days if max_dte_days is None else max_dte_days
    elig = [q for q in quotes if lo <= q.dte_days <= hi and q.underlying_price > 0]
    if not elig:
        return None
    atm = sorted(elig, key=lambda q: abs(q.strike - q.underlying_price))[:4]
    return round(sum(q.mark_iv_pct for q in atm) / len(atm), 2)


def _select_calendar_spread(
    quotes: list[OptionQuote],
    cfg: OptionsVrpConfig,
) -> dict[str, OptionQuote] | None:
    """Pick a front-short (1-7 DTE) vs back-long (14-35 DTE) ATM calendar spread."""
    fronts = [
        q
        for q in quotes
        if cfg.min_dte_days <= q.dte_days <= cfg.max_dte_days
        and q.open_interest >= cfg.min_open_interest
        and q.underlying_price > 0.0
        and _is_tradable(q, cfg)
    ]
    backs = [
        q
        for q in quotes
        if cfg.calendar_back_min_dte_days <= q.dte_days <= cfg.calendar_back_max_dte_days
        and q.open_interest >= cfg.min_open_interest
        and q.underlying_price > 0.0
        and _is_tradable(q, cfg)
    ]
    if not fronts or not backs:
        return None
    best_pair: dict[str, OptionQuote] | None = None
    best_key: tuple[float, float, int] | None = None
    for fq in fronts:
        matching_backs = [bq for bq in backs if bq.option_type == fq.option_type and bq.expiry_ms > fq.expiry_ms]
        if not matching_backs:
            continue
        bq = min(
            matching_backs,
            key=lambda q: (abs(q.strike - fq.strike), q.expiry_ms),
        )
        front_bid = fq.bid_price_usd or fq.mark_price_usd
        back_ask = bq.ask_price_usd or bq.mark_price_usd
        if back_ask <= front_bid:
            continue
        key = (abs(fq.strike - fq.underlying_price) + abs(bq.strike - fq.strike), fq.dte_days, bq.expiry_ms)
        if best_key is None or key < best_key:
            best_key = key
            best_pair = {"short_front": fq, "long_back": bq}
    return best_pair


def _label_legacy_ticks(path: Path) -> None:
    """Ticks written before the sleeve recorded a ``config_hash`` get the label of that time, once."""
    history = read_history(path)
    if history is not None and "config_hash" not in history.columns:
        tmp = path.with_suffix(".tmp.parquet")
        history.assign(config_hash=LEGACY_CONFIG_HASH).to_parquet(tmp, index=False)
        tmp.replace(path)


def _estimate_locked_margin_usd(
    positions: list[dict[str, Any]],
    hedges: dict[str, dict[str, Any]],
) -> float:
    """Estimate encumbered margin across open option structures and perp hedges."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for pos in positions:
        und = str(pos.get("underlying") or pos.get("coin") or "").upper()
        regime = str(pos.get("regime") or "short_vrp")
        sid = str(pos.get("structure_id") or f"{und}:{regime}")
        groups.setdefault(sid, []).append(pos)

    locked = 0.0
    for legs in groups.values():
        regime = str(legs[0].get("regime") or "short_vrp")
        if regime == "short_vrp":
            call_risk = 0.0
            put_risk = 0.0
            for opt_t in ("C", "P"):
                shorts = [p for p in legs if str(p.get("option_type") or "") == opt_t and as_float(p.get("qty")) < 0.0]
                longs = [p for p in legs if str(p.get("option_type") or "") == opt_t and as_float(p.get("qty")) > 0.0]
                if not shorts:
                    continue
                for sp in shorts:
                    s_qty = abs(as_float(sp.get("qty")))
                    s_k = as_float(sp.get("strike"))
                    if longs:
                        width = max(abs(as_float(lp.get("strike")) - s_k) for lp in longs)
                    else:
                        width = max(1.0, s_k * 0.20)
                    risk = width * s_qty
                    if opt_t == "C":
                        call_risk += risk
                    else:
                        put_risk += risk
            locked += max(call_risk, put_risk)
        elif regime == "skew_harvest":
            shorts = [p for p in legs if as_float(p.get("qty")) < 0.0]
            longs = [p for p in legs if as_float(p.get("qty")) > 0.0]
            for sp in shorts:
                s_qty = abs(as_float(sp.get("qty")))
                s_k = as_float(sp.get("strike"))
                width = max((abs(as_float(lp.get("strike")) - s_k) for lp in longs), default=max(1.0, s_k * 0.20))
                locked += width * s_qty
        elif regime == "calendar_spread":
            # Back long leg debit is already paid from cash; encumber residual risk on short front leg.
            for sp in legs:
                q_leg = as_float(sp.get("qty"))
                if q_leg < 0.0:
                    locked += abs(q_leg) * max(
                        as_float(sp.get("mark_price_usd"), 0.0),
                        as_float(sp.get("entry_price_usd"), 0.0),
                    )
        # long_gamma is fully debit-paid out of cash, so no additional margin is locked.

    for h in hedges.values():
        locked += abs(as_float(h.get("qty")) * as_float(h.get("mark_px"))) / 3.0
    return locked


def _fetch_hl_funding_rates(client: httpx.Client) -> dict[str, float]:
    """Best-effort fetch of Hyperliquid native perp hourly funding rates."""
    from hl_quant.apps.options_vrp.config import HL_INFO_URL

    out: dict[str, float] = {}
    try:
        resp = client.post(HL_INFO_URL, json={"type": "metaAndAssetCtxs"}, timeout=8.0)
        if resp.status_code != 200:
            return out
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2:
            return out
        meta, ctxs = payload[0], payload[1]
        for u, x in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
            if not isinstance(u, dict) or not isinstance(x, dict) or u.get("isDelisted"):
                continue
            coin = str(u.get("name") or "").strip().upper()
            if coin:
                out[coin] = as_float(x.get("funding"), 0.0)
    except Exception as exc:
        note_degraded(__name__, "options_vrp.fetch_funding", exc)
    return out


def _resolve_pos_spot(
    pos: dict[str, Any],
    q: OptionQuote | None,
    spot_by_coin: dict[str, float],
    hedges: dict[str, dict[str, Any]],
) -> float:
    und = str(pos.get("underlying") or "").upper()
    if q is not None and q.underlying_price > 0.0:
        return q.underlying_price
    live = spot_by_coin.get(und, 0.0)
    if live > 0.0:
        return live
    last_s = as_float(pos.get("last_spot_px"), 0.0)
    if last_s > 0.0:
        return last_s
    return as_float((hedges.get(und) or {}).get("mark_px"), 0.0)


def _settle_due_funding(hedge: dict[str, Any], spot: float, ts_ms: int) -> float:
    """Funding of the hours that had no rate, at the last known one, before the hedge changes size or closes.

    Without it these hours would be charged on the new size or, after a close, not at all.
    """
    if "last_funding_rate_h" not in hedge or hedge.get("last_funding_ms") is None:
        return 0.0
    hours = max(0.0, (ts_ms - as_float(hedge["last_funding_ms"], float(ts_ms))) / 3_600_000.0)
    hedge["last_funding_ms"] = ts_ms
    return -as_float(hedge.get("qty"), 0.0) * spot * as_float(hedge["last_funding_rate_h"], 0.0) * hours


def _init_state(cfg: OptionsVrpConfig, ts_ms: int) -> dict[str, Any]:
    cfg_hash = compute_config_hash(cfg)
    return {
        "strategy_id": cfg.strategy_id,
        "config_hash": cfg_hash,
        "track": {"config_hash": cfg_hash, "started_ms": ts_ms, "start_equity_usd": cfg.starting_capital_usd},
        "closed_tracks": [],
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "cash_usd": cfg.starting_capital_usd,
        "positions": [],
        "perp_hedges": {},
        "cum_premium_usd": 0.0,
        "cum_hedge_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "closed_condors_count": 0,
        "dd_stop_halted": False,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "vrp_snapshot": {},
    }


def _advance_track(
    state: dict[str, Any],
    cfg_hash: str,
    positions: list[dict[str, Any]],
    *,
    ts_ms: int,
    equity_before_entries: float,
    equity: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Result since the current rules took over, and the closed results of the rules before them.

    Books of different size must not pass for one track. New rules take over once no leg opened under the old ones is
    left. ``equity_usd``, ``return_pct`` and the DD stop go on from the first day. Readers of ``ticks.parquet`` split
    it by the same ``config_hash``.
    """
    closed = list(state.get("closed_tracks") or [])
    track = state.get("track") or {
        "config_hash": LEGACY_CONFIG_HASH,
        "started_ms": None,
        "start_equity_usd": as_float(state.get("starting_capital_usd"), equity),
    }
    if track["config_hash"] != cfg_hash and all(p["config_hash"] == cfg_hash for p in positions):
        end = round(equity_before_entries, 4)
        closed.append(
            {**track, "ended_ms": ts_ms, "end_equity_usd": end, "return_pct": _return_pct(end, track["start_equity_usd"])}
        )
        track = {"config_hash": cfg_hash, "started_ms": ts_ms, "start_equity_usd": end}
    return {**track, "return_pct": _return_pct(equity, track["start_equity_usd"])}, closed


def _return_pct(equity: float, start: float) -> float:
    return round((equity / max(start, 1.0) - 1.0) * 100.0, 4)


@serialized_tick
def run_options_vrp_paper_tick(
    client: httpx.Client | None,
    *,
    state_dir: Path,
    cfg: OptionsVrpConfig | None = None,
    now_ms: int | None = None,
    chains_by_coin: dict[str, list[OptionQuote]] | None = None,
    closes_by_coin: dict[str, list[float]] | None = None,
    funding_rates_by_coin: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one idempotent delta-hedged short-dated options VRP paper tick."""
    eff_cfg = cfg or OptionsVrpConfig()
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    trades: list[dict[str, Any]] = []

    state = load_shadow_state(state_path)
    if state is None:
        state = _init_state(eff_cfg, ts_ms)
        prev_ms = ts_ms
        dt_hours = 0.0
    else:
        prev_ms = int(as_float(state.get("last_tick_ms"), float(ts_ms)))
        if ts_ms - prev_ms < eff_cfg.min_tick_interval_ms:
            return {"status": "duplicate_tick_skipped", "state": state}
        dt_hours = max(0.0, min(24.0, (ts_ms - prev_ms) / 3_600_000.0))

    # Fetch live or injected chains & closes
    quotes_map: dict[str, list[OptionQuote]] = {}
    quote_by_name: dict[str, OptionQuote] = {}
    spot_by_coin: dict[str, float] = {}
    legacy_spot_by_coin: dict[str, float] = {}
    rv_by_coin: dict[str, float | None] = {}
    for coin in eff_cfg.underlyings:
        u = coin.upper()
        if chains_by_coin is not None:
            q_list = list(chains_by_coin.get(u, ()))
        elif client is not None:
            q_list = fetch_deribit_option_chain(client, u, now_ms=ts_ms)
        else:
            q_list = []
        quotes_map[u] = q_list
        for q in q_list:
            quote_by_name[q.instrument_name] = q
            if q.underlying_price > 0.0:
                legacy_spot_by_coin[u] = q.underlying_price
        if closes_by_coin is not None:
            c_list = list(closes_by_coin.get(u, ()))
        elif client is not None:
            c_list = fetch_hl_hourly_closes(client, u, now_ms=ts_ms)
        else:
            c_list = []
        rv_by_coin[u] = compute_realized_vol_pct(c_list)
        # Expiry settles on spot and the hedges are HL perps, so the HL price comes first. ``underlying_price`` is the
        # forward of that series: far ones carry several percent of basis, only the nearest may stand in for spot.
        nearest = min((q for q in q_list if q.underlying_price > 0.0), key=lambda q: q.expiry_ms, default=None)
        if c_list and c_list[-1] > 0.0:
            spot_by_coin[u] = c_list[-1]
        elif nearest is not None:
            spot_by_coin[u] = nearest.underlying_price

    cash = as_float(state.get("cash_usd"), eff_cfg.starting_capital_usd)
    cum_premium = as_float(state.get("cum_premium_usd"), 0.0)
    cum_hedge_pnl = as_float(state.get("cum_hedge_pnl_usd"), 0.0)
    cum_costs = as_float(state.get("cum_costs_usd"), 0.0)
    cum_idle = as_float(state.get("cum_idle_yield_usd"), 0.0)
    closed_cnt = int(as_float(state.get("closed_condors_count"), 0.0))

    prev_positions: list[dict[str, Any]] = list(state.get("positions") or [])
    prev_hash = str(state.get("config_hash") or LEGACY_CONFIG_HASH)
    for pos in prev_positions:
        pos.setdefault("config_hash", prev_hash)
    hedges: dict[str, dict[str, Any]] = dict(state.get("perp_hedges") or {})
    if funding_rates_by_coin is not None:
        eff_funding = {str(k).upper(): as_float(v, 0.0) for k, v in funding_rates_by_coin.items()}
    elif client is not None and hedges:
        eff_funding = _fetch_hl_funding_rates(client)
    else:
        eff_funding = {}

    # 1. Idle Tier-0 yield accrual only on free unencumbered cash (never on short-option premium liabilities)
    if dt_hours > 0.0 and cash > 0.0:
        est_option_mtm = sum(as_float(p.get("qty"), 0.0) * as_float(p.get("mark_price_usd"), 0.0) for p in prev_positions)
        est_equity = cash + est_option_mtm
        locked_margin = _estimate_locked_margin_usd(prev_positions, hedges)
        free_cash = min(cash, max(0.0, est_equity - locked_margin))
        if free_cash > 0.0:
            idle_earn = free_cash * (eff_cfg.tier0_idle_apr_pct / 100.0) * (dt_hours / HOURS_PER_YEAR)
            cash += idle_earn
            cum_idle += idle_earn

    # 2. Mark perp hedges to live spot & accrue Hyperliquid hourly perp funding
    for coin, h in list(hedges.items()):
        spot = spot_by_coin.get(coin)
        if spot is None or spot <= 0.0:
            continue
        qty = as_float(h.get("qty"), 0.0)
        mark_px = as_float(h.get("mark_px"), spot)
        # A hedge marked before Dec 24 sits on the forward of the chain's last series. Book this tick on that same
        # series and re-anchor to spot, so the change of source is not booked as P&L.
        mark_to = spot if h.get("px_src") == HEDGE_PX_SRC else legacy_spot_by_coin.get(coin, mark_px)
        pnl = qty * (mark_to - mark_px)
        # Long perp (qty > 0) pays positive funding; short perp (qty < 0) receives positive funding.
        # Without a rate the hours stay due and accrue on the next tick that has one.
        fund_h = eff_funding.get(coin.upper())
        funding_pnl = 0.0
        if fund_h is not None:
            fund_hours = max(0.0, (ts_ms - as_float(h.get("last_funding_ms"), float(prev_ms))) / 3_600_000.0)
            funding_pnl = -qty * spot * fund_h * fund_hours
            h["last_funding_ms"] = ts_ms
            h["last_funding_rate_h"] = fund_h
        elif h.get("last_funding_ms") is None:
            h["last_funding_ms"] = prev_ms
        cash += pnl + funding_pnl
        cum_hedge_pnl += pnl + funding_pnl
        h["mark_px"] = round(spot, 4)
        h["px_src"] = HEDGE_PX_SRC

    # 3. Mark and expire option legs (with paired closeout for calendar_spread back legs)
    expired_calendar_coins: set[str] = set()
    closed_structure_ids: set[str] = set()
    kept_positions: list[dict[str, Any]] = []
    option_mtm_usd = 0.0
    net_delta_by_coin: dict[str, float] = {}
    for pos in prev_positions:
        name = str(pos.get("instrument_name") or "")
        und = str(pos.get("underlying") or "").upper()
        regime = str(pos.get("regime") or "short_vrp")
        sid = str(pos.get("structure_id") or f"{und}:{regime}")
        qty = as_float(pos.get("qty"), 0.0)  # negative for short legs, positive for long wings
        strike = as_float(pos.get("strike"), 0.0)
        opt_t = str(pos.get("option_type") or "C")
        exp_ms = int(as_float(pos.get("expiry_ms"), 0.0))
        q = quote_by_name.get(name)
        spot = _resolve_pos_spot(pos, q, spot_by_coin, hedges)
        if spot > 0.0:
            pos["last_spot_px"] = round(spot, 4)

        if ts_ms >= exp_ms:
            if spot <= 0.0:
                # Defer expiry settlement when no valid spot price is available instead of settling puts at 0.0.
                mark_usd = as_float(pos.get("mark_price_usd"), 0.0)
                delta = as_float(pos.get("delta"), 0.0)
                option_mtm_usd += qty * mark_usd
                net_delta_by_coin[und] = net_delta_by_coin.get(und, 0.0) + qty * delta
                kept_positions.append(pos)
                continue
            intrinsic = max(0.0, spot - strike) if opt_t == "C" else max(0.0, strike - spot)
            # Settlement cashflow: long receives intrinsic, short pays intrinsic; both pay the delivery fee
            fee = _delivery_fee_usd(eff_cfg, qty, spot, intrinsic, exp_ms)
            cash += qty * intrinsic - fee
            cum_costs += fee
            trades.append(_option_row(ts_ms, pos, px=intrinsic, fee=fee, reason="expiry"))
            if sid not in closed_structure_ids:
                closed_structure_ids.add(sid)
                closed_cnt += 1
            if regime == "calendar_spread" and qty < 0.0:
                expired_calendar_coins.add(und)
            continue

        if q is not None:
            mark_usd = q.mark_price_usd
            delta = q.delta
        elif spot > 0.0:
            t_yr = max(0.0, (exp_ms - ts_ms) / (365.0 * 86_400_000.0))
            iv = as_float(pos.get("entry_iv_pct"), 50.0) / 100.0
            mark_usd, delta = bs_price_and_delta(spot, strike, t_yr, iv, opt_t)
        else:
            mark_usd = as_float(pos.get("mark_price_usd"), 0.0)
            delta = as_float(pos.get("delta"), 0.0)
        pos["mark_price_usd"] = round(mark_usd, 4)
        pos["delta"] = round(delta, 4)
        pos["coin"] = und
        pos["net_pnl_usd"] = round(qty * (mark_usd - as_float(pos.get("entry_price_usd"), mark_usd)), 4)
        option_mtm_usd += qty * mark_usd
        net_delta_by_coin[und] = net_delta_by_coin.get(und, 0.0) + qty * delta
        kept_positions.append(pos)

    if expired_calendar_coins:
        remaining_after_cal_close: list[dict[str, Any]] = []
        option_mtm_usd = 0.0
        net_delta_by_coin = {}
        for pos in kept_positions:
            und = str(pos.get("underlying") or "").upper()
            regime = str(pos.get("regime") or "short_vrp")
            sid = str(pos.get("structure_id") or f"{und}:{regime}")
            qty = as_float(pos.get("qty"), 0.0)
            if regime == "calendar_spread" and qty > 0.0 and und in expired_calendar_coins:
                name = str(pos.get("instrument_name") or "")
                q = quote_by_name.get(name)
                spot = _resolve_pos_spot(pos, q, spot_by_coin, hedges)
                exit_px = _exit_fill_px(pos, q)
                fee = _option_fee_usd(eff_cfg, qty, spot, exit_px)
                cash += qty * exit_px - fee
                cum_costs += fee
                trades.append(_option_row(ts_ms, pos, px=exit_px, fee=fee, reason="calendar_front_expired"))
                if sid not in closed_structure_ids:
                    closed_structure_ids.add(sid)
                    closed_cnt += 1
                continue
            option_mtm_usd += qty * as_float(pos.get("mark_price_usd"), 0.0)
            net_delta_by_coin[und] = net_delta_by_coin.get(und, 0.0) + qty * as_float(pos.get("delta"), 0.0)
            remaining_after_cal_close.append(pos)
        kept_positions = remaining_after_cal_close

    # 3b. Active TP / SL / gamma-pin exit lifecycle (55% credit TP, 0.50 DTE pin, 2x SL; long gamma +60%/-40%)
    if kept_positions:
        by_coin: dict[str, list[dict[str, Any]]] = {}
        for pos in kept_positions:
            by_coin.setdefault(str(pos.get("underlying") or "").upper(), []).append(pos)
        close_coins: set[str] = set()
        for und, legs in by_coin.items():
            # Skip active TP/SL/gamma-pin exit when spot is unavailable (avoid closing on stale/zero spot).
            if any(
                _resolve_pos_spot(p, quote_by_name.get(str(p.get("instrument_name") or "")), spot_by_coin, hedges) <= 0.0
                for p in legs
            ):
                continue
            regime = str(legs[0].get("regime") or "short_vrp")
            min_dte = min(max(0.0, (as_float(p.get("expiry_ms"), ts_ms) - ts_ms) / 86_400_000.0) for p in legs)
            if regime in ("short_vrp", "skew_harvest"):
                entry_credit = sum(-as_float(p.get("qty")) * as_float(p.get("entry_price_usd")) for p in legs)
                cur_buyback = sum(-as_float(p.get("qty")) * as_float(p.get("mark_price_usd")) for p in legs)
                if min_dte <= eff_cfg.short_gamma_pin_dte_days or (
                    entry_credit > 0.0
                    and (
                        cur_buyback <= (1.0 - eff_cfg.short_credit_tp_frac) * entry_credit
                        or cur_buyback >= (1.0 + eff_cfg.short_credit_sl_mult) * entry_credit
                    )
                ):
                    close_coins.add(und)
            elif regime == "long_gamma":
                entry_debit = sum(as_float(p.get("qty")) * as_float(p.get("entry_price_usd")) for p in legs)
                cur_val = sum(as_float(p.get("qty")) * as_float(p.get("mark_price_usd")) for p in legs)
                if entry_debit > 0.0 and (
                    cur_val >= (1.0 + eff_cfg.long_gamma_tp_frac) * entry_debit
                    or cur_val <= (1.0 - eff_cfg.long_gamma_sl_frac) * entry_debit
                ):
                    close_coins.add(und)
        if close_coins:
            next_kept: list[dict[str, Any]] = []
            option_mtm_usd = 0.0
            net_delta_by_coin = {}
            for pos in kept_positions:
                und = str(pos.get("underlying") or "").upper()
                regime = str(pos.get("regime") or "short_vrp")
                sid = str(pos.get("structure_id") or f"{und}:{regime}")
                qty = as_float(pos.get("qty"), 0.0)
                if und in close_coins:
                    q = quote_by_name.get(str(pos.get("instrument_name") or ""))
                    px = _exit_fill_px(pos, q)
                    spot = _resolve_pos_spot(pos, q, spot_by_coin, hedges)
                    fee = _option_fee_usd(eff_cfg, qty, spot, px)
                    cash += qty * px - fee
                    cum_costs += fee
                    trades.append(_option_row(ts_ms, pos, px=px, fee=fee, reason=f"{regime}_exit"))
                    if sid not in closed_structure_ids:
                        closed_structure_ids.add(sid)
                        closed_cnt += 1
                    continue
                option_mtm_usd += qty * as_float(pos.get("mark_price_usd"), 0.0)
                net_delta_by_coin[und] = net_delta_by_coin.get(und, 0.0) + qty * as_float(pos.get("delta"), 0.0)
                next_kept.append(pos)
            kept_positions = next_kept

    equity = cash + option_mtm_usd
    hwm = max(as_float(state.get("hwm_equity_usd"), eff_cfg.starting_capital_usd), equity)
    dd_pct = max(0.0, (hwm - equity) / max(hwm, 1.0) * 100.0)
    max_dd = max(as_float(state.get("max_drawdown_pct"), 0.0), dd_pct)
    halted = bool(state.get("dd_stop_halted")) or dd_pct >= eff_cfg.max_dd_stop_pct

    # 4. Hard DD stop: flatten all options & hedges immediately
    if halted and (kept_positions or hedges):
        for pos in kept_positions:
            qty = as_float(pos.get("qty"), 0.0)
            q = quote_by_name.get(str(pos.get("instrument_name") or ""))
            px = _exit_fill_px(pos, q)
            spot = _resolve_pos_spot(pos, q, spot_by_coin, hedges)
            fee = _option_fee_usd(eff_cfg, qty, spot, px)
            cash += qty * px - fee
            cum_costs += fee
            trades.append(_option_row(ts_ms, pos, px=px, fee=fee, reason="dd_stop"))
        kept_positions = []
        for coin, h in hedges.items():
            spot = spot_by_coin.get(coin, as_float(h.get("mark_px"), 0.0))
            qty = as_float(h.get("qty"), 0.0)
            fee = abs(qty) * spot * (eff_cfg.perp_fee_bps / 1e4)
            due = _settle_due_funding(h, spot, ts_ms)
            cash += due - fee
            cum_hedge_pnl += due
            cum_costs += fee
            trades.append(trade_row(ts_ms, "HEDGE", coin, cost_usd=fee, reason="dd_stop", qty=-qty, px=round(spot, 4)))
        hedges = {}
        net_delta_by_coin = {}
        option_mtm_usd = 0.0
        equity = cash

    equity_before_entries = equity

    # 5. Open winged Iron Condors (Short VRP), ATM straddles (Long Gamma), or Calendar spreads
    # The breaker bars new structures only: open ones keep their exits and their delta hedge.
    entry_halt = fund_entry_halt(state_dir.parent, ts_ms)
    vrp_snapshot: dict[str, Any] = {}
    max_per_coin_margin = (equity * eff_cfg.max_nav_margin_util) / max(1, len(eff_cfg.underlyings))
    max_per_coin_long_prem = (equity * eff_cfg.long_gamma_max_premium_nav_share) / max(1, len(eff_cfg.underlyings))
    max_per_coin_cal_debit = (equity * eff_cfg.calendar_max_debit_nav_share) / max(1, len(eff_cfg.underlyings))
    for coin in eff_cfg.underlyings:
        u = coin.upper()
        # Every gate below reads the same expiry the structure is opened in.
        front_quotes = _front_expiry_quotes(quotes_map.get(u, []), eff_cfg)
        iv_atm = _atm_iv_pct(front_quotes, eff_cfg)
        cal = _select_calendar_spread(
            front_quotes + [q for q in quotes_map.get(u, []) if q.dte_days > eff_cfg.max_dte_days], eff_cfg
        )
        back_iv_atm = _atm_iv_pct(
            [q for q in quotes_map.get(u, []) if cal is None or q.expiry_ms == cal["long_back"].expiry_ms],
            eff_cfg,
            min_dte_days=eff_cfg.calendar_back_min_dte_days,
            max_dte_days=eff_cfg.calendar_back_max_dte_days,
        )
        rv_3d = rv_by_coin.get(u)
        spread = round(iv_atm - rv_3d, 2) if (iv_atm is not None and rv_3d is not None) else None
        ratio = round(iv_atm / max(rv_3d, 0.1), 3) if (iv_atm is not None and rv_3d is not None) else None
        term_spread = round(iv_atm - back_iv_atm, 2) if (iv_atm is not None and back_iv_atm is not None) else None
        rr25 = _rr25_skew_pct(front_quotes, eff_cfg)
        backwardation_blocked = term_spread is not None and term_spread > eff_cfg.backwardation_block_vol_pts
        gate_ok = (
            not halted
            and not backwardation_blocked
            and spread is not None
            and ratio is not None
            and spread >= eff_cfg.min_vrp_spread_vol_pts
            and ratio >= eff_cfg.min_iv_rv_ratio
        )
        long_gamma_gate_ok = (
            not halted
            and eff_cfg.enable_long_gamma
            and spread is not None
            and ratio is not None
            and spread <= eff_cfg.long_gamma_max_vrp_spread_vol_pts
            and ratio <= eff_cfg.long_gamma_max_iv_rv_ratio
        )
        calendar_gate_ok = (
            not halted
            and eff_cfg.enable_calendar_spread
            and not gate_ok
            and not long_gamma_gate_ok
            and term_spread is not None
            and term_spread >= eff_cfg.calendar_min_term_spread_vol_pts
        )
        skew_gate_ok = (
            not halted
            and eff_cfg.enable_skew_harvest
            and not gate_ok
            and not long_gamma_gate_ok
            and not calendar_gate_ok
            and rr25 is not None
            and abs(rr25) >= eff_cfg.skew_min_rr25_vol_pts
            and (term_spread is None or term_spread <= eff_cfg.skew_max_term_slope_vol_pts)
        )
        open_legs = [p for p in kept_positions if str(p.get("underlying") or "").upper() == u]
        has_open = bool(open_legs)
        active_regime = str(open_legs[0].get("regime") or "short_vrp") if has_open else "flat"
        vrp_snapshot[u] = {
            "iv_atm_pct": iv_atm,
            "back_iv_atm_pct": back_iv_atm,
            "rv_3d_pct": rv_3d,
            "vrp_spread_pts": spread,
            "term_spread_pts": term_spread,
            "rr25_vol_pts": rr25,
            "iv_rv_ratio": ratio,
            "gate_ok": gate_ok,
            "long_gamma_gate_ok": long_gamma_gate_ok,
            "calendar_gate_ok": calendar_gate_ok,
            "skew_gate_ok": skew_gate_ok,
            "backwardation_blocked": backwardation_blocked,
            "active_regime": active_regime,
        }

        if has_open or entry_halt:
            continue
        if gate_ok:
            condor = _select_iron_condor(front_quotes, eff_cfg)
            if condor is None:
                continue
            call_width = max(1.0, condor["long_c"].strike - condor["short_c"].strike)
            put_width = max(1.0, condor["short_p"].strike - condor["long_p"].strike)
            max_wing_loss = max(call_width, put_width)
            qty_abs = _lot_qty(eff_cfg, u, max_per_coin_margin / max_wing_loss)
            if qty_abs <= 0.0:
                vrp_snapshot[u]["below_min_size"] = True
                continue
            # Sell short legs at bid (fallback mark), buy long wings at ask (fallback mark)
            legs = [
                ("short_c", -qty_abs, condor["short_c"].bid_price_usd or condor["short_c"].mark_price_usd),
                ("long_c", +qty_abs, condor["long_c"].ask_price_usd or condor["long_c"].mark_price_usd),
                ("short_p", -qty_abs, condor["short_p"].bid_price_usd or condor["short_p"].mark_price_usd),
                ("long_p", +qty_abs, condor["long_p"].ask_price_usd or condor["long_p"].mark_price_usd),
            ]
            net_credit_usd = sum(-q_leg * px for _, q_leg, px in legs)
            if net_credit_usd <= 0.0:
                continue
            structure_id = f"{u}:short_vrp:{ts_ms}"
            for leg_key, q_leg, fill_px in legs:
                oq = condor[leg_key]
                fee = _option_fee_usd(eff_cfg, q_leg, oq.underlying_price, fill_px)
                cash += (-q_leg * fill_px) - fee
                cum_costs += fee
                if q_leg < 0:
                    cum_premium += abs(q_leg) * fill_px
                kept_positions.append({
                    "coin": u,
                    "regime": "short_vrp",
                    "structure_id": structure_id,
                    "instrument_name": oq.instrument_name,
                    "underlying": u,
                    "expiry_ms": oq.expiry_ms,
                    "strike": oq.strike,
                    "option_type": oq.option_type,
                    "qty": q_leg,
                    "entry_price_usd": round(fill_px, 4),
                    "mark_price_usd": round(oq.mark_price_usd, 4),
                    "last_spot_px": round(oq.underlying_price, 4),
                    "net_pnl_usd": round(q_leg * (oq.mark_price_usd - fill_px), 4),
                    "entry_iv_pct": oq.mark_iv_pct,
                    "delta": oq.delta,
                })
                net_delta_by_coin[u] = net_delta_by_coin.get(u, 0.0) + q_leg * oq.delta
            vrp_snapshot[u]["active_regime"] = "short_vrp"
        elif long_gamma_gate_ok:
            straddle = _select_atm_straddle(front_quotes, eff_cfg)
            if straddle is None:
                continue
            ask_c = straddle["long_c"].ask_price_usd or straddle["long_c"].mark_price_usd
            ask_p = straddle["long_p"].ask_price_usd or straddle["long_p"].mark_price_usd
            unit_cost = ask_c + ask_p
            if unit_cost <= 0.0:
                continue
            qty_abs = _lot_qty(eff_cfg, u, max_per_coin_long_prem / unit_cost)
            if qty_abs <= 0.0:
                vrp_snapshot[u]["below_min_size"] = True
                continue
            structure_id = f"{u}:long_gamma:{ts_ms}"
            for oq, fill_px in ((straddle["long_c"], ask_c), (straddle["long_p"], ask_p)):
                fee = _option_fee_usd(eff_cfg, qty_abs, oq.underlying_price, fill_px)
                cash -= (qty_abs * fill_px) + fee
                cum_costs += fee
                kept_positions.append({
                    "coin": u,
                    "regime": "long_gamma",
                    "structure_id": structure_id,
                    "instrument_name": oq.instrument_name,
                    "underlying": u,
                    "expiry_ms": oq.expiry_ms,
                    "strike": oq.strike,
                    "option_type": oq.option_type,
                    "qty": qty_abs,
                    "entry_price_usd": round(fill_px, 4),
                    "mark_price_usd": round(oq.mark_price_usd, 4),
                    "last_spot_px": round(oq.underlying_price, 4),
                    "net_pnl_usd": round(qty_abs * (oq.mark_price_usd - fill_px), 4),
                    "entry_iv_pct": oq.mark_iv_pct,
                    "delta": oq.delta,
                })
                net_delta_by_coin[u] = net_delta_by_coin.get(u, 0.0) + qty_abs * oq.delta
            vrp_snapshot[u]["active_regime"] = "long_gamma"
        elif calendar_gate_ok:
            if cal is None:
                continue
            fq = cal["short_front"]
            bq = cal["long_back"]
            front_bid = fq.bid_price_usd or fq.mark_price_usd
            back_ask = bq.ask_price_usd or bq.mark_price_usd
            net_debit = back_ask - front_bid
            if net_debit <= 0.0:
                continue
            unit_risk = max(net_debit, 0.25 * back_ask)
            qty_abs = _lot_qty(eff_cfg, u, max_per_coin_cal_debit / unit_risk)
            if qty_abs <= 0.0:
                vrp_snapshot[u]["below_min_size"] = True
                continue
            structure_id = f"{u}:calendar_spread:{ts_ms}"
            for oq, q_leg, fill_px in ((fq, -qty_abs, front_bid), (bq, +qty_abs, back_ask)):
                fee = _option_fee_usd(eff_cfg, q_leg, oq.underlying_price, fill_px)
                cash += (-q_leg * fill_px) - fee
                cum_costs += fee
                if q_leg < 0.0:
                    cum_premium += abs(q_leg) * fill_px
                kept_positions.append({
                    "coin": u,
                    "regime": "calendar_spread",
                    "structure_id": structure_id,
                    "instrument_name": oq.instrument_name,
                    "underlying": u,
                    "expiry_ms": oq.expiry_ms,
                    "strike": oq.strike,
                    "option_type": oq.option_type,
                    "qty": q_leg,
                    "entry_price_usd": round(fill_px, 4),
                    "mark_price_usd": round(oq.mark_price_usd, 4),
                    "last_spot_px": round(oq.underlying_price, 4),
                    "net_pnl_usd": round(q_leg * (oq.mark_price_usd - fill_px), 4),
                    "entry_iv_pct": oq.mark_iv_pct,
                    "delta": oq.delta,
                })
                net_delta_by_coin[u] = net_delta_by_coin.get(u, 0.0) + q_leg * oq.delta
            vrp_snapshot[u]["active_regime"] = "calendar_spread"
        elif skew_gate_ok and rr25 is not None:
            sk = _select_skew_credit_spread(front_quotes, eff_cfg, rr25=rr25)
            if sk is None:
                continue
            sl_q, lg_q = sk["short_leg"], sk["long_leg"]
            width = max(1.0, abs(sl_q.strike - lg_q.strike))
            max_skew_margin = (equity * eff_cfg.skew_max_margin_nav_share) / max(1, len(eff_cfg.underlyings))
            qty_abs = _lot_qty(eff_cfg, u, max_skew_margin / width)
            s_px = sl_q.bid_price_usd or sl_q.mark_price_usd
            l_px = lg_q.ask_price_usd or lg_q.mark_price_usd
            if qty_abs <= 0.0:
                vrp_snapshot[u]["below_min_size"] = True
            if qty_abs <= 0.0 or s_px <= l_px:
                continue
            structure_id = f"{u}:skew_harvest:{ts_ms}"
            for oq, q_leg, fill_px in ((sl_q, -qty_abs, s_px), (lg_q, +qty_abs, l_px)):
                fee = _option_fee_usd(eff_cfg, q_leg, oq.underlying_price, fill_px)
                cash += (-q_leg * fill_px) - fee
                cum_costs += fee
                if q_leg < 0.0:
                    cum_premium += abs(q_leg) * fill_px
                kept_positions.append({
                    "coin": u,
                    "regime": "skew_harvest",
                    "structure_id": structure_id,
                    "instrument_name": oq.instrument_name,
                    "underlying": u,
                    "expiry_ms": oq.expiry_ms,
                    "strike": oq.strike,
                    "option_type": oq.option_type,
                    "qty": q_leg,
                    "entry_price_usd": round(fill_px, 4),
                    "mark_price_usd": round(oq.mark_price_usd, 4),
                    "last_spot_px": round(oq.underlying_price, 4),
                    "net_pnl_usd": round(q_leg * (oq.mark_price_usd - fill_px), 4),
                    "entry_iv_pct": oq.mark_iv_pct,
                    "delta": oq.delta,
                })
                net_delta_by_coin[u] = net_delta_by_coin.get(u, 0.0) + q_leg * oq.delta
            vrp_snapshot[u]["active_regime"] = "skew_harvest"

    # 6. Continuous delta hedging via simulated HL perps
    if not halted:
        for coin in eff_cfg.underlyings:
            u = coin.upper()
            spot = spot_by_coin.get(u, 0.0)
            if spot <= 0.0:
                continue
            target_hedge_qty = -net_delta_by_coin.get(u, 0.0)
            cur_hedge_qty = as_float((hedges.get(u) or {}).get("qty"), 0.0)
            diff_qty = target_hedge_qty - cur_hedge_qty
            if abs(diff_qty * spot) >= eff_cfg.delta_hedge_band_usd:
                fee = abs(diff_qty) * spot * (eff_cfg.perp_fee_bps / 1e4)
                old = hedges.pop(u, None) or {}
                due = _settle_due_funding(old, spot, ts_ms)
                cash += due - fee
                cum_hedge_pnl += due
                cum_costs += fee
                trades.append(
                    trade_row(ts_ms, "HEDGE", u, cost_usd=fee, reason="delta_hedge", qty=round(diff_qty, 6), px=round(spot, 4))
                )
                if abs(target_hedge_qty) >= 1e-6:
                    hedges[u] = {
                        **old,
                        "qty": round(target_hedge_qty, 6),
                        "mark_px": round(spot, 4),
                        "px_src": HEDGE_PX_SRC,
                        "last_funding_ms": int(as_float(old.get("last_funding_ms"), float(ts_ms))),
                    }

    cfg_hash = compute_config_hash(eff_cfg)
    for pos in kept_positions:
        if str(pos.get("structure_id") or "").endswith(f":{ts_ms}"):  # opened on this tick
            fill_px = as_float(pos["entry_price_usd"])
            pos["entry_fee_usd"] = round(_option_fee_usd(eff_cfg, as_float(pos["qty"]), as_float(pos["last_spot_px"]), fill_px), 4)
            trades.append(_option_row(ts_ms, pos, px=fill_px, fee=pos["entry_fee_usd"], reason="entry", action="OPEN"))
        pos.setdefault("config_hash", cfg_hash)
    option_mtm_usd = sum(as_float(p.get("qty"), 0.0) * as_float(p.get("mark_price_usd"), 0.0) for p in kept_positions)
    equity = round(cash + option_mtm_usd, 4)
    start_eq = as_float(state.get("starting_capital_usd"), eff_cfg.starting_capital_usd)
    ret_pct = round((equity / max(start_eq, 1.0) - 1.0) * 100.0, 4)
    hwm = max(hwm, equity)
    # The costs of this tick's exits, entries and hedges came after the first reading.
    max_dd = max(max_dd, (hwm - equity) / max(hwm, 1.0) * 100.0)
    track, closed_tracks = _advance_track(
        state, cfg_hash, kept_positions, ts_ms=ts_ms, equity_before_entries=equity_before_entries, equity=equity
    )

    new_state = {
        "strategy_id": eff_cfg.strategy_id,
        "config_hash": track["config_hash"],
        "track": track,
        "closed_tracks": closed_tracks,
        "starting_capital_usd": start_eq,
        "equity_usd": equity,
        "hwm_equity_usd": round(hwm, 4),
        "share_price": round(equity / max(start_eq, 1.0), 6),
        "return_pct": ret_pct,
        "max_drawdown_pct": round(max_dd, 4),
        "cash_usd": round(cash, 4),
        "positions": kept_positions,
        "perp_hedges": hedges,
        "cum_premium_usd": round(cum_premium, 4),
        "cum_hedge_pnl_usd": round(cum_hedge_pnl, 4),
        "cum_costs_usd": round(cum_costs, 4),
        "cum_idle_yield_usd": round(cum_idle, 4),
        "closed_condors_count": closed_cnt,
        "dd_stop_halted": halted,
        "last_tick_ms": ts_ms,
        "observed_at_utc": _utc_label(ts_ms),
        "vrp_snapshot": vrp_snapshot,
        **halt_note(state, entry_halt, ts_ms),
    }
    _label_legacy_ticks(state_dir / "ticks.parquet")
    commit_shadow_tick(
        state_dir,
        new_state,
        trades=trades,
        tick={
            "tick_ms": ts_ms,
            "config_hash": track["config_hash"],
            "equity_usd": equity,
            "return_pct": ret_pct,
            "max_drawdown_pct": round(max_dd, 4),
            "open_legs": len(kept_positions),
            "dd_stop_halted": halted,
        },
    )
    return {"status": "ok", "state": new_state}
