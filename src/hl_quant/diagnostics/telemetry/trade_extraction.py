"""Per-strategy closed/open trade extraction from sleeve artifacts (``_extract_strategy_trades``).

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import re
import threading
from typing import Any
import weakref

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.diagnostics.telemetry.open_trade_rows import (
    _compute_min_payback_hours,
    _entry_payback_hours,
    _open_trade_rows,
)
from hl_quant.hl_diagnostics_doctor import canonical_strategy_id, strategy_mode
from hl_quant.diagnostics.telemetry._shared import (
    _STRATEGY_FOLDERS,
    _clean_str,
    _f,
    _first_opt_f,
    _fmt_utc,
    _fmt_utc_or_norm,
    _opt_f,
    _read_json,
    _row_ts_ms,
    make_trade_id,
    normalize_exit_reason,
)


def _parse_window_ms(window: str | None, default_hours: float = 24.0) -> int:
    s = str(window or "").strip().lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([hdm])$", s)
    if not m:
        return int(default_hours * 3_600_000)
    val = float(m.group(1))
    unit = m.group(2)
    mult = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}[unit]
    return max(60_000, int(val * mult))


def _trade_pair_and_legs(strategy: str, row: dict[str, Any]) -> tuple[str, list[str]]:
    if strategy == "spot_perp_paper":
        sym = str(row.get("base_symbol") or row.get("symbol") or row.get("coin") or "").strip()
        return sym, [f"{sym}-SPOT", f"{sym}-PERP"] if sym else []
    if strategy == "cross_dex_paper":
        coin = str(row.get("coin") or row.get("symbol") or "").strip()
        dex = str(row.get("other_dex") or "").strip()
        pair = f"{coin}@{dex}" if coin and dex else coin
        return pair, [f"{coin}@hl", f"{coin}@{dex}"] if coin and dex else ([coin] if coin else [])
    if strategy == "cex_dex_paper":
        coin = str(row.get("coin") or row.get("symbol") or "").strip()
        venue = str(row.get("cex_venue") or "").strip()
        pair = f"{coin}@{venue}" if coin and venue else coin
        return pair, [f"{coin}@hl", f"{coin}@{venue}"] if coin and venue else ([coin] if coin else [])
    if strategy == "hip3_paper":
        base = str(row.get("base_symbol") or "").strip()
        short_s = str(row.get("short_symbol") or "").strip()
        long_s = str(row.get("long_symbol") or "").strip()
        legs = [x for x in (short_s, long_s) if x]
        return base or "/".join(legs), legs
    if strategy == "stat_arb_paper":
        pair = str(row.get("pair") or row.get("symbol") or "").strip()
        parts = [p.strip() for p in pair.split("/") if p.strip()] if "/" in pair else ([pair] if pair else [])
        return pair, parts
    if strategy == "boros_paper":
        sym = str(row.get("symbol") or row.get("market_id") or "").strip()
        side = str(row.get("side") or "").strip()
        return sym, [f"{sym}:{side}"] if sym and side else ([sym] if sym else [])
    if strategy == "micro_alpha_paper":
        coin = str(row.get("coin") or row.get("symbol") or "").strip()
        sleeve = str(row.get("sleeve") or "").strip()
        return coin, [f"{coin}:{sleeve}"] if coin and sleeve else ([coin] if coin else [])
    if strategy == "listing_short_paper":
        coin = str(row.get("coin") or row.get("symbol") or row.get("pair") or "").strip()
        return coin, [f"SHORT {coin}", "LONG BTC (1.5x)"] if coin else []
    sym = str(row.get("pair") or row.get("symbol") or row.get("coin") or "").strip()
    return sym, [sym] if sym else []


def _load_counterfactual_lookup(data_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load read-only persisted counterfactual evaluations (trade post-exit & gate shadow PnL)."""
    doc = _read_json(data_root / "hl_counterfactual" / "latest.json") or {}
    tr_map = dict_or_empty(doc.get("post_exit_trades"))
    gate_map = dict_or_empty(doc.get("rejected_gates"))
    return tr_map, gate_map


def _trade_counterfactual_key(strategy_id: str, pair: str, closed_at_ms: int) -> str:
    return f"{strategy_id}|{pair}|{int(closed_at_ms)}"


def _gate_counterfactual_key(strategy_id: str, symbol: str, venue: str, ts_ms: int) -> str:
    return f"{strategy_id}|{symbol}|{venue}|{int(ts_ms)}"


@dataclass(frozen=True)
class _TradeHistory:
    """Read-only journal data shared by gates, metrics and the trade API."""

    closed_rows: list[dict[str, Any]]
    partials_by_key: dict[str, dict[str, Any]]
    opened_ms: list[int] | None

    def count_opens(self, cutoff_ms: int) -> int | None:
        if self.opened_ms is None:
            return None
        return sum(ts <= 0 or ts >= cutoff_ms for ts in self.opened_ms)


@dataclass(frozen=True)
class _HistoryEntry:
    frame: weakref.ReferenceType[pd.DataFrame]
    inputs: tuple[str | None, str | None, float]
    history: _TradeHistory


# One generation per registered sleeve. Do not pin a frame after Parquet cache
# eviction, or retain an arbitrarily large journal between scrapes.
_MAX_HISTORY_ROWS = 4096
_HISTORY_LOCKS = {strategy: threading.Lock() for strategy in _STRATEGY_FOLDERS}
_HISTORIES: dict[str, _HistoryEntry] = {}


def _load_trade_history(
    data_root: Path,
    strategy: str,
    tier0_apr: float,
    *,
    state: dict[str, Any] | None,
) -> _TradeHistory:
    folder = data_root / _STRATEGY_FOLDERS[strategy]
    state = state or {}
    inputs = (
        _clean_str(state.get("build_sha"), default="") or None,
        _clean_str(state.get("config_hash"), default="") or None,
        tier0_apr,
    )
    with _HISTORY_LOCKS[strategy]:
        df = read_parquet_cached(folder / "trades.parquet")
        if df is None or df.empty:
            _HISTORIES.pop(strategy, None)
            return _TradeHistory([], {}, None)
        cached = _HISTORIES.get(strategy)
        if cached is not None and cached.frame() is df and cached.inputs == inputs:
            return cached.history
        history = _build_trade_history(df, strategy, *inputs)
        if len(df) <= _MAX_HISTORY_ROWS:
            _HISTORIES[strategy] = _HistoryEntry(weakref.ref(df), inputs, history)
        else:
            _HISTORIES.pop(strategy, None)
        return history


def _build_trade_history(
    df: pd.DataFrame, strategy: str, st_sha: str | None, st_cfg_hash: str | None, tier0_apr: float
) -> _TradeHistory:
    canon_sid = canonical_strategy_id(strategy)
    s_mode = strategy_mode(strategy)
    opened_ms: list[int] | None = [] if "action" in df.columns else None
    closed_rows: list[dict[str, Any]] = []
    open_by_key: dict[str, dict[str, Any]] = {}
    partials_by_key: dict[str, dict[str, Any]] = {}
    if opened_ms is not None or strategy == "listing_short_paper":
        for rec in string_records(df):
            act = str(rec.get("action") or "").upper()
            if not act and strategy == "listing_short_paper" and _opt_f(rec.get("exit_ms")) is not None:
                act = "CLOSE_SHORT"
            pair, legs = _trade_pair_and_legs(strategy, rec)
            if strategy == "micro_alpha_paper" and _clean_str(rec.get("sleeve"), default=""):
                match_key = f"{pair}:{_clean_str(rec.get('sleeve'), default='')}"
            elif strategy == "boros_paper" and _clean_str(rec.get("market_id"), default=""):
                match_key = _clean_str(rec.get("market_id"), default="")
            else:
                match_key = pair
            ts_ms = _row_ts_ms(rec)
            if act in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
                if opened_ms is not None:
                    opened_ms.append(ts_ms)
                partials_by_key.pop(match_key, None)
                open_by_key[match_key] = {
                    "ts_ms": ts_ms,
                    "entry_spread_apr": _first_opt_f(
                        rec.get("entry_spread_apr_pct"),
                        rec.get("spread_apr_pct"),
                        rec.get("entry_fixed_apr_pct"),
                    ),
                    "entry_fixed_apr_pct": _opt_f(rec.get("entry_fixed_apr_pct")),
                    "entry_ewma_apr": _first_opt_f(rec.get("entry_ewma_apr_pct"), rec.get("ewma_apr_pct"), rec.get("spread_apr_pct")),
                    "entry_cost_usd": abs(_f(rec.get("cost_usd"))),
                    "entry_fee_usd": _first_opt_f(rec.get("entry_fee_usd"), rec.get("fee_usd")),
                    "entry_slippage_usd": _first_opt_f(rec.get("entry_slippage_usd"), rec.get("slippage_usd")),
                    "modeled_rt_bps": _opt_f(rec.get("modeled_rt_bps")),
                    "notional_usd": abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd")), 0.0)),
                    "build_sha": _clean_str(rec.get("build_sha"), default="") or None,
                    "config_hash": _clean_str(rec.get("config_hash"), default="") or None,
                    "target_event_ts": _first_opt_f(rec.get("target_event_ts"), rec.get("settle_hour_ms"))
                    if _first_opt_f(rec.get("target_event_ts"), rec.get("settle_hour_ms")) is not None
                    else (_clean_str(rec.get("target_event_ts"), default="") or None),
                    "opened_lag_sec": _opt_f(rec.get("opened_lag_sec")),
                    "beta_hedged": bool(rec.get("beta_hedged", False)),
                    "beta_value": _opt_f(rec.get("beta_value")),
                    "hedge_notional_usd": _opt_f(rec.get("hedge_notional_usd")),
                    "avg_unhedged_beta_usd": _opt_f(rec.get("avg_unhedged_beta_usd")),
                    "direction": _clean_str(rec.get("direction"), rec.get("side"), default="") or None,
                    "short_hl": rec["short_hl"] if isinstance(rec.get("short_hl"), bool) else None,
                    "borrow_apr_pct": _opt_f(rec.get("borrow_apr_pct")),
                    "market_id": _clean_str(rec.get("market_id"), default="") or None,
                    "signal_source": _clean_str(rec.get("signal_source"), default="") or None,
                    "spot_apr_at_entry": _first_opt_f(rec.get("spot_apr_at_entry"), rec.get("funding_apr_pct"), rec.get("spread_apr_pct")),
                    "ewma_24h_apr_at_entry": _first_opt_f(rec.get("ewma_24h_apr_at_entry"), rec.get("entry_ewma_apr_pct"), rec.get("ewma_apr_pct")),
                    "ewma_7d_apr_at_entry": _first_opt_f(rec.get("ewma_7d_apr_at_entry"), rec.get("ewma_72h_apr_at_entry")),
                    "capital_lock_multiplier": _opt_f(rec.get("capital_lock_multiplier")),
                    "locked_roe_at_entry_pct": _first_opt_f(rec.get("locked_roe_at_entry_pct"), rec.get("gross_locked_roe_apr_pct")),
                    "benchmark_tier0_apr_at_entry": _opt_f(rec.get("benchmark_tier0_apr_at_entry")),
                    "hours_to_maturity_at_entry": _opt_f(rec.get("hours_to_maturity_at_entry"))
                    if _opt_f(rec.get("hours_to_maturity_at_entry")) is not None
                    else (days * 24.0 if (days := _opt_f(rec.get("days_to_maturity"))) is not None else None),
                    "min_payback_hours_at_entry": _entry_payback_hours(
                        rec.get("min_payback_hours_at_entry"), rec.get("entry_payback_hours")
                    ),
                    "spot_notional_usd": _opt_f(rec.get("spot_notional_usd")),
                    "margin_locked_usd": _first_opt_f(rec.get("margin_locked_usd"), rec.get("perp_margin_usd")),
                    "mae_bps": _first_opt_f(rec.get("mae_bps"), rec.get("max_adverse_excursion_bps")),
                    "mfe_bps": _first_opt_f(rec.get("mfe_bps"), rec.get("max_favorable_excursion_bps")),
                }
                continue
            if act in {"PARTIAL_CLOSE", "REBALANCE"}:
                p_net = _first_opt_f(rec.get("final_net_pnl_usd"), rec.get("net_pnl_usd"))
                is_trim_row = (act == "PARTIAL_CLOSE") or (p_net is not None)
                p_acc = partials_by_key.setdefault(
                    match_key,
                    {
                        "net_pnl": 0.0,
                        "funding_pnl": 0.0,
                        "has_funding": 0.0,
                        "basis_pnl": 0.0,
                        "has_basis": 0.0,
                        "exit_cost": 0.0,
                        "rt_cost": 0.0,
                        "exit_fee": 0.0,
                        "has_fee": 0.0,
                        "exit_slip": 0.0,
                        "has_slip": 0.0,
                        "notional": 0.0,
                        "addon_cost": 0.0,
                        "addon_fee": 0.0,
                        "addon_slip": 0.0,
                        "addon_notional": 0.0,
                        "trim_count": 0.0,
                        "addon_count": 0.0,
                        "trims": [],
                    },
                )
                if is_trim_row:
                    p_acc["trim_count"] += 1.0
                    if p_net is not None:
                        p_acc["net_pnl"] += p_net
                    p_fund = _opt_f(rec.get("funding_pnl_usd"))
                    if p_fund is not None:
                        p_acc["funding_pnl"] += p_fund
                        p_acc["has_funding"] = 1.0
                    p_basis = _first_opt_f(rec.get("basis_pnl_usd"), rec.get("pair_pnl_usd"), rec.get("price_pnl_usd"))
                    if p_basis is not None:
                        p_acc["basis_pnl"] += p_basis
                        p_acc["has_basis"] = 1.0
                    p_exit_c = abs(_f(rec.get("cost_usd")))
                    p_rt_c = _f(rec.get("round_trip_cost_usd"), p_exit_c)
                    p_acc["exit_cost"] += p_exit_c
                    p_acc["rt_cost"] += p_rt_c
                    p_acc["trims"].append(
                        {
                            "ts_ms": float(ts_ms),
                            "net_pnl": float(p_net or 0.0),
                            "funding_pnl": float(p_fund or 0.0),
                            "basis_pnl": float(p_basis) if p_basis is not None else float((p_net or 0.0) + p_rt_c - (p_fund or 0.0)),
                            "rt_cost": float(p_rt_c),
                        }
                    )
                    p_fee = _first_opt_f(rec.get("exit_fee_usd"), rec.get("fee_usd"))
                    if p_fee is not None:
                        p_acc["exit_fee"] += abs(p_fee)
                        p_acc["has_fee"] = 1.0
                    p_slip = _first_opt_f(rec.get("exit_slippage_usd"), rec.get("slippage_usd"))
                    if p_slip is not None:
                        p_acc["exit_slip"] += abs(p_slip)
                        p_acc["has_slip"] = 1.0
                    p_acc["notional"] += abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd")), 0.0))
                else:
                    p_acc["addon_count"] += 1.0
                    p_acc["addon_cost"] += abs(_f(rec.get("cost_usd")))
                    a_fee = _first_opt_f(rec.get("entry_fee_usd"), rec.get("fee_usd"))
                    if a_fee is not None:
                        p_acc["addon_fee"] += abs(a_fee)
                    a_slip = _first_opt_f(rec.get("entry_slippage_usd"), rec.get("slippage_usd"))
                    if a_slip is not None:
                        p_acc["addon_slip"] += abs(a_slip)
                    p_acc["addon_notional"] += abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd")), 0.0))
                continue
            if act not in {"CLOSE", "SETTLEMENT_CLOSE", "CLOSE_SHORT"}:
                continue
            prev_open = open_by_key.pop(match_key, None) or {}
            partial_acc = partials_by_key.pop(match_key, None) or {}
            open_ms = int(prev_open.get("ts_ms") or _f(rec.get("opened_ms") or rec.get("entry_ms")))
            hrs_raw = _opt_f(rec.get("hours_held"))
            if hrs_raw is not None:
                hold_hours = max(0.0, hrs_raw)
            elif open_ms > 0 and ts_ms > open_ms:
                hold_hours = round((ts_ms - open_ms) / 3_600_000.0, 2)
            else:
                hold_hours = 0.0

            close_ntl = abs(_f(_first_opt_f(rec.get("notional_usd"), rec.get("leg_notional_usd"), prev_open.get("notional_usd")), 0.0))
            open_ntl = abs(_f(prev_open.get("notional_usd")))
            trim_ntl = _f(partial_acc.get("notional"))
            addon_ntl = _f(partial_acc.get("addon_notional"))
            if partial_acc:
                notional = max(
                    close_ntl,
                    (open_ntl + addon_ntl) if open_ntl > 0.0 else 0.0,
                    close_ntl + trim_ntl,
                )
            else:
                notional = close_ntl
            has_trims = _f(partial_acc.get("trim_count")) > 0.0
            addon_cost_usd = _f(partial_acc.get("addon_cost"))
            exit_cost_usd = abs(_f(rec.get("cost_usd"))) + _f(partial_acc.get("exit_cost"))
            entry_cost_usd = abs(_f(prev_open.get("entry_cost_usd")))
            settle_fee_usd = max(0.0, _f(rec.get("settle_fee_usd")))
            raw_rt_cost = _first_opt_f(rec.get("round_trip_cost_usd"), rec.get("costs_usd"))
            if raw_rt_cost is not None:
                rt_cost_usd = raw_rt_cost + _f(partial_acc.get("rt_cost"))
            else:
                rt_cost_usd = entry_cost_usd + exit_cost_usd + settle_fee_usd + addon_cost_usd
            if entry_cost_usd <= 0.0 and rt_cost_usd > (exit_cost_usd + settle_fee_usd):
                entry_cost_usd = max(0.0, rt_cost_usd - exit_cost_usd - settle_fee_usd - addon_cost_usd)

            net_pnl = _opt_f(rec.get("final_net_pnl_usd"))
            if net_pnl is None:
                net_pnl = _opt_f(rec.get("net_pnl_usd"))
                if net_pnl is not None and act == "SETTLEMENT_CLOSE":
                    net_pnl = round(net_pnl - entry_cost_usd, 4)
            if net_pnl is not None and has_trims:
                net_pnl = round(net_pnl + _f(partial_acc.get("net_pnl")), 4)
            funding_pnl = _first_opt_f(rec.get("funding_pnl_usd"), rec.get("funding_usd"))
            if partial_acc and partial_acc.get("has_funding", 0.0) > 0.0:
                funding_pnl = round(_f(funding_pnl) + _f(partial_acc.get("funding_pnl")), 4)
            basis_pnl = _first_opt_f(rec.get("basis_pnl_usd"), rec.get("pair_pnl_usd"), rec.get("price_pnl_usd"))
            if partial_acc and partial_acc.get("has_basis", 0.0) > 0.0:
                basis_pnl = round(_f(basis_pnl) + _f(partial_acc.get("basis_pnl")), 4)
            settlement_pnl = _opt_f(rec.get("settlement_capture_usd"))
            if settlement_pnl is None:
                settlement_pnl = _opt_f(rec.get("bounce_pnl_usd"))
            if net_pnl is None and funding_pnl is not None:
                net_pnl = round(funding_pnl + _f(basis_pnl) - rt_cost_usd, 4)
            elif net_pnl is None and rt_cost_usd > 0.0 and strategy == "spot_perp_paper":
                # Recover net_pnl_usd for legacy spot_perp parquet rows that recorded costs without final_net_pnl_usd
                net_pnl = round(_f(funding_pnl) + _f(basis_pnl) - rt_cost_usd, 4)
            if net_pnl is not None:
                if funding_pnl is None and basis_pnl is None and settlement_pnl is None:
                    if strategy == "stat_arb_paper":
                        # Legacy pre-PR-#90 Stat-Arb rows omitted funding_pnl_usd; gross PnL is pair price spread, not funding.
                        basis_pnl = round(net_pnl + rt_cost_usd, 4)
                        funding_pnl = 0.0
                    else:
                        funding_pnl = round(net_pnl + rt_cost_usd, 4)
                elif basis_pnl is None and settlement_pnl is None and funding_pnl is not None:
                    # Recover price/pair PnL for strategies (e.g. stat_arb_paper) that only emit final_net_pnl_usd + funding_pnl_usd
                    basis_pnl = round((net_pnl + rt_cost_usd) - funding_pnl, 4)

            # On SETTLEMENT_CLOSE rows, settlement_capture_usd aliases pure funding_pnl_usd (since PR #124).
            # Only add settlement_pnl when funding_pnl is absent/zero (preserving legacy pre-PR #124 rows).
            collateral_yield_pnl = _first_opt_f(
                rec.get("collateral_yield_usd"),
                rec.get("cum_collateral_yield_usd"),
                rec.get("staking_yield_usd"),
            )
            eff_settlement_pnl = (
                0.0
                if (act == "SETTLEMENT_CLOSE" and funding_pnl is not None and abs(funding_pnl) > 1e-9)
                else _f(settlement_pnl)
            )
            base_gross_alpha = _f(funding_pnl) + _f(basis_pnl) + eff_settlement_pnl + _f(collateral_yield_pnl)
            if (
                strategy == "spot_perp_paper"
                and net_pnl is not None
                and collateral_yield_pnl is None
                and (funding_pnl is not None or basis_pnl is not None)
            ):
                yield_residual = round((net_pnl + rt_cost_usd) - base_gross_alpha, 4)
                if abs(yield_residual) > 1e-4:
                    collateral_yield_pnl = yield_residual
                    base_gross_alpha += yield_residual
            gross_alpha = round(base_gross_alpha, 4)

            open_entry_fee = _opt_f(prev_open.get("entry_fee_usd"))
            open_entry_slip = _opt_f(prev_open.get("entry_slippage_usd"))
            close_entry_fee = _opt_f(rec.get("entry_fee_usd"))
            close_entry_slip = _opt_f(rec.get("entry_slippage_usd"))
            if has_trims:
                entry_fee = _first_opt_f(open_entry_fee, close_entry_fee)
                entry_slip = _first_opt_f(open_entry_slip, close_entry_slip)
            else:
                entry_fee = _first_opt_f(close_entry_fee, open_entry_fee)
                entry_slip = _first_opt_f(close_entry_slip, open_entry_slip)
            exit_fee = _first_opt_f(rec.get("exit_fee_usd"), rec.get("fee_usd"))
            exit_slip = _first_opt_f(rec.get("exit_slippage_usd"), rec.get("slippage_usd"))
            if partial_acc and partial_acc.get("has_slip", 0.0) > 0.0:
                exit_slip = round(_f(exit_slip) + _f(partial_acc.get("exit_slip")), 4)
            if partial_acc and partial_acc.get("has_fee", 0.0) > 0.0 and exit_fee is not None:
                exit_fee = round(exit_fee + _f(partial_acc.get("exit_fee")), 4)
            if (not has_trims) and close_entry_fee is not None:
                eff_entry_cap = abs(close_entry_fee) + abs(_f(close_entry_slip))
                if eff_entry_cap > 0.0:
                    entry_cost_usd = eff_entry_cap
            if entry_fee is None:
                entry_fee = round(max(0.0, entry_cost_usd - _f(entry_slip)), 4) if entry_slip is not None else round(entry_cost_usd, 4)
            if entry_slip is None:
                entry_slip = round(max(0.0, entry_cost_usd - entry_fee), 4)
            if exit_fee is None:
                exit_fee = round(max(0.0, exit_cost_usd - _f(exit_slip)), 4) if exit_slip is not None else round(exit_cost_usd, 4)
            if exit_slip is None:
                exit_slip = round(max(0.0, exit_cost_usd - exit_fee), 4)

            rt_cost_rounded = round(rt_cost_usd, 4)
            settle_rounded = round(settle_fee_usd, 4) if settle_fee_usd > 0.0 else 0.0
            entry_fee = round(max(0.0, entry_fee), 4)
            entry_slip = round(max(0.0, entry_slip), 4)
            exit_fee = round(max(0.0, exit_fee), 4)
            exit_slip = round(max(0.0, exit_slip), 4)
            known_cost_sum = round(entry_fee + exit_fee + entry_slip + exit_slip + settle_rounded, 4)
            if known_cost_sum > rt_cost_rounded + 1e-4 and rt_cost_rounded > 0.0:
                avail_entry = max(0.0, round(rt_cost_rounded - exit_fee - exit_slip - settle_rounded, 4))
                cur_entry_tot = entry_fee + entry_slip
                if cur_entry_tot > avail_entry and cur_entry_tot > 0.0:
                    ratio_e = avail_entry / cur_entry_tot
                    entry_fee = round(entry_fee * ratio_e, 4)
                    entry_slip = round(max(0.0, avail_entry - entry_fee), 4)
                known_cost_sum = round(entry_fee + exit_fee + entry_slip + exit_slip + settle_rounded, 4)
                if known_cost_sum > rt_cost_rounded + 1e-4:
                    avail_exit = max(0.0, round(rt_cost_rounded - entry_fee - entry_slip - settle_rounded, 4))
                    cur_exit_tot = exit_fee + exit_slip
                    if cur_exit_tot > 0.0:
                        ratio_x = avail_exit / cur_exit_tot
                        exit_fee = round(exit_fee * ratio_x, 4)
                        exit_slip = round(max(0.0, avail_exit - exit_fee), 4)
                    known_cost_sum = round(entry_fee + exit_fee + entry_slip + exit_slip + settle_rounded, 4)
            rebalance_or_other_fee = round(max(0.0, rt_cost_rounded - known_cost_sum), 4)

            modeled_rt_bps = _opt_f(rec.get("modeled_rt_bps") or prev_open.get("modeled_rt_bps"))
            realized_rt_bps = round((rt_cost_rounded / notional) * 1e4, 2) if notional > 0 else None
            if notional > 0 and realized_rt_bps is not None:
                entry_cost_eff_usd = round(entry_fee + entry_slip, 4)
                exit_cost_eff_usd = round(exit_fee + exit_slip, 4)
                entry_cost_bps = round((entry_cost_eff_usd / notional) * 1e4, 2)
                exit_cost_bps = round((exit_cost_eff_usd / notional) * 1e4, 2)
                if rebalance_or_other_fee > 0.0 or settle_rounded > 0.0:
                    rebalance_bps: float | None = round(max(0.0, realized_rt_bps - entry_cost_bps - exit_cost_bps), 2)
                else:
                    rebalance_bps = 0.0
                    bps_diff = round(realized_rt_bps - (entry_cost_bps + exit_cost_bps), 2)
                    if abs(bps_diff) <= 0.02 and bps_diff != 0.0:
                        if exit_cost_bps > 0.0 or entry_cost_bps == 0.0:
                            exit_cost_bps = round(max(0.0, exit_cost_bps + bps_diff), 2)
                        else:
                            entry_cost_bps = round(max(0.0, entry_cost_bps + bps_diff), 2)
            else:
                entry_cost_bps = None
                exit_cost_bps = None
                rebalance_bps = None

            raw_reason = _clean_str(rec.get("exit_reason"), rec.get("reason"), default="exit")
            canon_exit = normalize_exit_reason(raw_reason)
            paid_back_raw = rec.get("paid_back")
            if paid_back_raw is None or (isinstance(paid_back_raw, float) and math.isnan(paid_back_raw)):
                paid_back = bool(net_pnl is not None and net_pnl > 0.0)
            else:
                paid_back = bool(paid_back_raw)

            exit_apr = _opt_f(
                rec["spread_apr_pct"]
                if rec.get("spread_apr_pct") is not None
                else rec.get("exit_mark_apr_pct")
            )
            entry_fixed_apr = _opt_f(
                rec["entry_fixed_apr_pct"]
                if rec.get("entry_fixed_apr_pct") is not None
                else prev_open.get("entry_fixed_apr_pct")
            )
            entry_apr = _first_opt_f(
                rec.get("entry_spread_apr_pct"),
                rec.get("entry_edge_apr_pct"),
                prev_open.get("entry_spread_apr_pct"),
                prev_open.get("entry_edge_apr_pct"),
                prev_open.get("entry_spread_apr"),
                None if strategy == "boros_paper" else entry_fixed_apr,
            )
            avg_apr = _opt_f(rec.get("avg_realized_spread_apr_pct"))
            if avg_apr is None and entry_apr is not None and exit_apr is not None:
                avg_apr = round(0.5 * (entry_apr + exit_apr), 2)

            # Use one entry-time horizon for the displayed payback, churn flag
            # and maturity check. Actual exit costs are only a legacy fallback.
            min_payback_h = _entry_payback_hours(
                rec.get("min_payback_hours_at_entry"), rec.get("entry_payback_hours"),
                prev_open.get("min_payback_hours_at_entry"),
            )
            if min_payback_h is None:
                min_payback_h = _compute_min_payback_hours(notional, rt_cost_usd, entry_apr)
            hold_to_payback = hold_hours / min_payback_h if (min_payback_h is not None and min_payback_h > 0.0) else None
            is_settlement_trade = act == "SETTLEMENT_CLOSE" or str(rec.get("sleeve") or "").strip().lower().startswith("settlement")
            is_scheduled_settlement_exit = bool(
                strategy == "micro_alpha_paper"
                and is_settlement_trade
                and (
                    "post_hour" in str(raw_reason or "").lower()
                    or "settlement" in str(raw_reason or "").lower()
                    or canon_exit in {"below_exit_threshold", "time_stop", "other"}
                )
            )
            premature_flag = bool(
                (not is_scheduled_settlement_exit)
                and hold_to_payback is not None
                and hold_to_payback < 0.25
                and (not paid_back)
                and canon_exit not in {
                    "stop_loss",
                    "basis_blowout",
                    "liquidation",
                    "missing_market",
                    "oracle_divergence",
                    "maturity",
                    "take_profit",
                }
            )
            exit_ewma_24h = _opt_f(rec.get("exit_ewma_24h_apr_pct") or rec.get("ewma_24h_apr_pct"))
            exit_cost_vs_bleed: float | None = None
            if notional > 0.0 and exit_cost_usd > 0.0 and exit_apr is not None and exit_apr < 0.0:
                daily_bleed = notional * (abs(exit_apr) / 100.0) / 365.0
                if daily_bleed > 1e-6:
                    exit_cost_vs_bleed = round(exit_cost_usd / daily_bleed, 2)

            # Event timing for :00 settlement sleeve only
            target_ev = rec.get("target_event_ts")
            if target_ev is None or (isinstance(target_ev, float) and math.isnan(target_ev)) or str(target_ev).strip() == "":
                target_ev = prev_open.get("target_event_ts")
            if isinstance(target_ev, (int, float)) and not isinstance(target_ev, bool) and math.isfinite(float(target_ev)) and float(target_ev) > 1e9:
                target_ev = _fmt_utc(int(target_ev))
            opened_lag_sec = _opt_f(rec.get("opened_lag_sec"))
            if opened_lag_sec is None:
                opened_lag_sec = _opt_f(prev_open.get("opened_lag_sec"))
            if opened_lag_sec is None and open_ms > 0 and strategy == "micro_alpha_paper" and is_settlement_trade:
                # Signed distance to nearest :00 hour boundary (e.g. 12:59:30 -> -30.0s, 13:03:00 -> +180.0s)
                rem_ms = open_ms % 3_600_000
                nearest_hour = open_ms - rem_ms if rem_ms <= 1_800_000 else open_ms + (3_600_000 - rem_ms)
                opened_lag_sec = round((open_ms - nearest_hour) / 1000.0, 1)
                if target_ev is None:
                    target_ev = _fmt_utc(nearest_hour)
            avg_unhedged_beta = _opt_f(rec.get("avg_unhedged_beta_usd"))
            if avg_unhedged_beta is None:
                avg_unhedged_beta = _opt_f(prev_open.get("avg_unhedged_beta_usd"))
            if avg_unhedged_beta is None and strategy == "micro_alpha_paper" and is_settlement_trade:
                was_hedged = bool(rec.get("beta_hedged") or prev_open.get("beta_hedged"))
                if was_hedged:
                    h_ntl = max(0.0, _f(rec.get("hedge_notional_usd"), _f(prev_open.get("hedge_notional_usd"), 0.0)))
                    b_val = max(0.0, _f(rec.get("beta_value"), _f(prev_open.get("beta_value"), 1.0))) or 1.0
                    avg_unhedged_beta = round(abs(notional * b_val - h_ntl), 4)
                else:
                    avg_unhedged_beta = round(notional, 2)

            trade_dir = _clean_str(rec.get("direction"), rec.get("side"), prev_open.get("direction"), prev_open.get("side"), default="") or None
            trade_short_hl = (
                rec["short_hl"]
                if isinstance(rec.get("short_hl"), bool)
                else (prev_open["short_hl"] if isinstance(prev_open.get("short_hl"), bool) else None)
            )
            if trade_dir is None:
                if trade_short_hl is not None:
                    trade_dir = "short_hl" if trade_short_hl else "long_hl"
                elif strategy == "stat_arb_paper":
                    _sgn_a = _opt_f(rec["sign_a"] if rec.get("sign_a") is not None else prev_open.get("sign_a"))
                    if _sgn_a is not None and abs(_sgn_a) > 0.0:
                        trade_dir = "long_a_short_b" if _sgn_a > 0.0 else "short_a_long_b"
                elif strategy == "hip3_paper":
                    _ss = _clean_str(rec.get("short_symbol"), prev_open.get("short_symbol"), default="")
                    _ls = _clean_str(rec.get("long_symbol"), prev_open.get("long_symbol"), default="")
                    if _ss and _ls:
                        trade_dir = f"short_{_ss}/long_{_ls}"
                elif strategy == "listing_short_paper":
                    trade_dir = "short_listing/long_btc"
            trade_symbol = (
                _clean_str(
                    rec.get("symbol"),
                    rec.get("coin"),
                    rec.get("base_symbol"),
                    rec.get("pair_id"),
                    prev_open.get("symbol"),
                    prev_open.get("coin"),
                    prev_open.get("base_symbol"),
                    pair,
                    default="",
                )
                or pair
            )
            _s_dex_c = _clean_str(rec.get("short_dex"), prev_open.get("short_dex"), default="")
            _l_dex_c = _clean_str(rec.get("long_dex"), prev_open.get("long_dex"), default="")
            trade_venue = (
                _clean_str(
                    rec.get("venue"),
                    rec.get("cex_venue"),
                    rec.get("other_dex"),
                    prev_open.get("venue"),
                    prev_open.get("cex_venue"),
                    prev_open.get("other_dex"),
                    f"{_s_dex_c}/{_l_dex_c}" if (_s_dex_c and _l_dex_c) else "",
                    default="",
                )
                or ("boros" if strategy == "boros_paper" else "hyperliquid")
            )
            trade_market_id = _clean_str(rec.get("market_id"), prev_open.get("market_id"), default="") or None
            trade_rem_days = _opt_f(rec.get("days_to_maturity"))
            trade_borrow_apr = _opt_f(
                rec["borrow_apr_pct"]
                if rec.get("borrow_apr_pct") is not None
                else prev_open.get("borrow_apr_pct")
            )
            trade_qualifier: str | None = None
            if strategy == "boros_paper" and trade_market_id:
                trade_qualifier = trade_market_id
            elif strategy == "micro_alpha_paper":
                slv_q = _clean_str(rec.get("sleeve"), default="")
                if slv_q:
                    trade_qualifier = slv_q
            explicit_tid = _clean_str(rec.get("trade_id"), default="")
            trade_id = explicit_tid or make_trade_id(
                canon_sid,
                pair,
                open_ms if open_ms > 0 else None,
                fallback_ts_ms=ts_ms,
                qualifier=trade_qualifier,
            )
            # Build entry_decision_audit for closed trade (use _first_opt_f to avoid truthy pandas NaN traps)
            eda_spot = _first_opt_f(rec.get("spot_apr_at_entry"), prev_open.get("spot_apr_at_entry"), entry_apr)
            eda_ewma24 = _first_opt_f(
                rec.get("ewma_24h_apr_at_entry"),
                rec.get("entry_ewma_apr_pct"),
                prev_open.get("ewma_24h_apr_at_entry"),
                prev_open.get("entry_ewma_apr"),
            )
            eda_ewma7d = _first_opt_f(rec.get("ewma_7d_apr_at_entry"), prev_open.get("ewma_7d_apr_at_entry"))
            eda_sig_src = _clean_str(rec.get("signal_source"), prev_open.get("signal_source"), default="")
            if not eda_sig_src:
                if strategy == "boros_paper":
                    eda_sig_src = "ewma_72h_floating" if (eda_ewma24 is not None and eda_spot is not None and abs(eda_ewma24 - eda_spot) > 1e-4) else "spot_1h_funding"
                elif strategy == "stat_arb_paper":
                    eda_sig_src = "zscore_pairs"
                elif strategy == "micro_alpha_paper":
                    eda_sig_src = "settlement_00" if is_settlement_trade else "h2_liq_wall"
                elif strategy == "xsec_alpha_paper":
                    eda_sig_src = "xsec_24h_btc_resid_rev"
                elif strategy == "xs_funding_shock_paper":
                    eda_sig_src = "xs_funding_shock_8h_168h"
                elif strategy == "xs_session_vol_paper":
                    eda_sig_src = "xs_us_session_14d_vol_surge_12h"
                elif strategy == "xs_clv_pressure_paper":
                    eda_sig_src = "xs_clv_14d_rank"
                elif strategy == "xs_funding_vr_paper":
                    eda_sig_src = "xs_nfrc_30d_var_ratio_14d"
                elif strategy.startswith("xs_"):
                    eda_sig_src = strategy
                elif strategy == "listing_short_paper":
                    eda_sig_src = "listing_short_vol20m_btc15"
                elif strategy == "promoted_alpha_pool_paper":
                    eda_sig_src = "promoted_neutral_alpha_pool_8feat"
                else:
                    eda_sig_src = "ewma_funding_spread" if eda_ewma24 is not None else "spot_1h_funding"
            eda_cap_mult = _first_opt_f(rec.get("capital_lock_multiplier"), prev_open.get("capital_lock_multiplier"))
            if eda_cap_mult is None:
                o_spot_l = max(0.0, _f(prev_open.get("spot_notional_usd")))
                o_marg_l = max(0.0, _f(prev_open.get("margin_locked_usd")))
                if o_spot_l + o_marg_l > 0.0 and notional > 0.0:
                    eda_cap_mult = round((o_spot_l + o_marg_l) / notional, 3)
                elif strategy == "spot_perp_paper":
                    eda_cap_mult = 1.43
                elif strategy == "boros_paper":
                    eda_cap_mult = 0.25
                else:
                    eda_cap_mult = 1.0
            eda_locked_roe = _first_opt_f(
                rec.get("locked_roe_at_entry_pct"),
                rec.get("gross_locked_roe_apr_pct"),
                prev_open.get("locked_roe_at_entry_pct"),
            )
            if eda_locked_roe is None and entry_apr is not None and eda_cap_mult > 0.0:
                eff_entry_apr = (
                    -entry_apr
                    if (
                        strategy == "micro_alpha_paper"
                        and is_settlement_trade
                        and str(trade_dir or "").strip().lower() == "long"
                        and entry_apr < 0.0
                    )
                    else entry_apr
                )
                eda_locked_roe = round(eff_entry_apr / eda_cap_mult, 2)
            eda_bench_t0 = _first_opt_f(
                rec.get("benchmark_tier0_apr_at_entry"),
                prev_open.get("benchmark_tier0_apr_at_entry"),
            )
            if eda_bench_t0 is None:
                eda_bench_t0 = round(tier0_apr, 2)
            eda_excess_roe = round(eda_locked_roe - eda_bench_t0, 2) if eda_locked_roe is not None else None
            eda_ttm_h = _first_opt_f(rec.get("hours_to_maturity_at_entry"), prev_open.get("hours_to_maturity_at_entry"))
            if eda_ttm_h is None and strategy == "boros_paper" and trade_rem_days is not None:
                eda_ttm_h = round(max(0.0, trade_rem_days * 24.0 + hold_hours), 2)
            eda_pb_exceeds = bool(
                eda_ttm_h is not None and eda_ttm_h > 0.0 and min_payback_h is not None and min_payback_h > eda_ttm_h
            )

            closed_rows.append(
                {
                    "trade_id": trade_id,
                    "strategy": strategy,
                    "strategy_id": canon_sid,
                    "mode": s_mode,
                    "build_sha": _clean_str(rec.get("build_sha"), prev_open.get("build_sha"), st_sha, default="") or None,
                    "config_hash": _clean_str(rec.get("config_hash"), prev_open.get("config_hash"), st_cfg_hash, default="") or None,
                    "status": "closed",
                    "pair": pair,
                    "symbol": trade_symbol,
                    "venue": trade_venue,
                    "legs": legs,
                    **({"direction": trade_dir} if trade_dir is not None else {}),
                    **({"short_hl": trade_short_hl} if trade_short_hl is not None else {}),
                    **({"borrow_apr_pct": round(trade_borrow_apr, 4)} if trade_borrow_apr is not None else {}),
                    **({"market_id": trade_market_id} if trade_market_id is not None else {}),
                    **({"entry_fixed_apr_pct": round(entry_fixed_apr, 4)} if entry_fixed_apr is not None else {}),
                    **({"days_to_maturity": round(trade_rem_days, 4)} if trade_rem_days is not None else {}),
                    "opened_at": _fmt_utc(open_ms) if open_ms > 0 else None,
                    "opened_at_ms": open_ms if open_ms > 0 else None,
                    "closed_at": _fmt_utc_or_norm(ts_ms, rec.get("observed_at_utc")),
                    "closed_at_ms": ts_ms,
                    "hold_hours": round(hold_hours, 2),
                    "notional_usd": round(notional, 2),
                    "entry_spread_apr": round(entry_apr, 2) if entry_apr is not None else None,
                    "avg_realized_spread_apr": round(avg_apr, 2) if avg_apr is not None else None,
                    "exit_spread_apr": round(exit_apr, 2) if exit_apr is not None else None,
                    "entry_cost_bps": entry_cost_bps,
                    "exit_cost_bps": exit_cost_bps,
                    "rebalance_cost_bps": rebalance_bps,
                    "round_trip_cost_usd": rt_cost_rounded,
                    "gross_alpha_usd": gross_alpha,
                    "funding_pnl_usd": round(funding_pnl, 4) if funding_pnl is not None else 0.0,
                    "basis_pnl_usd": round(basis_pnl, 4) if basis_pnl is not None else 0.0,
                    "basis_or_pair_pnl_usd": round(basis_pnl, 4) if basis_pnl is not None else 0.0,
                    **(
                        {"collateral_yield_usd": round(collateral_yield_pnl, 4)}
                        if (collateral_yield_pnl is not None and abs(collateral_yield_pnl) > 1e-6)
                        else {}
                    ),
                    "settlement_capture_usd": round(settlement_pnl, 4) if settlement_pnl is not None else 0.0,
                    "costs_breakdown_usd": {
                        "entry_fee": entry_fee,
                        "exit_fee": exit_fee,
                        "entry_slippage": entry_slip,
                        "exit_slippage": exit_slip,
                        **({"settle_fee": settle_rounded} if settle_rounded > 0.0 else {}),
                        **({"rebalance_or_other_fee": rebalance_or_other_fee} if rebalance_or_other_fee > 0.0 else {}),
                    },
                    "slippage_audit_bps": {
                        "modeled_rt_bps": modeled_rt_bps,
                        "realized_rt_bps": realized_rt_bps,
                    },
                    "net_pnl_usd": round(net_pnl, 4) if net_pnl is not None else None,
                    "payback_achieved": paid_back,
                    "exit_reason": canon_exit,
                    "exit_reason_raw": raw_reason,
                    "entry_decision_audit": {
                        "signal_source": eda_sig_src,
                        "spot_apr_at_entry": round(eda_spot, 2) if eda_spot is not None else None,
                        "ewma_24h_apr_at_entry": round(eda_ewma24, 2) if eda_ewma24 is not None else None,
                        "ewma_7d_apr_at_entry": round(eda_ewma7d, 2) if eda_ewma7d is not None else None,
                        "capital_lock_multiplier": round(eda_cap_mult, 3),
                        "locked_roe_at_entry_pct": round(eda_locked_roe, 2) if eda_locked_roe is not None else None,
                        "benchmark_tier0_apr_at_entry": round(eda_bench_t0, 2),
                        "excess_roe_at_entry_pct": eda_excess_roe,
                        "hours_to_maturity_at_entry": round(eda_ttm_h, 2) if eda_ttm_h is not None else None,
                        "payback_exceeds_maturity": eda_pb_exceeds,
                    },
                    "exit_diagnostics": {
                        "min_payback_hours_at_entry": min_payback_h,
                        "hold_to_payback_ratio": round(hold_to_payback, 4) if hold_to_payback is not None else None,
                        "premature_exit_flag": premature_flag,
                        "entry_signal_ewma_apr": _opt_f(rec.get("entry_ewma_apr_pct") or prev_open.get("entry_ewma_apr") or entry_apr),
                        "exit_spot_apr": round(exit_apr, 2) if exit_apr is not None else None,
                        "exit_ewma_24h_apr": exit_ewma_24h,
                        "exit_cost_vs_24h_bleed_ratio": exit_cost_vs_bleed,
                    },
                    "event_timing": {
                        "target_event_ts": target_ev,
                        "opened_lag_sec": opened_lag_sec,
                        "avg_unhedged_beta_usd": avg_unhedged_beta,
                    },
                    "post_exit_counterfactual": {
                        "would_have_earned_4h_usd": _opt_f(rec.get("would_have_earned_4h_usd")),
                        "would_have_earned_24h_usd": _opt_f(rec.get("would_have_earned_24h_usd")),
                    },
                    "max_adverse_excursion_bps": _first_opt_f(
                        rec.get("mae_bps"),
                        rec.get("max_adverse_excursion_bps"),
                        prev_open.get("mae_bps"),
                        prev_open.get("max_adverse_excursion_bps"),
                    ),
                    "max_favorable_excursion_bps": _first_opt_f(
                        rec.get("mfe_bps"),
                        rec.get("max_favorable_excursion_bps"),
                        prev_open.get("mfe_bps"),
                        prev_open.get("max_favorable_excursion_bps"),
                    ),
                }
            )

    return _TradeHistory(closed_rows, partials_by_key, opened_ms)


def _extract_strategy_trades(
    data_root: Path,
    strategy: str,
    *,
    tier0_apr: float = 5.0,
    counterfactual_trades: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    folder = _STRATEGY_FOLDERS[strategy]
    st = _read_json(data_root / folder / "state.json") or {}
    canon_sid = canonical_strategy_id(strategy)
    history = _load_trade_history(data_root, strategy, tier0_apr, state=st)
    # Public callers disambiguate IDs and may mutate nested diagnostics. Apply
    # independent counterfactual updates only to their own copy of the journal.
    closed_rows = deepcopy(history.closed_rows)
    if counterfactual_trades:
        for row in closed_rows:
            closed_ms = row["closed_at_ms"]
            if closed_ms <= 0:
                continue
            key = _trade_counterfactual_key(canon_sid, row["pair"], closed_ms)
            cf = counterfactual_trades.get(key)
            if isinstance(cf, dict):
                post_exit = row["post_exit_counterfactual"]
                for field in post_exit:
                    if post_exit[field] is None:
                        post_exit[field] = _opt_f(cf.get(field))

    open_rows = _open_trade_rows(strategy, st, tier0_apr, history)
    # Deterministically disambiguate any legacy colliding trade_ids per strategy in stable row order
    # so both /api/v1/trades and /api/v1/trades/{trade_id}/timeline resolve identical IDs.
    _disambiguate_trade_ids([*closed_rows, *open_rows])
    return closed_rows, open_rows


def _diagnostic_trade_rows(
    data_root: Path,
    tier0_apr: float,
    overview: dict[str, Any],
    *,
    histories: dict[str, _TradeHistory] | None = None,
) -> list[dict[str, Any]]:
    """Read-only full ledger for health checks, independent of public API pagination."""
    rows: list[dict[str, Any]] = []
    for strategy, folder in _STRATEGY_FOLDERS.items():
        st = overview.get(strategy)
        if not isinstance(st, dict):
            st = _read_json(data_root / folder / "state.json") or {}
        history = histories.get(strategy) if histories is not None else None
        if history is None:
            history = _load_trade_history(data_root, strategy, tier0_apr, state=st)
        rows.extend(history.closed_rows)
        if strategy == "micro_alpha_paper":
            # Only INV-07 uses open positions from the trade ledger.
            rows.extend(_open_trade_rows(strategy, st, tier0_apr, history))
    return rows


def _disambiguate_trade_ids(rows: list[dict[str, Any]]) -> int:
    """Guarantee deterministic, stable unique ``trade_id`` values across extracted rows."""
    seen: dict[str, int] = {}
    disambiguated = 0
    for row in rows:
        raw_tid = str(row.get("trade_id") or "")
        if not raw_tid:
            continue
        cnt = seen.get(raw_tid, 0) + 1
        seen[raw_tid] = cnt
        if cnt > 1:
            row["trade_id"] = f"{raw_tid}~{cnt}"
            row["_trade_id_disambiguated"] = True
            disambiguated += 1
    return disambiguated
