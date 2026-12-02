"""Read-only Multi-Venue Cross-DEX Paper Tracker v2: Hyperliquid × Lighter × Extended.

Zero orders placed. Tracks real-time funding spread persistence, L2 VWAP execution cost,
dual-leg basis MTM, and cumulative fee-payback across Hyperliquid, Lighter, and Extended.

v2 Guardrails (derived from live Tick #2 diagnostics):
- **Persistence Gate** (`min_persistence_ticks=2`): avoids 1-tick funding spikes (like `NEAR`
  collapsing +25% -> +0.4% in 1.7h) by requiring consecutive qualifying ticks before opening.
- **Tight L2 & Basis Entry Gate** (`max_l2_slip_bps=5.0`, `min_exec_basis_bps=-3.0`): rejects
  thin books (`XMR` 11.6 bps slip / -$14.4 basis swing) and entries already underwater on L2.
- **H1 Basis + Carry Combo** (`combo_min_exec_basis_bps=+8.0`, `combo_min_apr_pct=12.0`):
  lower carry threshold when the *mark-capped* favorable basis already pays round-trip fees +
  slippage. The combo has its own persistence gate (`combo_min_persistence_ticks=2` spaced
  ticks at `combo_min_apr_pct`); set it to 1 to restore same-tick entry.
- **Multi-Venue** (`Lighter` + `Extended`): picks the best risk-adjusted venue per coin.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant import persistence_clock as pc
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection, update_position_excursion
from hl_quant.persistence_clock import streak_count, update_streak_map


NAV_GUARD_CONFIRM_MS = 3_600_000


@dataclass(frozen=True, slots=True)
class CrossDexPaperConfig:
    starting_capital_usd: float = 50_000.0
    max_slots: int = 5
    slot_notional_usd: float = 5_000.0  # per leg -> 2 legs = $10k gross per pair (<= 1.0x total)
    venue_margin_share: float = 0.50  # 50% of sleeve equity posted on HL cross-margin, 50% on counterparty DEX
    min_day_vol_usd: float = 500_000.0
    entry_apr_pct: float = 15.0  # open persistent carry pair when spread APR >= 15%
    exit_apr_pct: float = 5.0  # hysteresis exit when directional APR decays below 5%
    max_l2_slip_bps: float = 5.0  # tight L2 depth cap (blocks thin XMR/GRAM traps)
    min_exec_basis_bps: float = -3.0  # refuse entries heavily underwater on live L2 basis
    min_persistence_ticks: int = 2  # consecutive ticks >= entry_apr_pct required for pure carry
    max_breakeven_hours: float = 96.0  # reject pairs taking > 4 days to recover entry cost
    hl_fee_bps: float = 4.5  # HL Tier-0 taker fee (cross-DEX L2 entries cross the book)
    hl_maker_fee_bps: float = 1.5  # HL passive ALO maker fee
    use_hl_maker_fee: bool = False  # Live CLI sets True for passive HL ALO maker leg
    lighter_fee_bps: float = 0.0  # Lighter standard 0% fee
    extended_fee_bps: float = 2.0  # Extended conservative maker/taker fee
    bridge_drag_bps: float = 1.5  # amortized cross-DEX margin rebalance cost per entry
    min_other_oi_usd: float = 0.0  # Optional OI floor on other DEX leg (CLI sets 2_000_000.0)
    min_tick_interval_ms: int = 0  # 0 preserves hourly idempotency; >0 enables sub-hourly cadence
    max_missing_ticks: int = 3  # tolerate transient missing quotes before assuming delisting
    enable_extended: bool = True  # scan Extended alongside Lighter
    enable_basis_carry_combo: bool = True  # H1: immediate entry on favorable basis + positive carry
    combo_min_exec_basis_bps: float = 8.0
    combo_min_apr_pct: float = 12.0  # avoid low-carry majors that churn fees if structural basis never converges
    combo_max_hold_hours: float = 48.0  # time-stop if basis never converges once carry decays below exit_apr_pct
    min_hold_hours_before_soft_exit: float = 12.0  # avoid closing positive-carry slots prematurely before fee payback
    hard_flip_apr_pct: float = 0.0  # immediate/confirmed exit on negative funding flip; mild flips wait for confirmation
    emergency_flip_apr_pct: float = -25.0  # 1-tick immediate exit on deep negative funding flip
    hard_flip_confirm_ticks: int = 1  # consecutive negative-flip ticks when > emergency_flip_apr_pct
    payback_bleed_exit_cost_ratio: float = 0.0  # > 0 suppresses pre-payback negative-APR exit if 8h bleed < ratio * exit_cost
    exit_confirm_ticks: int = 1  # consecutive low/mildly-negative APR ticks before soft exit
    # Spaced ticks (>= combo_min_apr_pct) required before an H1 combo entry. The combo must not
    # bypass persistence: a one-tick basis/funding spike is exactly what the gate exists to filter.
    combo_min_persistence_ticks: int = 2
    min_streak_spacing_hours: float = 3.5  # streaks advance at most once per ~4h cron window
    # Reject entries where the L2 book mid basis and the mark basis disagree by more than this:
    # the ledger marks on mark_px, so a book-only edge (stale/async snapshot) never realizes.
    max_book_mark_divergence_bps: float = 6.0
    max_tick_nav_jump_pct: float = 8.0  # Bounded NAV sanity guard
    require_7d_hl_funding_stability: bool = False  # Reject 1-day HL altcoin spikes like XMR
    min_7d_hl_same_sign_share_pct: float = 55.0
    # Churn-killing breakeven & hysteresis parameters
    credit_entry_basis_in_breakeven: bool = True  # Live runner sets False to treat favorable entry basis as a free option
    funding_mean_reversion_discount: float = 0.0  # Live runner sets 0.35 to discount live spread APR in breakeven calc
    ewma_alpha: float = 0.35  # Per-pair EWMA spread smoothing across ticks
    use_ewma_entry_gate: bool = True  # Gate new entries on EWMA spread >= entry_apr_pct
    min_negative_exit_ticks: int = 2  # Confirm true negative-funding inversion (< exit_apr_pct) over >= 2 ticks
    switch_uplift_apr_pct: float = 25.0  # Post-payback opportunity switching minimum APR uplift
    switch_max_payback_hours: float = 24.0  # Post-payback opportunity switching max payback hours
    premium_contradiction_bps: float = 25.0  # Block entry if HL mark-oracle premium contradicts funding direction
    idle_cash_lending_apr_pct: float = 0.0  # Tier-0 USDC lending sweep APR on idle free cash
    blacklisted_pairs: tuple[str, ...] = ()
    enable_two_tier_exit_hysteresis: bool = False
    exit_ewma_apr_threshold: float = -5.0
    exit_ewma_half_life_hours: float = 12.0
    hysteresis_min_neg_hours: int = 3
    hysteresis_bleed_exit_cost_ratio: float = 0.35
    enable_maker_first_legging: bool = False

    @property
    def eff_hl_fee_bps(self) -> float:
        return self.hl_maker_fee_bps if self.use_hl_maker_fee else self.hl_fee_bps

    def other_fee_bps(self, dex: str) -> float:
        return self.lighter_fee_bps if dex == "lighter" else self.extended_fee_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_or_init_state(state_path: Path, cfg: CrossDexPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("spread_streaks", {})
        st.setdefault("combo_streaks", {})
        st.setdefault("ewma_apr_by_key", {})
        st.setdefault("nav_guard_triggers", 0)
        st.setdefault("nav_guard_triggered", False)
        st.setdefault("nav_guard_reason", "")
        st.setdefault("nav_guard_pending_ms", None)
        st.setdefault("nav_guard_pending_ret_pct", None)
        st.setdefault("last_risk_check_ms", 0)
        st.setdefault("last_clamped_ms", 0)
        st.setdefault("gate_rejections", {})
        st.setdefault("recent_gate_rejections", [])
        st.setdefault("last_idle_accrual_ms", int(st.get("last_tick_ms") or 0))
        st.setdefault("cum_idle_yield_usd", 0.0)
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "last_tick_ms": 0,
        "last_risk_check_ms": 0,
        "last_clamped_ms": 0,
        "last_idle_accrual_ms": 0,
        "positions": {},  # coin -> position dict
        "spread_streaks": {},  # "COIN@dex:dir" -> consecutive qualifying ticks
        "combo_streaks": {},  # same keys, threshold combo_min_apr_pct (H1 combo persistence)
        "ewma_apr_by_key": {},  # "COIN@dex:dir" -> smoothed EWMA spread APR (%)
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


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


def _estimate_exit_cost_usd(
    cfg: CrossDexPaperConfig,
    other_dex: str,
    hl_notional_usd: float,
    other_notional_usd: float,
    pos: dict[str, Any],
) -> float:
    """Exit fees + L2 slip (entry-observed) for unwinding both legs at current notional.

    ``entry_cost_usd`` / ``net_pnl_usd`` only include costs already paid; this estimates the second
    half of the round trip so the liquidation view of an open pair is not overstated.
    """
    slip_bps = float(pos.get("entry_l2_slip_bps", 0.0) or 0.0)
    exit_notional = 0.5 * (max(0.0, hl_notional_usd) + max(0.0, other_notional_usd))
    return exit_notional * (cfg.eff_hl_fee_bps + cfg.other_fee_bps(other_dex) + slip_bps) * 1e-4


def _pair_gross_notional_usd(pos: dict[str, Any]) -> float:
    hl_n = pos.get("hl_notional_usd")
    oth_n = pos.get("other_notional_usd")
    if hl_n is not None and oth_n is not None:
        return max(0.0, float(hl_n)) + max(0.0, float(oth_n))
    return 2.0 * max(0.0, float(pos.get("leg_notional_usd", 0.0)))


def settled_funding_by_position(
    client: Any,
    positions: dict[str, dict[str, Any]],
    symbols_of: Any,
    prev_ms: int,
    ts_ms: int,
    *,
    cap_hours: float | None = None,
    info_url: str = cds.HL_INFO_URL,
) -> dict[Any, float]:
    """Realized ``fundingHistory`` rate sums per ``(start, symbol)`` and ``symbol``.

    ``symbols_of(pos)`` yields the HL symbols to fetch for a position. Symbols missing from the
    result (no history / unsupported) fall back to the snapshot rate in the caller.
    """
    if client is None or prev_ms <= 0 or not positions:
        return {}
    from hl_quant.hl_spot_perp_arb import fetch_settled_funding_sum

    by_start: dict[int, set[str]] = {}
    for pos in positions.values():
        start = pc.position_accrual_start_ms(pos, prev_ms)
        if cap_hours is not None and cap_hours > 0:
            # Same window as the snapshot-rate fallback used for the other leg (dt_cap_h), so equal
            # legs keep cancelling after a long gap.
            start = max(start, ts_ms - int(cap_hours * 3_600_000))
        if start > 0 and (ts_ms // 3_600_000) - (start // 3_600_000) > 0:
            by_start.setdefault(start, set()).update(str(s) for s in symbols_of(pos) if s)
    out: dict[Any, float] = {}
    for start, syms in by_start.items():
        try:
            fetched = fetch_settled_funding_sum(
                client, sorted(syms), start + 1, ts_ms, info_url=info_url, max_window_hours=cap_hours
            )
            for sym, val in fetched.items():
                out[sym] = val
                out[(start, sym)] = val
        except Exception:  # noqa: BLE001 - fall back to snapshot-rate accrual
            continue
    return out


def run_cross_dex_paper_tick(
    client: httpx.Client,
    *,
    state_dir: Path,
    cfg: CrossDexPaperConfig = CrossDexPaperConfig(),
    now_ms: int | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    lighter_quotes: dict[str, cds.DexMarketQuote] | None = None,
    extended_quotes: dict[str, cds.DexMarketQuote] | None = None,
    book_fetcher: Any = None,
    exit_only: bool = False,
    info_url: str = cds.HL_INFO_URL,
) -> dict[str, Any]:
    """Run one idempotent Hyperliquid × Lighter × Extended L2 paper tick and update the ledger."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = int(state.get("last_tick_ms", 0))
    prev_risk_ms = int(state.get("last_risk_check_ms", 0) or 0)
    last_clamped_ms = int(state.get("last_clamped_ms", 0) or 0)
    if exit_only:
        same_prev_hour = prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
    elif int(cfg.min_tick_interval_ms) > 0:
        min_iv = int(cfg.min_tick_interval_ms)
        same_prev_hour = prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms - prev_ms) < min_iv)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < min_iv)
        )
    else:
        same_prev_hour = prev_ms > 0 and (ts_ms // 3_600_000) <= (prev_ms // 3_600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
        )
    if same_prev_hour or same_clamped_hour:
        pos_snap = state.get("positions") or {}
        gross_snap = round(sum(_pair_gross_notional_usd(p) for p in pos_snap.values()), 2)
        eq_snap = max(float(state["equity_usd"]), 1.0)
        return {
            "status": "duplicate_hour_skipped",
            "tick": {
                "ts_ms": ts_ms,
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "liquidation_equity_usd": state.get("liquidation_equity_usd", state["equity_usd"]),
                "active_pairs": len(pos_snap),
                "gross_notional_usd": gross_snap,
                "gross_leverage": round(gross_snap / eq_snap, 3),
                "tick_funding_usd": 0.0,
                "tick_basis_mtm_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "opened_count": 0,
                "closed_count": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "trades": [],
            "gated_stats": {},
            "markets_scanned": {},
        }

    hl_q = hl_quotes if hl_quotes is not None else cds.fetch_hyperliquid_quotes(client, info_url=info_url)
    lt_q = lighter_quotes if lighter_quotes is not None else cds.fetch_lighter_quotes(client)
    if extended_quotes is not None:
        ext_q = extended_quotes
    elif cfg.enable_extended and lighter_quotes is None:
        try:
            ext_q = cds.fetch_extended_quotes(client)
        except Exception:
            ext_q = {}
    else:
        ext_q = {}

    venue_quotes: dict[str, dict[str, cds.DexMarketQuote]] = {"lighter": lt_q}
    if ext_q:
        venue_quotes["extended"] = ext_q

    get_book = book_fetcher or (lambda dex, sym: cds.fetch_dex_l2_book(client, dex, sym, info_url=info_url))

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    prev_equity_start = float(state.get("equity_usd", cfg.starting_capital_usd))
    locked_notional_start = sum(_pair_gross_notional_usd(p) for p in positions.values())
    free_cash = max(0.0, prev_equity_start - locked_notional_start)
    last_idle_ms = int(state.get("last_idle_accrual_ms") or prev_ms)
    idle_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - last_idle_ms) / 3_600_000.0)) if last_idle_ms > 0 else 0.0
    tick_idle_yield_usd = 0.0
    if idle_dt_hours > 0.0 and cfg.idle_cash_lending_apr_pct > 0.0 and free_cash > 0.0:
        tick_idle_yield_usd = free_cash * (cfg.idle_cash_lending_apr_pct / 100.0 / cds.HOURS_PER_YEAR) * idle_dt_hours
    tick_funding_usd = 0.0
    tick_basis_mtm_usd = 0.0
    tick_costs_usd = 0.0
    trade_rows: list[dict[str, Any]] = []

    # 1. Mark-to-market & accrue funding on all currently open dual-leg pairs. The HL leg uses the
    # realized hourly settlements (``fundingHistory``) when live; snapshot rate x hours otherwise
    # (offline quotes, other venues, missing history) — a spike at tick time no longer stretches
    # over the whole 4h window.
    settled_hl = (
        settled_funding_by_position(
            client,
            positions,
            lambda p: [p.get("raw_hl_symbol") or p.get("coin")],
            prev_ms,
            ts_ms,
            cap_hours=dt_cap_h,
            info_url=info_url,
        )
        if hl_quotes is None
        else {}
    )
    for coin, pos in list(positions.items()):
        other_dex = str(pos.get("other_dex") or "lighter")
        h = hl_q.get(coin)
        oth = (venue_quotes.get(other_dex) or {}).get(coin)
        if not (h and oth):
            if prev_ms > 0:
                opened_ms_raw = int(pos.get("opened_ms") or 0)
                if opened_ms_raw > 0:
                    pos["hours_held"] = round(max(float(pos.get("hours_held", 0.0)), max(0.0, (ts_ms - opened_ms_raw) / 3_600_000.0)), 2)
                else:
                    pos["hours_held"] = round(float(pos.get("hours_held", 0.0)) + dt_hours, 2)
            continue
        hl_sgn = float(pos["hl_sign"])  # -1.0 = Short HL / Long Other; +1.0 = Long HL / Short Other
        oth_sgn = -hl_sgn
        notional = float(pos["leg_notional_usd"])

        prev_hl = float(pos["last_hl_px"])
        prev_oth = float(pos.get("last_other_px", pos.get("last_lt_px", oth.mark_px)))
        entry_hl = float(pos.get("entry_hl_px") or prev_hl)
        entry_oth = float(pos.get("entry_other_px") or pos.get("entry_lt_px") or prev_oth)
        hl_qty = float(pos.get("hl_qty") or (notional / entry_hl if entry_hl > 0 else 0.0))
        oth_qty = float(pos.get("other_qty") or (notional / entry_oth if entry_oth > 0 else 0.0))
        basis_pnl = hl_sgn * hl_qty * (h.mark_px - prev_hl) + oth_sgn * oth_qty * (oth.mark_px - prev_oth)

        # Accrue from this position's own clock: a tick skipped for a missing quote must not drop
        # the funding of that interval (the global clock already advanced past it).
        pos_prev_ms = pc.position_accrual_start_ms(pos, prev_ms)
        eff_start = max(pos_prev_ms, ts_ms - int(dt_cap_h * 3_600_000)) if dt_cap_h > 0 else pos_prev_ms
        pos_settled_hours = pc.settled_hours_between(pos_prev_ms, ts_ms, cap_hours=dt_cap_h) if prev_ms > 0 else 0.0
        pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - pos_prev_ms) / 3_600_000.0)) if pos_prev_ms > 0 else dt_hours
        pos["last_accrual_ms"] = ts_ms
        pos["raw_hl_symbol"] = str(pos.get("raw_hl_symbol") or h.raw_symbol or coin)
        raw_hl_sym = pos["raw_hl_symbol"]
        hl_notional = hl_qty * h.mark_px
        oth_notional = oth_qty * oth.mark_px
        settled_val = settled_hl.get((eff_start, raw_hl_sym), settled_hl.get(raw_hl_sym))
        hl_fund_pnl = (
            hl_notional * (-hl_sgn) * float(settled_val)
            if settled_val is not None
            else hl_notional * (-hl_sgn) * h.funding_rate_h * pos_settled_hours
        )
        oth_fund_pnl = oth_notional * (-oth_sgn) * oth.funding_rate_h * pos_settled_hours
        fund_pnl = hl_fund_pnl + oth_fund_pnl
        cum_hl_fund = float(pos.get("cum_hl_funding_usd", 0.0) or 0.0) + hl_fund_pnl
        cum_oth_fund = float(pos.get("cum_other_funding_usd", 0.0) or 0.0) + oth_fund_pnl

        pos["other_dex"] = other_dex
        pos["split_margin_leg_liquidated"] = False
        pos["cum_hl_funding_usd"] = round(cum_hl_fund, 4)
        pos["cum_other_funding_usd"] = round(cum_oth_fund, 4)
        pos["hl_qty"] = round(hl_qty, 8)
        pos["other_qty"] = round(oth_qty, 8)
        pos["hl_notional_usd"] = round(hl_notional, 2)
        pos["other_notional_usd"] = round(oth_notional, 2)
        pos["last_hl_px"] = h.mark_px
        pos["last_other_px"] = oth.mark_px
        if other_dex == "lighter":
            pos["last_lt_px"] = oth.mark_px  # legacy alias kept only for Lighter legs
        else:
            pos.pop("last_lt_px", None)
            pos.pop("entry_lt_px", None)
        pos["hours_held"] = round(float(pos.get("hours_held", 0.0)) + pos_dt_hours, 2)
        pos["cum_funding_usd"] = round(float(pos.get("cum_funding_usd", 0.0)) + fund_pnl, 4)
        pos["cum_basis_mtm_usd"] = round(float(pos.get("cum_basis_mtm_usd", 0.0)) + basis_pnl, 4)
        pos["live_spread_apr_pct"] = round((-hl_sgn) * (h.funding_apr_pct - oth.funding_apr_pct), 2)
        live_basis_bps = (-hl_sgn) * (h.mark_px - oth.mark_px) / oth.mark_px * 1e4 if oth.mark_px > 0 else 0.0
        pos["live_mark_basis_bps"] = round(live_basis_bps, 2)
        pos["net_pnl_usd"] = round(
            pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] - float(pos.get("cum_cost_usd", 0.0)),
            4,
        )
        update_position_excursion(pos, notional_usd=0.5 * (hl_notional + oth_notional), pnl_usd=pos["net_pnl_usd"])
        # Liquidation view: net PnL if both legs were closed now (fees + entry-observed L2 slip).
        est_exit_cost = _estimate_exit_cost_usd(cfg, other_dex, hl_notional, oth_notional, pos)
        pos["est_exit_cost_usd"] = round(est_exit_cost, 4)
        pos["liquidation_net_pnl_usd"] = round(pos["net_pnl_usd"] - est_exit_cost, 4)
        pos["payback_achieved"] = bool(
            (pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"]) >= (float(pos.get("cum_cost_usd", 0.0)) + est_exit_cost)
        )

        tick_funding_usd += fund_pnl
        tick_basis_mtm_usd += basis_pnl

    # Aggregate cross-margin pool solvency across ALL open pairs per venue (including held legs with
    # missing quotes valued at their last valid marks, and using actual remaining realized equity).
    venue_relief_by_coin: dict[str, float] = {}
    if positions:
        leg_mmr = 0.025
        post_mtm_eq_all = float(state.get("equity_usd", cfg.starting_capital_usd)) + tick_funding_usd + tick_basis_mtm_usd
        open_net_pnl_sum = 0.0
        hl_pnl_sum = 0.0
        hl_maint_sum = 0.0
        hl_losses: dict[str, float] = {}
        oth_by_venue: dict[str, list[tuple[str, dict[str, Any], float, float]]] = {}
        for c_k, p_v in positions.items():
            p_v["split_margin_leg_liquidated"] = False
            h_cur_px = float(p_v.get("last_hl_px") or p_v.get("entry_hl_px") or 0.0)
            o_cur_px = float(
                p_v.get("last_other_px")
                or p_v.get("last_lt_px")
                or p_v.get("entry_other_px")
                or p_v.get("entry_lt_px")
                or 0.0
            )
            ent_hl_p = float(p_v.get("entry_hl_px") or h_cur_px)
            ent_oth_p = float(p_v.get("entry_other_px") or p_v.get("entry_lt_px") or o_cur_px)
            hl_sgn_v = float(p_v.get("hl_sign", -1.0))
            notional_v = float(p_v.get("leg_notional_usd", cfg.slot_notional_usd) or 0.0)
            hl_q_v = float(p_v.get("hl_qty") or (notional_v / ent_hl_p if ent_hl_p > 0 else 0.0))
            oth_q_v = float(p_v.get("other_qty") or (notional_v / ent_oth_p if ent_oth_p > 0 else 0.0))
            hl_ntl_v = hl_q_v * h_cur_px if h_cur_px > 0 else float(p_v.get("hl_notional_usd") or notional_v)
            oth_ntl_v = oth_q_v * o_cur_px if o_cur_px > 0 else float(p_v.get("other_notional_usd") or notional_v)
            pair_cost = float(p_v.get("cum_cost_usd", 0.0) or 0.0)
            hl_leg_net = (
                hl_sgn_v * hl_q_v * (h_cur_px - ent_hl_p)
                + float(p_v.get("cum_hl_funding_usd", 0.0) or 0.0)
                - 0.5 * pair_cost
            )
            oth_leg_net = (
                (-hl_sgn_v) * oth_q_v * (o_cur_px - ent_oth_p)
                + float(p_v.get("cum_other_funding_usd", 0.0) or 0.0)
                - 0.5 * pair_cost
            )
            open_net_pnl_sum += hl_leg_net + oth_leg_net
            hl_pnl_sum += hl_leg_net
            hl_maint_sum += hl_ntl_v * leg_mmr
            if hl_leg_net < 0.0:
                hl_losses[c_k] = -hl_leg_net
            v_name = str(p_v.get("other_dex") or "lighter")
            oth_by_venue.setdefault(v_name, []).append((c_k, p_v, oth_leg_net, oth_ntl_v))

        realized_sleeve_eq = max(0.0, post_mtm_eq_all - open_net_pnl_sum)
        hl_pool_base = realized_sleeve_eq * cfg.venue_margin_share
        hl_pool_eq = hl_pool_base + hl_pnl_sum
        if hl_maint_sum > 0.0 and hl_pool_eq <= hl_maint_sum:
            for p_v in positions.values():
                p_v["split_margin_leg_liquidated"] = True
            hl_deficit = max(0.0, -hl_pool_eq)
            if hl_deficit > 0.0 and hl_losses:
                loss_tot = sum(hl_losses.values())
                for c_k, l_v in hl_losses.items():
                    venue_relief_by_coin[c_k] = venue_relief_by_coin.get(c_k, 0.0) + (
                        hl_deficit * (l_v / loss_tot) if loss_tot > 0 else 0.0
                    )

        oth_total_entry = sum(
            float(p_v.get("leg_notional_usd", 0.0) or 0.0)
            for pairs_v in oth_by_venue.values()
            for _, p_v, _, _ in pairs_v
        )
        oth_capital_budget = realized_sleeve_eq * max(0.0, 1.0 - cfg.venue_margin_share)
        for v_name, pairs_v in oth_by_venue.items():
            v_entry_sum = sum(float(p_v.get("leg_notional_usd", 0.0) or 0.0) for _, p_v, _, _ in pairs_v)
            v_share = (v_entry_sum / oth_total_entry) if oth_total_entry > 0.0 else 0.0
            v_pool_base = oth_capital_budget * v_share
            v_pnl_sum = sum(oth_leg_net for _, _, oth_leg_net, _ in pairs_v)
            v_maint_sum = sum(oth_ntl_v * leg_mmr for _, _, _, oth_ntl_v in pairs_v)
            v_pool_eq = v_pool_base + v_pnl_sum
            if v_maint_sum > 0.0 and v_pool_eq <= v_maint_sum:
                v_losses = {
                    c_k: -oth_leg_net
                    for c_k, _, oth_leg_net, _ in pairs_v
                    if oth_leg_net < 0.0
                }
                for c_k, _, _, _ in pairs_v:
                    positions[c_k]["split_margin_leg_liquidated"] = True
                v_deficit = max(0.0, -v_pool_eq)
                if v_deficit > 0.0 and v_losses:
                    v_loss_tot = sum(v_losses.values())
                    for c_k, l_v in v_losses.items():
                        venue_relief_by_coin[c_k] = venue_relief_by_coin.get(c_k, 0.0) + (
                            v_deficit * (l_v / v_loss_tot) if v_loss_tot > 0 else 0.0
                        )

    # 1b. Bounded NAV Sanity Guard (clamp anomalous single-tick MTM jump until >= 1h confirmation)
    prev_equity = float(state.get("equity_usd", cfg.starting_capital_usd))
    raw_tick_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_raw = state.get("nav_guard_pending_ms")
    nav_guard_pending: int | None = int(pending_raw) if pending_raw else None
    pending_ret_raw = state.get("nav_guard_pending_ret_pct")
    nav_guard_pending_ret: float | None = float(pending_ret_raw) if pending_ret_raw is not None else None
    jump_exceeded = (
        prev_ms > 0
        and prev_equity > 0
        and cfg.max_tick_nav_jump_pct > 0.0
        and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct
    )
    nav_guard_triggered = False
    nav_guard_reason = ""
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = nav_guard_pending_ret is None or (
            (raw_ret_pct * nav_guard_pending_ret) > 0.0
            and abs(raw_ret_pct - nav_guard_pending_ret)
            <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
        )
        if confirmed:
            nav_guard_reason = (
                f"Tick NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                "accepted as genuine"
            )
            nav_guard_pending = None
            nav_guard_pending_ret = None
            jump_exceeded = False
        else:
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 6)
    elif not jump_exceeded:
        nav_guard_pending = None
        nav_guard_pending_ret = None
    if jump_exceeded:
        if nav_guard_pending is None:
            nav_guard_pending = ts_ms
        if nav_guard_pending_ret is None:
            nav_guard_pending_ret = round(raw_ret_pct, 6)
        nav_guard_triggered = True
        nav_guard_reason = (
            f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
            f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamping MTM & freezing rebalance"
        )
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1
        positions = positions_backup
        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_idle_yield_usd = 0.0

    # 2. Exit pairs whose spread decayed below exit_apr_pct (or H1 combo once basis converged & carry low)
    closed_this_tick: set[str] = set()

    def _close_position(close_coin: str, reason: str) -> None:
        nonlocal tick_costs_usd, tick_basis_mtm_usd
        c_pos = positions[close_coin]
        c_dex = str(c_pos.get("other_dex") or "lighter")
        ch = hl_q.get(close_coin)
        c_oth = (venue_quotes.get(c_dex) or {}).get(close_coin)
        c_live_dir_apr = float(c_pos.get("live_spread_apr_pct", 0.0))
        notional = float(c_pos["leg_notional_usd"])
        hl_qty = float(c_pos.get("hl_qty") or 0.0)
        oth_qty = float(c_pos.get("other_qty") or 0.0)
        exit_notional = (
            0.5 * (hl_qty * ch.mark_px + oth_qty * c_oth.mark_px)
            if (ch and c_oth and hl_qty > 0 and oth_qty > 0)
            else notional
        )
        short_hl_exit = float(c_pos["hl_sign"]) > 0
        l2_slip = 2.0
        if ch and c_oth:
            hl_book_sym = str(c_pos.get("raw_hl_symbol") or ch.raw_symbol)
            hb, ha = get_book("hyperliquid", hl_book_sym)
            ob, oa = get_book(c_dex, c_oth.raw_symbol)
            _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                hb, ha, ob, oa, short_hl=short_hl_exit, clip_usd=exit_notional
            )
            l2_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 2.0)
        exit_cost_bps = cfg.eff_hl_fee_bps + cfg.other_fee_bps(c_dex) + l2_slip
        exit_cost_usd = exit_notional * exit_cost_bps * 1e-4
        if reason == "split_margin_leg_liquidation":
            relief = float(venue_relief_by_coin.get(close_coin, 0.0) or 0.0)
            if relief > 0.0:
                tick_basis_mtm_usd += relief
                c_pos["cum_basis_mtm_usd"] = round(float(c_pos.get("cum_basis_mtm_usd", 0.0)) + relief, 4)
        tick_costs_usd += exit_cost_usd
        c_pos["cum_cost_usd"] = round(float(c_pos.get("cum_cost_usd", 0.0)) + exit_cost_usd, 4)
        final_net = round(c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"] - c_pos["cum_cost_usd"], 4)
        state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
        paid_back_ok = (c_pos["cum_funding_usd"] + c_pos["cum_basis_mtm_usd"]) >= c_pos["cum_cost_usd"]
        if paid_back_ok:
            state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
        trade_rows.append(
            {
                "ts_ms": ts_ms,
                "action": "CLOSE",
                "coin": close_coin,
                "other_dex": c_dex,
                "entry_type": str(c_pos.get("entry_type", "carry_persistent")),
                "exit_reason": reason or "apr_decay",
                "reason": reason or "apr_decay",
                "direction": c_pos["direction"],
                "leg_notional_usd": notional,
                "spread_apr_pct": c_live_dir_apr,
                "l2_slip_bps": round(l2_slip, 2),
                "cost_usd": round(exit_cost_usd, 4),
                "round_trip_cost_usd": round(c_pos["cum_cost_usd"], 4),
                "hours_held": c_pos["hours_held"],
                "final_net_pnl_usd": final_net,
                "funding_pnl_usd": round(float(c_pos.get("cum_funding_usd", 0.0)), 4),
                "basis_pnl_usd": round(float(c_pos.get("cum_basis_mtm_usd", 0.0)), 4),
                "entry_spread_apr_pct": float(c_pos.get("entry_spread_apr_pct", 0.0)),
                "mae_bps": c_pos.get("mae_bps"),
                "mfe_bps": c_pos.get("mfe_bps"),
                "paid_back": paid_back_ok,
            }
        )
        positions.pop(close_coin, None)
        closed_this_tick.add(close_coin)

    for coin in (list(positions.keys()) if not nav_guard_triggered else []):
        pos = positions[coin]
        other_dex = str(pos.get("other_dex") or "lighter")
        venue_online = bool(hl_q) and bool(venue_quotes.get(other_dex))
        h = hl_q.get(coin)
        oth = (venue_quotes.get(other_dex) or {}).get(coin)
        exit_reason = ""
        if bool(pos.get("split_margin_leg_liquidated")):
            should_exit = True
            exit_reason = "split_margin_leg_liquidation"
        elif not h or not oth:
            if not venue_online:
                # Venue feed outage: hold position untouched rather than force-closing on synthetic slippage.
                continue
            # Count missing observations in wall-clock ticks (>= 3.5 h apart), not invocations: manual
            # re-runs during a partial outage must not force-close a pair on synthetic slippage.
            pos["missing_streak"] = pc.advance_streak(pos.get("missing_streak"), qualifies=True, now_ms=ts_ms)
            missing_n = streak_count(pos["missing_streak"])
            pos["missing_quote_ticks"] = missing_n
            if missing_n < cfg.max_missing_ticks:
                continue
            should_exit = True
            exit_reason = "missing_market"
        else:
            pos["missing_quote_ticks"] = 0
            pos.pop("missing_streak", None)
            live_dir_apr = float(pos.get("live_spread_apr_pct", 0.0))
            live_basis = float(pos.get("live_mark_basis_bps", 0.0))
            hours_held = float(pos.get("hours_held", 0.0))
            is_combo = pos.get("entry_type") == "basis_carry_combo"
            leg_ntl_chk = float(pos.get("leg_notional_usd", cfg.slot_notional_usd))
            est_exit_chk = float(pos.get("est_exit_cost_usd") or (leg_ntl_chk * 0.00065))
            paid_back_now = bool(pos.get("payback_achieved", False))
            bleed_8h_usd = leg_ntl_chk * (abs(min(0.0, live_dir_apr)) / 100.0) * (8.0 / cds.HOURS_PER_YEAR)
            payback_lock_ok = paid_back_now or cfg.payback_bleed_exit_cost_ratio <= 0.0
            bleed_override = (
                cfg.payback_bleed_exit_cost_ratio > 0.0
                and live_dir_apr < 0.0
                and bleed_8h_usd > cfg.payback_bleed_exit_cost_ratio * est_exit_chk
            )
            hyst_dt_h = (
                max(0.0, (ts_ms - int(pos["_last_hyst_ms"])) / 3_600_000.0)
                if pos.get("_last_hyst_ms")
                else 1.0
            )
            pos["_last_hyst_ms"] = ts_ms
            alpha_12 = 1.0 - math.exp(-max(hyst_dt_h, 1.0) / max(cfg.exit_ewma_half_life_hours, 1.0))
            prev_ewma_12 = float(pos.get("ewma_12h_apr_pct", live_dir_apr))
            ewma_12h = alpha_12 * live_dir_apr + (1.0 - alpha_12) * prev_ewma_12
            pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
            if live_dir_apr < 0.0:
                step_h = max(hyst_dt_h, 1.0)
                pos["neg_carry_streak_hours"] = float(pos.get("neg_carry_streak_hours", 0.0)) + step_h
                pos["neg_carry_cum_bleed_usd"] = (
                    float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                    + leg_ntl_chk * (abs(live_dir_apr) / 100.0) * (step_h / cds.HOURS_PER_YEAR)
                )
            else:
                pos["neg_carry_streak_hours"] = 0.0
                pos["neg_carry_cum_bleed_usd"] = 0.0
            if live_dir_apr <= cfg.emergency_flip_apr_pct:
                should_exit = True
                exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
            elif cfg.enable_two_tier_exit_hysteresis and live_dir_apr <= 0.0:
                hyst_bleed_hit = (
                    float(pos.get("neg_carry_streak_hours", 0.0)) >= float(cfg.hysteresis_min_neg_hours)
                    and float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                    >= cfg.hysteresis_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                )
                hyst_ewma_hit = (
                    ewma_12h < cfg.exit_ewma_apr_threshold
                    and hours_held >= float(cfg.hysteresis_min_neg_hours)
                )
                should_exit = bool(hyst_bleed_hit or hyst_ewma_hit)
                if should_exit:
                    exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
            elif live_dir_apr <= cfg.hard_flip_apr_pct:
                pos["hard_flip_streak"] = pc.advance_streak(
                    pos.get("hard_flip_streak"),
                    qualifies=True,
                    now_ms=ts_ms,
                    min_spacing_hours=cfg.min_streak_spacing_hours,
                )
                should_exit = streak_count(pos["hard_flip_streak"]) >= max(1, cfg.hard_flip_confirm_ticks)
                if should_exit:
                    exit_reason = f"hard_flip({live_dir_apr:+.1f}%)"
            elif live_dir_apr < cfg.exit_apr_pct:
                pos.pop("hard_flip_streak", None)
                pos["low_apr_streak"] = pc.advance_streak(
                    pos.get("low_apr_streak"),
                    qualifies=True,
                    now_ms=ts_ms,
                    min_spacing_hours=cfg.min_streak_spacing_hours,
                )
                req_low_ticks = (
                    max(1, cfg.exit_confirm_ticks, cfg.min_negative_exit_ticks)
                    if cfg.exit_apr_pct <= 0.0
                    else max(1, cfg.exit_confirm_ticks)
                )
                confirm_ok = streak_count(pos["low_apr_streak"]) >= req_low_ticks
                if is_combo:
                    should_exit = confirm_ok and (live_basis <= 1.0 or hours_held >= cfg.combo_max_hold_hours)
                    if should_exit:
                        exit_reason = (
                            f"combo_converged({live_basis:+.1f}bps)"
                            if live_basis <= 1.0
                            else f"combo_max_hold({hours_held:.1f}h)"
                        )
                else:
                    neg_unblocked = live_dir_apr < 0.0 and cfg.payback_bleed_exit_cost_ratio <= 0.0
                    should_exit = confirm_ok and (
                        (payback_lock_ok and (hours_held >= cfg.min_hold_hours_before_soft_exit or neg_unblocked))
                        or bleed_override
                    )
                    if should_exit:
                        exit_reason = f"apr_decay({live_dir_apr:+.1f}%)"
            else:
                pos.pop("hard_flip_streak", None)
                pos.pop("low_apr_streak", None)
                should_exit = False
        if should_exit:
            _close_position(coin, exit_reason or "apr_decay")

    # 3. Scan multi-venue opportunities (Lighter + Extended) and update persistence streaks
    cand_frames: list[pd.DataFrame] = []
    for dex_name, v_q in venue_quotes.items():
        if not v_q:
            continue
        df_v = cds.scan_cross_dex_opportunities(
            hl_q,
            v_q,
            min_day_vol_usd=cfg.min_day_vol_usd,
            round_trip_fee_bps=2.0 * (cfg.eff_hl_fee_bps + cfg.other_fee_bps(dex_name)),
            bridge_rebalance_drag_bps=cfg.bridge_drag_bps,
        )
        if not df_v.empty:
            cand_frames.append(df_v)

    all_opps = (
        pd.concat(cand_frames, ignore_index=True).sort_values("spread_apr_pct", ascending=False)
        if cand_frames
        else pd.DataFrame()
    )

    ewma_apr_by_key: dict[str, float] = dict(state.get("ewma_apr_by_key") or {})
    qualifying_keys: list[str] = []
    if not all_opps.empty:
        alpha = max(0.05, min(1.0, float(cfg.ewma_alpha)))
        for r in all_opps.itertuples(index=False):
            key = f"{r.coin}@{r.other_dex}:{r.direction}"
            live_r_apr = float(r.spread_apr_pct)
            if not nav_guard_triggered:
                prev_ewma = ewma_apr_by_key.get(key)
                ewma_val = live_r_apr if prev_ewma is None else (alpha * live_r_apr + (1.0 - alpha) * float(prev_ewma))
                ewma_apr_by_key[key] = round(ewma_val, 4)
            else:
                ewma_val = float(ewma_apr_by_key.get(key, live_r_apr))
            eff_gate_apr = ewma_val if cfg.use_ewma_entry_gate else live_r_apr
            if live_r_apr >= cfg.entry_apr_pct and eff_gate_apr >= cfg.entry_apr_pct:
                qualifying_keys.append(key)
    state["ewma_apr_by_key"] = ewma_apr_by_key
    if nav_guard_triggered:
        new_streaks = dict(state.get("spread_streaks") or {})
        combo_streaks = dict(state.get("combo_streaks") or {})
    else:
        new_streaks = update_streak_map(
            state.get("spread_streaks") or {},
            qualifying_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["spread_streaks"] = new_streaks
        combo_keys: list[str] = []
        if cfg.enable_basis_carry_combo and not all_opps.empty:
            for r in all_opps.itertuples(index=False):
                if float(r.spread_apr_pct) >= cfg.combo_min_apr_pct:
                    combo_keys.append(f"{r.coin}@{r.other_dex}:{r.direction}")
        combo_streaks = update_streak_map(
            state.get("combo_streaks") or {},
            combo_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["combo_streaks"] = combo_streaks

    # 4. Evaluate candidates with Persistence Gate, Tight-L2 + Basis Gate, and H1 Basis+Carry Combo
    opened_coins: list[str] = []
    gated_stats = {
        "skipped_persistence": 0,
        "skipped_l2_slip": 0,
        "skipped_basis": 0,
        "skipped_breakeven": 0,
        "skipped_basis_source": 0,
        "skipped_7d_stability": 0,
        "skipped_ewma": 0,
        "skipped_premium_contradiction": 0,
        "skipped_oi": 0,
    }
    stability_cache: dict[str, tuple[float, float] | None] = {}
    has_paid_back_slot = any(bool(p.get("payback_achieved")) for p in positions.values())
    if (
        not exit_only
        and not nav_guard_triggered
        and not all_opps.empty
        and (len(positions) < cfg.max_slots or has_paid_back_slot)
    ):
        # Check top 30 candidates by spread UNIONED with any H1-combo candidates with strong favorable basis
        min_scan_apr = min(cfg.entry_apr_pct, cfg.combo_min_apr_pct) if cfg.enable_basis_carry_combo else cfg.entry_apr_pct
        elig_opps = all_opps[all_opps["spread_apr_pct"] >= min_scan_apr]
        top30 = elig_opps.head(30)
        if cfg.enable_basis_carry_combo and "favorable_basis_bps" in elig_opps.columns:
            combo_cands = elig_opps[
                (elig_opps["spread_apr_pct"] >= cfg.combo_min_apr_pct)
                & (elig_opps["favorable_basis_bps"] >= (cfg.combo_min_exec_basis_bps - 2.0))
            ]
            pool = pd.concat([top30, combo_cands], ignore_index=False)
            pool = pool[~pool.index.duplicated(keep="first")]
        else:
            pool = top30
        for r in pool.itertuples(index=False):
            if len(positions) >= cfg.max_slots and not any(
                bool(p.get("payback_achieved")) and not p.get("split_margin_leg_liquidated")
                for p in positions.values()
            ):
                break
            coin = str(r.coin)
            other_dex = str(r.other_dex)
            direction = str(r.direction)
            spread_apr = float(r.spread_apr_pct)
            if coin in positions or coin in closed_this_tick:
                continue
            cd_blacklist = {str(p).strip().lower() for p in cfg.blacklisted_pairs if str(p).strip()}
            if coin.lower() in cd_blacklist or f"{coin}@{other_dex}".lower() in cd_blacklist:
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="other", detail="blacklisted_pair")
                continue

            h = hl_q[coin]
            oth = venue_quotes[other_dex][coin]
            if cfg.min_other_oi_usd > 0.0:
                oth_oi = float(getattr(oth, "oi_usd", 0.0) or 0.0)
                if oth_oi > 0.0 and oth_oi < cfg.min_other_oi_usd:
                    gated_stats["skipped_oi"] += 1
                    continue
            short_hl = direction.startswith("Short HL")
            streak_key = f"{coin}@{other_dex}:{direction}"
            ewma_apr = float(ewma_apr_by_key.get(streak_key, spread_apr))
            streak = streak_count(new_streaks.get(streak_key))
            combo_streak = streak_count(combo_streaks.get(streak_key))

            # Predicted funding / mark-oracle premium contradiction guard
            if h.oracle_px is not None and h.oracle_px > 0:
                hl_prem_bps = (h.mark_px - h.oracle_px) / h.oracle_px * 1e4
                if (short_hl and hl_prem_bps < -cfg.premium_contradiction_bps) or (
                    (not short_hl) and hl_prem_bps > cfg.premium_contradiction_bps
                ):
                    gated_stats["skipped_premium_contradiction"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="basis_gate", detail=f"prem={hl_prem_bps:.1f}bps")
                    continue

            # Quick mark-basis pre-filter before hitting L2 endpoints if persistence not yet met
            # Same directional denominator as cds.favorable_basis_bps / compute_book_mid_basis_bps
            # (other venue when short HL, HL when long HL) so the two bases are comparable.
            mark_basis_dir = (h.mark_px - oth.mark_px) / oth.mark_px * 1e4 if short_hl else (oth.mark_px - h.mark_px) / h.mark_px * 1e4
            combo_persist_ok = combo_streak >= max(1, int(cfg.combo_min_persistence_ticks))
            could_be_combo = (
                cfg.enable_basis_carry_combo
                and spread_apr >= cfg.combo_min_apr_pct
                and combo_persist_ok
                and mark_basis_dir >= (cfg.combo_min_exec_basis_bps - 2.0)
            )
            passes_persist = spread_apr >= cfg.entry_apr_pct and streak >= cfg.min_persistence_ticks
            if not (passes_persist or could_be_combo):
                if spread_apr >= cfg.entry_apr_pct or (
                    cfg.enable_basis_carry_combo and spread_apr >= cfg.combo_min_apr_pct and not combo_persist_ok
                ):
                    gated_stats["skipped_persistence"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail=f"streak={streak}")
                continue

            hb, ha = get_book("hyperliquid", h.raw_symbol)
            ob, oa = get_book(other_dex, oth.raw_symbol)
            exec_basis, l2_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                hb, ha, ob, oa, short_hl=short_hl, clip_usd=cfg.slot_notional_usd
            )
            if (not full_ok or l2_slip is None or exec_basis is None or l2_slip > cfg.max_l2_slip_bps) and cfg.enable_maker_first_legging:
                if hb and ha and ob and oa:
                    hl_mid = 0.5 * (hb[0][0] + ha[0][0])
                    if hl_mid > 0.0:
                        if short_hl:
                            hl_exec, hl_filled = cds.compute_book_vwap(hb, cfg.slot_notional_usd)
                            oth_passive = ob[0][0]
                            if hl_exec is not None and hl_filled >= cfg.slot_notional_usd * 0.98 and oth_passive > 0.0:
                                maker_slip = max(0.0, (hl_mid - hl_exec) / hl_mid * 1e4)
                                if maker_slip <= cfg.max_l2_slip_bps:
                                    exec_basis = round((hl_exec - oth_passive) / oth_passive * 1e4, 4)
                                    l2_slip = round(maker_slip, 4)
                                    full_ok = True
                        else:
                            hl_exec, hl_filled = cds.compute_book_vwap(ha, cfg.slot_notional_usd)
                            oth_passive = oa[0][0]
                            if hl_exec is not None and hl_filled >= cfg.slot_notional_usd * 0.98 and oth_passive > 0.0:
                                maker_slip = max(0.0, (hl_exec - hl_mid) / hl_mid * 1e4)
                                if maker_slip <= cfg.max_l2_slip_bps:
                                    exec_basis = round((oth_passive - hl_exec) / hl_exec * 1e4, 4)
                                    l2_slip = round(maker_slip, 4)
                                    full_ok = True
            if not full_ok or l2_slip is None or exec_basis is None or l2_slip > cfg.max_l2_slip_bps:
                gated_stats["skipped_l2_slip"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="l2_slippage", detail=f"l2_slip={l2_slip}")
                continue

            book_mid_basis = cds.compute_book_mid_basis_bps(hb, ha, ob, oa, short_hl=short_hl)
            if book_mid_basis is None or abs(book_mid_basis - mark_basis_dir) > cfg.max_book_mark_divergence_bps:
                gated_stats["skipped_basis_source"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="book_mark_div", detail="book_mark_div")
                continue
            credited_basis = cds.credited_entry_basis_bps(exec_basis, mark_basis_dir)

            oth_fee = cfg.other_fee_bps(other_dex)
            venue_rt_fee_bps = 2.0 * (cfg.eff_hl_fee_bps + oth_fee) + cfg.bridge_drag_bps
            combo_basis_floor = max(cfg.combo_min_exec_basis_bps, venue_rt_fee_bps)
            is_h1_combo = (
                cfg.enable_basis_carry_combo
                and spread_apr >= cfg.combo_min_apr_pct
                and combo_persist_ok
                and credited_basis >= combo_basis_floor
            )
            if not is_h1_combo:
                if not passes_persist:
                    gated_stats["skipped_persistence"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail=f"streak={streak}")
                    continue
                if credited_basis < cfg.min_exec_basis_bps:
                    gated_stats["skipped_basis"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="basis_gate", detail=f"basis={credited_basis:.2f}bps")
                    continue

            one_way_fee = cfg.eff_hl_fee_bps + oth_fee
            entry_cost_bps = one_way_fee + cfg.bridge_drag_bps + l2_slip
            if cfg.use_ewma_entry_gate and not is_h1_combo and ewma_apr < cfg.entry_apr_pct:
                gated_stats["skipped_ewma"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="ewma_gate", detail=f"ewma={ewma_apr:.1f}%")
                continue
            if cfg.credit_entry_basis_in_breakeven:
                eff_exec_basis = (0.5 * credited_basis) if credited_basis > 0 else credited_basis
                basis_credit_bps = min(max(float(eff_exec_basis), -50.0), one_way_fee)
                est_rt_cost_bps = max(1.0, venue_rt_fee_bps + 1.0 * l2_slip - basis_credit_bps)
            else:
                adverse_basis_bps = min(0.0, float(credited_basis))
                est_rt_cost_bps = max(1.0, venue_rt_fee_bps + 2.0 * l2_slip - max(-50.0, adverse_basis_bps))
            disc = max(0.0, min(0.9, float(cfg.funding_mean_reversion_discount)))
            eff_spread_apr = max(0.0, spread_apr * (1.0 - disc))
            hourly_bps = eff_spread_apr / (cds.HOURS_PER_YEAR * 100.0) * 1e4
            be_hours = (est_rt_cost_bps / hourly_bps) if hourly_bps > 1e-9 else float("inf")
            if be_hours > cfg.max_breakeven_hours:
                gated_stats["skipped_breakeven"] += 1
                record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="payback_gate", detail=f"be={be_hours:.1f}h")
                continue

            if cfg.require_7d_hl_funding_stability:
                adverse_hl_leg = (short_hl and h.funding_apr_pct < -5.0) or (
                    (not short_hl) and h.funding_apr_pct > 5.0
                )
                if adverse_hl_leg:
                    gated_stats["skipped_7d_stability"] += 1
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail="7d_stability_cur")
                    continue
                if client is not None:
                    from .hl_spot_perp_arb import fetch_7d_funding_stability

                    if coin not in stability_cache:
                        stability_cache[coin] = fetch_7d_funding_stability(client, coin, ts_ms)
                    stab = stability_cache[coin]
                    if stab is not None:
                        med_7d, pos_7d = stab
                        same_sign_pct = pos_7d if short_hl else (100.0 - pos_7d)
                        adverse_med_7d = (short_hl and med_7d < -5.0) or ((not short_hl) and med_7d > 5.0)
                        if same_sign_pct < cfg.min_7d_hl_same_sign_share_pct or adverse_med_7d:
                            gated_stats["skipped_7d_stability"] += 1
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=coin, venue=other_dex, apr_pct=spread_apr, reason="persistence", detail="7d_stability_hist")
                            continue

            if len(positions) >= cfg.max_slots:
                paid_back_cands = [
                    (c_k, c_p)
                    for c_k, c_p in positions.items()
                    if bool(c_p.get("payback_achieved")) and not c_p.get("split_margin_leg_liquidated")
                ]
                if not paid_back_cands:
                    break
                worst_coin, worst_pos = min(
                    paid_back_cands, key=lambda kv: float(kv[1].get("live_spread_apr_pct", 0.0))
                )
                uplift_apr = spread_apr - float(worst_pos.get("live_spread_apr_pct", 0.0))
                worst_dex = str(worst_pos.get("other_dex") or "lighter")
                switch_cost_bps = entry_cost_bps + cfg.eff_hl_fee_bps + cfg.other_fee_bps(worst_dex) + 2.0
                switch_hourly_bps = max(0.0, uplift_apr * (1.0 - disc)) / (cds.HOURS_PER_YEAR * 100.0) * 1e4
                switch_be_h = (switch_cost_bps / switch_hourly_bps) if switch_hourly_bps > 1e-9 else float("inf")
                if uplift_apr < cfg.switch_uplift_apr_pct or switch_be_h > cfg.switch_max_payback_hours:
                    continue
                _close_position(worst_coin, f"opportunity_switch(+{uplift_apr:.1f}%->{coin})")

            entry_type = "basis_carry_combo" if is_h1_combo else "carry_persistent"
            entry_cost_usd = cfg.slot_notional_usd * entry_cost_bps * 1e-4
            tick_costs_usd += entry_cost_usd
            positions[coin] = {
                "coin": coin,
                "raw_hl_symbol": h.raw_symbol,
                "other_dex": other_dex,
                "entry_type": entry_type,
                "direction": direction,
                "hl_sign": -1.0 if short_hl else 1.0,
                "leg_notional_usd": cfg.slot_notional_usd,
                "hl_qty": round(cfg.slot_notional_usd / h.mark_px, 8) if h.mark_px > 0 else 0.0,
                "other_qty": round(cfg.slot_notional_usd / oth.mark_px, 8) if oth.mark_px > 0 else 0.0,
                "hl_notional_usd": round(cfg.slot_notional_usd, 2),
                "other_notional_usd": round(cfg.slot_notional_usd, 2),
                "opened_ms": ts_ms,
                "last_accrual_ms": ts_ms,
                "hours_held": 0.0,
                "entry_hl_px": h.mark_px,
                "entry_other_px": oth.mark_px,
                "last_hl_px": h.mark_px,
                "last_other_px": oth.mark_px,
                "entry_spread_apr_pct": spread_apr,
                "live_spread_apr_pct": spread_apr,
                "entry_l2_slip_bps": round(l2_slip, 2),
                "entry_exec_basis_bps": round(exec_basis, 2),
                "entry_book_mid_basis_bps": round(book_mid_basis, 2),
                "entry_credited_basis_bps": round(credited_basis, 2),
                "live_mark_basis_bps": round(mark_basis_dir, 2),
                "entry_breakeven_hours": round(be_hours, 1),
                "entry_cost_usd": round(entry_cost_usd, 4),
                "cum_cost_usd": round(entry_cost_usd, 4),
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "net_pnl_usd": round(-entry_cost_usd, 4),
                "payback_achieved": False,
                "persistence_streak": streak,
                "combo_persistence_streak": combo_streak,
            }
            if other_dex == "lighter":
                positions[coin]["entry_lt_px"] = oth.mark_px  # legacy alias (Lighter only)
                positions[coin]["last_lt_px"] = oth.mark_px
            est_exit = _estimate_exit_cost_usd(
                cfg, other_dex, cfg.slot_notional_usd, cfg.slot_notional_usd, positions[coin]
            )
            positions[coin]["est_exit_cost_usd"] = round(est_exit, 4)
            positions[coin]["liquidation_net_pnl_usd"] = round(-entry_cost_usd - est_exit, 4)
            opened_coins.append(f"{coin}@{other_dex}")
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "action": "OPEN",
                    "coin": coin,
                    "other_dex": other_dex,
                    "entry_type": entry_type,
                    "direction": direction,
                    "leg_notional_usd": cfg.slot_notional_usd,
                    "spread_apr_pct": spread_apr,
                    "l2_slip_bps": round(l2_slip, 2),
                    "cost_usd": round(entry_cost_usd, 4),
                    "hours_held": 0.0,
                    "final_net_pnl_usd": round(-entry_cost_usd, 4),
                }
            )

    # 5. Update portfolio equity & persist atomically
    tick_net_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_idle_yield_usd - tick_costs_usd
    state["equity_usd"] = round(float(state["equity_usd"]) + tick_net_pnl, 4)
    state["cum_funding_usd"] = round(float(state["cum_funding_usd"]) + tick_funding_usd, 4)
    state["cum_basis_mtm_usd"] = round(float(state["cum_basis_mtm_usd"]) + tick_basis_mtm_usd, 4)
    state["cum_costs_usd"] = round(float(state["cum_costs_usd"]) + tick_costs_usd, 4)
    state["cum_idle_yield_usd"] = round(float(state.get("cum_idle_yield_usd", 0.0)) + tick_idle_yield_usd, 4)
    if exit_only:
        state["last_risk_check_ms"] = prev_risk_ms if nav_guard_triggered else ts_ms
    else:
        state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_idle_accrual_ms"] = last_idle_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    # Mark-to-liquidation NAV: what the book is worth if every open pair were closed now.
    est_exit_total = sum(float(p.get("est_exit_cost_usd", 0.0)) for p in positions.values())
    state["est_exit_costs_usd"] = round(est_exit_total, 4)
    state["liquidation_equity_usd"] = round(float(state["equity_usd"]) - est_exit_total, 4)
    gross_notional_usd = round(sum(_pair_gross_notional_usd(p) for p in positions.values()), 2)
    gross_leverage = round(gross_notional_usd / max(float(state["equity_usd"]), 1.0), 3)
    state["gross_notional_usd"] = gross_notional_usd
    state["gross_leverage"] = gross_leverage

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "liquidation_equity_usd": state["liquidation_equity_usd"],
        "active_pairs": len(positions),
        "gross_notional_usd": gross_notional_usd,
        "gross_leverage": gross_leverage,
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_idle_yield_usd": round(tick_idle_yield_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "opened_count": len(opened_coins),
        "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
        "nav_guard_triggered": nav_guard_triggered,
    }
    # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
    _append_parquet(state_dir / "ticks.parquet", [tick_row])
    _append_parquet(state_dir / "trades.parquet", trade_rows)

    tmp_st = state_path.with_suffix(".tmp.json")
    tmp_st.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp_st.replace(state_path)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "trades": trade_rows,
        "gated_stats": gated_stats,
        "markets_scanned": {"hyperliquid": len(hl_q), "lighter": len(lt_q), "extended": len(ext_q)},
    }


# --------------------------------------------------------------------------- Reporting


def format_cross_dex_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    gs = result.get("gated_stats") or {}
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    start_cap = float(st["starting_capital_usd"])
    ret_pct = (float(st["equity_usd"]) / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    lines = [
        f"# Cross-DEX Paper Tracker v2 · Hyperliquid × Lighter × Extended ({ts})",
        "",
        f"- **Баланс Paper:** **${st['equity_usd']:,.2f}** (`{ret_pct:+.3f}%` от ${start_cap:,.0f}) · активных пар: **{tk['active_pairs']}** (gross `${tk['gross_notional_usd']:,.0f}`)",
        f"- **Накопленный PnL:** Funding `{st['cum_funding_usd']:+.2f}$` + Basis MTM `{st['cum_basis_mtm_usd']:+.2f}$` − L2/Fees `{st['cum_costs_usd']:.2f}$`",
        f"- **Фильтры v2 на тике:** отсеяно персистентностью `{gs.get('skipped_persistence', 0)}`, L2-слипом `>5 б.п.` `{gs.get('skipped_l2_slip', 0)}`, базисом `{gs.get('skipped_basis', 0)}` · активных серий спреда: `{len(st.get('spread_streaks') or {})}`",
        f"- **Статистика персистентности:** закрыто пар `{st['closed_pairs_count']}`, окупивших вход: `{st['payback_achieved_count']}`",
        "",
        "## Активные дельта-нейтральные пары (HL × Lighter × Extended)",
        "",
        "| Монета | Площадка / Тип | Направление | Live APR | L2 Slip | Exec Basis | Окуп. | Часов | Funding | Basis MTM | Net PnL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
        dex_tag = str(p.get("other_dex") or "lighter")
        mode_tag = "H1-Combo" if p.get("entry_type") == "basis_carry_combo" else "Carry"
        eb = p.get("entry_exec_basis_bps")
        eb_txt = f"{float(eb):+.1f} б.п." if eb is not None else "—"
        lines.append(
            f"| **{p['coin']}** | `{dex_tag}` · {mode_tag} | {p['direction']} | **{p['live_spread_apr_pct']:+.1f}%** | "
            f"{p['entry_l2_slip_bps']:.1f} б.п. | {eb_txt} | {p['entry_breakeven_hours']:.0f}ч | {p['hours_held']:.1f}ч | "
            f"{p['cum_funding_usd']:+.2f}$ | {p['cum_basis_mtm_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
        )
    return "\n".join(lines) + "\n"


def format_cross_dex_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    dt = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    start_cap = float(st["starting_capital_usd"])
    ret_pct = (float(st["equity_usd"]) / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    dot = "🟢" if ret_pct >= 0 else "🔴"

    parts = [
        f"<h1>🔀 Cross-DEX Paper v2 (HL × Lighter × Extended) · {html.escape(date_str)}</h1>",
        (
            f"<p>{dot} <b>Депозит Paper ({html.escape(time_str)}):</b> ${st['equity_usd']:,.2f} ({ret_pct:+.3f}%)<br>"
            f"<b>Активных пар:</b> {tk['active_pairs']} · Funding {st['cum_funding_usd']:+.2f}$ · "
            f"Basis {st['cum_basis_mtm_usd']:+.2f}$ · L2/Fees −{st['cum_costs_usd']:.2f}$</p>"
        ),
    ]
    if st["positions"]:
        rows = [
            "<tr>"
            '<th align="left">Монета</th>'
            '<th align="left">Пара / Тип</th>'
            '<th align="right">Спред APR</th>'
            '<th align="right">Slip L2</th>'
            '<th align="right">Net PnL</th>'
            "</tr>"
        ]
        for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
            dex_s = "EXT" if p.get("other_dex") == "extended" else "LT"
            short_dir = f"Шорт HL / Лонг {dex_s}" if float(p["hl_sign"]) < 0 else f"Лонг HL / Шорт {dex_s}"
            if p.get("entry_type") == "basis_carry_combo":
                short_dir += " (H1)"
            p_dot = "🟢" if float(p["net_pnl_usd"]) >= 0 else "🔴"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(p["coin"])}</b></td>'
                f'<td align="left">{html.escape(short_dir)}</td>'
                f'<td align="right"><b>{p["live_spread_apr_pct"]:+.1f}%</b></td>'
                f'<td align="right">{p["entry_l2_slip_bps"]:.1f} б.п.</td>'
                f'<td align="right">{p_dot} {p["net_pnl_usd"]:+.2f}$</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Read-only L2 v2: Persistence Gate + Slip ≤ 5 б.п. + H1 Basis+Carry (HL × Lighter × Extended)</footer>")
    return "".join(parts)
