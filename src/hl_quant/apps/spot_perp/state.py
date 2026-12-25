from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.alpha.carry.spot_perp.models import SpotPerpPaperConfig
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.storage.paper_ledger import read_paper_state
from hl_quant.alpha.carry.entry_gates import sanitize_streak_val as _sanitize_streak_val


def _sanitize_spot_perp_position(raw_pos: dict[str, Any], cfg: SpotPerpPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["max_leverage"] = max(1, as_int(pos.get("max_leverage"), 10))
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    pos["missing_quote_ticks"] = max(0, as_int(pos.get("missing_quote_ticks"), 0))
    if "boros_maturity_ms" in pos:
        bm = as_int(pos.get("boros_maturity_ms"), 0)
        pos["boros_maturity_ms"] = bm if bm > 0 else None
    for streak_k in ("missing_streak", "hard_flip_streak", "underwater_roe_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in (
        "boros_locked_apr_pct",
        "spot_limit_px",
        "perp_limit_px",
        "alo_effective_cost_bps",
        "mae_bps",
        "mfe_bps",
        "borrow_utilization_pct",
    ):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "qty": 0.0,
        "entry_spot_px": 0.0,
        "entry_perp_px": 0.0,
        "last_spot_px": 0.0,
        "last_perp_px": 0.0,
        "spot_notional_usd": 0.0,
        "perp_notional_usd": 0.0,
        "perp_margin_usd": 0.0,
        "boros_margin_usd": 0.0,
        "pm_collateral_haircut": cfg.portfolio_margin_collateral_haircut,
        "pm_collateral_credit_usd": 0.0,
        "effective_perp_leverage": 0.0,
        "perp_liq_distance_pct": 100.0,
        "entry_funding_apr_pct": 0.0,
        "live_funding_apr_pct": 0.0,
        "ewma_funding_apr_pct": 0.0,
        "entry_exec_basis_bps": 0.0,
        "live_mark_basis_bps": 0.0,
        "entry_l2_slip_bps": 3.0,
        "entry_cost_usd": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_collateral_yield_usd": 0.0,
        "collateral_apr_pct": 0.0,
        "net_pnl_usd": 0.0,
        "hours_held": 0.0,
        "borrow_apr_pct": cfg.default_spot_borrow_apr_pct,
        "cum_borrow_usd": 0.0,
        "neg_carry_bleed_usd": 0.0,
        "est_exit_cost_usd": 0.0,
        "liquidation_net_pnl_usd": 0.0,
        "khype_borrowed_margin_usd": 0.0,
        "cum_khype_borrow_cost_usd": 0.0,
        "khype_staking_apr_pct": 0.0,
        "khype_borrow_apr_pct": 0.0,
        "khype_cdp_ltv": 0.0,
        "khype_net_collateral_apr_pct": 0.0,
        "cum_net_collateral_yield_usd": 0.0,
        "margin_locked_usd": 0.0,
        "capital_lock_multiplier": 1.0,
        "ewma_24h_funding_apr_pct": 0.0,
        "live_locked_roe_apr_pct": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    if "khype_borrowed_margin_usd" in pos:
        pos["khype_borrowed_margin_usd"] = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
    if "cum_khype_borrow_cost_usd" in pos:
        pos["cum_khype_borrow_cost_usd"] = max(0.0, as_float(pos.get("cum_khype_borrow_cost_usd"), 0.0))
    if "spot_collateral_usd" in pos:
        pos["spot_collateral_usd"] = as_float(
            pos.get("spot_collateral_usd"), as_float(pos.get("spot_notional_usd"), 0.0)
        )
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: SpotPerpPaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        st["free_cash_usd"] = as_float(st.get("free_cash_usd"), st["equity_usd"])
        st["hlp_reserve_usd"] = as_float(st.get("hlp_reserve_usd"), 0.0)
        st["hlp_apr_pct"] = as_float(st.get("hlp_apr_pct"), cfg.default_hlp_apr_pct)
        st["swept_treasury_usd"] = max(0.0, as_float(st.get("swept_treasury_usd"), 0.0))
        st["pooled_treasury_usd"] = max(0.0, as_float(st.get("pooled_treasury_usd"), st["swept_treasury_usd"]))
        st["cum_idle_yield_usd"] = as_float(st.get("cum_idle_yield_usd"), 0.0)
        st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_hlp_yield_usd"] = as_float(st.get("cum_hlp_yield_usd"), 0.0)
        st["cum_collateral_yield_usd"] = as_float(st.get("cum_collateral_yield_usd"), 0.0)
        st["cum_khype_borrow_cost_usd"] = max(0.0, as_float(st.get("cum_khype_borrow_cost_usd"), 0.0))
        st["cum_basis_mtm_usd"] = as_float(st.get("cum_basis_mtm_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        st["last_hlp_accrual_ms"] = as_int(st.get("last_hlp_accrual_ms"), st["last_tick_ms"])
        st["last_idle_accrual_ms"] = as_int(st.get("last_idle_accrual_ms"), st["last_tick_ms"])
        raw_positions = st.get("positions")
        st["positions"] = (
            {
                str(b): _sanitize_spot_perp_position(p_v, cfg)
                for b, p_v in raw_positions.items()
                if isinstance(p_v, dict)
            }
            if isinstance(raw_positions, dict)
            else {}
        )
        for map_k in ("clean_streaks", "low_apr_streaks", "gate_rejections"):
            if not isinstance(st.get(map_k), dict):
                st[map_k] = {}
        for ewma_k in ("ewma_exit_apr_by_symbol", "ewma_entry_apr_by_symbol", "ewma_24h_apr_by_symbol"):
            raw_ew = st.get(ewma_k)
            if isinstance(raw_ew, dict):
                clean_ew: dict[str, dict[str, Any]] = {}
                for sym_k, rec_v in raw_ew.items():
                    if isinstance(rec_v, dict):
                        val_f = as_float(rec_v.get("val"), float("nan"))
                        if math.isfinite(val_f):
                            clean_ew[str(sym_k)] = {
                                "val": val_f,
                                "last_ms": as_int(rec_v.get("last_ms"), 0),
                                "samples": max(0, as_int(rec_v.get("samples"), 1)),
                            }
                st[ewma_k] = clean_ew
            else:
                st[ewma_k] = {}
        raw_fh = st.get("funding_history_by_symbol")
        if isinstance(raw_fh, dict):
            clean_fh: dict[str, list[dict[str, Any]]] = {}
            for sym_k, rows_v in raw_fh.items():
                if isinstance(rows_v, list):
                    clean_rows = []
                    for item in rows_v:
                        if isinstance(item, dict):
                            t_i = as_int(item.get("t"), 0)
                            r_f = as_float(item.get("r"), float("nan"))
                            if t_i > 0 and math.isfinite(r_f):
                                clean_rows.append({"t": t_i, "r": r_f})
                    clean_fh[str(sym_k)] = clean_rows
            st["funding_history_by_symbol"] = clean_fh
        else:
            st["funding_history_by_symbol"] = {}
        st["closed_positions_count"] = as_int(st.get("closed_positions_count"), 0)
        st["rebalances_count"] = as_int(st.get("rebalances_count"), 0)
        st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
        st["last_risk_check_ms"] = as_int(st.get("last_risk_check_ms"), 0)
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        if st.get("nav_guard_pending_ret_pct") is not None:
            ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
            st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        return st
    hlp_init = round(cfg.starting_capital_usd * min(cfg.hlp_reserve_share, cfg.max_hlp_reserve_share), 2)
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
        "hlp_reserve_usd": hlp_init,
        "hlp_apr_pct": cfg.default_hlp_apr_pct,
        "free_cash_usd": round(cfg.starting_capital_usd - hlp_init, 2),
        "swept_treasury_usd": 0.0,
        "pooled_treasury_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_hlp_yield_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "last_tick_ms": 0,
        "last_risk_check_ms": 0,
        "positions": {},
        "clean_streaks": {},
        "low_apr_streaks": {},
        "ewma_exit_apr_by_symbol": {},
        "ewma_entry_apr_by_symbol": {},
        "ewma_24h_apr_by_symbol": {},
        "funding_history_by_symbol": {},
        "cum_khype_borrow_cost_usd": 0.0,
        "closed_positions_count": 0,
        "rebalances_count": 0,
        "nav_guard_triggers": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _compute_30d_leverage_stats(ticks_path: Path, current_leverage: float, now_ms: int) -> tuple[float, float]:
    """Compute Neutral-style ``(leverage_30d_avg, leverage_30d_max)`` from persisted tick history."""
    vals = [current_leverage]
    if ticks_path.is_file():
        try:
            df = pd.read_parquet(ticks_path)
            if not df.empty and "gross_leverage" in df.columns and "tick_ms" in df.columns:
                if "nav_guard_triggered" in df.columns:
                    ng = df["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
                    if bool((~ng).any()):
                        df = df.loc[~ng]
                cutoff = now_ms - 30 * 24 * 3_600_000
                recent = df.loc[df["tick_ms"] >= cutoff, "gross_leverage"].dropna().astype(float).tolist()
                vals = recent + [current_leverage]
        except Exception:
            pass
    avg_lev = sum(vals) / len(vals)
    max_lev = max(vals)
    return round(avg_lev, 3), round(max_lev, 3)


# Two runs of the 4h ``liq_funding_alpha`` job plus an hour: an older map says nothing about today's liquidations.
MAX_LIQ_SIGNALS_AGE_MS = 9 * 3_600_000


def _extract_upside_squeeze_coins(liq_signals: dict[str, Any] | None, *, now_ms: int | None = None) -> set[str]:
    """Extract coins with active ``upside_squeeze`` or short-liq cluster within 15% upside; a stale map names none."""
    out: set[str] = set()
    if not isinstance(liq_signals, dict):
        return out
    observed_ms = as_int(liq_signals.get("observed_at_ms"), 0)
    if now_ms is not None and observed_ms > 0 and now_ms - observed_ms > MAX_LIQ_SIGNALS_AGE_MS:
        return out

    def _check_entry(coin: str, item: Any) -> None:
        c = str(coin or "").upper()
        if not c:
            return
        if isinstance(item, str):
            if item == "upside_squeeze":
                out.add(c)
            return
        if not isinstance(item, dict):
            return
        if str(item.get("regime") or "").lower() == "upside_squeeze":
            out.add(c)
            return
        mark_px = as_float(item.get("mark_px") or item.get("mark_price"))
        liq_px = as_float(item.get("nearest_short_liq_px"))
        if mark_px > 0 and liq_px > mark_px and ((liq_px - mark_px) / mark_px) <= 0.15:
            out.add(c)
            return
        dist_pct = item.get("short_liq_dist_pct")
        if dist_pct is not None and 0.0 < as_float(dist_pct) <= 15.0:
            out.add(c)

    clusters = liq_signals.get("clusters")
    if isinstance(clusters, list):
        for cl in clusters:
            if isinstance(cl, dict):
                _check_entry(str(cl.get("coin") or cl.get("base_symbol") or ""), cl)

    signals = liq_signals.get("signals")
    if isinstance(signals, dict):
        for k, v in signals.items():
            _check_entry(k, v)

    for k, v in liq_signals.items():
        if k in ("clusters", "signals", "ts_ms", "observed_at_utc", "summary", "meta"):
            continue
        _check_entry(k, v)
    return out
