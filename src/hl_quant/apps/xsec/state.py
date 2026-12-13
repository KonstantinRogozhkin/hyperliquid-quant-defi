from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hl_quant.alpha.xsec.config import XSecAlphaConfig, _int_safe
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float
from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha
from hl_quant.storage.paper_ledger import read_paper_state


def _load_or_init_state(state_path: Path, cfg: XSecAlphaConfig) -> dict[str, Any]:
    st = read_paper_state(state_path, strict=True)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        st["hwm_equity_usd"] = max(start_cap, as_float(st.get("hwm_equity_usd"), st["equity_usd"]), st["equity_usd"])
        st["max_dd_pct"] = max(0.0, as_float(st.get("max_dd_pct"), 0.0))
        st["current_dd_pct"] = max(0.0, as_float(st.get("current_dd_pct"), 0.0))
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_price_pnl_usd"] = as_float(st.get("cum_price_pnl_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["cum_idle_yield_usd"] = max(0.0, as_float(st.get("cum_idle_yield_usd"), 0.0))
        st["cum_tier0_lending_yield_usd"] = max(
            0.0, as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
        )
        st["rebalance_count"] = max(0, _int_safe(st.get("rebalance_count"), 0))
        st["closed_trades_count"] = max(0, _int_safe(st.get("closed_trades_count"), 0))
        st["last_tick_ms"] = max(0, _int_safe(st.get("last_tick_ms"), 0))
        st["last_rebalance_ms"] = max(0, _int_safe(st.get("last_rebalance_ms"), 0))
        if not isinstance(st.get("positions"), dict):
            st["positions"] = {}
        if not isinstance(st.get("closed_trade_returns_bps"), list):
            st["closed_trade_returns_bps"] = []
        raw_cd = st.get("stop_loss_cooldowns")
        st["stop_loss_cooldowns"] = (
            {str(k): _int_safe(v, 0) for k, v in raw_cd.items() if str(k).strip() and _int_safe(v, 0) > 0}
            if isinstance(raw_cd, dict)
            else {}
        )
        st["stop_loss_triggers_count"] = max(0, _int_safe(st.get("stop_loss_triggers_count"), 0))
        return st
    return {
        "schema_version": 1,
        "strategy": cfg.strategy_id,
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "current_dd_pct": 0.0,
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "swept_treasury_usd": cfg.starting_capital_usd,
        "reserve_apr_pct": 0.0,
        "gross_notional_usd": 0.0,
        "gross_leverage": 0.0,
        "margin_locked_usd": 0.0,
        "net_btc_beta": 0.0,
        "net_dollar_exposure_usd": 0.0,
        "rebalance_count": 0,
        "closed_trades_count": 0,
        "closed_trade_returns_bps": [],
        "stop_loss_cooldowns": {},
        "stop_loss_triggers_count": 0,
        "last_tick_ms": 0,
        "last_rebalance_ms": 0,
        "last_idle_accrual_ms": 0,
        "positions": {},
        "last_signal_meta": {},
        "build_sha": current_build_sha(),
        "config_hash": compute_config_hash(asdict(cfg)),
    }


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    start_cap = max(1.0, as_float(state.get("starting_capital_usd"), 50_000.0))
    equity = as_float(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    pos_map = dict_or_empty(state.get("positions"))
    gross_ntl = sum(abs(as_float(p.get("notional_usd"))) for p in pos_map.values() if isinstance(p, dict))
    closed_bps = [
        as_float(x)
        for x in (state.get("closed_trade_returns_bps") or [])
        if isinstance(x, (int, float)) and math.isfinite(float(x))
    ]
    win_rate = (sum(1 for x in closed_bps if x > 0.0) / len(closed_bps) * 100.0) if closed_bps else 0.0
    return {
        "strategy": str(state.get("strategy") or "xsec_alpha_paper"),
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(as_float(state.get("cum_funding_usd")), 4),
        "price_pnl_usd": round(as_float(state.get("cum_price_pnl_usd")), 4),
        "costs_usd": round(as_float(state.get("cum_costs_usd")), 4),
        "reserve_yield_usd": round(as_float(state.get("cum_idle_yield_usd")), 4),
        "max_dd_pct": round(as_float(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(as_float(state.get("current_dd_pct")), 4),
        "open_positions": len(pos_map),
        "gross_notional_usd": round(gross_ntl, 2),
        "gross_leverage": round(gross_ntl / max(equity, 1.0), 4),
        "margin_locked_usd": round(as_float(state.get("margin_locked_usd")), 2),
        "net_btc_beta": round(as_float(state.get("net_btc_beta")), 4),
        "rebalance_count": int(state.get("rebalance_count") or 0),
        "closed_trades_count": int(state.get("closed_trades_count") or 0),
        "win_rate_pct": round(win_rate, 2),
        "reserve_apr_pct": round(as_float(state.get("reserve_apr_pct")), 3),
        "last_tick_ms": int(state.get("last_tick_ms") or 0),
        "last_rebalance_ms": int(state.get("last_rebalance_ms") or 0),
    }
