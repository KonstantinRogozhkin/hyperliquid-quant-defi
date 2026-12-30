"""Append-only forward-paper ledger for the 30-day live validation gate (zero real orders)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.apps.nmr_hedge.backtest import compute_live_target_positions
from hl_quant.apps.nmr_hedge.config import (
    BYBIT_RISK_SPECS,
    HL_RISK_SPECS,
    MAJOR_ASSETS,
    NmrHedgeConfig,
)
from hl_quant.apps.nmr_hedge.data import FOUR_HOURS_MS, MarketPanel, fetch_live_bybit_panel
from hl_quant.apps.nmr_hedge.margin import (
    VenueAccountState,
    mark_venue_bar_4h,
    rebalance_venue_bar_4h,
    step_venue_bar_4h,
)
from hl_quant.common.io import read_json_safe, write_json_atomic


def _account_from_dict(venue: str, default_eq: float, raw: Any) -> VenueAccountState:
    if not isinstance(raw, dict):
        return VenueAccountState(venue=venue, equity_usd=default_eq)
    return VenueAccountState(
        venue=venue,
        equity_usd=float(raw.get("equity_usd", default_eq)),
        positions_qty={str(k): float(v) for k, v in (raw.get("positions_qty") or {}).items()},
        liquidated_bars=int(raw.get("liquidated_bars", 0)),
        deleverage_events=int(raw.get("deleverage_events", 0)),
        min_equity_usd=float(raw.get("min_equity_usd", default_eq)),
        max_mmr_util_pct=float(raw.get("max_mmr_util_pct", 0.0)),
        min_headroom_usd=float(raw.get("min_headroom_usd", default_eq)),
        total_fees_usd=float(raw.get("total_fees_usd", 0.0)),
        total_funding_usd=float(raw.get("total_funding_usd", 0.0)),
        total_price_pnl_usd=float(raw.get("total_price_pnl_usd", 0.0)),
        total_earn_usd=float(raw.get("total_earn_usd", 0.0)),
        total_turnover_usd=float(raw.get("total_turnover_usd", 0.0)),
    )


def _account_to_dict(acc: VenueAccountState) -> dict[str, Any]:
    return {
        "venue": acc.venue,
        "equity_usd": acc.equity_usd,
        "positions_qty": dict(acc.positions_qty),
        "liquidated_bars": acc.liquidated_bars,
        "deleverage_events": acc.deleverage_events,
        "min_equity_usd": acc.min_equity_usd,
        "max_mmr_util_pct": acc.max_mmr_util_pct,
        "min_headroom_usd": acc.min_headroom_usd,
        "total_fees_usd": acc.total_fees_usd,
        "total_funding_usd": acc.total_funding_usd,
        "total_price_pnl_usd": acc.total_price_pnl_usd,
        "total_earn_usd": acc.total_earn_usd,
        "total_turnover_usd": acc.total_turnover_usd,
    }


def _config_fingerprint(cfg: NmrHedgeConfig) -> str:
    """Stable hash of strategy-defining settings bound to the forward-validation gate."""
    payload = {
        "nmr_total_tokens": cfg.nmr_total_tokens,
        "bybit_usdt_capital": cfg.bybit_usdt_capital,
        "hl_usdt_capital": cfg.hl_usdt_capital,
        "free_cash_earn_apr": cfg.free_cash_earn_apr,
        "fee_rt_bps": cfg.fee_rt_bps,
        "nmr_hedge_mode": cfg.nmr_hedge_mode,
        "nmr_base_hedge_ratio": cfg.nmr_base_hedge_ratio,
        "nmr_squeeze_min_ratio": cfg.nmr_squeeze_min_ratio,
        "nmr_squeeze_funding_apr_trigger": cfg.nmr_squeeze_funding_apr_trigger,
        "nmr_squeeze_ema_days": cfg.nmr_squeeze_ema_days,
        "nmr_rebalance_band_tokens": cfg.nmr_rebalance_band_tokens,
        "bybit_min_squeeze_headroom_mult": cfg.bybit_min_squeeze_headroom_mult,
        "bybit_min_equity_floor_usd": cfg.bybit_min_equity_floor_usd,
        "bybit_max_mmr_utilization": cfg.bybit_max_mmr_utilization,
        "hl_max_mmr_utilization": cfg.hl_max_mmr_utilization,
        "bear_cta_mode": cfg.bear_cta_mode,
        "bear_cta_venue": cfg.bear_cta_venue,
        "bear_cta_max_notional_usd": cfg.bear_cta_max_notional_usd,
        "bear_cta_target_vol_usd": cfg.bear_cta_target_vol_usd,
        "bear_cta_ema_fast": cfg.bear_cta_ema_fast,
        "bear_cta_ema_slow": cfg.bear_cta_ema_slow,
        "bear_cta_ret30_thresh": cfg.bear_cta_ret30_thresh,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def run_paper_tick(
    cfg: NmrHedgeConfig,
    *,
    panel: MarketPanel | None = None,
) -> dict[str, Any]:
    """Advance the isolated forward-paper ledger by any newly closed 4h Bybit bars."""
    # 450d warmup (2700 4h bars = 4.5x EMA100 span) keeps initial-seed weight < 0.012%.
    live_panel = panel or fetch_live_bybit_panel(lookback_days=450)
    idx = live_panel.close_4h.index
    if len(idx) < 2:
        raise ValueError("Live panel must have at least 2 closed 4h bars")

    state_path = cfg.cache_dir / "state.json"
    ledger_path = cfg.cache_dir / "ledger.jsonl"
    raw_state = read_json_safe(state_path)
    state: dict[str, Any] = dict(raw_state) if isinstance(raw_state, dict) else {}
    cfg_fp = _config_fingerprint(cfg)
    existing_fp = state.get("config_fingerprint")
    if isinstance(existing_fp, str) and existing_fp and existing_fp != cfg_fp:
        raise ValueError(
            f"Forward-paper ledger config mismatch (stored={existing_fp}, current={cfg_fp}); "
            "use a separate cache_dir or reset the ledger to restart the 30-day gate."
        )

    bybit = _account_from_dict("bybit", cfg.bybit_usdt_capital, state.get("bybit"))
    hl = _account_from_dict("hyperliquid", cfg.hl_usdt_capital, state.get("hyperliquid"))
    last_ms = int(state.get("last_bar_ms") or 0)
    started_at_ms = int(state.get("started_at_ms") or 0)
    bars_processed = 0

    latest_ts = idx[-1]
    latest_ms = int(latest_ts.timestamp() * 1000)

    if last_ms <= 0:
        # First tick initializes the paper position at the latest closed bar close.
        started_at_ms = latest_ms
        px = {str(c): float(live_panel.close_4h[c].iloc[-1]) for c in live_panel.close_4h.columns}
        decision = compute_live_target_positions(
            live_panel,
            cfg,
            bybit_equity_usd=bybit.equity_usd,
            hl_equity_usd=hl.equity_usd,
            current_nmr_short_qty=abs(bybit.positions_qty.get("NMR", 0.0)),
        )
        step_venue_bar_4h(
            bybit, px, px, px, px, {c: 0.0 for c in px},
            decision.bybit_target_signed_qty(cfg.bear_cta_venue),
            BYBIT_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            max_mmr_util=cfg.bybit_max_mmr_utilization,
            free_cash_earn_apr=0.0,
            rebalance_band_qty={"NMR": cfg.nmr_rebalance_band_tokens},
            min_equity_floor_usd=cfg.bybit_min_equity_floor_usd,
        )
        step_venue_bar_4h(
            hl, px, px, px, px, {c: 0.0 for c in MAJOR_ASSETS},
            decision.hl_target_signed_qty(cfg.bear_cta_venue),
            HL_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            max_mmr_util=cfg.hl_max_mmr_utilization,
            free_cash_earn_apr=0.0,
        )
        bars_processed = 1
    else:
        idx_ms = ((pd.DatetimeIndex(idx) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")).to_numpy(dtype="int64")
        if last_ms < int(idx_ms[0]):
            raise ValueError(
                f"Forward-paper ledger gap: saved last_bar_ms={last_ms} precedes panel start {int(idx_ms[0])}; "
                "cannot guarantee continuous PnL/liquidation accounting — fetch wider history or restart validation."
            )
        if latest_ms < last_ms:
            raise ValueError(
                f"Forward-paper ledger stale panel: saved last_bar_ms={last_ms} exceeds panel end {latest_ms}; "
                "refusing to rewind checkpoint."
            )
        if last_ms not in {int(v) for v in idx_ms.tolist()}:
            raise ValueError(
                f"Forward-paper ledger missing checkpoint candle: saved last_bar_ms={last_ms} not found in panel; "
                "refusing to replay without exact previous close."
            )
        new_mask = idx_ms > last_ms
        new_positions = [i for i, flag in enumerate(new_mask) if flag]
        prev_expected = last_ms
        for pos in new_positions:
            cur_ms = int(idx_ms[pos])
            if cur_ms - prev_expected != FOUR_HOURS_MS:
                raise ValueError(
                    f"Forward-paper ledger internal gap: expected {prev_expected + FOUR_HOURS_MS}, got {cur_ms}; "
                    "cannot advance validation gate across missing 4h bars."
                )
            prev_expected = cur_ms
        decision = compute_live_target_positions(
            live_panel,
            cfg,
            bybit_equity_usd=bybit.equity_usd,
            hl_equity_usd=hl.equity_usd,
            current_nmr_short_qty=abs(bybit.positions_qty.get("NMR", 0.0)),
        )
        for pos in new_positions:
            prev_i = max(0, pos - 1)
            prev_c = {str(c): float(live_panel.close_4h[c].iloc[prev_i]) for c in live_panel.close_4h.columns}
            b_hi = {str(c): float(live_panel.high_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            b_lo = {str(c): float(live_panel.low_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            b_cl = {str(c): float(live_panel.close_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            b_fn = {str(c): float(live_panel.funding_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            sub_panel = MarketPanel(
                dataset_name=live_panel.dataset_name,
                open_4h=live_panel.open_4h.iloc[: pos + 1],
                high_4h=live_panel.high_4h.iloc[: pos + 1],
                low_4h=live_panel.low_4h.iloc[: pos + 1],
                close_4h=live_panel.close_4h.iloc[: pos + 1],
                funding_4h=live_panel.funding_4h.iloc[: pos + 1],
                notes=live_panel.notes,
            )
            # Mark bar FIRST so target sizing uses post-mark equity.
            mark_bb = mark_venue_bar_4h(
                bybit, prev_c, b_hi, b_lo, b_cl, b_fn,
                BYBIT_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                max_mmr_util=cfg.bybit_max_mmr_utilization,
                free_cash_earn_apr=cfg.free_cash_earn_apr,
                min_equity_floor_usd=cfg.bybit_min_equity_floor_usd,
            )
            mark_hl = mark_venue_bar_4h(
                hl, prev_c, b_hi, b_lo, b_cl, b_fn,
                HL_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                max_mmr_util=cfg.hl_max_mmr_utilization,
                free_cash_earn_apr=cfg.free_cash_earn_apr,
            )
            decision = compute_live_target_positions(
                sub_panel,
                cfg,
                bybit_equity_usd=bybit.equity_usd,
                hl_equity_usd=hl.equity_usd,
                current_nmr_short_qty=abs(bybit.positions_qty.get("NMR", 0.0)),
            )
            rebalance_venue_bar_4h(
                bybit, b_cl,
                decision.bybit_target_signed_qty(cfg.bear_cta_venue),
                BYBIT_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                rebalance_band_qty={"NMR": cfg.nmr_rebalance_band_tokens},
                skip_rebalance=(mark_bb.liquidated or mark_bb.deleveraged),
            )
            rebalance_venue_bar_4h(
                hl, b_cl,
                decision.hl_target_signed_qty(cfg.bear_cta_venue),
                HL_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                skip_rebalance=(mark_hl.liquidated or mark_hl.deleveraged),
            )
            bars_processed += 1

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    days_tracked = max(0.0, (latest_ms - started_at_ms) / 86_400_000.0) if started_at_ms > 0 else 0.0
    nmr_eq_usd = cfg.nmr_total_tokens * float(live_panel.close_4h["NMR"].iloc[-1])
    new_state: dict[str, Any] = {
        "updated_at_utc": now_utc,
        "config_fingerprint": cfg_fp,
        "started_at_ms": started_at_ms,
        "last_bar_ms": latest_ms,
        "last_bar_utc": latest_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "days_tracked": round(days_tracked, 2),
        "forward_gate_days": cfg.forward_gate_days,
        "gate_ready": bool(
            days_tracked >= cfg.forward_gate_days
            and bybit.liquidated_bars == 0
            and hl.liquidated_bars == 0
        ),
        "nmr_total_tokens": cfg.nmr_total_tokens,
        "nmr_eq_usd": round(nmr_eq_usd, 2),
        "bybit": _account_to_dict(bybit),
        "hyperliquid": _account_to_dict(hl),
        "last_decision": decision.to_dict(),
    }
    write_json_atomic(state_path, new_state)
    if bars_processed > 0:
        _append_jsonl(
            ledger_path,
            {
                "tick_utc": now_utc,
                "bar_utc": new_state["last_bar_utc"],
                "bars_processed": bars_processed,
                "nmr_eq_usd": round(nmr_eq_usd, 2),
                "bybit_eq_usd": round(bybit.equity_usd, 2),
                "hl_eq_usd": round(hl.equity_usd, 2),
                "nmr_short_qty": abs(bybit.positions_qty.get("NMR", 0.0)),
                "bybit_max_mmr_util_pct": round(bybit.max_mmr_util_pct, 2),
                "liquidated_bars_total": bybit.liquidated_bars + hl.liquidated_bars,
            },
        )
    return {
        "bars_processed": bars_processed,
        **new_state,
    }


def load_paper_status(cfg: NmrHedgeConfig) -> dict[str, Any]:
    """Read-only status of the isolated Counter-NMR forward-paper ledger."""
    state = read_json_safe(cfg.cache_dir / "state.json")
    if not isinstance(state, dict):
        return {
            "initialized": False,
            "cache_dir": str(cfg.cache_dir),
            "days_tracked": 0.0,
            "forward_gate_days": cfg.forward_gate_days,
            "gate_ready": False,
        }
    return {
        "initialized": True,
        "cache_dir": str(cfg.cache_dir),
        **state,
    }
