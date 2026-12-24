"""Offline replay of the Avellaneda-Stoikov quotes on recorded L2 books."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, compute_as_quotes
from hl_quant.alpha.mm.toxicity import EWMAVolatilityEstimator
from hl_quant.apps.mm_as.books import _append_monotonic_mid
from hl_quant.apps.mm_as.models import MMSessionSummary, _InventoryLedger, _compute_vw_markout, should_requote_side
from hl_quant.common.num import strict_float
from hl_quant.hl_lob_tkan import OnlineTKANEngine, RollingAlphaDecayMonitor, TemporalKANSplineForecaster
from hl_quant.hl_testnet_executor import AssetSpec


def simulate_avellaneda_stoikov_on_l2(
    l2_df: pd.DataFrame,
    spec: AssetSpec,
    *,
    trades_df: pd.DataFrame | None = None,
    params: ASParams = ASParams(),
    queue_aware_adverse_fills: bool = False,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_engine: OnlineTKANEngine | None = None,
) -> tuple[MMSessionSummary, pd.DataFrame, pd.DataFrame]:
    """Replay Avellaneda–Stoikov MM over an L2 book DataFrame (touch + optional queue-aware adverse/non-adverse fills)."""
    if l2_df.empty:
        raise ValueError("l2_df is empty")
    has_exch_clock = (
        "book_time_ms" in l2_df.columns
        and bool((pd.to_numeric(l2_df["book_time_ms"], errors="coerce") > 0).all())
        and (trades_df is None or trades_df.empty or "trade_time_ms" in trades_df.columns)
    )
    if has_exch_clock and (trades_df is not None and not trades_df.empty and "recv_ms" not in trades_df.columns):
        ts_col = "book_time_ms"
        tr_col_name = "trade_time_ms"
    elif "recv_ms" in l2_df.columns and (trades_df is None or trades_df.empty or "recv_ms" in trades_df.columns):
        ts_col = "recv_ms"
        tr_col_name = "recv_ms"
    elif has_exch_clock:
        ts_col = "book_time_ms"
        tr_col_name = "trade_time_ms"
    else:
        ts_col = "recv_ms" if "recv_ms" in l2_df.columns else "book_time_ms"
        tr_col_name = "trade_time_ms" if (trades_df is not None and "trade_time_ms" in trades_df.columns) else "recv_ms"
    df = l2_df.sort_values(ts_col).reset_index(drop=True)
    vol_est = EWMAVolatilityEstimator(
        horizon_sec=params.horizon_sec,
        half_life_sec=params.vol_half_life_sec,
        default_sigma_bps=params.default_sigma_bps,
    )
    ledger = _InventoryLedger(maker_fee_bps=params.effective_maker_fee_bps())
    eff_tkan_engine = tkan_engine or (
        OnlineTKANEngine(tkan_forecaster, alpha_decay_monitor)
        if tkan_forecaster is not None
        else None
    )

    resting_bid: tuple[float, float, bool] | None = None
    resting_ask: tuple[float, float, bool] | None = None
    bid_queue_ahead_sz = 0.0
    ask_queue_ahead_sz = 0.0
    quotes_placed = 0
    quotes_cancelled = 0
    requotes_skipped = 0
    halt_events: list[str] = []
    fills: list[dict[str, Any]] = []
    quote_rows: list[dict[str, Any]] = []
    mids_series: list[tuple[int, float]] = []

    trades_by_idx: dict[int, list[tuple[str, float, float]]] = {}
    if trades_df is not None and not trades_df.empty:
        tdf_sim = trades_df
        if "book_time_ms" in df.columns and "trade_time_ms" in tdf_sim.columns:
            valid_bt = pd.to_numeric(df["book_time_ms"], errors="coerce")
            valid_bt = valid_bt[valid_bt > 0]
            if not valid_bt.empty:
                min_bt_ms = int(valid_bt.min()) - 1_000
                tdf_sim = tdf_sim[pd.to_numeric(tdf_sim["trade_time_ms"], errors="coerce").fillna(0) >= min_bt_ms]
        if not tdf_sim.empty:
            t_ts = tdf_sim[tr_col_name].to_numpy(dtype=np.int64)
            l2_ts = df[ts_col].to_numpy(dtype=np.int64)
            bins = np.searchsorted(l2_ts, t_ts, side="left")
            for b_idx, row in zip(bins, tdf_sim.itertuples(index=False), strict=False):
                if 0 <= int(b_idx) < len(df):
                    trades_by_idx.setdefault(int(b_idx), []).append((str(row.side), strict_float(row.px), strict_float(row.sz)))

    half_spreads: list[float] = []
    sigmas: list[float] = []
    peak_net_pnl = 0.0
    last_mid = float(df["mid_px"].iloc[0]) if "mid_px" in df.columns else 0.5 * (float(df["best_bid"].iloc[0]) + float(df["best_ask"].iloc[0]))

    for idx, row in enumerate(df.itertuples(index=False)):
        ts_ms = int(getattr(row, ts_col))
        bb = strict_float(row.best_bid)
        ba = strict_float(row.best_ask)
        mid = 0.5 * (bb + ba)
        last_mid = mid
        _append_monotonic_mid(mids_series, ts_ms, mid)
        bsz1 = float(getattr(row, "bid_sz1", 1.0))
        asz1 = float(getattr(row, "ask_sz1", 1.0))
        imb5 = float(getattr(row, "imbalance5", 0.0))
        tot1 = bsz1 + asz1
        micro = (bb * asz1 + ba * bsz1) / tot1 if tot1 > 0 else mid

        # 1. Check fills on resting quotes against current book touch + intervening trades
        tick_trades = trades_by_idx.get(idx, [])
        if resting_bid is not None:
            b_px, b_sz, _ = resting_bid
            tol = max(1e-12, 1e-9 * abs(b_px))
            if queue_aware_adverse_fills:
                adverse_cross = (ba < b_px - tol) or any(side == "sell" and t_px < b_px - tol for side, t_px, _ in tick_trades)
                touch_vol = sum(t_sz for side, t_px, t_sz in tick_trades if side == "sell" and abs(t_px - b_px) <= tol)
                if adverse_cross:
                    ledger.on_fill("buy", b_px, b_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz, "fill_regime": "adverse"}
                    )
                    resting_bid = None
                    bid_queue_ahead_sz = 0.0
                elif touch_vol >= bid_queue_ahead_sz + b_sz:
                    ledger.on_fill("buy", b_px, b_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz, "fill_regime": "non_adverse"}
                    )
                    resting_bid = None
                    bid_queue_ahead_sz = 0.0
                else:
                    bid_queue_ahead_sz = max(0.0, bid_queue_ahead_sz - touch_vol)
            else:
                trade_hit = any(side == "sell" and t_px <= b_px for side, t_px, _ in tick_trades)
                if ba <= b_px or trade_hit:
                    ledger.on_fill("buy", b_px, b_sz)
                    fills.append({"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz})
                    resting_bid = None

        if resting_ask is not None:
            a_px, a_sz, _ = resting_ask
            tol = max(1e-12, 1e-9 * abs(a_px))
            if queue_aware_adverse_fills:
                adverse_cross = (bb > a_px + tol) or any(side == "buy" and t_px > a_px + tol for side, t_px, _ in tick_trades)
                touch_vol = sum(t_sz for side, t_px, t_sz in tick_trades if side == "buy" and abs(t_px - a_px) <= tol)
                if adverse_cross:
                    ledger.on_fill("sell", a_px, a_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz, "fill_regime": "adverse"}
                    )
                    resting_ask = None
                    ask_queue_ahead_sz = 0.0
                elif touch_vol >= ask_queue_ahead_sz + a_sz:
                    ledger.on_fill("sell", a_px, a_sz)
                    fills.append(
                        {"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz, "fill_regime": "non_adverse"}
                    )
                    resting_ask = None
                    ask_queue_ahead_sz = 0.0
                else:
                    ask_queue_ahead_sz = max(0.0, ask_queue_ahead_sz - touch_vol)
            else:
                trade_hit = any(side == "buy" and t_px >= a_px for side, t_px, _ in tick_trades)
                if bb >= a_px or trade_hit:
                    ledger.on_fill("sell", a_px, a_sz)
                    fills.append({"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz})
                    resting_ask = None

        # 2. Check session HWM drawdown kill-switch
        cur_net = ledger.net_pnl_usd(mid)
        peak_net_pnl = max(peak_net_pnl, cur_net)
        if (peak_net_pnl - cur_net) >= abs(params.max_session_drawdown_usd):
            if resting_bid is not None:
                quotes_cancelled += 1
                resting_bid = None
            if resting_ask is not None:
                quotes_cancelled += 1
                resting_ask = None
            halt_events.append(f"drawdown_stop:{cur_net - peak_net_pnl:.2f}$")
            break

        # 3. Update EWMA vol & toxicity multiplier
        sigma_tau = vol_est.update(ts_ms, mid)
        tox_mult = 1.0
        if len(fills) >= 3:
            mk5 = _compute_vw_markout(fills[-10:], mids_series, 5_000)
            if mk5 is not None:
                if mk5 <= params.adverse_markout_halt_bps:
                    if resting_bid is not None:
                        quotes_cancelled += 1
                        resting_bid = None
                    if resting_ask is not None:
                        quotes_cancelled += 1
                        resting_ask = None
                    halt_events.append(f"adverse_markout_halt:{mk5:.1f}bps")
                    continue
                if mk5 <= params.adverse_markout_widen_bps:
                    tox_mult = 1.5

        book = L2BookSnapshot(
            coin=spec.coin,
            observed_ms=ts_ms,
            best_bid=bb,
            best_ask=ba,
            bid_sz1=bsz1,
            ask_sz1=asz1,
            imbalance5=imb5,
            mid_px=mid,
            microprice=micro,
            book_spread_bps=(ba - bb) / mid * 1e4,
        )
        tkan_tilt = 0.0
        tkan_decayed = False
        if eff_tkan_engine is not None:
            tkan_tilt, d_snap = eff_tkan_engine.on_tick(book, ts_ms=ts_ms, mid_px=mid)
            tkan_decayed = d_snap.decayed
        dec = compute_as_quotes(
            book,
            spec,
            inventory_sz=ledger.net_sz,
            sigma_tau_bps=sigma_tau,
            params=params,
            toxicity_mult=tox_mult,
            tkan_tilt_bps=tkan_tilt,
            tkan_decayed=tkan_decayed,
        )
        if dec.halt_reason:
            halt_events.append(dec.halt_reason)
            if resting_bid is not None:
                quotes_cancelled += 1
                resting_bid = None
            if resting_ask is not None:
                quotes_cancelled += 1
                resting_ask = None
            continue

        half_spreads.append(dec.half_spread_bps)
        sigmas.append(dec.sigma_tau_bps)

        # 4. Queue-preserving requote deadband per side (including reduce_only transitions)
        if should_requote_side(
            dec.bid_px,
            dec.bid_sz,
            resting_bid,
            mid_px=mid,
            threshold_bps=params.requote_threshold_bps,
            desired_reduce_only=dec.bid_reduce_only,
        ):
            if resting_bid is not None:
                quotes_cancelled += 1
            if dec.bid_px is not None and dec.bid_sz > 0:
                resting_bid = (dec.bid_px, dec.bid_sz, dec.bid_reduce_only)
                bid_queue_ahead_sz = bsz1 if abs(dec.bid_px - bb) <= max(1e-12, 1e-9 * abs(bb)) else 0.0
                quotes_placed += 1
            else:
                resting_bid = None
                bid_queue_ahead_sz = 0.0
        else:
            requotes_skipped += 1

        if should_requote_side(
            dec.ask_px,
            dec.ask_sz,
            resting_ask,
            mid_px=mid,
            threshold_bps=params.requote_threshold_bps,
            desired_reduce_only=dec.ask_reduce_only,
        ):
            if resting_ask is not None:
                quotes_cancelled += 1
            if dec.ask_px is not None and dec.ask_sz > 0:
                resting_ask = (dec.ask_px, dec.ask_sz, dec.ask_reduce_only)
                ask_queue_ahead_sz = asz1 if abs(dec.ask_px - ba) <= max(1e-12, 1e-9 * abs(ba)) else 0.0
                quotes_placed += 1
            else:
                resting_ask = None
                ask_queue_ahead_sz = 0.0
        else:
            requotes_skipped += 1

        quote_rows.append(
            {
                "ts_ms": ts_ms,
                "mid_px": mid,
                "fair_px": dec.fair_px,
                "reservation_px": dec.reservation_px,
                "sigma_tau_bps": dec.sigma_tau_bps,
                "q_norm": dec.q_norm,
                "skew_bps": dec.skew_bps,
                "half_spread_bps": dec.half_spread_bps,
                "bid_px": dec.bid_px,
                "ask_px": dec.ask_px,
                "inventory_sz": ledger.net_sz,
                "net_pnl_usd": ledger.net_pnl_usd(mid),
            }
        )

    cleanup_cnt = int(resting_bid is not None) + int(resting_ask is not None)
    summary = MMSessionSummary(
        mode="l2_replay_sim",
        coin=spec.coin,
        started_ms=int(df[ts_col].iloc[0]),
        ended_ms=int(df[ts_col].iloc[-1]),
        ticks_observed=len(df),
        quotes_placed=quotes_placed,
        quotes_cancelled=quotes_cancelled,
        requotes_skipped_deadband=requotes_skipped,
        fills_count=len(fills),
        buy_fills=ledger.buy_fills,
        sell_fills=ledger.sell_fills,
        volume_usd=round(ledger.volume_usd, 2),
        maker_share_pct=100.0 if fills else 0.0,
        start_inventory_sz=0.0,
        end_inventory_sz=round(ledger.net_sz, spec.sz_decimals),
        max_abs_inventory_usd=round(ledger.max_abs_inv_usd, 2),
        avg_half_spread_bps=round(float(np.mean(half_spreads)), 2) if half_spreads else 0.0,
        avg_sigma_tau_bps=round(float(np.mean(sigmas)), 2) if sigmas else 0.0,
        realized_spread_pnl_usd=round(ledger.realized_pnl_usd, 4),
        inventory_mtm_pnl_usd=round(ledger.unrealized_pnl_usd(last_mid), 4),
        fees_usd=round(-ledger.fees_usd, 4),
        net_pnl_usd=round(ledger.net_pnl_usd(last_mid), 4),
        vw_markout_5s_bps=_compute_vw_markout(fills, mids_series, 5_000),
        vw_markout_30s_bps=_compute_vw_markout(fills, mids_series, 30_000),
        halt_events=halt_events[:20],
        final_cleanup_cancelled=cleanup_cnt,
    )
    return summary, pd.DataFrame(fills), pd.DataFrame(quote_rows)


def sweep_as_parameters_on_l2(
    l2_df: pd.DataFrame,
    spec: AssetSpec,
    *,
    trades_df: pd.DataFrame | None = None,
    gammas: tuple[float, ...] = (0.01, 0.03, 0.08, 0.15),
    kappas: tuple[float, ...] = (0.20, 0.35, 0.60),
    base_params: ASParams = ASParams(),
) -> pd.DataFrame:
    """Grid-sweep ``(gamma, kappa)`` on recorded L2 + trades to compare spread capture & markout."""
    rows: list[dict[str, Any]] = []
    for g in gammas:
        for k in sorted({round(float(kv), 4) for kv in kappas if kv > 0}):
            p = ASParams(**{**base_params.to_dict(), "gamma": float(g), "kappa": float(k)})
            summ, _, _ = simulate_avellaneda_stoikov_on_l2(l2_df, spec, trades_df=trades_df, params=p)
            rows.append(
                {
                    "gamma": float(g),
                    "kappa": float(k),
                    "fills": summ.fills_count,
                    "buy_fills": summ.buy_fills,
                    "sell_fills": summ.sell_fills,
                    "volume_usd": summ.volume_usd,
                    "avg_half_spread_bps": summ.avg_half_spread_bps,
                    "max_abs_inv_usd": summ.max_abs_inventory_usd,
                    "spread_pnl_usd": summ.realized_spread_pnl_usd,
                    "mtm_pnl_usd": summ.inventory_mtm_pnl_usd,
                    "fees_usd": summ.fees_usd,
                    "net_pnl_usd": summ.net_pnl_usd,
                    "markout_5s_bps": summ.vw_markout_5s_bps,
                    "markout_30s_bps": summ.vw_markout_30s_bps,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["net_pnl_usd", "fills"], ascending=[False, False]).reset_index(drop=True)
    return out
