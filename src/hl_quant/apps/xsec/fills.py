from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from collections.abc import Callable, Mapping
from hl_quant.alpha.xsec.config import XSecAlphaConfig, _fmt_iso_utc, _fmt_utc, _int_safe
from hl_quant.alpha.xsec.features import _compute_one_way_cost_bps, _pos_margin_locked_usd
from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.hl_telemetry_diagnostics import append_trade_timeline_snapshot, finalize_closed_position_timeline
from hl_quant.portfolio.accounting import FillCosts, PositionClose


@dataclass(frozen=True, slots=True)
class ExecutionBatch:
    ts_ms: int
    state_dir: Path
    state: dict[str, Any]
    positions: dict[str, dict[str, Any]]
    ctxs: dict[str, dict[str, Any]]
    trade_rows: list[dict[str, Any]]
    cfg: XSecAlphaConfig
    fresh_betas: dict[str, float]
    stopped_coins: dict[str, float]
    dd_cur: float
    btc_px_now: float
    closed_returns_bps: list[float]
    did_rebalance: bool
    did_drift_recenter: bool
    stop_neutrality_trimmed_coins: set[str]
    soft_trimmed_coins: dict[str, dict[str, float]]
    sig_meta: dict[str, Any]
    exec_valid_coins: list[str]
    exec_planned_targets: dict[str, float] | None
    build_sha: str
    cfg_hash: str


def _open_position(
    *,
    coin: str,
    eff_slippage_bps: float,
    raw_target_ntl: float,
    cur_px: float,
    sig_vols: dict[str, Any],
    sig_alpha_bps: dict[str, Any],
    position_beta: Callable[..., float],
    opening_cost_usd: float,
    open_cost: FillCosts,
    reason: str,
    batch: ExecutionBatch,
) -> None:
    new_side = "long" if raw_target_ntl > 0.0 else "short"
    opened_at = _fmt_iso_utc(batch.ts_ms)
    volatility = opt_finite_float(sig_vols.get(coin))
    new_pos = {
        "coin": coin,
        "side": new_side,
        "qty": raw_target_ntl / cur_px,
        "entry_px": cur_px,
        "last_mark_px": cur_px,
        **({"entry_btc_px": batch.btc_px_now, "last_btc_px": batch.btc_px_now} if batch.btc_px_now > 0.0 else {}),
        "notional_usd": round(abs(raw_target_ntl), 2),
        "signed_notional_usd": round(raw_target_ntl, 2),
        "margin_locked_usd": _pos_margin_locked_usd(raw_target_ntl, batch.cfg.per_leg_margin_leverage),
        "opened_ms": batch.ts_ms,
        "opened_at_utc": _fmt_utc(batch.ts_ms),
        "opened_at": opened_at,
        "last_accrual_ms": batch.ts_ms,
        "hours_held": 0.0,
        "entry_cost_usd": round(opening_cost_usd, 4),
        "entry_fee_usd": round(open_cost.fee, 4),
        "entry_slippage_usd": round(open_cost.slippage, 4),
        "cum_fee_usd": round(open_cost.fee, 4),
        "cum_slippage_usd": round(open_cost.slippage, 4),
        "cum_cost_usd": round(opening_cost_usd, 4),
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_resid_price_pnl_usd": 0.0,
        "partial_realized_pnl_usd": 0.0,
        "partial_realized_fees_usd": 0.0,
        "partial_realized_funding_usd": 0.0,
        "partial_realized_cost_usd": 0.0,
        "partial_realized_gross_pnl_usd": 0.0,
        "net_pnl_usd": round(-opening_cost_usd, 4),
        "btc_beta": position_beta(coin),
        **({"hourly_vol": round(volatility, 6)} if (volatility is not None and volatility > 0.0) else {}),
        "alpha_bps": round(float(sig_alpha_bps.get(coin, 0.0)), 2),
        "horizon_hours": 24.0,
        "build_sha": batch.build_sha,
        "config_hash": batch.cfg_hash,
    }
    batch.positions[coin] = new_pos
    batch.trade_rows.append(
        {
            "ts_ms": batch.ts_ms,
            "observed_at_utc": new_pos["opened_at_utc"],
            "opened_at": opened_at,
            "action": "OPEN",
            "coin": coin,
            "side": new_side,
            "notional_usd": round(abs(raw_target_ntl), 2),
            "price": cur_px,
            "qty_delta": new_pos["qty"],
            "qty_after": new_pos["qty"],
            "cost_usd": round(opening_cost_usd, 4),
            "entry_fee_usd": round(open_cost.fee, 4),
            "entry_slippage_usd": round(open_cost.slippage, 4),
            "exit_fee_usd": 0.0,
            "exit_slippage_usd": 0.0,
            "slippage_bps": round(eff_slippage_bps, 4),
            "exit_reason": reason,
            "build_sha": batch.build_sha,
            "config_hash": batch.cfg_hash,
        }
    )


def _close_position(
    *,
    coin: str,
    fee_part_usd: float,
    slip_part_usd: float,
    eff_slippage_bps: float,
    cur_px: float,
    cur_signed_ntl: float,
    trade_ntl: float,
    cur_pos: dict[str, Any],
    is_flip: bool,
    batch: ExecutionBatch,
) -> FillCosts:
    # Split exit vs new-side open fee cleanly on sign flip
    close_ntl = abs(cur_signed_ntl)
    close_ratio = min(1.0, max(0.0, close_ntl / trade_ntl)) if trade_ntl > 1e-9 else 1.0
    closing, opening = FillCosts(fee_part_usd, slip_part_usd).split(close_ratio)
    close_fee_part, close_slip_part, close_fee = closing.fee, closing.slippage, closing.total
    tot_fund = as_float(cur_pos.get("cum_funding_usd"))
    tot_price = as_float(cur_pos.get("cum_price_pnl_usd"))
    result = PositionClose.settle(
        funding=tot_fund, mark=tot_price, accrued_cost=as_float(cur_pos.get("cum_cost_usd")), exit_cost=close_fee
    )
    tot_cost = result.round_trip_cost
    final_net = round(result.net, 4)
    whole_tot_fund = round(tot_fund + as_float(cur_pos.get("partial_realized_funding_usd")), 4)
    whole_tot_cost = round(tot_cost + as_float(cur_pos.get("partial_realized_fees_usd")), 4)
    whole_final_net = round(final_net + as_float(cur_pos.get("partial_realized_pnl_usd")), 4)
    exit_rsn = (
        "per_coin_stop_loss"
        if coin in batch.stopped_coins
        else (
            "stop_loss_neutrality_trim"
            if coin in batch.stop_neutrality_trimmed_coins
            else (
                "neutrality_recenter"
                if batch.did_drift_recenter and not batch.did_rebalance
                else (
                    f"dd_halt({batch.dd_cur:.1f}%)"
                    if batch.dd_cur >= batch.cfg.dd_halt_entries_pct
                    else (
                        "zero_target_gross"
                        if batch.sig_meta.get("reason") == "zero_target_gross"
                        else ("signal_flip" if is_flip else "rebalance_exit")
                    )
                )
            )
        )
    )
    if coin in batch.stopped_coins:
        batch.state["stop_loss_triggers_count"] = int(batch.state.get("stop_loss_triggers_count") or 0) + 1
        if isinstance(batch.state.get("latent_target_weights"), dict):
            batch.state["latent_target_weights"].pop(coin, None)
    batch.state["closed_trades_count"] = int(batch.state.get("closed_trades_count") or 0) + 1
    if close_ntl > 0.0:
        batch.closed_returns_bps.append(round((final_net / close_ntl) * 1e4, 4))
    finalize_closed_position_timeline(
        batch.state_dir,
        strategy_id=batch.cfg.strategy_id,
        pair=coin,
        pos=cur_pos,
        ts_ms=batch.ts_ms,
        exit_reason=exit_rsn,
        cum_funding_usd=whole_tot_fund,
        cum_fees_usd=whole_tot_cost,
        net_pnl_usd=whole_final_net,
    )
    opened_iso_c = str(cur_pos.get("opened_at") or _fmt_iso_utc(_int_safe(cur_pos.get("opened_ms"), batch.ts_ms)))
    closed_iso_c = _fmt_iso_utc(batch.ts_ms)
    batch.trade_rows.append(
        {
            "ts_ms": batch.ts_ms,
            "observed_at_utc": _fmt_utc(batch.ts_ms),
            "opened_at": opened_iso_c,
            "closed_at": closed_iso_c,
            "action": "CLOSE",
            "coin": coin,
            "side": str(cur_pos.get("side") or ("long" if cur_signed_ntl > 0 else "short")),
            "notional_usd": round(close_ntl, 2),
            "price": cur_px,
            "qty_delta": -as_float(cur_pos.get("qty"), 0.0),
            "qty_after": 0.0,
            "cost_usd": round(close_fee, 4),
            "entry_fee_usd": round(as_float(cur_pos.get("entry_fee_usd"), 0.0), 4),
            "entry_slippage_usd": round(as_float(cur_pos.get("entry_slippage_usd"), 0.0), 4),
            "exit_fee_usd": round(close_fee_part, 4),
            "exit_slippage_usd": round(close_slip_part, 4),
            "slippage_bps": round(eff_slippage_bps, 4),
            "round_trip_cost_usd": round(tot_cost, 4),
            "funding_pnl_usd": round(tot_fund, 4),
            "basis_pnl_usd": round(tot_price, 4),
            "final_net_pnl_usd": final_net,
            "net_pnl_usd": final_net,
            "mae_bps": cur_pos.get("mae_bps"),
            "mfe_bps": cur_pos.get("mfe_bps"),
            "exit_reason": exit_rsn,
            "build_sha": cur_pos.get("build_sha") or batch.build_sha,
            "config_hash": cur_pos.get("config_hash") or batch.cfg_hash,
        }
    )
    batch.positions.pop(coin, None)
    return opening


def _resize_position(
    *,
    coin: str,
    fee_usd: float,
    fee_part_usd: float,
    slip_part_usd: float,
    eff_slippage_bps: float,
    raw_target_ntl: float,
    cur_px: float,
    cur_signed_ntl: float,
    trade_ntl: float,
    sig_vols: dict[str, Any],
    cur_pos: dict[str, Any],
    position_beta: Callable[..., float],
    batch: ExecutionBatch,
) -> None:
    # Same-side resize
    is_trim = abs(raw_target_ntl) < abs(cur_signed_ntl)
    old_qty = as_float(cur_pos.get("qty"), 0.0)
    old_abs_qty = abs(old_qty)
    new_qty = raw_target_ntl / cur_px
    new_abs_qty = abs(new_qty)
    cur_pos["qty"] = new_qty
    cur_pos["last_mark_px"] = cur_px
    if batch.btc_px_now > 0.0:
        cur_pos["last_btc_px"] = batch.btc_px_now
    cur_pos["notional_usd"] = round(abs(raw_target_ntl), 2)
    cur_pos["signed_notional_usd"] = round(raw_target_ntl, 2)
    cur_pos["margin_locked_usd"] = _pos_margin_locked_usd(raw_target_ntl, batch.cfg.per_leg_margin_leverage)
    trim_row_extras: dict[str, Any] = {}
    if is_trim:
        keep_ratio = abs(raw_target_ntl) / max(abs(cur_signed_ntl), 1e-9)
        trim_ratio = max(0.0, 1.0 - keep_ratio)
        prev_price_pnl = as_float(cur_pos.get("cum_price_pnl_usd"))
        prev_resid_price_pnl = as_float(cur_pos.get("cum_resid_price_pnl_usd"), prev_price_pnl)
        prev_fund = as_float(cur_pos.get("cum_funding_usd"))
        prev_cost = as_float(cur_pos.get("cum_cost_usd"))
        prev_fee = as_float(cur_pos.get("cum_fee_usd"))
        prev_slip = as_float(cur_pos.get("cum_slippage_usd"))
        prev_entry_fee = as_float(cur_pos.get("entry_fee_usd"))
        prev_entry_slip = as_float(cur_pos.get("entry_slippage_usd"))
        trim_fund_usd = trim_ratio * prev_fund
        trim_price_usd = trim_ratio * prev_price_pnl
        result = PositionClose.settle(
            funding=prev_fund, mark=prev_price_pnl, accrued_cost=prev_cost, exit_cost=fee_usd, fraction=trim_ratio
        )
        trim_rt_fees_usd = result.round_trip_cost
        trim_net_pnl_usd = result.net
        cur_pos["cum_price_pnl_usd"] = round(prev_price_pnl * keep_ratio, 4)
        cur_pos["cum_resid_price_pnl_usd"] = round(prev_resid_price_pnl * keep_ratio, 4)
        cur_pos["cum_funding_usd"] = round(prev_fund * keep_ratio, 4)
        cur_pos["cum_cost_usd"] = round(prev_cost * keep_ratio, 4)
        cur_pos["cum_fee_usd"] = round(prev_fee * keep_ratio, 4)
        cur_pos["cum_slippage_usd"] = round(prev_slip * keep_ratio, 4)
        cur_pos["entry_fee_usd"] = round(prev_entry_fee * keep_ratio, 4)
        cur_pos["entry_slippage_usd"] = round(prev_entry_slip * keep_ratio, 4)
        cur_pos["net_pnl_usd"] = round(
            cur_pos["cum_price_pnl_usd"] + cur_pos["cum_funding_usd"] - cur_pos["cum_cost_usd"],
            4,
        )
        cur_pos["partial_realized_pnl_usd"] = round(
            as_float(cur_pos.get("partial_realized_pnl_usd")) + trim_net_pnl_usd,
            4,
        )
        cur_pos["partial_realized_fees_usd"] = round(
            as_float(cur_pos.get("partial_realized_fees_usd")) + trim_rt_fees_usd,
            4,
        )
        cur_pos["partial_realized_funding_usd"] = round(
            as_float(cur_pos.get("partial_realized_funding_usd")) + trim_fund_usd,
            4,
        )
        cur_pos["partial_realized_cost_usd"] = cur_pos["partial_realized_fees_usd"]
        cur_pos["partial_realized_gross_pnl_usd"] = round(
            as_float(cur_pos.get("partial_realized_gross_pnl_usd")) + trim_price_usd + trim_fund_usd,
            4,
        )
        if coin in batch.soft_trimmed_coins:
            cur_pos["soft_trim_applied"] = True
            cur_pos["soft_trim_max_qty"] = new_abs_qty
            cur_pos["soft_trim_ts_ms"] = batch.ts_ms
            batch.state["soft_trim_triggers_count"] = int(batch.state.get("soft_trim_triggers_count") or 0) + 1
        try:
            from hl_quant.portfolio.leg_marks import extract_leg_marks

            trim_leg_marks = extract_leg_marks(cur_pos) or {}
        except Exception:
            trim_leg_marks = {}
        append_trade_timeline_snapshot(
            cur_pos,
            ts_ms=batch.ts_ms,
            cum_funding_usd=round(
                cur_pos["cum_funding_usd"] + cur_pos["partial_realized_funding_usd"],
                4,
            ),
            cum_fees_usd=round(
                cur_pos["cum_cost_usd"] + cur_pos["partial_realized_fees_usd"],
                4,
            ),
            net_pnl_usd=round(
                cur_pos["net_pnl_usd"] + cur_pos["partial_realized_pnl_usd"],
                4,
            ),
            event="PARTIAL_CLOSE",
            px_long=trim_leg_marks.get("px_long"),
            px_short=trim_leg_marks.get("px_short"),
        )
        trim_row_extras = {
            "round_trip_cost_usd": round(trim_rt_fees_usd, 4),
            "funding_pnl_usd": round(trim_fund_usd, 4),
            "basis_pnl_usd": round(trim_price_usd, 4),
            "final_net_pnl_usd": round(trim_net_pnl_usd, 4),
            "mae_bps": cur_pos.get("mae_bps"),
            "mfe_bps": cur_pos.get("mfe_bps"),
        }
    else:
        add_abs_qty = max(0.0, new_abs_qty - old_abs_qty)
        if old_abs_qty > 1e-12 and add_abs_qty > 1e-12 and new_abs_qty > 1e-12:
            old_epx = as_float(cur_pos.get("entry_px"), cur_px)
            cur_pos["entry_px"] = (old_abs_qty * old_epx + add_abs_qty * cur_px) / new_abs_qty
            if batch.btc_px_now > 0.0:
                old_ebtc = as_float(cur_pos.get("entry_btc_px"), batch.btc_px_now)
                cur_pos["entry_btc_px"] = (old_abs_qty * old_ebtc + add_abs_qty * batch.btc_px_now) / new_abs_qty
        cur_pos["cum_fee_usd"] = round(as_float(cur_pos.get("cum_fee_usd")) + fee_part_usd, 4)
        cur_pos["cum_slippage_usd"] = round(as_float(cur_pos.get("cum_slippage_usd")) + slip_part_usd, 4)
        cur_pos["cum_cost_usd"] = round(as_float(cur_pos.get("cum_cost_usd")) + fee_usd, 4)
        cur_pos["net_pnl_usd"] = round(
            as_float(cur_pos.get("cum_price_pnl_usd"))
            + as_float(cur_pos.get("cum_funding_usd"))
            - cur_pos["cum_cost_usd"],
            4,
        )
    cur_pos["btc_beta"] = position_beta(coin, as_float(cur_pos.get("btc_beta"), 1.0))
    vol_r = opt_finite_float(sig_vols.get(coin))
    if vol_r is not None and vol_r > 0.0:
        cur_pos["hourly_vol"] = round(vol_r, 6)
    resize_exit_rsn = (
        "per_coin_soft_trim"
        if (is_trim and coin in batch.soft_trimmed_coins)
        else (
            "stop_loss_neutrality_trim"
            if (is_trim and coin in batch.stop_neutrality_trimmed_coins)
            else (
                "neutrality_recenter" if (batch.did_drift_recenter and not batch.did_rebalance) else "rebalance_resize"
            )
        )
    )
    batch.trade_rows.append(
        {
            "ts_ms": batch.ts_ms,
            "observed_at_utc": _fmt_utc(batch.ts_ms),
            "timestamp_utc": _fmt_iso_utc(batch.ts_ms),
            "opened_at": str(
                cur_pos.get("opened_at") or _fmt_iso_utc(_int_safe(cur_pos.get("opened_ms"), batch.ts_ms))
            ),
            "action": "PARTIAL_CLOSE" if is_trim else "REBALANCE",
            "is_trim": bool(is_trim),
            "coin": coin,
            "side": str(cur_pos.get("side") or ("long" if raw_target_ntl > 0 else "short")),
            "notional_usd": round(trade_ntl, 2),
            "price": cur_px,
            "qty_delta": new_qty - old_qty,
            "qty_after": new_qty,
            "cost_usd": round(fee_usd, 4),
            "entry_fee_usd": 0.0 if is_trim else round(fee_part_usd, 4),
            "entry_slippage_usd": 0.0 if is_trim else round(slip_part_usd, 4),
            "exit_fee_usd": round(fee_part_usd, 4) if is_trim else 0.0,
            "exit_slippage_usd": round(slip_part_usd, 4) if is_trim else 0.0,
            "slippage_bps": round(eff_slippage_bps, 4),
            **trim_row_extras,
            "exit_reason": resize_exit_rsn,
            "build_sha": cur_pos.get("build_sha") or batch.build_sha,
            "config_hash": cur_pos.get("config_hash") or batch.cfg_hash,
        }
    )


def execute_targets(
    *,
    tick_costs: float,
    rebal_turnover_usd: float,
    fee_override_by_coin: Mapping[str, float | dict[str, float]] | None,
    batch: ExecutionBatch,
) -> tuple[float, float]:
    sig_betas = dict_or_empty(batch.sig_meta.get("betas"))
    sig_vols = dict_or_empty(batch.sig_meta.get("vols"))
    sig_alpha_bps = dict_or_empty(batch.sig_meta.get("alpha_bps_by_coin"))

    def position_beta(symbol: str, previous: float = 1.0) -> float:
        signal_beta = as_float(sig_betas.get(symbol), previous)
        return round(as_float(batch.fresh_betas.get(symbol), signal_beta), 4)

    # Phase C: execute finalized planned orders (full rebalance OR neutrality-only drift re-center)
    if batch.exec_planned_targets is not None:
        for coin in batch.exec_valid_coins:
            c_ctx = batch.ctxs[coin]
            cur_px = as_float(c_ctx.get("mark_px"), 0.0)
            imp_bps_opt = opt_finite_float(c_ctx.get("impact_spread_bps"))
            imp_bps = (
                imp_bps_opt if (imp_bps_opt is not None and imp_bps_opt >= 0.0) else batch.cfg.max_impact_spread_bps
            )
            fee_bps, slippage_bps, one_way_bps = _compute_one_way_cost_bps(
                batch.cfg, imp_bps, urgent=coin in batch.stopped_coins or coin in batch.soft_trimmed_coins
            )

            raw_target_ntl = batch.exec_planned_targets.get(coin, 0.0)
            cur_pos = batch.positions.get(coin)
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0) if cur_pos else 0.0
            delta_ntl = raw_target_ntl - cur_signed_ntl
            is_closing = raw_target_ntl == 0.0 and cur_pos is not None
            is_flip = (cur_signed_ntl * raw_target_ntl) < -1e-6

            trade_ntl = abs(delta_ntl)
            if trade_ntl <= 1e-6:
                if cur_pos is not None and (coin in batch.fresh_betas or coin in sig_betas):
                    cur_pos["btc_beta"] = position_beta(coin, as_float(cur_pos.get("btc_beta"), 1.0))
                continue

            if fee_override_by_coin is not None and coin in fee_override_by_coin:
                ov = fee_override_by_coin[coin]
                if isinstance(ov, dict):
                    fee_part_usd = max(0.0, as_float(ov.get("fee_usd"), 0.0))
                    slip_part_usd = max(0.0, as_float(ov.get("slippage_usd"), 0.0))
                    fee_usd = max(0.0, as_float(ov.get("cost_usd"), fee_part_usd + slip_part_usd))
                    eff_slippage_bps = as_float(
                        ov.get("slippage_bps"),
                        (slip_part_usd / trade_ntl * 1e4) if trade_ntl > 1e-9 else 0.0,
                    )
                else:
                    fee_usd = max(0.0, as_float(ov, 0.0))
                    fee_share = (fee_bps / one_way_bps) if one_way_bps > 1e-9 else 0.5
                    fee_part_usd = fee_usd * fee_share
                    slip_part_usd = max(0.0, fee_usd - fee_part_usd)
                    eff_slippage_bps = (slip_part_usd / trade_ntl * 1e4) if trade_ntl > 1e-9 else 0.0
            else:
                fee_part_usd = trade_ntl * (fee_bps * 1e-4)
                slip_part_usd = trade_ntl * (slippage_bps * 1e-4)
                fee_usd = fee_part_usd + slip_part_usd
                eff_slippage_bps = slippage_bps

            tick_costs += fee_usd
            rebal_turnover_usd += trade_ntl
            if is_closing or is_flip:
                assert cur_pos is not None
                open_cost = _close_position(
                    coin=coin,
                    fee_part_usd=fee_part_usd,
                    slip_part_usd=slip_part_usd,
                    eff_slippage_bps=eff_slippage_bps,
                    cur_px=cur_px,
                    cur_signed_ntl=cur_signed_ntl,
                    trade_ntl=trade_ntl,
                    cur_pos=cur_pos,
                    is_flip=is_flip,
                    batch=batch,
                )
                if not is_flip:
                    continue
                opening_cost_usd = open_cost.total
                reason = "signal_flip_open"
            elif cur_pos is not None:
                _resize_position(
                    coin=coin,
                    fee_usd=fee_usd,
                    fee_part_usd=fee_part_usd,
                    slip_part_usd=slip_part_usd,
                    eff_slippage_bps=eff_slippage_bps,
                    raw_target_ntl=raw_target_ntl,
                    cur_px=cur_px,
                    cur_signed_ntl=cur_signed_ntl,
                    trade_ntl=trade_ntl,
                    sig_vols=sig_vols,
                    cur_pos=cur_pos,
                    position_beta=position_beta,
                    batch=batch,
                )
                continue
            else:
                open_cost = FillCosts(fee_part_usd, slip_part_usd)
                opening_cost_usd = fee_usd
                reason = (
                    "neutrality_recenter"
                    if (batch.did_drift_recenter and not batch.did_rebalance)
                    else "rebalance_open"
                )
            _open_position(
                coin=coin,
                eff_slippage_bps=eff_slippage_bps,
                raw_target_ntl=raw_target_ntl,
                cur_px=cur_px,
                sig_vols=sig_vols,
                sig_alpha_bps=sig_alpha_bps,
                position_beta=position_beta,
                opening_cost_usd=opening_cost_usd,
                open_cost=open_cost,
                reason=reason,
                batch=batch,
            )
    return tick_costs, rebal_turnover_usd
