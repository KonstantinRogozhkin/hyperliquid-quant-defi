"""Hyperliquid Testnet ALO (post-only) execution engine with reconciliation and kill-switch.

Safety contract:
* Hard-pinned to ``https://api.hyperliquid-testnet.xyz`` (never targets mainnet).
* Defaults to dry-run; live Testnet order submission requires explicit ``execute=True``
  plus ``HL_TESTNET_PRIVATE_KEY`` and ``HL_TESTNET_ACCOUNT_ADDRESS``.
* Enforces Hyperliquid's exact perp price/size rounding (5 significant figures,
  ``max_decimals = 6 - szDecimals``), child-order slicing, position reconciliation,
  and pre-trade kill-switch gates.

This module is the stable entry point. Shared types and the pinned endpoint live in
:mod:`hl_quant.execution.contracts`, the adapters in ``hl_quant.execution.adapters`` and the executor itself in
``hl_quant.execution.testnet``; every former name is re-exported from here. ``hl_quant.execution`` never imports
this module back.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time as time
from types import ModuleType
from typing import Any, Iterable, Sequence

from hl_quant.execution.alo_submit import _submit_alo_orders as _submit_alo_orders
from hl_quant.execution.testnet_account import IncompleteAccountError as IncompleteAccountError
from hl_quant.execution.order_replies import (
    _accepted_notional_usd as _accepted_notional_usd,
    _bbo_from_post_only_rejection as _bbo_from_post_only_rejection,
    _extract_batch_statuses as _extract_batch_statuses,
    _extract_ioc_filled_sz as _extract_ioc_filled_sz,
    _is_post_only_cross_rejection as _is_post_only_cross_rejection,
    _order_record_succeeded as _order_record_succeeded,
    _resting_orders_from_replies as _resting_orders_from_replies,
    _unknown_status_record as _unknown_status_record,
    cancel_failed_coins as cancel_failed_coins,
    cancelled_orders_count as cancelled_orders_count,
    extract_hl_order_statuses as extract_hl_order_statuses,
)
from hl_quant.execution.testnet_telegram import (
    format_testnet_telegram_rich_html as format_testnet_telegram_rich_html,
)
from hl_quant.execution.adapters.dry_run import (
    DryRunAdapter as DryRunAdapter,
)
from hl_quant.execution.adapters.hl_testnet_sdk import (
    HyperliquidTestnetSDKAdapter as HyperliquidTestnetSDKAdapter,
)
from hl_quant.execution.contracts import (
    TESTNET_API_URL as TESTNET_API_URL,
    TESTNET_INFO_URL as TESTNET_INFO_URL,
    ExchangeAdapter as ExchangeAdapter,
)
from hl_quant.execution.testnet.audit_ids import (
    load_logged_order_coins as load_logged_order_coins,
    load_logged_order_oids as load_logged_order_oids,
)
from hl_quant.execution.testnet.cycle.run import (
    execute_rebalance_cycle as execute_rebalance_cycle,
)
from hl_quant.execution.testnet.info import (
    _level_px as _level_px,
    _post_testnet_info as _post_testnet_info,
    _top_n_depth_usd as _top_n_depth_usd,
    fetch_testnet_account as fetch_testnet_account,
    fetch_testnet_bbo as fetch_testnet_bbo,
    fetch_testnet_book_tops as fetch_testnet_book_tops,
    fetch_testnet_book_tops_and_depth as fetch_testnet_book_tops_and_depth,
    fetch_testnet_funding_apr as fetch_testnet_funding_apr,
    fetch_testnet_meta as fetch_testnet_meta,
    strip_own_orders_from_l2_levels as strip_own_orders_from_l2_levels,
    two_sided_bbo as two_sided_bbo,
)
from hl_quant.execution.testnet.leg_reconcile.run import (
    reconcile_unhedged_leg_imbalance as reconcile_unhedged_leg_imbalance,
)
from hl_quant.execution.testnet.leverage import (
    _entry_leverage_set as _entry_leverage_set,
    leverage_update_ok as leverage_update_ok,
)
from hl_quant.execution.testnet.pairs import (
    DEFAULT_PAIR_MAX_RESIDUAL_USD as DEFAULT_PAIR_MAX_RESIDUAL_USD,
    DEFAULT_PAIR_UNHEDGED_TTL_S as DEFAULT_PAIR_UNHEDGED_TTL_S,
    PAIR_ACTION_CHASE_SECOND_LEG as PAIR_ACTION_CHASE_SECOND_LEG,
    PAIR_ACTION_HOLD as PAIR_ACTION_HOLD,
    PAIR_ACTION_TTL_UNWIND_FIRST_LEG as PAIR_ACTION_TTL_UNWIND_FIRST_LEG,
    PAIR_STATUS_CLOSED as PAIR_STATUS_CLOSED,
    PAIR_STATUS_HEDGED as PAIR_STATUS_HEDGED,
    PAIR_STATUS_PARTIAL_UNHEDGED as PAIR_STATUS_PARTIAL_UNHEDGED,
    PAIR_STATUS_PENDING as PAIR_STATUS_PENDING,
    PAIR_STATUS_TTL_EXPIRED_UNWIND as PAIR_STATUS_TTL_EXPIRED_UNWIND,
    VALID_PAIR_STATUSES as VALID_PAIR_STATUSES,
    PairExecutionController as PairExecutionController,
    PairExecutionState as PairExecutionState,
    _extract_mid_from_bbo_or_px as _extract_mid_from_bbo_or_px,
    audit_paired_universe_parity as audit_paired_universe_parity,
    canonical_pair_id as canonical_pair_id,
)
from hl_quant.execution.testnet.planner import (
    ORPHAN_MIN_CLOSE_USD as ORPHAN_MIN_CLOSE_USD,
    _emit_sliced_alo_leg as _emit_sliced_alo_leg,
    _passive_alo_limit_px as _passive_alo_limit_px,
    load_mm_calibration_kappa as load_mm_calibration_kappa,
    orphan_residual_notional_usd as orphan_residual_notional_usd,
    plan_orphan_unwind_orders as plan_orphan_unwind_orders,
    plan_rebalance_orders as plan_rebalance_orders,
)
from hl_quant.execution.testnet.state_files import (
    _atomic_write_json as _atomic_write_json,
    _load_coin_sl_cooldowns as _load_coin_sl_cooldowns,
    _save_coin_sl_cooldowns as _save_coin_sl_cooldowns,
    detect_coin_stop_loss_and_cooldowns as detect_coin_stop_loss_and_cooldowns,
    hwm_file_lock as hwm_file_lock,
)
from hl_quant.execution.testnet.two_leg.hedge import (
    _ioc_filled_sz as _ioc_filled_sz,
)
from hl_quant.execution.testnet.two_leg.run import (
    _execute_two_leg_sequential as _execute_two_leg_sequential,
)
from hl_quant.risk.precision import (
    _POW10 as _POW10,
    _collared_reduce_only_px as _collared_reduce_only_px,
    _ioc_cross_price as _ioc_cross_price,
    _orphan_close_px as _orphan_close_px,
    _round_hl_ioc_price as _round_hl_ioc_price,
    _safe_finite_float as _safe_finite_float,
    _step_order_passive_one_tick as _step_order_passive_one_tick,
    compute_kappa_alo_passive_px as compute_kappa_alo_passive_px,
    compute_resilience_child_slice_plan as compute_resilience_child_slice_plan,
    round_hl_price as round_hl_price,
    round_hl_size as round_hl_size,
    safe_int as safe_int,
)
from hl_quant.risk.violations import (
    ACCOUNT_RISK_VIOLATIONS as ACCOUNT_RISK_VIOLATIONS,
    DATA_INTEGRITY_VIOLATIONS as DATA_INTEGRITY_VIOLATIONS,
    DEFAULT_MIN_PERPS_EQUITY_USD as DEFAULT_MIN_PERPS_EQUITY_USD,
    DEFAULT_SPOT_USDC_BUFFER_USD as DEFAULT_SPOT_USDC_BUFFER_USD,
    DEFAULT_TESTNET_BLOCKED_COINS as DEFAULT_TESTNET_BLOCKED_COINS,
    DEFAULT_TESTNET_LIQUID_ALLOWLIST as DEFAULT_TESTNET_LIQUID_ALLOWLIST,
    TOP15_LIQUID_TESTNET_WHITELIST as TOP15_LIQUID_TESTNET_WHITELIST,
    DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS as DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS,
    DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD as DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD,
    FLATTEN_VIOLATIONS as FLATTEN_VIOLATIONS,
    HARD_DATA_VIOLATIONS as HARD_DATA_VIOLATIONS,
    LIQUID_MAJOR_COINS as LIQUID_MAJOR_COINS,
    AccountSnapshot as AccountSnapshot,
    AssetSpec as AssetSpec,
    BookDepthUSD as BookDepthUSD,
    BookTop as BookTop,
    PlannedOrder as PlannedOrder,
    RiskLimits as RiskLimits,
    _coin_liquidity_rank as _coin_liquidity_rank,
    _effective_entry_oracle_dev_cap as _effective_entry_oracle_dev_cap,
    account_gross_notional_usd as account_gross_notional_usd,
    allowlist_blocked_coins as allowlist_blocked_coins,
    cap_targets_to_top_liquid_coins as cap_targets_to_top_liquid_coins,
    capital_loss_pct as capital_loss_pct,
    unit_nav_capital_base as unit_nav_capital_base,
    check_kill_switch as check_kill_switch,
    classify_violations as classify_violations,
    compute_risk_config_hash as compute_risk_config_hash,
    diagnose_spot_to_perp_collateral as diagnose_spot_to_perp_collateral,
    drawdown_pct as drawdown_pct,
    effective_perp_equity_usd as effective_perp_equity_usd,
    enforce_paper_live_universe_parity as enforce_paper_live_universe_parity,
    evaluate_coin_stop_losses as evaluate_coin_stop_losses,
    evaluate_testnet_l2_liquidity_filters as evaluate_testnet_l2_liquidity_filters,
    filter_unquoted_targets as filter_unquoted_targets,
    is_funding_settlement_blackout as is_funding_settlement_blackout,
    is_pre_settlement_neg_funding_trap as is_pre_settlement_neg_funding_trap,
    liquidity_whitelist_blocked_coins as liquidity_whitelist_blocked_coins,
    neutralize_target_weights as neutralize_target_weights,
    oracle_band_blocked_coins as oracle_band_blocked_coins,
    stale_exit_quotes as stale_exit_quotes,
    thin_book_blocked_coins as thin_book_blocked_coins,
    toxic_asset_blocked_coins as toxic_asset_blocked_coins,
)


@dataclass(frozen=True, slots=True)
class SubAccountRegistry:
    """Maps strategy sleeves to isolated Hyperliquid Testnet sub-account/agent addresses."""

    sleeve_addresses: dict[str, str]
    api_url: str = TESTNET_API_URL

    def __post_init__(self) -> None:
        if self.api_url != TESTNET_API_URL:
            raise ValueError(f"SubAccountRegistry is hard-pinned to {TESTNET_API_URL}")
        seen: dict[str, str] = {}
        for sleeve_id, raw_addr in self.sleeve_addresses.items():
            addr = str(raw_addr or "").strip()
            if not (addr.startswith("0x") and len(addr) == 42 and all(ch in "0123456789abcdefABCDEF" for ch in addr[2:])):
                raise ValueError(f"Invalid EVM address for sleeve {sleeve_id!r}: {raw_addr!r}")
            low = addr.lower()
            if low in seen and seen[low] != sleeve_id:
                raise ValueError(f"Duplicate sub-account address {addr} shared between {seen[low]} and {sleeve_id}")
            seen[low] = sleeve_id

    @classmethod
    def from_env(cls, env_var: str = "HL_TESTNET_SUBACCOUNTS_JSON") -> "SubAccountRegistry":
        raw = os.environ.get(env_var, "").strip()
        if not raw:
            return cls(sleeve_addresses={})
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"{env_var} must be a JSON object mapping sleeve_id -> 0x address")
        return cls(sleeve_addresses={str(k): str(v) for k, v in parsed.items()})

    def address_for(self, sleeve_id: str) -> str | None:
        return self.sleeve_addresses.get(sleeve_id)


def _normalize_trade_side_sign(raw_side: Any) -> float:
    s = str(raw_side or "").strip().lower()
    if s in {"buy", "b", "long", "+1", "1"}:
        return 1.0
    if s in {"sell", "s", "a", "short", "-1"}:
        return -1.0
    return 0.0


def compute_execution_shortfall_breakdown(
    paper_target_weights: dict[str, float],
    live_positions_usd: dict[str, float] | None = None,
    pre_trade_bbo_mids: dict[str, float | tuple[float, float, int]] | None = None,
    exec_prices: dict[str, float] | None = None,
    post_trade_markouts_bps: dict[str, float | dict[str, float]] | None = None,
    *,
    live_fills: Sequence[dict[str, Any]] | None = None,
    equity_usd: float = 0.0,
    paper_fee_bps: float = 1.5,
    live_fee_bps: float | dict[str, float] | None = None,
    universe_mismatch_pnl_usd: dict[str, float] | None = None,
    current_mids: dict[str, float | tuple[float, float, int]] | None = None,
    unhedged_drift_by_pair_usd: dict[str, float] | None = None,
    unhedged_events: Sequence[dict[str, Any]] | None = None,
    partial_fill_drift_usd: float | None = None,
) -> dict[str, Any]:
    """Decompose live-vs-paper execution tracking diff (bps) into 5 additive components.

    Sign convention (``live_minus_paper_bps``): negative bps indicate execution drag / shortfall
    hurting live relative to paper; positive bps indicate execution improvement. ``total_shortfall_bps``
    is guaranteed to equal the exact sum of the 5 rounded component bps fields.
    """
    paper_active_upper = {
        str(c).strip().upper()
        for c, w in (paper_target_weights or {}).items()
        if str(c).strip() and isinstance(w, (int, float)) and math.isfinite(float(w)) and abs(float(w)) > 1e-9
    }
    pos_map: dict[str, float] = {}
    for raw_c, raw_v in (live_positions_usd or {}).items():
        c = str(raw_c or "").strip()
        if not c:
            continue
        try:
            v = float(raw_v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and abs(v) > 1e-9:
            pos_map[c] = v

    mids_pre = {
        str(c).strip(): m
        for c, raw in (pre_trade_bbo_mids or {}).items()
        if str(c).strip() and (m := _extract_mid_from_bbo_or_px(raw)) is not None
    }
    mids_cur = {
        str(c).strip(): m
        for c, raw in (current_mids or {}).items()
        if str(c).strip() and (m := _extract_mid_from_bbo_or_px(raw)) is not None
    }
    exec_map: dict[str, float] = {}
    for raw_c, raw_px in (exec_prices or {}).items():
        c = str(raw_c or "").strip()
        if not c:
            continue
        px = _extract_mid_from_bbo_or_px(raw_px)
        if px is not None:
            exec_map[c] = px

    # Build normalized list of execution fills (either caller-supplied or synthesized from positions/prices).
    norm_fills: list[dict[str, Any]] = []
    if live_fills is not None:
        for fl in live_fills:
            if isinstance(fl, dict):
                norm_fills.append(dict(fl))
    else:
        for c, signed_usd in sorted(pos_map.items()):
            norm_fills.append(
                {
                    "coin": c,
                    "side": "buy" if signed_usd > 0.0 else "sell",
                    "notional_usd": abs(signed_usd),
                    "exec_px": exec_map.get(c),
                    "arrival_mid": mids_pre.get(c),
                }
            )

    def _resolve_live_fee_bps(coin: str, fl: dict[str, Any]) -> float:
        raw_fb = fl.get("fee_bps")
        if raw_fb is not None and not isinstance(raw_fb, bool):
            try:
                v = float(raw_fb)
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
        if isinstance(live_fee_bps, dict):
            raw_c = live_fee_bps.get(coin)
            if raw_c is not None:
                try:
                    v = float(raw_c)
                    if math.isfinite(v):
                        return v
                except (TypeError, ValueError):
                    pass
        elif live_fee_bps is not None:
            try:
                v = float(live_fee_bps)
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
        tif_s = str(fl.get("tif") or fl.get("liquidity") or "").strip().lower()
        if tif_s in {"ioc", "taker", "market"}:
            return 4.5
        return float(paper_fee_bps)

    def _resolve_markout_bps(coin: str, fl: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
        mk5: float | None = None
        mk30: float | None = None
        eff: float | None = None
        for k_attr, target in (("markout_5s_bps", "5s"), ("markout_30s_bps", "30s"), ("markout_bps", "eff")):
            raw_m = fl.get(k_attr)
            if raw_m is not None and not isinstance(raw_m, bool):
                try:
                    mv = float(raw_m)
                    if math.isfinite(mv):
                        if target == "5s":
                            mk5 = mv
                        elif target == "30s":
                            mk30 = mv
                        else:
                            eff = mv
                except (TypeError, ValueError):
                    pass
        if eff is None and mk5 is None and mk30 is None and post_trade_markouts_bps and coin in post_trade_markouts_bps:
            raw_pm = post_trade_markouts_bps[coin]
            if isinstance(raw_pm, dict):
                for key5 in ("5s", "+5s", "markout_5s_bps"):
                    if key5 in raw_pm and raw_pm[key5] is not None:
                        try:
                            mv = float(raw_pm[key5])
                            if math.isfinite(mv):
                                mk5 = mv
                                break
                        except (TypeError, ValueError):
                            pass
                for key30 in ("30s", "+30s", "markout_30s_bps"):
                    if key30 in raw_pm and raw_pm[key30] is not None:
                        try:
                            mv = float(raw_pm[key30])
                            if math.isfinite(mv):
                                mk30 = mv
                                break
                        except (TypeError, ValueError):
                            pass
                if mk30 is not None:
                    eff = mk30
                elif mk5 is not None:
                    eff = mk5
            elif raw_pm is not None and not isinstance(raw_pm, bool):
                try:
                    mv = float(raw_pm)
                    if math.isfinite(mv):
                        eff = mv
                except (TypeError, ValueError):
                    pass
        if eff is None:
            eff = mk30 if mk30 is not None else mk5
        return eff, mk5, mk30

    # Determine denominator (equity_usd preferred; else gross notional fallback).
    gross_fill_ntl = 0.0
    for fl in norm_fills:
        c = str(fl.get("coin") or "").strip()
        ntl = _safe_finite_float(fl.get("notional_usd"), 0.0)
        if ntl <= 0.0:
            sz = abs(_safe_finite_float(fl.get("sz"), 0.0))
            px = _extract_mid_from_bbo_or_px(fl.get("exec_px") or fl.get("px")) or exec_map.get(c) or mids_pre.get(c) or 0.0
            ntl = sz * px
        gross_fill_ntl += abs(ntl)
    gross_pos_ntl = sum(abs(v) for v in pos_map.values())
    eq_clean = float(equity_usd) if (isinstance(equity_usd, (int, float)) and math.isfinite(float(equity_usd)) and float(equity_usd) > 0.0) else 0.0
    denom_usd = eq_clean if eq_clean > 0.0 else max(gross_fill_ntl, gross_pos_ntl, 1.0)

    # 1. Universe mismatch (live positions or fills on coins outside active paper_target_weights).
    mismatch_coins: set[str] = set()
    mismatch_notional_usd = 0.0
    mismatch_usd = 0.0
    explicit_mismatch_coins: set[str] = set()

    for c, signed_usd in pos_map.items():
        if c.upper() not in paper_active_upper:
            mismatch_coins.add(c)
            mismatch_notional_usd += abs(signed_usd)
            if universe_mismatch_pnl_usd is not None and c in universe_mismatch_pnl_usd:
                mismatch_usd += _safe_finite_float(universe_mismatch_pnl_usd[c], 0.0)
                explicit_mismatch_coins.add(c)
            elif c in mids_cur and c in mids_pre:
                mismatch_usd += signed_usd * ((mids_cur[c] - mids_pre[c]) / mids_pre[c])
                explicit_mismatch_coins.add(c)

    if universe_mismatch_pnl_usd:
        for raw_c, raw_pnl in universe_mismatch_pnl_usd.items():
            c = str(raw_c or "").strip()
            if c and c not in explicit_mismatch_coins and c.upper() not in paper_active_upper:
                mismatch_coins.add(c)
                mismatch_usd += _safe_finite_float(raw_pnl, 0.0)
                explicit_mismatch_coins.add(c)

    # 2, 4, 5. Per-fill spread slippage, adverse markout, and fee diff (plus off-universe fallback into mismatch).
    spread_slip_usd = 0.0
    markout_usd = 0.0
    fee_diff_usd = 0.0
    drift_usd = 0.0
    fills_analyzed = 0
    mk5_weighted_num = 0.0
    mk5_weighted_den = 0.0
    mk30_weighted_num = 0.0
    mk30_weighted_den = 0.0

    for fl in norm_fills:
        c = str(fl.get("coin") or "").strip()
        if not c:
            continue
        sgn = _normalize_trade_side_sign(fl.get("side"))
        if sgn == 0.0 and c in pos_map:
            sgn = 1.0 if pos_map[c] > 0.0 else -1.0
        px = _extract_mid_from_bbo_or_px(fl["exec_px"] if fl.get("exec_px") is not None else fl.get("px"))
        if px is None:
            px = exec_map.get(c)
        mid = _extract_mid_from_bbo_or_px(fl["arrival_mid"] if fl.get("arrival_mid") is not None else fl.get("pre_trade_mid"))
        if mid is None:
            mid = mids_pre.get(c)
        ntl = abs(_safe_finite_float(fl.get("notional_usd"), 0.0))
        if ntl <= 0.0:
            sz = abs(_safe_finite_float(fl.get("sz"), 0.0))
            ref_p = px or mid or 0.0
            ntl = sz * ref_p
        if ntl <= 0.0:
            continue
        fills_analyzed += 1

        is_off_universe = c.upper() not in paper_active_upper
        if is_off_universe:
            mismatch_coins.add(c)
            if c in explicit_mismatch_coins:
                continue
            if fl.get("pnl_usd") is not None:
                mismatch_usd += _safe_finite_float(fl.get("pnl_usd"), 0.0)
                continue
            # Attribute off-universe fill impact directly to universe_mismatch_usd so in-universe buckets stay pure.
            off_impact = 0.0
            if sgn != 0.0 and px is not None and mid is not None and mid > 0.0:
                off_impact += sgn * ((mid - px) / mid) * ntl
            mk_eff, _, _ = _resolve_markout_bps(c, fl)
            if mk_eff is not None:
                off_impact += ntl * (mk_eff / 10_000.0)
            if fl.get("fee_usd") is not None:
                off_impact -= _safe_finite_float(fl.get("fee_usd"), 0.0)
            else:
                off_impact -= ntl * (_resolve_live_fee_bps(c, fl) / 10_000.0)
            mismatch_usd += off_impact
            continue

        # In-universe spread slippage: live vs arrival mid (buy below mid = positive; buy above mid = negative).
        if sgn != 0.0 and px is not None and mid is not None and mid > 0.0:
            spread_slip_usd += sgn * ((mid - px) / mid) * ntl

        # In-universe adverse markout (+5s/+30s signed post-fill return).
        mk_eff, mk5, mk30 = _resolve_markout_bps(c, fl)
        if mk_eff is not None:
            markout_usd += ntl * (mk_eff / 10_000.0)
        if mk5 is not None:
            mk5_weighted_num += mk5 * ntl
            mk5_weighted_den += ntl
        if mk30 is not None:
            mk30_weighted_num += mk30 * ntl
            mk30_weighted_den += ntl

        # In-universe fee diff: paper assumed fee - actual live fee (higher live fee = negative drag).
        assumed_paper_bps = _safe_finite_float(fl.get("paper_fee_bps"), float(paper_fee_bps))
        paper_fee_u = ntl * (assumed_paper_bps / 10_000.0)
        if fl.get("fee_usd") is not None:
            actual_fee_u = _safe_finite_float(fl.get("fee_usd"), 0.0)
        else:
            actual_fee_u = ntl * (_resolve_live_fee_bps(c, fl) / 10_000.0)
        fee_diff_usd += paper_fee_u - actual_fee_u

        # Optional fill-level unhedged MTM drift between leg 1 fill and leg 2 hedge.
        if fl.get("unhedged_drift_usd") is not None:
            drift_usd += _safe_finite_float(fl.get("unhedged_drift_usd"), 0.0)
        elif fl.get("unhedged_drift_bps") is not None:
            drift_usd += ntl * (_safe_finite_float(fl.get("unhedged_drift_bps"), 0.0) / 10_000.0)
        elif fl.get("mid_at_hedge") is not None and sgn != 0.0:
            m_hedge = _extract_mid_from_bbo_or_px(fl.get("mid_at_hedge"))
            m_start = mid or px
            if m_hedge is not None and m_start is not None and m_start > 0.0:
                drift_usd += (sgn * ntl) * ((m_hedge - m_start) / m_start)

    # 3. Partial-fill unhedged MTM drift from explicit pair/event inputs.
    if partial_fill_drift_usd is not None:
        drift_usd += _safe_finite_float(partial_fill_drift_usd, 0.0)
    if unhedged_drift_by_pair_usd:
        for v_d in unhedged_drift_by_pair_usd.values():
            drift_usd += _safe_finite_float(v_d, 0.0)
    if unhedged_events:
        for ev in unhedged_events:
            if not isinstance(ev, dict):
                continue
            if ev.get("drift_usd") is not None:
                drift_usd += _safe_finite_float(ev.get("drift_usd"), 0.0)
                continue
            unh_ntl = _safe_finite_float(ev.get("unhedged_notional_usd"), 0.0)
            if ev.get("drift_bps") is not None and abs(unh_ntl) > 0.0:
                drift_usd += abs(unh_ntl) * (_safe_finite_float(ev.get("drift_bps"), 0.0) / 10_000.0)
                continue
            s_mid = _extract_mid_from_bbo_or_px(ev.get("start_mid"))
            e_mid = _extract_mid_from_bbo_or_px(ev.get("end_mid"))
            if s_mid is not None and e_mid is not None and s_mid > 0.0 and abs(unh_ntl) > 0.0:
                drift_usd += unh_ntl * ((e_mid - s_mid) / s_mid)

    scale = 10_000.0 / denom_usd
    u_bps = round(mismatch_usd * scale, 4)
    s_bps = round(spread_slip_usd * scale, 4)
    p_bps = round(drift_usd * scale, 4)
    a_bps = round(markout_usd * scale, 4)
    f_bps = round(fee_diff_usd * scale, 4)
    total_bps = round(u_bps + s_bps + p_bps + a_bps + f_bps, 4)

    return {
        "universe_mismatch_bps": u_bps,
        "spread_slippage_bps": s_bps,
        "partial_fill_drift_bps": p_bps,
        "adverse_markout_bps": a_bps,
        "fee_diff_bps": f_bps,
        "total_shortfall_bps": total_bps,
        "sign_convention": "live_minus_paper_bps",
        "denom_equity_usd": round(denom_usd, 4),
        "components_usd": {
            "universe_mismatch_usd": round(mismatch_usd, 6),
            "spread_slippage_usd": round(spread_slip_usd, 6),
            "partial_fill_drift_usd": round(drift_usd, 6),
            "adverse_markout_usd": round(markout_usd, 6),
            "fee_diff_usd": round(fee_diff_usd, 6),
            "total_shortfall_usd": round(mismatch_usd + spread_slip_usd + drift_usd + markout_usd + fee_diff_usd, 6),
        },
        "universe_mismatch_coins": sorted(mismatch_coins),
        "universe_mismatch_notional_usd": round(mismatch_notional_usd, 4),
        "fills_analyzed": fills_analyzed,
        "avg_markout_5s_bps": round(mk5_weighted_num / mk5_weighted_den, 4) if mk5_weighted_den > 0.0 else None,
        "avg_markout_30s_bps": round(mk30_weighted_num / mk30_weighted_den, 4) if mk30_weighted_den > 0.0 else None,
    }


def load_high_water_mark(path: Path) -> float:
    """Read the persisted equity high-water mark (0.0 when none is stored yet)."""
    if not path.is_file():
        return 0.0
    try:
        value = float(json.loads(path.read_text()).get("high_water_mark_usd", 0.0))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def save_high_water_mark(
    path: Path,
    value: float,
    *,
    net_external_flow_usd: float | None = None,
    last_equity_usd: float | None = None,
) -> None:
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            prev = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                if "reanchored_streak_ms" in prev:
                    payload["reanchored_streak_ms"] = prev["reanchored_streak_ms"]
                prev_hwm = float(prev.get("high_water_mark_usd") or 0.0)
                pre_reanchor = float(prev.get("pre_reanchor_hwm_usd") or 0.0)
                prev_flow_raw = prev.get("net_external_flow_usd")
                prev_flow = float(prev_flow_raw) if prev_flow_raw is not None and math.isfinite(float(prev_flow_raw)) else None
                prev_eq_raw = prev.get("last_equity_usd")
                prev_last_eq = float(prev_eq_raw) if prev_eq_raw is not None and math.isfinite(float(prev_eq_raw)) else None
                if pre_reanchor > 0.0 and prev_flow is not None and net_external_flow_usd is not None:
                    pre_reanchor = flow_adjusted_high_water_mark(
                        pre_reanchor,
                        prev_flow,
                        net_external_flow_usd,
                        current_equity_usd=last_equity_usd,
                        pre_flow_equity_usd=prev_last_eq,
                    )
                if prev_hwm > 0.0 and prev_flow is not None and net_external_flow_usd is not None:
                    prev_hwm = flow_adjusted_high_water_mark(
                        prev_hwm,
                        prev_flow,
                        net_external_flow_usd,
                        current_equity_usd=last_equity_usd,
                        pre_flow_equity_usd=prev_last_eq,
                    )
                # Clear stale re-anchor metadata once equity genuinely surpasses the flow-adjusted pre-reanchor peak.
                if float(value) <= max(prev_hwm, pre_reanchor) + 1e-6:
                    if pre_reanchor > 0.0:
                        payload["pre_reanchor_hwm_usd"] = float(pre_reanchor)
                    if "reanchored_at_ms" in prev:
                        payload["reanchored_at_ms"] = prev["reanchored_at_ms"]
        except (OSError, ValueError, TypeError):
            pass
    payload["high_water_mark_usd"] = float(value)
    if path.is_file():
        try:
            if prev_hwm > 0.0 and math.isfinite(prev_hwm):
                cur_val = float(value)
                payload["high_water_mark_usd"] = max(prev_hwm, cur_val) if (math.isfinite(cur_val) and cur_val > 0.0) else prev_hwm
        except (NameError, ValueError, TypeError):
            pass
    if net_external_flow_usd is not None and math.isfinite(net_external_flow_usd):
        payload["net_external_flow_usd"] = float(net_external_flow_usd)
    if last_equity_usd is not None and math.isfinite(last_equity_usd) and last_equity_usd > 0.0:
        payload["last_equity_usd"] = float(last_equity_usd)
    _atomic_write_json(path, payload)


def load_hwm_net_flow(path: Path) -> float | None:
    """Cumulative external USDC flow recorded alongside the high-water mark (``None`` if never stored)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text())
        value = raw.get("net_external_flow_usd") if isinstance(raw, dict) else None
        return float(value) if value is not None and math.isfinite(float(value)) else None
    except (OSError, ValueError, TypeError):
        return None


def load_hwm_last_equity(path: Path) -> float | None:
    """Last observed oracle-adjusted equity stored alongside the HWM (``None`` if never stored)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        value = raw.get("last_equity_usd") if isinstance(raw, dict) else None
        val_f = float(value) if value is not None else float("nan")
        return val_f if math.isfinite(val_f) and val_f > 0.0 else None
    except (OSError, ValueError, TypeError):
        return None


def hwm_persist_allowed(cur_net_flow_usd: float | None, stored_net_flow_usd: float | None) -> bool:
    """Whether a freshly ratcheted HWM may be saved this cycle.

    While flow tracking is active (a baseline is stored) but the ledger is unreadable, a peak
    ratcheted now may already include a deposit the baseline has not seen; saving it would add the
    same deposit again on recovery (false drawdown -> kill-switch). Legacy files keep saving.
    """
    return not (cur_net_flow_usd is None and stored_net_flow_usd is not None)


def flow_adjusted_high_water_mark(
    stored_hwm: float,
    prev_net_flow_usd: float | None,
    cur_net_flow_usd: float | None,
    *,
    current_equity_usd: float | None = None,
    pre_flow_equity_usd: float | None = None,
) -> float:
    """Adjust the HWM for external capital moved since it was stored.

    * Deposits (``delta >= 0``) add dollar-for-dollar (``stored_hwm + delta``) so fresh capital is
      never treated as trading profit.
    * Withdrawals (``delta < 0``, ``W = -delta``):
      - When ``pre_flow_equity_usd`` (recorded before the withdrawal) is known and ``> W``, scales
        by ``(pre_flow_equity_usd - W) / pre_flow_equity_usd`` so BOTH pre-withdrawal percentage
        drawdown AND any subsequent post-withdrawal trading loss are measured accurately without
        canceling ``E_now`` out of ``drawdown_pct``.
      - Otherwise when ``current_equity_usd`` is positive, scales by
        ``current_equity_usd / (current_equity_usd + W)``.
      - Otherwise falls back to ``max(0.0, stored_hwm + delta)``.
    """
    if stored_hwm <= 0 or prev_net_flow_usd is None or cur_net_flow_usd is None:
        return stored_hwm
    delta = cur_net_flow_usd - prev_net_flow_usd
    if not math.isfinite(delta):
        return stored_hwm
    if abs(delta) <= 1e-12:
        return stored_hwm
    if delta >= 0.0:
        return max(0.0, stored_hwm + delta)
    withdrawal = -delta
    if pre_flow_equity_usd is not None and math.isfinite(pre_flow_equity_usd) and pre_flow_equity_usd > withdrawal:
        return max(0.0, stored_hwm * ((pre_flow_equity_usd - withdrawal) / pre_flow_equity_usd))
    if current_equity_usd is not None and math.isfinite(current_equity_usd) and current_equity_usd > 0:
        pre_withdrawal_eq = current_equity_usd + withdrawal
        if pre_withdrawal_eq > 0:
            return max(0.0, stored_hwm * (current_equity_usd / pre_withdrawal_eq))
    return max(0.0, stored_hwm + delta)


def _is_drawdown_flatten_record(rec: dict[str, Any]) -> bool:
    if rec.get("status") != "kill_switch_triggered" or rec.get("derisk_mode") != "flatten":
        return False
    violations = rec.get("violations")
    if not isinstance(violations, list) or not violations:
        return False
    return any(isinstance(v, str) and v.startswith("drawdown_limit:") for v in violations)


def reanchor_hwm_after_flatten(
    hwm_path: Path,
    audit_log_path: Path,
    *,
    stored_hwm: float,
    oracle_equity_usd: float,
    gross_notional_usd: float,
    now_ms: int,
    net_external_flow_usd: float | None = None,
    cooldown_hours: float = 4.0,
    persist: bool = True,
) -> tuple[float, bool]:
    """Re-anchor HWM to ``oracle_equity_usd`` after a completed drawdown flatten + cooldown.

    Once ``flatten`` has closed positions to flat (``gross_notional_usd <= max(5, 1% equity)``)
    and an unbroken ``drawdown_limit`` flatten streak has cooled down for ``>= cooldown_hours``,
    re-anchors the HWM to ``oracle_equity_usd`` at most once per ``streak_start_ms`` so the
    executor is not permanently wedged in ``kill_switch_triggered`` forever.
    """
    if (
        stored_hwm <= 0
        or not math.isfinite(oracle_equity_usd)
        or oracle_equity_usd <= 0
        or not math.isfinite(gross_notional_usd)
        or gross_notional_usd > max(5.0, 0.01 * oracle_equity_usd)
        or audit_log_path is None
        or not audit_log_path.is_file()
    ):
        return stored_hwm, False

    from hl_quant.common.jsonl_log import iter_jsonl_reverse

    # Window: the newest live cycle record plus the unbroken drawdown-flatten streak behind it. The
    # reverse scan (incl. rotated generations) stops at the first live non-flatten record, so it reads
    # exactly the records the streak start depends on - never fewer - however long the streak is.
    in_streak = False
    streak_start_ms: int | None = None
    try:
        for rec in iter_jsonl_reverse(audit_log_path):
            if not (
                rec.get("mode") != "dry_run"
                and rec.get("event") is None
                and ("violations" in rec or "derisk_mode" in rec or "placed_count" in rec or "drawdown_pct" in rec)
            ):
                continue
            if not _is_drawdown_flatten_record(rec):
                break
            in_streak = True
            ts_val = safe_int(rec.get("ts_ms"))
            if ts_val is not None and ts_val > 0:
                streak_start_ms = ts_val if streak_start_ms is None else min(streak_start_ms, ts_val)
    except OSError:
        return stored_hwm, False
    if not in_streak:
        return stored_hwm, False

    if streak_start_ms is None or (int(now_ms) - streak_start_ms) < float(cooldown_hours) * 3_600_000.0:
        return stored_hwm, False

    existing_pre_reanchor = 0.0
    if hwm_path.is_file():
        try:
            existing = json.loads(hwm_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                if safe_int(existing.get("reanchored_streak_ms")) == streak_start_ms:
                    return stored_hwm, False
                raw_pre = existing.get("pre_reanchor_hwm_usd")
                if raw_pre is not None and math.isfinite(float(raw_pre)) and float(raw_pre) > 0:
                    existing_pre_reanchor = float(raw_pre)
                    ex_flow = existing.get("net_external_flow_usd")
                    ex_eq = existing.get("last_equity_usd")
                    if ex_flow is not None and net_external_flow_usd is not None:
                        existing_pre_reanchor = flow_adjusted_high_water_mark(
                            existing_pre_reanchor,
                            float(ex_flow),
                            net_external_flow_usd,
                            current_equity_usd=oracle_equity_usd,
                            pre_flow_equity_usd=float(ex_eq) if ex_eq is not None else None,
                        )
        except (OSError, ValueError, TypeError):
            pass

    new_hwm = float(oracle_equity_usd)
    if persist:
        payload: dict[str, Any] = {
            "high_water_mark_usd": new_hwm,
            "last_equity_usd": new_hwm,
            "pre_reanchor_hwm_usd": float(max(stored_hwm, existing_pre_reanchor)),
            "reanchored_at_ms": int(now_ms),
            "reanchored_streak_ms": int(streak_start_ms),
        }
        if net_external_flow_usd is not None and math.isfinite(net_external_flow_usd):
            payload["net_external_flow_usd"] = float(net_external_flow_usd)
        _atomic_write_json(hwm_path, payload)
    return new_hwm, True


def stat_arb_state_to_pair_weights(stat_arb_state_json: Path) -> list[dict[str, float]]:
    """Return per-pair signed target weight dicts from open Stat-Arb paper positions."""
    if not stat_arb_state_json.is_file():
        return []
    try:
        st = json.loads(stat_arb_state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(st, dict):
        return []
    equity = _safe_finite_float(st.get("equity_usd"), 0.0)
    if equity <= 0.0:
        return []
    positions = st.get("positions")
    if not isinstance(positions, dict):
        return []
    pairs: list[dict[str, float]] = []
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        coin_a = str(pos.get("coin_a") or "").strip()
        coin_b = str(pos.get("coin_b") or "").strip()
        raw_sign = pos.get("sign_a")
        sign_a = 1.0 if raw_sign is None else _safe_finite_float(raw_sign, float("nan"))
        if not math.isfinite(sign_a):
            continue
        if sign_a == 0.0:
            sign_a = 1.0
        ntl_a = abs(_safe_finite_float(pos.get("notional_a_usd"), 0.0))
        ntl_b = abs(_safe_finite_float(pos.get("notional_b_usd"), 0.0))
        if not (coin_a and coin_b and coin_a != coin_b and ntl_a > 0.0 and ntl_b > 0.0):
            continue
        w_a = (sign_a * ntl_a) / equity
        w_b = -(sign_a * ntl_b) / equity
        if not (math.isfinite(w_a) and math.isfinite(w_b)):
            continue
        pair_w: dict[str, float] = {coin_a: w_a, coin_b: w_b}
        if len(pair_w) >= 2:
            pairs.append(pair_w)
    return pairs


def stat_arb_state_to_target_weights(stat_arb_state_json: Path) -> dict[str, float]:
    """Build zero-beta per-coin target weights from open Stat-Arb paper pairs (netting shared legs)."""
    net_w: dict[str, float] = {}
    for pair_w in stat_arb_state_to_pair_weights(stat_arb_state_json):
        for coin, w in pair_w.items():
            net_w[coin] = net_w.get(coin, 0.0) + w
    return {c: round(v, 6) for c, v in net_w.items() if abs(v) >= 1e-4}


def spot_perp_state_to_target_weights(spot_perp_state_json: Path) -> dict[str, float]:
    """Build per-coin perp target weights from open Spot-Perp paper carry positions."""
    if not spot_perp_state_json.is_file():
        return {}
    try:
        st = json.loads(spot_perp_state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(st, dict):
        return {}
    equity = _safe_finite_float(st.get("equity_usd"), 0.0)
    if equity <= 0.0:
        return {}
    positions = st.get("positions")
    if not isinstance(positions, dict):
        return {}
    net_usd: dict[str, float] = {}
    for key, pos in positions.items():
        if not isinstance(pos, dict):
            continue
        coin = str(pos.get("base_symbol") or key or "").strip()
        perp_ntl = abs(_safe_finite_float(pos.get("perp_notional_usd"), 0.0))
        if coin and perp_ntl > 0.0:
            sign = 1.0 if str(pos.get("direction") or "forward").strip().lower() == "reverse" else -1.0
            net_usd[coin] = net_usd.get(coin, 0.0) + sign * perp_ntl
    return {c: round(v / equity, 6) for c, v in net_usd.items() if math.isfinite(v) and abs(v / equity) >= 1e-4}


def xs_funding_shock_state_to_target_weights(
    state_json: Path,
    *,
    max_gross_leverage: float = 1.0,
) -> dict[str, float]:
    """Convert ``hl_xs_funding_shock_paper/state.json`` open positions into signed per-coin target weights."""
    if not state_json.is_file():
        return {}
    try:
        st = json.loads(state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(st, dict):
        return {}
    eq = max(_safe_finite_float(st.get("equity_usd"), 100_000.0), 1.0)
    positions = st.get("positions")
    if not isinstance(positions, dict):
        return {}
    raw: dict[str, float] = {}
    for coin_k, pos in positions.items():
        if not isinstance(pos, dict):
            continue
        coin = str(pos.get("coin") or coin_k).strip()
        if not coin:
            continue
        w_val = _safe_finite_float(pos.get("weight"), 0.0)
        if abs(w_val) < 1e-6:
            signed_ntl = _safe_finite_float(pos.get("signed_notional_usd"), 0.0)
            if abs(signed_ntl) < 1e-6:
                ntl = abs(_safe_finite_float(pos.get("notional_usd"), 0.0))
                side_s = str(pos.get("side") or "").strip().lower()
                sgn = -1.0 if side_s in {"short", "sell"} else (1.0 if side_s in {"long", "buy"} else 0.0)
                signed_ntl = sgn * ntl
            w_val = signed_ntl / eq
        if abs(w_val) >= 1e-4:
            raw[coin] = raw.get(coin, 0.0) + w_val
    gross = sum(abs(v) for v in raw.values())
    if max_gross_leverage > 0.0 and gross > max_gross_leverage:
        scale = max_gross_leverage / gross
        raw = {c: v * scale for c, v in raw.items()}
    return {c: round(v, 6) for c, v in raw.items() if abs(v) >= 1e-4}


xs_funding_vr_state_to_target_weights = xs_funding_shock_state_to_target_weights

DEFAULT_COMPOSITE_CORE_SIGNAL_SOURCE = "xs_funding_shock+xs_funding_vr+micro_alpha"
_XS_CORE_COMPONENT_TOKENS = frozenset({"xs_funding_shock", "xs_funding_vr", "micro_alpha"})
XS_COMPOSITE_SIGNAL_SOURCES = frozenset(
    {
        "xs_core",
        "xs_funding_vr",
        "micro_alpha",
        "xs_funding_shock+xs_funding_vr",
        "xs_funding_vr+xs_funding_shock",
        "xs_funding_shock+xs_funding_vr+micro_alpha",
        "xs_funding_vr+xs_funding_shock+micro_alpha",
        "xs_funding_shock+micro_alpha",
        "xs_funding_vr+micro_alpha",
    }
)


def _is_xs_composite_source(src: str) -> bool:
    s = str(src or "").strip().lower()
    if s in XS_COMPOSITE_SIGNAL_SOURCES:
        return True
    parts = [p.strip() for p in s.split("+") if p.strip()]
    return len(parts) >= 2 and all(p in _XS_CORE_COMPONENT_TOKENS for p in parts)


def micro_alpha_state_to_target_weights(
    state_json: Path,
    *,
    max_gross_leverage: float = 0.5,
) -> dict[str, float]:
    """Convert ``hl_micro_alpha_paper/state.json`` open bounce & settlement positions into target weights."""
    if not state_json.is_file():
        return {}
    try:
        st = json.loads(state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(st, dict):
        return {}
    eq = max(_safe_finite_float(st.get("equity_usd"), 33_000.0), 1.0)
    raw: dict[str, float] = {}

    positions = st.get("positions")
    if isinstance(positions, dict):
        for coin_k, pos in positions.items():
            if not isinstance(pos, dict):
                continue
            status = str(pos.get("status") or "open").strip().lower()
            if status not in {"open", "filled", "active"}:
                continue
            coin = str(pos.get("coin") or coin_k).strip().upper()
            ntl = abs(_safe_finite_float(pos.get("notional_usd"), 0.0))
            side_s = str(pos.get("side") or "").strip().lower()
            sgn = -1.0 if side_s in {"short", "sell"} else (1.0 if side_s in {"long", "buy"} else 0.0)
            if coin and ntl > 0.0 and sgn != 0.0:
                raw[coin] = raw.get(coin, 0.0) + (sgn * ntl) / eq

    settlement_positions = st.get("settlement_positions")
    if isinstance(settlement_positions, dict):
        for coin_k, pos in settlement_positions.items():
            if not isinstance(pos, dict):
                continue
            coin = str(pos.get("coin") or coin_k).strip().upper()
            ntl = abs(_safe_finite_float(pos.get("notional_usd"), 0.0))
            side_s = str(pos.get("side") or "").strip().lower()
            sgn = -1.0 if side_s in {"short", "sell"} else (1.0 if side_s in {"long", "buy"} else 0.0)
            if coin and ntl > 0.0 and sgn != 0.0:
                raw[coin] = raw.get(coin, 0.0) + (sgn * ntl) / eq
                if bool(pos.get("beta_hedged", False)):
                    hedge_coin = str(pos.get("hedge_coin") or "BTC").strip().upper()
                    hedge_ntl = abs(_safe_finite_float(pos.get("hedge_notional_usd"), 0.0))
                    if hedge_coin and hedge_ntl > 0.0:
                        raw[hedge_coin] = raw.get(hedge_coin, 0.0) - (sgn * hedge_ntl) / eq

    gross = sum(abs(v) for v in raw.values())
    if max_gross_leverage > 0.0 and gross > max_gross_leverage:
        scale = max_gross_leverage / gross
        raw = {c: v * scale for c, v in raw.items()}
    return {c: round(v, 6) for c, v in raw.items() if abs(v) >= 1e-4}


def xs_composite_core_to_target_weights(
    *,
    signal_source: str = DEFAULT_COMPOSITE_CORE_SIGNAL_SOURCE,
    xs_funding_shock_state_json: Path | None = None,
    xs_funding_vr_state_json: Path | None = None,
    micro_alpha_state_json: Path | None = None,
    xs_meta_combiner_state_json: Path | None = None,
    allowed_coins: Iterable[str] | None = TOP15_LIQUID_TESTNET_WHITELIST,
    max_gross_leverage: float = 1.0,
) -> dict[str, float]:
    """Build synchronized net target weights across ``xs_funding_shock``, ``xs_funding_vr``, and ``micro_alpha``."""
    src = str(signal_source or DEFAULT_COMPOSITE_CORE_SIGNAL_SOURCE).strip().lower()
    if src == "xs_core":
        tokens = {"xs_funding_shock", "xs_funding_vr", "micro_alpha"}
    else:
        tokens = {p.strip() for p in src.split("+") if p.strip()}

    allow_upper: set[str] | None = (
        {str(c).strip().upper() for c in allowed_coins if str(c).strip()}
        if allowed_coins is not None
        else None
    )
    if allow_upper is not None and ("*" in allow_upper or "ALL" in allow_upper):
        allow_upper = None

    xs_components: list[dict[str, float]] = []
    used_meta_combiner = False
    if (
        "xs_funding_shock" in tokens
        and "xs_funding_vr" in tokens
        and xs_meta_combiner_state_json is not None
        and xs_meta_combiner_state_json.is_file()
    ):
        try:
            mc_doc = json.loads(xs_meta_combiner_state_json.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            mc_doc = None
        if isinstance(mc_doc, dict) and isinstance(mc_doc.get("active_core_target_weights"), dict):
            mc_w = {
                str(c).strip(): _safe_finite_float(v, 0.0)
                for c, v in mc_doc["active_core_target_weights"].items()
                if str(c).strip() and abs(_safe_finite_float(v, 0.0)) >= 1e-4
            }
            if mc_w:
                xs_components.append(mc_w)
                used_meta_combiner = True

    if not used_meta_combiner:
        if "xs_funding_shock" in tokens and xs_funding_shock_state_json is not None:
            w_fshock = xs_funding_shock_state_to_target_weights(xs_funding_shock_state_json)
            if w_fshock:
                xs_components.append(w_fshock)
        if "xs_funding_vr" in tokens and xs_funding_vr_state_json is not None:
            w_fvr = xs_funding_vr_state_to_target_weights(xs_funding_vr_state_json)
            if w_fvr:
                xs_components.append(w_fvr)

    combined: dict[str, float] = {}
    if xs_components:
        xs_scale = 1.0 / float(len(xs_components))
        for comp in xs_components:
            for coin, w in comp.items():
                combined[coin] = combined.get(coin, 0.0) + w * xs_scale

    if "micro_alpha" in tokens and micro_alpha_state_json is not None:
        for coin, w in micro_alpha_state_to_target_weights(micro_alpha_state_json).items():
            combined[coin] = combined.get(coin, 0.0) + w

    if allow_upper is not None:
        combined = {c: w for c, w in combined.items() if c.strip().upper() in allow_upper}

    gross = sum(abs(v) for v in combined.values())
    if max_gross_leverage > 0.0 and gross > max_gross_leverage:
        scale = max_gross_leverage / gross
        combined = {c: v * scale for c, v in combined.items()}
    return {c: round(v, 6) for c, v in combined.items() if abs(v) >= 1e-4}


def resolve_effective_signal_source(
    state_json: Path | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
    xs_funding_shock_state_json: Path | None = None,
    xs_funding_vr_state_json: Path | None = None,
    micro_alpha_state_json: Path | None = None,
    xs_meta_combiner_state_json: Path | None = None,
) -> str:
    """Resolve effective target signal source ('stat_arb', 'spot_perp', 'xs_funding_shock', XS composite core, or 'metamodel')."""
    _ = (micro_alpha_state_json, xs_meta_combiner_state_json)
    eff_src = (
        signal_source.strip().lower()
        if signal_source and signal_source.strip()
        else os.environ.get("HL_TESTNET_SIGNAL_SOURCE", "").strip().lower()
    )
    if eff_src:
        return eff_src
    if stat_arb_state_json is not None and stat_arb_state_json.is_file():
        return "stat_arb"
    if (
        xs_funding_shock_state_json is not None
        and xs_funding_shock_state_json.is_file()
        and xs_funding_vr_state_json is not None
        and xs_funding_vr_state_json.is_file()
    ):
        return DEFAULT_COMPOSITE_CORE_SIGNAL_SOURCE
    if xs_funding_shock_state_json is not None and xs_funding_shock_state_json.is_file():
        return "xs_funding_shock"
    if xs_funding_vr_state_json is not None and xs_funding_vr_state_json.is_file():
        return "xs_funding_vr"
    if (
        spot_perp_state_json is not None
        and spot_perp_state_json.is_file()
        and not (state_json is not None and state_json.is_file())
    ):
        return "spot_perp"
    return "metamodel"


def resolve_executor_target_weights(
    state_json: Path | None,
    targets_str: str | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
    xs_funding_shock_state_json: Path | None = None,
    xs_funding_vr_state_json: Path | None = None,
    micro_alpha_state_json: Path | None = None,
    xs_meta_combiner_state_json: Path | None = None,
    allowed_coins: Iterable[str] | None = None,
) -> dict[str, float]:
    """Resolve per-coin executor target weights from explicit CLI override, XS composite core, Spot-Perp/Stat-Arb, or Metamodel state."""
    def _filter_allowed(weights: dict[str, float]) -> dict[str, float]:
        if allowed_coins is None:
            return weights
        allow_u = {str(c).strip().upper() for c in allowed_coins if str(c).strip()}
        if not allow_u or "*" in allow_u or "ALL" in allow_u:
            return weights
        return {c: w for c, w in weights.items() if c.strip().upper() in allow_u}

    if targets_str:
        out: dict[str, float] = {}
        for part in targets_str.split(","):
            if "=" not in part:
                continue
            coin, w = part.split("=", 1)
            out[coin.strip()] = float(w.strip())
        return _filter_allowed(out)

    eff_src = resolve_effective_signal_source(
        state_json,
        signal_source=signal_source,
        stat_arb_state_json=stat_arb_state_json,
        spot_perp_state_json=spot_perp_state_json,
        xs_funding_shock_state_json=xs_funding_shock_state_json,
        xs_funding_vr_state_json=xs_funding_vr_state_json,
        micro_alpha_state_json=micro_alpha_state_json,
        xs_meta_combiner_state_json=xs_meta_combiner_state_json,
    )

    if eff_src == "stat_arb":
        if stat_arb_state_json is None:
            raise ValueError("stat_arb_state_json is required when signal_source='stat_arb'")
        return _filter_allowed(stat_arb_state_to_target_weights(stat_arb_state_json))

    if eff_src == "xs_funding_shock":
        if xs_funding_shock_state_json is None:
            raise ValueError("xs_funding_shock_state_json is required when signal_source='xs_funding_shock'")
        return _filter_allowed(xs_funding_shock_state_to_target_weights(xs_funding_shock_state_json))

    if eff_src == "xs_funding_vr":
        if xs_funding_vr_state_json is None:
            raise ValueError("xs_funding_vr_state_json is required when signal_source='xs_funding_vr'")
        return _filter_allowed(xs_funding_vr_state_to_target_weights(xs_funding_vr_state_json))

    if eff_src == "micro_alpha":
        if micro_alpha_state_json is None:
            raise ValueError("micro_alpha_state_json is required when signal_source='micro_alpha'")
        return _filter_allowed(micro_alpha_state_to_target_weights(micro_alpha_state_json))

    if _is_xs_composite_source(eff_src):
        if (
            xs_funding_shock_state_json is None
            and xs_funding_vr_state_json is None
            and micro_alpha_state_json is None
            and xs_meta_combiner_state_json is None
        ):
            raise ValueError(f"At least one XS/micro_alpha state path is required when signal_source={eff_src!r}")
        eff_allowed = TOP15_LIQUID_TESTNET_WHITELIST if allowed_coins is None else allowed_coins
        return xs_composite_core_to_target_weights(
            signal_source=eff_src,
            xs_funding_shock_state_json=xs_funding_shock_state_json,
            xs_funding_vr_state_json=xs_funding_vr_state_json,
            micro_alpha_state_json=micro_alpha_state_json,
            xs_meta_combiner_state_json=xs_meta_combiner_state_json,
            allowed_coins=eff_allowed,
        )

    if eff_src in {"stat_arb+xs_funding_shock", "xs_funding_shock+stat_arb"}:
        if stat_arb_state_json is None and xs_funding_shock_state_json is None:
            raise ValueError("stat_arb_state_json or xs_funding_shock_state_json is required for composite signal_source")
        combined_sa_xs: dict[str, float] = {}
        if stat_arb_state_json is not None:
            for c, w in stat_arb_state_to_target_weights(stat_arb_state_json).items():
                combined_sa_xs[c] = combined_sa_xs.get(c, 0.0) + w
        if xs_funding_shock_state_json is not None:
            for c, w in xs_funding_shock_state_to_target_weights(xs_funding_shock_state_json).items():
                combined_sa_xs[c] = combined_sa_xs.get(c, 0.0) + w
        return _filter_allowed({c: round(w, 6) for c, w in combined_sa_xs.items() if abs(w) >= 1e-4})

    if eff_src == "spot_perp":
        if spot_perp_state_json is None:
            raise ValueError("spot_perp_state_json is required when signal_source='spot_perp'")
        return _filter_allowed(spot_perp_state_to_target_weights(spot_perp_state_json))

    if eff_src in {"spot_perp+stat_arb", "stat_arb+spot_perp"}:
        if spot_perp_state_json is None and stat_arb_state_json is None:
            raise ValueError("spot_perp_state_json or stat_arb_state_json is required for composite signal_source")
        combined: dict[str, float] = {}
        if spot_perp_state_json is not None:
            for c, w in spot_perp_state_to_target_weights(spot_perp_state_json).items():
                combined[c] = combined.get(c, 0.0) + w
        if stat_arb_state_json is not None:
            for c, w in stat_arb_state_to_target_weights(stat_arb_state_json).items():
                combined[c] = combined.get(c, 0.0) + w
        return _filter_allowed({c: round(w, 6) for c, w in combined.items() if abs(w) >= 1e-4})

    if state_json is not None and state_json.is_file():
        try:
            st = json.loads(state_json.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
        if not isinstance(st, dict):
            return {}
        positions = st.get("positions")
        if not isinstance(positions, dict):
            return {}
        out: dict[str, float] = {}
        for coin, p in positions.items():
            if not isinstance(p, dict):
                continue
            w = _safe_finite_float(p.get("hl_weight"), 0.0)
            if abs(w) >= 1e-4:
                out[coin] = w
        return _filter_allowed(out)
    raise ValueError(f"no target weights: {state_json} not found and --targets not given")


# --------------------------------------------------------------------------- Facade of ``hl_quant.execution.testnet``

# Modules that hold the code moved out of this file.
_IMPLEMENTATION_MODULES: tuple[ModuleType, ...] = tuple(
    importlib.import_module(f"hl_quant.execution.{name}")
    for name in (
        "adapters.dry_run",
        "adapters.hl_testnet_sdk",
        "testnet.audit_ids",
        "testnet.info",
        "testnet.leverage",
        "testnet.pairs",
        "testnet.planner",
        "testnet.state_files",
        "testnet.cycle.context",
        "testnet.cycle.delta_guard",
        "testnet.cycle.derisk",
        "testnet.cycle.gates",
        "testnet.cycle.rebalance",
        "testnet.cycle.report",
        "testnet.cycle.run",
        "testnet.cycle.submit",
        "testnet.cycle.targets",
        "testnet.leg_reconcile.chase",
        "testnet.leg_reconcile.checks",
        "testnet.leg_reconcile.context",
        "testnet.leg_reconcile.fallback",
        "testnet.leg_reconcile.run",
        "testnet.leg_reconcile.unwind",
        "testnet.leg_reconcile.wait",
        "testnet.two_leg.context",
        "testnet.two_leg.first_leg",
        "testnet.two_leg.hedge",
        "testnet.two_leg.market",
        "testnet.two_leg.run",
        "testnet.two_leg.second_leg",
        "testnet.two_leg.units",
    )
)
_MISSING = object()


class _PatchForwardingModule(ModuleType):
    """Module type of this facade: rebinding a re-exported name rebinds it in the code that uses it.

    ``monkeypatch.setattr(hl_testnet_executor, "fetch_testnet_account", stub)`` used to replace the global every
    function of this file read. Only an implementation module whose global is the very object the facade
    exposes is rebound, so an unrelated global of the same name is never touched.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        current = self.__dict__.get(name, _MISSING)
        if current is not _MISSING:
            for module in _IMPLEMENTATION_MODULES:
                if module.__dict__.get(name, _MISSING) is current:
                    setattr(module, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PatchForwardingModule
