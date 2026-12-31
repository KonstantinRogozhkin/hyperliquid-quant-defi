"""Build the executor plan: resolve CLI/env limits, read targets, fetch the Testnet market and shape weights.

First half of the former ``main()`` of ``scripts/analytics/run_hl_testnet_executor.py`` (moved verbatim):
everything up to choosing the execution adapter. It only reads (paper state, Testnet ``/info``) and
places no orders; ``cycle.execute_executor_plan`` consumes the returned :class:`ExecutorPlan`.
"""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import httpx

from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.apps.testnet_executor.config import (
    _apply_target_caps_and_gross,
    _default_paper_root,
    _env_flag,
    _env_float,
    _liquidity_ctx_source,
    _load_h6_stressed_coins,
    _load_targets,
    env_testnet_limit,
)
from hl_quant.common.env import env_bool
from hl_quant.risk.xs_neutrality import Neutrality, load_constraints


def resolve_foreign_scope(
    account: ex.AccountSnapshot, mm_coins: str, mm_audit_log: Path | None
) -> tuple[set[str], set[int]]:
    """Coins and order ids on this account that belong to the market maker, not to the rebalance executor."""
    mm_order_oids = ex.load_logged_order_oids(mm_audit_log)
    mm_recent_min_ts = int(account.observed_at_ms or time.time() * 1000) - 6 * 3_600_000
    foreign_coins = (
        {c.strip() for c in mm_coins.split(",") if c.strip()}
        | ex.load_logged_order_coins(mm_audit_log, min_ts_ms=mm_recent_min_ts)
        | {str(o.get("coin") or "") for o in account.open_orders if ex.safe_int(o.get("oid")) in mm_order_oids}
    )
    foreign_coins.discard("")
    return foreign_coins, mm_order_oids


@dataclass
class ExecutorPlan:
    """State handed from target shaping to execution (the locals the second half of ``main()`` read)."""

    repo_root: Path
    targets: str | None
    execute_testnet: bool
    watchdog_only: bool
    telegram: bool
    audit_log: Path | None
    hwm_state: Path
    stop_loss_cooldowns_path: Path | None
    leg_chase_timeout_s: float
    max_unhedged_leg_usd: float
    account_addr: str
    priv_key: str
    eff_src: str
    uses_stat_arb: bool
    eff_auto_transfer_spot: bool
    eff_two_leg_seq: bool
    eff_min_perps_eq: float
    eff_spot_buf: float
    eff_audit_log: Path | None
    eff_use_execution_core: bool
    ledger_data_root: Path
    eff_sl_cooldowns_path: Path | None
    eff_max_residual_delta_pct_nav: float
    limits: ex.RiskLimits
    meta: dict[str, ex.AssetSpec]
    account: ex.AccountSnapshot
    collateral_diag: dict[str, Any]
    perp_eq: float
    book_tops: dict[str, ex.BookTop]
    book_depth_usd: dict[str, ex.BookDepthUSD]
    bbo: dict[str, tuple[float, float, int]]
    asset_ctxs: dict[str, risk.AssetCtx]
    reference_px: dict[str, float]
    funding_apr_by_coin: dict[str, float]
    mm_order_oids: set[int]
    foreign_coin_set: set[str]
    pre_sl_active_coins: set[str]
    all_raw_target_coins: set[str]
    allowlist_blocked: set[str]
    liq_blocked: set[str]
    h6_blocked: set[str]
    filtered_isolated: list[str]
    skipped_unquoted: list[str]
    intended_targets: dict[str, float]
    valid_targets: dict[str, float]
    sa_final_pairs: list[dict[str, float]]
    dropped_active_coins: list[str]
    xs_constraints: Neutrality | None
    execution_reference: dict[str, Any] = dataclasses.field(default_factory=dict)


def build_executor_plan(
    *,
    repo_root: Path,
    state_json: Path | None,
    signal_source: str | None,
    stat_arb_state_json: Path | None,
    spot_perp_state_json: Path | None,
    xs_funding_shock_state_json: Path | None,
    xs_funding_vr_state_json: Path | None,
    micro_alpha_state_json: Path | None,
    xs_meta_combiner_state_json: Path | None,
    allow_coins: str | None,
    blocked_coins: str | None,
    max_active_coins: int | None,
    targets: str | None,
    execute_testnet: bool,
    simulated_equity_usd: float,
    max_child_usd: float | None,
    allow_only_isolated: bool,
    default_isolated_leverage: int,
    default_cross_leverage: int,
    max_capital_loss_pct: float | None,
    max_entry_spread_bps: float | None,
    min_entry_top5_depth_usd: float | None,
    min_entry_depth_order_mult: float,
    max_entry_oracle_dev_pct: float | None,
    max_major_oracle_dev_pct: float | None,
    max_alt_coin_weight: float | None,
    max_exit_oracle_collar_pct: float | None,
    max_abs_funding_apr_pct: float | None,
    max_abs_premium_bps: float | None,
    min_entry_day_vol_usd: float | None,
    min_entry_oi_usd: float | None,
    max_coin_unrealized_loss_pct_equity: float | None,
    coin_stop_loss_cooldown_hours: float | None,
    max_post_trade_net_delta_pct: float | None,
    neutralize_net: bool,
    telegram: bool,
    audit_log: Path | None,
    hwm_state: Path,
    mm_audit_log: Path,
    mm_coins: str | None,
    onchain_events_json: Path,
    leg_chase_timeout_s: float,
    max_unhedged_leg_usd: float,
    max_residual_delta_pct_nav: float | None,
    stop_loss_cooldowns_path: Path | None,
    auto_transfer_spot_usdc: bool | None,
    min_perps_equity_usd: float | None,
    spot_usdc_buffer_usd: float | None,
    two_leg_sequential: bool | None,
    two_leg_first_leg_timeout_s: float,
    two_leg_second_leg_timeout_s: float,
    leg_chase_mid_shift_bps: float,
    ioc_chase_slippage_bps: float | None,
    max_ioc_slippage_bps: float,
    watchdog_only: bool,
    use_execution_core: bool,
) -> ExecutorPlan:
    paper_root = _default_paper_root(repo_root)
    eff_state_json = state_json if state_json is not None else (paper_root / "hl_metamodel/state.json")
    eff_stat_arb_json = (
        stat_arb_state_json if stat_arb_state_json is not None else (paper_root / "hl_stat_arb_paper/state.json")
    )
    eff_spot_perp_json = (
        spot_perp_state_json if spot_perp_state_json is not None else (paper_root / "hl_spot_perp_paper/state.json")
    )
    eff_xs_fshock_json = (
        xs_funding_shock_state_json
        if xs_funding_shock_state_json is not None
        else (paper_root / "hl_xs_funding_shock_paper/state.json")
    )
    eff_xs_fvr_json = (
        xs_funding_vr_state_json
        if xs_funding_vr_state_json is not None
        else (paper_root / "hl_xs_funding_vr_paper/state.json")
    )
    eff_micro_alpha_json = (
        micro_alpha_state_json
        if micro_alpha_state_json is not None
        else (paper_root / "hl_micro_alpha_paper/state.json")
    )
    eff_xs_meta_json = (
        xs_meta_combiner_state_json
        if xs_meta_combiner_state_json is not None
        else (paper_root / "hl_xs_meta_combiner/state.json")
    )
    eff_src = (
        "targets_override"
        if targets is not None
        else ex.resolve_effective_signal_source(
            eff_state_json,
            signal_source=signal_source,
            stat_arb_state_json=eff_stat_arb_json,
            spot_perp_state_json=eff_spot_perp_json,
            xs_funding_shock_state_json=eff_xs_fshock_json,
            xs_funding_vr_state_json=eff_xs_fvr_json,
            micro_alpha_state_json=eff_micro_alpha_json,
            xs_meta_combiner_state_json=eff_xs_meta_json,
        )
    )
    components: dict[str, dict[str, float]] = {}
    target_weights = _load_targets(
        eff_state_json,
        targets,
        signal_source=signal_source,
        stat_arb_state_json=eff_stat_arb_json,
        spot_perp_state_json=eff_spot_perp_json,
        xs_funding_shock_state_json=eff_xs_fshock_json,
        xs_funding_vr_state_json=eff_xs_fvr_json,
        micro_alpha_state_json=eff_micro_alpha_json,
        xs_meta_combiner_state_json=eff_xs_meta_json,
        component_trace=components,
    )
    raw_weights = dict(target_weights)
    is_composite_sp_sa = targets is None and eff_src in {"spot_perp+stat_arb", "stat_arb+spot_perp"}
    is_composite_sa_xs = targets is None and eff_src in {"stat_arb+xs_funding_shock", "xs_funding_shock+stat_arb"}
    uses_xs_composite_core = targets is None and ex._is_xs_composite_source(eff_src)
    uses_stat_arb = targets is None and eff_src in {
        "stat_arb",
        "spot_perp+stat_arb",
        "stat_arb+spot_perp",
        "stat_arb+xs_funding_shock",
        "xs_funding_shock+stat_arb",
    }
    sp_component_weights: dict[str, float] = (
        ex.spot_perp_state_to_target_weights(eff_spot_perp_json)
        if is_composite_sp_sa and eff_spot_perp_json.is_file()
        else {}
    )
    xs_component_weights: dict[str, float] = (
        ex.xs_funding_shock_state_to_target_weights(eff_xs_fshock_json)
        if is_composite_sa_xs and eff_xs_fshock_json.is_file()
        else {}
    )
    sa_pair_weights: list[dict[str, float]] = (
        ex.stat_arb_state_to_pair_weights(eff_stat_arb_json)
        if uses_stat_arb and eff_stat_arb_json.is_file()
        else []
    )
    sa_component_weights: dict[str, float] = (
        ex.stat_arb_state_to_target_weights(eff_stat_arb_json)
        if (is_composite_sp_sa or is_composite_sa_xs) and eff_stat_arb_json.is_file()
        else {}
    )
    raw_allow = allow_coins if allow_coins is not None else os.getenv("HL_TESTNET_ALLOW_COINS", "")
    if not raw_allow.strip():
        raw_allow = ",".join(
            ex.TOP15_LIQUID_TESTNET_WHITELIST if uses_xs_composite_core else ex.DEFAULT_TESTNET_LIQUID_ALLOWLIST
        )
    allow_set = {c.strip().upper() for c in raw_allow.split(",") if c.strip()}
    use_liquidity_whitelist = not allow_set or "*" in allow_set or "ALL" in allow_set
    all_raw_target_coins = (
        set(target_weights.keys())
        | set(sp_component_weights.keys())
        | set(sa_component_weights.keys())
        | set(xs_component_weights.keys())
        | {c for pw in sa_pair_weights for c in pw}
    )
    allowlist_blocked: set[str] = (
        {c for c in all_raw_target_coins if c.upper() not in allow_set}
        if not use_liquidity_whitelist
        else set()
    )
    if not use_liquidity_whitelist:
        target_weights = {c: w for c, w in target_weights.items() if c.upper() in allow_set}
        if is_composite_sp_sa:
            sp_component_weights = {c: w for c, w in sp_component_weights.items() if c.upper() in allow_set}
            sa_component_weights = {c: w for c, w in sa_component_weights.items() if c.upper() in allow_set}
        if is_composite_sa_xs:
            xs_component_weights = {c: w for c, w in xs_component_weights.items() if c.upper() in allow_set}
            sa_component_weights = {c: w for c, w in sa_component_weights.items() if c.upper() in allow_set}
    eff_auto_transfer_spot = (
        False
        if watchdog_only
        else (
            bool(auto_transfer_spot_usdc)
            if auto_transfer_spot_usdc is not None
            else _env_flag("HL_TESTNET_AUTO_TRANSFER_SPOT_USDC", False)
        )
    )
    eff_two_leg_seq = (
        False
        if watchdog_only
        else (
            bool(two_leg_sequential)
            if two_leg_sequential is not None
            else _env_flag("HL_TESTNET_TWO_LEG_SEQUENTIAL", False)
        )
    )
    eff_ioc_slippage_bps = (
        max(0.0, float(ioc_chase_slippage_bps))
        if ioc_chase_slippage_bps is not None
        else max(0.0, _env_float("HL_TESTNET_IOC_SLIPPAGE_BPS", 5.0))
    )
    eff_min_perps_eq = (
        max(0.0, float(min_perps_equity_usd))
        if min_perps_equity_usd is not None
        else max(0.0, _env_float("HL_TESTNET_MIN_PERPS_EQUITY_USD", ex.DEFAULT_MIN_PERPS_EQUITY_USD))
    )
    eff_spot_buf = (
        max(0.0, float(spot_usdc_buffer_usd))
        if spot_usdc_buffer_usd is not None
        else max(0.0, _env_float("HL_TESTNET_SPOT_USDC_BUFFER_USD", ex.DEFAULT_SPOT_USDC_BUFFER_USD))
    )
    account_addr = os.getenv("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
    priv_key = os.getenv("HL_TESTNET_PRIVATE_KEY", "").strip()

    eff_max_child_usd = env_testnet_limit(
        "HL_TESTNET_MAX_CHILD_USD", max_child_usd, 1_000.0, opens_positions=not watchdog_only
    )
    eff_cap_loss_pct = env_testnet_limit(
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT", max_capital_loss_pct, 10.0, opens_positions=not watchdog_only
    )
    eff_spread_bps = (
        max_entry_spread_bps
        if max_entry_spread_bps is not None
        else _env_float("HL_TESTNET_MAX_ENTRY_SPREAD_BPS", 10.0)
    )
    explicit_top5_depth_override = (
        min_entry_top5_depth_usd is not None
        or bool(os.getenv("HL_TESTNET_MIN_TOP5_DEPTH_USD", "").strip())
    )
    eff_top5_depth_usd = (
        min_entry_top5_depth_usd
        if min_entry_top5_depth_usd is not None
        else _env_float("HL_TESTNET_MIN_TOP5_DEPTH_USD", 5_000.0)
    )
    eff_oracle_dev_pct = (
        max_entry_oracle_dev_pct
        if max_entry_oracle_dev_pct is not None
        else _env_float("HL_TESTNET_MAX_ORACLE_DEV_PCT", 0.15)
    )
    eff_major_oracle_dev_pct = (
        max(0.0, float(max_major_oracle_dev_pct))
        if max_major_oracle_dev_pct is not None
        else max(0.0, _env_float("HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT", 0.0))
    )
    eff_alt_weight = (
        max_alt_coin_weight
        if max_alt_coin_weight is not None
        else _env_float("HL_TESTNET_MAX_ALT_WEIGHT", 0.05)
    )
    eff_exit_collar_pct = (
        max_exit_oracle_collar_pct
        if max_exit_oracle_collar_pct is not None
        else _env_float("HL_TESTNET_MAX_EXIT_COLLAR_PCT", 3.0)
    )
    eff_max_fund_apr = (
        max_abs_funding_apr_pct
        if max_abs_funding_apr_pct is not None
        else _env_float("HL_TESTNET_MAX_ABS_FUNDING_APR_PCT", 50.0)
    )
    eff_max_prem_bps = (
        max_abs_premium_bps
        if max_abs_premium_bps is not None
        else _env_float("HL_TESTNET_MAX_ABS_PREMIUM_BPS", 25.0)
    )
    eff_min_day_vol = (
        min_entry_day_vol_usd
        if min_entry_day_vol_usd is not None
        else _env_float("HL_TESTNET_MIN_ENTRY_DAY_VOL_USD", 50_000_000.0)
    )
    eff_min_oi = (
        min_entry_oi_usd
        if min_entry_oi_usd is not None
        else _env_float("HL_TESTNET_MIN_ENTRY_OI_USD", 15_000_000.0)
    )
    eff_coin_sl_pct = (
        max_coin_unrealized_loss_pct_equity
        if max_coin_unrealized_loss_pct_equity is not None
        else _env_float("HL_TESTNET_MAX_COIN_UNREALIZED_LOSS_PCT_EQUITY", 1.5)
    )
    eff_coin_sl_cooldown_h = (
        coin_stop_loss_cooldown_hours
        if coin_stop_loss_cooldown_hours is not None
        else _env_float("HL_TESTNET_COIN_SL_COOLDOWN_HOURS", 24.0)
    )
    eff_net_delta_pct = (
        max_post_trade_net_delta_pct
        if max_post_trade_net_delta_pct is not None
        else _env_float("HL_TESTNET_MAX_POST_TRADE_NET_DELTA_PCT", 3.0)
    )

    raw_blocked = blocked_coins if blocked_coins is not None else os.getenv("HL_TESTNET_BLOCKED_COINS", "")
    if not raw_blocked.strip():
        raw_blocked = ",".join(ex.DEFAULT_TESTNET_BLOCKED_COINS)
    eff_blocked_coins = tuple(
        c.strip().upper()
        for c in raw_blocked.split(",")
        if c.strip() and c.strip().upper() not in {"NONE", "-", "OFF"}
    )

    limits = ex.RiskLimits(
        max_child_usd=eff_max_child_usd,
        allow_only_isolated=allow_only_isolated,
        default_isolated_leverage=default_isolated_leverage,
        default_cross_leverage=default_cross_leverage,
        max_capital_loss_pct=eff_cap_loss_pct,
        max_entry_spread_bps=eff_spread_bps,
        min_entry_top5_depth_usd=eff_top5_depth_usd,
        min_entry_depth_order_mult=min_entry_depth_order_mult,
        max_entry_oracle_dev_pct=eff_oracle_dev_pct,
        max_major_entry_oracle_dev_pct=eff_major_oracle_dev_pct,
        max_alt_coin_weight=eff_alt_weight,
        max_exit_oracle_collar_pct=eff_exit_collar_pct,
        max_abs_funding_apr_pct=eff_max_fund_apr,
        max_abs_premium_bps=eff_max_prem_bps,
        min_entry_day_vol_usd=eff_min_day_vol,
        min_entry_oi_usd=eff_min_oi,
        max_coin_unrealized_loss_pct_equity=eff_coin_sl_pct,
        coin_stop_loss_cooldown_hours=eff_coin_sl_cooldown_h,
        max_post_trade_net_delta_pct=eff_net_delta_pct,
        allowed_entry_coins=() if use_liquidity_whitelist else tuple(sorted(allow_set)),
        blocked_coins=eff_blocked_coins,
        block_settlement_alo_blackout=True,
        use_kappa_alo_offset=True,
        enforce_paper_universe_parity=True,
        two_leg_sequential_mode=eff_two_leg_seq,
        two_leg_first_leg_timeout_s=max(0.0, float(two_leg_first_leg_timeout_s)),
        two_leg_second_leg_timeout_s=max(0.0, float(two_leg_second_leg_timeout_s)),
        leg_chase_mid_shift_bps=max(0.0, float(leg_chase_mid_shift_bps)),
        ioc_chase_slippage_bps=eff_ioc_slippage_bps,
        max_ioc_slippage_bps=max(0.0, float(max_ioc_slippage_bps)),
    )
    eff_audit_log = (
        audit_log
        if audit_log is not None
        else ((hwm_state.parent / "hl_testnet_audit.jsonl") if execute_testnet else None)
    )
    eff_use_execution_core = bool(use_execution_core)
    raw_use_core = os.getenv("HL_USE_EXECUTION_CORE")
    if eff_use_execution_core and raw_use_core is not None and raw_use_core.strip():
        # Off only on an explicit 0/false/no/off: here "off" is the less safe side (no OrderLedger, no drift gate).
        eff_use_execution_core = env_bool("HL_USE_EXECUTION_CORE", True)
    default_hwm = repo_root / "data/paper/hl_testnet_hwm.json"
    if eff_audit_log is not None:
        ledger_data_root = eff_audit_log.parent
    elif hwm_state != default_hwm:
        ledger_data_root = hwm_state.parent
    else:
        ledger_data_root = paper_root
    with httpx.Client(timeout=15.0) as client:
        meta = ex.fetch_testnet_meta(client)
        # Keep only coins listed on Hyperliquid Testnet (and skip isolated-only coins unless opted in)
        sa_pair_coins = {c for pw in sa_pair_weights for c in pw}
        filtered_isolated = sorted(
            c
            for c in (set(target_weights) | sa_pair_coins)
            if c in meta and meta[c].only_isolated and not allow_only_isolated
        )
        valid_targets = {
            c: w
            for c, w in target_weights.items()
            if c in meta and (allow_only_isolated or not meta[c].only_isolated)
        }
        if is_composite_sp_sa:
            sp_component_weights = {
                c: w
                for c, w in sp_component_weights.items()
                if c in meta and (allow_only_isolated or not meta[c].only_isolated)
            }
            sa_component_weights = {
                c: w
                for c, w in sa_component_weights.items()
                if c in meta and (allow_only_isolated or not meta[c].only_isolated)
            }
        if is_composite_sa_xs:
            xs_component_weights = {
                c: w
                for c, w in xs_component_weights.items()
                if c in meta and (allow_only_isolated or not meta[c].only_isolated)
            }
            sa_component_weights = {
                c: w
                for c, w in sa_component_weights.items()
                if c in meta and (allow_only_isolated or not meta[c].only_isolated)
            }
        if account_addr:
            account = ex.fetch_testnet_account(client, account_addr)
        else:
            account = ex.AccountSnapshot(
                equity_usd=simulated_equity_usd,
                free_margin_usd=simulated_equity_usd,
                positions_sz={},
                open_orders=[],
                observed_at_ms=int(time.time() * 1000),
            )
        collateral_diag = ex.diagnose_spot_to_perp_collateral(
            account,
            min_perps_equity_usd=eff_min_perps_eq,
            spot_buffer_usd=eff_spot_buf,
        )
        if max_active_coins is not None:
            eff_max_active_coins = max(0, int(max_active_coins))
        else:
            raw_max_active = os.getenv("HL_TESTNET_MAX_ACTIVE_COINS", "").strip()
            if raw_max_active:
                eff_max_active_coins = max(0, int(raw_max_active))
            else:
                eff_max_active_coins = 10 if float(account.equity_usd or 0.0) <= 10_000.0 else 0
        limits = dataclasses.replace(limits, max_active_coins=eff_max_active_coins)
        eff_max_residual_delta_pct_nav = (
            max(0.0, float(max_residual_delta_pct_nav))
            if max_residual_delta_pct_nav is not None
            else max(0.0, _env_float("HL_TESTNET_MAX_RESIDUAL_DELTA_PCT_NAV", 2.5))
        )
        raw_mm_coins = mm_coins if mm_coins is not None else os.getenv("HL_MM_COINS", "")
        foreign_coin_set, mm_order_oids = resolve_foreign_scope(account, raw_mm_coins, mm_audit_log)
        if foreign_coin_set:
            valid_targets = {c: w for c, w in valid_targets.items() if c not in foreign_coin_set}
            if is_composite_sp_sa:
                sp_component_weights = {c: w for c, w in sp_component_weights.items() if c not in foreign_coin_set}
                sa_component_weights = {c: w for c, w in sa_component_weights.items() if c not in foreign_coin_set}
            if is_composite_sa_xs:
                xs_component_weights = {c: w for c, w in xs_component_weights.items() if c not in foreign_coin_set}
                sa_component_weights = {c: w for c, w in sa_component_weights.items() if c not in foreign_coin_set}
        sa_eligible_coins = {
            c
            for c in sa_pair_coins
            if c in meta
            and (allow_only_isolated or not meta[c].only_isolated)
            and c not in foreign_coin_set
        }
        coins_to_quote = sorted(
            set(valid_targets.keys())
            | set(sp_component_weights.keys())
            | set(sa_component_weights.keys())
            | set(xs_component_weights.keys())
            | sa_eligible_coins
            | set(account.positions_sz.keys())
        )
        book_tops, book_depth_usd = ex.fetch_testnet_book_tops_and_depth(
            client, coins_to_quote, open_orders=account.open_orders
        )
        bbo = ex.two_sided_bbo(book_tops)
        asset_ctxs_fetch_failed = False
        try:
            # Oracle prices let the executor close positions whose Testnet book is one-sided/empty
            # and cap HWM ratcheting against thin-book mark spikes.
            asset_ctxs = risk.fetch_testnet_asset_ctxs(client)
            reference_px = {c: ctx.oracle_px for c, ctx in asset_ctxs.items()}
        except (httpx.HTTPError, ValueError):
            asset_ctxs = {}
            reference_px = {}
            asset_ctxs_fetch_failed = True
        liquidity_floors_on = limits.min_entry_day_vol_usd > 0.0 or limits.min_entry_oi_usd > 0.0
        if asset_ctxs and liquidity_floors_on and _liquidity_ctx_source() == "mainnet":
            # Testnet volume / OI are tiny for every coin, so the entry floors are checked
            # against Mainnet (read-only /info); prices, premium and funding stay Testnet.
            try:
                asset_ctxs = risk.overlay_mainnet_liquidity(asset_ctxs, risk.fetch_mainnet_asset_ctxs(client))
            except (httpx.HTTPError, ValueError):
                print("[hl-testnet] mainnet liquidity read failed; blocking new entries", file=sys.stderr)
                asset_ctxs_fetch_failed = True
        funding_apr_by_coin = ex.fetch_testnet_funding_apr(client)
        perp_eq = ex.effective_perp_equity_usd(account)
        if not explicit_top5_depth_override and 0.0 < perp_eq < 2_500.0:
            # On small Testnet accounts (e.g. ~$940 equity placing ~$100 orders), scale the
            # un-overridden $5k absolute top-5 depth floor proportionally (min $1,000, still paired
            # with min_entry_depth_order_mult >= 5x) so liquid Testnet books are not falsely starved.
            scaled_depth_floor = max(1_000.0, min(eff_top5_depth_usd, round(perp_eq * 2.0, 2)))
            if scaled_depth_floor < limits.min_entry_top5_depth_usd:
                limits = dataclasses.replace(limits, min_entry_top5_depth_usd=scaled_depth_floor)
        skipped_unquoted: list[str] = []
        liq_blocked: set[str] = set()
        whitelist_coins = (
            set(valid_targets.keys())
            | set(sp_component_weights.keys())
            | set(sa_component_weights.keys())
            | set(xs_component_weights.keys())
            | sa_eligible_coins
        )
        if targets is None and whitelist_coins:
            liq_blocked = ex.liquidity_whitelist_blocked_coins(
                whitelist_coins,
                bbo,
                asset_ctxs,
                limits,
                book_depth_usd=book_depth_usd,
                funding_apr_by_coin=funding_apr_by_coin,
                reference_px=reference_px,
            )
            if asset_ctxs_fetch_failed and (limits.min_entry_day_vol_usd > 0.0 or limits.min_entry_oi_usd > 0.0):
                liq_blocked |= whitelist_coins
        h6_blocked = _load_h6_stressed_coins(onchain_events_json)
        eff_data_root = eff_audit_log.parent if eff_audit_log is not None else None
        eff_sl_cooldowns_path = (
            stop_loss_cooldowns_path
            if stop_loss_cooldowns_path is not None
            else (
                (eff_data_root / "hl_testnet_coin_sl_cooldowns.json")
                if (execute_testnet and eff_data_root is not None)
                else None
            )
        )
        _, _, pre_sl_active_coins = ex.detect_coin_stop_loss_and_cooldowns(
            account,
            limits,
            reference_px=reference_px,
            bbo=bbo,
            now_ms=int(time.time() * 1000),
            stop_loss_cooldowns_path=eff_sl_cooldowns_path,
            foreign_coins=foreign_coin_set,
        )
        sa_valid_pairs: list[dict[str, float]] = []
        sa_final_pairs: list[dict[str, float]] = []
        if uses_stat_arb:
            # Drop SL/cooldown and broken stat_arb pairs at the pair level BEFORE neutralization and
            # filter_unquoted_targets so a stopped or blocked/unquoted pair cannot distort healthy pairs,
            # open an unhedged opposing leg, or trigger missing_quote blocks against SL unwinds.
            active_sa_pairs = [
                pw
                for pw in sa_pair_weights
                if not (pre_sl_active_coins and any(c in pre_sl_active_coins for c in pw))
            ]
            active_sa_coins = {
                c
                for pw in active_sa_pairs
                for c in pw
                if c in meta
                and (allow_only_isolated or not meta[c].only_isolated)
                and c not in foreign_coin_set
            }
            quote_scope_coins = active_sa_coins | set(sp_component_weights.keys())
            outage_coins = {
                c
                for c in quote_scope_coins
                if c not in bbo and (c not in book_tops or int(book_tops[c][2] or 0) <= 0)
            }
            total_quote_scope = len(quote_scope_coins)
            quoted_scope_cnt = sum(1 for c in quote_scope_coins if c in bbo)
            is_systemic_quote_outage = bool(
                total_quote_scope > 0
                and (
                    (len(outage_coins) / total_quote_scope) > limits.max_unquoted_coin_fraction + 1e-9
                    or (quoted_scope_cnt <= 0 and len(outage_coins) > 0)
                )
            )
            blocked_upper_sa = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
            entry_blocked_sa = liq_blocked | h6_blocked | allowlist_blocked

            def _scale_valid_sa_pair(pair_w: dict[str, float]) -> dict[str, float] | None:
                blocked_legs: list[str] = []
                for c in pair_w:
                    if c not in meta or (meta[c].only_isolated and not allow_only_isolated):
                        return None
                    if c in foreign_coin_set:
                        return None
                    if c.upper() in blocked_upper_sa:
                        return None
                    is_entry_blocked = (
                        c in entry_blocked_sa
                        or (not use_liquidity_whitelist and c.upper() not in allow_set)
                        or (
                            c not in bbo
                            and (
                                not is_systemic_quote_outage
                                or (c in book_tops and int(book_tops[c][2] or 0) > 0)
                            )
                        )
                    )
                    if is_entry_blocked:
                        blocked_legs.append(c)
                if not blocked_legs:
                    return dict(pair_w)
                for c, w in pair_w.items():
                    pos_sz = float(account.positions_sz.get(c, 0.0) or 0.0)
                    if abs(pos_sz) <= 1e-12 or pos_sz * w <= 0.0:
                        return None
                if perp_eq <= 0.0:
                    return None
                scale = 1.0
                for c in blocked_legs:
                    w = float(pair_w[c])
                    pos_sz = float(account.positions_sz.get(c, 0.0) or 0.0)
                    if c in bbo:
                        ref_px_c = 0.5 * (bbo[c][0] + bbo[c][1])
                    else:
                        ref_px_c = float(reference_px.get(c, 0.0) or 0.0)
                        if ref_px_c <= 0.0:
                            ref_px_c = float(account.position_entry_px.get(c, 0.0) or 0.0)
                        if ref_px_c <= 0.0 and abs(pos_sz) > 1e-12:
                            ntl_c = abs(float(account.position_notional_usd.get(c, 0.0) or 0.0))
                            if ntl_c > 0.0:
                                ref_px_c = ntl_c / abs(pos_sz)
                    if not math.isfinite(ref_px_c) or ref_px_c <= 0.0 or abs(w) <= 1e-12:
                        return None
                    held_w_c = (abs(pos_sz) * ref_px_c) / perp_eq
                    scale = min(scale, held_w_c / abs(w))
                if not math.isfinite(scale) or scale <= 0.0:
                    return None
                scaled_pair = {c: round(w * scale, 6) for c, w in pair_w.items() if abs(w * scale) >= 1e-4}
                if len(scaled_pair) < len(pair_w):
                    return None
                if limits.min_order_usd > 0.0 and any(
                    abs(w) * perp_eq < limits.min_order_usd for w in scaled_pair.values()
                ):
                    return None
                return scaled_pair

            sa_net_w: dict[str, float] = {}
            for pair_w in active_sa_pairs:
                scaled_pw = _scale_valid_sa_pair(pair_w)
                if not scaled_pw:
                    continue
                sa_valid_pairs.append(scaled_pw)
                for c, w in scaled_pw.items():
                    sa_net_w[c] = sa_net_w.get(c, 0.0) + w
            sa_component_weights = {c: round(w, 6) for c, w in sa_net_w.items() if abs(w) >= 1e-4}
            if is_composite_sp_sa:
                comb_raw = dict(sp_component_weights)
                for c, w in sa_component_weights.items():
                    comb_raw[c] = comb_raw.get(c, 0.0) + w
                valid_targets = {c: round(w, 6) for c, w in comb_raw.items() if abs(w) >= 1e-4}
            elif is_composite_sa_xs:
                comb_raw = dict(xs_component_weights)
                for c, w in sa_component_weights.items():
                    comb_raw[c] = comb_raw.get(c, 0.0) + w
                valid_targets = {c: round(w, 6) for c, w in comb_raw.items() if abs(w) >= 1e-4}
            else:
                valid_targets = dict(sa_component_weights)
        mm_gross_w = (
            sum(
                abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) / perp_eq
                for c in foreign_coin_set
                if abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12
            )
            if perp_eq > 0
            else 0.0
        )
        base_max_gross = max(0.0, min(0.90, limits.max_gross_leverage) - mm_gross_w)
        # Neutralize/cap strategy intent across all valid coins first so orphan_target_weights is
        # dollar-centered and respects single-coin & altcoin caps instead of raw un-centered hl_weights.
        # Note: spot_perp is a perp-only hedge against Mainnet/Paper spot (intentionally non-zero net),
        # so never zero-center or alt-cap-waterfill spot_perp hedge signs via neutralize_target_weights.
        if targets is None and neutralize_net and eff_src != "spot_perp":
            if is_composite_sp_sa:
                sa_base_gross = max(0.0, base_max_gross - sum(abs(w) for w in sp_component_weights.values()))
                sa_intended = ex.neutralize_target_weights(
                    sa_component_weights,
                    max_gross=sa_base_gross,
                    max_single_coin_weight=limits.max_single_coin_weight,
                    max_alt_coin_weight=limits.max_alt_coin_weight,
                )
                comb_intended = dict(sp_component_weights)
                for c, w in sa_intended.items():
                    comb_intended[c] = comb_intended.get(c, 0.0) + w
                intended_targets = _apply_target_caps_and_gross(comb_intended, limits, max_gross=base_max_gross)
            else:
                intended_targets = ex.neutralize_target_weights(
                    valid_targets,
                    max_gross=base_max_gross,
                    max_single_coin_weight=limits.max_single_coin_weight,
                    max_alt_coin_weight=limits.max_alt_coin_weight,
                )
        else:
            intended_targets = _apply_target_caps_and_gross(valid_targets, limits, max_gross=base_max_gross)
        if targets is None:
            valid_targets, skipped_unquoted = ex.filter_unquoted_targets(
                valid_targets,
                bbo,
                max_missing_fraction=limits.max_unquoted_coin_fraction,
                book_tops=book_tops,
                blocked_coins=limits.blocked_coins,
            )
            sp_filtered: dict[str, float] = {}
            sa_filtered: dict[str, float] = {}
            if is_composite_sp_sa:
                blocked_upper = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
                sp_filtered = {
                    c: w
                    for c, w in sp_component_weights.items()
                    if c.upper() not in blocked_upper and (c in bbo or not skipped_unquoted)
                }
                sa_filtered, sa_skipped = ex.filter_unquoted_targets(
                    sa_component_weights,
                    bbo,
                    max_missing_fraction=limits.max_unquoted_coin_fraction,
                    book_tops=book_tops,
                    blocked_coins=limits.blocked_coins,
                )
                if sa_skipped:
                    skipped_unquoted = sorted(set(skipped_unquoted) | set(sa_skipped))
            def _scale_sa_pairs_to_final(
                pairs: list[dict[str, float]],
                sa_pre: dict[str, float],
                sa_post: dict[str, float],
                comb_pre: dict[str, float] | None = None,
                comb_post: dict[str, float] | None = None,
            ) -> list[dict[str, float]]:
                leg_counts: dict[str, int] = {}
                for pw in pairs:
                    for c in pw:
                        leg_counts[c] = leg_counts.get(c, 0) + 1

                def _pair_ratio(
                    pw: dict[str, float],
                    pre_map: dict[str, float],
                    post_map: dict[str, float],
                    *,
                    prefer_unique: bool,
                ) -> float | None:
                    unique_ratios: list[float] = []
                    all_ratios: list[float] = []
                    for c in pw:
                        pre_v = pre_map.get(c)
                        if pre_v is None or abs(pre_v) <= 1e-9:
                            continue
                        post_v = post_map.get(c, 0.0)
                        ratio = 0.0 if abs(post_v) <= 1e-9 else max(0.0, post_v / pre_v)
                        all_ratios.append(ratio)
                        if leg_counts.get(c, 0) == 1:
                            unique_ratios.append(ratio)
                    chosen = unique_ratios if (prefer_unique and unique_ratios) else all_ratios
                    return min(chosen) if chosen else None

                comb_global_scale = 1.0
                if comb_pre is not None and comb_post is not None:
                    comb_gross_pre = sum(abs(v) for v in comb_pre.values())
                    comb_gross_post = sum(abs(v) for v in comb_post.values())
                    if comb_gross_pre > 1e-9 and comb_gross_post < comb_gross_pre:
                        comb_global_scale = max(0.0, comb_gross_post / comb_gross_pre)

                out_pairs: list[dict[str, float]] = []
                for pw in pairs:
                    sa_scale = _pair_ratio(pw, sa_pre, sa_post, prefer_unique=True)
                    if sa_scale is None:
                        sa_scale = 1.0
                    comb_scale = 1.0
                    if comb_pre is not None and comb_post is not None:
                        c_ratio = _pair_ratio(pw, comb_pre, comb_post, prefer_unique=False)
                        comb_scale = c_ratio if c_ratio is not None else comb_global_scale
                    pair_scale = sa_scale * comb_scale
                    if pair_scale <= 1e-9:
                        continue
                    scaled_p = {
                        c: round(float(w) * pair_scale, 6)
                        for c, w in pw.items()
                        if abs(float(w) * pair_scale) >= 1e-4
                    }
                    if len(scaled_p) == len(pw):
                        out_pairs.append(scaled_p)

                if out_pairs:
                    for c, target_w in sa_post.items():
                        if leg_counts.get(c, 0) <= 1:
                            continue
                        pair_indices = [
                            idx
                            for idx, pw in enumerate(out_pairs)
                            if c in pw and pw[c] * target_w > 0.0
                        ]
                        if not pair_indices:
                            continue
                        net_sum = sum(pw.get(c, 0.0) for pw in out_pairs)
                        if net_sum * target_w > 0.0 and abs(net_sum) > abs(target_w) + 1e-4:
                            cap_factor = abs(target_w) / abs(net_sum)
                            if 0.0 <= cap_factor < 1.0 - 1e-6:
                                for idx in pair_indices:
                                    out_pairs[idx] = {
                                        k: round(v * cap_factor, 6)
                                        for k, v in out_pairs[idx].items()
                                        if abs(v * cap_factor) >= 1e-4
                                    }
                    out_pairs = [pw for pw in out_pairs if len(pw) >= 2]
                return out_pairs

            if neutralize_net:
                orphan_net_w = 0.0
                orphan_gross_w = 0.0
                # Passive ALO unwinds on unquoted books do not fill immediately; reserve full residual exposure.
                residual_ntl = (
                    ex.orphan_residual_notional_usd(
                        account,
                        meta,
                        bbo,
                        book_tops,
                        reference_px,
                        limits=limits,
                        exclude_coins=foreign_coin_set,
                        target_weights=intended_targets,
                    )
                    if limits.unwind_unquoted_orphans
                    else {}
                )
                if perp_eq > 0:
                    for c, sz in account.positions_sz.items():
                        if abs(sz) <= 1e-12 or c in valid_targets:
                            continue
                        ntl = float(account.position_notional_usd.get(c, 0.0) or 0.0)
                        if c not in bbo:
                            kept = residual_ntl.get(c, ntl)
                            if not (is_composite_sp_sa and c in sp_component_weights):
                                orphan_net_w += kept / perp_eq
                            orphan_gross_w += abs(kept) / perp_eq
                        elif c in foreign_coin_set:
                            # MM inventory stays on the book: reserve its gross, leave its net to the MM.
                            orphan_gross_w += abs(ntl) / perp_eq
                rem_gross = max(0.0, min(0.90, limits.max_gross_leverage) - orphan_gross_w)
                if eff_src == "spot_perp":
                    valid_targets = _apply_target_caps_and_gross(valid_targets, limits, max_gross=rem_gross)
                elif is_composite_sp_sa:
                    sa_rem_gross = max(0.0, rem_gross - sum(abs(w) for w in sp_filtered.values()))
                    sa_neutral = ex.neutralize_target_weights(
                        sa_filtered,
                        max_gross=sa_rem_gross,
                        max_single_coin_weight=limits.max_single_coin_weight,
                        max_alt_coin_weight=limits.max_alt_coin_weight,
                        fixed_net_weight=orphan_net_w,
                    )
                    comb_valid = dict(sp_filtered)
                    for c, w in sa_neutral.items():
                        comb_valid[c] = comb_valid.get(c, 0.0) + w
                    valid_targets = _apply_target_caps_and_gross(comb_valid, limits, max_gross=rem_gross)
                    sa_final_pairs = _scale_sa_pairs_to_final(
                        sa_valid_pairs, sa_filtered, sa_neutral, comb_valid, valid_targets
                    )
                else:
                    sa_pre_neutral = dict(valid_targets)
                    valid_targets = ex.neutralize_target_weights(
                        valid_targets,
                        max_gross=rem_gross,
                        max_single_coin_weight=limits.max_single_coin_weight,
                        max_alt_coin_weight=limits.max_alt_coin_weight,
                        fixed_net_weight=orphan_net_w,
                    )
                    if uses_stat_arb:
                        sa_final_pairs = _scale_sa_pairs_to_final(sa_valid_pairs, sa_pre_neutral, valid_targets)
            elif is_composite_sp_sa:
                comb_valid = dict(sp_filtered)
                for c, w in sa_filtered.items():
                    comb_valid[c] = comb_valid.get(c, 0.0) + w
                valid_targets = _apply_target_caps_and_gross(comb_valid, limits, max_gross=base_max_gross)
                sa_final_pairs = _scale_sa_pairs_to_final(
                    sa_valid_pairs, sa_filtered, sa_filtered, comb_valid, valid_targets
                )
            elif uses_stat_arb:
                sa_final_pairs = _scale_sa_pairs_to_final(sa_valid_pairs, sa_component_weights, valid_targets)

    dropped_active_coins: list[str] = []
    # Without Mainnet volumes the top-N ranking is Testnet noise and would close held coins; entries are
    # already blocked for every coin in this case, so the cap has nothing to limit.
    ranking_unavailable = targets is None and asset_ctxs_fetch_failed and liquidity_floors_on
    if limits.max_active_coins > 0 and not ranking_unavailable:
        valid_targets, dropped_active_coins = ex.cap_targets_to_top_liquid_coins(
            valid_targets,
            max_active_coins=limits.max_active_coins,
            asset_ctxs=asset_ctxs,
            pair_groups=sa_final_pairs if uses_stat_arb else None,
            equity_usd=perp_eq,
        )
        if dropped_active_coins and uses_stat_arb and sa_final_pairs:
            dropped_set = set(dropped_active_coins)
            sa_final_pairs = [pw for pw in sa_final_pairs if not any(c in dropped_set for c in pw)]

    # Apply the same paper constraints after liquidity, allowlist and active-coin filters.
    xs_constraints = None
    if targets is None and (uses_xs_composite_core or eff_src in {"xs_funding_shock", "xs_funding_vr"}):
        paths = {"xs_funding_shock": eff_xs_fshock_json, "xs_funding_vr": eff_xs_fvr_json,
                 "micro_alpha": eff_micro_alpha_json}
        sources = set(paths) if eff_src == "xs_core" else set(eff_src.split("+"))
        xs_constraints = load_constraints([path for key, path in paths.items() if key in sources])
        if xs_constraints is not None and valid_targets:
            # A stopped coin goes to zero inside the cycle: without this its hedge would stay as a naked target.
            kept = {coin: w for coin, w in valid_targets.items() if coin not in pre_sl_active_coins}
            feasible = xs_constraints.trim(kept, {}, 1.0, 1e-4)
            if feasible is not None:
                valid_targets = {coin: w for coin, w in feasible.items() if w}
    return ExecutorPlan(
        repo_root=repo_root,
        targets=targets,
        execute_testnet=execute_testnet,
        watchdog_only=watchdog_only,
        telegram=telegram,
        audit_log=audit_log,
        hwm_state=hwm_state,
        stop_loss_cooldowns_path=stop_loss_cooldowns_path,
        leg_chase_timeout_s=leg_chase_timeout_s,
        max_unhedged_leg_usd=max_unhedged_leg_usd,
        account_addr=account_addr,
        priv_key=priv_key,
        eff_src=eff_src,
        execution_reference={
            "signal_source": eff_src,
            "components": components,
            "raw_weights": raw_weights,
            "intended_weights": dict(intended_targets),
            "eligible_weights": dict(valid_targets),
        } if uses_xs_composite_core else {},
        uses_stat_arb=uses_stat_arb,
        eff_auto_transfer_spot=eff_auto_transfer_spot,
        eff_two_leg_seq=eff_two_leg_seq,
        eff_min_perps_eq=eff_min_perps_eq,
        eff_spot_buf=eff_spot_buf,
        eff_audit_log=eff_audit_log,
        eff_use_execution_core=eff_use_execution_core,
        ledger_data_root=ledger_data_root,
        eff_sl_cooldowns_path=eff_sl_cooldowns_path,
        eff_max_residual_delta_pct_nav=eff_max_residual_delta_pct_nav,
        limits=limits,
        meta=meta,
        account=account,
        collateral_diag=collateral_diag,
        perp_eq=perp_eq,
        book_tops=book_tops,
        book_depth_usd=book_depth_usd,
        bbo=bbo,
        asset_ctxs=asset_ctxs,
        reference_px=reference_px,
        funding_apr_by_coin=funding_apr_by_coin,
        mm_order_oids=mm_order_oids,
        foreign_coin_set=foreign_coin_set,
        pre_sl_active_coins=pre_sl_active_coins,
        all_raw_target_coins=all_raw_target_coins,
        allowlist_blocked=allowlist_blocked,
        liq_blocked=liq_blocked,
        h6_blocked=h6_blocked,
        filtered_isolated=filtered_isolated,
        skipped_unquoted=skipped_unquoted,
        intended_targets=intended_targets,
        valid_targets=valid_targets,
        sa_final_pairs=sa_final_pairs,
        dropped_active_coins=dropped_active_coins,
        xs_constraints=xs_constraints,
    )
