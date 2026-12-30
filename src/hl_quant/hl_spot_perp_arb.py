"""Native Single-Venue HyperCore Spot + Perp Funding Arb + 10% HLP Reserve Engine.

Inspired by Neutral Trade's flagship *Hyperliquid Funding Arb* strategy (zero bridges,
zero CEX counterparty risk, ~1.3x–1.5x low leverage, 10% USDC reserve in HLP Vault),
upgraded with HyperCore L2 depth VWAP pricing, proxy-hedge basis guardrails (e.g. XAUT0/PAXG),
optional Pendle Boros fixed-rate lock discovery, automatic margin-drift rebalancing,
bounded NAV sanity checks, and live Risk & Exposure telemetry (30D avg/max leverage,
venue concentration, and market-cap tier breakdown).

100% read-only against Mainnet public APIs; zero live orders placed.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import httpx
from hl_quant.common.http import make_client

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.spot_perp.borrow import _borrow_asset_aliases as _borrow_asset_aliases
from hl_quant.alpha.carry.spot_perp.borrow import _evaluate_spot_perp_live_borrow as _evaluate_spot_perp_live_borrow
from hl_quant.alpha.carry.spot_perp.borrow import verify_live_borrow_availability as verify_live_borrow_availability
from hl_quant.alpha.carry.spot_perp.models import ENTRY_PROFILE as ENTRY_PROFILE, EXIT_PROFILE as EXIT_PROFILE
from hl_quant.alpha.carry.spot_perp.models import GOLD_RWA_COINS as GOLD_RWA_COINS
from hl_quant.alpha.carry.spot_perp.models import HL_INFO_URL as HL_INFO_URL
from hl_quant.alpha.carry.spot_perp.models import HOURS_PER_YEAR as HOURS_PER_YEAR
from hl_quant.alpha.carry.spot_perp.models import LARGE_CAP_COINS as LARGE_CAP_COINS
from hl_quant.alpha.carry.spot_perp.models import MID_CAP_COINS as MID_CAP_COINS
from hl_quant.alpha.carry.spot_perp.models import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.alpha.carry.spot_perp.models import PROXY_HEDGE_PAIRS as PROXY_HEDGE_PAIRS
from hl_quant.alpha.carry.spot_perp.models import SPOT_TO_PERP_ALIASES as SPOT_TO_PERP_ALIASES
from hl_quant.alpha.carry.spot_perp.models import BorrowQuote as BorrowQuote
from hl_quant.alpha.carry.spot_perp.models import BorrowVerificationResult as BorrowVerificationResult
from hl_quant.alpha.carry.spot_perp.models import SpotPerpOpportunity as SpotPerpOpportunity
from hl_quant.alpha.carry.spot_perp.models import SpotPerpPaperConfig as SpotPerpPaperConfig
from hl_quant.alpha.carry.spot_perp.models import SpotPerpScanSnapshot as SpotPerpScanSnapshot
from hl_quant.alpha.carry.spot_perp.models import _f as _f
from hl_quant.alpha.carry.spot_perp.models import classify_asset_tier as classify_asset_tier
from hl_quant.alpha.carry.spot_perp.sizing import _compute_khype_loop_sizing as _compute_khype_loop_sizing
from hl_quant.alpha.carry.spot_perp.sizing import _effective_liq_guard as _effective_liq_guard
from hl_quant.alpha.carry.spot_perp.sizing import _is_khype_loop_eligible as _is_khype_loop_eligible
from hl_quant.alpha.carry.spot_perp.sizing import _is_liquid_pair as _is_liquid_pair
from hl_quant.alpha.carry.spot_perp.sizing import _PerpMMR as _PerpMMR
from hl_quant.alpha.carry.spot_perp.sizing import _resolve_spot_collateral_apr_pct as _resolve_spot_collateral_apr_pct
from hl_quant.alpha.carry.spot_perp.sizing import (
    compute_spot_perp_exit_roe_hurdle_apr as compute_spot_perp_exit_roe_hurdle_apr,
)
from hl_quant.alpha.carry.spot_perp.sizing import (
    compute_spot_perp_locked_roe_hurdle_apr as compute_spot_perp_locked_roe_hurdle_apr,
)
from hl_quant.alpha.carry.spot_perp.sizing import is_good_settlement_entry_window as is_good_settlement_entry_window
from hl_quant.alpha.carry.spot_perp.sizing import resolve_tier_perp_leverage as resolve_tier_perp_leverage
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.apps.spot_perp.budget import prepare_entries
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.entries import allocate_entries
from hl_quant.apps.spot_perp.exits import close_positions
from hl_quant.apps.spot_perp.funding import _coerce_finite_float as _coerce_finite_float
from hl_quant.apps.spot_perp.funding import _coerce_rate_list as _coerce_rate_list
from hl_quant.apps.spot_perp.funding import compute_funding_half_life_hours as compute_funding_half_life_hours
from hl_quant.apps.spot_perp.funding import fetch_7d_funding_stability as fetch_7d_funding_stability
from hl_quant.apps.spot_perp.funding import fetch_funding_history_rates as fetch_funding_history_rates
from hl_quant.apps.spot_perp.funding import fetch_settled_funding_sum as fetch_settled_funding_sum
from hl_quant.apps.spot_perp.margin import rebalance_margin
from hl_quant.apps.spot_perp.market import _baseline_floor_carry_enabled as _baseline_floor_carry_enabled
from hl_quant.apps.spot_perp.market import _bus_enabled as _bus_enabled
from hl_quant.apps.spot_perp.market import _compute_spot_leg_rt_slip_bps as _compute_spot_leg_rt_slip_bps
from hl_quant.apps.spot_perp.market import _live_borrow_rates_enabled as _live_borrow_rates_enabled
from hl_quant.apps.spot_perp.market import _load_yield_benchmarks as _load_yield_benchmarks
from hl_quant.apps.spot_perp.market import _resolve_khype_loop_rates as _resolve_khype_loop_rates
from hl_quant.apps.spot_perp.market import _split_raw_l2_book as _split_raw_l2_book
from hl_quant.apps.spot_perp.market import fetch_boros_hl_fixed_rates as fetch_boros_hl_fixed_rates
from hl_quant.apps.spot_perp.market import fetch_hlp_vault_summary as fetch_hlp_vault_summary
from hl_quant.apps.spot_perp.market import fetch_matched_spot_perp_markets as fetch_matched_spot_perp_markets
from hl_quant.apps.spot_perp.market import load_local_boros_fixed_rates as load_local_boros_fixed_rates
from hl_quant.apps.spot_perp.market import load_perp_contexts_from_bus as load_perp_contexts_from_bus
from hl_quant.apps.spot_perp.reports import format_spot_perp_paper_markdown as format_spot_perp_paper_markdown
from hl_quant.apps.spot_perp.reports import (
    format_spot_perp_paper_telegram_rich_html as format_spot_perp_paper_telegram_rich_html,
)
from hl_quant.apps.spot_perp.reports import format_spot_perp_scan_markdown as format_spot_perp_scan_markdown
from hl_quant.apps.spot_perp.scanner import scan_pairs
from hl_quant.apps.spot_perp.settlement import settle_tick
from hl_quant.apps.spot_perp.state import _compute_30d_leverage_stats as _compute_30d_leverage_stats
from hl_quant.apps.spot_perp.state import _extract_upside_squeeze_coins as _extract_upside_squeeze_coins
from hl_quant.apps.spot_perp.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.spot_perp.state import _sanitize_spot_perp_position as _sanitize_spot_perp_position
from hl_quant.apps.spot_perp.state import _sanitize_streak_val as _sanitize_streak_val
from hl_quant.apps.spot_perp.sweep import sweep_idle_cash
from hl_quant.apps.spot_perp.valuation import apply_nav_guard, mark_positions, prepare_book
from hl_quant.common.num import as_int
from hl_quant.data.borrow_rates_public import BorrowReserveState, fetch_live_borrow_reserves
from hl_quant.hl_mm_avellaneda_stoikov import PassiveLegExecutionQuote
from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote as compute_passive_execution_quote
from hl_quant.autopilot.reserve_yield import resolve_live_reserve_benchmark_apr
from hl_quant.storage.paper_ledger import serialized_tick

_DEFAULT_CONFIG = SpotPerpPaperConfig()


def _quote_spot_perp_alo_legs(
    *,
    base_symbol: str,
    spot_pair: str,
    direction: str,
    is_exit: bool,
    notional_usd: float,
    spot_mid_px: float,
    perp_mark_px: float,
    spot_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None,
    perp_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None,
    cfg: SpotPerpPaperConfig,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Compute dual-leg Post-Only Maker (ALO) execution quotes for Spot+Perp via M5 passive layer."""
    is_rev = direction == "reverse"
    if not is_exit:
        spot_side = "sell" if is_rev else "buy"
        perp_side = "buy" if is_rev else "sell"
    else:
        spot_side = "buy" if is_rev else "sell"
        perp_side = "sell" if is_rev else "buy"

    spot_q: PassiveLegExecutionQuote = compute_passive_execution_quote(
        spot_pair,
        spot_side,
        l2_book=spot_book,
        mid_px=spot_mid_px if spot_mid_px > 0 else None,
        notional_usd=notional_usd,
        urgency=cfg.alo_urgency,
        maker_fee_bps=cfg.spot_maker_fee_bps,
        reduce_only=False,
        now_ms=now_ms,
    )
    perp_q: PassiveLegExecutionQuote = compute_passive_execution_quote(
        base_symbol,
        perp_side,
        l2_book=perp_book,
        mid_px=perp_mark_px if perp_mark_px > 0 else None,
        notional_usd=notional_usd,
        urgency=cfg.alo_urgency,
        maker_fee_bps=cfg.perp_maker_fee_bps,
        reduce_only=bool(is_exit),
        now_ms=now_ms,
    )
    halt_reasons = list(dict.fromkeys(r for r in (spot_q.halt_reason, perp_q.halt_reason) if r))
    halt_reason = ";".join(halt_reasons) if halt_reasons else None
    if cfg.enforce_alo_maker_fee_floor:
        spot_eff_bps = max(float(spot_q.effective_cost_bps), max(0.0, float(cfg.spot_maker_fee_bps)))
        perp_eff_bps = max(float(perp_q.effective_cost_bps), max(0.0, float(cfg.perp_maker_fee_bps)))
    else:
        spot_eff_bps = float(spot_q.effective_cost_bps)
        perp_eff_bps = float(perp_q.effective_cost_bps)
    return {
        "spot_quote": spot_q,
        "perp_quote": perp_q,
        "effective_cost_bps": round(spot_eff_bps + perp_eff_bps, 4),
        "spot_limit_px": spot_q.limit_px,
        "perp_limit_px": perp_q.limit_px,
        "post_only_safe": bool(spot_q.post_only_safe and perp_q.post_only_safe and not halt_reasons),
        "fill_prob_est": round(min(float(spot_q.fill_prob_est), float(perp_q.fill_prob_est)), 4),
        "halt_reason": halt_reason,
        "used_l2_fallback": bool(spot_q.used_l2_fallback or perp_q.used_l2_fallback),
        "tif": "Alo",
    }


def scan_spot_perp_opportunities(
    client: httpx.Client | None = None,
    *,
    cfg: SpotPerpPaperConfig = _DEFAULT_CONFIG,
    clip_usd: float | None = None,
    fetch_l2: bool = True,
    fetch_boros: bool = False,
    markets: list[dict[str, Any]] | None = None,
    book_fetcher: Any = None,
    hlp_summary: tuple[float, float] | None = None,
    include_bases: Collection[str] | None = None,
    info_url: str = HL_INFO_URL,
    now_ms: int | None = None,
    funding_history_map: dict[str, Any] | None = None,
    funding_history_cache: dict[str, list[float]] | None = None,
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None = None,
    borrow_reserves: Mapping[str, BorrowReserveState] | None = None,
    use_live_borrow_rates: bool | None = None,
    allow_baseline_floor_carry: bool | None = None,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
) -> SpotPerpScanSnapshot:
    """Scan all matched HyperCore Spot+Perp pairs with L2 VWAP slippage, fees, and payback."""
    return scan_pairs(
        client,
        quote_alo=_quote_spot_perp_alo_legs,
        cfg=cfg,
        clip_usd=clip_usd,
        fetch_l2=fetch_l2,
        fetch_boros=fetch_boros,
        markets=markets,
        book_fetcher=book_fetcher,
        hlp_summary=hlp_summary,
        include_bases=include_bases,
        info_url=info_url,
        now_ms=now_ms,
        funding_history_map=funding_history_map,
        funding_history_cache=funding_history_cache,
        borrow_quotes=borrow_quotes,
        borrow_reserves=borrow_reserves,
        use_live_borrow_rates=use_live_borrow_rates,
        allow_baseline_floor_carry=allow_baseline_floor_carry,
        bus_snapshot=bus_snapshot,
        bus_data_root=bus_data_root,
    )


@serialized_tick
def run_spot_perp_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: SpotPerpPaperConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    markets: list[dict[str, Any]] | None = None,
    book_fetcher: Any = None,
    hlp_summary: tuple[float, float] | None = None,
    boros_rates: dict[str, dict[str, Any]] | None = None,
    liq_signals: dict[str, Any] | None = None,
    exit_only: bool = False,
    data_root: Path | None = None,
    info_url: str = HL_INFO_URL,
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None = None,
    borrow_reserves: Mapping[str, BorrowReserveState] | None = None,
    use_live_borrow_rates: bool | None = None,
    allow_baseline_floor_carry: bool | None = None,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
) -> dict[str, Any]:
    """Run one idempotent single-venue HyperCore Spot+Perp + 10% HLP paper tick."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    squeeze_coins = _extract_upside_squeeze_coins(liq_signals, now_ms=ts_ms)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prev_risk_ms = as_int(state.get("last_risk_check_ms"), 0)
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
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
        same_prev_hour = prev_ms > 0 and (
            ts_ms <= prev_ms or (ts_ms // 3_600_000) == (prev_ms // 3_600_000) or (ts_ms - prev_ms) < 60_000
        )
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (
                ts_ms <= last_clamped_ms
                or (ts_ms // 3_600_000) == (last_clamped_ms // 3_600_000)
                or (ts_ms - last_clamped_ms) < 60_000
            )
        )
    if same_prev_hour or same_clamped_hour:
        return {"status": "duplicate_hour_skipped", "state": state, "scan": {}, "trades_this_tick": []}

    own_client = client is None and (
        markets is None
        or hlp_summary is None
        or (book_fetcher is None and (bool(markets) or bool(state.get("positions"))))
    )
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    try:
        held_pairs = {base: pos.get("spot_pair") for base, pos in (state.get("positions") or {}).items()}
        fh_cache: dict[str, list[float]] = {}
        eff_data_root = data_root or state_dir.parent
        tier0_apr_eff, yield_stack_apr_eff, ys_inputs = _load_yield_benchmarks(eff_data_root, cfg)
        live_t0_apr, live_hlp_apr, _ = resolve_live_reserve_benchmark_apr(
            eff_data_root,
            default_tier0_apr_pct=tier0_apr_eff,
            default_hlp_apr_pct=cfg.default_hlp_apr_pct,
        )
        if live_t0_apr > 0.0 and tier0_apr_eff == float(cfg.tier0_lending_apr_pct):
            tier0_apr_eff = live_t0_apr
        raw_m_hist_by_base: dict[str, list[float]] = {}
        if markets:
            for _m in markets:
                if isinstance(_m, dict) and isinstance(_m.get("funding_history"), (list, tuple)):
                    raw_m_hist_by_base[str(_m.get("base_symbol") or "")] = _coerce_rate_list(_m["funding_history"])
        eff_use_live_borrow = _live_borrow_rates_enabled(cfg, explicit_override=use_live_borrow_rates)
        eff_allow_baseline_carry = _baseline_floor_carry_enabled(cfg, explicit_override=allow_baseline_floor_carry)
        eff_borrow_reserves: Mapping[str, BorrowReserveState] | None = borrow_reserves
        if eff_borrow_reserves is None and eff_use_live_borrow and cfg.enable_reverse_carry and http_client is not None:
            eff_borrow_reserves = fetch_live_borrow_reserves(
                http_client,
                info_url=info_url,
                cache_path=eff_data_root / "hl_borrow_reserves_cache.json",
                now_ms=ts_ms,
            )
        scan = scan_spot_perp_opportunities(
            http_client,
            cfg=cfg,
            fetch_l2=True,
            fetch_boros=False,
            markets=markets,
            book_fetcher=book_fetcher,
            hlp_summary=hlp_summary,
            include_bases=held_pairs,
            info_url=info_url,
            now_ms=ts_ms,
            funding_history_map=state.get("funding_history_by_symbol") or {},
            funding_history_cache=fh_cache,
            borrow_quotes=borrow_quotes,
            borrow_reserves=eff_borrow_reserves,
            use_live_borrow_rates=eff_use_live_borrow,
            allow_baseline_floor_carry=eff_allow_baseline_carry,
            bus_snapshot=bus_snapshot,
            bus_data_root=bus_data_root or (eff_data_root if _bus_enabled() else None),
        )

        def _default_book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_key, info_url=info_url)

        get_book = book_fetcher or _default_book
        by_base: dict[str, SpotPerpOpportunity] = {o.base_symbol: o for o in scan.opportunities}

        tick = SpotTick(
            state_dir=state_dir,
            state=state,
            ts_ms=ts_ms,
            prev_ms=prev_ms,
            prev_risk_ms=prev_risk_ms,
            obs_utc=obs_utc,
            cfg=cfg,
            ticks_path=ticks_path,
            exit_only=exit_only,
            squeeze_coins=squeeze_coins,
            entries_halted=stop_entries(state, state_dir, ts_ms),
        )
        sources = SpotSources(
            http_client=http_client,
            book_fetcher=book_fetcher,
            hlp_summary=hlp_summary,
            markets=markets,
            boros_rates=boros_rates,
            info_url=info_url,
            borrow_quotes=borrow_quotes,
            quote_alo=_quote_spot_perp_alo_legs,
        )
        market = SpotMarket(
            scan=scan,
            by_base=by_base,
            fh_cache=fh_cache,
            raw_m_hist_by_base=raw_m_hist_by_base,
            eff_data_root=eff_data_root,
            eff_use_live_borrow=eff_use_live_borrow,
            eff_borrow_reserves=eff_borrow_reserves,
            tier0_apr_eff=tier0_apr_eff,
            yield_stack_apr_eff=yield_stack_apr_eff,
            ys_inputs=ys_inputs,
            live_hlp_apr=live_hlp_apr,
            get_book=get_book,
        )
        book = prepare_book(tick=tick, sources=sources, market=market)
        pos_dt_hours_by_base = mark_positions(tick=tick, sources=sources, market=market, book=book)
        nav = apply_nav_guard(tick=tick, market=market, book=book)
        rebalance_margin(tick=tick, book=book)
        closed_this_tick = close_positions(
            pos_dt_hours_by_base=pos_dt_hours_by_base, tick=tick, sources=sources, market=market, book=book
        )
        budget = prepare_entries(tick=tick, market=market, book=book)
        allocate_entries(
            closed_this_tick=closed_this_tick, tick=tick, sources=sources, market=market, book=book, budget=budget
        )
        sweep_idle_cash(tick=tick, book=book, nav=nav)
        return settle_tick(tick=tick, market=market, book=book, nav=nav, budget=budget)
    finally:
        if own_client and http_client is not None:
            http_client.close()
