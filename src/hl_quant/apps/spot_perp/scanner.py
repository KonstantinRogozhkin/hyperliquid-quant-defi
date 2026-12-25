from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
from hl_quant.common.http import make_client

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.spot_perp.borrow import _evaluate_spot_perp_live_borrow, verify_live_borrow_availability
from hl_quant.alpha.carry.spot_perp.models import (
    HL_INFO_URL,
    HOURS_PER_YEAR,
    BorrowQuote,
    SpotPerpOpportunity,
    SpotPerpPaperConfig,
    SpotPerpScanSnapshot,
    classify_asset_tier,
)
from hl_quant.alpha.carry.spot_perp.sizing import resolve_tier_perp_leverage
from hl_quant.apps.spot_perp.funding import (
    _coerce_finite_float,
    _coerce_rate_list,
    compute_funding_half_life_hours,
    fetch_funding_history_rates,
)
from hl_quant.apps.spot_perp.market import (
    _baseline_floor_carry_enabled,
    _compute_spot_leg_rt_slip_bps,
    _live_borrow_rates_enabled,
    _split_raw_l2_book,
    fetch_boros_hl_fixed_rates,
    fetch_hlp_vault_summary,
    fetch_matched_spot_perp_markets,
)
from hl_quant.common.num import as_float
from hl_quant.data.borrow_rates_public import BorrowReserveState, fetch_live_borrow_reserves


def scan_pairs(
    client: httpx.Client | None = None,
    *,
    cfg: SpotPerpPaperConfig,
    quote_alo: Callable[..., dict[str, Any]],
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
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lev = max(1.0, float(cfg.target_perp_leverage))
    cap_eff = lev / (lev + 1.0)
    target_clip = float(clip_usd if clip_usd is not None else cfg.slot_equity_usd * cap_eff)
    held_bases = set(include_bases or set())
    fh_cache = funding_history_cache if funding_history_cache is not None else {}

    own_client = client is None and (
        markets is None or hlp_summary is None or fetch_boros or (fetch_l2 and book_fetcher is None and bool(markets))
    )
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    try:
        if markets is None:
            assert http_client is not None
            raw_markets = fetch_matched_spot_perp_markets(
                http_client,
                info_url=info_url,
                min_spot_vol_usd=10_000.0,
                include_bases=include_bases,
                bus_snapshot=bus_snapshot,
                bus_data_root=bus_data_root,
                now_ms=ts_ms,
            )
        else:
            raw_markets = list(markets)

        if hlp_summary is not None:
            hlp_apr, hlp_tvl = hlp_summary
        else:
            try:
                assert http_client is not None
                hlp_apr, hlp_tvl = fetch_hlp_vault_summary(http_client, info_url=info_url)
            except Exception:
                hlp_apr, hlp_tvl = cfg.default_hlp_apr_pct, 0.0

        boros_rates: dict[str, float] = {}
        if fetch_boros and http_client is not None:
            boros_rates = fetch_boros_hl_fixed_rates(http_client)

        eff_use_live_borrow = _live_borrow_rates_enabled(cfg, explicit_override=use_live_borrow_rates)
        eff_allow_baseline_carry = _baseline_floor_carry_enabled(
            cfg,
            explicit_override=allow_baseline_floor_carry,
        )
        live_borrow_reserves: Mapping[str, BorrowReserveState] | None = borrow_reserves
        if (
            live_borrow_reserves is None
            and eff_use_live_borrow
            and cfg.enable_reverse_carry
            and http_client is not None
        ):
            live_borrow_reserves = fetch_live_borrow_reserves(
                http_client,
                info_url=info_url,
                now_ms=ts_ms,
            )

        def _default_book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_key, info_url=info_url)

        get_book = book_fetcher or _default_book
        one_way_fee = cfg.one_way_fee_bps
        rt_fee_bps = 2.0 * one_way_fee

        opps: list[SpotPerpOpportunity] = []
        for m in raw_markets:
            base = str(m["base_symbol"])
            spot_pair = str(m["spot_pair"])
            spot_tok = str(m["spot_token"])
            is_proxy = bool(m.get("is_proxy_hedge", False))
            only_iso = bool(m.get("only_isolated", False))
            raw_spot_mid = _coerce_finite_float(m.get("spot_mid_px"))
            raw_perp_mark = _coerce_finite_float(m.get("perp_mark_px"))
            raw_fund_h = _coerce_finite_float(m.get("funding_rate_h"))
            non_finite_mark = (
                raw_spot_mid is None or raw_spot_mid <= 0.0 or raw_perp_mark is None or raw_perp_mark <= 0.0
            )
            non_finite_funding = raw_fund_h is None
            if non_finite_mark and base not in held_bases:
                continue
            spot_mid = raw_spot_mid if (raw_spot_mid is not None and raw_spot_mid > 0.0) else 0.0
            perp_mark = raw_perp_mark if (raw_perp_mark is not None and raw_perp_mark > 0.0) else 0.0
            raw_perp_ora = _coerce_finite_float(m.get("perp_oracle_px"))
            perp_ora = raw_perp_ora if (raw_perp_ora is not None and raw_perp_ora > 0.0) else perp_mark
            mark_basis_bps = (
                round((perp_mark - spot_mid) / spot_mid * 1e4, 2) if (spot_mid > 0.0 and perp_mark > 0.0) else 0.0
            )
            fund_h = raw_fund_h if raw_fund_h is not None else 0.0
            fund_apr = round(fund_h * HOURS_PER_YEAR * 100.0, 2)
            is_reverse = bool(cfg.enable_reverse_carry and fund_apr <= -cfg.entry_apr_pct)
            direction = "reverse" if is_reverse else "forward"
            borrow_apr = float(cfg.default_spot_borrow_apr_pct) if is_reverse else 0.0
            borrow_verified: bool | None = None
            borrow_venue: str | None = None
            borrow_available_usd: float | None = None
            borrow_rate_source: str | None = None
            borrow_utilization_pct: float | None = None
            borrow_reject_reason: str | None = None
            if is_reverse and borrow_quotes is None and (eff_use_live_borrow or live_borrow_reserves is not None):
                b_dec = _evaluate_spot_perp_live_borrow(
                    spot_tok,
                    base,
                    is_proxy_hedge=is_proxy,
                    notional_usd=target_clip,
                    reserves=live_borrow_reserves,
                    cfg=cfg,
                    now_ms=ts_ms,
                )
                borrow_apr = float(b_dec.borrow_apr_pct)
                borrow_rate_source = b_dec.source
                borrow_utilization_pct = b_dec.utilization_pct
                if b_dec.available_liquidity_usd > 0.0:
                    borrow_available_usd = b_dec.available_liquidity_usd
                if b_dec.blocked:
                    borrow_verified = False
                    borrow_reject_reason = f"live_borrow_blocked:{b_dec.block_reason}"
                elif b_dec.source not in {"default_fallback", "stale_fallback", "missing"}:
                    borrow_verified = True
                    borrow_venue = b_dec.source
            elif is_reverse and (cfg.require_verified_live_borrow or borrow_quotes is not None):
                b_ver = verify_live_borrow_availability(
                    spot_tok,
                    required_notional_usd=target_clip,
                    borrow_quotes=borrow_quotes,
                    max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                    now_ms=ts_ms,
                    max_utilization_pct=cfg.max_borrow_utilization_pct,
                )
                if (
                    not b_ver.verified
                    and b_ver.reason == "no_borrow_quotes"
                    and not is_proxy
                    and spot_tok.upper() != base.upper()
                ):
                    b_ver = verify_live_borrow_availability(
                        base,
                        required_notional_usd=target_clip,
                        borrow_quotes=borrow_quotes,
                        max_quote_age_ms=cfg.max_borrow_quote_age_ms,
                        now_ms=ts_ms,
                        max_utilization_pct=cfg.max_borrow_utilization_pct,
                    )
                if b_ver.verified and b_ver.borrow_apr_pct is not None:
                    borrow_apr = float(b_ver.borrow_apr_pct)
                    borrow_verified = True
                    borrow_venue = b_ver.venue
                    borrow_rate_source = b_ver.venue
                    borrow_available_usd = b_ver.available_liquidity_usd
                    if b_ver.selected_quote is not None:
                        borrow_utilization_pct = b_ver.selected_quote.utilization_pct
                else:
                    borrow_verified = False
                    if b_ver.available_liquidity_usd > 0.0:
                        borrow_available_usd = b_ver.available_liquidity_usd
                    if cfg.require_verified_live_borrow:
                        borrow_reject_reason = f"unverified_live_borrow:{b_ver.reason}"
            dir_fund_apr = (-fund_apr - borrow_apr) if is_reverse else fund_apr
            spot_vol = as_float(m.get("spot_day_vol_usd"), 0.0)
            perp_vol = as_float(m.get("perp_day_vol_usd"), 0.0)
            perp_oi = as_float(m.get("perp_oi_usd"), 0.0)

            entry_slip: float | None = None
            exec_basis: float | None = None
            book_mid_basis: float | None = None
            full_ok = False
            sb: list[tuple[float, float]] = []
            sa: list[tuple[float, float]] = []
            pb: list[tuple[float, float]] = []
            pa: list[tuple[float, float]] = []
            raw_spot_book: Any = None
            raw_perp_book: Any = None
            if fetch_l2 and (base in held_bases or spot_vol >= min(50_000.0, cfg.min_spot_vol_usd)):
                raw_spot_book = get_book(spot_pair)
                raw_perp_book = get_book(base)
                sb, sa = _split_raw_l2_book(raw_spot_book)
                pb, pa = _split_raw_l2_book(raw_perp_book)
                # Forward: short perp + buy spot -> short_hl=True. Reverse: long perp + sell spot -> short_hl=False.
                exec_basis, entry_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    pb, pa, sb, sa, short_hl=(not is_reverse), clip_usd=target_clip
                )
                book_mid_basis = cds.compute_book_mid_basis_bps(pb, pa, sb, sa, short_hl=(not is_reverse))

            # Effective round-trip hurdle (bps):
            # When exec_basis is observed, it ALREADY subtracts 1x entry_slip from mid basis, so add 1x eff_slip
            # for the exit leg and cap basis_credit at one_way_fee (<= 0 for proxy hedges).
            dir_mark_basis_bps = -mark_basis_bps if is_reverse else mark_basis_bps
            eff_exec_basis = (
                cds.credited_entry_basis_bps(exec_basis, dir_mark_basis_bps) if exec_basis is not None else None
            )
            eff_slip = float(entry_slip) if entry_slip is not None else 4.0
            if exec_basis is not None and eff_exec_basis is not None:
                basis_credit = min(max(float(eff_exec_basis), -50.0), one_way_fee)
                if is_proxy:
                    # Proxy hedge (e.g. XAUT0 spot vs PAXG perp): the cross-issuer basis is structural
                    # and does not converge, so a favorable entry basis is never credited to payback.
                    basis_credit = min(basis_credit, 0.0)
                net_hurdle_bps = max(rt_fee_bps + 1.0 * eff_slip - basis_credit, 1.0)
            else:
                basis_credit = 0.0
                net_hurdle_bps = max(rt_fee_bps + 2.0 * eff_slip, 1.0)
            hourly_bps = (dir_fund_apr / 100.0 / HOURS_PER_YEAR) * 1e4
            raw_payback_h = (net_hurdle_bps / hourly_bps) if hourly_bps > 1e-6 else None
            payback_h = round(raw_payback_h, 1) if raw_payback_h is not None else None

            # F11: Post-Only Maker (ALO) dual-leg passive quote
            alo_mode = "ALO" if cfg.use_alo_maker_execution else "TAKER"
            alo_cost_bps: float | None = None
            raw_alo_payback_h: float | None = None
            alo_payback_h: float | None = None
            alo_spot_px: float | None = None
            alo_perp_px: float | None = None
            alo_safe: bool | None = None
            alo_fb: bool | None = None
            alo_halt_reason: str | None = None
            if cfg.use_alo_maker_execution:
                alo_q = quote_alo(
                    base_symbol=base,
                    spot_pair=spot_pair,
                    direction=direction,
                    is_exit=False,
                    notional_usd=target_clip,
                    spot_mid_px=spot_mid,
                    perp_mark_px=perp_mark,
                    spot_book=raw_spot_book,
                    perp_book=raw_perp_book,
                    cfg=cfg,
                    now_ms=ts_ms,
                )
                alo_cost_bps = float(alo_q["effective_cost_bps"])
                alo_spot_px = float(alo_q["spot_limit_px"])
                alo_perp_px = float(alo_q["perp_limit_px"])
                alo_safe = bool(alo_q["post_only_safe"])
                alo_fb = bool(alo_q["used_l2_fallback"])
                alo_halt_reason = str(alo_q["halt_reason"]) if alo_q.get("halt_reason") is not None else None
                alo_hurdle_bps = max(2.0 * alo_cost_bps - min(max(basis_credit, 0.0), alo_cost_bps), 1.0)
                raw_alo_payback_h = (alo_hurdle_bps / hourly_bps) if hourly_bps > 1e-6 else None
                alo_payback_h = round(raw_alo_payback_h, 1) if raw_alo_payback_h is not None else None

            # F8: Expected Half-Life / Breakeven_Hours >= 2.5
            explicit_hl_f = _coerce_finite_float(m.get("expected_half_life_hours"))
            raw_expected_hl: float | None = explicit_hl_f if explicit_hl_f is not None and explicit_hl_f > 0.0 else None
            expected_hl: float | None = round(raw_expected_hl, 2) if raw_expected_hl is not None else None
            if raw_expected_hl is None:
                hist_rates: list[float] = []
                step_h = 1.0
                raw_m_hist = m.get("funding_history")
                if isinstance(raw_m_hist, (list, tuple)) and len(raw_m_hist) >= 12:
                    hist_rates = _coerce_rate_list(raw_m_hist)
                elif funding_history_map and base in funding_history_map:
                    mapped = funding_history_map[base]
                    if isinstance(mapped, list) and mapped and isinstance(mapped[0], dict):
                        ts_pairs: list[tuple[int, float]] = []
                        for item in mapped:
                            if not isinstance(item, dict) or "r" not in item:
                                continue
                            r_val = _coerce_finite_float(item.get("r"))
                            t_val = _coerce_finite_float(item.get("t"))
                            if r_val is not None:
                                ts_pairs.append((int(t_val or 0), r_val))
                        if len(ts_pairs) >= 12:
                            hist_rates = [r for _, r in ts_pairs]
                            dts = [
                                max(0.25, (ts_pairs[i + 1][0] - ts_pairs[i][0]) / 3_600_000.0)
                                for i in range(len(ts_pairs) - 1)
                                if ts_pairs[i + 1][0] > ts_pairs[i][0]
                            ]
                            if dts:
                                dts_sorted = sorted(dts)
                                step_h = dts_sorted[len(dts_sorted) // 2]
                    elif isinstance(mapped, (list, tuple)) and len(mapped) >= 12:
                        hist_rates = _coerce_rate_list(mapped)
                if (
                    not hist_rates
                    and http_client is not None
                    and cfg.enforce_half_life_gate
                    and (
                        dir_fund_apr >= cfg.entry_apr_pct
                        and spot_vol >= cfg.min_spot_vol_usd
                        and perp_vol >= cfg.min_perp_vol_usd
                    )
                ):
                    if base not in fh_cache:
                        fh_cache[base] = fetch_funding_history_rates(
                            http_client, base, ts_ms, info_url=info_url, lookback_hours=168
                        )
                    hist_rates = fh_cache.get(base) or []
                if len(hist_rates) >= 12:
                    est_hl = compute_funding_half_life_hours(
                        hist_rates,
                        step_hours=step_h,
                        directional_sign=(-1.0 if is_reverse else 1.0),
                    )
                    if est_hl is not None:
                        raw_expected_hl = float(est_hl)
                        expected_hl = est_hl

            breakeven_for_hl = (
                alo_payback_h if (cfg.use_alo_maker_execution and alo_payback_h is not None) else payback_h
            )
            raw_breakeven_for_hl = (
                raw_alo_payback_h if (cfg.use_alo_maker_execution and raw_alo_payback_h is not None) else raw_payback_h
            )
            raw_hl_ratio = (
                raw_expected_hl / raw_breakeven_for_hl
                if (raw_expected_hl is not None and raw_breakeven_for_hl is not None and raw_breakeven_for_hl > 0.0)
                else None
            )
            hl_ratio = (
                round(expected_hl / breakeven_for_hl, 2)
                if (expected_hl is not None and breakeven_for_hl is not None and breakeven_for_hl > 0.0)
                else None
            )

            reasons: list[str] = []
            est_rt_cost_scan_bps = (
                2.0 * alo_cost_bps
                if (cfg.use_alo_maker_execution and alo_cost_bps is not None)
                else (rt_fee_bps + 2.0 * eff_slip)
            )
            basis_fast_track_ok = (
                cfg.positive_basis_fast_track_cover_ratio > 0.0
                and not is_proxy
                and dir_fund_apr >= 0.0
                and eff_exec_basis is not None
                and math.isfinite(eff_exec_basis)
                and eff_exec_basis >= cfg.positive_basis_fast_track_cover_ratio * max(est_rt_cost_scan_bps, 1.0)
            )
            spot_rt_slip_bps = _compute_spot_leg_rt_slip_bps(sb, sa, target_clip) if fetch_l2 else None
            if non_finite_mark:
                reasons.append("non_finite_mark")
            if non_finite_funding:
                reasons.append("non_finite_funding")
            if spot_vol < cfg.min_spot_vol_usd:
                reasons.append(f"spot_vol<${cfg.min_spot_vol_usd / 1e3:.0f}k")
            if perp_vol < cfg.min_perp_vol_usd:
                reasons.append(f"perp_vol<${cfg.min_perp_vol_usd / 1e6:.1f}M")
            if only_iso and not cfg.allow_only_isolated:
                reasons.append("onlyIsolated")
            if is_proxy and not cfg.allow_proxy_hedges:
                reasons.append("proxy_disabled")
            if is_proxy and abs(mark_basis_bps) > cfg.max_proxy_basis_bps:
                reasons.append(f"proxy_basis>{cfg.max_proxy_basis_bps:.0f}bps")
            if dir_fund_apr < cfg.entry_apr_pct and not basis_fast_track_ok:
                reasons.append(f"apr<{cfg.entry_apr_pct:.1f}%")
            if borrow_reject_reason is not None:
                reasons.append(borrow_reject_reason)
            if fetch_l2:
                alo_maker_gate_active = bool(
                    cfg.use_maker_fees
                    and cfg.use_alo_maker_execution
                    and alo_safe is True
                    and alo_cost_bps is not None
                    and math.isfinite(alo_cost_bps)
                )
                if cfg.use_alo_maker_execution and alo_halt_reason in {"invalid_book", "crossed_book"}:
                    reasons.append(alo_halt_reason)
                elif alo_maker_gate_active:
                    # In passive ALO mode, gate on ALO effective cost + depth sanity rather than full-clip taker sweep cap.
                    max_alo_one_way_bps = max(8.0, 2.0 * float(cfg.max_l2_slip_bps))
                    max_alo_book_sanity_bps = max(20.0, 4.0 * float(cfg.max_l2_slip_bps))
                    if float(alo_cost_bps) > max_alo_one_way_bps:  # type: ignore[arg-type]
                        reasons.append(f"alo_cost>{max_alo_one_way_bps:.1f}bps")
                    elif entry_slip is None or (not math.isfinite(entry_slip)) or (not full_ok):
                        reasons.append("thin_l2_book")
                    elif entry_slip > max_alo_book_sanity_bps:
                        reasons.append(f"l2_slip>{max_alo_book_sanity_bps:.1f}bps")
                else:
                    if entry_slip is None or (not math.isfinite(entry_slip)) or not full_ok:
                        reasons.append("thin_l2_book")
                    elif entry_slip > cfg.max_l2_slip_bps:
                        reasons.append(f"l2_slip>{cfg.max_l2_slip_bps:.1f}bps")
                    if cfg.max_spot_leg_rt_slip_bps > 0.0 and (
                        spot_rt_slip_bps is None or spot_rt_slip_bps > cfg.max_spot_leg_rt_slip_bps
                    ):
                        reasons.append(f"spot_l2_rt_slip>{cfg.max_spot_leg_rt_slip_bps:.1f}bps")
                eff_min_exec_basis = float(cfg.min_exec_basis_bps)
                if cfg.enable_carry_amortized_basis_gate and dir_fund_apr > 0.0:
                    carry_24h_bps = (dir_fund_apr / 365.0) * 100.0
                    eff_check_pb_bg = (
                        raw_alo_payback_h
                        if (cfg.use_maker_fees and cfg.use_alo_maker_execution and raw_alo_payback_h is not None)
                        else raw_payback_h
                    )
                    if eff_check_pb_bg is not None and eff_check_pb_bg <= 0.75 * float(cfg.max_payback_hours):
                        eff_min_exec_basis = max(-22.0, eff_min_exec_basis - min(8.0, 0.5 * carry_24h_bps))
                if eff_exec_basis is not None and (
                    not math.isfinite(eff_exec_basis) or eff_exec_basis < eff_min_exec_basis
                ):
                    reasons.append(f"neg_basis<{eff_min_exec_basis:.0f}bps")
                if (
                    book_mid_basis is not None
                    and math.isfinite(book_mid_basis)
                    and abs(book_mid_basis - dir_mark_basis_bps) > cfg.max_book_mark_divergence_bps
                ):
                    reasons.append(f"book_mark_div>{cfg.max_book_mark_divergence_bps:.0f}bps")
            asset_tier = classify_asset_tier(base)
            max_lev_mkt = int(m.get("max_leverage", 10))
            eff_lev_opp = resolve_tier_perp_leverage(asset_tier, cfg, max_leverage=max_lev_mkt, base_symbol=base)
            opp_cap_eff = eff_lev_opp / (eff_lev_opp + 1.0)
            eff_fund_apr = dir_fund_apr - (cfg.proxy_apr_discount_pct if is_proxy else 0.0)
            net_dep_apr = round(max(0.0, eff_fund_apr) * opp_cap_eff, 2)

            eff_pb_check = (
                raw_alo_payback_h
                if (cfg.use_maker_fees and cfg.use_alo_maker_execution and raw_alo_payback_h is not None)
                else raw_payback_h
            )
            if not basis_fast_track_ok and (eff_pb_check is None or eff_pb_check > cfg.max_payback_hours):
                reasons.append(f"payback>{cfg.max_payback_hours:.0f}h")

            min_net_apr_floor = max(0.0, as_float(getattr(cfg, "min_net_apr_pct", 7.5), 7.5))
            baseline_floor_carry_ok = bool(
                eff_allow_baseline_carry
                and not is_reverse
                and not is_proxy
                and perp_oi >= 50_000_000.0
                and spot_vol >= 5_000_000.0
                and full_ok is True
                and fund_apr >= 10.0
                and net_dep_apr >= min_net_apr_floor
                and eff_pb_check is not None
                and math.isfinite(eff_pb_check)
                and eff_pb_check <= 120.0
                and raw_payback_h is not None
                and math.isfinite(raw_payback_h)
                and raw_payback_h <= 120.0
                and math.isfinite(mark_basis_bps)
                and mark_basis_bps >= 0.0
            )
            baseline_floor_carry_override = False
            if cfg.enforce_half_life_gate and not basis_fast_track_ok:
                if raw_expected_hl is None:
                    if cfg.strict_half_life_history_required:
                        if baseline_floor_carry_ok:
                            baseline_floor_carry_override = True
                        else:
                            reasons.append("half_life_missing")
                elif raw_hl_ratio is None or raw_hl_ratio < cfg.min_half_life_breakeven_ratio:
                    if baseline_floor_carry_ok:
                        baseline_floor_carry_override = True
                    else:
                        reasons.append(f"half_life_ratio<{cfg.min_half_life_breakeven_ratio:.1f}")

            opps.append(
                SpotPerpOpportunity(
                    base_symbol=base,
                    spot_pair=spot_pair,
                    spot_token=spot_tok,
                    quote_token=str(m.get("quote_token", "USDC")),
                    asset_tier=asset_tier,
                    is_proxy_hedge=is_proxy,
                    only_isolated=only_iso,
                    max_leverage=max_lev_mkt,
                    spot_mid_px=round(spot_mid, 6),
                    perp_mark_px=round(perp_mark, 6),
                    perp_oracle_px=round(perp_ora, 6),
                    mark_basis_bps=mark_basis_bps,
                    funding_rate_h=fund_h,
                    funding_apr_pct=fund_apr,
                    spot_day_vol_usd=round(spot_vol, 2),
                    perp_day_vol_usd=round(perp_vol, 2),
                    perp_oi_usd=round(perp_oi, 2),
                    entry_l2_slip_bps=entry_slip,
                    exec_basis_bps=exec_basis,
                    l2_full_fill_ok=full_ok,
                    one_way_fee_bps=round(one_way_fee, 2),
                    capital_efficiency_pct=round(opp_cap_eff * 100.0, 1),
                    net_deposit_apr_pct=net_dep_apr,
                    boros_fixed_apr_pct=boros_rates.get(base.upper()),
                    payback_hours=payback_h,
                    eligible=(len(reasons) == 0),
                    reject_reason=", ".join(reasons),
                    direction=direction,
                    borrow_apr_pct=borrow_apr,
                    expected_half_life_hours=expected_hl,
                    half_life_breakeven_ratio=hl_ratio,
                    execution_mode=alo_mode,
                    alo_effective_cost_bps=alo_cost_bps,
                    alo_payback_hours=alo_payback_h,
                    alo_spot_limit_px=alo_spot_px,
                    alo_perp_limit_px=alo_perp_px,
                    alo_post_only_safe=alo_safe,
                    alo_used_l2_fallback=alo_fb,
                    borrow_verified=borrow_verified,
                    borrow_venue=borrow_venue,
                    borrow_available_usd=borrow_available_usd,
                    borrow_rate_source=borrow_rate_source,
                    borrow_utilization_pct=borrow_utilization_pct,
                    baseline_floor_carry_override=baseline_floor_carry_override,
                )
            )

        opps.sort(
            key=lambda o: (
                not o.eligible,
                o.is_proxy_hedge,
                -o.net_deposit_apr_pct,
                -(o.exec_basis_bps if o.exec_basis_bps is not None else -999.0),
                -o.spot_day_vol_usd,
            )
        )
        return SpotPerpScanSnapshot(
            observed_at_ms=ts_ms,
            observed_at_utc=obs_utc,
            hlp_apr_pct=hlp_apr,
            hlp_tvl_usd=hlp_tvl,
            clip_usd=round(target_clip, 2),
            target_perp_leverage=lev,
            use_maker_fees=cfg.use_maker_fees,
            opportunities=opps,
        )
    finally:
        if own_client and http_client is not None:
            http_client.close()


# --------------------------------------------------------------------------- 4h Paper Ledger Engine
