"""One read-only passive Avellaneda-Stoikov MM paper queue tick (burst refresh or persistent WebSocket loop).

``run_mm_paper_tick`` is the former body of ``main()`` in ``scripts/analytics/run_hl_mm_paper_tick.py`` (moved
verbatim). The helpers it calls are looked up in this module, so tests stub them here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import os
from pathlib import Path
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client
import typer
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_onchain_event_alpha as onchain
from hl_quant.mm_paper_corrections import apply_mm_paper_corrections
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.execution.breaker_freshness import refresh_circuit_breaker
from hl_quant.execution.fund_halt import fund_entry_halt
from hl_quant.apps.mm_paper.idle import settle_held_inventory
from hl_quant.apps.mm_paper.refs import (
    CEX_REF_MAX_AGE_SEC,
    CEX_REF_REFRESH_SEC,
    HIP3_REF_MAX_AGE_SEC,
    HIP3_REF_REFRESH_SEC,
    POST_WARMUP_REF_BUDGET_SEC,
    _fetch_hip3_markets_safe,
    _merge_and_prune_ref_mids,
    fetch_cex_bbo_mids,
    fetch_hip3_lead_reference_mids,
    fetch_mm_funding_apr_by_coin,
    resolve_relevant_hip3_dexes,
)
from hl_quant.apps.mm_paper.universe import (
    _maybe_bootstrap_missing_or_stale_calibrations,
    _prioritize_calibrated_coins,
    load_liq_cascade_biases,
)
from hl_quant.apps.mm_paper.warmup import (
    warm_up_tkan_micro_burst,
)


# How often a running WebSocket loop re-reads the circuit breaker.
WS_BREAKER_POLL_SEC = 5.0


async def _run_ws_until_entry_halt(data_root: Path, **loop_kwargs: Any) -> dict[str, Any]:
    """The persistent WebSocket loop, stopped when the circuit breaker trips: the next run only unwinds."""
    stop = asyncio.Event()

    async def _watch() -> None:
        try:
            while not await asyncio.to_thread(fund_entry_halt, data_root, int(time.time() * 1000)):
                await asyncio.sleep(WS_BREAKER_POLL_SEC)
        finally:  # a breaker that cannot be read stops the loop too
            stop.set()

    watch = asyncio.create_task(_watch())
    try:
        return await mm.run_mm_paper_ws_loop(data_root, stop_event=stop, **loop_kwargs)
    finally:
        watch.cancel()


def _hip3_fee_maps(hip3_markets: Sequence[Any] | None) -> tuple[dict[str, bool], dict[str, float]]:
    """``({coin: growth_mode}, {coin: deployer_fee_scale})`` of the fetched HIP-3 markets."""
    named = [(str(getattr(m, "full_symbol", "")), m) for m in (hip3_markets or ()) if str(getattr(m, "full_symbol", ""))]
    return (
        {coin: bool(getattr(m, "growth_mode", False)) for coin, m in named},
        {coin: float(m.deployer_fee_scale) for coin, m in named if getattr(m, "deployer_fee_scale", None) is not None},
    )


def run_mm_paper_tick(
    *,
    data_root: Path,
    out_subdir: str,
    coins: str,
    hip3_growth_mode: bool,
    maker_fee_bps: float,
    hip3_growth_only: bool | None,
    min_book_spread_bps: float,
    exclude_compressed_majors: bool | None,
    max_calibration_age_hours: float,
    require_fresh_calibration: bool,
    max_quoting_half_spread_book_mult: float,
    max_quoting_half_spread_hard_cap_bps: float,
    refresh_cycles: int,
    refresh_interval_sec: float,
    persistent_ws: bool,
    ws_duration_sec: float,
    quote_refresh_ms: float,
    state_flush_sec: float,
    adverse_pause_cooldown_min: float,
    us_open_toxicity_mult: float | None,
    mm_v31_hip3_growth: bool,
    pause_on_us_open_equities: bool,
    pause_on_weekend_equities: bool,
    require_book_half_spread_ge_calibrated: bool,
    enable_btc_dvol_guard: bool,
    asset_vol_warn_sigma_1s_bps: float,
    asset_vol_halt_sigma_1s_bps: float,
    asia_toxicity_mult: float,
    weekend_spread_mult: float,
    max_quote_age_sec: float,
    bootstrap_missing_calibration: bool | None,
    gamma: float | None,
    fast_scratch_age_sec: float | None,
) -> None:
    if (data_root / "circuit_breaker.json").is_file():
        # This job runs without a Testnet account, where nothing else would keep an existing breaker evaluated.
        refresh_circuit_breaker(data_root)
    entry_halt = fund_entry_halt(data_root, int(time.time() * 1000))
    eff_bootstrap_cal = (
        bool(bootstrap_missing_calibration)
        if bootstrap_missing_calibration is not None
        else ("PYTEST_CURRENT_TEST" not in os.environ)
    )
    raw_coins = coins.strip()
    if not raw_coins:
        raise typer.BadParameter("coins must be non-empty")
    is_auto = raw_coins.upper() == "AUTO"
    eff_min_spread = max(0.0, float(min_book_spread_bps))
    eff_maker_fee = float(maker_fee_bps)
    eff_exclude_majors = is_auto if exclude_compressed_majors is None else bool(exclude_compressed_majors)
    eff_hip3_only = (
        bool(hip3_growth_mode and eff_maker_fee > 0.0)
        if hip3_growth_only is None
        else bool(hip3_growth_only)
    )
    eff_max_quote_age_sec = min(2.0, float(max_quote_age_sec)) if max_quote_age_sec > 0.0 else 0.0
    eff_refresh_ms = max(50.0, min(500.0, float(quote_refresh_ms)))
    if eff_max_quote_age_sec > 0.0:
        eff_refresh_ms = min(eff_refresh_ms, eff_max_quote_age_sec * 1000.0)
    eff_us_open_mult = (
        max(1.0, float(us_open_toxicity_mult))
        if us_open_toxicity_mult is not None
        else (1.8 if mm_v31_hip3_growth else 1.5)
    )
    extra_as_overrides: dict[str, Any] = {}
    if gamma is not None:
        extra_as_overrides["gamma"] = max(0.001, float(gamma))
    if fast_scratch_age_sec is not None:
        extra_as_overrides["fast_scratch_age_sec"] = max(1.0, float(fast_scratch_age_sec))
        extra_as_overrides["fast_scratch_skew_mult"] = 2.5
    common_param_kwargs: dict[str, Any] = {
        "maker_fee_bps": eff_maker_fee,
        "hip3_growth_mode": hip3_growth_mode,
        "hip3_growth_only": eff_hip3_only,
        "quote_refresh_ms": eff_refresh_ms,
        "min_book_spread_bps": eff_min_spread,
        "exclude_compressed_majors": eff_exclude_majors,
        "max_quoting_half_spread_bps": 8.0,
        "max_quoting_half_spread_book_mult": max(0.0, float(max_quoting_half_spread_book_mult)),
        "max_quoting_half_spread_hard_cap_bps": max(0.0, float(max_quoting_half_spread_hard_cap_bps)),
        "require_fresh_calibration": bool(require_fresh_calibration),
        "paper_adverse_pause_bps": -5.0,
        "paper_adverse_pause_cooldown_min": max(0.0, float(adverse_pause_cooldown_min)),
        "us_open_toxicity_mult": eff_us_open_mult,
        "pause_on_us_open_equities": bool(pause_on_us_open_equities),
        "pause_on_weekend_equities": bool(pause_on_weekend_equities),
        "lead_pull_bps": 1.0,
        "fee_scale_min_book_spread": True,
        "tighten_unloading_quote_on_inventory": True,
        "continuous_funding_skew_beta": 0.50,
        "require_book_half_spread_ge_calibrated": bool(require_book_half_spread_ge_calibrated),
        "asset_vol_warn_sigma_1s_bps": max(0.0, float(asset_vol_warn_sigma_1s_bps)),
        "asset_vol_halt_sigma_1s_bps": max(0.0, float(asset_vol_halt_sigma_1s_bps)),
        "asia_toxicity_mult": max(1.0, float(asia_toxicity_mult)),
        "weekend_spread_mult": max(1.0, float(weekend_spread_mult)),
        "max_quote_age_sec": eff_max_quote_age_sec,
        **extra_as_overrides,
    }
    params = (
        mm.ASParams.mm_v31_hip3_growth(**common_param_kwargs)
        if mm_v31_hip3_growth
        else mm.ASParams(**common_param_kwargs)
    )
    liq_biases = load_liq_cascade_biases(data_root)
    h2_wall_biases = onchain.load_h2_liq_wall_biases(data_root)
    for h2_coin, h2_bias in h2_wall_biases.items():
        prev_bias = liq_biases.get(h2_coin)
        if prev_bias is None or abs(h2_bias) > abs(prev_bias):
            liq_biases[h2_coin] = h2_bias
    h6_biases = onchain.load_h6_mark_oracle_biases(data_root)
    with make_client(timeout=httpx.Timeout(10.0, connect=5.0), retries=1) as client:
        hip3_markets: list[Any] | None = None
        hip3_snapshot_mono: float | None = None
        hip3_fetch_attempted = False
        if is_auto:
            hip3_snapshot_mono = time.monotonic()
            hip3_markets = _fetch_hip3_markets_safe(client)
            hip3_fetch_attempted = True
            shared_hip3_markets: Sequence[Any] = hip3_markets if hip3_markets is not None else ()
            cal_ic_map: dict[str, float] = {}
            cal_min_half_map: dict[str, float] = {}
            cal_sig1s_map: dict[str, float] = {}
            cal_fee_map: dict[str, float] = {
                str(getattr(m, "full_symbol", "")): float(getattr(m, "est_maker_fee_bps", mm.HIP3_GROWTH_MAKER_FEE_BPS))
                for m in shared_hip3_markets
                if str(getattr(m, "full_symbol", ""))
            }
            cal_p = data_root / "hl_mm_calibration" / "calibration.json"
            if cal_p.is_file():
                try:
                    c_doc = json.loads(cal_p.read_text(encoding="utf-8"))
                    if isinstance(c_doc, dict):
                        for ck, cv in c_doc.items():
                            if not isinstance(cv, dict):
                                continue
                            if cv.get("implied_min_half_spread_bps") is not None:
                                cal_min_half_map[str(ck)] = float(cv["implied_min_half_spread_bps"])
                            if cv.get("empirical_sigma_1s_bps") is not None:
                                cal_sig1s_map[str(ck)] = float(cv["empirical_sigma_1s_bps"])
                except Exception:
                    pass
            sum_p = data_root / out_subdir / "summary.json"
            if sum_p.is_file():
                try:
                    s_doc = json.loads(sum_p.read_text(encoding="utf-8"))
                    if isinstance(s_doc, dict) and isinstance(s_doc.get("summaries"), dict):
                        for sk, sv in s_doc["summaries"].items():
                            if isinstance(sv, dict):
                                raw_ic = sv["tkan_alpha_ic"] if sv.get("tkan_alpha_ic") is not None else sv.get("tkan_ic_5s")
                                if raw_ic is not None:
                                    cal_ic_map[str(sk)] = float(raw_ic)
                except Exception:
                    pass
            if hip3_growth_mode and eff_maker_fee > 0.0:
                coin_tuple = mm.discover_mm_target_coins(
                    client,
                    include_hip3_growth=True,
                    include_mid_liq_alts=False,
                    min_book_spread_bps=eff_min_spread,
                    hip3_min_book_spread_bps=eff_min_spread,
                    hip3_markets=shared_hip3_markets,
                    tkan_ic_by_coin=cal_ic_map or None,
                    as_min_half_spread_by_coin=cal_min_half_map or None,
                    sigma_1s_by_coin=cal_sig1s_map or None,
                    maker_fee_by_coin=cal_fee_map or None,
                    min_spread_to_vol_ratio=1.5 if cal_sig1s_map else None,
                    min_tkan_ic=-0.02 if cal_ic_map else None,
                )
            else:
                coin_tuple = mm.discover_mm_target_coins(
                    client,
                    min_book_spread_bps=eff_min_spread,
                    hip3_markets=shared_hip3_markets,
                    tkan_ic_by_coin=cal_ic_map or None,
                    as_min_half_spread_by_coin=cal_min_half_map or None,
                    sigma_1s_by_coin=cal_sig1s_map or None,
                    maker_fee_by_coin=cal_fee_map or None,
                    min_spread_to_vol_ratio=1.5 if cal_sig1s_map else None,
                    min_tkan_ic=-0.02 if cal_ic_map else None,
                )
            if eff_bootstrap_cal and coin_tuple:
                _maybe_bootstrap_missing_or_stale_calibrations(
                    data_root,
                    coin_tuple[:6],
                    max_calibration_age_hours=max_calibration_age_hours,
                    min_book_spread_bps=eff_min_spread,
                    hip3_growth_mode=bool(hip3_growth_mode),
                )
            coin_tuple = _prioritize_calibrated_coins(
                data_root,
                coin_tuple,
                hip3_growth_mode=bool(hip3_growth_mode and eff_maker_fee > 0.0),
                max_calibration_age_hours=max_calibration_age_hours,
                require_fresh_calibration=bool(require_fresh_calibration),
            )
        else:
            req_coins = tuple(c.strip() for c in raw_coins.split(",") if c.strip())
            if eff_bootstrap_cal and req_coins:
                _maybe_bootstrap_missing_or_stale_calibrations(
                    data_root,
                    req_coins,
                    max_calibration_age_hours=max_calibration_age_hours,
                    min_book_spread_bps=eff_min_spread,
                    hip3_growth_mode=bool(hip3_growth_mode),
                )
            if require_fresh_calibration and req_coins:
                uni_cli = mm.resolve_mm_universe(
                    data_root=data_root,
                    requested_coins=req_coins,
                    hip3_growth_mode=hip3_growth_mode,
                    hip3_growth_only=eff_hip3_only,
                    maker_fee_bps=eff_maker_fee,
                    require_fresh_calibration=True,
                    max_calibration_age_hours=max_calibration_age_hours,
                    persist=True,
                )
                coin_tuple = tuple(uni_cli["active_coins"])
            else:
                coin_tuple = req_coins
        if entry_halt:
            coin_tuple = ()  # a quote opens positions: pull them all and only unwind what is held
        if not coin_tuple:
            if not is_auto and not entry_halt:
                raise typer.BadParameter("coins must be non-empty")
            # Restate known phantom history even when no coin is quoted: the MM tick functions that
            # also call this are never reached on this path.
            apply_mm_paper_corrections(data_root / out_subdir)
            growth_map, fee_scale_map = _hip3_fee_maps(hip3_markets)
            sum_path = data_root / out_subdir / "summary.json"
            last_universe = dict_or_empty(read_json_safe(sum_path)).get("active_universe")
            settle_held_inventory(
                data_root,
                client,
                out_subdir=out_subdir,
                params=params,
                hip3_markets=hip3_markets,
                growth_mode_by_coin=growth_map or None,
                deployer_fee_scale_by_coin=fee_scale_map or None,
            )
            prev_eq = 10_000.0
            if sum_path.is_file():
                try:
                    prev_doc = json.loads(sum_path.read_text(encoding="utf-8"))
                    if isinstance(prev_doc, dict) and prev_doc.get("equity_usd") is not None:
                        prev_eq = float(prev_doc["equity_usd"])
                    if isinstance(prev_doc, dict):
                        # Idle on purpose (every market failed the quality gates, or the breaker): say so and refresh the
                        # artifact, otherwise freshness SLA reports a stalled MM. The next real tick rebuilds
                        # the payload from scratch, which drops these keys again.
                        idle_ms = int(time.time() * 1000)
                        prev_doc["idle_reason"] = f"circuit_breaker:{entry_halt}" if entry_halt else "no_eligible_coins"
                        if isinstance(last_universe, list):
                            # The unwinding tick was given no coins; the list names the last quoted ones.
                            prev_doc["active_universe"] = last_universe
                        prev_doc["idle_checked_at_ms"] = idle_ms
                        prev_doc["idle_checked_at_utc"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(idle_ms / 1000))
                        write_json_atomic(sum_path, prev_doc)
                except Exception:
                    pass
            status = "circuit_breaker" if entry_halt else "no_eligible_coins"
            typer.echo(json.dumps({"equity_usd": prev_eq, "coins": 0, "status": status}))
            return
        has_hip3_coins = any(":" in c for c in coin_tuple)
        if has_hip3_coins and not hip3_fetch_attempted:
            hip3_snapshot_mono = time.monotonic()
            hip3_markets = _fetch_hip3_markets_safe(client)
            hip3_fetch_attempted = True
        shared_hip3_for_helpers: Sequence[Any] | None = (
            (hip3_markets if hip3_markets is not None else ())
            if hip3_fetch_attempted
            else None
        )
        relevant_hip3_dexes = resolve_relevant_hip3_dexes(coin_tuple, hip3_markets)
        coin_hip3_dexes = tuple(
            sorted({c.split(":", 1)[0].strip() for c in coin_tuple if ":" in c and c.split(":", 1)[0].strip()})
        )
        cex_mids = fetch_cex_bbo_mids(client, coins=coin_tuple)
        cex_fetch_mono = time.monotonic()
        cex_mid_ts = {c: cex_fetch_mono for c in cex_mids}
        hip3_mids = fetch_hip3_lead_reference_mids(
            client,
            coins=coin_tuple,
            hip3_markets=shared_hip3_for_helpers,
        )
        # Preserve actual acquisition time of the pre-discovery HIP-3 snapshot so L2 probing
        # never masks an aged reference behind a freshly stamped post-discovery timestamp.
        hip3_fetch_mono = hip3_snapshot_mono if hip3_snapshot_mono is not None else time.monotonic()
        hip3_mid_ts = {c: hip3_fetch_mono for c in hip3_mids}
        merged_lead_mids = {**hip3_mids, **cex_mids}
        funding_aprs = fetch_mm_funding_apr_by_coin(
            client,
            coins=coin_tuple,
            hip3_markets=shared_hip3_for_helpers,
        )
        btc_dvol, btc_dvol_24h_ratio = (
            mm.fetch_deribit_btc_dvol(client) if enable_btc_dvol_guard else (None, None)
        )
        live_growth_mode_map, live_fee_scale_map = _hip3_fee_maps(hip3_markets)
        if persistent_ws:
            guard = mm.CrossVenueLeadLagGuard(pull_threshold_bps=params.lead_pull_bps)
            now_ms = int(time.time() * 1000)
            for ref_c, ref_px in merged_lead_mids.items():
                guard.update_reference(ref_c, now_ms, ref_px)

            def _refresh_lead_mids() -> dict[str, float]:
                with make_client(timeout=3.0, retries=0) as ref_client:
                    c_m = fetch_cex_bbo_mids(ref_client, coins=coin_tuple)
                    h_m = fetch_hip3_lead_reference_mids(
                        ref_client,
                        coins=coin_tuple,
                        dex_names=relevant_hip3_dexes,
                    )
                    return {**h_m, **c_m}

            def _refresh_funding_aprs() -> dict[str, float]:
                with make_client(timeout=5.0, retries=0) as fund_client:
                    return fetch_mm_funding_apr_by_coin(
                        fund_client,
                        coins=coin_tuple,
                        dex_names=coin_hip3_dexes or None,
                    )

            def _refresh_btc_dvol() -> tuple[float | None, float | None]:
                with make_client(timeout=3.0, retries=0) as dvol_client:
                    return mm.fetch_deribit_btc_dvol(dvol_client)

            res = asyncio.run(
                _run_ws_until_entry_halt(
                    data_root,
                    coins=coin_tuple,
                    params=params,
                    out_subdir=out_subdir,
                    duration_sec=ws_duration_sec,
                    quote_refresh_ms=eff_refresh_ms,
                    state_flush_sec=state_flush_sec,
                    cex_mids=merged_lead_mids or None,
                    cex_mids_observed_ms=now_ms,
                    cex_mids_refresher=_refresh_lead_mids,
                    lead_lag_guard=guard,
                    liq_cascade_biases=liq_biases or None,
                    h6_stress_biases=h6_biases or None,
                    funding_apr_by_coin=funding_aprs or None,
                    funding_apr_refresher=_refresh_funding_aprs,
                    max_calibration_age_hours=max_calibration_age_hours,
                    growth_mode_by_coin=live_growth_mode_map or None,
                    deployer_fee_scale_by_coin=live_fee_scale_map or None,
                    btc_dvol=btc_dvol,
                    btc_dvol_24h_ratio=btc_dvol_24h_ratio,
                    btc_dvol_refresher=(_refresh_btc_dvol if enable_btc_dvol_guard else None),
                )
            )
        else:
            warmed = warm_up_tkan_micro_burst(
                data_root,
                client,
                coins=coin_tuple,
                out_subdir=out_subdir,
            )
            cycles = max(1, int(refresh_cycles))
            interval_s = max(0.05, float(refresh_interval_sec))
            burst_refresh_ms = min(500.0, max(50.0, interval_s * 1000.0))
            if warmed > 0:
                # Bound post-warmup refresh strictly below OnlineTKANEngine.max_horizon_ms (20s)
                # so slow reference endpoints never expire the freshly primed T-KAN lag buffer.
                post_deadline = time.monotonic() + POST_WARMUP_REF_BUDGET_SEC
                with make_client(timeout=httpx.Timeout(2.5, connect=1.5), retries=0) as post_ref_client:
                    new_cex = (
                        fetch_cex_bbo_mids(post_ref_client, coins=coin_tuple, deadline_mono=post_deadline)
                        if time.monotonic() < post_deadline
                        else {}
                    )
                    cex_mids, cex_mid_ts = _merge_and_prune_ref_mids(
                        cex_mids,
                        cex_mid_ts,
                        new_cex,
                        now_mono=time.monotonic(),
                        max_age_s=CEX_REF_MAX_AGE_SEC,
                    )
                    new_hip3 = (
                        fetch_hip3_lead_reference_mids(
                            post_ref_client,
                            coins=coin_tuple,
                            dex_names=relevant_hip3_dexes,
                            deadline_mono=post_deadline,
                        )
                        if time.monotonic() < post_deadline
                        else {}
                    )
                    hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                        hip3_mids,
                        hip3_mid_ts,
                        new_hip3,
                        now_mono=time.monotonic(),
                        max_age_s=HIP3_REF_MAX_AGE_SEC,
                    )
                last_cex_ref_mono = time.monotonic()
                last_hip3_ref_mono = last_cex_ref_mono
            else:
                last_cex_ref_mono = cex_fetch_mono
                last_hip3_ref_mono = hip3_fetch_mono
                if has_hip3_coins and (time.monotonic() - last_hip3_ref_mono) >= HIP3_REF_REFRESH_SEC:
                    new_hip3 = fetch_hip3_lead_reference_mids(
                        client,
                        coins=coin_tuple,
                        dex_names=relevant_hip3_dexes,
                    )
                    last_hip3_ref_mono = time.monotonic()
                    hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                        hip3_mids,
                        hip3_mid_ts,
                        new_hip3,
                        now_mono=last_hip3_ref_mono,
                        max_age_s=HIP3_REF_MAX_AGE_SEC,
                    )
            res = {}
            for cycle_idx in range(cycles):
                if cycle_idx > 0:
                    time.sleep(interval_s)
                    now_mono = time.monotonic()
                    if now_mono - last_cex_ref_mono >= CEX_REF_REFRESH_SEC:
                        new_cex = fetch_cex_bbo_mids(client, coins=coin_tuple)
                        last_cex_ref_mono = time.monotonic()
                        cex_mids, cex_mid_ts = _merge_and_prune_ref_mids(
                            cex_mids,
                            cex_mid_ts,
                            new_cex,
                            now_mono=last_cex_ref_mono,
                            max_age_s=CEX_REF_MAX_AGE_SEC,
                        )
                    if now_mono - last_hip3_ref_mono >= HIP3_REF_REFRESH_SEC:
                        new_hip3 = fetch_hip3_lead_reference_mids(
                            client,
                            coins=coin_tuple,
                            dex_names=relevant_hip3_dexes,
                        )
                        last_hip3_ref_mono = time.monotonic()
                        hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                            hip3_mids,
                            hip3_mid_ts,
                            new_hip3,
                            now_mono=last_hip3_ref_mono,
                            max_age_s=HIP3_REF_MAX_AGE_SEC,
                        )
                tick_now_mono = time.monotonic()
                cex_mids, cex_mid_ts = _merge_and_prune_ref_mids(
                    cex_mids,
                    cex_mid_ts,
                    None,
                    now_mono=tick_now_mono,
                    max_age_s=CEX_REF_MAX_AGE_SEC,
                )
                hip3_mids, hip3_mid_ts = _merge_and_prune_ref_mids(
                    hip3_mids,
                    hip3_mid_ts,
                    None,
                    now_mono=tick_now_mono,
                    max_age_s=HIP3_REF_MAX_AGE_SEC,
                )
                merged_lead_mids = {**hip3_mids, **cex_mids}
                res = mm.run_mm_paper_queue_tick(
                    data_root,
                    client=client,
                    coins=coin_tuple,
                    out_subdir=out_subdir,
                    params=params,
                    cex_mids=merged_lead_mids or None,
                    liq_cascade_biases=liq_biases or None,
                    funding_apr_by_coin=funding_aprs or None,
                    max_calibration_age_hours=max_calibration_age_hours,
                    quote_refresh_ms=burst_refresh_ms,
                    growth_mode_by_coin=live_growth_mode_map or None,
                    deployer_fee_scale_by_coin=live_fee_scale_map or None,
                    h6_stress_biases=h6_biases or None,
                    btc_dvol=btc_dvol,
                    btc_dvol_24h_ratio=btc_dvol_24h_ratio,
                )
    typer.echo(json.dumps({"equity_usd": res.get("equity_usd"), "coins": len(res.get("summaries") or {})}))
