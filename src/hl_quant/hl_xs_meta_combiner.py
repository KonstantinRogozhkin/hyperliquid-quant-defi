"""Synchronous 5-Sleeve Cross-Sectional Meta-Combiner with Pre-Trade Internal Netting.

Runs a single shared HyperCore market fetch (`fetch_xsec_live_inputs`), plans target intents
across all 5 orthogonal XS sleeves (`xsec_alpha_paper`, `xs_funding_shock_paper`,
`xs_session_vol_paper`, `xs_clv_pressure_paper`, `xs_funding_vr_paper`) at the exact same
timestamp, crosses opposite-side deltas internally at 0 bps mid-price via
:func:`hl_quant.hl_portfolio_netting.execute_pretrade_netted_batch`, allocates external ALO
fees/slippage pro-rata strictly to the net external delta, commits all 5 per-sleeve ledgers,
and persists combined batch netting telemetry to ``data/paper/hl_xs_meta_combiner/state.json``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant.apps.xsec.market import StopFunding, funding_fetch_requirements
from hl_quant.storage.paper_ledger import paper_ledger_lock, read_paper_state
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_promoted_alpha_pool_paper as papp
from hl_quant import hl_xs_clv_pressure_paper as xclv
from hl_quant import hl_xs_funding_shock_paper as xsfs
from hl_quant import hl_xs_funding_vr_paper as xfvr
from hl_quant import hl_xs_session_vol_paper as xssv
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.hl_diagnostics_doctor import current_build_sha
from hl_quant.instrument_registry import FactorStore
from hl_quant.order_ledger import OrderEventType, OrderLedger, default_order_ledger_path, generate_cloid
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import opt_finite_float

STRATEGY_ID = "xs_meta_combiner"

XS_SLEEVE_SPECS: tuple[tuple[str, str, Callable[[], xsec.XSecAlphaConfig]], ...] = (
    ("xsec_alpha_paper", "hl_xsec_alpha_paper", xsec.default_rl_alpha_ensemble_config),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper", xsfs.default_xs_funding_shock_config),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper", xssv.default_xs_session_vol_config),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper", xclv.default_xs_clv_pressure_config),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper", xfvr.default_xs_funding_vr_config),
)

PROMOTED_POOL_SLEEVE_SPEC: tuple[str, str, Callable[[], xsec.XSecAlphaConfig]] = (
    "promoted_alpha_pool_paper",
    "hl_promoted_alpha_pool_paper",
    papp.default_promoted_alpha_pool_config,
)

ACTIVE_FUNDING_CORE_SLEEVES: frozenset[str] = frozenset({"xs_funding_shock_paper", "xs_funding_vr_paper"})


# Standalone shadow books that test a slower rebalance of the funding core against its own baseline.
# Neither is netted with the live sleeves nor visible to Autopilot; both share the live tick's data.
REBALANCE_SHADOW_PREFIX = "xs_rebalance_shadow"
REBALANCE_SHADOW_HOURS = 4.0
REBALANCE_SHADOW_DEADBAND_MULT = 2.0


def rebalance_shadow_configs(cfg: xsec.XSecAlphaConfig) -> dict[str, xsec.XSecAlphaConfig]:
    """``baseline``: the live config run standalone. ``slow4h``: rebalance every 4h with twice the
    deadband. The EMA only steps on a rebalance, so its alpha is compounded over the longer interval
    to keep the same smoothing time constant: the variant trades less, not on a slower signal."""
    steps = REBALANCE_SHADOW_HOURS / max(float(cfg.rebalance_interval_hours), 1e-9)
    alpha = 1.0 - (1.0 - min(1.0, max(0.0, float(cfg.weight_ema_alpha)))) ** steps
    return {
        "baseline": cfg,
        "slow4h": replace(
            cfg,
            rebalance_interval_hours=REBALANCE_SHADOW_HOURS,
            weight_ema_alpha=round(alpha, 6),
            rebalance_deadband_frac=float(cfg.rebalance_deadband_frac) * REBALANCE_SHADOW_DEADBAND_MULT,
        ),
    }


def rebalance_shadow_dir(data_root: Path, sleeve_id: str, variant: str) -> Path:
    # A sibling of the live sleeve folders: the idle-cash accrual reads the reserve rate from the parent.
    return data_root / f"{REBALANCE_SHADOW_PREFIX}__{sleeve_id}__{variant}"


def _run_rebalance_shadows(
    client: httpx.Client | None,
    *,
    data_root: Path,
    cfgs: dict[str, xsec.XSecAlphaConfig],
    ts_ms: int,
    ctxs: dict[str, dict[str, Any]],
    candles: dict[str, list[dict[str, Any]]],
    fund_hist: dict[str, list[dict[str, Any]]],
    dvol_snap: dict[str, Any] | tuple[float | None, float | None] | None,
    betas_by_lb: dict[int, dict[str, float]],
    exit_only: bool,
    info_url: str,
) -> dict[str, Any]:
    """Advance every shadow book on the live tick's inputs. A failure never touches the live sleeves."""
    out: dict[str, Any] = {}
    for sid in sorted(ACTIVE_FUNDING_CORE_SLEEVES & cfgs.keys()):
        for variant, v_cfg in rebalance_shadow_configs(cfgs[sid]).items():
            key = f"{sid}__{variant}"
            try:
                res = xsec.run_xsec_alpha_paper_tick(
                    client,
                    state_dir=rebalance_shadow_dir(data_root, sid, variant),
                    cfg=v_cfg,
                    now_ms=ts_ms,
                    live_ctxs=ctxs,
                    candles_by_coin=candles,
                    funding_by_coin=fund_hist,
                    btc_dvol_snap=dvol_snap,
                    exit_only=exit_only,
                    info_url=info_url,
                    precomputed_betas=betas_by_lb.get(int(v_cfg.beta_lookback_hours)),
                )
            except Exception as exc:  # research books must never fail the live batch
                out[key] = {"error": type(exc).__name__}
                continue
            st = res.get("state") or {}
            out[key] = {
                "equity_usd": round(_f(st.get("equity_usd")), 2),
                "cum_costs_usd": round(_f(st.get("cum_costs_usd")), 4),
                "rebalance_count": int(_f(st.get("rebalance_count"))),
                "open_positions": len(st.get("positions") or {}),
            }
    return out


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _resolve_active_sleeve_specs(
    *,
    include_promoted_pool: bool = False,
) -> tuple[tuple[str, str, Callable[[], xsec.XSecAlphaConfig]], ...]:
    if include_promoted_pool:
        return (*XS_SLEEVE_SPECS, PROMOTED_POOL_SLEEVE_SPEC)
    return XS_SLEEVE_SPECS


def _build_sleeve_configs(
    sleeve_configs: dict[str, xsec.XSecAlphaConfig] | None,
    *,
    specs: tuple[tuple[str, str, Callable[[], xsec.XSecAlphaConfig]], ...] = XS_SLEEVE_SPECS,
    realistic_alo_fill: bool = False,
) -> dict[str, xsec.XSecAlphaConfig]:
    out: dict[str, xsec.XSecAlphaConfig] = {}
    overrides = sleeve_configs or {}
    for sid, _folder, factory in specs:
        cfg = overrides[sid] if sid in overrides else factory()
        if cfg.strategy_id != sid:
            cfg = replace(cfg, strategy_id=sid)
        if realistic_alo_fill and sid not in overrides and not cfg.enable_realistic_alo_fill_model:
            cfg = replace(cfg, enable_realistic_alo_fill_model=True)
        out[sid] = cfg
    return out


def _shared_funding_requirements(
    data_root: Path,
    specs: tuple[tuple[str, str, Callable[[], xsec.XSecAlphaConfig]], ...],
    configs: dict[str, xsec.XSecAlphaConfig],
    stop_funding: StopFunding,
) -> tuple[list[str], dict[str, int]]:
    """Combine open instruments and the earliest missing settlement across all ledgers."""
    coins: set[str] = set()
    retries: dict[str, int] = {}
    for sid, folder, _factory in specs:
        directory = data_root / folder
        with paper_ledger_lock(directory, legacy_lock=True):
            state = read_paper_state(directory / "state.json", strict=True) or {}
            required, pending = funding_fetch_requirements(state, directory, configs[sid], stop_funding=stop_funding)
        coins.update(required)
        for coin, start in pending.items():
            retries[coin] = min(retries.get(coin, start), start)
    return sorted(coins), retries


def _compute_shared_fetch_cfg(cfgs: dict[str, xsec.XSecAlphaConfig]) -> tuple[xsec.XSecAlphaConfig, int]:
    """Build union universe config & max lookback hours across all 5 XS sleeves."""
    vals = list(cfgs.values())
    first = vals[0]
    union_cfg = replace(
        first,
        min_oi_usd=min(c.min_oi_usd for c in vals),
        min_day_vol_usd=min(c.min_day_vol_usd for c in vals),
        max_impact_spread_bps=max(c.max_impact_spread_bps for c in vals),
    )
    req_lookback_h = 192
    for c in vals:
        req_lookback_h = max(
            req_lookback_h,
            int(c.beta_lookback_hours) + 12,
            int(c.vol_lookback_hours) + 12,
            int(c.signal_lookback_hours) + 12,
        )
        if c.us_session_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(c.us_session_lookback_hours) + 48)
        if c.clv_pressure_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(c.clv_lookback_hours) + 48)
        if c.var_ratio_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(c.var_ratio_lookback_hours) + 48)
        if c.nfrc_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(c.nfrc_lookback_hours) + 48)
        if c.use_rl_alpha_ensemble or c.use_promoted_alpha_pool:
            req_lookback_h = max(req_lookback_h, int(c.rl_ensemble_lookback_hours) + 24)
    return union_cfg, req_lookback_h


def _allocate_netted_costs(
    intents: list[pn.SleeveOrderIntent],
    batch_res: dict[str, Any],
    *,
    ctxs: dict[str, dict[str, Any]],
    cfgs: dict[str, xsec.XSecAlphaConfig],
) -> tuple[dict[str, dict[str, dict[str, float]]], float, float]:
    """Compute pro-rata external ALO fee & slippage overrides per ``(sleeve_id, coin)``."""
    # Map (sleeve_id, coin) -> signed delta
    intent_deltas: dict[tuple[str, str], float] = {}
    for it in intents:
        key = (str(it.sleeve_id), str(it.coin))
        intent_deltas[key] = intent_deltas.get(key, 0.0) + _f(it.delta_usd)

    naive_cost_usd = 0.0
    for (sid, coin), d_usd in intent_deltas.items():
        cfg_s = cfgs[sid]
        c_ctx = ctxs.get(coin) or {}
        imp_opt = opt_finite_float(c_ctx.get("impact_spread_bps"))
        imp_bps = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else cfg_s.max_impact_spread_bps
        _, _, one_way_bps = xsec._compute_one_way_cost_bps(cfg_s, imp_bps)
        naive_cost_usd += abs(d_usd) * (one_way_bps * 1e-4)

    fee_overrides: dict[str, dict[str, dict[str, float]]] = {}
    actual_ext_cost_usd = 0.0
    default_cfg = cfgs["xsec_alpha_paper"]

    for alloc in batch_res.get("allocations") or []:
        coin = str(alloc.get("coin") or "")
        ext_net = _f(alloc.get("external_net_delta_usd"), 0.0)
        ext_abs = abs(ext_net)
        gross_buy = _f(alloc.get("gross_buy_usd"), 0.0)
        gross_sell = _f(alloc.get("gross_sell_usd"), 0.0)
        dom_total = gross_buy if ext_net > 0.0 else gross_sell
        per_sleeve = alloc.get("per_sleeve_fills") or {}

        c_ctx = ctxs.get(coin) or {}
        imp_opt = opt_finite_float(c_ctx.get("impact_spread_bps"))
        ref_cfg = default_cfg
        for sid in per_sleeve:
            if sid in cfgs:
                ref_cfg = cfgs[sid]
                break
        imp_bps = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else ref_cfg.max_impact_spread_bps

        for sid, fill_info in per_sleeve.items():
            d_usd = _f(fill_info.get("filled_usd"), 0.0)
            cfg_s = cfgs.get(sid, ref_cfg)
            imp_bps_s = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else cfg_s.max_impact_spread_bps
            fee_bps_s, slip_bps_s, _ = xsec._compute_one_way_cost_bps(cfg_s, imp_bps_s)
            is_dominant = (ext_net > 0.0 and d_usd > 0.0) or (ext_net < 0.0 and d_usd < 0.0)
            if is_dominant and ext_abs > 1e-9 and dom_total > 1e-9:
                share = abs(d_usd) / dom_total
                alloc_fee = ext_abs * (fee_bps_s * 1e-4) * share
                alloc_slip = ext_abs * (slip_bps_s * 1e-4) * share
                eff_slip_bps = slip_bps_s * (ext_abs / dom_total)
            else:
                alloc_fee = 0.0
                alloc_slip = 0.0
                eff_slip_bps = 0.0
            alloc_cost = alloc_fee + alloc_slip
            actual_ext_cost_usd += alloc_cost
            fee_overrides.setdefault(sid, {})[coin] = {
                "fee_usd": round(alloc_fee, 6),
                "slippage_usd": round(alloc_slip, 6),
                "cost_usd": round(alloc_cost, 6),
                "slippage_bps": round(eff_slip_bps, 4),
            }

    return fee_overrides, round(naive_cost_usd, 4), round(actual_ext_cost_usd, 4)


def _record_netted_batch_to_order_ledger(
    data_root: Path,
    *,
    ts_ms: int,
    batch_id: str,
    allocations: list[dict[str, Any]],
    mid_prices: dict[str, float],
) -> int:
    """Persist aggregated external net XS order vector into append-only ``OrderLedger``."""
    recorded = 0
    if not allocations:
        return 0
    try:
        ledger_path = default_order_ledger_path(data_root)
        with OrderLedger(ledger_path) as ledger:
            for idx, alloc in enumerate(allocations):
                coin = str(alloc.get("coin") or "").strip()
                ext_net = _f(alloc.get("external_net_delta_usd"), 0.0)
                px = _f(mid_prices.get(coin), 0.0)
                if not coin or abs(ext_net) <= 1e-6 or px <= 0.0:
                    continue
                side = "buy" if ext_net > 0.0 else "sell"
                sz = round(abs(ext_net) / px, 8)
                if sz <= 0.0:
                    continue
                fee_usd = max(0.0, _f(alloc.get("external_fee_usd"), 0.0))
                cloid = generate_cloid(
                    namespace="paper_xs_netted",
                    strategy_id=STRATEGY_ID,
                    coin=coin,
                    side=side,
                    cycle_id=batch_id,
                    leg_index=idx,
                )
                ledger.append_event(
                    OrderEventType.ORDER_SUBMITTED,
                    cloid=cloid,
                    venue="paper_xs_netted",
                    strategy_id=STRATEGY_ID,
                    coin=coin,
                    side=side,
                    tif="Alo",
                    limit_px=px,
                    order_sz=sz,
                    dedup_key=f"xs_meta_sub:{batch_id}:{coin}",
                    payload={"batch_id": batch_id, "external_net_delta_usd": round(ext_net, 4)},
                    ts_ms=ts_ms,
                )
                ledger.record_fill(
                    cloid=cloid,
                    venue="paper_xs_netted",
                    strategy_id=STRATEGY_ID,
                    coin=coin,
                    side=side,
                    fill_sz=sz,
                    fill_px=px,
                    fee_usd=fee_usd,
                    tid=f"xs_meta:{batch_id}:{coin}",
                    is_complete=True,
                    ts_ms=ts_ms,
                )
                recorded += 1
    except Exception:
        return recorded
    return recorded


def run_xs_meta_combiner_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    now_ms: int | None = None,
    sleeve_configs: dict[str, xsec.XSecAlphaConfig] | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    btc_dvol_snap: dict[str, Any] | None = None,
    force_rebalance: bool = False,
    exit_only: bool = False,
    include_promoted_pool: bool = False,
    realistic_alo_fill: bool = False,
    record_order_ledger: bool = True,
    rebalance_shadows: bool = False,
    info_url: str = xsec.HL_INFO_URL,
) -> dict[str, Any]:
    """Run one synchronous XS Meta-Combiner tick with 0 bps internal pre-trade crossing."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    data_root.mkdir(parents=True, exist_ok=True)
    active_specs = _resolve_active_sleeve_specs(include_promoted_pool=include_promoted_pool)
    cfgs = _build_sleeve_configs(sleeve_configs, specs=active_specs, realistic_alo_fill=realistic_alo_fill)

    # 1. Single shared HyperCore market fetch
    stop_funding = StopFunding(ts_ms)
    if live_ctxs is None or candles_by_coin is None or funding_by_coin is None:
        union_cfg, req_lookback_h = _compute_shared_fetch_cfg(cfgs)
        extra_coins, retries = _shared_funding_requirements(data_root, active_specs, cfgs, stop_funding)
        f_cache_dir = data_root / "xsec_funding_cache"
        c_cache_dir = data_root / "xsec_candle_cache"
        f_ctxs, f_candles, f_fund = xsec.fetch_xsec_live_inputs(
            client,
            now_ms=ts_ms,
            cfg=union_cfg,
            info_url=info_url,
            lookback_hours=req_lookback_h,
            extra_coins=extra_coins,
            funding_retry_ms=retries,
            stop_funding=stop_funding,
            funding_cache_dir=f_cache_dir,
            candle_cache_dir=c_cache_dir,
        )
        ctxs = live_ctxs if live_ctxs is not None else f_ctxs
        candles = candles_by_coin if candles_by_coin is not None else f_candles
        fund_hist = funding_by_coin if funding_by_coin is not None else f_fund
    else:
        ctxs = live_ctxs
        candles = candles_by_coin
        fund_hist = funding_by_coin or {}

    dvol_snap = btc_dvol_snap
    if dvol_snap is None and any(c.enable_dvol_spike_guard for c in cfgs.values()) and (client is not None or live_ctxs is None):
        try:
            from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

            if client is not None:
                dvol_snap = fetch_deribit_btc_dvol(client, now_ms=ts_ms)
            else:
                with make_client(timeout=5.0, retries=1) as dvol_client:
                    dvol_snap = fetch_deribit_btc_dvol(dvol_client, now_ms=ts_ms)
        except Exception:
            dvol_snap = {"ok": False}

    # 1b. Compute shared causal rolling BTC betas once per tick via FactorStore
    factor_store = FactorStore()
    if ctxs:
        factor_store.ingest_ctxs(ctxs, now_ms=ts_ms)
    beta_coins = sorted(set(ctxs.keys()) | set(candles.keys()))
    primary_beta_lb = int(cfgs["xsec_alpha_paper"].beta_lookback_hours)
    shared_betas = factor_store.refresh_btc_betas(
        candles,
        beta_coins,
        now_ms=ts_ms,
        beta_lookback_hours=primary_beta_lb,
    )
    betas_by_lb: dict[int, dict[str, float]] = {primary_beta_lb: shared_betas}

    # 2-5. Serialize across meta-combiner + all 5 XS sleeves in fixed canonical order
    plans: dict[str, dict[str, Any]] = {}
    all_intents: list[pn.SleeveOrderIntent] = []
    sleeve_results: dict[str, dict[str, Any]] = {}
    committed_states: dict[str, dict[str, Any]] = {}
    meta_state_path = data_root / "hl_xs_meta_combiner" / "state.json"

    with ExitStack() as lock_stack:
        lock_stack.enter_context(paper_ledger_lock(meta_state_path.parent, legacy_lock=True))
        for _sid, folder, _factory in active_specs:
            lock_stack.enter_context(paper_ledger_lock(data_root / folder, legacy_lock=True))

        # 2. Plan target intents for all active XS sleeves synchronously at ts_ms
        for sid, folder, _factory in active_specs:
            lb_s = int(cfgs[sid].beta_lookback_hours)
            if lb_s not in betas_by_lb:
                betas_by_lb[lb_s] = factor_store.refresh_btc_betas(
                    candles,
                    beta_coins,
                    now_ms=ts_ms,
                    beta_lookback_hours=lb_s,
                )
            plan = xsec.plan_xsec_alpha_tick_intents(
                client,
                state_dir=data_root / folder,
                cfg=cfgs[sid],
                now_ms=ts_ms,
                live_ctxs=ctxs,
                candles_by_coin=candles,
                funding_by_coin=fund_hist,
                btc_dvol_snap=dvol_snap,
                force_rebalance=force_rebalance,
                exit_only=exit_only,
                info_url=info_url,
                precomputed_betas=betas_by_lb[lb_s],
                stop_funding=stop_funding,
            )
            plans[sid] = plan
            if not plan.get("skipped"):
                all_intents.extend(plan.get("intents") or [])

        # 3. Internal crossing at 0 bps mid-price + pro-rata external ALO cost allocation
        mid_prices = {
            coin: _f(ctx.get("mark_px"), 0.0)
            for coin, ctx in ctxs.items()
            if isinstance(ctx, dict) and _f(ctx.get("mark_px"), 0.0) > 0.0
        }
        avg_ext_fee_bps = (
            sum(float(cfgs[it.sleeve_id].base_fee_bps) * abs(_f(it.delta_usd)) for it in all_intents if it.sleeve_id in cfgs)
            / max(sum(abs(_f(it.delta_usd)) for it in all_intents), 1e-9)
            if all_intents
            else float(cfgs["xsec_alpha_paper"].base_fee_bps)
        )
        batch_res = pn.execute_pretrade_netted_batch(
            all_intents,
            mid_prices=mid_prices,
            external_fee_bps=avg_ext_fee_bps,
            batch_id=f"xs_meta:{ts_ms}",
        )
        fee_overrides, naive_cost_usd, external_cost_usd = _allocate_netted_costs(
            all_intents,
            batch_res,
            ctxs=ctxs,
            cfgs=cfgs,
        )
        # Reconcile batch allocations so external_fee_usd vs external_cost_usd (fee + slippage)
        # match per-sleeve fee_overrides exactly.
        external_fee_usd = 0.0
        for alloc in batch_res.get("allocations") or []:
            coin_a = str(alloc.get("coin") or "")
            per_sleeve_a = alloc.get("per_sleeve_fills") or {}
            alloc_fee_sum = 0.0
            alloc_slip_sum = 0.0
            alloc_cost_sum = 0.0
            for sid_a, fill_a in per_sleeve_a.items():
                ov = (fee_overrides.get(sid_a) or {}).get(coin_a)
                if isinstance(ov, dict):
                    f_usd = round(_f(ov.get("fee_usd"), 0.0), 6)
                    s_usd = round(_f(ov.get("slippage_usd"), 0.0), 6)
                    c_usd = round(_f(ov.get("cost_usd"), f_usd + s_usd), 6)
                    fill_a["fee_usd"] = f_usd
                    fill_a["slippage_usd"] = s_usd
                    fill_a["cost_usd"] = c_usd
                    alloc_fee_sum += f_usd
                    alloc_slip_sum += s_usd
                    alloc_cost_sum += c_usd
            alloc["external_fee_usd"] = round(alloc_fee_sum, 6)
            alloc["external_slippage_usd"] = round(alloc_slip_sum, 6)
            alloc["external_cost_usd"] = round(alloc_cost_sum, 6)
            external_fee_usd += alloc_fee_sum
        external_fee_usd = round(external_fee_usd, 4)
        batch_res["external_fee_usd"] = external_fee_usd
        batch_res["external_cost_usd"] = external_cost_usd
        fee_savings_usd = round(max(0.0, naive_cost_usd - external_cost_usd), 4)

        # 4. Commit all per-sleeve ledgers atomically
        for sid, _folder, _factory in active_specs:
            res_s = xsec.apply_xsec_alpha_fills(
                plans[sid],
                fee_override_by_coin=fee_overrides.get(sid),
            )
            st_s = res_s.get("state") or {}
            committed_states[sid] = st_s
            sleeve_results[sid] = {
                "skipped": bool(res_s.get("skipped")),
                "equity_usd": round(_f(st_s.get("equity_usd")), 2),
                "open_positions": len(st_s.get("positions") or {}),
                "gross_leverage": round(_f(st_s.get("gross_leverage")), 4),
                "net_btc_beta": round(_f(st_s.get("net_btc_beta")), 4),
                "trades_count": len(res_s.get("trades") or []),
                "tick_costs_usd": round(_f((res_s.get("tick") or {}).get("tick_costs_usd")), 4),
            }

        order_ledger_recorded = (
            _record_netted_batch_to_order_ledger(
                data_root,
                ts_ms=ts_ms,
                batch_id=str(batch_res["batch_id"]),
                allocations=list(batch_res.get("allocations") or []),
                mid_prices=mid_prices,
            )
            if record_order_ledger
            else 0
        )

        # Compute portfolio-level normalized target weights across all XS sleeves (D-A8)
        # plus active funding-core weights (excluding quarantined negative-expectancy price-reversal sleeves).
        total_xs_eq = 0.0
        net_by_coin_usd: dict[str, float] = {}
        core_xs_eq = 0.0
        core_net_by_coin_usd: dict[str, float] = {}
        for sid, _folder, _factory in active_specs:
            st_s = committed_states.get(sid) or {}
            eq_s = _f(st_s.get("equity_usd"), 0.0)
            is_core_s = sid in ACTIVE_FUNDING_CORE_SLEEVES
            if eq_s > 0.0:
                total_xs_eq += eq_s
                if is_core_s:
                    core_xs_eq += eq_s
            pos_map = st_s.get("positions")
            if isinstance(pos_map, dict):
                for coin_p, p_obj in pos_map.items():
                    if not isinstance(p_obj, dict):
                        continue
                    cn = str(coin_p).strip()
                    s_ntl = _f(p_obj.get("signed_notional_usd"), 0.0)
                    if cn and abs(s_ntl) > 1e-6:
                        net_by_coin_usd[cn] = net_by_coin_usd.get(cn, 0.0) + s_ntl
                        if is_core_s:
                            core_net_by_coin_usd[cn] = core_net_by_coin_usd.get(cn, 0.0) + s_ntl
        if total_xs_eq <= 1.0:
            total_xs_eq = sum(max(0.0, float(c.starting_capital_usd)) for c in cfgs.values())
        if core_xs_eq <= 1.0:
            core_xs_eq = sum(
                max(0.0, float(c.starting_capital_usd))
                for sid_c, c in cfgs.items()
                if sid_c in ACTIVE_FUNDING_CORE_SLEEVES
            )
        combined_target_weights = (
            {
                cn: round(ntl / total_xs_eq, 6)
                for cn, ntl in sorted(net_by_coin_usd.items())
                if abs(ntl / total_xs_eq) > 1e-6
            }
            if total_xs_eq > 1.0
            else {}
        )
        active_core_target_weights = (
            {
                cn: round(ntl / core_xs_eq, 6)
                for cn, ntl in sorted(core_net_by_coin_usd.items())
                if abs(ntl / core_xs_eq) > 1e-6
            }
            if core_xs_eq > 1.0
            else {}
        )

        # 5. Persist combined batch netting telemetry to data_root/hl_xs_meta_combiner/state.json
        prev_meta = _load_json(meta_state_path)
        gross_flow_usd = round(_f(batch_res.get("gross_intent_volume_usd")), 2)
        net_flow_usd = round(_f(batch_res.get("external_net_volume_usd")), 2)
        eff_pct = round(_f(batch_res.get("netting_efficiency_pct")), 2)

        meta_state = {
            "strategy": STRATEGY_ID,
            "ts_ms": ts_ms,
            "observed_at_utc": datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(),
            "batch_id": batch_res["batch_id"],
            "sleeves": [sid for sid, _, _ in active_specs],
            "pretrade_netting_efficiency_pct": eff_pct,
            "gross_flow_usd": gross_flow_usd,
            "net_flow_usd": net_flow_usd,
            "internal_matched_one_way_usd": round(_f(batch_res.get("internal_matched_one_way_usd")), 2),
            "internal_cancelled_volume_usd": round(_f(batch_res.get("internal_cancelled_volume_usd")), 2),
            "naive_cost_usd": naive_cost_usd,
            "external_fee_usd": external_fee_usd,
            "external_cost_usd": external_cost_usd,
            "fee_savings_usd": fee_savings_usd,
            "cum_gross_flow_usd": round(_f(prev_meta.get("cum_gross_flow_usd")) + gross_flow_usd, 2),
            "cum_net_flow_usd": round(_f(prev_meta.get("cum_net_flow_usd")) + net_flow_usd, 2),
            "cum_fee_savings_usd": round(_f(prev_meta.get("cum_fee_savings_usd")) + fee_savings_usd, 4),
            "tick_count": int(prev_meta.get("tick_count") or 0) + 1,
            "order_ledger_recorded_orders": int(order_ledger_recorded),
            "sleeve_results": sleeve_results,
            "combined_target_weights": combined_target_weights,
            "active_core_target_weights": active_core_target_weights,
            "allocations": batch_res.get("allocations") or [],
            "factor_store_betas_count": len(shared_betas),
            "build_sha": current_build_sha(),
        }
        write_json_atomic(meta_state_path, meta_state)
    if rebalance_shadows:
        # Outside the live ledger locks: each shadow book takes its own lock.
        meta_state["rebalance_shadow"] = _run_rebalance_shadows(
            client,
            data_root=data_root,
            cfgs=cfgs,
            ts_ms=ts_ms,
            ctxs=ctxs,
            candles=candles,
            fund_hist=fund_hist,
            dvol_snap=dvol_snap,
            betas_by_lb=betas_by_lb,
            exit_only=exit_only,
            info_url=info_url,
        )
        write_json_atomic(meta_state_path, meta_state)
    return {
        "state": meta_state,
        "batch": batch_res,
        "sleeve_results": sleeve_results,
    }
