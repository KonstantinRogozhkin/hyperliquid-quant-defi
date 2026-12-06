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

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import httpx

from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_xs_clv_pressure_paper as xclv
from hl_quant import hl_xs_funding_shock_paper as xsfs
from hl_quant import hl_xs_funding_vr_paper as xfvr
from hl_quant import hl_xs_session_vol_paper as xssv
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.hl_diagnostics_doctor import current_build_sha
from hl_quant.instrument_registry import FactorStore

STRATEGY_ID = "xs_meta_combiner"

XS_SLEEVE_SPECS: tuple[tuple[str, str, Callable[[], xsec.XSecAlphaConfig]], ...] = (
    ("xsec_alpha_paper", "hl_xsec_alpha_paper", xsec.XSecAlphaConfig),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper", xsfs.default_xs_funding_shock_config),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper", xssv.default_xs_session_vol_config),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper", xclv.default_xs_clv_pressure_config),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper", xfvr.default_xs_funding_vr_config),
)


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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _build_sleeve_configs(
    sleeve_configs: dict[str, xsec.XSecAlphaConfig] | None,
) -> dict[str, xsec.XSecAlphaConfig]:
    out: dict[str, xsec.XSecAlphaConfig] = {}
    overrides = sleeve_configs or {}
    for sid, _folder, factory in XS_SLEEVE_SPECS:
        cfg = overrides.get(sid) if sid in overrides else factory()
        if cfg.strategy_id != sid:
            cfg = replace(cfg, strategy_id=sid)
        out[sid] = cfg
    return out


def _collect_open_coins(data_root: Path) -> list[str]:
    coins: set[str] = set()
    for _sid, folder, _factory in XS_SLEEVE_SPECS:
        st = _load_json(data_root / folder / "state.json")
        pos = st.get("positions")
        if isinstance(pos, dict):
            for c in pos.keys():
                cn = str(c).strip()
                if cn:
                    coins.add(cn)
    return sorted(coins)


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
        imp_opt = xsec._opt_f(c_ctx.get("impact_spread_bps"))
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
        imp_opt = xsec._opt_f(c_ctx.get("impact_spread_bps"))
        ref_cfg = default_cfg
        for sid in per_sleeve:
            if sid in cfgs:
                ref_cfg = cfgs[sid]
                break
        imp_bps = imp_opt if (imp_opt is not None and imp_opt >= 0.0) else ref_cfg.max_impact_spread_bps

        for sid, fill_info in per_sleeve.items():
            d_usd = _f(fill_info.get("filled_usd"), 0.0)
            cfg_s = cfgs.get(sid, ref_cfg)
            fee_bps_s, slip_bps_s, _ = xsec._compute_one_way_cost_bps(cfg_s, imp_bps)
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
    info_url: str = xsec.HL_INFO_URL,
) -> dict[str, Any]:
    """Run one synchronous 5-sleeve XS Meta-Combiner tick with 0 bps internal pre-trade crossing."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    data_root.mkdir(parents=True, exist_ok=True)
    cfgs = _build_sleeve_configs(sleeve_configs)

    # 1. Single shared HyperCore market fetch
    if live_ctxs is None or candles_by_coin is None or funding_by_coin is None:
        union_cfg, req_lookback_h = _compute_shared_fetch_cfg(cfgs)
        extra_coins = _collect_open_coins(data_root)
        f_cache_dir = data_root / "xsec_funding_cache" if req_lookback_h > 480 else None
        if client is None:
            with httpx.Client(timeout=12.0) as own_client:
                f_ctxs, f_candles, f_fund = xsec.fetch_xsec_live_inputs(
                    own_client,
                    now_ms=ts_ms,
                    cfg=union_cfg,
                    info_url=info_url,
                    lookback_hours=req_lookback_h,
                    extra_coins=extra_coins,
                    funding_cache_dir=f_cache_dir,
                )
        else:
            f_ctxs, f_candles, f_fund = xsec.fetch_xsec_live_inputs(
                client,
                now_ms=ts_ms,
                cfg=union_cfg,
                info_url=info_url,
                lookback_hours=req_lookback_h,
                extra_coins=extra_coins,
                funding_cache_dir=f_cache_dir,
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
                with httpx.Client(timeout=5.0) as dvol_client:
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

    # 2. Plan target intents for all 5 XS sleeves synchronously at ts_ms
    plans: dict[str, dict[str, Any]] = {}
    all_intents: list[pn.SleeveOrderIntent] = []
    for sid, folder, _factory in XS_SLEEVE_SPECS:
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
    batch_res = pn.execute_pretrade_netted_batch(
        all_intents,
        mid_prices=mid_prices,
        external_fee_bps=float(cfgs["xsec_alpha_paper"].base_fee_bps),
        batch_id=f"xs_meta:{ts_ms}",
    )
    fee_overrides, naive_cost_usd, external_cost_usd = _allocate_netted_costs(
        all_intents,
        batch_res,
        ctxs=ctxs,
        cfgs=cfgs,
    )
    fee_savings_usd = round(max(0.0, naive_cost_usd - external_cost_usd), 4)

    # 4. Commit all 5 per-sleeve ledgers atomically
    sleeve_results: dict[str, dict[str, Any]] = {}
    for sid, _folder, _factory in XS_SLEEVE_SPECS:
        res_s = xsec.apply_xsec_alpha_fills(
            plans[sid],
            fee_override_by_coin=fee_overrides.get(sid),
        )
        st_s = res_s.get("state") or {}
        sleeve_results[sid] = {
            "skipped": bool(res_s.get("skipped")),
            "equity_usd": round(_f(st_s.get("equity_usd")), 2),
            "open_positions": len(st_s.get("positions") or {}),
            "gross_leverage": round(_f(st_s.get("gross_leverage")), 4),
            "net_btc_beta": round(_f(st_s.get("net_btc_beta")), 4),
            "trades_count": len(res_s.get("trades") or []),
            "tick_costs_usd": round(_f((res_s.get("tick") or {}).get("tick_costs_usd")), 4),
        }

    # 5. Persist combined batch netting telemetry to data_root/hl_xs_meta_combiner/state.json
    meta_state_path = data_root / "hl_xs_meta_combiner" / "state.json"
    prev_meta = _load_json(meta_state_path)
    gross_flow_usd = round(_f(batch_res.get("gross_intent_volume_usd")), 2)
    net_flow_usd = round(_f(batch_res.get("external_net_volume_usd")), 2)
    eff_pct = round(_f(batch_res.get("netting_efficiency_pct")), 2)

    meta_state = {
        "strategy": STRATEGY_ID,
        "ts_ms": ts_ms,
        "observed_at_utc": datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(),
        "batch_id": batch_res["batch_id"],
        "sleeves": [sid for sid, _, _ in XS_SLEEVE_SPECS],
        "pretrade_netting_efficiency_pct": eff_pct,
        "gross_flow_usd": gross_flow_usd,
        "net_flow_usd": net_flow_usd,
        "internal_matched_one_way_usd": round(_f(batch_res.get("internal_matched_one_way_usd")), 2),
        "internal_cancelled_volume_usd": round(_f(batch_res.get("internal_cancelled_volume_usd")), 2),
        "naive_cost_usd": naive_cost_usd,
        "external_cost_usd": external_cost_usd,
        "fee_savings_usd": fee_savings_usd,
        "cum_gross_flow_usd": round(_f(prev_meta.get("cum_gross_flow_usd")) + gross_flow_usd, 2),
        "cum_net_flow_usd": round(_f(prev_meta.get("cum_net_flow_usd")) + net_flow_usd, 2),
        "cum_fee_savings_usd": round(_f(prev_meta.get("cum_fee_savings_usd")) + fee_savings_usd, 4),
        "tick_count": int(prev_meta.get("tick_count") or 0) + 1,
        "sleeve_results": sleeve_results,
        "allocations": batch_res.get("allocations") or [],
        "factor_store_betas_count": len(shared_betas),
        "build_sha": current_build_sha(),
    }
    _atomic_write_json(meta_state_path, meta_state)
    return {
        "state": meta_state,
        "batch": batch_res,
        "sleeve_results": sleeve_results,
    }
