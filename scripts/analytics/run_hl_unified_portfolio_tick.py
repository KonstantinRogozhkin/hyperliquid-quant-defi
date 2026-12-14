#!/usr/bin/env python3
"""Run one shadow/parallel Unified Portfolio tick (Signals -> Optimizer -> Treasury -> PaperL2QueueAdapter).

Strictly read-only with respect to all legacy strategy ``state.json`` files: aggregates open
positions across the 12 strategy sleeves into canonical :class:`TargetIntent`s, solves the
TC-aware beta/dollar-neutral portfolio optimization problem, computes unified Central Treasury
collateral & idle-yield sweeps, optionally simulates shadow fills in an isolated
:class:`PaperL2QueueAdapter`, and atomically writes ``<data-root>/hl_unified_portfolio/state.json``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.central_treasury import (  # noqa: E402
    CentralTreasuryConfig,
    CentralTreasuryEngine,
)
from hl_quant.common.config_loader import (  # noqa: E402
    build_eligibility_policy_from_config,
    build_optimizer_config_from_config,
    build_treasury_config_from_config,
    build_unified_portfolio_promotion_policy_from_config,
    build_yield_target_config_from_config,
    load_strategy_config,
)
from hl_quant.execution_core import (  # noqa: E402
    ExecutionCore,
    L2TopBook,
    PaperL2QueueAdapter,
    _PaperRestingOrder,
)
from hl_quant.hl_autopilot import extract_ticks_parquet_z_returns  # noqa: E402
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits  # noqa: E402
from hl_quant.instrument_registry import (  # noqa: E402
    EligibilityPolicy,
    FactorStore,
    InstrumentRegistry,
    canonicalize_coin,
)
from hl_quant.market_data_bus import (  # noqa: E402
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.portfolio import (  # noqa: E402
    RegimeFeatures,
    SmartAutopilotConfig,
    YieldTargetConfig,
    evaluate_portfolio_yield_target,
    load_stress_alpha_intents,
    transform_intents_with_smart_autopilot,
)
from hl_quant.portfolio.bayes_cusum import extract_ticks_parquet_sharpe_stats  # noqa: E402
from hl_quant.portfolio.regimes import extract_canonical_regime_features  # noqa: E402
from hl_quant.portfolio_optimizer import (  # noqa: E402
    PortfolioOptimizerConfig,
    TargetIntent,
    UnifiedPortfolioOptimizer,
    to_execution_target_weights,
)
from hl_quant.shadow.promotion_gate import (  # noqa: E402
    UnifiedPortfolioPromotionPolicy,
    evaluate_unified_portfolio_promotion_gate,
)

app = typer.Typer(add_completion=False, help=__doc__)

STRATEGY_STATE_FOLDERS: tuple[str, ...] = (
    "hl_xsec_alpha_paper",
    "hl_xs_funding_shock_paper",
    "hl_xs_session_vol_paper",
    "hl_xs_clv_pressure_paper",
    "hl_xs_funding_vr_paper",
    "hl_stat_arb_paper",
    "hl_spot_perp_paper",
    "hl_cex_dex_paper",
    "hl_cross_dex_paper",
    "hl_hip3_paper",
    "hl_boros_paper",
    "hl_micro_alpha_paper",
)

XS_STRATEGY_FOLDERS: frozenset[str] = frozenset(
    {
        "hl_xsec_alpha_paper",
        "hl_xs_funding_vr_paper",
        "hl_xs_funding_shock_paper",
        "hl_xs_clv_pressure_paper",
        "hl_xs_session_vol_paper",
    }
)

_EXTERNAL_NON_HL_PREFIXES: tuple[str, ...] = ("lighter:", "extended:", "paradex:", "dydx:")
_STRESS_ALPHA_STRATEGY_IDS: frozenset[str] = frozenset({"liq_funding_alpha", "hyperevm_defi_arb"})
_YIELD_RESERVE_TOKENS: tuple[str, ...] = (
    "yield_stack",
    "tier0",
    "lending",
    "hlp",
    "reserve",
    "treasury",
    "savings",
)
_DEFAULT_ALPHA_BPS: float = 15.0
_DEFAULT_HORIZON_HOURS: float = 24.0


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = _opt_finite_float(val)
    return f if f is not None else default


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return dict(raw) if isinstance(raw, Mapping) else None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _canon_hl_symbol(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s or s.lower().startswith(_EXTERNAL_NON_HL_PREFIXES):
        return ""
    return canonicalize_coin(s)


def _side_sign(raw_side: Any, default: float = 1.0) -> float:
    side = str(raw_side or "").strip().lower()
    if not side:
        return default
    if side in {"short", "sell", "s", "-1"} or side.startswith("short"):
        return -1.0
    if side in {"long", "buy", "b", "1"} or side.startswith("long"):
        return 1.0
    return default


def _extract_alpha_bps(pos: Mapping[str, Any], sign: float) -> float:
    for key in ("alpha_bps", "expected_alpha_bps", "signal_bps"):
        v = _opt_finite_float(pos.get(key))
        if v is not None and abs(v) > 1e-9:
            return abs(v) if sign > 0.0 else -abs(v)
    return _DEFAULT_ALPHA_BPS if sign > 0.0 else -_DEFAULT_ALPHA_BPS


def _extract_horizon_hours(pos: Mapping[str, Any]) -> float:
    h = _opt_finite_float(pos.get("horizon_hours"))
    return h if (h is not None and h > 0.0) else _DEFAULT_HORIZON_HOURS


def _make_intent(
    *,
    strategy_id: str,
    raw_symbol: Any,
    signed_notional_usd: float,
    pos: Mapping[str, Any],
    ts_ms: int,
) -> TargetIntent | None:
    if not math.isfinite(signed_notional_usd) or abs(signed_notional_usd) <= 1e-6:
        return None
    sym = _canon_hl_symbol(raw_symbol)
    if not sym:
        return None
    sign = 1.0 if signed_notional_usd > 0.0 else -1.0
    side = "long" if sign > 0.0 else "short"
    abs_ntl = abs(signed_notional_usd)
    return TargetIntent(
        strategy_id=strategy_id,
        symbol=sym,
        side=side,
        alpha_bps=_extract_alpha_bps(pos, sign),
        horizon_hours=_extract_horizon_hours(pos),
        risk_budget_usd=abs_ntl,
        target_signed_notional_usd=signed_notional_usd,
        confidence=1.0,
        urgency="batch_hourly",
        max_slip_bps=8.0,
        ts_ms=ts_ms,
    )


def _iter_position_entries(raw_positions: Any) -> list[tuple[str, Mapping[str, Any]]]:
    entries: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_positions, Mapping):
        for key, val in raw_positions.items():
            if isinstance(val, Mapping):
                entries.append((str(key), val))
    elif isinstance(raw_positions, list):
        for idx, val in enumerate(raw_positions):
            if isinstance(val, Mapping):
                entries.append((str(val.get("coin") or val.get("symbol") or idx), val))
    return entries


def _extract_generic_signed_notional(pos: Mapping[str, Any]) -> float | None:
    if pos.get("signed_notional_usd") is not None:
        return _opt_finite_float(pos.get("signed_notional_usd"))
    for key in ("notional_usd", "leg_notional_usd"):
        raw = _opt_finite_float(pos.get(key))
        if raw is not None and abs(raw) > 1e-6:
            if raw < 0.0:
                return raw
            return _side_sign(pos.get("side"), 1.0) * abs(raw)
    return None


def _extract_intents_for_strategy(
    folder: str,
    state_doc: Mapping[str, Any],
    *,
    ts_ms: int,
) -> list[TargetIntent]:
    intents: list[TargetIntent] = []

    sig_meta = state_doc["last_signal_meta"] if isinstance(state_doc.get("last_signal_meta"), Mapping) else {}
    raw_alpha_map = sig_meta["alpha_bps_by_coin"] if isinstance(sig_meta.get("alpha_bps_by_coin"), Mapping) else {}
    signal_alpha_by_coin: dict[str, float] = {}
    for rk, rv in raw_alpha_map.items():
        fv = _opt_finite_float(rv)
        sym_k = _canon_hl_symbol(rk)
        if sym_k and fv is not None and abs(fv) > 1e-9:
            signal_alpha_by_coin[sym_k] = fv
    default_sleeve_horizon_h: float | None = (
        6.0 if bool(sig_meta.get("used_rl_alpha_ensemble", False)) else None
    )

    if folder == "hl_micro_alpha_paper":
        books = ("positions", "settlement_positions")
    else:
        books = ("positions",)

    for book_key in books:
        for key, pos in _iter_position_entries(state_doc.get(book_key)):
            if str(pos.get("status") or "").strip().lower() == "resting_alo":
                continue

            # 1. Stat-Arb two-leg pair schema
            if folder == "hl_stat_arb_paper" and (pos.get("coin_a") or pos.get("coin_b")):
                sign_a = _safe_float(pos.get("sign_a"), 1.0)
                if abs(sign_a) <= 1e-9:
                    sign_a = 1.0
                sign_a = 1.0 if sign_a > 0.0 else -1.0
                ntl_a = abs(_safe_float(pos.get("notional_a_usd")))
                ntl_b = abs(_safe_float(pos.get("notional_b_usd")))
                it_a = _make_intent(
                    strategy_id=folder,
                    raw_symbol=pos.get("coin_a"),
                    signed_notional_usd=sign_a * ntl_a,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                it_b = _make_intent(
                    strategy_id=folder,
                    raw_symbol=pos.get("coin_b"),
                    signed_notional_usd=-sign_a * ntl_b,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                if it_a is not None:
                    intents.append(it_a)
                if it_b is not None:
                    intents.append(it_b)
                continue

            # 2. HIP-3 cross-builder pair schema
            if folder == "hl_hip3_paper" and (pos.get("short_symbol") or pos.get("long_symbol")):
                s_ntl = abs(
                    _safe_float(
                        pos.get("short_notional_usd"),
                        _safe_float(pos.get("leg_notional_usd"), _safe_float(pos.get("notional_usd"))),
                    )
                )
                l_ntl = abs(
                    _safe_float(
                        pos.get("long_notional_usd"),
                        _safe_float(pos.get("leg_notional_usd"), _safe_float(pos.get("notional_usd"))),
                    )
                )
                it_s = _make_intent(
                    strategy_id=folder,
                    raw_symbol=pos.get("short_symbol"),
                    signed_notional_usd=-s_ntl,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                it_l = _make_intent(
                    strategy_id=folder,
                    raw_symbol=pos.get("long_symbol"),
                    signed_notional_usd=l_ntl,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                if it_s is not None:
                    intents.append(it_s)
                if it_l is not None:
                    intents.append(it_l)
                continue

            # 3. Spot+Perp carry schema (forward = short perp, reverse = long perp)
            if (
                folder == "hl_spot_perp_paper"
                and pos.get("signed_notional_usd") is None
                and (pos.get("perp_notional_usd") is not None or pos.get("direction") is not None)
            ):
                ntl = abs(
                    _safe_float(
                        pos.get("perp_notional_usd"),
                        _safe_float(pos.get("notional_usd"), _safe_float(pos.get("leg_notional_usd"))),
                    )
                )
                perp_sign = 1.0 if str(pos.get("direction") or "").strip().lower() == "reverse" else -1.0
                it = _make_intent(
                    strategy_id=folder,
                    raw_symbol=pos.get("base_symbol") or pos.get("coin") or pos.get("symbol") or key,
                    signed_notional_usd=perp_sign * ntl,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                if it is not None:
                    intents.append(it)
                continue

            # 4. Cross-DEX / CEXxDEX HL leg schema
            if (
                folder in {"hl_cross_dex_paper", "hl_cex_dex_paper"}
                and pos.get("signed_notional_usd") is None
                and (pos.get("hl_notional_usd") is not None or pos.get("hl_sign") is not None or pos.get("direction") is not None)
            ):
                dir_low = str(pos.get("direction") or "").lower().replace("_", " ")
                hl_sign = _safe_float(pos.get("hl_sign"), 1.0 if "long hl" in dir_low else -1.0)
                hl_sign = 1.0 if hl_sign >= 0.0 else -1.0
                ntl = abs(
                    _safe_float(
                        pos.get("hl_notional_usd"),
                        _safe_float(pos.get("leg_notional_usd"), _safe_float(pos.get("notional_usd"))),
                    )
                )
                it = _make_intent(
                    strategy_id=folder,
                    raw_symbol=pos.get("coin") or pos.get("base_symbol") or pos.get("symbol") or key,
                    signed_notional_usd=hl_sign * ntl,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                if it is not None:
                    intents.append(it)
                continue

            # 5. Generic signed_notional_usd OR notional_usd + side schema
            signed_ntl = _extract_generic_signed_notional(pos)
            if signed_ntl is None:
                continue
            raw_sym = pos.get("coin") or pos.get("underlying") or pos.get("base_symbol") or pos.get("symbol") or key
            pos_enriched: Mapping[str, Any] = pos
            if signal_alpha_by_coin or default_sleeve_horizon_h is not None:
                sym_canon = _canon_hl_symbol(raw_sym)
                has_pos_alpha = any(
                    _opt_finite_float(pos.get(ak)) is not None and abs(_safe_float(pos.get(ak))) > 1e-9
                    for ak in ("alpha_bps", "expected_alpha_bps", "signal_bps")
                )
                has_pos_h = _opt_finite_float(pos.get("horizon_hours")) is not None
                if (not has_pos_alpha and sym_canon in signal_alpha_by_coin) or (
                    not has_pos_h and default_sleeve_horizon_h is not None
                ):
                    tmp_pos = dict(pos)
                    if not has_pos_alpha and sym_canon in signal_alpha_by_coin:
                        tmp_pos["alpha_bps"] = signal_alpha_by_coin[sym_canon]
                    if not has_pos_h and default_sleeve_horizon_h is not None:
                        tmp_pos["horizon_hours"] = default_sleeve_horizon_h
                    pos_enriched = tmp_pos
            it = _make_intent(
                strategy_id=folder,
                raw_symbol=raw_sym,
                signed_notional_usd=signed_ntl,
                pos=pos_enriched,
                ts_ms=ts_ms,
            )
            if it is not None:
                intents.append(it)

            if folder == "hl_micro_alpha_paper" and bool(pos.get("beta_hedged", False)) and it is not None:
                h_ntl = abs(_safe_float(pos.get("hedge_notional_usd")))
                h_sym = pos.get("hedge_coin") or ("ETH" if it.symbol == "BTC" else "BTC")
                h_sign = -1.0 if signed_ntl > 0.0 else 1.0
                it_h = _make_intent(
                    strategy_id=folder,
                    raw_symbol=h_sym,
                    signed_notional_usd=h_sign * h_ntl,
                    pos=pos,
                    ts_ms=ts_ms,
                )
                if it_h is not None:
                    intents.append(it_h)

    return intents


def collect_strategy_target_intents(
    data_root: Path,
    *,
    now_ms: int | None = None,
) -> list[TargetIntent]:
    """Scan existing legacy strategy ``state.json`` files under ``data_root`` into canonical ``TargetIntent``s."""
    root = Path(data_root)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    intents: list[TargetIntent] = []

    for folder in STRATEGY_STATE_FOLDERS:
        state_doc = _read_json_mapping(root / folder / "state.json")
        if state_doc is None:
            continue
        intents.extend(_extract_intents_for_strategy(folder, state_doc, ts_ms=ts_ms))

    return intents


def _scale_intents_by_autopilot_budget(
    intents: list[TargetIntent],
    data_root: Path,
    *,
    equity_usd: float,
) -> tuple[list[TargetIntent], set[str]]:
    """Scale standalone sandbox sleeve intents by Autopilot's ``sleeve_allocations_usd / sleeve_equity_usd``.

    Ensures ``UnifiedPortfolioOptimizer`` receives desk-scaled sleeve budgets matching the
    ``equity_usd`` master desk instead of raw unscaled standalone sandboxes. Sleeves not present
    in Autopilot's allocation table (or when Autopilot state is absent) pass through unchanged.
    """
    root = Path(data_root)
    ap_doc = _read_json_mapping(root / "hl_autopilot" / "state.json")
    if ap_doc is None:
        return list(intents), set()

    ap_alloc = ap_doc["sleeve_allocations_usd"] if isinstance(ap_doc.get("sleeve_allocations_usd"), Mapping) else {}
    ap_tw = ap_doc["target_weights"] if isinstance(ap_doc.get("target_weights"), Mapping) else {}
    if not ap_alloc and not ap_tw:
        return list(intents), set()

    ap_eq = _opt_finite_float(ap_doc.get("equity_usd"))
    eff_ap_eq = ap_eq if (ap_eq is not None and ap_eq > 0.0) else max(1.0, float(equity_usd))
    eq_ratio = (float(equity_usd) / eff_ap_eq) if (equity_usd > 0.0 and eff_ap_eq > 0.0) else 1.0
    last_eq_map = ap_doc["last_sleeve_equities"] if isinstance(ap_doc.get("last_sleeve_equities"), Mapping) else {}

    sleeve_eq_cache: dict[str, float | None] = {}
    scaled_intents: list[TargetIntent] = []
    scaled_sleeves: set[str] = set()

    for it in intents:
        folder = str(it.strategy_id or "")
        if not folder or folder in _STRESS_ALPHA_STRATEGY_IDS:
            scaled_intents.append(it)
            continue
        short = folder[3:] if folder.startswith("hl_") else folder
        alloc_usd = _opt_finite_float(ap_alloc.get(short))
        if alloc_usd is None:
            alloc_usd = _opt_finite_float(ap_alloc.get(folder))
        if alloc_usd is None:
            tw = _opt_finite_float(ap_tw.get(short))
            if tw is None:
                tw = _opt_finite_float(ap_tw.get(folder))
            if tw is not None:
                alloc_usd = max(0.0, tw) * eff_ap_eq
        if alloc_usd is None:
            scaled_intents.append(it)
            continue

        scaled_sleeves.add(folder)
        if alloc_usd <= 1e-9:
            continue

        if folder not in sleeve_eq_cache:
            s_doc = _read_json_mapping(root / folder / "state.json")
            s_eq = _opt_finite_float(s_doc.get("equity_usd")) if s_doc is not None else None
            if s_eq is None or s_eq <= 0.0:
                s_eq = _opt_finite_float(last_eq_map.get(short))
            sleeve_eq_cache[folder] = s_eq
        s_eq = sleeve_eq_cache[folder]
        if s_eq is None or s_eq <= 0.0:
            scaled_intents.append(it)
            continue

        scale = max(0.0, min(5.0, (alloc_usd * eq_ratio) / s_eq))
        new_ntl = float(it.target_signed_notional_usd) * scale
        if not math.isfinite(new_ntl) or abs(new_ntl) <= 1e-6:
            continue
        scaled_intents.append(
            replace(
                it,
                risk_budget_usd=abs(new_ntl),
                target_signed_notional_usd=new_ntl,
            )
        )

    return scaled_intents, scaled_sleeves


def _seed_registry_and_factors(
    data_root: Path,
    *,
    now_ms: int,
    registry: InstrumentRegistry | None = None,
    factor_store: FactorStore | None = None,
) -> tuple[InstrumentRegistry, FactorStore, Any]:
    root = Path(data_root)
    if registry is None:
        reg_path = root / "hl_instrument_registry" / "registry.json"
        try:
            reg = InstrumentRegistry.load_json(reg_path)
        except Exception:
            reg = InstrumentRegistry()
    else:
        reg = registry

    fs = factor_store if factor_store is not None else FactorStore()

    # 1. Seed sigma_1s & spread from hl_mm_calibration/calibration.json
    cal_doc = _read_json_mapping(root / "hl_mm_calibration" / "calibration.json")
    if cal_doc is not None:
        try:
            fs.ingest_mm_calibration(cal_doc, now_ms=now_ms)
        except Exception:
            pass

    # 2. Seed rolling BTC betas from hl_xsec_alpha_paper/state.json (and other XS state files)
    for xs_folder in (
        "hl_xsec_alpha_paper",
        "hl_xs_funding_shock_paper",
        "hl_xs_session_vol_paper",
        "hl_xs_clv_pressure_paper",
        "hl_xs_funding_vr_paper",
    ):
        xs_doc = _read_json_mapping(root / xs_folder / "state.json")
        if xs_doc is None:
            continue
        raw_betas = xs_doc.get("betas")
        if isinstance(raw_betas, Mapping):
            for raw_coin, raw_beta in raw_betas.items():
                b = _opt_finite_float(raw_beta)
                sym = canonicalize_coin(str(raw_coin))
                if sym and b is not None:
                    fs.update(sym, ts_ms=now_ms, rolling_beta_btc=b, source=xs_folder)
        for key, pos in _iter_position_entries(xs_doc.get("positions")):
            b = _opt_finite_float(pos.get("btc_beta"))
            sym = canonicalize_coin(str(pos.get("coin") or key))
            if sym and b is not None:
                fs.update(sym, ts_ms=now_ms, rolling_beta_btc=b, source=xs_folder)

    # 3. Seed L2 book spreads / depth from hl_market_data_bus/snapshot.json when available
    snap = SharedMarketSnapshotStore(default_market_snapshot_path(root)).read_latest()
    if snap is not None:
        for coin, bk in snap.books_by_coin.items():
            sym = canonicalize_coin(coin)
            if sym:
                fs.update(
                    sym,
                    ts_ms=bk.ts_ms or now_ms,
                    bbo_spread_bps=bk.spread_bps,
                    top5_depth_usd=bk.top5_depth_usd,
                    source="market_data_bus",
                )

    return reg, fs, snap


def _load_previous_shadow_positions(state_path: Path) -> dict[str, float]:
    prev = _read_json_mapping(state_path)
    if prev is None:
        return {}
    raw_ntl = prev.get("target_notionals_usd")
    if not isinstance(raw_ntl, Mapping):
        return {}
    out: dict[str, float] = {}
    for raw_coin, raw_val in raw_ntl.items():
        v = _opt_finite_float(raw_val)
        sym = canonicalize_coin(str(raw_coin))
        if sym and v is not None and abs(v) > 1e-9:
            out[sym] = out.get(sym, 0.0) + v
    return out


def _load_previous_strategy_positions(state_path: Path) -> dict[str, dict[str, float]] | None:
    prev = _read_json_mapping(state_path)
    if prev is None:
        return {}
    if "strategy_positions_usd" not in prev:
        return None
    raw_map = prev.get("strategy_positions_usd")
    if not isinstance(raw_map, Mapping):
        return {}
    out: dict[str, dict[str, float]] = {}
    for raw_strat, raw_coins in raw_map.items():
        if not isinstance(raw_coins, Mapping):
            continue
        strat_id = str(raw_strat)
        coin_out: dict[str, float] = {}
        for raw_coin, raw_val in raw_coins.items():
            v = _opt_finite_float(raw_val)
            sym = canonicalize_coin(str(raw_coin))
            if sym and v is not None and abs(v) > 1e-9:
                coin_out[sym] = coin_out.get(sym, 0.0) + v
        if coin_out:
            out[strat_id] = coin_out
    return out


def _build_strategy_positions_usd(
    intents: list[TargetIntent],
    *,
    rejected_symbols: set[str] | frozenset[str] = frozenset(),
) -> dict[str, dict[str, float]]:
    agg: dict[str, dict[str, float]] = {}
    for it in intents:
        sym = canonicalize_coin(it.symbol)
        if not sym or sym in rejected_symbols:
            continue
        ntl = _opt_finite_float(it.target_signed_notional_usd)
        if ntl is None or abs(ntl) <= 1e-9:
            continue
        strat_book = agg.setdefault(str(it.strategy_id), {})
        strat_book[sym] = strat_book.get(sym, 0.0) + ntl
    out: dict[str, dict[str, float]] = {}
    for strat_id in sorted(agg):
        cleaned = {
            coin: round(float(val), 6)
            for coin, val in sorted(agg[strat_id].items())
            if abs(val) > 1e-9
        }
        if cleaned:
            out[strat_id] = cleaned
    return out


def _compute_structural_netting(intents: list[TargetIntent]) -> dict[str, float]:
    all_gross = 0.0
    all_net_by_coin: dict[str, float] = {}
    xs_gross = 0.0
    xs_net_by_coin: dict[str, float] = {}

    for it in intents:
        sym = canonicalize_coin(it.symbol)
        ntl = _opt_finite_float(it.target_signed_notional_usd)
        if not sym or ntl is None or abs(ntl) <= 1e-9:
            continue
        all_gross += abs(ntl)
        all_net_by_coin[sym] = all_net_by_coin.get(sym, 0.0) + ntl
        if str(it.strategy_id) in XS_STRATEGY_FOLDERS:
            xs_gross += abs(ntl)
            xs_net_by_coin[sym] = xs_net_by_coin.get(sym, 0.0) + ntl

    all_net = sum(abs(v) for v in all_net_by_coin.values())
    all_opp = max(0.0, all_gross - all_net)
    all_eff = (all_opp / all_gross) * 100.0 if all_gross > 1e-12 else 0.0

    xs_net = sum(abs(v) for v in xs_net_by_coin.values())
    xs_opp = max(0.0, xs_gross - xs_net)
    xs_eff = (xs_opp / xs_gross) * 100.0 if xs_gross > 1e-12 else 0.0

    return {
        "gross_book_notional_usd": round(all_gross, 2),
        "net_book_notional_usd": round(all_net, 2),
        "opposing_sleeve_flow_usd": round(all_opp, 2),
        "structural_netting_efficiency_pct": round(all_eff, 4),
        "xs_gross_book_usd": round(xs_gross, 2),
        "xs_net_book_usd": round(xs_net, 2),
        "xs_opposing_flow_usd": round(xs_opp, 2),
        "xs_structural_netting_pct": round(xs_eff, 4),
    }


def _reconcile_prev_positions_with_intent_envelope(
    prev_positions: Mapping[str, float],
    intents: list[TargetIntent],
    *,
    cap_to_intent_notional: bool,
) -> dict[str, float]:
    """Clamp stale or over-scaled ``prev_positions`` to the active net intent envelope when capping is enabled.

    Preserves exact ``prev_positions`` on steady/hold ticks (zero turnover disturbance when prior
    positions already fit inside ``1.15 * |net_intent|``), while preventing stale bloated positions
    from earlier unscaled epochs, exited sleeves, or CUSUM-quarantined sleeves from ratcheting
    ``UnifiedPortfolioOptimizer``'s per-coin ``box_cap`` indefinitely.
    """
    if not cap_to_intent_notional or not prev_positions:
        return dict(prev_positions)

    net_intent_by_coin: dict[str, float] = {}
    for it in intents:
        sym = canonicalize_coin(it.symbol)
        ntl = _opt_finite_float(it.target_signed_notional_usd)
        if sym and ntl is not None and abs(ntl) > 1e-9:
            net_intent_by_coin[sym] = net_intent_by_coin.get(sym, 0.0) + ntl

    reconciled: dict[str, float] = {}
    for coin, prev_val in prev_positions.items():
        pv = _opt_finite_float(prev_val)
        if pv is None or abs(pv) <= 1e-9:
            continue
        env_usd = abs(net_intent_by_coin.get(coin, 0.0)) * 1.15
        if env_usd <= 1e-6:
            # All sleeves exited this instrument -> do not keep a zombie position trapped in box_cap.
            continue
        reconciled[coin] = math.copysign(env_usd, pv) if abs(pv) > env_usd + 1e-6 else pv
    return reconciled


_SHADOW_EXEC_MAX_FILLS: int = 5_000


def _restore_shadow_exec_adapter(
    state_path: Path | None,
    *,
    equity_usd: float,
    meta: dict[str, AssetSpec],
) -> tuple[PaperL2QueueAdapter, dict[str, Any]]:
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=equity_usd,
        meta=meta,
        strategy_id="unified_portfolio_shadow",
    )
    meta_state: dict[str, Any] = {
        "ticks": 0,
        "last_ts_ms": None,
        "total_fills_count": 0,
        "high_water_mark_usd": float(equity_usd),
    }
    if state_path is None:
        return adapter, meta_state
    saved = _read_json_mapping(state_path)
    if saved is None or int(saved.get("schema_version") or 0) != 1:
        return adapter, meta_state
    saved_init_eq = _opt_finite_float(saved.get("initial_equity_usd"))
    if saved_init_eq is None or saved_init_eq <= 0.0:
        return adapter, meta_state
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=saved_init_eq,
        meta=meta,
        strategy_id="unified_portfolio_shadow",
    )
    try:
        adapter.cash_usd = float(saved["cash_usd"])
        adapter.realized_pnl_usd = float(saved.get("realized_pnl_usd", 0.0))
        adapter.fees_paid_usd = max(0.0, float(saved.get("fees_paid_usd", 0.0)))
        adapter.positions = {
            str(k): float(v)
            for k, v in (saved.get("positions") or {}).items()
            if _opt_finite_float(v) is not None and abs(float(v)) > 1e-12
        }
        adapter.entry_prices = {
            str(k): float(v)
            for k, v in (saved.get("entry_prices") or {}).items()
            if _opt_finite_float(v) is not None and float(v) > 0.0
        }
        adapter.fills = [dict(f) for f in (saved.get("fills") or []) if isinstance(f, Mapping)]
        adapter._resting_orders = {
            int(ro_d["oid"]): _PaperRestingOrder(
                oid=int(ro_d["oid"]),
                cloid=str(ro_d["cloid"]),
                coin=str(ro_d["coin"]),
                side=str(ro_d["side"]),
                limit_px=float(ro_d["limit_px"]),
                orig_sz=float(ro_d["orig_sz"]),
                remaining_sz=float(ro_d["remaining_sz"]),
                filled_sz=float(ro_d["filled_sz"]),
                queue_ahead_usd=float(ro_d["queue_ahead_usd"]),
                reduce_only=bool(ro_d["reduce_only"]),
                tif=str(ro_d.get("tif") or "Alo"),
                created_ms=int(ro_d["created_ms"]),
                updated_ms=int(ro_d["updated_ms"]),
            )
            for ro_d in (saved.get("resting_orders") or [])
            if isinstance(ro_d, Mapping)
        }
        adapter._next_oid = max(1, int(saved.get("next_oid") or (max(adapter._resting_orders, default=0) + 1)))
        adapter._next_tid = max(1, int(saved.get("next_tid") or (len(adapter.fills) + 1)))
        adapter._cloid_seq = max(0, int(saved.get("cloid_seq") or 0))
        meta_state["ticks"] = max(0, int(saved.get("ticks") or 0))
        last_ts = saved.get("last_ts_ms")
        meta_state["last_ts_ms"] = int(last_ts) if last_ts is not None else None
        meta_state["total_fills_count"] = max(len(adapter.fills), int(saved.get("total_fills_count") or len(adapter.fills)))
        hwm = _opt_finite_float(saved.get("high_water_mark_usd"))
        meta_state["high_water_mark_usd"] = max(float(saved_init_eq), hwm) if hwm is not None else float(saved_init_eq)
    except (KeyError, TypeError, ValueError):
        return (
            PaperL2QueueAdapter(
                initial_equity_usd=equity_usd,
                meta=meta,
                strategy_id="unified_portfolio_shadow",
            ),
            {
                "ticks": 0,
                "last_ts_ms": None,
                "total_fills_count": 0,
                "high_water_mark_usd": float(equity_usd),
            },
        )
    return adapter, meta_state


def _save_shadow_exec_adapter(
    state_path: Path | None,
    adapter: PaperL2QueueAdapter,
    meta_state: Mapping[str, Any],
) -> None:
    if state_path is None:
        return
    saved_fills = list(adapter.fills[-_SHADOW_EXEC_MAX_FILLS:])
    resting_doc = [
        {
            "oid": int(ro.oid),
            "cloid": str(ro.cloid),
            "coin": str(ro.coin),
            "side": str(ro.side),
            "limit_px": float(ro.limit_px),
            "orig_sz": float(ro.orig_sz),
            "remaining_sz": float(ro.remaining_sz),
            "filled_sz": float(ro.filled_sz),
            "queue_ahead_usd": float(ro.queue_ahead_usd),
            "reduce_only": bool(ro.reduce_only),
            "tif": str(ro.tif),
            "created_ms": int(ro.created_ms),
            "updated_ms": int(ro.updated_ms),
        }
        for _, ro in sorted(adapter._resting_orders.items())
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "initial_equity_usd": float(adapter.initial_equity_usd),
        "ticks": int(meta_state.get("ticks") or 0),
        "last_ts_ms": meta_state.get("last_ts_ms"),
        "total_fills_count": int(meta_state.get("total_fills_count") or len(adapter.fills)),
        "high_water_mark_usd": float(meta_state.get("high_water_mark_usd") or adapter.equity_usd),
        "cash_usd": float(adapter.cash_usd),
        "realized_pnl_usd": float(adapter.realized_pnl_usd),
        "fees_paid_usd": float(adapter.fees_paid_usd),
        "positions": {str(k): float(v) for k, v in sorted(adapter.positions.items())},
        "entry_prices": {str(k): float(v) for k, v in sorted(adapter.entry_prices.items())},
        "fills": saved_fills,
        "resting_orders": resting_doc,
        "next_oid": int(adapter._next_oid),
        "next_tid": int(adapter._next_tid),
        "cloid_seq": int(adapter._cloid_seq),
    }
    _atomic_write_json(state_path, payload)


def _resolve_cached_marks_for_non_bus(
    data_root: Path | None,
    *,
    registry: InstrumentRegistry,
    snap: Any,
    coins: set[str],
    live_books: Mapping[str, Any],
    entry_prices: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Resolve best available mark price from snap ctxs/oracle/BBO, InstrumentRegistry, or cached closes."""
    marks: dict[str, float] = {}
    oracle_map = getattr(snap, "oracle_by_coin", None) or {}
    bbo_map = getattr(snap, "bbo_by_coin", None) or {}

    bench_closes: dict[str, float] = {}
    cta_closes: dict[str, float] = {}
    sleeve_marks: dict[str, float] = {}
    if data_root is not None:
        root_p = Path(data_root)
        bench_doc = _read_json_mapping(root_p / "hl_benchmarks" / "daily_closes.json")
        raw_bench = bench_doc.get("benchmarks") if isinstance(bench_doc, Mapping) else None
        if isinstance(raw_bench, Mapping):
            for bc, pts in raw_bench.items():
                if isinstance(pts, list) and pts:
                    last_pt = pts[-1]
                    px = _opt_finite_float(last_pt.get("close") if isinstance(last_pt, Mapping) else last_pt)
                    if px is not None and px > 0.0:
                        bench_closes[canonicalize_coin(str(bc))] = px
        ap_doc = _read_json_mapping(root_p / "hl_autopilot" / "state.json")
        raw_cta = (
            (ap_doc.get("cta_state") or {}).get("last_closes")
            if isinstance(ap_doc, Mapping) and isinstance(ap_doc.get("cta_state"), Mapping)
            else None
        )
        if isinstance(raw_cta, Mapping):
            for cc, cv in raw_cta.items():
                px = _opt_finite_float(cv)
                if px is not None and px > 0.0:
                    cta_closes[canonicalize_coin(str(cc))] = px
        for folder in STRATEGY_STATE_FOLDERS:
            s_doc = _read_json_mapping(root_p / folder / "state.json")
            if s_doc is None:
                continue
            for _pk, pos in _iter_position_entries(s_doc.get("positions")):
                if pos.get("coin_a") or pos.get("coin_b"):
                    for c_k, px_k in (("coin_a", ("cur_px_a", "px_a", "entry_px_a")), ("coin_b", ("cur_px_b", "px_b", "entry_px_b"))):
                        cn = _canon_hl_symbol(pos.get(c_k))
                        if cn and cn not in sleeve_marks:
                            for pk in px_k:
                                pv = _opt_finite_float(pos.get(pk))
                                if pv is not None and pv > 0.0:
                                    sleeve_marks[cn] = pv
                                    break
                    continue
                cn = _canon_hl_symbol(pos.get("coin") or pos.get("base_symbol") or pos.get("symbol") or _pk)
                if cn and cn not in sleeve_marks:
                    for pk in ("cur_px", "mark_px", "hl_mark_px", "last_px", "entry_px"):
                        pv = _opt_finite_float(pos.get(pk))
                        if pv is not None and pv > 0.0:
                            sleeve_marks[cn] = pv
                            break

    for coin in coins:
        if not coin or coin in live_books:
            continue
        px = _opt_finite_float(oracle_map.get(coin))
        if px is None or px <= 0.0:
            bbo_tup = bbo_map.get(coin)
            if isinstance(bbo_tup, (list, tuple)) and len(bbo_tup) >= 2:
                b0 = _opt_finite_float(bbo_tup[0])
                a0 = _opt_finite_float(bbo_tup[1])
                if b0 is not None and a0 is not None and b0 > 0.0 and a0 >= b0:
                    px = 0.5 * (b0 + a0)
        if px is None or px <= 0.0:
            spec = registry.resolve(coin)
            spec_mark = _opt_finite_float(getattr(spec, "mark_px", None))
            if spec_mark is not None and spec_mark > 0.0:
                px = spec_mark
        if px is None or px <= 0.0:
            px = bench_closes.get(coin) or cta_closes.get(coin) or sleeve_marks.get(coin)
        if (px is None or px <= 0.0) and entry_prices is not None:
            ep = _opt_finite_float(entry_prices.get(coin))
            if ep is not None and ep > 0.0:
                px = ep
        if px is not None and px > 0.0:
            marks[coin] = float(px)
    return marks


def _simulate_shadow_paper_execution(
    *,
    opt_res: Any,
    snap: Any,
    registry: InstrumentRegistry,
    factor_store: FactorStore,
    equity_usd: float,
    now_ms: int,
    state_path: Path | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    if snap is None or not snap.books_by_coin:
        return {"enabled": False, "reason": "no_market_snapshot", "orders_planned": 0, "fills_count": 0}

    target_weights = to_execution_target_weights(opt_res)
    live_books = {c: bk.to_l2_top_book() for c, bk in snap.books_by_coin.items()}
    books: dict[str, L2TopBook] = dict(live_books)

    non_bus_candidates = {c for c, w in target_weights.items() if abs(w) > 1e-12 and c not in live_books}
    fallback_marks = _resolve_cached_marks_for_non_bus(
        data_root,
        registry=registry,
        snap=snap,
        coins=non_bus_candidates,
        live_books=live_books,
    )
    snap_ts = int(getattr(snap, "ts_ms", 0) or now_ms)
    non_bus_coins: set[str] = set()
    for coin, mark_px in fallback_marks.items():
        spec = registry.resolve(coin)
        half_spr_bps = max(1.0, min(25.0, 0.5 * float(spec.impact_spread_bps or 6.0)))
        books[coin] = L2TopBook(
            coin=coin,
            best_bid=mark_px * (1.0 - half_spr_bps * 1e-4),
            best_ask=mark_px * (1.0 + half_spr_bps * 1e-4),
            bid_usd1=50_000.0,
            ask_usd1=50_000.0,
            top5_depth_usd=100_000.0,
            ts_ms=snap_ts,
        )
        non_bus_coins.add(coin)

    meta: dict[str, AssetSpec] = {}
    for coin in books:
        spec = registry.resolve(coin)
        meta[coin] = AssetSpec(
            coin=coin,
            sz_decimals=int(spec.sz_decimals),
            max_leverage=int(spec.max_leverage),
            only_isolated=bool(spec.only_isolated),
            growth_mode=bool(spec.growth_mode),
        )

    adapter, meta_state = _restore_shadow_exec_adapter(
        state_path,
        equity_usd=float(equity_usd),
        meta=meta,
    )
    # Also mark any open shadow positions on non-bus coins that dropped out of target_weights
    missing_open_coins = {
        c for c, sz in adapter.positions.items() if abs(sz) > 1e-12 and c not in books
    }
    if missing_open_coins:
        extra_marks = _resolve_cached_marks_for_non_bus(
            data_root,
            registry=registry,
            snap=snap,
            coins=missing_open_coins,
            live_books=live_books,
            entry_prices=adapter.entry_prices,
        )
        for coin, mark_px in extra_marks.items():
            spec = registry.resolve(coin)
            half_spr_bps = max(1.0, min(25.0, 0.5 * float(spec.impact_spread_bps or 6.0)))
            books[coin] = L2TopBook(
                coin=coin,
                best_bid=mark_px * (1.0 - half_spr_bps * 1e-4),
                best_ask=mark_px * (1.0 + half_spr_bps * 1e-4),
                bid_usd1=50_000.0,
                ask_usd1=50_000.0,
                top5_depth_usd=100_000.0,
                ts_ms=snap_ts,
            )
            meta[coin] = AssetSpec(
                coin=coin,
                sz_decimals=int(spec.sz_decimals),
                max_leverage=int(spec.max_leverage),
                only_isolated=bool(spec.only_isolated),
                growth_mode=bool(spec.growth_mode),
            )
            non_bus_coins.add(coin)
    adapter.update_books(books)

    actionable_weights = {c: w for c, w in target_weights.items() if c in books and abs(w) > 1e-12}
    # Ensure existing shadow positions on marked coins whose target dropped to 0 can unwind cleanly
    for open_c, open_sz in adapter.positions.items():
        if abs(open_sz) > 1e-12 and open_c in books and open_c not in actionable_weights:
            actionable_weights[open_c] = 0.0

    if not actionable_weights and not adapter.resting_orders:
        return {
            "enabled": True,
            "reason": "no_matching_books",
            "orders_planned": 0,
            "placed_count": 0,
            "fills_count": int(meta_state["total_fills_count"]),
            "equity_usd": round(float(adapter.equity_usd), 2),
        }

    # 1. Advance persisted resting ALO orders strictly against live bus books & trades
    fills_before = len(adapter.fills)
    prev_ts_ms: int | None = meta_state.get("last_ts_ms")
    raw_trades = getattr(snap, "recent_trades_by_coin", None) or {}
    resting_coins = sorted({ro.coin for ro in adapter.resting_orders.values() if ro.coin in live_books})
    for coin in resting_coins:
        coin_trades: list[dict[str, Any]] = []
        for tr in raw_trades.get(coin) or ():
            if not isinstance(tr, Mapping):
                continue
            tr_ts = _opt_finite_float(tr.get("time"))
            if prev_ts_ms is not None and tr_ts is not None and tr_ts > 0.0 and tr_ts < prev_ts_ms:
                continue
            coin_trades.append(dict(tr))
        book = live_books.get(coin)
        if book is not None:
            for ro in adapter.resting_orders.values():
                if ro.coin != coin or ro.remaining_sz <= 1e-12:
                    continue
                tol = max(1e-9, 1e-7 * ro.limit_px)
                if ro.side == "buy" and book.best_ask > 0.0 and book.best_ask < ro.limit_px - tol:
                    coin_trades.append(
                        {"px": float(book.best_ask), "sz": float(ro.remaining_sz), "side": "A", "time": now_ms}
                    )
                elif ro.side == "sell" and book.best_bid > 0.0 and book.best_bid > ro.limit_px + tol:
                    coin_trades.append(
                        {"px": float(book.best_bid), "sz": float(ro.remaining_sz), "side": "B", "time": now_ms}
                    )
        if coin_trades:
            adapter.advance_trades(coin, coin_trades, ts_ms=now_ms)

    # 2. Execute net rebalance deltas against updated account & live BBO
    eff_reg = registry if registry.all_specs() else None
    core = ExecutionCore(
        adapter=adapter,
        registry=eff_reg,
        factor_store=factor_store,
        strategy_id="unified_portfolio_shadow",
        namespace="up_shadow",
    )
    summary = core.execute_rebalance(
        account=adapter.fetch_account(ts_ms=now_ms),
        target_weights=actionable_weights,
        meta=meta,
        bbo=adapter.fetch_bbo(),
        limits=RiskLimits(max_child_usd=50_000.0, min_order_usd=15.0, two_leg_sequential_mode=False),
        high_water_mark_usd=float(meta_state["high_water_mark_usd"]),
        cycle_id=f"up_shadow_{now_ms}",
        now_ms=now_ms,
    )

    new_fills = max(0, len(adapter.fills) - fills_before)
    total_fills = int(meta_state["total_fills_count"]) + new_fills
    cur_equity = float(adapter.equity_usd)
    meta_state["ticks"] = int(meta_state["ticks"]) + 1
    meta_state["last_ts_ms"] = int(now_ms)
    meta_state["total_fills_count"] = total_fills
    meta_state["high_water_mark_usd"] = max(float(meta_state["high_water_mark_usd"]), cur_equity)
    _save_shadow_exec_adapter(state_path, adapter, meta_state)

    return {
        "enabled": True,
        "orders_planned": len(summary.get("orders") or ()),
        "placed_count": int(summary.get("placed_count") or 0),
        "fills_count": total_fills,
        "tick_fills_count": new_fills,
        "resting_orders_count": len(adapter.resting_orders),
        "open_positions_count": sum(1 for sz in adapter.positions.values() if abs(sz) > 1e-12),
        "marked_non_bus_coins_count": len(non_bus_coins),
        "equity_usd": round(cur_equity, 2),
        "realized_pnl_usd": round(float(adapter.realized_pnl_usd), 2),
        "fees_paid_usd": round(float(adapter.fees_paid_usd), 4),
        "ticks": int(meta_state["ticks"]),
    }


DEFAULT_SHADOW_BLACKLIST: frozenset[str] = frozenset(
    {"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"}
)
_SHADOW_HISTORY_MAX_ROWS: int = 2_000


def _load_shadow_history(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in history_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except Exception:
                continue
            if isinstance(parsed, Mapping):
                rows.append(dict(parsed))
    except Exception:
        return []
    return rows


def _append_shadow_history(history_path: Path, state: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_rows = _load_shadow_history(history_path)
    compact_row: dict[str, Any] = {
        "observed_at_ms": state.get("observed_at_ms"),
        "build_sha": state.get("build_sha"),
        "equity_usd": state.get("equity_usd"),
        "gross_intent_flow_usd": state.get("gross_intent_flow_usd"),
        "pretrade_netting_efficiency_pct": state.get("pretrade_netting_efficiency_pct"),
        "estimated_fee_savings_usd": state.get("estimated_fee_savings_usd"),
        "net_dollar_frac": state.get("net_dollar_frac"),
        "net_btc_beta": state.get("net_btc_beta"),
        "gross_leverage": state.get("gross_leverage"),
        "solve_ms": state.get("solve_ms"),
        "converged": state.get("converged"),
        "treasury": state.get("treasury"),
    }
    rows: list[dict[str, Any]] = []
    ts_to_idx: dict[int, int] = {}
    for item in (*raw_rows, compact_row):
        raw_ts = item.get("observed_at_ms")
        ts_int: int | None = None
        if raw_ts is not None and not isinstance(raw_ts, bool):
            try:
                cand_ts = int(raw_ts)
                if cand_ts > 0:
                    ts_int = cand_ts
            except (TypeError, ValueError):
                ts_int = None
        if ts_int is not None:
            existing_idx = ts_to_idx.get(ts_int)
            if existing_idx is not None:
                rows[existing_idx] = item
            else:
                ts_to_idx[ts_int] = len(rows)
                rows.append(item)
        else:
            rows.append(item)
    if len(rows) > _SHADOW_HISTORY_MAX_ROWS:
        rows = rows[-_SHADOW_HISTORY_MAX_ROWS:]

    target = Path(history_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        body = "\n".join(json.dumps(r, sort_keys=True, allow_nan=False) for r in rows) + "\n"
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return rows


def _load_smart_autopilot_config(config_root: Path | None) -> SmartAutopilotConfig:
    try:
        doc = load_strategy_config("unified_portfolio", config_root=config_root)
    except Exception:
        return SmartAutopilotConfig()
    sec = doc.get("smart_autopilot")
    return SmartAutopilotConfig.from_mapping(sec if isinstance(sec, Mapping) else None)


def _extract_regime_features(data_root: Path, snap: Any) -> RegimeFeatures:
    """Extract canonical market regime features shared with Autopilot."""
    _ = snap
    root = Path(data_root)
    return extract_canonical_regime_features(
        root,
        market_snapshot_path=default_market_snapshot_path(root),
    )


def _extract_sleeve_smart_inputs(
    data_root: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, int],
]:
    """Read per-sleeve Sharpe, CUSUM z-returns, deployment, open positions, and measured shortfall."""
    root = Path(data_root)
    sleeve_metrics: dict[str, dict[str, Any]] = {}
    shortfall_by_sleeve: dict[str, float] = {}
    base_floors: dict[str, float] = {}
    deployed_frac_by_sleeve: dict[str, float] = {}
    open_positions_by_sleeve: dict[str, int] = {}

    for folder in STRATEGY_STATE_FOLDERS:
        doc = _read_json_mapping(root / folder / "state.json")
        if doc is None:
            continue

        n_eff = 0.0
        for nkey in ("n_eff_trades", "closed_trades", "closed_trades_count", "closed_pairs_count", "ticks"):
            nv = _opt_finite_float(doc.get(nkey))
            if nv is not None and nv > 0.0:
                n_eff = nv
                break

        raw_sharpe: float | None = None
        for skey in ("sharpe", "rolling_sharpe", "live_sharpe", "sharpe_30d", "sharpe_ex_outliers"):
            sv = _opt_finite_float(doc.get(skey))
            if sv is not None:
                raw_sharpe = sv
                break

        # Most paper sleeves do not persist rolling Sharpe in state.json (or initialize it to 0.0
        # with n_eff == 0): derive an honest epoch-aware annualized Sharpe from ticks.parquet / trades.parquet.
        if raw_sharpe is None or (abs(raw_sharpe) <= 1e-12 and n_eff <= 0.0):
            pq_sharpe, pq_obs = extract_ticks_parquet_sharpe_stats(
                root / folder / "ticks.parquet",
                max_obs=168,
                annualization_hours=8760.0,
            )
            if pq_sharpe is not None:
                raw_sharpe = pq_sharpe
                # Do not inflate epoch-sliced tick Sharpe shrinkage with cumulative pre-epoch closed_trades_count.
                n_eff = pq_obs
            else:
                # Fresh config_hash epoch with insufficient ticks -> neutral prior (n_eff = 0.0).
                n_eff = 0.0

        z_returns: list[float] = []
        for zkey in ("standardized_returns", "z_returns", "recent_z_returns"):
            raw_z = doc.get(zkey)
            if isinstance(raw_z, list):
                z_returns = [v for item in raw_z if (v := _opt_finite_float(item)) is not None]
                if z_returns:
                    break
        if not z_returns and isinstance(doc.get("recent_returns"), list):
            raw_r = [v for item in doc["recent_returns"] if (v := _opt_finite_float(item)) is not None]
            if len(raw_r) >= 2:
                std_r = float(np.std(raw_r))
                if std_r > 1e-9:
                    z_returns = [float(r / std_r) for r in raw_r]
        if not z_returns:
            z_returns = extract_ticks_parquet_z_returns(
                root / folder / "ticks.parquet",
                max_obs=168,
                vol_floor=0.001,
            )

        positions_entries = _iter_position_entries(doc.get("positions"))
        pos_cnt_raw = _opt_finite_float(doc.get("positions_count"))
        pos_cnt = max(0, int(pos_cnt_raw)) if pos_cnt_raw is not None else len(positions_entries)

        dep_raw = _opt_finite_float(doc.get("deployed_frac"))
        if dep_raw is None:
            eq_v = _opt_finite_float(doc.get("equity_usd"))
            locked_v = _opt_finite_float(doc.get("locked_capital_usd"))
            if eq_v is not None and eq_v > 0.0 and locked_v is not None:
                dep_raw = locked_v / eq_v
            else:
                dep_raw = 1.0 if pos_cnt > 0 else 0.0
        dep_frac = max(0.0, min(1.0, float(dep_raw)))

        open_positions_by_sleeve[folder] = pos_cnt
        deployed_frac_by_sleeve[folder] = dep_frac
        entry: dict[str, Any] = {
            "n_eff_trades": n_eff,
            "standardized_returns": z_returns,
        }
        if raw_sharpe is not None:
            entry["raw_sharpe"] = raw_sharpe
        sleeve_metrics[folder] = entry

    # Enrich base floors / deployment telemetry from Autopilot YAML + state + HL_AP_MIN_* env overrides
    floor_cfg_map = {
        "hl_stat_arb_paper": ("min_stat_arb_weight", "min-stat-arb-weight", "HL_AP_MIN_STAT_ARB_WEIGHT"),
        "hl_micro_alpha_paper": ("min_micro_alpha_weight", "min-micro-alpha-weight", "HL_AP_MIN_MICRO_ALPHA_WEIGHT"),
        "hl_cex_dex_paper": ("min_healthy_cex_dex_weight", "min-healthy-cex-dex-weight", "HL_AP_MIN_CEX_DEX_WEIGHT"),
        "hl_xsec_alpha_paper": ("min_xsec_alpha_weight", "min-xsec-alpha-weight", "HL_AP_MIN_XSEC_ALPHA_WEIGHT"),
        "hl_xs_funding_shock_paper": (
            "min_xs_funding_shock_weight",
            "min-xs-funding-shock-weight",
            "HL_AP_MIN_XS_FUNDING_SHOCK_WEIGHT",
        ),
        "hl_xs_session_vol_paper": (
            "min_xs_session_vol_weight",
            "min-xs-session-vol-weight",
            "HL_AP_MIN_XS_SESSION_VOL_WEIGHT",
        ),
        "hl_xs_clv_pressure_paper": (
            "min_xs_clv_pressure_weight",
            "min-xs-clv-pressure-weight",
            "HL_AP_MIN_XS_CLV_PRESSURE_WEIGHT",
        ),
        "hl_xs_funding_vr_paper": (
            "min_xs_funding_vr_weight",
            "min-xs-funding-vr-weight",
            "HL_AP_MIN_XS_FUNDING_VR_WEIGHT",
        ),
    }
    try:
        from hl_quant.common.config_loader import load_strategy_config

        ap_yaml = load_strategy_config("autopilot")
        vflags = ap_yaml["value_flags"] if isinstance(ap_yaml.get("value_flags"), Mapping) else {}
        for folder, (_cfg_key, flag_key, _env_key) in floor_cfg_map.items():
            if folder not in open_positions_by_sleeve:
                continue
            spec = vflags.get(flag_key)
            if isinstance(spec, Mapping):
                fl_v = _opt_finite_float(spec.get("default"))
                if fl_v is not None and fl_v > 0.0:
                    base_floors[folder] = fl_v
    except Exception:
        pass

    ap_doc = _read_json_mapping(root / "hl_autopilot" / "state.json")
    if ap_doc is not None:
        ap_cfg = ap_doc["config"] if isinstance(ap_doc.get("config"), Mapping) else {}
        for folder, (cfg_key, _flag_key, _env_key) in floor_cfg_map.items():
            fl_v = _opt_finite_float(ap_cfg.get(cfg_key))
            if fl_v is not None and fl_v > 0.0:
                base_floors[folder] = fl_v
        raw_ap_sleeves = ap_doc.get("sleeves")
        ap_sleeves_iter: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(raw_ap_sleeves, Mapping):
            ap_sleeves_iter = [
                (str(k), v) for k, v in raw_ap_sleeves.items() if isinstance(v, Mapping)
            ]
        elif isinstance(raw_ap_sleeves, list):
            ap_sleeves_iter = [
                (str(item.get("name") or ""), item)
                for item in raw_ap_sleeves
                if isinstance(item, Mapping) and str(item.get("name") or "").strip()
            ]
        for short_name, s_info in ap_sleeves_iter:
            full_key = short_name if short_name.startswith("hl_") else f"hl_{short_name}"
            if full_key not in open_positions_by_sleeve:
                pc = _opt_finite_float(s_info.get("positions_count"))
                if pc is not None:
                    open_positions_by_sleeve[full_key] = max(0, int(pc))
            if full_key not in deployed_frac_by_sleeve:
                df_v = _opt_finite_float(s_info.get("deployed_frac"))
                if df_v is not None:
                    deployed_frac_by_sleeve[full_key] = max(0.0, min(1.0, df_v))

    for folder, (_cfg_key, _flag_key, env_key) in floor_cfg_map.items():
        if folder not in open_positions_by_sleeve:
            continue
        raw_env = os.environ.get(env_key, "").strip()
        if not raw_env:
            continue
        env_v = _opt_finite_float(raw_env)
        if env_v is not None:
            if env_v > 0.0:
                base_floors[folder] = env_v
            else:
                base_floors.pop(folder, None)

    # Measured Paper -> Live implementation shortfall from reconciliation / testnet attribution
    for sf_path in (
        root / "hl_reconciliation" / "latest.json",
        root / "hl_testnet_attribution" / "attribution.json",
    ):
        sf_doc = _read_json_mapping(sf_path)
        if sf_doc is None:
            continue
        for map_key in ("shortfall_bps_by_sleeve", "per_strategy", "by_strategy"):
            sub = sf_doc.get(map_key)
            if isinstance(sub, Mapping):
                for strat_k, val in sub.items():
                    if isinstance(val, Mapping):
                        fv = _opt_finite_float(
                            val.get(
                                "implementation_shortfall_bps",
                                val.get("shortfall_bps", val.get("median_slippage_bps", val.get("slippage_bps"))),
                            )
                        )
                    else:
                        fv = _opt_finite_float(val)
                    if fv is not None and fv > 0.0:
                        key_s = str(strat_k)
                        shortfall_by_sleeve[key_s] = max(shortfall_by_sleeve.get(key_s, 0.0), fv)
        global_sf: float | None = None
        for gkey in (
            "implementation_shortfall_bps",
            "shortfall_bps",
            "median_slippage_bps",
            "mean_slippage_bps",
        ):
            gv = _opt_finite_float(sf_doc.get(gkey))
            if gv is not None and gv > 0.0:
                global_sf = gv
                break
        if global_sf is not None and not shortfall_by_sleeve:
            for folder in sleeve_metrics:
                shortfall_by_sleeve[folder] = global_sf

    return (
        sleeve_metrics,
        shortfall_by_sleeve,
        base_floors,
        deployed_frac_by_sleeve,
        open_positions_by_sleeve,
    )


def _extract_counterfactual_series(
    data_root: Path,
    history_path: Path,
) -> dict[str, list[float]]:
    """Extract aligned counterfactual return series (bps) with safe empty fallback (< 7 periods)."""
    root = Path(data_root)
    keys = (
        "active_net_returns_bps",
        "no_trade_returns_bps",
        "equal_weight_returns_bps",
        "tier0_hlp_returns_bps",
    )

    cf_doc = _read_json_mapping(root / "hl_counterfactual" / "latest.json")
    if cf_doc is not None:
        parsed = {
            k: [v for item in (cf_doc.get(k) or []) if (v := _opt_finite_float(item)) is not None]
            for k in keys
            if isinstance(cf_doc.get(k), list)
        }
        if len(parsed) == 4 and min(len(v) for v in parsed.values()) > 0:
            return parsed

    # Optional parquet inspection from hl_autopilot/ticks.parquet
    ap_ticks = root / "hl_autopilot" / "ticks.parquet"
    if ap_ticks.is_file():
        try:
            import pandas as pd

            df = pd.read_parquet(ap_ticks)
            if not df.empty and all(c in df.columns for c in keys):
                out = {
                    k: [v for item in df[k].tail(60).tolist() if (v := _opt_finite_float(item)) is not None]
                    for k in keys
                }
                if min(len(v) for v in out.values()) > 0:
                    return out
        except Exception:
            pass

    # Fallback: check unified portfolio history.jsonl for persisted counterfactual_bps rows,
    # or derive honest equity-delta periods when counterfactual_bps is not populated yet.
    hist_rows = _load_shadow_history(history_path)
    if hist_rows:
        out = {k: [] for k in keys}
        for row in hist_rows[-60:]:
            cf_row = row.get("counterfactual_bps")
            if isinstance(cf_row, Mapping):
                vals = [_opt_finite_float(cf_row.get(k)) for k in keys]
                if all(v is not None for v in vals):
                    for k, v in zip(keys, vals, strict=True):
                        assert v is not None
                        out[k].append(v)
        if min(len(v) for v in out.values()) > 0:
            return out

        if len(hist_rows) >= 2:
            eq_out: dict[str, list[float]] = {k: [] for k in keys}
            recent = hist_rows[-61:]
            for idx in range(1, len(recent)):
                prev_r, cur_r = recent[idx - 1], recent[idx]
                prev_se = prev_r["shadow_execution"] if isinstance(prev_r.get("shadow_execution"), Mapping) else {}
                cur_se = cur_r["shadow_execution"] if isinstance(cur_r.get("shadow_execution"), Mapping) else {}
                prev_eq = _opt_finite_float(prev_se.get("equity_usd"))
                if prev_eq is None or prev_eq <= 0.0:
                    prev_eq = _opt_finite_float(prev_r.get("equity_usd"))
                cur_eq = _opt_finite_float(cur_se.get("equity_usd"))
                if cur_eq is None or cur_eq <= 0.0:
                    cur_eq = _opt_finite_float(cur_r.get("equity_usd"))
                if prev_eq is None or cur_eq is None or prev_eq <= 0.0 or cur_eq <= 0.0:
                    continue
                t0_ms = _opt_finite_float(prev_r.get("observed_at_ms"))
                t1_ms = _opt_finite_float(cur_r.get("observed_at_ms"))
                dt_h = (
                    max(1e-3, (t1_ms - t0_ms) / 3_600_000.0)
                    if (t0_ms is not None and t1_ms is not None and t1_ms > t0_ms)
                    else 1.0
                )
                active_bps = ((cur_eq - prev_eq) / prev_eq) * 1e4
                prev_fee = max(0.0, _opt_finite_float(prev_se.get("fees_paid_usd")) or 0.0)
                cur_fee = max(0.0, _opt_finite_float(cur_se.get("fees_paid_usd")) or 0.0)
                fee_bps = (max(0.0, cur_fee - prev_fee) / prev_eq) * 1e4
                no_trade_bps = active_bps + fee_bps
                tr_map = cur_r["treasury"] if isinstance(cur_r.get("treasury"), Mapping) else {}
                idle_apr = _opt_finite_float(tr_map.get("blended_idle_apr_pct"))
                if idle_apr is None or idle_apr < 0.0:
                    idle_apr = 5.0
                tier0_hlp_bps = (idle_apr / 100.0) * (dt_h / 8_760.0) * 1e4
                eq_w_bps = 0.5 * (active_bps + tier0_hlp_bps)
                eq_out["active_net_returns_bps"].append(round(active_bps, 6))
                eq_out["no_trade_returns_bps"].append(round(no_trade_bps, 6))
                eq_out["equal_weight_returns_bps"].append(round(eq_w_bps, 6))
                eq_out["tier0_hlp_returns_bps"].append(round(tier0_hlp_bps, 6))
            if min(len(v) for v in eq_out.values()) > 0:
                return eq_out

    return {k: [] for k in keys}


def _build_base_covariance_for_smart_autopilot(
    intents: list[TargetIntent],
    prev_positions: Mapping[str, float],
    factor_store: FactorStore,
    *,
    cov_ridge: float = 1e-4,
) -> tuple[list[str], np.ndarray | None]:
    """Construct lightweight FactorStore PSD covariance for regime blending."""
    coins_set = {canonicalize_coin(it.symbol) for it in intents if canonicalize_coin(it.symbol)}
    coins_set.update(
        canonicalize_coin(sym)
        for sym, val in prev_positions.items()
        if abs(float(val)) > 1e-12 and canonicalize_coin(sym)
    )
    coins = sorted(coins_set)
    if not coins:
        return [], None

    n = len(coins)
    ridge = max(1e-9, float(cov_ridge))
    betas = np.array([float(factor_store.get_beta(c, 1.0)) for c in coins], dtype=np.float64)
    btc_sig = factor_store.get_sigma_1s_bps("BTC")
    eff_btc_sig = float(btc_sig) if (btc_sig is not None and math.isfinite(btc_sig) and btc_sig > 0.0) else 1.5
    horizon_sec = _DEFAULT_HORIZON_HOURS * 3600.0
    var_btc = ((eff_btc_sig * 1e-4) ** 2) * horizon_sec

    idio_var = np.empty(n, dtype=np.float64)
    for i, coin in enumerate(coins):
        sig_opt = factor_store.get_sigma_1s_bps(coin)
        sig_1s = float(sig_opt) if (sig_opt is not None and math.isfinite(sig_opt) and sig_opt > 0.0) else 1.5
        tot_var = ((sig_1s * 1e-4) ** 2) * horizon_sec
        sys_var = (float(betas[i]) ** 2) * var_btc
        idio_var[i] = max(0.25 * tot_var, tot_var - sys_var, ridge)

    cov = var_btc * np.outer(betas, betas) + np.diag(idio_var)
    return coins, 0.5 * (cov + cov.T)


def _resolve_elapsed_hours(data_root: Path, now_ms: int) -> float:
    """Resolve paper run elapsed hours from deploy_epoch.json (with 24h fallback)."""
    root = Path(data_root)
    de = _read_json_mapping(root / "deploy_epoch.json")
    if de is not None:
        start_ms = _opt_finite_float(de.get("cutoff_ms"))
        hist = de.get("history")
        if isinstance(hist, list) and hist:
            first = hist[0]
            if isinstance(first, Mapping):
                h_start = _opt_finite_float(first.get("cutoff_ms"))
                if h_start is not None and h_start > 0.0:
                    start_ms = h_start
        end_ms = _opt_finite_float(de.get("last_seen_ms")) or float(now_ms)
        if start_ms is not None and start_ms > 0.0 and end_ms > start_ms:
            return max(1.0, (end_ms - start_ms) / 3_600_000.0)
    return 24.0


def _estimate_netting_turnover_ratio(
    data_root: Path,
    structural_netting: Mapping[str, float],
    history_rows: list[dict[str, Any]],
) -> float:
    """Estimate daily opposing-book turnover ratio in [0, 1] from measured rebalance flows."""
    root = Path(data_root)
    gross_book = max(0.0, _safe_float(structural_netting.get("gross_book_notional_usd"), 0.0))
    xs_gross_book = max(0.0, _safe_float(structural_netting.get("xs_gross_book_usd"), 0.0))
    ratios: list[float] = []

    xs_doc = _read_json_mapping(root / "hl_xs_meta_combiner" / "state.json")
    if xs_doc is not None and xs_gross_book > 1e-6:
        ticks = _opt_finite_float(xs_doc.get("tick_count"))
        cum_flow = _opt_finite_float(xs_doc.get("cum_gross_flow_usd"))
        last_flow = _opt_finite_float(xs_doc.get("gross_flow_usd"))
        if ticks is not None and ticks > 0.0 and cum_flow is not None:
            ratios.append(max(0.0, min(1.0, (cum_flow / ticks) / xs_gross_book)))
        elif last_flow is not None:
            ratios.append(max(0.0, min(1.0, last_flow / xs_gross_book)))

    ns_doc = _read_json_mapping(root / "hl_autopilot" / "netting_snapshot.json")
    if ns_doc is not None and gross_book > 1e-6:
        reb = ns_doc.get("rebalance_flow_netting")
        if isinstance(reb, Mapping):
            reb_flow = _opt_finite_float(reb.get("gross_flow_notional_usd"))
            if reb_flow is not None:
                ratios.append(max(0.0, min(1.0, reb_flow / gross_book)))

    if gross_book > 1e-6 and len(history_rows) >= 5:
        steady_flows = [
            gf
            for r in history_rows[-100:]
            if (gf := _opt_finite_float(r.get("gross_intent_flow_usd"))) is not None
            and 0.0 <= gf < 0.75 * gross_book
        ]
        if steady_flows:
            med_flow = float(np.median(steady_flows))
            ratios.append(max(0.0, min(1.0, med_flow / gross_book)))

    if ratios:
        return round(float(np.median(ratios)), 6)
    # Conservative structural daily turnover fallback when no rebalance history exists yet
    return 0.10


def _resolve_idle_floor_exempt_sleeves(data_root: Path, *, now_ms: int) -> tuple[str, ...]:
    """Return event-driven sleeves (e.g. ``hl_micro_alpha_paper``) that are healthy and recently active.

    Activity is an open position or a fill within 24h (``last_trade_ms``); the tick clock alone is only
    used for states written before fills were stamped, because the cron ticks even when every signal is gated.
    """
    root = Path(data_root)
    exempt: list[str] = []
    grace_window_ms = 2 * 3_600_000
    trade_grace_window_ms = 24 * 3_600_000
    for folder in ("hl_micro_alpha_paper",):
        doc = _read_json_mapping(root / folder / "state.json")
        if doc is None:
            continue
        dd = _opt_finite_float(doc.get("trailing_dd_pct"))
        if dd is not None and dd >= 2.5:
            continue
        eq = _opt_finite_float(doc.get("equity_usd"))
        start_eq = _opt_finite_float(doc.get("starting_capital_usd"))
        if eq is not None and start_eq is not None and start_eq > 0.0 and eq < start_eq * 0.98:
            continue
        positions = doc.get("positions")
        settlement = doc.get("settlement_positions")
        filled = (
            isinstance(positions, Mapping)
            and any(isinstance(p, Mapping) and p.get("status") == "open" for p in positions.values())
        ) or (isinstance(settlement, Mapping) and bool(settlement))
        if filled:
            pass  # holding a filled position is activity; resting H2 ALO orders are not
        elif "last_trade_ms" in doc:
            trade_ms = _opt_finite_float(doc.get("last_trade_ms"))
            if trade_ms is None or trade_ms <= 0.0 or (float(now_ms) - trade_ms) > float(trade_grace_window_ms):
                continue
        else:
            raw_lt = doc.get("last_tick_ms")
            if raw_lt is None:
                raw_lt = doc.get("observed_at_ms")
            if raw_lt is not None:
                lt_ms = _opt_finite_float(raw_lt)
                if lt_ms is None or lt_ms <= 0.0 or (float(now_ms) - lt_ms) > float(grace_window_ms):
                    continue
        short = folder[3:] if folder.startswith("hl_") else folder
        exempt.extend((folder, short))
    return tuple(exempt)


def _extract_autopilot_cusum_braked_sleeves(data_root: Path) -> frozenset[str]:
    """Return canonical sleeve IDs already CUSUM-braked in ``hl_autopilot/state.json``."""
    ap_doc = _read_json_mapping(Path(data_root) / "hl_autopilot" / "state.json")
    if ap_doc is None:
        return frozenset()
    rt = ap_doc.get("risk_telemetry")
    if not isinstance(rt, Mapping):
        return frozenset()
    brake = rt.get("cusum_decay_brake")
    if not isinstance(brake, Mapping) or not bool(brake.get("enabled", False)):
        return frozenset()
    scales = brake.get("budget_scales")
    if not isinstance(scales, Mapping):
        return frozenset()
    ap_alloc = ap_doc["sleeve_allocations_usd"] if isinstance(ap_doc.get("sleeve_allocations_usd"), Mapping) else {}
    ap_tw = ap_doc["target_weights"] if isinstance(ap_doc.get("target_weights"), Mapping) else {}
    ap_eq = _opt_finite_float(ap_doc.get("equity_usd")) or 250_000.0
    braked: set[str] = set()
    for raw_k, raw_sc in scales.items():
        sc = _opt_finite_float(raw_sc)
        if sc is None or sc >= 1.0 - 1e-9:
            continue
        short = str(raw_k or "").strip()
        if not short:
            continue
        folder = short if short.startswith("hl_") else f"hl_{short}"
        al_v = _opt_finite_float(ap_alloc.get(short))
        if al_v is None:
            al_v = _opt_finite_float(ap_alloc.get(folder))
        tw_v = _opt_finite_float(ap_tw.get(short))
        if tw_v is None:
            tw_v = _opt_finite_float(ap_tw.get(folder))
        # Only skip Smart Autopilot CUSUM scaling when Autopilot's budget used by
        # _scale_intents_by_autopilot_budget already reflects the CUSUM brake.
        if tw_v is not None and (al_v is None or al_v <= max(0.0, tw_v) * ap_eq * 1.15 + 1.0):
            braked.add(folder)
            braked.add(short)
        elif al_v is not None and tw_v is None:
            braked.add(folder)
            braked.add(short)
    return frozenset(braked)


def _load_autopilot_coin_weights(
    data_root: Path,
    *,
    equity_usd: float,
    strategy_positions_usd: Mapping[str, Mapping[str, float]],
    already_scaled_sleeves: set[str] | frozenset[str] = frozenset(),
) -> dict[str, float] | None:
    """Load Autopilot net per-coin weights from netting_snapshot.json or hl_autopilot/state.json."""
    root = Path(data_root)
    ap_doc = _read_json_mapping(root / "hl_autopilot" / "state.json")
    ap_eq = _opt_finite_float(ap_doc.get("equity_usd")) if ap_doc is not None else None
    eff_eq = ap_eq if (ap_eq is not None and ap_eq > 0.0) else max(1.0, float(equity_usd))
    ap_alloc = (
        ap_doc["sleeve_allocations_usd"]
        if (ap_doc is not None and isinstance(ap_doc.get("sleeve_allocations_usd"), Mapping))
        else {}
    )
    ap_tw = (
        ap_doc["target_weights"]
        if (ap_doc is not None and isinstance(ap_doc.get("target_weights"), Mapping))
        else {}
    )

    def _add_crisis_cta_weights(dest: dict[str, float]) -> None:
        if ap_doc is None:
            return
        cta_state = ap_doc.get("cta_state")
        if not isinstance(cta_state, Mapping):
            return
        cta_weights = cta_state.get("weights")
        if not isinstance(cta_weights, Mapping) or not cta_weights:
            return
        cta_tw = _opt_finite_float(ap_tw.get("crisis_cta"))
        cta_al = _opt_finite_float(ap_alloc.get("crisis_cta"))
        cta_w_nav = (
            max(0.0, cta_tw)
            if cta_tw is not None
            else (max(0.0, cta_al) / eff_eq if cta_al is not None else 0.0)
        )
        if cta_w_nav <= 1e-9:
            return
        for raw_c, raw_cw in cta_weights.items():
            coin = canonicalize_coin(str(raw_c))
            cw = _opt_finite_float(raw_cw)
            if coin and cw is not None and abs(cw * cta_w_nav) > 1e-9:
                dest[coin] = round(dest.get(coin, 0.0) + cw * cta_w_nav, 6)

    ap_cusum_scales: dict[str, float] = {}
    if ap_doc is not None and isinstance(ap_doc.get("risk_telemetry"), Mapping):
        brake = ap_doc["risk_telemetry"].get("cusum_decay_brake")
        if isinstance(brake, Mapping) and bool(brake.get("enabled", False)) and isinstance(brake.get("budget_scales"), Mapping):
            for bk, bv in brake["budget_scales"].items():
                sc_f = _opt_finite_float(bv)
                if sc_f is not None and sc_f < 1.0 - 1e-9:
                    ap_cusum_scales[str(bk)] = max(0.0, min(1.0, sc_f))

    ns_doc = _read_json_mapping(root / "hl_autopilot" / "netting_snapshot.json")
    if ns_doc is not None:
        out_ns: dict[str, float] = {}
        raw_per_coin = ns_doc.get("per_coin")
        raw_st = ns_doc.get("sleeve_targets_usd")
        has_unbraked_cusum_in_ns = False
        if isinstance(raw_st, Mapping) and raw_st and ap_cusum_scales:
            for sname in raw_st:
                if sname in ap_cusum_scales:
                    al_s = _opt_finite_float(ap_alloc.get(sname))
                    tw_s = _opt_finite_float(ap_tw.get(sname))
                    if al_s is not None and tw_s is not None and al_s > max(0.0, tw_s) * eff_eq * 1.05 + 1.0:
                        has_unbraked_cusum_in_ns = True
                        break
        if isinstance(raw_st, Mapping) and raw_st and (has_unbraked_cusum_in_ns or not (isinstance(raw_per_coin, list) and raw_per_coin)):
            for sname, cmap in raw_st.items():
                if not isinstance(cmap, Mapping):
                    continue
                s_ratio = 1.0
                if sname in ap_cusum_scales:
                    al_s = _opt_finite_float(ap_alloc.get(sname))
                    tw_s = _opt_finite_float(ap_tw.get(sname))
                    if al_s is not None and al_s > 1e-6 and tw_s is not None and al_s > max(0.0, tw_s) * eff_eq * 1.05 + 1.0:
                        s_ratio = max(0.0, min(1.0, (max(0.0, tw_s) * eff_eq) / al_s))
                for raw_c, raw_v in cmap.items():
                    coin = canonicalize_coin(str(raw_c))
                    ntl = _opt_finite_float(raw_v)
                    if coin and ntl is not None and abs(ntl * s_ratio) > 1e-9:
                        out_ns[coin] = round(out_ns.get(coin, 0.0) + (ntl * s_ratio) / eff_eq, 6)
            if "crisis_cta" not in raw_st:
                _add_crisis_cta_weights(out_ns)
            return out_ns
        if isinstance(raw_per_coin, list) and raw_per_coin:
            has_cta_in_pc = isinstance(raw_st, Mapping) and "crisis_cta" in raw_st
            for item in raw_per_coin:
                if not isinstance(item, Mapping):
                    continue
                if isinstance(item.get("sleeves"), Mapping) and "crisis_cta" in item["sleeves"]:
                    has_cta_in_pc = True
                coin = canonicalize_coin(str(item.get("coin") or ""))
                ntl = _opt_finite_float(item.get("net_notional_usd"))
                if coin and ntl is not None and abs(ntl) > 1e-9:
                    out_ns[coin] = round(out_ns.get(coin, 0.0) + ntl / eff_eq, 6)
            if not has_cta_in_pc:
                _add_crisis_cta_weights(out_ns)
            return out_ns

    if ap_doc is None:
        return None

    for ckey in ("coin_weights", "net_coin_weights"):
        raw_cw = ap_doc.get(ckey)
        if isinstance(raw_cw, Mapping) and raw_cw:
            out_cw: dict[str, float] = {}
            for raw_c, raw_w in raw_cw.items():
                coin = canonicalize_coin(str(raw_c))
                w = _opt_finite_float(raw_w)
                if coin and w is not None and abs(w) > 1e-9:
                    out_cw[coin] = round(out_cw.get(coin, 0.0) + w, 6)
            return out_cw

    if not ap_alloc and not ap_tw:
        return None

    last_eq_map = ap_doc["last_sleeve_equities"] if isinstance(ap_doc.get("last_sleeve_equities"), Mapping) else {}
    out_proj: dict[str, float] = {}
    for folder, coin_map in strategy_positions_usd.items():
        short = folder[3:] if folder.startswith("hl_") else folder
        alloc_usd = _opt_finite_float(ap_alloc.get(short))
        if alloc_usd is None:
            alloc_usd = _opt_finite_float(ap_alloc.get(folder))
        if alloc_usd is None:
            tw = _opt_finite_float(ap_tw.get(short))
            if tw is None:
                tw = _opt_finite_float(ap_tw.get(folder))
            if tw is not None:
                alloc_usd = max(0.0, tw) * eff_eq
        if alloc_usd is None or alloc_usd <= 1e-9:
            continue

        if folder in already_scaled_sleeves:
            scale = 1.0
        else:
            s_doc = _read_json_mapping(root / folder / "state.json")
            s_eq = _opt_finite_float(s_doc.get("equity_usd")) if s_doc is not None else None
            if s_eq is None or s_eq <= 0.0:
                s_eq = _opt_finite_float(last_eq_map.get(short))
            scale = (alloc_usd / s_eq) if (s_eq is not None and s_eq > 0.0) else (alloc_usd / eff_eq)
        for raw_c, raw_v in coin_map.items():
            coin = canonicalize_coin(str(raw_c))
            ntl = _opt_finite_float(raw_v)
            if coin and ntl is not None and abs(ntl) > 1e-9:
                out_proj[coin] = round(out_proj.get(coin, 0.0) + (ntl * scale) / eff_eq, 6)
    _add_crisis_cta_weights(out_proj)
    return out_proj


def _extract_yield_target_sleeve_inputs(
    data_root: Path,
    strategy_positions_usd: Mapping[str, Mapping[str, float]],
    equity_usd: float,
    *,
    now_ms: int | None = None,
) -> tuple[dict[str, float], dict[str, float], set[str]]:
    """Extract honest active sleeve weights, realized/calibrated APRs, and negative-realized sleeves."""
    eq = max(0.0, _safe_float(equity_usd, 0.0))
    if eq <= 0.0:
        return {}, {}, set()

    root = Path(data_root)
    eff_now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    elapsed_hours = _resolve_elapsed_hours(root, eff_now_ms)
    folder_set = set(STRATEGY_STATE_FOLDERS)

    def _canon_sleeve(raw_name: str) -> str:
        s = str(raw_name or "").strip()
        if not s:
            return ""
        if s in folder_set or s.startswith("hl_"):
            return s
        pref = f"hl_{s}"
        return pref if pref in folder_set else s

    sleeve_weights: dict[str, float] = {}
    for strat_id, coin_map in strategy_positions_usd.items():
        if strat_id in _STRESS_ALPHA_STRATEGY_IDS or not isinstance(coin_map, Mapping):
            continue
        gross_usd = sum(abs(_safe_float(v)) for v in coin_map.values())
        if gross_usd > 1e-9:
            # Use true single-leg notional weight so per-leg spread_apr_pct is never doubled by 2x.
            sleeve_weights[str(strat_id)] = gross_usd / eq

    ap_aprs: dict[str, float] = {}
    ap_tier0_apr = 5.0
    ap_hlp_apr = 10.0
    ap_doc = _read_json_mapping(root / "hl_autopilot" / "state.json")
    if ap_doc is not None:
        ap_rt_yt = ap_doc["risk_telemetry"] if isinstance(ap_doc.get("risk_telemetry"), Mapping) else {}
        ap_tier0_apr = max(0.0, _safe_float(ap_rt_yt.get("tier0_lending_apr_pct"), 5.0))
        ap_hlp_apr = max(0.0, _safe_float(ap_rt_yt.get("hlp_reserve_apr_pct"), 10.0))
        raw_ap_sleeves = ap_doc.get("sleeves")
        ap_sleeve_items: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(raw_ap_sleeves, Mapping):
            ap_sleeve_items = [(str(k), v) for k, v in raw_ap_sleeves.items() if isinstance(v, Mapping)]
        elif isinstance(raw_ap_sleeves, list):
            ap_sleeve_items = [
                (str(item.get("name") or ""), item)
                for item in raw_ap_sleeves
                if isinstance(item, Mapping) and str(item.get("name") or "").strip()
            ]
        for raw_name, s_info in ap_sleeve_items:
            canon = _canon_sleeve(raw_name)
            if not canon:
                continue
            for key in ("expected_apr_pct", "apr_pct", "net_apr_pct", "net_deposit_apr_pct"):
                v = _opt_finite_float(s_info.get(key))
                if v is not None:
                    ap_aprs[canon] = v
                    break

        ap_weights = ap_doc["target_weights"] if isinstance(ap_doc.get("target_weights"), Mapping) else {}
        for raw_name, raw_w in ap_weights.items():
            low = str(raw_name or "").strip().lower()
            if any(tok in low for tok in _YIELD_RESERVE_TOKENS):
                continue
            w = _opt_finite_float(raw_w)
            if w is None or w <= 0.0:
                continue
            canon = _canon_sleeve(str(raw_name))
            if canon and canon not in _STRESS_ALPHA_STRATEGY_IDS and canon not in sleeve_weights:
                sleeve_weights[canon] = w

    sleeve_expected_apr_pct: dict[str, float] = {}
    negative_realized_sleeves: set[str] = set()
    internal_res_apr_by_folder: dict[str, float] = {}
    for folder in STRATEGY_STATE_FOLDERS:
        doc = _read_json_mapping(root / folder / "state.json")
        explicit_apr: float | None = None
        explicit_key: str = ""
        carry_apr: float | None = None
        realized_apr: float | None = None
        sleeve_internal_res_apr = 0.0
        if doc is not None:
            has_open_pos = bool(_iter_position_entries(doc.get("positions")))
            apr_keys = (
                "expected_apr_pct",
                "apr_pct",
                "net_apr_pct",
                "net_deposit_apr_pct",
                "annualized_return_pct",
                *(("blended_portfolio_apr_pct",) if has_open_pos else ()),
            )
            for key in apr_keys:
                v = _opt_finite_float(doc.get(key))
                if v is not None:
                    explicit_apr = v
                    explicit_key = key
                    break

            eq_val = _opt_finite_float(doc.get("equity_usd"))
            orig_start_val = _opt_finite_float(doc.get("starting_capital_usd"))
            start_val = orig_start_val
            eff_elapsed_h = elapsed_hours
            epoch_switched = False
            epoch_tick_count = 0
            # Compute overlapping internal reserve/idle yield so baseline_active_sleeves stays
            # strictly excess active carry/alpha without double-counting yield_stack_collateral_base.
            if eq_val is not None and eq_val > 0.0:
                s_swept_u = max(
                    0.0,
                    _safe_float(doc.get("swept_treasury_usd"), 0.0),
                    _safe_float(doc.get("swept_to_treasury_usd"), 0.0),
                    _safe_float(doc.get("pooled_treasury_usd"), 0.0),
                    _safe_float(doc.get("tier0_reserve_usd"), 0.0),
                )
                s_hlp_u = max(0.0, _safe_float(doc.get("hlp_reserve_usd"), 0.0))
                s_swept_sh = min(1.0, s_swept_u / eq_val)
                s_hlp_sh = min(max(0.0, 1.0 - s_swept_sh), s_hlp_u / eq_val)
                s_res_r = max(
                    0.0,
                    _safe_float(
                        doc.get("reserve_apr_pct"),
                        _safe_float(
                            doc.get("idle_reserve_apr_pct"),
                            _safe_float(doc.get("treasury_lending_apr_pct"), ap_tier0_apr),
                        ),
                    ),
                )
                s_rt_doc = doc["risk_telemetry"] if isinstance(doc.get("risk_telemetry"), Mapping) else {}
                s_hlp_r = max(0.0, _safe_float(s_rt_doc.get("hlp_apr_pct"), ap_hlp_apr))
                sleeve_internal_res_apr = s_swept_sh * s_res_r + s_hlp_sh * s_hlp_r
                internal_res_apr_by_folder[folder] = sleeve_internal_res_apr
            cur_cfg_h = str(doc.get("config_hash") or "").strip()
            t_pq = root / folder / "ticks.parquet"
            if cur_cfg_h and t_pq.is_file():
                try:
                    import pandas as _pd

                    t_df = _pd.read_parquet(t_pq)
                    if t_df is not None and not t_df.empty and "config_hash" in t_df.columns and "equity_usd" in t_df.columns:
                        ts_c = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in t_df.columns), None)
                        if ts_c is not None:
                            t_df = t_df.sort_values(ts_c)
                        h_list = t_df["config_hash"].fillna("").astype(str).str.strip().tolist()
                        h_dist = {h for h in h_list if h}
                        # Ignore per-tick dynamic-parameter hash churn (e.g., carry sleeves hashing live borrow/FX rates).
                        is_churning = False
                        if len(h_list) >= 6:
                            tail_h = h_list[-min(len(h_list), 20) :]
                            tail_trans = sum(1 for i in range(1, len(tail_h)) if tail_h[i] != tail_h[i - 1])
                            if tail_trans / max(1, len(tail_h) - 1) >= 0.45:
                                is_churning = True
                        if (not is_churning) and len(h_dist) > 1 and cur_cfg_h in h_dist:
                            s_idx = len(h_list)
                            while s_idx > 0 and h_list[s_idx - 1] == cur_cfg_h:
                                s_idx -= 1
                            if 0 < s_idx < len(h_list):
                                ep_df = t_df.iloc[s_idx:]
                                ep_eq = _pd.to_numeric(ep_df["equity_usd"], errors="coerce").dropna()
                                ep_eq = ep_eq[ep_eq > 0.0]
                                epoch_tick_count = len(ep_eq)
                                if epoch_tick_count >= 1:
                                    epoch_switched = True
                                    start_val = float(ep_eq.iloc[0])
                                    if ts_c is not None:
                                        ep_ts = _pd.to_numeric(ep_df[ts_c], errors="coerce").dropna()
                                        if len(ep_ts) >= 2:
                                            eff_elapsed_h = max(1.0, (float(ep_ts.iloc[-1]) - float(ep_ts.iloc[0])) / 3_600_000.0)
                                        else:
                                            eff_elapsed_h = 0.0
                except Exception:
                    pass
            if eq_val is not None and start_val is not None and start_val > 0.0:
                cum_int_res_usd = sum(
                    max(0.0, _safe_float(doc.get(rk), 0.0))
                    for rk in (
                        "cum_idle_yield_usd",
                        "cum_idle_reserve_yield_usd",
                        "cum_tier0_lending_yield_usd",
                        "cum_hlp_yield_usd",
                        "cum_hlp_savings_yield_usd",
                        "cum_collateral_yield_usd",
                    )
                )
                if epoch_switched and epoch_tick_count < 2:
                    # Brand-new config_hash epoch with a single tick (0 elapsed hours): no realized
                    # return observation yet, so leave realized_apr=None to allow calibrated signal fallback.
                    realized_apr = None
                elif (
                    epoch_switched
                    and eff_elapsed_h < 24.0
                    and eq_val < start_val
                    and orig_start_val is not None
                    and orig_start_val > 0.0
                    and eq_val >= orig_start_val
                ):
                    # Sub-day noise dip inside a freshly tagged epoch of an overall-profitable sleeve:
                    # avoid extrapolating <24h of normal intraday vol into a large negative APR.
                    strip_u = cum_int_res_usd if cum_int_res_usd > 0.0 else (
                        orig_start_val * (sleeve_internal_res_apr / 100.0) * (elapsed_hours / 8760.0)
                    )
                    ret_pct = (((eq_val - strip_u) / orig_start_val) - 1.0) * 100.0
                    shrunk_apr = ret_pct * (8760.0 / (elapsed_hours + 720.0))
                    realized_apr = max(-35.0, min(35.0, shrunk_apr))
                else:
                    if epoch_switched:
                        strip_u = start_val * (sleeve_internal_res_apr / 100.0) * (eff_elapsed_h / 8760.0)
                    else:
                        strip_u = cum_int_res_usd if cum_int_res_usd > 0.0 else (
                            start_val * (sleeve_internal_res_apr / 100.0) * (eff_elapsed_h / 8760.0)
                        )
                    ret_pct = (((eq_val - strip_u) / start_val) - 1.0) * 100.0
                    # Bayesian posterior mean under 30d (720h) zero-mean prior; capped to [-35%, +35%]
                    shrunk_apr = ret_pct * (8760.0 / (eff_elapsed_h + 720.0))
                    realized_apr = max(-35.0, min(35.0, shrunk_apr))
                    if eq_val < start_val - 1e-6:
                        negative_realized_sleeves.add(folder)
            for skey in ("sharpe", "rolling_sharpe", "live_sharpe", "sharpe_30d", "sharpe_ex_outliers"):
                sv = _opt_finite_float(doc.get(skey))
                if sv is not None and sv < 0.0:
                    negative_realized_sleeves.add(folder)
                    break

            signal_apr: float | None = None
            if explicit_apr is None and realized_apr is None and folder not in negative_realized_sleeves and has_open_pos:
                sig_meta_doc = doc["last_signal_meta"] if isinstance(doc.get("last_signal_meta"), Mapping) else {}
                raw_ab_map = (
                    sig_meta_doc["alpha_bps_by_coin"]
                    if isinstance(sig_meta_doc.get("alpha_bps_by_coin"), Mapping)
                    else {}
                )
                if raw_ab_map:
                    h_sig = 6.0 if bool(sig_meta_doc.get("used_rl_alpha_ensemble", False)) else 12.0
                    # Conservative 0.5x live realization/turnover haircut on signal alpha_bps, capped at 35%.
                    w_sig_sum, apr_sig_sum = 0.0, 0.0
                    for pk, pos in _iter_position_entries(doc.get("positions")):
                        sym_p = _canon_hl_symbol(pos.get("coin") or pos.get("symbol") or pk)
                        ab_v = _opt_finite_float(raw_ab_map.get(sym_p) or raw_ab_map.get(pk))
                        if ab_v is None or abs(ab_v) <= 1e-9:
                            continue
                        p_ntl = abs(
                            _safe_float(
                                pos.get("signed_notional_usd"),
                                _safe_float(pos.get("notional_usd"), 1.0),
                            )
                        )
                        w_i = p_ntl if p_ntl > 1e-9 else 1.0
                        ann_sig = min(35.0, 0.5 * abs(ab_v) * min(120.0, 8760.0 / h_sig) / 100.0)
                        w_sig_sum += w_i
                        apr_sig_sum += w_i * ann_sig
                    if w_sig_sum > 1e-9:
                        signal_apr = round(apr_sig_sum / w_sig_sum, 4)

            if explicit_apr is None or explicit_key == "blended_portfolio_apr_pct":
                w_sum, apr_w_sum = 0.0, 0.0
                for _pk, pos in _iter_position_entries(doc.get("positions")):
                    p_apr: float | None = None
                    for pkey in (
                        "net_apr_pct",
                        "expected_apr_pct",
                        "net_deposit_apr_pct",
                        "funding_apr_pct",
                        "ewma_spread_apr_pct",
                        "live_spread_apr_pct",
                        "entry_spread_apr_pct",
                    ):
                        pv = _opt_finite_float(pos.get(pkey))
                        if pv is not None:
                            p_apr = pv
                            break
                    if p_apr is not None:
                        p_ntl = abs(
                            _safe_float(
                                pos.get("signed_notional_usd"),
                                _safe_float(
                                    pos.get("perp_notional_usd"),
                                    _safe_float(
                                        pos.get("notional_usd"),
                                        _safe_float(pos.get("leg_notional_usd"), 1.0),
                                    ),
                                ),
                            )
                        )
                        w_i = p_ntl if p_ntl > 1e-9 else 1.0
                        w_sum += w_i
                        apr_w_sum += w_i * p_apr
                if w_sum > 1e-9:
                    carry_apr = apr_w_sum / w_sum

        if explicit_apr is not None and not (explicit_key == "blended_portfolio_apr_pct" and carry_apr is not None):
            sleeve_expected_apr_pct[folder] = round(explicit_apr - sleeve_internal_res_apr, 4)
        elif carry_apr is not None:
            if realized_apr is not None:
                w_real = elapsed_hours / (elapsed_hours + 168.0)
                sleeve_expected_apr_pct[folder] = round((1.0 - w_real) * carry_apr + w_real * realized_apr, 4)
            else:
                sleeve_expected_apr_pct[folder] = round(carry_apr, 4)
        elif realized_apr is not None:
            sleeve_expected_apr_pct[folder] = round(realized_apr, 4)
        elif doc is not None and signal_apr is not None:
            sleeve_expected_apr_pct[folder] = signal_apr
        elif folder in ap_aprs:
            sleeve_expected_apr_pct[folder] = round(ap_aprs[folder] - sleeve_internal_res_apr, 4)

    # Honest Bayesian-shrunk realized APR for Crisis-CTA from Autopilot's cta_state.return_history
    if (
        "crisis_cta" in sleeve_weights
        and "crisis_cta" not in sleeve_expected_apr_pct
        and ap_doc is not None
        and isinstance(ap_doc.get("cta_state"), Mapping)
    ):
        cta_st_yt = ap_doc["cta_state"]
        cta_rh = cta_st_yt.get("return_history")
        if isinstance(cta_rh, list) and cta_rh:
            cta_ret_sum = 0.0
            cta_dt_sum = 0.0
            for item in cta_rh:
                if not isinstance(item, Mapping):
                    continue
                rv = _opt_finite_float(item.get("ret"))
                dv = _opt_finite_float(item.get("dt_h"))
                if rv is not None:
                    cta_ret_sum += rv
                    cta_dt_sum += max(0.05, dv) if dv is not None else 4.0
            if cta_dt_sum >= 6.0:
                cta_shrunk = max(-35.0, min(35.0, (cta_ret_sum * 100.0) * (8760.0 / (cta_dt_sum + 720.0))))
                cta_idle_sh_raw = _opt_finite_float(cta_st_yt.get("idle_collateral_swept_share"))
                cta_lev_yt = min(1.0, max(0.0, _safe_float(cta_st_yt.get("gross_leverage"), 0.0)))
                cta_uninv = max(0.0, 1.0 - cta_lev_yt)
                if cta_idle_sh_raw is not None and cta_idle_sh_raw > 0.0:
                    cta_overlap_apr = min(cta_uninv, cta_idle_sh_raw) * ap_tier0_apr
                elif bool(cta_st_yt.get("collateral_yield_enabled", False)):
                    cta_overlap_apr = min(cta_uninv, 0.90) * ap_tier0_apr
                else:
                    cta_overlap_apr = 0.0
                sleeve_expected_apr_pct["crisis_cta"] = round(cta_shrunk - cta_overlap_apr, 4)

    for canon, apr_val in ap_aprs.items():
        if canon in sleeve_weights and canon not in sleeve_expected_apr_pct:
            sleeve_expected_apr_pct[canon] = round(apr_val - internal_res_apr_by_folder.get(canon, 0.0), 4)

    return sleeve_weights, sleeve_expected_apr_pct, negative_realized_sleeves


def _resolve_default_equity_usd(data_root: Path, *, fallback: float = 250_000.0) -> float:
    """Read live master equity from ``hl_autopilot/state.json -> gross_equity_usd`` (fallback ``250_000.0``)."""
    ap_doc = _read_json_mapping(Path(data_root) / "hl_autopilot" / "state.json")
    if ap_doc is not None:
        for key in ("gross_equity_usd", "equity_usd", "net_equity_usd"):
            val = _opt_finite_float(ap_doc.get(key))
            if val is not None and val >= 1.0:
                return float(val)
    return float(fallback)


def run_unified_portfolio_tick(
    data_root: Path,
    *,
    equity_usd: float | None = None,
    now_ms: int | None = None,
    optimizer_cfg: PortfolioOptimizerConfig | None = None,
    treasury_cfg: CentralTreasuryConfig | None = None,
    registry: InstrumentRegistry | None = None,
    factor_store: FactorStore | None = None,
    eligibility_policy: EligibilityPolicy | None = None,
    promotion_policy: UnifiedPortfolioPromotionPolicy | None = None,
    config_root: Path | None = None,
    smart_autopilot_cfg: SmartAutopilotConfig | None = None,
) -> dict[str, Any]:
    """Run one shadow unified portfolio optimization + Central Treasury sweep tick without mutating legacy state."""
    root = Path(data_root)
    eff_equity_usd = (
        float(equity_usd)
        if equity_usd is not None
        else _resolve_default_equity_usd(root, fallback=250_000.0)
    )
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    state_path = root / "hl_unified_portfolio" / "state.json"
    history_path = root / "hl_unified_portfolio" / "history.jsonl"

    eff_opt_cfg = (
        optimizer_cfg
        if optimizer_cfg is not None
        else build_optimizer_config_from_config(config_root=config_root)
    )
    eff_treasury_cfg = (
        treasury_cfg
        if treasury_cfg is not None
        else build_treasury_config_from_config(config_root=config_root)
    )
    eff_promo_policy = (
        promotion_policy
        if promotion_policy is not None
        else build_unified_portfolio_promotion_policy_from_config(config_root=config_root)
    )
    eff_smart_cfg = (
        smart_autopilot_cfg
        if smart_autopilot_cfg is not None
        else _load_smart_autopilot_config(config_root=config_root)
    )

    reg, fs, snap = _seed_registry_and_factors(
        root,
        now_ms=ts_ms,
        registry=registry,
        factor_store=factor_store,
    )
    prev_positions = _load_previous_shadow_positions(state_path)
    prev_strategy_positions = _load_previous_strategy_positions(state_path)
    raw_intents = collect_strategy_target_intents(root, now_ms=ts_ms)
    intents, autopilot_scaled_sleeves = _scale_intents_by_autopilot_budget(
        raw_intents,
        root,
        equity_usd=eff_equity_usd,
    )
    # Always enforce canonical toxic/illiquid blacklist through InstrumentRegistry; apply full OI/vol/spread
    # thresholds when a hydrated registry snapshot is present.
    has_hydrated_specs = bool(reg.all_specs())
    if eligibility_policy is not None:
        eff_policy = eligibility_policy
    else:
        yaml_elig = build_eligibility_policy_from_config(config_root=config_root)
        eff_policy = (
            yaml_elig
            if has_hydrated_specs
            else replace(
                yaml_elig,
                min_oi_usd=0.0,
                min_day_vol_usd=0.0,
                max_impact_spread_bps=1_000.0,
                require_impact_spread=False,
            )
        )
    stress_blacklist = DEFAULT_SHADOW_BLACKLIST | frozenset(
        str(c).strip().upper() for c in (getattr(eff_policy, "blacklist", None) or ()) if str(c).strip()
    )
    stress_bundle = load_stress_alpha_intents(
        root,
        equity_usd=eff_equity_usd,
        max_total_weight=0.08,
        blacklist=stress_blacklist,
        now_ms=ts_ms,
    )
    if stress_bundle.intents:
        intents.extend(stress_bundle.intents)
    strategies_contributing = sorted({it.strategy_id for it in intents})

    # Smart Autopilot pre-optimization transformation (regime blend, EB, CUSUM, shortfall, RoSM, counterfactual)
    regime_features = _extract_regime_features(root, snap)
    (
        sleeve_metrics,
        shortfall_by_sleeve,
        base_floors,
        deployed_frac_by_sleeve,
        open_positions_by_sleeve,
    ) = _extract_sleeve_smart_inputs(root)
    idle_floor_exempt_sleeves = _resolve_idle_floor_exempt_sleeves(root, now_ms=ts_ms)
    already_cusum_braked_sleeves = _extract_autopilot_cusum_braked_sleeves(root)
    counterfactual_series = _extract_counterfactual_series(root, history_path)
    cov_coins, base_cov = _build_base_covariance_for_smart_autopilot(
        intents,
        prev_positions,
        fs,
        cov_ridge=eff_opt_cfg.cov_ridge,
    )
    isolated_coins = frozenset(
        symbol for symbol, spec in reg.all_specs().items() if spec.only_isolated
    )
    adjusted_intents, blended_cov, smart_eval = transform_intents_with_smart_autopilot(
        intents,
        regime_features=regime_features,
        base_cov=base_cov,
        sleeve_metrics=sleeve_metrics,
        shortfall_bps_by_sleeve=shortfall_by_sleeve,
        base_floors=base_floors,
        deployed_frac_by_sleeve=deployed_frac_by_sleeve,
        open_positions_by_sleeve=open_positions_by_sleeve,
        counterfactual_series=counterfactual_series,
        current_gamma=float(eff_opt_cfg.tc_aversion_gamma),
        current_deadband_pct=float(eff_smart_cfg.counterfactual.base_rebalance_deadband_pct),
        isolated_coins=isolated_coins,
        idle_floor_exempt_sleeves=idle_floor_exempt_sleeves,
        already_cusum_braked_sleeves=already_cusum_braked_sleeves,
        config=eff_smart_cfg,
    )
    reconciled_prev_positions = _reconcile_prev_positions_with_intent_envelope(
        prev_positions,
        adjusted_intents,
        cap_to_intent_notional=bool(eff_opt_cfg.cap_to_intent_notional),
    )
    optimizer = UnifiedPortfolioOptimizer(
        cfg=eff_opt_cfg,
        registry=reg,
        factor_store=fs,
        eligibility_policy=eff_policy,
    )
    opt_res = optimizer.optimize(
        adjusted_intents,
        equity_usd=eff_equity_usd,
        current_positions_usd=reconciled_prev_positions,
        previous_strategy_positions_usd=prev_strategy_positions,
        cov_matrix=blended_cov,
        cov_symbols=cov_coins if blended_cov is not None else None,
        ts_ms=ts_ms,
    )
    strategy_positions_usd = _build_strategy_positions_usd(
        adjusted_intents,
        rejected_symbols=set(opt_res.rejected_intents),
    )
    structural_netting = _compute_structural_netting(adjusted_intents)

    # Recover persisted HLP holdings and active 96h lockup lots from previous unified state
    prev_state_doc = _read_json_mapping(state_path) or {}
    prev_treasury = prev_state_doc["treasury"] if isinstance(prev_state_doc.get("treasury"), Mapping) else {}
    lockup_ms = int(round(max(0.0, float(eff_treasury_cfg.hlp_lockup_hours)) * 3_600_000.0))
    hlp_lots: list[dict[str, Any]] = []
    raw_lots = prev_treasury.get("hlp_lots")
    if isinstance(raw_lots, list):
        for lot in raw_lots:
            if not isinstance(lot, Mapping):
                continue
            amt = _opt_finite_float(lot.get("amount_usd"))
            dep_ts = _opt_finite_float(lot.get("deposited_at_ms"))
            if amt is not None and amt > 1e-6 and dep_ts is not None and dep_ts > 0.0:
                hlp_lots.append({"deposited_at_ms": int(dep_ts), "amount_usd": float(amt)})
    else:
        prev_hlp_v = _opt_finite_float(prev_treasury.get("hlp_vault_usd"))
        prev_obs = _opt_finite_float(prev_state_doc.get("observed_at_ms"))
        if prev_hlp_v is not None and prev_hlp_v > 1e-6:
            hlp_lots.append({"deposited_at_ms": int(prev_obs if prev_obs and prev_obs > 0.0 else ts_ms), "amount_usd": float(prev_hlp_v)})
    prev_hlp_usd = sum(float(lot["amount_usd"]) for lot in hlp_lots)
    prev_hlp_locked_usd = sum(
        float(lot["amount_usd"])
        for lot in hlp_lots
        if lockup_ms > 0 and (ts_ms - int(lot["deposited_at_ms"])) < lockup_ms
    )
    prev_hlp_24h_inflow_usd = sum(
        float(lot["amount_usd"])
        for lot in hlp_lots
        if 0 <= (ts_ms - int(lot["deposited_at_ms"])) < 86_400_000
    )

    treasury = CentralTreasuryEngine(cfg=eff_treasury_cfg, registry=reg)
    alloc = treasury.allocate(
        equity_usd=eff_equity_usd,
        net_positions_usd=opt_res.target_notionals_usd,
        current_hlp_usd=prev_hlp_usd,
        hlp_locked_usd=prev_hlp_locked_usd,
        hlp_recent_24h_inflow_usd=prev_hlp_24h_inflow_usd,
        data_root=root,
        now_ms=ts_ms,
    )
    target_hlp_usd = max(0.0, float(alloc.hlp_vault_usd))
    updated_hlp_lots: list[dict[str, Any]] = [dict(lot) for lot in hlp_lots]
    if target_hlp_usd > prev_hlp_usd + 1e-4:
        updated_hlp_lots.append({"deposited_at_ms": int(ts_ms), "amount_usd": round(target_hlp_usd - prev_hlp_usd, 2)})
    elif target_hlp_usd < prev_hlp_usd - 1e-4:
        to_redeem = prev_hlp_usd - target_hlp_usd
        # Redeem oldest unlocked lots first (FIFO), then locked only if forced
        next_lots: list[dict[str, Any]] = []
        for lot in sorted(updated_hlp_lots, key=lambda x: int(x["deposited_at_ms"])):
            amt = float(lot["amount_usd"])
            is_locked = lockup_ms > 0 and (ts_ms - int(lot["deposited_at_ms"])) < lockup_ms
            if not is_locked and to_redeem > 1e-6:
                take = min(amt, to_redeem)
                amt -= take
                to_redeem -= take
            if amt > 1e-4:
                next_lots.append({"deposited_at_ms": int(lot["deposited_at_ms"]), "amount_usd": round(amt, 2)})
        updated_hlp_lots = next_lots
    post_hlp_locked_usd = sum(
        float(lot["amount_usd"])
        for lot in updated_hlp_lots
        if lockup_ms > 0 and (ts_ms - int(lot["deposited_at_ms"])) < lockup_ms
    )

    shadow_exec = _simulate_shadow_paper_execution(
        opt_res=opt_res,
        snap=snap,
        registry=reg,
        factor_store=fs,
        equity_usd=eff_equity_usd,
        now_ms=ts_ms,
        state_path=root / "hl_unified_portfolio" / "shadow_exec_state.json",
        data_root=root,
    )

    sleeve_weights, sleeve_expected_apr_pct, negative_realized_sleeves = _extract_yield_target_sleeve_inputs(
        root,
        strategy_positions_usd,
        float(opt_res.equity_usd),
        now_ms=ts_ms,
    )
    # Fallback annualized APR from active strategy intents ONLY when neither realized/carry APR
    # nor negative realized Sharpe/equity is observed for that sleeve.
    intent_apr_num: dict[str, float] = {}
    intent_apr_den: dict[str, float] = {}
    for it in adjusted_intents:
        sid = str(it.strategy_id or "")
        if sid in _STRESS_ALPHA_STRATEGY_IDS or sid in negative_realized_sleeves:
            continue
        ntl = abs(float(it.target_signed_notional_usd))
        if ntl <= 1e-6:
            continue
        h_hrs = max(1.0, float(it.horizon_hours))
        # Conservative annualized alpha (capped at 35% per sleeve to prevent noisy short-horizon extrapolation)
        ann_apr = min(35.0, abs(float(it.alpha_bps)) * min(120.0, 8760.0 / h_hrs) / 100.0)
        intent_apr_num[sid] = intent_apr_num.get(sid, 0.0) + ntl * ann_apr
        intent_apr_den[sid] = intent_apr_den.get(sid, 0.0) + ntl
    for sid, den in intent_apr_den.items():
        if den > 1e-6 and sid not in sleeve_expected_apr_pct:
            sleeve_expected_apr_pct[sid] = round(intent_apr_num[sid] / den, 4)

    existing_history = _load_shadow_history(history_path)
    netting_turnover_ratio = _estimate_netting_turnover_ratio(root, structural_netting, existing_history)
    swept_idle_usd = max(
        0.0,
        float(alloc.tier0_lending_usd) + float(alloc.yield_stack_usd) + float(alloc.hlp_vault_usd),
    )
    eff_collateral_usd = swept_idle_usd
    eff_collateral_apr_pct = float(alloc.blended_idle_apr_pct)
    # Include honest post-haircut yield-bearing margin collateral (USDH/sUSDe) on CentralTreasury's
    # locked required_margin_usd when Autopilot reports yield_bearing_margin_enabled=True.
    req_margin_usd = max(0.0, float(alloc.required_margin_usd))
    if req_margin_usd > 1e-6:
        ap_doc_ce = _read_json_mapping(root / "hl_autopilot" / "state.json")
        rt_ce = ap_doc_ce.get("risk_telemetry") if isinstance(ap_doc_ce, Mapping) else None
        cap_eff = rt_ce.get("capital_efficiency") if isinstance(rt_ce, Mapping) else None
        if isinstance(cap_eff, Mapping) and bool(cap_eff.get("yield_bearing_margin_enabled", False)):
            margin_yield_apr = max(0.0, min(15.0, _safe_float(cap_eff.get("blended_margin_yield_apr_pct"), 0.0)))
            if margin_yield_apr > 0.0:
                tot_coll_usd = swept_idle_usd + req_margin_usd
                if tot_coll_usd > 1e-6:
                    eff_collateral_apr_pct = (
                        swept_idle_usd * float(alloc.blended_idle_apr_pct) + req_margin_usd * margin_yield_apr
                    ) / tot_coll_usd
                    eff_collateral_usd = tot_coll_usd
    swept_idle_weight = (eff_collateral_usd / float(opt_res.equity_usd)) if float(opt_res.equity_usd) > 0.0 else 0.0
    raw_freed_idle_weight = max(
        0.0,
        _safe_float((smart_eval.idle_floor_release or {}).get("released_total_weight"), 0.0),
    )
    # CentralTreasuryEngine.allocate() already sweeps all post-optimization free collateral, so
    # released idle floors are a subset of swept_idle_weight rather than an additional pool.
    # Decompose swept_idle_weight into (baseline_yield_stack + eff_freed_idle) with zero double-counting.
    eff_freed_idle_weight = min(raw_freed_idle_weight, swept_idle_weight)
    base_yield_stack_weight = max(0.0, swept_idle_weight - eff_freed_idle_weight)
    eff_yt_cfg = build_yield_target_config_from_config(config_root=config_root)
    yield_target = evaluate_portfolio_yield_target(
        equity_usd=float(opt_res.equity_usd),
        sleeve_weights=sleeve_weights,
        sleeve_expected_apr_pct=sleeve_expected_apr_pct,
        yield_stack_weight=base_yield_stack_weight,
        yield_stack_apr_pct=eff_collateral_apr_pct,
        freed_idle_weight=eff_freed_idle_weight,
        idle_base_apr_pct=0.0,
        reallocation_target_apr_pct=eff_collateral_apr_pct,
        opposing_sleeve_flow_usd=_safe_float(structural_netting.get("opposing_sleeve_flow_usd"), 0.0),
        netting_turnover_ratio=netting_turnover_ratio,
        stress_alpha_bundle=stress_bundle,
        config=YieldTargetConfig(
            target_net_apy_pct=eff_yt_cfg.target_net_apy_pct,
            max_gross_leverage=max(2.0, float(eff_opt_cfg.max_gross_leverage)),
            assumed_rebalances_per_year=eff_yt_cfg.assumed_rebalances_per_year,
            one_way_cost_bps=float(eff_opt_cfg.default_one_way_cost_bps),
        ),
    )
    autopilot_weights = _load_autopilot_coin_weights(
        root,
        equity_usd=float(opt_res.equity_usd),
        strategy_positions_usd=strategy_positions_usd,
        already_scaled_sleeves=autopilot_scaled_sleeves,
    )

    live_build_sha: str | None = None
    for _env_k in ("HL_BUILD_SHA", "GIT_SHA", "SOURCE_COMMIT"):
        _env_v = os.environ.get(_env_k, "").strip()
        if _env_v:
            live_build_sha = _env_v
            break
    deploy_epoch_doc = _read_json_mapping(root / "deploy_epoch.json")
    deploy_epoch_cutoff_ms: int | None = None
    if deploy_epoch_doc is not None:
        if not live_build_sha:
            _ep_sha = str(deploy_epoch_doc.get("build_sha") or "").strip()
            if _ep_sha:
                live_build_sha = _ep_sha
        _ep_cut = _opt_finite_float(deploy_epoch_doc.get("cutoff_ms"))
        if _ep_cut is not None and _ep_cut > 0.0:
            deploy_epoch_cutoff_ms = int(_ep_cut)

    state: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "equity_usd": round(float(opt_res.equity_usd), 2),
        "intents_count": len(adjusted_intents),
        "strategies_contributing": strategies_contributing,
        "target_weights": {k: round(float(v), 6) for k, v in sorted(opt_res.target_weights.items())},
        "target_notionals_usd": {k: round(float(v), 2) for k, v in sorted(opt_res.target_notionals_usd.items())},
        "strategy_positions_usd": strategy_positions_usd,
        "net_deltas_usd": {k: round(float(v), 2) for k, v in sorted(opt_res.net_deltas_usd.items())},
        "gross_intent_flow_usd": round(float(opt_res.gross_intent_flow_usd), 2),
        "net_delta_flow_usd": round(float(opt_res.net_delta_flow_usd), 2),
        "pretrade_netting_efficiency_pct": round(float(opt_res.pretrade_netting_efficiency_pct), 4),
        "estimated_fee_savings_usd": round(float(opt_res.estimated_fee_savings_usd), 4),
        "structural_netting": structural_netting,
        "net_dollar_frac": round(float(opt_res.net_dollar_frac), 6),
        "net_btc_beta": round(float(opt_res.net_btc_beta), 6),
        "gross_leverage": round(float(opt_res.gross_leverage), 6),
        "rejected_intents": dict(sorted(opt_res.rejected_intents.items())),
        "solve_ms": round(float(opt_res.solve_ms), 4),
        "converged": bool(opt_res.converged),
        "treasury": {
            "required_margin_usd": round(float(alloc.required_margin_usd), 2),
            "free_collateral_usd": round(float(alloc.free_collateral_usd), 2),
            "tier0_lending_usd": round(float(alloc.tier0_lending_usd), 2),
            "yield_stack_usd": round(float(alloc.yield_stack_usd), 2),
            "hlp_vault_usd": round(float(alloc.hlp_vault_usd), 2),
            "hlp_locked_usd": round(float(post_hlp_locked_usd), 2),
            "hlp_lots": updated_hlp_lots,
            "unswept_cash_pct": round(float(alloc.unswept_cash_pct), 6),
            "hlp_weight": round(float(alloc.weights.get("hlp_vault", 0.0)), 6),
            "blended_idle_apr_pct": round(float(alloc.blended_idle_apr_pct), 4),
            "blended_total_apr_pct": round(float(alloc.blended_total_apr_pct), 4),
        },
        "shadow_execution": shadow_exec,
        "smart_autopilot": smart_eval.to_dict(),
        "stress_alpha": stress_bundle.to_dict(),
        "yield_target": yield_target.to_dict(),
        "build_sha": live_build_sha,
    }
    if deploy_epoch_cutoff_ms is not None:
        state["deploy_epoch_cutoff_ms"] = deploy_epoch_cutoff_ms
    if autopilot_weights is not None:
        state["autopilot_weights"] = autopilot_weights
    history_rows = _append_shadow_history(history_path, state)
    verdict = evaluate_unified_portfolio_promotion_gate(
        state,
        history_rows=history_rows,
        policy=eff_promo_policy,
    )
    state["promotion_gate"] = verdict.to_dict()
    _atomic_write_json(state_path, state)
    return state


_DEFAULT_OPT_CFG = build_optimizer_config_from_config()
_DEFAULT_TREASURY_CFG = build_treasury_config_from_config()


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("data/paper"),
        "--data-root",
        help="Paper data root directory containing legacy strategy folders",
    ),
    equity_usd: float | None = typer.Option(
        None,
        "--equity-usd",
        min=1.0,
        help="Unified portfolio shadow desk equity in USD (default: hl_autopilot/state.json gross_equity_usd, fallback 250000)",
    ),
    max_coin_weight: float = typer.Option(
        _DEFAULT_OPT_CFG.max_coin_weight,
        "--max-coin-weight",
        min=0.01,
        max=1.0,
        help="Per-instrument absolute weight cap",
    ),
    max_gross_leverage: float = typer.Option(
        _DEFAULT_OPT_CFG.max_gross_leverage,
        "--max-gross-leverage",
        min=0.05,
        help="Gross leverage cap",
    ),
    max_net_dollar_frac: float = typer.Option(
        _DEFAULT_OPT_CFG.max_net_dollar_frac,
        "--max-net-dollar-frac",
        min=0.0,
        help="Maximum absolute net dollar exposure fraction",
    ),
    max_net_beta: float = typer.Option(
        _DEFAULT_OPT_CFG.max_net_beta,
        "--max-net-beta",
        min=0.0,
        help="Maximum absolute net BTC beta",
    ),
    min_trade_notional_usd: float = typer.Option(
        _DEFAULT_OPT_CFG.min_trade_notional_usd,
        "--min-trade-notional-usd",
        min=0.0,
        help="Minimum trade delta notional USD (dust filter)",
    ),
    max_hlp_weight: float = typer.Option(
        _DEFAULT_TREASURY_CFG.max_hlp_weight,
        "--max-hlp-weight",
        min=0.0,
        max=0.05,
        help="HLP reserve weight cap (hard-capped at 0.05)",
    ),
) -> None:
    base_opt_cfg = build_optimizer_config_from_config()
    opt_cfg = replace(
        base_opt_cfg,
        max_coin_weight=float(max_coin_weight),
        max_gross_leverage=float(max_gross_leverage),
        max_net_dollar_frac=float(max_net_dollar_frac),
        max_net_beta=float(max_net_beta),
        min_trade_notional_usd=float(min_trade_notional_usd),
    )
    treasury_cfg = replace(
        build_treasury_config_from_config(),
        max_hlp_weight=float(max_hlp_weight),
    )
    state = run_unified_portfolio_tick(
        data_root,
        equity_usd=float(equity_usd) if equity_usd is not None else None,
        optimizer_cfg=opt_cfg,
        treasury_cfg=treasury_cfg,
    )
    typer.echo(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
