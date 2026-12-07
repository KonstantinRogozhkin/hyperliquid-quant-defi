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
)
from hl_quant.execution_core import ExecutionCore, PaperL2QueueAdapter  # noqa: E402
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
            it = _make_intent(
                strategy_id=folder,
                raw_symbol=raw_sym,
                signed_notional_usd=signed_ntl,
                pos=pos,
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


def _simulate_shadow_paper_execution(
    *,
    opt_res: Any,
    snap: Any,
    registry: InstrumentRegistry,
    factor_store: FactorStore,
    equity_usd: float,
    now_ms: int,
) -> dict[str, Any]:
    if snap is None or not snap.books_by_coin:
        return {"enabled": False, "reason": "no_market_snapshot", "orders_planned": 0, "fills_count": 0}

    target_weights = to_execution_target_weights(opt_res)
    books = {c: bk.to_l2_top_book() for c, bk in snap.books_by_coin.items()}
    actionable_weights = {c: w for c, w in target_weights.items() if c in books and abs(w) > 1e-12}
    if not actionable_weights:
        return {"enabled": True, "reason": "no_matching_books", "orders_planned": 0, "fills_count": 0}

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

    adapter = PaperL2QueueAdapter(
        initial_equity_usd=equity_usd,
        meta=meta,
        strategy_id="unified_portfolio_shadow",
    )
    adapter.update_books(books)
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
        cycle_id=f"up_shadow_{now_ms}",
        now_ms=now_ms,
    )
    return {
        "enabled": True,
        "orders_planned": len(summary.get("orders") or ()),
        "placed_count": int(summary.get("placed_count") or 0),
        "fills_count": len(adapter.fills),
        "equity_usd": round(float(adapter.equity_usd), 2),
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
    rows = _load_shadow_history(history_path)
    compact_row: dict[str, Any] = {
        "observed_at_ms": state.get("observed_at_ms"),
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
    rows.append(compact_row)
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


def run_unified_portfolio_tick(
    data_root: Path,
    *,
    equity_usd: float = 250_000.0,
    now_ms: int | None = None,
    optimizer_cfg: PortfolioOptimizerConfig | None = None,
    treasury_cfg: CentralTreasuryConfig | None = None,
    registry: InstrumentRegistry | None = None,
    factor_store: FactorStore | None = None,
    eligibility_policy: EligibilityPolicy | None = None,
    promotion_policy: UnifiedPortfolioPromotionPolicy | None = None,
    config_root: Path | None = None,
) -> dict[str, Any]:
    """Run one shadow unified portfolio optimization + Central Treasury sweep tick without mutating legacy state."""
    root = Path(data_root)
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

    reg, fs, snap = _seed_registry_and_factors(
        root,
        now_ms=ts_ms,
        registry=registry,
        factor_store=factor_store,
    )
    prev_positions = _load_previous_shadow_positions(state_path)
    prev_strategy_positions = _load_previous_strategy_positions(state_path)
    intents = collect_strategy_target_intents(root, now_ms=ts_ms)
    strategies_contributing = sorted({it.strategy_id for it in intents})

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
    optimizer = UnifiedPortfolioOptimizer(
        cfg=eff_opt_cfg,
        registry=reg,
        factor_store=fs,
        eligibility_policy=eff_policy,
    )
    opt_res = optimizer.optimize(
        intents,
        equity_usd=float(equity_usd),
        current_positions_usd=prev_positions,
        previous_strategy_positions_usd=prev_strategy_positions,
        ts_ms=ts_ms,
    )
    strategy_positions_usd = _build_strategy_positions_usd(
        intents,
        rejected_symbols=set(opt_res.rejected_intents),
    )
    structural_netting = _compute_structural_netting(intents)

    treasury = CentralTreasuryEngine(cfg=eff_treasury_cfg, registry=reg)
    alloc = treasury.allocate(
        equity_usd=float(equity_usd),
        net_positions_usd=opt_res.target_notionals_usd,
        data_root=root,
        now_ms=ts_ms,
    )

    shadow_exec = _simulate_shadow_paper_execution(
        opt_res=opt_res,
        snap=snap,
        registry=reg,
        factor_store=fs,
        equity_usd=float(equity_usd),
        now_ms=ts_ms,
    )

    state: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "equity_usd": round(float(opt_res.equity_usd), 2),
        "intents_count": len(intents),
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
            "unswept_cash_pct": round(float(alloc.unswept_cash_pct), 6),
            "hlp_weight": round(float(alloc.weights.get("hlp_vault", 0.0)), 6),
            "blended_idle_apr_pct": round(float(alloc.blended_idle_apr_pct), 4),
            "blended_total_apr_pct": round(float(alloc.blended_total_apr_pct), 4),
        },
        "shadow_execution": shadow_exec,
    }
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
    equity_usd: float = typer.Option(
        250_000.0,
        "--equity-usd",
        min=1.0,
        help="Unified portfolio shadow desk equity in USD",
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
        equity_usd=float(equity_usd),
        optimizer_cfg=opt_cfg,
        treasury_cfg=treasury_cfg,
    )
    typer.echo(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
