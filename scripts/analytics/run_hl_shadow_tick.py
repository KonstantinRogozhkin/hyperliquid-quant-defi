#!/usr/bin/env python3
"""Run ShadowRunner + ParameterStore + ForwardJudgePromoter evaluation or rollback (ADR-002).

Decouples tunable strategy parameter bundles from ``build_sha`` deployments so shadow testing,
statistical promotion, and atomic rollback NEVER reset ``Forward Judge`` deploy epochs or mutate
security-protected execution/risk settings.
Persists atomic reports to ``<data-root>/hl_shadow/report.json``.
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

from hl_quant.common.config_loader import build_promotion_policy_from_config  # noqa: E402
from hl_quant.execution_core import L2TopBook  # noqa: E402
from hl_quant.hl_testnet_executor import AssetSpec  # noqa: E402
from hl_quant.instrument_registry import InstrumentRegistry  # noqa: E402
from hl_quant.market_data_bus import (  # noqa: E402
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.shadow_runner import (  # noqa: E402
    ForwardJudgePromoter,
    ParameterBundle,
    ParameterStore,
    PromotionPolicy,
    ShadowRunner,
    SignalCallback,
)

app = typer.Typer(add_completion=False, help=__doc__)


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


def _report_path(data_root: Path) -> Path:
    return Path(data_root) / "hl_shadow" / "report.json"


def _checkpoint_path(data_root: Path) -> Path:
    return Path(data_root) / "hl_shadow" / "runner_state.json"


def _default_build_sha() -> str:
    for env_key in ("HL_BUILD_SHA", "GIT_SHA", "SOURCE_COMMIT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return "local"


def _resolve_live_build_sha(data_root: Path, *, fallback: str = "") -> str:
    for env_key in ("HL_BUILD_SHA", "GIT_SHA", "SOURCE_COMMIT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    de = _read_json_mapping(Path(data_root) / "deploy_epoch.json")
    if de is not None:
        epoch_sha = str(de.get("build_sha") or "").strip()
        if epoch_sha:
            return epoch_sha
    fb = str(fallback or "").strip()
    return fb if fb else "local"


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return dict(raw) if isinstance(raw, Mapping) else None


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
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


def _extract_finite_weights(raw: Any, *, max_abs: float = 1.0) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for coin, val in raw.items():
        w = _opt_finite_float(val)
        c = str(coin or "").strip()
        if c and w is not None and abs(w) > 1e-6:
            clipped = max(-max_abs, min(max_abs, w))
            out[c] = round(clipped, 6)
    return out


def _read_autopilot_ticks_stats(data_root: Path) -> dict[str, Any]:
    ticks_path = Path(data_root) / "hl_autopilot" / "ticks.parquet"
    if not ticks_path.is_file():
        return {}
    try:
        import pandas as pd

        df = pd.read_parquet(ticks_path)
    except Exception:
        return {}
    if df is None or df.empty:
        return {}

    stats: dict[str, Any] = {"autopilot_ticks": int(len(df))}
    ts_col = next((c for c in ("tick_ms", "ts_ms", "timestamp_ms") if c in df.columns), None)
    if ts_col is not None:
        ts_vals = [v for raw_v in df[ts_col].tolist() if (v := _opt_finite_float(raw_v)) is not None and v > 0.0]
        if len(ts_vals) >= 2:
            stats["autopilot_observed_hours"] = round((max(ts_vals) - min(ts_vals)) / 3_600_000.0, 4)

    eq_col = next((c for c in ("net_equity_usd", "equity_usd") if c in df.columns), None)
    if eq_col is not None:
        eq_vals = [v for raw_v in df[eq_col].tolist() if (v := _opt_finite_float(raw_v)) is not None and v > 0.0]
        if eq_vals:
            stats["autopilot_equity_usd"] = round(eq_vals[-1], 2)
            if len(eq_vals) >= 2:
                stats["autopilot_net_return_pct"] = round(((eq_vals[-1] / eq_vals[0]) - 1.0) * 100.0, 4)
    return stats


def discover_live_shadow_candidates(
    data_root: Path,
    *,
    strategy_id: str,
    build_sha: str,
    ts_ms: int,
) -> tuple[list[ParameterBundle], dict[str, dict[str, Any]]]:
    """Auto-construct live shadow candidate bundles from local read-only paper artifacts.

    Discovers:
    - ``unified_portfolio_smart_v2`` from ``hl_unified_portfolio/history.jsonl`` (or ``state.json``)
      plus ``hl_autopilot/ticks.parquet`` telemetry;
    - ``xs_meta_netted_v2`` from ``hl_xs_meta_combiner/state.json``.

    Returns empty lists/dicts when neither artifact exists under ``data_root``.
    """
    root = Path(data_root)
    bundles: list[ParameterBundle] = []
    live_stats: dict[str, dict[str, Any]] = {}

    # 1. Unified Portfolio Smart v2 candidate
    up_hist = _read_jsonl_rows(root / "hl_unified_portfolio" / "history.jsonl")
    up_state = _read_json_mapping(root / "hl_unified_portfolio" / "state.json")
    if up_hist or up_state is not None:
        up_weights = _extract_finite_weights((up_state or {}).get("target_weights"))
        if not up_weights and up_hist:
            up_weights = _extract_finite_weights(up_hist[-1].get("target_weights"))

        up_params: dict[str, Any] = {
            "source": "hl_unified_portfolio",
            "mode": "unified_portfolio_smart_v2",
        }

        ts_vals = [
            ts
            for r in up_hist
            if (ts := _opt_finite_float(r.get("observed_at_ms"))) is not None and ts > 0.0
        ]
        netting_vals = [
            v
            for r in up_hist
            if (v := _opt_finite_float(r.get("pretrade_netting_efficiency_pct"))) is not None
        ]
        fee_savings = sum(
            v for r in up_hist if (v := _opt_finite_float(r.get("estimated_fee_savings_usd"))) is not None
        )
        latest_up = up_state if up_state is not None else (up_hist[-1] if up_hist else {})
        up_stat: dict[str, Any] = {
            "source": "hl_unified_portfolio",
            "history_ticks": len(up_hist),
            "observed_hours": round((max(ts_vals) - min(ts_vals)) / 3_600_000.0, 4) if len(ts_vals) >= 2 else 0.0,
            "avg_pretrade_netting_efficiency_pct": (
                round(sum(netting_vals) / len(netting_vals), 4) if netting_vals else 0.0
            ),
            "cumulative_fee_savings_usd": round(fee_savings, 4),
            "target_coins_count": len(up_weights),
        }
        if up_weights:
            up_stat["live_target_weights"] = up_weights
        if (gl := _opt_finite_float(latest_up.get("gross_leverage"))) is not None:
            up_stat["gross_leverage"] = round(gl, 6)
        up_stat.update(_read_autopilot_ticks_stats(root))

        bundles.append(
            ParameterBundle(
                strategy_id=strategy_id,
                config_version="unified_portfolio_smart_v2",
                params=up_params,
                description="Auto-discovered live Unified Portfolio Smart v2 shadow candidate",
                created_at_ms=ts_ms,
                build_sha=build_sha,
            )
        )
        live_stats["unified_portfolio_smart_v2"] = up_stat

    # 2. XS Meta-Combiner Netted v2 candidate
    xs_state = _read_json_mapping(root / "hl_xs_meta_combiner" / "state.json")
    if xs_state is not None:
        raw_combined = xs_state.get("combined_target_weights")
        raw_target = xs_state.get("target_weights")
        has_combined_map = isinstance(raw_combined, Mapping)
        has_target_map = isinstance(raw_target, Mapping)
        if has_combined_map:
            xs_weights = _extract_finite_weights(raw_combined, max_abs=0.15)
        elif has_target_map:
            xs_weights = _extract_finite_weights(raw_target, max_abs=0.15)
        else:
            xs_weights = {}
        if not has_combined_map and not xs_weights and isinstance(xs_state.get("allocations"), list):
            sleeve_results = xs_state.get("sleeve_results")
            total_xs_eq = 0.0
            if isinstance(sleeve_results, Mapping):
                for s_res in sleeve_results.values():
                    if isinstance(s_res, Mapping):
                        eq_v = _opt_finite_float(s_res.get("equity_usd"))
                        if eq_v is not None and eq_v > 0.0:
                            total_xs_eq += eq_v
            denom = total_xs_eq if total_xs_eq > 1.0 else 250_000.0
            net_by_coin: dict[str, float] = {}
            for item in xs_state["allocations"]:
                if not isinstance(item, Mapping):
                    continue
                coin = str(item.get("coin") or "").strip()
                net_usd = _opt_finite_float(item.get("external_net_delta_usd"))
                if coin and net_usd is not None and abs(net_usd) > 1e-6:
                    net_by_coin[coin] = net_by_coin.get(coin, 0.0) + (net_usd / denom)
            xs_weights = _extract_finite_weights(net_by_coin, max_abs=0.15)

        xs_params: dict[str, Any] = {
            "source": "hl_xs_meta_combiner",
            "mode": "xs_meta_netted_v2",
        }

        tick_cnt_raw = _opt_finite_float(xs_state.get("tick_count"))
        xs_stat: dict[str, Any] = {
            "source": "hl_xs_meta_combiner",
            "tick_count": max(0, int(tick_cnt_raw)) if tick_cnt_raw is not None else 0,
            "pretrade_netting_efficiency_pct": round(
                _opt_finite_float(xs_state.get("pretrade_netting_efficiency_pct")) or 0.0, 4
            ),
            "cum_fee_savings_usd": round(_opt_finite_float(xs_state.get("cum_fee_savings_usd")) or 0.0, 4),
            "cum_gross_flow_usd": round(_opt_finite_float(xs_state.get("cum_gross_flow_usd")) or 0.0, 2),
            "cum_net_flow_usd": round(_opt_finite_float(xs_state.get("cum_net_flow_usd")) or 0.0, 2),
            "target_coins_count": len(xs_weights),
        }
        if xs_weights:
            xs_stat["live_target_weights"] = xs_weights
        bundles.append(
            ParameterBundle(
                strategy_id=strategy_id,
                config_version="xs_meta_netted_v2",
                params=xs_params,
                description="Auto-discovered live XS Meta-Combiner netted v2 shadow candidate",
                created_at_ms=ts_ms,
                build_sha=build_sha,
            )
        )
        live_stats["xs_meta_netted_v2"] = xs_stat

    return bundles, live_stats


def _discover_live_control_weights(
    data_root: Path,
    *,
    strategy_id: str = "xs_meta",
) -> tuple[dict[str, float], str]:
    """Resolve real baseline control weights from Autopilot or XS Meta-Combiner artifacts.

    Replaces the legacy alphabetical coin-flip dummy with actual live baseline exposures:
    1. ``hl_unified_portfolio/state.json -> autopilot_weights`` (netted Autopilot + CTA coin weights);
    2. ``hl_autopilot/netting_snapshot.json`` + ``hl_autopilot/state.json`` (live Autopilot coin weights);
    3. ``hl_xs_meta_combiner/state.json -> combined_target_weights`` / ``target_weights``.
    """
    root = Path(data_root)

    # 1. Pre-computed Autopilot baseline coin weights from Unified Portfolio state
    up_state = _read_json_mapping(root / "hl_unified_portfolio" / "state.json")
    if up_state is not None:
        ap_w = _extract_finite_weights(up_state.get("autopilot_weights"), max_abs=0.25)
        if ap_w:
            return ap_w, "autopilot_weights"

    # 2. Direct Autopilot netting snapshot + CTA weights
    ap_state = _read_json_mapping(root / "hl_autopilot" / "state.json")
    net_snap = _read_json_mapping(root / "hl_autopilot" / "netting_snapshot.json")
    if ap_state is not None or net_snap is not None:
        ap_eq = (
            _opt_finite_float((ap_state or {}).get("gross_equity_usd"))
            or _opt_finite_float((ap_state or {}).get("equity_usd"))
            or _opt_finite_float((ap_state or {}).get("net_equity_usd"))
            or 250_000.0
        )
        ap_eq = max(1.0, ap_eq)
        signed_usd_by_coin: dict[str, float] = {}
        if net_snap is not None:
            ndv = net_snap.get("net_delta_vector")
            if isinstance(ndv, Mapping) and ndv:
                for coin, val in ndv.items():
                    v = _opt_finite_float(val)
                    c = str(coin or "").strip()
                    if c and v is not None and abs(v) > 1e-6:
                        signed_usd_by_coin[c] = signed_usd_by_coin.get(c, 0.0) + v
            elif isinstance(net_snap.get("sleeve_targets_usd"), Mapping):
                for _sl, cmap in net_snap["sleeve_targets_usd"].items():
                    if isinstance(cmap, Mapping):
                        for coin, val in cmap.items():
                            v = _opt_finite_float(val)
                            c = str(coin or "").strip()
                            if c and v is not None and abs(v) > 1e-6:
                                signed_usd_by_coin[c] = signed_usd_by_coin.get(c, 0.0) + v
        if ap_state is not None:
            cta_st = ap_state.get("cta_state") if isinstance(ap_state.get("cta_state"), Mapping) else {}
            cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), Mapping) else {}
            alloc_map = (
                ap_state.get("sleeve_allocations_usd")
                if isinstance(ap_state.get("sleeve_allocations_usd"), Mapping)
                else {}
            )
            cta_alloc = _opt_finite_float(alloc_map.get("crisis_cta")) or 0.0
            has_cta_in_net = isinstance((net_snap or {}).get("sleeve_targets_usd"), Mapping) and (
                "crisis_cta" in (net_snap or {}).get("sleeve_targets_usd", {})
            )
            if cta_alloc > 1.0 and cta_w and not has_cta_in_net:
                for coin, w_raw in cta_w.items():
                    wv = _opt_finite_float(w_raw)
                    c = str(coin or "").strip()
                    if c and wv is not None and abs(wv) > 1e-6:
                        signed_usd_by_coin[c] = signed_usd_by_coin.get(c, 0.0) + cta_alloc * wv
        if signed_usd_by_coin:
            ap_net_w = _extract_finite_weights(
                {c: u / ap_eq for c, u in signed_usd_by_coin.items()},
                max_abs=0.25,
            )
            if ap_net_w:
                return ap_net_w, "autopilot_netting_snapshot"

    # 3. XS Meta-Combiner control baseline
    xs_state = _read_json_mapping(root / "hl_xs_meta_combiner" / "state.json")
    if xs_state is not None:
        xs_w = _extract_finite_weights(xs_state.get("combined_target_weights"), max_abs=0.15)
        if not xs_w:
            xs_w = _extract_finite_weights(xs_state.get("target_weights"), max_abs=0.15)
        if xs_w:
            return xs_w, "xs_meta_control"

    _ = strategy_id
    return {}, "flat_cash"


def _extract_checkpoint_tracked_coins(cp_path: Path) -> set[str]:
    """Extract coins with persisted open positions or resting orders from runner_state.json."""
    doc = _read_json_mapping(cp_path)
    if doc is None or not isinstance(doc.get("variants"), Mapping):
        return set()
    coins: set[str] = set()
    for v_doc in doc["variants"].values():
        if not isinstance(v_doc, Mapping):
            continue
        ad = v_doc.get("adapter")
        if not isinstance(ad, Mapping):
            continue
        pos_map = ad.get("positions")
        if isinstance(pos_map, Mapping):
            for c, sz in pos_map.items():
                sv = _opt_finite_float(sz)
                if c and sv is not None and abs(sv) > 1e-12:
                    coins.add(str(c).strip())
        resting = ad.get("resting_orders")
        if isinstance(resting, list):
            for ro in resting:
                if isinstance(ro, Mapping) and ro.get("coin"):
                    coins.add(str(ro["coin"]).strip())
    return coins


def _default_shadow_signal(
    bundle: ParameterBundle,
    books: dict[str, L2TopBook],
    _positions: dict[str, float],
    _ts_ms: int,
) -> dict[str, float]:
    raw_weights = bundle.params.get("target_weights")
    if isinstance(raw_weights, Mapping):
        out: dict[str, float] = {}
        for coin, raw_w in raw_weights.items():
            if coin in books:
                w = float(raw_w)
                if math.isfinite(w):
                    out[str(coin)] = w
        return out

    mode = str(bundle.params.get("mode") or "").strip()
    if mode in ("autopilot_control", "xs_meta_control", "control", "baseline"):
        return {}

    # Preserve deterministic synthetic signal ONLY when explicit scale & direction params are supplied.
    if "scale" not in bundle.params or "direction" not in bundle.params:
        return {}
    coins = sorted(books.keys())
    if len(coins) < 2:
        return {}
    scale = float(bundle.params["scale"])
    direction = float(bundle.params["direction"])
    if not (math.isfinite(scale) and math.isfinite(direction)):
        return {}
    mid = len(coins) // 2
    out = {}
    for coin in coins[:mid]:
        out[coin] = scale * direction
    for coin in coins[mid : 2 * mid]:
        out[coin] = -scale * direction
    return out


def load_candidate_bundles_json(
    path: Path,
    *,
    default_strategy_id: str,
    default_build_sha: str = "",
) -> list[ParameterBundle]:
    """Load and strictly validate candidate :class:`ParameterBundle`(s) from a JSON file.

    Raises ``ValueError`` (including ``security_protected_parameter:*``) on any invalid or
    security-protected parameter key.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items: list[Any]
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, Mapping):
        if isinstance(raw.get("candidates"), list):
            items = list(raw["candidates"])
        elif isinstance(raw.get("bundles"), list):
            items = list(raw["bundles"])
        else:
            items = [raw]
    else:
        raise ValueError("Candidate JSON must be an object, a list of objects, or contain 'candidates'/'bundles'")

    bundles: list[ParameterBundle] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Candidate entry at index {idx} must be a JSON object")
        norm = dict(entry)
        norm.setdefault("strategy_id", default_strategy_id)
        if not norm.get("build_sha") and default_build_sha:
            norm["build_sha"] = default_build_sha
        bundles.append(ParameterBundle.from_dict(norm))
    return bundles


def run_shadow_rollback(
    data_root: Path,
    *,
    strategy_id: str,
    reason: str = "cli_rollback",
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Atomically roll back ``strategy_id`` to its previous ``config_version`` without mutating ``build_sha``."""
    root = Path(data_root)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    store = ParameterStore(root)
    restored = store.rollback(strategy_id, reason=reason, now_ms=ts_ms)
    report: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "action": "rollback",
        "strategy_id": restored.strategy_id,
        "active_config_version": restored.config_version,
        "active_config_sha256": restored.config_sha256,
        "build_sha": restored.build_sha,
        "candidates_count": 0,
        "approved_count": 0,
        "promoted": False,
        "promoted_config_version": None,
        "decisions": [],
    }
    _atomic_write_json(_report_path(root), report)
    return report


def _make_live_shadow_signal(
    live_candidate_stats: Mapping[str, Mapping[str, Any]],
    *,
    live_control_weights: Mapping[str, float] | None = None,
) -> SignalCallback:
    live_weights_by_mode: dict[str, dict[str, float]] = {}
    for mode, stat in live_candidate_stats.items():
        raw_w = stat.get("live_target_weights")
        if isinstance(raw_w, Mapping) and raw_w:
            live_weights_by_mode[str(mode)] = {str(k): float(v) for k, v in raw_w.items()}
    ctrl_w: dict[str, float] = {
        str(k): float(v)
        for k, v in (live_control_weights or {}).items()
        if math.isfinite(float(v)) and abs(float(v)) > 1e-6
    }

    def _signal(
        bundle: ParameterBundle,
        books: dict[str, L2TopBook],
        positions: dict[str, float],
        ts_ms: int,
    ) -> dict[str, float]:
        mode = str(bundle.params.get("mode") or "").strip()
        if mode and mode in live_weights_by_mode:
            return {
                coin: w
                for coin, w in live_weights_by_mode[mode].items()
                if coin in books and math.isfinite(w)
            }
        raw_weights = bundle.params.get("target_weights")
        if isinstance(raw_weights, Mapping):
            return {
                str(coin): float(raw_w)
                for coin, raw_w in raw_weights.items()
                if coin in books and math.isfinite(float(raw_w))
            }
        if mode in ("", "autopilot_control", "xs_meta_control", "control", "baseline"):
            if ctrl_w:
                return {
                    coin: w
                    for coin, w in ctrl_w.items()
                    if coin in books and math.isfinite(w)
                }
            # No live control artifact yet -> honest flat-cash baseline (never alphabetical dummy).
            return {}
        return _default_shadow_signal(bundle, books, positions, ts_ms)

    return _signal


def _build_trades_with_book_crosses(
    runner: ShadowRunner,
    books: dict[str, L2TopBook],
    raw_trades_by_coin: Mapping[str, list[dict[str, Any]]] | None,
    *,
    ts_ms: int,
    prev_ts_ms: int | None,
) -> dict[str, list[dict[str, Any]]] | None:
    """Filter live snapshot trades to post-previous-tick prints and add honest BBO trade-throughs."""
    merged: dict[str, list[dict[str, Any]]] = {}
    if raw_trades_by_coin:
        for coin, trades in raw_trades_by_coin.items():
            if not trades:
                continue
            filtered: list[dict[str, Any]] = []
            for tr in trades:
                if not isinstance(tr, Mapping):
                    continue
                tr_ts = _opt_finite_float(tr.get("time"))
                if prev_ts_ms is not None and tr_ts is not None and tr_ts > 0.0 and tr_ts < prev_ts_ms:
                    continue
                filtered.append(dict(tr))
            if filtered:
                merged[str(coin)] = filtered

    # If the live BBO strictly crossed a persisted resting ALO order between 30-min cron runs,
    # synthesize an honest trade-through print at the crossing touch so passive fills accrue.
    for vid in runner.variant_ids:
        adapter = runner.get_adapter(vid)
        for ro in adapter.resting_orders.values():
            book = books.get(ro.coin)
            if book is None or ro.remaining_sz <= 1e-12:
                continue
            tol = max(1e-9, 1e-7 * ro.limit_px)
            if ro.side == "buy" and book.best_ask > 0.0 and book.best_ask < ro.limit_px - tol:
                merged.setdefault(ro.coin, []).append(
                    {"px": float(book.best_ask), "sz": float(ro.remaining_sz), "side": "A", "time": ts_ms}
                )
            elif ro.side == "sell" and book.best_bid > 0.0 and book.best_bid > ro.limit_px + tol:
                merged.setdefault(ro.coin, []).append(
                    {"px": float(book.best_bid), "sz": float(ro.remaining_sz), "side": "B", "time": ts_ms}
                )
    return merged or None


def _is_legacy_synthetic_v1_control(bundle: ParameterBundle) -> bool:
    """Detect legacy synthetic ``v1`` control params (``{"scale", "direction"}``) lacking v2 schema."""
    keys = set(bundle.params.keys())
    if keys == {"scale", "direction"}:
        return True
    return (
        bundle.config_version == "v1"
        and "mode" not in keys
        and "target_weights" not in keys
        and keys <= {"scale", "direction"}
    )


def run_shadow_evaluation_tick(
    data_root: Path,
    *,
    strategy_id: str = "xs_meta",
    candidate_bundles: list[ParameterBundle] | None = None,
    promote: bool = False,
    policy: PromotionPolicy | None = None,
    now_ms: int | None = None,
    signal_fn: SignalCallback | None = None,
    config_root: Path | None = None,
    max_snapshot_age_ms: int = 120_000,
    max_step_gap_ms: int = 2 * 3_600_000,
) -> dict[str, Any]:
    """Evaluate shadow candidate bundle(s) against active control and write ``hl_shadow/report.json``."""
    root = Path(data_root)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_policy = (
        policy
        if policy is not None
        else build_promotion_policy_from_config(config_root=config_root)
    )
    store = ParameterStore(root)

    live_control_weights, control_baseline_source = _discover_live_control_weights(
        root,
        strategy_id=strategy_id,
    )
    active = store.get_active(strategy_id)
    is_explicit_synthetic_eval = (
        candidate_bundles is not None
        and len(candidate_bundles) > 0
        and all(
            "mode" not in b.params and set(b.params.keys()) <= {"scale", "direction"}
            for b in candidate_bundles
        )
    )
    control_migrated_from_legacy = False
    if active is None:
        baseline = ParameterBundle(
            strategy_id=strategy_id,
            config_version="v1",
            params={"mode": "autopilot_control", "baseline_source": control_baseline_source},
            description="real autopilot/xs_meta baseline control bundle",
            created_at_ms=ts_ms,
            build_sha=_default_build_sha(),
        )
        active = store.set_active(baseline, reason="default_baseline_init", now_ms=ts_ms)
    elif _is_legacy_synthetic_v1_control(active) and not is_explicit_synthetic_eval:
        migrated = ParameterBundle(
            strategy_id=strategy_id,
            config_version="v2",
            params={"mode": "autopilot_control", "baseline_source": control_baseline_source},
            description="auto-migrated v2 real autopilot/xs_meta baseline control bundle",
            created_at_ms=ts_ms,
            build_sha=active.build_sha or _default_build_sha(),
        )
        active = store.set_active(
            migrated,
            reason="auto_migrate_legacy_synthetic_v1_control",
            now_ms=ts_ms,
        )
        control_migrated_from_legacy = True
        cp_legacy = _checkpoint_path(root)
        if cp_legacy.is_file():
            cp_legacy.unlink(missing_ok=True)

    if candidate_bundles is None:
        candidates, live_candidate_stats = discover_live_shadow_candidates(
            root,
            strategy_id=strategy_id,
            build_sha=active.build_sha,
            ts_ms=ts_ms,
        )
        auto_discovered = bool(candidates)
    else:
        candidates = list(candidate_bundles)
        live_candidate_stats = {}
        auto_discovered = False

    decisions_out: list[dict[str, Any]] = []
    variants_out: dict[str, dict[str, Any]] = {}
    promoted_flag = False
    promoted_version: str | None = None
    snapshot_used = False
    fallback_marked_coins_count = 0
    feed_stale_reason: str | None = None
    economic_cohort_id = ""
    economic_logic_sha = ""

    if candidates:
        cp_path = _checkpoint_path(root)
        snap = SharedMarketSnapshotStore(default_market_snapshot_path(root)).read_latest()
        books: dict[str, L2TopBook] = {}
        trades_by_coin: dict[str, list[dict[str, Any]]] | None = None
        snap_ts = 0
        eff_max_age_ms = max(1_000, int(max_snapshot_age_ms))
        snap_fresh = False
        if snap is None:
            feed_stale_reason = "snapshot_missing"
        elif not bool(getattr(snap, "ws_connected", False)):
            feed_stale_reason = "ws_disconnected"
        else:
            snap_ts = int(getattr(snap, "ts_ms", 0) or 0)
            if snap_ts <= 0:
                feed_stale_reason = "snapshot_missing_ts"
            elif (ts_ms - snap_ts) > eff_max_age_ms:
                feed_stale_reason = f"snapshot_stale:{ts_ms - snap_ts}ms>{eff_max_age_ms}ms"
            elif (snap_ts - ts_ms) > 300_000:
                feed_stale_reason = f"snapshot_future:{snap_ts - ts_ms}ms"
            else:
                snap_fresh = True

        stale_coin_set = set(getattr(snap, "stale_coins", ()) or ()) if snap is not None else set()
        if snap_fresh and snap is not None:
            if snap.books_by_coin:
                for coin, bk in snap.books_by_coin.items():
                    if coin in stale_coin_set:
                        continue
                    bk_ts = int(getattr(bk, "ts_ms", 0) or 0)
                    if bk_ts <= 0 or (ts_ms - bk_ts) > eff_max_age_ms or (bk_ts - ts_ms) > 300_000:
                        continue
                    books[coin] = bk.to_l2_top_book()
                if books:
                    trades_by_coin = snap.recent_trades_by_coin or None

        reg_path = root / "hl_instrument_registry" / "registry.json"
        try:
            registry = InstrumentRegistry.load_json(reg_path)
        except Exception:
            registry = InstrumentRegistry()

        # Collect all coins needed by live control/candidate weights or existing checkpoint positions
        # ONLY when the market-data snapshot is fresh and WS-connected.
        if snap_fresh and snap is not None:
            needed_coins: set[str] = set(live_control_weights.keys()) | _extract_checkpoint_tracked_coins(cp_path)
            for stat in live_candidate_stats.values():
                raw_tw = stat.get("live_target_weights")
                if isinstance(raw_tw, Mapping):
                    needed_coins.update(str(c).strip() for c in raw_tw.keys() if str(c).strip())
            for bnd in (active, *candidates):
                raw_tw = bnd.params.get("target_weights")
                if isinstance(raw_tw, Mapping):
                    needed_coins.update(str(c).strip() for c in raw_tw.keys() if str(c).strip())

            bbo_map = getattr(snap, "bbo_by_coin", None) or {}
            oracle_map = getattr(snap, "oracle_by_coin", None) or {}
            if not books:
                needed_coins.update(str(c).strip() for c in bbo_map.keys() if str(c).strip())
                needed_coins.update(str(c).strip() for c in oracle_map.keys() if str(c).strip())

            for coin in sorted(needed_coins):
                if not coin or coin in books or coin in stale_coin_set:
                    continue
                bbo_entry = bbo_map.get(coin)
                if isinstance(bbo_entry, (list, tuple)) and len(bbo_entry) >= 2:
                    bid_f = _opt_finite_float(bbo_entry[0])
                    ask_f = _opt_finite_float(bbo_entry[1])
                    b_ts = int(_opt_finite_float(bbo_entry[2]) or snap_ts) if len(bbo_entry) >= 3 else snap_ts
                    if (
                        bid_f is not None
                        and ask_f is not None
                        and bid_f > 0.0
                        and ask_f >= bid_f
                        and b_ts > 0
                        and (ts_ms - b_ts) <= eff_max_age_ms
                    ):
                        books[coin] = L2TopBook(
                            coin=coin,
                            best_bid=bid_f,
                            best_ask=ask_f,
                            bid_usd1=50_000.0,
                            ask_usd1=50_000.0,
                            top5_depth_usd=100_000.0,
                            ts_ms=b_ts,
                        )
                        fallback_marked_coins_count += 1
                        continue
                mid_px = _opt_finite_float(oracle_map.get(coin))
                spec = registry.resolve(coin)
                if mid_px is None or mid_px <= 0.0:
                    mid_px = _opt_finite_float(getattr(spec, "mark_px", None)) or _opt_finite_float(
                        getattr(spec, "oracle_px", None)
                    )
                if mid_px is not None and mid_px > 0.0:
                    half_spr_bps = max(1.0, min(25.0, 0.5 * float(getattr(spec, "impact_spread_bps", None) or 6.0)))
                    books[coin] = L2TopBook(
                        coin=coin,
                        best_bid=mid_px * (1.0 - half_spr_bps * 1e-4),
                        best_ask=mid_px * (1.0 + half_spr_bps * 1e-4),
                        bid_usd1=50_000.0,
                        ask_usd1=50_000.0,
                        top5_depth_usd=100_000.0,
                        ts_ms=snap_ts,
                    )
                    fallback_marked_coins_count += 1
            if not books and feed_stale_reason is None:
                feed_stale_reason = "no_fresh_books"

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

        eff_signal_fn = (
            signal_fn
            if signal_fn is not None
            else (
                _make_live_shadow_signal(live_candidate_stats, live_control_weights=live_control_weights)
                if (live_candidate_stats or live_control_weights)
                else _default_shadow_signal
            )
        )
        runner = ShadowRunner.from_checkpoint(
            cp_path,
            control_bundle=active,
            candidate_bundles=candidates,
            signal_fn=eff_signal_fn,
            meta=meta,
            initial_equity_usd=100_000.0,
            registry=registry if registry.all_specs() else None,
            config_root=config_root,
        )
        economic_cohort_id = runner.economic_cohort_id
        economic_logic_sha = runner.economic_logic_sha

        if snap_fresh and books:
            snapshot_used = True
            prev_runner_ts = runner._last_ts_ms
            step_ts = max(ts_ms, prev_runner_ts) if prev_runner_ts is not None else ts_ms
            eff_trades = _build_trades_with_book_crosses(
                runner,
                books,
                trades_by_coin,
                ts_ms=step_ts,
                prev_ts_ms=prev_runner_ts,
            )
            runner.step(books, trades_by_coin=eff_trades, ts_ms=step_ts, max_step_gap_ms=max_step_gap_ms)
            runner.save_checkpoint(cp_path)

        promoter = ForwardJudgePromoter()
        evaluated = [
            (cid, promoter.evaluate(runner, cid, policy=eff_policy, now_ms=ts_ms))
            for cid in runner.candidate_ids
        ]
        decisions_out = [dec.to_dict() for _, dec in evaluated]
        variants_out = {vid: runner.get_metrics(vid).to_dict() for vid in runner.variant_ids}

        if promote:
            approved = [(cid, dec) for cid, dec in evaluated if dec.approved]
            if approved:
                best_cid, _ = max(approved, key=lambda item: (item[1].paired_tstat, item[1].sharpe_delta))
                promo_dec = promoter.promote_if_approved(
                    runner,
                    best_cid,
                    store,
                    policy=eff_policy,
                    dry_run=False,
                    now_ms=ts_ms,
                )
                if promo_dec.approved:
                    promoted_flag = True
                    promoted_version = promo_dec.candidate_config_version

    active_after = store.get_active(strategy_id) or active
    live_build_sha = _resolve_live_build_sha(root, fallback=active_after.build_sha)
    approved_count = sum(1 for d in decisions_out if bool(d.get("approved", False)))
    # Keep live_candidate_stats compact in report.json (strip internal live_target_weights dict)
    report_live_stats = {
        k: {sk: sv for sk, sv in v.items() if sk != "live_target_weights"}
        for k, v in live_candidate_stats.items()
    }
    report: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "action": "evaluate",
        "strategy_id": strategy_id,
        "active_config_version": active_after.config_version,
        "active_config_sha256": active_after.config_sha256,
        "build_sha": live_build_sha,
        "economic_cohort_id": economic_cohort_id,
        "economic_logic_sha": economic_logic_sha,
        "candidates_count": len(candidates),
        "approved_count": approved_count,
        "promote_requested": bool(promote),
        "promoted": promoted_flag,
        "promoted_config_version": promoted_version,
        "snapshot_used": snapshot_used,
        "feed_stale_reason": feed_stale_reason,
        "auto_discovered_candidates": auto_discovered,
        "control_baseline_source": control_baseline_source,
        "control_migrated_from_legacy": control_migrated_from_legacy,
        "fallback_marked_coins_count": fallback_marked_coins_count,
        "live_candidate_stats": report_live_stats,
        "decisions": decisions_out,
        "variants": variants_out,
    }
    _atomic_write_json(_report_path(root), report)
    return report


_DEFAULT_PROMO_POLICY = build_promotion_policy_from_config()


@app.command()
def main(
    data_root: Path = typer.Option(
        Path("data/paper"),
        "--data-root",
        help="Paper data root directory (reads/writes hl_shadow/params and hl_shadow/report.json)",
    ),
    strategy_id: str = typer.Option(
        "xs_meta",
        "--strategy-id",
        help="Strategy identifier to evaluate in ParameterStore / ShadowRunner",
    ),
    candidate_json: Path | None = typer.Option(
        None,
        "--candidate-json",
        help="Optional path to JSON file defining one or more candidate ParameterBundle(s)",
    ),
    promote: bool = typer.Option(
        False,
        "--promote/--no-promote",
        help="Promote an approved candidate bundle in ParameterStore (default: False dry-run evaluation only)",
    ),
    rollback: str | None = typer.Option(
        None,
        "--rollback",
        help="Optional strategy_id to atomically roll back to its previous config_version without changing build_sha",
    ),
    min_clean_hours: float = typer.Option(
        _DEFAULT_PROMO_POLICY.min_clean_hours,
        "--min-clean-hours",
        min=0.0,
        help="Minimum clean shadow observation hours required for promotion",
    ),
    min_closed_trades: int = typer.Option(
        _DEFAULT_PROMO_POLICY.min_closed_trades,
        "--min-closed-trades",
        min=0,
        help="Minimum closed trades required for promotion",
    ),
    min_sharpe_delta: float = typer.Option(
        _DEFAULT_PROMO_POLICY.min_sharpe_delta,
        "--min-sharpe-delta",
        min=0.0,
        help="Minimum Sharpe delta over control required for promotion",
    ),
    min_paired_tstat: float = typer.Option(
        _DEFAULT_PROMO_POLICY.min_paired_tstat,
        "--min-paired-tstat",
        min=0.0,
        help="Minimum paired excess-return t-statistic required for promotion",
    ),
) -> None:
    if rollback is not None:
        try:
            res = run_shadow_rollback(data_root, strategy_id=rollback)
        except ValueError as exc:
            typer.echo(f"Rollback failed: {exc}", err=True)
            raise typer.Exit(2) from exc
        typer.echo(json.dumps(res, indent=2, sort_keys=True))
        return

    store = ParameterStore(data_root)
    existing_active = store.get_active(strategy_id)
    default_sha = existing_active.build_sha if existing_active is not None else _default_build_sha()

    candidates: list[ParameterBundle] | None = None
    if candidate_json is not None:
        if not candidate_json.is_file():
            typer.echo(f"Candidate JSON file not found: {candidate_json}", err=True)
            raise typer.Exit(2)
        try:
            candidates = load_candidate_bundles_json(
                candidate_json,
                default_strategy_id=strategy_id,
                default_build_sha=default_sha,
            )
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            typer.echo(f"Invalid candidate bundle JSON: {exc}", err=True)
            raise typer.Exit(2) from exc

    policy = replace(
        build_promotion_policy_from_config(),
        min_clean_hours=float(min_clean_hours),
        min_closed_trades=int(min_closed_trades),
        min_sharpe_delta=float(min_sharpe_delta),
        min_paired_tstat=float(min_paired_tstat),
    )

    try:
        report = run_shadow_evaluation_tick(
            data_root,
            strategy_id=strategy_id,
            candidate_bundles=candidates,
            promote=bool(promote),
            policy=policy,
        )
    except (ValueError, TypeError) as exc:
        typer.echo(f"Shadow evaluation failed: {exc}", err=True)
        raise typer.Exit(2) from exc

    typer.echo(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
