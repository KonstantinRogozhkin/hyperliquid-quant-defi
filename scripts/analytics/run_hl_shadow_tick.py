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


def _default_build_sha() -> str:
    for env_key in ("HL_BUILD_SHA", "GIT_SHA", "SOURCE_COMMIT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return "local"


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

    coins = sorted(books.keys())
    if len(coins) < 2:
        return {}
    scale = float(bundle.params.get("scale", 0.04))
    direction = float(bundle.params.get("direction", 1.0))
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

    active = store.get_active(strategy_id)
    if active is None:
        baseline = ParameterBundle(
            strategy_id=strategy_id,
            config_version="v1",
            params={"scale": 0.04, "direction": 1.0},
            description="default baseline control bundle",
            created_at_ms=ts_ms,
            build_sha=_default_build_sha(),
        )
        active = store.set_active(baseline, reason="default_baseline_init", now_ms=ts_ms)

    candidates = list(candidate_bundles or [])
    decisions_out: list[dict[str, Any]] = []
    variants_out: dict[str, dict[str, Any]] = {}
    promoted_flag = False
    promoted_version: str | None = None
    snapshot_used = False

    if candidates:
        snap = SharedMarketSnapshotStore(default_market_snapshot_path(root)).read_latest()
        books: dict[str, L2TopBook] = {}
        trades_by_coin: dict[str, list[dict[str, Any]]] | None = None
        if snap is not None and snap.books_by_coin:
            books = {coin: bk.to_l2_top_book() for coin, bk in snap.books_by_coin.items()}
            trades_by_coin = snap.recent_trades_by_coin or None

        reg_path = root / "hl_instrument_registry" / "registry.json"
        try:
            registry = InstrumentRegistry.load_json(reg_path)
        except Exception:
            registry = InstrumentRegistry()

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

        runner = ShadowRunner(
            control_bundle=active,
            candidate_bundles=candidates,
            signal_fn=signal_fn if signal_fn is not None else _default_shadow_signal,
            meta=meta,
            initial_equity_usd=100_000.0,
            registry=registry if registry.all_specs() else None,
        )

        if books:
            snapshot_used = True
            runner.step(books, trades_by_coin=trades_by_coin, ts_ms=ts_ms)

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
    approved_count = sum(1 for d in decisions_out if bool(d.get("approved", False)))
    report: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "action": "evaluate",
        "strategy_id": strategy_id,
        "active_config_version": active_after.config_version,
        "active_config_sha256": active_after.config_sha256,
        "build_sha": active_after.build_sha,
        "candidates_count": len(candidates),
        "approved_count": approved_count,
        "promote_requested": bool(promote),
        "promoted": promoted_flag,
        "promoted_config_version": promoted_version,
        "snapshot_used": snapshot_used,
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
