#!/usr/bin/env python3
"""Hyperliquid Testnet ALO execution runner (dry-run by default, hard-pinned to Testnet).

Reads HL target weights from ``data/paper/hl_metamodel/state.json`` (or ``--targets``),
fetches live Hyperliquid Testnet metadata + L2 top-of-book, runs kill-switch checks,
and plans (or executes on Testnet if ``--execute-testnet`` + Testnet keys are set)
sliced post-only ``ALO`` child orders.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import execution_core as ec  # noqa: E402
from hl_quant import hl_post_trade_attribution as pta  # noqa: E402
from hl_quant import hl_testnet_executor as ex  # noqa: E402
from hl_quant import hl_testnet_risk as risk  # noqa: E402
from hl_quant import paper_tracker as pt  # noqa: E402
from hl_quant.risk.xs_neutrality import check_account, load_constraints  # noqa: E402
from hl_quant.instrument_registry import EligibilityPolicy, InstrumentRegistry  # noqa: E402
from hl_quant.order_ledger import OrderLedger, default_order_ledger_path  # noqa: E402
from hl_quant.common.dotenv import load_dotenv as _load_dotenv  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)

_REDACT_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_REDACT_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_REDACT_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")


def _redact_transfer_error(raw: str) -> str:
    s = _REDACT_BOT_TOKEN_RE.sub("bot[REDACTED]", str(raw))
    s = _REDACT_HEX64_RE.sub("0x[REDACTED_KEY]", s)
    s = _REDACT_EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", s)
    return s[:400]


def _env_float(name: str, fallback: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return fallback
    try:
        val = float(raw)
        return val if math.isfinite(val) else fallback
    except ValueError:
        return fallback


def _liquidity_ctx_source() -> str:
    """Where the 24h volume / OI entry floors read from: ``mainnet`` (default) or ``testnet``."""
    raw = os.getenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "").strip().lower()
    return "testnet" if raw == "testnet" else "mainnet"


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_paper_root() -> Path:
    data_root = os.environ.get("HL_DATA_ROOT", "").strip()
    if data_root:
        return Path(data_root)
    data_dir = os.environ.get("HL_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / "paper"
    return ROOT / "data/paper"


_load_stat_arb_targets = ex.stat_arb_state_to_target_weights


def _load_h6_stressed_coins(onchain_events_json: Path | None) -> set[str]:
    """Return coins flagged with H6 mark/oracle or crowded-funding stress (block new entries)."""
    if onchain_events_json is None or not onchain_events_json.is_file():
        return set()
    try:
        doc = json.loads(onchain_events_json.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if not isinstance(doc, dict):
        return set()
    out: set[str] = set()
    for ev in doc.get("h6_events") or []:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip()
        if not coin:
            continue
        stress_type = str(ev.get("stress_type") or "").strip().upper()
        if bool(ev.get("alert")) or stress_type in ("CROWDED_FUNDING_BASIS", "ORACLE_DECOUPLING"):
            out.add(coin)
    return out


def _apply_target_caps_and_gross(
    weights: dict[str, float],
    limits: ex.RiskLimits,
    *,
    max_gross: float,
) -> dict[str, float]:
    """Enforce per-coin caps and gross leverage limit without zero-centering hedge signs."""
    capped: dict[str, float] = {}
    for c, w in weights.items():
        if not math.isfinite(w) or abs(w) < 1e-4:
            continue
        cap = limits.coin_weight_cap(c)
        capped[c] = math.copysign(min(abs(w), cap), w) if cap > 0.0 else float(w)
    gross = sum(abs(w) for w in capped.values())
    if max_gross >= 0.0 and gross > max_gross + 1e-9 and gross > 1e-9:
        scale = max_gross / gross
        capped = {c: w * scale for c, w in capped.items()}
    return {c: round(w, 6) for c, w in capped.items() if abs(w) >= 1e-4}


def _load_targets(
    state_json: Path | None,
    targets_str: str | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
    xs_funding_shock_state_json: Path | None = None,
    xs_funding_vr_state_json: Path | None = None,
    micro_alpha_state_json: Path | None = None,
    xs_meta_combiner_state_json: Path | None = None,
    allowed_coins: tuple[str, ...] | None = ("*",),
) -> dict[str, float]:
    try:
        return ex.resolve_executor_target_weights(
            state_json,
            targets_str,
            signal_source=signal_source,
            stat_arb_state_json=stat_arb_state_json,
            spot_perp_state_json=spot_perp_state_json,
            xs_funding_shock_state_json=xs_funding_shock_state_json,
            xs_funding_vr_state_json=xs_funding_vr_state_json,
            micro_alpha_state_json=micro_alpha_state_json,
            xs_meta_combiner_state_json=xs_meta_combiner_state_json,
            allowed_coins=allowed_coins,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _extract_ctx_value(ctx: Any, keys: tuple[str, ...]) -> tuple[bool, Any]:
    if isinstance(ctx, dict):
        for k in keys:
            if k in ctx:
                return True, ctx[k]
        return False, None
    for k in keys:
        if hasattr(ctx, k):
            return True, getattr(ctx, k)
    return False, None


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _extract_ctx_float(ctx: Any, keys: tuple[str, ...]) -> float | None:
    found, raw = _extract_ctx_value(ctx, keys)
    return _opt_finite_float(raw) if found else None


def _compute_bbo_spread_bps(quote: tuple[float, float, int] | None) -> float | None:
    if quote is None or len(quote) < 2:
        return None
    bid = _opt_finite_float(quote[0])
    ask = _opt_finite_float(quote[1])
    if bid is None or ask is None or bid <= 0.0 or ask < bid:
        return None
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return None
    return round(((ask - bid) / mid) * 1e4, 4)


def _compute_hold_only_pair_coins(
    *,
    account: ex.AccountSnapshot,
    target_weights: dict[str, float],
    pair_groups: Any,
    bbo: dict[str, tuple[float, float, int]] | None,
    reference_px: dict[str, float] | None,
) -> frozenset[str]:
    """Return coins in already-held hedged stat-arb pairs that are strictly non-increasing holds."""
    if not pair_groups:
        return frozenset()
    perp_eq = ex.effective_perp_equity_usd(account)
    if not math.isfinite(perp_eq) or perp_eq <= 0.0:
        return frozenset()

    hold_only: set[str] = set()
    for pair in pair_groups:
        if not isinstance(pair, dict) or len(pair) < 2:
            continue
        all_held_same_dir = True
        pair_hold_ok: set[str] = set()
        for coin, raw_w in pair.items():
            pw = float(raw_w or 0.0)
            pos_sz = float(account.positions_sz.get(coin, 0.0) or 0.0)
            if abs(pw) <= 1e-12 or abs(pos_sz) <= 1e-12 or pos_sz * pw <= 0.0:
                all_held_same_dir = False
                break
            tgt_w = float(target_weights.get(coin, 0.0) or 0.0)
            if tgt_w * pos_sz <= 0.0:
                all_held_same_dir = False
                break
            ref_px = 0.0
            if bbo and coin in bbo and bbo[coin][0] > 0.0 and bbo[coin][1] >= bbo[coin][0]:
                ref_px = 0.5 * (bbo[coin][0] + bbo[coin][1])
            elif reference_px and float(reference_px.get(coin, 0.0) or 0.0) > 0.0:
                ref_px = float(reference_px[coin])
            elif abs(float(account.position_notional_usd.get(coin, 0.0) or 0.0)) > 0.0:
                ref_px = abs(float(account.position_notional_usd[coin])) / abs(pos_sz)
            if ref_px <= 0.0:
                all_held_same_dir = False
                break
            held_w = (abs(pos_sz) * ref_px) / perp_eq
            if abs(tgt_w) <= held_w + 1e-4:
                pair_hold_ok.add(coin)
        if all_held_same_dir and pair_hold_ok:
            hold_only |= pair_hold_ok
    return frozenset(hold_only)


class _PairHoldAwareRegistry(InstrumentRegistry):
    """InstrumentRegistry that preserves strictly hold-only legs of already-held hedged pairs."""

    def __init__(
        self,
        *,
        default_policy: EligibilityPolicy | None = None,
        hold_only_pair_coins: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(default_policy=default_policy)
        self._hold_only_pair_coins = hold_only_pair_coins

    def evaluate_eligibility(
        self,
        symbol: str,
        *,
        policy: EligibilityPolicy | None = None,
        ts_ms: int | None = None,
    ) -> tuple[bool, str | None]:
        if symbol in self._hold_only_pair_coins:
            return True, None
        return super().evaluate_eligibility(symbol, policy=policy, ts_ms=ts_ms)


def _build_testnet_instrument_registry(
    *,
    asset_ctxs: dict[str, Any] | None,
    meta: dict[str, ex.AssetSpec] | None,
    bbo: dict[str, tuple[float, float, int]] | None,
    limits: ex.RiskLimits,
    hold_only_pair_coins: frozenset[str] = frozenset(),
    ts_ms: int | None = None,
) -> tuple[InstrumentRegistry | None, EligibilityPolicy]:
    """Build an ``InstrumentRegistry`` from already-fetched Testnet ``asset_ctxs`` / ``meta`` / ``bbo``.

    Performs zero network calls. When ``asset_ctxs`` is empty/absent, returns ``(None, policy)``
    so callers fall back cleanly without falsely blocking valid symbols.
    """
    has_explicit_impact_field = bool(asset_ctxs) and any(
        _extract_ctx_value(ctx, ("impact_spread_bps", "impactPxs"))[0]
        for ctx in (asset_ctxs or {}).values()
    )
    policy = EligibilityPolicy(
        min_oi_usd=max(0.0, float(limits.min_entry_oi_usd)),
        min_day_vol_usd=max(0.0, float(limits.min_entry_day_vol_usd)),
        max_impact_spread_bps=max(0.0, float(limits.max_entry_spread_bps)),
        require_impact_spread=bool(has_explicit_impact_field and limits.max_entry_spread_bps > 0.0),
        allow_hip3=True,
        hip3_growth_only=False,
        block_off_hours_tradfi=False,
        blacklist=frozenset(str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()),
    )
    if not asset_ctxs:
        return None, policy

    ctxs_payload: dict[str, dict[str, Any]] = {}
    for raw_coin, ctx in asset_ctxs.items():
        coin = str(raw_coin or "").strip()
        if not coin:
            continue
        mark_px = _extract_ctx_float(ctx, ("mark_px", "markPx", "oracle_px", "oraclePx"))
        oi_usd = _extract_ctx_float(ctx, ("open_interest_usd", "oi_usd"))
        if oi_usd is None:
            oi_coins = _extract_ctx_float(ctx, ("openInterest",))
            if oi_coins is not None and mark_px is not None and mark_px > 0.0:
                oi_usd = max(0.0, oi_coins * mark_px)
            else:
                oi_usd = 0.0
        day_vol_usd = _extract_ctx_float(ctx, ("day_ntl_vlm_usd", "day_vol_usd", "dayNtlVlm")) or 0.0

        has_imp_bps, raw_imp_bps = _extract_ctx_value(ctx, ("impact_spread_bps",))
        has_imp_pxs, raw_imp_pxs = _extract_ctx_value(ctx, ("impactPxs",))
        entry: dict[str, Any] = {
            "mark_px": mark_px,
            "oi_usd": max(0.0, oi_usd),
            "day_vol_usd": max(0.0, day_vol_usd),
        }
        if has_imp_bps:
            entry["impact_spread_bps"] = _opt_finite_float(raw_imp_bps)
        elif has_imp_pxs:
            entry["impactPxs"] = raw_imp_pxs
        elif bbo and coin in bbo:
            entry["impact_spread_bps"] = _compute_bbo_spread_bps(bbo.get(coin))
        else:
            entry["impact_spread_bps"] = None

        spec = (meta or {}).get(coin)
        if spec is not None:
            entry["only_isolated"] = bool(spec.only_isolated)
            entry["sz_decimals"] = int(spec.sz_decimals)
            entry["max_leverage"] = int(spec.max_leverage)
        else:
            _, only_iso = _extract_ctx_value(ctx, ("only_isolated", "onlyIsolated"))
            _, sz_dec = _extract_ctx_value(ctx, ("sz_decimals", "szDecimals"))
            _, max_lev = _extract_ctx_value(ctx, ("max_leverage", "maxLeverage"))
            entry["only_isolated"] = bool(only_iso) if only_iso is not None else (":" in coin)
            entry["sz_decimals"] = int(sz_dec) if sz_dec is not None else 4
            entry["max_leverage"] = int(max_lev) if max_lev is not None else 20
        ctxs_payload[coin] = entry

    reg: InstrumentRegistry = (
        _PairHoldAwareRegistry(default_policy=policy, hold_only_pair_coins=hold_only_pair_coins)
        if hold_only_pair_coins
        else InstrumentRegistry(default_policy=policy)
    )
    reg.ingest_hypercore_ctxs(ctxs_payload, policy=policy, ts_ms=ts_ms)
    return reg, policy


def _build_mark_prices(
    *,
    account: ex.AccountSnapshot,
    asset_ctxs: dict[str, Any] | None,
    bbo: dict[str, tuple[float, float, int]] | None,
    reference_px: dict[str, float] | None,
) -> dict[str, float]:
    marks: dict[str, float] = {}
    for coin, ctx in (asset_ctxs or {}).items():
        px = _extract_ctx_float(ctx, ("mark_px", "markPx", "oracle_px", "oraclePx"))
        if px is not None and px > 0.0:
            marks[str(coin)] = px
    for coin, px in (reference_px or {}).items():
        p = _opt_finite_float(px)
        if coin not in marks and p is not None and p > 0.0:
            marks[str(coin)] = p
    for coin, quote in (bbo or {}).items():
        if coin not in marks and quote[0] > 0.0 and quote[1] >= quote[0]:
            marks[str(coin)] = 0.5 * (float(quote[0]) + float(quote[1]))
    for coin, sz in account.positions_sz.items():
        sz_f = _opt_finite_float(sz)
        if coin not in marks and sz_f is not None and abs(sz_f) > 1e-12:
            ntl = abs(float(account.position_notional_usd.get(coin, 0.0) or 0.0))
            if ntl > 0.0:
                marks[str(coin)] = ntl / abs(sz_f)
    return marks


def _prepare_v2_venue_adapter(
    adapter: ex.ExchangeAdapter,
    *,
    execute_testnet: bool,
    ledger: OrderLedger,
    strategy_id: str,
) -> ec.VenueAdapter:
    """Wrap live Testnet adapter in ``TestnetExecutorVenueAdapter`` or adapt ``DryRunAdapter`` cleanly."""
    if execute_testnet:
        if isinstance(adapter, ec.TestnetExecutorVenueAdapter):
            return adapter
        return ec.TestnetExecutorVenueAdapter(
            inner=adapter,
            ledger=ledger,
            strategy_id=strategy_id,
        )
    if isinstance(adapter, ex.DryRunAdapter):
        if not hasattr(adapter, "mode"):
            adapter.mode = "dry_run"  # type: ignore[attr-defined]
        if not hasattr(adapter, "is_agent_wallet"):
            adapter.is_agent_wallet = None  # type: ignore[attr-defined]
    return adapter  # type: ignore[return-value]


def _resolve_boot_recent_fills(
    *,
    recent_fills: list[dict[str, Any]] | None,
    adapter: Any,
    venue_adapter: Any,
    account: ex.AccountSnapshot,
) -> list[dict[str, Any]] | None:
    """Resolve exchange fills for boot reconciliation (explicit arg -> ``account.recent_fills`` -> adapter)."""
    if recent_fills is not None:
        return recent_fills
    acct_fills = getattr(account, "recent_fills", None)
    if isinstance(acct_fills, list):
        return [row for row in acct_fills if isinstance(row, dict)]
    for candidate in (venue_adapter, adapter, getattr(venue_adapter, "_inner", None)):
        fetch_fn = getattr(candidate, "fetch_fills", None)
        if callable(fetch_fn):
            try:
                fetched = fetch_fn()
                if isinstance(fetched, list):
                    return [row for row in fetched if isinstance(row, dict)]
            except Exception:
                pass
    return None


def run_executor_with_v2_core(
    *,
    account: ex.AccountSnapshot,
    target_weights: dict[str, float],
    meta: dict[str, ex.AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    adapter: ex.ExchangeAdapter,
    limits: ex.RiskLimits,
    data_root: Path,
    execute_testnet: bool = False,
    strategy_id: str = "testnet_executor",
    asset_ctxs: dict[str, Any] | None = None,
    reference_px: dict[str, float] | None = None,
    foreign_coins: set[str] | None = None,
    foreign_order_oids: set[int] | None = None,
    recent_fills: list[dict[str, Any]] | None = None,
    circuit_breaker_data_root: Path | None = None,
    max_pos_drift_usd: float = 25.0,
    cycle_id: str | int | None = None,
    now_ms: int | None = None,
    **rebalance_kwargs: Any,
) -> dict[str, Any]:
    """Route a Testnet/dry-run rebalance cycle through Architecture v2.1 ``ExecutionCore``.

    Opens the worker-side SQLite WAL ``OrderLedger`` at ``default_order_ledger_path(data_root)``,
    builds an ``InstrumentRegistry`` from already-fetched Testnet ``asset_ctxs``/``meta``/``bbo``
    (zero extra network calls), wraps live adapters in ``TestnetExecutorVenueAdapter``, runs
    fail-closed ``reconcile_on_boot()`` on live tracked state (with cold-start migration grace on
    a brand-new empty ledger), executes via ``core.execute_rebalance(...)``, and atomically exports
    ``data_root / "hl_order_ledger" / "summary.json"`` for ``:ro`` backend consumers.
    """
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_strategy_id = str(strategy_id or "testnet_executor").strip() or "testnet_executor"
    ledger_path = default_order_ledger_path(data_root)
    summary_json_path = ledger_path.parent / "summary.json"

    hold_only_pair_coins = _compute_hold_only_pair_coins(
        account=account,
        target_weights=target_weights,
        pair_groups=rebalance_kwargs.get("pair_groups"),
        bbo=bbo,
        reference_px=reference_px,
    )
    registry, eligibility_policy = _build_testnet_instrument_registry(
        asset_ctxs=asset_ctxs,
        meta=meta,
        bbo=bbo,
        limits=limits,
        hold_only_pair_coins=hold_only_pair_coins,
        ts_ms=ts_now,
    )

    with OrderLedger(ledger_path) as ledger:
        venue_adapter = _prepare_v2_venue_adapter(
            adapter,
            execute_testnet=execute_testnet,
            ledger=ledger,
            strategy_id=eff_strategy_id,
        )
        core = ec.ExecutionCore(
            adapter=venue_adapter,
            registry=registry,
            ledger=ledger,
            eligibility_policy=eligibility_policy,
            strategy_id=eff_strategy_id,
        )

        boot_report = None
        if execute_testnet:
            foreign_c = {str(c) for c in (foreign_coins or set()) if c}
            foreign_oids = {int(o) for o in (foreign_order_oids or set())}
            has_tracked_state = bool(
                ledger.get_open_orders(venue=venue_adapter.mode)
                or ledger.get_net_positions(venue=venue_adapter.mode)
            )
            has_non_foreign_exchange_state = any(
                c not in foreign_c and abs(float(sz or 0.0)) > 1e-12
                for c, sz in account.positions_sz.items()
            ) or any(
                isinstance(oo, dict)
                and str(oo.get("coin") or "") not in foreign_c
                and ex.safe_int(oo.get("oid")) not in foreign_oids
                for oo in account.open_orders
            )
            # Strictly fail closed whenever the ledger already tracks open orders or net positions,
            # or when a fresh ledger boots against a flat exchange. On brand-new empty ledger cold-start
            # with pre-existing exchange positions/orders, skip spurious migration halt.
            if has_tracked_state or not has_non_foreign_exchange_state:
                mark_prices = _build_mark_prices(
                    account=account,
                    asset_ctxs=asset_ctxs,
                    bbo=bbo,
                    reference_px=reference_px,
                )
                eff_recent_fills = _resolve_boot_recent_fills(
                    recent_fills=recent_fills,
                    adapter=adapter,
                    venue_adapter=venue_adapter,
                    account=account,
                )
                boot_report = core.reconcile_on_boot(
                    exchange_open_orders=account.open_orders,
                    exchange_positions=account.positions_sz,
                    recent_fills=eff_recent_fills,
                    foreign_coins=foreign_coins,
                    foreign_order_oids=foreign_order_oids,
                    max_pos_drift_usd=max_pos_drift_usd,
                    mark_prices=mark_prices,
                    now_ms=ts_now,
                )

        call_kwargs: dict[str, Any] = dict(rebalance_kwargs)
        if asset_ctxs is not None and "asset_ctxs" not in call_kwargs:
            call_kwargs["asset_ctxs"] = asset_ctxs
        if reference_px is not None and "reference_px" not in call_kwargs:
            call_kwargs["reference_px"] = reference_px
        if foreign_coins is not None and "foreign_coins" not in call_kwargs:
            call_kwargs["foreign_coins"] = foreign_coins
        if foreign_order_oids is not None and "foreign_order_oids" not in call_kwargs:
            call_kwargs["foreign_order_oids"] = foreign_order_oids
        if circuit_breaker_data_root is not None and "data_root" not in call_kwargs:
            call_kwargs["data_root"] = circuit_breaker_data_root

        orig_ec_exec = ec.execute_rebalance_cycle
        needs_sync = orig_ec_exec is not ex.execute_rebalance_cycle
        if needs_sync:
            ec.execute_rebalance_cycle = ex.execute_rebalance_cycle  # type: ignore[assignment]
        try:
            result = core.execute_rebalance(
                account=account,
                target_weights=target_weights,
                meta=meta,
                bbo=bbo,
                limits=limits,
                cycle_id=cycle_id,
                now_ms=ts_now,
                summary_json_path=summary_json_path,
                **call_kwargs,
            )
        finally:
            if needs_sync:
                ec.execute_rebalance_cycle = orig_ec_exec  # type: ignore[assignment]

        if not summary_json_path.is_file():
            ledger.export_summary_json(summary_json_path, now_ms=ts_now)

        core_meta = result.get("execution_core")
        if isinstance(core_meta, dict):
            core_meta["boot_reconciliation"] = boot_report.to_dict() if boot_report is not None else None
            core_meta["ledger_summary_path"] = str(summary_json_path)
            core_meta["registry_enabled"] = registry is not None
        return result


@app.command()
def main(
    state_json: Path | None = typer.Option(None, help="Metamodel paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)"),
    signal_source: str | None = typer.Option(
        None,
        help="Target signal source: 'stat_arb', 'spot_perp', 'xs_funding_shock', 'spot_perp+stat_arb', 'stat_arb+xs_funding_shock', or 'metamodel' (or HL_TESTNET_SIGNAL_SOURCE)",
    ),
    stat_arb_state_json: Path | None = typer.Option(
        None,
        help="Stat-Arb paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    spot_perp_state_json: Path | None = typer.Option(
        None,
        help="Spot-Perp paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    xs_funding_shock_state_json: Path | None = typer.Option(
        None,
        help="XS Funding-Shock paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    xs_funding_vr_state_json: Path | None = typer.Option(
        None,
        help="XS Funding-VR paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    micro_alpha_state_json: Path | None = typer.Option(
        None,
        help="Micro-Alpha paper state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    xs_meta_combiner_state_json: Path | None = typer.Option(
        None,
        help="XS Meta-Combiner state.json (defaults under HL_DATA_ROOT/HL_DATA_DIR)",
    ),
    allow_coins: str | None = typer.Option(
        None,
        help="Optional comma-separated coin allowlist for new entries (default: HL_TESTNET_ALLOW_COINS or liquid stat_arb allowlist 'BTC,ETH,SOL,HYPE,ARB,OP,SUI,AVAX'; '*'/'ALL' opts out to dynamic liquidity whitelist)",
    ),
    blocked_coins: str | None = typer.Option(
        None,
        help="Comma-separated coins blocked from new entries (default: HL_TESTNET_BLOCKED_COINS or DEFAULT_TESTNET_BLOCKED_COINS; 'NONE'/'-' disables)",
    ),
    max_active_coins: int | None = typer.Option(
        None,
        help="Max active non-zero target coins (default: HL_TESTNET_MAX_ACTIVE_COINS, or 10 when equity <= $10,000, else 0=unlimited)",
    ),
    targets: str | None = typer.Option(None, help="Optional override, e.g. BTC=0.10,ETH=-0.10"),
    execute_testnet: bool = typer.Option(False, help="Submit live orders to Hyperliquid TESTNET (requires env keys)"),
    simulated_equity_usd: float = typer.Option(10_000.0, help="Equity used in dry-run when no Testnet account is set"),
    max_child_usd: float | None = typer.Option(None, help="Max USD per sliced ALO child order (default: HL_TESTNET_MAX_CHILD_USD or 1000)"),
    allow_only_isolated: bool = typer.Option(False, help="Allow opening exchange onlyIsolated/strictIsolated coins"),
    default_isolated_leverage: int = typer.Option(2, help="Safe leverage cap for isolated-only coins when enabled"),
    default_cross_leverage: int = typer.Option(3, help="Default cross-margin leverage applied before new entries"),
    max_capital_loss_pct: float | None = typer.Option(
        None,
        help="Flatten and stay halted once equity is this % below net deposited capital (default: HL_TESTNET_MAX_CAPITAL_LOSS_PCT or 10.0; 0 disables)",
    ),
    max_entry_spread_bps: float | None = typer.Option(
        None,
        help="Max BBO spread (bps) allowed when opening new exposure (default: HL_TESTNET_MAX_ENTRY_SPREAD_BPS or 10.0; 0 disables)",
    ),
    min_entry_top5_depth_usd: float | None = typer.Option(
        None,
        help="Min top-5 L2 USD depth per side required for new entries (default: HL_TESTNET_MIN_TOP5_DEPTH_USD or 5000.0)",
    ),
    min_entry_depth_order_mult: float = typer.Option(
        5.0,
        help="Require top-5 L2 depth per side >= N x planned entry order notional",
    ),
    max_entry_oracle_dev_pct: float | None = typer.Option(
        None,
        help="Max book-mid deviation (%) from oracle allowed for new entries (default: HL_TESTNET_MAX_ORACLE_DEV_PCT or 0.15)",
    ),
    max_major_oracle_dev_pct: float | None = typer.Option(
        None,
        help="Optional looser oracle deviation (%) for liquid majors BTC/ETH/SOL/HYPE (default: HL_TESTNET_MAX_MAJOR_ORACLE_DEV_PCT or 0.0 = use max_entry_oracle_dev_pct)",
    ),
    max_alt_coin_weight: float | None = typer.Option(
        None,
        help="Max single-coin weight for non-major altcoins outside BTC/ETH/SOL/HYPE (default: HL_TESTNET_MAX_ALT_WEIGHT or 0.05)",
    ),
    max_exit_oracle_collar_pct: float | None = typer.Option(
        None,
        help="Passive ALO price collar (%) around oracle on reduce-only closes when margin is healthy (default: HL_TESTNET_MAX_EXIT_COLLAR_PCT or 3.0)",
    ),
    max_abs_funding_apr_pct: float | None = typer.Option(
        None,
        help="Max |funding APR %| allowed for new entries (default: HL_TESTNET_MAX_ABS_FUNDING_APR_PCT or 50.0; 0 disables)",
    ),
    max_abs_premium_bps: float | None = typer.Option(
        None,
        help="Max |mark-oracle premium bps| allowed for new entries (default: HL_TESTNET_MAX_ABS_PREMIUM_BPS or 25.0; 0 disables)",
    ),
    min_entry_day_vol_usd: float | None = typer.Option(
        None,
        help="Min 24h notional volume (USD, Mainnet unless HL_TESTNET_LIQUIDITY_CTX_SOURCE=testnet) required for new entries (default: HL_TESTNET_MIN_ENTRY_DAY_VOL_USD or 50000000.0; 0 disables)",
    ),
    min_entry_oi_usd: float | None = typer.Option(
        None,
        help="Min open interest (USD, Mainnet unless HL_TESTNET_LIQUIDITY_CTX_SOURCE=testnet) required for new entries (default: HL_TESTNET_MIN_ENTRY_OI_USD or 15000000.0; 0 disables)",
    ),
    max_coin_unrealized_loss_pct_equity: float | None = typer.Option(
        None,
        help="Per-coin unrealized loss stop-loss (% of equity; default: HL_TESTNET_MAX_COIN_UNREALIZED_LOSS_PCT_EQUITY or 1.5; 0 disables)",
    ),
    coin_stop_loss_cooldown_hours: float | None = typer.Option(
        None,
        help="Cooldown hours blocking re-entry after a per-coin stop-loss (default: HL_TESTNET_COIN_SL_COOLDOWN_HOURS or 24.0; 0 disables)",
    ),
    max_post_trade_net_delta_pct: float | None = typer.Option(
        None,
        help="Max post-trade net delta (% of perp equity) in EXEC-10 gate (default: HL_TESTNET_MAX_POST_TRADE_NET_DELTA_PCT or 3.0)",
    ),
    neutralize_net: bool = typer.Option(True, help="Re-center HL weights to dollar-neutral for single-venue Testnet"),
    telegram: bool = typer.Option(False, help="Send Rich HTML summary to Telegram"),
    audit_log: Path | None = typer.Option(
        None, help="Append-only execution audit log (default: data/paper/hl_testnet_audit.jsonl in live mode)"
    ),
    hwm_state: Path = typer.Option(
        ROOT / "data/paper/hl_testnet_hwm.json", help="Persisted equity high-water mark for the drawdown kill-switch"
    ),
    mm_audit_log: Path = typer.Option(
        ROOT / "data/paper/hl_mm_testnet/mm_audit.jsonl",
        help="MM order log; its order ids (and their coins) are excluded from executor cancels/closes",
    ),
    mm_coins: str | None = typer.Option(
        None, help="Comma-separated coins owned by the MM on this address (default: env HL_MM_COINS)"
    ),
    onchain_events_json: Path = typer.Option(
        ROOT / "data/paper/hl_onchain_events/latest_snapshot.json",
        help="Onchain events snapshot JSON; H6-stressed coins are blocked from new entries",
    ),
    leg_chase_timeout_s: float = typer.Option(
        20.0,
        help="Seconds to wait for opposing ALO leg in paired trades before IOC chase, unwind, or residual delta catch-up",
    ),
    max_unhedged_leg_usd: float = typer.Option(
        25.0,
        help="Max unhedged paired leg imbalance (USD) before leg-risk guard triggers",
    ),
    max_residual_delta_pct_nav: float | None = typer.Option(
        None,
        help="Max residual portfolio delta (% of NAV) before 90s leg/beta-hedge catch-up triggers (default: HL_TESTNET_MAX_RESIDUAL_DELTA_PCT_NAV or 2.5; 0 disables)",
    ),
    stop_loss_cooldowns_path: Path | None = typer.Option(
        None,
        help="Optional per-coin stop-loss cooldown JSON path (defaults under audit_log/hwm_state dir in live mode)",
    ),
    auto_transfer_spot_usdc: bool | None = typer.Option(
        None,
        "--auto-transfer-spot-usdc/--no-auto-transfer-spot-usdc",
        help="Explicit opt-in Testnet-only Spot USDC -> Perps usdClassTransfer when perps equity < min floor (default: HL_TESTNET_AUTO_TRANSFER_SPOT_USDC=false)",
    ),
    min_perps_equity_usd: float | None = typer.Option(
        None,
        help="Minimum Perps equity USD before flagging spot_to_perp_transfer_needed (default: HL_TESTNET_MIN_PERPS_EQUITY_USD or 50.0)",
    ),
    spot_usdc_buffer_usd: float | None = typer.Option(
        None,
        help="Spot USDC buffer retained on opt-in Testnet Spot->Perps transfer (default: HL_TESTNET_SPOT_USDC_BUFFER_USD or 10.0)",
    ),
    two_leg_sequential: bool | None = typer.Option(
        None,
        "--two-leg-sequential/--no-two-leg-sequential",
        help="Execute paired entries sequentially (less-liquid ALO leg first -> confirm fill -> hedge liquid leg; default: HL_TESTNET_TWO_LEG_SEQUENTIAL or false)",
    ),
    two_leg_first_leg_timeout_s: float = typer.Option(
        12.0,
        help="Seconds to wait for the less-liquid ALO leg to fill before cancelling in two-leg sequential mode",
    ),
    two_leg_second_leg_timeout_s: float = typer.Option(
        0.0,
        help="Seconds to poll the second ALO leg before IOC completion/unwind (0.0 preserves legacy single-poll)",
    ),
    leg_chase_mid_shift_bps: float = typer.Option(
        5.0,
        help="Mid-price shift (bps) on second ALO leg that triggers immediate chase/completion",
    ),
    ioc_chase_slippage_bps: float | None = typer.Option(
        None,
        help="Controlled IOC crossing slippage collar in bps for leg chase/unwind (default: HL_TESTNET_IOC_SLIPPAGE_BPS or 5.0)",
    ),
    max_ioc_slippage_bps: float = typer.Option(
        15.0,
        help="Maximum allowed IOC crossing slippage collar in bps for leg completion/unwind",
    ),
    watchdog_only: bool = typer.Option(
        False,
        "--watchdog-only/--no-watchdog-only",
        help="Protective reduce-only watchdog mode: never opens new entries; unwinds kill-switch/stop-loss/orphans/unhedged delta only",
    ),
    use_execution_core: bool = typer.Option(
        True,
        "--use-execution-core/--no-use-execution-core",
        help="Route execution through v2.1 ExecutionCore + SQLite WAL OrderLedger + reconcile_on_boot() (env HL_USE_EXECUTION_CORE)",
    ),
) -> None:
    _load_dotenv(ROOT / ".env")
    paper_root = _default_paper_root()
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
    )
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

    eff_max_child_usd = max_child_usd if max_child_usd is not None else _env_float("HL_TESTNET_MAX_CHILD_USD", 1_000.0)
    eff_cap_loss_pct = (
        max_capital_loss_pct
        if max_capital_loss_pct is not None
        else _env_float("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", 10.0)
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
    adapter: ex.ExchangeAdapter | None = None
    spot_transfer_result: dict[str, object] | None = None
    eff_audit_log = (
        audit_log
        if audit_log is not None
        else ((hwm_state.parent / "hl_testnet_audit.jsonl") if execute_testnet else None)
    )
    eff_use_execution_core = bool(use_execution_core)
    raw_use_core = os.getenv("HL_USE_EXECUTION_CORE")
    if eff_use_execution_core and raw_use_core is not None and raw_use_core.strip():
        eff_use_execution_core = _env_flag("HL_USE_EXECUTION_CORE", True)
    default_hwm = ROOT / "data/paper/hl_testnet_hwm.json"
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
        mm_order_oids = ex.load_logged_order_oids(mm_audit_log)
        mm_recent_min_ts = int(account.observed_at_ms or time.time() * 1000) - 6 * 3_600_000
        raw_mm_coins = mm_coins if mm_coins is not None else os.getenv("HL_MM_COINS", "")
        foreign_coin_set = (
            {c.strip() for c in raw_mm_coins.split(",") if c.strip()}
            | ex.load_logged_order_coins(mm_audit_log, min_ts_ms=mm_recent_min_ts)
            | {str(o.get("coin") or "") for o in account.open_orders if ex.safe_int(o.get("oid")) in mm_order_oids}
        )
        foreign_coin_set.discard("")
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
    if limits.max_active_coins > 0:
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
            feasible = xs_constraints.trim(valid_targets, {}, 1.0, 1e-4)
            if feasible is not None:
                valid_targets = {coin: w for coin, w in feasible.items() if w}

    if adapter is None:
        if execute_testnet:
            if not (priv_key and account_addr):
                raise typer.BadParameter("HL_TESTNET_PRIVATE_KEY and HL_TESTNET_ACCOUNT_ADDRESS are required for --execute-testnet")
            adapter = ex.HyperliquidTestnetSDKAdapter(priv_key, account_addr)
        else:
            adapter = ex.DryRunAdapter()
    # Cap HWM ratcheting at oracle-adjusted equity so thin-book mark spikes cannot inflate HWM,
    # and never mutate persisted HWM or production audit log during dry-run executions.
    oracle_eq = risk.oracle_adjusted_equity_usd(account, asset_ctxs) if asset_ctxs else account.equity_usd
    cur_net_flow: float | None = None
    raw_prev_net_flow: float | None = None
    if account_addr:
        try:
            with httpx.Client(timeout=15.0) as ledger_client:
                ledger = pta.fetch_all_user_ledger_updates(ledger_client, account_addr)
            cur_net_flow = pta.net_external_usdc_flow_usd(ledger, account_addr)
            if cur_net_flow is None:
                cur_net_flow = 0.0  # ledger readable but no external flows yet
        except Exception:  # noqa: BLE001 - ledger outage: keep the stored HWM unchanged
            cur_net_flow = None
    with ex.hwm_file_lock(hwm_state):
        stored_hwm = ex.load_high_water_mark(hwm_state) if account_addr else 0.0
        if account_addr:
            raw_prev_net_flow = ex.load_hwm_net_flow(hwm_state)
            prev_last_eq = ex.load_hwm_last_equity(hwm_state)
            prev_net_flow = raw_prev_net_flow
            if prev_net_flow is None and cur_net_flow is not None and stored_hwm > 0:
                prev_net_flow = cur_net_flow  # first run with flow tracking: baseline, no adjustment
            stored_hwm = ex.flow_adjusted_high_water_mark(
                stored_hwm,
                prev_net_flow,
                cur_net_flow,
                current_equity_usd=oracle_eq,
                pre_flow_equity_usd=prev_last_eq,
            )
            reanchor_audit_path = audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl")
            gross_ntl = ex.account_gross_notional_usd(account, reference_px=reference_px, bbo=bbo)
            stored_hwm, _ = ex.reanchor_hwm_after_flatten(
                hwm_state,
                reanchor_audit_path,
                stored_hwm=stored_hwm,
                oracle_equity_usd=oracle_eq,
                gross_notional_usd=gross_ntl,
                now_ms=account.observed_at_ms,
                net_external_flow_usd=cur_net_flow,
                persist=bool(execute_testnet and ex.hwm_persist_allowed(cur_net_flow, raw_prev_net_flow)),
            )
        # Net external capital; on a ledger outage fall back to the last stored baseline.
        capital_base = cur_net_flow if cur_net_flow is not None else raw_prev_net_flow
        # The floor gate measures loss against the unit-NAV base the risk probe owns, so moving
        # capital to another wallet does not read as a loss (read-only here; the probe persists).
        capital_floor_base = (
            risk.resolve_capital_floor_base(
                hwm_state.with_name(risk.CAPITAL_FLOOR_STATE_NAME),
                equity_usd=oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else account.equity_usd,
                cur_net_flow_usd=cur_net_flow,
                audit_log_path=audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl"),
                persist=False,
            )
            if account_addr
            else None
        )
        ratchet_eq = oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else 0.0
        hwm = max(stored_hwm, ratchet_eq)
        if execute_testnet and account_addr and math.isfinite(account.equity_usd) and account.equity_usd > 0.0 and hwm > 0.0:
            if ex.hwm_persist_allowed(cur_net_flow, ex.load_hwm_net_flow(hwm_state)):
                ex.save_high_water_mark(
                    hwm_state, hwm, net_external_flow_usd=cur_net_flow, last_equity_usd=oracle_eq
                )
    if (
        eff_auto_transfer_spot
        and collateral_diag["spot_to_perp_transfer_needed"]
        and float(collateral_diag["recommended_transfer_usd"]) > 0.0
    ):
        from hl_quant.hl_circuit_breaker import is_entries_halted

        now_xfer_ms = int(time.time() * 1000)
        cb_roots = tuple(
            dict.fromkeys(
                p
                for p in (eff_audit_log.parent if eff_audit_log is not None else None, hwm_state.parent)
                if p is not None
            )
        )
        cb_halted = False
        cb_reason = ""
        for cb_root in cb_roots:
            halted_i, reason_i = is_entries_halted(cb_root, now_ms=now_xfer_ms)
            if halted_i:
                cb_halted = True
                cb_reason = str(reason_i or "halted")
                break
        eff_dd_eq_xfer = (
            min(account.equity_usd, float(oracle_eq))
            if (oracle_eq is not None and math.isfinite(oracle_eq))
            else account.equity_usd
        )
        dd_pct_xfer = ex.drawdown_pct(eff_dd_eq_xfer, hwm)
        dd_breached = bool(limits.max_drawdown_pct > 0 and dd_pct_xfer >= limits.max_drawdown_pct)
        cap_loss_xfer = ex.capital_loss_pct(
            eff_dd_eq_xfer, capital_floor_base if capital_floor_base is not None else capital_base
        )
        cap_floor_breached = bool(
            limits.max_capital_loss_pct > 0
            and cap_loss_xfer is not None
            and cap_loss_xfer >= limits.max_capital_loss_pct
        )
        transfer_block_reasons: list[str] = []
        if cb_halted:
            transfer_block_reasons.append(f"global_circuit_breaker:{cb_reason}")
        if dd_breached:
            transfer_block_reasons.append(f"drawdown_limit:{dd_pct_xfer:.2f}%>={limits.max_drawdown_pct:.2f}%")
        if cap_floor_breached:
            transfer_block_reasons.append(f"capital_floor:{cap_loss_xfer:.2f}%>={limits.max_capital_loss_pct:.2f}%")
        if transfer_block_reasons:
            spot_transfer_result = {
                "mode": "testnet_live" if execute_testnet else "dry_run",
                "action": "usdClassTransfer",
                "to_perp": True,
                "testnet_url": ex.TESTNET_API_URL,
                "amount_usd": 0.0,
                "available_spot_usdc_usd": float(collateral_diag["available_spot_usdc_usd"]),
                "spot_buffer_usd": eff_spot_buf,
                "status": "blocked_by_risk_gate",
                "transferred": False,
                "blocked_reasons": transfer_block_reasons,
            }
        else:
            try:
                spot_transfer_result = adapter.transfer_spot_usdc_to_perps(
                    float(collateral_diag["recommended_transfer_usd"]),
                    available_spot_usdc_usd=float(collateral_diag["available_spot_usdc_usd"]),
                    spot_buffer_usd=eff_spot_buf,
                )
            except Exception as exc:  # noqa: BLE001 - never abort protective cancels/reduce-only unwinds
                spot_transfer_result = {
                    "mode": "testnet_live" if execute_testnet else "dry_run",
                    "action": "usdClassTransfer",
                    "to_perp": True,
                    "testnet_url": ex.TESTNET_API_URL,
                    "amount_usd": 0.0,
                    "available_spot_usdc_usd": float(collateral_diag["available_spot_usdc_usd"]),
                    "spot_buffer_usd": eff_spot_buf,
                    "status": "error",
                    "transferred": False,
                    "error": _redact_transfer_error(f"{type(exc).__name__}: {exc}"),
                }
        if eff_audit_log is not None and execute_testnet:
            # Write transfer records to a dedicated sibling log so hl_testnet_audit.jsonl remains
            # strictly cycle-schema records for reanchor_hwm_after_flatten and Prometheus tails.
            transfer_audit_path = eff_audit_log.with_name("hl_testnet_transfers.jsonl")
            try:
                transfer_audit_path.parent.mkdir(parents=True, exist_ok=True)
                audit_rec = {
                    "ts_ms": now_xfer_ms,
                    "event": "spot_to_perp_collateral_transfer",
                    "testnet_url": ex.TESTNET_API_URL,
                    "collateral_before": collateral_diag,
                    **spot_transfer_result,
                }
                with transfer_audit_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(audit_rec, default=str) + "\n")
            except OSError:
                pass
        if execute_testnet and account_addr and spot_transfer_result.get("transferred"):
            try:
                with httpx.Client(timeout=15.0) as xfer_client:
                    account = ex.fetch_testnet_account(xfer_client, account_addr)
                collateral_diag = ex.diagnose_spot_to_perp_collateral(
                    account,
                    min_perps_equity_usd=eff_min_perps_eq,
                    spot_buffer_usd=eff_spot_buf,
                )
                perp_eq = ex.effective_perp_equity_usd(account)
                oracle_eq = risk.oracle_adjusted_equity_usd(account, asset_ctxs) if asset_ctxs else account.equity_usd
            except Exception as exc:  # noqa: BLE001 - continue cleanly to rebalance/unwind with existing snapshot
                spot_transfer_result["account_refresh_error"] = _redact_transfer_error(
                    f"{type(exc).__name__}: {exc}"
                )
    exec_kwargs: dict[str, object] = {}
    if stop_loss_cooldowns_path is not None:
        exec_kwargs["stop_loss_cooldowns_path"] = eff_sl_cooldowns_path
    if watchdog_only:
        exec_kwargs["watchdog_reduce_only"] = True

    def _run_rebalance_cycle(extra_kwargs: dict[str, Any]) -> dict[str, Any]:
        common_kwargs: dict[str, Any] = {
            "high_water_mark_usd": hwm,
            "audit_log_path": eff_audit_log,
            "funding_apr_by_coin": funding_apr_by_coin,
            "skipped_unquoted_coins": skipped_unquoted,
            "book_tops": book_tops,
            "reference_px": reference_px,
            "foreign_order_oids": mm_order_oids,
            "foreign_coins": foreign_coin_set,
            "orphan_target_weights": intended_targets,
            "oracle_equity_usd": oracle_eq,
            "capital_base_usd": capital_base,
            "capital_floor_base_usd": capital_floor_base,
            "book_depth_usd": book_depth_usd,
            "blocked_entry_coins": h6_blocked | liq_blocked | allowlist_blocked,
            "asset_ctxs": asset_ctxs,
            "pair_groups": sa_final_pairs if uses_stat_arb else None,
            "pair_controller_state_path": (
                eff_audit_log.with_name("pair_controller_state.json") if eff_audit_log is not None else None
            ),
            "paper_universe": sorted(all_raw_target_coins) if targets is None else None,
            **({"xs_constraints": xs_constraints} if xs_constraints is not None else {}),
            **extra_kwargs,
        }
        if adapter is None:
            raise RuntimeError("Missing execution adapter")
        if eff_use_execution_core:
            return run_executor_with_v2_core(
                account=account,
                target_weights=valid_targets,
                meta=meta,
                bbo=bbo,
                adapter=adapter,
                limits=limits,
                data_root=ledger_data_root,
                execute_testnet=execute_testnet,
                strategy_id=eff_src,
                **common_kwargs,
            )
        return ex.execute_rebalance_cycle(
            account,
            valid_targets,
            meta,
            bbo,
            adapter,
            limits=limits,
            **common_kwargs,
        )

    cycle_lock_cm = (
        ex.hwm_file_lock(hwm_state.with_name("testnet_executor_cycle"))
        if execute_testnet
        else contextlib.nullcontext()
    )
    leg_reconciliation: dict[str, object] | None = None
    with cycle_lock_cm:
        if watchdog_only:
            wd_managed_pos = [
                c
                for c, sz in account.positions_sz.items()
                if c not in foreign_coin_set and abs(float(sz or 0.0)) > 1e-12
            ]
            wd_violations = ex.check_kill_switch(
                account,
                valid_targets,
                bbo,
                limits,
                high_water_mark_usd=hwm,
                now_ms=account.observed_at_ms,
                retained_coins=foreign_coin_set,
                oracle_equity_usd=oracle_eq,
                capital_base_usd=capital_base,
                capital_floor_base_usd=capital_floor_base,
            )
            wd_hard_data = any(v.startswith(ex.HARD_DATA_VIOLATIONS) for v in wd_violations)
            wd_orphans = (
                ex.plan_orphan_unwind_orders(
                    account,
                    meta,
                    bbo,
                    book_tops,
                    reference_px,
                    limits=limits,
                    exclude_coins=foreign_coin_set,
                    target_weights=intended_targets,
                )
                if (limits.unwind_unquoted_orphans and not wd_hard_data)
                else []
            )
            wd_sl_triggered = bool(pre_sl_active_coins and any(c in wd_managed_pos for c in pre_sl_active_coins))
            if wd_violations or wd_orphans or wd_sl_triggered:
                result = _run_rebalance_cycle(exec_kwargs)
            else:
                if eff_use_execution_core:
                    wd_ledger_path = default_order_ledger_path(ledger_data_root)
                    with OrderLedger(wd_ledger_path) as wd_ledger:
                        wd_ledger.export_summary_json(
                            wd_ledger_path.parent / "summary.json",
                            now_ms=int(time.time() * 1000),
                        )
                result = {
                    "mode": "testnet_live" if execute_testnet else "dry_run",
                    "status": "watchdog_flat" if not wd_managed_pos else "watchdog_ok",
                    "watchdog_only": True,
                    "watchdog_reduce_only": True,
                    "violations": [],
                    "cancelled_count": 0,
                    "placed_count": 0,
                    "rejected_count": 0,
                    "total_notional_usd": 0.0,
                    "orphan_unwind_count": 0,
                    "orphan_positions": {},
                    "foreign_coins": sorted(foreign_coin_set),
                    "target_weights": valid_targets,
                    "orders": [],
                }
        else:
            with contextlib.ExitStack() as seq_stack:
                if eff_two_leg_seq and execute_testnet and account_addr:
                    seq_client = seq_stack.enter_context(httpx.Client(timeout=15.0))
                    _seq_depth_cache: dict[str, ex.BookDepthUSD] = {}

                    def _seq_fetch_bbo(cs: list[str]) -> dict[str, tuple[float, float, int]]:
                        tops_i, depth_i = ex.fetch_testnet_book_tops_and_depth(seq_client, cs)
                        _seq_depth_cache.clear()
                        _seq_depth_cache.update(depth_i)
                        return ex.two_sided_bbo(tops_i)

                    exec_kwargs["fetch_account_fn"] = lambda: ex.fetch_testnet_account(seq_client, account_addr)
                    exec_kwargs["fetch_bbo_fn"] = _seq_fetch_bbo
                    exec_kwargs["fetch_reference_px_fn"] = lambda: {
                        c: ctx.oracle_px for c, ctx in risk.fetch_testnet_asset_ctxs(seq_client).items()
                    }
                    exec_kwargs["fetch_book_depth_fn"] = lambda cs: {
                        c: _seq_depth_cache[c] for c in cs if c in _seq_depth_cache
                    }
                result = _run_rebalance_cycle(exec_kwargs)
        post_sl_targets = result["target_weights"] if isinstance(result.get("target_weights"), dict) else valid_targets
        has_paired_targets = any(w > 1e-9 for w in post_sl_targets.values()) and any(
            w < -1e-9 for w in post_sl_targets.values()
        )
        cycle_status = str(result.get("status") or "")
        derisk_mode = str(result.get("derisk_mode") or "")
        cycle_violations = list(result.get("violations") or [])
        hard_data_cycle = any(str(v).startswith(ex.HARD_DATA_VIOLATIONS) for v in cycle_violations)
        entries_allowed = (
            not watchdog_only
            and cycle_status not in ("kill_switch_triggered", "halted", "circuit_breaker_halted", "error")
            and derisk_mode not in ("halt", "flatten", "reduce_only", "orphan_unwind_only")
            and not cycle_violations
            and not bool(result.get("boot_reconciliation_halted"))
        )
        has_open_managed_pos = False
        residual_delta_pct_nav = 0.0
        residual_delta_usd = 0.0
        if perp_eq > 0.0:
            managed_res = (set(post_sl_targets.keys()) | set(account.positions_sz.keys())) - foreign_coin_set
            has_open_managed_pos = any(
                abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12 for c in managed_res
            )
            net_res_usd = 0.0
            for c in managed_res:
                sz = float(account.positions_sz.get(c, 0.0) or 0.0)
                if abs(sz) <= 1e-12:
                    continue
                if c in account.position_notional_usd and abs(float(account.position_notional_usd[c])) > 0.0:
                    net_res_usd += float(account.position_notional_usd[c])
                elif c in bbo:
                    net_res_usd += sz * 0.5 * (bbo[c][0] + bbo[c][1])
            expected_res_net = perp_eq * sum(float(w) for c, w in post_sl_targets.items() if c not in foreign_coin_set)
            residual_delta_usd = abs(net_res_usd - expected_res_net)
            residual_delta_pct_nav = residual_delta_usd / perp_eq * 100.0
        two_leg_events = (
            (result.get("two_leg_sequential") or {}).get("events")
            if isinstance(result.get("two_leg_sequential"), dict)
            else []
        )
        unconfirmed_first_leg_coins = {
            str(c)
            for ev in (two_leg_events or [])
            if isinstance(ev, dict) and ev.get("first_leg_cancel_unconfirmed")
            for c in (ev.get("first_leg_coins") or [])
            if c
        }
        if watchdog_only:
            wd_imbalanced = has_open_managed_pos and (
                (eff_max_residual_delta_pct_nav > 0.0 and residual_delta_pct_nav > eff_max_residual_delta_pct_nav)
                or (eff_max_residual_delta_pct_nav <= 0.0 and residual_delta_usd > max_unhedged_leg_usd)
            )
            # Never immediately cancel freshly submitted kill-switch/SL/orphan reduce-only orders in the same tick.
            wd_placed_protective = cycle_status == "kill_switch_triggered" or int(result.get("placed_count", 0) or 0) > 0
            should_reconcile_legs = bool(
                execute_testnet and account_addr and not hard_data_cycle and not wd_placed_protective and wd_imbalanced
            )
        else:
            should_reconcile_legs = (
                execute_testnet
                and account_addr
                and entries_allowed
                and (
                    bool(unconfirmed_first_leg_coins)
                    or (result.get("placed_count", 0) > 0 and (has_paired_targets or eff_max_residual_delta_pct_nav > 0.0))
                    or (
                        has_open_managed_pos
                        and eff_max_residual_delta_pct_nav > 0.0
                        and residual_delta_pct_nav > eff_max_residual_delta_pct_nav
                    )
                )
            )
        if should_reconcile_legs:
            with httpx.Client(timeout=15.0) as leg_client:
                leg_reconciliation = ex.reconcile_unhedged_leg_imbalance(
                    adapter,
                    meta,
                    post_sl_targets,
                    fetch_account_fn=lambda: ex.fetch_testnet_account(leg_client, account_addr),
                    fetch_bbo_fn=lambda cs: ex.two_sided_bbo(ex.fetch_testnet_book_tops(leg_client, cs)),
                    fetch_reference_px_fn=lambda: {
                        c: ctx.oracle_px for c, ctx in risk.fetch_testnet_asset_ctxs(leg_client).items()
                    },
                    fetch_book_depth_fn=lambda cs: ex.fetch_testnet_book_tops_and_depth(leg_client, cs)[1],
                    limits=limits,
                    leg_chase_timeout_s=0.0 if watchdog_only else leg_chase_timeout_s,
                    max_unhedged_leg_usd=max_unhedged_leg_usd,
                    max_residual_delta_pct_nav=eff_max_residual_delta_pct_nav,
                    enable_beta_hedge_fallback=not watchdog_only,
                    allow_entry_orders=not watchdog_only,
                    force_residual_unwind=watchdog_only,
                    foreign_coins=foreign_coin_set,
                    initial_bbo=bbo,
                    pair_groups=sa_final_pairs if uses_stat_arb else None,
                    cancel_unconfirmed_coins=unconfirmed_first_leg_coins or None,
                )
            if watchdog_only and eff_audit_log is not None and leg_reconciliation and leg_reconciliation.get("actions"):
                wd_log_path = eff_audit_log.with_name("hl_testnet_watchdog.jsonl")
                try:
                    wd_log_path.parent.mkdir(parents=True, exist_ok=True)
                    wd_rec = {
                        "ts_ms": int(time.time() * 1000),
                        "event": "testnet_orphan_watchdog_reconcile",
                        "testnet_url": ex.TESTNET_API_URL,
                        "residual_delta_pct_nav": round(residual_delta_pct_nav, 4),
                        "leg_reconciliation": leg_reconciliation,
                    }
                    with wd_log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(wd_rec, default=str) + "\n")
                except OSError:
                    pass
        if xs_constraints is not None and execute_testnet and account_addr:
            try:
                with httpx.Client(timeout=15.0) as observer:
                    filled_account = ex.fetch_testnet_account(observer, account_addr)
                measured = check_account(xs_constraints, filled_account, bbo, foreign_coin_set)
                measured["observed_at_ms"] = filled_account.observed_at_ms
            except (httpx.HTTPError, ValueError, RuntimeError, OSError):
                measured = {"ok": False, "breaches": ["unconfirmed_fills"]}
            result["post_fill_neutrality"] = measured
            if not measured["ok"] and result.get("status") == "ok":
                result["status"] = "neutrality_review"
    tg_resp = None
    if telegram:
        token, chat_id, thread_id = pt.load_telegram_credentials(
            (ROOT / ".env",)
        )
        if token and chat_id:
            try:
                rich_html = ex.format_testnet_telegram_rich_html(account, result, bbo, hwm_usd=hwm)
                tg_resp = pt.send_telegram_rich_message(rich_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            except Exception as exc:
                typer.echo(f"telegram_warn={exc}", err=True)
    typer.echo(
        json.dumps(
            {
                "mode": "testnet_live" if execute_testnet else "testnet_dry_run",
                "testnet_url": ex.TESTNET_API_URL,
                "equity_usd": account.equity_usd,
                "perps_equity_usd": collateral_diag["perps_equity_usd"],
                "available_spot_usdc_usd": collateral_diag["available_spot_usdc_usd"],
                "spot_to_perp_transfer_needed": collateral_diag["spot_to_perp_transfer_needed"],
                "collateral_diagnostics": collateral_diag,
                "spot_transfer": spot_transfer_result,
                "valid_target_coins": len(valid_targets),
                "capped_active_coins_dropped": dropped_active_coins,
                "filtered_isolated_coins": filtered_isolated,
                "quoted_coins": len(bbo),
                **{k: v for k, v in result.items() if k not in {"orders", "mode"}},
                "leg_reconciliation": leg_reconciliation,
                "telegram": tg_resp,
                "sample_orders": result["orders"][:5],
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    app()
