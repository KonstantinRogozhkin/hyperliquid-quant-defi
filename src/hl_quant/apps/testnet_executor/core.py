"""Route one Testnet / dry-run rebalance cycle through the v2.1 ``ExecutionCore`` + SQLite ``OrderLedger``.

Moved verbatim from ``scripts/analytics/run_hl_testnet_executor.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

from hl_quant.execution import core as ec
from hl_quant.execution.adapters.hl_testnet import TestnetExecutorVenueAdapter
from hl_quant import hl_testnet_executor as ex
from hl_quant.domain.instruments import EligibilityPolicy, InstrumentRegistry
from hl_quant.log_safety import safe_exc_summary
from hl_quant.storage.ledger_baseline import ledger_is_unused, record_position_baseline
from hl_quant.storage.order_ledger import OrderLedger, default_order_ledger_path

_logger = logging.getLogger(__name__)

# What opening the ledger raises on a foreign owner, a read-only directory, a busy or a failing file.
LEDGER_OPEN_ERRORS = (sqlite3.Error, OSError, RuntimeError, ValueError)


def _open_writable_ledger(path: Path) -> OrderLedger:
    """The ledger, checked for writing: a read-only file opens well and fails on the first record."""
    ledger = OrderLedger(path)
    try:
        conn = ledger._require_conn()
        conn.execute("INSERT INTO order_events SELECT * FROM order_events WHERE 0")  # no row, but it needs write access
        conn.rollback()
    except LEDGER_OPEN_ERRORS:
        ledger.close()
        raise
    return ledger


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
        if isinstance(adapter, TestnetExecutorVenueAdapter):
            return adapter
        return TestnetExecutorVenueAdapter(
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


def ensure_position_baseline(
    ledger: OrderLedger,
    *,
    account: ex.AccountSnapshot,
    venue: str,
    foreign_coins: set[str] | None,
    mark_prices: dict[str, float] | None = None,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Record positions opened before a new or quarantined ledger existed, once, as its opening balance.

    Without it the first own fill makes the ledger "tracked" and the next boot reads the older position as
    drift, which halts entries for good. A ledger that already has history is never touched here: its
    difference with the exchange needs ``scripts/analytics/run_hl_testnet_ack_drift.py``.
    """
    if not ledger_is_unused(ledger, venue=venue):
        return []
    rows = record_position_baseline(
        ledger,
        account.positions_sz,
        venue=venue,
        reason="unused_ledger",
        foreign_coins=foreign_coins,
        mark_prices=mark_prices,
        now_ms=now_ms,
    )
    if rows:
        _logger.warning("order_ledger_position_baseline: %s", rows)
    return rows


@contextlib.contextmanager
def ledger_tracked_adapter(
    adapter: ex.ExchangeAdapter, *, data_root: Path, strategy_id: str
) -> Iterator[tuple[ex.ExchangeAdapter, bool]]:
    """``(adapter, tracked)`` for live orders sent after the core cycle, recorded in the same ``OrderLedger``.

    An order the ledger does not know shows up as position drift on the next boot and halts entries for good.
    When the ledger cannot be opened the plain adapter is yielded with ``tracked=False``: the caller may still
    reduce risk, but must not open positions.
    """
    try:
        ledger = _open_writable_ledger(default_order_ledger_path(data_root))
    except LEDGER_OPEN_ERRORS as exc:
        _logger.warning("order_ledger_unavailable_for_leg_reconcile: %s", safe_exc_summary(exc))
        yield adapter, False
        return
    with ledger:
        tracked = _prepare_v2_venue_adapter(adapter, execute_testnet=True, ledger=ledger, strategy_id=strategy_id)
        yield tracked, True  # type: ignore[misc]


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


def _protect_without_ledger(
    *, account: ex.AccountSnapshot, meta: dict[str, ex.AssetSpec], bbo: dict[str, tuple[float, float, int]],
    adapter: ex.ExchangeAdapter, limits: ex.RiskLimits, now_ms: int, **rebalance_kwargs: Any,
) -> dict[str, Any]:
    """One reduce-only cycle past the ledger: the kill switch and the stops must close positions without it.

    The targets are the positions already held, so nothing is traded unless a limit or a stop demands it: an order
    the ledger does not know halts entries on the next boot, and routine trims are not worth that. For the same reason
    a coin the paper books have left is kept: closing it alone would also leave its hedge naked.
    """
    equity = ex.effective_perp_equity_usd(account)
    held = {c: usd / equity for c, usd in account.position_notional_usd.items() if usd} if equity > 0.0 else {}
    kwargs = {**rebalance_kwargs, "watchdog_reduce_only": True, "paper_universe": None}
    result = ex.execute_rebalance_cycle(account, held, meta, bbo, adapter, limits=limits, now_ms=now_ms, **kwargs)
    result["ledger_unavailable"] = True
    return result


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
    fail-closed ``reconcile_on_boot()`` on live tracked state (a ledger that never tracked this venue
    first takes the exchange positions as its opening balance), executes via
    ``core.execute_rebalance(...)``, and atomically exports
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

    try:
        opened_ledger = _open_writable_ledger(ledger_path)
    except LEDGER_OPEN_ERRORS as exc:
        _logger.error("order_ledger_unavailable: reduce-only cycle without it: %s", safe_exc_summary(exc))
        return _protect_without_ledger(
            account=account, meta=meta, bbo=bbo, adapter=adapter, limits=limits, now_ms=ts_now, asset_ctxs=asset_ctxs,
            reference_px=reference_px, foreign_coins=foreign_coins, foreign_order_oids=foreign_order_oids,
            **({"data_root": circuit_breaker_data_root} if circuit_breaker_data_root is not None else {}),
            **rebalance_kwargs,
        )
    with opened_ledger as ledger:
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
        position_baseline: list[dict[str, Any]] = []
        if execute_testnet:
            foreign_c = {str(c) for c in (foreign_coins or set()) if c}
            foreign_oids = {int(o) for o in (foreign_order_oids or set())}
            mark_prices = _build_mark_prices(
                account=account,
                asset_ctxs=asset_ctxs,
                bbo=bbo,
                reference_px=reference_px,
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
            # Strictly fail closed whenever the ledger has any history, or when a fresh ledger boots against a
            # flat exchange. Only a ledger that never tracked this venue (new or quarantined file) takes the
            # pre-existing exchange positions as its opening balance instead of a spurious migration halt.
            if has_non_foreign_exchange_state and ledger_is_unused(ledger, venue=venue_adapter.mode):
                position_baseline = ensure_position_baseline(
                    ledger,
                    account=account,
                    venue=venue_adapter.mode,
                    foreign_coins=foreign_c,
                    mark_prices=mark_prices,
                    now_ms=ts_now,
                )
            else:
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
            core_meta["position_baseline"] = position_baseline
            core_meta["ledger_summary_path"] = str(summary_json_path)
            core_meta["registry_enabled"] = registry is not None
        return result
