"""Event-driven LowLatencyExecutionRunner consuming MarketDataBus snapshots (ADR-002).

Eliminates the 30-second batch quote-lifetime bottleneck by refreshing Avellaneda-Stoikov MM
quotes on millisecond WebSocket ticks with strict fail-closed safety:

1. Global ``circuit_breaker.json`` latch check (:func:`~hl_quant.hl_circuit_breaker.is_entries_halted`)
   and feed staleness / WS disconnect checks run FIRST — cancelling resting quotes and halting
   immediately on any breach.
2. Per-coin active quote age enforcement (``max_quote_age_ms = 1500.0`` default) with pure-ALO
   repricing via :func:`~hl_quant.hl_mm_avellaneda_stoikov.compute_as_quotes`, honoring
   :class:`~hl_quant.domain.instruments.InstrumentRegistry` Growth Mode (``0.30 bps`` maker)
   and :func:`~hl_quant.domain.instruments.is_crypto_dvol_sensitive_coin` (ensuring BTC DVOL
   never halts non-crypto TradFi HIP-3 markets).
3. ``INV-07``-compliant ``:00`` pre-settlement window detection (``[-300s, -5s]`` before UTC
   top-of-hour, deduplicated once per UTC settlement hour).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from hl_quant.data.market_data_bus import (
    MarketDataBus,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
)
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import (
    InstrumentRegistry,
    canonicalize_coin,
    is_crypto_dvol_sensitive_coin,
    is_hip3_growth_market,
)
from hl_quant.domain.mm_universe import (
    UnifiedMMUniverseResult,
    resolve_unified_mm_universe,
)
from hl_quant.execution_core import ExecutionCore, PaperL2QueueAdapter
from hl_quant.hl_circuit_breaker import is_entries_halted
from hl_quant.hl_mm_avellaneda_stoikov import (
    ASParams,
    MMQuoteDecision,
    compute_as_quotes,
)
from hl_quant.hl_testnet_executor import (
    AssetSpec,
    PlannedOrder,
    extract_hl_order_statuses,
    safe_int,
)
from hl_quant.order_ledger import (
    BootReconciliationReport,
    OrderEventType,
    OrderState,
)

_ORIG_IS_ENTRIES_HALTED = is_entries_halted

__all__ = [
    "LowLatencyRunnerConfig",
    "LowLatencyTickReport",
    "is_in_pre_settlement_window",
    "LowLatencyExecutionRunner",
]


# --------------------------------------------------------------------------- Config & Report


@dataclass(frozen=True, slots=True)
class LowLatencyRunnerConfig:
    """Configuration for :class:`LowLatencyExecutionRunner`."""

    max_quote_age_ms: float = 1_500.0
    max_feed_stale_ms: float = 5_000.0
    settlement_window_start_s: int = 300
    settlement_window_end_s: int = 5
    hip3_growth_only: bool = True
    dry_run: bool = True
    fast_scratch_age_sec: float = 0.0
    use_unified_mm_universe: bool = False
    min_quote_reprice_interval_ms: float = 0.0
    min_requote_deadband_bps: float = 0.0
    emergency_reprice_bps: float = 12.0


@dataclass(frozen=True, slots=True)
class LowLatencyTickReport:
    """Per-snapshot telemetry returned by :meth:`LowLatencyExecutionRunner.on_snapshot`."""

    ts_ms: int
    seq: int
    halted: bool
    halt_reason: str | None
    mm_quotes_refreshed: int
    stale_quotes_cancelled: int
    pre_settlement_triggered: bool
    orders_submitted: int
    cycle_latency_us: float


@dataclass(slots=True)
class _ActiveQuoteState:
    coin: str
    quoted_ts_ms: int
    bid_px: float | None
    ask_px: float | None
    bid_sz: float
    ask_sz: float
    resting_orders: list[tuple[int, str]]  # (oid, cloid)


# --------------------------------------------------------------------------- Pure Helpers


def is_in_pre_settlement_window(
    ts_ms: int,
    *,
    start_s: int = 300,
    end_s: int = 5,
) -> bool:
    """True when ``ts_ms`` falls in ``[-start_s, -end_s]`` before UTC top-of-hour (INV-07)."""
    if ts_ms < 0:
        return False
    sec_in_hour = (int(ts_ms) / 1000.0) % 3600.0
    secs_to_hour = 3600.0 - sec_in_hour
    lo = float(max(0, int(end_s)))
    hi = float(max(lo, int(start_s)))
    return lo <= secs_to_hour <= hi


def _price_moved_beyond_deadband(
    old_px: float | None,
    new_px: float | None,
    deadband_bps: float,
) -> bool:
    if old_px is None and new_px is None:
        return False
    if old_px is None or new_px is None:
        return True
    if old_px <= 0.0:
        return True
    move_bps = abs(new_px - old_px) / old_px * 1e4
    return move_bps >= max(0.0, float(deadband_bps))


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def _env_nonneg_float(name: str, default: float = 0.0) -> float:
    raw = str(os.environ.get(name, "")).strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return val if (math.isfinite(val) and val >= 0.0) else default


def _extract_resting_oid(envelope: dict[str, Any]) -> int | None:
    statuses, err = extract_hl_order_statuses(envelope.get("response"))
    if err is not None:
        return None
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("resting"), dict):
            return safe_int(st["resting"].get("oid"))
    return None


def _read_mm_universe_file(data_root: Path) -> tuple[list[str], dict[str, str]] | None:
    """Read synchronized post-eviction ``active_coins`` and ``toxic_evicted_coins`` from ``hl_mm_universe.json``."""
    uni_path = Path(data_root) / "hl_mm_universe.json"
    if not uni_path.is_file():
        return None
    try:
        doc = json.loads(uni_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(doc, Mapping):
        return None
    raw_active = doc.get("active_coins")
    if not isinstance(raw_active, list):
        return None

    evicted_map: dict[str, str] = {}
    raw_evicted = doc.get("toxic_evicted_coins")
    if isinstance(raw_evicted, Mapping):
        evicted_map = {str(k).strip(): str(v) for k, v in raw_evicted.items() if str(k).strip()}
    elif isinstance(raw_evicted, list):
        evicted_map = {str(k).strip(): "toxic_evicted" for k in raw_evicted if str(k).strip()}
    evicted_keys = {canonicalize_coin(c).upper() for c in evicted_map}

    clean_active: list[str] = []
    seen: set[str] = set()
    for raw_c in raw_active:
        c = str(raw_c or "").strip()
        if not c:
            continue
        k = canonicalize_coin(c).upper()
        if not k or k in seen or k in evicted_keys:
            continue
        seen.add(k)
        clean_active.append(c)

    if not clean_active and not evicted_map:
        return None
    return clean_active, evicted_map


def _trade_dedup_key(coin: str, tr: Mapping[str, Any]) -> str:
    tid = tr.get("tid")
    if tid is not None and str(tid).strip() != "":
        return f"tid:{coin}:{tid}"
    tx_hash = str(tr.get("hash") or "").strip()
    return f"fb:{coin}:{tr.get('time')}:{tr.get('side')}:{tr.get('px')}:{tr.get('sz')}:{tx_hash}"


# --------------------------------------------------------------------------- Event-Driven Runner


class LowLatencyExecutionRunner:
    """Fast zero-blocking event-driven execution runner consuming :class:`MarketDataSnapshot` ticks."""

    def __init__(
        self,
        *,
        config: LowLatencyRunnerConfig = LowLatencyRunnerConfig(),
        data_root: Path | None = None,
        execution_core: ExecutionCore | None = None,
        registry: InstrumentRegistry | None = None,
        factor_store: FactorStore | None = None,
        mm_coins: Sequence[str] | None = None,
        as_params: ASParams | None = None,
        as_params_by_coin: Mapping[str, ASParams] | None = None,
        on_pre_settlement: Callable[[MarketDataSnapshot], Any] | None = None,
        btc_dvol: float | None = None,
        btc_dvol_24h_ratio: float | None = None,
        default_sigma_1s_bps: float = 1.5,
    ) -> None:
        self.config: LowLatencyRunnerConfig = config
        self.data_root: Path | None = Path(data_root) if data_root is not None else None
        self.execution_core: ExecutionCore | None = execution_core
        self.registry: InstrumentRegistry | None = (
            registry if registry is not None else (execution_core.registry if execution_core is not None else None)
        )
        self.factor_store: FactorStore | None = (
            factor_store
            if factor_store is not None
            else (execution_core.factor_store if execution_core is not None else None)
        )
        self.mm_coins: tuple[str, ...] | None = (
            tuple(dict.fromkeys(str(c).strip() for c in mm_coins if str(c).strip()))
            if mm_coins is not None
            else None
        )
        self.as_params: ASParams | None = as_params
        self.as_params_by_coin: dict[str, ASParams] = dict(as_params_by_coin or {})
        self.on_pre_settlement: Callable[[MarketDataSnapshot], Any] | None = on_pre_settlement
        self.btc_dvol: float | None = btc_dvol
        self.btc_dvol_24h_ratio: float | None = btc_dvol_24h_ratio
        self.default_sigma_1s_bps: float = max(0.05, float(default_sigma_1s_bps))

        self._active_quotes: dict[str, _ActiveQuoteState] = {}
        self._triggered_settlement_hours: set[int] = set()
        self._inventory_open_ts_ms: dict[str, int] = {}
        self._inventory_open_sign: dict[str, int] = {}
        self._fast_scratch_age_sec: float = (
            float(config.fast_scratch_age_sec)
            if (math.isfinite(config.fast_scratch_age_sec) and config.fast_scratch_age_sec > 0.0)
            else _env_nonneg_float("HL_MM_FAST_SCRATCH_SEC", 0.0)
        )
        self._use_unified_mm_universe: bool = bool(config.use_unified_mm_universe) or _env_flag(
            "HL_MM_UNIFIED_UNIVERSE"
        )
        self._explicit_mm_coins: bool = mm_coins is not None
        self._fallback_mm_coins: tuple[str, ...] = self.mm_coins or ()
        self._last_universe_refresh_ms: int | None = None
        self._universe_refresh_interval_ms: int = 60_000
        self._universe_file_stat_cache: tuple[int, int, int] | None = None
        self.last_unified_universe: UnifiedMMUniverseResult | None = None
        self.last_boot_reconciliation: BootReconciliationReport | None = None
        self._seen_trade_keys: dict[str, set[str]] = {}
        self._seen_trade_order: dict[str, deque[str]] = {}
        self._coin_params_cache: dict[str, tuple[tuple[int, int, bool, float, float], AssetSpec, ASParams]] = {}
        self._decision_cache: dict[str, tuple[tuple[Any, ...], MMQuoteDecision]] = {}
        self._cb_stat_cache: tuple[tuple[int, int, int] | None, tuple[bool, str]] | None = None
        self._book_last_seen_ms: dict[str, int] = {}
        self.last_decisions: dict[str, MMQuoteDecision] = {}

        if not self._explicit_mm_coins and self.data_root is not None:
            uni_path = self.data_root / "hl_mm_universe.json"
            if self._use_unified_mm_universe or uni_path.is_file():
                self.refresh_unified_universe()

        if (
            self.execution_core is not None
            and self.execution_core.ledger is not None
            and not self.execution_core.ledger.read_only
            and isinstance(self.execution_core.adapter, PaperL2QueueAdapter)
        ):
            self.reconcile_on_boot()

    def _universe_file_stat_sig(self) -> tuple[int, int, int] | None:
        if self.data_root is None:
            return None
        uni_path = self.data_root / "hl_mm_universe.json"
        try:
            st = uni_path.stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def reconcile_on_boot(self, *, now_ms: int | None = None) -> BootReconciliationReport | None:
        """Run clean startup reconciliation on ``OrderLedger`` against in-memory paper/shadow adapter state."""
        if (
            self.execution_core is None
            or self.execution_core.ledger is None
            or self.execution_core.ledger.read_only
            or not isinstance(self.execution_core.adapter, PaperL2QueueAdapter)
        ):
            return None
        ledger = self.execution_core.ledger
        adapter = self.execution_core.adapter
        venue = adapter.mode
        ts_v = int(now_ms if now_ms is not None else time.time() * 1000)

        # Cleanly transition stale prior-process paper_l2 resting orders to CANCEL_PENDING before boot reconciliation
        live_oids = set(adapter._resting_orders.keys())
        live_cloids = {ro.cloid for ro in adapter._resting_orders.values()}
        for rec in ledger.get_open_orders(venue=venue):
            in_adapter = (rec.cloid in live_cloids) or (rec.oid is not None and rec.oid in live_oids)
            if not in_adapter and rec.state != OrderState.CANCEL_PENDING:
                ledger.append_event(
                    OrderEventType.CANCEL_REQUESTED,
                    cloid=rec.cloid,
                    oid=rec.oid,
                    venue=rec.venue,
                    strategy_id=rec.strategy_id,
                    coin=rec.coin,
                    side=rec.side,
                    tif=rec.tif,
                    reduce_only=rec.reduce_only,
                    limit_px=rec.limit_px,
                    order_sz=rec.order_sz,
                    payload={"reason": "paper_boot_stale_cleanup"},
                    ts_ms=ts_v,
                )

        # Restore persisted paper positions into a cold-booted empty adapter so restarts stay drift-free
        last_px_map = ledger._last_fill_prices(venue=venue)
        if not adapter.positions:
            persisted_pos = ledger.get_net_positions(venue=venue)
            for coin, qty in persisted_pos.items():
                if abs(qty) > 1e-12:
                    adapter.positions[coin] = float(qty)
                    ref_px = last_px_map.get(coin)
                    if ref_px is not None and ref_px > 0.0:
                        adapter.entry_prices[coin] = ref_px

        acct = adapter.fetch_account(ts_ms=ts_v)
        all_pos_coins = set(acct.positions_sz.keys()) | set(ledger.get_net_positions(venue=venue).keys())
        mark_prices: dict[str, float] = {}
        for coin in all_pos_coins:
            px = adapter._mark_px(coin)
            if px <= 0.0:
                px = last_px_map.get(coin, 1.0)
            if px > 0.0 and math.isfinite(px):
                mark_prices[coin] = px

        report = ledger.reconcile_on_boot(
            exchange_open_orders=list(acct.open_orders),
            exchange_positions=dict(acct.positions_sz),
            recent_fills=adapter.fetch_fills(),
            venue=venue,
            mark_prices=mark_prices or None,
            now_ms=ts_v,
        )
        self.last_boot_reconciliation = report
        return report

    def refresh_unified_universe(self, *, max_coins: int = 6) -> UnifiedMMUniverseResult | None:
        """Reconcile MM coins via ``hl_mm_universe.json`` and :func:`resolve_unified_mm_universe`."""
        if self.data_root is None:
            return None
        self._universe_file_stat_cache = self._universe_file_stat_sig()
        res = resolve_unified_mm_universe(
            self.data_root,
            self.registry,
            fallback_coins=self._fallback_mm_coins,
            max_coins=max_coins,
        )
        uni_file = _read_mm_universe_file(self.data_root)
        if uni_file is not None:
            uni_active, uni_evicted = uni_file
            merged_evicted = {**uni_evicted, **res.evicted_toxic_coins}
            evicted_keys = {canonicalize_coin(c).upper() for c in merged_evicted}
            filtered_keys = {canonicalize_coin(c).upper() for c in res.registry_filtered_out}
            cap = max(0, int(max_coins))
            clean_selected: list[str] = []
            for c in uni_active:
                c_key = canonicalize_coin(c).upper()
                if c_key in evicted_keys or c_key in filtered_keys:
                    continue
                if cap == 0 or len(clean_selected) < cap:
                    if cap > 0:
                        clean_selected.append(c)
            if not clean_selected and _env_flag("HL_MM_LIQUID_FALLBACK_ENABLED"):
                for c in res.selected_coins:
                    c_key = canonicalize_coin(c).upper()
                    if c_key in evicted_keys or c_key in filtered_keys:
                        continue
                    if cap == 0 or len(clean_selected) < cap:
                        if cap > 0:
                            clean_selected.append(c)
            res = UnifiedMMUniverseResult(
                selected_coins=clean_selected,
                evicted_toxic_coins=merged_evicted,
                source_calibration_coins=res.source_calibration_coins,
                registry_filtered_out=res.registry_filtered_out,
            )
            self.last_unified_universe = res
            self.mm_coins = tuple(clean_selected)
            return res

        self.last_unified_universe = res
        if res.selected_coins or res.evicted_toxic_coins or res.registry_filtered_out:
            self.mm_coins = tuple(res.selected_coins)
        return res

    def _advance_paper_fills(
        self,
        snap: MarketDataSnapshot,
        ts_ms: int,
    ) -> int:
        """Match live trades and L2 BBO crossings against resting ``PaperL2QueueAdapter`` orders."""
        if self.execution_core is None or not isinstance(self.execution_core.adapter, PaperL2QueueAdapter):
            return 0
        adapter = self.execution_core.adapter
        if not adapter._resting_orders:
            return 0

        resting_coins: dict[str, int] = {}
        for ro in adapter._resting_orders.values():
            prev_min = resting_coins.get(ro.coin)
            if prev_min is None or ro.created_ms < prev_min:
                resting_coins[ro.coin] = ro.created_ms

        total_fills = 0
        for coin, min_created_ms in resting_coins.items():
            # 1. Advance unseen post-placement live trades from snapshot
            raw_trades = snap.recent_trades_by_coin.get(coin)
            if raw_trades:
                seen_set = self._seen_trade_keys.setdefault(coin, set())
                seen_q = self._seen_trade_order.setdefault(coin, deque(maxlen=256))
                unseen: list[dict[str, Any]] = []
                for tr in raw_trades:
                    if not isinstance(tr, Mapping):
                        continue
                    tr_ts = safe_int(tr.get("time"))
                    if tr_ts is not None and tr_ts > 0 and tr_ts < min_created_ms:
                        continue
                    tkey = _trade_dedup_key(coin, tr)
                    if tkey in seen_set:
                        continue
                    if len(seen_q) == seen_q.maxlen:
                        evicted_k = seen_q.popleft()
                        seen_set.discard(evicted_k)
                    seen_q.append(tkey)
                    seen_set.add(tkey)
                    unseen.append(dict(tr))
                if unseen:
                    fills = adapter.advance_trades(coin, unseen, ts_ms=ts_ms)
                    total_fills += len(fills)

            # 2. Check live L2 BBO crossing against remaining resting orders placed on an earlier tick
            book = snap.books_by_coin.get(coin)
            if book is None:
                continue
            synth_crossings: list[dict[str, Any]] = []
            for ro in list(adapter._resting_orders.values()):
                if ro.coin != coin or ro.remaining_sz <= 1e-12:
                    continue
                if ro.created_ms >= ts_ms:
                    continue
                tol = max(1e-9, 1e-7 * ro.limit_px)
                if ro.side == "buy" and book.best_ask > 0.0 and book.best_ask <= ro.limit_px + tol:
                    synth_crossings.append(
                        {
                            "px": float(book.best_ask),
                            "sz": float(ro.remaining_sz),
                            "side": "A",
                            "time": ts_ms,
                        }
                    )
                elif ro.side == "sell" and book.best_bid > 0.0 and book.best_bid >= ro.limit_px - tol:
                    synth_crossings.append(
                        {
                            "px": float(book.best_bid),
                            "sz": float(ro.remaining_sz),
                            "side": "B",
                            "time": ts_ms,
                        }
                    )
            if synth_crossings:
                fills = adapter.advance_trades(coin, synth_crossings, ts_ms=ts_ms)
                total_fills += len(fills)

        # Prune filled resting order references from active quote tracking
        if total_fills > 0:
            live_oids = adapter._resting_orders
            for coin, st in list(self._active_quotes.items()):
                if st.resting_orders:
                    st.resting_orders = [(oid, cloid) for oid, cloid in st.resting_orders if oid in live_oids]
        return total_fills

    def read_latest_snapshot(
        self,
        store: SharedMarketSnapshotStore,
        *,
        now_ms: int | None = None,
    ) -> MarketDataSnapshot | None:
        """Read latest IPC snapshot preferring compact ``hot_snapshot.json`` with fallback to ``snapshot.json``."""
        return store.read_latest(
            max_age_ms=max(1, int(self.config.max_feed_stale_ms)),
            now_ms=now_ms,
            prefer_hot=True,
        )

    @property
    def active_quotes(self) -> dict[str, dict[str, Any]]:
        """Read-only view of currently tracked resting quotes per coin."""
        return {
            coin: {
                "coin": st.coin,
                "quoted_ts_ms": st.quoted_ts_ms,
                "bid_px": st.bid_px,
                "ask_px": st.ask_px,
                "bid_sz": st.bid_sz,
                "ask_sz": st.ask_sz,
                "oids": [oid for oid, _ in st.resting_orders],
            }
            for coin, st in self._active_quotes.items()
        }

    def _cancel_coin_quote(self, coin: str) -> int:
        state = self._active_quotes.pop(coin, None)
        if state is None:
            return 0
        if (
            not self.config.dry_run
            and self.execution_core is not None
            and state.resting_orders
        ):
            payload = [
                {"coin": coin, "oid": oid, "cloid": cloid}
                for oid, cloid in state.resting_orders
            ]
            self.execution_core.adapter.cancel_all_open_orders(payload, fast=True)
        return 1

    def cancel_all_active_quotes(self) -> int:
        """Cancel every currently tracked active quote (fail-closed safety cleanup)."""
        cancelled = 0
        for coin in list(self._active_quotes.keys()):
            cancelled += self._cancel_coin_quote(coin)
        return cancelled

    def _resolve_coin_spec_and_params(self, coin: str) -> tuple[AssetSpec, ASParams]:
        reg = self.registry
        inst_spec = reg.get(coin) if reg is not None else None
        override_params = self.as_params_by_coin.get(coin) or self.as_params
        cache_key = (
            id(inst_spec),
            id(override_params),
            self.config.hip3_growth_only,
            self.config.max_quote_age_ms,
            self._fast_scratch_age_sec,
        )
        cached = self._coin_params_cache.get(coin)
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]

        if inst_spec is not None:
            is_growth = bool(inst_spec.growth_mode)
            dfs: float | None = float(inst_spec.deployer_fee_scale) if is_growth else None
            asset_spec = AssetSpec(
                coin=coin,
                sz_decimals=int(inst_spec.sz_decimals),
                max_leverage=int(inst_spec.max_leverage),
                only_isolated=bool(inst_spec.only_isolated),
                growth_mode=is_growth,
            )
            spec_maker_bps = float(inst_spec.maker_fee_bps)
        else:
            is_growth = is_hip3_growth_market(coin)
            dfs = 1.0 if is_growth else None
            asset_spec = AssetSpec(
                coin=coin,
                sz_decimals=4,
                max_leverage=20,
                only_isolated=(":" in coin),
                growth_mode=is_growth,
            )
            spec_maker_bps = 0.30 if is_growth else 1.5

        base_params = override_params
        if base_params is None:
            base_params = ASParams.retargeted_hip3_growth(
                hip3_growth_mode=is_growth,
                hip3_growth_only=self.config.hip3_growth_only,
                deployer_fee_scale=dfs,
                maker_fee_bps=spec_maker_bps,
                min_book_spread_bps=0.0,
                max_quoting_half_spread_bps=0.0,
                exclude_compressed_majors=False,
                max_quote_age_sec=self.config.max_quote_age_ms / 1000.0,
                fast_scratch_age_sec=self._fast_scratch_age_sec,
            )
        else:
            eff_fast_scratch = (
                base_params.fast_scratch_age_sec
                if base_params.fast_scratch_age_sec > 0.0
                else self._fast_scratch_age_sec
            )
            base_params = replace(
                base_params,
                hip3_growth_mode=is_growth,
                hip3_growth_only=self.config.hip3_growth_only,
                deployer_fee_scale=dfs if is_growth else base_params.deployer_fee_scale,
                maker_fee_bps=spec_maker_bps if (inst_spec is not None and not is_growth) else base_params.maker_fee_bps,
                max_quote_age_sec=self.config.max_quote_age_ms / 1000.0,
                fast_scratch_age_sec=eff_fast_scratch,
            )
        self._coin_params_cache[coin] = (cache_key, asset_spec, base_params)
        return asset_spec, base_params

    def _current_inventory(self, coin: str, inventory_by_coin: Mapping[str, float] | None) -> float:
        if inventory_by_coin is not None and coin in inventory_by_coin:
            val = float(inventory_by_coin[coin])
            return val if math.isfinite(val) else 0.0
        if self.execution_core is not None and isinstance(self.execution_core.adapter, PaperL2QueueAdapter):
            return float(self.execution_core.adapter.positions.get(coin, 0.0))
        return 0.0

    def _update_inventory_age_sec(self, coin: str, inv_sz: float, ts_ms: int) -> float:
        if abs(inv_sz) <= 1e-12:
            self._inventory_open_ts_ms.pop(coin, None)
            self._inventory_open_sign.pop(coin, None)
            return 0.0
        cur_sign = 1 if inv_sz > 0.0 else -1
        prev_ts = self._inventory_open_ts_ms.get(coin)
        prev_sign = self._inventory_open_sign.get(coin)
        if prev_ts is None or prev_sign != cur_sign:
            self._inventory_open_ts_ms[coin] = ts_ms
            self._inventory_open_sign[coin] = cur_sign
            return 0.0
        return max(0.0, (ts_ms - prev_ts) / 1000.0)

    def _submit_mm_orders(
        self,
        coin: str,
        decision: MMQuoteDecision,
        *,
        seq: int,
        ts_ms: int,
    ) -> tuple[int, list[tuple[int, str]]]:
        planned: list[PlannedOrder] = []
        if decision.bid_px is not None and decision.bid_sz > 0.0:
            bid_ntl = float(decision.bid_px) * float(decision.bid_sz)
            if bool(decision.bid_reduce_only) or bid_ntl >= 10.0:
                planned.append(
                    PlannedOrder(
                        coin=coin,
                        side="buy",
                        sz=decision.bid_sz,
                        limit_px=decision.bid_px,
                        notional_usd=round(bid_ntl, 2),
                        tif="Alo",
                        reduce_only=bool(decision.bid_reduce_only),
                        child_index=0,
                    )
                )
        if decision.ask_px is not None and decision.ask_sz > 0.0:
            ask_ntl = float(decision.ask_px) * float(decision.ask_sz)
            if bool(decision.ask_reduce_only) or ask_ntl >= 10.0:
                planned.append(
                    PlannedOrder(
                        coin=coin,
                        side="sell",
                        sz=decision.ask_sz,
                        limit_px=decision.ask_px,
                        notional_usd=round(ask_ntl, 2),
                        tif="Alo",
                        reduce_only=bool(decision.ask_reduce_only),
                        child_index=len(planned),
                    )
                )

        if not planned or self.config.dry_run or self.execution_core is None:
            return 0, []

        stamped = self.execution_core.attach_deterministic_cloids(
            planned,
            cycle_id=f"ll_mm_{seq}_{ts_ms}",
        )
        envelopes = self.execution_core.adapter.place_bulk_alo_orders(stamped)
        resting: list[tuple[int, str]] = []
        for order, env in zip(stamped, envelopes, strict=False):
            oid = _extract_resting_oid(env)
            if oid is not None:
                resting.append((oid, str(order.cloid or "")))
        return len(stamped), resting

    def _make_halt_report(
        self,
        *,
        t0_ns: int,
        ts_ms: int,
        seq: int,
        reason: str,
        stale_cancelled: int,
    ) -> LowLatencyTickReport:
        return LowLatencyTickReport(
            ts_ms=ts_ms,
            seq=seq,
            halted=True,
            halt_reason=reason,
            mm_quotes_refreshed=0,
            stale_quotes_cancelled=stale_cancelled,
            pre_settlement_triggered=False,
            orders_submitted=0,
            cycle_latency_us=round((time.perf_counter_ns() - t0_ns) / 1000.0, 2),
        )

    def _check_circuit_breaker(self, ts_ms: int) -> tuple[bool, str]:
        if is_entries_halted is not _ORIG_IS_ENTRIES_HALTED or self.data_root is None:
            return is_entries_halted(self.data_root, now_ms=ts_ms)
        cb_path = self.data_root / "circuit_breaker.json"
        try:
            st = cb_path.stat()
            sig: tuple[int, int, int] | None = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            sig = None
        cached = self._cb_stat_cache
        if cached is not None and cached[0] == sig:
            return cached[1]
        res = (False, "") if sig is None else is_entries_halted(self.data_root, now_ms=ts_ms)
        self._cb_stat_cache = (sig, res)
        return res

    def on_snapshot(
        self,
        snap: MarketDataSnapshot,
        *,
        now_ms: int | None = None,
        inventory_by_coin: Mapping[str, float] | None = None,
        btc_dvol: float | None = None,
        btc_dvol_24h_ratio: float | None = None,
    ) -> LowLatencyTickReport:
        """Process one :class:`MarketDataSnapshot` tick in a fast, zero-blocking pass."""
        t0_ns = time.perf_counter_ns()
        ts_ms = int(now_ms if now_ms is not None else (snap.ts_ms if snap.ts_ms > 0 else time.time() * 1000))

        # 1. Fail-closed safety checks: circuit breaker, WS disconnect, feed staleness
        cb_halted, cb_reason = self._check_circuit_breaker(ts_ms)
        if cb_halted:
            cancelled = self.cancel_all_active_quotes()
            return self._make_halt_report(
                t0_ns=t0_ns,
                ts_ms=ts_ms,
                seq=snap.seq,
                reason=f"circuit_breaker:{cb_reason or 'tripped'}",
                stale_cancelled=cancelled,
            )

        if not snap.ws_connected:
            cancelled = self.cancel_all_active_quotes()
            return self._make_halt_report(
                t0_ns=t0_ns,
                ts_ms=ts_ms,
                seq=snap.seq,
                reason="ws_disconnected",
                stale_cancelled=cancelled,
            )

        if snap.ts_ms > 0 and (ts_ms - snap.ts_ms) > self.config.max_feed_stale_ms:
            cancelled = self.cancel_all_active_quotes()
            return self._make_halt_report(
                t0_ns=t0_ns,
                ts_ms=ts_ms,
                seq=snap.seq,
                reason=f"feed_stale:{ts_ms - snap.ts_ms}ms",
                stale_cancelled=cancelled,
            )

        if not self._explicit_mm_coins and self.data_root is not None:
            uni_sig = self._universe_file_stat_sig()
            uni_file_changed = uni_sig is not None and uni_sig != self._universe_file_stat_cache
            interval_due = self._use_unified_mm_universe and (
                self._last_universe_refresh_ms is None
                or abs(ts_ms - self._last_universe_refresh_ms) >= self._universe_refresh_interval_ms
            )
            if uni_file_changed or interval_due:
                prev_mm_coins = self.mm_coins
                self.refresh_unified_universe()
                self._last_universe_refresh_ms = ts_ms
                if prev_mm_coins is not None and self.mm_coins is not None and self.mm_coins != prev_mm_coins:
                    new_set = set(self.mm_coins)
                    for dropped_coin in prev_mm_coins:
                        if dropped_coin not in new_set:
                            self._cancel_coin_quote(dropped_coin)
                            self._decision_cache.pop(dropped_coin, None)

        target_coins: Sequence[str] = (
            self.mm_coins
            if self.mm_coins is not None
            else sorted(snap.books_by_coin.keys())
        )
        if (
            self._use_unified_mm_universe
            and snap.books_by_coin
            and (
                (not target_coins and _env_flag("HL_MM_LIQUID_FALLBACK_ENABLED"))
                or (target_coins and not any(c in snap.books_by_coin for c in target_coins))
            )
        ):
            evicted_keys = (
                {
                    canonicalize_coin(c).upper()
                    for c in self.last_unified_universe.evicted_toxic_coins
                }
                if self.last_unified_universe is not None
                else set()
            )
            fallback_live = [
                c
                for c in sorted(snap.books_by_coin.keys())
                if canonicalize_coin(c).upper() not in evicted_keys
                and (not self.config.hip3_growth_only or is_hip3_growth_market(c))
            ]
            if fallback_live:
                target_coins = fallback_live
        snap_stale_set = set(snap.stale_coins) if snap.stale_coins else None
        stale_hits: list[str] = []
        if self.mm_coins is None and snap_stale_set:
            stale_hits.extend(sorted(snap_stale_set))
        max_feed_stale_ms = self.config.max_feed_stale_ms
        for coin in target_coins:
            if snap_stale_set is not None and coin in snap_stale_set and coin not in stale_hits:
                stale_hits.append(coin)
                continue
            bk = snap.books_by_coin.get(coin)
            if bk is not None and bk.ts_ms > 0 and (ts_ms - bk.ts_ms) > max_feed_stale_ms:
                if coin not in stale_hits:
                    stale_hits.append(coin)

        stale_hit_set = set(stale_hits)
        fresh_target_coins = [c for c in target_coins if c not in stale_hit_set]
        stale_cancelled_pre = 0
        if stale_hits:
            if not fresh_target_coins:
                cancelled = self.cancel_all_active_quotes()
                return self._make_halt_report(
                    t0_ns=t0_ns,
                    ts_ms=ts_ms,
                    seq=snap.seq,
                    reason=f"stale_feed:{','.join(sorted(stale_hits))}",
                    stale_cancelled=cancelled,
                )
            # Partial book staleness: isolate & cancel only stale coins while healthy markets continue quoting.
            for stale_coin in stale_hits:
                stale_cancelled_pre += self._cancel_coin_quote(stale_coin)
                self._decision_cache.pop(stale_coin, None)
            target_coins = fresh_target_coins

        if self._active_quotes:
            target_coin_set = set(target_coins)
            for active_coin in list(self._active_quotes.keys()):
                if active_coin not in target_coin_set:
                    stale_cancelled_pre += self._cancel_coin_quote(active_coin)
                    self._decision_cache.pop(active_coin, None)

        # 2. Match resting paper L2 quotes against live trades & BBO crossings BEFORE repricing
        self._advance_paper_fills(snap, ts_ms)

        # 3. Sub-2s MM quote refresh loop
        eff_dvol = btc_dvol if btc_dvol is not None else self.btc_dvol
        eff_dvol_ratio = btc_dvol_24h_ratio if btc_dvol_24h_ratio is not None else self.btc_dvol_24h_ratio
        mm_refreshed = 0
        stale_cancelled = stale_cancelled_pre
        orders_submitted = 0
        max_quote_age_ms = self.config.max_quote_age_ms

        for coin in target_coins:
            active = self._active_quotes.get(coin)
            is_aged = active is not None and (ts_ms - active.quoted_ts_ms) > max_quote_age_ms

            book = snap.books_by_coin.get(coin)
            if book is None:
                if active is not None:
                    last_seen = self._book_last_seen_ms.get(coin, active.quoted_ts_ms)
                    if is_aged or (ts_ms - last_seen) > max_feed_stale_ms:
                        stale_cancelled += self._cancel_coin_quote(coin)
                continue
            self._book_last_seen_ms[coin] = int(book.ts_ms or ts_ms)

            asset_spec, eff_params = self._resolve_coin_spec_and_params(coin)
            dvol_sensitive = is_crypto_dvol_sensitive_coin(coin)
            coin_dvol = eff_dvol if dvol_sensitive else None
            coin_dvol_ratio = eff_dvol_ratio if dvol_sensitive else None

            sig_1s = (
                self.factor_store.get_sigma_1s_bps(coin)
                if self.factor_store is not None
                else None
            )
            eff_sig_1s = sig_1s if (sig_1s is not None and sig_1s > 0.0) else self.default_sigma_1s_bps
            inv_sz = self._current_inventory(coin, inventory_by_coin)
            inv_age_sec = self._update_inventory_age_sec(coin, inv_sz, ts_ms)
            scratch_age = eff_params.fast_scratch_age_sec
            eff_inv_age = (
                inv_age_sec
                if (scratch_age > 0.0 and abs(inv_sz) > 1e-12 and inv_age_sec >= scratch_age)
                else 0.0
            )
            decision_key = (
                id(asset_spec),
                id(eff_params),
                book.best_bid,
                book.best_ask,
                book.bid_sz1,
                book.ask_sz1,
                book.imbalance5,
                book.mid_px,
                book.spread_bps,
                book.ts_ms,
                eff_sig_1s,
                coin_dvol,
                coin_dvol_ratio,
                inv_sz,
                eff_inv_age,
            )
            cached_dec = self._decision_cache.get(coin)
            if cached_dec is not None and cached_dec[0] == decision_key:
                decision = cached_dec[1]
            else:
                sigma_tau = eff_sig_1s * math.sqrt(max(1.0, float(eff_params.horizon_sec)))
                decision = compute_as_quotes(
                    book.to_mm_l2_snapshot(),
                    asset_spec,
                    inventory_sz=inv_sz,
                    sigma_tau_bps=sigma_tau,
                    params=eff_params,
                    btc_dvol=coin_dvol,
                    btc_dvol_24h_ratio=coin_dvol_ratio,
                    ewma_sigma_1s_bps=eff_sig_1s,
                    inventory_age_sec=inv_age_sec,
                )
                self._decision_cache[coin] = (decision_key, decision)
            self.last_decisions[coin] = decision

            if decision.halt_reason is not None or (decision.bid_px is None and decision.ask_px is None):
                if active is not None:
                    stale_cancelled += self._cancel_coin_quote(coin)
                continue

            resting_filled_or_missing = False
            if (
                active is not None
                and not self.config.dry_run
                and self.execution_core is not None
                and isinstance(self.execution_core.adapter, PaperL2QueueAdapter)
            ):
                expected_legs = (1 if (active.bid_px is not None and active.bid_sz > 0.0) else 0) + (
                    1 if (active.ask_px is not None and active.ask_sz > 0.0) else 0
                )
                if len(active.resting_orders) < expected_legs:
                    resting_filled_or_missing = True

            eff_deadband_bps = max(
                float(eff_params.requote_threshold_bps),
                max(0.0, float(self.config.min_requote_deadband_bps)),
            )
            moved_normal = active is None or resting_filled_or_missing or (
                _price_moved_beyond_deadband(active.bid_px, decision.bid_px, eff_deadband_bps)
                or _price_moved_beyond_deadband(active.ask_px, decision.ask_px, eff_deadband_bps)
            )
            if (
                moved_normal
                and active is not None
                and not resting_filled_or_missing
                and float(self.config.min_quote_reprice_interval_ms) > 0.0
                and (ts_ms - active.quoted_ts_ms) < float(self.config.min_quote_reprice_interval_ms)
            ):
                emerg_bps = max(eff_deadband_bps, float(self.config.emergency_reprice_bps))
                emerg_moved = (
                    _price_moved_beyond_deadband(active.bid_px, decision.bid_px, emerg_bps)
                    or _price_moved_beyond_deadband(active.ask_px, decision.ask_px, emerg_bps)
                )
                price_moved = emerg_moved
            else:
                price_moved = moved_normal
            if not price_moved and not is_aged:
                continue

            if not price_moved and is_aged and active is not None:
                # Quote aged past max_quote_age_ms, but fair price stayed within requote deadband:
                # renew quote timestamp in-place without churning OrderLedger cancel/resubmit writes.
                stale_cancelled += 1
                mm_refreshed += 1
                active.quoted_ts_ms = ts_ms
                if eff_inv_age <= 0.0:
                    self.last_decisions[coin] = replace(
                        decision,
                        bid_px=active.bid_px,
                        ask_px=active.ask_px,
                        bid_sz=active.bid_sz,
                        ask_sz=active.ask_sz,
                    )
                continue

            if active is not None:
                if is_aged:
                    stale_cancelled += self._cancel_coin_quote(coin)
                else:
                    self._cancel_coin_quote(coin)

            submitted_count, resting = self._submit_mm_orders(
                coin,
                decision,
                seq=snap.seq,
                ts_ms=ts_ms,
            )
            orders_submitted += submitted_count
            self._active_quotes[coin] = _ActiveQuoteState(
                coin=coin,
                quoted_ts_ms=ts_ms,
                bid_px=decision.bid_px,
                ask_px=decision.ask_px,
                bid_sz=decision.bid_sz,
                ask_sz=decision.ask_sz,
                resting_orders=resting,
            )
            mm_refreshed += 1

        # 3. :00 Pre-settlement window detection [-300s, -5s] (INV-07)
        pre_settlement_triggered = False
        if is_in_pre_settlement_window(
            ts_ms,
            start_s=self.config.settlement_window_start_s,
            end_s=self.config.settlement_window_end_s,
        ):
            settlement_hour_epoch = (ts_ms // 3_600_000) + 1
            if settlement_hour_epoch not in self._triggered_settlement_hours:
                self._triggered_settlement_hours.add(settlement_hour_epoch)
                if len(self._triggered_settlement_hours) > 48:
                    cutoff_epoch = settlement_hour_epoch - 24
                    self._triggered_settlement_hours = {
                        h for h in self._triggered_settlement_hours if h >= cutoff_epoch
                    }
                pre_settlement_triggered = True
                if self.on_pre_settlement is not None:
                    cb_res = self.on_pre_settlement(snap)
                    if isinstance(cb_res, int) and cb_res > 0:
                        orders_submitted += cb_res
                    elif isinstance(cb_res, list):
                        orders_submitted += len(cb_res)

        return LowLatencyTickReport(
            ts_ms=ts_ms,
            seq=snap.seq,
            halted=False,
            halt_reason=None,
            mm_quotes_refreshed=mm_refreshed,
            stale_quotes_cancelled=stale_cancelled,
            pre_settlement_triggered=pre_settlement_triggered,
            orders_submitted=orders_submitted,
            cycle_latency_us=round((time.perf_counter_ns() - t0_ns) / 1000.0, 2),
        )

    async def run(
        self,
        bus: MarketDataBus,
        stop_event: asyncio.Event | None = None,
        *,
        queue_maxsize: int = 16,
        max_ticks: int | None = None,
    ) -> list[LowLatencyTickReport]:
        """Subscribe to ``bus`` and run event-driven ticks until ``stop_event`` or ``max_ticks``."""
        ev = stop_event if stop_event is not None else asyncio.Event()
        q = bus.subscribe(maxsize=queue_maxsize)
        reports: list[LowLatencyTickReport] = []
        try:
            while not ev.is_set():
                if max_ticks is not None and len(reports) >= int(max_ticks):
                    break
                try:
                    snap = await asyncio.wait_for(q.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                rep = self.on_snapshot(snap)
                reports.append(rep)
        finally:
            bus.unsubscribe(q)
            self.cancel_all_active_quotes()
        return reports
