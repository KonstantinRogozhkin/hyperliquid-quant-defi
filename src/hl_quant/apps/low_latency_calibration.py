"""Calibration, T-KAN, and universe helper utilities for :mod:`hl_quant.apps.low_latency_runner`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.alpha.mm.toxicity import (
    interpolate_depth_toxicity_bps,
    is_calibration_entry_healthy,
)
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import (
    HIP3_GROWTH_MAKER_FEE_BPS,
    InstrumentRegistry,
    canonicalize_coin,
    is_hip3_growth_market,
)
from hl_quant.domain.mm_universe import (
    UnifiedMMUniverseResult,
    resolve_unified_mm_universe,
)
from hl_quant.execution_core import ExecutionCore, PaperL2QueueAdapter
from hl_quant.hl_lob_tkan import (
    OnlineTKANEngine,
    RollingAlphaDecayMonitor,
    TemporalKANSplineForecaster,
    load_alpha_decay_monitors,
    load_tkan_models,
)
from hl_quant.hl_mm_avellaneda_stoikov import ASParams
from hl_quant.hl_testnet_executor import (
    AssetSpec,
    extract_hl_order_statuses,
    safe_int,
)
from hl_quant.order_ledger import (
    BootReconciliationReport,
    OrderEventType,
    OrderState,
)

_MIN_NON_REDUCE_ONLY_NOTIONAL_USD = 10.0


@dataclass(frozen=True, slots=True)
class _CachedCoinCalibration:
    coin: str
    calibration_ok: bool
    toxic_at_calibration: bool
    reject_reason: str | None
    kappa_per_bp: float | None
    implied_min_half_spread_bps: float
    maker_fee_bps: float | None
    toxicity_by_depth_bps: dict[str, float] | None


def _opt_pos_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def _opt_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if (math.isfinite(val) and val >= 0.0) else None


def _filter_quote_leg_dust(
    px: float | None,
    sz: float,
    reduce_only: bool,
) -> tuple[float | None, float, bool]:
    """Drop non-reduceOnly legs below Hyperliquid's $10 exchange minimum notional."""
    if px is None or sz <= 0.0:
        return None, 0.0, False
    px_f = float(px)
    sz_f = float(sz)
    if not (math.isfinite(px_f) and math.isfinite(sz_f) and px_f > 0.0 and sz_f > 0.0):
        return None, 0.0, False
    ro = bool(reduce_only)
    if not ro and (px_f * sz_f) < _MIN_NON_REDUCE_ONLY_NOTIONAL_USD:
        return None, 0.0, False
    return px_f, sz_f, ro


def _file_stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def _parse_calibration_entries(
    doc: Mapping[str, Any],
) -> tuple[dict[str, _CachedCoinCalibration], dict[str, _CachedCoinCalibration]]:
    nested = doc.get("by_coin") or doc.get("calibrations")
    entries: Mapping[str, Any] = nested if isinstance(nested, Mapping) else doc
    by_coin: dict[str, _CachedCoinCalibration] = {}
    by_canon: dict[str, _CachedCoinCalibration] = {}
    for raw_coin, entry in entries.items():
        if not isinstance(entry, Mapping):
            continue
        coin_name = str(entry.get("coin") or raw_coin).strip()
        if not coin_name:
            continue
        explicit_toxic = entry.get("toxic_at_calibration") is True
        cal_healthy = is_calibration_entry_healthy(entry)
        cal_ok = bool(cal_healthy and not explicit_toxic)
        rej_raw = entry.get("calibration_reject_reason")
        reject_reason = str(rej_raw).strip() if rej_raw else None
        raw_kappa = _opt_pos_float(entry.get("kappa_per_bp"))
        if raw_kappa is not None:
            raw_kappa = min(2.5, max(0.05, raw_kappa))
        imp_min_half = _opt_nonneg_float(entry.get("implied_min_half_spread_bps")) or 0.0
        rec_fee = _opt_nonneg_float(entry.get("maker_fee_bps"))
        raw_tox_depth = entry.get("toxicity_by_depth_bps")
        tox_depth: dict[str, float] | None = None
        if isinstance(raw_tox_depth, Mapping) and raw_tox_depth:
            cleaned_td: dict[str, float] = {}
            for dk, dv in raw_tox_depth.items():
                vf = _opt_nonneg_float(dv)
                if vf is not None:
                    cleaned_td[str(dk)] = vf
            if cleaned_td:
                tox_depth = cleaned_td
        cached = _CachedCoinCalibration(
            coin=coin_name,
            calibration_ok=cal_ok,
            toxic_at_calibration=explicit_toxic,
            reject_reason=reject_reason,
            kappa_per_bp=raw_kappa,
            implied_min_half_spread_bps=imp_min_half,
            maker_fee_bps=rec_fee,
            toxicity_by_depth_bps=tox_depth,
        )
        by_coin[coin_name] = cached
        by_coin[str(raw_coin).strip()] = cached
        canon = canonicalize_coin(coin_name).upper()
        if canon:
            by_canon[canon] = cached
    return by_coin, by_canon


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


def load_tkan_engines_from_disk(
    data_root: Path,
    *,
    prev_engines: Mapping[str, OnlineTKANEngine],
    explicit_forecasters: Mapping[str, TemporalKANSplineForecaster],
    explicit_monitors: Mapping[str, RollingAlphaDecayMonitor],
    model_paths: tuple[Path, ...],
    mon_path: Path,
    mon_present: bool,
) -> tuple[dict[str, OnlineTKANEngine], dict[str, OnlineTKANEngine]] | None:
    """Build updated ``(by_coin, by_canon)`` T-KAN engines from persisted model/monitor files."""
    try:
        tkan_map, warmup_map = load_tkan_models(model_paths)
        persisted_monitors = load_alpha_decay_monitors(mon_path) if mon_present else {}
    except Exception:
        return None
    for c_exp, fc_exp in explicit_forecasters.items():
        tkan_map[c_exp] = fc_exp
    next_engines: dict[str, OnlineTKANEngine] = {}
    next_by_canon: dict[str, OnlineTKANEngine] = {}
    for c_tk, fc_obj in tkan_map.items():
        prev_eng = prev_engines.get(c_tk)
        new_fp = fc_obj.model_fingerprint()
        if (
            prev_eng is not None
            and prev_eng.model_hash
            and new_fp
            and prev_eng.model_hash == new_fp
            and c_tk not in explicit_monitors
        ):
            eng = prev_eng
        else:
            mon = explicit_monitors.get(c_tk)
            if mon is None:
                p_mon = persisted_monitors.get(c_tk)
                if p_mon is not None:
                    p_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
                    if not (p_hash and new_fp and p_hash != new_fp):
                        mon = p_mon
            eng = OnlineTKANEngine(fc_obj, mon)
            wp = warmup_map.get(c_tk)
            if wp and len(eng.monitor._pairs) < eng.monitor.min_samples:
                for p_v, r_v in wp:
                    eng.monitor.update(p_v, r_v)
                eng._last_decay_snap = eng.monitor.snapshot()
            if eng.model_hash:
                eng.monitor.model_hash = eng.model_hash
        next_engines[c_tk] = eng
        ck = canonicalize_coin(c_tk).upper()
        if ck:
            next_by_canon[ck] = eng
    return next_engines, next_by_canon


def build_coin_quote_context(
    coin: str,
    *,
    registry: InstrumentRegistry | None,
    override_params: ASParams | None,
    has_coin_override: bool,
    hip3_growth_only: bool,
    max_quote_age_ms: float,
    fast_scratch_age_sec: float,
    min_book_spread_bps: float,
    cal_entry: _CachedCoinCalibration | None,
) -> tuple[AssetSpec, ASParams, float, float]:
    """Compute calibrated ``(AssetSpec, ASParams, eff_cal_floor, depth_tox_bps)`` for a single coin."""
    inst_spec = registry.get(coin) if registry is not None else None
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
            hip3_growth_only=hip3_growth_only,
            deployer_fee_scale=dfs,
            maker_fee_bps=spec_maker_bps,
            min_book_spread_bps=min_book_spread_bps,
            max_quoting_half_spread_bps=0.0,
            exclude_compressed_majors=False,
            max_quote_age_sec=max_quote_age_ms / 1000.0,
            fast_scratch_age_sec=fast_scratch_age_sec,
        )
    else:
        eff_fast_scratch = (
            base_params.fast_scratch_age_sec
            if base_params.fast_scratch_age_sec > 0.0
            else fast_scratch_age_sec
        )
        base_params = replace(
            base_params,
            hip3_growth_mode=is_growth,
            hip3_growth_only=hip3_growth_only,
            deployer_fee_scale=dfs if is_growth else base_params.deployer_fee_scale,
            maker_fee_bps=spec_maker_bps if (inst_spec is not None and not is_growth) else base_params.maker_fee_bps,
            max_quote_age_sec=max_quote_age_ms / 1000.0,
            fast_scratch_age_sec=eff_fast_scratch,
        )

    eff_cal_floor = 0.0
    depth_tox_bps = 0.0
    if cal_entry is not None and cal_entry.calibration_ok and not cal_entry.toxic_at_calibration:
        if cal_entry.kappa_per_bp is not None and not has_coin_override:
            base_params = replace(base_params, kappa=cal_entry.kappa_per_bp)
        eff_maker_fee = base_params.effective_maker_fee_bps()
        eff_fee_floor = eff_maker_fee + base_params.min_edge_bps
        base_min_half = (
            eff_fee_floor
            if (base_params.hip3_growth_mode and eff_fee_floor <= base_params.min_half_spread_bps)
            else max(base_params.min_half_spread_bps, eff_fee_floor)
        )
        cal_min_half = cal_entry.implied_min_half_spread_bps
        if cal_min_half > 0.0:
            cal_recorded_fee = (
                cal_entry.maker_fee_bps
                if cal_entry.maker_fee_bps is not None
                else float(base_params.maker_fee_bps)
            )
            eff_cal_min = max(0.0, cal_min_half - max(0.0, cal_recorded_fee - eff_maker_fee))
            eff_min_edge = (
                min(float(base_params.min_edge_bps), 0.25)
                if (base_params.hip3_growth_mode and base_params.fee_scale_min_book_spread)
                else float(base_params.min_edge_bps)
            )
            eff_cal_floor = max(base_min_half, eff_cal_min + eff_min_edge)
        min_req_for_depth = eff_cal_floor if eff_cal_floor > 0.0 else base_min_half
        if cal_entry.toxicity_by_depth_bps:
            depth_tox_bps = interpolate_depth_toxicity_bps(
                min_req_for_depth,
                cal_entry.toxicity_by_depth_bps,
            )

    return asset_spec, base_params, eff_cal_floor, depth_tox_bps


def ingest_calibration_to_factor_store(
    factor_store: FactorStore | None,
    loaded: Mapping[str, Any],
    *,
    now_ms: int,
) -> None:
    if factor_store is None:
        return
    try:
        factor_store.ingest_mm_calibration(loaded, now_ms=now_ms)
    except Exception:
        pass


def reconcile_paper_adapter_on_boot(
    execution_core: ExecutionCore | None,
    *,
    ts_v: int,
) -> BootReconciliationReport | None:
    """Run startup reconciliation on ``OrderLedger`` against an in-memory ``PaperL2QueueAdapter``."""
    if (
        execution_core is None
        or execution_core.ledger is None
        or execution_core.ledger.read_only
        or not isinstance(execution_core.adapter, PaperL2QueueAdapter)
    ):
        return None
    ledger = execution_core.ledger
    adapter = execution_core.adapter
    venue = adapter.mode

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

    return ledger.reconcile_on_boot(
        exchange_open_orders=list(acct.open_orders),
        exchange_positions=dict(acct.positions_sz),
        recent_fills=adapter.fetch_fills(),
        venue=venue,
        mark_prices=mark_prices or None,
        now_ms=ts_v,
    )


def merge_unified_mm_universe(
    data_root: Path,
    registry: InstrumentRegistry | None,
    *,
    fallback_coins: tuple[str, ...],
    max_coins: int,
    liquid_fallback_enabled: bool,
) -> tuple[UnifiedMMUniverseResult, tuple[str, ...] | None]:
    """Reconcile MM coins via ``hl_mm_universe.json`` and :func:`resolve_unified_mm_universe`."""
    res = resolve_unified_mm_universe(
        data_root,
        registry,
        fallback_coins=fallback_coins,
        max_coins=max_coins,
    )
    uni_file = _read_mm_universe_file(data_root)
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
            if cap > 0 and len(clean_selected) < cap:
                clean_selected.append(c)
        if not clean_selected and liquid_fallback_enabled:
            for c in res.selected_coins:
                c_key = canonicalize_coin(c).upper()
                if c_key in evicted_keys or c_key in filtered_keys:
                    continue
                if cap > 0 and len(clean_selected) < cap:
                    clean_selected.append(c)
        merged_res = UnifiedMMUniverseResult(
            selected_coins=clean_selected,
            evicted_toxic_coins=merged_evicted,
            source_calibration_coins=res.source_calibration_coins,
            registry_filtered_out=res.registry_filtered_out,
        )
        return merged_res, tuple(clean_selected)

    next_coins = (
        tuple(res.selected_coins)
        if (res.selected_coins or res.evicted_toxic_coins or res.registry_filtered_out)
        else None
    )
    return res, next_coins


@dataclass(slots=True)
class _SpreadHysteresisState:
    paused: bool = False
    cooldown_until_ms: int = 0
    last_reason: str = ""


def compute_eff_spread_hysteresis_bounds(
    eff_params: ASParams,
    asset_spec: AssetSpec,
) -> tuple[float, float]:
    """Return ``(pause_bps, resume_bps)`` Schmitt-trigger bounds for ``compressed_book_spread``.

    For default HIP-3 Growth (``min_book_spread_bps=1.2``, fee-scaled to ``1.10 bps``),
    pauses when ``spread < 1.10 bps`` and requires ``spread >= 1.35 bps`` to resume.
    """
    raw_min = float(eff_params.min_book_spread_bps)
    if not math.isfinite(raw_min) or raw_min <= 0.0:
        return 0.0, 0.0
    is_growth = bool(
        asset_spec.growth_mode
        or (eff_params.hip3_growth_mode and is_hip3_growth_market(asset_spec.coin))
    )
    if eff_params.fee_scale_min_book_spread and is_growth:
        fee_floor = max(0.8, 2.0 * HIP3_GROWTH_MAKER_FEE_BPS + 0.5)
        pause_bps = min(raw_min, fee_floor)
        resume_bps = round(pause_bps + 0.25, 4)
        return round(pause_bps, 4), resume_bps
    pause_bps = max(0.0, round(raw_min - 0.10, 4))
    resume_bps = round(raw_min + 0.15, 4)
    return pause_bps, resume_bps


class CompressedSpreadHysteresis:
    """Schmitt-trigger + cooldown gate stopping ``compressed_book_spread`` cancel/resubmit chatter."""

    def __init__(self) -> None:
        self._states: dict[str, _SpreadHysteresisState] = {}

    def clear(self, coin: str) -> None:
        self._states.pop(coin, None)

    def evaluate(
        self,
        coin: str,
        *,
        spread_bps: float,
        ts_ms: int,
        eff_params: ASParams,
        asset_spec: AssetSpec,
        decision_halt_reason: str | None,
        had_active_quote: bool,
        cooldown_ms: float = 12_000.0,
    ) -> str | None:
        """Return a ``compressed_book_spread*`` halt reason while latched/cooling, else ``None``."""
        pause_bps, resume_bps = compute_eff_spread_hysteresis_bounds(eff_params, asset_spec)
        is_compressed_halt = (
            decision_halt_reason is not None
            and str(decision_halt_reason).startswith("compressed_book_spread")
        )
        below_pause = pause_bps > 0.0 and math.isfinite(spread_bps) and spread_bps < pause_bps
        eff_cd_ms = max(0, int(round(cooldown_ms))) if math.isfinite(cooldown_ms) else 0

        if is_compressed_halt or below_pause:
            st = self._states.get(coin)
            if st is None:
                st = _SpreadHysteresisState()
                self._states[coin] = st
            st.paused = True
            st.last_reason = (
                str(decision_halt_reason)
                if is_compressed_halt
                else f"compressed_book_spread:{spread_bps:.2f}bps<{pause_bps:.2f}bps"
            )
            if eff_cd_ms > 0 and (had_active_quote or st.cooldown_until_ms > 0):
                st.cooldown_until_ms = max(st.cooldown_until_ms, int(ts_ms) + eff_cd_ms)
            return st.last_reason

        if decision_halt_reason is not None:
            return None

        st = self._states.get(coin)
        if st is None or not st.paused:
            return None

        if resume_bps > 0.0 and math.isfinite(spread_bps) and spread_bps < resume_bps:
            return f"compressed_book_spread_hysteresis:{spread_bps:.2f}bps<{resume_bps:.2f}bps"
        if st.cooldown_until_ms > 0 and int(ts_ms) < st.cooldown_until_ms:
            rem_s = (st.cooldown_until_ms - int(ts_ms)) / 1000.0
            return f"compressed_book_spread_cooldown:{rem_s:.1f}s_rem"

        self._states.pop(coin, None)
        return None


def _is_cancel_status_confirmed(status_val: Any) -> bool:
    """Return True iff an exchange cancel status confirms the order is cancelled or already gone."""
    if isinstance(status_val, str):
        low = status_val.strip().lower()
        return (
            low in {"success", "ok", "canceled", "cancelled"}
            or "already canceled" in low
            or "never placed" in low
            or "already filled" in low
            or "unknown order" in low
        )
    if isinstance(status_val, Mapping):
        if "error" in status_val:
            err = str(status_val.get("error") or "").strip().lower()
            return (
                "already canceled" in err
                or "never placed" in err
                or "already filled" in err
                or "unknown order" in err
            )
        st_tok = str(status_val.get("status") or "").strip().lower()
        if st_tok in {"err", "error", "failed", "rejected"}:
            return False
        if "response" in status_val and isinstance(status_val["response"], Mapping):
            inner = status_val["response"]
            if str(inner.get("status") or "").strip().lower() != "ok":
                return False
            data = inner.get("response", {}).get("data") if isinstance(inner.get("response"), Mapping) else None
            statuses = data.get("statuses") if isinstance(data, Mapping) else None
            if isinstance(statuses, list):
                return bool(statuses) and all(_is_cancel_status_confirmed(s) for s in statuses)
            return True
        if st_tok in {"ok", "success", "canceled", "cancelled"}:
            return True
    return False


def extract_unconfirmed_cancel_orders(
    resting_orders: Sequence[tuple[int, str]],
    envelopes: Any,
) -> list[tuple[int, str]]:
    """Return any ``(oid, cloid)`` pairs whose live cancellation was NOT confirmed by ``envelopes``."""
    orders = [(int(oid), str(cloid)) for oid, cloid in resting_orders]
    if not orders:
        return []
    if not isinstance(envelopes, list) or not envelopes:
        return orders

    confirmed_oids: set[int] = set()
    used_structured = False
    for env in envelopes:
        if not isinstance(env, Mapping):
            continue
        if isinstance(env.get("response"), Mapping):
            used_structured = True
            inner = env["response"]
            if str(inner.get("status") or "").strip().lower() != "ok":
                continue
            resp_body = inner.get("response")
            data = resp_body.get("data") if isinstance(resp_body, Mapping) else None
            statuses = data.get("statuses") if isinstance(data, Mapping) else None
            if isinstance(statuses, list):
                reqs = env.get("requests")
                req_oids: list[int] = []
                if isinstance(reqs, list) and reqs:
                    for r in reqs:
                        if isinstance(r, Mapping) and r.get("oid") is not None:
                            req_oids.append(int(r["oid"]))
                elif env.get("oid") is not None:
                    req_oids.append(int(env["oid"]))
                else:
                    req_oids = [oid for oid, _ in orders]
                for req_oid, st_item in zip(req_oids, statuses, strict=False):
                    if _is_cancel_status_confirmed(st_item):
                        confirmed_oids.add(int(req_oid))
            elif env.get("oid") is not None:
                confirmed_oids.add(int(env["oid"]))
        elif env.get("oid") is not None:
            used_structured = True
            if _is_cancel_status_confirmed(env):
                confirmed_oids.add(int(env["oid"]))

    if not used_structured and len(envelopes) == len(orders):
        for (oid, _), env in zip(orders, envelopes, strict=False):
            if _is_cancel_status_confirmed(env):
                confirmed_oids.add(int(oid))

    return [(oid, cloid) for oid, cloid in orders if oid not in confirmed_oids]


def fetch_testnet_account_positions(
    account_address: str,
    *,
    coins: Sequence[str] | None = None,
    timeout_s: float = 3.0,
) -> dict[str, float] | None:
    """Fetch live signed per-coin inventory from hard-pinned Hyperliquid Testnet ``clearinghouseState``."""
    acct = fetch_testnet_live_account_snapshot(account_address, coins=coins, timeout_s=timeout_s)
    return dict(acct.positions_sz) if acct is not None else None


def fetch_testnet_live_account_bundle(
    account_address: str,
    *,
    coins: Sequence[str] | None = None,
    timeout_s: float = 3.0,
) -> tuple[Any, dict[str, Any]] | None:
    """Fetch hard-pinned Testnet ``(AccountSnapshot, hip3_dex_accounts)`` (positions, open orders, per-DEX margin)."""
    addr = str(account_address or "").strip()
    if not addr:
        return None
    hip3_dexes = sorted(
        {
            str(c).split(":", 1)[0].strip().lower()
            for c in (coins or ())
            if ":" in str(c) and str(c).split(":", 1)[0].strip()
        }
    )
    try:
        import httpx
        from hl_quant.hl_testnet_executor import TESTNET_API_URL, fetch_testnet_account
        from hl_quant.risk.violations import AccountSnapshot

        with httpx.Client(timeout=timeout_s) as client:
            acct = fetch_testnet_account(client, addr)
            if not hip3_dexes:
                return acct, {}
            merged_pos = dict(acct.positions_sz)
            merged_ntl = dict(acct.position_notional_usd)
            merged_oo: list[dict[str, Any]] = [dict(o) for o in (acct.open_orders or []) if isinstance(o, Mapping)]
            seen_oids: set[int] = {
                int(o["oid"]) for o in merged_oo if o.get("oid") is not None and str(o["oid"]).lstrip("-").isdigit()
            }
            dex_accounts: dict[str, Any] = {}
            for dex in hip3_dexes:
                resp = client.post(
                    f"{TESTNET_API_URL}/info",
                    json={"type": "clearinghouseState", "user": addr, "dex": dex},
                )
                if resp.status_code != 200:
                    return None
                payload = resp.json()
                if not isinstance(payload, Mapping):
                    return None
                raw_positions = payload.get("assetPositions")
                if raw_positions is not None and not isinstance(raw_positions, list):
                    return None
                dex_pos: dict[str, float] = {}
                dex_ntl: dict[str, float] = {}
                for row in raw_positions or ():
                    if not isinstance(row, Mapping):
                        continue
                    pos = row.get("position") if isinstance(row.get("position"), Mapping) else row
                    coin = str(pos.get("coin") or "").strip()
                    if not coin:
                        continue
                    if ":" not in coin:
                        coin = f"{dex}:{coin}"
                    try:
                        szi = float(pos.get("szi", 0.0))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(szi) and abs(szi) > 1e-12:
                        merged_pos[coin] = szi
                        dex_pos[coin] = szi
                        try:
                            pval = abs(float(pos.get("positionValue", 0.0) or 0.0))
                            if pval <= 0.0:
                                pval = abs(szi) * abs(float(pos.get("entryPx", 0.0) or 0.0))
                            if math.isfinite(pval) and pval > 0.0:
                                signed_v = math.copysign(pval, szi)
                                merged_ntl[coin] = signed_v
                                dex_ntl[coin] = signed_v
                        except (TypeError, ValueError):
                            pass

                dex_orders: list[Any] | None = None
                for oo_type in ("frontendOpenOrders", "openOrders"):
                    try:
                        oo_resp = client.post(
                            f"{TESTNET_API_URL}/info",
                            json={"type": oo_type, "user": addr, "dex": dex},
                        )
                        if oo_resp.status_code == 200:
                            oo_val = oo_resp.json()
                            if isinstance(oo_val, list):
                                dex_orders = oo_val
                                break
                    except Exception:
                        continue
                if dex_orders is None:
                    return None
                dex_oo: list[dict[str, Any]] = []
                for row in dex_orders:
                    if not isinstance(row, Mapping):
                        continue
                    o_copy = dict(row)
                    o_coin = str(o_copy.get("coin") or "").strip()
                    if o_coin and ":" not in o_coin:
                        o_copy["coin"] = f"{dex}:{o_coin}"
                    dex_oo.append(o_copy)
                    raw_oid = o_copy.get("oid")
                    if raw_oid is not None:
                        try:
                            oid_i = int(raw_oid)
                            if oid_i in seen_oids:
                                continue
                            seen_oids.add(oid_i)
                        except (TypeError, ValueError):
                            pass
                    merged_oo.append(o_copy)

                margin = payload.get("marginSummary") if isinstance(payload.get("marginSummary"), Mapping) else {}
                try:
                    dex_eq = float(margin.get("accountValue", 0.0) or 0.0)
                    dex_used = float(margin.get("totalMarginUsed", 0.0) or 0.0)
                except (TypeError, ValueError):
                    dex_eq, dex_used = 0.0, 0.0
                dex_accounts[dex] = AccountSnapshot(
                    equity_usd=dex_eq,
                    free_margin_usd=max(0.0, dex_eq - dex_used),
                    positions_sz=dex_pos,
                    open_orders=dex_oo,
                    observed_at_ms=acct.observed_at_ms,
                    position_notional_usd=dex_ntl,
                    perps_equity_usd=dex_eq,
                    is_unified=bool(acct.is_unified),
                )
            return (
                replace(acct, positions_sz=merged_pos, position_notional_usd=merged_ntl, open_orders=merged_oo),
                dex_accounts,
            )
    except Exception:
        return None


def fetch_testnet_live_account_snapshot(
    account_address: str,
    *,
    coins: Sequence[str] | None = None,
    timeout_s: float = 3.0,
) -> Any | None:
    """Fetch a live hard-pinned Testnet ``AccountSnapshot`` (equity, free margin, perp + HIP-3 positions/orders)."""
    bundle = fetch_testnet_live_account_bundle(account_address, coins=coins, timeout_s=timeout_s)
    return bundle[0] if bundle is not None else None


def reconcile_live_startup_orders(
    execution_core: Any,
    live_open_orders: Sequence[Mapping[str, Any]] | None,
    *,
    target_coins: Sequence[str],
) -> tuple[dict[str, list[tuple[int, str]]], int, str | None]:
    """Cancel surviving runner-owned live orders on startup; return ``(unconfirmed_by_coin, cancelled_coins, halt_err)``."""
    if live_open_orders is None:
        return {}, 0, "live_startup_reconciliation_unavailable"
    target_set = set(target_coins)
    ledger_cloids: set[str] = set()
    if getattr(execution_core, "ledger", None) is not None:
        try:
            ledger_cloids = {
                o.cloid
                for o in execution_core.ledger.get_open_orders(venue=execution_core.adapter.mode)
                if o.strategy_id == execution_core.strategy_id
            }
        except Exception:
            ledger_cloids = set()
    by_coin: dict[str, list[tuple[int, str]]] = {}
    for row in live_open_orders:
        if not isinstance(row, Mapping):
            continue
        coin = str(row.get("coin") or "").strip()
        raw_oid = row.get("oid")
        cloid = str(row.get("cloid") or "").strip()
        if not coin or raw_oid is None:
            continue
        if coin not in target_set and (not cloid or cloid not in ledger_cloids):
            continue
        try:
            oid_i = int(raw_oid)
        except (TypeError, ValueError):
            continue
        by_coin.setdefault(coin, []).append((oid_i, cloid))

    unconfirmed: dict[str, list[tuple[int, str]]] = {}
    cancelled_coins = 0
    for coin, orders in by_coin.items():
        payload = [{"coin": coin, "oid": oid, "cloid": cl} for oid, cl in orders]
        try:
            envs = execution_core.adapter.cancel_all_open_orders(payload, fast=True)
            rem = extract_unconfirmed_cancel_orders(orders, envs)
        except Exception:
            rem = list(orders)
        if rem:
            unconfirmed[coin] = rem
        else:
            cancelled_coins += 1
    return unconfirmed, cancelled_coins, None


def _resolve_hwm_path(data_root: Path | None) -> Path | None:
    if data_root is None:
        return None
    for p in (
        data_root / "hl_testnet_hwm.json",
        data_root / "paper" / "hl_testnet_hwm.json",
        data_root.parent / "hl_testnet_hwm.json",
    ):
        if p.is_file():
            return p
    return data_root / "hl_testnet_hwm.json"


def _load_hwm_and_capital_base(data_root: Path | None) -> tuple[float, float | None]:
    """Read persisted HWM and net external capital baseline from the executor's ``hl_testnet_hwm.json``."""
    p = _resolve_hwm_path(data_root)
    if p is None or not p.is_file():
        return 0.0, None
    from hl_quant.hl_testnet_executor import load_high_water_mark, load_hwm_net_flow

    hwm_v = float(load_high_water_mark(p))
    cap_v = load_hwm_net_flow(p)
    if cap_v is not None and cap_v <= 0.0:
        cap_v = None
    return max(0.0, hwm_v), cap_v


def _persist_live_hwm_if_higher(data_root: Path | None, *, candidate_hwm_usd: float, equity_usd: float) -> float:
    """Atomically persist a newly ratcheted live HWM to ``hl_testnet_hwm.json`` while preserving flow baseline."""
    p = _resolve_hwm_path(data_root)
    if p is None or not math.isfinite(candidate_hwm_usd) or candidate_hwm_usd <= 0.0:
        return max(0.0, candidate_hwm_usd if math.isfinite(candidate_hwm_usd) else 0.0)
    from hl_quant.hl_testnet_executor import hwm_file_lock, load_high_water_mark, load_hwm_net_flow, save_high_water_mark

    try:
        with hwm_file_lock(p):
            disk_hwm = float(load_high_water_mark(p)) if p.is_file() else 0.0
            disk_flow = load_hwm_net_flow(p) if p.is_file() else None
            eff_hwm = max(disk_hwm, float(candidate_hwm_usd))
            if eff_hwm > disk_hwm + 1e-6:
                save_high_water_mark(
                    p,
                    eff_hwm,
                    net_external_flow_usd=disk_flow,
                    last_equity_usd=equity_usd if (math.isfinite(equity_usd) and equity_usd > 0.0) else None,
                )
            return eff_hwm
    except OSError:
        return float(candidate_hwm_usd)


class LiveInventoryTracker:
    """Fail-closed live Testnet account-risk & inventory gate for the low-latency quote loop."""

    def __init__(
        self,
        *,
        refresh_ttl_ms: int = 5_000,
        max_stale_ms: int = 15_000,
        timeout_s: float = 3.0,
        risk_limits: Any | None = None,
    ) -> None:
        self.refresh_ttl_ms = max(250, int(refresh_ttl_ms))
        self.max_stale_ms = max(self.refresh_ttl_ms, int(max_stale_ms))
        self.timeout_s = max(0.5, float(timeout_s))
        self._risk_limits = risk_limits
        self._account: Any | None = None
        self._dex_accounts: dict[str, Any] = {}
        self._last_ok_ms: int | None = None
        self._covered_dexes: frozenset[str] = frozenset()
        self._high_water_mark_usd: float = 0.0
        self._live_open_oids: frozenset[int] | None = None
        self._live_open_orders: list[dict[str, Any]] | None = None

    @property
    def live_open_orders(self) -> list[dict[str, Any]] | None:
        return list(self._live_open_orders) if self._live_open_orders is not None else None

    def reconcile_live_resting_orders(
        self,
        resting_orders: Sequence[tuple[int, str]],
        *,
        quoted_ts_ms: int,
    ) -> tuple[list[tuple[int, str]], bool]:
        """Prune tracked live OIDs confirmed absent from an exchange snapshot taken AFTER ``quoted_ts_ms``."""
        orders = [(int(oid), str(cloid)) for oid, cloid in resting_orders]
        if (
            not orders
            or self._live_open_oids is None
            or self._last_ok_ms is None
            or self._last_ok_ms <= int(quoted_ts_ms)
        ):
            return orders, False
        still_open = [(oid, cloid) for oid, cloid in orders if oid in self._live_open_oids]
        return still_open, len(still_open) < len(orders)

    def _query_adapter_account(
        self,
        adapter: Any,
        ts_ms: int,
        *,
        coins: Sequence[str] | None = None,
    ) -> tuple[Any, dict[str, Any]] | None:
        inner = getattr(adapter, "_inner", None)
        for cand in (adapter, inner):
            if cand is None:
                continue
            fetch_acct = getattr(cand, "fetch_account", None)
            if callable(fetch_acct):
                try:
                    acct = fetch_acct(ts_ms=ts_ms)
                except TypeError:
                    try:
                        acct = fetch_acct()
                    except Exception:
                        acct = None
                except Exception:
                    acct = None
                if acct is not None and hasattr(acct, "equity_usd") and hasattr(acct, "free_margin_usd") and isinstance(getattr(acct, "positions_sz", None), Mapping):
                    dex_map = getattr(acct, "dex_accounts", None)
                    return acct, dict(dex_map) if isinstance(dex_map, Mapping) else {}
        addr = getattr(adapter, "account_address", None) or getattr(inner, "account_address", None)
        if addr:
            return fetch_testnet_live_account_bundle(str(addr), coins=coins, timeout_s=self.timeout_s)
        return None

    def resolve(
        self,
        execution_core: Any | None,
        *,
        dry_run: bool,
        inventory_by_coin: Mapping[str, float] | None,
        ts_ms: int,
        coins: Sequence[str] | None = None,
        bbo_by_coin: Mapping[str, tuple[float, float, int]] | None = None,
        data_root: Path | None = None,
    ) -> tuple[Mapping[str, float] | None, str | None]:
        """Return ``(inventory_map, halt_reason)`` — enforces live inventory + ``check_kill_switch`` fail-closed."""
        if dry_run or execution_core is None or isinstance(execution_core.adapter, PaperL2QueueAdapter):
            return inventory_by_coin, None

        req_dexes = frozenset(
            str(c).split(":", 1)[0].strip().lower()
            for c in (coins or ())
            if ":" in str(c) and str(c).split(":", 1)[0].strip()
        )
        dexes_covered = req_dexes.issubset(self._covered_dexes)
        acct = self._account
        if not (
            acct is not None
            and self._last_ok_ms is not None
            and dexes_covered
            and 0 <= (ts_ms - self._last_ok_ms) <= self.refresh_ttl_ms
        ):
            fresh_bundle = self._query_adapter_account(execution_core.adapter, ts_ms, coins=coins)
            if fresh_bundle is not None:
                fresh, fresh_dex_accts = fresh_bundle
                acct = fresh
                self._account = fresh
                self._dex_accounts = fresh_dex_accts
                self._last_ok_ms = int(ts_ms)
                self._covered_dexes = req_dexes
                raw_oo = getattr(fresh, "open_orders", None)
                if isinstance(raw_oo, list):
                    self._live_open_orders = [dict(r) for r in raw_oo if isinstance(r, Mapping)]
                    oids_set: set[int] = set()
                    for row in self._live_open_orders:
                        if row.get("oid") is not None:
                            try:
                                oids_set.add(int(row["oid"]))
                            except (TypeError, ValueError):
                                pass
                    self._live_open_oids = frozenset(oids_set)
                else:
                    self._live_open_orders = None
                    self._live_open_oids = None
            elif not (
                acct is not None
                and self._last_ok_ms is not None
                and dexes_covered
                and 0 <= (ts_ms - self._last_ok_ms) <= self.max_stale_ms
            ):
                self._account = None
                self._dex_accounts = {}
                self._last_ok_ms = None
                self._covered_dexes = frozenset()
                self._live_open_oids = None
                self._live_open_orders = None
                return None, "live_inventory_unavailable"

        # Enforce shared account-risk kill switch (drawdown, capital floor, free margin, gross leverage).
        from hl_quant.risk.violations import RiskLimits, check_kill_switch

        eff_limits = self._risk_limits if self._risk_limits is not None else RiskLimits()
        eff_bbo = dict(bbo_by_coin or {})
        eff_ntl = dict(getattr(acct, "position_notional_usd", None) or {})
        for c, sz in (acct.positions_sz or {}).items():
            if abs(float(sz or 0.0)) > 1e-12 and abs(float(eff_ntl.get(c, 0.0) or 0.0)) <= 1e-12:
                bbo_c = eff_bbo.get(c)
                if bbo_c is not None and bbo_c[0] > 0.0 and bbo_c[1] > 0.0:
                    eff_ntl[c] = float(sz) * (0.5 * (bbo_c[0] + bbo_c[1]))
        eff_acct = replace(acct, position_notional_usd=eff_ntl)

        is_unified_acct = bool(getattr(eff_acct, "is_unified", True))
        # On Standard Accounts, native perp collateral only backs native perp positions; builder DEX positions
        # are checked below against their own independent DEX collateral snapshots.
        if not is_unified_acct:
            native_acct = replace(
                eff_acct,
                positions_sz={c: sz for c, sz in eff_acct.positions_sz.items() if ":" not in str(c)},
                position_notional_usd={c: v for c, v in eff_acct.position_notional_usd.items() if ":" not in str(c)},
            )
        else:
            native_acct = eff_acct

        disk_hwm, cap_base = _load_hwm_and_capital_base(data_root)
        eq_val = float(native_acct.equity_usd) if math.isfinite(float(native_acct.equity_usd)) else 0.0
        new_hwm = max(self._high_water_mark_usd, disk_hwm, eq_val if eq_val > 0.0 else 0.0)
        if data_root is not None and new_hwm > disk_hwm + 1e-6:
            new_hwm = _persist_live_hwm_if_higher(data_root, candidate_hwm_usd=new_hwm, equity_usd=eq_val)
        self._high_water_mark_usd = new_hwm
        violations = list(
            check_kill_switch(
                native_acct,
                {},
                eff_bbo,
                eff_limits,
                high_water_mark_usd=self._high_water_mark_usd,
                now_ms=ts_ms,
                retained_coins=set(native_acct.positions_sz.keys()),
                capital_base_usd=cap_base,
            )
        )
        # Standard Accounts margin each HIP-3 DEX independently: enforce per-DEX collateral/leverage checks too.
        if not is_unified_acct and req_dexes:
            for dex in sorted(req_dexes):
                dex_acct = self._dex_accounts.get(dex)
                if dex_acct is None:
                    violations.append(f"hip3_dex:{dex}:collateral_unavailable")
                    continue
                d_ntl = dict(getattr(dex_acct, "position_notional_usd", None) or {})
                for c, sz in (dex_acct.positions_sz or {}).items():
                    if abs(float(sz or 0.0)) > 1e-12 and abs(float(d_ntl.get(c, 0.0) or 0.0)) <= 1e-12:
                        bbo_c = eff_bbo.get(c)
                        if bbo_c is not None and bbo_c[0] > 0.0 and bbo_c[1] > 0.0:
                            d_ntl[c] = float(sz) * (0.5 * (bbo_c[0] + bbo_c[1]))
                d_eff = replace(dex_acct, position_notional_usd=d_ntl)
                for dv in check_kill_switch(
                    d_eff,
                    {},
                    eff_bbo,
                    eff_limits,
                    high_water_mark_usd=0.0,
                    now_ms=ts_ms,
                    retained_coins=set(d_eff.positions_sz.keys()),
                ):
                    violations.append(f"hip3_dex:{dex}:{dv}")
        eff_inv = inventory_by_coin if inventory_by_coin is not None else eff_acct.positions_sz
        if violations:
            return eff_inv, f"account_risk_gate:{','.join(violations)}"
        return eff_inv, None


