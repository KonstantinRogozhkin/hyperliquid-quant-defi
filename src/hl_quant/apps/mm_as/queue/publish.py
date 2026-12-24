"""End of tick: toxicity buckets, equity, the synced universe file and the atomic state flush."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hl_quant.alpha.mm.toxicity import evaluate_toxic_coin_eviction
from hl_quant.apps.mm_as.paper_state import _flush_mm_paper_state_atomic
from hl_quant.apps.mm_as.queue.context import QueueTick
from hl_quant.apps.mm_as.universe import _write_mm_universe_atomic
from hl_quant.common.io import dict_or_empty
from hl_quant.domain.instruments import canonicalize_coin as _canonicalize_coin


def publish_tick(tk: QueueTick) -> dict[str, Any]:
    """Aggregate the coins, sync ``hl_mm_universe.json`` and flush the paper state."""
    backfilled_liquid_fallbacks = tk.backfilled_liquid_fallbacks
    btc_dvol = tk.btc_dvol
    btc_dvol_24h_ratio = tk.btc_dvol_24h_ratio
    cal_map = tk.cal_map
    compute_config_hash = tk.compute_config_hash
    cur_build_sha = tk.cur_build_sha
    data_root = tk.data_root
    eff_coins_list = tk.eff_coins_list
    monitors_to_save = tk.monitors_to_save
    obs_utc = tk.obs_utc
    out_dir = tk.out_dir
    params = tk.params
    prev_doc = tk.prev_doc
    starting_capital_usd = tk.starting_capital_usd
    summaries = tk.summaries
    tick_fill_samples = tk.tick_fill_samples
    tick_pnl_total = tk.tick_pnl_total
    tick_session_bucket = tk.tick_session_bucket
    tkan_map = tk.tkan_map
    tkan_warmup_map = tk.tkan_warmup_map
    toxic_evicted_coins = tk.toxic_evicted_coins
    toxic_eviction_enabled = tk.toxic_eviction_enabled
    ts_ms = tk.ts_ms
    uni = tk.uni
    # Update rolling fill toxicity buckets by America/New_York equity session (DST-aware) and volatility regime
    session_bucket = tick_session_bucket

    tox_by_session = dict(prev_doc.get("toxicity_by_session") or {}) if isinstance(prev_doc.get("toxicity_by_session"), dict) else {}
    tox_by_vol = dict(prev_doc.get("toxicity_by_vol_regime") or {}) if isinstance(prev_doc.get("toxicity_by_vol_regime"), dict) else {}

    def _upd_tox_bucket(store: dict[str, Any], key: str, mk5: float, mk30: float, n_new: int) -> None:
        if n_new <= 0:
            return
        cur = dict(store.get(key) or {}) if isinstance(store.get(key), dict) else {}
        prev_n = int(cur.get("fills") or 0)
        tot_n = prev_n + n_new
        p5 = float(cur.get("vw_markout_5s_bps") or 0.0)
        p30 = float(cur.get("vw_markout_30s_bps") or 0.0)
        store[key] = {
            "fills": tot_n,
            "vw_markout_5s_bps": round(((p5 * prev_n) + (mk5 * n_new)) / max(tot_n, 1), 3),
            "vw_markout_30s_bps": round(((p30 * prev_n) + (mk30 * n_new)) / max(tot_n, 1), 3),
        }

    for coin_k, d_fills, tick_mk5, tick_mk30 in tick_fill_samples:
        if d_fills > 0:
            _upd_tox_bucket(tox_by_session, session_bucket, tick_mk5, tick_mk30, d_fills)
            c_cal = dict_or_empty(cal_map.get(coin_k))
            sig_tau = float(c_cal.get("empirical_sigma_tau_bps") or params.default_sigma_bps)
            vol_key = "high_vol" if sig_tau >= 20.0 else ("normal_vol" if sig_tau >= 8.0 else "low_vol")
            _upd_tox_bucket(tox_by_vol, vol_key, tick_mk5, tick_mk30, d_fills)

    for _coin_k, _row in summaries.items():
        if not isinstance(_row, dict):
            continue
        if int(_row.get("fills_count") or 0) <= 0 and int(_row.get("realized_60s_fills_count") or 0) <= 0:
            for _mk_key in (
                "vw_markout_1s_bps",
                "vw_markout_5s_bps",
                "vw_markout_15s_bps",
                "vw_markout_30s_bps",
                "vw_markout_60s_bps",
                "synthetic_vw_markout_60s_bps",
            ):
                if _mk_key in _row:
                    _row[_mk_key] = 0.0
            _row["realized_vw_markout_60s_bps"] = None
            _row["markout_60s_source"] = "no_fills"

    base_cap = float(prev_doc.get("starting_capital_usd") or starting_capital_usd)
    tot_pnl = sum(float(s.get("net_pnl_usd") or 0.0) for s in summaries.values() if isinstance(s, dict))
    eq_usd = round(base_cap + tot_pnl, 2)
    if toxic_eviction_enabled:
        for sum_c, sum_row in summaries.items():
            if not isinstance(sum_row, Mapping):
                continue
            coin_name = str(sum_row.get("coin") or sum_c).strip()
            if not coin_name or coin_name in toxic_evicted_coins:
                continue
            mk60_v = sum_row.get("vw_markout_60s_bps")
            if mk60_v is None:
                mk60_v = sum_row.get("realized_vw_markout_60s_bps")
            tox_check = evaluate_toxic_coin_eviction(
                coin_name,
                vw_markout_60s_bps=float(mk60_v) if mk60_v is not None else 0.0,
                vw_markout_1s_bps=float(sum_row.get("vw_markout_1s_bps") or 0.0),
                fills=int(sum_row.get("fills_count") or 0),
                adverse_fills=int(sum_row.get("adverse_fills_count") or 0),
            )
            if tox_check.evicted:
                toxic_evicted_coins[coin_name] = tox_check.reason
    eff_active_universe = (
        [
            c
            for c in eff_coins_list
            if c not in toxic_evicted_coins
            and (
                c not in backfilled_liquid_fallbacks
                or (isinstance(summaries.get(c), dict) and not bool(summaries[c].get("paused")))
            )
        ]
        if toxic_eviction_enabled
        else list(eff_coins_list)
    )
    # Synchronize hl_mm_universe.json atomically AFTER toxic eviction & liquid fallback backfilling
    evicted_keys_post = {_canonicalize_coin(c).upper() for c in toxic_evicted_coins}
    synced_active_paper: list[str] = []
    seen_sync_paper: set[str] = set()
    for c_p in (*eff_active_universe, *uni.get("active_paper_coins", ())):
        c_key = _canonicalize_coin(str(c_p)).upper()
        if not c_key or c_key in evicted_keys_post or c_key in seen_sync_paper:
            continue
        seen_sync_paper.add(c_key)
        synced_active_paper.append(str(c_p))
    synced_candidates: list[str] = []
    seen_sync_cand: set[str] = set()
    for c_k in (*eff_active_universe, *uni.get("candidate_coins", ())):
        c_key = _canonicalize_coin(str(c_k)).upper()
        if not c_key or c_key in evicted_keys_post or c_key in seen_sync_cand:
            continue
        seen_sync_cand.add(c_key)
        synced_candidates.append(str(c_k))
    synced_fresh = [
        str(c_f)
        for c_f in uni.get("fresh_calibrated_coins", ())
        if _canonicalize_coin(str(c_f)).upper() not in evicted_keys_post
    ]
    _write_mm_universe_atomic(
        data_root / "hl_mm_universe.json",
        {
            "observed_at_ms": ts_ms,
            "active_coins": list(eff_active_universe),
            "fresh_calibrated_coins": synced_fresh,
            "active_paper_coins": synced_active_paper,
            "candidate_coins": synced_candidates,
            "toxic_evicted_coins": dict(toxic_evicted_coins),
            "used_fresh_fallback": bool(uni.get("used_fresh_fallback", False)),
            "hip3_growth_mode": bool(params.hip3_growth_mode),
            "hip3_growth_only": bool(params.hip3_growth_only),
            "require_fresh_calibration": bool(params.require_fresh_calibration),
        },
    )
    payload = {
        "mode": "paper_queue",
        "build_sha": cur_build_sha,
        "config_hash": compute_config_hash(params),
        "starting_capital_usd": base_cap,
        "equity_usd": eq_usd,
        "net_pnl_usd": round(tot_pnl, 4),
        "observed_at_ms": ts_ms,
        "observed_at_utc": obs_utc,
        "active_universe": eff_active_universe,
        "toxic_evicted_coins": toxic_evicted_coins,
        "tkan_weights_loaded": any(bool(s.get("tkan_weights_loaded")) for s in summaries.values() if isinstance(s, dict)),
        "toxicity_by_session": tox_by_session,
        "toxicity_by_vol_regime": tox_by_vol,
        "btc_dvol": btc_dvol,
        "btc_dvol_24h_ratio": btc_dvol_24h_ratio,
        "summaries": summaries,
    }
    _flush_mm_paper_state_atomic(
        out_dir,
        payload=payload,
        tick_ms=ts_ms,
        obs_utc=obs_utc,
        equity_usd=eq_usd,
        tick_pnl_total=tick_pnl_total,
        monitors_to_save=monitors_to_save,
        models_to_save=tkan_map if tkan_map else None,
        warmup_map=tkan_warmup_map,
    )
    return payload
