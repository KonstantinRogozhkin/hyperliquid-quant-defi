"""Uniform 1s L2 micro-burst that primes the online T-KAN lag buffer and +5s IC monitor before a paper tick.

Moved verbatim from ``scripts/analytics/run_hl_mm_paper_tick.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import httpx
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.apps.mm_paper.refs import (
    HL_INFO_URL,
)


def warm_up_tkan_micro_burst(
    data_root: Path,
    client: httpx.Client,
    *,
    coins: tuple[str, ...],
    out_subdir: str = "hl_mm_paper_queue",
    steps: int = 10,
    step_sleep_s: float = 1.0,
    info_url: str = HL_INFO_URL,
) -> int:
    """Warm up ``OnlineTKANEngine`` lag buffer & ``+5s`` IC monitor via a uniform 1s L2 burst.

    ``mm_paper_queue`` executes on a 15m scheduler cadence, whereas T-KAN predicts ``+5s`` microprice
    returns over ``lags=(0, 1, 4)``. Sampling uniformly spaced 1s snapshots populates all lag slots
    without any uneven step-5 jump discontinuity and resolves ``+5s`` IC pairs right before
    ``run_mm_paper_queue_tick`` evaluates live quotes.
    """
    out_dir = data_root / out_subdir
    tkan_map, tkan_warmup_map = tkan.load_tkan_models(
        (data_root / "hl_mm_calibration" / "tkan_models.json", out_dir / "tkan_models.json"),
        coins=coins,
    )
    if not tkan_map or steps < 2:
        return 0

    summary_path = out_dir / "summary.json"
    prev_doc: dict = {}
    if summary_path.is_file():
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                prev_doc = raw
        except Exception:
            prev_doc = {}
    summaries = dict(prev_doc.get("summaries") or {})
    persisted_monitors = tkan.load_alpha_decay_monitors(out_dir / "tkan_monitor_state.json")
    engines: dict[str, tkan.OnlineTKANEngine] = {}
    for coin, fc in tkan_map.items():
        eng = tkan.OnlineTKANEngine(fc)
        prev_state = (summaries.get(coin) or {}).get("tkan_state")
        if isinstance(prev_state, dict):
            try:
                eng.load_state_dict(prev_state)
            except Exception:
                pass
        if (
            not eng.state_reset_for_new_model
            and coin in persisted_monitors
            and len(persisted_monitors[coin]._pairs) > len(eng.monitor._pairs)
        ):
            p_mon = persisted_monitors[coin]
            p_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
            if not p_hash or not eng.model_hash or p_hash == eng.model_hash:
                eng.monitor = p_mon
                if eng.model_hash and not eng.monitor.model_hash:
                    eng.monitor.model_hash = eng.model_hash
                eng._last_decay_snap = eng.monitor.snapshot()
        if eng.model_hash:
            eng.monitor.model_hash = eng.model_hash
        warmup_pairs = tkan_warmup_map.get(coin)
        if warmup_pairs and len(eng.monitor._pairs) < eng.monitor.min_samples:
            for p_val, r_val in warmup_pairs:
                eng.monitor.update(p_val, r_val)
            eng._last_decay_snap = eng.monitor.snapshot()
        # Reset stale >20s gap cleanly before feeding the fresh 1s micro-burst (never wipe eng.monitor._pairs)
        eng._pending.clear()
        eng._lag_buf.clear()
        engines[coin] = eng

    updated = 0
    # Uniform time-bucketed lag sampling matching calibration (no 5.05s step-5 discontinuity):
    # default steps=10 gives uniform 1,000 ms steps (0..9s), resolving +5s IC on lag-primed step 4->9.
    step_ms = 1_000 if steps >= 10 else max(1_000, int(math.ceil(5_000.0 / max(1, steps - 5))))
    sim_offsets_ms = [i * step_ms for i in range(steps)]
    base_ms = int(time.time() * 1000) - sim_offsets_ms[-1]
    for step_idx in range(steps):
        if step_idx > 0 and step_sleep_s > 0.0:
            wait_s = min(step_ms / 1000.0, float(step_sleep_s))
            time.sleep(wait_s)
        sample_ms = (
            int(time.time() * 1000)
            if step_sleep_s >= 0.9
            else (base_ms + sim_offsets_ms[step_idx])
        )
        for coin, eng in engines.items():
            try:
                resp = client.post(info_url, json={"type": "l2Book", "coin": coin}, timeout=3.0)
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    continue
                snap = mm.parse_l2_snapshot(coin, resp.json(), now_ms=sample_ms)
                if snap is None:
                    continue
                target_ms = max(sample_ms, snap.observed_ms)
                if eng._last_tick_ms >= target_ms:
                    target_ms = eng._last_tick_ms + step_ms
                if target_ms != snap.observed_ms:
                    snap = mm.L2BookSnapshot(
                        coin=snap.coin,
                        observed_ms=target_ms,
                        best_bid=snap.best_bid,
                        best_ask=snap.best_ask,
                        bid_sz1=snap.bid_sz1,
                        ask_sz1=snap.ask_sz1,
                        imbalance5=snap.imbalance5,
                        mid_px=snap.mid_px,
                        microprice=snap.microprice,
                        book_spread_bps=snap.book_spread_bps,
                    )
                eng.on_tick(snap, ts_ms=snap.observed_ms, mid_px=snap.mid_px)
                updated += 1
            except Exception:
                continue

    if updated <= 0:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    now_obs_ms = max(int(eng._last_tick_ms) for eng in engines.values() if eng._last_tick_ms > 0)
    for coin, eng in engines.items():
        if eng._last_tick_ms <= 0:
            continue
        c_sum = dict(summaries.get(coin) or {})
        # Persist T-KAN observation clock separately so paper accounting coin_dt_s / last_mid_px stays intact!
        c_sum["tkan_observed_at_ms"] = int(eng._last_tick_ms)
        c_sum["tkan_state"] = eng.to_dict()
        summaries[coin] = c_sum
    prev_doc["tkan_observed_at_ms"] = now_obs_ms
    prev_doc["summaries"] = summaries
    tmp_path = out_dir / "summary.json.tmp"
    tmp_path.write_text(json.dumps(prev_doc, indent=2), encoding="utf-8")
    tmp_path.replace(summary_path)
    tkan.save_alpha_decay_monitors_atomic(
        out_dir / "tkan_monitor_state.json",
        {c: eng.monitor for c, eng in engines.items() if eng._last_tick_ms > 0},
    )
    tkan.save_tkan_models_atomic(
        out_dir / "tkan_models.json",
        tkan_map,
        warmup_pairs_by_coin=tkan_warmup_map,
    )
    return updated
