"""Active MM universe: resolution against calibration / summaries and the persisted ``hl_mm_universe.json``."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from hl_quant.alpha.mm.toxicity import is_calibration_entry_healthy
from hl_quant.domain.instruments import canonicalize_coin as _canonicalize_coin, is_hip3_growth_market
from hl_quant.log_safety import safe_exc_summary

logger = logging.getLogger(__name__)


def _write_mm_universe_atomic(target_path: Path, payload: Mapping[str, Any]) -> None:
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_u = target_path.with_name(f".{target_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            tmp_u.write_text(json.dumps(dict(payload), indent=2, sort_keys=True), encoding="utf-8")
            tmp_u.replace(target_path)
        finally:
            if tmp_u.exists():
                tmp_u.unlink(missing_ok=True)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("mm_universe_atomic_write_failed path=%s: %s", target_path, safe_exc_summary(exc))


def resolve_mm_universe(
    *,
    data_root: Path | None = None,
    requested_coins: Sequence[str] | None = None,
    discovered_coins: Sequence[str] = (),
    cal_map: Mapping[str, Mapping[str, Any]] | None = None,
    summaries: Mapping[str, Mapping[str, Any]] | None = None,
    hip3_growth_mode: bool = True,
    hip3_growth_only: bool = False,
    maker_fee_bps: float = 1.5,
    require_fresh_calibration: bool = False,
    max_calibration_age_hours: float = 3.0,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    now_ms: int | None = None,
    max_coins: int = 16,
    allow_fresh_fallback: bool = True,
    persist: bool = False,
    universe_path: Path | None = None,
    toxic_evicted_coins: Mapping[str, str] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Canonical MM universe resolver shared by calibration, paper tick, and queue tick.

    Enforces ``is_hip3_growth_market`` when ``hip3_growth_only=True``, ranks freshly calibrated
    eligible coins ahead of uncalibrated ones without ``len(discovered)==1`` truncation, and
    applies the fresh-calibrated fallback even when ``requested_coins`` is passed from the CLI.
    """
    eff_now = int(now_ms if (now_ms is not None and now_ms > 0) else time.time() * 1000.0)
    eff_cal_map: dict[str, Mapping[str, Any]] = dict(cal_map or {})
    if not eff_cal_map and data_root is not None:
        cal_p = data_root / "hl_mm_calibration" / "calibration.json"
        if cal_p.is_file():
            try:
                loaded = json.loads(cal_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    eff_cal_map = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
            except Exception:
                eff_cal_map = {}

    eff_summaries: dict[str, Mapping[str, Any]] = dict(summaries or {})
    active_universe_doc: list[str] = []
    has_active_universe = False
    if not eff_summaries and data_root is not None:
        for rel in ("hl_mm_paper_queue/summary.json", "hl_mm_testnet/summary.json"):
            sp = data_root / rel
            if not sp.is_file():
                continue
            try:
                sdoc = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(sdoc, dict):
                    has_active_universe = isinstance(sdoc.get("active_universe"), list)
                    if has_active_universe:
                        active_universe_doc = [str(x).strip() for x in sdoc["active_universe"] if str(x or "").strip()]
                    if isinstance(sdoc.get("summaries"), dict):
                        eff_summaries = {str(k): v for k, v in sdoc["summaries"].items() if isinstance(v, dict)}
                    if eff_summaries or active_universe_doc:
                        break
            except (OSError, ValueError) as exc:
                logger.warning("mm_summary_doc_read_failed path=%s: %s", sp, safe_exc_summary(exc))
                continue

    def _is_eligible(coin_name: str) -> bool:
        c = str(coin_name or "").strip()
        if not c:
            return False
        gm = growth_mode_by_coin.get(c) if growth_mode_by_coin is not None else None
        if hip3_growth_only and maker_fee_bps > 0.0:
            return is_hip3_growth_market(c, growth_mode=gm)
        if hip3_growth_mode and ":" in c:
            return is_hip3_growth_market(c, growth_mode=gm)
        return True

    max_age_min = max(0.0, float(max_calibration_age_hours) * 60.0)
    fresh_candidates: list[tuple[float, float, str]] = []
    for c_cal, cm in eff_cal_map.items():
        if not isinstance(cm, dict) or not is_calibration_entry_healthy(cm):
            continue
        c_str = str(c_cal).strip()
        if not c_str:
            continue
        if hip3_growth_only and maker_fee_bps > 0.0 and not _is_eligible(c_str):
            continue
        if hip3_growth_mode and not hip3_growth_only and not is_hip3_growth_market(
            c_str, growth_mode=(growth_mode_by_coin.get(c_str) if growth_mode_by_coin else None)
        ):
            # When hip3_growth_mode=True (e.g. _prioritize_calibrated_coins), keep HIP-3 growth eligible coins.
            if ":" in c_str or hip3_growth_mode:
                continue
        cal_obs_ms_c = int(cm.get("observed_at_ms") or cm.get("calibrated_at_ms") or 0)
        raw_age = cm.get("calibration_age_min")
        if raw_age is not None:
            age_min_c = float(raw_age)
        elif cal_obs_ms_c > 0 and eff_now >= cal_obs_ms_c:
            age_min_c = (eff_now - cal_obs_ms_c) / 60_000.0
        else:
            continue
        if max_age_min > 0.0 and age_min_c > max_age_min:
            continue
        r2_v = float(cm["r2_fit"] if cm.get("r2_fit") is not None else 0.0)
        min_sp_v = float(cm.get("implied_min_half_spread_bps") or 0.0)
        fresh_candidates.append((-r2_v, min_sp_v, c_str))
    fresh_candidates.sort()
    fresh_calibrated_coins = tuple(c for _, _, c in fresh_candidates)
    fresh_set = set(fresh_calibrated_coins)

    active_paper_list: list[str] = []
    seen_active: set[str] = set()
    for c in active_universe_doc:
        if c not in seen_active:
            seen_active.add(c)
            active_paper_list.append(c)
    for c_k, s_row in eff_summaries.items():
        c_name = str(s_row.get("coin") or c_k).strip()
        if not c_name or c_name in seen_active:
            continue
        hr = str(s_row.get("halt_reason") or "").strip()
        if (
            hr == "dropped_from_universe_unwind"
            or hr.startswith("non_hip3_growth_fee_excluded:")
            or hr.startswith("toxic_coin_evicted:")
        ):
            continue
        if has_active_universe:
            try:
                inv_u = abs(float(s_row.get("inventory_usd") or 0.0))
            except (TypeError, ValueError):
                inv_u = 0.0
            if inv_u <= 1e-6:
                continue
        seen_active.add(c_name)
        active_paper_list.append(c_name)

    base_coins = tuple(str(c).strip() for c in (requested_coins if requested_coins is not None else discovered_coins) if str(c).strip())
    eff_coins = base_coins
    used_fresh_fallback = False
    if allow_fresh_fallback and require_fresh_calibration and fresh_calibrated_coins:
        if not any(c in fresh_set for c in eff_coins):
            eff_coins = tuple(fresh_calibrated_coins[: max(1, min(4, int(max_coins)))])
            used_fresh_fallback = True

    candidates: list[str] = []
    seen_cand: set[str] = set()
    for c in (*eff_coins, *active_paper_list, *fresh_calibrated_coins, *discovered_coins):
        c_s = str(c or "").strip()
        if not c_s or c_s in seen_cand:
            continue
        seen_cand.add(c_s)
        candidates.append(c_s)

    evicted_map: dict[str, str] = {}
    if isinstance(toxic_evicted_coins, Mapping):
        evicted_map = {str(k).strip(): str(v) for k, v in toxic_evicted_coins.items() if str(k).strip()}
    elif toxic_evicted_coins is not None:
        evicted_map = {str(k).strip(): "toxic_evicted" for k in toxic_evicted_coins if str(k).strip()}
    evicted_keys = {_canonicalize_coin(c).upper() for c in evicted_map}
    if evicted_keys:
        eff_coins = tuple(c for c in eff_coins if _canonicalize_coin(c).upper() not in evicted_keys)
        fresh_calibrated_coins = tuple(
            c for c in fresh_calibrated_coins if _canonicalize_coin(c).upper() not in evicted_keys
        )
        active_paper_list = [c for c in active_paper_list if _canonicalize_coin(c).upper() not in evicted_keys]
        candidates = [c for c in candidates if _canonicalize_coin(c).upper() not in evicted_keys]

    out = {
        "observed_at_ms": eff_now,
        "active_coins": tuple(eff_coins),
        "fresh_calibrated_coins": fresh_calibrated_coins,
        "active_paper_coins": tuple(active_paper_list),
        "candidate_coins": tuple(candidates),
        "toxic_evicted_coins": evicted_map,
        "used_fresh_fallback": used_fresh_fallback,
        "hip3_growth_mode": bool(hip3_growth_mode),
        "hip3_growth_only": bool(hip3_growth_only),
        "require_fresh_calibration": bool(require_fresh_calibration),
    }
    target_path = universe_path or ((data_root / "hl_mm_universe.json") if data_root is not None else None)
    if persist and target_path is not None:
        serializable = {
            **out,
            "active_coins": list(eff_coins),
            "fresh_calibrated_coins": list(fresh_calibrated_coins),
            "active_paper_coins": list(active_paper_list),
            "candidate_coins": list(candidates),
            "toxic_evicted_coins": dict(evicted_map),
        }
        _write_mm_universe_atomic(target_path, serializable)
    return out
