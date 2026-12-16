"""Market-Making (AS-MM v3 & T-KAN) diagnostic payload builders."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.diagnostics.standards import _f, _opt_f, _read_json


def build_mm_diagnostics_payload(data_root: Path) -> dict[str, Any]:
    """Build ``GET /api/v1/mm/diagnostics`` payload for AS-MM v3 & T-KAN telemetry."""
    mm_q = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or {}
    mm_t = _read_json(data_root / "hl_mm_testnet" / "summary.json") or {}
    cal = _read_json(data_root / "hl_mm_calibration" / "calibration.json") or {}
    tkan_models_doc = _read_json(data_root / "hl_mm_calibration" / "tkan_models.json") or {}

    sess = mm_q if mm_q else mm_t
    summaries = dict_or_empty(sess.get("summaries"))
    if isinstance(cal.get("coins"), dict):
        cal_coins = cal["coins"]
    else:
        cal_coins = {k: v for k, v in cal.items() if isinstance(v, dict)}

    raw_active_univ = sess.get("active_universe")
    active_univ_set: set[str] | None = (
        {str(c).strip() for c in raw_active_univ if str(c).strip()}
        if isinstance(raw_active_univ, list) and raw_active_univ
        else None
    )

    # 1. T-KAN Health (scoped strictly to active universe + open-inventory coins so retired coins never distort IC/tilt)
    tilts: list[float] = []
    ics_1s: list[float] = []
    ics_5s: list[float] = []
    inf_us: list[float] = []
    warmups: list[float] = []
    ic_by_coin: dict[str, float] = {}
    # Coins whose RollingAlphaDecayMonitor gated the tilt to zero. Their IC stays visible in
    # ``ic_by_coin`` but must not drag the live-signal aggregates (the quotes no longer use it).
    decayed_coins: list[str] = []
    decayed_ics_1s: list[float] = []
    decayed_ics_5s: list[float] = []
    decayed_tilts: list[float] = []
    explicit_weights_flag = sess.get("tkan_weights_loaded")
    weights_loaded = bool(explicit_weights_flag is True) or (explicit_weights_flag is None and bool(tkan_models_doc))

    for coin_k, csum in summaries.items():
        if not isinstance(csum, dict):
            continue
        c_name = str(csum.get("coin") or coin_k)
        if active_univ_set is not None and c_name not in active_univ_set and abs(_f(csum.get("inventory_usd"), 0.0)) <= 1e-6:
            continue
        tkan_st = csum["tkan_state"] if isinstance(csum.get("tkan_state"), dict) else None
        if csum.get("tkan_weights_loaded") is True or (tkan_st is not None and bool(tkan_st)):
            weights_loaded = True
        ic_1 = _opt_f(csum.get("tkan_ic_1s"))
        ic_5 = _opt_f(csum.get("tkan_ic_5s"))
        if ic_5 is None:
            ic_5 = _opt_f(csum.get("tkan_alpha_ic"))
        is_decayed = csum.get("tkan_decayed") is True
        if is_decayed:
            decayed_coins.append(c_name)
        if ic_1 is not None:
            (decayed_ics_1s if is_decayed else ics_1s).append(ic_1)
            ic_by_coin[c_name] = round(ic_1, 4)
            if abs(ic_1) > 0.0:
                weights_loaded = True
        if ic_5 is not None:
            (decayed_ics_5s if is_decayed else ics_5s).append(ic_5)
            ic_by_coin.setdefault(c_name, round(ic_5, 4))
            if abs(ic_5) > 0.0:
                weights_loaded = True
        t_bps = _opt_f(csum.get("tkan_tilt_bps"))
        if t_bps is None:
            t_bps = _opt_f(csum.get("tkan_tilt_p90_bps"))
        if t_bps is not None:
            (decayed_tilts if is_decayed else tilts).append(abs(t_bps))
            if abs(t_bps) > 0.0:
                weights_loaded = True
        if _opt_f(csum.get("tkan_inference_p99_us")) is not None:
            inf_us.append(_f(csum.get("tkan_inference_p99_us")))
        wu = _opt_f(csum.get("tkan_warmup_pct"))
        if wu is None and tkan_st is not None:
            mon = tkan_st["monitor"] if isinstance(tkan_st.get("monitor"), dict) else None
            if mon is not None:
                pairs_list = mon["pairs"] if isinstance(mon.get("pairs"), list) else []
                min_wu = max(1.0, float(_opt_f(mon.get("min_samples")) or 20.0))
                wu = min(100.0, max(0.0, (len(pairs_list) / min_wu) * 100.0))
            else:
                n_upd = _opt_f(tkan_st.get("n_updates") or tkan_st.get("samples_seen") or tkan_st.get("obs_count"))
                min_wu = _opt_f(tkan_st.get("warmup_samples") or tkan_st.get("min_samples")) or 20.0
                if n_upd is not None and min_wu > 0.0:
                    wu = min(100.0, max(0.0, (n_upd / min_wu) * 100.0))
        if wu is not None:
            warmups.append(wu)

    if not (ics_1s or ics_5s or tilts):
        # Every coin is gated: report the gated signal so a negative IC still surfaces.
        ics_1s, ics_5s, tilts = decayed_ics_1s, decayed_ics_5s, decayed_tilts
    tilt_p90 = round(sorted(tilts)[min(len(tilts) - 1, int(0.9 * len(tilts)))], 3) if tilts else 0.0
    tilt_std = 0.0
    if len(tilts) >= 2:
        mean_t = sum(tilts) / len(tilts)
        tilt_std = round(math.sqrt(sum((x - mean_t) ** 2 for x in tilts) / len(tilts)), 4)

    tkan_health = {
        "weights_artifact_loaded": weights_loaded,
        "warmup_progress_pct": round(sum(warmups) / len(warmups), 1) if warmups else (100.0 if weights_loaded else 0.0),
        "inference_p99_us": round(max(inf_us), 1) if inf_us else None,
        "rolling_ic_1s": round(sum(ics_1s) / len(ics_1s), 4) if ics_1s else None,
        "rolling_ic_5s": round(sum(ics_5s) / len(ics_5s), 4) if ics_5s else None,
        "active_tilt_p90_bps": tilt_p90,
        "tilt_std_bps": tilt_std,
        "ic_by_coin": ic_by_coin,
        "decayed_coins": sorted(decayed_coins),
    }

    # 2. Venue Fee Viability & 3. Universe Selector Audit
    paused_coins: list[str] = []
    paused_reasons: dict[str, int] = {}
    active_coins: list[str] = []
    retired_coins: list[str] = []
    hypercore_universe_count = 0
    hypercore_quoting_count = 0
    hip3_universe_count = 0
    hip3_quoting_count = 0
    universe_audit: list[dict[str, Any]] = []
    book_half_spreads: list[float] = []
    book_full_spreads: list[float] = []
    hypercore_half_spreads: list[float] = []
    hypercore_full_spreads: list[float] = []
    hip3_half_spreads: list[float] = []
    hip3_full_spreads: list[float] = []
    lifetimes_sec: list[float] = []
    calib_windows_sec: list[float] = []
    maker_fees: list[float] = []
    hypercore_maker_fees: list[float] = []
    hip3_maker_fees: list[float] = []

    for coin_k, csum in summaries.items():
        if not isinstance(csum, dict):
            continue
        c_name = str(csum.get("coin") or coin_k)
        cal_c = dict_or_empty(cal_coins.get(c_name))
        pause_reason = str(csum.get("halt_reason") or csum.get("pause_reason") or "").strip()
        is_paused = bool(csum.get("paused") or pause_reason)
        inv_usd_abs = abs(_f(csum.get("inventory_usd"), 0.0))
        if active_univ_set is not None and c_name not in active_univ_set and inv_usd_abs <= 1e-6:
            retired_coins.append(c_name)
            continue
        is_hip3_coin = (":" in c_name) or bool(csum.get("hip3_growth_mode") or cal_c.get("hip3_growth_mode"))
        if is_hip3_coin:
            hip3_universe_count += 1
        else:
            hypercore_universe_count += 1
        norm_pause_reason = pause_reason.split(":", 1)[0].strip() if pause_reason else ""
        if is_paused:
            paused_coins.append(c_name)
            if norm_pause_reason:
                paused_reasons[norm_pause_reason] = paused_reasons.get(norm_pause_reason, 0) + 1
        else:
            active_coins.append(c_name)
            if is_hip3_coin:
                hip3_quoting_count += 1
            else:
                hypercore_quoting_count += 1

        med_bk_sp = _opt_f(csum.get("median_book_spread_bps"))
        if med_bk_sp is None:
            med_bk_sp = _opt_f(cal_c.get("median_book_spread_bps"))
        quoted_hs = _opt_f(csum.get("avg_half_spread_bps"))
        if quoted_hs is None:
            quoted_hs = _opt_f(cal_c.get("avg_half_spread_bps"))
        if med_bk_sp is not None and med_bk_sp >= 0.0:
            book_full_spreads.append(med_bk_sp)
            hs: float | None = med_bk_sp * 0.5
        else:
            hs = quoted_hs
        audit_hs = quoted_hs if quoted_hs is not None else hs
        if hs is not None:
            book_half_spreads.append(hs)
            if is_hip3_coin:
                hip3_half_spreads.append(hs)
            else:
                hypercore_half_spreads.append(hs)
        if med_bk_sp is not None and med_bk_sp >= 0.0:
            if is_hip3_coin:
                hip3_full_spreads.append(med_bk_sp)
            else:
                hypercore_full_spreads.append(med_bk_sp)
        raw_lts = csum.get("quote_lifetimes_ms")
        measured_lts = (
            sorted(
                float(v)
                for v in raw_lts
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
                and float(v) > 0.0
            )
            if isinstance(raw_lts, list)
            else []
        )
        if measured_lts:
            n_lt = len(measured_lts)
            lt_ms: float | None = (
                measured_lts[n_lt // 2]
                if (n_lt % 2 == 1)
                else 0.5 * (measured_lts[n_lt // 2 - 1] + measured_lts[n_lt // 2])
            )
        else:
            lt_ms = _opt_f(csum.get("quote_lifetime_p50_ms"))
        coin_fills = int(_opt_f(csum.get("fills")) or 0)
        has_quote_placed = _opt_f(csum.get("quote_placed_ms")) is not None
        if lt_ms is not None and lt_ms > 0 and ((not is_paused) or coin_fills > 0 or has_quote_placed):
            lifetimes_sec.append(lt_ms / 1000.0)

        # Toxicity / arrival calibration window precedence:
        # 1) explicit calibration_window_sec
        # 2) adverse_horizon_sec (>0) from ArrivalCalibrationResult
        # 3) duration_sec / n_windows (exact 299s / 59 = 5.07s window length)
        # 4) sample_duration_sec / sample_count
        # 5) horizon_sec fallback (legacy/synthetic calibration schema)
        # 6) duration_sec fallback
        cw_sec = _opt_f(cal_c.get("calibration_window_sec") or csum.get("calibration_window_sec"))
        if cw_sec is None or cw_sec <= 0.0:
            adv_h = _opt_f(cal_c.get("adverse_horizon_sec") or csum.get("adverse_horizon_sec"))
            if adv_h is not None and adv_h > 0.0:
                cw_sec = adv_h
        if cw_sec is None or cw_sec <= 0.0:
            dur = _opt_f(cal_c.get("duration_sec"))
            n_win = _opt_f(cal_c.get("n_windows"))
            if dur is not None and dur > 0.0 and n_win is not None and n_win > 0.0:
                cw_sec = dur / n_win
        if cw_sec is None or cw_sec <= 0.0:
            s_dur = _opt_f(cal_c.get("sample_duration_sec") or cal_c.get("duration_sec"))
            s_cnt = _opt_f(cal_c.get("sample_count"))
            if s_dur is not None and s_dur > 0.0 and s_cnt is not None and s_cnt > 0.0:
                cw_sec = s_dur / s_cnt
        if cw_sec is None or cw_sec <= 0.0:
            hz = _opt_f(cal_c.get("horizon_sec") or csum.get("horizon_sec"))
            if hz is not None and hz > 0.0:
                cw_sec = hz
        if cw_sec is None or cw_sec <= 0.0:
            dur_fb = _opt_f(cal_c.get("sample_duration_sec") or cal_c.get("duration_sec"))
            if dur_fb is not None and dur_fb > 0.0:
                cw_sec = dur_fb
        if cw_sec is not None and cw_sec > 0.0:
            calib_windows_sec.append(cw_sec)

        mf = _opt_f(csum.get("maker_fee_bps") or cal_c.get("maker_fee_bps"))
        if mf is not None:
            maker_fees.append(mf)
            if is_hip3_coin:
                hip3_maker_fees.append(mf)
            else:
                hypercore_maker_fees.append(mf)

        uptime = _opt_f(csum.get("active_quoting_uptime_pct"))
        if uptime is None:
            uptime = 0.0 if is_paused else 100.0
        universe_audit.append(
            {
                "coin": c_name,
                "paused": is_paused,
                "pause_reason": pause_reason or None,
                "active_quoting_uptime_pct": round(uptime, 1),
                "avg_half_spread_bps": round(audit_hs, 2) if audit_hs is not None else None,
                "median_book_spread_bps": round(med_bk_sp, 2) if med_bk_sp is not None else None,
                "calibration_ok": bool(cal_c.get("calibration_ok", True)) if cal_c else None,
            }
        )

    total_coins = len(active_coins) + len(paused_coins)
    active_ratio = round(len(active_coins) / total_coins, 4) if total_coins > 0 else 1.0
    hc_med_hs = round(sorted(hypercore_half_spreads)[len(hypercore_half_spreads) // 2], 2) if hypercore_half_spreads else None
    hc_med_full = (
        round(sorted(hypercore_full_spreads)[len(hypercore_full_spreads) // 2], 2)
        if hypercore_full_spreads
        else (round(hc_med_hs * 2.0, 2) if hc_med_hs is not None else None)
    )
    hip3_med_hs = round(sorted(hip3_half_spreads)[len(hip3_half_spreads) // 2], 2) if hip3_half_spreads else None
    hip3_med_full = (
        round(sorted(hip3_full_spreads)[len(hip3_full_spreads) // 2], 2)
        if hip3_full_spreads
        else (round(hip3_med_hs * 2.0, 2) if hip3_med_hs is not None else None)
    )
    # Never contaminate standard HyperCore maker_fee_bps (1.5 bps) with HIP-3 Growth (0.30 bps) coins.
    hc_maker_fee = round(sum(hypercore_maker_fees) / len(hypercore_maker_fees), 2) if hypercore_maker_fees else 1.5
    hip3_maker_fee = round(sum(hip3_maker_fees) / len(hip3_maker_fees), 2) if hip3_maker_fees else 0.30
    min_profitable_hs = round(hc_maker_fee + 0.5, 2)
    hip3_min_profitable_hs = round(hip3_maker_fee + 0.5, 2)

    dominant_pause_reason = (
        max(paused_reasons.items(), key=lambda kv: (kv[1], kv[0]))[0] if paused_reasons else None
    )
    venue_fee_viability = {
        "hypercore": {
            "maker_fee_bps": hc_maker_fee,
            "median_book_spread_bps": hc_med_full,
            "median_book_half_spread_bps": hc_med_hs,
            "min_profitable_half_spread_bps": min_profitable_hs,
            "universe_coins_count": hypercore_universe_count,
            "active_coins_count": hypercore_quoting_count,
            "viable": bool(hc_med_hs is not None and hc_med_hs >= min_profitable_hs),
        },
        "hip3_growth": {
            "maker_fee_bps": hip3_maker_fee,
            "median_book_spread_bps": hip3_med_full,
            "median_book_half_spread_bps": hip3_med_hs,
            "min_profitable_half_spread_bps": hip3_min_profitable_hs,
            "universe_coins_count": hip3_universe_count,
            "active_coins_count": hip3_quoting_count,
            "viable": bool(hip3_med_hs is not None and hip3_med_hs >= hip3_min_profitable_hs),
        },
    }

    p50_life = round(sorted(lifetimes_sec)[len(lifetimes_sec) // 2], 2) if lifetimes_sec else None
    p50_calib = round(sorted(calib_windows_sec)[len(calib_windows_sec) // 2], 2) if calib_windows_sec else None
    h_ratio = round(p50_life / p50_calib, 2) if (p50_life is not None and p50_calib is not None and p50_calib > 0) else None

    horizon_audit = {
        "quote_lifetime_p50_sec": p50_life,
        "calibration_window_sec": p50_calib,
        "horizon_to_calib_ratio": h_ratio,
        "status": "WARN" if (h_ratio is not None and h_ratio > 2.0) else "OK",
    }

    # 4. Fill toxicity matrix (only coins with actual fills; exclude 0-fill synthetic fallback coins)
    filled_summaries = [
        s
        for s in summaries.values()
        if isinstance(s, dict) and int(_f(s.get("fills_count"), _f(s.get("fills")))) > 0
    ]
    mk5_vals = [_f(s.get("vw_markout_5s_bps")) for s in filled_summaries if s.get("vw_markout_5s_bps") is not None]
    mk30_vals = [_f(s.get("vw_markout_30s_bps")) for s in filled_summaries if s.get("vw_markout_30s_bps") is not None]
    fill_toxicity_matrix = {
        "overall": {
            "vw_markout_5s_bps": round(sum(mk5_vals) / len(mk5_vals), 3) if mk5_vals else None,
            "vw_markout_30s_bps": round(sum(mk30_vals) / len(mk30_vals), 3) if mk30_vals else None,
            "coins_sampled": len(filled_summaries),
        },
        "by_session": dict_or_empty(sess.get("toxicity_by_session")),
        "by_btc_vol_regime": dict_or_empty(sess.get("toxicity_by_vol_regime")),
    }

    from hl_quant.diagnostics.doctor import build_mm_feature_health

    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_mtime_ms: int | None = None
    try:
        if cal_path.is_file():
            cal_mtime_ms = int(cal_path.stat().st_mtime * 1000.0)
    except OSError:
        cal_mtime_ms = None
    feature_health = build_mm_feature_health(sess, calibration=cal, calibration_mtime_ms=cal_mtime_ms)

    return {
        "strategy_id": "mm_as",
        "mode": "testnet" if (mm_t and not mm_q) else "paper",
        "total_coins": total_coins,
        "universe_coins_count": total_coins,
        "active_coins_count": len(active_coins),
        "paused_coins_count": len(paused_coins),
        "dominant_pause_reason": dominant_pause_reason,
        "pause_reasons_breakdown": paused_reasons,
        "active_quoting_ratio": active_ratio,
        "tkan_health": tkan_health,
        "feature_health": feature_health,
        "venue_fee_viability": venue_fee_viability,
        "horizon_calibration_audit": horizon_audit,
        "universe_selector_audit": universe_audit,
        "fill_toxicity_matrix": fill_toxicity_matrix,
        "testnet_live": build_mm_testnet_live_block(data_root),
    }


_TESTNET_LIVE_KEYS = (
    "observed_at_utc",
    "equity_usd",
    "net_flows_usd",
    "pnl_usd",
    "return_pct",
    "drawdown_pct",
    "max_drawdown_pct",
    "halted",
    "halt_reason",
    "fills_count",
    "fees_usd",
    "open_positions_count",
)


def build_mm_testnet_live_block(data_root: Path) -> dict[str, Any] | None:
    """Live P&L of the MM's Testnet sub-account (``hl_mm_testnet_live/ledger.json``), or ``None``.

    Only aggregate numbers and per-coin fill stats leave the worker: no addresses, no fill ids.
    """
    doc = _read_json(data_root / "hl_mm_testnet_live" / "ledger.json")
    if not isinstance(doc, dict) or not doc:
        return None
    out: dict[str, Any] = {k: doc.get(k) for k in _TESTNET_LIVE_KEYS}
    coins = dict_or_empty(doc.get("summaries"))
    out["coins"] = {
        str(c): {
            k: row.get(k)
            for k in ("fills_count", "maker_share_pct", "notional_usd", "fees_usd", "closed_pnl_usd", "net_pnl_usd")
        }
        for c, row in coins.items()
        if isinstance(row, dict)
    }
    return out


__all__ = ["build_mm_diagnostics_payload", "build_mm_testnet_live_block"]
