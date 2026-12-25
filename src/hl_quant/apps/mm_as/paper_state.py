"""Persistence of the MM paper state, session throttles, adverse-markout pauses and price-discontinuity rules."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

from hl_quant.alpha.mm.quoting import ASParams
from hl_quant.common.io import dict_or_empty
from hl_quant.domain.instruments import is_hip3_us_equity as _is_hip3_us_equity_ticker
from hl_quant.hl_lob_tkan import (
    RollingAlphaDecayMonitor,
    TemporalKANSplineForecaster,
    save_alpha_decay_monitors_atomic,
    save_tkan_models_atomic,
)


def _flush_mm_paper_state_atomic(
    out_dir: Path,
    *,
    payload: dict[str, Any],
    tick_ms: int,
    obs_utc: str,
    equity_usd: float,
    tick_pnl_total: float,
    monitors_to_save: Mapping[str, RollingAlphaDecayMonitor | dict[str, Any]] | None = None,
    models_to_save: Mapping[str, TemporalKANSplineForecaster | dict[str, Any]] | None = None,
    warmup_map: dict[str, list[tuple[float, float]]] | None = None,
    write_parquet: bool = True,
    tick_rows: list[dict[str, Any]] | None = None,
    max_tick_rows: int | None = None,
) -> None:
    """Atomically persist MM paper ``summary.json``, bounded ``ticks.parquet``, T-KAN weights, and IC monitors.

    ``tick_rows`` is emptied once the rows are in the file: a caller that keeps it after an error retries the rest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    ticks_path = out_dir / "ticks.parquet"
    suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"

    tmp_s = summary_path.with_name(f".{summary_path.name}{suffix}")
    try:
        tmp_s.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_s.replace(summary_path)
    finally:
        if tmp_s.exists():
            tmp_s.unlink(missing_ok=True)

    if write_parquet:
        p_sha = str(payload.get("build_sha") or "").strip()
        p_cfg = str(payload.get("config_hash") or "").strip()
        p_summaries = dict_or_empty(payload.get("summaries"))
        p_tot_fees = round(
            sum(abs(float(s.get("cum_maker_fees_usd") or 0.0)) for s in p_summaries.values() if isinstance(s, dict)),
            4,
        )
        p_tot_fills = sum(
            max(0, int(float(s.get("fills_count") or 0))) for s in p_summaries.values() if isinstance(s, dict)
        )
        rows_payload = (
            [dict(r) for r in tick_rows]
            if tick_rows
            else [
                {
                    "tick_ms": int(tick_ms),
                    "observed_at_utc": obs_utc,
                    "equity_usd": float(equity_usd),
                    "tick_pnl_usd": round(float(tick_pnl_total), 4),
                    "cum_maker_fees_usd": p_tot_fees,
                    "fills_count": p_tot_fills,
                }
            ]
        )
        if p_sha or p_cfg:
            for r_item in rows_payload:
                if p_sha and not r_item.get("build_sha"):
                    r_item["build_sha"] = p_sha
                if p_cfg and not r_item.get("config_hash"):
                    r_item["config_hash"] = p_cfg
        new_row = pd.DataFrame(rows_payload)
        if ticks_path.is_file():
            comb = pd.concat([pd.read_parquet(ticks_path), new_row], ignore_index=True)
        else:
            comb = new_row
        cap_rows = max(0, int(max_tick_rows)) if max_tick_rows is not None else 0
        if cap_rows > 0 and len(comb) > cap_rows:
            # Preserve multi-day analytics history (14+ days needed for Sharpe/MaxDD) by keeping
            # 1 hourly anchor row per older UTC hour (up to half of cap_rows) alongside the newest tail.
            if "tick_ms" in comb.columns and cap_rows >= 4:
                hour_col = pd.to_numeric(comb["tick_ms"], errors="coerce").fillna(0).astype("int64") // 3_600_000
                tail_n = max(1, cap_rows // 2)
                head_df = comb.iloc[:-tail_n]
                tail_hours = set(hour_col.iloc[-tail_n:].tolist())
                head_hours = hour_col.iloc[:-tail_n]
                older_mask = ~head_hours.isin(tail_hours)
                if older_mask.any():
                    older_df = head_df.loc[older_mask].copy()
                    older_df["_h"] = head_hours.loc[older_mask].values
                    anchors = older_df.groupby("_h", sort=True, as_index=False).last().drop(columns=["_h"])
                    max_anchors = cap_rows - tail_n
                    if len(anchors) > max_anchors:
                        anchors = anchors.iloc[-max_anchors:]
                    rem_tail_n = cap_rows - len(anchors)
                    comb = pd.concat([anchors, comb.iloc[-rem_tail_n:]], ignore_index=True)
                else:
                    comb = comb.iloc[-cap_rows:].reset_index(drop=True)
            else:
                comb = comb.iloc[-cap_rows:].reset_index(drop=True)
        tmp_t = ticks_path.with_name(f".{ticks_path.name}{suffix}.parquet")
        try:
            comb.to_parquet(tmp_t, index=False)
            tmp_t.replace(ticks_path)
            if tick_rows:
                tick_rows.clear()
        finally:
            if tmp_t.exists():
                tmp_t.unlink(missing_ok=True)

    if monitors_to_save:
        save_alpha_decay_monitors_atomic(out_dir / "tkan_monitor_state.json", monitors_to_save)
    if models_to_save:
        save_tkan_models_atomic(out_dir / "tkan_models.json", models_to_save, warmup_pairs_by_coin=warmup_map)


try:
    _US_EASTERN_TZ: ZoneInfo | None = ZoneInfo("America/New_York")
except Exception:
    _US_EASTERN_TZ = None


_ADVERSE_RECOVERY_PROBE_FILLS = 2


def _is_us_equity_open_window(ts_ms: int) -> bool:
    """Return True during the weekday US equity cash-open adverse-selection window (09:30..10:30 America/New_York)."""
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if _US_EASTERN_TZ is not None:
        dt_ny = dt_utc.astimezone(_US_EASTERN_TZ)
        if dt_ny.weekday() >= 5:
            return False
        mod_min = dt_ny.hour * 60 + dt_ny.minute
        return 570 <= mod_min < 630
    if dt_utc.weekday() >= 5:
        return False
    mod_min = dt_utc.hour * 60 + dt_utc.minute
    return 810 <= mod_min < 930


def _is_weekend_window(ts_ms: int) -> bool:
    """Return True when ``ts_ms`` falls on Saturday/Sunday in America/New_York (or UTC fallback)."""
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    dt_ny = dt_utc.astimezone(_US_EASTERN_TZ) if _US_EASTERN_TZ is not None else dt_utc
    return dt_ny.weekday() >= 5


def _is_asia_window(ts_ms: int) -> bool:
    """Return True during Asia session (00:00-08:00 UTC) on non-weekend days."""
    if _is_weekend_window(ts_ms):
        return False
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return 0 <= dt_utc.hour < 8


def _resolve_session_vol_throttle(
    ts_ms: int,
    sigma_tau_bps: float,
    params: ASParams,
    *,
    baseline_sigma_tau_bps: float | None = None,
    coin: str | None = None,
) -> tuple[float, str | None]:
    """Return ``(toxicity_mult, pause_reason)`` for UTC session and scale-invariant volatility regime."""
    is_us_open = _is_us_equity_open_window(ts_ms)
    is_weekend = _is_weekend_window(ts_ms)
    is_asia = _is_asia_window(ts_ms)
    rel_mult = float(params.high_vol_relative_mult)
    rel_base = (
        float(baseline_sigma_tau_bps)
        if (
            baseline_sigma_tau_bps is not None
            and math.isfinite(float(baseline_sigma_tau_bps))
            and float(baseline_sigma_tau_bps) > 0.0
        )
        else None
    )
    rel_high_triggered = bool(rel_mult > 0.0 and rel_base is not None and (sigma_tau_bps / rel_base) >= rel_mult)
    rel_norm_triggered = bool(
        rel_mult > 0.0 and rel_base is not None and (sigma_tau_bps / rel_base) >= max(1.35, 0.6 * rel_mult)
    )
    if sigma_tau_bps >= 20.0 or rel_high_triggered:
        vol_regime = "high_vol"
    elif sigma_tau_bps >= 8.0 or rel_norm_triggered:
        vol_regime = "normal_vol"
    else:
        vol_regime = "low_vol"
    mult = 1.0
    if is_us_open:
        if params.pause_on_us_open or (
            params.pause_on_us_open_equities and coin is not None and _is_hip3_us_equity_ticker(coin)
        ):
            return 1.0, "us_open_session_pause"
        if params.us_open_toxicity_mult > 1.0:
            mult *= float(params.us_open_toxicity_mult)
    elif is_weekend:
        if params.pause_on_weekend:
            return 1.0, "weekend_negative_ev_pause"
        if params.pause_on_weekend_equities and coin is not None:
            coin_s = str(coin).strip()
            base_u = coin_s.split(":", 1)[-1].upper()
            is_non_crypto_hip3 = (
                _is_hip3_us_equity_ticker(coin_s)
                or (
                    ":" in coin_s
                    and base_u
                    not in {"BTC", "ETH", "SOL", "HYPE", "XRP", "DOGE", "BNB", "AVAX", "LINK", "SUI", "TAO", "AAVE"}
                )
            )
            if is_non_crypto_hip3:
                return 1.0, "weekend_hip3_session_pause"
        if params.weekend_spread_mult > 1.0:
            mult *= float(params.weekend_spread_mult)
    elif is_asia:
        if params.asia_toxicity_mult > 1.0:
            mult *= float(params.asia_toxicity_mult)
    if vol_regime == "high_vol":
        if params.pause_on_high_vol:
            if rel_high_triggered and rel_base is not None:
                return mult, f"high_vol_regime_pause:{sigma_tau_bps:.2f}bps>={rel_mult:.1f}x*{rel_base:.2f}bps"
            return mult, f"high_vol_regime_pause:{sigma_tau_bps:.1f}bps>=20.0bps"
        if params.high_vol_toxicity_mult > 1.0:
            mult *= float(params.high_vol_toxicity_mult)
    elif vol_regime == "normal_vol":
        if params.pause_on_normal_vol:
            return mult, f"normal_vol_negative_ev_pause:{sigma_tau_bps:.1f}bps>=8.0bps"
        if params.normal_vol_toxicity_mult > 1.0:
            mult *= float(params.normal_vol_toxicity_mult)
    return mult, None


def _is_recoverable_adverse_pause_reason(reason: str | None) -> bool:
    """Return True for adverse-selection pauses eligible for cooldown auto-recovery."""
    r = str(reason or "")
    return r.startswith("adverse_markout_pause") or r == "wide_spread_adverse_pause"


def _resolve_adverse_markout_pause_state(
    *,
    prev_s: dict[str, Any],
    ts_ms: int,
    prev_fills: int,
    prev_mk: float,
    tkan_alpha_ic: float,
    coin_params: ASParams,
) -> tuple[bool, int | None, float, float, float, int | None]:
    """Evaluate adverse-markout pause with optional cooldown auto-recovery and profitable high-IC exemption.

    Returns ``(should_pause, next_pause_since_ms, eff_ewma_mk, recovery_tox_mult, recovery_size_scale, next_recovery_until_fills)``.
    When ``paper_adverse_pause_cooldown_min <= 0`` (default), preserves legacy sticky pause behavior.
    """
    thresh = float(coin_params.paper_adverse_pause_bps)
    cooldown_min = float(coin_params.paper_adverse_pause_cooldown_min)
    raw_recovery_until = int(prev_s.get("adverse_recovery_until_fills") or 0)
    raw_since = int(prev_s.get("adverse_pause_since_ms") or 0)
    was_wide_spread_pause = bool(
        prev_s.get("paused") and str(prev_s.get("halt_reason") or "") == "wide_spread_adverse_pause"
    )
    if thresh >= 0.0 or prev_fills < 6:
        return False, None, prev_mk, 1.0, 1.0, None
    if prev_mk > thresh:
        if cooldown_min > 0.0 and was_wide_spread_pause and prev_mk < -0.25:
            pause_since_ws = raw_since
            if pause_since_ws <= 0:
                prev_obs_ws = int(prev_s.get("observed_at_ms") or 0)
                pause_since_ws = prev_obs_ws if (0 < prev_obs_ws <= ts_ms) else ts_ms
            if max(0.0, (ts_ms - pause_since_ws) / 60_000.0) >= cooldown_min:
                decayed_mk_ws = min(0.0, 0.5 * prev_mk)
                return False, None, decayed_mk_ws, 1.15, 0.50, prev_fills + _ADVERSE_RECOVERY_PROBE_FILLS
            return False, pause_since_ws, prev_mk, 1.0, 1.0, None
        if cooldown_min > 0.0 and raw_recovery_until > 0 and prev_fills < raw_recovery_until:
            return False, None, prev_mk, 1.35, 0.50, raw_recovery_until
        return False, None, prev_mk, 1.0, 1.0, None

    if cooldown_min <= 0.0:
        return True, (raw_since if raw_since > 0 else ts_ms), prev_mk, 1.0, 1.0, None

    # Proven net-profitable symbol with strong positive T-KAN alpha IC: widen defensively instead of hard-pausing.
    if float(prev_s.get("net_pnl_usd") or 0.0) > 0.0 and tkan_alpha_ic >= 0.10:
        return False, None, prev_mk, 1.35, 0.75, None

    pause_since_ms = raw_since
    if pause_since_ms <= 0:
        if prev_s.get("paused") and _is_recoverable_adverse_pause_reason(prev_s.get("halt_reason")):
            prev_obs = int(prev_s.get("observed_at_ms") or 0)
            pause_since_ms = prev_obs if (0 < prev_obs <= ts_ms) else ts_ms
        else:
            pause_since_ms = ts_ms
    elapsed_min = max(0.0, (ts_ms - pause_since_ms) / 60_000.0)
    if elapsed_min >= cooldown_min:
        # Decay stale EWMA markout 50% toward 0 (strictly above pause threshold) and hold reduced-size probe
        # across subsequent ticks until fresh fills evaluate whether normal quoting can safely resume.
        decayed_mk = min(0.0, max(0.5 * prev_mk, thresh + 0.5))
        return False, None, decayed_mk, 1.35, 0.50, prev_fills + _ADVERSE_RECOVERY_PROBE_FILLS
    return True, pause_since_ms, prev_mk, 1.0, 1.0, None


def _reset_legacy_quote_lifetimes_on_build_change(
    summaries: dict[str, dict[str, Any]],
    *,
    prev_build_sha: str,
    cur_build_sha: str,
    had_prev_doc: bool,
) -> bool:
    """Clear stale synthetic ``350.0 ms`` quote-lifetime history when ``build_sha`` changes."""
    if not (had_prev_doc and cur_build_sha and prev_build_sha != cur_build_sha):
        return False
    for row in summaries.values():
        if not isinstance(row, dict):
            continue
        raw_lt = row.get("quote_lifetimes_ms")
        lt_vals = [float(v) for v in raw_lt if isinstance(v, (int, float)) and math.isfinite(float(v))] if isinstance(raw_lt, list) else []
        is_legacy_350 = bool(lt_vals) and all(abs(v - 350.0) <= 1e-6 for v in lt_vals)
        raw_p50 = row.get("quote_lifetime_p50_ms")
        p50_is_350 = isinstance(raw_p50, (int, float)) and math.isfinite(float(raw_p50)) and abs(float(raw_p50) - 350.0) <= 1e-6
        if is_legacy_350 or p50_is_350 or bool(row.get("paused")):
            row["quote_lifetimes_ms"] = []
            row["quote_lifetime_p50_ms"] = 0.0
    return True


PRICE_DISCONTINUITY_REBASE_REASON = "price_discontinuity_rebase"
PRICE_DISCONTINUITY_MAX_RATIO = 1.5


def is_corporate_action_price_jump(
    coin: str,
    prev_mid: float,
    mid: float,
    *,
    max_ratio: float = PRICE_DISCONTINUITY_MAX_RATIO,
) -> bool:
    """True when a builder-dex mark jumped by a split-sized ratio between two observations.

    HIP-3 equity perps (``xyz:``/``io:``...) re-denominate on corporate actions: on 2026-12-08
    ``xyz:SNXX`` went 2.0828 -> 16.5 (a 1:8 reverse split). A split leaves the USD value of an
    inventory unchanged, so marking it at the price ratio books a phantom loss (-$199.6 on a $29
    short). Core HyperCore perps never re-denominate, so the guard only covers builder-dex coins.
    """
    if ":" not in str(coin):
        return False
    try:
        p0 = float(prev_mid)
        p1 = float(mid)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(p0) and math.isfinite(p1)) or p0 <= 0.0 or p1 <= 0.0:
        return False
    ratio = p1 / p0
    return ratio >= max_ratio or ratio <= 1.0 / max_ratio


def _classify_mm_session_bucket(ts_ms: int) -> str:
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    dt_ny = dt_utc.astimezone(_US_EASTERN_TZ) if _US_EASTERN_TZ is not None else dt_utc
    ny_hm = dt_ny.hour * 60 + dt_ny.minute
    utc_hm = dt_utc.hour * 60 + dt_utc.minute
    if dt_ny.weekday() >= 5:
        return "weekend"
    if 9 * 60 + 30 <= ny_hm < 10 * 60 + 30:
        return "us_open"
    if 10 * 60 + 30 <= ny_hm < 16 * 60:
        return "us_regular"
    if 0 <= utc_hm < 8 * 60:
        return "asia"
    return "off_hours"
