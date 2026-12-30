"""``build_consolidated_risk_exposure``: leverage history, venue / tier concentration, NAV guard audit.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.portfolio.nmr_hedge_desk import append_nmr_hedge_leverage_row
from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.common.num import as_float as _f
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, strategy_ids_by_engine
from hl_quant.analytics._shared import (
    STRATEGY_NAMES,
    _read_json,
    is_dry_run_audit_rec,
)
from hl_quant.analytics.performance import (
    _clean_zero,
)
from hl_quant.analytics.lookthrough import (
    TIER_CASH,
    _SLEEVE_TIER_LABEL,
    _autopilot_look_through_tiers,
    _autopilot_look_through_venues,
    canonical_tier,
    canonical_venue,
    metamodel_position_gross,
)


def _leverage_history_stats(
    ticks_path: Path,
    current_leverage: float,
    *,
    now_ms: int | None = None,
    state_ts_ms: int = 0,
    window_days: float = 30.0,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> tuple[float | None, float | None]:
    """``(avg, max)`` gross leverage over the trailing window from a tick ledger.

    Uses ``gross_leverage`` when the ledger records it (backfilling pre-migration ``NaN`` rows from
    ``gross_notional_usd / equity_usd``), ``gross_hl + gross_cex`` (metamodel), else
    ``gross_notional_usd / equity_usd``.
    Falls back to the current leverage only when no history exists or ``state.json`` is newer than ``ticks.parquet``.
    ``(None, None)`` when the ledger held pairs in the window without recording their size: today's leverage is not
    the history.
    """
    vals: list[float] = []
    max_tick_ms = 0
    df = _read_parquet_cached(ticks_path, parquet_cache)
    if df is not None and not df.empty:
        work_df = df
        if "nav_guard_triggered" in work_df.columns:
            ng = work_df["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
            if (~ng).any():
                work_df = work_df[~ng]
        ts_col = next((c for c in ("ts_ms", "tick_ms", "tick_hour_ms") if c in work_df.columns), None)
        ts = pd.to_numeric(work_df[ts_col], errors="coerce") if (ts_col is not None and not work_df.empty) else None
        if ts is not None and ts.notna().any():
            max_tick_ms = int(ts.max())
            ref_ms = int(now_ms) if now_ms is not None else max_tick_ms
            mask = ts >= ref_ms - int(window_days * 86_400_000)
            if "gross_leverage" in work_df.columns:
                lev = pd.to_numeric(work_df.loc[mask, "gross_leverage"], errors="coerce")
                if {"gross_notional_usd", "equity_usd"} <= set(work_df.columns) and lev.isna().any():
                    ntl = pd.to_numeric(work_df.loc[mask, "gross_notional_usd"], errors="coerce")
                    eq = pd.to_numeric(work_df.loc[mask, "equity_usd"], errors="coerce")
                    lev = lev.fillna(ntl / eq.where(eq > 0))
            elif {"gross_hl", "gross_cex"} <= set(work_df.columns):  # metamodel paper_tracker ledger
                lev = pd.to_numeric(work_df.loc[mask, "gross_hl"], errors="coerce") + pd.to_numeric(
                    work_df.loc[mask, "gross_cex"], errors="coerce"
                )
            elif {"gross_notional_usd", "equity_usd"} <= set(work_df.columns):
                ntl = pd.to_numeric(work_df.loc[mask, "gross_notional_usd"], errors="coerce")
                eq = pd.to_numeric(work_df.loc[mask, "equity_usd"], errors="coerce")
                lev = ntl / eq.where(eq > 0)
            else:
                lev = pd.Series(float("nan"), index=work_df.index[mask])
            if "open_pairs" in work_df.columns:
                flat = pd.to_numeric(work_df.loc[mask, "open_pairs"], errors="coerce") == 0
                lev = lev.mask(lev.isna() & flat, 0.0)
                if lev.isna().any():
                    return None, None
            vals = [float(x) for x in lev.dropna().tolist() if math.isfinite(float(x))]
    if not vals or (state_ts_ms > max_tick_ms > 0):
        vals.append(float(current_leverage))
    return round(sum(vals) / len(vals), 3), round(max(vals), 3)


def _cross_dex_pair_gross(pos: dict[str, Any]) -> float:
    hl_n = _f(pos.get("hl_notional_usd"))
    oth_n = _f(pos.get("other_notional_usd"))
    if (
        pos.get("hl_notional_usd") is not None
        and pos.get("other_notional_usd") is not None
        and hl_n > 0.0
        and oth_n > 0.0
    ):
        return hl_n + oth_n
    return 2.0 * _f(pos.get("leg_notional_usd"))


def _hip3_pair_gross(pos: dict[str, Any]) -> float:
    s_n = _f(pos.get("short_notional_usd"))
    l_n = _f(pos.get("long_notional_usd"))
    if (
        pos.get("short_notional_usd") is not None
        and pos.get("long_notional_usd") is not None
        and s_n > 0.0
        and l_n > 0.0
    ):
        return s_n + l_n
    return 2.0 * _f(pos.get("leg_notional_usd"))


def _cross_dex_hl_sign(pos: dict[str, Any]) -> float:
    raw = pos.get("hl_sign")
    if raw is not None:
        s = _f(raw)
        if s != 0.0:
            return 1.0 if s > 0 else -1.0
    direction = str(pos.get("direction") or "").lower()
    if "short hl" in direction:
        return -1.0
    return 1.0


def build_consolidated_risk_exposure(
    data_root: Path,
    *,
    now_ms: int | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Build Neutral-style consolidated Live Risk & Exposure telemetry across all active desk engines."""
    ap = _read_json(portfolio_store(data_root).state)
    sp = _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    cd = _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    h3 = _read_json(data_root / "hl_hip3_paper" / "state.json")
    mm = _read_json(data_root / "hl_metamodel" / "state.json")
    has_ap_alloc = bool(ap and ap.get("sleeve_allocations_usd"))

    def _state_ts(s: dict[str, Any] | None) -> int:
        if not isinstance(s, dict):
            return 0
        return int(_f(s.get("last_tick_ms") or s.get("last_tick_hour_ms") or s.get("last_hour_ms") or s.get("ts_ms")))

    desk_state_ms = max((_state_ts(s) for s in (ap, sp, cd, h3, mm)), default=0)
    eff_now_ms: int | None = now_ms if now_ms is not None else (desk_state_ms if desk_state_ms > 0 else int(time.time() * 1000))

    venue_usd: dict[str, float] = {}
    tier_usd: dict[str, float] = {}
    leverage_rows: list[dict[str, Any]] = []
    total_nav_guard_triggers = 0

    ap_has_venues = False
    ap_has_tiers = False
    if ap:
        rt = ap.get("risk_telemetry") or {}
        total_nav_guard_triggers += int(ap.get("nav_guard_triggers", 0) or 0)
        leverage_rows.append(
            {
                "id": "autopilot",
                "strategy": STRATEGY_NAMES["autopilot"],
                "current_leverage": _f(rt.get("gross_leverage")),
                "leverage_30d_avg": _f(rt.get("leverage_30d_avg")),
                "leverage_30d_max": _f(rt.get("leverage_30d_max")),
                "net_exposure_pct": _f(rt.get("net_directional_exposure_pct")),
                "nav_guard_triggers": int(ap.get("nav_guard_triggers", 0) or 0),
            }
        )
        if not has_ap_alloc:
            for v, amt in (rt.get("venue_breakdown_usd") or {}).items():
                vkey = canonical_venue(str(v))
                venue_usd[vkey] = round(venue_usd.get(vkey, 0.0) + _f(amt), 2)
                if _f(amt) > 0:
                    ap_has_venues = True
            for t, amt in (rt.get("asset_tier_breakdown_usd") or {}).items():
                tkey = canonical_tier(str(t))
                tier_usd[tkey] = round(tier_usd.get(tkey, 0.0) + _f(amt), 2)
                if _f(amt) > 0:
                    ap_has_tiers = True

    include_sleeve_venues = (not has_ap_alloc) and (not ap_has_venues)
    include_sleeve_tiers = (not has_ap_alloc) and (not ap_has_tiers)
    if sp:
        rt = sp.get("risk_telemetry") or {}
        total_nav_guard_triggers += int(sp.get("nav_guard_triggers", 0) or 0)
        leverage_rows.append(
            {
                "id": "spot_perp",
                "strategy": STRATEGY_NAMES["spot_perp"],
                "current_leverage": _f(rt.get("gross_leverage")),
                "leverage_30d_avg": _f(rt.get("leverage_30d_avg")),
                "leverage_30d_max": _f(rt.get("leverage_30d_max")),
                "net_exposure_pct": _f(rt.get("net_delta_pct")),
                "nav_guard_triggers": int(sp.get("nav_guard_triggers", 0) or 0),
            }
        )
        if include_sleeve_tiers:
            for t, amt in (rt.get("asset_tier_breakdown_usd") or {}).items():
                key = canonical_tier(str(t))
                tier_usd[key] = round(tier_usd.get(key, 0.0) + _f(amt), 2)
        if include_sleeve_venues:
            for v, amt in (rt.get("venue_breakdown_usd") or {}).items():
                vkey = canonical_venue(str(v))
                venue_usd[vkey] = round(venue_usd.get(vkey, 0.0) + _f(amt), 2)

    if cd:
        cd_nav_guards = int(cd.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += cd_nav_guards
        cd_pos = cd.get("positions") or {}
        cd_eq = max(_f(cd.get("equity_usd"), 50_000.0), 1.0)
        cd_gross = sum(_cross_dex_pair_gross(p) for p in cd_pos.values() if isinstance(p, dict))
        lev = round(cd_gross / cd_eq, 3)
        cd_avg, cd_max = _leverage_history_stats(
            data_root / "hl_cross_dex_paper" / "ticks.parquet",
            lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(cd),
            parquet_cache=parquet_cache,
        )
        cd_net_usd = sum(
            _cross_dex_hl_sign(p) * _f(p.get("hl_notional_usd"))
            - _cross_dex_hl_sign(p) * _f(p.get("other_notional_usd"))
            for p in cd_pos.values()
            if isinstance(p, dict)
            and p.get("hl_notional_usd") is not None
            and p.get("other_notional_usd") is not None
        )
        cd_net_pct = _clean_zero(round(cd_net_usd / cd_eq * 100.0, 3))
        leverage_rows.append(
            {
                "id": "cross_dex",
                "strategy": STRATEGY_NAMES["cross_dex"],
                "current_leverage": lev,
                "leverage_30d_avg": cd_avg,
                "leverage_30d_max": cd_max,
                "net_exposure_pct": cd_net_pct,
                "nav_guard_triggers": cd_nav_guards,
            }
        )
        if include_sleeve_venues or include_sleeve_tiers:
            locked_cd = sum(
                _f(p.get("margin_locked_usd"))
                if p.get("margin_locked_usd") is not None
                else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
                for p in cd_pos.values()
                if isinstance(p, dict)
            )
            cd_deployed = min(cd_eq, max(0.0, locked_cd))
            if cd_deployed > 0:
                if include_sleeve_venues:
                    venue_usd["HL x Lighter/Extended"] = round(venue_usd.get("HL x Lighter/Extended", 0.0) + cd_deployed, 2)
                if include_sleeve_tiers:
                    lbl = _SLEEVE_TIER_LABEL["cross_dex_paper"]
                    tier_usd[lbl] = round(tier_usd.get(lbl, 0.0) + cd_deployed, 2)
            cd_cash = max(0.0, cd_eq - cd_deployed)
            if cd_cash > 0:
                if include_sleeve_venues:
                    venue_usd[TIER_CASH] = round(venue_usd.get(TIER_CASH, 0.0) + cd_cash, 2)
                if include_sleeve_tiers:
                    tier_usd[TIER_CASH] = round(tier_usd.get(TIER_CASH, 0.0) + cd_cash, 2)

    if h3:
        h3_nav_guards = int(h3.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += h3_nav_guards
        h3_pos = h3.get("positions") or {}
        h3_eq = max(_f(h3.get("equity_usd"), 50_000.0), 1.0)
        h3_gross = sum(_hip3_pair_gross(p) for p in h3_pos.values() if isinstance(p, dict))
        lev = round(h3_gross / h3_eq, 3)
        h3_avg, h3_max = _leverage_history_stats(
            data_root / "hl_hip3_paper" / "ticks.parquet",
            lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(h3),
            parquet_cache=parquet_cache,
        )
        h3_net_usd = sum(
            _f(p.get("long_notional_usd")) - _f(p.get("short_notional_usd"))
            for p in h3_pos.values()
            if isinstance(p, dict)
            and (p.get("long_notional_usd") is not None or p.get("short_notional_usd") is not None)
        )
        h3_net_pct = _clean_zero(round(h3_net_usd / h3_eq * 100.0, 3))
        leverage_rows.append(
            {
                "id": "hip3_paper",
                "strategy": STRATEGY_NAMES["hip3_paper"],
                "current_leverage": lev,
                "leverage_30d_avg": h3_avg,
                "leverage_30d_max": h3_max,
                "net_exposure_pct": h3_net_pct,
                "nav_guard_triggers": h3_nav_guards,
            }
        )
        eq_deployed = min(h3_eq, max(0.0, sum(_f(p.get("margin_locked_usd")) for p in h3_pos.values() if isinstance(p, dict))))
        if include_sleeve_venues or include_sleeve_tiers:
            if eq_deployed > 0:
                if include_sleeve_tiers:
                    tier_usd["US Equities / HIP-3 Builders"] = round(tier_usd.get("US Equities / HIP-3 Builders", 0.0) + eq_deployed, 2)
                if include_sleeve_venues:
                    venue_usd["HIP-3 Builders"] = round(venue_usd.get("HIP-3 Builders", 0.0) + eq_deployed, 2)
            h3_cash = max(0.0, h3_eq - eq_deployed)
            if h3_cash > 0:
                if include_sleeve_tiers:
                    tier_usd[TIER_CASH] = round(tier_usd.get(TIER_CASH, 0.0) + h3_cash, 2)
                if include_sleeve_venues:
                    venue_usd[TIER_CASH] = round(venue_usd.get(TIER_CASH, 0.0) + h3_cash, 2)

    if mm:
        mm_nav_guards = int(mm.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += mm_nav_guards
        mm_pos = mm.get("positions") or {}
        mm_eq = max(_f(mm.get("equity_usd"), 100_000.0), 1.0)
        mm_lev = round(sum(metamodel_position_gross(p) for p in mm_pos.values() if isinstance(p, dict)), 3)
        mm_net = sum(_f(p.get("hl_weight")) + _f(p.get("cex_weight")) for p in mm_pos.values() if isinstance(p, dict))
        mm_avg, mm_max = _leverage_history_stats(
            data_root / "hl_metamodel" / "ticks.parquet",
            mm_lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(mm),
            parquet_cache=parquet_cache,
        )
        leverage_rows.append(
            {
                "id": "metamodel",
                "strategy": STRATEGY_NAMES["metamodel"],
                "current_leverage": mm_lev,
                "leverage_30d_avg": mm_avg,
                "leverage_30d_max": mm_max,
                "net_exposure_pct": round(mm_net * 100.0, 3),
                "nav_guard_triggers": mm_nav_guards,
            }
        )
        if include_sleeve_venues or include_sleeve_tiers:
            mm_deployed = mm_eq * min(1.0, max(0.0, mm_lev / 2.0))
            if mm_deployed > 0:
                if include_sleeve_venues:
                    venue_usd["HL x CEX"] = round(venue_usd.get("HL x CEX", 0.0) + mm_deployed, 2)
                if include_sleeve_tiers:
                    lbl = _SLEEVE_TIER_LABEL["metamodel_paper"]
                    tier_usd[lbl] = round(tier_usd.get(lbl, 0.0) + mm_deployed, 2)
            mm_cash = max(0.0, mm_eq - mm_deployed)
            if mm_cash > 0:
                if include_sleeve_venues:
                    venue_usd[TIER_CASH] = round(venue_usd.get(TIER_CASH, 0.0) + mm_cash, 2)
                if include_sleeve_tiers:
                    tier_usd[TIER_CASH] = round(tier_usd.get(TIER_CASH, 0.0) + mm_cash, 2)

    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    tn_attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    if tn_risk or tn_attr:
        tn_lev = _f((tn_risk or {}).get("gross_leverage"))
        if tn_lev <= 0.0 and tn_attr:
            tn_eq_a = max(_f(tn_attr.get("equity_usd")), 1.0)
            tn_ntl_a = sum(abs(_f(c.get("position_usd"))) for c in (tn_attr.get("per_coin") or []) if isinstance(c, dict))
            tn_lev = round(tn_ntl_a / tn_eq_a, 3)
        else:
            tn_lev = round(tn_lev, 3)
        tn_hist_levs: list[float] = []
        tn_audit_path = data_root / "hl_testnet_audit.jsonl"
        if tn_audit_path.is_file():
            cutoff_30d = (eff_now_ms or int(time.time() * 1000)) - 30 * 86_400_000
            try:
                for line in tn_audit_path.read_text(encoding="utf-8").splitlines():
                    s_ln = line.strip()
                    if not s_ln:
                        continue
                    try:
                        rec = json.loads(s_ln)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                        continue
                    ts_r = int(_f(rec.get("ts_ms")))
                    eq_r = _f(rec.get("equity_usd"))
                    ntl_r = _f(rec.get("total_notional_usd")) + _f(rec.get("orphan_notional_usd"))
                    if ts_r >= cutoff_30d and eq_r > 0.0 and ntl_r >= 0.0:
                        tn_hist_levs.append(ntl_r / eq_r)
            except OSError:
                pass
        tn_hist_levs.append(tn_lev)
        tn_lev_avg = round(sum(tn_hist_levs) / len(tn_hist_levs), 3)
        tn_lev_max = round(max(tn_hist_levs), 3)
        tn_net_pct = 0.0
        if tn_risk and _f(tn_risk.get("equity_usd")) > 0:
            tn_signed_usd = sum(
                _f(c.get("notional_usd")) for c in (tn_risk.get("per_coin") or []) if isinstance(c, dict)
            )
            tn_net_pct = _clean_zero(round(tn_signed_usd / _f(tn_risk["equity_usd"]) * 100.0, 3))
        leverage_rows.append(
            {
                "id": "testnet_alo_live",
                "strategy": STRATEGY_NAMES["testnet_alo_live"],
                "current_leverage": tn_lev,
                "leverage_30d_avg": tn_lev_avg,
                "leverage_30d_max": tn_lev_max,
                "net_exposure_pct": tn_net_pct,
                "nav_guard_triggers": 0,
            }
        )

    cxd = _read_json(data_root / "hl_cex_dex_paper" / "state.json")
    if cxd:
        cxd_nav_guards = int(cxd.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += cxd_nav_guards
        cxd_pos = cxd.get("positions") or {}
        cxd_eq = max(_f(cxd.get("equity_usd"), 100_000.0), 1.0)
        cxd_gross = sum(
            _f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))
            + _f(p.get("cex_notional_usd"), _f(p.get("leg_notional_usd")))
            for p in cxd_pos.values()
            if isinstance(p, dict)
        )
        cxd_lev = round(cxd_gross / cxd_eq, 3)
        cxd_avg, cxd_max = _leverage_history_stats(
            data_root / "hl_cex_dex_paper" / "ticks.parquet",
            cxd_lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(cxd),
            parquet_cache=parquet_cache,
        )
        cxd_net_usd = sum(
            _f(p.get("hl_sign"), -1.0)
            * (
                _f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))
                - _f(p.get("cex_notional_usd"), _f(p.get("leg_notional_usd")))
            )
            for p in cxd_pos.values()
            if isinstance(p, dict)
        )
        leverage_rows.append(
            {
                "id": "cex_dex_paper",
                "strategy": STRATEGY_NAMES["cex_dex_paper"],
                "current_leverage": cxd_lev,
                "leverage_30d_avg": cxd_avg,
                "leverage_30d_max": cxd_max,
                "net_exposure_pct": _clean_zero(round(cxd_net_usd / cxd_eq * 100.0, 3)),
                "nav_guard_triggers": cxd_nav_guards,
            }
        )

    sa = _read_json(data_root / "hl_stat_arb_paper" / "state.json")
    if sa:
        sa_nav_guards = int(sa.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += sa_nav_guards
        sa_pos = sa.get("positions") or {}
        sa_eq = max(_f(sa.get("equity_usd"), 100_000.0), 1.0)
        sa_gross = sum(
            abs(_f(p.get("notional_a_usd"))) + abs(_f(p.get("notional_b_usd")))
            for p in sa_pos.values()
            if isinstance(p, dict)
        )
        sa_lev = round(sa_gross / sa_eq, 3)
        sa_avg, sa_max = _leverage_history_stats(
            data_root / "hl_stat_arb_paper" / "ticks.parquet",
            sa_lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(sa),
            parquet_cache=parquet_cache,
        )
        sa_net_usd = sum(
            _f(p.get("sign_a"), 1.0) * (abs(_f(p.get("notional_a_usd"))) - abs(_f(p.get("notional_b_usd"))))
            for p in sa_pos.values()
            if isinstance(p, dict)
        )
        leverage_rows.append(
            {
                "id": "stat_arb_paper",
                "strategy": STRATEGY_NAMES["stat_arb_paper"],
                "current_leverage": sa_lev,
                "leverage_30d_avg": sa_avg,
                "leverage_30d_max": sa_max,
                "net_exposure_pct": _clean_zero(round(sa_net_usd / sa_eq * 100.0, 3)),
                "nav_guard_triggers": sa_nav_guards,
            }
        )

    for xs_sid, xs_folder in (
        ("xsec_alpha_paper", "hl_xsec_alpha_paper"),
        ("xs_funding_shock_paper", "hl_xs_funding_shock_paper"),
        ("xs_session_vol_paper", "hl_xs_session_vol_paper"),
        ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper"),
        ("xs_funding_vr_paper", "hl_xs_funding_vr_paper"),
        ("listing_short_paper", "hl_listing_short_paper"),
        ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper"),
    ):
        xs_st = _read_json(data_root / xs_folder / "state.json")
        if xs_st:
            xs_nav_guards = int(xs_st.get("nav_guard_triggers", 0) or 0)
            total_nav_guard_triggers += xs_nav_guards
            xs_eq = max(_f(xs_st.get("equity_usd"), 50_000.0), 1.0)
            xs_pos = dict_or_empty(xs_st.get("positions"))
            xs_gross = _f(
                xs_st.get("gross_notional_usd"),
                sum(abs(_f(p.get("notional_usd"))) for p in xs_pos.values() if isinstance(p, dict)),
            )
            xs_lev = round(xs_gross / xs_eq, 3)
            xs_avg, xs_max = _leverage_history_stats(
                data_root / xs_folder / "ticks.parquet",
                xs_lev,
                now_ms=eff_now_ms,
                state_ts_ms=_state_ts(xs_st),
                parquet_cache=parquet_cache,
            )
            if xs_sid == "listing_short_paper":
                pos_net_fallback = sum(
                    _f(p.get("btc_size")) * (_f(p.get("last_btc_px")) or _f(p.get("btc_entry_px")))
                    - _f(p.get("size")) * (_f(p.get("last_mark_px")) or _f(p.get("entry_px")))
                    for p in xs_pos.values()
                    if isinstance(p, dict)
                )
            else:
                pos_net_fallback = sum(_f(p.get("signed_notional_usd")) for p in xs_pos.values() if isinstance(p, dict))
            xs_net_usd = _f(xs_st.get("net_dollar_exposure_usd"), pos_net_fallback)
            xs_net_pct = (
                _f(xs_st.get("net_delta_pct"))
                if xs_st.get("net_delta_pct") is not None
                else (xs_net_usd / xs_eq * 100.0)
            )
            leverage_rows.append(
                {
                    "id": xs_sid,
                    "strategy": STRATEGY_NAMES[xs_sid],
                    "current_leverage": xs_lev,
                    "leverage_30d_avg": xs_avg,
                    "leverage_30d_max": xs_max,
                    "net_exposure_pct": _clean_zero(round(xs_net_pct, 3)),
                    "nav_guard_triggers": xs_nav_guards,
                }
            )

    append_nmr_hedge_leverage_row(data_root, leverage_rows, STRATEGY_NAMES["nmr_hedge_paper"])
    # Asset-tier concentration must describe the SAME portfolio as venue concentration. When the
    # Autopilot master vault exists, both are derived from its sleeve allocations (look-through into
    # each sleeve's own deployed vs idle cash mix, scaled to the USD the Autopilot allocates to it).
    if ap and ap.get("sleeve_allocations_usd"):
        boros_st = _read_json(data_root / "hl_boros_paper" / "state.json")
        micro_alpha_st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
        xsec_alpha_st = _read_json(data_root / "hl_xsec_alpha_paper" / "state.json")
        xs_funding_shock_st = _read_json(data_root / "hl_xs_funding_shock_paper" / "state.json")
        xs_session_vol_st = _read_json(data_root / "hl_xs_session_vol_paper" / "state.json")
        xs_clv_pressure_st = _read_json(data_root / "hl_xs_clv_pressure_paper" / "state.json")
        xs_funding_vr_st = _read_json(data_root / "hl_xs_funding_vr_paper" / "state.json")
        other_books = {
            sid: _read_json(data_root / str(STRATEGY_REGISTRY.get(sid).state_file))
            for sid in strategy_ids_by_engine("xsec", "listing")
        }
        tier_usd = _autopilot_look_through_tiers(
            ap,
            sp,
            h3,
            cd,
            mm,
            sa=sa,
            cxd=cxd,
            boros=boros_st,
            micro_alpha=micro_alpha_st,
            xsec_alpha=xsec_alpha_st,
            xs_funding_shock=xs_funding_shock_st,
            xs_session_vol=xs_session_vol_st,
            xs_clv_pressure=xs_clv_pressure_st,
            xs_funding_vr=xs_funding_vr_st,
            books=other_books,
        )
        venue_usd = _autopilot_look_through_venues(
            ap,
            sp,
            h3,
            cd,
            mm,
            cxd=cxd,
            sa=sa,
            boros=boros_st,
            micro_alpha=micro_alpha_st,
            xsec_alpha=xsec_alpha_st,
            xs_funding_shock=xs_funding_shock_st,
            xs_session_vol=xs_session_vol_st,
            xs_clv_pressure=xs_clv_pressure_st,
            xs_funding_vr=xs_funding_vr_st,
            books=other_books,
        )

    def _to_pct_rows(raw_map: dict[str, float]) -> list[dict[str, Any]]:
        tot = sum(v for v in raw_map.values() if v > 0)
        if tot <= 0:
            return []
        rows = [
            {"label": k, "usd": round(v, 2), "share_pct": round(v / tot * 100.0, 2)}
            for k, v in raw_map.items()
            if v > 0
        ]
        rows.sort(key=lambda r: -r["usd"])
        return rows

    return {
        "leverage_by_strategy": leverage_rows,
        "venue_concentration": _to_pct_rows(venue_usd),
        "asset_tier_concentration": _to_pct_rows(tier_usd),
        "total_nav_guard_triggers": total_nav_guard_triggers,
    }
