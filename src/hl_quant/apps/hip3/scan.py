"""Cross-builder scan: candidate pairs, EWMA/oracle history and local clean streaks."""

from __future__ import annotations

import math
import statistics

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant.alpha.carry.entry_gates import spread_ewma_weight
from hl_quant.apps.carry_entry import record_signed_spread
from hl_quant.apps.hip3.context import Hip3Tick
from hl_quant.apps.hip3.pricing import _effective_hip3_oracle_caps, _is_oracle_median_blocked
from hl_quant.apps.hip3.state import _load_external_clean_streaks
from hl_quant.persistence_clock import update_streak_map


def scan_candidates(tk: Hip3Tick) -> None:
    """3. Scan cross-builder candidates and update the local clean streaks."""
    admission = tk.admission
    cfg = tk.cfg
    closed_this_tick = tk.closed_this_tick
    frontier_summary_path = tk.frontier_summary_path
    live_markets = tk.live_markets
    nav_guard_triggered = tk.nav_guard_triggered
    positions = tk.positions
    reentry_pending = tk.reentry_pending
    state = tk.state
    ts_ms = tk.ts_ms
    # 3. Scan cross-builder candidates (restricted to allowed_dexes if configured) and update local clean streaks
    allowed_dex_set = {str(d).strip().lower() for d in cfg.allowed_dexes if str(d).strip()}
    if allowed_dex_set:
        if cfg.enable_lighter_rwa:
            allowed_dex_set.add("lighter")
        if cfg.enable_variational_rwa:
            allowed_dex_set.add("variational")
    scan_markets = [
        m
        for m in live_markets
        if (cfg.enable_lighter_rwa or (str(getattr(m, "dex", "") or "").strip().lower() != "lighter" and not str(getattr(m, "full_symbol", "") or "").startswith("lighter:")))
        and (cfg.enable_variational_rwa or (str(getattr(m, "dex", "") or "").strip().lower() != "variational" and not str(getattr(m, "full_symbol", "") or "").startswith("variational:")))
        and (not allowed_dex_set or str(getattr(m, "dex", "") or "").strip().lower() in allowed_dex_set)
    ]
    # Every venue pair at any spread: the EWMA and APR history must also see the ticks below the entry
    # APR, and a pair that fails an entry gate must not hide another pair of the same base symbol.
    pairs = hip3.scan_hip3_cross_builder_arb(
        scan_markets,
        min_leg_vol_usd=cfg.min_leg_vol_usd,
        min_spread_apr_pct=0.0,
        book_fetcher=None,  # L2 books fetched below only for streak-qualified candidates
        all_pairs=True,
    )
    tk.opps = [o for o in pairs if o.spread_apr_pct >= cfg.entry_apr_pct]
    if cfg.crowded_short_convexity_bonus_apr_pct > 0.0 and tk.opps:
        # Prioritize liquid HIP-3 equities/indices where the long leg collects deeply negative
        # crowded-short funding (positive carry + short-squeeze convexity).
        tk.opps = sorted(
            tk.opps,
            key=lambda o: -(
                o.spread_apr_pct
                + (
                    cfg.crowded_short_convexity_bonus_apr_pct
                    if (
                        o.base_symbol.upper() not in hip3.CRYPTO_24X7_BASES
                        and o.long_apr_pct <= cfg.crowded_short_funding_apr_threshold
                    )
                    else 0.0
                )
            ),
        )
    ewma_apr_by_key: dict[str, float] = dict(state.get("ewma_apr_by_key") or {})
    tk.ewma_apr_by_key = ewma_apr_by_key
    ora_hist_by_key: dict[str, list[float]] = {
        str(k): [float(x) for x in (v or [])]
        for k, v in (state.get("oracle_div_history_by_key") or {}).items()
    }
    med_ora_by_key: dict[str, float] = dict(state.get("median_oracle_div_bps_by_key") or {})
    tk.med_ora_by_key = med_ora_by_key
    apr_hist_by_key: dict[str, list[list[float]]] = {
        str(k): [[float(pt_row[0]), float(pt_row[1])] for pt_row in (v or []) if isinstance(pt_row, (list, tuple)) and len(pt_row) >= 2]
        for k, v in (state.get("apr_history_by_key") or {}).items()
    }
    tk.apr_hist_by_key = apr_hist_by_key
    clean_keys: list[str] = []
    ewma_weight = spread_ewma_weight(cfg.ewma_alpha, prev_ms=tk.prev_ms, now_ms=ts_ms)
    ora_win = max(1, int(cfg.oracle_div_history_window))
    apr_win = max(6, int(cfg.apr_history_window))
    min_hist_spacing_ms = int(max(0.0, float(cfg.min_streak_spacing_hours)) * 3_600_000)
    seen_ora_keys: set[str] = set()
    for opp in pairs:
        if not (math.isfinite(opp.spread_apr_pct) and math.isfinite(opp.oracle_divergence_bps)):
            continue
        k_opp = f"{opp.base_symbol}:{opp.short_symbol}->{opp.long_symbol}"
        seen_ora_keys.add(k_opp)
        if not (nav_guard_triggered or tk.exit_only):
            record_signed_spread(
                ewma_apr_by_key,
                apr_hist_by_key,
                key=k_opp,
                opposite_key=f"{opp.base_symbol}:{opp.long_symbol}->{opp.short_symbol}",
                apr_pct=float(opp.spread_apr_pct),
                ewma_weight=ewma_weight,
                now_ms=ts_ms,
                min_spacing_ms=min_hist_spacing_ms,
                window=apr_win,
            )
        if not nav_guard_triggered:
            o_hist = ora_hist_by_key.setdefault(k_opp, [])
            o_hist.append(round(float(opp.oracle_divergence_bps), 4))
            if len(o_hist) > ora_win:
                del o_hist[:-ora_win]
            med_ora = float(statistics.median(o_hist))
            med_ora_by_key[k_opp] = round(med_ora, 3)
        else:
            med_ora = float(med_ora_by_key.get(k_opp, opp.oracle_divergence_bps))
        ewma_v = float(ewma_apr_by_key.get(k_opp, opp.spread_apr_pct))
        eff_gate_apr = ewma_v if cfg.use_ewma_entry_gate else opp.spread_apr_pct
        eff_ora_cap_c, eff_med_base_c = _effective_hip3_oracle_caps(opp, cfg)
        high_apr_c = float(opp.spread_apr_pct) >= 100.0
        eff_med_cap_c = (
            min(eff_ora_cap_c, max(eff_med_base_c, 12.0))
            if (high_apr_c and eff_med_base_c > 0.0)
            else eff_med_base_c
        )
        if (
            not (admission and opp.base_symbol in admission.until)
            and not (opp.base_symbol in closed_this_tick and opp.base_symbol in reentry_pending)
            and opp.spread_apr_pct >= cfg.entry_apr_pct
            and eff_gate_apr >= cfg.entry_apr_pct
            and not opp.oracle_risk_warning
            and opp.oracle_divergence_bps <= eff_ora_cap_c
            and (
                not _is_oracle_median_blocked(opp.base_symbol, med_ora, cfg, effective_cap_bps=eff_med_base_c)
                or (high_apr_c and med_ora <= eff_med_cap_c)
            )
        ):
            clean_keys.append(k_opp)
    if not nav_guard_triggered:
        for pos_b, pos_v in positions.items():
            k_pos = f"{pos_b}:{pos_v.get('short_symbol')}->{pos_v.get('long_symbol')}"
            if k_pos not in seen_ora_keys:
                o_hist = ora_hist_by_key.setdefault(k_pos, [])
                o_hist.append(round(float(pos_v.get("live_oracle_div_bps", 0.0)), 4))
                if len(o_hist) > ora_win:
                    del o_hist[:-ora_win]
                med_ora_by_key[k_pos] = round(float(statistics.median(o_hist)), 3)
    state["ewma_apr_by_key"] = ewma_apr_by_key
    state["oracle_div_history_by_key"] = ora_hist_by_key
    state["median_oracle_div_bps_by_key"] = med_ora_by_key
    state["apr_history_by_key"] = apr_hist_by_key
    if nav_guard_triggered:
        tk.new_streaks = dict(state.get("clean_streaks") or {})
    else:
        tk.new_streaks = update_streak_map(
            state.get("clean_streaks") or {},
            clean_keys,
            now_ms=ts_ms,
            min_spacing_hours=cfg.min_streak_spacing_hours,
        )
        state["clean_streaks"] = tk.new_streaks
    external_streaks = _load_external_clean_streaks(frontier_summary_path)
    tk.external_streaks = external_streaks
