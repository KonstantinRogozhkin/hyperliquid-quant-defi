"""One row per sleeve in the gates report, and the totals over all sleeves."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hl_quant.diagnostics.standards import canonical_strategy_id, resolve_tier0_benchmark_apr, strategy_mode
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, normalize_gate_reason
from hl_quant.diagnostics.telemetry.gate_report.breakdown import breakdown_from_events, persisted_breakdown
from hl_quant.diagnostics.telemetry.gate_report.pass_rate import period_pass_rate
from hl_quant.diagnostics.telemetry.gate_rules import _resolve_event_gate_reason
from hl_quant.diagnostics.telemetry.trade_extraction import _load_trade_history, _TradeHistory


@dataclass
class GateTotals:
    """Totals of the report; :meth:`add` folds in one sleeve."""

    recent_events: list[dict[str, Any]] = field(default_factory=list)
    counts_by_strategy_reason: dict[str, dict[str, int]] = field(default_factory=dict)
    by_strategy: dict[str, dict[str, Any]] = field(default_factory=dict)
    first_hit: dict[str, int] = field(default_factory=dict)
    marginal: dict[str, int] = field(default_factory=dict)
    breakdown: dict[str, dict[str, int]] = field(default_factory=dict)
    total_rejections: int = 0
    truncated: bool = False

    def add(
        self,
        strat_key: str,
        *,
        effective_strat_map: dict[str, int],
        strat_breakdown: dict[str, dict[str, Any]],
        rej_for_rate: int,
        rate_scope: str,
        cutoff_ms: int,
    ) -> dict[str, int]:
        """Add one sleeve and return its sole-blocker counts."""
        strat_marginal: dict[str, int] = {}
        for g_k, g_d in strat_breakdown.items():
            sb = g_d.get("sole_blocker_count")
            if isinstance(sb, int):
                strat_marginal[g_k] = sb
                self.marginal[g_k] = self.marginal.get(g_k, 0) + sb
            agg_d = self.breakdown.setdefault(g_k, {"failed_total": 0, "sole_blocker_count": 0})
            agg_d["failed_total"] += max(0, int(_f(g_d.get("failed_total"))))
            if isinstance(sb, int):
                agg_d["sole_blocker_count"] += max(0, sb)
            for sub_k, sub_v in g_d.items():
                if str(sub_k).startswith("co_failed_with_"):
                    agg_d[sub_k] = int(agg_d.get(sub_k, 0)) + max(0, int(_f(sub_v)))

        if effective_strat_map:
            self.counts_by_strategy_reason[strat_key] = effective_strat_map
            for r_k, r_cnt in effective_strat_map.items():
                self.first_hit[r_k] = self.first_hit.get(r_k, 0) + r_cnt

        if cutoff_ms > 0:
            if rate_scope in {"window", "window_hourly_approx"}:
                self.total_rejections += rej_for_rate
            else:
                self.total_rejections += sum(effective_strat_map.values())
        else:
            self.total_rejections += sum(effective_strat_map.values())
        return strat_marginal


class TradeHistories:
    """Trade journals of the sleeves. The Tier-0 rate is resolved once, by the first journal that has to be read."""

    def __init__(self, data_root: Path, histories: dict[str, _TradeHistory] | None) -> None:
        self._data_root = data_root
        self._given = histories
        self._tier0_apr: float | None = None

    def get(self, strat_key: str, st: dict[str, Any]) -> _TradeHistory | None:
        history = self._given.get(strat_key) if self._given is not None else None
        if strat_key in _STRATEGY_FOLDERS and history is None:
            if self._tier0_apr is None:
                self._tier0_apr = resolve_tier0_benchmark_apr(self._data_root)
            history = _load_trade_history(self._data_root, strat_key, self._tier0_apr, state=st)
        return history


def _unavailable_row(strat_key: str) -> dict[str, Any]:
    return {
        "strategy_id": canonical_strategy_id(strat_key),
        "mode": strategy_mode(strat_key),
        "total_evaluated": 0,
        "passed": None,
        "rejected": 0,
        "pass_rate_pct": None,
        "pass_rate_scope": "unavailable",
        "counts_by_reason": {},
        "first_hit_rejections": {},
        "marginal_blocking_rejections": {},
        "gate_breakdown": {},
        "passed_but_failed_payback_24h": 0,
        "gate_leakage_rate_pct": None,
        "what_if_unlocks": {},
    }


def _lifetime_counts(st: dict[str, Any]) -> dict[str, int]:
    strat_map: dict[str, int] = {}
    raw_counts = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
    if isinstance(raw_counts, dict):
        for r_key, cnt in raw_counts.items():
            canon = normalize_gate_reason(str(r_key))
            c_val = max(0, int(_f(cnt)))
            if c_val > 0:
                strat_map[canon] = strat_map.get(canon, 0) + c_val
    return strat_map


def _failed_after_passing(closed_in_win: list[dict[str, Any]]) -> tuple[int, float | None]:
    """False-Positive Audit: trades that passed gates yet failed payback / exited prematurely (count, share)."""
    passed_failed_pb_24h = 0
    gate_leakage_pct: float | None = None
    if closed_in_win:
        passed_failed_pb_24h = sum(
            1
            for r in closed_in_win
            if (not bool(r.get("payback_achieved")))
            or ((r.get("exit_diagnostics") or {}).get("premature_exit_flag") is True)
        )
        gate_leakage_pct = round((passed_failed_pb_24h / len(closed_in_win)) * 100.0, 1)
    return passed_failed_pb_24h, gate_leakage_pct


def _windowed_breakdown(
    *, cutoff_ms: int, raw_recent_rej: list[dict[str, Any]], rej_lifetime: int, rej_for_rate: int, rate_scope: str
) -> tuple[dict[str, int], dict[str, dict[str, Any]], bool]:
    """``(counts, breakdown, truncated)`` of the recent rejections inside the window."""
    win_events_strat = [ev for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) >= cutoff_ms]
    win_strat_map: dict[str, int] = {}
    for ev in win_events_strat:
        canon_r, _, _ = _resolve_event_gate_reason(ev)
        win_strat_map[canon_r] = win_strat_map.get(canon_r, 0) + 1
    strat_breakdown = breakdown_from_events(win_events_strat, win_strat_map, allow_maskless_events=True)
    rej_ts_check = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) > 0]
    ring_trunc = len(raw_recent_rej) >= 100 and bool(rej_ts_check) and min(rej_ts_check) >= cutoff_ms
    if rate_scope in {"window", "window_hourly_approx"}:
        breakdown_truncated = rej_for_rate > len(win_events_strat)
    else:
        breakdown_truncated = bool(
            ring_trunc
            or rate_scope in {"truncated_ring", "incomplete_coverage"}
            or (rej_lifetime > len(raw_recent_rej) and not win_events_strat)
        )
    return win_strat_map, strat_breakdown, breakdown_truncated


def _what_if_unlocks(effective_strat_map: dict[str, int]) -> dict[str, Any]:
    what_if: dict[str, Any] = {}
    if effective_strat_map.get("l2_slippage", 0) > 0:
        l2_c = effective_strat_map["l2_slippage"]
        est_unlock = int(round(l2_c * 0.8))
        what_if["if_sliced_clip_2000_usd"] = {
            "estimated_unlocked_signals": est_unlock,
            "detail": f"+{est_unlock} signals (l2_slippage drops {l2_c} -> {l2_c - est_unlock})",
        }
    pb_ewma = effective_strat_map.get("payback_gate", 0) + effective_strat_map.get("ewma_gate", 0)
    if pb_ewma > 0:
        est_alo = int(round(pb_ewma * 0.25))
        what_if["if_maker_alo_post_only"] = {
            "estimated_unlocked_signals": est_alo,
            "detail": f"+{est_alo} signals (payback_gate + ewma_gate)",
        }
    return what_if


def _add_strategy(
    totals: GateTotals,
    strat_key: str,
    st: dict[str, Any],
    *,
    is_snapshot: bool,
    cutoff_ms: int,
    latest_ts_ms: int,
    histories: TradeHistories,
) -> None:
    canon_sid = canonical_strategy_id(strat_key)
    s_mode = strategy_mode(strat_key)
    strat_map = _lifetime_counts(st)
    rej_lifetime = sum(strat_map.values())
    raw_rej_field = st.get("recent_gate_rejections")
    if not isinstance(raw_rej_field, list):
        raw_rej_field = st.get("rejected_candidates")
    raw_recent_rej = [e for e in (raw_rej_field or []) if isinstance(e, dict)]
    raw_recent_pass = [e for e in (st.get("recent_gate_passes") or []) if isinstance(e, dict)]

    # Build per-strategy multi-gate breakdown (first_hit vs sole_blocker vs co_failed)
    raw_gb = st.get("gate_breakdown")
    if isinstance(raw_gb, dict) and raw_gb:
        strat_breakdown = persisted_breakdown(raw_gb)
    else:
        strat_breakdown = breakdown_from_events(raw_recent_rej, strat_map)

    history = histories.get(strat_key, st)
    closed_in_win: list[dict[str, Any]] = []
    if strat_key in _STRATEGY_FOLDERS and history is not None:
        fp_cutoff = cutoff_ms if cutoff_ms > 0 else 0
        closed_in_win = [
            r
            for r in history.closed_rows
            if fp_cutoff <= 0 or int(_f(r.get("closed_at_ms"))) <= 0 or int(_f(r.get("closed_at_ms"))) >= fp_cutoff
        ]
    passed_failed_pb_24h, gate_leakage_pct = _failed_after_passing(closed_in_win)

    for ev in raw_recent_rej:
        totals.recent_events.append({"strategy": strat_key, "strategy_id": canon_sid, "mode": s_mode, **ev})

    rate = period_pass_rate(
        st,
        is_snapshot=is_snapshot,
        cutoff_ms=cutoff_ms,
        latest_ts_ms=latest_ts_ms,
        rej_lifetime=rej_lifetime,
        raw_recent_rej=raw_recent_rej,
        raw_recent_pass=raw_recent_pass,
        history=history,
    )
    passed_i, rej_for_rate, rate_scope = rate.passed, rate.rejected, rate.scope
    if passed_i is not None:
        tot_eval = max(
            rej_for_rate + passed_i,
            int(_f(st.get("total_evaluated"), 0))
            if rate_scope in {"itd", "cumulative_counter"}
            else rej_for_rate + passed_i,
        )
        pass_rate = round((passed_i / tot_eval) * 100.0, 2) if tot_eval > 0 else None
    else:
        tot_eval = rej_for_rate
        pass_rate = None
    if tot_eval == 0 and closed_in_win:
        # Closed trades in the window prove signals previously passed gates even when no
        # rejection counters or window OPEN rows were persisted (e.g. xsec_alpha_paper).
        passed_i = max(int(passed_i or 0), len(closed_in_win))
        tot_eval = rej_for_rate + passed_i
        pass_rate = round((passed_i / tot_eval) * 100.0, 2) if tot_eval > 0 else None
        rate_scope = "closed_trades_fallback"

    breakdown_window_applied = False
    breakdown_truncated = False
    if cutoff_ms > 0 and (not is_snapshot) and strat_key != "testnet_executor" and rate_scope != "cumulative_counter":
        effective_strat_map, strat_breakdown, breakdown_truncated = _windowed_breakdown(
            cutoff_ms=cutoff_ms,
            raw_recent_rej=raw_recent_rej,
            rej_lifetime=rej_lifetime,
            rej_for_rate=rej_for_rate,
            rate_scope=rate_scope,
        )
        breakdown_window_applied = True
        if breakdown_truncated:
            totals.truncated = True
    else:
        effective_strat_map = strat_map
        breakdown_window_applied = bool(cutoff_ms > 0 and strat_key == "testnet_executor")

    strat_marginal = totals.add(
        strat_key,
        effective_strat_map=effective_strat_map,
        strat_breakdown=strat_breakdown,
        rej_for_rate=rej_for_rate,
        rate_scope=rate_scope,
        cutoff_ms=cutoff_ms,
    )
    totals.by_strategy[strat_key] = {
        "strategy_id": canon_sid,
        "mode": s_mode,
        "total_evaluated": tot_eval,
        "passed": passed_i,
        "rejected": rej_for_rate,
        "rejected_lifetime": rej_lifetime,
        "pass_rate_pct": pass_rate,
        "pass_rate_scope": rate_scope,
        "breakdown_window_applied": breakdown_window_applied,
        "truncated": breakdown_truncated,
        "counts_by_reason": effective_strat_map,
        "first_hit_rejections": dict(effective_strat_map),
        "marginal_blocking_rejections": strat_marginal,
        "gate_breakdown": strat_breakdown,
        "passed_but_failed_payback_24h": passed_failed_pb_24h,
        "gate_leakage_rate_pct": gate_leakage_pct,
        "what_if_unlocks": _what_if_unlocks(effective_strat_map),
    }


def summarize_strategies(
    data_root: Path,
    raw_sources: list[tuple[str, dict[str, Any] | None, bool]],
    *,
    cutoff_ms: int,
    latest_ts_ms: int,
    histories: dict[str, _TradeHistory] | None,
) -> GateTotals:
    totals = GateTotals()
    journals = TradeHistories(data_root, histories)
    for strat_key, st, is_snapshot in raw_sources:
        if not isinstance(st, dict):
            totals.by_strategy[strat_key] = _unavailable_row(strat_key)
            continue
        _add_strategy(
            totals,
            strat_key,
            st,
            is_snapshot=is_snapshot,
            cutoff_ms=cutoff_ms,
            latest_ts_ms=latest_ts_ms,
            histories=journals,
        )
    return totals
