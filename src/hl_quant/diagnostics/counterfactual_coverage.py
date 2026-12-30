"""How much of a counterfactual window the scans really saw.

HIP-3 and Cross-DEX scans store only their widest spreads, so a pair is missing exactly when its spread
narrowed. Averaging the listed hours alone turns a pair that paid for two hours of a day into a full day
of "missed alpha". ``hl_counterfactual`` therefore stores each scan's cut-off next to the rates, and a scan
without the pair counts at that cut-off: the most the pair could have paid then.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hl_quant.diagnostics.standards import _opt_f, canonical_strategy_id
from hl_quant.domain.strategy_registry import carry_stress_ids

HIP3_SCAN_MIN_SPREAD_APR_PCT = 10.0
# Below this share of real samples only a verdict that the cut-off itself proves is given.
MIN_VERDICT_COVERAGE = 0.80
# Carry books where a gate event without a direction tag may mean either side of the spread. An untagged spot + perp
# event is the forward trade (short perp).
BIDIRECTIONAL_STRATEGIES: frozenset[str] = frozenset(carry_stress_ids()) - {"spot_perp_paper"}
# A rejection is scored 24 hours later. Spot+Perp alone accepts a longer payback of the round trip at entry
# (``SpotPerpPaperConfig.max_payback_hours``).
_ACCEPTED_PAYBACK_H: dict[str, float] = {"spot_perp_paper": 168.0}
SLOW_PAYBACK_VERDICT = "pays_back_after_24h"


def _obs_key(strategy_id: str, symbol: str, venue: str = "", *, dir_tag: str = "") -> str:
    s_norm = canonical_strategy_id(strategy_id)
    sym_u = str(symbol or "").strip().upper()
    ven_l = str(venue or "").strip().lower()
    dir_l = str(dir_tag or "").strip().lower()
    base = f"{s_norm}|{sym_u}|{ven_l}" if ven_l else f"{s_norm}|{sym_u}"
    return f"{base}|dir:{dir_l}" if dir_l else base


def cross_dex_cutoffs(rows: Iterable[tuple[str, int, float]]) -> list[tuple[str, int, float]]:
    """Cut-off observations of Cross-DEX scans from their ``(venue, ts_ms, |spread|)`` rows.

    The list is cut by spread, so its narrowest row bounds every pair it left out. A venue without a
    single row may have failed to load, so it gets no cut-off.
    """
    cutoff: dict[int, float] = {}
    listed: set[tuple[str, int]] = set()
    for venue, ts, spread in rows:
        if venue:
            listed.add((venue, ts))
            cutoff[ts] = min(spread, cutoff.get(ts, spread))
    return [(_obs_key("cross_dex_paper", "*", venue, dir_tag="cutoff"), ts, cutoff[ts]) for venue, ts in sorted(listed)]


def _window_stats(
    series: list[list[float]],
    *,
    start_ms: int,
    end_ms: int,
) -> tuple[float | None, int, float]:
    pts = [(int(ts), float(apr)) for ts, apr in series if start_ms <= int(ts) <= end_ms]
    if not pts:
        return None, 0, 0.0
    pts.sort(key=lambda p: p[0])
    avg_v = sum(p[1] for p in pts) / len(pts)
    span_h = max(0.0, (pts[-1][0] - pts[0][0]) / 3_600_000.0)
    return avg_v, len(pts), round(span_h, 2)


def _avg_apr_in_window(
    series: list[list[float]],
    *,
    start_ms: int,
    end_ms: int,
) -> float | None:
    avg_v, _, _ = _window_stats(series, start_ms=start_ms, end_ms=end_ms)
    return avg_v


def absent_samples(
    obs_store: dict[str, list[list[float]]], series: list[list[float]], *, strategy_id: str, symbol: str, venue: str = ""
) -> list[list[float]]:
    """The scan's cut-off at every scan that did not list this pair, i.e. the most the pair paid then."""
    base, _, sym_venue = symbol.partition("@")
    if strategy_id == "hip3_paper":
        scans = obs_store.get(_obs_key(strategy_id, "*", dir_tag="cutoff")) or []
        best = {int(p[0]): float(p[1]) for p in obs_store.get(_obs_key(strategy_id, base, dir_tag="cutoff")) or []}
    elif strategy_id == "cross_dex_paper":
        scans = obs_store.get(_obs_key(strategy_id, "*", venue or sym_venue, dir_tag="cutoff")) or []
        best = {}
    else:
        return []
    seen = {int(p[0]) for p in series}
    return [[ts, best.get(int(ts), cutoff)] for ts, cutoff in scans if int(ts) not in seen]


def window_coverage(
    series: list[list[float]], absent: list[list[float]], *, start_ms: int, end_ms: int
) -> float:
    """Share of the window's scans that listed the pair (1.0 when nothing is known to be missing)."""
    listed = sum(1 for p in series if start_ms <= int(p[0]) <= end_ms)
    missing = sum(1 for p in absent if start_ms <= int(p[0]) <= end_ms)
    return listed / (listed + missing) if missing else 1.0


def pays_back_after_24h(scored: dict[str, Any]) -> bool:
    """The realized rate returns the round trip after the scored day, but in the time the book itself accepts.

    One day cannot say whether such a rejection was right, so it is neither saved nor missed.
    """
    apr, cost_bps = _opt_f(scored.get("avg_apr_24h_pct")), _opt_f(scored.get("modeled_rt_cost_bps"))
    limit_h = _ACCEPTED_PAYBACK_H.get(canonical_strategy_id(str(scored.get("strategy_id") or "")), 24.0)
    return apr is not None and cost_bps is not None and apr > 0.0 and 24.0 < cost_bps / (apr * 100.0 / 8760.0) <= limit_h
