"""Passed and rejected signals of the same period.

Open positions are never compared against lifetime rejections: ``scope`` says which period both counts cover.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.diagnostics.telemetry._shared import _f, _opt_f
from hl_quant.diagnostics.telemetry.gate_report.sources import hour_index
from hl_quant.diagnostics.telemetry.trade_extraction import _TradeHistory


@dataclass(frozen=True)
class PassRate:
    """``passed`` is ``None`` when no counter covers the period."""

    passed: int | None
    rejected: int
    scope: str


def _event_times(events: list[dict[str, Any]]) -> list[int]:
    return [int(_f(ev.get("ts_ms"))) for ev in events if int(_f(ev.get("ts_ms"))) > 0]


def _ring_covers_boundary(ts_vals: list[int], raw_evs: list[dict[str, Any]], b_cnt: int, *, cutoff_ms: int) -> bool:
    """Whether the recent-event ring provably holds every event of the hour the cutoff falls into."""
    cutoff_hour = int(cutoff_ms) // 3_600_000
    if b_cnt <= 0:
        return True
    if not ts_vals:
        return False
    in_h = sum(1 for t in ts_vals if (t // 3_600_000) == cutoff_hour)
    if len(raw_evs) < 100:
        return in_h == b_cnt
    return min(ts_vals) < cutoff_ms and max(ts_vals) >= cutoff_hour * 3_600_000


def _bucket_pass_rate(
    st: dict[str, Any],
    raw_buckets: dict[Any, Any],
    *,
    cutoff_ms: int,
    latest_ts_ms: int,
    explicit_passed: float | None,
    rej_lifetime: int,
    raw_recent_rej: list[dict[str, Any]],
    raw_recent_pass: list[dict[str, Any]],
) -> tuple[PassRate | None, bool]:
    """Exact hourly buckets: ``(rate, whether the buckets start only after the cutoff)``.

    Prefer exact untruncated hourly buckets ONLY when bucket coverage starts at or before
    cutoff_ms and falls within the 168h retention horizon (never discard pre-upgrade legacy events).
    When cutoff_ms falls partway through cutoff_hour, exclude pre-cutoff events using the fine-grained
    recent event rings whenever they provably cover [cutoff_ms, boundary_end_ms); otherwise explicitly
    report pass_rate_scope="window_hourly_approx" rather than mislabeling a full boundary hour as exact.
    """
    latest_hour = int(latest_ts_ms) // 3_600_000 if latest_ts_ms > 0 else 0
    cutoff_hour = int(cutoff_ms) // 3_600_000
    boundary_end_ms = (cutoff_hour + 1) * 3_600_000
    is_hour_aligned = (int(cutoff_ms) % 3_600_000) == 0
    rej_ts_list = _event_times(raw_recent_rej)
    pass_ts_list = _event_times(raw_recent_pass)
    valid_hours: list[int] = []
    tot_b_rej = 0
    tot_b_pass = 0
    post_pass = 0
    post_rej = 0
    bound_pass = 0
    bound_rej = 0
    for hk, b_entry in raw_buckets.items():
        if not isinstance(b_entry, dict):
            continue
        h_idx = hour_index(hk)
        if h_idx is None:
            continue
        valid_hours.append(h_idx)
        bp = max(0, int(_f(b_entry.get("passed"))))
        br = max(0, int(_f(b_entry.get("rejected"))))
        tot_b_pass += bp
        tot_b_rej += br
        if h_idx > cutoff_hour:
            post_pass += bp
            post_rej += br
        elif h_idx == cutoff_hour:
            bound_pass += bp
            bound_rej += br
    if not valid_hours:
        return None, False

    raw_since = int(_f(st.get("gate_hourly_buckets_since_ms")))
    if raw_since > 0:
        buckets_since_ms = raw_since
    else:
        min_b_hour = min(valid_hours)
        all_ts = rej_ts_list + pass_ts_list
        earliest_ring_ts = min(all_ts) if all_ts else 0
        all_accounted = (
            tot_b_rej >= rej_lifetime
            and (explicit_passed is None or tot_b_pass >= int(explicit_passed))
            and (earliest_ring_ts == 0 or earliest_ring_ts >= min_b_hour * 3_600_000)
        )
        buckets_since_ms = 1 if all_accounted else min_b_hour * 3_600_000

    within_retention = latest_hour <= 0 or (latest_hour - cutoff_hour) <= 168
    if buckets_since_ms <= cutoff_ms and within_retention:
        if is_hour_aligned or (bound_pass == 0 and bound_rej == 0):
            return PassRate(post_pass + bound_pass, post_rej + bound_rej, "window"), False
        rej_cov = _ring_covers_boundary(rej_ts_list, raw_recent_rej, bound_rej, cutoff_ms=cutoff_ms)
        pass_cov = _ring_covers_boundary(pass_ts_list, raw_recent_pass, bound_pass, cutoff_ms=cutoff_ms)
        eff_bound_rej = sum(1 for t in rej_ts_list if cutoff_ms <= t < boundary_end_ms) if rej_cov else bound_rej
        eff_bound_pass = sum(1 for t in pass_ts_list if cutoff_ms <= t < boundary_end_ms) if pass_cov else bound_pass
        scope = "window" if (rej_cov and pass_cov) else "window_hourly_approx"
        return PassRate(post_pass + eff_bound_pass, post_rej + eff_bound_rej, scope), False
    return None, buckets_since_ms > cutoff_ms


def _ring_pass_rate(
    *,
    cutoff_ms: int,
    incomplete_bucket_coverage: bool,
    explicit_passed: float | None,
    rej_lifetime: int,
    raw_recent_rej: list[dict[str, Any]],
    raw_recent_pass: list[dict[str, Any]],
    history: _TradeHistory | None,
) -> PassRate:
    """No usable buckets: count the recent events, or fall back to the lifetime counters."""
    passed_i: int | None = None
    rej_for_rate = rej_lifetime
    rate_scope = "unavailable"
    rej_ts_list = _event_times(raw_recent_rej)
    pass_ts_list = _event_times(raw_recent_pass)
    rej_ring_truncated = len(raw_recent_rej) >= 100 and bool(rej_ts_list) and min(rej_ts_list) >= cutoff_ms
    pass_ring_truncated = len(raw_recent_pass) >= 100 and bool(pass_ts_list) and min(pass_ts_list) >= cutoff_ms

    if rej_ring_truncated or pass_ring_truncated:
        if incomplete_bucket_coverage:
            # Do not mix post-upgrade signals_passed_count with pre-upgrade lifetime rejections
            passed_i = None
            rej_for_rate = rej_lifetime
            rate_scope = "incomplete_coverage"
        elif explicit_passed is not None:
            passed_i = max(0, int(explicit_passed))
            rej_for_rate = rej_lifetime
            rate_scope = "cumulative_counter"
        else:
            passed_i = None
            rej_for_rate = rej_lifetime
            rate_scope = "truncated_ring"
    else:
        win_rej = sum(1 for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) >= cutoff_ms)
        win_pass_ev: int | None = None
        if raw_recent_pass:
            win_pass_ring = sum(1 for ev in raw_recent_pass if int(_f(ev.get("ts_ms"))) >= cutoff_ms)
            if incomplete_bucket_coverage:
                tr_opens = history.count_opens(cutoff_ms) if history is not None else None
                win_pass_ev = max(win_pass_ring, tr_opens) if tr_opens is not None else win_pass_ring
            else:
                win_pass_ev = win_pass_ring
        else:
            tr_opens = history.count_opens(cutoff_ms) if history is not None else None
            if tr_opens is not None:
                win_pass_ev = tr_opens

        if win_pass_ev is not None and (raw_recent_rej or rej_lifetime == 0):
            passed_i = max(0, int(win_pass_ev))
            rej_for_rate = win_rej
            rate_scope = "window"
        elif incomplete_bucket_coverage:
            passed_i = None
            rej_for_rate = rej_lifetime
            rate_scope = "incomplete_coverage"
        elif explicit_passed is not None:
            passed_i = max(0, int(explicit_passed))
            rej_for_rate = rej_lifetime
            rate_scope = "cumulative_counter"
    return PassRate(passed_i, rej_for_rate, rate_scope)


def _itd_pass_rate(
    st: dict[str, Any], *, explicit_passed: float | None, rej_lifetime: int, history: _TradeHistory | None
) -> PassRate:
    passed_i: int | None = None
    rej_for_rate = rej_lifetime
    rate_scope = "unavailable"
    if explicit_passed is not None:
        passed_i = max(0, int(explicit_passed))
        rej_for_rate = rej_lifetime
        rate_scope = "itd"
    else:
        tr_opens_itd = history.count_opens(0) if history is not None else None
        if tr_opens_itd is not None:
            passed_i = max(0, int(tr_opens_itd))
            rej_for_rate = rej_lifetime
            rate_scope = "itd"
        else:
            raw_buckets_itd = st.get("gate_hourly_buckets")
            if isinstance(raw_buckets_itd, dict) and raw_buckets_itd:
                passed_i = sum(
                    max(0, int(_f(b_ent.get("passed"))))
                    for b_ent in raw_buckets_itd.values()
                    if isinstance(b_ent, dict)
                )
                rej_for_rate = rej_lifetime
                rate_scope = "itd"
    return PassRate(passed_i, rej_for_rate, rate_scope)


def period_pass_rate(
    st: dict[str, Any],
    *,
    is_snapshot: bool,
    cutoff_ms: int,
    latest_ts_ms: int,
    rej_lifetime: int,
    raw_recent_rej: list[dict[str, Any]],
    raw_recent_pass: list[dict[str, Any]],
    history: _TradeHistory | None,
) -> PassRate:
    """Hourly buckets first, then the recent events, then the lifetime counters."""
    explicit_passed = _opt_f(st.get("signals_passed_count"))
    if explicit_passed is None:
        explicit_passed = _opt_f(st.get("opened_count"))

    if is_snapshot:
        return PassRate(max(0, int(explicit_passed or 0)), rej_lifetime, "snapshot")
    if cutoff_ms <= 0:
        return _itd_pass_rate(st, explicit_passed=explicit_passed, rej_lifetime=rej_lifetime, history=history)

    raw_buckets = st.get("gate_hourly_buckets")
    incomplete_bucket_coverage = False
    if isinstance(raw_buckets, dict) and raw_buckets:
        rate, incomplete_bucket_coverage = _bucket_pass_rate(
            st,
            raw_buckets,
            cutoff_ms=cutoff_ms,
            latest_ts_ms=latest_ts_ms,
            explicit_passed=explicit_passed,
            rej_lifetime=rej_lifetime,
            raw_recent_rej=raw_recent_rej,
            raw_recent_pass=raw_recent_pass,
        )
        if rate is not None:
            return rate
    return _ring_pass_rate(
        cutoff_ms=cutoff_ms,
        incomplete_bucket_coverage=incomplete_bucket_coverage,
        explicit_passed=explicit_passed,
        rej_lifetime=rej_lifetime,
        raw_recent_rej=raw_recent_rej,
        raw_recent_pass=raw_recent_pass,
        history=history,
    )
