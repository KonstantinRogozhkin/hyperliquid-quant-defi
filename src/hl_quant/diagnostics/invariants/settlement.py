"""Entry timing of the :00 settlement trades (INV-07)."""

from __future__ import annotations

from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import round_shown, signed_shown
from hl_quant.diagnostics.health_sla import _f, _opt_f
from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant
from hl_quant.diagnostics.standards import canonical_strategy_id


def check_inv07(ctx: InvariantContext) -> dict[str, Any]:
    """:00 event trades opened_lag_sec in [-300, -5]"""
    data_root, ov = ctx.data_root, ctx.carry_books.overview
    norm_window, cutoff_ms = ctx.window, ctx.cutoff_ms
    closed_by_strat, open_trades = ctx.closed_by_strat, ctx.open_trades
    ma_phase_bad: list[dict[str, Any]] = []
    seen_ma_open: set[str] = set()
    for t in [
        *closed_by_strat.get("micro_alpha_paper", []),
        *[
            x
            for x in open_trades
            if canonical_strategy_id(x.get("strategy_id") or x.get("strategy")) == "micro_alpha_paper"
        ],
    ]:
        if str(t.get("status") or "") == "open" and norm_window == "since_deploy" and cutoff_ms > 0:
            t_op_ms = int(_f(t.get("opened_at_ms"), 0))
            if t_op_ms > 0 and t_op_ms < cutoff_ms:
                continue
        lag = _opt_f(dict_or_empty(t.get("event_timing")).get("opened_lag_sec"))
        if lag is None:
            continue
        if str(t.get("status") or "") == "open":
            seen_ma_open.add(str(t.get("pair") or ""))
        if lag < -300.0 or lag > -5.0:
            ma_phase_bad.append({"pair": t.get("pair"), "opened_lag_sec": lag})
    ma_st_inv7 = (
        ov["micro_alpha_paper"]
        if isinstance(ov.get("micro_alpha_paper"), dict)
        else (read_json_safe(data_root / "hl_micro_alpha_paper" / "state.json") or {})
    )
    for sp_k, sp_pos in (
        (ma_st_inv7.get("settlement_positions") or {}).items()
        if isinstance(ma_st_inv7.get("settlement_positions"), dict)
        else ()
    ):
        if not isinstance(sp_pos, dict):
            continue
        if norm_window == "since_deploy" and cutoff_ms > 0:
            sp_op_ms = int(_f(sp_pos.get("opened_ms"), 0))
            if sp_op_ms > 0 and sp_op_ms < cutoff_ms:
                continue
        c_lbl = str(sp_pos.get("coin") or sp_k)
        if c_lbl in seen_ma_open:
            continue
        lag = _opt_f(sp_pos.get("opened_lag_sec"))
        if lag is not None and (lag < -300.0 or lag > -5.0):
            ma_phase_bad.append({"pair": c_lbl, "opened_lag_sec": lag})
    inv07_fail = bool(ma_phase_bad)
    any_post_hour = any(_f(x["opened_lag_sec"]) > 0.0 for x in ma_phase_bad)
    worst_lag = max(ma_phase_bad, key=lambda x: abs(_f(x["opened_lag_sec"])))["opened_lag_sec"] if ma_phase_bad else 0.0
    return make_invariant(
        "INV-07",
        code="EVENT_CRON_PHASE_ERROR",
        status="FAIL" if inv07_fail else "PASS",
        severity=("critical" if any_post_hour else "warning") if inv07_fail else "ok",
        component="micro_alpha_paper",
        formula="opened_lag_sec in [-300, -5] before :00 UTC",
        message=(
            f"{len(ma_phase_bad)} :00 settlement trade(s) opened outside [-300s, -5s] window (worst lag {signed_shown(worst_lag, 1)}s)"
            if inv07_fail
            else "All :00 settlement trades opened inside pre-settlement window [-300s, -5s]"
        ),
        metric_value=round_shown(float(worst_lag), 1),
        threshold="[-300, -5]",
        evidence={"offending_trades": ma_phase_bad[:8]},
    )
