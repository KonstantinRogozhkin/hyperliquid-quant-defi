"""Testnet execution: funded and trading while it is enabled (INV-12)."""

from __future__ import annotations

from typing import Any

from hl_quant.common.num import round_shown
from hl_quant.diagnostics.invariants.context import InvariantContext
from hl_quant.diagnostics.invariants.result import make_invariant


def check_inv12(ctx: InvariantContext) -> dict[str, Any]:
    """If testnet_alo_live is enabled: perps_equity > $50 and orders_24h > 0"""
    tn_diag, tn_enforced = ctx.testnet.diagnostics, ctx.testnet.enforced
    tn_book_only_warn = bool(
        tn_enforced
        and tn_diag["perps_equity_usd"] > 50.0
        and tn_diag["spot_usdc_trapped_usd"] <= 0.0
        and tn_diag["orders_24h"] <= 0
        and tn_diag.get("idle_reason") == "testnet_book_or_oracle_blocked_24h"
    )
    tn_cb_halted_warn = bool(
        tn_enforced
        and tn_diag["perps_equity_usd"] > 50.0
        and tn_diag["spot_usdc_trapped_usd"] <= 0.0
        and tn_diag["orders_24h"] <= 0
        and tn_diag.get("idle_reason") == "circuit_breaker_halted_24h"
    )
    tn_benign_idle = bool(
        tn_enforced
        and tn_diag["perps_equity_usd"] > 50.0
        and tn_diag["spot_usdc_trapped_usd"] <= 0.0
        and tn_diag["orders_24h"] <= 0
        and bool(tn_diag.get("zero_orders_benign"))
    )
    inv12_fail = tn_enforced and (
        tn_diag["perps_equity_usd"] <= 50.0
        or (tn_diag["orders_24h"] <= 0 and not tn_benign_idle and not tn_book_only_warn and not tn_cb_halted_warn)
    )
    dd_peak_12 = tn_diag.get("drawdown_from_peak_pct")
    dd_hwm_12 = tn_diag.get("drawdown_pct")
    cap_loss_12 = tn_diag.get("capital_loss_pct")
    dd_suffix_12 = ""
    if dd_peak_12 is not None and float(dd_peak_12) > 0.0:
        dd_parts = [f"all_time_dd={float(dd_peak_12):.2f}%"]
        if dd_hwm_12 is not None:
            dd_parts.append(f"hwm_dd={float(dd_hwm_12):.2f}%")
        if cap_loss_12 is not None:
            dd_parts.append(f"cap_loss={round_shown(float(cap_loss_12), 2):.2f}%")
        dd_suffix_12 = "; " + ", ".join(dd_parts)
    if inv12_fail:
        inv12_status = "FAIL"
        inv12_severity = "critical"
        inv12_msg = (
            f"Testnet ALO blocked ({tn_diag['idle_reason']}): perps_equity=${tn_diag['perps_equity_usd']:.2f}, "
            f"spot_usdc_trapped=${tn_diag['spot_usdc_trapped_usd']:.2f}, orders_24h={tn_diag['orders_24h']}{dd_suffix_12}"
        )
    elif tn_book_only_warn:
        inv12_status = "WARN"
        inv12_severity = "warning"
        inv12_msg = (
            f"Testnet ALO funded (${tn_diag['perps_equity_usd']:.2f}), entries gated by Testnet L2/oracle guards "
            f"({', '.join(tn_diag.get('book_blocked_coins_24h') or []) or 'thin_book'}){dd_suffix_12}"
        )
    elif tn_cb_halted_warn:
        inv12_status = "WARN"
        inv12_severity = "warning"
        inv12_msg = (
            f"Testnet ALO halted by circuit breaker in last 24h (${tn_diag['perps_equity_usd']:.2f} funded, "
            f"orders_24h={tn_diag['orders_24h']}){dd_suffix_12}"
        )
    elif tn_benign_idle:
        inv12_status = "PASS"
        inv12_severity = "ok"
        inv12_msg = (
            f"Testnet ALO funded and healthy (perps_equity=${tn_diag['perps_equity_usd']:.2f}, "
            f"{tn_diag['idle_reason']}, live_cycles_24h={tn_diag.get('live_cycles_24h', 0)}{dd_suffix_12})"
        )
    elif tn_enforced:
        inv12_status = "PASS"
        inv12_severity = "ok"
        inv12_msg = f"Testnet ALO funded (perps_equity=${tn_diag['perps_equity_usd']:.2f}, orders_24h={tn_diag['orders_24h']}{dd_suffix_12})"
    else:
        inv12_status = "PASS"
        inv12_severity = "ok"
        inv12_msg = "Testnet ALO execution disabled"
    return make_invariant(
        "INV-12",
        code="TESTNET_ALO_IDLE_OR_UNFUNDED",
        status=inv12_status,
        severity=inv12_severity,
        component="testnet_alo_live",
        formula="if testnet_alo_live enabled: perps_equity > $50 and (orders_24h > 0 or benign flat/CB cycles)",
        message=inv12_msg,
        metric_value=tn_diag["perps_equity_usd"],
        threshold=50.0,
        evidence=tn_diag,
    )
