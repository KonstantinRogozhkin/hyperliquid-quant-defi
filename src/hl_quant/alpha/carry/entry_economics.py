"""Cost-aware admission and forward accounting for the scheduled paper books."""

from __future__ import annotations

from typing import Any

from hl_quant.common.num import as_float
from hl_quant.diagnostics.standards import compute_config_hash

POLICY = "net_carry_v1"


def net_locked_roe(*, spread_apr_pct: float, cost_bps: float, horizon_hours: float, margin_fraction: float) -> float:
    """Annualized percent on locked collateral. A short signal may have less than one day to pay."""
    if horizon_hours <= 0 or margin_fraction <= 0:
        return float("-inf")
    return (spread_apr_pct - cost_bps * 0.01 * 8760 / horizon_hours) / margin_fraction


class CarryAdmission:
    """Per-tick policy state. Restricts new entries only, never exits."""

    def __init__(self, state: dict[str, Any], config: dict[str, Any], now_ms: int) -> None:
        self.now_ms = now_ms
        self.config = {**config, "entry_policy": POLICY}
        fingerprint = compute_config_hash(self.config)
        report = state.get("carry_forward")
        if not isinstance(report, dict) or report.get("config_hash") != fingerprint:
            report = {
                "policy": POLICY,
                "config_hash": fingerprint,
                "start_ms": now_ms,
                "opened": 0,
                "closed": 0,
                "losses": 0,
                "cooldown_rejections": 0,
                "cost_usd": 0.0,
                "net_pnl_usd": 0.0,
                "funding_usd": 0.0,
                "history_funding_usd": 0.0,
                "modeled_funding_usd": 0.0,
            }
            state["carry_forward"] = report
        self.report = report
        self.cohort = f"{fingerprint}/{report['start_ms']}"
        raw = state.get("carry_reentry_until_ms")
        self.until = (
            {str(k): int(as_float(v)) for k, v in raw.items() if as_float(v) > now_ms} if isinstance(raw, dict) else {}
        )
        state["carry_reentry_until_ms"] = self.until

    def open(self) -> dict[str, Any]:
        self.report["opened"] += 1
        return {"carry_cohort": self.cohort, "history_funding_usd": 0.0}

    def close(self, key: str, pos: dict[str, Any], row: dict[str, Any], *, cooldown_hours: float) -> None:
        funding = as_float(row.get("funding_pnl_usd"))
        cost = as_float(row.get("round_trip_cost_usd"))
        net = as_float(row.get("final_net_pnl_usd"))
        if net < 0 and funding < cost and cooldown_hours > 0:
            self.until[key] = self.now_ms + int(cooldown_hours * 3_600_000)
        if pos.get("carry_cohort") != self.cohort:
            return
        history = as_float(pos.get("history_funding_usd"))
        self.report["closed"] += 1
        self.report["losses"] += int(net < 0)
        for name, delta in (
            ("cost_usd", cost),
            ("net_pnl_usd", net),
            ("funding_usd", funding),
            ("history_funding_usd", history),
            ("modeled_funding_usd", funding - history),
        ):
            self.report[name] = round(self.report[name] + delta, 6)
