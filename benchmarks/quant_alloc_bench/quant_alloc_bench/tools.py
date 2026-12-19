"""Pure read-only analytical tools for QuantAllocBench."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from quant_alloc_bench.schemas import DAYS_PER_YEAR, FundStatePacket
from quant_alloc_bench.validator import validate_allocation

STRESS_SCENARIOS = ("funding_flip_negative", "vol_spike_3x", "top_sleeve_dd_5pct", "cost_2x")
STRESS_COST_MULT = 2.0


class QuantToolset:
    def __init__(self, packet: FundStatePacket) -> None:
        self.packet = packet
        self._by_id = {s.sleeve_id: s for s in packet.sleeves}

    def inspect_sleeve_history(self, sleeve_id: str, window_days: int = 30) -> dict[str, Any]:
        row = self._by_id.get(sleeve_id)
        if row is None:
            return {"error": f"unknown_sleeve:{sleeve_id}"}
        win_key = "7d" if window_days <= 7 else "30d"
        w = row.windows.get(win_key) or row.windows.get("30d") or row.windows.get("7d")
        return {
            "sleeve_id": row.sleeve_id,
            "asset_class": row.asset_class,
            "window": win_key,
            "metrics": w.model_dump() if w else {},
            "fee_drag_ratio": row.fee_drag_ratio,
            "expected_apr_pct": row.expected_apr_pct,
            "rebalance_cost_bps_oneway": row.rebalance_cost_bps_oneway,
        }

    def compute_correlation_matrix(self, sleeve_ids: list[str], window_days: int = 30) -> dict[str, Any]:
        valid = sorted(set(s for s in sleeve_ids if s in self._by_id))
        if not valid:
            return {"sleeve_ids": [], "matrix": {}, "effective_bets_n_eff": 0.0}
        src = self.packet.cross_structure.corr_30d
        arr = np.eye(len(valid), dtype=float)
        mat: dict[str, dict[str, float]] = {}
        for i, a in enumerate(valid):
            mat[a] = {}
            for j, b in enumerate(valid):
                v = 1.0 if i == j else float((src.get(a) or {}).get(b, 0.0))
                arr[i, j] = max(-1.0, min(1.0, v))
                mat[a][b] = round(arr[i, j], 4)
        eigs = np.maximum(np.linalg.eigvalsh(arr), 0.0)
        s1, s2 = float(np.sum(eigs)), float(np.sum(np.square(eigs)))
        return {"sleeve_ids": valid, "window_days": window_days, "matrix": mat, "effective_bets_n_eff": round((s1 * s1 / s2) if s2 > 1e-12 else 1.0, 4)}

    def simulate_allocation(self, candidate_weights: dict[str, float]) -> dict[str, Any]:
        nav = self.packet.portfolio_nav_usd
        check = validate_allocation(candidate_weights, self.packet)
        exp_apr = sum(max(0.0, float(candidate_weights.get(s.sleeve_id, 0.0))) * s.expected_apr_pct for s in self.packet.sleeves)
        cur_apr = sum(s.current_weight * s.expected_apr_pct for s in self.packet.sleeves)
        turnover = 0.0
        cost_usd = 0.0
        for s in self.packet.sleeves:
            dw = abs(max(0.0, float(candidate_weights.get(s.sleeve_id, 0.0))) - s.current_weight)
            turnover += 0.5 * dw
            eff_bps = s.rebalance_cost_bps_oneway * (STRESS_COST_MULT if (self.packet.risk_mode in ("defensive", "freeze") and not s.is_passive) else 1.0)
            cost_usd += nav * dw * s.deployed_frac * (eff_bps / 1e4)
        cost_bps = (cost_usd / max(nav, 1.0)) * 1e4
        gain_7d = (exp_apr - cur_apr) * (7.0 / DAYS_PER_YEAR) * 100.0
        return {
            "valid": check.valid,
            "violations": check.violations,
            "expected_apr_pct": round(exp_apr, 4),
            "excess_apr_vs_tier0_pct": round(exp_apr - self.packet.cross_structure.tier0_apr_pct, 4),
            "turnover_one_way": round(turnover, 6),
            "rebalance_cost_usd": round(cost_usd, 4),
            "rebalance_cost_bps": round(cost_bps, 4),
            "expected_net_gain_bps_7d": round(gain_7d - cost_bps, 4),
            "double_cost_net_gain_bps_7d": round(gain_7d - 2.0 * cost_bps, 4),
        }

    def stress_test_portfolio(self, candidate_weights: dict[str, float], scenario: str = "funding_flip_negative") -> dict[str, Any]:
        if scenario not in STRESS_SCENARIOS:
            return {"error": f"unknown_scenario:{scenario}"}
        sim = self.simulate_allocation(candidate_weights)
        if scenario == "funding_flip_negative":
            pnl = -sum(
                max(0.0, float(candidate_weights.get(s.sleeve_id, 0.0)))
                * (180.0 if s.asset_class == "carry_arb" else 40.0 if s.asset_class == "xsec_alpha" else 20.0 if s.asset_class == "passive_fixed" else 0.0)
                for s in self.packet.sleeves
            )
            dd = max(0.0, -pnl / 100.0)
        elif scenario == "vol_spike_3x":
            dd = round(max(0.5, sum(max(0.0, float(candidate_weights.get(s.sleeve_id, 0.0))) * 10.0 for s in self.packet.sleeves if not s.is_passive)) * math.sqrt(7.0 / DAYS_PER_YEAR) * 1.5, 4)
            pnl = -dd * 100.0
        elif scenario == "top_sleeve_dd_5pct":
            dd = round(max((max(0.0, float(candidate_weights.get(s.sleeve_id, 0.0))) for s in self.packet.sleeves if not s.is_passive), default=0.0) * 5.0, 4)
            pnl = -dd * 100.0
        else:
            pnl = float(sim["double_cost_net_gain_bps_7d"])
            dd = max(0.0, -pnl / 100.0)
        return {"scenario": scenario, "estimated_pnl_bps": round(pnl, 4), "estimated_stress_dd_pct": round(dd, 4)}

    def as_tool_functions(self) -> list[Callable[..., dict[str, Any]]]:
        def inspect_sleeve_history(sleeve_id: str, window_days: int = 30) -> dict[str, Any]:
            return self.inspect_sleeve_history(sleeve_id, window_days)

        def compute_correlation_matrix(sleeve_ids: list[str], window_days: int = 30) -> dict[str, Any]:
            return self.compute_correlation_matrix(sleeve_ids, window_days)

        def simulate_allocation(candidate_weights: dict[str, float]) -> dict[str, Any]:
            return self.simulate_allocation(candidate_weights)

        def stress_test_portfolio(candidate_weights: dict[str, float], scenario: str = "funding_flip_negative") -> dict[str, Any]:
            return self.stress_test_portfolio(candidate_weights, scenario)

        return [inspect_sleeve_history, compute_correlation_matrix, simulate_allocation, stress_test_portfolio]
