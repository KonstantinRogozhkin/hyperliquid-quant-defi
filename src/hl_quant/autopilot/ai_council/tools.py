"""Pure offline read-only QuantToolset shared by the live AI Arena and Kaggle benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

import numpy as np

from hl_quant.autopilot.ai_council.packet import (
    DAYS_PER_YEAR,
    FundStatePacket,
    SleeveStateRow,
    move_cost_frac,
    reserve_sleeve_id,
)
from hl_quant.autopilot.ai_council.validator import validate_allocation

STRESS_SCENARIOS: tuple[str, ...] = (
    "funding_flip_negative",
    "vol_spike_3x",
    "top_sleeve_dd_5pct",
    "cost_2x",
)


class QuantToolset:
    """Deterministic analytical tools bound to a single frozen ``FundStatePacket``."""

    def __init__(self, packet: FundStatePacket) -> None:
        self.packet = packet
        self._by_id: dict[str, SleeveStateRow] = {s.sleeve_id: s for s in packet.sleeves}

    def inspect_sleeve_history(self, sleeve_id: str, window_days: int = 30) -> dict[str, Any]:
        """Return detailed return, drawdown, fee-drag, and H1/H2 stability stats for one sleeve."""
        row = self._by_id.get(sleeve_id)
        if row is None:
            return {"error": f"unknown_sleeve:{sleeve_id}"}
        if window_days <= 1:
            win_key = "24h"
        elif window_days <= 7:
            win_key = "7d"
        elif window_days <= 14:
            win_key = "14d"
        elif window_days <= 30:
            win_key = "30d"
        else:
            win_key = "all"
        w = row.windows.get(win_key) or row.windows.get("all")
        return {
            "sleeve_id": row.sleeve_id,
            "asset_class": row.asset_class,
            "window": win_key,
            "metrics": w.model_dump() if w else {},
            "h1_return_pct": row.h1_return_pct,
            "h2_return_pct": row.h2_return_pct,
            "stability_gap_pct": round(abs(row.h1_return_pct - row.h2_return_pct), 4),
            "expected_apr_pct": row.expected_apr_pct,
            "current_weight": row.current_weight,
            "deployed_frac": row.deployed_frac,
            "fee_drag_ratio": row.fee_drag_ratio,
            "cum_costs_usd": row.cum_costs_usd,
            "cum_funding_usd": row.cum_funding_usd,
            "cum_basis_usd": row.cum_basis_usd,
            "turnover_daily": row.turnover_daily,
            "gross_leverage": row.gross_leverage,
            "readiness_tier": row.readiness_tier,
            "quarantined": row.quarantined,
            "lockup_hours_remaining": row.lockup_hours_remaining,
            "locked_weight": row.locked_weight,
            "rebalance_cost_bps_oneway": row.rebalance_cost_bps_oneway,
        }

    def compute_correlation_matrix(self, sleeve_ids: list[str], window_days: int = 30) -> dict[str, Any]:
        """Return pairwise correlation matrix and effective number of independent bets ``N_eff``."""
        valid_ids = sorted(set(s for s in sleeve_ids if s in self._by_id))
        missing = sorted(set(sleeve_ids) - set(valid_ids))
        source = (
            self.packet.cross_structure.corr_14d
            if window_days <= 14 and self.packet.cross_structure.corr_14d
            else self.packet.cross_structure.corr_30d
        )
        if not valid_ids:
            return {"sleeve_ids": [], "missing": missing, "matrix": {}, "effective_bets_n_eff": 0.0}
        matrix: dict[str, dict[str, float]] = {}
        mat_arr = np.eye(len(valid_ids), dtype=float)
        for i, a in enumerate(valid_ids):
            matrix[a] = {}
            for j, b in enumerate(valid_ids):
                val = 1.0 if i == j else float((source.get(a) or {}).get(b, 0.0))
                mat_arr[i, j] = max(-1.0, min(1.0, val))
                matrix[a][b] = round(mat_arr[i, j], 4)
        eigvals = np.maximum(np.linalg.eigvalsh(mat_arr), 0.0)
        s1 = float(np.sum(eigvals))
        s2 = float(np.sum(np.square(eigvals)))
        n_eff = (s1 * s1 / s2) if s2 > 1e-12 else 1.0
        return {
            "window_days": 14 if window_days <= 14 else 30,
            "sleeve_ids": valid_ids,
            "missing": missing,
            "matrix": matrix,
            "effective_bets_n_eff": round(n_eff, 4),
        }

    def _estimate_rebalance_cost_usd(self, weights: Mapping[str, float]) -> tuple[float, float]:
        nav = self.packet.portfolio_nav_usd
        turnover_one_way = 0.0
        cost_usd = 0.0
        for sid, row in self._by_id.items():
            dw = max(0.0, float(weights.get(sid, 0.0))) - row.current_weight
            if abs(dw) <= 1e-9:
                continue
            turnover_one_way += 0.5 * abs(dw)
            cost_usd += nav * move_cost_frac(row, dw)
        return round(turnover_one_way, 6), round(cost_usd, 4)

    def _expected_apr_pct(self, weights: Mapping[str, float]) -> float:
        total = 0.0
        for sid, row in self._by_id.items():
            w = max(0.0, float(weights.get(sid, 0.0)))
            total += w * row.expected_apr_pct
        return total

    def _portfolio_vol_and_ratios(self, weights: Mapping[str, float], exp_apr_pct: float) -> tuple[float, float, float]:
        ids = sorted(self._by_id)
        w_vec = np.array([max(0.0, float(weights.get(s, 0.0))) for s in ids], dtype=float)
        def _vol(sid: str) -> float:
            w = self._by_id[sid].windows.get("30d") or self._by_id[sid].windows.get("all")
            return float(w.ann_vol_pct) / 100.0 if w is not None else 0.0

        vols = np.array([_vol(s) for s in ids], dtype=float)
        corr_src = self.packet.cross_structure.corr_30d
        corr = np.eye(len(ids), dtype=float)
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                if i != j:
                    corr[i, j] = max(-1.0, min(1.0, float((corr_src.get(a) or {}).get(b, 0.0))))
        cov = np.outer(vols, vols) * corr
        var = float(w_vec @ cov @ w_vec)
        ann_vol = math.sqrt(max(0.0, var))
        rf = self.packet.cross_structure.tier0_apr_pct / 100.0
        excess_apr = exp_apr_pct / 100.0 - rf
        sharpe = (excess_apr / ann_vol) if ann_vol > 1e-8 else 0.0
        sortino = sharpe * 1.15 if sharpe > 0 else sharpe
        return round(ann_vol * 100.0, 4), round(max(-20.0, min(20.0, sharpe)), 4), round(max(-20.0, min(20.0, sortino)), 4)

    def _execution_preview(
        self, weights: Mapping[str, float], *, cost_usd: float, apr_gain_pct: float, payback_days: float | None
    ) -> dict[str, Any] | None:
        """Would the executor trade these weights now, by the bands and pauses in ``packet.execution``."""
        rules = self.packet.execution
        if rules is None:
            return None
        reserve = reserve_sleeve_id(self.packet)
        shifts: dict[str, float] = {}
        bought = cut = stack_held = stack_kept = 0.0
        for sid, row in self._by_id.items():
            w = max(0.0, float(weights.get(sid, 0.0)))
            shift = shifts[sid] = w - row.current_weight
            if row.asset_class == "passive_fixed":
                stack_held += row.current_weight
                stack_kept += w
            if shift > 0.0 and sid != reserve:
                bought += shift
            elif shift < 0.0 and not row.is_passive and not (w <= 1e-6 and row.open_positions_count == 0):
                cut -= shift
        outflow = -shifts.get(reserve or "", 0.0)
        from_reserve = (
            outflow >= rules.from_reserve.min_shift
            and bought > 0.005
            and (cut <= 0.005 or (rules.reserve_over_cap and outflow >= max(0.10, 3.0 * cut) and bought >= 2.0 * cut))
        )
        if rules.free is not None and cost_usd <= 0.01 and apr_gain_pct > 0.0:
            kind, rule = "free", rules.free
        elif from_reserve:
            kind, rule = "from_reserve", rules.from_reserve
        else:
            kind, rule = "rotation", rules.rotation
        largest = round(max((abs(d) for d in shifts.values()), default=0.0), 5)
        total = round(sum(abs(d) for d in shifts.values()), 5)
        max_payback = rules.yield_stack_sale_max_payback_days
        hours: float | None = None
        reason: str | None = None
        if largest < rule.min_shift and (rule.min_total_shift is None or total < rule.min_total_shift):
            reason = "below_band"
        elif (
            max_payback is not None
            and cost_usd > 0.01
            and stack_kept < min(stack_held, self.packet.constraints.max_yield_stack_weight) - 0.01
            and (apr_gain_pct <= 0.0 or payback_days is None or payback_days > max_payback)
        ):
            reason = "yield_stack_sale_does_not_pay_back"
        elif stack_held - stack_kept >= 0.005 and rules.yield_stack_sale_hours_left > max(0.0, rule.hours_left):
            reason, hours = "yield_stack_bought_recently", rules.yield_stack_sale_hours_left
        elif rule.hours_left > 0.0:
            reason, hours = "cooldown", rule.hours_left
        step = rules.max_active_step
        return {
            "will_trade": reason is None,
            "reason": reason,
            "hours_until_trade": 0.0 if reason is None else hours,
            "rule": kind,
            "largest_shift": largest,
            "total_shift": total,
            "cut_to_max_active_step": sorted(
                sid for sid, d in shifts.items() if step and not self._by_id[sid].is_passive and abs(d) > step + 1e-6
            ),
        }

    def simulate_allocation(self, candidate_weights: dict[str, float]) -> dict[str, Any]:
        """Simulate expected return, risk, rebalance cost, payback, 2x cost stress, and hard-limit validity."""
        nav = self.packet.portfolio_nav_usd
        cur_weights = {s.sleeve_id: s.current_weight for s in self.packet.sleeves}
        validation = validate_allocation(candidate_weights, self.packet)
        exp_apr = self._expected_apr_pct(candidate_weights)
        cur_apr = self._expected_apr_pct(cur_weights)
        tier0 = self.packet.cross_structure.tier0_apr_pct
        excess_apr = exp_apr - tier0
        ann_vol_pct, sharpe, sortino = self._portfolio_vol_and_ratios(candidate_weights, exp_apr)
        turnover, rebal_cost_usd = self._estimate_rebalance_cost_usd(candidate_weights)
        rebal_cost_bps = (rebal_cost_usd / max(nav, 1.0)) * 1e4
        gain_7d_bps = (exp_apr - cur_apr) * (7.0 / DAYS_PER_YEAR) * 100.0
        net_gain_7d_bps = gain_7d_bps - rebal_cost_bps
        double_cost_net_7d_bps = gain_7d_bps - 2.0 * rebal_cost_bps
        gain_30d_bps = (exp_apr - cur_apr) * (30.0 / DAYS_PER_YEAR) * 100.0
        net_gain_30d_bps = gain_30d_bps - rebal_cost_bps
        double_cost_net_30d_bps = gain_30d_bps - 2.0 * rebal_cost_bps
        daily_uplift_usd = nav * ((exp_apr - cur_apr) / 100.0) / DAYS_PER_YEAR
        payback_days = (
            round(rebal_cost_usd / daily_uplift_usd, 2)
            if daily_uplift_usd > 1e-6 and rebal_cost_usd > 0.0
            else (0.0 if rebal_cost_usd <= 1e-9 else None)
        )
        gain_to_cost = (
            round(gain_7d_bps / rebal_cost_bps, 4) if rebal_cost_bps > 1e-6 else (99.0 if gain_7d_bps > 0 else 0.0)
        )
        coin_exp: dict[str, float] = {}
        issuer_exp: dict[str, float] = {}
        for sid, row in self._by_id.items():
            w = max(0.0, float(candidate_weights.get(sid, 0.0)))
            for coin, frac in row.coin_exposures.items():
                coin_exp[coin] = coin_exp.get(coin, 0.0) + w * frac
            for issuer, frac in row.issuer_exposures.items():
                issuer_exp[issuer] = issuer_exp.get(issuer, 0.0) + w * frac
        return {
            "valid": validation.valid,
            "violations": validation.violations,
            "expected_apr_pct": round(exp_apr, 4),
            "current_apr_pct": round(cur_apr, 4),
            "excess_apr_vs_tier0_pct": round(excess_apr, 4),
            "ann_vol_pct": ann_vol_pct,
            "sharpe": sharpe,
            "sortino": sortino,
            "turnover_one_way": turnover,
            "rebalance_cost_usd": rebal_cost_usd,
            "rebalance_cost_bps": round(rebal_cost_bps, 4),
            "gross_gain_bps_7d": round(gain_7d_bps, 4),
            "expected_net_gain_bps_7d": round(net_gain_7d_bps, 4),
            "double_cost_net_gain_bps_7d": round(double_cost_net_7d_bps, 4),
            "gross_gain_bps_30d": round(gain_30d_bps, 4),
            "expected_net_gain_bps_30d": round(net_gain_30d_bps, 4),
            "double_cost_net_gain_bps_30d": round(double_cost_net_30d_bps, 4),
            "gain_to_cost_ratio": gain_to_cost,
            "payback_days": payback_days,
            "top_coin_exposure": {
                k: round(v, 5) for k, v in sorted(coin_exp.items(), key=lambda kv: -abs(kv[1]))[:5]
            },
            "issuer_exposure": {
                k: round(v, 5) for k, v in sorted(issuer_exp.items(), key=lambda kv: -abs(kv[1]))[:5]
            },
            "execution": self._execution_preview(
                candidate_weights, cost_usd=rebal_cost_usd, apr_gain_pct=exp_apr - cur_apr, payback_days=payback_days
            ),
            "validation": validation.model_dump(),
        }

    def stress_test_portfolio(
        self, candidate_weights: dict[str, float], scenario: str = "funding_flip_negative"
    ) -> dict[str, Any]:
        """Run deterministic stress scenario against candidate weights."""
        if scenario not in STRESS_SCENARIOS:
            return {"error": f"unknown_scenario:{scenario}", "supported": list(STRESS_SCENARIOS)}
        sim = self.simulate_allocation(candidate_weights)
        pnl_bps = 0.0
        dd_est_pct = 0.0
        if scenario == "funding_flip_negative":
            for sid, row in self._by_id.items():
                w = max(0.0, float(candidate_weights.get(sid, 0.0)))
                if row.asset_class == "carry_arb":
                    pnl_bps -= w * 180.0
                elif row.asset_class == "xsec_alpha":
                    pnl_bps -= w * 40.0
                elif row.asset_class == "passive_fixed":
                    pnl_bps -= w * 20.0
                elif row.asset_class == "directional":
                    pnl_bps -= w * 120.0
            dd_est_pct = max(0.0, -pnl_bps / 100.0)
        elif scenario == "vol_spike_3x":
            stressed_vol = sim["ann_vol_pct"] * 3.0
            dd_est_pct = round(stressed_vol * math.sqrt(7.0 / DAYS_PER_YEAR) * 1.5, 4)
            pnl_bps = -dd_est_pct * 100.0
        elif scenario == "top_sleeve_dd_5pct":
            active = [
                max(0.0, float(candidate_weights.get(s.sleeve_id, 0.0)))
                for s in self.packet.sleeves
                if not s.is_passive
            ]
            top_w = max(active, default=0.0)
            dd_est_pct = round(top_w * 5.0, 4)
            pnl_bps = -dd_est_pct * 100.0
        elif scenario == "cost_2x":
            pnl_bps = sim["double_cost_net_gain_bps_7d"]
            dd_est_pct = max(0.0, -pnl_bps / 100.0)
        return {
            "scenario": scenario,
            "valid": sim["valid"],
            "estimated_pnl_bps": round(pnl_bps, 4),
            "estimated_pnl_usd": round(self.packet.portfolio_nav_usd * (pnl_bps / 1e4), 2),
            "estimated_stress_dd_pct": round(dd_est_pct, 4),
        }

    def as_tool_functions(self) -> list[Callable[..., dict[str, Any]]]:
        """Return standalone typed callables suitable for LLM tool-calling and kbench."""

        def inspect_sleeve_history(sleeve_id: str, window_days: int = 30) -> dict[str, Any]:
            """Inspect historical performance, drawdown, fee drag, and stability of one sleeve."""
            return self.inspect_sleeve_history(sleeve_id, window_days)

        def compute_correlation_matrix(sleeve_ids: list[str], window_days: int = 30) -> dict[str, Any]:
            """Compute pairwise correlation matrix and effective independent bets N_eff."""
            return self.compute_correlation_matrix(sleeve_ids, window_days)

        def simulate_allocation(candidate_weights: dict[str, float]) -> dict[str, Any]:
            """Simulate expected APR, Sharpe, turnover, rebalance cost, 2x cost stress, risk validation, and execution."""
            return self.simulate_allocation(candidate_weights)

        def stress_test_portfolio(
            candidate_weights: dict[str, float], scenario: str = "funding_flip_negative"
        ) -> dict[str, Any]:
            """Stress-test candidate weights under funding flip, vol spike 3x, top sleeve DD, or cost 2x."""
            return self.stress_test_portfolio(candidate_weights, scenario)

        return [inspect_sleeve_history, compute_correlation_matrix, simulate_allocation, stress_test_portfolio]
