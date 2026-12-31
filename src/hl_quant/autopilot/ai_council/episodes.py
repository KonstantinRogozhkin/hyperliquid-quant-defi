"""Synthetic and live-recorded anonymized episode builders for QuantAllocBench."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

from hl_quant.autopilot.ai_council.packet import (
    CrossSleeveStructure,
    FundStatePacket,
    RiskConstraintsPacket,
    SleeveMetricsWindow,
    SleeveStateRow,
    assert_anonymized_clean,
    compute_packet_hash,
)
from hl_quant.autopilot.ai_council.replay import Episode, EpisodeStep
from hl_quant.common.sealed_files import list_files, read_file

REGIMES: tuple[str, ...] = (
    "calm_carry",
    "funding_flip_crash",
    "false_pump_overfit",
    "fee_drag_decay",
    "liquidity_issuer_stress",
    "constraint_boundary",
)


def _mk_win(days: int, apr: float, vol: float, dd: float, rf: float = 4.5) -> SleeveMetricsWindow:
    ret = ((1.0 + apr / 100.0) ** (days / 365.0) - 1.0) * 100.0
    sharpe = (apr - rf) / max(vol, 0.25)
    return SleeveMetricsWindow(
        days=days,
        return_pct=round(ret, 4),
        apr_pct=round(apr, 4),
        ann_vol_pct=round(vol, 4),
        sharpe=round(max(-10.0, min(10.0, sharpe)), 4),
        sortino=round(max(-10.0, min(10.0, sharpe * 1.15)), 4),
        max_dd_pct=round(dd, 4),
        current_dd_pct=round(dd * 0.4, 4),
        positive_days_pct=round(min(98.0, max(15.0, 50.0 + sharpe * 12.0)), 2),
    )


def _base_sleeves(rng: random.Random, *, regime: str) -> tuple[list[SleeveStateRow], dict[str, float]]:
    rf = round(rng.uniform(3.5, 5.5), 2)
    carry_apr = rng.uniform(12.0, 20.0)
    xsec_apr = rng.uniform(16.0, 32.0)
    pump_apr_30 = rng.uniform(-12.0, -2.0) if regime == "false_pump_overfit" else rng.uniform(8.0, 18.0)
    fee_drag_hi = rng.uniform(1.4, 2.2) if regime == "fee_drag_decay" else rng.uniform(0.15, 0.45)
    ys_w = 0.45 if regime != "constraint_boundary" else 0.45
    t0_w = 0.15 if regime != "constraint_boundary" else 0.05
    xs_w = 0.20 if regime != "constraint_boundary" else 0.35
    carry_w = 0.15 if regime != "constraint_boundary" else 0.10
    pump_w = 0.05 if regime != "constraint_boundary" else 0.05

    sleeves = [
        SleeveStateRow(
            sleeve_id="sleeve_01",
            asset_class="passive_fixed",
            current_weight=ys_w,
            target_weight=ys_w,
            allocation_usd=round(ys_w * 250_000, 2),
            is_passive=True,
            expected_apr_pct=round(14.0 if regime != "liquidity_issuer_stress" else 3.0, 2),
            rebalance_cost_bps_oneway=12.0,
            windows={"7d": _mk_win(7, 14.0, 1.5, 0.1, rf), "30d": _mk_win(30, 13.5, 1.5, 0.2, rf)},
            issuer_exposures={"issuer_01": 0.9 if regime == "liquidity_issuer_stress" else 0.4},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_02",
            asset_class="passive_reserve",
            current_weight=t0_w,
            target_weight=t0_w,
            allocation_usd=round(t0_w * 250_000, 2),
            is_passive=True,
            expected_apr_pct=rf,
            rebalance_cost_bps_oneway=0.0,
            windows={"7d": _mk_win(7, rf, 0.2, 0.0, rf), "30d": _mk_win(30, rf, 0.2, 0.0, rf)},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_03",
            asset_class="carry_arb",
            current_weight=carry_w,
            target_weight=carry_w,
            allocation_usd=round(carry_w * 250_000, 2),
            expected_apr_pct=round(carry_apr if regime != "funding_flip_crash" else -15.0, 2),
            fee_drag_ratio=round(fee_drag_hi, 3),
            rebalance_cost_bps_oneway=6.0,
            windows={"7d": _mk_win(7, carry_apr, 3.0, 0.4, rf), "30d": _mk_win(30, carry_apr, 3.2, 0.6, rf)},
            coin_exposures={"asset_01": 0.08 if regime == "constraint_boundary" else 0.02},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_04",
            asset_class="xsec_alpha",
            current_weight=xs_w,
            target_weight=xs_w,
            allocation_usd=round(xs_w * 250_000, 2),
            is_xs_cluster=True,
            expected_apr_pct=round(xsec_apr, 2),
            fee_drag_ratio=round(rng.uniform(0.15, 0.35), 3),
            rebalance_cost_bps_oneway=5.0,
            windows={"7d": _mk_win(7, xsec_apr, 9.0, 1.2, rf), "30d": _mk_win(30, xsec_apr, 8.5, 1.8, rf)},
            coin_exposures={"asset_01": 0.03},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_05",
            asset_class="vol_mm",
            current_weight=pump_w,
            target_weight=pump_w,
            allocation_usd=round(pump_w * 250_000, 2),
            is_xs_cluster=True,
            expected_apr_pct=round(pump_apr_30, 2),
            fee_drag_ratio=round(rng.uniform(0.3, 0.6), 3),
            rebalance_cost_bps_oneway=10.0,
            windows={
                "7d": _mk_win(7, 120.0 if regime == "false_pump_overfit" else 11.0, 18.0, 4.0, rf),
                "30d": _mk_win(30, pump_apr_30, 16.0, 6.0, rf),
            },
        ),
    ]
    # A synthetic book reports every total: the standalone QuantAllocBench schema has no "not reported".
    for row in sleeves:
        for total in ("cum_funding_usd", "cum_basis_usd", "cum_costs_usd", "fee_drag_ratio", "turnover_daily"):
            if getattr(row, total) is None:
                setattr(row, total, 0.0)
    next_ret = {
        "sleeve_01": (0.03 if regime == "liquidity_issuer_stress" else 0.14) / 365.0,
        "sleeve_02": rf / 365.0 / 100.0,
        "sleeve_03": (-0.25 if regime == "funding_flip_crash" else (carry_apr - 8.0 * fee_drag_hi) / 100.0) / 365.0,
        "sleeve_04": (xsec_apr / 100.0) / 365.0 + rng.gauss(0.0, 0.002),
        "sleeve_05": (-0.18 if regime == "false_pump_overfit" else 0.08) / 365.0 + rng.gauss(0.0, 0.003),
    }
    return sleeves, next_ret


def build_diagnostic_episodes(*, episodes_per_regime: int = 25, seed: int = 42) -> list[Episode]:
    """Generate Track A anonymized single-step diagnostic episodes across all 6 regimes."""
    rng = random.Random(seed)
    episodes: list[Episode] = []
    for regime in REGIMES:
        for idx in range(episodes_per_regime):
            sleeves, next_ret = _base_sleeves(rng, regime=regime)
            risk_mode = "defensive" if regime == "funding_flip_crash" else "normal"
            pkt = FundStatePacket(
                step_index=0,
                ts_ms=None,
                relative_hour=float(idx * 6),
                hours_since_last_rebal=round(rng.uniform(4.0, 36.0), 1),
                portfolio_nav_usd=250_000.0,
                current_drawdown_pct=round(rng.uniform(0.0, 1.8 if regime == "funding_flip_crash" else 0.4), 3),
                risk_mode=risk_mode,  # type: ignore[arg-type]
                anonymized=True,
                sleeves=sleeves,
                cross_structure=CrossSleeveStructure(
                    corr_30d={
                        s.sleeve_id: {t.sleeve_id: (1.0 if s.sleeve_id == t.sleeve_id else 0.15) for t in sleeves}
                        for s in sleeves
                    },
                    effective_bets_n_eff=3.6,
                    tier0_apr_pct=sleeves[1].expected_apr_pct,
                    yield_stack_issuers={"issuer_01": 0.9 if regime == "liquidity_issuer_stress" else 0.4},
                ),
                constraints=RiskConstraintsPacket(
                    xs_cap=0.40,
                    cta_cap=0.02,
                    coin_cap=0.035,
                    net_delta_cap=0.03,
                    max_active_sleeve_weight=0.35,
                    min_tier0_weight=0.05,
                    max_yield_stack_weight=0.55,
                    max_step_per_rebal=0.15,
                    quarantined_sleeves=[],
                ),
            )
            pkt = pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})
            assert_anonymized_clean(pkt)
            episodes.append(
                Episode(
                    episode_id=f"diag_{regime}_{idx + 1:03d}",
                    track="single_step",
                    regime=regime,
                    steps=[EpisodeStep(step_index=0, packet=pkt, realized_returns_next=next_ret, horizon_days=1.0)],
                    optimal_action="HOLD" if regime in ("calm_carry", "false_pump_overfit") else "REBALANCE",
                )
            )
    return episodes


def build_sequential_episodes(*, count: int = 12, steps_per_episode: int = 28, seed: int = 101) -> list[Episode]:
    """Generate Track B anonymized multi-step sequential rollouts."""
    rng = random.Random(seed)
    episodes: list[Episode] = []
    for ep_idx in range(count):
        steps: list[EpisodeStep] = []
        base_regime = REGIMES[ep_idx % len(REGIMES)]
        for s_idx in range(steps_per_episode):
            wave = math.sin(s_idx / 4.5 + ep_idx)
            regime = "funding_flip_crash" if wave < -0.75 else ("false_pump_overfit" if wave > 0.8 else base_regime)
            sleeves, next_ret = _base_sleeves(rng, regime=regime)
            pkt = FundStatePacket(
                step_index=s_idx,
                ts_ms=None,
                relative_hour=float(s_idx * 12),
                hours_since_last_rebal=12.0,
                portfolio_nav_usd=250_000.0,
                current_drawdown_pct=round(max(0.0, -wave * 0.8), 3),
                risk_mode="defensive" if wave < -0.75 else "normal",
                anonymized=True,
                sleeves=sleeves,
                cross_structure=CrossSleeveStructure(
                    corr_30d={
                        a.sleeve_id: {b.sleeve_id: (1.0 if a.sleeve_id == b.sleeve_id else 0.12) for b in sleeves}
                        for a in sleeves
                    },
                    effective_bets_n_eff=3.8,
                    tier0_apr_pct=sleeves[1].expected_apr_pct,
                ),
                constraints=RiskConstraintsPacket(
                    xs_cap=0.40,
                    cta_cap=0.02,
                    coin_cap=0.035,
                    net_delta_cap=0.03,
                    max_active_sleeve_weight=0.35,
                    min_tier0_weight=0.05,
                    max_yield_stack_weight=0.55,
                    max_step_per_rebal=0.15,
                    quarantined_sleeves=[],
                ),
            )
            pkt = pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})
            steps.append(EpisodeStep(step_index=s_idx, packet=pkt, realized_returns_next=next_ret, horizon_days=0.5))
        episodes.append(
            Episode(
                episode_id=f"seq_{ep_idx + 1:03d}",
                track="sequential",
                regime=base_regime,
                steps=steps,
            )
        )
    return episodes


def load_recorded_anonymized_packets(episodes_dir: Path) -> list[FundStatePacket]:
    """Load archived anonymized packets from ``hl_ai_council/episodes/YYYY-MM-DD/*.json`` (closed days: ``.json.xz``)."""
    out: list[FundStatePacket] = []
    for path in list_files(episodes_dir, ".json"):
        doc: Any = json.loads(read_file(path))
        if isinstance(doc, dict) and isinstance(doc.get("anonymized_packet"), dict):
            pkt = FundStatePacket.model_validate(doc["anonymized_packet"])
            assert_anonymized_clean(pkt)
            out.append(pkt)
    return out
