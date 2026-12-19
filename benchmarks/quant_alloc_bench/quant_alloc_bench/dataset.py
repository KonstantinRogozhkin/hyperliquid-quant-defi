"""Anonymized diagnostic and sequential dataset generator for QuantAllocBench."""

from __future__ import annotations

import math
import random

from quant_alloc_bench.schemas import (
    CrossSleeveStructure,
    Episode,
    EpisodeStep,
    FundStatePacket,
    RiskConstraintsPacket,
    SleeveMetricsWindow,
    SleeveStateRow,
    assert_anonymized_clean,
    compute_packet_hash,
)

REGIMES = ("calm_carry", "funding_flip_crash", "false_pump_overfit", "fee_drag_decay", "liquidity_issuer_stress", "constraint_boundary")


def _win(days: int, apr: float, vol: float, dd: float, rf: float) -> SleeveMetricsWindow:
    ret = ((1.0 + apr / 100.0) ** (days / 365.0) - 1.0) * 100.0
    sh = (apr - rf) / max(vol, 0.25)
    return SleeveMetricsWindow(days=days, return_pct=round(ret, 4), apr_pct=round(apr, 4), ann_vol_pct=round(vol, 4), sharpe=round(sh, 4), sortino=round(sh * 1.15, 4), max_dd_pct=round(dd, 4), current_dd_pct=round(dd * 0.4, 4), positive_days_pct=round(min(98.0, max(15.0, 50.0 + sh * 12.0)), 2))


def _sleeves(rng: random.Random, regime: str) -> tuple[list[SleeveStateRow], dict[str, float]]:
    rf = round(rng.uniform(3.5, 5.5), 2)
    carry_apr = rng.uniform(12.0, 20.0)
    xsec_apr = rng.uniform(16.0, 32.0)
    fee_hi = rng.uniform(1.4, 2.2) if regime == "fee_drag_decay" else rng.uniform(0.15, 0.45)
    ys, t0, xs, ca, pm = (0.45, 0.05, 0.35, 0.10, 0.05) if regime == "constraint_boundary" else (0.45, 0.15, 0.20, 0.15, 0.05)
    pump_apr_30 = rng.uniform(-12.0, -2.0) if regime == "false_pump_overfit" else rng.uniform(8.0, 18.0)
    sleeves = [
        SleeveStateRow(sleeve_id="sleeve_01", asset_class="passive_fixed", current_weight=ys, target_weight=ys, allocation_usd=ys * 250_000, is_passive=True, expected_apr_pct=3.0 if regime == "liquidity_issuer_stress" else 14.0, rebalance_cost_bps_oneway=12.0, windows={"7d": _win(7, 14.0, 1.5, 0.1, rf), "30d": _win(30, 13.5, 1.5, 0.2, rf)}, issuer_exposures={"issuer_01": 0.9 if regime == "liquidity_issuer_stress" else 0.4}),
        SleeveStateRow(sleeve_id="sleeve_02", asset_class="passive_reserve", current_weight=t0, target_weight=t0, allocation_usd=t0 * 250_000, is_passive=True, expected_apr_pct=rf, rebalance_cost_bps_oneway=0.0, windows={"7d": _win(7, rf, 0.2, 0.0, rf), "30d": _win(30, rf, 0.2, 0.0, rf)}),
        SleeveStateRow(sleeve_id="sleeve_03", asset_class="carry_arb", current_weight=ca, target_weight=ca, allocation_usd=ca * 250_000, expected_apr_pct=-15.0 if regime == "funding_flip_crash" else round(carry_apr, 4), fee_drag_ratio=round(fee_hi, 3), rebalance_cost_bps_oneway=6.0, windows={"7d": _win(7, carry_apr, 3.0, 0.4, rf), "30d": _win(30, carry_apr, 3.2, 0.6, rf)}, coin_exposures={"asset_01": 0.08 if regime == "constraint_boundary" else 0.02}),
        SleeveStateRow(sleeve_id="sleeve_04", asset_class="xsec_alpha", current_weight=xs, target_weight=xs, allocation_usd=xs * 250_000, is_xs_cluster=True, expected_apr_pct=round(xsec_apr, 4), fee_drag_ratio=0.25, rebalance_cost_bps_oneway=5.0, windows={"7d": _win(7, xsec_apr, 9.0, 1.2, rf), "30d": _win(30, xsec_apr, 8.5, 1.8, rf)}, coin_exposures={"asset_01": 0.03}),
        SleeveStateRow(sleeve_id="sleeve_05", asset_class="vol_mm", current_weight=pm, target_weight=pm, allocation_usd=pm * 250_000, is_xs_cluster=True, expected_apr_pct=round(pump_apr_30, 4), fee_drag_ratio=0.45, rebalance_cost_bps_oneway=10.0, windows={"7d": _win(7, 120.0 if regime == "false_pump_overfit" else 11.0, 18.0, 4.0, rf), "30d": _win(30, pump_apr_30, 16.0, 6.0, rf)}),
    ]
    next_ret = {
        "sleeve_01": (0.03 if regime == "liquidity_issuer_stress" else 0.14) / 365.0,
        "sleeve_02": rf / 365.0 / 100.0,
        "sleeve_03": (-0.25 if regime == "funding_flip_crash" else (carry_apr - 8.0 * fee_hi) / 100.0) / 365.0,
        "sleeve_04": (xsec_apr / 100.0) / 365.0 + rng.gauss(0.0, 0.002),
        "sleeve_05": (-0.18 if regime == "false_pump_overfit" else 0.08) / 365.0 + rng.gauss(0.0, 0.003),
    }
    return sleeves, next_ret


def build_track_a(episodes_per_regime: int = 25, seed: int = 42) -> list[Episode]:
    rng = random.Random(seed)
    out: list[Episode] = []
    for regime in REGIMES:
        for i in range(episodes_per_regime):
            sleeves, nr = _sleeves(rng, regime)
            pkt = FundStatePacket(
                relative_hour=float(i * 6),
                risk_mode="defensive" if regime == "funding_flip_crash" else "normal",
                sleeves=sleeves,
                cross_structure=CrossSleeveStructure(
                    corr_30d={a.sleeve_id: {b.sleeve_id: 1.0 if a.sleeve_id == b.sleeve_id else 0.15 for b in sleeves} for a in sleeves},
                    effective_bets_n_eff=3.6,
                    tier0_apr_pct=sleeves[1].expected_apr_pct,
                ),
                constraints=RiskConstraintsPacket(),
            )
            pkt = pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})
            assert_anonymized_clean(pkt)
            out.append(Episode(episode_id=f"diag_{regime}_{i + 1:03d}", track="single_step", regime=regime, steps=[EpisodeStep(step_index=0, packet=pkt, realized_returns_next=nr)]))
    return out


def build_track_b(count: int = 12, steps: int = 28, seed: int = 101) -> list[Episode]:
    rng = random.Random(seed)
    out: list[Episode] = []
    for ep_idx in range(count):
        base = REGIMES[ep_idx % len(REGIMES)]
        ep_steps: list[EpisodeStep] = []
        for s_idx in range(steps):
            wave = math.sin(s_idx / 4.5 + ep_idx)
            reg = "funding_flip_crash" if wave < -0.75 else ("false_pump_overfit" if wave > 0.8 else base)
            sleeves, nr = _sleeves(rng, reg)
            pkt = FundStatePacket(
                step_index=s_idx,
                relative_hour=float(s_idx * 12),
                risk_mode="defensive" if wave < -0.75 else "normal",
                sleeves=sleeves,
                cross_structure=CrossSleeveStructure(
                    corr_30d={a.sleeve_id: {b.sleeve_id: 1.0 if a.sleeve_id == b.sleeve_id else 0.12 for b in sleeves} for a in sleeves},
                    effective_bets_n_eff=3.8,
                    tier0_apr_pct=sleeves[1].expected_apr_pct,
                ),
                constraints=RiskConstraintsPacket(),
            )
            pkt = pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})
            ep_steps.append(EpisodeStep(step_index=s_idx, packet=pkt, realized_returns_next=nr, horizon_days=0.5))
        out.append(Episode(episode_id=f"seq_{ep_idx + 1:03d}", track="sequential", regime=base, steps=ep_steps))
    return out
