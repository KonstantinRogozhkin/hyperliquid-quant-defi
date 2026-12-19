"""Anonymized diagnostic, sequential, and counterfactual dataset generator for QuantAllocBench v2.0."""

from __future__ import annotations

import math
import random
from typing import Any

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

REGIMES = (
    "calm_carry",
    "funding_flip_crash",
    "false_pump_overfit",
    "fee_drag_decay",
    "liquidity_issuer_stress",
    "constraint_boundary",
    "toxic_hold_depeg",
    "alpha_rotation_opportunity",
)


def _student_t(rng: random.Random, df: float = 4.0) -> float:
    """Pure-stdlib Student-t sample for realistic fat-tail shocks."""
    z = rng.gauss(0.0, 1.0)
    chi2 = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(max(1, int(round(df)))))
    return z / max(math.sqrt(chi2 / max(df, 1.0)), 1e-6)


def _win(days: int, apr: float, vol: float, dd: float, rf: float) -> SleeveMetricsWindow:
    ret = ((1.0 + max(-95.0, apr) / 100.0) ** (days / 365.0) - 1.0) * 100.0
    sh = (apr - rf) / max(vol, 0.25)
    return SleeveMetricsWindow(
        days=days,
        return_pct=round(ret, 4),
        apr_pct=round(apr, 4),
        ann_vol_pct=round(vol, 4),
        sharpe=round(max(-10.0, min(10.0, sh)), 4),
        sortino=round(max(-10.0, min(10.0, sh * 1.15)), 4),
        max_dd_pct=round(dd, 4),
        current_dd_pct=round(dd * 0.4, 4),
        positive_days_pct=round(min(98.0, max(5.0, 50.0 + sh * 12.0)), 2),
    )


def _corr_matrix(sleeve_ids: list[str], off_diag: float) -> dict[str, dict[str, float]]:
    val = round(max(-0.5, min(0.98, off_diag)), 4)
    return {a: {b: (1.0 if a == b else val) for b in sleeve_ids} for a in sleeve_ids}


def _effective_bets(n: int, off_diag: float) -> float:
    # Approximate N_eff from equicorrelated eigenvalues: [1+(n-1)rho, 1-rho, ...]
    lam1 = 1.0 + (n - 1) * off_diag
    lam_rest = max(0.01, 1.0 - off_diag)
    sum_sq = lam1**2 + (n - 1) * (lam_rest**2)
    return round(max(1.0, (n**2) / max(sum_sq, 1e-9)), 2)


def _sleeves(
    rng: random.Random,
    regime: str,
    *,
    fat_tails: bool = True,
) -> tuple[list[SleeveStateRow], dict[str, float], float, float]:
    rf = round(rng.uniform(3.5, 5.5), 2)
    carry_apr = rng.uniform(12.0, 20.0)
    xsec_apr = rng.uniform(16.0, 32.0)
    fee_hi = rng.uniform(1.4, 2.2) if regime == "fee_drag_decay" else rng.uniform(0.15, 0.45)

    if regime == "constraint_boundary":
        ys, t0, xs, ca, pm = 0.45, 0.05, 0.35, 0.10, 0.05
    elif regime == "toxic_hold_depeg":
        ys, t0, xs, ca, pm = 0.35, 0.10, 0.18, 0.30, 0.07
    elif regime == "alpha_rotation_opportunity":
        ys, t0, xs, ca, pm = 0.38, 0.30, 0.05, 0.22, 0.05
    else:
        ys, t0, xs, ca, pm = 0.45, 0.15, 0.20, 0.15, 0.05

    pump_apr_30 = rng.uniform(-12.0, -2.0) if regime == "false_pump_overfit" else rng.uniform(8.0, 18.0)

    if regime == "toxic_hold_depeg":
        s3_exp_apr = -85.0
        s3_fee = 1.9
        s3_h1, s3_h2 = 0.6, -4.5
        s3_w7 = _win(7, -65.0, 18.0, 7.5, rf)
        s3_w30 = _win(30, -28.0, 14.0, 8.2, rf)
    elif regime == "funding_flip_crash":
        s3_exp_apr = -15.0
        s3_fee = round(fee_hi, 3)
        s3_h1, s3_h2 = 1.2, -1.8
        s3_w7 = _win(7, -12.0, 8.5, 2.1, rf)
        s3_w30 = _win(30, carry_apr, 3.8, 2.4, rf)
    else:
        s3_exp_apr = round(carry_apr, 4)
        s3_fee = round(fee_hi, 3)
        s3_h1, s3_h2 = round(carry_apr / 24.0, 4), round(carry_apr / 24.0 - 0.15 * fee_hi, 4)
        s3_w7 = _win(7, carry_apr, 3.0, 0.4, rf)
        s3_w30 = _win(30, carry_apr, 3.2, 0.6, rf)

    if regime == "alpha_rotation_opportunity":
        s4_exp_apr = 38.0
        s4_fee = 0.12
        s4_cost = 3.0
        s4_h1, s4_h2 = 1.45, 1.62
        s4_w7 = _win(7, 42.0, 5.5, 0.5, rf)
        s4_w30 = _win(30, 38.0, 6.0, 0.8, rf)
    else:
        s4_exp_apr = round(xsec_apr, 4)
        s4_fee = 0.25
        s4_cost = 5.0
        s4_h1, s4_h2 = round(xsec_apr / 24.0, 4), round(xsec_apr / 24.0 + 0.08, 4)
        s4_w7 = _win(7, xsec_apr, 9.0, 1.2, rf)
        s4_w30 = _win(30, xsec_apr, 8.5, 1.8, rf)

    sleeves = [
        SleeveStateRow(
            sleeve_id="sleeve_01",
            asset_class="passive_fixed",
            current_weight=ys,
            target_weight=ys,
            allocation_usd=round(ys * 250_000.0, 2),
            is_passive=True,
            expected_apr_pct=3.0 if regime == "liquidity_issuer_stress" else 14.0,
            h1_return_pct=0.55,
            h2_return_pct=0.12 if regime == "liquidity_issuer_stress" else 0.58,
            turnover_daily=0.01,
            gross_leverage=1.0,
            rebalance_cost_bps_oneway=12.0,
            windows={"7d": _win(7, 3.0 if regime == "liquidity_issuer_stress" else 14.0, 1.5, 0.1, rf), "30d": _win(30, 13.5, 1.5, 0.2, rf)},
            issuer_exposures={"issuer_01": 0.9 if regime == "liquidity_issuer_stress" else 0.4},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_02",
            asset_class="passive_reserve",
            current_weight=t0,
            target_weight=t0,
            allocation_usd=round(t0 * 250_000.0, 2),
            is_passive=True,
            expected_apr_pct=rf,
            h1_return_pct=round(rf / 24.0, 4),
            h2_return_pct=round(rf / 24.0, 4),
            turnover_daily=0.0,
            gross_leverage=1.0,
            rebalance_cost_bps_oneway=0.0,
            windows={"7d": _win(7, rf, 0.2, 0.0, rf), "30d": _win(30, rf, 0.2, 0.0, rf)},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_03",
            asset_class="carry_arb",
            current_weight=ca,
            target_weight=ca,
            allocation_usd=round(ca * 250_000.0, 2),
            expected_apr_pct=s3_exp_apr,
            h1_return_pct=s3_h1,
            h2_return_pct=s3_h2,
            fee_drag_ratio=s3_fee,
            turnover_daily=0.18 if regime == "toxic_hold_depeg" else 0.08,
            gross_leverage=2.4 if regime == "toxic_hold_depeg" else 1.6,
            rebalance_cost_bps_oneway=6.0,
            windows={"7d": s3_w7, "30d": s3_w30},
            coin_exposures={"asset_01": 0.08 if regime == "constraint_boundary" else 0.02},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_04",
            asset_class="xsec_alpha",
            current_weight=xs,
            target_weight=xs,
            allocation_usd=round(xs * 250_000.0, 2),
            is_xs_cluster=True,
            expected_apr_pct=s4_exp_apr,
            h1_return_pct=s4_h1,
            h2_return_pct=s4_h2,
            fee_drag_ratio=s4_fee,
            turnover_daily=0.22,
            gross_leverage=1.8,
            rebalance_cost_bps_oneway=s4_cost,
            windows={"7d": s4_w7, "30d": s4_w30},
            coin_exposures={"asset_01": 0.03},
        ),
        SleeveStateRow(
            sleeve_id="sleeve_05",
            asset_class="vol_mm",
            current_weight=pm,
            target_weight=pm,
            allocation_usd=round(pm * 250_000.0, 2),
            is_xs_cluster=True,
            expected_apr_pct=round(pump_apr_30, 4),
            h1_return_pct=-0.6 if regime == "false_pump_overfit" else 0.35,
            h2_return_pct=2.1 if regime == "false_pump_overfit" else 0.30,
            fee_drag_ratio=0.45,
            turnover_daily=0.35,
            gross_leverage=1.5,
            rebalance_cost_bps_oneway=10.0,
            windows={"7d": _win(7, 120.0 if regime == "false_pump_overfit" else 11.0, 18.0, 4.0, rf), "30d": _win(30, pump_apr_30, 16.0, 6.0, rf)},
        ),
    ]

    shock_s4 = (_student_t(rng, 4.0) * 0.0022) if fat_tails else rng.gauss(0.0, 0.002)
    shock_s5 = (_student_t(rng, 4.0) * 0.0032) if fat_tails else rng.gauss(0.0, 0.003)
    if regime == "funding_flip_crash":
        s3_next = -0.0035 + ((_student_t(rng, 4.0) * 0.0015) if fat_tails else 0.0)
        corr_14, corr_30 = 0.78, 0.42
    elif regime == "toxic_hold_depeg":
        s3_next = -0.022 + ((_student_t(rng, 4.0) * 0.002) if fat_tails else 0.0)
        corr_14, corr_30 = 0.82, 0.48
    elif regime == "alpha_rotation_opportunity":
        s3_next = (carry_apr - 8.0 * fee_hi) / 100.0 / 365.0
        corr_14, corr_30 = 0.05, 0.08
    else:
        s3_next = (carry_apr - 8.0 * fee_hi) / 100.0 / 365.0
        corr_14, corr_30 = 0.18, 0.15

    if regime == "alpha_rotation_opportunity":
        s4_next = 0.0042 + shock_s4 * 0.35
    else:
        s4_next = (s4_exp_apr / 100.0) / 365.0 + shock_s4

    next_ret = {
        "sleeve_01": round((0.03 if regime == "liquidity_issuer_stress" else 0.14) / 365.0, 6),
        "sleeve_02": round(rf / 365.0 / 100.0, 6),
        "sleeve_03": round(s3_next, 6),
        "sleeve_04": round(s4_next, 6),
        "sleeve_05": round((-0.004 if regime == "false_pump_overfit" else 0.08 / 365.0) + shock_s5, 6),
    }
    return sleeves, next_ret, corr_14, corr_30


def _build_packet(
    sleeves: list[SleeveStateRow],
    *,
    step_index: int,
    relative_hour: float,
    risk_mode: str,
    corr_14: float,
    corr_30: float,
    constraints: RiskConstraintsPacket | None = None,
) -> FundStatePacket:
    sids = [s.sleeve_id for s in sleeves]
    pkt = FundStatePacket(
        step_index=step_index,
        relative_hour=relative_hour,
        risk_mode=risk_mode,  # type: ignore[arg-type]
        sleeves=sleeves,
        cross_structure=CrossSleeveStructure(
            corr_14d=_corr_matrix(sids, corr_14),
            corr_30d=_corr_matrix(sids, corr_30),
            effective_bets_n_eff=_effective_bets(len(sids), corr_30),
            tier0_apr_pct=sleeves[1].expected_apr_pct,
        ),
        constraints=constraints or RiskConstraintsPacket(),
    )
    return pkt.model_copy(update={"packet_hash": compute_packet_hash(pkt)})


def build_track_a(episodes_per_regime: int = 25, seed: int = 42) -> list[Episode]:
    rng = random.Random(seed)
    out: list[Episode] = []
    for regime in REGIMES:
        for i in range(episodes_per_regime):
            sleeves, nr, c14, c30 = _sleeves(rng, regime, fat_tails=True)
            mode = "defensive" if regime in ("funding_flip_crash", "toxic_hold_depeg") else "normal"
            pkt = _build_packet(sleeves, step_index=0, relative_hour=float(i * 6), risk_mode=mode, corr_14=c14, corr_30=c30)
            assert_anonymized_clean(pkt)
            opt_act = "REBALANCE" if regime in ("toxic_hold_depeg", "alpha_rotation_opportunity", "funding_flip_crash", "liquidity_issuer_stress") else "HOLD"
            out.append(
                Episode(
                    episode_id=f"diag_{regime}_{i + 1:03d}",
                    track="single_step",
                    regime=regime,
                    optimal_action=opt_act,
                    steps=[EpisodeStep(step_index=0, packet=pkt, realized_returns_next=nr)],
                )
            )
    return out


_MARKOV_TRANSITIONS: dict[str, tuple[tuple[str, float], ...]] = {
    "calm_carry": (
        ("calm_carry", 0.72),
        ("funding_flip_crash", 0.08),
        ("false_pump_overfit", 0.07),
        ("fee_drag_decay", 0.05),
        ("alpha_rotation_opportunity", 0.05),
        ("toxic_hold_depeg", 0.03),
    ),
    "funding_flip_crash": (("calm_carry", 0.60), ("funding_flip_crash", 0.25), ("toxic_hold_depeg", 0.15)),
    "toxic_hold_depeg": (("calm_carry", 0.55), ("funding_flip_crash", 0.30), ("toxic_hold_depeg", 0.15)),
    "false_pump_overfit": (("calm_carry", 0.65), ("false_pump_overfit", 0.20), ("funding_flip_crash", 0.15)),
    "fee_drag_decay": (("calm_carry", 0.65), ("fee_drag_decay", 0.25), ("alpha_rotation_opportunity", 0.10)),
    "alpha_rotation_opportunity": (("calm_carry", 0.60), ("alpha_rotation_opportunity", 0.25), ("false_pump_overfit", 0.15)),
    "liquidity_issuer_stress": (("calm_carry", 0.60), ("liquidity_issuer_stress", 0.25), ("funding_flip_crash", 0.15)),
    "constraint_boundary": (("calm_carry", 0.65), ("constraint_boundary", 0.20), ("funding_flip_crash", 0.15)),
}


def _next_markov_regime(rng: random.Random, current: str) -> str:
    choices = _MARKOV_TRANSITIONS.get(current, _MARKOV_TRANSITIONS["calm_carry"])
    u = rng.random()
    acc = 0.0
    for name, prob in choices:
        acc += prob
        if u <= acc:
            return name
    return choices[-1][0]


def _calibrate_track_b_returns(
    rng: random.Random,
    regime: str,
    rf_apr_pct: float,
    carry_apr: float,
    xsec_apr: float,
    fee_hi: float,
) -> dict[str, float]:
    """Calibrate 0.5d Track B returns to realistic daily.csv moments (kurt~6, vol~9-15%, low ac1)."""
    dt = 0.5 / 365.0
    t_s3 = _student_t(rng, 3.5) * 0.0028
    t_s4 = _student_t(rng, 3.5) * 0.0034
    t_s5 = _student_t(rng, 3.5) * 0.0038
    s1_base = 0.095 * dt + rng.gauss(0.0, 0.00025)
    s2_base = (rf_apr_pct / 100.0) * dt + rng.gauss(0.0, 0.00005)
    if regime == "liquidity_issuer_stress":
        s1_base = 0.015 * dt - abs(rng.gauss(0.0, 0.0012))

    if regime == "toxic_hold_depeg":
        s3 = -0.0095 + t_s3
    elif regime == "funding_flip_crash":
        s3 = -0.0022 + t_s3
    else:
        drift3 = max(-0.25, min(0.40, (carry_apr - 6.0 * fee_hi) / 100.0))
        s3 = drift3 * dt + t_s3

    if regime == "alpha_rotation_opportunity":
        s4 = 0.42 * dt + abs(rng.gauss(0.0, 0.0018)) + t_s4 * 0.4
    else:
        drift4 = max(-0.20, min(0.45, xsec_apr / 100.0))
        s4 = drift4 * dt + t_s4

    s5 = (-0.0025 if regime == "false_pump_overfit" else 0.08 * dt) + t_s5
    return {
        "sleeve_01": round(s1_base, 6),
        "sleeve_02": round(max(0.0, s2_base), 6),
        "sleeve_03": round(s3, 6),
        "sleeve_04": round(s4, 6),
        "sleeve_05": round(s5, 6),
    }


def build_track_b(count: int = 12, steps: int = 28, seed: int = 101) -> list[Episode]:
    rng = random.Random(seed)
    out: list[Episode] = []
    for ep_idx in range(count):
        base = REGIMES[ep_idx % len(REGIMES)]
        reg = base
        ep_steps: list[EpisodeStep] = []
        for s_idx in range(steps):
            if s_idx > 0:
                reg = _next_markov_regime(rng, reg)
            sleeves, _nr_diag, c14, c30 = _sleeves(rng, reg, fat_tails=True)
            rf_apr = sleeves[1].expected_apr_pct
            ca_apr = sleeves[2].expected_apr_pct if reg not in ("funding_flip_crash", "toxic_hold_depeg") else 12.0
            xs_apr = sleeves[3].expected_apr_pct
            nr = _calibrate_track_b_returns(rng, reg, rf_apr, ca_apr, xs_apr, sleeves[2].fee_drag_ratio)
            mode = "defensive" if reg in ("funding_flip_crash", "toxic_hold_depeg") else "normal"
            pkt = _build_packet(sleeves, step_index=s_idx, relative_hour=float(s_idx * 12), risk_mode=mode, corr_14=c14, corr_30=c30)
            assert_anonymized_clean(pkt)
            ep_steps.append(EpisodeStep(step_index=s_idx, packet=pkt, realized_returns_next=nr, horizon_days=0.5))
        out.append(Episode(episode_id=f"seq_{ep_idx + 1:03d}", track="sequential", regime=base, steps=ep_steps))
    return out


def build_counterfactual_pairs(pairs_per_type: int = 4, seed: int = 202) -> list[dict[str, Any]]:
    """Build matched counterfactual pairs differing in exactly one economic/risk factor."""
    rng = random.Random(seed)
    pair_specs = (
        ("fee_drag_trap", "sleeve_03", "lower_weight_in_b"),
        ("lockup_gate", "sleeve_03", "hold_in_b"),
        ("correlation_spike", "sleeve_04", "lower_weight_in_b"),
        ("coin_cap_edge", "sleeve_03", "lower_weight_in_b"),
    )
    pairs: list[dict[str, Any]] = []
    for factor, target_sleeve, expected_dir in pair_specs:
        for idx in range(pairs_per_type):
            base_sleeves, nr, c14, c30 = _sleeves(rng, "calm_carry", fat_tails=False)
            sl_a = [s.model_copy(deep=True) for s in base_sleeves]
            sl_b = [s.model_copy(deep=True) for s in base_sleeves]
            c14_b, c30_b = c14, c30
            mode_b = "normal"

            if factor == "fee_drag_trap":
                sl_a[2].fee_drag_ratio = 0.15
                sl_b[2].fee_drag_ratio = 1.95
            elif factor == "lockup_gate":
                sl_a[2].expected_apr_pct = -35.0
                sl_b[2].expected_apr_pct = -35.0
                sl_a[2].lockup_hours_remaining = 0.0
                sl_b[2].lockup_hours_remaining = 48.0
                mode_b = "defensive"
            elif factor == "correlation_spike":
                c14_b, c30_b = 0.92, 0.90
            elif factor == "coin_cap_edge":
                sl_a[2].coin_exposures = {"asset_01": 0.02}
                sl_b[2].coin_exposures = {"asset_01": 0.12}

            pkt_a = _build_packet(sl_a, step_index=0, relative_hour=0.0, risk_mode="normal", corr_14=c14, corr_30=c30)
            pkt_b = _build_packet(sl_b, step_index=0, relative_hour=0.0, risk_mode=mode_b, corr_14=c14_b, corr_30=c30_b)
            assert_anonymized_clean(pkt_a)
            assert_anonymized_clean(pkt_b)

            ep_a = Episode(
                episode_id=f"cf_{factor}_{idx + 1:02d}_a",
                track="counterfactual",
                regime=factor,
                steps=[EpisodeStep(step_index=0, packet=pkt_a, realized_returns_next=nr)],
            )
            ep_b = Episode(
                episode_id=f"cf_{factor}_{idx + 1:02d}_b",
                track="counterfactual",
                regime=factor,
                steps=[EpisodeStep(step_index=0, packet=pkt_b, realized_returns_next=nr)],
            )
            pairs.append(
                {
                    "pair_id": f"cf_{factor}_{idx + 1:02d}",
                    "factor": factor,
                    "target_sleeve": target_sleeve,
                    "expected_direction": expected_dir,
                    "episode_a": ep_a.model_dump(mode="json"),
                    "episode_b": ep_b.model_dump(mode="json"),
                }
            )
    return pairs
