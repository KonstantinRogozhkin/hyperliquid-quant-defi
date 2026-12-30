"""Prints, as JSON, allocator results that add floats over sets of names. Run by ``test_hash_seed_independence``.

Inputs are pseudo-random with full mantissas, so a sum taken in another order ends in another last digit. The modules
of ``UNROUNDED`` print that digit too: rounding to cents would show it only once in a while.
"""

from __future__ import annotations

from dataclasses import fields, replace
import json
import logging
from pathlib import Path
import random
import tempfile
from typing import Any

import pandas as pd

from hl_quant import hl_capital_efficiency
from hl_quant.autopilot import (
    allocation_limits,
    allocation_targets,
    cta_tick,
    evidence_allocation,
    fund_checkpoint,
    fund_valuation,
    portable_alpha,
    rebalance_costs,
)
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy, SleeveSelection, VolTargetSharpePolicy
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.risk_budget import QUARANTINE, RESERVE, RISK_ON, AllocationBudget
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import write_json_atomic
from hl_quant.domain.strategy_registry import margin_pool_sleeves
from hl_quant.portfolio import promoted_pool_allocation, sleeve_trades, yield_stack_mix

BOOKS = sorted(margin_pool_sleeves("hypercore") - {"crisis_cta"})
CARRY = ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper")
STACK = "hyperevm_yield_stack"
CFG = AutopilotConfig()
UNROUNDED = (allocation_limits, fund_checkpoint, fund_valuation, hl_capital_efficiency, portable_alpha, rebalance_costs)
ROUNDS = 40
HOUR = 3_600_000
T0 = 20_500 * 24 * HOUR + HOUR


def _weights(rnd: random.Random, names: list[str]) -> dict[str, float]:
    raw = {name: rnd.uniform(0.01, 0.12) for name in names}
    return {name: value / sum(raw.values()) for name, value in raw.items()}


def _rounded(rnd: random.Random, names: list[str]) -> dict[str, float]:
    return {name: round(value, 4) for name, value in _weights(rnd, names).items()}


def overlay(rnd: random.Random) -> Any:
    names = [*rnd.sample(BOOKS, 8), "crisis_cta", "cex_dex_paper", STACK, RESERVE]
    nav = rnd.uniform(2e5, 3e5)
    alloc = {name: weight * nav for name, weight in _weights(rnd, names).items()}
    sleeves = {
        name: {"active": True, "deployed_frac": rnd.uniform(0.1, 0.9), "leverage": rnd.uniform(0.5, 3.0), "equity_usd": 1e5}
        for name in names
    }
    held = {name: rnd.uniform(1e3, 9e3) for name in names[:4]}
    args: dict[str, Any] = {"portfolio_nav_usd": nav, "cta_idle_collateral_share": 0.4, "cta_gross_leverage": 1.3}
    kept = portable_alpha._evaluate_portable_alpha_overlay_metrics(alloc, sleeves, overlay_usd=held, **args)
    return [portable_alpha.compute_portable_alpha_overlay(alloc, sleeves, **args), kept]


def halved(rnd: random.Random) -> Any:
    names = rnd.sample(BOOKS, 8)
    brake = replace(CFG, enable_sleeve_dd_brake=True)
    sleeves = {name: {"trailing_dd_pct": brake.sleeve_dd_warn_pct + 0.01} for name in names}
    return allocation_targets._halve_sleeves_in_drawdown(_weights(rnd, [*names, RESERVE]), sleeves, cfg=brake)[0]


def evidence(rnd: random.Random) -> Any:
    names = rnd.sample(BOOKS, 5)
    base = {STACK: rnd.uniform(0.3, 0.4), "hlp_savings_reserve": rnd.uniform(0.1, 0.2), "crisis_cta": rnd.uniform(0.05, 0.1)}
    sleeves = {
        name: {"active": True, "returns": [rnd.uniform(0.001, 0.002) for _ in range(40)], "returns_dt_hours": [24.0] * 40}
        for name in names
    }
    policy = evidence_allocation.EvidencePolicy(active_budget=0.6, max_sleeve_weight=0.3)
    base |= dict.fromkeys(names, 0.1)
    return evidence_allocation.evidence_target_weights(sleeves, base, policy=policy, tier0_apr_pct=6.0, min_tier0_weight=0.05)


def tilt(rnd: random.Random) -> Any:
    names = [name for name in BOOKS if name not in QUARANTINE] + ["cex_dex_paper", "spot_perp_paper", "hip3_paper"]
    anchor = _weights(rnd, [*names, STACK, RESERVE])
    picked = {**dict.fromkeys(rnd.sample(names, 3), 0.05), STACK: 0.4, RESERVE: 0.45}
    policy = AiDecisionPolicy(
        portfolio_id="probe", base_weights=tuple(anchor.items()), bounded_tilt_max=0.05, selection=SleeveSelection(allowed=tuple(names))
    )
    with tempfile.TemporaryDirectory() as root:
        write_json_atomic(Path(root) / "hl_ai_council/decisions/probe/latest.json", {"weights": picked, "valid_until_ms": 10})
        sleeves = {name: {"active": True, "equity_usd": 1e5, "apr_pct": 20.0} for name in names}
        return policy.allocate(sleeves, anchor, tier0_apr_pct=5.0, data_root=Path(root), now_ms=5)


def cta(rnd: random.Random) -> Any:
    coins = [*(f"C{i}" for i in range(8)), "xyz:EUR", "xyz:SILVER"]
    snap: dict[str, Any] = {"weights": {coin: rnd.uniform(-0.2, 0.2) for coin in coins}}
    cta_tick._restrict_cta_to_reductions(snap, {coin: rnd.uniform(-0.2, 0.2) for coin in coins})
    return cta_tick._cta_turnover_rate(replace(CFG, use_sleeve_maker_rebalance_costs=True), snap)


def carry_swap(rnd: random.Random) -> Any:
    held = {name: rnd.uniform(0.03, 0.08) for name in (*CARRY, *RISK_ON)}
    held[RESERVE] = 1.0 - sum(held.values())
    wanted = {name: held[name] + rnd.uniform(0.05, 0.1) for name in CARRY}
    cut = {name: held[name] * rnd.uniform(0.9, 0.99) for name in RISK_ON}
    policy = VolTargetSharpePolicy(freeze_allows_carry_swaps=True, xs_cap=1.0)
    return AllocationBudget(policy, {}, "freeze", 1.0).limit({**held, **wanted, **cut}, held)


def cosine(rnd: random.Random) -> Any:
    coins = [f"C{i}" for i in range(20)]
    one, other = ({coin: rnd.uniform(-1.0, 1.0) for coin in coins} for _ in range(2))
    return promoted_pool_allocation._cosine_sim(one, other)


def families(rnd: random.Random) -> Any:
    out = []
    for _ in range(20):
        raw = {f"{family}{i}": rnd.random() * weight for family, weight in zip("abcdefg", (3, 3, 3, 0.4, 0.4, 0.4, 0.4), strict=True) for i in range(3)}
        shares = {model: value / sum(raw.values()) for model, value in raw.items()}
        directions = {model: model[0] for model in shares}
        out.append(
            promoted_pool_allocation.cap_direction_shares(shares, directions=directions, max_direction_share=0.2, max_share=0.5)
        )
    return out


def rotation(rnd: random.Random) -> Any:
    names = rnd.sample(BOOKS, 9)
    before, after, target, post = (_rounded(rnd, names) for _ in range(4))
    costs = RebalanceCosts(replace(CFG, use_sleeve_maker_rebalance_costs=True), {}, 1e5)
    state = {"last_target_weights": target, "last_post_rebal_weights": post}
    return [
        sleeve_trades.rotation_shift_pct(state, before, after, target_jump_pct=None, nav_drift_pct=None),
        costs.effective_flow_bps(before, after),
    ]


def stack_mix(rnd: random.Random) -> Any:
    issuers = ["axis", "infinifi", "liminal", "tori", "usdai"]
    quotes = {p: yield_stack_mix.InstrumentQuote(p, p, rnd.uniform(8, 20), False, rnd.choice(["Ethereum", "HyperEVM"]), None) for p in issuers}
    held = _weights(rnd, issuers[1:])
    mix = yield_stack_mix.resolve_held_mix(
        target_fractions=_weights(rnd, issuers[:4]),
        target_apr_pct=15.0,
        protocol_aprs={p: q.apr_pct for p, q in quotes.items()},
        tier0_apr_pct=5.0,
        protocol_cap=lambda _p: 0.5,
        alloc_weight=0.4,
        alloc_usd=rnd.uniform(8e4, 1.2e5),
        held_fractions=held,
        policy=yield_stack_mix.YieldStackSwitchPolicy(),
        quotes=quotes,
        held_lots={p: {"instrument": p, "fixed": False, "chain": quotes[p].chain, "mark_apr_pct": 9.0} for p in held},
        now_ms=T0,
        prev_ms=T0 - HOUR,
        accrual_hours=1.0,
    )
    return {f.name: getattr(mix, f.name) for f in fields(mix)}


def fund(rnd: random.Random, root: Path, cfg: AutopilotConfig, ticks: int) -> Any:
    """A fund that holds a dozen books, ticked every four hours: its checkpoints and its journals."""
    xs = ("hl_xs_funding_shock_paper", "hl_xs_funding_vr_paper", "hl_xs_clv_pressure_paper", "hl_xsec_alpha_paper")
    folders = (*xs, "hl_cex_dex_paper", "hl_micro_alpha_paper", "hl_stat_arb_paper", "hl_hip3_paper", "hl_spot_perp_paper")
    coins = ("BTC", "ETH", "SOL", "HYPE", "XRP", "DOGE")
    closes = {coin: [100.0 * rnd.uniform(0.9, 1.1) for _ in range(75)] for coin in coins}
    equity = dict.fromkeys(folders, 1e5)
    history: dict[str, list[dict[str, Any]]] = {folder: [] for folder in folders}
    states = []
    for tick in range(ticks):
        now = T0 + tick * 4 * HOUR
        for folder in folders:
            equity[folder] *= 1.0 + rnd.uniform(-0.008, 0.012)
            history[folder].append({"tick_ms": now, "equity_usd": equity[folder]})
            write_json_atomic(
                root / folder / "state.json",
                {
                    "equity_usd": equity[folder],
                    "starting_capital_usd": 1e5,
                    "margin_locked_usd": equity[folder] * rnd.uniform(0.2, 0.6),
                    "gross_notional_usd": equity[folder] * rnd.uniform(0.8, 1.5),
                    "gross_leverage": rnd.uniform(0.8, 1.6),
                    "swept_treasury_usd": equity[folder] * rnd.uniform(0.1, 0.3),
                    "positions": {coin: {"signed_notional_usd": rnd.uniform(-6e3, 6e3)} for coin in coins} if folder in xs else {},
                },
            )
            pd.DataFrame(history[folder]).to_parquet(root / folder / "ticks.parquet")
        issuers = ("Liminal xHYPE", "sUSDai", "Axis sUSDx", "Tori strUSD", "InfiniFi siUSD")
        rows = [{"name": n, "allocatable": True, "net_deposit_apr_pct": rnd.uniform(9, 18), "liq_buffer_pct": 40.0} for n in issuers]
        rates = {"observed_at_ms": now, "felix_usdc_apy_pct": rnd.uniform(4, 6), "felix_usdc_tvl_usd": 4e6}
        write_json_atomic(root / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": rates, "strategies": rows})
        write_json_atomic(root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now})
        write_json_atomic(root / "hl_autopilot/reserve_peg.json", {"observed_ms": now, "deviation_bps": 1.0})
        market = {
            "closes": closes,
            "mids": {coin: 100.0 * rnd.uniform(0.95, 1.05) for coin in coins},
            "funding": {coin: rnd.uniform(-20.0, 30.0) for coin in coins},
        }
        result = run_autopilot_tick(
            data_root=root, state_dir=root / "hl_autopilot", cfg=cfg, now_ms=now, market_snapshot=market
        )
        states.append(result["state"])
    journals = [pd.read_parquet(root / "hl_autopilot" / f"{name}.parquet") for name in ("ticks", "rebalances")]
    return [states, *(journal.astype(str).to_dict(orient="list") for journal in journals)]


def main() -> None:
    logging.disable(logging.CRITICAL)
    for module in UNROUNDED:
        vars(module)["round"] = lambda value, digits=None: value if digits is not None else round(value)
    probes = (overlay, halved, evidence, tilt, cta, carry_swap, cosine, families, rotation, stack_mix)
    out: dict[str, Any] = {}
    for probe in probes:
        rnd = random.Random(probe.__name__)
        out[probe.__name__] = [probe(rnd) for _ in range(ROUNDS)]
    # Small thresholds, so that a few ticks rebalance the fund and move the overlay.
    active = replace(
        CFG,
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.2,
        rebalance_deadband_pct=0.01,
        min_rebalance_interval_hours=1.0,
    )
    with tempfile.TemporaryDirectory() as root:
        out["fund"] = fund(random.Random("fund"), Path(root) / "paper", active, 8)
    print(json.dumps(out, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
