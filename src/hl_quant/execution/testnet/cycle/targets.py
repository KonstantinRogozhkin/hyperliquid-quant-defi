"""What the cycle aims for: targets after stop-losses, cooldowns and universe parity, and the coins without a usable quote."""

from __future__ import annotations

import math

from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.state_files import (
    _save_coin_sl_cooldowns,
    detect_coin_stop_loss_and_cooldowns,
    hwm_file_lock,
)
from hl_quant.risk.violations import enforce_paper_live_universe_parity, stale_exit_quotes


def resolve_targets(cy: RebalanceCycle) -> None:
    """Drop stopped-out coins, their pair partners and coins outside the paper universe from the targets."""
    eff_sl_cd_path = cy.eff_sl_cd_path
    foreign = cy.foreign
    limits = cy.limits
    pair_groups = cy.pair_groups
    paper_universe = cy.paper_universe
    coin_stop_loss_triggered, active_sl_cooldowns, _ = detect_coin_stop_loss_and_cooldowns(
        cy.account,
        limits,
        reference_px=cy.reference_px,
        bbo=cy.bbo,
        now_ms=cy.ts_now,
        stop_loss_cooldowns_path=eff_sl_cd_path,
        foreign_coins=foreign,
    )
    eff_target_weights, cy.universe_mismatch_coins = enforce_paper_live_universe_parity(
        dict(cy.target_weights),
        paper_universe,
        pair_groups=pair_groups,
        foreign_coins=foreign,
    )
    cy.paper_universe_list = (
        sorted({str(c).strip() for c in paper_universe if str(c).strip()}) if paper_universe is not None else []
    )
    live_nonzero_upper = {str(c).strip().upper() for c, w in eff_target_weights.items() if abs(float(w or 0.0)) > 1e-9}
    cy.paper_dropped_coins = sorted(c for c in cy.paper_universe_list if c.upper() not in live_nonzero_upper)
    for c_sl in coin_stop_loss_triggered:
        eff_target_weights[c_sl] = 0.0

    if limits.coin_stop_loss_cooldown_hours > 0.0:
        cd_until = cy.ts_now + int(float(limits.coin_stop_loss_cooldown_hours) * 3_600_000)
        for c_sl in coin_stop_loss_triggered:
            active_sl_cooldowns[c_sl] = cd_until
        if eff_sl_cd_path is not None and (coin_stop_loss_triggered or eff_sl_cd_path.is_file()):
            with hwm_file_lock(eff_sl_cd_path):
                _save_coin_sl_cooldowns(eff_sl_cd_path, active_sl_cooldowns)

    for c_cd in active_sl_cooldowns:
        if c_cd not in foreign and c_cd in eff_target_weights:
            eff_target_weights[c_cd] = 0.0
    sl_active_coins = (set(coin_stop_loss_triggered) | set(active_sl_cooldowns.keys())) - foreign
    universe_mismatch_set = set(cy.universe_mismatch_coins)
    sl_pair_adjustments: dict[str, float] = {}
    if pair_groups and sl_active_coins:
        for pair_w in pair_groups:
            if not isinstance(pair_w, dict) or not any(c in sl_active_coins for c in pair_w):
                continue
            # Skip pairs already subtracted by enforce_paper_live_universe_parity to avoid double-subtraction.
            if any(c in universe_mismatch_set for c in pair_w):
                continue
            if not any(abs(float(cy.target_weights.get(c, 0.0) or 0.0)) > 1e-9 for c in pair_w):
                continue
            for c_p, w_p in pair_w.items():
                if not isinstance(c_p, str) or c_p in foreign or c_p in sl_active_coins:
                    continue
                w_pf = float(w_p or 0.0)
                if not math.isfinite(w_pf) or abs(w_pf) <= 1e-12:
                    continue
                sl_pair_adjustments[c_p] = sl_pair_adjustments.get(c_p, 0.0) + w_pf
                if c_p not in eff_target_weights:
                    continue
                cur_w = float(eff_target_weights.get(c_p, 0.0) or 0.0)
                new_w = cur_w - w_pf
                if abs(new_w) <= 1e-6:
                    new_w = 0.0
                eff_target_weights[c_p] = new_w
    cy.coin_sl_cooldown_coins = sorted(active_sl_cooldowns.keys())
    cy.coin_stop_loss_triggered = coin_stop_loss_triggered
    cy.eff_target_weights = eff_target_weights
    cy.sl_active_coins = sl_active_coins
    cy.sl_pair_adjustments = sl_pair_adjustments


def split_unquoted_positions(cy: RebalanceCycle) -> None:
    """Hand positions without a fresh two-sided quote over to the orphan path."""
    account = cy.account
    bbo = cy.bbo
    # A position on its way out is not closed off an old book: without a fresh quote it takes the orphan path,
    # reduce-only and priced off the oracle.
    stale_exit_coins = stale_exit_quotes(account, cy.eff_target_weights, bbo, cy.limits, now_ms=cy.ts_now) - cy.foreign
    if stale_exit_coins:
        bbo = {c: q for c, q in bbo.items() if c not in stale_exit_coins}
        cy.book_tops = {c: q for c, q in (cy.book_tops or {}).items() if c not in stale_exit_coins}
    cy.skipped_unquoted = sorted(set(cy.skipped_unquoted_coins or []))
    # Open positions on coins we cannot quote (whether dropped from targets or already target=0)
    # are unmanaged: neither rebalanced nor closable by the ALO planner. Surface all of them.
    unquoted_open_coins = set(cy.skipped_unquoted) | {c for c in account.positions_sz if c not in bbo}
    cy.orphan_positions = {
        c: account.positions_sz[c]
        for c in sorted(unquoted_open_coins)
        if abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12
    }
    cy.bbo = bbo
