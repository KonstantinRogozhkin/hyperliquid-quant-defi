"""What the audit record says besides the orders: the surveillance context and the state of the pairs."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.execution.testnet.cycle.context import RebalanceCycle
from hl_quant.execution.testnet.pairs import PairExecutionController, audit_paired_universe_parity
from hl_quant.risk.violations import effective_perp_equity_usd


def add_surveillance_meta(cy: RebalanceCycle, summary: dict[str, Any]) -> None:
    """Regulatory pre-trade context of the cycle."""
    account_fields = cy.account_fields
    bbo = cy.bbo
    # Regulatory & real-time surveillance pre-trade context (47+ jurisdictions algo order audit standard)
    import hashlib as _hashlib

    scoped_bbo_coins = sorted((set(cy.eff_target_weights.keys()) | set(cy.account.positions_sz.keys())) & set(bbo.keys()))[:25]
    pre_trade_bbo_meta = {
        c: {
            "bid": round(float(bbo[c][0]), 8),
            "ask": round(float(bbo[c][1]), 8),
            "spread_bps": round(
                (float(bbo[c][1]) - float(bbo[c][0])) / max(0.5 * (float(bbo[c][0]) + float(bbo[c][1])), 1e-12) * 1e4,
                2,
            ),
        }
        for c in scoped_bbo_coins
    }
    risk_snap_hash = _hashlib.sha256(
        json.dumps(
            {
                "risk_config_sha256": summary.get("risk_config_sha256"),
                "equity_usd": account_fields.get("equity_usd"),
                "free_margin_usd": account_fields.get("free_margin_usd"),
                "drawdown_pct": account_fields.get("drawdown_pct"),
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:16]
    stp_list = summary["stp_conflicts"] if isinstance(summary.get("stp_conflicts"), list) else []
    summary["target_weights"] = {
        str(c): round(float(w), 6)
        for c, w in (cy.eff_target_weights or {}).items()
        if isinstance(w, (int, float)) and math.isfinite(float(w)) and abs(float(w)) > 1e-9
    }
    from hl_quant.common.env import resolve_code_version as _resolve_code_version

    summary["surveillance_meta"] = {
        "algo_id": cy.sleeve_id or "hl_testnet_alo_executor",
        "code_version": _resolve_code_version(),
        "decision_reason": str(summary.get("derisk_mode") or summary.get("status") or "rebalance"),
        "risk_snapshot_sha256": risk_snap_hash,
        "pre_trade_bbo": pre_trade_bbo_meta,
        "stp_prevented_coins": sorted({str(x.get("coin")) for x in stp_list if isinstance(x, dict) and x.get("coin")}),
    }


def track_pairs(cy: RebalanceCycle, summary: dict[str, Any]) -> None:
    """Advance the pair controller by the live positions and audit the pairing."""
    account = cy.account
    bbo = cy.bbo
    foreign = cy.foreign
    pair_controller = cy.pair_controller
    pair_groups = cy.pair_groups
    reference_px = cy.reference_px
    ts_now = cy.ts_now
    if pair_groups is not None or pair_controller is not None:
        eff_ctrl_state_path: Path | None = cy.pair_controller_state_path
        if eff_ctrl_state_path is None and pair_controller is None and cy.audit_log_path is not None:
            eff_ctrl_state_path = cy.audit_log_path.with_name("pair_controller_state.json")
        eff_ctrl = pair_controller
        if eff_ctrl is None:
            if eff_ctrl_state_path is not None:
                eff_ctrl = PairExecutionController.load_state(eff_ctrl_state_path)
                if pair_groups is not None:
                    eff_ctrl.sync_pair_groups(
                        pair_groups,
                        equity_usd=effective_perp_equity_usd(account),
                        opened_ms=ts_now,
                        foreign_coins=foreign,
                    )
            else:
                eff_ctrl = PairExecutionController.from_pair_groups(
                    pair_groups or (),
                    equity_usd=effective_perp_equity_usd(account),
                    opened_ms=ts_now,
                    foreign_coins=foreign,
                )
        elif pair_groups is not None:
            eff_ctrl.sync_pair_groups(
                pair_groups,
                equity_usd=effective_perp_equity_usd(account),
                opened_ms=ts_now,
                foreign_coins=foreign,
            )
        live_pos_usd: dict[str, float] = {}
        for c_pos, raw_sz in account.positions_sz.items():
            if c_pos in foreign:
                continue
            sz_f = float(raw_sz or 0.0)
            if abs(sz_f) <= 1e-12:
                continue
            if c_pos in account.position_notional_usd and abs(float(account.position_notional_usd[c_pos] or 0.0)) > 0.0:
                live_pos_usd[c_pos] = math.copysign(abs(float(account.position_notional_usd[c_pos])), sz_f)
            elif c_pos in bbo:
                live_pos_usd[c_pos] = sz_f * 0.5 * (float(bbo[c_pos][0]) + float(bbo[c_pos][1]))
            elif reference_px and c_pos in reference_px and float(reference_px[c_pos] or 0.0) > 0.0:
                live_pos_usd[c_pos] = sz_f * float(reference_px[c_pos])
        pair_evals = eff_ctrl.evaluate_pair_states(ts_now, live_pos_usd, bbo)
        if eff_ctrl_state_path is not None:
            eff_ctrl.save_state(eff_ctrl_state_path)
        eff_parity_groups: Sequence[dict[str, float]] | None = pair_groups
        if eff_parity_groups is None:
            eff_parity_groups = [
                st.target_notional_by_leg
                for st in eff_ctrl.pairs.values()
                if len(st.target_notional_by_leg) >= 2
            ]
        parity_audit = audit_paired_universe_parity(
            live_pos_usd,
            eff_parity_groups,
            paper_universe=cy.paper_universe,
            foreign_coins=foreign,
        )
        summary["pair_controller_summary"] = {
            **eff_ctrl.summary(pair_evals),
            "paired_universe_parity": parity_audit,
        }
