"""Isolated multi-venue 48h forward-paper OOS tracker (0% capital, outside PAP registry)."""

from hl_quant.alpha.forward_paper.c3_signal import (
    C3_4V_VENUES,
    C3_CBKRUP_VENUES,
    CANDIDATE_SPECS,
    DEFAULT_UNIVERSE,
    compute_c3_target_weights,
)
from hl_quant.alpha.forward_paper.champion_signals import (
    compute_carry_rmom_48h_weights,
    compute_cascade_absorb_24h_weights,
    compute_hip3_pead_opt_10d_weights,
    compute_mv_carry_48h_weights,
    compute_uw_borrow_tilt_48h_weights,
    compute_xfund_spread_24h_weights,
)
from hl_quant.alpha.forward_paper.tracker import (
    FORWARD_PAPER_SCHEMA,
    build_forward_paper_view,
    run_forward_paper_tick,
)

__all__ = [
    "C3_4V_VENUES",
    "C3_CBKRUP_VENUES",
    "CANDIDATE_SPECS",
    "DEFAULT_UNIVERSE",
    "FORWARD_PAPER_SCHEMA",
    "build_forward_paper_view",
    "compute_c3_target_weights",
    "compute_carry_rmom_48h_weights",
    "compute_cascade_absorb_24h_weights",
    "compute_hip3_pead_opt_10d_weights",
    "compute_mv_carry_48h_weights",
    "compute_uw_borrow_tilt_48h_weights",
    "compute_xfund_spread_24h_weights",
    "run_forward_paper_tick",
]
