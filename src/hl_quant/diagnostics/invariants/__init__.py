"""System invariants INV-01..INV-12, one function per invariant.

``INVARIANT_CHECKS`` is the order of the payload. Each check takes the same frozen
:class:`~hl_quant.diagnostics.invariants.context.InvariantContext` and returns one item of ``invariants``;
``hl_quant.diagnostics.doctor.evaluate_system_invariants`` runs the list, marks what could not be verified and
counts the statuses. A check that raises becomes ``UNKNOWN`` on its own (``InvariantCheck.run``), the other eleven stay.

- ``fund``: INV-01 attribution drift, INV-02 rebalance churn, INV-03 HLP lockup;
- ``carry``: INV-04 yield below Tier-0, INV-05 Boros payback, INV-06 churn and cost burn;
- ``settlement``: INV-07 entry timing; ``neutrality``: INV-08 net exposure;
- ``market_making``: INV-09 calibration, INV-10 dormant ML; ``treasury``: INV-11 idle cash; ``testnet``: INV-12.
"""

from __future__ import annotations

from hl_quant.diagnostics.invariants.carry import check_inv04, check_inv05, check_inv06
from hl_quant.diagnostics.invariants.context import InvariantContext, build_invariant_context
from hl_quant.diagnostics.invariants.fund import check_inv01, check_inv02, check_inv03
from hl_quant.diagnostics.invariants.market_making import check_inv09, check_inv10
from hl_quant.diagnostics.invariants.neutrality import check_inv08
from hl_quant.diagnostics.invariants.result import InvariantCheck
from hl_quant.diagnostics.invariants.settlement import check_inv07
from hl_quant.diagnostics.invariants.testnet import check_inv12
from hl_quant.diagnostics.invariants.treasury import check_inv11

INVARIANT_CHECKS: tuple[InvariantCheck, ...] = (
    InvariantCheck(
        "INV-01",
        check_inv01,
        code="AUTOPILOT_UNATTRIBUTED_PNL_DRIFT",
        component="autopilot",
        formula="|autopilot_unattributed_pnl| < 0.02 * |gross_pnl| + $5",
    ),
    InvariantCheck(
        "INV-02",
        check_inv02,
        code="AUTOPILOT_PING_PONG_CHURN",
        component="autopilot",
        formula="rebalance_turnover_24h < 0.5 * NAV and no reversal within 6h",
    ),
    InvariantCheck(
        "INV-03",
        check_inv03,
        code="HLP_LOCKUP_EARLY_REDEMPTION",
        component="autopilot",
        formula="hlp_savings_reserve weight does not decrease before 96h lockup expires",
    ),
    InvariantCheck(
        "INV-04",
        check_inv04,
        code="NEGATIVE_EXCESS_ROE_OPEN_POS",
        component="carry",
        formula="live_locked_roe_pct >= tier0_apr - 0.5%",
    ),
    InvariantCheck(
        "INV-05",
        check_inv05,
        code="BOROS_PAYBACK_EXCEEDS_MATURITY",
        component="boros_paper",
        formula="min_payback_h <= 0.6 * ttm_h",
    ),
    InvariantCheck(
        "INV-06",
        check_inv06,
        code="EXCESSIVE_PREMATURE_EXIT_OR_COST_BURN",
        component="execution",
        formula="closed >= 5 => premature_exit_rate < 40% and (costs = 0 or (gross > 0.0001 and costs / gross < 0.8))",
    ),
    InvariantCheck(
        "INV-07",
        check_inv07,
        code="EVENT_CRON_PHASE_ERROR",
        component="micro_alpha_paper",
        formula="opened_lag_sec in [-300, -5] before :00 UTC",
    ),
    InvariantCheck(
        "INV-08",
        check_inv08,
        code="MARKET_NEUTRAL_DIRECTIONAL_BREACH",
        component="market_neutral",
        formula="Market Neutral max_net_directional_pct_nav < 5%",
    ),
    InvariantCheck(
        "INV-09",
        check_inv09,
        code="MM_UNIVERSE_CALIBRATION_DESYNC",
        component="mm_session",
        formula="All active mm_paper_queue coins have calibration_age_min < 300",
    ),
    InvariantCheck(
        "INV-10",
        check_inv10,
        code="ML_ALPHA_DORMANT",
        component="mm_session",
        formula="Enabled ML modules (T-KAN) have nonzero_signals_24h > 0",
    ),
    InvariantCheck(
        "INV-11",
        check_inv11,
        code="IDLE_CASH_UNSWEPT_HIGH",
        component="treasury",
        formula="unswept_cash_0pct_share < 20%",
    ),
    InvariantCheck(
        "INV-12",
        check_inv12,
        code="TESTNET_ALO_IDLE_OR_UNFUNDED",
        component="testnet_alo_live",
        formula="if testnet_alo_live enabled: perps_equity > $50 and (orders_24h > 0 or benign flat/CB cycles)",
    ),
)

__all__ = ["INVARIANT_CHECKS", "InvariantCheck", "InvariantContext", "build_invariant_context"]
