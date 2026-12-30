"""System invariants INV-01..INV-12, one function per invariant.

``INVARIANT_CHECKS`` is the order of the payload. Each check takes the same frozen
:class:`~hl_quant.diagnostics.invariants.context.InvariantContext` and returns one item of ``invariants``;
``hl_quant.diagnostics.doctor.evaluate_system_invariants`` runs the list, marks what could not be verified and
counts the statuses. An exception inside a check is not caught here: it reaches the caller of the Doctor.

- ``fund``: INV-01 attribution drift, INV-02 rebalance churn, INV-03 HLP lockup;
- ``carry``: INV-04 yield below Tier-0, INV-05 Boros payback, INV-06 churn and cost burn;
- ``settlement``: INV-07 entry timing; ``neutrality``: INV-08 net exposure;
- ``market_making``: INV-09 calibration, INV-10 dormant ML; ``treasury``: INV-11 idle cash; ``testnet``: INV-12.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hl_quant.diagnostics.invariants.carry import check_inv04, check_inv05, check_inv06
from hl_quant.diagnostics.invariants.context import InvariantContext, build_invariant_context
from hl_quant.diagnostics.invariants.fund import check_inv01, check_inv02, check_inv03
from hl_quant.diagnostics.invariants.market_making import check_inv09, check_inv10
from hl_quant.diagnostics.invariants.neutrality import check_inv08
from hl_quant.diagnostics.invariants.settlement import check_inv07
from hl_quant.diagnostics.invariants.testnet import check_inv12
from hl_quant.diagnostics.invariants.treasury import check_inv11

INVARIANT_CHECKS: tuple[Callable[[InvariantContext], dict[str, Any]], ...] = (
    check_inv01,
    check_inv02,
    check_inv03,
    check_inv04,
    check_inv05,
    check_inv06,
    check_inv07,
    check_inv08,
    check_inv09,
    check_inv10,
    check_inv11,
    check_inv12,
)

__all__ = ["INVARIANT_CHECKS", "InvariantContext", "build_invariant_context"]
