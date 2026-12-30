"""The Testnet executor: readers, planner, pair controller, rebalance cycle, two-leg entry and leg reconciliation.

``hl_quant.hl_testnet_executor`` stays the entry point: it re-exports every name and forwards monkeypatches here.
Everything in this package belongs to live execution. API, telemetry and Autopilot code must not import it
(``tests/invariants/test_architecture_boundaries.py``, rules 2 and 10).
"""
