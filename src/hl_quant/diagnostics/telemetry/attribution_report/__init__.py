"""Parts of the ``/api/v1/autopilot/attribution`` payload, assembled by ``telemetry.attribution``.

- ``sleeves``: P&L per sleeve and the backfill of old states; ``rebalances``: the journal of the window;
- ``moves``: daily moves and correlation of the sleeves; ``cash``: idle cash and netting;
- ``waterfall``: fund totals, rebalance cost and the reconciliation; ``constraints``: weights off target;
- ``window``: P&L, turnover and cost of a window shorter than the whole history.
"""
