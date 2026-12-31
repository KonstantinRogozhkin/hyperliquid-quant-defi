"""Parts of the ``/api/v1/diagnostics/gates`` payload, assembled by ``telemetry.gates``.

- ``sources``: gate counters of every sleeve, the market maker and the Testnet executor (``testnet_source``);
- ``breakdown``: which gates failed together and which one alone blocked a signal;
- ``pass_rate``: passed and rejected signals of the same period;
- ``strategies``: one row per sleeve and the totals over all sleeves;
- ``shadow``: what the rejected signals would have earned.
"""
