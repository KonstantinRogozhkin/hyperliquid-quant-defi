"""The Capital & Payback report: ``/api/v1/payback``, ``overview.payback`` and the Telegram digest.

Split out of ``hl_quant.hl_payback``, which stays the public entrypoint: it loads the overview and binds the readers
that live above this package (Autopilot, diagnostics, the reserve rate). Everything here is read-only.

- ``model``: the loaded inputs, those readers, and what a book adds to the report;
- ``rows``: labels, the strategy card and the per-deal numbers shared by every book;
- ``history``: daily equity curves, the forecast fan, drawdown, Testnet lots;
- ``carry_books``: Spot+Perp, Cross-DEX, HIP-3, CEX×DEX;
- ``alpha_books``: Stat-Arb, the Metamodel and the other paper sleeves of the fund;
- ``fund``: the Autopilot card and the positions the fund itself holds;
- ``testnet``: Live Testnet ALO and the MM queue;
- ``churn``, ``closed_deals``, ``go_live_gate``, ``digest``: the sections built on top of the books;
- ``payload``: the order of all of it.

Output is frozen by ``tests/invariants/test_payback_golden.py``.
"""
