"""Telemetry diagnostics, trade/gate payloads, P&L attribution and stress testing.

Split out of ``hl_quant.hl_telemetry_diagnostics`` (which stays the public re-export facade).
Submodules import each other in a fixed acyclic order: ``_shared`` <- ``trade_extraction`` <-
``recording``/``trades``/``gates``; ``gate_rules`` <- ``gate_report`` <- ``gates``;
``_shared`` <- ``lookthrough`` <- ``legacy_attribution`` <- ``attribution_report`` <- ``attribution``;
``lookthrough`` <- ``risk_stress``;
``metrics_bundle`` sits on top; ``deploy_epochs`` depends only on ``_shared``.
"""
