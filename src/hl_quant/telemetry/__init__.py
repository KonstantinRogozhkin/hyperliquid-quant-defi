"""Read-only Prometheus/OpenMetrics telemetry package behind ``hl_quant.metrics``.

- ``core``: text-format builder, numeric/timestamp/JSON helpers and the per-render ``MetricsContext``.
- ``v2_summary``: Architecture v2.1/v2.2 atomic JSON summary reader (never opens SQLite).
- ``collectors``: domain collectors and the ordered ``PROMETHEUS_PIPELINE``.

``hl_quant.metrics`` stays the public entrypoint (``render_prometheus_metrics``,
``render_realtime_v2_metrics``, ``build_openmetrics_text``, ``read_v2_architecture_summary``).
"""



