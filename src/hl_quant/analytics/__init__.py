"""Desk analytics & risk: the ``/api/v1/analytics`` payload and its building blocks.

Split out of ``hl_quant.hl_analytics_risk`` (which stays the public re-export facade). Submodules
import each other in a fixed acyclic order: ``performance``, ``sources`` and ``readiness`` depend
only on ``_shared``; ``lookthrough`` depends on nothing in the package; ``exposure`` and
``sleeve_rows`` build on ``_shared`` + ``performance`` + ``lookthrough``; ``desk_payload`` sits on top.

``payback`` is a package of its own: the Capital & Payback report behind ``hl_quant.hl_payback``.
"""
