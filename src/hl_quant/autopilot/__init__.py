"""Multi-strategy Autopilot allocator, split out of ``hl_quant.hl_autopilot`` (now the re-export facade).

Submodules import each other in a fixed acyclic order; ``config`` sits at the bottom and ``tick``
(``run_autopilot_tick``) at the top.
"""
