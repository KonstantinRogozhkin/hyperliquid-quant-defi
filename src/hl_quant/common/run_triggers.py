"""Why a worker job run started, recorded as ``last_trigger`` in the worker status.

Only ``cron`` runs are held to the cron phase window by ``compute_job_phase_sla``; the rest start off-slot by
design. A leaf module so the scheduler and the packages it drives (``autopilot.portfolios.worker``) share the
vocabulary without importing each other.
"""

from __future__ import annotations

RUN_TRIGGER_CRON = "cron"
RUN_TRIGGER_RISK_WATCH = "risk_watch"
RUN_TRIGGER_DEFERRED_RETRY = "deferred_retry"
RUN_TRIGGER_BOOTSTRAP = "bootstrap"
RUN_TRIGGER_MANUAL = "manual"
# An exit-only tick of a paper book started by the live stop watch (``hl_quant.live_stop_watch``).
RUN_TRIGGER_LIVE_STOP = "live_stop"
# A follow-up job started right after its upstream finished (the fund's portfolios after the fund tick).
RUN_TRIGGER_CHAINED = "chained"
RUN_TRIGGERS: frozenset[str] = frozenset(
    {
        RUN_TRIGGER_CHAINED,
        RUN_TRIGGER_CRON,
        RUN_TRIGGER_RISK_WATCH,
        RUN_TRIGGER_DEFERRED_RETRY,
        RUN_TRIGGER_BOOTSTRAP,
        RUN_TRIGGER_MANUAL,
        RUN_TRIGGER_LIVE_STOP,
    }
)

__all__ = [
    "RUN_TRIGGERS",
    "RUN_TRIGGER_BOOTSTRAP",
    "RUN_TRIGGER_CHAINED",
    "RUN_TRIGGER_CRON",
    "RUN_TRIGGER_DEFERRED_RETRY",
    "RUN_TRIGGER_LIVE_STOP",
    "RUN_TRIGGER_MANUAL",
    "RUN_TRIGGER_RISK_WATCH",
]
