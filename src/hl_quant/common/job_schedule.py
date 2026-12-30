"""When each default worker job runs, as plain data: job name -> UTC cron slots.

The health/SLA view needs only the slots of a job, in processes that never run the scheduler (the read-only API,
the metrics collector). Taking them from ``scheduling.specs.build_job_specs`` pulled the whole worker, and through
its job gates the trading stack, into diagnostics and closed an import cycle over most of the package.

``scheduling.specs`` stays the job table of the worker (commands, gates, locks, timeouts). This module repeats its
cron slots; ``tests/invariants/test_job_schedule_mirror.py`` fails when the two differ, so a new or moved job is
edited in both places in the same change.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from hl_quant.common.cron import parse_cron_minutes_hours


@dataclass(frozen=True)
class JobSchedule:
    """Cron slots of one job, with the same slot fields as ``scheduling.specs.JobSpec``."""

    name: str
    cron_expr: str
    minute_seconds: tuple[tuple[int, int], ...] = ()

    @cached_property
    def _slots(self) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
        minutes, hours = parse_cron_minutes_hours(self.cron_expr)
        return minutes or (), hours

    @property
    def minutes(self) -> tuple[int, ...]:
        return self._slots[0]

    @property
    def hours(self) -> tuple[int, ...] | None:
        """UTC hours, or ``None`` for every hour."""
        return self._slots[1]

    def second_for_minute(self, minute: int) -> int:
        for m, sec in self.minute_seconds:
            if m == minute:
                return max(0, min(59, int(sec)))
        return 0


def job_schedules(*, autopilot_hourly: bool = False, stress_scanners_hourly: bool = False) -> tuple[JobSchedule, ...]:
    """Slots of every job of ``build_job_specs()``, in its order.

    The two flags are ``HL_AUTOPILOT_HOURLY`` and ``HL_STRESS_SCANNERS_HOURLY``: the caller reads the environment.
    Opt-in jobs of ``_apply_optional_v2_scheduler_jobs`` are not here, as they are not in ``build_job_specs()``.
    """
    stress_hours = "*" if stress_scanners_hourly else "*/4"
    fund_hours = "*" if autopilot_hourly else "*/4"
    return (
        JobSchedule("onchain_events", "*/15 * * * *"),
        JobSchedule("market_snapshot", "50 * * * *"),
        JobSchedule("metamodel_paper", "5 */4 * * *"),
        JobSchedule("testnet_executor", "10 */4 * * *"),
        JobSchedule("testnet_orphan_watchdog", "7,22,37,52 * * * *"),
        JobSchedule("mm_testnet_live", "8,23,38,53 * * * *"),
        JobSchedule("cex_dex_paper", "19,49 * * * *"),
        JobSchedule("cross_dex_paper", "22,52 * * * *"),
        JobSchedule("frontier_persistence", "20,50 * * * *"),
        JobSchedule("hip3_paper", "24,54 * * * *"),
        JobSchedule("cross_dex_scan", "25,55 * * * *"),
        JobSchedule("spot_perp_paper", "27,57 * * * *"),
        JobSchedule("stat_arb_paper", "29 * * * *"),
        JobSchedule("stat_arb_exit_monitor", "14,44,59 * * * *"),
        JobSchedule("hlp_delta_hedge", "31 */4 * * *"),
        JobSchedule("mm_paper_queue", "11-59/15 * * * *"),
        JobSchedule("hyperevm_defi_scan", f"32 {stress_hours} * * *"),
        JobSchedule("liq_funding_alpha", f"35 {stress_hours} * * *"),
        JobSchedule("carry_risk_monitor", "12,42 * * * *"),
        JobSchedule("autopilot_allocator", f"40 {fund_hours} * * *"),
        JobSchedule("fund_portfolios", "55 * * * *"),
        JobSchedule("ai_council_tick", "48 */3 * * *"),
        JobSchedule("mm_calibration", "18 */2 * * *"),
        JobSchedule("boros_paper", "23 * * * *"),
        JobSchedule("micro_alpha_paper", "1,5,15,56 * * * *", minute_seconds=((1, 0), (5, 0), (15, 0), (56, 30))),
        JobSchedule("xsec_alpha_paper", "34 * * * *"),
        JobSchedule("xs_funding_shock_paper", "3 * * * *"),
        JobSchedule("xs_session_vol_paper", "11 * * * *"),
        JobSchedule("xs_clv_pressure_paper", "6 * * * *"),
        JobSchedule("xs_funding_vr_paper", "16 * * * *"),
        JobSchedule("listing_short_paper", "38 * * * *"),
        JobSchedule("promoted_alpha_pool_paper", "12 * * * *"),
        JobSchedule("settlement_study", "34 5 * * *"),
        JobSchedule("testnet_attribution", "22 */4 * * *"),
        JobSchedule("testnet_risk_probe", "2-59/15 * * * *"),
        JobSchedule("testnet_reconciliation", "9-59/15 * * * *"),
        JobSchedule("allocation_archive", "46 * * * *"),
        JobSchedule("options_vrp_paper", "21 * * * *"),
        JobSchedule("hip3_tradfi_mm_paper", "28 * * * *"),
        JobSchedule("hip3_equity_rv_paper", "33 * * * *"),
        JobSchedule("cex_dex_basis_paper", "36 * * * *"),
        JobSchedule("cex_dex_canary_dry", "21,51 * * * *"),
        JobSchedule("crowding_fade_paper", "43 * * * *"),
        JobSchedule("hlp_flow_liq_paper", "48 * * * *"),
        JobSchedule("forward_paper_tracker", "50 */4 * * *"),
        JobSchedule("uw_feed_daily", "45 21 * * *"),
        JobSchedule("data_backup", "58 10 * * *"),
    )
