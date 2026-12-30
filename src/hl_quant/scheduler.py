"""Container-native UTC job scheduler replacing local macOS crons for Docker / Dokploy.

Runs the Hyperliquid research/paper/testnet jobs and read-only dashboard/analytics
scanners (48 UTC jobs by default, see ``build_job_specs``) in isolated subprocesses with:
- Catch-up slot evaluation + per-job non-overlapping worker threads (so a slow job at :05 never
  skips another job scheduled at :10)
- Atomic ``hl_worker_status.json`` telemetry
- Strict opt-in gating (``HL_ENABLE_TESTNET_EXECUTION=true`` + both key and address required)
- All state/HWM/attribution/report paths anchored under ``HL_DATA_DIR``
- Graceful ``SIGTERM`` propagation to active child process groups on container shutdown

This module is the stable entrypoint (``python -m hl_quant.scheduler`` in Docker) and a
backward-compatible re-export facade. The implementation lives in ``hl_quant.scheduling``
(see its docstring for the module map).

Monkeypatching: ``monkeypatch.setattr(scheduler, name, value)`` on this module also rebinds
``name`` in every ``hl_quant.scheduling`` module that holds the same object, so a patch reaches
the code that uses the name (e.g. ``load_scheduler_param_defaults`` in ``specs.build_job_specs``), and
``monkeypatch`` undo restores it there too. Patch ``WorkerScheduler`` methods on the class or instance.
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

from hl_quant.apps.inprocess_worker import InProcessLoopRunner as InProcessLoopRunner
from hl_quant.common.config_loader import (
    build_autopilot_cli_args_from_config as build_autopilot_cli_args_from_config,
    load_env_config as load_env_config,
    load_scheduler_param_defaults as load_scheduler_param_defaults,
)
from hl_quant.common.portfolio_store import portfolio_store as portfolio_store
from hl_quant.common.run_triggers import (  # re-exported: tests and callers import them from here
    RUN_TRIGGER_BOOTSTRAP as RUN_TRIGGER_BOOTSTRAP,
    RUN_TRIGGER_CHAINED as RUN_TRIGGER_CHAINED,
    RUN_TRIGGER_CRON as RUN_TRIGGER_CRON,
    RUN_TRIGGER_DEFERRED_RETRY as RUN_TRIGGER_DEFERRED_RETRY,
    RUN_TRIGGER_LIVE_STOP as RUN_TRIGGER_LIVE_STOP,
    RUN_TRIGGER_MANUAL as RUN_TRIGGER_MANUAL,
    RUN_TRIGGER_RISK_WATCH as RUN_TRIGGER_RISK_WATCH,
    RUN_TRIGGERS as RUN_TRIGGERS,
)
from hl_quant.domain.strategy_registry import carry_sleeve_ids as carry_sleeve_ids
from hl_quant.scheduling import (
    alerts as _alerts,
    base as _base,
    bootstrap as _bootstrap,
    cli as _cli,
    commands as _commands,
    common as _common,
    dependencies as _dependencies,
    locking as _locking,
    processes as _processes,
    runner as _runner,
    specs as _specs,
    status as _status,
    watchers as _watchers,
)
from hl_quant.scheduling.alerts import format_worker_alert_rich_html as format_worker_alert_rich_html
from hl_quant.scheduling.cli import app as app, main as main
from hl_quant.scheduling.commands import (
    CARRY_SLEEVE_NAMES as CARRY_SLEEVE_NAMES,
    _env_optional as _env_optional,
    _env_toggle as _env_toggle,
    _xs_meta_combiner_cmd as _xs_meta_combiner_cmd,
    build_carry_sleeve_cmd as build_carry_sleeve_cmd,
    job_command_builders as job_command_builders,
)
from hl_quant.scheduling.common import (
    ROOT_DIR as ROOT_DIR,
    _ANSI_ESCAPE_RE as _ANSI_ESCAPE_RE,
    _BOX_BORDER_ONLY_RE as _BOX_BORDER_ONLY_RE,
    _ERROR_LINE_RE as _ERROR_LINE_RE,
    _WORKER_BOT_TOKEN_RE as _WORKER_BOT_TOKEN_RE,
    _WORKER_EVM40_RE as _WORKER_EVM40_RE,
    _WORKER_HEX64_RE as _WORKER_HEX64_RE,
    _env_flag as _env_flag,
    _env_float as _env_float,
    _extract_meaningful_stderr as _extract_meaningful_stderr,
    _redact_worker_error as _redact_worker_error,
)
from hl_quant.scheduling.runner import WorkerScheduler as WorkerScheduler
from hl_quant.scheduling.specs import (
    VALID_WORKER_PLANES as VALID_WORKER_PLANES,
    _XS_INDIVIDUAL_JOB_NAMES as _XS_INDIVIDUAL_JOB_NAMES,
    JobSpec as JobSpec,
    ScheduledJob as ScheduledJob,
    _apply_optional_v2_scheduler_jobs as _apply_optional_v2_scheduler_jobs,
    _canonical_job_order as _canonical_job_order,
    _default_enabled as _default_enabled,
    _load_scheduler_env_profile as _load_scheduler_env_profile,
    _metamodel_enabled as _metamodel_enabled,
    _mm_testnet_live_creds as _mm_testnet_live_creds,
    _mm_testnet_live_enabled as _mm_testnet_live_enabled,
    _testnet_attr_enabled as _testnet_attr_enabled,
    _testnet_exec_creds as _testnet_exec_creds,
    _testnet_exec_enabled as _testnet_exec_enabled,
    build_job_specs as build_job_specs,
    filter_jobs_by_plane as filter_jobs_by_plane,
)
from hl_quant.scheduling.status import (
    _fmt_next_run_utc as _fmt_next_run_utc,
    _parse_status_utc as _parse_status_utc,
    _write_json_atomic as _write_json_atomic,
)

pt = _alerts.pt  # historical ``scheduler.pt`` (Telegram transport) alias

# Every module whose globals a patch on this facade must reach.
_IMPLEMENTATION_MODULES: tuple[ModuleType, ...] = (
    _common,
    _commands,
    *_commands.JOB_MODULES,
    _specs,
    _base,
    _status,
    _locking,
    _dependencies,
    _processes,
    _alerts,
    _bootstrap,
    _watchers,
    _runner,
    _cli,
)
_MISSING = object()


class _PatchForwardingModule(ModuleType):
    """Module type of this facade: rebinding a re-exported name rebinds it where it is used.

    Only modules whose global is the very object the facade currently exposes are rebound, so
    an unrelated global of the same name is never touched. Deleting an attribute is not forwarded.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        current = self.__dict__.get(name, _MISSING)
        if current is not _MISSING:
            for module in _IMPLEMENTATION_MODULES:
                if module.__dict__.get(name, _MISSING) is current:
                    setattr(module, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PatchForwardingModule


if __name__ == "__main__":
    app()
