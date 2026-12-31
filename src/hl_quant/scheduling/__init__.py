"""Container worker scheduler (implementation of the ``hl_quant.scheduler`` facade).

``python -m hl_quant.scheduler`` and every import keep going through the facade module
``hl_quant/scheduler.py``; this package holds the code, cut along its seams:

- ``common``: ``ROOT_DIR``, stderr redaction / extraction and env flag parsing;
- ``jobs``: the job table, one ``JobDef`` (schedule, limits, gate, command) per job, grouped by module;
- ``argv``: the vocabulary job commands are declared with (paths, parameters, toggles);
- ``commands``: ``build_carry_sleeve_cmd`` and other command builders outside the table;
- ``specs``: runtime ``JobSpec``, process planes, enable/credential gates, ``build_job_specs`` and the
  opt-in v2 jobs;
- ``base``: the shared ``WorkerScheduler`` state the mixins below are typed against;
- ``status``: ``hl_worker_status.json`` restore / publish / plane merge and ``hl_worker_runs.jsonl``;
- ``locking``: per-job, ledger and status-file ``flock`` locks;
- ``dependencies``: upstream waits, allocator deferral and the dependency-then-ledger hand-off;
- ``processes``: the subprocess runner, timeouts and SIGTERM forwarding;
- ``degradations``: the best-effort fallbacks a job process reports, kept in its status entry;
- ``alerts``: Telegram failure / recovery alerts;
- ``bootstrap``: startup seeding of missing or degraded read-only snapshots;
- ``watchers``: reserve peg, paper risk and live stop watcher threads;
- ``runner``: ``WorkerScheduler`` itself (``run_job``, ``collect_due_jobs``, ``run_forever``);
- ``cli``: the Typer ``app``.

Job specs are frozen by ``tests/test_scheduler_job_specs_golden.py``; status JSON, run ledger,
alerts, locks, due slots, dependencies and bootstrap order by ``tests/test_scheduler_runtime_golden.py``.
"""
