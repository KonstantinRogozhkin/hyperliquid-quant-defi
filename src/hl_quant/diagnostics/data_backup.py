"""Doctor check of the daily copy of the fund's data (job ``data_backup``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.diagnostics.standards import _f, _make_check

# A daily job with some slack; the same limit as ``ARTIFACT_SLA_MINUTES["data_backup"]`` in ``api.app``.
MAX_AGE_H = 30.0
_LIMIT = "Copies stay on this server: they do not survive the loss of the server or its disk."


def data_backup_checks(data_root: Path, *, now_ms: int) -> list[dict[str, Any]]:
    """One check, or none where no worker with this job has ever run (tests, a bare data directory)."""
    jobs = (read_json_safe(data_root / "hl_worker_status.json") or {}).get("jobs")
    job = next((j for j in jobs if isinstance(j, dict) and j.get("name") == "data_backup"), None) if isinstance(jobs, list) else None
    last = read_json_safe(data_root / "hl_data_backup" / "latest.json")
    if job is None and last is None:
        return []
    age_h = (now_ms - _f(last.get("created_at_ms"))) / 3_600_000.0 if last else None
    if job is not None and job.get("enabled") is False:
        problem = "The daily backup is off"
    elif last is None or age_h is None:
        problem = "No complete backup yet"
    elif age_h > MAX_AGE_H:
        problem = f"The last complete backup is {age_h:.0f}h old"
    else:
        problem = ""
    facts = f"{int(_f(last.get('copies_kept')))} copies, {_f(last.get('copies_bytes')) / 1e6:.0f} MB" if last else "no copies"
    return [
        _make_check(
            "DATA_BACKUP",
            category="data_quality",
            status="WARN" if problem else "OK",
            summary=f"{problem or 'The last backup was read back in full'} ({facts}). {_LIMIT}",
            metric_value=round(age_h, 1) if age_h is not None else None,
            threshold=MAX_AGE_H,
            affected_strategies=["autopilot"],
            hint="See last_error of the data_backup job and the restore steps in the operations runbook.",
            evidence={"last_complete": last, "job_state": job.get("state") if job else None, "offsite_copy": False},
        )
    ]


__all__ = ["MAX_AGE_H", "data_backup_checks"]
