"""Telegram failure / recovery alerts for worker jobs (with cooldown and retry-safe alert memory)."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import sys
import time

from hl_quant.common.env import build_sha as env_build_sha
from hl_quant import paper_tracker as pt
from hl_quant.scheduling.base import SchedulerBase
from hl_quant.scheduling.common import _redact_worker_error
from hl_quant.scheduling.specs import JobSpec
from hl_quant.scheduling.status import _parse_status_utc


def format_worker_alert_rich_html(
    *,
    job: JobSpec,
    recovered: bool,
    exit_code: int,
    duration_s: float,
    attempts: int,
    last_error: str | None,
    build_sha: str,
    observed_at_utc: str,
) -> str:
    """Format a concise Telegram Rich HTML operational alert for worker job failure or recovery."""
    icon = "🟢" if recovered else "🚨"
    label = f"{job.name} ({job.partial})" if job.partial else job.name
    title = f"hl-worker: восстановлен {label}" if recovered else f"hl-worker: сбой {label}"
    err_html = (
        f"<p><b>Ошибка:</b> <code>{html.escape(last_error[:240])}</code></p>"
        if (not recovered and last_error)
        else ""
    )
    return (
        f"<h1>{icon} {html.escape(title)}</h1>"
        f"<p><b>Время:</b> {html.escape(observed_at_utc)} · <b>SHA:</b> <code>{html.escape(build_sha[:12])}</code><br>"
        f"<b>Расписание:</b> <code>{html.escape(job.cron_expr)}</code> · "
        f"<b>Exit code:</b> <code>{exit_code}</code> · "
        f"<b>Попыток:</b> {attempts} · <b>Время:</b> {duration_s:.1f}s</p>"
        f"{err_html}"
        "<footer>Автоматический watchdog hl_quant.scheduler (1ч cooldown на повторные алерты)</footer>"
    )


class AlertsMixin(SchedulerBase):
    """Send one alert per failure streak (cooldown) and one on recovery."""

    def _dispatch_alert_html(self, rich_html: str) -> bool:
        if self._alert_sender is not None:
            self._alert_sender(rich_html)
            return True
        token, chat_id, thread_id = pt.load_telegram_credentials((self.root_dir / ".env",))
        if token and chat_id:
            pt.send_telegram_rich_message(rich_html, bot_token=token, chat_id=chat_id, thread_id=thread_id)
            return True
        return False

    def _maybe_send_job_alert(
        self,
        *,
        job: JobSpec,
        exit_code: int,
        was_failed: bool,
        duration_s: float,
        attempts: int,
        last_error: str | None,
        observed_at_utc: str,
        now_utc: datetime | None = None,
    ) -> None:
        if not self.telegram_enabled or self._stop_event.is_set():
            return
        now_mono = time.monotonic()
        now_dt = now_utc or _parse_status_utc(observed_at_utc) or datetime.now(tz=timezone.utc)
        should_send = False
        recovered = False
        with self._status_lock:
            if exit_code != 0:
                last_mono = self._last_failure_alert_mono.get(job.run_key)
                last_dt = self._last_failure_alert_dt.get(job.run_key)
                mono_ok = last_mono is None or (now_mono - last_mono) >= self.alert_cooldown_s
                wall_ok = last_dt is None or (now_dt - last_dt).total_seconds() >= self.alert_cooldown_s
                if mono_ok and wall_ok:
                    should_send = True
            elif was_failed and job.run_key in self._alerted_failed_jobs:
                should_send = True
                recovered = True
        if not should_send:
            return
        try:
            rich = format_worker_alert_rich_html(
                job=job,
                recovered=recovered,
                exit_code=exit_code,
                duration_s=duration_s,
                attempts=attempts,
                last_error=last_error,
                build_sha=env_build_sha(),
                observed_at_utc=observed_at_utc,
            )
            dispatched = self._dispatch_alert_html(rich)
        except Exception as exc:
            print(
                f"[hl-worker] failed to send Telegram alert for {job.name}: {_redact_worker_error(str(exc))}",
                file=sys.stderr,
                flush=True,
            )
            return
        if not dispatched:
            return
        # Mutate alert state ONLY after _dispatch_alert_html succeeds so failed deliveries retry cleanly!
        with self._status_lock:
            entry = self._run_entry(job) if job.name in self._state else None
            if not recovered:
                self._last_failure_alert_mono[job.run_key] = now_mono
                self._last_failure_alert_dt[job.run_key] = now_dt
                self._alerted_failed_jobs.add(job.run_key)
                if entry is not None:
                    entry["alerted_failed"] = True
                    entry["last_failure_alert_utc"] = now_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            else:
                self._alerted_failed_jobs.discard(job.run_key)
                self._last_failure_alert_mono.pop(job.run_key, None)
                self._last_failure_alert_dt.pop(job.run_key, None)
                if entry is not None:
                    entry["alerted_failed"] = False
                    entry["last_failure_alert_utc"] = None
