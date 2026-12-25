import { useLang } from "../i18n";
import type { WorkerJobStatus } from "../types";

const WRAP = { whiteSpace: "normal", maxWidth: 320 } as const;

/** Why a worker job needs a look: its own last error and the failed runs of its parts (one book's stops, one portfolio). */
export function JobErrors({ job }: { job: WorkerJobStatus }) {
  const { t } = useLang();
  const failedParts = Object.entries(job.partial_runs ?? {}).filter(([, run]) => run.state === "failed");
  return (
    <>
      {job.last_error && (
        <div className={`section-sub ${job.state === "interrupted" ? "warn" : "neg"} mono`} style={WRAP}>
          {job.last_error}
        </div>
      )}
      {failedParts.map(([part, run]) => (
        <div key={part} className="section-sub neg mono" style={WRAP}>
          {t("Extra run failed", "Сбой внеочередного запуска")} {run.last_finished_at_utc ?? ""}: {part}
          {run.last_error ? ` · ${run.last_error}` : ""}
        </div>
      ))}
    </>
  );
}
