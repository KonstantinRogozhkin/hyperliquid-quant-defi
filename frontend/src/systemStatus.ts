import { workerLiveness } from "./helpers";
import type { OverviewPayload } from "./types";

type Translate = (en: string, ru: string) => string;

export interface SystemStatus {
  /** Liveness of the background worker alone: `external` when the API does not say. */
  worker: "online" | "stale" | "external" | "unknown";
  color: string;
  text: string;
  /** The same in full, for the tooltip: the worker and the Doctor warnings are different things. */
  title: string;
}

/** Status line of the sidebar. `simple` is the client view: it speaks of the service, not of the checks behind it. */
export function systemStatus(
  data: OverviewPayload | null,
  failed: boolean,
  simple: boolean,
  t: Translate,
): SystemStatus {
  const line = (worker: SystemStatus["worker"], color: string, text: string, title = text): SystemStatus => ({ worker, color, text, title });
  // After a failed refresh `data` is an old snapshot: its heartbeat is only fresh relative to itself.
  if (failed) return line("unknown", "var(--amber)", t("API is not responding", "API не отвечает"));
  if (data === null) return line("unknown", "var(--muted)", t("Loading status", "Загрузка статуса"));

  const worker = data.worker_status
    ? workerLiveness(data.worker_status.heartbeat_utc ?? null, data.generated_at_utc)
    : "external";
  if (worker === "stale") return line(worker, "var(--amber)", t("Worker Stale", "Воркер устарел"));
  if (worker === "external") return line(worker, "var(--muted)", t("Worker status unknown", "Статус воркера неизвестен"));

  const health = data.system_health_flags;
  const crit = health?.summary?.crit ?? 0;
  const count = (health?.summary?.warn ?? 0) + crit;
  if (crit > 0 || health?.overall_status === "CRIT") {
    const text = t("Needs attention", "Требует внимания");
    return line(worker, "var(--amber)", text, t(`Worker online. Critical Doctor checks: ${crit}`, `Воркер в сети. Критических проверок Doctor: ${crit}`));
  }
  if (count > 0 || (health && health.overall_status !== "OK")) {
    const title = t(`Worker online. Doctor warnings: ${count}`, `Воркер в сети. Предупреждений Doctor: ${count}`);
    return simple
      ? line(worker, "var(--green)", t("Service online", "Сервис работает"), title)
      : line(worker, "var(--amber)", t(`Online · warnings: ${count}`, `В сети · предупреждений: ${count}`), title);
  }
  if (!health) return line(worker, "var(--green)", t("Worker online", "Воркер в сети"));
  return line(worker, "var(--green)", simple ? t("System running smoothly", "Система работает стабильно") : t("System Online", "Система в норме"));
}
