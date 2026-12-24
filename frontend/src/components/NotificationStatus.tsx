import { useLang, type Lang } from "../i18n";
import type { OverviewPayload } from "../types";
import type { DeskNotice } from "./NotificationCenter";

/** `unknown`: no overview yet, or its last refresh failed, so the snapshot says nothing about now. */
export type WorkerState = "online" | "stale" | "external" | "unknown";

/** Without a live overview the circuit breaker and the worker are unknown, which is not "all clear". */
export function backendDownNotice(error: string, data: OverviewPayload | null, lang: Lang): DeskNotice {
  const tr = (en: string, ru: string) => (lang === "ru" ? ru : en);
  return {
    id: "backend-down",
    severity: "warn",
    badge: "API",
    title: tr("Backend is not responding", "Бэкенд не отвечает"),
    summary: tr(
      "The state of the circuit breaker, the worker and risk limits is unknown right now.",
      "Состояние стоп-крана, фонового воркера и лимитов риска сейчас неизвестно.",
    ),
    recovery: data?.generated_at_utc
      ? tr(`Showing the snapshot of ${data.generated_at_utc}`, `Показан снимок от ${data.generated_at_utc}`)
      : undefined,
    detail: error,
    actionLabel: tr("Open System →", "Открыть Систему →"),
    actionWorkspace: "system",
  };
}

export function NotificationEmptyState({ hasData, workerState }: { hasData: boolean; workerState: WorkerState }) {
  const { t } = useLang();
  if (!hasData) {
    return (
      <div className="notif-empty">
        <div className="notif-empty-title">{t("Waiting for data", "Ждём данные")}</div>
        <div className="notif-empty-sub">
          {t(
            "The desk snapshot has not loaded yet, so the state of the circuit breaker and the worker is unknown.",
            "Снимок системы ещё не загружен: состояние стоп-крана и воркера неизвестно.",
          )}
        </div>
      </div>
    );
  }
  return (
    <div className="notif-empty">
      <div className="notif-empty-icon" aria-hidden="true">
        ✓
      </div>
      <div className="notif-empty-title">
        {workerState === "online" ? t("All systems normal", "Всё работает штатно") : t("No active warnings", "Предупреждений нет")}
      </div>
      <div className="notif-empty-sub">
        {workerState === "online"
          ? t(
              "Circuit breaker is clear, background worker is online, and no active warnings require attention.",
              "Стоп-кран снят, фоновый воркер активен, предупреждений нет.",
            )
          : t(
              "Circuit breaker is clear. The background worker does not report its heartbeat here.",
              "Стоп-кран снят. Пульс фонового воркера сюда не передаётся.",
            )}
      </div>
    </div>
  );
}
