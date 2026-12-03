import { useEffect, useId, useMemo, useRef, useState } from "react";
import { parseUtcTs, shortSha } from "../helpers";
import { useLang, type Lang } from "../i18n";
import type {
  BuildInfo,
  CircuitBreakerReason,
  CircuitBreakerState,
  OverviewPayload,
  WorkspaceId,
} from "../types";

export type NoticeSeverity = "danger" | "warn" | "info";

export interface DeskNotice {
  id: string;
  severity: NoticeSeverity;
  badge: string;
  secondaryBadge?: string;
  secondaryBadgeKind?: "ok" | "danger" | "warn" | "cyan";
  title: string;
  summary: string;
  recovery?: string;
  detail?: string;
  actionLabel?: string;
  actionWorkspace?: WorkspaceId;
}

const SEVERITY_RANK: Record<NoticeSeverity, number> = {
  danger: 0,
  warn: 1,
  info: 2,
};

/** True only for severe kill-switch / capital-floor halts that require manual operator acknowledgment. */
export function isHardCircuitBreakerHalt(cb: CircuitBreakerState | null | undefined): boolean {
  if (!cb?.tripped) return false;
  return Boolean(cb.manual_ack_required || String(cb.severity ?? "").toLowerCase() === "halted");
}

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function formatClockUtc(ms: number): string {
  const d = new Date(ms);
  return `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())} UTC`;
}

function formatClockLocal(ms: number): string | null {
  const d = new Date(ms);
  if (d.getTimezoneOffset() === 0) return null;
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function formatRemainingDuration(remainingMs: number, lang: Lang): string {
  const mins = Math.max(1, Math.ceil(remainingMs / 60_000));
  if (mins < 60) {
    return lang === "ru" ? `~${mins} мин` : `~${mins} min`;
  }
  const hrs = Math.floor(mins / 60);
  const rem = mins % 60;
  if (rem === 0) {
    return lang === "ru" ? `~${hrs} ч` : `~${hrs}h`;
  }
  return lang === "ru" ? `~${hrs} ч ${rem} мин` : `~${hrs}h ${rem}m`;
}

export function formatCircuitBreakerReasons(reasons: CircuitBreakerReason[] | undefined): string {
  return (reasons ?? [])
    .map((r) => (r.code && r.detail ? `${r.code} (${r.detail})` : r.code || r.detail || ""))
    .filter(Boolean)
    .join(", ");
}

function reasonHeadline(code: string | undefined, lang: Lang): string {
  switch (code) {
    case "h6_critical_stress":
      return lang === "ru"
        ? "Кратковременный стресс стакана / оракула (H6)"
        : "Short-term order-book / oracle stress (H6)";
    case "mark_oracle_divergence":
      return lang === "ru" ? "Расхождение Mark и Oracle цены" : "Mark vs Oracle price divergence";
    case "nav_guard_triggered":
      return lang === "ru" ? "Сработал NAV Guard автопилота" : "Autopilot NAV Guard triggered";
    case "reconciliation_drift":
      return lang === "ru" ? "Расхождение локального учёта с биржей" : "Exchange vs ledger reconciliation drift";
    case "cooldown_active":
      return lang === "ru" ? "Защитный cooldown после стресса" : "Post-stress protective cooldown";
    case "drawdown_kill_switch":
      return lang === "ru" ? "Превышен лимит просадки (kill-switch)" : "Drawdown kill-switch breached";
    case "capital_floor_breach":
      return lang === "ru" ? "Нарушен минимальный порог капитала" : "Capital floor breached";
    default:
      return code || (lang === "ru" ? "Защитный триггер риска" : "Risk protection trigger");
  }
}

/**
 * Determine whether the underlying market stress trigger has already cleared and only the
 * post-stress cooldown timer remains.
 */
export function isStressAlreadyCleared(
  cb: CircuitBreakerState,
  data: OverviewPayload | null,
): boolean {
  const reasons = cb.reasons ?? [];
  if (reasons.some((r) => r.code === "reconciliation_drift")) {
    return false;
  }
  const onlyH6OrCooldown =
    reasons.length > 0 &&
    reasons.every((r) => r.code === "h6_critical_stress" || r.code === "cooldown_active");

  if (onlyH6OrCooldown && Array.isArray(data?.onchain_events?.h6_events)) {
    const flaggedCoins = new Set<string>();
    for (const r of reasons) {
      const m = /\bcoins=([A-Za-z0-9_,-]+)/i.exec(r.detail ?? "");
      if (m) {
        for (const c of m[1].split(",")) {
          const cu = c.trim().toUpperCase();
          if (cu) flaggedCoins.add(cu);
        }
      }
    }
    const hasActiveCriticalH6 = data.onchain_events.h6_events.some((ev) => {
      const st = String(ev?.stress_type ?? "").toUpperCase();
      if (!ev?.alert || (st !== "CRASH_BOOK_STRESS" && st !== "ORACLE_DECOUPLING")) {
        return false;
      }
      if (flaggedCoins.size > 0) {
        return flaggedCoins.has(String(ev?.coin ?? "").toUpperCase());
      }
      return true;
    });
    if (!hasActiveCriticalH6) return true;
  }

  // Active market stress resets cooldown_until_ms = evaluated_at_ms + 60m on every evaluation.
  // A remaining gap below 55 min relative to evaluated_at_ms means signals were clean at last check.
  if (
    typeof cb.cooldown_until_ms === "number" &&
    typeof cb.evaluated_at_ms === "number" &&
    cb.cooldown_until_ms > cb.evaluated_at_ms
  ) {
    return cb.cooldown_until_ms - cb.evaluated_at_ms < 55 * 60_000;
  }

  return false;
}

function resolveReferenceNowMs(
  data: OverviewPayload | null,
  liveNowMs: number,
  explicitNowMs?: number,
): number {
  if (typeof explicitNowMs === "number" && Number.isFinite(explicitNowMs)) {
    return explicitNowMs;
  }
  const snapshotMs = parseUtcTs(data?.generated_at_utc);
  if (snapshotMs !== null && Math.abs(liveNowMs - snapshotMs) > 6 * 3600_000) {
    return snapshotMs;
  }
  return liveNowMs;
}

export function buildDeskNotices(params: {
  data: OverviewPayload | null;
  analyticsError: string | null;
  feBuild: BuildInfo | null;
  shaAligned: boolean;
  workerState: "online" | "stale" | "external";
  lang: Lang;
  nowMs: number;
}): DeskNotice[] {
  const { data, analyticsError, feBuild, shaAligned, workerState, lang, nowMs } = params;
  const tr = (en: string, ru: string) => (lang === "ru" ? ru : en);
  const notices: DeskNotice[] = [];

  const cb = data?.circuit_breaker;
  const cbHasReconReason = Boolean(
    cb?.tripped && (cb.reasons ?? []).some((r) => r.code === "reconciliation_drift"),
  );

  if (cb?.tripped) {
    const hardHalt = isHardCircuitBreakerHalt(cb);
    const rawReasons = formatCircuitBreakerReasons(cb.reasons);
    const primaryCode = cb.reasons?.[0]?.code;
    const primarySource = cb.reasons?.[0]?.source;
    const headline = reasonHeadline(primaryCode, lang);

    if (hardHalt) {
      notices.push({
        id: "circuit-breaker",
        severity: "danger",
        badge: String(cb.severity || "halted").toUpperCase(),
        secondaryBadge: tr("Manual ack required", "Нужен ручной сброс"),
        secondaryBadgeKind: "danger",
        title: tr("Emergency Circuit Breaker", "Аварийный стоп-кран"),
        summary: tr(
          "New risk-increasing entries are halted until manual operator acknowledgment (clear_circuit_breaker in hl-worker). Reduce-only exits remain active.",
          "Новые рисковые входы заблокированы до ручного сброса оператором (clear_circuit_breaker в hl-worker). Ордера на закрытие (reduce-only) продолжают работать.",
        ),
        recovery: cb.evaluated_at_utc
          ? tr(`Last evaluated: ${cb.evaluated_at_utc}`, `Последняя проверка: ${cb.evaluated_at_utc}`)
          : undefined,
        detail: rawReasons ? `${headline} · ${rawReasons}` : headline,
        actionLabel: tr("Open System →", "Открыть Систему →"),
        actionWorkspace: "system",
      });
    } else {
      const cooldownUntilMs =
        typeof cb.cooldown_until_ms === "number" && cb.cooldown_until_ms > 0
          ? cb.cooldown_until_ms
          : 0;
      const remainingMs = cooldownUntilMs > 0 ? cooldownUntilMs - nowMs : 0;
      const cleared = isStressAlreadyCleared(cb, data);

      let recovery: string;
      if (cooldownUntilMs > 0 && remainingMs > 0) {
        const utcStr = formatClockUtc(cooldownUntilMs);
        const localStr = formatClockLocal(cooldownUntilMs);
        const whenStr = localStr
          ? tr(`${utcStr} (${localStr} local)`, `${utcStr} (${localStr} локально)`)
          : utcStr;
        const remStr = formatRemainingDuration(remainingMs, lang);
        recovery = cleared
          ? tr(
              `Trigger already cleared — auto-recovers in ${remStr} (after ${whenStr}).`,
              `Стресс уже прошёл — снимется автоматически через ${remStr} (после ${whenStr}).`,
            )
          : tr(
              `Auto-recovers after normalization & cooldown: ${remStr} (after ${whenStr}).`,
              `Авто-снятие после нормализации и cooldown: ${remStr} (после ${whenStr}).`,
            );
      } else if (cooldownUntilMs > 0 && remainingMs <= 0) {
        recovery =
          cleared && !cbHasReconReason
            ? tr(
                "Cooldown elapsed — will auto-clear on the next health tick (≤15 min) if underlying signals remain clean.",
                "Cooldown завершён — снимется автоматически на ближайшем тике проверки (≤15 мин), если сигналы останутся чистыми.",
              )
            : tr(
                "Cooldown elapsed — will auto-clear on the next health tick once underlying signals normalize (otherwise pause extends).",
                "Cooldown завершён — снимется автоматически на ближайшем тике проверки после нормализации сигналов (иначе пауза продлится).",
              );
      } else {
        recovery = tr(
          "Auto-clears on the next health tick once underlying signals normalize.",
          "Снимется автоматически на ближайшем тике проверки после нормализации сигнала.",
        );
      }

      const isOnchain = primarySource === "onchain_events" || primaryCode === "h6_critical_stress";
      notices.push({
        id: "circuit-breaker",
        severity: "warn",
        badge: cleared && cooldownUntilMs > 0 ? "DEGRADED · COOLDOWN" : String(cb.severity || "degraded").toUpperCase(),
        secondaryBadge: tr("Auto-recover", "Авто-снятие"),
        secondaryBadgeKind: "ok",
        title: tr("Protective pause on new entries", "Защитная пауза новых входов"),
        summary: tr(
          "Only new risk-increasing entries are paused. Reduce-only exits, paper strategies, and scanners continue normally — no manual action required.",
          "Приостановлены только новые рисковые входы. Закрытие позиций (reduce-only), paper-стратегии и сканеры работают штатно — ручных действий не требуется.",
        ),
        recovery,
        detail: rawReasons ? `${headline} · ${rawReasons}` : headline,
        actionLabel: isOnchain
          ? tr("Open Market Radar →", "Открыть Сканер рынка →")
          : tr("Open System →", "Открыть Систему →"),
        actionWorkspace: isOnchain ? "radar" : "system",
      });
    }
  }

  if (data?.reconciliation && data.reconciliation.ok === false && !cbHasReconReason) {
    const breaches = (data.reconciliation.breaches ?? []).slice(0, 3).join(", ");
    notices.push({
      id: "reconciliation-drift",
      severity: "warn",
      badge: tr("RECON DRIFT", "СВЕРКА"),
      title: tr("Exchange reconciliation drift detected", "Расхождение сверки с биржей"),
      summary: tr(
        "Local ledger and Testnet exchange state diverged on the last reconciliation tick.",
        "На последнем тике сверки обнаружено расхождение локального учёта с биржей Testnet.",
      ),
      detail: breaches || undefined,
      actionLabel: tr("Open System →", "Открыть Систему →"),
      actionWorkspace: "system",
    });
  }

  if (workerState === "stale") {
    notices.push({
      id: "worker-stale",
      severity: "warn",
      badge: tr("WORKER", "ВОРКЕР"),
      title: tr("Background worker heartbeat is stale", "Пульс фонового воркера устарел"),
      summary: tr(
        "Scheduled telemetry jobs may be delayed. Check container health and job states in System.",
        "Фоновые задачи телеметрии могут отставать. Проверьте статус контейнера и задач в разделе «Система».",
      ),
      detail: data?.worker_status?.heartbeat_utc
        ? tr(
            `Last heartbeat: ${data.worker_status.heartbeat_utc}`,
            `Последний heartbeat: ${data.worker_status.heartbeat_utc}`,
          )
        : undefined,
      actionLabel: tr("Open System →", "Открыть Систему →"),
      actionWorkspace: "system",
    });
  }

  const failedJobs = (data?.worker_status?.jobs ?? []).filter((j) => j.enabled && j.state === "failed");
  if (failedJobs.length > 0) {
    notices.push({
      id: "failed-jobs",
      severity: "warn",
      badge: tr(`${failedJobs.length} FAILED`, `СБОЙ: ${failedJobs.length}`),
      title: tr("Background scheduler job failed", "Ошибка фоновой задачи планировщика"),
      summary: tr(
        "One or more scheduled jobs returned a non-zero exit code on their latest run.",
        "Одна или несколько регулярных задач завершились с ошибкой на последнем запуске.",
      ),
      detail: failedJobs.map((j) => j.name).join(", "),
      actionLabel: tr("Open System →", "Открыть Систему →"),
      actionWorkspace: "system",
    });
  }

  if (analyticsError) {
    notices.push({
      id: "analytics-error",
      severity: "warn",
      badge: "API",
      title: tr("Analytics endpoint warning", "Предупреждение загрузки аналитики"),
      summary: analyticsError,
      actionLabel: tr("Open Strategies →", "Открыть Стратегии →"),
      actionWorkspace: "strategies",
    });
  }

  if (data?.onchain_events?.any_alert) {
    const keys = (data.onchain_events.active_alert_keys ?? []).filter(Boolean);
    notices.push({
      id: "onchain-alerts",
      severity: "info",
      badge: tr("ON-CHAIN", "ON-CHAIN"),
      title: tr("On-chain market signals active", "Активны on-chain сигналы рынка"),
      summary: tr(
        "Informational microstructure signals (liquidation walls, funding basis, HLP skew, or EVM spreads) — does not block desk operation.",
        "Информационные сигналы микроструктуры (стены ликвидаций, базис фандинга, перекос HLP или спреды EVM) — работу системы не блокируют.",
      ),
      detail:
        keys.length > 0
          ? keys.slice(0, 6).join(" · ")
          : data.onchain_events.observed_at_utc || undefined,
      actionLabel: tr("Open Market Radar →", "Открыть Сканер рынка →"),
      actionWorkspace: "radar",
    });
  }

  if (!shaAligned && data) {
    notices.push({
      id: "sha-mismatch",
      severity: "info",
      badge: tr("BUILD", "СБОРКА"),
      title: tr("Frontend & Backend build SHA differ", "Версии сборки FE и BE различаются"),
      summary: tr(
        "A deploy may still be rolling out or browser assets are cached from an older build.",
        "Возможно, идёт деплой или в браузере закэширована предыдущая сборка фронтенда.",
      ),
      detail: `FE ${shortSha(feBuild?.sha)} · BE ${shortSha(data.build_info?.sha)}`,
      actionLabel: tr("Open System →", "Открыть Систему →"),
      actionWorkspace: "system",
    });
  }

  notices.sort((a, b) => SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity]);
  return notices;
}

export function NotificationCenter({
  data,
  analyticsError,
  feBuild,
  shaAligned,
  workerState,
  onNavigate,
  nowMs: explicitNowMs,
}: {
  data: OverviewPayload | null;
  analyticsError: string | null;
  feBuild: BuildInfo | null;
  shaAligned: boolean;
  workerState: "online" | "stale" | "external";
  onNavigate: (ws: WorkspaceId) => void;
  nowMs?: number;
}) {
  const { lang, t } = useLang();
  const [open, setOpen] = useState(false);
  const [liveNowMs, setLiveNowMs] = useState(() => Date.now());
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelId = useId();

  const effectiveNowMs = resolveReferenceNowMs(data, liveNowMs, explicitNowMs);

  const notices = useMemo(
    () =>
      buildDeskNotices({
        data,
        analyticsError,
        feBuild,
        shaAligned,
        workerState,
        lang,
        nowMs: effectiveNowMs,
      }),
    [data, analyticsError, feBuild, shaAligned, workerState, lang, effectiveNowMs],
  );

  const hasFutureCooldown = Boolean(
    data?.circuit_breaker?.tripped &&
      typeof data.circuit_breaker.cooldown_until_ms === "number" &&
      data.circuit_breaker.cooldown_until_ms > effectiveNowMs,
  );

  useEffect(() => {
    if (!open || !hasFutureCooldown || explicitNowMs !== undefined) return;
    setLiveNowMs(Date.now());
    const id = window.setInterval(() => setLiveNowMs(Date.now()), 30_000);
    return () => window.clearInterval(id);
  }, [open, hasFutureCooldown, explicitNowMs]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent | PointerEvent) => {
      if (containerRef.current && e.target instanceof Node && !containerRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const count = notices.length;
  const topSeverity: NoticeSeverity | null = notices[0]?.severity ?? null;
  const triggerCls =
    topSeverity === "danger"
      ? "notif-trigger-danger"
      : topSeverity === "warn"
        ? "notif-trigger-warn"
        : topSeverity === "info"
          ? "notif-trigger-info"
          : "";

  const ariaLabel =
    count > 0
      ? t(`Notifications (${count})`, `Уведомления (${count})`)
      : t("Notifications (all clear)", "Уведомления (нет активных)");

  return (
    <div className="notif-anchor" ref={containerRef}>
      <button
        ref={triggerRef}
        type="button"
        className={`btn btn-sm notif-trigger ${triggerCls} ${open ? "tab-active" : ""}`}
        aria-label={ariaLabel}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => {
          setLiveNowMs(Date.now());
          setOpen((prev) => !prev);
        }}
      >
        <svg
          className="notif-bell-icon"
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" />
          <path d="M13.73 21a2 2 0 0 1-3.46 0" />
        </svg>
        <span className="notif-trigger-label">{t("Notices", "Уведомления")}</span>
        {count > 0 && <span className={`notif-count notif-count-${topSeverity}`}>{count}</span>}
      </button>

      {open && (
        <div
          id={panelId}
          className="notif-popover"
          role="dialog"
          aria-label={t("Desk notifications", "Уведомления системы")}
        >
          <div className="notif-header">
            <div className="notif-header-title">
              <strong>{t("Notifications", "Уведомления")}</strong>
              <span className={`badge ${count > 0 ? (topSeverity === "danger" ? "badge-danger" : topSeverity === "warn" ? "badge-warn" : "badge-cyan") : "badge-ok"}`}>
                {count > 0 ? count : t("All clear", "Всё чисто")}
              </span>
            </div>
            <button
              type="button"
              className="notif-close"
              aria-label={t("Close notifications", "Закрыть уведомления")}
              onClick={() => setOpen(false)}
            >
              ×
            </button>
          </div>

          <div className="notif-list">
            {count === 0 ? (
              <div className="notif-empty">
                <div className="notif-empty-icon" aria-hidden="true">
                  ✓
                </div>
                <div className="notif-empty-title">{t("All systems normal", "Всё работает штатно")}</div>
                <div className="notif-empty-sub">
                  {t(
                    "Circuit breaker is clear, background worker is online, and no active warnings require attention.",
                    "Стоп-кран снят, фоновый воркер активен, предупреждений нет.",
                  )}
                </div>
              </div>
            ) : (
              notices.map((item) => (
                <article key={item.id} className={`notif-item notif-item-${item.severity}`}>
                  <div className="notif-item-badges">
                    <span
                      className={`badge ${
                        item.severity === "danger"
                          ? "badge-danger"
                          : item.severity === "warn"
                            ? "badge-warn"
                            : "badge-cyan"
                      }`}
                    >
                      {item.badge}
                    </span>
                    {item.secondaryBadge && (
                      <span
                        className={`badge badge-${item.secondaryBadgeKind ?? "cyan"}`}
                      >
                        {item.secondaryBadge}
                      </span>
                    )}
                  </div>

                  <div className="notif-item-title">{item.title}</div>
                  <p className="notif-item-summary">{item.summary}</p>

                  {item.recovery && <div className="notif-item-recovery">{item.recovery}</div>}
                  {item.detail && <div className="notif-item-detail mono">{item.detail}</div>}

                  {item.actionWorkspace && item.actionLabel && (
                    <button
                      type="button"
                      className="notif-action"
                      onClick={() => {
                        onNavigate(item.actionWorkspace!);
                        setOpen(false);
                      }}
                    >
                      {item.actionLabel}
                    </button>
                  )}
                </article>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
