import { useMemo } from "react";
import { fx, num, shortSha, workerLiveness } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort } from "../tableSort";
import { ARTIFACT_SORT_SPEC, JOB_SORT_SPEC } from "../tableSorts/opsSorts";
import type { BuildInfo, OverviewPayload } from "../types";
import { GlossarySortTh } from "./SortTh";
import { KpiLabel, SectionTitle } from "./Tooltip";

export function SystemWorkspace({
  data,
  feBuild,
  refreshSec,
  onRefreshSecChange,
  onManualRefresh,
}: {
  data: OverviewPayload | null;
  feBuild: BuildInfo | null;
  refreshSec: number;
  onRefreshSecChange: (sec: number) => void;
  onManualRefresh: () => void;
}) {
  const { lang, t } = useLang();
  const jobs = useMemo(() => data?.worker_status?.jobs ?? [], [data]);
  const artifacts = useMemo(() => Object.entries(data?.artifact_freshness ?? {}), [data]);
  const jobSort = useColumnSort(jobs, JOB_SORT_SPEC, { lang });
  const artSort = useColumnSort(artifacts, ARTIFACT_SORT_SPEC, { lang });
  const beSha = data?.build_info?.sha ?? "dev";
  const feSha = feBuild?.sha ?? "dev";
  const shaAligned = (feSha === "dev" && beSha === "dev") || (feSha !== "dev" && beSha === feSha);

  return (
    <div className="stack" data-testid="system-workspace">
      <section className="card" style={{ padding: "12px 16px" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <div>
            <h2 className="section-title">
              {t("System Health, Background Jobs & Build Info", "Здоровье системы, фоновые задачи и сборка")}
            </h2>
            <div className="section-sub">
              {t(
                "Worker scheduler status, data freshness SLAs, and auto-refresh cadence",
                "Статус фонового планировщика, свежесть данных и настройка частоты автообновления",
              )}
            </div>
          </div>

          <div className="controls">
            <span className={`pill ${shaAligned ? "pill-info" : "pill-warn"}`}>
              FE {shortSha(feSha)} · BE {shortSha(beSha)}
            </span>
            <select
              className="select"
              aria-label={t("Auto refresh interval", "Интервал автообновления")}
              value={refreshSec}
              onChange={(e) => onRefreshSecChange(Number(e.target.value))}
            >
              <option value={30}>{t("Auto 30s", "Авто 30с")}</option>
              <option value={60}>{t("Auto 60s", "Авто 60с")}</option>
              <option value={0}>{t("Manual", "Вручную")}</option>
            </select>
            <button type="button" className="btn" onClick={onManualRefresh}>
              {t("Refresh", "Обновить")}
            </button>
          </div>
        </div>
      </section>

      <section className="kpi-grid">
        <div className="card">
          <KpiLabel k="kpiHeartbeat" />
          <div className="kpi-value">
            {(() => {
              if (!data?.worker_status) return t("EXTERNAL / CRON", "ВНЕШНИЙ / CRON");
              const live = workerLiveness(data.worker_status.heartbeat_utc ?? null, data.generated_at_utc);
              return live === "online" ? (
                t("ONLINE", "ОНЛАЙН")
              ) : (
                <span className="warn">{t("STALE", "УСТАРЕЛ")}</span>
              );
            })()}
          </div>
          <div className="kpi-sub">
            {data?.worker_status?.heartbeat_utc ??
              t(
                "Run hl-worker container to report heartbeat",
                "Запустите контейнер hl-worker, чтобы появился пульс",
              )}
          </div>
        </div>

        <div className="card">
          <KpiLabel k="kpiExecGate" />
          <div className="kpi-value">
            {data?.worker_status?.testnet_execution_enabled
              ? t("ENABLED", "ВКЛЮЧЕН")
              : t("READ-ONLY", "ТОЛЬКО ЧТЕНИЕ")}
          </div>
          <div className="kpi-sub">
            Telegram: {data?.worker_status?.telegram_enabled ? t("ON", "ВКЛ") : t("OFF", "ВЫКЛ")}
          </div>
        </div>

        <div className="card">
          <KpiLabel k="kpiFeSha" />
          <div className="kpi-value">{shortSha(feSha)}</div>
          <div className="kpi-sub">{feBuild?.built_at || t("local / dev", "локально / dev")}</div>
        </div>

        <div className="card">
          <KpiLabel k="kpiBeSha" />
          <div className="kpi-value">{shortSha(beSha)}</div>
          <div className="kpi-sub">{data?.build_info?.built_at || t("local / dev", "локально / dev")}</div>
        </div>
      </section>

      <section className="card">
        <div className="section-header">
          <SectionTitle k="secJobs" />
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <GlossarySortTh k="colJob" {...jobSort.thProps("name")} />
                <GlossarySortTh k="colCron" {...jobSort.thProps("cron")} />
                <GlossarySortTh k="colState" {...jobSort.thProps("state")} />
                <GlossarySortTh k="colLastFinished" {...jobSort.thProps("last_finished", true)} />
                <GlossarySortTh k="colDuration" {...jobSort.thProps("duration", true)} />
                <GlossarySortTh k="colOkFail" {...jobSort.thProps("ok_fail", true)} />
                <GlossarySortTh k="colNextRun" {...jobSort.thProps("next_run")} />
              </tr>
            </thead>
            <tbody>
              {jobSort.sorted.map((j) => (
                <tr key={j.name}>
                  <td>
                    <strong>{j.name}</strong>
                    <div className="section-sub">{j.description}</div>
                  </td>
                  <td className="mono">{j.cron_expr}</td>
                  <td>
                    <span className={`badge ${j.state === "ok" ? "badge-ok" : j.state === "failed" ? "badge-danger" : j.state === "running" ? "badge-cyan" : "badge-warn"}`}>
                      {lang === "ru"
                        ? ({ ok: "ок", failed: "сбой", running: "выполняется", interrupted: "прервана", disabled: "выкл.", idle: "ожидание" }[j.state] ?? j.state)
                        : j.state}
                    </span>
                    {!j.enabled && <div className="section-sub">{j.status_reason}</div>}
                    {j.last_error && (
                      <div
                        className={`section-sub ${j.state === "interrupted" ? "warn" : "neg"} mono`}
                        style={{ whiteSpace: "normal", maxWidth: 320 }}
                      >
                        {j.last_error}
                      </div>
                    )}
                  </td>
                  <td className="mono">{j.last_finished_at_utc ?? "—"}</td>
                  <td className="num">{fx(j.last_duration_s, 1, t("s", "с"))}</td>
                  <td className="num">
                    {j.runs_ok} / {j.runs_failed}
                  </td>
                  <td className="mono">{j.next_run_utc}</td>
                </tr>
              ))}
              {(data?.worker_status?.jobs ?? []).length === 0 && (
                <tr>
                  <td colSpan={7} className="muted">
                    {t(
                      "No container worker heartbeat yet (expected when previewing local data without worker).",
                      "Пульса от воркера пока нет (это нормально при просмотре локальных данных без воркера).",
                    )}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="section-header">
          <SectionTitle k="secFreshness" />
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <GlossarySortTh k="colArtifact" {...artSort.thProps("key")} />
                <GlossarySortTh k="colPath" {...artSort.thProps("path")} />
                <GlossarySortTh k="colFileStatus" {...artSort.thProps("status", true)} />
                <GlossarySortTh k="colUpdated" {...artSort.thProps("updated", true)} />
                <GlossarySortTh k="colAgeMin" {...artSort.thProps("age", true)} />
              </tr>
            </thead>
            <tbody>
              {artSort.sorted.map(([key, info]) => {
                const ageM = num(info.age_minutes);
                const slaM = num(info.expected_sla_minutes);
                const isFast = key === "onchain_events" || key === "testnet_risk" || key === "worker_status";
                const isDaily = key === "mm_calibration" || key === "settlement_study" || key === "benchmarks";
                const warnMin = slaM !== null && slaM > 0 ? slaM : isFast ? 45 : isDaily ? 1620 : 300;
                const critMin = warnMin * 2.5;
                const ageCls =
                  ageM === null
                    ? ""
                    : ageM > critMin
                      ? "neg"
                      : info.is_stale || ageM > warnMin
                        ? "warn"
                        : "";
                return (
                  <tr key={key}>
                    <td>
                      <strong>{key}</strong>
                    </td>
                    <td className="mono">{info.path}</td>
                    <td>
                      <span className={`badge ${info.exists ? "badge-ok" : "badge-warn"}`}>
                        {info.exists ? t("present", "есть") : t("pending", "ожидание")}
                      </span>
                    </td>
                    <td className="mono">{info.updated_at_utc ?? "—"}</td>
                    <td className={`num ${ageCls}`}>{fx(info.age_minutes, 1)}</td>
                  </tr>
                );
              })}
              {Object.keys(data?.artifact_freshness ?? {}).length === 0 && (
                <tr>
                  <td colSpan={5} className="muted">
                    {t("No artifact freshness metadata available yet.", "Метаданные свежести артефактов пока недоступны.")}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
