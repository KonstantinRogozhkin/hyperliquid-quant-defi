import { fmtInt } from "../helpers";
import { useLang } from "../i18n";
import { splitIntegrityErrors } from "../pipelineDailyStats";

export function PipelineIntegrityNotice({
  errors,
  activeRegistryModels,
}: {
  errors: readonly string[] | null | undefined;
  activeRegistryModels: number;
}) {
  const { t } = useLang();
  const { pendingTickOnly, blockingErrors } = splitIntegrityErrors(errors);

  if (blockingErrors.length > 0) {
    return (
      <div role="alert" className="pipe-passport-alert" data-testid="pipeline-integrity-alert">
        {t("Admission suspended. Check inputs and registry.", "Допуск приостановлен. Проверьте данные и реестр.")}{" "}
        <code>{(errors ?? []).join(" · ")}</code>
      </div>
    );
  }

  if (pendingTickOnly) {
    return (
      <div role="status" className="pipe-pending-notice" data-testid="pipeline-pending-tick-notice">
        <strong>{t("Registry synced — awaiting next hourly tick.", "Реестр обновлён — ждём ближайший часовой тик.")}</strong>{" "}
        {t(
          `${fmtInt(activeRegistryModels)} active strategies are loaded and will start live tracking at the next scheduled run (:05 / :12 UTC). Capital admission stays paused until that tick completes.`,
          `Загружено ${fmtInt(activeRegistryModels)} активных стратегий; они включатся в расчёт на ближайшем плановом тике (:05 / :12 UTC). До завершения тика выпуск новых долей временно на паузе.`,
        )}{" "}
        <code>registry_pending_tick</code>
      </div>
    );
  }

  return null;
}
