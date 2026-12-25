import { useLang } from "../i18n";
import type { OverviewPayload } from "../types";

/** No signal cards: the market is calm only if a fresh on-chain scan says so. */
export function SignalsEmpty({ data }: { data: OverviewPayload | null }) {
  const { t } = useLang();
  const scan = data?.onchain_events;
  return (
    <div className="muted">
      {!scan
        ? t("No signal data: the state of the market is unknown now.", "Нет данных о сигналах: состояние рынка сейчас неизвестно.")
        : data?.artifact_freshness?.onchain_events?.is_stale
          ? t(
              `The last signal scan is out of date (${scan.observed_at_utc ?? "—"}): the state of the market is unknown now.`,
              `Последний скан сигналов устарел (${scan.observed_at_utc ?? "—"}): состояние рынка сейчас неизвестно.`,
            )
          : t(
              "Market microstructure is currently calm — no dense whale liquidation walls or stress alerts.",
              "Рынок в спокойном режиме — крупных стенок ликвидаций и аномалий стакана сейчас нет.",
            )}
    </div>
  );
}
