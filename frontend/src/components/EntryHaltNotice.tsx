import { entryHaltReason } from "../fundBreaker";
import { useLang } from "../i18n";
import type { OverviewPayload } from "../types";

/** Shown while the circuit breaker bars new positions: for one book from its own state, else for all of them. */
export function EntryHaltNotice({ data, strategyId }: { data: OverviewPayload | null; strategyId?: string }) {
  const { t } = useLang();
  const reason = entryHaltReason(data, strategyId);
  if (!reason) return null;
  return (
    <div className="alert-banner" role="status" data-testid="entry-halt">
      <strong>{t("Circuit breaker: no new positions.", "Стоп-кран: новые позиции не открываются.")}</strong>{" "}
      {t("Exits, stops and accounting keep working. Reason", "Выходы, стопы и учёт работают. Причина")}:{" "}
      {t(reason.en, reason.ru)}
    </div>
  );
}
