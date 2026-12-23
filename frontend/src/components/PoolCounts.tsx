import { fmtInt } from "../helpers";
import { useLang } from "../i18n";
import type { PromotedAlphaPoolSummary } from "../types";

export function PoolCounts({ pool }: { pool?: PromotedAlphaPoolSummary | null }) {
  const { t } = useLang();
  if (!pool) return null;
  const registered = pool.registry_active_models ?? pool.models?.filter((m) => m.status === "active").length;
  return (
    <>
      {t("Active in registry", "Активны в реестре")} {fmtInt(registered)} / {fmtInt(pool.total_models)}
      {" · "}{t("With signal", "С сигналом")} {fmtInt(pool.active_models)}
      {" · "}{t("In ensemble", "В ансамбле")} {fmtInt(pool.capital_eligible_models)}
      {(pool.quarantined_models ?? 0) > 0 && (
        <>
          {" · "}{t("Quarantined", "В карантине")} {fmtInt(pool.quarantined_models)}
        </>
      )}
    </>
  );
}
