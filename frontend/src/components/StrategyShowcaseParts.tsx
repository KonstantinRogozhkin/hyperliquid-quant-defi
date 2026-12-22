import { fmtPct } from "../helpers";
import { useLang } from "../i18n";
import { trailing30d, type CatalogStrategyItem, type RiskLevel } from "../strategyCatalog";
import { MiniSpark } from "./HomeVisuals";
import { signCls } from "../helpers";

export function RiskBadge({
  level,
  leveragedReserve = false,
}: {
  level: RiskLevel | null;
  leveragedReserve?: boolean;
}) {
  const { t } = useLang();
  if (!level) return <span className="sc2-risk is-sandbox">{t("Paper only", "Только на бумаге")}</span>;
  if (level === "unrated") {
    if (leveragedReserve) {
      return (
        <span
          className="sc2-risk is-unrated-warn"
          title={t(
            "No standalone drawdown series yet; holds leveraged DeFi/Pendle loops (borrow & depeg risk)",
            "Нет отдельной кривой просадки; держит DeFi/Pendle-циклы с плечом (риск ставки и депега)",
          )}
        >
          {t("No DD · 2x DeFi", "Нет DD · 2x DeFi")}
        </span>
      );
    }
    return (
      <span
        className="sc2-risk is-unrated"
        title={t(
          "Maximum drawdown is not tracked separately for this sleeve yet",
          "Максимальная просадка для этого рукава отдельно не рассчитывается",
        )}
      >
        {t("No DD data", "Нет данных о DD")}
      </span>
    );
  }
  const label =
    level === "low"
      ? t("Low risk", "Низкий риск")
      : level === "medium"
        ? t("Medium risk", "Средний риск")
        : t("High risk", "Высокий риск");
  return (
    <span
      className={`sc2-risk is-${level}`}
      title={t("Based on the strategy's maximum net drawdown so far", "По максимальной просадке стратегии за всё время")}
    >
      {label}
    </span>
  );
}

export function Trend30({ item }: { item: CatalogStrategyItem }) {
  const { t } = useLang();
  const { values, changePct } = trailing30d(item);
  if (values.length < 3) return <span className="muted">—</span>;
  return (
    <span className="sc2-trend">
      <MiniSpark values={values} label={t("NAV, last 30 days", "Капитал за 30 дней")} />
      {changePct !== null && <span className={`sc2-trend-chip ${signCls(changePct)}`}>{fmtPct(changePct, 2)}</span>}
    </span>
  );
}

export function aprLabel(item: CatalogStrategyItem, suffix: string): string {
  return item.displayAprPct === null ? "—" : `${fmtPct(item.displayAprPct, 2, false)}${suffix}`;
}

export function AprMeta({ item, proMode = false }: { item: CatalogStrategyItem; proMode?: boolean }) {
  const { t } = useLang();
  if (item.displayAprKind === "rate") {
    return <small className="sc2-apr-meta">{t("Live rate", "Текущая ставка")}</small>;
  }
  if (item.displayAprKind === "forecast") {
    return <small className="sc2-apr-meta">{t("Est. pace", "Прогноз")}</small>;
  }
  if (item.displayAprKind === "realized" && item.isShortHistory && item.daysTracked !== null) {
    const days = Math.round(item.daysTracked);
    const periodText = item.netReturnPct !== null ? ` (${fmtPct(item.netReturnPct, 1)})` : "";
    const isExtreme = Math.abs(item.displayAprPct ?? 0) >= 50;
    return (
      <small
        className={`sc2-apr-meta${isExtreme ? " is-short" : ""}`}
        title={t(
          `Annualized over only ${days} days of history — compare with actual period return`,
          `Пересчитано в годовые по ${days} дн. истории — ориентируйтесь на фактический результат за период`,
        )}
      >
        {t(`${days}d`, `за ${days}д`)}
        {periodText}
      </small>
    );
  }
  if (
    proMode &&
    item.displayAprKind === "realized" &&
    item.forecastAprPct !== null &&
    Math.abs(item.forecastAprPct - (item.displayAprPct ?? 0)) >= 1
  ) {
    return (
      <small className="sc2-apr-meta">
        {t("Est.", "Прогноз")} {fmtPct(item.forecastAprPct, 1, false)}
      </small>
    );
  }
  return null;
}
