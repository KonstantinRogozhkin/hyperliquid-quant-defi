import { fmtInt, fmtPct } from "../helpers";
import { isPeriodReturn, type DisplayAprKind } from "../displayApr";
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

/** A loss or an unproven gain is the result of the whole period, so it never gets the "a year" suffix. */
export function aprLabel(item: CatalogStrategyItem, suffix: string): string {
  if (item.displayAprPct === null) return "—";
  return `${fmtPct(item.displayAprPct, 2, false)}${isPeriodReturn(item.displayAprKind) ? "" : suffix}`;
}

/** "loss over 40d" / "over 24d, not proven": what a figure that is not a yearly rate means. */
export function periodReturnLabel(kind: DisplayAprKind, daysTracked: number | null, t: (en: string, ru: string) => string): string {
  const days = daysTracked === null ? null : fmtInt(daysTracked);
  if (kind === "unproven") {
    return days === null ? t("since start, not proven", "с начала, не доказано") : t(`over ${days}d, not proven`, `за ${days}д, не доказано`);
  }
  return days === null ? t("loss since start", "убыток с начала") : t(`loss over ${days}d`, `убыток за ${days}д`);
}

export function periodReturnTitle(kind: DisplayAprKind, t: (en: string, ru: string) => string): string {
  return kind === "unproven"
    ? t(
        "Net result since the start, not annualized: it cannot be told from luck yet",
        "Чистый результат с начала, не в годовых: пока его не отличить от случайного",
      )
    : t(
        "Net result since the start, not annualized: a loss has no annual rate",
        "Чистый результат с начала, не в годовых: убыток в годовые не пересчитывается",
      );
}

export function MasterAprMeta({ item }: { item: CatalogStrategyItem }) {
  const { t } = useLang();
  if (item.displayAprKind !== "realized") return <AprMeta item={item} />;
  if (item.forecastAprPct === null) return null;
  return (
    <small className="sc2-apr-meta">
      {t("Est. pace", "Прогноз темпа")}: {fmtPct(item.forecastAprPct, 1)}
    </small>
  );
}

export function AprMeta({ item, proMode = false }: { item: CatalogStrategyItem; proMode?: boolean }) {
  const { t } = useLang();
  if (item.displayAprKind === "rate") {
    return <small className="sc2-apr-meta">{t("Live rate", "Текущая ставка")}</small>;
  }
  if (isPeriodReturn(item.displayAprKind)) {
    return (
      <small className="sc2-apr-meta" title={periodReturnTitle(item.displayAprKind, t)}>
        {periodReturnLabel(item.displayAprKind, item.daysTracked, t)}
        {item.forecastAprPct !== null && ` · ${t("est. pace", "прогноз")} ${fmtPct(item.forecastAprPct, 1)}`}
      </small>
    );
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
