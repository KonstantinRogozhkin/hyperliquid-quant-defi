import { fmtBps, fmtInt, fx, num } from "../helpers";
import { useLang } from "../i18n";
import type { CoinCalibration } from "../types";
import { KappaCalibrationChart } from "./Charts";
import { SectionTitle } from "./Tooltip";

type Bi = { en: string; ru: string };

/** Below this many trades the curve is a guess, whatever its R² says. */
const FEW_TRADES = 10;

const REJECT_REASONS: Record<string, Bi> = {
  high_adverse_fill_share: { en: "too many toxic fills", ru: "слишком много токсичных сделок" },
  compressed_book_spread: { en: "book spread too narrow", ru: "слишком узкий спред в стакане" },
  adverse_exceeds_book_spread: { en: "adverse move exceeds the spread", ru: "движение против нас больше спреда" },
  insufficient_windows: { en: "recording too short", ru: "слишком короткая запись" },
  insufficient_fit_points: { en: "too few points for the curve", ru: "мало точек для кривой" },
  low_r2_fit: { en: "the curve fits poorly", ru: "кривая плохо ложится на данные" },
};

function rejectText(reason: string | null | undefined, lang: "en" | "ru"): string {
  return (reason ?? "")
    .split(";")
    .map((part) => part.split(":")[0].trim())
    .filter(Boolean)
    .map((code) => REJECT_REASONS[code]?.[lang] ?? code.replace(/_/g, " "))
    .join(", ");
}

/** Avellaneda–Stoikov κ curves by coin, with the reason a calibration was refused. */
export function KappaCalibrationCards({ calibration }: { calibration: Record<string, CoinCalibration> | null | undefined }) {
  const { lang, t, p } = useLang();
  const rows = Object.values(calibration ?? {});
  if (rows.length === 0) {
    return (
      <section className="card muted">
        {t(
          "Avellaneda–Stoikov κ calibration curves will appear after the daily calibration job runs.",
          "Кривые калибровки κ Avellaneda–Stoikov появятся после выполнения суточной задачи калибровки.",
        )}
      </section>
    );
  }
  return (
    <div className="grid-2">
      {rows.map((cal) => {
        const trades = num(cal.trades_count);
        const why = rejectText(cal.calibration_reject_reason, lang);
        return (
          <section className="card" key={cal.coin} data-testid={`kappa-${cal.coin}`}>
            <div className="section-header">
              <SectionTitle k="secKappa" suffix={` (${cal.coin})`} />
              <div className="filter-row">
                {trades !== null && trades < FEW_TRADES && (
                  <span className="badge badge-warn">{t("Low sample", "Малая выборка")}: {fmtInt(trades)}</span>
                )}
                {cal.calibration_ok === false && (
                  <span className="badge badge-warn badge-wrap">{t("Rejected", "Отклонена")}{why ? `: ${why}` : ""}</span>
                )}
                <span className="badge badge-cyan">R² = {fx(cal.r2_fit, 3)}</span>
              </div>
            </div>
            <KappaCalibrationChart cal={cal} />
            <div className="kpi-sub" style={{ marginTop: 8 }}>
              κ = {fx(cal.kappa_per_bp, 3, "/bp")} · σ_τ = {fmtBps(cal.empirical_sigma_tau_bps, 2)} ·{" "}
              {t("Min half-spread", "Мин. полуспред")} = {fmtBps(cal.implied_min_half_spread_bps, 2)} ·{" "}
              {cal.trades_count} {p(cal.trades_count, "trade", "trades", "сделка", "сделки", "сделок")}
            </div>
          </section>
        );
      })}
    </div>
  );
}
