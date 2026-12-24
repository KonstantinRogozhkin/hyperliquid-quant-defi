import { useMemo } from "react";
import { fmtInt, fmtPct, fmtSignedUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort } from "../tableSort";
import { buildTrialSortSpec, TRIAL_PROFILE_TEXT, trialCapsLine } from "../tableSorts/portfolioSorts";
import type { AutopilotTrial } from "../types";
import { MiniSpark } from "./HomeVisuals";
import { GlossarySortTh } from "./SortTh";

export function AutopilotTrialBoard({ trial }: { trial?: AutopilotTrial | null }) {
  const { t, lang } = useLang();
  const rows = useMemo(() => Object.entries(trial?.profiles ?? {}), [trial]);
  const text = (key: string) => (TRIAL_PROFILE_TEXT[key] ? TRIAL_PROFILE_TEXT[key][lang === "ru" ? "ru" : "en"] : key);
  const spec = useMemo(() => buildTrialSortSpec(text), [lang]); // eslint-disable-line react-hooks/exhaustive-deps
  const sort = useColumnSort(rows, spec, { lang });
  if (!trial || !rows.length) return null;

  const live = trial.live_profile;
  const days = num(trial.days) ?? 0;
  const review = Math.max(1, num(trial.review_days) ?? 30);
  const progress = Math.min(1, days / review);
  const headline = live ? trial.comparisons.find((c) => c.candidate === live) : undefined;
  const since = trial.start_ms ? new Date(trial.start_ms).toISOString().slice(0, 16).replace("T", " ") + " UTC" : null;
  const statusText =
    trial.status === "review"
      ? t("Ready for review", "Готов к разбору")
      : trial.status === "invalid_coverage"
        ? t("Gap in data — restarting", "Пробел в данных — перезапуск")
        : t("Collecting data", "Набор данных");

  return (
    <section className="card fund-watch trial-board" data-testid="autopilot-trial-board">
      <div className="fund-watch-heading">
        <strong>{t("Risk profiles — forward trial", "Профили риска — сравнение вживую")}</strong>
        <span className={`badge ${trial.status === "invalid_coverage" ? "badge-warn" : trial.complete ? "badge-ok" : "badge-cyan"}`}>
          {statusText}
        </span>
        {since && <span className="muted">{t("since", "с")} {since}</span>}
      </div>

      <p className="muted trial-board-note">
        {t(
          "Every profile replays the same market and sleeves with its own risk limits, starting from the same capital. Excess is P&L above compounded Tier-0 lending.",
          "Каждый профиль прогоняет тот же рынок и те же стратегии со своими лимитами риска на одинаковом капитале. «Сверх Tier-0» — результат выше простого лендинга с капитализацией.",
        )}
      </p>

      {headline && (
        <div className="trial-board-headline">
          <span>
            {t("Live profile", "Боевой профиль")} {headline.candidate} {t("vs", "против")} {headline.baseline}
          </span>
          <b className={signCls(headline.delta_excess_usd)}>{fmtSignedUsd(headline.delta_excess_usd)}</b>
          <span className="muted">
            {headline.evidence_sufficient
              ? t("Statistically supported", "Подтверждено статистикой")
              : t("Not yet significant", "Пока не значимо")}
          </span>
        </div>
      )}

      <div
        className="fund-tile-meter"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={review}
        aria-valuenow={days}
        aria-label={t("Days collected toward the review", "Набрано дней до разбора")}
        title={`${fmtInt(days)} / ${fmtInt(review)}`}
      >
        <span style={{ width: `${Math.max(2, progress * 100)}%` }} />
      </div>
      <small className="muted">
        {t("Full UTC days", "Полных суток UTC")}: {fmtInt(days)} / {fmtInt(review)}
      </small>

      <div className="table-wrap">
        <table className="trial-board-table">
          <thead>
            <tr>
              <GlossarySortTh label={t("Profile", "Профиль")} {...sort.thProps("profile")} />
              <GlossarySortTh label={t("P&L", "Результат")} {...sort.thProps("pnl", true)} />
              <GlossarySortTh label={t("Over Tier-0", "Сверх Tier-0")} {...sort.thProps("excess", true)} />
              <GlossarySortTh label={t("Max drawdown", "Макс. просадка")} {...sort.thProps("dd", true)} />
              <GlossarySortTh label={t("Trend", "Динамика")} {...sort.thProps("trend", true)} />
              <GlossarySortTh label={t("Evidence", "Статистика")} {...sort.thProps("evidence", true)} />
            </tr>
          </thead>
          <tbody>
            {sort.sorted.map(([key, p]) => (
              <tr key={key} className={p.is_live ? "is-live" : undefined}>
                <td>
                  <b>{key}</b> {text(key)}
                  {p.is_live && <span className="badge badge-ok trial-live">{t("live", "в работе")}</span>}
                  {trialCapsLine(p, t) && <small className="muted trial-caps">{trialCapsLine(p, t)}</small>}
                </td>
                <td className={`num ${signCls(p.net_pnl_usd)}`}>{fmtSignedUsd(p.net_pnl_usd)}</td>
                <td className={`num ${signCls(p.excess_usd)}`}>{fmtSignedUsd(p.excess_usd)}</td>
                <td className="num">{fmtPct(p.max_drawdown_pct, 2, false)}</td>
                <td>
                  <MiniSpark
                    values={[0, ...p.cum_daily_excess_usd]}
                    label={t("Cumulative daily excess over Tier-0", "Накопленный результат сверх Tier-0 по дням")}
                  />
                </td>
                <td className={p.evidence_sufficient ? "pos" : "muted"}>
                  {!p.coverage
                    ? t("Gap in data", "Пробел в данных")
                    : p.evidence_sufficient
                      ? t("Proven", "Доказано")
                      : t("Not enough data", "Мало данных")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
