import { useMemo } from "react";
import { resolveDisplayApr, type DisplayApr } from "../displayApr";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { RESERVES } from "../portfolioHistory";
import { getStrategyGuideMeta, humanSleeveName } from "../strategyGuideMeta";
import type { AnalyticsPayload, OverviewPayload, WorkspaceId } from "../types";

const SLEEVE_COLORS = ["#8b5cf6", "#14b8a6", "#ec4899", "#2dd4bf"];

function EngineApr({ apr, days }: { apr: DisplayApr; days: number | null }) {
  const { t } = useLang();
  if (apr.displayAprPct === null) return <span>—</span>;
  const value = fmtPct(apr.displayAprPct, 1);
  return (
    <span className={signCls(apr.displayAprPct, 1)}>
      {apr.displayAprKind === "loss"
        ? days === null
          ? t(`${value} since start`, `${value} с начала`)
          : t(`${value} over ${fmtInt(days)}d`, `${value} за ${fmtInt(days)}д`)
        : apr.displayAprKind === "forecast"
          ? t(`${value} APR est.`, `${value} APR, прогноз`)
          : `${value} APR`}
    </span>
  );
}

/** The fund's four largest sleeves, with the same APR figure as the strategy catalog. */
export function HomeActiveEngines({
  data,
  analytics,
  onNavigate,
  onOpenStrategy,
}: {
  data: OverviewPayload | null;
  analytics?: AnalyticsPayload | null;
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
  onOpenStrategy?: (strategyId: string) => void;
}) {
  const { lang, t } = useLang();
  const engines = useMemo(() => {
    const pbMap = new Map((data?.payback?.strategies ?? []).map((s) => [s.strategy_id, s]));
    const lbMap = new Map((analytics?.leaderboard ?? []).map((r) => [r.id, r]));
    return (data?.autopilot?.sleeves ?? [])
      .filter((sl) => (num(sl.actual_weight_pct) ?? 0) >= 0.5)
      .sort((a, b) => (num(b.actual_weight_pct) ?? 0) - (num(a.actual_weight_pct) ?? 0))
      .slice(0, 4)
      .map((sl, idx) => {
        const guide = getStrategyGuideMeta(sl.name);
        const canonicalId = guide?.id ?? sl.name;
        const aliases = [sl.name, canonicalId, ...(guide?.aliases ?? [])];
        const pb = aliases.map((k) => pbMap.get(k)).find(Boolean);
        const lb = aliases.map((k) => lbMap.get(k)).find(Boolean);
        const allocationUsd = num(sl.allocation_usd);
        const standaloneEquity = num(pb?.current_equity_usd) ?? num(pb?.starting_capital_usd);
        const standaloneDaily = num(pb?.net_carry_per_day_usd);
        const isReserve = RESERVES.has(canonicalId);
        return {
          id: canonicalId,
          name: humanSleeveName(sl.name, lang),
          color: SLEEVE_COLORS[idx % SLEEVE_COLORS.length],
          weightPct: num(sl.actual_weight_pct) ?? 0,
          allocationUsd,
          isReserve,
          apr: resolveDisplayApr({
            id: canonicalId,
            isMaster: false,
            isReserve,
            payback: pb,
            leaderboard: lb,
            data,
            analytics: analytics ?? null,
            autopilotPayback: pbMap.get("autopilot"),
          }),
          days: num(lb?.days_tracked) ?? num(pb?.days_observed),
          dailyUsd:
            standaloneDaily !== null && allocationUsd !== null && standaloneEquity !== null && standaloneEquity > 0
              ? standaloneDaily * (allocationUsd / standaloneEquity)
              : standaloneDaily,
          positions: pb?.open_positions_count ?? null,
          hasDetail: Boolean(guide?.hasDetailModal),
        };
      });
  }, [data, analytics, lang]);

  if (engines.length === 0) return null;
  return (
    <section className="card" data-testid="home-active-engines">
      <div className="section-header">
        <div>
          <h2 className="section-title">{t("Active Fund Engines", "Активные двигатели фонда")}</h2>
          <div className="section-sub">
            {t(
              "Top capital-allocated sleeves working inside Autopilot right now",
              "Ключевые стратегии с живой аллокацией капитала в Автопилоте прямо сейчас",
            )}
          </div>
        </div>
        <button type="button" className="btn btn-sm" onClick={() => onNavigate("strategies", "showcase")}>
          {t("🤖 All Strategies Table →", "🤖 Таблица всех стратегий →")}
        </button>
      </div>

      <div className="home-engines-grid">
        {engines.map((eng) => (
          <button
            key={eng.id}
            type="button"
            className="home-engine-card"
            onClick={() => {
              if (eng.hasDetail && onOpenStrategy) onOpenStrategy(eng.id);
              else onNavigate("strategies", "showcase");
            }}
          >
            <div className="home-opp-top">
              <span className="home-engine-name">
                <span className="home-alloc-swatch" style={{ background: eng.color }} aria-hidden="true" />
                <strong>{eng.name}</strong>
              </span>
              <span className="badge badge-cyan mono">{fx(eng.weightPct, 1, "%")}</span>
            </div>
            <div className="home-engine-metrics mono">
              <EngineApr apr={eng.apr} days={eng.days} />
              <span className="muted">{eng.allocationUsd !== null ? fmtUsd(eng.allocationUsd, 0) : "—"}</span>
            </div>
            <div className="section-sub mono">
              {eng.dailyUsd !== null
                ? `${fmtSignedUsd(eng.dailyUsd, 0)}/${t("d", "д")}`
                : eng.isReserve
                  ? t("Passive reserve / steady yield", "Пассивный резерв / базовая доходность")
                  : t("Daily pace is not tracked", "Темп за день не ведётся")}
              {eng.positions !== null ? ` · ${eng.positions} ${t("pos", "поз.")}` : ""}
            </div>
          </button>
        ))}
      </div>
    </section>
  );
}
