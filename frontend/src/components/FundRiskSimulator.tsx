import { useState } from "react";
import {
  OVERLAY_GOVERNORS,
  RISK_SCENARIOS,
  V3_ALLOCATION_SEGMENTS,
  type RiskScenarioId,
} from "../fundGuideData";
import { useLang } from "../i18n";

export function FundRiskSimulator() {
  const { lang, t } = useLang();
  const [scenarioId, setScenarioId] = useState<RiskScenarioId>("normal");
  const pick = (bi: { en: string; ru: string }) => (lang === "ru" ? bi.ru : bi.en);

  const scenario = RISK_SCENARIOS.find((s) => s.id === scenarioId) ?? RISK_SCENARIOS[0];

  return (
    <section className="fw-section" aria-labelledby="fw-capital-heading">
      <div className="fw-section-head">
        <div>
          <h2 id="fw-capital-heading" className="fw-section-title">
            {t("Capital Anatomy (V3) & Overlay Governors", "Анатомия капитала (V3) и регуляторы оверлея")}
          </h2>
          <p className="fw-section-sub">
            {t(
              "Base 100% allocation plus up to +15% Portable Alpha Overlay on yield-bearing collateral.",
              "Базовое распределение 100% плюс до +15% Portable Alpha Overlay поверх доходного залога.",
            )}
          </p>
        </div>
      </div>

      <div
        className="fw-alloc-bar"
        role="img"
        aria-label={t(
          "V3 target weights: 40% Yield Stack, 35% Promoted Pool, 15% CEXxDEX, 5% Micro-Alpha, 5% Tier-0, plus 15% overlay",
          "Целевые веса V3: 40% Yield Stack, 35% Пул альф, 15% CEXxDEX, 5% Micro-Alpha, 5% Tier-0, плюс 15% оверлей",
        )}
      >
        {V3_ALLOCATION_SEGMENTS.map((seg) => (
          <div
            key={seg.id}
            className="fw-alloc-seg"
            style={{ width: `${Math.round((seg.pct / 115) * 100)}%`, background: seg.color }}
            title={`${pick(seg.label)}: ${seg.pct}%`}
          >
            {seg.pct >= 8 ? `${seg.pct}%` : ""}
          </div>
        ))}
        <div
          className="fw-alloc-seg overlay"
          style={{ width: `${Math.round((15 / 115) * 100)}%` }}
          title={t("Portable Alpha Overlay: up to +15% NAV", "Portable Alpha Overlay: до +15% NAV")}
        >
          +15%
        </div>
      </div>

      <div className="fw-alloc-legend">
        {V3_ALLOCATION_SEGMENTS.map((seg) => (
          <div key={seg.id} className="fw-alloc-item">
            <div className="fw-alloc-item-top">
              <span>
                <span className="fw-swatch" style={{ background: seg.color }} />
                {pick(seg.label)}
              </span>
              <span style={{ fontFamily: "var(--mono)" }}>{seg.pct}%</span>
            </div>
            <div className="fw-alloc-item-sub">{pick(seg.detail)}</div>
          </div>
        ))}
        <div className="fw-alloc-item">
          <div className="fw-alloc-item-top">
            <span>
              <span className="fw-swatch" style={{ background: "var(--cyan)" }} />
              {t("Portable Alpha", "Portable Alpha")}
            </span>
            <span style={{ fontFamily: "var(--mono)", color: "var(--cyan)" }}>+15%</span>
          </div>
          <div className="fw-alloc-item-sub">
            {t("Extra exposure only while all 4 governors are green", "Доп. экспозиция только при зелёных 4 регуляторах")}
          </div>
        </div>
      </div>

      <div className="fw-gov-grid">
        {OVERLAY_GOVERNORS.map((gov) => (
          <div key={gov.code} className="fw-gov-card">
            <div className="fw-gov-code">{gov.code}</div>
            <div className="fw-gov-title">{pick(gov.title)}</div>
            <div className="fw-gov-val">{gov.threshold}</div>
            <div className="fw-gov-note">{pick(gov.note)}</div>
          </div>
        ))}
      </div>

      <div className="fw-sim-box">
        <div className="fw-section-head">
          <div>
            <h3 className="fw-section-title">
              {t("Interactive Risk Mode Simulator", "Симулятор защитных режимов")}
            </h3>
            <p className="fw-section-sub">
              {t(
                "Pick a stress scenario to see exactly how Autopilot reacts to each sleeve, the overlay, and freed cash.",
                "Выберите сценарий стресса, чтобы увидеть реакцию автопилота по каждому рукаву, оверлею и свободному кэшу.",
              )}
            </p>
          </div>
          <div className="fw-pill-row" role="group" aria-label={t("Risk scenarios", "Сценарии риска")}>
            {RISK_SCENARIOS.map((item) => {
              const active = item.id === scenario.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={active}
                  data-testid={`fw-scenario-${item.id}`}
                  className={`fw-filter-btn ${active ? `active tone-${item.tone}` : ""}`}
                  onClick={() => setScenarioId(item.id)}
                >
                  {pick(item.title)}
                </button>
              );
            })}
          </div>
        </div>

        <div className="fw-sim-grid" data-testid="fw-sim-panel">
          <div className="fw-sim-table">
            {scenario.sleeves.map((row, idx) => (
              <div key={idx} className="fw-sim-row">
                <strong>{pick(row.sleeve)}</strong>
                <span style={{ fontFamily: "var(--mono)", color: "var(--muted)" }}>{row.target}</span>
                <span className={`fw-status-pill ${row.statusTone}`}>{pick(row.status)}</span>
              </div>
            ))}
          </div>

          <aside className="fw-sim-summary">
            <div className="fw-sim-kv">
              <span className="muted">{t("Trigger", "Условие")}</span>
              <strong style={{ textAlign: "right" }}>{pick(scenario.trigger)}</strong>
            </div>
            <div className="fw-sim-kv">
              <span className="muted">{t("Overlay (+15%)", "Оверлей (+15%)")}</span>
              <span className={`fw-status-pill ${scenario.overlayTone}`}>{pick(scenario.overlayState)}</span>
            </div>
            <div className="fw-sim-kv">
              <span className="muted">{t("Cash destination", "Куда уходят средства")}</span>
              <strong style={{ textAlign: "right", fontFamily: "var(--mono)" }}>
                {pick(scenario.cashDestination)}
              </strong>
            </div>
            <div className="fw-sim-kv">
              <span className="muted">{t("Recovery rule", "Выход из режима")}</span>
              <span style={{ textAlign: "right" }}>{pick(scenario.recovery)}</span>
            </div>
            <p className="fw-inspector-summary" style={{ color: "var(--muted)", fontSize: 12 }}>
              {pick(scenario.summary)}
            </p>
          </aside>
        </div>
      </div>
    </section>
  );
}
