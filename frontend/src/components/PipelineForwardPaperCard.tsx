import { useState } from "react";
import { DEFAULT_FORWARD_PAPER_CANDIDATES } from "../forwardPaperDefaults";
import { fmtInt, fmtPct, fx } from "../helpers";
import { useLang } from "../i18n";
import { venueTag } from "../pipelineCandidateLabels";
import type { ForwardPaperSummary, UwFeedSummary } from "../types";
import { PipelineGoal100Table } from "./PipelineGoal100Table";

/** Page 2 of the pipeline: strategies collecting live out-of-sample history outside the pool, in one table. */
export function PipelineForwardPaperCard({
  summary,
  uwFeedSummary = null,
}: {
  summary: ForwardPaperSummary | null;
  uwFeedSummary?: UwFeedSummary | null;
}) {
  const { t } = useLang();
  const [showVenues, setShowVenues] = useState(false);
  const candidates = summary?.candidates?.length ? summary.candidates : DEFAULT_FORWARD_PAPER_CANDIDATES;
  const venueHealth = summary?.venue_health ?? {};
  const venueEntries = Object.entries(venueHealth);
  const venueOkCount = venueEntries.filter(([, info]) => String(info?.status ?? "") === "ok").length;
  const trackingTotal = candidates.filter((c) => c.status === "tracking" || c.status === "gate_ready").length;

  return (
    <section
      className="card pipe-roster-card"
      aria-labelledby="pipe-forward-paper-title"
      data-testid="pipeline-forward-paper-hub"
    >
      <div className="pipe-oos-head">
        <div>
          <h2 id="pipe-forward-paper-title" className="section-title">
            {t("Forward Paper OOS Tracker", "Бумажный форвард-трекер OOS")}
          </h2>
          <div className="section-sub">
            {t(
              "Strategies prove themselves on new market data without fund money. Click a row to open the strategy.",
              "Стратегии проверяются на новых данных рынка без денег фонда. Нажмите на строку, чтобы открыть стратегию.",
            )}
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="pill" style={{ fontSize: 11 }}>
            {fmtInt(trackingTotal)}/{fmtInt(candidates.length)} {t("tracking", "в трекинге")}
          </span>
          <span className="pill" style={{ fontSize: 11 }}>
            {t("0% capital · outside PAP", "0% капитала · вне реестра PAP")}
          </span>
          {summary?.current_market_phase && (
            <span className="pill" data-testid="forward-paper-market-phase" style={{ fontSize: 11 }}>
              {t("Phase", "Фаза")}: {summary.current_market_phase}
            </span>
          )}
          {venueEntries.length > 0 && (
            <button
              type="button"
              className="btn btn-sm"
              data-testid="forward-paper-venues-toggle"
              aria-expanded={showVenues}
              onClick={() => setShowVenues((v) => !v)}
            >
              {t("Venues", "Биржи")}: {fmtInt(venueOkCount)}/{fmtInt(venueEntries.length)} ok {showVenues ? "▴" : "▾"}
            </button>
          )}
        </div>
      </div>

      {showVenues && venueEntries.length > 0 && (
        <div data-testid="forward-paper-venues-drawer" className="pipe-venues-drawer">
          {venueEntries.map(([venue, info]) => {
            const st = String(info?.status ?? "unknown");
            return (
              <span
                key={venue}
                className={`pill ${st === "ok" ? "pipe-pill-ok" : "pipe-pill-amber"}`}
                style={{ fontSize: 11 }}
                title={`${venue}: ${st}`}
              >
                {venueTag(venue)} · {st}
              </span>
            );
          })}
        </div>
      )}

      <PipelineGoal100Table candidates={candidates} currentPhase={summary?.current_market_phase ?? null} />

      {uwFeedSummary && (
        <div
          data-testid="uw-feed-guards-strip"
          style={{
            marginTop: 10,
            padding: "10px 12px",
            borderRadius: 10,
            border: "1px solid var(--border)",
            background: "var(--surface-2, rgba(255,255,255,0.02))",
            fontSize: 12,
            display: "flex",
            flexWrap: "wrap",
            gap: 14,
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            <strong>{t("Unusual Whales Feed", "Фид Unusual Whales")}</strong>
            <span className="pill" style={{ fontSize: 11 }}>{uwFeedSummary.status}</span>
            {uwFeedSummary.crypto_proxy_gex?.cp_gex_z != null && (
              <span className="muted">
                cp_gex_z {fx(uwFeedSummary.crypto_proxy_gex.cp_gex_z, 2)}
                {uwFeedSummary.crypto_proxy_gex.cp_gex_ema3 != null
                  ? ` · EMA3 ${fx(uwFeedSummary.crypto_proxy_gex.cp_gex_ema3, 2)}`
                  : ""}
              </span>
            )}
            {uwFeedSummary.etf_gex?.by_etf?.IBIT?.gex_z != null && (
              <span className="muted">
                IBIT GEX {fx(uwFeedSummary.etf_gex.by_etf.IBIT.gex_z, 2)}
              </span>
            )}
            {uwFeedSummary.etf_gex?.by_etf?.SPY?.gex_z != null && (
              <span className="muted">
                SPY GEX {fx(uwFeedSummary.etf_gex.by_etf.SPY.gex_z, 2)}
              </span>
            )}
            {uwFeedSummary.vintage_audit?.greek_exposure && (
              <span className="muted">
                {t("Vintage GEX", "Слепки GEX")}: {fmtInt(uwFeedSummary.vintage_audit.greek_exposure.vintage_days)}{t("d", "д")} ·{" "}
                {t("rev", "рев.")} {fmtPct(uwFeedSummary.vintage_audit.greek_exposure.revision_rate_pct, 2, false)}
              </span>
            )}
            {uwFeedSummary.vintage_audit?.borrow && (
              <span className="muted">
                {t("Borrow", "Borrow")}: {fmtInt(uwFeedSummary.vintage_audit.borrow.vintage_days)}{t("d", "д")} ·{" "}
                {t("rev", "рев.")} {fmtPct(uwFeedSummary.vintage_audit.borrow.revision_rate_pct, 2, false)}
              </span>
            )}
          </div>
          <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
            <span className="muted">
              {t("Earnings blackout", "Блокаут отчётов")}:{" "}
              {(uwFeedSummary.active_earnings_blackouts ?? []).length > 0
                ? (uwFeedSummary.active_earnings_blackouts ?? []).map((b) => b.ticker).join(", ")
                : t("none", "нет")}
            </span>
            <span className="muted">
              {t("Hard-to-borrow", "Дорогой шорт")}:{" "}
              {(uwFeedSummary.hard_to_borrow_tickers ?? []).length > 0
                ? (uwFeedSummary.hard_to_borrow_tickers ?? [])
                    .slice(0, 4)
                    .map((h) => `${h.ticker} ${fmtPct(h.fee_rate_pct, 2, false)}`)
                    .join(", ")
                : t("none", "нет")}
            </span>
          </div>
        </div>
      )}
    </section>
  );
}
