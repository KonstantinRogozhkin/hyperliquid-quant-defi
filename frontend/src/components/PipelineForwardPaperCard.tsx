import { useState } from "react";
import { DEFAULT_FORWARD_PAPER_CANDIDATES } from "../forwardPaperDefaults";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { ForwardPaperSummary, UwFeedSummary } from "../types";
import { PipelineGoal100Table } from "./PipelineGoal100Table";

function venueTag(v: string): string {
  switch (v) {
    case "coinbase":
      return "CB";
    case "kraken":
      return "KR";
    case "upbit":
      return "UP";
    case "bitfinex":
      return "BF";
    case "unusual_whales":
      return "UW";
    case "uw_skew":
      return "UW skew";
    case "hyperliquid":
      return "HL";
    case "deribit":
      return "DRB";
    case "binance":
      return "BN";
    case "hip3":
      return "HIP3";
    case "yahoo":
      return "YF";
    case "defillama":
      return "DL";
    case "hl_ext":
      return "HL150";
    default:
      return v.toUpperCase().slice(0, 3);
  }
}

export function PipelineForwardPaperCard({
  summary,
  uwFeedSummary = null,
  initialGroupFilter = "ALL",
  viewKey = "all",
}: {
  summary: ForwardPaperSummary | null;
  uwFeedSummary?: UwFeedSummary | null;
  initialGroupFilter?: "ALL" | "super_alpha_2" | "goal_100";
  viewKey?: string;
}) {
  const { lang, t } = useLang();
  const [showVenues, setShowVenues] = useState(false);
  const [showCore, setShowCore] = useState(true);
  const candidates = summary?.candidates?.length ? summary.candidates : DEFAULT_FORWARD_PAPER_CANDIDATES;
  const coreCandidates = candidates.filter((c) => c.group !== "goal_100" && c.group !== "super_alpha_2");
  const goal100Candidates = candidates.filter((c) => c.group === "goal_100" || c.group === "super_alpha_2");
  const venueHealth = summary?.venue_health ?? {};
  const venueEntries = Object.entries(venueHealth);
  const venueOkCount = venueEntries.filter(([, info]) => String(info?.status ?? "") === "ok").length;
  const trackingTotal = candidates.filter((c) => c.status === "tracking" || c.status === "gate_ready").length;

  return (
    <section
      className="panel"
      aria-labelledby="pipe-forward-paper-title"
      data-testid="pipeline-forward-paper-hub"
      style={{ marginTop: 0 }}
    >
      <div className="panel-head" style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
        <div>
          <h2 id="pipe-forward-paper-title" style={{ margin: 0, fontSize: 16 }}>
            {t("Forward Paper OOS Tracker (Isolated)", "Бумажный форвард-трекер OOS (изолирован)")}
          </h2>
          <p className="muted" style={{ margin: "4px 0 0", fontSize: 12 }}>
            {t(
              `${fmtInt(candidates.length)} orthogonal strategies collecting live OOS history outside PAP. Click any table row for full passport.`,
              `${fmtInt(candidates.length)} стратегий собирают живую OOS-историю вне PAP. Нажмите на любую строку таблицы для паспорта.`,
            )}
          </p>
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

      {goal100Candidates.length > 0 && (
        <PipelineGoal100Table
          key={viewKey}
          candidates={goal100Candidates}
          currentPhase={summary?.current_market_phase ?? null}
          initialGroupFilter={initialGroupFilter}
        />
      )}

      <div style={{ marginTop: 14 }}>
        <div className="pipe-core-head">
          <button
            type="button"
            className="btn btn-sm"
            data-testid="forward-paper-core-toggle"
            aria-expanded={showCore}
            onClick={() => setShowCore((v) => !v)}
          >
            {t(`Core Colab Champions (${fmtInt(coreCandidates.length)})`, `Базовые чемпионы Colab (${fmtInt(coreCandidates.length)})`)} {showCore ? "▴" : "▾"}
          </button>
        </div>

        {showCore && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 8, marginTop: 8 }}>
            {coreCandidates.map((c) => {
              const title = lang === "ru" ? (c.label_ru || c.candidate_id) : (c.label_en || c.candidate_id);
              const statusLabel =
                c.status === "gate_ready"
                  ? t("Gate ready", "Готов к воротам")
                  : c.status === "tracking"
                    ? t("Tracking live", "Идёт наблюдение")
                    : t("Awaiting first worker tick", "Ожидает первого тика воркера");
              const netCls = signCls(c.net_return_pct);
              return (
                <div
                  key={c.candidate_id}
                  data-testid={`forward-paper-${c.candidate_id}`}
                  className="pipe-oos-core-card"
                >
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "baseline" }}>
                    <strong style={{ fontSize: 13 }}>{title}</strong>
                    <span className="muted" style={{ fontSize: 11, whiteSpace: "nowrap" }}>{statusLabel}</span>
                  </div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                    <code>{c.candidate_id}</code> · {(c.venues ?? []).map(venueTag).join(" + ")} · {t("cycle", "цикл")} {fmtInt(c.rebalance_cycles)}/{fmtInt(c.target_cycles)}
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 6, marginTop: 8, fontSize: 12 }}>
                    <div>
                      <div className="muted" style={{ fontSize: 10 }}>{t("Net (5 bps)", "Net (5 б.п.)")}</div>
                      <div className={netCls} style={{ fontWeight: 600 }}>{fmtPct(c.net_return_pct)}</div>
                    </div>
                    <div>
                      <div className="muted" style={{ fontSize: 10 }}>{t("Maker ref (1.5 bps)", "Maker ref (1.5 б.п.)")}</div>
                      <div className={signCls(c.maker_return_pct)}>{fmtPct(c.maker_return_pct)}</div>
                    </div>
                    <div>
                      <div className="muted" style={{ fontSize: 10 }}>{t("MaxDD", "Макс. просадка")}</div>
                      <div>{fmtPct(c.max_dd_pct, 2, false)}</div>
                    </div>
                    <div>
                      <div className="muted" style={{ fontSize: 10 }}>{t("OOS Sharpe", "OOS Sharpe")}</div>
                      <div>{c.ann_sharpe == null ? "—" : fx(c.ann_sharpe, 2)}</div>
                    </div>
                    <div>
                      <div className="muted" style={{ fontSize: 10 }}>{t("r vs PAP", "r к PAP")}</div>
                      <div>{c.corr_with_pap == null ? "—" : fx(c.corr_with_pap, 2)}</div>
                    </div>
                    <div>
                      <div className="muted" style={{ fontSize: 10 }}>{t("Gross / Pos", "Экспозиция / поз.")}</div>
                      <div>{fmtPct(c.gross_exposure_pct, 2, false)} · {fmtInt(c.active_positions)}</div>
                    </div>
                  </div>

                  <div className="muted" style={{ fontSize: 11, marginTop: 6, display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                    <span>
                      {t("Paper NAV", "Бумажный NAV")}: {fmtUsd(c.nav_usd)} ({t("funding", "фандинг")} {fmtSignedUsd(c.funding_pnl_usd)})
                    </span>
                    <span>
                      {c.next_rebalance_utc
                        ? `${t("Next", "След.")} ${fmtInt(c.rebalance_hours)}${t("h", "ч")}: ${c.next_rebalance_utc.slice(5, 16).replace("T", " ")} UTC`
                        : t("0% capital risk", "0% риска капитала")}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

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
