import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { ForwardPaperCandidate, ForwardPaperSummary, UwFeedSummary } from "../types";

const DEFAULT_CANDIDATES: ForwardPaperCandidate[] = [
  {
    candidate_id: "C3_4v_comp_48h",
    label_en: "4-Venue Spot Surge (CB+KR+UP+BF · 48h)",
    label_ru: "Спот-всплеск 4 бирж (CB+KR+UP+BF · 48ч)",
    venues: ["coinbase", "kraken", "upbit", "bitfinex"],
    rebalance_hours: 48,
    status: "pending",
    capital_weight_pct: 0,
    isolated_from_capital: true,
    initial_capital_usd: 25000,
    nav_usd: 25000,
    maker_nav_usd: 25000,
    net_return_pct: 0,
    maker_return_pct: 0,
    fee_drag_pct: 0,
    funding_pnl_usd: 0,
    ann_sharpe: null,
    max_dd_pct: 0,
    corr_with_pap: null,
    live_hours: 0,
    rebalance_cycles: 0,
    target_cycles: 15,
    active_positions: 0,
    gross_exposure_pct: 0,
    last_rebalance_utc: null,
    next_rebalance_utc: null,
    gate_ready: false,
  },
  {
    candidate_id: "C3_cbkrup_48h",
    label_en: "3-Venue Spot Surge (CB+KR+UP · 48h)",
    label_ru: "Спот-всплеск 3 бирж (CB+KR+UP · 48ч)",
    venues: ["coinbase", "kraken", "upbit"],
    rebalance_hours: 48,
    status: "pending",
    capital_weight_pct: 0,
    isolated_from_capital: true,
    initial_capital_usd: 25000,
    nav_usd: 25000,
    maker_nav_usd: 25000,
    net_return_pct: 0,
    maker_return_pct: 0,
    fee_drag_pct: 0,
    funding_pnl_usd: 0,
    ann_sharpe: null,
    max_dd_pct: 0,
    corr_with_pap: null,
    live_hours: 0,
    rebalance_cycles: 0,
    target_cycles: 15,
    active_positions: 0,
    gross_exposure_pct: 0,
    last_rebalance_utc: null,
    next_rebalance_utc: null,
    gate_ready: false,
  },
  {
    candidate_id: "UW_gex_beta_tilt_24h",
    label_en: "UW Crypto-Proxy GEX Beta Tilt (24h · 50% Gross)",
    label_ru: "UW GEX Beta-Тилт крипто-прокси (24ч · 50% gross)",
    venues: ["unusual_whales", "hyperliquid"],
    rebalance_hours: 24,
    status: "pending",
    capital_weight_pct: 0,
    isolated_from_capital: true,
    initial_capital_usd: 25000,
    nav_usd: 25000,
    maker_nav_usd: 25000,
    net_return_pct: 0,
    maker_return_pct: 0,
    fee_drag_pct: 0,
    funding_pnl_usd: 0,
    ann_sharpe: null,
    max_dd_pct: 0,
    corr_with_pap: null,
    live_hours: 0,
    rebalance_cycles: 0,
    target_cycles: 30,
    active_positions: 0,
    gross_exposure_pct: 0,
    last_rebalance_utc: null,
    next_rebalance_utc: null,
    gate_ready: false,
  },
];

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
    case "hyperliquid":
      return "HL";
    default:
      return v.toUpperCase().slice(0, 3);
  }
}

export function PipelineForwardPaperCard({
  summary,
  uwFeedSummary = null,
}: {
  summary: ForwardPaperSummary | null;
  uwFeedSummary?: UwFeedSummary | null;
}) {
  const { lang, t } = useLang();
  const candidates = summary?.candidates?.length ? summary.candidates : DEFAULT_CANDIDATES;
  const venueHealth = summary?.venue_health ?? {};

  return (
    <section
      className="panel"
      aria-labelledby="pipe-forward-paper-title"
      style={{ marginTop: 12 }}
    >
      <div className="panel-head" style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
        <div>
          <h2 id="pipe-forward-paper-title" style={{ margin: 0, fontSize: 15 }}>
            {t("Forward Paper OOS Tracker (Isolated)", "Бумажный форвард-трекер OOS (изолирован)")}
          </h2>
          <p className="muted" style={{ margin: "4px 0 0", fontSize: 12 }}>
            {t(
              "Isolated 48h C3 multi-venue & 24h UW GEX tracking outside PAP registry. Graduation gate: OOS Sharpe > 1.0, |r| with PAP < 0.20.",
              "Изолированный трекинг 48ч C3 (4 биржи) и 24ч UW GEX вне реестра PAP. Ворота допуска: OOS Sharpe > 1.0, |r| с PAP < 0.20.",
            )}
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="pill" style={{ fontSize: 11 }}>
            {t("0% capital · outside PAP", "0% капитала · вне реестра PAP")}
          </span>
          {Object.entries(venueHealth).map(([venue, info]) => {
            const st = String(info?.status ?? "unknown");
            return (
              <span
                key={venue}
                className="pill"
                style={{ fontSize: 11, opacity: st === "ok" ? 1 : 0.7 }}
                title={`${venue}: ${st}`}
              >
                {venueTag(venue)} · {st}
              </span>
            );
          })}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 10, marginTop: 10 }}>
        {candidates.map((c) => {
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
              style={{
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: 12,
                background: "var(--surface-2, rgba(255,255,255,0.02))",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "baseline" }}>
                <strong style={{ fontSize: 13 }}>{title}</strong>
                <span className="muted" style={{ fontSize: 11 }}>{statusLabel}</span>
              </div>
              <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                <code>{c.candidate_id}</code> · {c.venues.map(venueTag).join(" + ")} · {t("cycle", "цикл")} {fmtInt(c.rebalance_cycles)}/{fmtInt(c.target_cycles)}
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8, marginTop: 10, fontSize: 12 }}>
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
                  <div>{fmtPct(c.max_dd_pct)}</div>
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
                  <div>{fmtPct(c.gross_exposure_pct)} · {fmtInt(c.active_positions)}</div>
                </div>
              </div>

              <div className="muted" style={{ fontSize: 11, marginTop: 8, display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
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
                {t("rev", "рев.")} {fmtPct(uwFeedSummary.vintage_audit.greek_exposure.revision_rate_pct)}
              </span>
            )}
            {uwFeedSummary.vintage_audit?.borrow && (
              <span className="muted">
                {t("Borrow", "Borrow")}: {fmtInt(uwFeedSummary.vintage_audit.borrow.vintage_days)}{t("d", "д")} ·{" "}
                {t("rev", "рев.")} {fmtPct(uwFeedSummary.vintage_audit.borrow.revision_rate_pct)}
              </span>
            )}
          </div>
          <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
            <span className="muted">
              {t("Earnings blackout", "Блокаут отчётов")}:{" "}
              {uwFeedSummary.active_earnings_blackouts.length > 0
                ? uwFeedSummary.active_earnings_blackouts.map((b) => b.ticker).join(", ")
                : t("none", "нет")}
            </span>
            <span className="muted">
              {t("Hard-to-borrow", "Дорогой шорт")}:{" "}
              {uwFeedSummary.hard_to_borrow_tickers.length > 0
                ? uwFeedSummary.hard_to_borrow_tickers
                    .slice(0, 4)
                    .map((h) => `${h.ticker} ${fmtPct(h.fee_rate_pct)}`)
                    .join(", ")
                : t("none", "нет")}
            </span>
          </div>
        </div>
      )}
    </section>
  );
}
