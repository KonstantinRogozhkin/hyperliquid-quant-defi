import { useEffect, useState } from "react";
import { MultiSeriesChart } from "./Charts";
import { useLang } from "../i18n";
import type { StrategyDetailPayload } from "../types";

type ModalTab = "performance" | "about" | "risk" | "terms";

export function StrategyDetailModal({
  strategyId,
  onClose,
}: {
  strategyId: string;
  onClose: () => void;
}) {
  const { lang, t } = useLang();
  const [tab, setTab] = useState<ModalTab>("performance");
  const [data, setData] = useState<StrategyDetailPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setData(null);
    setErr(null);
    fetch(`/api/v1/strategies/${encodeURIComponent(strategyId)}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<StrategyDetailPayload>;
      })
      .then((d) => {
        if (alive) setData(d);
      })
      .catch((e: unknown) => {
        if (alive) setErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      alive = false;
    };
  }, [strategyId]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const phase = data?.series?.[0]?.phase ?? (strategyId === "testnet_alo_live" ? "live" : "paper");
  const validSeries = (data?.series ?? []).filter(
    (s) => s.net_share_price !== null || s.gross_share_price !== null,
  );
  const netPctValues: number[] = [];
  const grossPctValues: number[] = [];
  let lastNet = 0;
  let lastGross = 0;
  for (const pt of validSeries) {
    if (pt.net_share_price !== null && Number.isFinite(pt.net_share_price)) {
      lastNet = (pt.net_share_price - 1) * 100;
    }
    if (pt.gross_share_price !== null && Number.isFinite(pt.gross_share_price)) {
      lastGross = (pt.gross_share_price - 1) * 100;
    }
    netPctValues.push(lastNet);
    grossPctValues.push(lastGross);
  }

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 90,
        background: "rgba(2, 6, 23, 0.78)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "16px",
      }}
      onClick={onClose}
    >
      <div
        className="card"
        role="dialog"
        aria-modal="true"
        aria-label={data?.name ?? strategyId}
        style={{ maxWidth: "880px", width: "100%", maxHeight: "88vh", overflowY: "auto", padding: "20px" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px" }}>
          <div>
            <h2 style={{ margin: 0 }}>{data?.name ?? strategyId}</h2>
            <div className="section-sub" style={{ marginTop: "4px" }}>
              <span className={`badge ${phase === "live" ? "badge-ok" : "badge-cyan"}`}>
                {phase === "live" ? t("On-Chain Live", "Ончейн Live") : t("Pre-Mainnet Paper", "Paper-контур")}
              </span>{" "}
              {data?.summary?.readiness && (
                <span className="badge badge-warn">
                  {data.summary.readiness.tier} ({data.summary.readiness.score_pct.toFixed(0)}/100)
                </span>
              )}
            </div>
          </div>
          <div style={{ display: "flex", gap: "8px" }}>
            <a
              className="btn"
              href={`/api/v1/strategies/${encodeURIComponent(strategyId)}/export.csv`}
              download={`${strategyId}.csv`}
            >
              {t("Export CSV", "Экспорт CSV")}
            </a>
            <button type="button" className="btn" onClick={onClose}>
              {t("Close", "Закрыть")}
            </button>
          </div>
        </div>

        <div style={{ display: "flex", gap: "8px", marginTop: "14px", borderBottom: "1px solid var(--border)", paddingBottom: "10px" }}>
          {(
            [
              ["performance", t("Performance", "Доходность")],
              ["about", t("About", "О стратегии")],
              ["risk", t("Risk", "Риски")],
              ["terms", t("Terms & Updates", "Условия и лента")],
            ] as Array<[ModalTab, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`btn ${tab === id ? "tab-active" : ""}`}
              onClick={() => setTab(id)}
            >
              {label}
            </button>
          ))}
        </div>

        {err && <div className="error-box" style={{ marginTop: "12px" }}>{err}</div>}
        {!data && !err && <div className="section-sub" style={{ marginTop: "14px" }}>{t("Loading...", "Загрузка...")}</div>}

        {data && tab === "performance" && (
          <div style={{ marginTop: "14px" }}>
            {validSeries.length > 0 ? (
              <MultiSeriesChart
                dates={validSeries.map((s) => s.date)}
                series={[
                  {
                    id: "net",
                    name: t("Net Share Price", "Чистая цена пая"),
                    color: "#10b981",
                    values: netPctValues,
                  },
                  {
                    id: "gross",
                    name: t("Gross Share Price", "Валовая цена пая"),
                    color: "#38bdf8",
                    values: grossPctValues,
                  },
                ]}
              />
            ) : (
              <div className="section-sub">{t("No curve history yet.", "История кривой пока пуста.")}</div>
            )}
          </div>
        )}

        {data && tab === "about" && (
          <div style={{ marginTop: "14px", display: "grid", gap: "8px" }}>
            <div><strong>{t("Max Leverage", "Макс. плечо")}:</strong> {data.mandate.max_leverage ?? "—"}</div>
            <div><strong>{t("Venue Caps", "Лимиты площадок")}:</strong> {data.mandate.venue_caps ?? "—"}</div>
            <div>
              <strong>{t("Redemption Window", "Окно вывода")}:</strong>{" "}
              {(lang === "ru" ? data.mandate.redemption_window_ru : data.mandate.redemption_window_en) ?? "—"}
            </div>
            <div><strong>{t("Active Positions / Sleeves", "Активные позиции / рукава")}:</strong> {data.positions.length}</div>
          </div>
        )}

        {data && tab === "risk" && (
          <div style={{ marginTop: "14px", display: "grid", gap: "10px" }}>
            <div><strong>{t("Drawdown Limit", "Лимит просадки")}:</strong> {data.mandate.max_dd_pct ?? "—"}</div>
            {data.summary.readiness && (
              <div style={{ display: "grid", gap: "6px" }}>
                {Object.entries(data.summary.readiness.axes).map(([ax, val]) => (
                  <div key={ax} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "10px" }}>
                    <span style={{ textTransform: "capitalize", minWidth: "110px" }}>{ax}</span>
                    <div style={{ flex: 1, height: "8px", background: "rgba(148,163,184,0.2)", borderRadius: "4px", overflow: "hidden" }}>
                      <div style={{ width: `${Math.min(100, Math.max(0, val))}%`, height: "100%", background: val >= 70 ? "#10b981" : val >= 45 ? "#f59e0b" : "#ef4444" }} />
                    </div>
                    <span style={{ minWidth: "48px", textAlign: "right" }}>{val.toFixed(0)}</span>
                  </div>
                ))}
              </div>
            )}
            {data.liquidity_ladder && (
              <div className="section-sub">
                <strong>{t("Liquidity Ladder", "Лестница ликвидности")}:</strong>{" "}
                T+0 {data.liquidity_ladder.t0_instant_pct.toFixed(1)}% · T+1h {data.liquidity_ladder.t1h_liquid_pct.toFixed(1)}% · T+4d {data.liquidity_ladder.t4d_locked_pct.toFixed(1)}%
              </div>
            )}
          </div>
        )}

        {data && tab === "terms" && (
          <div style={{ marginTop: "14px", display: "grid", gap: "10px" }}>
            <div><strong>{t("Fee Structure", "Комиссии")}:</strong> {data.mandate.fee_structure ?? "—"}</div>
            <div>
              <strong>{t("Strategy Updates", "Лента событий стратегии")}:</strong>
              {data.updates.length === 0 ? (
                <div className="section-sub" style={{ marginTop: "6px" }}>{t("No updates recorded yet.", "Событий пока нет.")}</div>
              ) : (
                <ul style={{ margin: "6px 0 0 18px", padding: 0 }}>
                  {data.updates.map((u, idx) => (
                    <li key={`${u.ts_ms}-${idx}`} style={{ marginBottom: "4px" }}>
                      <span className="section-sub">{u.observed_at_utc}</span> — {lang === "ru" ? u.title_ru : u.title_en}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
