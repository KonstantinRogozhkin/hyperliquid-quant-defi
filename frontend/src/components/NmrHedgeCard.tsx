import { useEffect, useState } from "react";
import { apiJson } from "../apiClient";
import { fmtGrouped, fmtPct, fmtPriceUsd, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { NmrHedgePayload } from "../types";

const POLL_MS = 60_000;

function formatPositions(pos: Record<string, number> | undefined | null): string {
  if (!pos) return "—";
  const parts = Object.entries(pos)
    .map(([coin, qty]) => {
      const formatted = fmtGrouped(qty, 4, true);
      return formatted === "0" || formatted === "—" ? null : `${coin} ${formatted}`;
    })
    .filter((entry): entry is string => entry !== null);
  return parts.length === 0 ? "0" : parts.join(" · ");
}

export function NmrHedgeCard() {
  const { t } = useLang();
  const [payload, setPayload] = useState<NmrHedgePayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let controller: AbortController | null = null;

    const load = async () => {
      if (document.hidden) return;
      controller?.abort();
      controller = new AbortController();
      try {
        const res = await apiJson<NmrHedgePayload>("/api/v1/nmr-hedge?max_history=30", {
          signal: controller.signal,
        });
        if (!active) return;
        setPayload(res);
        setError(null);
      } catch (err) {
        if (!active || (err instanceof DOMException && err.name === "AbortError")) return;
        setError(err instanceof Error ? err.message : String(err));
      }
    };

    void load();
    const timer = window.setInterval(() => void load(), POLL_MS);
    const onVisibility = () => {
      if (!document.hidden) void load();
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      active = false;
      controller?.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, []);

  if (error && !payload) {
    return (
      <section className="card" data-testid="nmr-hedge-card">
        <div className="section-header">
          <h3 className="section-title">{t("Counter-NMR Paper Hedge", "Бумажный хедж Counter-NMR")}</h3>
          <span className="badge badge-warn">{t("Unavailable", "Недоступно")}</span>
        </div>
        <div className="muted">{t("Could not load hedge status.", "Не удалось загрузить статус хеджа.")}</div>
      </section>
    );
  }

  if (!payload) {
    return (
      <section className="card" data-testid="nmr-hedge-card">
        <div className="section-header">
          <h3 className="section-title">{t("Counter-NMR Paper Hedge", "Бумажный хедж Counter-NMR")}</h3>
          <span className="badge">{t("Loading…", "Загрузка…")}</span>
        </div>
      </section>
    );
  }

  if (!payload.available) {
    const stopped = payload.status === "malformed_state";
    return (
      <section className="card" data-testid="nmr-hedge-card">
        <div className="section-header">
          <div>
            <h3 className="section-title">{t("Counter-NMR Paper Hedge", "Бумажный хедж Counter-NMR")}</h3>
            <div className="section-sub">
              {t(
                "Isolated 0%-capital forward-paper ledger · Bybit UTA NMR/proxy + Hyperliquid Bear CTA",
                "Изолированный бумажный журнал (0% фонда) · Bybit UTA NMR/прокси + Hyperliquid Bear CTA",
              )}
            </div>
          </div>
          <span className="badge badge-warn">
            {stopped ? t("Stopped: damaged state", "Остановлен: состояние повреждено") : t("Awaiting first tick", "Ожидание первого тика")}
          </span>
        </div>
        <div className="muted" style={{ fontSize: "0.85rem" }}>
          {stopped
            ? t(
                "The saved state of the book is missing or damaged. The job does not restart the book on its own: restore the file from a backup.",
                "Файл состояния книги потерян или повреждён. Задача не начинает книгу заново сама: восстановите файл из резервной копии.",
              )
            : t(
                "Scheduler job nmr_hedge_paper runs every 4 hours (UTC :07) and populates this card automatically.",
                "Задача nmr_hedge_paper запускается каждые 4 часа (UTC :07) и автоматически заполнит эту карточку.",
              )}
        </div>
      </section>
    );
  }

  const gateDays = Math.max(1, payload.forward_gate_days || 30);
  const trackedDays = Math.max(0, payload.days_tracked || 0);
  const gatePct = Math.min(100, (trackedDays / gateDays) * 100);
  const d = payload.last_decision;
  const bybit = payload.bybit;
  const hl = payload.hyperliquid;
  const bybitNetPnl = bybit
    ? bybit.total_price_pnl_usd + bybit.total_funding_usd + bybit.total_earn_usd - bybit.total_fees_usd
    : 0;
  const hlNetPnl = hl
    ? hl.total_price_pnl_usd + hl.total_funding_usd + hl.total_earn_usd - hl.total_fees_usd
    : 0;
  const liqBars = (bybit?.liquidated_bars ?? 0) + (hl?.liquidated_bars ?? 0);
  const recentHistory = [...payload.history].slice(-6).reverse();

  return (
    <section className="card" data-testid="nmr-hedge-card" style={{ borderLeft: "3px solid rgba(56, 189, 248, 0.7)" }}>
      <div className="section-header" style={{ flexWrap: "wrap", gap: 8 }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <h3 className="section-title">{t("Counter-NMR Paper Hedge", "Бумажный хедж Counter-NMR")}</h3>
            <span className={`badge ${payload.gate_ready ? "badge-ok" : "badge-warn"}`}>
              {payload.gate_ready
                ? t("Gate Ready", "Готов к проверке")
                : t("Paper Tracking · 0% Capital", "Бумажный трек · 0% капитала")}
            </span>
            {d?.bear_regime && (
              <span className={`badge ${d.bear_regime === "CRISIS_SHORT" ? "badge-bad" : ""}`}>
                {d.bear_regime}
              </span>
            )}
          </div>
          <div className="section-sub">
            {t(
              `Last bar: ${payload.last_bar_utc ?? "—"} · Total eq ${fmtUsd(payload.total_equity_usd)}`,
              `Последний бар: ${payload.last_bar_utc ?? "—"} · Общий капитал ${fmtUsd(payload.total_equity_usd)}`,
            )}
          </div>
        </div>
        <div style={{ minWidth: 160 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem", marginBottom: 4 }}>
            <span>{t("30d Paper Gate", "Ворота 30 дн.")}</span>
            <strong>
              {fx(trackedDays, 1)} / {gateDays} {t("d", "д")}
            </strong>
          </div>
          <div
            role="progressbar"
            aria-label={t("30-day forward-paper gate progress", "Прогресс 30-дневного бумажного периода")}
            aria-valuenow={Math.round(gatePct)}
            aria-valuemin={0}
            aria-valuemax={100}
            style={{
              height: 6,
              borderRadius: 999,
              background: "rgba(148, 163, 184, 0.25)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${gatePct}%`,
                height: "100%",
                background: payload.gate_ready ? "#22c55e" : "#38bdf8",
              }}
            />
          </div>
        </div>
      </div>

      <div className="kpi-grid" style={{ marginTop: 12 }}>
        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Numerai Spot", "Спот Numerai")}</div>
          <div className="kpi-value">{fmtUsd(payload.nmr_eq_usd)}</div>
          <div className="kpi-sub">
            {fmtGrouped(payload.nmr_total_tokens, 2)} NMR · {fmtPriceUsd(d?.nmr_mark_price)}
          </div>
        </div>

        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Bybit UTA Hedge", "Хедж Bybit UTA")}</div>
          <div className="kpi-value">{fmtUsd(bybit?.equity_usd)}</div>
          <div className="kpi-sub">
            <span className={signCls(bybitNetPnl)}>{fmtSignedUsd(bybitNetPnl)}</span> ·{" "}
            {formatPositions(bybit?.positions_qty)}
          </div>
        </div>

        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Liquidation Headroom", "Запас до ликвидации")}</div>
          <div className="kpi-value">
            {d?.nmr_squeeze_mult_to_liq !== null && d?.nmr_squeeze_mult_to_liq !== undefined
              ? `${fx(d.nmr_squeeze_mult_to_liq, 2)}×`
              : "—"}
          </div>
          <div className="kpi-sub">
            {t("Liq", "Ликв.")}: {fmtPriceUsd(d?.nmr_liq_price_usd)} · MMR {fmtPct(bybit?.max_mmr_util_pct, 1, false)}
            {liqBars > 0 ? ` · ${liqBars} liq` : ""}
          </div>
        </div>

        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Hyperliquid Bear CTA", "Hyperliquid Bear CTA")}</div>
          <div className="kpi-value">{fmtUsd(hl?.equity_usd)}</div>
          <div className="kpi-sub">
            <span className={signCls(hlNetPnl)}>{fmtSignedUsd(hlNetPnl)}</span> ·{" "}
            {formatPositions(hl?.positions_qty)}
          </div>
        </div>
      </div>

      {d && (
        <div className="muted" style={{ marginTop: 10, fontSize: "0.78rem", display: "flex", flexWrap: "wrap", gap: 12 }}>
          <span>
            {t("Mode", "Режим")}: <strong>{d.nmr_hedge_mode}</strong>
          </span>
          <span>
            {t("Funding 24h", "Фандинг 24ч")}: <strong>{fmtPct(d.nmr_funding_24h_apr_pct, 1, true)} APR</strong>
          </span>
          <span>
            {t("Target ratio", "Целевой хедж")}: <strong>{fmtPct(d.nmr_target_ratio * 100, 0, false)}</strong>
          </span>
          <span>
            {t("Proxy active", "Прокси активен")}: <strong>{d.nmr_proxy_active ? t("Yes", "Да") : t("No", "Нет")}</strong>
          </span>
        </div>
      )}

      {recentHistory.length > 0 && (
        <div style={{ marginTop: 12, overflowX: "auto" }}>
          <table className="table" style={{ fontSize: "0.78rem" }}>
            <thead>
              <tr>
                <th>{t("Bar UTC", "Бар UTC")}</th>
                <th className="num">{t("Numerai", "Numerai")}</th>
                <th className="num">{t("Bybit", "Bybit")}</th>
                <th className="num">{t("Hyperliquid", "Hyperliquid")}</th>
                <th className="num">{t("Total", "Итого")}</th>
                <th className="num">{t("NMR Short", "Шорт NMR")}</th>
              </tr>
            </thead>
            <tbody>
              {recentHistory.map((row) => (
                <tr key={row.bar_utc}>
                  <td>{row.bar_utc}</td>
                  <td className="num">{fmtUsd(row.nmr_eq_usd)}</td>
                  <td className="num">{fmtUsd(row.bybit_eq_usd)}</td>
                  <td className="num">{fmtUsd(row.hl_eq_usd)}</td>
                  <td className="num">{fmtUsd(row.total_eq_usd)}</td>
                  <td className="num">{fmtGrouped(row.nmr_short_qty, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
