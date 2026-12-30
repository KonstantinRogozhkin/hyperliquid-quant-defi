import { useEffect, useState } from "react";
import { apiJson } from "../apiClient";
import { fmtBps, fmtGrouped, fmtInt, fmtPct, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { AlloraStatusPayload } from "../types";

const POLL_MS = 60_000;

function statusBadgeMeta(
  status: string,
  stale: boolean,
  t: (en: string, ru: string) => string,
): { cls: string; label: string } {
  if (stale || status === "degraded") {
    return { cls: "badge-warn", label: stale ? t("Degraded (stale)", "Деградация (кэш)") : t("Degraded", "Деградация") };
  }
  if (status === "ok") {
    return { cls: "badge-ok", label: t("Online", "Онлайн") };
  }
  if (status === "local_only") {
    return { cls: "badge-cyan", label: t("Local state", "Локально") };
  }
  return { cls: "badge-warn", label: t("Unconfigured", "Не настроено") };
}

export function AlloraStatusCard() {
  const { t } = useLang();
  const [payload, setPayload] = useState<AlloraStatusPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let controller: AbortController | null = null;

    const load = async () => {
      if (document.hidden) return;
      controller?.abort();
      controller = new AbortController();
      try {
        const res = await apiJson<AlloraStatusPayload>("/api/v1/allora/status?hours=12", {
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
      <section className="card" data-testid="allora-status-card">
        <div className="section-header">
          <h3 className="section-title">{t("Allora Forge 15m Vol Workers", "Воркеры Allora Forge (15m волатильность)")}</h3>
          <span className="badge badge-warn">{t("Unavailable", "Недоступно")}</span>
        </div>
        <div className="muted">
          {t("Could not load Allora worker status.", "Не удалось загрузить статус воркеров Allora.")}
        </div>
      </section>
    );
  }

  if (!payload) {
    return (
      <section className="card" data-testid="allora-status-card">
        <div className="section-header">
          <h3 className="section-title">{t("Allora Forge 15m Vol Workers", "Воркеры Allora Forge (15m волатильность)")}</h3>
          <span className="badge">{t("Loading…", "Загрузка…")}</span>
        </div>
      </section>
    );
  }

  if (!payload.available || payload.status === "unconfigured") {
    return (
      <section className="card" data-testid="allora-status-card">
        <div className="section-header">
          <div>
            <h3 className="section-title">{t("Allora Forge 15m Vol Workers", "Воркеры Allora Forge (15m волатильность)")}</h3>
            <div className="section-sub">
              {t(
                `Read-only ${payload.network} monitor · BTC / ETH / XRP / SOL topics`,
                `Мониторинг ${payload.network} (только чтение) · топики BTC / ETH / XRP / SOL`,
              )}
            </div>
          </div>
          <span className="badge badge-warn">{t("Not configured", "Не настроено")}</span>
        </div>
        <div className="muted" style={{ fontSize: "0.85rem" }}>
          {t(
            "Set public HL_ALLORA_WATCH_ADDRESSES on the backend or mount hl_allora/state.json to inspect on-chain submissions.",
            "Задайте публичные адреса HL_ALLORA_WATCH_ADDRESSES на бэкенде или подключите hl_allora/state.json для мониторинга ончейн-отправок.",
          )}
        </div>
      </section>
    );
  }

  const badge = statusBadgeMeta(payload.status, payload.stale, t);
  const s = payload.summary;
  const windowLabel = fx(payload.window_hours, 0, t("h", "ч"));
  const anyTruncated = payload.topics.some((topic) => Boolean(topic.truncated));
  const truncatedTip = t(
    "Scan reached the 200-tx per-topic cap; counts are a lower bound.",
    "Достигнут лимит 200 транзакций на топик; значения являются нижней оценкой.",
  );

  return (
    <section
      className="card"
      data-testid="allora-status-card"
      style={{ borderLeft: "3px solid rgba(56, 189, 248, 0.7)" }}
    >
      <div className="section-header" style={{ flexWrap: "wrap", gap: 8 }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <h3 className="section-title">{t("Allora Forge 15m Vol Workers", "Воркеры Allora Forge (15m волатильность)")}</h3>
            <span className={`badge ${badge.cls}`}>{badge.label}</span>
            {anyTruncated && (
              <span className="badge badge-warn" title={truncatedTip}>
                {t("Partial", "Частично")}
              </span>
            )}
            <span className="badge">{payload.network}</span>
          </div>
          <div className="section-sub">
            {t(
              `Window: ${windowLabel} · Updated ${payload.queried_at_utc}`,
              `Окно: ${windowLabel} · Обновлено ${payload.queried_at_utc}`,
            )}
          </div>
        </div>
      </div>

      {error && (
        <div className="warn" style={{ fontSize: "0.8rem", marginBottom: 8 }}>
          {t(
            "Refresh failed — showing last cached snapshot.",
            "Ошибка обновления — показан последний кэшированный снапшот.",
          )}
        </div>
      )}

      <div className="kpi-grid" style={{ marginTop: 10 }}>
        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Active Topics", "Активные топики")}</div>
          <div className="kpi-value">
            {fmtInt(s.topics_active)} / {fmtInt(s.topics_total)}
          </div>
          <div className="kpi-sub">
            {t("Watched", "Отслеживается")}: {fmtInt(s.topics_watched)}
            {s.topics_with_errors > 0
              ? ` · ${t("Errors", "Ошибки")}: ${fmtInt(s.topics_with_errors)}`
              : ""}
          </div>
        </div>

        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Confirmed / h", "Подтвержд. / ч")}</div>
          <div className="kpi-value" title={anyTruncated ? truncatedTip : undefined}>
            {fmtGrouped(s.confirmed_per_hour, 1)}
            {anyTruncated ? "+" : ""}
          </div>
          <div className="kpi-sub">
            {t("Unique nonces", "Уник. nonces")}: {fmtInt(s.confirmed_unique_nonces)}
            {anyTruncated ? "+" : ""}
          </div>
        </div>

        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Confirmed Txs", "Подтв. транзакции")}</div>
          <div className="kpi-value" title={anyTruncated ? truncatedTip : undefined}>
            {fmtInt(s.confirmed_txs)}
            {anyTruncated ? "+" : ""}
          </div>
          <div className="kpi-sub">
            {anyTruncated
              ? t(`Window ${windowLabel} (200-tx cap)`, `Окно ${windowLabel} (лимит 200 тx)`)
              : `${t("Window", "Окно")} ${windowLabel}`}
          </div>
        </div>

        <div className="card" style={{ padding: 12 }}>
          <div className="kpi-label">{t("Failed Txs", "Ошибки транзакций")}</div>
          <div className={`kpi-value ${s.failed_txs > 0 ? "neg" : ""}`}>{fmtInt(s.failed_txs)}</div>
          <div className="kpi-sub">
            {s.failed_txs === 0
              ? t("No failures in window", "Без сбоев за окно")
              : t("Check worker logs", "Проверьте логи воркера")}
          </div>
        </div>
      </div>

      <div className="table-wrap" style={{ marginTop: 12 }}>
        <table className="table" style={{ fontSize: "0.8rem" }}>
          <thead>
            <tr>
              <th>{t("Asset", "Актив")}</th>
              <th className="num">{t("Topic ID", "ID топика")}</th>
              <th className="num">{t("Conf/h", "Подтв./ч")}</th>
              <th className="num">{t("Failed", "Ошибки")}</th>
              <th className="num">{t("Last Nonce", "Посл. nonce")}</th>
              <th className="num">{t("15m Vol Fcst", "Прогноз 15м вол.")}</th>
              <th className="num">{t("OOS R²", "OOS R²")}</th>
            </tr>
          </thead>
          <tbody>
            {payload.topics.map((topic) => {
              const r2Pct = topic.model_r2_oos !== null ? topic.model_r2_oos * 100 : null;
              const volBps = topic.pred_15m_vol !== null ? topic.pred_15m_vol * 10_000 : null;
              return (
                <tr key={topic.name}>
                  <td>
                    <strong>{topic.asset}</strong>
                    {topic.truncated && (
                      <span className="badge badge-warn" style={{ marginLeft: 6 }} title={truncatedTip}>
                        {t("partial", "частично")}
                      </span>
                    )}
                    {topic.query_error && (
                      <span className="badge badge-warn" style={{ marginLeft: 6 }}>
                        {t("ERR", "ОШ.")}
                      </span>
                    )}
                  </td>
                  <td className="num mono">{fmtInt(topic.topic_id)}</td>
                  <td className="num" title={topic.truncated ? truncatedTip : undefined}>
                    {fmtGrouped(topic.confirmed_per_hour, 1)}
                    {topic.truncated ? "+" : ""}
                  </td>
                  <td className={`num ${topic.failed_txs > 0 ? "neg" : ""}`}>
                    {fmtInt(topic.failed_txs)}
                    {topic.truncated ? "+" : ""}
                  </td>
                  <td className="num mono">
                    {topic.latest_confirmed_nonce !== null ? fmtInt(topic.latest_confirmed_nonce) : "—"}
                  </td>
                  <td className="num">{volBps !== null ? fmtBps(volBps, 1) : "—"}</td>
                  <td className={`num ${r2Pct !== null ? signCls(r2Pct) : ""}`}>
                    {r2Pct !== null ? fmtPct(r2Pct, 1, true) : "—"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
