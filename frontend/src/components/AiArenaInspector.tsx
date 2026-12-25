import { useMemo } from "react";
import { fmtBps, fmtCostUsd, fmtDuration, fmtInt, fmtPct, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { AiArenaParticipant, AiArenaRecentDecision } from "../types";
import { GlossarySortTh } from "./SortTh";

function fmtUtc(ms?: number | null): string {
  if (!ms || ms <= 0) return "—";
  return new Date(ms).toISOString().replace("T", " ").slice(0, 16) + " UTC";
}

function modelLabelFor(p: AiArenaParticipant): string {
  if (p.model_label && p.model_label.trim()) return p.model_label;
  if (p.latest_decision?.stages?.length) {
    return p.latest_decision.stages
      .map((s) => s.model)
      .filter(Boolean)
      .join(" → ");
  }
  return p.model_id || p.allocator;
}

export function fallbackBadgeLabel(reason: string, t: (en: string, ru: string) => string): string {
  if (reason.startsWith("provider_error")) {
    if (reason.includes(":402")) return t("API 402", "API 402");
    if (reason.includes(":429")) return t("API 429", "API 429");
    return t("API err", "API err");
  }
  if (reason === "empty_or_invalid_json") return t("parse err", "ошибка JSON");
  if (reason === "fallback_collecting") return t("collecting", "сбор");
  return t("fallback", "фолбэк");
}

export function fallbackBadgeClass(reason?: string | null): string {
  if (!reason) return "badge-ok";
  return reason === "fallback_collecting" ? "badge-warn" : "badge-err";
}

export function leaderBlockLabel(reason: string, t: (en: string, ru: string) => string): string {
  switch (reason) {
    case "provider_errors_only":
      return t("excl: API errors", "искл.: ошибки API");
    case "fallbacks_only":
      return t("excl: fallbacks", "искл.: фолбэки");
    case "majority_fallbacks":
      return t("excl: >50% fallbacks", "искл.: >50% сбоев");
    case "no_decisions":
      return t("excl: no decisions", "искл.: нет решений");
    case "collecting":
      return t("excl: collecting", "искл.: сбор данных");
    default:
      return t("excl.", "искл.");
  }
}

export function AiArenaInspector({
  participant,
  onOpenPortfolio,
}: {
  participant: AiArenaParticipant;
  onOpenPortfolio?: (rowId: string) => void;
}) {
  const { t, lang } = useLang();
  const ld = participant.latest_decision;
  const label = modelLabelFor(participant);
  const weightsSorted = Object.entries(ld?.weights ?? {}).sort((a, b) => b[1] - a[1]);
  const recent = useMemo(() => participant.recent_decisions ?? [], [participant]);
  const recentSpec = useMemo<Record<string, ColumnAccessor<AiArenaRecentDecision>>>(
    () => ({
      utc: (r) => r.generated_at_ms ?? null,
      models: { value: (r) => (r.models.length ? r.models.join(" → ") : label), defaultDir: "asc" },
      action: { value: (r) => r.action, defaultDir: "asc" },
      gain_7d: (r) => r.expected_net_gain_bps_7d,
      tools: (r) => r.tool_calls_total,
      tokens: (r) => r.total_tokens,
      cost: (r) => r.total_cost_usd,
      status: {
        value: (r) => r.fallback_reason || (r.safety_passed ? t("OK", "OK") : t("Safety", "Лимит")),
        defaultDir: "asc",
      },
    }),
    [label, t],
  );
  const recentSort = useColumnSort(recent, recentSpec, { lang });

  return (
    <section className="card stack" data-testid="ai-arena-inspector">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, flexWrap: "wrap" }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span className="badge badge-cyan">{participant.arm}</span>
            <h3 className="section-title" style={{ margin: 0 }}>{participant.name}</h3>
            <code className="badge badge-wrap" data-testid="ai-arena-inspector-model">{label}</code>
            {participant.cadence_hours ? (
              <span className="muted">
                {t("every", "раз в")} {fmtDuration(participant.cadence_hours, "h", 0)}
              </span>
            ) : null}
          </div>
          {participant.description && (
            <p className="muted" style={{ margin: "6px 0 0" }}>{participant.description}</p>
          )}
        </div>
        {onOpenPortfolio && (
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => onOpenPortfolio(participant.row_id)}
          >
            {t("Portfolio details →", "Страница портфеля →")}
          </button>
        )}
      </div>

      {!ld ? (
        <div className="muted" data-testid="ai-arena-inspector-empty">
          {participant.allocator === "ai_decision"
            ? t(
                "This AI participant has no recorded decision yet: it keeps its current weights until the first one.",
                "У этого ИИ-участника пока нет записанного решения: до первого решения он не меняет веса.",
              )
            : t(
                "This participant is a deterministic formula baseline — it does not call an LLM or generate debate traces.",
                "Этот участник — детерминированный формульный бейзлайн: он не вызывает LLM и не формирует трассы дебатов.",
              )}
        </div>
      ) : (
        <>
          <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))" }}>
            <div className="kpi-card">
              <div className="kpi-label">{t("Action", "Решение")}</div>
              <div className="kpi-value">
                <span
                  className={`badge ${
                    ld.fallback_reason
                      ? fallbackBadgeClass(ld.fallback_reason)
                      : ld.action === "REBALANCE"
                        ? "badge-cyan"
                        : "badge-ok"
                  }`}
                >
                  {ld.action}
                </span>
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Safety gate", "Проверка лимитов")}</div>
              <div className="kpi-value">
                <span className={`badge ${ld.safety_passed ? "badge-ok" : "badge-err"}`}>
                  {ld.safety_passed ? t("PASS", "OK") : t("BLOCKED", "БЛОК")}
                </span>
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Net gain 7d", "Выгода 7д")}</div>
              <div className={`kpi-value ${signCls(ld.expected_net_gain_bps_7d)}`}>
                {ld.expected_net_gain_bps_7d === null ? "—" : fmtBps(ld.expected_net_gain_bps_7d, 1, true)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Rebal cost", "Цена перекладки")}</div>
              <div className="kpi-value">
                {ld.estimated_rebalance_cost_bps === null ? "—" : fmtBps(ld.estimated_rebalance_cost_bps, 1, false)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Confidence", "Уверенность")}</div>
              <div className="kpi-value">
                {ld.confidence === null ? "—" : fmtPct(ld.confidence * 100, 0, false)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Tokens / Latency", "Токены / Время")}</div>
              <div className="kpi-value" style={{ fontSize: 15 }}>
                {fmtInt(ld.total_tokens)} · {ld.total_latency_ms != null && Number.isFinite(ld.total_latency_ms) ? fmtDuration(ld.total_latency_ms / 1000, "s", 1) : "—"}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Decision cost", "Цена решения")}</div>
              <div className="kpi-value">{fmtCostUsd(ld.total_cost_usd, 3)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t("Updated UTC", "Обновлено UTC")}</div>
              <div className="kpi-value" style={{ fontSize: 13 }}>{fmtUtc(ld.generated_at_ms)}</div>
            </div>
          </div>

          {(ld.fallback_reason || ld.risk_flags.length > 0) && (
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              {ld.fallback_reason && (
                <span className="badge badge-err badge-wrap">
                  {t("Fallback", "Фолбэк")}: {ld.fallback_reason}
                </span>
              )}
              {ld.risk_flags.map((flag, i) => (
                <span key={`${flag}-${i}`} className="badge badge-warn badge-wrap">{flag}</span>
              ))}
            </div>
          )}

          {ld.rationale_summary && (
            <div className="card" style={{ padding: "10px 12px" }}>
              <div className="kpi-label">{t("Rationale", "Обоснование")}</div>
              <div style={{ marginTop: 4 }}>{ld.rationale_summary}</div>
            </div>
          )}

          {weightsSorted.length > 0 && (
            <div>
              <div className="kpi-label" style={{ marginBottom: 6 }}>
                {t("Target portfolio weights", "Целевые веса портфеля")}
              </div>
              <div style={{ display: "grid", gap: 6 }}>
                {weightsSorted.map(([sleeve, weight]) => {
                  const pct = Math.max(0, Math.min(100, weight * 100));
                  return (
                    <div
                      key={sleeve}
                      style={{
                        display: "grid",
                        gridTemplateColumns: "minmax(170px, 260px) 1fr 64px",
                        alignItems: "center",
                        gap: 10,
                      }}
                    >
                      <code style={{ fontSize: 12, overflow: "hidden", textOverflow: "ellipsis" }}>{sleeve}</code>
                      <div className="fund-tile-meter" style={{ margin: 0 }}>
                        <span style={{ width: `${Math.max(1, pct)}%` }} />
                      </div>
                      <span className="num" style={{ fontSize: 12 }}>{fmtPct(pct, 1, false)}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {ld.stages.length > 0 && (
            <div>
              <div className="kpi-label" style={{ marginBottom: 6 }}>
                {t("Model pipeline & tool calls", "Пайплайн моделей и вызовы инструментов")}
              </div>
              <div style={{ display: "grid", gap: 8 }}>
                {ld.stages.map((st, idx) => {
                  const tools = st.tool_calls ?? [];
                  const stageWeights = Object.entries(st.target_weights ?? {})
                    .filter(([, w]) => w > 0.001)
                    .sort((a, b) => b[1] - a[1]);
                  return (
                    <div key={`${st.stage}-${idx}`} className="card" style={{ padding: "10px 12px" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                          <strong>{st.stage.toUpperCase()}</strong>
                          <code className="badge badge-cyan badge-wrap">{st.provider} / {st.model}</code>
                          <span className={`badge ${st.valid_constraints ? "badge-ok" : "badge-err"}`}>{st.action}</span>
                          {st.fallback_reason && <span className="badge badge-err badge-wrap">{st.fallback_reason}</span>}
                        </div>
                        <span className="muted" style={{ fontSize: 12 }}>
                          {t("tools", "инстр.")}: {fmtInt(st.tool_calls_count)} ·{" "}
                          {fmtInt((st.input_tokens ?? 0) + (st.output_tokens ?? 0))} tok ·{" "}
                          {st.latency_ms != null && Number.isFinite(st.latency_ms) ? fmtDuration(st.latency_ms / 1000, "s", 1) : "—"} · {fmtCostUsd(st.estimated_cost_usd, 3)}
                        </span>
                      </div>
                      {st.rationale_summary && (
                        <p className="muted" style={{ margin: "6px 0 4px", fontSize: 13 }}>{st.rationale_summary}</p>
                      )}
                      {stageWeights.length > 0 && (
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                          {stageWeights.map(([k, w]) => (
                            <span key={k} className="badge" style={{ fontSize: 11 }}>
                              {k}: {fmtPct(w * 100, 1, false)}
                            </span>
                          ))}
                        </div>
                      )}
                      {tools.length > 0 && (
                        <details style={{ marginTop: 8 }}>
                          <summary className="muted" style={{ cursor: "pointer", fontSize: 12 }}>
                            {t("Inspect QuantToolset calls", "Показать вызовы QuantToolset")}{" "}
                            {st.tool_calls_count > tools.length
                              ? t(
                                  `(showing ${fmtInt(tools.length)} of ${fmtInt(st.tool_calls_count)})`,
                                  `(показано ${fmtInt(tools.length)} из ${fmtInt(st.tool_calls_count)})`,
                                )
                              : `(${fmtInt(tools.length)})`}
                          </summary>
                          <div style={{ display: "grid", gap: 6, marginTop: 6 }}>
                            {tools.map((tc, ti) => (
                              <div key={`${tc.name}-${ti}`} style={{ fontSize: 12, padding: "6px 8px", borderRadius: 6, background: "rgba(255,255,255,0.03)" }}>
                                <code>{tc.name}</code>
                                {tc.precomputed && <span className="muted"> · {t("precomputed, not called by the model", "посчитано заранее, модель не вызывала")}</span>}
                                <div className="muted" style={{ marginTop: 2, wordBreak: "break-word" }}>
                                  {JSON.stringify(tc.arguments)} → {JSON.stringify(tc.result_summary)}
                                </div>
                              </div>
                            ))}
                            {st.tool_calls_count > tools.length && (
                              <div className="muted" style={{ fontSize: 11 }}>
                                {t(
                                  `First ${fmtInt(tools.length)} of ${fmtInt(st.tool_calls_count)} calls shown.`,
                                  `Показаны первые ${fmtInt(tools.length)} из ${fmtInt(st.tool_calls_count)} вызовов.`,
                                )}
                              </div>
                            )}
                          </div>
                        </details>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </>
      )}

      {recent.length > 0 && (
        <div>
          <div className="kpi-label" style={{ marginBottom: 6 }}>
            {t("Recent decisions history", "История последних решений")} ({fmtInt(recent.length)})
          </div>
          <div className="table-wrap">
            <table className="trial-board-table">
              <thead>
                <tr>
                  <GlossarySortTh label={t("UTC", "UTC")} {...recentSort.thProps("utc", true)} />
                  <GlossarySortTh label={t("Models", "Модели")} {...recentSort.thProps("models")} />
                  <GlossarySortTh label={t("Action", "Решение")} {...recentSort.thProps("action")} />
                  <GlossarySortTh label={t("7d gain", "Выгода 7д")} {...recentSort.thProps("gain_7d", true)} />
                  <GlossarySortTh label={t("Tools", "Инстр.")} {...recentSort.thProps("tools", true)} />
                  <GlossarySortTh label={t("Tokens", "Токены")} {...recentSort.thProps("tokens", true)} />
                  <GlossarySortTh label={t("Cost", "Цена")} {...recentSort.thProps("cost", true)} />
                  <GlossarySortTh label={t("Status", "Статус")} {...recentSort.thProps("status")} />
                </tr>
              </thead>
              <tbody>
                {recentSort.sorted.map((r, ri) => (
                  <tr key={`${r.generated_at_ms ?? ri}-${ri}`}>
                    <td className="muted" style={{ whiteSpace: "nowrap" }}>{fmtUtc(r.generated_at_ms)}</td>
                    <td><code style={{ fontSize: 11 }}>{r.models.length ? r.models.join(" → ") : label}</code></td>
                    <td>{r.action}</td>
                    <td className={`num ${signCls(r.expected_net_gain_bps_7d)}`}>
                      {r.expected_net_gain_bps_7d === null ? "—" : fmtBps(r.expected_net_gain_bps_7d, 1, true)}
                    </td>
                    <td className="num">{fmtInt(r.tool_calls_total)}</td>
                    <td className="num">{fmtInt(r.total_tokens)}</td>
                    <td className="num">{fmtCostUsd(r.total_cost_usd, 3)}</td>
                    <td className={r.safety_passed && !r.fallback_reason ? "pos" : "neg"}>
                      {r.fallback_reason || (r.safety_passed ? t("OK", "OK") : t("Safety", "Лимит"))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
