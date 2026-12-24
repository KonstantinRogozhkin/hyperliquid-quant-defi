import { useMemo, useState } from "react";
import { fmtBps, fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { AiArenaParticipant, AiArenaPayload } from "../types";
import { leaderBlockLabel } from "./AiArenaInspector";
import { GlossarySortTh } from "./SortTh";

const BOARD_SORT_SPEC: Record<string, ColumnAccessor<AiArenaParticipant>> = {
  participant: { value: (p) => `${p.arm} ${p.name}`, defaultDir: "asc" },
  model: {
    value: (p) =>
      p.model_label ||
      p.latest_decision?.stages?.map((s) => s.model).filter(Boolean).join(" → ") ||
      p.model_id ||
      p.allocator,
    defaultDir: "asc",
  },
  apy: (p) => p.apy_pct,
  excess: (p) => p.excess_usd,
  vs_v2: (p) => p.delta_vs_baseline_usd,
  sharpe: (p) => p.sharpe,
  dd: (p) => p.max_drawdown_pct,
  cost_2x: (p) => p.double_cost_excess_usd,
  hold: (p) => p.hold_rate_pct,
  api_cost: (p) => p.api_cost_usd,
  gate: (p) => (p.promotion_ready ? 1_000_000 : p.promotion_days),
};

export function AiArenaBoard({ arena, onOpenArena }: { arena?: AiArenaPayload | null; onOpenArena?: () => void }) {
  const { t, lang } = useLang();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const participants = useMemo(() => arena?.participants ?? [], [arena]);
  const boardSort = useColumnSort(participants, BOARD_SORT_SPEC, { lang });

  if (!arena || !participants.length) return null;

  const days = arena.days ?? 0;
  const review = Math.max(1, arena.review_days || 30);
  const progress = Math.min(1, days / review);
  const selected: AiArenaParticipant | null =
    arena.participants.find((p) => p.id === selectedId && p.latest_decision) ??
    arena.participants.find((p) => p.strategy_kind === "council_3stage" && p.latest_decision) ??
    arena.participants.find((p) => p.latest_decision) ??
    null;

  return (
    <section className="card fund-watch trial-board" data-testid="ai-arena-board">
      <div className="fund-watch-heading">
        <strong>{t("AI Arena Benchmarks", "AI Arena — бенчмарки")}</strong>
        <span className={`badge ${arena.status === "review" ? "badge-ok" : "badge-cyan"}`}>
          {arena.status === "review" ? t("Ready for review", "Готов к разбору") : t("Collecting", "Сбор данных")}
        </span>
        <span className="muted">
          {t("Episodes recorded", "Записано эпизодов")}: {fmtInt(arena.episodes_recorded)}
        </span>
        <span className="muted">
          {t("API cost", "Затраты API")}: {fmtUsd(arena.total_api_cost_usd, 2)}
        </span>
        {onOpenArena && (
          <button type="button" className="btn btn-ghost btn-sm" onClick={onOpenArena} style={{ marginLeft: "auto" }}>
            {t("Open full AI Arena →", "Открыть полную AI Арену →")}
          </button>
        )}
      </div>

      <p className="muted trial-board-note">
        {t(
          "Solo LLMs, coordinate-wise median blend, and the 3-stage Council (Proposer -> Auditor -> CIO Judge) compete offline against formula baselines under identical Profile N limits.",
          "Solo-модели, медиана и 3-ступенчатый ансамбль (Proposer -> Auditor -> CIO Judge) соревнуются оффлайн с формульными бейзлайнами при одинаковых лимитах Profile N.",
        )}
      </p>

      <div
        className="fund-tile-meter"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={review}
        aria-valuenow={days}
        aria-label={t("Days toward AI Arena Promotion Gate", "Дней до Promotion Gate AI Arena")}
      >
        <span style={{ width: `${Math.max(2, progress * 100)}%` }} />
      </div>
      <small className="muted">
        {t("Aligned UTC days", "Согласованных суток UTC")}: {fmtInt(days)} / {fmtInt(review)}
      </small>

      <div className="table-wrap">
        <table className="trial-board-table">
          <thead>
            <tr>
              <GlossarySortTh label={t("Participant", "Участник")} {...boardSort.thProps("participant")} />
              <GlossarySortTh label={t("Model", "Модель")} {...boardSort.thProps("model")} />
              <GlossarySortTh label={t("Net APY", "Net APY")} {...boardSort.thProps("apy", true)} />
              <GlossarySortTh label={t("Excess", "Сверх Tier-0")} {...boardSort.thProps("excess", true)} />
              <GlossarySortTh label={t("vs Fixed V2", "к Fixed V2")} {...boardSort.thProps("vs_v2", true)} />
              <GlossarySortTh label={t("Sharpe", "Sharpe")} {...boardSort.thProps("sharpe", true)} />
              <GlossarySortTh label={t("Max DD", "Макс. DD")} {...boardSort.thProps("dd", true)} />
              <GlossarySortTh label={t("2x Cost", "Стресс 2x")} {...boardSort.thProps("cost_2x", true)} />
              <GlossarySortTh label={t("HOLD %", "HOLD %")} {...boardSort.thProps("hold", true)} />
              <GlossarySortTh label={t("API $", "API $")} {...boardSort.thProps("api_cost", true)} />
              <GlossarySortTh label={t("Gate", "Гейт")} {...boardSort.thProps("gate", true)} />
            </tr>
          </thead>
          <tbody>
            {boardSort.sorted.map((p) => {
              const isSelected = selected?.id === p.id;
              return (
                <tr
                  key={p.id}
                  className={p.is_baseline ? "is-live" : undefined}
                  style={p.latest_decision ? { cursor: "pointer" } : undefined}
                  onClick={() => {
                    if (p.latest_decision) setSelectedId(p.id);
                  }}
                >
                  <td>
                    <b>{p.arm}</b> {p.name}
                    {p.id === arena.leader_id && (
                      <span className="badge badge-ok trial-live">{t("leader", "лидер")}</span>
                    )}
                    {p.leader_eligible === false && p.leader_block_reason && (
                      <span
                        className="badge badge-warn trial-live"
                        title={`${t("Excluded from leader ranking", "Исключён из рейтинга лидеров")}: ${p.leader_block_reason}`}
                      >
                        {leaderBlockLabel(p.leader_block_reason, t)}
                      </span>
                    )}
                    {isSelected && <span className="badge badge-cyan trial-live">{t("trace", "разбор")}</span>}
                    {p.safety_violations > 0 && (
                      <small className="neg">
                        {" "}
                        · {t("safety", "лимиты")}: {fmtInt(p.safety_violations)}
                      </small>
                    )}
                  </td>
                  <td>
                    <code style={{ fontSize: 11, whiteSpace: "nowrap" }}>
                      {p.model_label || p.latest_decision?.stages?.map((s) => s.model).filter(Boolean).join(" → ") || p.model_id || p.allocator}
                    </code>
                  </td>
                  <td className={`num ${signCls(p.apy_pct)}`}>{p.apy_pct === null ? "—" : fmtPct(p.apy_pct, 1, true)}</td>
                  <td className={`num ${signCls(p.excess_usd)}`}>{p.excess_usd === null ? "—" : fmtSignedUsd(p.excess_usd)}</td>
                  <td className={`num ${signCls(p.delta_vs_baseline_usd)}`}>
                    {p.delta_vs_baseline_usd === null ? "—" : fmtSignedUsd(p.delta_vs_baseline_usd)}
                  </td>
                  <td className="num">{p.sharpe === null ? "—" : fx(p.sharpe, 2)}</td>
                  <td className="num">{p.max_drawdown_pct === null ? "—" : fmtPct(p.max_drawdown_pct, 2, false)}</td>
                  <td className={`num ${signCls(p.double_cost_excess_usd)}`}>
                    {p.double_cost_excess_usd === null ? "—" : fmtSignedUsd(p.double_cost_excess_usd)}
                  </td>
                  <td className="num">{p.hold_rate_pct === null ? "—" : fmtPct(p.hold_rate_pct, 0, false)}</td>
                  <td className="num">{fmtUsd(p.api_cost_usd, 2)}</td>
                  <td className={p.promotion_ready ? "pos" : "muted"}>
                    {p.promotion_ready
                      ? t("Ready", "Готов")
                      : `${fmtInt(p.promotion_days)} / ${fmtInt(review)} ${t("d", "дн")}`}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {selected?.latest_decision && (
        <div className="trial-board-headline" data-testid="ai-arena-decision-inspector" style={{ flexDirection: "column", alignItems: "stretch", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <strong>
              {t("Latest decision", "Последнее решение")}: {selected.name} — {selected.latest_decision.action}
            </strong>
            <span className="muted">
              {t("Net gain 7d", "Выгода 7д")}:{" "}
              {selected.latest_decision.expected_net_gain_bps_7d === null
                ? "—"
                : fmtBps(selected.latest_decision.expected_net_gain_bps_7d)}
              {" · "}
              {t("Rebal cost", "Цена перекладки")}:{" "}
              {selected.latest_decision.estimated_rebalance_cost_bps === null
                ? "—"
                : fmtBps(selected.latest_decision.estimated_rebalance_cost_bps)}
              {" · "}
              {t("Tokens", "Токены")}: {fmtInt(selected.latest_decision.total_tokens)}
            </span>
          </div>
          {selected.latest_decision.rationale_summary && (
            <div className="muted">{selected.latest_decision.rationale_summary}</div>
          )}
          {selected.latest_decision.stages.length > 0 && (
            <div style={{ display: "grid", gap: 6 }}>
              {selected.latest_decision.stages.map((st, idx) => (
                <div key={`${st.stage}-${idx}`} className="card" style={{ padding: "8px 10px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                    <b>
                      {st.stage.toUpperCase()} ({st.provider} / {st.model})
                    </b>
                    <span className={st.valid_constraints ? "pos" : "neg"}>
                      {st.action} · {t("tools", "инструменты")}: {fmtInt(st.tool_calls_count)} ·{" "}
                      {fmtUsd(st.estimated_cost_usd, 3)}
                    </span>
                  </div>
                  {st.rationale_summary && <small className="muted">{st.rationale_summary}</small>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
