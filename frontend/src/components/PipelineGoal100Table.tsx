import { useMemo, useState } from "react";
import { goal100DisplayState, normalizeTargetPhase } from "../forwardPaperPhase";
import { fmtInt, fmtPct, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import {
  DIVISION_LABELS,
  STATE_LABELS,
  candidateGroup,
  candidateGroupLabel,
  candidateTitle,
  divisionLabel,
  hasResult,
  tierPill,
  type CandidateGroup,
} from "../pipelineCandidateLabels";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { ForwardPaperCandidate } from "../types";
import { PipelineCandidateModal } from "./PipelineCandidateModal";
import { GlossarySortTh } from "./SortTh";

type GroupFilter = "ALL" | CandidateGroup;

const GROUPS: CandidateGroup[] = ["super_alpha_2", "goal_100", "base"];

/** Orders offered by the list; `research`, `cycles` and `hours` have no column of their own. */
const LIST_SORTS = ["net", "rank", "sharpe", "research", "dd", "cycles", "hours"];

function matchesPhaseFilter(targetPhase: string | null | undefined, filter: string): boolean {
  if (filter === "ALL_FILTER") return true;
  const tp = (targetPhase ?? "ALL").toUpperCase();
  if (filter === "ALL") return tp === "ALL";
  return tp.includes(filter);
}

/** All strategies tracked outside the pool, the most profitable first; a click on a row opens the strategy. */
export function PipelineGoal100Table({
  candidates,
  currentPhase,
}: {
  candidates: ForwardPaperCandidate[];
  currentPhase: string | null;
}) {
  const { lang, t } = useLang();
  const [division, setDivision] = useState<string>("ALL");
  const [groupFilter, setGroupFilter] = useState<GroupFilter>("ALL");
  const [phaseFilter, setPhaseFilter] = useState<string>("ALL_FILTER");
  const [tierFilter, setTierFilter] = useState<string>("ALL");
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [query, setQuery] = useState<string>("");
  const [openId, setOpenId] = useState<string | null>(null);

  const stats = useMemo(() => {
    const byGroup: Record<CandidateGroup, number> = { super_alpha_2: 0, goal_100: 0, base: 0 };
    const byDiv: Record<string, number> = {};
    let active = 0;
    let positive = 0;
    let measured = 0;
    let retSum = 0;
    for (const c of candidates) {
      byGroup[candidateGroup(c)] += 1;
      if (c.division) byDiv[c.division] = (byDiv[c.division] ?? 0) + 1;
      if ((c.active_positions ?? 0) > 0) active += 1;
      if (!hasResult(c)) continue;
      measured += 1;
      retSum += c.net_return_pct ?? 0;
      if ((c.net_return_pct ?? 0) > 0) positive += 1;
    }
    return { byGroup, byDiv, active, positive, measured, avgRet: measured ? retSum / measured : null };
  }, [candidates]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return candidates.filter((c) => {
      if (groupFilter !== "ALL" && candidateGroup(c) !== groupFilter) return false;
      if (division !== "ALL" && c.division !== division) return false;
      if (!matchesPhaseFilter(c.target_phase, phaseFilter)) return false;
      if (tierFilter !== "ALL" && c.tier !== tierFilter) return false;
      if (statusFilter === "tracking" && c.status !== "tracking" && c.status !== "gate_ready") return false;
      if (statusFilter === "active" && (c.active_positions ?? 0) <= 0) return false;
      if (statusFilter === "phase_wait" && goal100DisplayState(c, currentPhase) !== "phase_wait") return false;
      if (statusFilter === "flat" && goal100DisplayState(c, currentPhase) !== "flat") return false;
      if (statusFilter === "pending" && c.status !== "pending") return false;
      if (statusFilter === "gate_ready" && !c.gate_ready) return false;
      if (q) {
        const hay = `${c.candidate_id} ${c.label_en ?? ""} ${c.label_ru ?? ""} ${c.family ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [candidates, groupFilter, division, phaseFilter, tierFilter, statusFilter, query, currentPhase]);

  const colSpec = useMemo<Record<string, ColumnAccessor<ForwardPaperCandidate>>>(
    () => ({
      // Super-Alpha 2.0 and Goal-100 are ranked separately: the first list goes before the second.
      rank: {
        value: (c) => (c.rank == null ? null : c.rank + (candidateGroup(c) === "super_alpha_2" ? 0 : 1000)),
        defaultDir: "asc",
      },
      strategy: { value: (c) => candidateTitle(c, lang), defaultDir: "asc" },
      division: { value: (c) => c.division ?? null, defaultDir: "asc" },
      phase: { value: (c) => c.target_phase ?? null, defaultDir: "asc" },
      status: { value: (c) => goal100DisplayState(c, currentPhase), tie: (c) => c.traded_cycles ?? 0, defaultDir: "asc" },
      net: (c) => (hasResult(c) ? c.net_return_pct ?? null : null),
      maker: (c) => (hasResult(c) ? c.maker_return_pct ?? null : null),
      dd: (c) => (hasResult(c) ? c.max_dd_pct ?? null : null),
      sharpe: { value: (c) => c.ann_sharpe ?? null, tie: (c) => c.research_sharpe ?? null },
      research: (c) => c.research_sharpe ?? null,
      cycles: (c) => c.traded_cycles ?? null,
      hours: (c) => c.live_hours ?? null,
      rpap: (c) => c.corr_with_pap ?? null,
      gross: { value: (c) => c.gross_exposure_pct ?? null, tie: (c) => c.active_positions ?? 0 },
    }),
    [lang, currentPhase],
  );
  const colSort = useColumnSort<ForwardPaperCandidate, string>(filtered, colSpec, { lang, initial: { key: "net", dir: "desc" } });
  const listSort = colSort.sort && LIST_SORTS.includes(colSort.sort.key) ? colSort.sort.key : "column";

  const hasFilters =
    groupFilter !== "ALL" ||
    division !== "ALL" ||
    phaseFilter !== "ALL_FILTER" ||
    tierFilter !== "ALL" ||
    statusFilter !== "ALL" ||
    query.trim() !== "";
  const resetFilters = () => {
    setGroupFilter("ALL");
    setDivision("ALL");
    setPhaseFilter("ALL_FILTER");
    setTierFilter("ALL");
    setStatusFilter("ALL");
    setQuery("");
  };

  const opened = openId ? candidates.find((c) => c.candidate_id === openId) ?? null : null;

  return (
    <div data-testid="pipeline-goal100-table">
      <div className="pipe-oos-stats muted">
        {t("In profit", "В плюсе")}: {fmtInt(stats.positive)} {t("of", "из")} {fmtInt(stats.measured)} · {t("average Net", "средний Net")}:{" "}
        <span className={signCls(stats.avgRet)}>{fmtPct(stats.avgRet)}</span> · {t("with positions", "с позициями")}: {fmtInt(stats.active)}
      </div>

      <div className="pipe-filter-group pipe-oos-groups" role="group" aria-label={t("Filter by set", "Фильтр по набору")}>
        <button
          type="button"
          className={`pipe-chip ${groupFilter === "ALL" ? "pipe-chip-active" : ""}`}
          aria-pressed={groupFilter === "ALL"}
          onClick={() => setGroupFilter("ALL")}
        >
          <span>{t("All", "Все")}</span>
          <span className="pipe-chip-cnt mono">{fmtInt(candidates.length)}</span>
        </button>
        {GROUPS.filter((key) => stats.byGroup[key] > 0).map((key) => (
          <button
            key={key}
            type="button"
            className={`pipe-chip ${groupFilter === key ? "pipe-chip-active" : ""}`}
            aria-pressed={groupFilter === key}
            onClick={() => setGroupFilter(key)}
          >
            <span>{candidateGroupLabel(key, lang)}</span>
            <span className="pipe-chip-cnt mono">{fmtInt(stats.byGroup[key])}</span>
          </button>
        ))}
        <button
          type="button"
          className={`pipe-chip ${statusFilter === "active" ? "pipe-chip-active" : ""}`}
          aria-pressed={statusFilter === "active"}
          onClick={() => setStatusFilter((s) => (s === "active" ? "ALL" : "active"))}
        >
          <span>{t("With positions", "С позициями")}</span>
          <span className="pipe-chip-cnt mono">{fmtInt(stats.active)}</span>
        </button>
      </div>

      <div className="pipe-filter-bar">
        <input
          type="search"
          className="input pipe-search"
          aria-label={t("Search strategies", "Поиск по стратегиям")}
          placeholder={t("Search id, pair, family...", "Поиск по ID, паре, семейству...")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select className="input pipe-select" aria-label={t("Filter by division", "Фильтр по дивизиону")} value={division} onChange={(e) => setDivision(e.target.value)}>
          <option value="ALL">{t("All divisions", "Все дивизионы")}</option>
          {Object.keys(DIVISION_LABELS)
            .filter((key) => stats.byDiv[key])
            .map((key) => (
              <option key={key} value={key}>
                {divisionLabel(key, lang)} ({fmtInt(stats.byDiv[key])})
              </option>
            ))}
        </select>
        <select className="input pipe-select" aria-label={t("Filter by phase", "Фильтр по фазе")} value={phaseFilter} onChange={(e) => setPhaseFilter(e.target.value)}>
          <option value="ALL_FILTER">{t("Phase: Any", "Фаза: все")}</option>
          <option value="ALL">ALL</option>
          <option value="P1">P1</option>
          <option value="P2">P2</option>
          <option value="P3">P3</option>
          <option value="P4">P4</option>
        </select>
        <select className="input pipe-select" aria-label={t("Filter by tier", "Фильтр по тиру")} value={tierFilter} onChange={(e) => setTierFilter(e.target.value)}>
          <option value="ALL">{t("Tier: Any", "Тир: все")}</option>
          <option value="T0_SUPER_CORE">T0 · Super Core</option>
          <option value="T1_HIGH_OCTANE">T1★ · High Octane</option>
          <option value="T2_UPGRADE">T2★ · Upgrade</option>
          <option value="T1_CORE">T1 · Core</option>
          <option value="T2_DIVERSIFIER">T2 · Diversifier</option>
        </select>
        <select className="input pipe-select" aria-label={t("Filter by status", "Фильтр по статусу")} value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="ALL">{t("Status: Any", "Статус: все")}</option>
          <option value="tracking">{t("Tracking", "В трекинге")}</option>
          <option value="active">{t("Active positions", "С позициями")}</option>
          <option value="phase_wait">{t("Waiting phase", "Ожидают фазы")}</option>
          <option value="flat">{t("No signal (flat)", "Вне позиции")}</option>
          <option value="pending">{t("Pending", "Ожидают тик")}</option>
          <option value="gate_ready">{t("Gate ready", "Готовы к воротам")}</option>
        </select>
        <select
          className="input pipe-select"
          aria-label={t("Sort strategies", "Сортировка")}
          value={listSort}
          onChange={(e) => colSort.setSort({ key: e.target.value, dir: e.target.value === "rank" ? "asc" : "desc" })}
        >
          {listSort === "column" && <option value="column" disabled>{t("Sort: By column", "Сорт.: по столбцу")}</option>}
          <option value="net">{t("Sort: Return", "Сорт.: доходность")}</option>
          <option value="rank">{t("Sort: Rank", "Сорт.: ранг")}</option>
          <option value="sharpe">{t("Sort: OOS Sharpe", "Сорт.: OOS Sharpe")}</option>
          <option value="research">{t("Sort: Research Sharpe", "Сорт.: Res. Sharpe")}</option>
          <option value="dd">{t("Sort: MaxDD", "Сорт.: MaxDD")}</option>
          <option value="cycles">{t("Sort: Cycles", "Сорт.: циклы")}</option>
          <option value="hours">{t("Sort: Hours", "Сорт.: часы")}</option>
        </select>
        {hasFilters && (
          <button type="button" className="btn btn-sm pipe-reset-btn" data-testid="pipeline-oos-reset" onClick={resetFilters}>
            {t("Reset", "Сбросить")}
          </button>
        )}
      </div>

      <div className="table-wrap pipe-model-table-wrap">
        <table className="table pipe-model-table pipe-oos-table" aria-label={t("Forward paper strategies", "Стратегии форвард-трекера")}>
          <thead>
            <tr>
              <GlossarySortTh label="#" {...colSort.thProps("rank")} />
              <GlossarySortTh label={t("Strategy", "Стратегия")} {...colSort.thProps("strategy")} />
              <GlossarySortTh label={t("Net return", "Доходность Net")} tip={t("Return after a 5 bps fee per trade.", "Доходность после комиссии 5 б.п. за сделку.")} {...colSort.thProps("net", true)} />
              <GlossarySortTh label={t("Maker", "Maker")} tip={t("The same trades with a 1.5 bps maker fee.", "Те же сделки с комиссией мейкера 1,5 б.п.")} {...colSort.thProps("maker", true)} />
              <GlossarySortTh label="MaxDD" {...colSort.thProps("dd", true)} />
              <GlossarySortTh label="OOS / Res Sh" tip={t("Sharpe on new data / in research.", "Sharpe на новых данных / в исследовании.")} {...colSort.thProps("sharpe", true)} />
              <GlossarySortTh label={t("Status / Cycles", "Статус / циклы")} tip={t("Rebalances with a trade or an open position, out of those needed.", "Ребалансировки со сделкой или открытой позицией из нужных для вывода.")} {...colSort.thProps("status")} />
              <GlossarySortTh label={t("Division", "Дивизион")} {...colSort.thProps("division")} />
              <GlossarySortTh label={t("Phase", "Фаза")} {...colSort.thProps("phase")} />
              <GlossarySortTh label="r PAP" tip={t("Correlation with the model pool.", "Корреляция с пулом моделей.")} {...colSort.thProps("rpap", true)} />
              <GlossarySortTh label={t("Gross / Pos", "Экспоз. / поз.")} {...colSort.thProps("gross", true)} />
            </tr>
          </thead>
          <tbody>
            {colSort.sorted.map((c) => {
              const state = STATE_LABELS[goal100DisplayState(c, currentPhase)];
              const tier = tierPill(c.tier);
              const known = hasResult(c);
              return (
                <tr
                  key={c.candidate_id}
                  data-testid={`forward-paper-${c.candidate_id}`}
                  className="tr-clickable pipe-model-tr"
                  tabIndex={0}
                  onClick={() => setOpenId(c.candidate_id)}
                  onKeyDown={(e) => {
                    if (e.key !== "Enter" && e.key !== " ") return;
                    e.preventDefault();
                    setOpenId(c.candidate_id);
                  }}
                >
                  <td className="mono muted">{c.rank != null ? fmtInt(c.rank) : "—"}</td>
                  <td className="pipe-oos-name-cell">
                    <div className="pipe-clean-row-title">{candidateTitle(c, lang)}</div>
                    <div className="pipe-oos-name-meta muted">
                      {tier && <span className={`pipe-tier-pill ${tier.cls}`}>{tier.code}</span>}
                      {candidateGroup(c) === "super_alpha_2" && <span className="pipe-tier-pill pipe-tier-sa2">SA2</span>}
                      <code>{c.candidate_id}</code>
                      {(c.signal_version ?? 1) > 1 && <span>{t(`track v${fmtInt(c.signal_version)}`, `трек v${fmtInt(c.signal_version)}`)}</span>}
                    </div>
                  </td>
                  <td className={`num mono pipe-ret-cell ${known ? signCls(c.net_return_pct) : "muted"}`}>{known ? fmtPct(c.net_return_pct) : "—"}</td>
                  <td className={`num mono ${known ? signCls(c.maker_return_pct) : "muted"}`}>{known ? fmtPct(c.maker_return_pct) : "—"}</td>
                  <td className="num mono">{known ? fmtPct(c.max_dd_pct, 2, false) : "—"}</td>
                  <td className="num mono">
                    {c.ann_sharpe == null ? "—" : fx(c.ann_sharpe, 2)}
                    <span className="muted"> / {c.research_sharpe == null ? "—" : fx(c.research_sharpe, 2)}</span>
                  </td>
                  <td className="muted">
                    <span className={`pipe-status-dot ${state.dot}`} aria-hidden="true" />
                    {state[lang]} · {fmtInt(c.traded_cycles)}/{fmtInt(c.target_cycles)} · {fx(c.live_hours, 0, t("h", "ч"))}
                  </td>
                  <td className="muted">{divisionLabel(c.division, lang)}</td>
                  <td className="mono">{normalizeTargetPhase(c.target_phase)}</td>
                  <td className="num mono">{c.corr_with_pap == null ? "—" : fx(c.corr_with_pap, 2)}</td>
                  <td className="num mono">{fmtPct(c.gross_exposure_pct, 2, false)} · {fmtInt(c.active_positions)}</td>
                </tr>
              );
            })}
            {colSort.sorted.length === 0 && (
              <tr>
                <td colSpan={11} className="pipe-empty muted">
                  {t("No strategies match filters.", "Нет стратегий под выбранные фильтры.")}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {opened && <PipelineCandidateModal candidate={opened} currentPhase={currentPhase} onClose={() => setOpenId(null)} />}
    </div>
  );
}
