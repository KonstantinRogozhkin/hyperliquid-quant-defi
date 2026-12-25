import { Fragment, useMemo, useState } from "react";
import { goal100DisplayState, normalizeTargetPhase } from "../forwardPaperPhase";
import { fmtInt, fmtPct, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { ForwardPaperCandidate } from "../types";
import { PipelineOosRowDetail } from "./PipelineOosRowDetail";
import { GlossarySortTh } from "./SortTh";
import { useColumnSort, type ColumnAccessor } from "../tableSort";

type SortKey = "rank" | "net" | "sharpe" | "research" | "dd" | "cycles" | "hours";

const PAGE_SIZE = 25;

const DIV_LABELS: Record<string, { en: string; ru: string }> = {
  crypto_perp_onchain: { en: "Crypto Perp", ru: "Крипто Perp" },
  tradfi_equities_pairs: { en: "TradFi Pairs", ru: "Пары акций" },
  uw_hip3_equities: { en: "UW / HIP-3", ru: "UW / HIP-3" },
  phase_vol_regime: { en: "Phase / Vol", ru: "Фазы / Вола" },
  macro_commod_fx_rates: { en: "Macro / FX", ru: "Макро / FX" },
  cross_market_etf_ml: { en: "Cross-Market", ru: "Кросс-маркет" },
};

function matchesPhaseFilter(targetPhase: string | null | undefined, filter: string): boolean {
  if (filter === "ALL_FILTER") return true;
  const tp = (targetPhase ?? "ALL").toUpperCase();
  if (filter === "ALL") return tp === "ALL";
  return tp.includes(filter);
}

export function PipelineGoal100Table({
  candidates,
  currentPhase,
  initialGroupFilter = "ALL",
}: {
  candidates: ForwardPaperCandidate[];
  currentPhase: string | null;
  initialGroupFilter?: "ALL" | "super_alpha_2" | "goal_100";
}) {
  const { lang, t } = useLang();
  const [division, setDivision] = useState<string>("ALL");
  const [groupFilter, setGroupFilter] = useState<string>(initialGroupFilter);
  const [phaseFilter, setPhaseFilter] = useState<string>("ALL_FILTER");
  const [tierFilter, setTierFilter] = useState<string>("ALL");
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const [query, setQuery] = useState<string>("");
  const [sortBy, setSortBy] = useState<SortKey>("rank");
  const [page, setPage] = useState<number>(0);
  const [showAll, setShowAll] = useState<boolean>(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const stats = useMemo(() => {
    let t0 = 0;
    let t1 = 0;
    let t2 = 0;
    let sa2 = 0;
    let tracking = 0;
    let active = 0;
    let positive = 0;
    let retSum = 0;
    const byDiv: Record<string, number> = {};
    for (const c of candidates) {
      if (c.group === "super_alpha_2") sa2 += 1;
      if (c.tier === "T0_SUPER_CORE") t0 += 1;
      else if (c.tier === "T1_CORE" || c.tier === "T1_HIGH_OCTANE") t1 += 1;
      else t2 += 1;
      if (c.status === "tracking" || c.status === "gate_ready") tracking += 1;
      if ((c.active_positions ?? 0) > 0) active += 1;
      if ((c.net_return_pct ?? 0) > 0) positive += 1;
      retSum += c.net_return_pct ?? 0;
      const d = c.division ?? "other";
      byDiv[d] = (byDiv[d] ?? 0) + 1;
    }
    return {
      total: candidates.length,
      sa2,
      t0,
      t1,
      t2,
      tracking,
      active,
      positive,
      avgRet: candidates.length ? retSum / candidates.length : 0,
      byDiv,
    };
  }, [candidates]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = candidates.filter((c) => {
      if (groupFilter !== "ALL" && c.group !== groupFilter) return false;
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
    return [...list].sort((a, b) => {
      switch (sortBy) {
        case "net":
          return (b.net_return_pct ?? 0) - (a.net_return_pct ?? 0);
        case "sharpe":
          return (b.ann_sharpe ?? -999) - (a.ann_sharpe ?? -999);
        case "research":
          return (b.research_sharpe ?? -999) - (a.research_sharpe ?? -999);
        case "dd":
          return (b.max_dd_pct ?? 0) - (a.max_dd_pct ?? 0);
        case "cycles":
          return (b.rebalance_cycles ?? 0) - (a.rebalance_cycles ?? 0);
        case "hours":
          return (b.live_hours ?? 0) - (a.live_hours ?? 0);
        default: {
          const ga = a.group === "super_alpha_2" ? 0 : 1;
          const gb = b.group === "super_alpha_2" ? 0 : 1;
          if (ga !== gb) return ga - gb;
          return (a.rank ?? 999) - (b.rank ?? 999);
        }
      }
    });
  }, [candidates, groupFilter, division, phaseFilter, tierFilter, statusFilter, query, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const colSpec = useMemo<Record<string, ColumnAccessor<ForwardPaperCandidate>>>(
    () => ({
      rank: { value: (c) => c.rank ?? null, defaultDir: "asc" },
      strategy: { value: (c) => (lang === "ru" ? (c.label_ru || c.candidate_id) : (c.label_en || c.candidate_id)), defaultDir: "asc" },
      division: { value: (c) => c.division ?? null, defaultDir: "asc" },
      phase: { value: (c) => c.target_phase ?? null, defaultDir: "asc" },
      status: { value: (c) => goal100DisplayState(c, currentPhase), tie: (c) => c.rebalance_cycles ?? 0, defaultDir: "asc" },
      net: (c) => c.net_return_pct ?? null,
      maker: (c) => c.maker_return_pct ?? null,
      dd: (c) => c.max_dd_pct ?? null,
      sharpe: { value: (c) => c.ann_sharpe ?? null, tie: (c) => c.research_sharpe ?? null },
      rpap: (c) => c.corr_with_pap ?? null,
      gross: { value: (c) => c.gross_exposure_pct ?? null, tie: (c) => c.active_positions ?? 0 },
    }),
    [lang, currentPhase],
  );
  const colSort = useColumnSort(filtered, colSpec, { lang });
  // One order at a time: a clicked column overrides the list, a choice in the list or a preset takes it back.
  const listSort = colSort.sort ? null : sortBy;
  const sortByList = (next: SortKey) => {
    setSortBy(next);
    colSort.setSort(null);
  };
  const visible = showAll ? colSort.sorted : colSort.sorted.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);
  const rangeStart = filtered.length === 0 ? 0 : (showAll ? 1 : safePage * PAGE_SIZE + 1);
  const rangeEnd = showAll ? filtered.length : Math.min(filtered.length, (safePage + 1) * PAGE_SIZE);

  const resetPage = () => setPage(0);

  return (
    <div data-testid="pipeline-goal100-table" style={{ marginTop: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 10, flexWrap: "wrap", alignItems: "center", marginBottom: 8 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: 14 }}>
            {t("Super-Alpha 2.0 + Goal-100 Orthogonal Forward Pool", "Пул Super-Alpha 2.0 + Goal-100 некоррелированных стратегий")}
          </h3>
          <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
            {fmtInt(stats.total)} {t("strategies", "стратегий")}
            {stats.sa2 > 0 ? ` · SA2: ${fmtInt(stats.sa2)}` : ""}
            {stats.t0 > 0 ? ` · T0: ${fmtInt(stats.t0)}` : ""} · T1: {fmtInt(stats.t1)} · T2: {fmtInt(stats.t2)} ·{" "}
            {t("tracking", "в трекинге")}: {fmtInt(stats.tracking)} ·{" "}
            {t("with positions", "с позициями")}: {fmtInt(stats.active)} ·{" "}
            {t("avg net", "ср. net")}:{" "}
            <span className={signCls(stats.avgRet)}>{fmtPct(stats.avgRet)}</span>
            {currentPhase ? ` · ${t("phase", "фаза")}: ${normalizeTargetPhase(currentPhase)}` : ""}
          </div>
        </div>
        <span className="pill" style={{ fontSize: 11 }}>
          {t("0% capital · 4h OOS accrual", "0% капитала · сбор OOS раз в 4ч")}
        </span>
      </div>

      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 8 }}>
        <button
          type="button"
          className={`btn btn-sm ${groupFilter === "ALL" && statusFilter === "ALL" && listSort === "rank" ? "tab-active" : ""}`}
          onClick={() => { setGroupFilter("ALL"); setStatusFilter("ALL"); sortByList("rank"); resetPage(); }}
        >
          {t("All", "Все")} ({fmtInt(stats.total)})
        </button>
        {stats.sa2 > 0 && (
          <button
            type="button"
            className={`btn btn-sm pipe-preset-sa2 ${groupFilter === "super_alpha_2" ? "tab-active" : ""}`}
            onClick={() => { setGroupFilter("super_alpha_2"); setStatusFilter("ALL"); resetPage(); }}
          >
            ★ Super-Alpha 2.0 ({fmtInt(stats.sa2)})
          </button>
        )}
        <button
          type="button"
          className={`btn btn-sm ${groupFilter === "goal_100" ? "tab-active" : ""}`}
          onClick={() => { setGroupFilter("goal_100"); setStatusFilter("ALL"); resetPage(); }}
        >
          Goal-100 ({fmtInt(stats.total - stats.sa2)})
        </button>
        <button
          type="button"
          className={`btn btn-sm ${statusFilter === "active" ? "tab-active" : ""}`}
          onClick={() => { setStatusFilter((s) => s === "active" ? "ALL" : "active"); resetPage(); }}
        >
          {t("With positions", "С позициями")} ({fmtInt(stats.active)})
        </button>
        <button
          type="button"
          className={`btn btn-sm ${listSort === "net" ? "tab-active" : ""}`}
          onClick={() => { sortByList(listSort === "net" ? "rank" : "net"); resetPage(); }}
        >
          {t("Top Net %", "Топ Net %")}
        </button>
      </div>

      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 8 }}>
        <button
          type="button"
          className={`btn btn-sm ${division === "ALL" ? "tab-active" : ""}`}
          onClick={() => { setDivision("ALL"); resetPage(); }}
        >
          {t("All divisions", "Все дивизионы")}
        </button>
        {Object.entries(DIV_LABELS).map(([key, lbl]) => {
          const cnt = stats.byDiv[key] ?? 0;
          if (!cnt) return null;
          return (
            <button
              key={key}
              type="button"
              className={`btn btn-sm ${division === key ? "tab-active" : ""}`}
              onClick={() => { setDivision(key); resetPage(); }}
            >
              {lang === "ru" ? lbl.ru : lbl.en} ({fmtInt(cnt)})
            </button>
          );
        })}
      </div>

      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 10 }}>
        <input
          type="search"
          aria-label={t("Search Goal-100 strategies", "Поиск по стратегиям Goal-100")}
          placeholder={t("Search id, pair, family...", "Поиск по ID, паре, семейству...")}
          value={query}
          onChange={(e) => { setQuery(e.target.value); resetPage(); }}
          style={{ minWidth: 180, padding: "4px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        />
        <select
          aria-label={t("Filter by phase", "Фильтр по фазе")}
          value={phaseFilter}
          onChange={(e) => { setPhaseFilter(e.target.value); resetPage(); }}
          style={{ padding: "4px 6px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        >
          <option value="ALL_FILTER">{t("Phase: Any", "Фаза: все")}</option>
          <option value="ALL">ALL</option>
          <option value="P1">P1</option>
          <option value="P2">P2</option>
          <option value="P3">P3</option>
          <option value="P4">P4</option>
        </select>
        <select
          aria-label={t("Filter by tier", "Фильтр по тиру")}
          value={tierFilter}
          onChange={(e) => { setTierFilter(e.target.value); resetPage(); }}
          style={{ padding: "4px 6px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        >
          <option value="ALL">{t("Tier: Any", "Тир: все")}</option>
          <option value="T0_SUPER_CORE">T0 · Super Core</option>
          <option value="T1_HIGH_OCTANE">T1★ · High Octane</option>
          <option value="T2_UPGRADE">T2★ · Upgrade</option>
          <option value="T1_CORE">T1 · Core</option>
          <option value="T2_DIVERSIFIER">T2 · Diversifier</option>
        </select>
        <select
          aria-label={t("Filter by status", "Фильтр по статусу")}
          value={statusFilter}
          onChange={(e) => { setStatusFilter(e.target.value); resetPage(); }}
          style={{ padding: "4px 6px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        >
          <option value="ALL">{t("Status: Any", "Статус: все")}</option>
          <option value="tracking">{t("Tracking", "В трекинге")}</option>
          <option value="active">{t("Active positions", "С позициями")}</option>
          <option value="phase_wait">{t("Waiting phase", "Ожидают фазы")}</option>
          <option value="flat">{t("No signal (flat)", "Вне позиции")}</option>
          <option value="pending">{t("Pending", "Ожидают тик")}</option>
          <option value="gate_ready">{t("Gate ready", "Готовы к воротам")}</option>
        </select>
        <select
          aria-label={t("Sort strategies", "Сортировка")}
          value={listSort ?? "column"}
          onChange={(e) => sortByList(e.target.value as SortKey)}
          style={{ padding: "4px 6px", borderRadius: 6, border: "1px solid var(--border)", background: "transparent", color: "inherit", fontSize: 12 }}
        >
          {listSort === null && <option value="column" disabled>{t("Sort: By column", "Сорт.: по столбцу")}</option>}
          <option value="rank">{t("Sort: Rank", "Сорт.: ранг")}</option>
          <option value="net">{t("Sort: Net %", "Сорт.: Net %")}</option>
          <option value="sharpe">{t("Sort: OOS Sharpe", "Сорт.: OOS Sharpe")}</option>
          <option value="research">{t("Sort: Research Sharpe", "Сорт.: Res. Sharpe")}</option>
          <option value="dd">{t("Sort: MaxDD", "Сорт.: MaxDD")}</option>
          <option value="cycles">{t("Sort: Cycles", "Сорт.: циклы")}</option>
          <option value="hours">{t("Sort: Hours", "Сорт.: часы")}</option>
        </select>
      </div>

      <div style={{ overflowX: "auto", border: "1px solid var(--border)", borderRadius: 10 }}>
        <table style={{ width: "100%", minWidth: 0, borderCollapse: "collapse", fontSize: 12 }}>
          <thead>
            <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border)" }}>
              <GlossarySortTh label="#" style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("rank")} />
              <GlossarySortTh label={t("Strategy", "Стратегия")} style={{ padding: "7px 8px" }} {...colSort.thProps("strategy")} />
              <GlossarySortTh label={t("Division", "Дивизион")} style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("division")} />
              <GlossarySortTh label={t("Phase", "Фаза")} style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("phase")} />
              <GlossarySortTh label={t("Status / Cycles", "Статус / циклы")} style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("status")} />
              <GlossarySortTh label={t("Net 5 bps", "Net 5 б.п.")} style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("net", true)} />
              <GlossarySortTh label={t("Maker", "Maker")} style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("maker", true)} />
              <GlossarySortTh label="MaxDD" style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("dd", true)} />
              <GlossarySortTh label="OOS / Res Sh" style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("sharpe", true)} />
              <GlossarySortTh label="r PAP" style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("rpap", true)} />
              <GlossarySortTh label={t("Gross / Pos", "Экспоз. / поз.")} style={{ padding: "7px 8px", whiteSpace: "nowrap" }} {...colSort.thProps("gross", true)} />
            </tr>
          </thead>
          <tbody>
            {visible.map((c) => {
              const title = lang === "ru" ? (c.label_ru || c.candidate_id) : (c.label_en || c.candidate_id);
              const divLbl = c.division && DIV_LABELS[c.division]
                ? (lang === "ru" ? DIV_LABELS[c.division].ru : DIV_LABELS[c.division].en)
                : (c.division ?? "—");
              const dState = goal100DisplayState(c, currentPhase);
              const stLabel =
                dState === "gate_ready"
                  ? t("Gate", "Готов")
                  : dState === "active"
                    ? t("Active", "Активна")
                    : dState === "phase_wait"
                      ? t("Phase wait", "Ожид. фазы")
                      : dState === "flat"
                        ? t("No signal", "Вне позиции")
                        : t("Pending", "Ждёт тик");
              const isExpanded = expandedId === c.candidate_id;
              const tierCode = c.tier === "T0_SUPER_CORE" ? "T0" : c.tier === "T1_HIGH_OCTANE" ? "T1★" : c.tier === "T2_UPGRADE" ? "T2★" : c.tier === "T1_CORE" ? "T1" : "T2";
              const tierCls = c.tier === "T0_SUPER_CORE" ? "pipe-tier-t0" : c.tier === "T1_HIGH_OCTANE" ? "pipe-tier-t1s" : c.tier === "T1_CORE" ? "pipe-tier-t1" : "pipe-tier-t2";
              const dotCls =
                dState === "gate_ready"
                  ? "pipe-dot-gate"
                  : dState === "active"
                    ? "pipe-dot-active"
                    : dState === "phase_wait"
                      ? "pipe-dot-phase"
                      : dState === "flat"
                        ? "pipe-dot-flat"
                        : "pipe-dot-pend";
              return (
                <Fragment key={c.candidate_id}>
                  <tr
                    className={`pipe-oos-row ${isExpanded ? "pipe-oos-row-open" : ""}`}
                    onClick={() => setExpandedId((prev) => prev === c.candidate_id ? null : c.candidate_id)}
                    style={{ borderBottom: "1px solid var(--border)", cursor: "pointer" }}
                  >
                    <td className="mono muted" style={{ padding: "6px 8px", whiteSpace: "nowrap" }}>
                      {c.rank != null ? fmtInt(c.rank) : "—"} {isExpanded ? "▾" : "▸"}
                    </td>
                    <td style={{ padding: "6px 8px", whiteSpace: "normal", minWidth: 180 }}>
                      <div style={{ fontWeight: 600 }}>{title}</div>
                      <div className="muted" style={{ fontSize: 10, display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap", marginTop: 2 }}>
                        <code>{c.candidate_id}</code>
                        <span className={`pipe-tier-pill ${tierCls}`}>{tierCode}</span>
                        {c.group === "super_alpha_2" && <span className="pipe-tier-pill pipe-tier-sa2">SA2</span>}
                        {(c.signal_version ?? 1) > 1 && <span>{t(`track v${fmtInt(c.signal_version)}`, `трек v${fmtInt(c.signal_version)}`)}</span>}
                      </div>
                    </td>
                    <td className="muted" style={{ padding: "6px 8px", whiteSpace: "nowrap" }}>{divLbl}</td>
                    <td className="mono" style={{ padding: "6px 8px", whiteSpace: "nowrap" }}>{normalizeTargetPhase(c.target_phase)}</td>
                    <td className="muted" style={{ padding: "6px 8px", whiteSpace: "nowrap" }}>
                      <span className={`pipe-status-dot ${dotCls}`} aria-hidden="true" />
                      {stLabel} · {fmtInt(c.rebalance_cycles)}/{fmtInt(c.target_cycles)} · {fx(c.live_hours, 0, t("h", "ч"))}
                    </td>
                    <td className={`mono ${signCls(c.net_return_pct)}`} style={{ padding: "6px 8px", textAlign: "right", whiteSpace: "nowrap", fontWeight: 600 }}>
                      {fmtPct(c.net_return_pct)}
                    </td>
                    <td className={`mono ${signCls(c.maker_return_pct)}`} style={{ padding: "6px 8px", textAlign: "right", whiteSpace: "nowrap" }}>
                      {fmtPct(c.maker_return_pct)}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px", textAlign: "right", whiteSpace: "nowrap" }}>
                      {fmtPct(c.max_dd_pct, 2, false)}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px", textAlign: "right", whiteSpace: "nowrap" }}>
                      {c.ann_sharpe == null ? "—" : fx(c.ann_sharpe, 2)}
                      <span className="muted"> / {c.research_sharpe == null ? "—" : fx(c.research_sharpe, 2)}</span>
                    </td>
                    <td className="mono" style={{ padding: "6px 8px", textAlign: "right", whiteSpace: "nowrap" }}>
                      {c.corr_with_pap == null ? "—" : fx(c.corr_with_pap, 2)}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px", textAlign: "right", whiteSpace: "nowrap" }}>
                      {fmtPct(c.gross_exposure_pct, 2, false)} · {fmtInt(c.active_positions)}
                    </td>
                  </tr>
                  {isExpanded && <PipelineOosRowDetail candidate={c} colSpan={11} />}
                </Fragment>
              );
            })}
            {visible.length === 0 && (
              <tr>
                <td colSpan={11} className="muted" style={{ padding: 14, textAlign: "center" }}>
                  {t("No strategies match filters.", "Нет стратегий под выбранные фильтры.")}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {filtered.length > PAGE_SIZE && (
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginTop: 8, flexWrap: "wrap", fontSize: 12 }}>
          <span className="muted">
            {t("Showing", "Показано")} {fmtInt(rangeStart)}–{fmtInt(rangeEnd)} {t("of", "из")} {fmtInt(filtered.length)}
          </span>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            {!showAll && (
              <>
                <button type="button" className="btn btn-sm" disabled={safePage <= 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>
                  ← {t("Prev", "Назад")}
                </button>
                <span className="mono muted">{fmtInt(safePage + 1)} / {fmtInt(totalPages)}</span>
                <button type="button" className="btn btn-sm" disabled={safePage >= totalPages - 1} onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}>
                  {t("Next", "Далее")} →
                </button>
              </>
            )}
            <button type="button" className="btn btn-sm" onClick={() => setShowAll((v) => !v)}>
              {showAll ? t("Paginate (25)", "По 25") : t("Show all", "Показать все")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
