import { useMemo, useState } from "react";
import { fmtBeta, fmtInt, fmtPct, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { extractCohortDateUtc } from "../pipelineDailyStats";
import { directionLabel, humanizeModelName, modelStatus, oosStageShort } from "../pipelineModelLabels";
import {
  SORT_LABELS,
  buildDirectionOptions,
  buildOosStageOptions,
  defaultSortDir,
  filterPipelineModels,
  sortPipelineModels,
  stageVerificationTip,
  type PipelineSortKey,
  type PnlFilter,
  type SortDir,
  type TierFilter,
} from "../pipelineModelTable";
import { formatQuarantineReason } from "../pipelineReasonLabels";
import type {
  PromotedAlphaPoolEvidenceThresholds,
  PromotedAlphaPoolModel,
  PromotedAlphaPoolSummary,
} from "../types";
import { PipelineModelPassport, tierBadgeClass } from "./PipelineModelPassport";
import { InfoTip, Tip } from "./Tooltip";

export interface PipelinePoolCounts {
  total: number;
  shadow: number;
  sandbox: number;
  core: number;
  quarantined: number;
  retired: number;
  waiting: number;
}

interface ColumnSpec {
  key: PipelineSortKey;
  label: string;
  tip: string;
  numCol?: boolean;
}

function SortableTh({
  col,
  activeSort,
  sortDir,
  onSort,
}: {
  col: ColumnSpec;
  activeSort: PipelineSortKey;
  sortDir: SortDir;
  onSort: (key: PipelineSortKey) => void;
}) {
  const isSorted = activeSort === col.key;
  const ariaSort = isSorted ? (sortDir === "asc" ? "ascending" : "descending") : "none";
  return (
    <th
      scope="col"
      aria-sort={ariaSort}
      className={`${col.numCol ? "num" : ""} sortable-th ${isSorted ? "pipe-th-sorted" : ""}`.trim()}
      onClick={() => onSort(col.key)}
    >
      <button
        type="button"
        className={`sc-sort-btn ${col.numCol ? "sc-sort-btn-num" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          onSort(col.key);
        }}
      >
        <Tip text={col.tip} className="th-tip" focusable={false}>
          {col.label}
        </Tip>
        <span className={`sort-arrow ${isSorted ? "sc-sort-active" : "sc-sort-idle"}`} aria-hidden="true">
          {isSorted ? (sortDir === "asc" ? "▲" : "▼") : "⇅"}
        </span>
      </button>
    </th>
  );
}

export function PipelineModelTable({
  models,
  counts,
  proMode,
  selectedDate,
  onClearDate,
  sbHours,
  coreHours,
  modelSbHours,
  modelCoreHours,
  evidence,
  risk,
}: {
  models: readonly PromotedAlphaPoolModel[];
  counts: PipelinePoolCounts;
  proMode: boolean;
  selectedDate: string | null;
  onClearDate: () => void;
  sbHours: number;
  coreHours: number;
  modelSbHours: number;
  modelCoreHours: number;
  evidence: PromotedAlphaPoolEvidenceThresholds | null;
  risk: PromotedAlphaPoolSummary["policy"];
}) {
  const { lang, t } = useLang();
  const hSuffix = t("h", "ч");
  const sandboxMinTstat = evidence?.sandbox_min_tstat ?? 1;
  const coreMinTstat = evidence?.core_min_tstat ?? 2.9;
  const quarantineMaxDd = risk?.quarantine_max_dd_pct ?? 6;
  const quarantineMaxBtcCorr = risk?.quarantine_max_abs_btc_corr ?? 0.5;

  const [tierFilter, setTierFilter] = useState<TierFilter>("all");
  const [directionFilter, setDirectionFilter] = useState<string>("all");
  const [oosFilter, setOosFilter] = useState<string>("all");
  const [pinnedOnly, setPinnedOnly] = useState<boolean>(false);
  const [activeSignalOnly, setActiveSignalOnly] = useState<boolean>(false);
  const [pnlFilter, setPnlFilter] = useState<PnlFilter>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [sortKey, setSortKey] = useState<PipelineSortKey>("smart");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);

  const directionOptions = useMemo(() => buildDirectionOptions(models, lang), [models, lang]);
  const oosOptions = useMemo(() => buildOosStageOptions(models, lang), [models, lang]);

  const quickCounts = useMemo(() => {
    let pinned = 0;
    let activeSignal = 0;
    let positive = 0;
    let negative = 0;
    for (const m of models) {
      if (m.pinned) pinned += 1;
      if (m.active_signal) activeSignal += 1;
      if ((num(m.live_hours) ?? 0) > 0) {
        const ret = num(m.live_total_return_pct) ?? 0;
        if (ret > 0) positive += 1;
        else if (ret < 0) negative += 1;
      }
    }
    return { pinned, activeSignal, positive, negative };
  }, [models]);

  const visibleModels = useMemo(() => {
    const filtered = filterPipelineModels(models, {
      tier: tierFilter,
      selectedDate,
      direction: directionFilter,
      oosStage: oosFilter,
      pinnedOnly,
      activeSignalOnly,
      pnlFilter,
      searchQuery,
    });
    return sortPipelineModels(filtered, sortKey, sortDir, lang);
  }, [models, tierFilter, selectedDate, directionFilter, oosFilter, pinnedOnly, activeSignalOnly, pnlFilter, searchQuery, sortKey, sortDir, lang]);

  const inspectedModel = useMemo<PromotedAlphaPoolModel | null>(
    () => (selectedModelId ? models.find((m) => m.public_id === selectedModelId) ?? null : null),
    [models, selectedModelId],
  );

  const hasFilters =
    tierFilter !== "all" ||
    directionFilter !== "all" ||
    oosFilter !== "all" ||
    pinnedOnly ||
    activeSignalOnly ||
    pnlFilter !== "all" ||
    searchQuery.trim() !== "" ||
    selectedDate !== null;
  const hasResettableState = hasFilters || sortKey !== "smart";

  const handleSort = (nextKey: PipelineSortKey) => {
    if (sortKey === nextKey) setSortDir((prev) => (prev === "desc" ? "asc" : "desc"));
    else {
      setSortKey(nextKey);
      setSortDir(defaultSortDir(nextKey));
    }
  };

  const handleReset = () => {
    setTierFilter("all");
    setDirectionFilter("all");
    setOosFilter("all");
    setPinnedOnly(false);
    setActiveSignalOnly(false);
    setPnlFilter("all");
    setSearchQuery("");
    setSortKey("smart");
    setSortDir("desc");
    if (selectedDate) onClearDate();
  };

  const handleModelClick = (publicId: string) => setSelectedModelId((prev) => (prev === publicId ? null : publicId));

  const tierChips = (
    [
      ["all", t("All", "Все"), counts.total, t("Show all promoted models in the registry.", "Показать все модели в реестре.")],
      ["shadow", "Shadow", counts.shadow, t("Paper-account models with 0% fund risk while proving live edge.", "Модели на бумажном счёте с нулевым риском для фонда.")],
      ["sandbox", "Sandbox", counts.sandbox, t(`Proven models (${fx(modelSbHours, 0, "h")}+, t ≥${fx(sandboxMinTstat, 1)}) for limited allocation.`, `Подтверждённые модели (${fx(modelSbHours, 0, " ч")}+, t ≥${fx(sandboxMinTstat, 1)}) для лимита Sandbox.`)],
      ["core", "Core", counts.core, t(`Top-evidence models (${fx(modelCoreHours, 0, "h")}+, t ≥${fx(coreMinTstat, 1)}) for full Core limits.`, `Модели с высокой доказанностью (${fx(modelCoreHours, 0, " ч")}+, t ≥${fx(coreMinTstat, 1)}) для Core.`)],
      ["quarantined", t("Quarantine", "Карантин"), counts.quarantined, t("Models paused with zero weight after breaching risk or error limits.", "Модели с нулевым весом после срабатывания лимитов риска или ошибок.")],
      ["retired", t("Retired", "Сняты"), counts.retired, t("Models permanently removed from the active pool.", "Модели, окончательно снятые из активного пула.")],
      ["waiting", t("Waiting for a slot", "Ждут места"), counts.waiting, t("Verified models queued until an active slot opens.", "Проверенные модели в очереди до освобождения слота.")],
    ] as const
  ).filter(([key, , cnt]) => key !== "waiting" || cnt > 0);

  const columns: ColumnSpec[] = [
    { key: "name", label: t("Model", "Модель"), tip: t("Strategy name and signal indicator (green = active, red = quarantined, gray = idle).", "Название стратегии и индикатор сигнала (зелёный — активен, красный — карантин, серый — нет сигнала).") },
    { key: "direction", label: t("Family", "Направление"), tip: t("Alpha family / market-neutral edge category.", "Семейство альф или рыночно-нейтральная идея модели.") },
    { key: "live_hours", label: t("Live Proof", "Проверка"), tip: t(`Live hourly bars collected vs stage target (Shadow → ${fx(sbHours, 0, hSuffix)}, Sandbox → ${fx(coreHours, 0, hSuffix)}).`, `Собрано живых часов к порогу этапа (Shadow → ${fx(sbHours, 0, hSuffix)}, Sandbox → ${fx(coreHours, 0, hSuffix)}).`), numCol: true },
    { key: "live_return", label: t("Return", "Доходность"), tip: t("Cumulative paper-trading return since admission. Hover values for first-day return and Sharpe.", "Накопленная доходность на бумажном счёте после допуска. Наведите на число для деталей."), numCol: true },
    { key: "max_dd", label: t("Max DD", "Просадка"), tip: t(`Worst peak-to-trough drop during live verification. Quarantine limit: -${fx(quarantineMaxDd, 1, "%")}.`, `Максимальная просадка от пика. Лимит карантина: -${fx(quarantineMaxDd, 1, "%")}.`), numCol: true },
    { key: "tstat", label: t("Evidence (t)", "t-стат."), tip: t(`Statistical confidence of live profits. Sandbox ≥${fx(sandboxMinTstat, 1)}, Core ≥${fx(coreMinTstat, 1)}.`, `Статистическая доказанность прибыли. Sandbox ≥${fx(sandboxMinTstat, 1)}, Core ≥${fx(coreMinTstat, 1)}.`), numCol: true },
    { key: "share", label: t("Share", "Доля"), tip: t("Weight of this model inside the promoted alpha pool ensemble.", "Доля модели внутри ансамбля пула альф."), numCol: true },
    { key: "oos", label: "OOS", tip: t("Highest out-of-sample / multi-era verification milestone passed.", "Максимальная вневыборочная / мульти-эпохальная проверка.") },
    ...(proMode
      ? ([
          { key: "oou_sharpe", label: "OOU Sharpe", tip: t("Stressed out-of-universe Sharpe from pre-admission research.", "Стресс-Sharpe на новых монетах вне обучающей выборки (OOU)."), numCol: true },
          { key: "btc_corr", label: "BTC ρ", tip: t(`Live correlation with BTC returns. Quarantine limit: |ρ| ≤${fx(quarantineMaxBtcCorr, 2)}.`, `Живая корреляция с BTC. Лимит карантина: |ρ| ≤${fx(quarantineMaxBtcCorr, 2)}.`), numCol: true },
          { key: "date", label: t("Added", "Дата"), tip: t("UTC promotion date when the model entered the registry.", "Дата добавления модели в реестр (UTC)."), numCol: true },
        ] satisfies ColumnSpec[])
      : []),
    { key: "status", label: t("Status", "Статус"), tip: t("Lifecycle tier: Core, Sandbox, Shadow, Quarantine, Waiting, or Retired.", "Этап модели: Core, Sandbox, Shadow, Карантин, Ждёт места или Снята."), numCol: true },
  ];

  return (
    <section className="card pipe-roster-card" data-testid="pipeline-model-roster">
      <div className="pipe-roster-toolbar">
        <div>
          <h3 className="section-title">
            {t("Models in the Pool", "Модели в пуле")} ({fmtInt(visibleModels.length)})
            <InfoTip
              text={t(
                "Sortable table of promoted models. Filter by stage, family, OOS check, or live PnL; hover headers and badges for explanations.",
                "Сортируемая таблица промоутированных моделей. Фильтруйте по этапу, направлению, проверке OOS и результату; наводите курсор для подсказок.",
              )}
            />
          </h3>
          <div className="section-sub">
            {t("Click a row to inspect full model details", "Нажмите на любую строку, чтобы открыть подробности модели")}
          </div>
        </div>

        <div className="pipe-filter-group" role="group" aria-label={t("Filter by tier", "Фильтр по этапу")}>
          {tierChips.map(([key, label, cnt, tip]) => (
            <Tip key={key} text={tip} focusable={false}>
              <button
                type="button"
                className={`pipe-chip ${tierFilter === key ? "pipe-chip-active" : ""}`}
                aria-pressed={tierFilter === key}
                onClick={() => setTierFilter(key)}
              >
                <span>{label}</span>
                <span className="pipe-chip-cnt mono">{fmtInt(cnt)}</span>
              </button>
            </Tip>
          ))}
        </div>
      </div>

      <div className="pipe-filter-bar">
        <input
          type="search"
          className="input pipe-search"
          aria-label={t("Filter models by name or ID", "Поиск модели по имени или ID")}
          placeholder={t("Search model, family, ID…", "Поиск модели, семейства, ID…")}
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
        />

        <select
          className="input pipe-select"
          aria-label={t("Filter by direction", "Фильтр по направлению")}
          value={directionFilter}
          onChange={(e) => setDirectionFilter(e.target.value)}
        >
          <option value="all">{t("All families", "Все направления")}</option>
          {directionOptions.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label} ({fmtInt(opt.count)})
            </option>
          ))}
        </select>

        <select
          className="input pipe-select"
          aria-label={t("Filter by OOS verification", "Фильтр по проверке OOS")}
          value={oosFilter}
          onChange={(e) => setOosFilter(e.target.value)}
        >
          <option value="all">{t("All OOS checks", "Все проверки OOS")}</option>
          {oosOptions.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label} ({fmtInt(opt.count)})
            </option>
          ))}
        </select>

        <div className="pipe-toggle-chips" role="group" aria-label={t("Quick filters", "Быстрые фильтры")}>
          {quickCounts.pinned > 0 && (
            <Tip text={t("Show only curated pinned models.", "Показать только закреплённые кураторские модели.")} focusable={false}>
              <button
                type="button"
                className={`pipe-chip ${pinnedOnly ? "pipe-chip-active" : ""}`}
                aria-pressed={pinnedOnly}
                onClick={() => setPinnedOnly((v) => !v)}
              >
                <span>{t("Pinned", "Закреплённые")}</span>
                <span className="pipe-chip-cnt mono">{fmtInt(quickCounts.pinned)}</span>
              </button>
            </Tip>
          )}
          <Tip text={t("Show only models currently generating a live signal.", "Показать только модели с активным текущим сигналом.")} focusable={false}>
            <button
              type="button"
              className={`pipe-chip ${activeSignalOnly ? "pipe-chip-active" : ""}`}
              aria-pressed={activeSignalOnly}
              onClick={() => setActiveSignalOnly((v) => !v)}
            >
              <span>{t("Live signal", "С сигналом")}</span>
              <span className="pipe-chip-cnt mono">{fmtInt(quickCounts.activeSignal)}</span>
            </button>
          </Tip>
          <Tip text={t("Show only tested models with positive live return.", "Показать только проверенные модели с положительной доходностью.")} focusable={false}>
            <button
              type="button"
              className={`pipe-chip ${pnlFilter === "positive" ? "pipe-chip-active pipe-chip-pos" : ""}`}
              aria-pressed={pnlFilter === "positive"}
              onClick={() => setPnlFilter((v) => (v === "positive" ? "all" : "positive"))}
            >
              <span>{t("Profitable", "В плюсе")}</span>
              <span className="pipe-chip-cnt mono">{fmtInt(quickCounts.positive)}</span>
            </button>
          </Tip>
          <Tip text={t("Show only tested models with negative live return.", "Показать только проверенные модели с отрицательной доходностью.")} focusable={false}>
            <button
              type="button"
              className={`pipe-chip ${pnlFilter === "negative" ? "pipe-chip-active pipe-chip-neg" : ""}`}
              aria-pressed={pnlFilter === "negative"}
              onClick={() => setPnlFilter((v) => (v === "negative" ? "all" : "negative"))}
            >
              <span>{t("Losing", "В минусе")}</span>
              <span className="pipe-chip-cnt mono">{fmtInt(quickCounts.negative)}</span>
            </button>
          </Tip>
        </div>

        {hasResettableState && (
          <div className="pipe-active-bar">
            {selectedDate && (
              <button type="button" className="pipe-chip pipe-chip-active" onClick={onClearDate}>
                <span className="mono">{selectedDate}</span>
                <span aria-hidden="true">×</span>
              </button>
            )}
            {sortKey !== "smart" && (
              <span className="pipe-sort-pill mono">
                {t("Sort:", "Сорт.:")} {lang === "ru" ? SORT_LABELS[sortKey].ru : SORT_LABELS[sortKey].en}{" "}
                {sortDir === "asc" ? "▲" : "▼"}
              </span>
            )}
            <button type="button" className="btn btn-sm pipe-reset-btn" data-testid="pipeline-reset-filters" onClick={handleReset}>
              {t("Reset", "Сбросить")}
            </button>
          </div>
        )}
      </div>

      {inspectedModel && (
        <PipelineModelPassport
          key={inspectedModel.public_id}
          model={inspectedModel}
          proMode={proMode}
          modelSbHours={modelSbHours}
          sandboxMinTstat={sandboxMinTstat}
          coreMinTstat={coreMinTstat}
          quarantineMaxDd={quarantineMaxDd}
          onClose={() => setSelectedModelId(null)}
        />
      )}

      <div className="table-wrap pipe-model-table-wrap">
        <table className="table pipe-model-table" aria-label={t("Pipeline strategies", "Стратегии конвейера")}>
          <thead>
            <tr>
              {columns.map((col) => (
                <SortableTh key={col.key} col={col} activeSort={sortKey} sortDir={sortDir} onSort={handleSort} />
              ))}
            </tr>
          </thead>

          <tbody>
            {visibleModels.map((m) => {
              const isSelected = inspectedModel?.public_id === m.public_id;
              const liveH = num(m.live_hours) ?? 0;
              const targetH = m.effective_tier === "shadow" ? sbHours : coreHours;
              const pctProgress = targetH > 0 ? Math.min(100, Math.max(0, (100 * liveH) / targetH)) : 0;
              const dd = num(m.live_max_dd_pct);
              const ddCls =
                liveH <= 0 || dd === null || Math.abs(dd) < 0.01
                  ? "muted"
                  : dd <= -0.75 * quarantineMaxDd
                    ? "neg"
                    : dd <= -0.4 * quarantineMaxDd
                      ? "warn"
                      : "";
              const tstat = num(m.live_tstat);
              const tstatCls = tstat === null ? "muted" : tstat >= sandboxMinTstat ? "pos" : tstat <= -1 ? "neg" : "";
              const promotedDate = extractCohortDateUtc(m.promoted_at_utc);
              const signalTip = m.quarantined
                ? t("Quarantined: weight is zero", "В карантине: вес равен нулю")
                : m.active_signal
                  ? t("Active live signal", "Есть активный сигнал")
                  : t("No active signal right now", "Сейчас нет активного сигнала");
              const returnTipParts: string[] = [];
              if (m.forward_1d_return_pct != null) {
                returnTipParts.push(`${t("First day", "Первые сутки")}: ${fmtPct(m.forward_1d_return_pct, 2)}`);
              }
              if (m.live_sharpe != null) returnTipParts.push(`Live Sharpe: ${fx(m.live_sharpe, 2)}`);
              const returnTip =
                returnTipParts.length > 0
                  ? returnTipParts.join(" · ")
                  : t("No extra return telemetry yet.", "Дополнительная статистика пока не накоплена.");
              const statusTip = m.quarantined
                ? m.quarantine_reason
                  ? `${t("Quarantine trigger", "Причина карантина")}: ${(() => {
                      const humanReason = formatQuarantineReason(m.quarantine_reason, lang);
                      return proMode && humanReason !== m.quarantine_reason
                        ? `${humanReason} (${m.quarantine_reason})`
                        : humanReason;
                    })()}`
                  : t("Model is quarantined with zero weight.", "Модель в карантине с нулевым весом.")
                : m.status === "retired"
                  ? t("Retired from the active pool.", "Снята из активного пула.")
                  : m.capacity_excluded
                    ? t("Queued until an active slot opens.", "Ждёт освобождения слота в пуле.")
                    : `${t("Stage", "Этап")}: ${modelStatus(m, lang)}`;

              return (
                <tr
                  key={m.public_id}
                  data-testid={`pipeline-model-row-${m.public_id}`}
                  className={`tr-clickable pipe-model-tr ${isSelected ? "pipe-model-row-selected" : ""}`}
                  aria-selected={isSelected}
                  tabIndex={0}
                  onClick={() => handleModelClick(m.public_id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      handleModelClick(m.public_id);
                    }
                  }}
                >
                  <td className="pipe-model-name-cell">
                    <div className="pipe-model-title-line">
                      <Tip text={signalTip} focusable={false}>
                        <span className={`pipe-model-signal-dot ${m.quarantined ? "dot-red" : m.active_signal ? "dot-green" : "dot-muted"}`} />
                      </Tip>
                      <Tip text={`${m.name} · ${m.public_id}${promotedDate !== "—" ? ` · ${promotedDate}` : ""}`} focusable={false}>
                        <span className="pipe-clean-row-title">{humanizeModelName(m.name)}</span>
                      </Tip>
                      {m.pinned && (
                        <Tip text={t("Curated pinned model protected from routine turnover.", "Закреплённая кураторская модель с приоритетом в пуле.")} focusable={false}>
                          <span className="badge badge-ok mono pipe-pin-badge">{t("Pinned", "Закреплена")}</span>
                        </Tip>
                      )}
                    </div>
                  </td>

                  <td className="pipe-family-cell">
                    <Tip text={`${t("Raw family", "Ключ семейства")}: ${m.direction}`} focusable={false}>
                      <span className="muted">{directionLabel(m.direction, lang)}</span>
                    </Tip>
                  </td>

                  <td className="num mono pipe-proof-cell">
                    {m.status === "retired" || m.capacity_excluded ? (
                      <span className="muted">—</span>
                    ) : m.deferred_reason ? (
                      <Tip text={m.deferred_reason} focusable={false}>
                        <span className="badge badge-warn">{t("Deferred", "Отложено")}</span>
                      </Tip>
                    ) : m.runtime_failed ? (
                      <Tip text={t("Runtime evaluation error", "Ошибка расчёта модели")} focusable={false}>
                        <span className="badge badge-warn">{t("Failed", "Сбой")}</span>
                      </Tip>
                    ) : (
                      <Tip text={t(`${fx(pctProgress, 0, "%")} of target observation window (${fx(targetH, 0, hSuffix)}).`, `${fx(pctProgress, 0, "%")} от целевого окна проверки (${fx(targetH, 0, hSuffix)}).`)} focusable={false}>
                        <div className="pipe-proof-wrap">
                          <span className="muted">{fx(liveH, 0, hSuffix)} / {fx(targetH, 0, hSuffix)}</span>
                          <div className="pipe-mini-bar" aria-hidden="true">
                            <div className="pipe-mini-bar-fill" style={{ width: `${pctProgress}%` }} />
                          </div>
                        </div>
                      </Tip>
                    )}
                  </td>

                  <td className={`num mono pipe-ret-cell ${liveH > 0 ? signCls(m.live_total_return_pct) : "muted"}`}>
                    <Tip text={returnTip} focusable={false}>
                      <span>{liveH > 0 ? fmtPct(m.live_total_return_pct, 2) : "—"}</span>
                    </Tip>
                  </td>

                  <td className={`num mono ${ddCls}`}>{liveH > 0 ? fmtPct(m.live_max_dd_pct, 2) : "—"}</td>

                  <td className={`num mono ${tstatCls}`}>
                    <Tip text={t(`Sandbox ≥${fx(sandboxMinTstat, 1)} · Core ≥${fx(coreMinTstat, 1)}`, `Порог Sandbox ≥${fx(sandboxMinTstat, 1)} · Core ≥${fx(coreMinTstat, 1)}`)} focusable={false}>
                      <span>{tstat !== null ? fx(tstat, 2) : "—"}</span>
                    </Tip>
                  </td>

                  <td className="num mono muted">
                    {m.ensemble_share > 0 ? fmtPct(m.ensemble_share * 100, 1, false) : "0%"}
                  </td>

                  <td className="pipe-oos-cell">
                    <Tip text={stageVerificationTip(m.stage_verified, lang)} focusable={false}>
                      <span className="badge mono pipe-oos-badge">{oosStageShort(m.stage_verified, lang)}</span>
                    </Tip>
                  </td>

                  {proMode && (
                    <td className="num mono muted">
                      <Tip text={`T0 lag1h: ${fx(m.t0_lag1h_sharpe, 2)} · ${t("Novelty", "Новизна")}: ${m.novelty_deg != null ? `${fx(m.novelty_deg, 0)}°` : "—"}`} focusable={false}>
                        <span>{fx(m.oou_stressed_sharpe, 2)}</span>
                      </Tip>
                    </td>
                  )}
                  {proMode && <td className="num mono muted">{m.live_btc_corr != null ? fmtBeta(m.live_btc_corr) : "—"}</td>}
                  {proMode && <td className="num mono muted">{promotedDate}</td>}

                  <td className="num pipe-status-cell">
                    <div className="pipe-clean-end">
                      <Tip text={statusTip} focusable={false}>
                        <span className={`badge ${tierBadgeClass(m)} mono`}>{modelStatus(m, lang)}</span>
                      </Tip>
                      <span className="pipe-row-chevron" aria-hidden="true">{isSelected ? "▴" : "▾"}</span>
                    </div>
                  </td>
                </tr>
              );
            })}

            {visibleModels.length === 0 && (
              <tr>
                <td colSpan={columns.length} className="pipe-empty muted">
                  <div>
                    {models.length === 0
                      ? t("No promoted models in registry yet — awaiting first daily sync.", "В реестре пока нет промоутированных моделей — ожидается первый дневной синк.")
                      : t("No strategies match the selected filter.", "По выбранным фильтрам стратегии не найдены.")}
                  </div>
                  {models.length > 0 && hasResettableState && (
                    <button type="button" className="btn btn-sm" style={{ marginTop: 10 }} onClick={handleReset}>
                      {t("Reset filters", "Сбросить фильтры")}
                    </button>
                  )}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
