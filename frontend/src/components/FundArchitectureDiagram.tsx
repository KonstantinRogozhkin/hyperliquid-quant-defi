import { useState, type CSSProperties } from "react";
import {
  BLUEPRINT_EDGES,
  BLUEPRINT_LANES,
  BLUEPRINT_NODES,
  type BiText,
  type BlueprintNode,
} from "../fundGuideData";
import { onlyTestnetHalted } from "../fundBreaker";
import { liveScenario } from "../fundWikiModel";
import { fmtUsd, workerLiveness } from "../helpers";
import { useLang } from "../i18n";
import { freshRiskWatch } from "../riskWatch";
import type { OverviewPayload, WorkspaceId } from "../types";

interface Props {
  data: OverviewPayload | null;
  onNavigate: (workspace: WorkspaceId, sub?: string) => void;
}

type Chip = { text: BiText; tone: "ok" | "warn" | "danger" };

const NODE_MAP = new Map<string, BlueprintNode>(BLUEPRINT_NODES.map((n) => [n.id, n]));

function liveChips(data: OverviewPayload | null): Record<string, Chip> {
  const chips: Record<string, Chip> = {};
  const nav = data?.autopilot?.net_equity_usd;
  if (typeof nav === "number" && nav > 0) {
    chips.primary_policy = { text: { en: fmtUsd(nav), ru: fmtUsd(nav) }, tone: "ok" };
  }
  const watch = freshRiskWatch(data);
  const mode = watch?.budget?.mode;
  if (mode === "normal") chips.risk_budget = { text: { en: "normal", ru: "обычный" }, tone: "ok" };
  if (mode === "freeze") chips.risk_budget = { text: { en: "freeze", ru: "заморозка" }, tone: "warn" };
  if (mode === "defensive") chips.risk_budget = { text: { en: "defensive", ru: "защитный" }, tone: "danger" };
  if (data?.circuit_breaker) {
    chips.circuit_breaker =
      liveScenario(data) === "circuit_breaker"
        ? { text: { en: "tripped", ru: "сработал" }, tone: "danger" }
        : onlyTestnetHalted(data)
          ? { text: { en: "Testnet only", ru: "только Testnet" }, tone: "warn" }
          : { text: { en: "not tripped", ru: "не сработал" }, tone: "ok" };
  }
  const reserve = watch?.reserve_guard;
  if (reserve) {
    chips.reserve_peg_watch = reserve.blocked
      ? { text: { en: "blocked", ru: "заблокирован" }, tone: "danger" }
      : { text: { en: "healthy", ru: "в норме" }, tone: "ok" };
  }
  if (data?.worker_status) {
    const live = workerLiveness(data.worker_status.heartbeat_utc ?? null, data.generated_at_utc);
    if (live === "online") chips.paper_risk_watch = { text: { en: "running", ru: "работает" }, tone: "ok" };
    if (live === "stale") chips.paper_risk_watch = { text: { en: "no signal", ru: "нет сигнала" }, tone: "danger" };
  }
  return chips;
}

/** Four rows of blocks; the details of the chosen block open right under its row, at any screen width. */
export function FundArchitectureDiagram({ data, onNavigate }: Props) {
  const { lang, t } = useLang();
  const [selectedId, setSelectedId] = useState("primary_policy");
  const pick = (bi: BiText) => (lang === "ru" ? bi.ru : bi.en);

  const chips = liveChips(data);
  const selected = NODE_MAP.get(selectedId) ?? BLUEPRINT_NODES[0];
  const inputs = BLUEPRINT_EDGES.filter((e) => e.to === selected.id);
  const outputs = BLUEPRINT_EDGES.filter((e) => e.from === selected.id);
  const related = new Set([...inputs.map((e) => e.from), ...outputs.map((e) => e.to)]);

  const links = (title: string, items: Array<{ id: string; label: BiText }>) =>
    items.length > 0 && (
      <div className="fw-links">
        <span className="fw-links-title">{title}</span>
        {items.map((item) => (
          <button key={item.id} type="button" className="fw-link" onClick={() => setSelectedId(item.id)}>
            <strong>{pick(NODE_MAP.get(item.id)!.title)}</strong>
            <span>{pick(item.label)}</span>
          </button>
        ))}
      </div>
    );

  return (
    <section className="fw-section" id="fw-decisions" aria-labelledby="fw-arch-heading">
      <h2 id="fw-arch-heading" className="fw-section-title">
        {t("How a decision is made", "Как принимается решение")}
      </h2>
      <p className="fw-section-sub">
        {t(
          "Click a block to see its rules. Blocks it exchanges data with are outlined.",
          "Нажмите на блок, чтобы увидеть его правила. Обведены блоки, с которыми он обменивается данными.",
        )}
      </p>

      {BLUEPRINT_LANES.map((lane) => (
        <div key={lane.id} className={`fw-lane fw-lane-${lane.id}`} style={{ "--lane": lane.color } as CSSProperties}>
          <div className="fw-lane-head">
            <h3>{pick(lane.label)}</h3>
            <span>{pick(lane.cadence)}</span>
          </div>
          <div className="fw-nodes">
            {BLUEPRINT_NODES.filter((n) => n.lane === lane.id).map((node) => {
              const chip = chips[node.id];
              const isSelected = node.id === selected.id;
              return (
                <button
                  key={node.id}
                  type="button"
                  className={`fw-node ${isSelected ? "selected" : ""} ${related.has(node.id) ? "related" : ""}`}
                  aria-pressed={isSelected}
                  data-testid={`fw-node-${node.id}`}
                  onClick={() => setSelectedId(node.id)}
                >
                  <span className="fw-node-title">{pick(node.title)}</span>
                  <span className="fw-node-sub">{pick(node.subtitle)}</span>
                  {chip && <span className={`fw-node-chip ${chip.tone}`}>{pick(chip.text)}</span>}
                </button>
              );
            })}
          </div>

          {selected.lane === lane.id && (
            <div className="fw-inspector" aria-live="polite" data-testid="fw-node-inspector">
              <div className="fw-inspector-text">
                <h4>{pick(selected.title)}</h4>
                <p>{pick(selected.summary)}</p>
                <p className="fw-inspector-fallback">{pick(selected.fallback)}</p>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onNavigate(selected.deepLink.workspace, selected.deepLink.sub)}
                >
                  {pick(selected.deepLink.label)} →
                </button>
              </div>
              <dl className="fw-kv">
                {selected.rules.map((rule) => (
                  <div key={rule.label.en}>
                    <dt>{pick(rule.label)}</dt>
                    <dd>{pick(rule.value)}</dd>
                  </div>
                ))}
              </dl>
              <div className="fw-inspector-links">
                {links(t("Receives from", "Получает от"), inputs.map((e) => ({ id: e.from, label: e.label })))}
                {links(t("Passes to", "Передаёт в"), outputs.map((e) => ({ id: e.to, label: e.label })))}
              </div>
            </div>
          )}
        </div>
      ))}
    </section>
  );
}
