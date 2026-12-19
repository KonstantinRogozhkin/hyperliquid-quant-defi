import { useMemo, useState } from "react";
import {
  BLUEPRINT_EDGES,
  BLUEPRINT_LANES,
  BLUEPRINT_NODES,
  BLUEPRINT_VIEWBOX,
  type BlueprintEdge,
  type BlueprintLaneId,
  type BlueprintNode,
  type EdgeKind,
} from "../fundGuideData";
import { fmtUsd, workerLiveness } from "../helpers";
import { useLang } from "../i18n";
import type { OverviewPayload, WorkspaceId } from "../types";

interface Props {
  data: OverviewPayload | null;
  onNavigate: (workspace: WorkspaceId, sub?: string) => void;
}

const EDGE_COLORS: Record<EdgeKind, string> = {
  capital: "#10b981",
  decision: "#38bdf8",
  guard: "#f59e0b",
  evolution: "#a78bfa",
};

const NODE_MAP = new Map<string, BlueprintNode>(BLUEPRINT_NODES.map((n) => [n.id, n]));
const LANE_COLOR_MAP = new Map<BlueprintLaneId, string>(BLUEPRINT_LANES.map((l) => [l.id, l.color]));

function edgePath(edge: BlueprintEdge): string {
  const from = NODE_MAP.get(edge.from);
  const to = NODE_MAP.get(edge.to);
  if (!from || !to) return "";
  const sameRow = Math.abs(from.y - to.y) < 12;
  if (sameRow) {
    if (from.x < to.x) {
      return `M ${from.x + from.w} ${from.y + from.h / 2} L ${to.x} ${to.y + to.h / 2}`;
    }
    return `M ${from.x} ${from.y + from.h / 2} L ${to.x + to.w} ${to.y + to.h / 2}`;
  }
  const goingDown = from.y < to.y;
  const x1 = Math.round(from.x + from.w / 2);
  const y1 = goingDown ? from.y + from.h : from.y;
  const x2 = Math.round(to.x + to.w / 2);
  const y2 = goingDown ? to.y : to.y + to.h;
  const midY = Math.round((y1 + y2) / 2);
  return `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
}

export function FundArchitectureDiagram({ data, onNavigate }: Props) {
  const { lang, t } = useLang();
  const [selectedId, setSelectedId] = useState<string>("v3_policy");
  const [laneFilter, setLaneFilter] = useState<"all" | BlueprintLaneId>("all");

  const pick = (bi: { en: string; ru: string }) => (lang === "ru" ? bi.ru : bi.en);

  const liveChips = useMemo(() => {
    const chips: Record<string, string> = {};
    const apNav = data?.autopilot?.net_equity_usd;
    if (typeof apNav === "number" && apNav > 0) {
      chips.v3_policy = fmtUsd(apNav);
    }
    const mode = data?.autopilot_watch?.budget?.mode;
    if (mode) {
      chips.risk_budget = mode.toUpperCase();
    }
    const cbSev = data?.circuit_breaker?.severity;
    if (cbSev) {
      chips.circuit_breaker = cbSev.toUpperCase();
    }
    const liveness = data?.worker_status ? workerLiveness(data.worker_status, data.generated_at_utc) : null;
    if (liveness) {
      chips.paper_risk_watch = liveness.toUpperCase();
    }
    return chips;
  }, [data]);

  const connectedNodes = useMemo(() => {
    const set = new Set<string>([selectedId]);
    for (const e of BLUEPRINT_EDGES) {
      if (e.from === selectedId || e.to === selectedId) {
        set.add(e.from);
        set.add(e.to);
      }
    }
    return set;
  }, [selectedId]);

  const selectedNode = NODE_MAP.get(selectedId) ?? BLUEPRINT_NODES[0];
  const selectedColor = LANE_COLOR_MAP.get(selectedNode.lane) ?? "#38bdf8";

  const isNodeVisible = (node: BlueprintNode) => {
    if (laneFilter === "all") return true;
    return node.lane === laneFilter;
  };

  return (
    <section className="fw-section" aria-labelledby="fw-arch-heading">
      <div className="fw-section-head">
        <div>
          <h2 id="fw-arch-heading" className="fw-section-title">
            {t("Interactive Decision Architecture", "Интерактивная архитектура решений")}
          </h2>
          <p className="fw-section-sub">
            {t(
              "Click any node to highlight its connections and inspect exact rules, fail-safes, and shortcuts.",
              "Нажмите на любой блок, чтобы подсветить связи и посмотреть точные правила, защиты и переход в раздел.",
            )}
          </p>
        </div>
        <div className="fw-pill-row" role="group" aria-label={t("Filter architecture layer", "Фильтр слоя")}>
          <button
            type="button"
            className={`fw-filter-btn ${laneFilter === "all" ? "active" : ""}`}
            aria-pressed={laneFilter === "all"}
            onClick={() => setLaneFilter("all")}
          >
            {t("All layers", "Все слои")}
          </button>
          {BLUEPRINT_LANES.map((lane) => (
            <button
              key={lane.id}
              type="button"
              className={`fw-filter-btn ${laneFilter === lane.id ? "active" : ""}`}
              aria-pressed={laneFilter === lane.id}
              onClick={() => setLaneFilter(lane.id)}
            >
              {lang === "ru" ? lane.label.ru.split("·")[1]?.trim() ?? lane.label.ru : lane.label.en.split("·")[1]?.trim() ?? lane.label.en}
            </button>
          ))}
        </div>
      </div>

      <div className="fw-blueprint-layout">
        <div>
          <div className="fw-canvas-wrap">
            <svg
              className="fw-svg"
              viewBox={`0 0 ${BLUEPRINT_VIEWBOX.w} ${BLUEPRINT_VIEWBOX.h}`}
              role="img"
              aria-label={t(
                "Four-layer Hyperliquid fund decision diagram",
                "Четырёхуровневая схема принятия решений фонда Hyperliquid",
              )}
            >
              <defs>
                {(["capital", "decision", "guard", "evolution"] as EdgeKind[]).map((kind) => (
                  <marker
                    key={kind}
                    id={`fw-arrow-${kind}`}
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill={EDGE_COLORS[kind]} />
                  </marker>
                ))}
              </defs>

              {BLUEPRINT_LANES.map((lane) => {
                const dimmed = laneFilter !== "all" && laneFilter !== lane.id;
                return (
                  <g key={lane.id} opacity={dimmed ? 0.25 : 1}>
                    <rect
                      x={16}
                      y={lane.y}
                      width={1088}
                      height={lane.h}
                      rx={12}
                      fill="rgba(15, 23, 42, 0.56)"
                      stroke={lane.color}
                      strokeOpacity={0.28}
                      strokeWidth={1}
                    />
                    <text
                      x={34}
                      y={lane.y + 22}
                      fill={lane.color}
                      fontSize="11"
                      fontWeight="700"
                      fontFamily="monospace"
                    >
                      {pick(lane.label)}
                    </text>
                    <text
                      x={1086}
                      y={lane.y + 22}
                      textAnchor="end"
                      fill="#94a3b8"
                      fontSize="11"
                      fontFamily="monospace"
                    >
                      {pick(lane.cadence)}
                    </text>
                  </g>
                );
              })}

              {BLUEPRINT_EDGES.map((edge, idx) => {
                const fromNode = NODE_MAP.get(edge.from);
                const toNode = NODE_MAP.get(edge.to);
                if (!fromNode || !toNode) return null;
                const isConnected = edge.from === selectedId || edge.to === selectedId;
                const inFilter = laneFilter === "all" || (isNodeVisible(fromNode) && isNodeVisible(toNode));
                const d = edgePath(edge);
                return (
                  <path
                    key={`${edge.from}-${edge.to}-${idx}`}
                    d={d}
                    stroke={EDGE_COLORS[edge.kind]}
                    markerEnd={`url(#fw-arrow-${edge.kind})`}
                    className={[
                      "fw-edge-line",
                      isConnected ? "active animated" : "",
                      !isConnected && !inFilter ? "dimmed" : "",
                      !isConnected && selectedId && inFilter ? "dimmed" : "",
                    ]
                      .filter(Boolean)
                      .join(" ")}
                  />
                );
              })}

              {BLUEPRINT_NODES.map((node) => {
                const color = LANE_COLOR_MAP.get(node.lane) ?? "#38bdf8";
                const isSelected = node.id === selectedId;
                const isNeighbor = connectedNodes.has(node.id);
                const inFilter = isNodeVisible(node);
                const dimmed = !inFilter || (!isNeighbor && !isSelected);
                const chip = liveChips[node.id];

                return (
                  <g
                    key={node.id}
                    className={`fw-node ${isSelected ? "selected" : ""} ${dimmed ? "dimmed" : ""}`}
                    role="button"
                    tabIndex={0}
                    aria-pressed={isSelected}
                    aria-label={`${pick(node.title)}: ${pick(node.subtitle)}`}
                    data-testid={`fw-node-${node.id}`}
                    onClick={() => setSelectedId(node.id)}
                    onKeyDown={(ev) => {
                      if (ev.key === "Enter" || ev.key === " ") {
                        ev.preventDefault();
                        setSelectedId(node.id);
                      }
                    }}
                  >
                    <rect
                      className="fw-node-box"
                      x={node.x}
                      y={node.y}
                      width={node.w}
                      height={node.h}
                      rx={10}
                      fill="#111a2e"
                      stroke={isSelected ? color : "#273449"}
                      strokeWidth={isSelected ? 2 : 1}
                    />
                    <rect
                      x={node.x}
                      y={node.y}
                      width={4}
                      height={node.h}
                      rx={2}
                      fill={color}
                      opacity={isSelected ? 1 : 0.72}
                    />
                    <text
                      x={node.x + 14}
                      y={node.y + 20}
                      fill={color}
                      fontSize="10"
                      fontWeight="700"
                      fontFamily="monospace"
                    >
                      {pick(node.badge)}
                    </text>
                    {chip && (
                      <text
                        x={node.x + node.w - 10}
                        y={node.y + 20}
                        textAnchor="end"
                        fill="#e2e8f0"
                        fontSize="10"
                        fontWeight="700"
                        fontFamily="monospace"
                      >
                        {chip}
                      </text>
                    )}
                    <text x={node.x + 14} y={node.y + 42} fill="#e2e8f0" fontSize="13" fontWeight="700">
                      {pick(node.title)}
                    </text>
                    <text x={node.x + 14} y={node.y + 62} fill="#94a3b8" fontSize="11">
                      {pick(node.subtitle)}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
          <div className="fw-legend">
            <span className="fw-legend-item">
              <span className="fw-legend-dot" style={{ background: EDGE_COLORS.capital }} />
              {t("Capital flow", "Поток капитала")}
            </span>
            <span className="fw-legend-item">
              <span className="fw-legend-dot" style={{ background: EDGE_COLORS.decision }} />
              {t("Decision step", "Шаг решения")}
            </span>
            <span className="fw-legend-item">
              <span className="fw-legend-dot" style={{ background: EDGE_COLORS.guard }} />
              {t("Risk guard / wake", "Защита / сигнал")}
            </span>
            <span className="fw-legend-item">
              <span className="fw-legend-dot" style={{ background: EDGE_COLORS.evolution }} />
              {t("Shadow evaluation", "Теневой отбор")}
            </span>
          </div>
        </div>

        <aside className="fw-inspector" aria-live="polite" data-testid="fw-node-inspector">
          <span className="fw-inspector-badge" style={{ color: selectedColor, borderColor: selectedColor }}>
            {pick(selectedNode.badge)}
          </span>
          <div>
            <h3>{pick(selectedNode.title)}</h3>
            <p className="fw-inspector-sub">{pick(selectedNode.subtitle)}</p>
          </div>
          <p className="fw-inspector-summary">{pick(selectedNode.summary)}</p>
          <div className="fw-rule-list">
            {selectedNode.rules.map((rule, idx) => (
              <div key={idx} className="fw-rule-row">
                <span className="fw-rule-label">{pick(rule.label)}</span>
                <span className="fw-rule-val">{pick(rule.value)}</span>
              </div>
            ))}
          </div>
          <div className="fw-inspector-fallback">
            <strong>{t("Fail-safe: ", "Защита при сбое: ")}</strong>
            {pick(selectedNode.fallback)}
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onNavigate(selectedNode.deepLink.workspace, selectedNode.deepLink.sub)}
          >
            {pick(selectedNode.deepLink.label)} →
          </button>
        </aside>
      </div>
    </section>
  );
}
