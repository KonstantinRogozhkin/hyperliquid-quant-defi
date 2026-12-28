import { useMemo } from "react";
import { fmtInt, fx, num } from "../helpers";
import { useLang } from "../i18n";
import { buildPoolStats } from "../pipelineCounts";
import type { PipelinePage } from "../routes";
import type { OverviewPayload, WorkspaceId } from "../types";
import { PipelineForwardPaperCard } from "./PipelineForwardPaperCard";
import { PipelinePageTabs } from "./PipelinePageTabs";
import { PipelinePoolPage } from "./PipelinePoolPage";

/** Strategy pipeline on two pages: the model pool and the out-of-sample tracker, one table on each. */
export function StrategyPipelineWorkspace({
  data,
  proMode,
  page = "pool",
  onNavigate,
}: {
  data: OverviewPayload | null;
  proMode: boolean;
  page?: PipelinePage;
  onNavigate?: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { t } = useLang();
  const pool = data?.promoted_alpha_pool_summary ?? null;
  const forward = data?.forward_paper_summary ?? null;
  const counts = useMemo(() => buildPoolStats(pool), [pool]);

  const stage = pool?.graduation?.stage;
  const stageLabel = stage === "core" ? "Core" : stage === "sandbox" ? "Sandbox" : "Shadow";
  const capPct = num(pool?.graduation?.cap_weight_pct) ?? 0;
  const active = counts.shadow + counts.sandbox + counts.core;
  const candidates = forward?.candidates ?? [];
  const tracking = candidates.filter((c) => c.status === "tracking" || c.status === "gate_ready").length;

  return (
    <div className="stack pipe-page pipe-page-clean" data-testid="strategy-pipeline-workspace">
      <PipelinePageTabs
        page={page}
        onNavigate={onNavigate}
        pages={[
          {
            id: "pool",
            label: t("Model pool", "Пул моделей"),
            meta: t(
              `${fmtInt(active)} of ${fmtInt(counts.total)} at work · ${stageLabel} (${capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"})`,
              `В работе ${fmtInt(active)} из ${fmtInt(counts.total)} · ${stageLabel} (${capPct > 0 ? `≤${fx(capPct, 0, "%")}` : "0%"})`,
            ),
          },
          {
            id: "oos",
            label: t("OOS tracker", "OOS-трекер"),
            meta: t(
              `${fmtInt(candidates.length)} strategies · ${fmtInt(tracking)} tracking · outside the pool`,
              `Стратегий ${fmtInt(candidates.length)} · в трекинге ${fmtInt(tracking)} · вне пула`,
            ),
          },
        ]}
      />
      {page === "oos" ? (
        <PipelineForwardPaperCard summary={forward} uwFeedSummary={data?.uw_feed_summary ?? null} />
      ) : (
        <PipelinePoolPage
          pool={pool}
          poolSleeve={data?.promoted_alpha_pool_paper ?? null}
          fund={data?.payback?.strategies?.find((row) => row.strategy_id === "autopilot")}
          counts={counts}
          proMode={proMode}
          onNavigate={onNavigate}
        />
      )}
    </div>
  );
}
