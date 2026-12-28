import { useLang } from "../i18n";
import { routeToPath, type PipelinePage } from "../routes";
import type { WorkspaceId } from "../types";

/** Links between the pages of the pipeline; real links, so a page also opens in a new browser tab. */
export function PipelinePageTabs({
  page,
  pages,
  onNavigate,
}: {
  page: PipelinePage;
  pages: ReadonlyArray<{ id: PipelinePage; label: string; meta: string }>;
  onNavigate?: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { t } = useLang();
  return (
    <nav className="pipe-qnav" data-testid="pipeline-page-tabs" aria-label={t("Pipeline pages", "Страницы конвейера")}>
      {pages.map(({ id, label, meta }) => {
        const sub = id === "pool" ? undefined : id;
        return (
          <a
            key={id}
            href={routeToPath({ workspace: "pipeline", sub })}
            data-testid={`pipeline-page-${id}`}
            aria-current={page === id ? "page" : undefined}
            className={`pipe-qnav-btn ${page === id ? "pipe-qnav-active" : ""}`}
            onClick={(e) => {
              if (!onNavigate || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
              e.preventDefault();
              onNavigate("pipeline", sub);
            }}
          >
            <span className="pipe-qnav-label">{label}</span>
            <span className="pipe-qnav-meta">{meta}</span>
          </a>
        );
      })}
    </nav>
  );
}
