import { fmtInt } from "../helpers";
import { useLang } from "../i18n";

export type PipelineViewTab = "all" | "super_alpha_2" | "oos_pool" | "pap_pool" | "how_it_works";

interface PipelineQuickNavProps {
  activeView: PipelineViewTab;
  onChangeView: (view: PipelineViewTab) => void;
  sa2Count: number;
  sa2Tracking: number;
  oosCount: number;
  oosTracking: number;
  papActive: number;
  papTotal: number;
  papStageLabel: string;
}

export function PipelineQuickNav({
  activeView,
  onChangeView,
  sa2Count,
  sa2Tracking,
  oosCount,
  oosTracking,
  papActive,
  papTotal,
  papStageLabel,
}: PipelineQuickNavProps) {
  const { t } = useLang();

  const tabs: Array<{
    id: PipelineViewTab;
    label: string;
    meta: string;
    accent?: "sa2" | "oos" | "pap";
  }> = [
    {
      id: "all",
      label: t("Overview (All)", "Обзор (Все)"),
      meta: t("All sections", "Все блоки"),
    },
    {
      id: "super_alpha_2",
      label: `★ Super-Alpha 2.0 (${fmtInt(sa2Count)})`,
      meta: t(`${fmtInt(sa2Tracking)}/${fmtInt(sa2Count)} tracking · 0% cap`, `${fmtInt(sa2Tracking)}/${fmtInt(sa2Count)} в трек. · 0% кап.`),
      accent: "sa2",
    },
    {
      id: "oos_pool",
      label: t(`OOS Pool (${fmtInt(oosCount)})`, `OOS-пул (${fmtInt(oosCount)})`),
      meta: t(`${fmtInt(oosTracking)} tracking · outside PAP`, `${fmtInt(oosTracking)} в трек. · вне PAP`),
      accent: "oos",
    },
    {
      id: "pap_pool",
      label: t(`PAP Registry (${fmtInt(papActive)}/${fmtInt(papTotal)})`, `Реестр PAP (${fmtInt(papActive)}/${fmtInt(papTotal)})`),
      meta: papStageLabel,
      accent: "pap",
    },
    {
      id: "how_it_works",
      label: t("Steps 1–7", "Схема 1–7"),
      meta: t("Lifecycle rules", "Правила этапов"),
    },
  ];

  return (
    <nav
      className="pipe-qnav"
      data-testid="pipeline-quick-nav"
      aria-label={t("Pipeline sections", "Разделы конвейера")}
    >
      <div className="pipe-qnav-track" role="tablist">
        {tabs.map((tab) => {
          const isActive = activeView === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              data-testid={`pipeline-nav-${tab.id}`}
              className={[
                "pipe-qnav-btn",
                tab.accent ? `pipe-qnav-${tab.accent}` : "",
                isActive ? "pipe-qnav-active" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onClick={() => onChangeView(tab.id)}
            >
              <span className="pipe-qnav-label">{tab.label}</span>
              <span className="pipe-qnav-meta">{tab.meta}</span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}
