import { useEffect, useRef } from "react";
import { useLang } from "../i18n";
import { PORTFOLIO_SUB_PREFIX, routeToPath } from "../routes";
import { PortfolioPage } from "./PortfolioPage";

/** A fund portfolio (`autopilot` or `pf_<id>`) in a dialog: the same content as its own page. */
export function PortfolioDetailModal({
  portfolioId,
  covered = false,
  onClose,
  onOpenPage,
  onOpenStrategy,
}: {
  portfolioId: string;
  /** Another dialog (a sleeve's strategy card) is open on top: Escape belongs to it. */
  covered?: boolean;
  onClose: () => void;
  onOpenPage: () => void;
  onOpenStrategy: (id: string) => void;
}) {
  const { t } = useLang();
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (covered) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [covered, onClose]);

  useEffect(() => {
    const opener = document.activeElement;
    closeRef.current?.focus();
    return () => {
      if (opener instanceof HTMLElement) opener.focus();
    };
  }, []);

  return (
    <div className="dm-overlay" onClick={onClose}>
      <div
        className="card dm-card sd-card pf-modal"
        role="dialog"
        aria-modal="true"
        aria-label={t("Portfolio details", "Подробности портфеля")}
        data-testid="portfolio-detail-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="pf-modal-bar">
          <a
            className="btn btn-sm"
            href={routeToPath({ workspace: "portfolios", sub: `${PORTFOLIO_SUB_PREFIX}${portfolioId}` })}
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
              e.preventDefault();
              onOpenPage();
            }}
          >
            {t("Open full page →", "Открыть страницу →")}
          </a>
          <button ref={closeRef} type="button" className="btn btn-sm" onClick={onClose} aria-label={t("Close", "Закрыть")}>
            ✕
          </button>
        </div>
        <PortfolioPage portfolioId={portfolioId} onOpenStrategy={onOpenStrategy} />
      </div>
    </div>
  );
}
