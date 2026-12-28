import { useEffect, useId, useRef, type ReactNode } from "react";
import { useLang } from "../i18n";
import { InfoTip } from "./Tooltip";

/** Dialog shell in the style of the strategy card: title, badges, close button, then the body. */
export function DetailModal({
  title,
  badges,
  tagline,
  testId,
  onClose,
  children,
}: {
  title: string;
  badges?: ReactNode;
  tagline?: ReactNode;
  testId: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useLang();
  const titleId = useId();
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // The table row that opened the dialog gets the focus back.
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
        className="card dm-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        data-testid={testId}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="dm-head">
          <div style={{ minWidth: 0 }}>
            <div className="dm-title">
              <h2 id={titleId} className="sd-title">{title}</h2>
            </div>
            {badges && <div className="dm-legs-row">{badges}</div>}
            {tagline && <p className="sd-tagline">{tagline}</p>}
          </div>
          <div className="dm-head-actions">
            <button ref={closeRef} type="button" className="btn btn-sm" onClick={onClose} aria-label={t("Close", "Закрыть")}>
              ✕
            </button>
          </div>
        </div>
        {children}
      </div>
    </div>
  );
}

/** One headline number of the dialog. */
export function DetailKpi({
  label,
  tip,
  value,
  cls = "",
  sub,
  progressPct,
  testId,
}: {
  label: string;
  tip: string;
  value: ReactNode;
  cls?: string;
  sub?: ReactNode;
  /** 0–100: draws a thin bar under the number. */
  progressPct?: number;
  testId?: string;
}) {
  return (
    <div className="dm-kpi" data-testid={testId}>
      <div className="dm-kpi-label">
        {label}
        <InfoTip text={tip} />
      </div>
      <div className={`dm-kpi-value ${cls}`}>{value}</div>
      {sub != null && <div className="dm-kpi-sub">{sub}</div>}
      {progressPct != null && (
        <span className="dm-progress" aria-hidden="true">
          <span style={{ width: `${Math.min(100, Math.max(0, progressPct))}%`, background: "var(--cyan)" }} />
        </span>
      )}
    </div>
  );
}

/** Titled list of name–value rows. */
export function DetailFacts({ title, rows }: { title: string; rows: ReadonlyArray<readonly [string, ReactNode]> }) {
  return (
    <div>
      <div className="dm-section-title">{title}</div>
      <div className="sd-facts">
        {rows.map(([name, value]) => (
          <div key={name}>
            <span className="muted">{name}</span>
            <strong className="pipe-fact-value">{value}</strong>
          </div>
        ))}
      </div>
    </div>
  );
}
