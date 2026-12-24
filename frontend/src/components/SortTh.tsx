import type { CSSProperties, ReactNode } from "react";
import type { GlossaryKey } from "../glossary";
import { useLang } from "../i18n";
import { Tip } from "./Tooltip";

/** Sortable column header that also works from the keyboard. */
export function SortTh({
  active,
  dir,
  onSort,
  num = true,
  title,
  children,
}: {
  active: boolean;
  dir: "asc" | "desc";
  onSort: () => void;
  num?: boolean;
  title?: string;
  children: ReactNode;
}) {
  return (
    <th
      className={num ? "num sortable-th" : "sortable-th"}
      aria-sort={active ? (dir === "asc" ? "ascending" : "descending") : "none"}
      title={title}
      onClick={onSort}
    >
      <button
        type="button"
        className={`sc-sort-btn ${num ? "sc-sort-btn-num" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          onSort();
        }}
      >
        <span>{children}</span>
        {active && <span className="sort-arrow">{dir === "asc" ? " ▲" : " ▼"}</span>}
      </button>
    </th>
  );
}

/** Sortable table header wired to glossary labels/tooltips with accessible `aria-sort`. */
export function GlossarySortTh({
  k,
  label,
  tip,
  active,
  dir,
  onSort,
  num = false,
  title,
  className,
  style,
}: {
  k?: GlossaryKey;
  label?: ReactNode;
  tip?: string;
  active: boolean;
  dir: "asc" | "desc";
  onSort: () => void;
  num?: boolean;
  title?: string;
  className?: string;
  style?: CSSProperties;
}) {
  const { g } = useLang();
  const entry = k ? g(k) : null;
  return (
    <th
      scope="col"
      aria-sort={active ? (dir === "asc" ? "ascending" : "descending") : "none"}
      className={`${num ? "num " : ""}sortable-th${active ? " is-sorted" : ""}${className ? ` ${className}` : ""}`}
      title={title}
      style={style}
      onClick={onSort}
    >
      <button
        type="button"
        className={`sc-sort-btn${num ? " sc-sort-btn-num" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          onSort();
        }}
      >
        <Tip text={tip ?? entry?.tip ?? ""} className="th-tip" focusable={false}>
          {label ?? entry?.label}
        </Tip>
        <span className={`sort-arrow ${active ? "sc-sort-active" : "sc-sort-idle"}`} aria-hidden="true">
          {active ? (dir === "asc" ? "▲" : "▼") : "⇅"}
        </span>
      </button>
    </th>
  );
}
