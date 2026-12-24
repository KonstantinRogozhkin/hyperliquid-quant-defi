import type { ReactNode } from "react";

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
