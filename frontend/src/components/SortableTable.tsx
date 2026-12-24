import { useMemo, type ReactNode } from "react";
import type { GlossaryKey } from "../glossary";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor, type SortDir, type SortValue } from "../tableSort";
import { GlossarySortTh } from "./SortTh";

export interface SortableColumn<T> {
  key: string;
  k?: GlossaryKey;
  label?: ReactNode;
  tip?: string;
  num?: boolean;
  value: (row: T) => SortValue;
  defaultDir?: SortDir;
  tie?: (row: T) => SortValue;
}

/**
 * Reusable sortable data table wrapper backed by `useColumnSort` + `GlossarySortTh`.
 * Keeps exact caller `<tbody>` markup, click handlers, badges, and empty rows intact.
 */
export function SortableTable<T>({
  rows,
  columns,
  trailingTh = false,
  className,
  style,
  children,
}: {
  rows: readonly T[];
  columns: readonly SortableColumn<T>[];
  trailingTh?: boolean;
  className?: string;
  style?: React.CSSProperties;
  children: (sorted: T[]) => ReactNode;
}) {
  const { lang } = useLang();
  const spec = useMemo(() => {
    const out: Record<string, ColumnAccessor<T>> = {};
    for (const c of columns) {
      out[c.key] = { value: c.value, defaultDir: c.defaultDir ?? (c.num ? "desc" : "asc"), tie: c.tie };
    }
    return out;
  }, [columns]);
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap" style={style}>
      <table className={className}>
        <thead>
          <tr>
            {columns.map((c) => (
              <GlossarySortTh
                key={c.key}
                k={c.k}
                label={c.label}
                tip={c.tip}
                {...sort.thProps(c.key, Boolean(c.num))}
              />
            ))}
            {trailingTh && <th aria-hidden="true" />}
          </tr>
        </thead>
        <tbody>{children(sort.sorted)}</tbody>
      </table>
    </div>
  );
}
