import { useMemo, useState } from "react";

export type SortDir = "asc" | "desc";
export type TableSortState<K extends string> = { key: K; dir: SortDir } | null;
export type SortValue = number | string | boolean | null | undefined;

export type ColumnAccessor<T> =
  | ((row: T) => SortValue)
  | {
      value: (row: T) => SortValue;
      defaultDir?: SortDir;
      tie?: (row: T) => SortValue;
    };

function normalizeSortValue(v: SortValue): number | string | boolean | null {
  if (v === null || v === undefined) return null;
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "boolean") return v;
  const trimmed = v.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function getValue<T>(accessor: ColumnAccessor<T>, row: T): SortValue {
  return typeof accessor === "function" ? accessor(row) : accessor.value(row);
}

function getDefaultDir<T>(accessor: ColumnAccessor<T>): SortDir | undefined {
  return typeof accessor === "function" ? undefined : accessor.defaultDir;
}

function getTie<T>(accessor: ColumnAccessor<T>): ((row: T) => SortValue) | undefined {
  return typeof accessor === "function" ? undefined : accessor.tie;
}

/**
 * Compares two sortable values with null/undefined/NaN/empty strings ALWAYS sorted to the bottom
 * regardless of direction (`asc` or `desc`).
 */
export function compareSortValues(
  a: SortValue,
  b: SortValue,
  dir: SortDir,
  locale = "en",
): number {
  const na = normalizeSortValue(a);
  const nb = normalizeSortValue(b);
  if (na === null && nb === null) return 0;
  if (na === null) return 1;
  if (nb === null) return -1;

  const mult = dir === "asc" ? 1 : -1;

  if (typeof na === "number" && typeof nb === "number") {
    if (na === nb) return 0;
    return mult * (na - nb);
  }
  if (typeof na === "boolean" && typeof nb === "boolean") {
    if (na === nb) return 0;
    return mult * ((na ? 0 : 1) - (nb ? 0 : 1));
  }
  const cmp = String(na).localeCompare(String(nb), locale, {
    sensitivity: "base",
    numeric: true,
  });
  return cmp === 0 ? 0 : mult * cmp;
}

export function sortRowsBySpec<T, K extends string>(
  rows: readonly T[],
  sort: TableSortState<K>,
  spec: Record<K, ColumnAccessor<T>>,
  locale = "en",
): T[] {
  if (!sort) return [...rows];
  const accessor = spec[sort.key];
  if (!accessor) return [...rows];
  const tie = getTie(accessor);
  return rows
    .map((row, idx) => ({ row, idx }))
    .sort((a, b) => {
      const primary = compareSortValues(getValue(accessor, a.row), getValue(accessor, b.row), sort.dir, locale);
      if (primary !== 0) return primary;
      if (tie) {
        const secondary = compareSortValues(tie(a.row), tie(b.row), sort.dir, locale);
        if (secondary !== 0) return secondary;
      }
      return a.idx - b.idx;
    })
    .map(({ row }) => row);
}

export function useColumnSort<T, K extends string>(
  rows: readonly T[],
  spec: Record<K, ColumnAccessor<T>>,
  opts?: { lang?: "en" | "ru"; initial?: TableSortState<K> },
) {
  const [sort, setSort] = useState<TableSortState<K>>(opts?.initial ?? null);
  const locale = opts?.lang === "ru" ? "ru" : "en";

  const onSort = (key: K, fallbackDir?: SortDir) => {
    const def = getDefaultDir(spec[key]) ?? fallbackDir ?? "desc";
    setSort((prev) => {
      if (prev?.key === key) {
        return { key, dir: prev.dir === "asc" ? "desc" : "asc" };
      }
      return { key, dir: def };
    });
  };

  const thProps = (key: K, num = false) => {
    const def = getDefaultDir(spec[key]) ?? (num ? "desc" : "asc");
    const active = sort?.key === key;
    return {
      active,
      dir: active && sort ? sort.dir : def,
      num,
      onSort: () => onSort(key, num ? "desc" : "asc"),
    };
  };

  const sorted = useMemo(
    () => sortRowsBySpec(rows, sort, spec, locale),
    [rows, sort, spec, locale],
  );

  return { sorted, sort, setSort, onSort, thProps };
}
