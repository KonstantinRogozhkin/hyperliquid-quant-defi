import { useMemo } from "react";
import policy from "../fundPolicy.json";
import { bookRows, CASH, POOL, share, TIER0, xsWeight, YIELD_STACK, type FundBook } from "../fundWikiModel";
import { fmtUsd } from "../helpers";
import { useLang } from "../i18n";
import { freshRiskWatch } from "../riskWatch";
import { STRATEGY_SUB_PREFIX } from "../routes";
import { getStrategyGuideMeta, humanSleeveName } from "../strategyGuideMeta";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { OverviewPayload, WorkspaceId } from "../types";
import { GlossarySortTh } from "./SortTh";

interface Props {
  data: OverviewPayload | null;
  book: FundBook;
  onNavigate: (workspace: WorkspaceId, sub?: string) => void;
}

/** Where the fund's money is now, next to the rule that bounds each part. */
export function FundCapitalAnatomy({ data, book, onNavigate }: Props) {
  const { lang, t } = useLang();
  const rows = bookRows(book.actual);
  const total = rows.reduce((sum, row) => sum + row.weight, 0) || 1;
  const observed = data?.autopilot?.observed_at_utc;
  const buffer = freshRiskWatch(data)?.next_loss_buffer_usd;
  const overlayCap = policy.limits.portable_alpha_overlay_cap;

  const name = (id: string) =>
    id === CASH ? t("Uninvested cash", "Свободный кэш") : humanSleeveName(id, lang);

  const rule = (id: string) => {
    if (id === YIELD_STACK) return t(`core, ${share(policy.yield_stack_weight)}`, `ядро, ${share(policy.yield_stack_weight)}`);
    if (id === TIER0) return t(`at least ${share(policy.reserve_floor)}`, `не меньше ${share(policy.reserve_floor)}`);
    if (id === POOL) {
      return t(
        `0% until live results earn up to ${share(policy.pool.core_cap)}`,
        `0%, пока живой результат не даст до ${share(policy.pool.core_cap)}`,
      );
    }
    if (id in policy.prior_weights) return t(`up to ${share(policy.max_sleeve_weight)}`, `до ${share(policy.max_sleeve_weight)}`);
    return "—";
  };

  const spec = useMemo<Record<string, ColumnAccessor<(typeof rows)[number]>>>(
    () => ({
      part: { value: (row) => name(row.id), defaultDir: "asc" },
      now: (row) => row.weight,
      target: (row) => book.target[row.id] ?? 0,
      rule: { value: (row) => rule(row.id), defaultDir: "asc" },
    }),
    [book.target, lang], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <section className="fw-section" id="fw-capital" aria-labelledby="fw-capital-heading">
      <h2 id="fw-capital-heading" className="fw-section-title">
        {t("Where the money is", "Где лежат деньги")}
      </h2>
      <p className="fw-section-sub" data-testid="fw-capital-source">
        {book.live
          ? t(`Fund shares at the last decision${observed ? `, ${observed}` : ""}.`, `Доли фонда на последнем решении${observed ? `, ${observed}` : ""}.`)
          : t("No live data yet: starting weights of the policy are shown.", "Живых данных пока нет: показаны стартовые веса политики.")}
      </p>

      <div className="fw-alloc-bar" aria-hidden="true">
        {rows
          .filter((row) => row.weight > 0)
          .map((row) => (
            <div
              key={row.id}
              className={`fw-alloc-seg ${row.weight / total < 0.2 ? "small" : ""}`}
              style={{ flexGrow: row.weight / total, background: row.color }}
            >
              {row.weight / total >= 0.08 ? share(row.weight) : ""}
            </div>
          ))}
      </div>

      <table className="fw-book" data-testid="fw-capital-table">
        <thead>
          <tr>
            <GlossarySortTh label={t("Part of the fund", "Часть фонда")} {...sort.thProps("part")} />
            <GlossarySortTh label={book.live ? t("Now", "Сейчас") : t("Start", "Старт")} {...sort.thProps("now", true)} />
            {book.live && <GlossarySortTh label={t("Target", "Цель")} className="target" {...sort.thProps("target", true)} />}
            <GlossarySortTh label={t("Rule", "Правило")} {...sort.thProps("rule")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((row) => (
            <tr key={row.id} className={row.weight > 0 ? "" : "empty"}>
              <th scope="row">
                <span className="fw-book-part">
                  <span className="fw-swatch" style={{ background: row.color }} />
                  {getStrategyGuideMeta(row.id) ? (
                    <button
                      type="button"
                      className="fw-name"
                      onClick={() => onNavigate("strategies", `${STRATEGY_SUB_PREFIX}${row.id}`)}
                    >
                      {name(row.id)}
                    </button>
                  ) : (
                    name(row.id)
                  )}
                </span>
              </th>
              <td className="num">{share(row.weight)}</td>
              {book.live && <td className="num target muted">{share(book.target[row.id] ?? 0)}</td>}
              <td className="muted">{rule(row.id)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <dl className="fw-kv fw-kv-row">
        <div>
          <dt>{t("All XS baskets and the alpha pool", "Все XS-корзины и пул альф")}</dt>
          <dd>{t(`${share(xsWeight(book.actual))} of ${share(policy.limits.xs_cap)} allowed`, `${share(xsWeight(book.actual))} из ${share(policy.limits.xs_cap)} допустимых`)}</dd>
        </div>
        <div>
          <dt>{t("Loss left before the next protection mode", "Запас до следующего режима защиты")}</dt>
          <dd>{typeof buffer === "number" ? fmtUsd(buffer) : "—"}</dd>
        </div>
        <div>
          <dt>{t("Overlay above the fund's capital", "Оверлей сверх капитала фонда")}</dt>
          <dd>{overlayCap === 0 ? t("off", "выключен") : t(`up to ${share(overlayCap)}`, `до ${share(overlayCap)}`)}</dd>
        </div>
      </dl>
    </section>
  );
}
