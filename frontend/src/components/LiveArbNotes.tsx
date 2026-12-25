import { fmtInt, fmtPct } from "../helpers";
import { useLang } from "../i18n";
import type { GonePair } from "../liveArbSpreads";

/** Instead of an empty scanner table. `total` is set when the API row limit hid pairs the filters might have shown. */
export function NoSpreads({ pending, received, total }: { pending: boolean; received: number; total: number | null }) {
  const { t } = useLang();
  return (
    <div className="muted">
      {pending
        ? t("Searching the pairs of all venues…", "Ищем среди пар всех бирж…")
        : total !== null
          ? t(
              `None among the ${fmtInt(received)} pairs with the highest APR, out of ${fmtInt(total)}. Pick a coin or a venue to search the rest.`,
              `Среди ${fmtInt(received)} пар с самым высоким APR таких нет, а всего пар ${fmtInt(total)}. Укажите монету или биржу, чтобы искать среди остальных.`,
            )
          : t("No cross-exchange pairs match current filters.", "Нет межбиржевых пар под выбранные фильтры.")}
    </div>
  );
}

/** Under the scanner table: how many pairs are on screen, how many are not, and a button to show more. */
export function SpreadsShown({
  shown,
  matching,
  received,
  total,
  onMore,
}: {
  shown: number;
  matching: number;
  received: number;
  total: number | null;
  onMore: () => void;
}) {
  const { t } = useLang();
  return (
    <div className="controls" style={{ marginTop: 10 }} data-testid="spreads-shown">
      <span className="section-sub">
        {t(`Shown ${fmtInt(shown)} of ${fmtInt(matching)} pairs.`, `Показано ${fmtInt(shown)} из ${fmtInt(matching)} пар.`)}
        {total !== null &&
          t(
            ` The table received the ${fmtInt(received)} pairs with the highest APR out of ${fmtInt(total)}: pick a coin or a venue to see the rest.`,
            ` Таблица получила ${fmtInt(received)} пар с самым высоким APR из ${fmtInt(total)}: укажите монету или биржу, чтобы увидеть остальные.`,
          )}
      </span>
      {shown < matching && (
        <button type="button" className="btn btn-sm more-spreads" onClick={onMore}>
          {t("Show more pairs", "Показать ещё пары")}
        </button>
      )}
    </div>
  );
}

/** In the pair modal once the pair left the scan: its figures are the last known ones, not the current market. */
export function PairGoneNotice({ gone, onOpenReversed }: { gone: GonePair; onOpenReversed?: () => void }) {
  const { t } = useLang();
  const at = gone.seenAtUtc ?? "—";
  return (
    <div className="dm-verdict dm-verdict-warn" role="status" data-testid="pair-gone">
      {t(
        `The scanner's latest answer has no such pair: it dropped out, or its spread fell below the rows of the list. The scanner figures here were last seen at ${at} and are out of date.`,
        `В последнем ответе сканера этой пары нет: она пропала, или её спред стал меньше, чем у пар в списке. Числа сканера в окне получены ${at} и устарели.`,
      )}
      {gone.reversed && (
        <>
          {" "}
          {t(
            `The spread changed sign: now ${gone.reversed.direction}, ${fmtPct(gone.reversed.spread_apr_pct, 1)} APR.`,
            `Спред сменил знак: сейчас ${gone.reversed.direction}, ${fmtPct(gone.reversed.spread_apr_pct, 1)} APR.`,
          )}{" "}
          {onOpenReversed && (
            <button type="button" className="btn btn-sm" onClick={onOpenReversed}>
              {t("Open the reversed pair", "Открыть обратную пару")}
            </button>
          )}
        </>
      )}
    </div>
  );
}
