import type { Lang } from "./i18n";

/**
 * Plain-language decoder for the spot+perp scanner's machine reject codes
 * (`half_life_ratio<2.5`, `l2_slip>4.0bps`, `spot_vol<$200k`, …) emitted by `hl_spot_perp_arb.py`.
 */
export interface DecodedReason {
  code: string;
  label: string;
  tip: string;
}

interface Rule {
  re: RegExp;
  en: (v: string) => [string, string];
  ru: (v: string) => [string, string];
}

const RULES: Rule[] = [
  {
    re: /^half_life_ratio<([\d.]+)$/,
    en: (v) => [
      `Signal too short (<${v}× payback)`,
      `Funding stays favourable on average for less than ${v}× the time needed to earn back the fees. The rate is likely to flip before the trade pays for itself.`,
    ],
    ru: (v) => [
      `Сигнал короче окупаемости (<${v}×)`,
      `Выгодный фандинг в среднем держится меньше, чем ${v}× времени, нужного чтобы отбить комиссии. Ставка скорее развернётся раньше, чем сделка окупится.`,
    ],
  },
  {
    re: /^half_life_missing$/,
    en: () => ["No funding half-life yet", "Not enough funding history to estimate how long the rate lasts, so the scanner waits."],
    ru: () => ["Нет оценки устойчивости", "Мало истории фандинга, чтобы оценить, сколько продержится ставка, — сканер ждёт."],
  },
  {
    re: /^apr<([\d.]+)%$/,
    en: (v) => [`APR below ${v}%`, `Annualised funding is below the ${v}% entry threshold — not worth the fees and risk.`],
    ru: (v) => [`APR ниже ${v}%`, `Годовой фандинг ниже порога входа ${v}% — не окупает комиссии и риск.`],
  },
  {
    re: /^l2_slip>([\d.]+)bps$/,
    en: (v) => [`Slippage on both legs > ${v} bps`, `Filling the clip through the spot and perp order books costs more than ${v} bps in total and eats the income.`],
    ru: (v) => [`Проскальзывание двух ног > ${v} б.п.`, `Заход клипом по стаканам спота и перпа обойдётся суммарно дороже ${v} б.п. и съест доход.`],
  },
  {
    re: /^alo_cost>([\d.]+)bps$/,
    en: (v) => [`Maker entry cost > ${v} bps`, `Even with passive maker orders, getting into both legs would cost more than ${v} bps.`],
    ru: (v) => [`Вход лимитками > ${v} б.п.`, `Даже пассивными лимитными заявками вход в обе ноги обойдётся дороже ${v} б.п.`],
  },
  {
    re: /^live_borrow_blocked:(.+)$/,
    en: (v) => ["Borrow unavailable", `Reverse carry has to borrow the coin, and the lending market does not allow it now (${v}).`],
    ru: (v) => ["Заём недоступен", `Для обратного кэрри монету нужно занять, а рынок займов сейчас этого не позволяет (${v}).`],
  },
  {
    re: /^unverified_live_borrow:(.+)$/,
    en: (v) => ["Borrow rate not confirmed", `There is no fresh confirmed borrow rate for the coin, so the income of reverse carry cannot be trusted (${v}).`],
    ru: (v) => ["Ставка займа не подтверждена", `Нет свежей подтверждённой ставки займа монеты, поэтому доход обратного кэрри посчитать нельзя (${v}).`],
  },
  {
    re: /^spot_l2_rt_slip>([\d.]+)bps$/,
    en: (v) => [`Spot round trip > ${v} bps`, `Buying and later selling the spot leg through the book costs more than ${v} bps in total.`],
    ru: (v) => [`Спот туда-обратно > ${v} б.п.`, `Купить и потом продать спотовую ногу по стакану обойдётся дороже ${v} б.п. суммарно.`],
  },
  {
    re: /^neg_basis<(-?[\d.]+)bps$/,
    en: (v) => [`Adverse basis < ${v} bps`, `The executable perp-minus-spot gap is below ${v} bps: we would lose on the price difference right at entry.`],
    ru: (v) => [`Невыгодный базис < ${v} б.п.`, `Исполнимая разница «перп минус спот» ниже ${v} б.п.: потеряем на разнице цен сразу при входе.`],
  },
  {
    re: /^book_mark_div>([\d.]+)bps$/,
    en: (v) => [`Book vs mark > ${v} bps`, `The order book trades more than ${v} bps away from the mark price — quotes are unreliable.`],
    ru: (v) => [`Стакан далеко от марки > ${v} б.п.`, `Цены в стакане отличаются от марк-цены больше чем на ${v} б.п. — котировкам нельзя доверять.`],
  },
  {
    re: /^payback>([\d.]+)h$/,
    en: (v) => [`Payback > ${v}h`, `At the current rate it would take more than ${v} hours just to earn back the entry and exit fees.`],
    ru: (v) => [`Окупаемость > ${v} ч`, `При текущей ставке понадобится больше ${v} часов, только чтобы отбить комиссии входа и выхода.`],
  },
  {
    re: /^thin_l2_book$/,
    en: () => ["Thin order book", "Not enough resting liquidity to fill the clip on one of the legs."],
    ru: () => ["Тонкий стакан", "На одной из ног не хватает заявок, чтобы исполнить клип."],
  },
  {
    re: /^spot_vol<\$([\d.]+)k$/,
    en: (v) => [`Spot volume < $${v}k`, `24h spot volume is under $${v}k — too illiquid to enter and exit safely.`],
    ru: (v) => [`Объём спота < $${v} тыс.`, `Суточный объём спота меньше $${v} тыс. — слишком неликвидно, чтобы спокойно войти и выйти.`],
  },
  {
    re: /^perp_vol<\$([\d.]+)M$/,
    en: (v) => [`Perp volume < $${v}M`, `24h perp volume is under $${v}M — the hedge leg is too illiquid.`],
    ru: (v) => [`Объём перпа < $${v} млн`, `Суточный объём перпа меньше $${v} млн — хеджирующая нога слишком неликвидна.`],
  },
  {
    re: /^onlyIsolated$/,
    en: () => ["Isolated margin only", "The perp only supports isolated margin, which locks extra collateral per position."],
    ru: () => ["Только изолированная маржа", "Перп поддерживает лишь изолированную маржу — на каждую позицию блокируется отдельный залог."],
  },
  {
    re: /^proxy_disabled$/,
    en: () => ["Proxy hedge disabled", "The spot token differs from the perp (a proxy hedge) and proxy hedges are switched off."],
    ru: () => ["Прокси-хедж выключен", "Спотовый токен не совпадает с перпом (прокси-хедж), а такие хеджи отключены."],
  },
  {
    re: /^proxy_basis>([\d.]+)bps$/,
    en: (v) => [`Proxy basis > ${v} bps`, `The proxy spot token trades more than ${v} bps away from the perp, so the hedge is imprecise.`],
    ru: (v) => [`Базис прокси > ${v} б.п.`, `Прокси-токен на споте отклоняется от перпа больше чем на ${v} б.п. — хедж неточный.`],
  },
  {
    re: /^liq_dist<(.+)$/,
    en: (v) => [`Liquidation too close (<${v})`, `At the target leverage the perp leg would sit closer than ${v} to liquidation.`],
    ru: (v) => [`Ликвидация слишком близко (<${v})`, `При целевом плече перп-нога окажется ближе ${v} к ликвидации.`],
  },
  {
    re: /^perp_lev>(.+)$/,
    en: (v) => [`Leverage cap > ${v}`, `Required perp leverage exceeds the allowed ${v}.`],
    ru: (v) => [`Плечо выше ${v}`, `Нужное плечо на перпе превышает допустимое ${v}.`],
  },
  {
    re: /^khype_cdp_ltv>(.+)$/,
    en: (v) => [`kHYPE loan LTV > ${v}`, `The collateral loan would exceed the safe loan-to-value of ${v}.`],
    ru: (v) => [`LTV займа kHYPE > ${v}`, `Заём под залог превысит безопасную долю ${v}.`],
  },
  {
    re: /^non_finite_(mark|funding)$/,
    en: (v) => [`No ${v} data`, `The exchange returned no valid ${v} value for this market on this scan.`],
    ru: (v) => [v === "mark" ? "Нет цены" : "Нет фандинга", "Биржа не вернула корректное значение для этого рынка в этом скане."],
  },
  {
    re: /^(invalid_book|crossed_book)$/,
    en: () => ["Broken order book", "Best bid is above best ask or the book is malformed — skipped until it normalises."],
    ru: () => ["Сломанный стакан", "Лучший бид выше аска или стакан некорректен — пропуск, пока не нормализуется."],
  },
];

export function decodeReason(code: string, lang: Lang): DecodedReason {
  const c = code.trim();
  for (const rule of RULES) {
    const m = rule.re.exec(c);
    if (m) {
      const [label, tip] = (lang === "ru" ? rule.ru : rule.en)(m[1] ?? "");
      return { code: c, label, tip };
    }
  }
  return {
    code: c,
    label: c,
    tip: lang === "ru" ? "Внутренний код фильтра сканера." : "Internal scanner filter code.",
  };
}

export function splitReasons(raw: string | null | undefined): string[] {
  return (raw ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}
