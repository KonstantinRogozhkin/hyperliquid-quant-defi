/**
 * Texts of the `/wiki` page. Every number of the fund's policy comes from `fundPolicy.json`, which
 * `tests/invariants/test_fund_wiki_policy_mirror.py` compares with the live config: do not type limits here.
 */
import policy from "./fundPolicy.json";
import { fmtInt, fmtPct, fmtPriceUsd } from "./helpers";
import { share, type RiskScenarioId } from "./fundWikiModel";
import type { WorkspaceId } from "./types";

export interface BiText {
  en: string;
  ru: string;
}

export type BlueprintLaneId = "policy" | "pipeline" | "realtime" | "evolution";

export interface BlueprintLane {
  id: BlueprintLaneId;
  color: string;
  label: BiText;
  cadence: BiText;
}

export interface BlueprintRule {
  label: BiText;
  value: BiText;
}

export interface BlueprintDeepLink {
  workspace: WorkspaceId;
  sub?: string;
  label: BiText;
}

export interface BlueprintNode {
  id: string;
  lane: BlueprintLaneId;
  title: BiText;
  subtitle: BiText;
  summary: BiText;
  rules: BlueprintRule[];
  fallback: BiText;
  deepLink: BlueprintDeepLink;
}

export interface BlueprintEdge {
  from: string;
  to: string;
  label: BiText;
}

const { limits, rebalance, pool, guards, promotion } = policy;
const same = (text: string): BiText => ({ en: text, ru: text });
const pct = (v: number) => fmtPct(v, 1, false);

const DAY_LOSS = `-${share(limits.freeze_loss)}\u00A0/\u00A0-${share(limits.defensive_loss)}`;
const PEAK_LOSS = `-${share(limits.defensive_drawdown)}`;
const OVERLAY_OFF = limits.portable_alpha_overlay_cap === 0;

export const BLUEPRINT_LANES: BlueprintLane[] = [
  {
    id: "policy",
    color: "#10b981",
    label: { en: "1. Rules and strategy books", ru: "1. Правила и книги стратегий" },
    cadence: { en: "Changes only through a reviewed PR", ru: "Меняются только через PR с ревью" },
  },
  {
    id: "pipeline",
    color: "#38bdf8",
    label: { en: "2. Fund decision, five steps", ru: "2. Решение фонда за пять шагов" },
    cadence: { en: "On schedule or on an urgent signal", ru: "По расписанию или по срочному сигналу" },
  },
  {
    id: "realtime",
    color: "#f59e0b",
    label: { en: "3. Protection between decisions", ru: "3. Защита между решениями" },
    cadence: { en: "Every 15 seconds to 1 minute", ru: "Каждые 15 секунд – 1 минуту" },
  },
  {
    id: "evolution",
    color: "#a78bfa",
    label: { en: "4. Testing new ideas", ru: "4. Проверка новых идей" },
    cadence: { en: "No effect on fund money", ru: "Не влияет на деньги фонда" },
  },
];

export const BLUEPRINT_NODES: BlueprintNode[] = [
  {
    id: "primary_policy",
    lane: "policy",
    title: { en: "Fund policy", ru: "Политика фонда" },
    subtitle: same(`Autopilot · ${policy.policy_label}`),
    summary: {
      en: "One file sets how much each part of the fund may hold. This is a paper fund: it keeps shares of the strategy books and sends no real orders.",
      ru: "Один файл задаёт, сколько может держать каждая часть фонда. Фонд бумажный: он ведёт доли в книгах стратегий и не отправляет реальных ордеров.",
    },
    rules: [
      { label: { en: "Yield Stack core", ru: "Ядро Yield Stack" }, value: same(share(policy.yield_stack_weight)) },
      {
        label: { en: "Active strategies", ru: "Активные стратегии" },
        value: {
          en: `up to ${share(policy.active_budget)}, each up to ${share(policy.max_sleeve_weight)}`,
          ru: `до ${share(policy.active_budget)}, каждая до ${share(policy.max_sleeve_weight)}`,
        },
      },
      {
        label: { en: "Tier-0 reserve", ru: "Резерв Tier-0" },
        value: { en: `at least ${share(policy.reserve_floor)}`, ru: `не меньше ${share(policy.reserve_floor)}` },
      },
      {
        label: { en: "Unfunded overlay", ru: "Оверлей сверх капитала" },
        value: OVERLAY_OFF
          ? { en: "off", ru: "выключен" }
          : {
              en: `up to ${share(limits.portable_alpha_overlay_cap)}`,
              ru: `до ${share(limits.portable_alpha_overlay_cap)}`,
            },
      },
    ],
    fallback: {
      en: "A strategy that is switched off or fails its checks gives its share back to the Tier-0 reserve.",
      ru: "Стратегия, которая выключена или не прошла проверки, возвращает свою долю в резерв Tier-0.",
    },
    deepLink: { workspace: "portfolio", sub: "summary", label: { en: "Open the fund", ru: "Открыть фонд" } },
  },
  {
    id: "child_books",
    lane: "policy",
    title: { en: "Strategy books", ru: "Книги стратегий" },
    subtitle: { en: "Signals, entries and stops", ru: "Сигналы, входы и стопы" },
    summary: {
      en: "Each strategy keeps its own paper book: it picks coins, opens and closes positions and counts funding and fees. The fund only decides how much money stands behind each book.",
      ru: "Каждая стратегия ведёт свою бумажную книгу: выбирает монеты, открывает и закрывает позиции, считает фандинг и комиссии. Фонд решает только, сколько денег стоит за каждой книгой.",
    },
    rules: [
      {
        label: { en: "XS baskets", ru: "XS-корзины" },
        value: { en: "long some coins, short others", ru: "лонг одних монет, шорт других" },
      },
      {
        label: { en: "CEX × DEX", ru: "CEX × DEX" },
        value: { en: "one coin, two exchanges", ru: "одна монета, две биржи" },
      },
      {
        label: { en: "Micro-Alpha", ru: "Micro-Alpha" },
        value: { en: "minutes around hourly funding", ru: "минуты вокруг часового фандинга" },
      },
    ],
    fallback: {
      en: "Automated order execution is hard-pinned to Hyperliquid Testnet, so paper books cannot reach real money.",
      ru: "Автоматическая отправка ордеров жёстко привязана к Hyperliquid Testnet: до реальных денег книги не дотягиваются.",
    },
    deepLink: { workspace: "strategies", sub: "showcase", label: { en: "Open the catalog", ru: "Открыть каталог" } },
  },
  {
    id: "safety_ceilings",
    lane: "policy",
    title: { en: "Ceilings in code", ru: "Потолки в коде" },
    subtitle: { en: "Config cannot exceed them", ru: "Конфиг не может их превысить" },
    summary: {
      en: "Limits in the policy file are checked against ceilings written in code. A file that asks for more is rejected whole, not quietly trimmed.",
      ru: "Лимиты из файла сверяются с потолками, записанными в коде. Файл, который просит больше, отклоняется целиком, а не подрезается молча.",
    },
    rules: [
      {
        label: { en: "One active strategy", ru: "Одна активная стратегия" },
        value: {
          en: `at most ${share(policy.max_active_sleeve_ceiling)}`,
          ru: `не больше ${share(policy.max_active_sleeve_ceiling)}`,
        },
      },
      { label: { en: "Quarantined strategy", ru: "Стратегия в карантине" }, value: same("0%") },
      {
        label: { en: "Limit above the ceiling", ru: "Лимит выше потолка" },
        value: { en: "fund does not run", ru: "фонд не запускается" },
      },
    ],
    fallback: {
      en: "Raising a ceiling is a code change with review. Editing the config is not enough.",
      ru: "Поднять потолок можно только изменением кода с ревью. Правки конфига недостаточно.",
    },
    deepLink: { workspace: "analytics", label: { en: "Open yield and risk", ru: "Открыть доходность и риски" } },
  },

  {
    id: "precheck",
    lane: "pipeline",
    title: { en: "Entry checks", ru: "Проверки на входе" },
    subtitle: { en: "Can we decide at all?", ru: "Можно ли сейчас решать?" },
    summary: {
      en: "The fund checks that this tick has not run yet, the circuit breaker is off, the reserve is healthy and prices look sane.",
      ru: "Фонд проверяет, что этот тик ещё не выполнялся, стоп-кран не сработал, резерв здоров, а цены правдоподобны.",
    },
    rules: [
      { label: { en: "Repeated tick", ru: "Повторный тик" }, value: { en: "skipped", ru: "пропускается" } },
      {
        label: { en: "Sudden NAV jump", ru: "Резкий скачок NAV" },
        value: { en: "must repeat an hour later", ru: "должен повториться через час" },
      },
    ],
    fallback: {
      en: "Until a suspicious price is confirmed the fund does not rebalance.",
      ru: "Пока подозрительная цена не подтверждена, фонд не ребалансируется.",
    },
    deepLink: { workspace: "system", label: { en: "Open system status", ru: "Открыть статус системы" } },
  },
  {
    id: "targets",
    lane: "pipeline",
    title: { en: "Target weights", ru: "Целевые веса" },
    subtitle: { en: "Return against volatility", ru: "Доходность против колебаний" },
    summary: {
      en: `Strategies are compared by their return above the Tier-0 rate and by how much they swing, over the last ${policy.lookback_days} days. Calmer and more profitable ones get more. A strategy gets its whole weight only when its lead over Tier-0 is clearly not luck; the weaker the proof, the smaller the weight, and the rest stays in Tier-0. XS baskets are also checked by the coins they hold right now: if they are all in the same trade, they shrink together. With less than ${policy.min_history_days} days of history a strategy gets its starting weight.`,
      ru: `Стратегии сравниваются по доходности сверх ставки Tier-0 и по размаху колебаний за последние ${policy.lookback_days} дней. Больше получают спокойные и прибыльные. Полный вес стратегия получает, только когда её отрыв от Tier-0 явно не случаен: чем слабее доказательство, тем меньше вес, а остаток лежит в Tier-0. XS-корзины проверяются ещё и по монетам, которые держат сейчас: если все они в одной сделке, их уменьшают вместе. Если истории меньше ${policy.min_history_days} дней, стратегия получает стартовый вес.`,
    },
    rules: [
      {
        label: { en: "Volatility target", ru: "Цель по волатильности" },
        value: { en: `${pct(policy.target_ann_vol_pct)} a year`, ru: `${pct(policy.target_ann_vol_pct)} годовых` },
      },
      {
        label: { en: "Strategy drawdown", ru: "Просадка стратегии" },
        value: {
          en: `${pct(policy.sleeve_dd_warn_pct)} → half, ${pct(policy.sleeve_dd_stop_pct)} → zero`,
          ru: `${pct(policy.sleeve_dd_warn_pct)} → половина, ${pct(policy.sleeve_dd_stop_pct)} → ноль`,
        },
      },
      {
        label: { en: "Alpha pool by live record", ru: "Пул альф по живой истории" },
        value: {
          en: `0% → up to ${share(pool.sandbox_cap)} → up to ${share(pool.core_cap)}`,
          ru: `0% → до ${share(pool.sandbox_cap)} → до ${share(pool.core_cap)}`,
        },
      },
    ],
    fallback: {
      en: "Weight taken from a strategy goes to the Tier-0 reserve.",
      ru: "Вес, снятый со стратегии, уходит в резерв Tier-0.",
    },
    deepLink: { workspace: "portfolio", sub: "summary", label: { en: "See the weights", ru: "Смотреть веса" } },
  },
  {
    id: "risk_budget",
    lane: "pipeline",
    title: { en: "Risk limits", ru: "Лимиты риска" },
    subtitle: { en: "Coins, direction, losses", ru: "Монеты, направление, убытки" },
    summary: {
      en: "Positions of all books are added up coin by coin. If one coin, the overall market tilt or the loss for the day crosses a limit, weights are cut.",
      ru: "Позиции всех книг складываются по каждой монете. Если одна монета, общий перекос в сторону рынка или убыток за день выходит за лимит, веса урезаются.",
    },
    rules: [
      { label: { en: "All XS baskets together", ru: "Все XS-корзины вместе" }, value: same(`≤ ${share(limits.xs_cap)}`) },
      { label: { en: "One coin", ru: "Одна монета" }, value: same(`≤ ${share(limits.coin_cap)}`) },
      {
        label: { en: "One coin × its daily swing", ru: "Одна монета × её дневной размах" },
        value: same(`≤ ${fmtPct(limits.coin_risk_cap * 100, 2, false)}`),
      },
      { label: { en: "Net delta", ru: "Нетто-дельта" }, value: same(`≤ ${share(limits.net_delta_cap)}`) },
      { label: { en: "Day loss: freeze / defensive", ru: "Убыток за день: заморозка / защита" }, value: same(DAY_LOSS) },
      { label: { en: "Drop from the peak: defensive", ru: "Падение от пика: защита" }, value: same(PEAK_LOSS) },
    ],
    fallback: {
      en: "Whole baskets are cut in proportion. One leg of a hedged pair is never sold on its own.",
      ru: "Корзины урезаются целиком и пропорционально. Одна нога хеджа отдельно не продаётся.",
    },
    deepLink: { workspace: "analytics", label: { en: "Open yield and risk", ru: "Открыть доходность и риски" } },
  },
  {
    id: "rebalance_gate",
    lane: "pipeline",
    title: { en: "Is it worth trading?", ru: "Стоит ли торговать?" },
    subtitle: { en: "Costs against the gain", ru: "Издержки против выгоды" },
    summary: {
      en: "Money moves only when weights have drifted far enough and the extra income repays the fees in time. This keeps the fund from trading back and forth.",
      ru: "Деньги переводятся, только если веса заметно разошлись с целью, а прибавка к доходу вовремя окупит комиссии. Так фонд не гоняет капитал туда-обратно.",
    },
    rules: [
      {
        label: { en: "Drift that starts a move", ru: "Сдвиг для перевода" },
        value: {
          en: `${pct(rebalance.deadband_pct)} in one or ${pct(rebalance.l1_deadband_pct)} in total`,
          ru: `${pct(rebalance.deadband_pct)} у одной или ${pct(rebalance.l1_deadband_pct)} в сумме`,
        },
      },
      {
        label: { en: "Regular pause", ru: "Обычная пауза" },
        value: { en: `${fmtInt(rebalance.min_interval_hours)} h`, ru: `${fmtInt(rebalance.min_interval_hours)} ч` },
      },
      { label: { en: "Step per move", ru: "Шаг за раз" }, value: same(`≤ ${share(rebalance.max_step_weight)}`) },
      {
        label: { en: "Payback of fees", ru: "Окупаемость комиссий" },
        value: {
          en: `≤ ${fmtInt(rebalance.max_payback_days)} days`,
          ru: `≤ ${fmtInt(rebalance.max_payback_days)} дней`,
        },
      },
    ],
    fallback: {
      en: "Protective cuts skip the pause and the payback check.",
      ru: "Защитные сокращения проходят без паузы и без проверки окупаемости.",
    },
    deepLink: { workspace: "portfolio", sub: "payback", label: { en: "Open payback", ru: "Открыть окупаемость" } },
  },
  {
    id: "booking",
    lane: "pipeline",
    title: { en: "Netting and record", ru: "Взаимозачёт и запись" },
    subtitle: { en: "New shares and NAV", ru: "Новые доли и NAV" },
    summary: {
      en: "If one strategy sells a coin and another buys it, the orders offset each other and fees are charged only on the difference. Then the fund records new shares, costs and NAV.",
      ru: "Если одна стратегия продаёт монету, а другая покупает, ордера гасят друг друга, и комиссия считается только с разницы. Затем фонд записывает новые доли, издержки и NAV.",
    },
    rules: [
      { label: { en: "Official NAV", ru: "Официальный NAV" }, value: { en: "written only here", ru: "пишется только здесь" } },
      {
        label: { en: "Virtual portfolios", ru: "Виртуальные портфели" },
        value: { en: "get the same snapshot", ru: "получают тот же снимок" },
      },
    ],
    fallback: {
      en: "If the fund decides not to trade, shares stay as they are and the reason is logged.",
      ru: "Если фонд решил не торговать, доли остаются прежними, а причина попадает в журнал.",
    },
    deepLink: { workspace: "portfolio", sub: "pnl", label: { en: "Open fund P&L", ru: "Открыть P&L фонда" } },
  },

  {
    id: "live_stop_watch",
    lane: "realtime",
    title: { en: "Coin stops", ru: "Стопы по монетам" },
    subtitle: { en: `Every ${guards.stop_poll_seconds} seconds`, ru: `Каждые ${guards.stop_poll_seconds} секунд` },
    summary: {
      en: "Checks the stops of the XS books against live prices so that a falling coin does not wait for the next hourly tick.",
      ru: "Сверяет стопы XS-книг с живыми ценами, чтобы падающая монета не ждала следующего часового тика.",
    },
    rules: [
      { label: { en: "What it may do", ru: "Что может" }, value: { en: "only exit or trim", ru: "только закрыть или подрезать" } },
      {
        label: { en: "Pause per book", ru: "Пауза на книгу" },
        value: { en: `${guards.stop_cooldown_minutes} min`, ru: `${guards.stop_cooldown_minutes} мин` },
      },
    ],
    fallback: {
      en: "It never opens positions and does not change strategy signals.",
      ru: "Никогда не открывает позиции и не меняет сигналы стратегий.",
    },
    deepLink: { workspace: "activity", label: { en: "Open the log", ru: "Открыть лог работы" } },
  },
  {
    id: "paper_risk_watch",
    lane: "realtime",
    title: { en: "Loss watch", ru: "Контроль убытков" },
    subtitle: { en: "Every minute", ru: "Каждую минуту" },
    summary: {
      en: "Reprices open positions at live prices. If a loss or a limit is crossed, it wakes the fund for an unscheduled decision.",
      ru: "Пересчитывает открытые позиции по живым ценам. Если пробит лимит или порог убытка, будит фонд для внеочередного решения.",
    },
    rules: [
      {
        label: { en: "Wakes the fund on", ru: "Будит фонд при" },
        value: { en: "mode change or breached limit", ru: "смене режима или пробое лимита" },
      },
      {
        label: { en: "Also runs", ru: "Ещё срабатывает" },
        value: { en: "after a strategy book update", ru: "после обновления книги" },
      },
    ],
    fallback: {
      en: "This is an estimate: the official NAV is written only by the fund tick.",
      ru: "Это оценка: официальный NAV записывает только тик фонда.",
    },
    deepLink: { workspace: "activity", label: { en: "Open the log", ru: "Открыть лог работы" } },
  },
  {
    id: "reserve_peg_watch",
    lane: "realtime",
    title: { en: "Reserve watch", ru: "Контроль резерва" },
    subtitle: { en: "Every minute", ru: "Каждую минуту" },
    summary: {
      en: "Checks that the stablecoin holds its rate and that the data on the HyperEVM protocols holding the reserve is fresh. It does not see an outage of a protocol itself.",
      ru: "Проверяет, что стейблкоин держит курс, а данные протоколов HyperEVM, где лежит резерв, свежие. Аварию самого протокола не видит.",
    },
    rules: [
      {
        label: { en: "USDT0/USDC deviation", ru: "Отклонение USDT0/USDC" },
        value: same(`≤ ${fmtInt(guards.peg_limit_bps)} bps`),
      },
      {
        label: { en: "Data goes stale after", ru: "Данные устаревают через" },
        value: {
          en: `${guards.peg_ttl_minutes} min (rate), ${guards.protocol_ttl_hours} h (protocols)`,
          ru: `${guards.peg_ttl_minutes} мин (курс), ${guards.protocol_ttl_hours} ч (протоколы)`,
        },
      },
      {
        label: {
          en: `Stablecoins behind Pendle PT, every ${guards.issuer_reading_minutes} min`,
          ru: `Стейблкоины под Pendle PT, раз в ${guards.issuer_reading_minutes} мин`,
        },
        value: {
          en: `below ${fmtPriceUsd(guards.issuer_no_buy_below)}: no buying, below ${fmtPriceUsd(guards.issuer_stop_below)} twice in a row: the lot is sold`,
          ru: `ниже ${fmtPriceUsd(guards.issuer_no_buy_below)} не докупаем, ниже ${fmtPriceUsd(guards.issuer_stop_below)} дважды подряд продаём лот`,
        },
      },
    ],
    fallback: {
      en: "While the reserve is blocked, freed money waits as cash.",
      ru: "Пока резерв заблокирован, освободившиеся деньги ждут в кэше.",
    },
    deepLink: { workspace: "radar", sub: "yield", label: { en: "Open yields", ru: "Открыть ставки" } },
  },
  {
    id: "circuit_breaker",
    lane: "realtime",
    title: { en: "Circuit breaker", ru: "Стоп-кран" },
    subtitle: { en: "Shared by the whole platform", ru: "Общий для всей платформы" },
    summary: {
      en: "One switch that the fund, the demo books of the strategies and the order executors read before adding risk. Nothing new is opened and nothing open grows; exits, stops and accounting keep working. Trouble on the Testnet account stops Testnet only.",
      ru: "Общий рубильник: фонд, демо-книги стратегий и контуры исполнения ордеров читают его перед увеличением риска. Новые позиции не открываются, старые не растут, а выходы, стопы и учёт работают. Проблемы тестового счёта останавливают только Testnet.",
    },
    rules: [
      {
        label: { en: "Stops the fund and the books", ru: "Останавливает фонд и книги" },
        value: { en: "market stress, NAV jump", ru: "стресс рынка, скачок NAV" },
      },
      {
        label: { en: "Stops Testnet only", ru: "Останавливает только Testnet" },
        value: {
          en: `drawdown or capital floor of its account, ledger mismatch, price ≥ ${pct(guards.breaker_oracle_dev_pct)} off the oracle`,
          ru: `просадка или предел капитала его счёта, расхождение учёта, цена в ≥ ${pct(guards.breaker_oracle_dev_pct)} от оракула`,
        },
      },
      {
        label: { en: "After market stress", ru: "После рыночного стресса" },
        value: { en: `${guards.breaker_cooldown_minutes} min pause`, ru: `пауза ${guards.breaker_cooldown_minutes} мин` },
      },
    ],
    fallback: {
      en: "A full halt of Testnet is cleared only by hand. An unreadable breaker file stops everyone.",
      ru: "Полная остановка Testnet снимается только вручную. Нечитаемый файл стоп-крана останавливает всех.",
    },
    deepLink: { workspace: "system", label: { en: "Open breaker state", ru: "Открыть статус стоп-крана" } },
  },

  {
    id: "shadow_arena",
    lane: "evolution",
    title: { en: "Virtual portfolios and AI Arena", ru: "Виртуальные портфели и AI Арена" },
    subtitle: { en: "Same data, other decisions", ru: "Те же данные, другие решения" },
    summary: {
      en: "After every fund tick, dozens of virtual portfolios decide on the same snapshot of the books. Formulas, single AI models and AI councils compete here.",
      ru: "После каждого тика фонда десятки виртуальных портфелей принимают решения на том же снимке книг. Здесь соревнуются формулы, отдельные AI-модели и AI-советы.",
    },
    rules: [
      {
        label: { en: "AI access to the fund", ru: "Доступ AI к фонду" },
        value: { en: "off by default", ru: "выключен по умолчанию" },
      },
      {
        label: { en: "AI decision", ru: "Решение AI" },
        value: { en: "checked against the same limits", ru: "проверяется теми же лимитами" },
      },
    ],
    fallback: {
      en: "If a model times out or answers with an error, its portfolio keeps the current weights.",
      ru: "Если модель не ответила или ошиблась, её портфель сохраняет текущие веса.",
    },
    deepLink: { workspace: "ai_arena", label: { en: "Open AI Arena", ru: "Открыть AI Арену" } },
  },
  {
    id: "promotion_gate",
    lane: "evolution",
    title: { en: "Selection and manual switch", ru: "Отбор и ручное переключение" },
    subtitle: { en: `${promotion.min_days} days, five checks`, ru: `${promotion.min_days} дней, пять проверок` },
    summary: {
      en: "Each candidate is compared with the live fund on the same full days. Passing all checks only means there is evidence; a person makes the switch.",
      ru: "Каждый кандидат сравнивается с фондом на одних и тех же полных днях. Пройденные проверки лишь подтверждают доказательства, а переключает человек.",
    },
    rules: [
      {
        label: { en: "Shared history", ru: "Общая история" },
        value: { en: `≥ ${promotion.min_days} days`, ru: `≥ ${promotion.min_days} дней` },
      },
      {
        label: { en: "Candidate drawdown", ru: "Просадка кандидата" },
        value: same(`≤ ${pct(promotion.max_drawdown_pct)}`),
      },
    ],
    fallback: {
      en: "There is no automatic switch. The policy changes only through a reviewed PR.",
      ru: "Автоматического переключения нет. Политика меняется только через PR с ревью.",
    },
    deepLink: { workspace: "portfolios", label: { en: "Compare portfolios", ru: "Сравнить портфели" } },
  },
];

export const BLUEPRINT_EDGES: BlueprintEdge[] = [
  { from: "safety_ceilings", to: "primary_policy", label: { en: "checks the file", ru: "проверяет файл" } },
  { from: "primary_policy", to: "targets", label: { en: "budgets and limits", ru: "бюджеты и лимиты" } },
  { from: "child_books", to: "targets", label: { en: "return history", ru: "история доходности" } },
  { from: "child_books", to: "risk_budget", label: { en: "positions by coin", ru: "позиции по монетам" } },
  { from: "precheck", to: "targets", label: { en: "clear to decide", ru: "можно решать" } },
  { from: "targets", to: "risk_budget", label: { en: "calculated shares", ru: "посчитанные доли" } },
  { from: "risk_budget", to: "rebalance_gate", label: { en: "weights within limits", ru: "веса в пределах лимитов" } },
  { from: "rebalance_gate", to: "booking", label: { en: "approved move", ru: "одобренный перевод" } },
  { from: "live_stop_watch", to: "child_books", label: { en: "exit signal", ru: "сигнал на выход" } },
  { from: "paper_risk_watch", to: "precheck", label: { en: "urgent decision", ru: "срочное решение" } },
  { from: "reserve_peg_watch", to: "precheck", label: { en: "reserve state", ru: "состояние резерва" } },
  { from: "circuit_breaker", to: "precheck", label: { en: "ban on new risk", ru: "запрет нового риска" } },
  { from: "circuit_breaker", to: "child_books", label: { en: "ban on new positions", ru: "запрет новых позиций" } },
  { from: "booking", to: "shadow_arena", label: { en: "same snapshot", ru: "тот же снимок" } },
  { from: "shadow_arena", to: "promotion_gate", label: { en: "result by day", ru: "результат по дням" } },
  { from: "promotion_gate", to: "primary_policy", label: { en: "manual PR", ru: "ручной PR" } },
];

export type SleeveTone = "active" | "hold" | "cut" | "cash";

export interface RiskScenario {
  id: RiskScenarioId;
  tone: "ok" | "warn" | "danger" | "info";
  title: BiText;
  trigger: BiText;
  cash: BiText;
  recovery: BiText;
  summary: BiText;
  /** What the mode allows: the baskets that carry market risk, the Yield Stack, CEX × DEX, the reserve. */
  riskOn: { tone: SleeveTone; text: BiText };
  yieldStack: { tone: SleeveTone; text: BiText };
  other: { tone: SleeveTone; text: BiText };
  reserve: { tone: SleeveTone; text: BiText };
}

const WORKS: { tone: SleeveTone; text: BiText } = {
  tone: "active",
  text: { en: "Works as usual", ru: "Работает как обычно" },
};
const NO_BUYS: { tone: SleeveTone; text: BiText } = {
  tone: "hold",
  text: { en: "No buying, may shrink", ru: "Без покупок, можно сокращать" },
};
const RECEIVES: { tone: SleeveTone; text: BiText } = {
  tone: "active",
  text: { en: "Receives freed money", ru: "Принимает освободившиеся деньги" },
};

export const RISK_SCENARIOS: RiskScenario[] = [
  {
    id: "normal",
    tone: "ok",
    title: { en: "Normal", ru: "Обычный" },
    trigger: {
      en: `Day loss under ${share(limits.freeze_loss)} and less than ${share(limits.defensive_drawdown)} below the peak`,
      ru: `Убыток за день меньше ${share(limits.freeze_loss)}, падение от пика меньше ${share(limits.defensive_drawdown)}`,
    },
    cash: { en: "Tier-0 reserve", ru: "Резерв Tier-0" },
    recovery: { en: "This is the baseline", ru: "Это основной режим" },
    summary: {
      en: "The fund moves toward its target weights within the limits on coins, direction and XS baskets.",
      ru: "Фонд идёт к целевым весам в рамках лимитов на монеты, направление и XS-корзины.",
    },
    riskOn: WORKS,
    yieldStack: WORKS,
    other: WORKS,
    reserve: { tone: "active", text: { en: "Liquid buffer", ru: "Ликвидный запас" } },
  },
  {
    id: "freeze",
    tone: "warn",
    title: { en: "Freeze", ru: "Заморозка" },
    trigger: { en: `Day loss of ${share(limits.freeze_loss)} or more`, ru: `Убыток за день от ${share(limits.freeze_loss)}` },
    cash: { en: "Tier-0 reserve", ru: "Резерв Tier-0" },
    recovery: { en: "At 00:00 UTC", ru: "В 00:00 UTC" },
    summary: {
      en: "On a bad day the fund does not add to positions: no strategy may grow above its current share, except that hedged carry may take over what the same rebalance takes out of directional strategies. Nothing is sold because of the mode itself.",
      ru: "В плохой день фонд не добирает риск: ни одна стратегия не растёт выше текущей доли. Исключение: хеджированный carry может занять то, что этот же ребаланс забрал у направленных стратегий. Сам по себе режим ничего не продаёт.",
    },
    riskOn: NO_BUYS,
    yieldStack: NO_BUYS,
    other: NO_BUYS,
    reserve: RECEIVES,
  },
  {
    id: "defensive",
    tone: "danger",
    title: { en: "Defensive", ru: "Защитный" },
    trigger: {
      en: `Day loss of ${share(limits.defensive_loss)} or ${share(limits.defensive_drawdown)} below the peak`,
      ru: `Убыток за день от ${share(limits.defensive_loss)} или падение от пика от ${share(limits.defensive_drawdown)}`,
    },
    cash: { en: "Tier-0 reserve", ru: "Резерв Tier-0" },
    recovery: {
      en: `At 00:00 UTC, once the fund is within ${share(limits.defensive_drawdown)} of its peak`,
      ru: `В 00:00 UTC, если до пика снова меньше ${share(limits.defensive_drawdown)}`,
    },
    summary: {
      en: "The fund closes everything that carries market risk: XS baskets, the alpha pool and Micro-Alpha. The money goes to the reserve; the rest may not grow.",
      ru: "Фонд закрывает всё, что несёт рыночный риск: XS-корзины, пул альф и Micro-Alpha. Деньги уходят в резерв, остальное не растёт.",
    },
    riskOn: { tone: "cut", text: { en: "Sold to zero", ru: "Продаётся до нуля" } },
    yieldStack: NO_BUYS,
    other: NO_BUYS,
    reserve: RECEIVES,
  },
  {
    id: "circuit_breaker",
    tone: "danger",
    title: { en: "Circuit breaker", ru: "Стоп-кран" },
    trigger: {
      en: "Market stress or a sudden jump of the fund's NAV",
      ru: "Стресс рынка или резкий скачок NAV фонда",
    },
    cash: { en: "Tier-0 reserve", ru: "Резерв Tier-0" },
    recovery: {
      en: `By itself ${guards.breaker_cooldown_minutes} min after the last alarm`,
      ru: `Сам через ${guards.breaker_cooldown_minutes} мин после последней тревоги`,
    },
    summary: {
      en: "The fund, the demo books and the order executors stop adding risk. Regular rebalancing pauses and the books open nothing new, while exits, stops and protective cuts keep working.",
      ru: "Фонд, демо-книги и контуры исполнения ордеров не наращивают риск. Обычный ребаланс на паузе, книги не открывают новых позиций, а выходы, стопы и защитные сокращения работают.",
    },
    riskOn: { tone: "hold", text: { en: "No buying", ru: "Без покупок" } },
    yieldStack: { tone: "hold", text: { en: "No new deposits", ru: "Без новых вложений" } },
    other: { tone: "hold", text: { en: "No buying", ru: "Без покупок" } },
    reserve: RECEIVES,
  },
  {
    id: "reserve_blocked",
    tone: "info",
    title: { en: "Reserve blocked", ru: "Резерв заблокирован" },
    trigger: {
      en: `Stablecoin off by more than ${fmtInt(guards.peg_limit_bps)} bps, or the rate or protocol data is stale`,
      ru: `Стейблкоин отклонился больше чем на ${fmtInt(guards.peg_limit_bps)} bps, либо устарел курс или данные протоколов`,
    },
    cash: { en: "Cash, not Tier-0", ru: "Кэш, а не Tier-0" },
    recovery: {
      en: "After two good quotes in a row",
      ru: "После двух нормальных котировок подряд",
    },
    summary: {
      en: "Freed money is not placed at a rate that cannot be checked and waits as cash. The other strategies keep working.",
      ru: "Освободившиеся деньги не размещаются под ставку, которую нельзя проверить, и ждут в кэше. Остальные стратегии работают.",
    },
    riskOn: WORKS,
    yieldStack: NO_BUYS,
    other: WORKS,
    reserve: { tone: "cash", text: { en: "Not topped up, money waits as cash", ru: "Не пополняется, деньги ждут в кэше" } },
  },
];

export interface PromotionCheckItem {
  metric: BiText;
  title: BiText;
  detail: BiText;
}

export const PROMOTION_CHECKS: PromotionCheckItem[] = [
  {
    metric: { en: `≥ ${promotion.min_days} days`, ru: `≥ ${promotion.min_days} дней` },
    title: { en: "Enough history", ru: "Хватает истории" },
    detail: {
      en: "Full UTC days shared with the fund, with no gap longer than 6 hours. The count restarts when the policy of either changes.",
      ru: "Полные UTC-дни, общие с фондом, без пропусков дольше 6 часов. После смены политики фонда или портфеля счёт идёт заново.",
    },
  },
  {
    metric: { en: "95% CI > 0", ru: "95% ДИ > 0" },
    title: { en: "Not luck", ru: "Не случайность" },
    detail: {
      en: "The lower bound of the 95% confidence interval for the average daily lead over the fund is above zero.",
      ru: "Нижняя граница 95% доверительного интервала для среднего дневного перевеса над фондом выше нуля.",
    },
  },
  {
    metric: { en: "Minus 1 day", ru: "Минус 1 день" },
    title: { en: "Not one lucky day", ru: "Не один удачный день" },
    detail: { en: "Still ahead of the fund without the best day.", ru: "Перевес остаётся и без лучшего дня." },
  },
  {
    metric: same(`≤ ${pct(promotion.max_drawdown_pct)}`),
    title: { en: "Small drawdown", ru: "Малая просадка" },
    detail: { en: "The largest drop over the whole period.", ru: "Наибольшее падение за весь период сравнения." },
  },
  {
    metric: { en: "2× costs", ru: "2× издержки" },
    title: { en: "Margin for fees", ru: "Запас на комиссии" },
    detail: { en: "Still ahead if its costs are doubled.", ru: "Перевес остаётся, если удвоить издержки кандидата." },
  },
];

export interface CadenceStep {
  interval: BiText;
  color: string;
  title: BiText;
  detail: BiText;
  link?: BlueprintDeepLink;
}

/** `tickHours` is the live fund schedule; without it the page names no number. */
export function cadenceTimeline(tickHours: number | null): CadenceStep[] {
  return [
    {
      interval: { en: `${guards.stop_poll_seconds} sec`, ru: `${guards.stop_poll_seconds} сек` },
      color: "#ef4444",
      title: { en: "Coin stops", ru: "Стопы по монетам" },
      detail: { en: "Compares XS stops with live prices.", ru: "Сверяет стопы XS-книг с живыми ценами." },
    },
    {
      interval: { en: "1 min", ru: "1 мин" },
      color: "#f59e0b",
      title: { en: "Losses and reserve", ru: "Убытки и резерв" },
      detail: {
        en: "Reprices positions and checks the stablecoin rate.",
        ru: "Пересчитывает позиции и проверяет курс стейблкоина.",
      },
    },
    {
      interval: { en: "30–60 min", ru: "30–60 мин" },
      color: "#38bdf8",
      title: { en: "Strategy books", ru: "Книги стратегий" },
      detail: { en: "Update signals, funding and positions.", ru: "Обновляют сигналы, фандинг и позиции." },
      link: { workspace: "strategies", sub: "showcase", label: { en: "Catalog", ru: "Каталог" } },
    },
    {
      interval: tickHours
        ? { en: `${fmtInt(tickHours)} h`, ru: `${fmtInt(tickHours)} ч` }
        : { en: "On schedule", ru: "По расписанию" },
      color: "#10b981",
      title: { en: "Fund decision", ru: "Решение фонда" },
      detail: {
        en: "Five steps, then virtual portfolios on the same data.",
        ru: "Пять шагов, затем виртуальные портфели на тех же данных.",
      },
      link: { workspace: "portfolio", sub: "summary", label: { en: "Fund", ru: "Фонд" } },
    },
    {
      interval: { en: "6–12 h", ru: "6–12 ч" },
      color: "#a78bfa",
      title: { en: "AI decisions", ru: "Решения AI" },
      detail: { en: "Models and councils update their portfolios.", ru: "Модели и советы обновляют свои портфели." },
      link: { workspace: "ai_arena", label: { en: "AI Arena", ru: "AI Арена" } },
    },
    {
      interval: { en: `${promotion.min_days} days`, ru: `${promotion.min_days} дней` },
      color: "#818cf8",
      title: { en: "Candidate selection", ru: "Отбор кандидатов" },
      detail: { en: "Shortest history for a verdict.", ru: "Минимальная история для вердикта." },
      link: { workspace: "portfolios", label: { en: "Compare", ru: "Сравнение" } },
    },
  ];
}

export const WIKI_TERMS: Array<{ term: BiText; text: BiText }> = [
  {
    term: { en: "Paper fund", ru: "Бумажный фонд (paper)" },
    text: {
      en: "Trading on real prices without real money. Fees and funding are counted.",
      ru: "Торговля по реальным ценам без реальных денег. Комиссии и фандинг учитываются.",
    },
  },
  {
    term: same("NAV"),
    text: { en: "The value of the whole fund after fees.", ru: "Стоимость всего фонда за вычетом комиссий." },
  },
  {
    term: { en: "Tick", ru: "Тик" },
    text: { en: "One run of the fund's decision, from checks to record.", ru: "Один проход решения фонда: от проверок до записи." },
  },
  {
    term: same("Tier-0"),
    text: {
      en: "The reserve: stablecoin lending that can be withdrawn at once.",
      ru: "Резерв: размещение стейблкоинов под процент с мгновенным выводом.",
    },
  },
  {
    term: same("Yield Stack"),
    text: {
      en: "The core of the fund: stablecoin yields, including fixed-rate Pendle PT.",
      ru: "Ядро фонда: доходность стейблкоинов, в том числе Pendle PT с фиксированной ставкой.",
    },
  },
  {
    term: { en: "XS (cross-sectional) basket", ru: "XS-корзина (кросс-секционная)" },
    text: {
      en: "Buys the strongest coins by a signal and shorts the weakest, so the market's direction matters less.",
      ru: "Покупает сильнейшие по сигналу монеты и шортит слабейшие, поэтому направление рынка влияет меньше.",
    },
  },
  {
    term: { en: "Funding", ru: "Фандинг" },
    text: {
      en: "Payment between longs and shorts on perpetual futures, every hour on Hyperliquid.",
      ru: "Плата между лонгами и шортами в бессрочных фьючерсах, на Hyperliquid каждый час.",
    },
  },
  {
    term: { en: "Net delta", ru: "Нетто-дельта" },
    text: {
      en: "Longs minus shorts: how much the fund depends on the market going up or down.",
      ru: "Лонги минус шорты: насколько фонд зависит от роста или падения рынка.",
    },
  },
  {
    term: { en: "Drawdown", ru: "Просадка" },
    text: { en: "The drop from the highest value reached.", ru: "Падение от наибольшей достигнутой стоимости." },
  },
  {
    term: same("bps"),
    text: { en: "Basis points: 100 bps is 1%.", ru: "Базисные пункты: 100 bps – это 1%." },
  },
];
