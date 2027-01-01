/**
 * Plain-language bilingual (EN + RU) guides for every strategy and reserve engine on the desk.
 * Written for humans rather than quants: explains how each engine works, what actually generates
 * the profit, a concrete trade example, when it shines, and the main risks + safeguards.
 *
 * Identity fields (id, aliases, title, hasDetailModal) live in `strategyGuideMeta.ts`, which is small
 * enough for the entry bundle; this module only adds the long texts and is loaded in its own chunk.
 */

import policy from "./fundPolicy.json";
import { fmtPct, fmtPriceUsd } from "./helpers";
import {
  humanSleeveName,
  STRATEGY_GUIDE_META,
  type LocalizedText,
  type StrategyGuideId,
  type StrategyGuideMeta,
} from "./strategyGuideMeta";

export type { LocalizedText };

export type StrategyGuideGroup = "master" | "carry" | "alpha" | "hedge" | "reserve" | "sandbox";

export interface StrategyGuide extends StrategyGuideMeta {
  group: StrategyGuideGroup;
  /** Short 1–2 sentence plain summary shown on showcase cards and modal subtitle. */
  tagline: LocalizedText;
  /** Plain-language summary of dependence on BTC / overall market direction. */
  neutrality: LocalizedText;
  /** Step-by-step plain-language explanation of how the strategy works. */
  howItWorks: LocalizedText;
  /** Concrete bullet points explaining where the profit comes from. */
  howItEarns: { en: readonly string[]; ru: readonly string[] };
  /** One vivid real-world example of a trade. */
  example: LocalizedText;
  /** Market environment where this strategy works best. */
  whenItShines: LocalizedText;
  /** Honest risks and automated protections built into the engine. */
  risksAndGuards: LocalizedText;
}

const { guards } = policy;
const NO_BUY = fmtPriceUsd(guards.issuer_no_buy_below);
const STOP = fmtPriceUsd(guards.issuer_stop_below);
const STACK_WEIGHT = fmtPct(policy.yield_stack_weight * 100, 0, false);

type StrategyGuideBody = Omit<StrategyGuide, keyof StrategyGuideMeta>;

export const STRATEGY_GUIDE_GROUPS: ReadonlyArray<{ id: "all" | StrategyGuideGroup; en: string; ru: string }> = [
  { id: "all", en: "All strategies", ru: "Все стратегии" },
  { id: "master", en: "Master portfolio", ru: "Главный портфель" },
  { id: "carry", en: "Funding & Carry", ru: "Арбитраж фандинга" },
  { id: "alpha", en: "Market-Neutral Alpha", ru: "Рыночно-нейтральная альфа" },
  { id: "hedge", en: "Fixed Rates & Tail Hedge", ru: "Фикс. ставки и защита" },
  { id: "reserve", en: "Passive Reserves", ru: "Пассивные резервы" },
  { id: "sandbox", en: "Sandbox & R&D", ru: "Песочница и R&D" },
];

/** Long texts per guide, keyed by canonical id: every meta entry must have exactly one body. */
const GUIDE_BODIES: Record<StrategyGuideId, StrategyGuideBody> = {
  autopilot: {
    group: "master",
    tagline: {
      en: "Automatically splits capital across independent market-neutral engines and passive DeFi reserves so one bad week cannot sink the whole desk.",
      ru: "Главный «дирижёр» капитала: распределяет деньги между независимыми рыночно-нейтральными стратегиями и пассивными резервами, чтобы просадка одного блока не тянула вниз весь портфель.",
    },
    neutrality: {
      en: "Market-neutral core — designed to grow steadily regardless of whether BTC goes up or down.",
      ru: "Рыночно-нейтральное ядро — рассчитано на заработок независимо от того, растёт биткоин или падает.",
    },
    howItWorks: {
      en: "Every hour the Autopilot evaluates each strategy's live readiness, recent stability, and risk limits, then smoothly shifts capital toward the engines that earn best right now. Unused cash never sits idle at 0% — it is routed into instant-liquidity lending and vetted HyperEVM yield vaults. Rebalances happen gradually with deadbands and cooldowns so we do not burn profits on pointless turnover.",
      ru: "Каждый час Автопилот проверяет готовность, стабильность и риск-лимиты каждой стратегии и плавно переводит капитал туда, где сейчас лучшая доходность на единицу риска. Свободные деньги не лежат мёртвым грузом под 0% — они работают в ликвидном лендинге и проверенных волтах HyperEVM. Перебалансировка идёт плавно, с буфером и паузами, чтобы не сжигать прибыль на лишних комиссиях.",
    },
    howItEarns: {
      en: [
        "Combines several uncorrelated income streams (cross-exchange funding arbitrage, cross-sectional baskets, funding-settlement trades) so their drawdowns offset each other.",
        "Earns baseline passive yield on reserve cash via Tier-0 lending, HyperEVM Yield Stack, and capped HLP.",
        "Saves fees through cross-strategy netting — opposite orders from different strategies cancel out internally before hitting the exchange.",
      ],
      ru: [
        "Складывает несколько независимых источников дохода (межбиржевой фандинг-арбитраж, кросс-секционные корзины, сделки вокруг выплаты фандинга), которые зарабатывают в разные рыночные фазы.",
        "Получает базовый пассивный процент на резервные деньги через Tier-0 лендинг, HyperEVM Yield Stack и ограниченный HLP.",
        "Экономит комиссии за счёт внутреннего неттинга: противоположные сделки разных стратегий взаимно гасятся до отправки на биржу.",
      ],
    },
    example: {
      en: "When crypto funding rates cool down, the Autopilot trims quiet carry sleeves and lets the cross-sectional baskets and HyperEVM yield vaults carry the daily return.",
      ru: "Когда ставки фандинга на рынке остывают, Автопилот не держит деньги впустую: основную дневную прибыль начинают приносить кросс-секционные корзины и доходные резервы HyperEVM.",
    },
    whenItShines: {
      en: "Any market regime over multi-week horizons — diversification works best when at least 3–4 engines are active at the same time.",
      ru: "В любом режиме рынка на горизонте от нескольких недель — диверсификация раскрывается сильнее всего, когда одновременно работают 3–4 независимых двигателя.",
    },
    risksAndGuards: {
      en: "Main risks are simultaneous correlation spikes during extreme market crashes or temporary lockups (4-day HLP withdrawal). Protected by daily loss limits (risk stops growing at -0.4% and is cut at -0.8%), defensive mode at -2.5% from the peak, per-sleeve weight caps, and Sandbox isolation (0% weight) for unproven models.",
      ru: "Главные риски — одновременная просадка нескольких стратегий на резком обвале рынка или временная заморозка вывода (4 дня в HLP). Защита: дневные лимиты убытка (при −0,4% риск не наращивается, при −0,8% сокращается), защитный режим при −2,5% от пика, жёсткие лимиты веса на каждую стратегию и изоляция непроверенных моделей в Песочнице с весом 0%.",
    },
  },
  stat_arb_paper: {
    group: "alpha",
    tagline: {
      en: "Finds two closely linked coins that temporarily drifted apart, buys the laggard, shorts the leader, and collects profit when their prices snap back together.",
      ru: "Находит две похожие монеты, которые временно разъехались по цене: покупает отставшую, шортит убежавшую вперёд и забирает прибыль, когда разрыв схлопывается обратно.",
    },
    neutrality: {
      en: "Dollar- and BTC-beta neutral — longs and shorts balance out market-wide moves.",
      ru: "Долларово- и BTC-нейтральна — лонг и шорт внутри пары гасят общие движения крипторынка.",
    },
    howItWorks: {
      en: "The engine continuously tracks liquid pairs on Hyperliquid whose prices historically move in lockstep (like two tokens from the same sector). Whenever one jumps far ahead of the other without a structural break, we open an offsetting pair trade: long the cheaper leg, short the expensive leg, sized so BTC swings cancel out. Once the spread returns to normal, both legs close together.",
      ru: "Алгоритм постоянно отслеживает пары ликвидных монет на Hyperliquid, которые исторически ходят синхронно (например, два актива из одного сектора). Когда одна монета резко убегает вперёд без фундаментальной причины, мы одновременно покупаем отставшую и шортим перегретую так, чтобы влияние биткоина обнулялось. Как только разрыв возвращается к норме — закрываем обе ноги и фиксируем прибыль.",
    },
    howItEarns: {
      en: [
        "Price convergence (spread mean-reversion) when temporary panic, liquidations, or single-coin FOMO fades.",
        "Additional funding tailwind whenever the short leg has higher positive funding than the long leg.",
        "Idle cash between signals earns Tier-0 lending yield instead of sitting empty.",
      ],
      ru: [
        "Схлопывание ценового разрыва между двумя родственными активами, когда проходит локальная паника, ликвидация или перегрев одной монеты.",
        "Дополнительный плюс от фандинга, если по шортовой ноге ставка выше, чем по лонговой.",
        "Между сделками свободный капитал не простаивает, а приносит доход в Tier-0 резерве.",
      ],
    },
    example: {
      en: "Suppose AVAX and SOL usually move together, but a sudden liquidation drops AVAX by 4% while SOL stays flat. We buy AVAX and short SOL; over the next day AVAX catches up by 3.5% and we close both legs in profit.",
      ru: "Допустим, две родственные монеты (или две акции полупроводников) обычно ходят синхронно, но из-за крупной распродажи первая просела на 4%, а вторая стоит на месте. Мы покупаем первую и шортим вторую; через сутки разрыв сокращается на 3,5% — закрываем обе ноги в плюс.",
    },
    whenItShines: {
      en: "Choppy, rotating, and moderately volatile markets where individual coins overshoot and snap back every 1–3 days.",
      ru: "Боковой и умеренно волатильный рынок с ротацией монет, где отдельные активы регулярно «перестреливают» и возвращаются к среднему за 1–3 дня.",
    },
    risksAndGuards: {
      en: "Main risk is a fundamental regime break where one coin keeps falling permanently (pair never converges). Protected by strict cointegration/half-life filters, hard time & stop-loss exits, maker-first entry checks, and max 14 concurrent pairs.",
      ru: "Главный риск — фундаментальный слом пары, когда одна монета падает навсегда и разрыв не возвращается. Защита: строгий отбор коинтегрированных пар, проверка скорости возврата (half-life), стоп-лоссы по разрыву и времени, а также лимит не более 14 одновременных пар.",
    },
  },
  spot_perp: {
    group: "carry",
    tagline: {
      en: "Buys a coin on Hyperliquid spot and shorts the exact same amount on perpetuals inside one account — zero bridge risk, earning hourly funding from leveraged traders.",
      ru: "Покупает монету на споте и одновременно открывает шорт на ту же сумму на бессрочном фьючерсе внутри одного аккаунта Hyperliquid — без мостов и перевода денег между биржами.",
    },
    neutrality: {
      en: "Strictly delta-neutral (1:1 hedge) — spot gain cancels perp loss and vice versa.",
      ru: "Строго дельта-нейтральна (хедж 1 к 1) — рост спота полностью перекрывает убыток шорта, и наоборот.",
    },
    howItWorks: {
      en: "When leveraged traders are bullish, perpetual futures trade slightly above spot and longs pay an hourly funding fee to shorts. We buy the real coin on Hyperliquid spot and open an equal short perpetual position on the same exchange. We hold the pair as long as funding stays comfortably above our reserve yield, while unallocated cash sweeps into Tier-0 lending.",
      ru: "Когда трейдеры массово сидят в лонгах с плечом, они каждый час платят ставку финансирования (фандинг) держателям шортов. Мы покупаем саму монету на споте Hyperliquid и тут же открываем равный шорт на перпе там же. Цена актива перестаёт иметь значение, а почасовой фандинг капает нам. Пока нет выгодных ставок, свободный капитал приносит процент в Tier-0 лендинге.",
    },
    howItEarns: {
      en: [
        "Hourly perpetual funding payments collected from leveraged long traders.",
        "Occasional positive entry basis when the perpetual trades at a premium over spot.",
        "Passive yield from Tier-0 lending on capital waiting for high-funding entries.",
      ],
      ru: [
        "Почасовые выплаты фандинга, которые трейдеры в лонгах с плечом платят нашему шорту.",
        "Бонус от базиса, если в момент входа фьючерс торгуется дороже спота и потом сходится с ним.",
        "Пассивный доход на свободный остаток капитала в Tier-0 лендинге.",
      ],
    },
    example: {
      en: "HYPE perpetual funding holds at +18% annualized. We buy $10,000 of spot HYPE and short $10,000 of HYPE-PERP. Whether HYPE rallies +30% or drops -30%, our value stays flat while we collect ~$4.90/day in funding.",
      ru: "Фандинг по HYPE держится около +18% годовых. Мы покупаем спот HYPE на $10 000 и шортим фьючерс HYPE на $10 000. Даже если HYPE вырастет или упадёт на 30%, баланс пары не изменится, а фандинг будет приносить около $4,90 в день.",
    },
    whenItShines: {
      en: "Bullish or active markets where traders pay sustained positive funding (>12–30% APR) on liquid coins like HYPE, BTC, ETH, or SOL.",
      ru: "Растущий или оживлённый рынок, когда трейдеры с плечами стабильно платят высокий положительный фандинг (от 12–30% годовых и выше).",
    },
    risksAndGuards: {
      en: "Main risks are funding flipping negative before entry fees pay back, or perp liquidation on extreme spikes. Protected by funding persistence & half-life checks, strict pre-payback hold rules, automatic basis/slippage caps, and margin top-ups. The short leg does carry leverage: a 3.75x target and a 5x ceiling on BTC, ETH, SOL and HYPE, up to 2.5x on other coins, so liquidation is closer than on an unlevered hedge.",
      ru: "Главные риски — быстрый разворот фандинга в минус до окупаемости комиссий или риск ликвидации шорт-ноги при резком пампе. Защита: фильтр устойчивости ставки, удержание до окупаемости комиссий, автодоливка маржи и контроль дистанции до ликвидации. Плечо у шорт-ноги есть: цель 3,75x и потолок 5x для BTC, ETH, SOL и HYPE, до 2,5x для остальных монет, поэтому ликвидация ближе, чем у хеджа без плеча.",
    },
  },
  cex_dex_paper: {
    group: "carry",
    tagline: {
      en: "Captures funding-rate gaps between Hyperliquid and 9 major centralized exchanges (Binance, Bybit, OKX, Gate, Bitget, MEXC, Kraken Futures, Deribit, Phemex).",
      ru: "Ловит разницу в ставках фандинга между Hyperliquid и 9 крупными централизованными биржами (Binance, Bybit, OKX, Gate, Bitget, MEXC, Kraken Futures, Deribit, Phemex).",
    },
    neutrality: {
      en: "Delta-neutral across two exchanges — long on one venue, short on the other for the exact same coin.",
      ru: "Дельта-нейтральна между двумя биржами — по одной и той же монете открыт лонг на одной площадке и равный шорт на другой.",
    },
    howItWorks: {
      en: "The same cryptocurrency often has very different funding rates on Hyperliquid (settled every hour) versus CEXs like Binance or OKX (settled every 4–8 hours). We short the coin on the exchange where traders pay high funding and buy it on the exchange where funding is low or negative. Entries prefer passive maker orders on Hyperliquid and verify real orderbook depth on both sides before opening.",
      ru: "На одну и ту же монету ставка фандинга на Hyperliquid (платится каждый час) часто сильно отличается от Binance, Bybit или OKX (платится раз в 4–8 часов). Мы шортим монету там, где ставка дорогая, и покупаем там, где она низкая или отрицательная. На Hyperliquid входим преимущественно лимитными заявками (maker), предварительно проверив реальную глубину стаканов на обеих биржах.",
    },
    howItEarns: {
      en: [
        "Net funding spread between the two exchanges — we receive more on one leg than we pay on the other (or collect on both legs when signs are opposite).",
        "Price-basis convergence when the exchange with high funding also trades at a temporary price premium.",
      ],
      ru: [
        "Чистая разница ставок фандинга: на одной бирже мы получаем заметно больше, чем платим на другой (а при разных знаках — получаем сразу с обеих сторон).",
        "Схождение цен между биржами, если на перегретой площадке монета временно стоила дороже.",
      ],
    },
    example: {
      en: "On Hyperliquid a token's funding is +45% APR, while on OKX it is +8% APR. We short on Hyperliquid and go long on OKX: price moves cancel out, and we earn the ~37% APR net spread.",
      ru: "На Hyperliquid фандинг по монете +45% годовых, а на OKX всего +8%. Мы открываем шорт на Hyperliquid и равный лонг на OKX: движение цены гасится, а чистая разница ~37% годовых остаётся нам.",
    },
    whenItShines: {
      en: "Whenever retail demand concentrates on one exchange (new narratives, regional hype, altcoin waves), opening wide cross-exchange funding gaps.",
      ru: "Когда спрос трейдеров скапливается на одной из бирж (новые тренды, локальный хайп, волны в альтах), создавая широкую разницу ставок между площадками.",
    },
    risksAndGuards: {
      en: "Main risks are exchange counterparty exposure, price divergence between venues, and sudden spread flips. Protected by a hard <=25% margin cap per single CEX, L2 book-vs-mark divergence checks, persistence streaks, and breakeven-days gates.",
      ru: "Главные риски — инфраструктурный риск конкретной CEX, временное расхождение цен между биржами и быстрое схлопывание спреда. Защита: лимит не более 25% маржи на одну CEX, проверка расхождения стакана и mark-цены, фильтр устойчивости спреда и контроль срока окупаемости комиссий.",
    },
  },
  cross_dex: {
    group: "carry",
    tagline: {
      en: "Arbitrages funding-rate differences between Hyperliquid and competing on-chain perpetual DEXes (Lighter, Extended, Aster, and others).",
      ru: "Зарабатывает на разнице ставок фандинга между Hyperliquid и другими децентрализованными perp-биржами (Lighter, Extended, Aster и др.).",
    },
    neutrality: {
      en: "Delta-neutral dual-leg hedge — equal long and short on the same coin across two DEXes.",
      ru: "Дельта-нейтральная двуногая позиция — равный лонг и шорт по одной монете на двух разных DEX.",
    },
    howItWorks: {
      en: "Smaller perp DEXes frequently have thinner liquidity or different trader crowds than Hyperliquid, causing their funding rates to diverge sharply. Our scanner checks live orderbooks, open interest, and real slippage across 5 DEXes every hour, opening hedged pairs only when the spread is persistent and wide enough to pay back entry and exit fees quickly.",
      ru: "На разных децентрализованных биржах сидят разные группы трейдеров и разная ликвидность, поэтому ставки фандинга по одной и той же монете часто расходятся на десятки процентов годовых. Сканер каждый час проверяет стаканы, открытый интерес и реальное проскальзывание на 5 DEX и открывает парную позицию, только если спред устойчив и быстро окупает комиссии.",
    },
    howItEarns: {
      en: [
        "Cross-DEX funding-rate spread collected continuously while both legs stay hedged.",
        "Basis convergence when an imbalanced DEX trades temporarily above or below Hyperliquid.",
      ],
      ru: [
        "Постоянная разница ставок фандинга между двумя DEX при полностью захеджированной цене.",
        "Возврат ценового базиса, если перегретая DEX временно торговалась с премией или дисконтом к Hyperliquid.",
      ],
    },
    example: {
      en: "Funding on an altcoin spikes to +60% APR on Hyperliquid while staying at +10% APR on Lighter. We short on Hyperliquid and buy on Lighter, locking in ~50% APR spread until the rates converge.",
      ru: "Фандинг по альткоину на Hyperliquid подскочил до +60% годовых, а на Lighter держится +10%. Шортим на Hyperliquid и покупаем на Lighter — забираем ~50% годовых разницы, пока ставки не выровняются.",
    },
    whenItShines: {
      en: "Altcoin rotations and incentive campaigns on rival DEXes that create persistent funding imbalances.",
      ru: "Периоды активности в альткоинах и поинт-кампании на конкурирующих DEX, которые регулярно перекашивают их ставки фандинга.",
    },
    risksAndGuards: {
      en: "Main risks are thin liquidity on smaller DEXes and wide exit spreads. Protected by minimum open-interest floors, live L2 VWAP slippage limits, adaptive book-vs-mark guards, and strict pre-payback exit discipline.",
      ru: "Главные риски — более тонкий стакан на небольших DEX и широкие спреды при выходе. Защита: минимальный порог открытого интереса, расчёт реального L2-проскальзывания, фильтр расхождения цены стакана с mark-ценой и запрет преждевременного закрытия в убыток по комиссиям.",
    },
  },
  hip3_paper: {
    group: "carry",
    tagline: {
      en: "Captures funding spreads on tokenized stocks, commodities, and indices (NVDA, MU, Gold, S&P 500) between independent builder DEXes inside Hyperliquid.",
      ru: "Зарабатывает на разнице фандинга по синтетическим акциям, золоту и индексам (NVDA, MU, Gold, S&P 500) между независимыми билдер-площадками внутри Hyperliquid.",
    },
    neutrality: {
      en: "Delta-neutral pair on the same underlying stock/asset across two Hyperliquid builders.",
      ru: "Дельта-нейтральная пара на один и тот же актив (акцию или сырьё) между двумя билдерами внутри Hyperliquid.",
    },
    howItWorks: {
      en: "Under Hyperliquid's HIP-3 standard, different builders (such as xyz, io, para) can list perpetual contracts on the same real-world stock or commodity. Because each builder has its own orderbook and crowd, funding rates often diverge. We short the expensive builder and buy the cheaper one inside Hyperliquid L1, keeping dedicated margin on each builder DEX and benefiting from Growth Mode's -90% fee discount.",
      ru: "По стандарту HIP-3 разные билдеры внутри Hyperliquid (например, xyz, io, para) могут запускать свои фьючерсы на одну и ту же акцию или товар. Стаканы у них раздельные, поэтому фандинг на один и тот же NVDA может сильно отличаться. Мы шортим дорогого билдера и покупаем дешёвого внутри Hyperliquid, держа раздельную маржу под каждую площадку и пользуясь льготными комиссиями Growth Mode (−90%).",
    },
    howItEarns: {
      en: [
        "Cross-builder funding spreads on TradFi equities and commodities, which often stay higher than crowded BTC/ETH funding.",
        "Ultra-low execution fees in HIP-3 Growth Mode (~0.3 bps maker), meaning positions pay back quickly.",
      ],
      ru: [
        "Разница фандинга на синтетические акции и сырьё — в этих активах конкуренция ниже, и ставки часто выше, чем в BTC/ETH.",
        "Сверхнизкие комиссии в режиме HIP-3 Growth Mode (порядка 0,3 bps для мейкера), благодаря чему сделки быстро окупаются.",
      ],
    },
    example: {
      en: "xyz:NVDA trades with +35% APR funding while another builder's NVDA contract is at +8% APR. We short xyz:NVDA and buy the second builder's NVDA: stock price swings cancel out while we earn the ~27% APR difference.",
      ru: "Контракт xyz:NVDA торгуется с фандингом +35% годовых, а аналогичный NVDA у другого билдера — под +8%. Шортим первый и покупаем второй: колебания акций Nvidia гасятся, а ~27% годовых разницы остаются нам.",
    },
    whenItShines: {
      en: "During US stock-market regular trading hours (RTH) around earnings, AI/tech rallies, or commodity moves when retail traders crowd into one builder.",
      ru: "В основные часы работы американского фондового рынка (отчёты компаний, ралли в ИИ/чипах или золоте), когда поток трейдеров перегревает одного из билдеров.",
    },
    risksAndGuards: {
      en: "Main risks are separate margin per builder (no cross-margin netting) and oracle price drift when stock exchanges are closed. Protected by 2x split-margin locking, tighter equity entry rules when the exchange is closed (at night only liquid US stocks with at least a 50% APR spread, on weekends a reduced size and at least 120% APR), and emergency exit if oracle divergence exceeds 35 bps.",
      ru: "Главные риски — раздельная маржа у каждого билдера (нет взаимозачёта) и разъезд оракулов, когда закрыты реальные биржи акций. Защита: двойной резерв маржи, более строгие входы по акциям, когда биржа закрыта (ночью только ликвидные акции США со спредом от 50% годовых, в выходные уменьшенный размер и от 120% годовых), плюс экстренный выход при расхождении оракулов выше 35 bps.",
    },
  },
  xsec_alpha_paper: {
    group: "alpha",
    tagline: {
      en: "Ranks the most liquid Hyperliquid coins by their 24h move (excluding BTC), buys coins that got overly beaten down, and shorts coins that spiked too fast.",
      ru: "Раз в 6 часов сравнивает самые ликвидные монеты Hyperliquid по движению за сутки (очищенному от BTC): покупает перепроданные и шортит слишком резко взлетевшие.",
    },
    neutrality: {
      en: "Dollar- and BTC-beta neutral basket — balanced long and short baskets cancel out BTC direction.",
      ru: "Долларово- и BTC-нейтральная корзина — одинаковый риск в лонгах и шортах, направление биткоина вычитается математически.",
    },
    howItWorks: {
      en: "In crypto, individual altcoins constantly overshoot over 24 hours due to emotional chasing or forced liquidations, and then give back part of that move. Every 6 hours we strip out BTC's move from the top ultra-liquid Hyperliquid coins, buy the biggest relative losers, and short the biggest relative winners with smooth volatility-adjusted weights.",
      ru: "На крипторынке отдельные альткоины регулярно «перелетают» за сутки из-за эмоций толпы или ликвидаций, а затем откатываются обратно. Каждые 6 часов стратегия очищает суточную доходность топ-ликвидных монет от движения биткоина, покупает сильнее всего просевшие относительно рынка и шортит перегретых лидеров, плавно выравнивая веса по волатильности.",
    },
    howItEarns: {
      en: [
        "Short-term mean reversion (snapback) after 24-hour retail overreactions and liquidation sweeps.",
        "Cross-basket diversification across ~15–25 liquid coins so no single token dominates PnL.",
      ],
      ru: [
        "Короткий откат цены (snapback) после суточных эмоциональных перегревов и выносов стопов.",
        "Диверсификация сразу на 15–25 ликвидных монет, благодаря чему результат не зависит от одной случайной монеты.",
      ],
    },
    example: {
      en: "BTC is flat today, Coin A pumped +14% on short-term hype while Coin B dipped -11% on a liquidation wick. We short a basket of coins like A and buy a basket like B, profiting as both cool back toward the pack.",
      ru: "Биткоин сегодня стоит на месте, монета A подскочила на +14% на эмоциях, а монета B провалилась на −11% на выносе плечей. Мы шортим корзину «перегретых» и покупаем корзину «перепроданных», зарабатывая на их возврате к рынку.",
    },
    whenItShines: {
      en: "Volatile sideways markets, post-liquidation rebounds, and choppy news weeks where spikes quickly fade.",
      ru: "Волатильный боковик, отскоки после ликвидаций и нервные новостные недели, где резкие рывки быстро затухают.",
    },
    risksAndGuards: {
      en: "Main risk is strong single-coin momentum where winners keep rallying for days. Protected by ultra-liquid filters (OI >= $5M, 24h Vol >= $5M), strict BTC-beta neutralization, turnover deadbands, and automatic leverage halving at 8% DD (halt at 12%).",
      ru: "Главный риск — сильный безоткатный тренд в отдельных монетах, когда лидеры продолжают расти несколько дней подряд. Защита: фильтр ультра-ликвидных монет (OI и объём >= $5M), обнуление BTC-беты, сглаживание оборота и авто-снижение плеча вдвое при просадке 8% (стоп на 12%).",
    },
  },
  xs_funding_shock_paper: {
    group: "alpha",
    tagline: {
      en: "Spots coins where funding suddenly jumped far above their 7-day norm, shorts the overcrowded longs, and buys coins where shorts are overcrowded.",
      ru: "Ловит монеты, где фандинг резко взлетел выше своей 7-дневной нормы: шортит переполненные лонги и покупает монеты, где толпа набилась в шорты.",
    },
    neutrality: {
      en: "Dollar- and BTC-beta neutral basket across top-30 liquid Hyperliquid coins (LIQ30).",
      ru: "Долларово- и BTC-нейтральная корзина по топ-30 ликвидным монетам Hyperliquid (LIQ30).",
    },
    howItWorks: {
      en: "Every hour we compare each liquid coin's fresh 8-hour funding rate against its calm 7-day average. When a coin's funding suddenly explodes upward, it means leveraged buyers just piled in late; when it plunges deeply negative, late shorts just piled in. We smoothly tilt short the overheated coins and long the under-owned coins using low-turnover EMA weights.",
      ru: "Каждый час стратегия сравнивает свежий 8-часовой фандинг каждой ликвидной монеты с её спокойным средним за 7 дней. Резкий скачок фандинга вверх означает, что в монету только что набилась толпа покупателей с плечами; резкий провал вниз — что набились поздние шорты. Алгоритм плавно шортит перегретые монеты и покупает перепроданные, обновляя веса мягко без лишней суеты.",
    },
    howItEarns: {
      en: [
        "Double tailwind: collects net positive funding from crowded leveraged traders while also profiting when overcrowded positions unwind.",
        "Calm hourly EMA rebalancing keeps trading fees tiny while staying responsive to fresh funding shocks.",
      ],
      ru: [
        "Двойной заработок: мы одновременно получаем фандинг от перегретой толпы И зарабатываем на откате цены, когда лишние плечи начинают закрываться.",
        "Плавное сглаживание весов (EMA) удерживает торговые комиссии на минимальном уровне.",
      ],
    },
    example: {
      en: "Normally a coin's funding sits around +10% APR, then jumps to +85% APR over 8 hours while another liquid coin drops to -35% APR. We short the +85% coin and buy the -35% coin, earning funding immediately plus reversion as crowds exit.",
      ru: "Обычно фандинг монеты держится около +10% годовых, но за 8 часов взлетает до +85%, а по другой ликвидной монете падает до −35%. Шортим первую и покупаем вторую: сразу капает фандинг, а затем толпа сбрасывает плечи.",
    },
    whenItShines: {
      en: "Active perp markets with frequent crowd sentiment swings, narrative rotations, and post-crash funding dislocations.",
      ru: "Активный рынок перпов с частыми всплесками эмоций, ротацией тем и резкими перекосами фандинга после движений рынка.",
    },
    risksAndGuards: {
      en: "Main risk is a prolonged mania where extreme funding persists while price keeps squeezing higher. Protected by basket diversification across 20–30 coins, per-coin cap (<=1% OI), BTC-beta neutralization, and drawdown leverage scaling (8% half / 12% halt).",
      ru: "Главный риск — затяжная мания, когда монета продолжает сквизить вверх даже при огромном фандинге. Защита: широкая корзина из 20–30 монет, лимит не более 1% открытого интереса на монету, нейтрализация BTC-беты и авто-снижение риска при просадке 8% (стоп на 12%).",
    },
  },
  xs_session_vol_paper: {
    group: "alpha",
    tagline: {
      en: "Buys liquid coins seeing persistent US-hours demand and fresh volume inflows while shorting fading coins — independent of our reversal and funding strategies.",
      ru: "Покупает ликвидные монеты со стабильным спросом в американскую торговую сессию и притоком объёма, шортит затухающие монеты — работает независимо от отката и фандинга.",
    },
    neutrality: {
      en: "Dollar- and BTC-beta neutral basket across top-30 liquid Hyperliquid coins (LIQ30).",
      ru: "Долларово- и BTC-нейтральная корзина по топ-30 ликвидным монетам Hyperliquid (LIQ30).",
    },
    howItWorks: {
      en: "Combines two institutional flow signals 50/50: (1) 14-day relative price strength specifically during US market hours (13:00–21:00 UTC, when institutional desks and ETF flows are most active), stripped of BTC moves; and (2) 12-hour trading volume surging above each coin's 7-day baseline in the direction of price. Because this is a momentum/flow strategy, it naturally offsets our mean-reversion engines.",
      ru: "Объединяет 50/50 два сигнала реального потока денег: (1) устойчивый рост монеты именно в активные американские часы (13:00–21:00 UTC, когда работают крупные фонды и ETF-потоки) за последние 14 дней без учёта BTC; и (2) резкий приток торгового объёма за 12 часов относительно недельной нормы. Поскольку это стратегия следования за потоком, она отлично уравновешивает наши стратегии отката.",
    },
    howItEarns: {
      en: [
        "Captures multi-day institutional accumulation and volume breakouts that continue across sessions.",
        "Low correlation to mean-reversion and carry sleeves — often profits during trending rotations when reversal strategies pause.",
      ],
      ru: [
        "Зарабатывает на многодневном притоке крупного капитала и пробоях с подтверждением реальным объёмом.",
        "Почти не коррелирует со стратегиями отката и фандинга — часто приносит прибыль именно в трендовых фазах, когда откат стоит на месте.",
      ],
    },
    example: {
      en: "For two weeks, institutional buyers consistently bid up SOL and LINK during New York hours on 2x normal volume, while quiet laggards bleed lower. We hold long the inflow leaders and short the fading coins with zero net BTC exposure.",
      ru: "Две недели подряд в часы Нью-Йорка крупные покупатели стабильно подбирают пару сильных монет на двойном объёме, пока слабые монеты тихо сползают. Мы держим лонг лидеров притока и шорт слабых, оставаясь нейтральными к курсу биткоина.",
    },
    whenItShines: {
      en: "Trending dispersions, institutional rotation weeks, and macro sessions where real capital enters selected leaders.",
      ru: "Трендовые расхождения между монетами и недели институциональной ротации, когда реальный капитал перетекает в отдельных лидеров.",
    },
    risksAndGuards: {
      en: "Main risk is sudden momentum-crash reversals during acute panic spikes. Protected by slow hourly EMA smoothing (0.04), Deribit BTC DVOL spike throttling (0.40x when DVOL >= 65 or +12%/24h), strict LIQ30 liquidity & OI caps, BTC-beta neutralization, and drawdown governors (8% half / 12% halt).",
      ru: "Главный риск — резкий разворот трендовых лидеров во время внезапной паники на рынке. Защита: медленное плавное обновление весов (EMA 0,04), авто-тормоз при скачке волатильности BTC DVOL на Deribit (0,40× при DVOL >= 65 или +12%/24ч), строгий фильтр ликвидности LIQ30, обнуление BTC-беты и защитное снижение плеча при просадке 8% (стоп на 12%).",
    },
  },
  xs_clv_pressure_paper: {
    group: "alpha",
    tagline: {
      en: "Measures where hourly candles persistently close inside their high-low range over 14 days — buying coins showing steady intrabar accumulation and shorting coins fading into their lows.",
      ru: "Измеряет, где часовые свечи систематически закрываются внутри своего диапазона за 14 дней — покупает монеты со стабильным выкупом просадок и шортит монеты с постоянным давлением продавцов.",
    },
    neutrality: {
      en: "Dollar- and BTC-beta neutral basket across top-30 liquid Hyperliquid coins (LIQ30), with post-deadband neutrality projection (|net_delta| <= 2.5%).",
      ru: "Долларово- и BTC-нейтральная корзина по топ-30 ликвидным монетам Hyperliquid (LIQ30) с проверкой нейтральности после deadband (|net_delta| <= 2,5%).",
    },
    howItWorks: {
      en: "For each closed hourly bar, Close Location Value (CLV = (2*C - H - L) / (H - L)) tells us whether buyers controlled the close near the high (+1) or sellers pushed it to the low (-1). Averaged causally across 14 days (336 hours), this microstructure order-flow pressure factor runs almost orthogonally to 24h return reversal and funding shocks.",
      ru: "Для каждой закрытой часовой свечи показатель CLV = (2*Close − High − Low) / (High − Low) показывает, кто выиграл час: покупатели у максимума (+1) или продавцы у минимума (−1). Усреднение за 14 дней (336 часов) выделяет устойчивый микроструктурный спрос, почти не коррелирующий с 24-часовым откатом и фандингом.",
    },
    howItEarns: {
      en: [
        "Captures slow institutional absorption and persistent intrabar buying pressure that standard close-to-close return factors miss.",
        "Smooth EMA(0.03) weights keep turnover tiny while diversifying the cross-sectional alpha book.",
      ],
      ru: [
        "Ловит медленное накопление позиций и постоянный выкуп внутри часа, который не виден в обычных доходностях по ценам закрытия.",
        "Плавные веса EMA(0,03) удерживают оборот и комиссии минимальными, усиливая диверсификацию корзины.",
      ],
    },
    example: {
      en: "Two liquid coins both stay flat over a week, but Coin A repeatedly gets bought up off its hourly lows (CLV +0.35) while Coin B repeatedly gets sold down from its highs (CLV -0.35). We go long Coin A and short Coin B without taking BTC market direction.",
      ru: "Две ликвидные монеты за неделю почти не изменились в цене, но Монету А каждый час выкупают с минимумов (CLV +0,35), а Монету Б постоянно сливают с максимумов (CLV −0,35). Мы открываем лонг А и шорт Б без риска на направление рынка.",
    },
    whenItShines: {
      en: "Sideways accumulation phases, quiet rotational markets, and multi-week institutional positioning shifts.",
      ru: "Боковые фазы накопления, спокойная ротация ликвидности и многонедельное перестроение позиций крупных игроков.",
    },
    risksAndGuards: {
      en: "Main risk is sudden order-flow regime flips during sharp macro shocks. Protected by 14-day causal smoothing, LIQ30 liquidity & OI caps (<=1% OI), strict BTC-beta neutralization, post-deadband neutrality guard, and drawdown brakes (8% half / 12% halt).",
      ru: "Главный риск — резкая смена потока заявок при макрошоках. Защита: 14-дневное сглаживание, фильтр ликвидности LIQ30 (не более 1% OI на монету), обнуление BTC-беты, контроль дельты после deadband и авто-тормоз при просадке 8% (стоп на 12%).",
    },
  },
  xs_funding_vr_paper: {
    group: "alpha",
    tagline: {
      en: "Combines how loosely a coin's funding follows its own price (30 days) with a 14-day test of trend persistence (Lo-MacKinlay Variance Ratio) — little correlated with short-term reversal.",
      ru: "Объединяет два признака: насколько фандинг монеты расходится с её собственной ценой (30 дней) и насколько устойчиво её движение (14 дней, Variance Ratio) — фактор мало связан с суточным откатом.",
    },
    neutrality: {
      en: "Dollar- and BTC-beta neutral basket across liquid Hyperliquid coins (open interest from $6M, daily volume from $5M, usually about 20 coins), with post-deadband neutrality projection (|net_delta| <= 2.5%).",
      ru: "Долларово- и BTC-нейтральная корзина по ликвидным монетам Hyperliquid (открытый интерес от $6M, оборот от $5M в день, обычно около 20 монет) с контролем нейтральности после deadband (|net_delta| <= 2,5%).",
    },
    howItWorks: {
      en: "Blends 50/50: (1) the 30-day link between a coin's 8-hour move without BTC and its funding: we buy coins that rise without their funding rising, and short coins whose funding jumps together with the price; and (2) a 14-day Lo-MacKinlay Variance Ratio over 4h and 8h horizons (separating mean-reverting noise from persistent trending coins). Known weakness: the EMA(0.025) smoothing holds on to old positions when most coins sit at their limit, so the book can differ a lot from today's signal. A shadow book without this flaw runs next to it.",
      ru: "Смешивает 50/50: (1) связь 8-часового движения монеты без учёта BTC с её фандингом за 30 дней: покупаем монеты, которые растут без роста фандинга, и шортим те, где фандинг прыгает вместе с ценой; (2) 14-дневный Variance Ratio (горизонты 4ч и 8ч), отделяющий шумный откат от устойчивого движения. Известная слабость: сглаживание EMA(0,025) держится за старые позиции, когда большинство монет стоит на лимите, поэтому корзина может сильно отличаться от сегодняшнего сигнала. Рядом работает теневая книга без этого дефекта.",
    },
    howItEarns: {
      en: [
        "Meant to earn when moves backed by spot demand last longer than moves driven by leveraged perp chasers. The result comes from price moves, not from funding payments.",
        "Near-zero correlation to both 24h reversal and intraday session momentum, lowering total portfolio volatility.",
      ],
      ru: [
        "Рассчитана на то, что рост на спросе живёт дольше, чем рост на плечах трейдеров перпов. Результат даёт движение цен, а не выплаты фандинга.",
        "Почти нулевая корреляция с 24-часовым откатом и дневным импульсом — снижает общую волатильность портфеля.",
      ],
    },
    example: {
      en: "Every rally of Coin X this month came with a jump in its funding, and the price kept falling back. Coin Y climbs steadily while its funding stays flat. We short X and buy Y. Half of the closed positions last less than a day, a few last for weeks.",
      ru: "Каждый рост Монеты X за месяц шёл вместе со скачком фандинга, и цена откатывалась. Монета Y растёт ровно, а её фандинг не меняется. Алгоритм держит шорт X и лонг Y. Половина закрытых позиций живёт меньше суток, некоторые — неделями.",
    },
    whenItShines: {
      en: "Weeks when funding diverges widely between coins and prices drift slowly. In the replay most of the profit came from the second half of 2026, so it is not an all-weather strategy.",
      ru: "Недели, когда фандинг сильно расходится между монетами, а цены движутся спокойно. В проверке на истории большая часть прибыли пришлась на вторую половину 2026 года, так что всепогодной её не назвать.",
    },
    risksAndGuards: {
      en: "The edge is not proven yet: the result depends on the launch date. Trading costs about 14% of capital a year (December 2026). The main market risk is a multi-week crowded squeeze on negative-funding laggards. Protected by volatility-scaled weights, slow EMA(0.025) rebalancing, liquidity caps, BTC-beta neutralization, post-deadband neutrality guard, and drawdown brakes (8% half / 12% halt).",
      ru: "Преимущество пока не доказано: результат зависит от даты запуска. Торговые издержки — около 14% капитала в год (декабрь 2026). Главный рыночный риск — затяжной шорт-сквиз в отстающих монетах. Защита: веса с поправкой на волатильность, медленный EMA(0,025), фильтр ликвидности, обнуление BTC-беты, контроль дельты после deadband и авто-тормоз при просадке 8% (стоп на 12%).",
    },
  },
  boros_paper: {
    group: "hedge",
    tagline: {
      en: "Swaps unpredictable floating perp funding for a guaranteed fixed rate on Pendle Boros whenever the fixed rate is mispriced versus realistic funding expectations.",
      ru: "Меняет непредсказуемый плавающий фандинг на фиксированную ставку через Pendle Boros (как фиксированная ипотека вместо плавающей), когда рынок ошибается в оценке будущей ставки.",
    },
    neutrality: {
      en: "Rate-spread neutral (hedged against perp funding) — currently Sandbox (0% Autopilot weight until >=15 proven closed trades).",
      ru: "Нейтральна к цене актива (торгует разницей фиксированной и плавающей ставок) — пока в Песочнице (0% веса в Автопилоте до набора >=15 закрытых сделок).",
    },
    howItWorks: {
      en: "On Pendle Boros, traders buy and sell Yield Units (YU) that turn floating perpetual funding into a fixed APR until a maturity date (10–60 days). When Boros offers a fixed rate far above what funding realistically pays (or far below it), we lock that rate and hold the offsetting perp hedge until maturity so the gap settles directly into realized profit.",
      ru: "На Pendle Boros торгуются контракты (YU), позволяющие зафиксировать ставку фандинга на срок от 10 до 60 дней. Если рынок Boros готов заплатить нам фиксированную ставку заметно выше реального ожидаемого фандинга (или продаёт её слишком дёшево), мы открываем контракт с хеджем на перпе и держим до экспирации, забирая разницу.",
    },
    howItEarns: {
      en: [
        "Fixed-vs-floating rate spread locked in until contract maturity (hold-to-maturity settlement).",
        "High capital efficiency on margin because Boros only locks margin proportional to rate exposure, not full coin price.",
      ],
      ru: [
        "Чистая разница между зафиксированной ставкой Boros и фактическим фандингом, который сложится к дате экспирации.",
        "Высокая эффективность капитала: под ставочный своп блокируется маржа только под колебания ставки, а не под полную цену монеты.",
      ],
    },
    example: {
      en: "Gate ETH perpetual funding has averaged ~2% APR, while Boros lets us lock +5% fixed APR for 20 days. We sell the fixed rate on Boros and hedge floating funding, collecting the ~3% rate spread on maturity.",
      ru: "Фандинг ETH на Gate держится около 2% годовых, а на Boros можно зафиксировать +5% на 20 дней вперёд. Мы фиксируем +5% и хеджируем плавающую ставку — разница около 3% годовых оседает в прибыли к дате расчёта.",
    },
    whenItShines: {
      en: "When speculators overpay for fixed-rate hedges (pushing Boros implied APR well above 14-day realized funding) on liquid 10–60 day maturities.",
      ru: "Когда спекулянты переплачивают за фиксацию ставки (и ставка Boros заметно отрывается от реального фандинга) на ликвидных сроках 10–60 дней.",
    },
    risksAndGuards: {
      en: "Main risks are funding regimes jumping higher after we lock fixed, thin Boros orderbooks, and settlement/hedge fees. Protected by exact on-chain margin math (3x safety buffer), real L2 VWAP & settlement fee accounting, 2.5% catastrophic NAV stop, and Sandbox isolation until >=15 closed trades prove positive.",
      ru: "Главные риски — резкий взлёт реального фандинга после фиксации, узкие стаканы Boros и комиссии за расчёт/хедж. Защита: точный ончейн-расчёт маржи с 3× запасом, учёт реального стакана L2 и всех комиссий, стоп на −2,5% NAV и изоляция в Песочнице до подтверждения статистики на 15+ закрытых сделках.",
    },
  },
  micro_alpha_paper: {
    group: "alpha",
    tagline: {
      en: "Hunts brief, predictable price distortions right around Hyperliquid's hourly :00 funding payout when extreme funding triggers quick trader exits.",
      ru: "Ловит короткие предсказуемые перекосы цены прямо вокруг ежечасной выплаты фандинга (в :00), когда экстремальная ставка заставляет трейдеров массово закрывать позиции.",
    },
    neutrality: {
      en: "BTC/ETH beta-hedged short-duration trades (held for minutes around :00, not days).",
      ru: "Короткие сделки (удерживаются минуты вокруг :00) с автоматическим хеджем по бете BTC/ETH.",
    },
    howItWorks: {
      en: "Every hour on the dot (:00 UTC), Hyperliquid settles funding. When a liquid coin has extreme funding, leveraged traders rush to dodge the fee or close right after the payout, creating a sharp micro-reversion between :56:30 and :15:00. We enter right before :00 with a BTC/ETH beta hedge and exit within 15 minutes with tight intrahour stops.",
      ru: "Ровно в :00 каждого часа на Hyperliquid происходит списание и выплата фандинга. Когда по ликвидной монете ставка экстремальна, часть трейдеров спешно выходит до или сразу после выплаты, создавая короткий импульс между :56:30 и :15:00. Алгоритм входит прямо перед :00 с бета-хеджем на BTC/ETH и выходит в течение 15 минут по чётким стопам.",
    },
    howItEarns: {
      en: [
        "Fast post-settlement price snapback plus collecting the hourly funding payout on extreme-rate coins.",
        "Minimal market exposure time — capital sits safely in reserve 80%+ of the day.",
      ],
      ru: [
        "Быстрый откат цены сразу после выплаты фандинга плюс сама почасовая выплата по экстремальной ставке.",
        "Минимальное время в рынке — большую часть суток деньги спокойно лежат в резерве под процентом.",
      ],
    },
    example: {
      en: "At 13:56 UTC a liquid altcoin shows +650% annualized funding, about 7.4 bps for the hour. That pays the fees of the coin and of its BTC/ETH hedge, so we short it with the hedge, collect the 14:00 payout, and close 10 minutes later as crowded longs trim exposure. At +180% the payout would not cover the fees, and the trade is skipped.",
      ru: "В 13:56 UTC по ликвидной монете фандинг достиг +650% годовых, это около 7,4 б.п. за час. Этого хватает на комиссии самой монеты и хеджа на BTC/ETH, поэтому мы открываем шорт с хеджем, получаем выплату в 14:00 и через 10 минут закрываем сделку на откате. При +180% выплата не покрыла бы комиссии, и сделка пропускается.",
    },
    whenItShines: {
      en: "Volatile sessions with extreme positive funding on liquid mid-cap coins. One payout has to cover all fees, so the rate must exceed about 440% APR for a coin with a beta of 0.5 and 960% for a beta of 2.5. Such hours are rare: the book can go weeks without a trade, with its money in the reserve.",
      ru: "Оживлённые сессии с экстремальным положительным фандингом на ликвидных монетах. Одна выплата должна покрыть все комиссии, поэтому ставка нужна выше примерно 440% годовых для монеты с бетой 0,5 и 960% для беты 2,5. Такие часы редки: книга может неделями не торговать, деньги в это время лежат в резерве.",
    },
    risksAndGuards: {
      en: "Main risk is entering illiquid coins where slippage eats the 15-minute move or holding through a short squeeze. Protected by strict open-interest minimums ($5M+), exact :56:30 cron alignment, BTC/ETH beta hedge, and hard intrahour stop-losses.",
      ru: "Главный риск — проскальзывание в тонком стакане или резкий вынос против позиции за эти 15 минут. Защита: строгий фильтр открытого интереса (от $5M), точная синхронизация входа к :56:30, бета-хедж по BTC/ETH и жёсткие внутричасовые стопы.",
    },
  },
  crisis_cta: {
    group: "hedge",
    tagline: {
      en: "A small trend-following sleeve that rides big multi-week market crashes or rallies — acting as an airbag when market-neutral strategies face sudden stress.",
      ru: "Небольшой трендовый рукав («подушка безопасности»): встаёт по сильному многонедельному движению рынка и зарабатывает на затяжных обвалах или ралли, прикрывая остальной портфель.",
    },
    neutrality: {
      en: "Intentionally directional (trend-following), strictly capped to a small slice of Autopilot capital.",
      ru: "Намеренно направленная (трендовая) стратегия, но жёстко ограничена небольшой долей от капитала Автопилота.",
    },
    howItWorks: {
      en: "Unlike our market-neutral sleeves, Crisis-CTA looks at multi-week time-series momentum across major crypto and RWA assets. When a clear downtrend or uptrend develops, it sizes positions inversely to each asset's volatility so calm and volatile assets carry equal risk. If a coin gets oversold with deeply negative funding, a built-in squeeze guard automatically cuts the short.",
      ru: "В отличие от нейтральных стратегий, Crisis-CTA отслеживает устойчивые многонедельные тренды по крупным криптоактивам. Когда начинается сильное направленное движение (например, затяжной обвал), стратегия встаёт по тренду, подбирая размер позиции обратно пропорционально волатильности. Если рынок слишком перепродан и фандинг ушёл в глубокий минус, защитный фильтр автоматически урезает шорт от сквиза.",
    },
    howItEarns: {
      en: [
        "Sustained directional trends — especially sharp multi-week crypto drawdowns where short positions surge in value.",
        "Portfolio-level protection: its gains tend to arrive exactly when carry or mean-reversion sleeves experience stress.",
      ],
      ru: [
        "Сильные многонедельные тренды — особенно затяжные падения крипторынка, где трендовые шорты дают крупную прибыль.",
        "Защита всего портфеля: наибольший плюс часто приходит именно в те дни, когда рыночно-нейтральные стратегии испытывают стресс.",
      ],
    },
    example: {
      en: "BTC and major altcoins break downward for two straight weeks. While funding dries up on carry sleeves, Crisis-CTA holds volatility-sized shorts and adds protective profit to the Autopilot.",
      ru: "Биткоин и крупные альткоины падают две недели подряд. Пока фандинг в кэри-стратегиях падает до минимумов, Crisis-CTA держит трендовые шорты и перекрывает просадку остальных рукавов.",
    },
    whenItShines: {
      en: "Big macro selloffs, prolonged bear legs, or clean multi-week breakout rallies.",
      ru: "Крупные макро-обвалы, затяжные медвежьи тренды или чистые многонедельные ралли без сильной пилы.",
    },
    risksAndGuards: {
      en: "Main risk is whipsaw losses in choppy sideways markets and sudden short squeezes. Protected by volatility targeting, a hard portfolio weight cap inside Autopilot, and the -3σ funding squeeze haircut.",
      ru: "Главный риск — «пила» в боковике (ложные сигналы туда-сюда) и резкие шорт-сквизы. Защита: таргетирование волатильности, жёсткий потолок веса внутри Автопилота и автоматическое урезание шорта при −3σ сквиз-сигнале.",
    },
  },
  hyperevm_yield_stack: {
    group: "reserve",
    tagline: {
      en: "The largest position of the fund: stablecoin yield, mostly fixed-rate Pendle PTs of several issuers on Ethereum, Monad and Arbitrum. The main risk is an issuer's stablecoin losing its peg.",
      ru: "Самая большая позиция фонда: доходность стейблкоинов, в основном Pendle PT с фиксированной ставкой от нескольких эмитентов в сетях Ethereum, Monad и Arbitrum. Главный риск: обесценивание стейблкоина эмитента.",
    },
    neutrality: {
      en: "No bet on BTC or altcoin prices. It is not risk-free: the money is in the dollar tokens of separate issuers, not in USDC.",
      ru: "Не зависит от цены BTC и альткоинов. Но это не безрисковые деньги: они лежат в долларовых токенах отдельных эмитентов, а не в USDC.",
    },
    howItWorks: {
      en: `The fund keeps ${STACK_WEIGHT} of its capital here. A Pendle PT works like a zero-coupon bond: the fund buys it below par and receives the issuer's stablecoin at par on the maturity date, so the rate is fixed at entry. Until that date the PT has a market price, which moves with the market rate and with the price of the stablecoin. A smaller part earns a floating rate and has no maturity date (Liminal's LIMUSD on HyperEVM). The rules also allow staked HYPE hedged with a short; the stack held none on 25 December 2026. A lot is swapped for a better rate only when the extra yield repays the cost within 14 days, and the money of a matured PT is invested again.`,
      ru: `Фонд держит здесь ${STACK_WEIGHT} капитала. Pendle PT устроен как бескупонная облигация: фонд покупает его дешевле номинала и в дату погашения получает стейблкоин эмитента по номиналу, поэтому ставка известна уже при покупке. До этой даты у PT есть рыночная цена, она меняется вместе со ставками и с ценой стейблкоина. Меньшая часть приносит плавающую ставку без срока погашения (LIMUSD от Liminal в сети HyperEVM). Правила разрешают и стейкинг HYPE с хеджем шортом, но 25 декабря 2026 года его в стеке не было. Ради более высокой ставки лот меняют, только если прибавка окупает перекладку за 14 дней, а деньги из погашенного PT вкладываются снова.`,
    },
    howItEarns: {
      en: [
        "The discount of a PT to par: a fixed rate if the PT is held to maturity.",
        "The floating yield of the issuers' dollar tokens, which they earn on hedged basis trades and loans.",
      ],
      ru: [
        "Скидка PT к номиналу: фиксированная ставка, если держать PT до погашения.",
        "Плавающая доходность долларовых токенов: эмитенты зарабатывают её на захеджированном базисе и займах.",
      ],
    },
    example: {
      en: "On 25 December 2026 the stack held four Pendle PTs: sUSDx 44%, strUSD 32%, sUSDai 13% and siUSD 1%, bought at 7–13% a year and maturing between January and March 2027. The remaining 11% was in LIMUSD at about 10% a year. The current lots are listed on the page of this strategy.",
      ru: "25 декабря 2026 года в стеке было четыре Pendle PT: sUSDx 44%, strUSD 32%, sUSDai 13% и siUSD 1%. Они куплены под 7–13% годовых и погашаются с января по март 2027 года. Ещё 11% лежало в LIMUSD примерно под 10% годовых. Текущие лоты показаны на странице этой стратегии.",
    },
    whenItShines: {
      en: "While these dollar tokens hold their peg and pay more than Tier-0 lending.",
      ru: "Пока эти долларовые токены держат курс и платят больше, чем лендинг Tier-0.",
    },
    risksAndGuards: {
      en: `The main risk is a depeg: a PT pays in the issuer's stablecoin, and the Pendle rate does not show that the coin has lost value. The price of the coins behind the PTs is checked every ${guards.issuer_reading_minutes} minutes: below ${NO_BUY} the fund buys no more, below ${STOP} twice in a row it sells the lot. A sudden crash is faster than this stop, and LIMUSD has no independent price to check. What limits the loss then is the cap per issuer: 20% of the fund, 5% for the credit-backed USD.AI. Selling a PT before maturity is not free: on 24 December 2026 the largest lot would have sold about 1% below its value, and in an emptier pool the loss is much larger. A smart-contract failure of Pendle or an issuer is not covered by any guard.`,
      ru: `Главный риск: депег, то есть обесценивание стейблкоина. PT погашается стейблкоином эмитента, а по ставке Pendle не видно, что этот стейблкоин подешевел. Цену стейблкоинов под PT проверяем раз в ${guards.issuer_reading_minutes} минут: ниже ${NO_BUY} фонд не докупает, ниже ${STOP} дважды подряд продаёт лот. Мгновенный обвал быстрее этого стопа, а у LIMUSD нет независимой цены для проверки. Тогда потерю ограничивает только лимит на эмитента: 20% фонда, для кредитного USD.AI 5%. Продажа PT до погашения платная: 24 декабря 2026 года самый большой лот продался бы примерно на 1% дешевле своей оценки, а в опустевшем пуле потеря намного больше. От сбоя смарт-контракта Pendle или эмитента защиты нет.`,
    },
  },
  tier0_lending_reserve: {
    group: "reserve",
    tagline: {
      en: "Our instant-access «checking account with interest»: parks free stablecoins in audited Morpho/Felix/HyperLend markets so cash earns steady yield while ready to deploy in minutes.",
      ru: "«Счёт с процентом на остаток» мгновенной ликвидности (T+0): свободные стейблкоины лежат в проверенных лендинг-пулах (Morpho, Felix, HyperLend), принося стабильный процент и оставаясь доступными в любой момент.",
    },
    neutrality: {
      en: "100% USD-stable, zero directional exposure, instant withdrawal (T+0).",
      ru: "100% в стейблкоинах, нулевая зависимость от рынка, мгновенный вывод (T+0).",
    },
    howItWorks: {
      en: "Whenever active trading strategies do not need 100% of their capital as margin, free stablecoins are automatically swept into high-liquidity overcollateralized lending markets (such as Morpho feUSD). The moment a strategy spots a profitable trade, funds are immediately available.",
      ru: "Пока активные стратегии не используют весь капитал под маржу, свободные стейблкоины автоматически переводятся в надёжные лендинг-пулы с избыточным залогом (например, Morpho feUSD). Как только появляется выгодная сделка — деньги мгновенно возвращаются в работу.",
    },
    howItEarns: {
      en: [
        "Continuous borrowing interest paid by overcollateralized DeFi borrowers (~5–7% APR baseline).",
        "Eliminates 0% idle-cash drag between trades across the entire desk.",
      ],
      ru: [
        "Постоянный процент от заёмщиков в DeFi-лендинге с избыточным обеспечением (ориентир ~5–7% годовых).",
        "Убирает простой денег под 0% между сделками по всему деску.",
      ],
    },
    example: {
      en: "Stat-Arb has no active pairs today, so its $100k sits in Morpho feUSD at 6.55% APR, earning ~$18/day risk-controlled base yield until the next pair signal fires.",
      ru: "Сегодня у Стат-арбитража нет открытых пар, поэтому его $100 000 лежат в Morpho feUSD под 6,55% годовых и приносят ~$18 в день до появления следующего сигнала.",
    },
    whenItShines: {
      en: "Always — forms the reliable floor underneath the portfolio and buffers margin needs during volatility.",
      ru: "Всегда — формирует надёжный «пол» доходности портфеля и служит мгновенным запасом маржи при скачках рынка.",
    },
    risksAndGuards: {
      en: "Main risks are pool utilization hitting 95%+ (temporary withdrawal delay) or stablecoin depeg. Protected by automatic utilization gates (skipping pools above ~88–90% utilization), TVL minimums, and multi-pool diversification.",
      ru: "Главные риски — перегрузка пула выше 95% (временная задержка вывода) или отвязка стейблкоина. Защита: автоматический пропуск перегруженных пулов (выше ~88–90% утилизации), минимальный TVL и распределение по разным пулам.",
    },
  },
  hlp_savings_reserve: {
    group: "reserve",
    tagline: {
      en: "Capped allocation to Hyperliquid's native community market-making and liquidation vault — earns exchange-wide trader flow fees with a 4-day withdrawal lockup.",
      ru: "Ограниченная доля резерва в родном маркет-мейкинговом хранилище Hyperliquid (HLP): зарабатывает на спреде и комиссиях ликвидаций всей биржи, но имеет 4-дневный замок на вывод.",
    },
    neutrality: {
      en: "Mostly market-neutral over time, but temporarily absorbs trader inventory during violent crashes.",
      ru: "В среднем нейтральна на длинном горизонте, но во время резких обвалов временно принимает на себя позиции трейдеров.",
    },
    howItWorks: {
      en: "HLP provides liquidity across Hyperliquid's orderbooks and acts as the exchange's backstop liquidator. Depositors earn a share of bid-ask spread capture and liquidation fees. Because every deposit locks for 96 hours (4 days), our Autopilot strictly tracks unlock tranches and caps total HLP share so capital never gets trapped.",
      ru: "Хранилище HLP выставляет котировки в стаканах Hyperliquid и выступает страховым ликвидатором биржи. Вкладчики получают долю от заработанного спреда и комиссий ликвидаций. Поскольку каждый депозит блокируется на 96 часов (4 дня), Автопилот ведёт точный учёт траншей разблокировки и ограничивает долю HLP, чтобы не сковывать капитал.",
    },
    howItEarns: {
      en: [
        "Share of Hyperliquid market-making spread capture across hundreds of perpetual markets.",
        "Liquidation backstop fees during high-volatility sessions.",
      ],
      ru: [
        "Доля прибыли от маркет-мейкинга в стаканах сотен фьючерсных рынков Hyperliquid.",
        "Комиссии и скидки при ликвидации перегруженных позиций трейдеров.",
      ],
    },
    example: {
      en: "During a busy trading month, HLP earns ~9–15% annualized from retail order flow; we hold a capped reserve tranche as a benchmark yield booster.",
      ru: "В активный месяц HLP приносит ~9–15% годовых на потоке сделок всей биржи — мы держим в нём строго ограниченную долю резерва.",
    },
    whenItShines: {
      en: "High-volume, two-way retail trading sessions where HLP collects spreads without taking one-sided inventory shocks.",
      ru: "Высокообъёмные двусторонние торги, когда HLP собирает спред с обеих сторон без односторонних шоков.",
    },
    risksAndGuards: {
      en: "Main risks are 4-day withdrawal lockups and rare toxic-inventory hits during exchange-wide squeezes/manipulations. Protected by hard Autopilot weight caps, tranche lockup accounting, and live H5 HLP-inventory monitoring.",
      ru: "Главные риски — 4-дневная блокировка вывода и редкие убытки на манипуляциях/сквизах тонких монет. Защита: жёсткий потолок веса в Автопилоте, потраншевый учёт разблокировки и 15-минутный мониторинг перекоса инвентаря HLP (H5).",
    },
  },
  mm_paper_queue: {
    group: "sandbox",
    tagline: {
      en: "Quotes passive buy and sell limit orders on both sides of the book to capture the bid-ask spread — isolated in Sandbox (0% weight) while validating real fill economics.",
      ru: "Выставляет пассивные лимитные заявки на покупку и продажу по обе стороны стакана, чтобы зарабатывать на спреде — сейчас в Песочнице (0% веса) на обкатке экономики исполнений.",
    },
    neutrality: {
      en: "Inventory-neutral (strict $100/coin cap, continuously skews quotes back to flat).",
      ru: "Инвентарно-нейтральна (жёсткий лимит инвентаря на монету, котировки постоянно сдвигаются так, чтобы закрыть остаток в ноль).",
    },
    howItWorks: {
      en: "Uses the classic Avellaneda–Stoikov quoting math upgraded with a fast pure-NumPy T-KAN microprice predictor (<10 µs per tick) and a Deribit BTC DVOL crash guard. The simulator models real queue priority and 5-second post-fill adverse selection (measuring whether price immediately ran against us after a fill), focusing on HIP-3 Growth Mode where maker fees drop by 90%.",
      ru: "Использует классическую модель котирования Авельянеды–Стойкова, усиленную сверхбыстрым прогнозом микроцены T-KAN (<10 микросекунд на тик) и защитой от обвалов по индексу волатильности Deribit DVOL. Симулятор честно моделирует очередь в стакане и проверяет, не пошла ли цена против нас в первые 5 секунд после сделки, делая упор на рынки HIP-3 Growth Mode с комиссией ниже на 90%.",
    },
    howItEarns: {
      en: [
        "Captures the bid-ask spread whenever passive buy and sell quotes both get filled on calm books.",
        "Avoids toxic sweeps by shifting quotes with T-KAN short-term orderbook pressure and widening spreads during volatility spikes.",
      ],
      ru: [
        "Зарабатывает спред между лучшей покупкой и продажей, когда обе пассивные заявки исполняются на спокойном стакане.",
        "Отсекает «токсичный» поток с помощью краткосрочного прогноза T-KAN и расширяет спред при всплесках волатильности.",
      ],
    },
    example: {
      en: "On a HIP-3 Growth Mode market with a 4.5 bps half-spread and 0.3 bps maker fee, our quote buys at the bid and sells at the ask seconds later, pocketing ~4 bps net if price stays steady.",
      ru: "На рынке HIP-3 Growth Mode с полуспредом 4,5 bps и комиссией мейкера 0,3 bps мы покупаем по лучшей цене спроса и через секунды продаём по цене предложения, оставляя ~4 bps чистыми.",
    },
    whenItShines: {
      en: "Calm, wide-spread Growth Mode markets with steady two-way flow where half-spread comfortably beats maker fees plus adverse selection.",
      ru: "Спокойные рынки Growth Mode с достаточно широким спредом и двусторонним потоком, где спред с запасом перекрывает комиссию и риск «переезда».",
    },
    risksAndGuards: {
      en: "Main risk is adverse selection (getting filled right before a sharp directional move) and paying 1.5 bps maker fees on tight majors. Protected by Sandbox isolation (0% weight), DVOL volatility guard, asymmetric toxicity widening, and strict micro-inventory caps.",
      ru: "Главный риск — «переезд» (когда нашу лимитку забирают прямо перед резким движением цены против нас) и слишком узкий спред относительно комиссии 1,5 bps на мейджорах. Защита: изоляция в Песочнице (0% веса), DVOL-фильтр, асимметричное расширение спреда и микро-лимиты позиции.",
    },
  },
  metamodel: {
    group: "sandbox",
    tagline: {
      en: "Research-only multi-signal ensemble across Hyperliquid and CEXs audited under realistic 5 bps orderbook execution drag — kept at 0% capital as a live benchmark.",
      ru: "Лабораторный ансамбль из 6 семейств сигналов (HL × CEX) с честным учётом 5 bps издержек стакана — намеренно держится с весом 0% в Песочнице как контрольный стенд.",
    },
    neutrality: {
      en: "Market-neutral observation ledger — 0% real or Autopilot capital allocated.",
      ru: "Рыночно-нейтральный наблюдательный журнал — 0% капитала Автопилота.",
    },
    howItWorks: {
      en: "Combines 6 classic quantitative signal families across Hyperliquid and centralized exchanges every 4 hours. After live microstructure audits revealed real ~5 bps BBO execution drag, we isolated the model in the R&D Sandbox so we can transparently verify whether research models survive real trading costs before trusting them with capital.",
      ru: "Каждые 4 часа объединяет 6 классических семейств квант-сигналов по Hyperliquid и CEX. После того как живой замер микроструктуры показал реальные издержки стакана ~5 bps, мы изолировали модель в Песочнице — чтобы честно видеть, какие гипотезы выживают после реальных комиссий, и никогда не давать деньги убыточным моделям.",
    },
    howItEarns: {
      en: [
        "Currently observation-only: its primary value is preventing false-positive backtests from entering production.",
        "Eligible for capital only if live cost-adjusted Sharpe climbs above 0.50 over sustained history.",
      ],
      ru: [
        "Сейчас работает только на наблюдение: её главная польза — честно отсекать переобученные бэктесты до выхода в реальный портфель.",
        "Может получить капитал только при доказанном живом Шарпе >= 0,50 с учётом всех издержек.",
      ],
    },
    example: {
      en: "A signal looks great at 0 bps theoretical fees, but the Metamodel ledger records exact 5 bps BBO slippage every 4h tick — immediately exposing fee burn before any real money is risked.",
      ru: "Сигнал красиво выглядит на бумаге без комиссий, но журнал Метамодели честно списывает 5 bps на каждом 4-часовом тике и сразу показывает, если комиссии съедают всю альфу.",
    },
    whenItShines: {
      en: "Serves as an always-on scientific reality check for signal turnover and execution cost sensitivity.",
      ru: "Работает как постоянный научный фильтр реальных издержек и чувствительности сигналов к обороту.",
    },
    risksAndGuards: {
      en: "High turnover causes execution fees to outpace gross signal edge. Guarded permanently by 0% Autopilot allocation and Sandbox separation.",
      ru: "Высокий оборот приводит к тому, что комиссии обгоняют валовый сигнал. Защита: жёсткий вес 0% в Автопилоте и полное отделение от основного капитала.",
    },
  },
  testnet_alo_live: {
    group: "sandbox",
    tagline: {
      en: "Places real automated post-only (ALO) limit orders on Hyperliquid Testnet (test money only) to stress-test order routing, reconciliation, and kill-switches before Mainnet.",
      ru: "Выставляет настоящие автоматические лимитные заявки (post-only ALO) в тестовой сети Hyperliquid (на тестовые деньги), чтобы обкатать исполнение, сверку с биржей и стоп-краны до запуска на Mainnet.",
    },
    neutrality: {
      en: "Hard-pinned to Hyperliquid Testnet — zero real Mainnet funds at risk.",
      ru: "Жёстко привязан к тестовой сети Hyperliquid — реальные деньги Mainnet не задействованы.",
    },
    howItWorks: {
      en: "Runs our full production execution pipeline against Hyperliquid's live Testnet exchange: calculates target positions, checks self-trade prevention (STP), verifies oracle-vs-mark alignment, submits pure ALO (maker-only) order batches, and audits every fill, fee, and margin ratio every 15 minutes.",
      ru: "Прогоняет весь боевой контур исполнения на живой тестовой бирже Hyperliquid: считает целевые позиции, проверяет защиту от самосделок (STP), сверяет оракул с mark-ценой, отправляет пакеты строго мейкерских заявок (ALO) и каждые 15 минут сверяет каждую сделку, маржу и отсутствие «сиротских» позиций.",
    },
    howItEarns: {
      en: [
        "Does not aim to make real profit — its job is proving >=85% clean ALO maker fill quality, zero orphan positions, and zero reconciliation drift as a mandatory Mainnet Go-Live gate.",
      ],
      ru: [
        "Задача полигона — не заработать тестовые фантики, а доказать >=85% долю чистых мейкерских исполнений ALO, 0 сиротских позиций и идеальную сверку с биржей перед допуском на Mainnet.",
      ],
    },
    example: {
      en: "Before moving a strategy to Mainnet, it runs automated ALO cycles on Testnet so we verify exact tick rounding, partial-fill deduplication, and automatic emergency flattening.",
      ru: "Перед допуском к реальным деньгам торговый движок проходит десятки циклов на Testnet: проверяются округление тиков, учёт частичных исполнений и автоматическое экстренное закрытие позиций.",
    },
    whenItShines: {
      en: "Continuous pre-Mainnet engineering verification — every clean cycle moves the Mainnet Go-Live checklist closer to 9/9.",
      ru: "Непрерывная техническая проверка перед Mainnet — каждый чистый цикл приближает чек-лист готовности к 9 из 9.",
    },
    risksAndGuards: {
      en: "Testnet books are much thinner and noisier than Mainnet, which can distort fills. Protected by hard URL pinning to api.hyperliquid-testnet.xyz, trade-only Agent Wallet, 5% drawdown kill-switch, and oracle/thin-book guards.",
      ru: "Стаканы в Testnet намного тоньше и шумнее, чем на Mainnet, что мешает исполнениям. Защита: жёсткая привязка к URL тестовой сети, торговый Agent-кошелёк без прав вывода, kill-switch на 5% просадки и фильтры тонкого стакана/оракула.",
    },
  },
  listing_short_paper: {
    group: "sandbox",
    tagline: {
      en: "Event-driven sleeve that shorts liquid newly listed Hyperliquid perps after launch hype cools while hedging overall crypto beta with 1.5x long BTC.",
      ru: "Событийная стратегия: шортит ликвидные новые листинги перпов на Hyperliquid после остывания стартового хайпа и перекрывает рыночный риск длинным хеджем BTC (1.5x бета).",
    },
    neutrality: {
      en: "Beta-hedged event short — long 1.5x BTC neutralizes broad market rallies while isolating post-listing decay.",
      ru: "Хеджирована по бете к BTC (1.5x лонг BTC) — сглаживает общий рост крипторынка и выделяет именно пост-листинговое снижение.",
    },
    howItWorks: {
      en: "Most high-volume newly listed tokens launch with inflated retail hype and heavy unlock/airdrop selling over the first month. After a new perp completes its first full UTC day with >=$20M volume, the engine opens a short paired with a 1.5x BTC long hedge, holding up to 30 days with a hard +100% catastrophe stop.",
      ru: "Большинство новых ликвидных листингов выходят на пике розничного хайпа и в первый месяц испытывают давление продаж от эйрдропов и разлоков. После первого полного дня торгов с объёмом >=$20M алгоритм открывает шорт новинки в паре с лонгом BTC (1.5x) и держит позицию до 30 дней с жёстким стопом +100%.",
    },
    howItEarns: {
      en: [
        "Captures systematic post-listing valuation decay on liquid newly launched perps (>= $20M volume).",
        "Avoids illiquid short-squeeze traps by skipping thin listings under $20M volume.",
        "Collects positive funding when hyped longs keep paying shorts during the hold window.",
      ],
      ru: [
        "Зарабатывает на систематическом остывании завышенных оценок новых ликвидных листингов (объём >= $20M).",
        "Отсекает тонкие неликвидные монеты, где чаще всего происходят шорт-сквизы.",
        "Дополнительно получает фандинг, пока оптимистичные лонги платят шортам.",
      ],
    },
    example: {
      en: "A new token launches with $35M day-1 volume. At UTC close we short $5,000 of the token and buy $7,500 of BTC. Over 30 days BTC rises +5% while the new token drops -28% — the hedged pair finishes strongly positive.",
      ru: "Новый токен выходит с объёмом $35M за первые сутки. На закрытии дня мы шортим $5 000 новинки и покупаем $7 500 BTC. За 30 дней BTC вырос на +5%, а новинка упала на -28% — хеджированная пара закрывается в уверенный плюс.",
    },
    whenItShines: {
      en: "Active listing cycles where multiple liquid tokens launch per month and post-TGE supply gradually hits the market.",
      ru: "Периоды активных новых листингов, когда каждый месяц выходят ликвидные токены с постепенным давлением продаж после TGE.",
    },
    risksAndGuards: {
      en: "Main risk is a violent post-listing short squeeze. Protected by strict >=$20M liquidity floor, 1.5x BTC beta hedge, +100% catastrophe stop, 10% max slot size, 25% drawdown halt, and 0% Autopilot weight until >=6 live paper trades complete.",
      ru: "Главный риск — резкий шорт-сквиз сразу после листинга. Защита: жёсткий порог ликвидности >=$20M, хедж 1.5x BTC, катастрофический стоп +100%, лимит 10% на слот, пауза на просадке 25% и 0% вес в Автопилоте до накопления >=6 живых paper-сделок.",
    },
  },
  promoted_alpha_pool_paper: {
    group: "sandbox",
    tagline: {
      en: "Daily-replenished orthogonal ensemble of participant-discovered market-neutral Hyperliquid strategies running in isolated 8-feature sandboxes with live per-model quarantine.",
      ru: "Ежедневно пополняемый ортогональный ансамбль рыночно-нейтральных стратегий участников, исполняемых в изолированных 8-признаковых песочницах с живым карантином по каждой модели.",
    },
    neutrality: {
      en: "Dollar-neutral and BTC-beta-neutral on every hourly bar, with cross-model netting before order simulation.",
      ru: "Долларово-нейтрален и BTC-бета-нейтрален на каждом часовом баре, с внутренним неттингом между моделями до расчёта ордеров.",
    },
    howItWorks: {
      en: "Verified orthogonal strategies passing T0 deep stability, OOU, novelty (>=45 deg), and progressive 1d/7d/14d forward holds are promoted daily via CI-verified PRs into config/promoted_alphas/. Each hour, every active model runs inside a pickle-free, secret-free isolated subprocess on 8 strictly causal HyperCore features, receives live per-model paper attribution, and blends into a single netted basket.",
      ru: "Проверенные ортогональные стратегии, прошедшие T0-гейты, OOU, проверку новизны (>=45°) и прогрессивный 1д/7д/14д форвард-холд, ежедневно попадают через CI-проверяемый PR в config/promoted_alphas/. Каждый час каждая активная модель исполняется в изолированном подпроцессе без секретов на 8 строго каузальных признаках HyperCore, получает живую атрибуцию PnL и сводится в единую неттированную корзину.",
    },
    howItEarns: {
      en: [
        "Combines orthogonal alpha families (reversal, funding shock, residual momentum, intraday OHLC structure, basis microstructure, OI/volume imbalance).",
        "Internal cross-model netting cancels offsetting coin signals before paying turnover slippage.",
        "Automatic tiered weighting elevates strategies from Shadow (1d OOS) to Sandbox (7d) and Core (14d).",
      ],
      ru: [
        "Объединяет ортогональные семейства альф (разворот, шок фандинга, остаточный моментум, внутридневная OHLC-структура, микроструктура базиса, дисбаланс объёма).",
        "Внутренний неттинг между моделями взаимозачитывает встречные сигналы до уплаты комиссий.",
        "Ступенчатые веса автоматически повышают проверенные модели из Shadow (1д OOS) в Sandbox (7д) и Core (14д).",
      ],
    },
    example: {
      en: "12 orthogonal participant models submit hourly weights; internal netting cancels ~40% of gross turnover before projecting the net basket to 2.25x gross and 0.00 BTC beta.",
      ru: "12 ортогональных моделей участников выдают часовые веса; внутренний неттинг сокращает ~40% оборота ещё до проекции итоговой корзины на 2.25x gross и 0.00 бету к BTC.",
    },
    whenItShines: {
      en: "Diverse volatility and funding regimes where combining many orthogonal models smooths single-family drawdowns.",
      ru: "Разнообразные режимы волатильности и фандинга, где комбинация многих ортогональных моделей сглаживает просадки отдельных семейств.",
    },
    risksAndGuards: {
      en: "Protected by SHA256 bundle verification, AST allowlist + isolated subprocess execution, automatic per-model quarantine (-6% live DD, Sharpe decay, or |BTC corr| > 0.28), <=12% coin cap, and 0% Autopilot Sandbox isolation until promoted.",
      ru: "Защита: проверка SHA256 каждого бандла, AST-фильтр и изолированный подпроцесс без секретов, авто-карантин отдельной модели (просадка -6%, деградация Sharpe или |BTC corr| > 0.28), кап 12% на монету и 0% вес в Автопилоте до прохождения Forward Judge.",
    },
  },
  nmr_hedge_paper: {
    group: "hedge",
    tagline: {
      en: "Protects a Numerai Spot NMR balance against token and crypto-market drawdowns using funding-gated Bybit UTA shorts plus a Hyperliquid BTC/ETH/SOL trend hedge.",
      ru: "Защищает спотовый баланс Numerai NMR от падения токена и всего крипторынка: шорт NMR/прокси на Bybit UTA (с фильтром фандинга) плюс трендовая защита BTC/ETH/SOL на Hyperliquid.",
    },
    neutrality: {
      en: "Tail-hedge book — stays outside Autopilot (0% weight) and tracks 112.16 NMR + Bybit UTA + Hyperliquid separately on paper.",
      ru: "Защитный портфель — изолирован от Автопилота (0% веса) и считает 112,16 NMR + Bybit UTA + Hyperliquid раздельно на бумаге.",
    },
    howItWorks: {
      en: "Every 4 hours the paper engine fetches closed Bybit/Hyperliquid bars and funding rates. On Bybit UTA it shorts NMR only when 24h funding is favorable (avoiding expensive squeezes), rotating to a BTC/ETH/SOL proxy when funding turns deeply negative. On Hyperliquid a separate structural Bear CTA activates shorts only during broad crypto downtrends. Margin, fees, funding, and liquidation thresholds are tracked independently on each venue.",
      ru: "Каждые 4 часа бумажный движок читает закрытые бары и ставки фандинга Bybit и Hyperliquid. На Bybit UTA он шортит NMR только при комфортном 24ч фандинге (не попадая в дорогие сквизы) и переключается на прокси BTC/ETH/SOL, когда фандинг уходит глубоко в минус. На Hyperliquid отдельная нога Bear CTA включается только в устойчивом нисходящем тренде. Маржа, комиссии, фандинг и пороги ликвидации считаются независимо по каждой бирже.",
    },
    howItEarns: {
      en: [
        "Offsets NMR token drawdowns with a funding-gated short sized to actual token quantity (not a fixed dollar nominal).",
        "Adds broad-market downside protection via the Hyperliquid BTC/ETH/SOL Bear CTA during multi-week sell-offs.",
        "Tracks idle USDT collateral yield separately from directional PnL and funding payments.",
      ],
      ru: [
        "Сглаживает падение токена NMR прямым шортом по количеству монет (а не по фиксированной долларовой сумме), только когда фандинг не сжигает доход.",
        "Добавляет защиту от широкого обвала крипторынка через трендовую ногу Bear CTA (BTC/ETH/SOL) на Hyperliquid.",
        "Учитывает процент на свободные стейблкоины отдельно от ценового PnL и выплат фандинга.",
      ],
    },
    example: {
      en: "When NMR funding is positive (+10% APR), Bybit holds a capped short against the Numerai NMR balance while Hyperliquid runs the Bear CTA in CRISIS_SHORT regime if breadth turns bearish.",
      ru: "Когда фандинг NMR положительный (+10% годовых), Bybit держит ограниченный по марже шорт против баланса Numerai, а Hyperliquid включает Bear CTA в режиме CRISIS_SHORT, если рынок падает.",
    },
    whenItShines: {
      en: "Sustained crypto bear markets and idiosyncratic NMR drawdowns where funding remains neutral or positive.",
      ru: "Затяжные медвежьи рынки и просадки самого токена NMR при нейтральном или положительном фандинге.",
    },
    risksAndGuards: {
      en: "Main risks are sudden NMR short squeezes, negative funding spikes, and cross-venue margin separation. Guarded by funding-gated proxy rotation, independent Bybit/HL intrabar liquidation tracking, Bybit equity floor stop-out, and a mandatory 30-day forward-paper gate before any real capital.",
      ru: "Главные риски — резкие шорт-сквизы NMR, всплески отрицательного фандинга и раздельная маржа на двух биржах. Защита: отсечка по фандингу с переходом на прокси, независимый расчёт внутридневных ликвидаций Bybit и Hyperliquid, стоп-пол по балансу Bybit и обязательный 30-дневный бумажный прогон до любых реальных сделок.",
    },
  },
  nmr_hedge_v3_paper: {
    group: "hedge",
    tagline: {
      en: "The Counter-NMR hedge with a margin reserve: when NMR jumps, the short shrinks step by step instead of closing for good.",
      ru: "Хедж Counter-NMR с резервом маржи: когда NMR резко растёт, шорт уменьшается шаг за шагом, а не закрывается навсегда.",
    },
    neutrality: {
      en: "Observation book — 0% of the fund. It follows the same 112.16 NMR as the main Counter-NMR hedge, so the two must not be added up.",
      ru: "Портфель под наблюдением — 0% фонда. Он защищает те же 112,16 NMR, что и основной хедж Counter-NMR, поэтому складывать их нельзя.",
    },
    howItWorks: {
      en: "The signals are the same as in the main hedge: an NMR short while 24h funding pays it, a BTC/ETH/SOL basket while it does not, and the Bear CTA on Hyperliquid. The difference is the size. Both Bybit legs are sized from the balance above the $450 floor: the NMR short must survive a threefold rise on that money alone. As the balance falls, the short is cut; as it recovers, the short is built up again.",
      ru: "Сигналы те же, что у основного хеджа: шорт NMR, пока 24-часовой фандинг платит шорту, корзина BTC/ETH/SOL, пока не платит, и Bear CTA на Hyperliquid. Отличается размер. Обе ноги на Bybit считаются от баланса выше порога $450: шорт NMR должен пережить рост цены втрое только на эти деньги. Баланс падает — шорт сокращается, баланс восстанавливается — шорт растёт обратно.",
    },
    howItEarns: {
      en: [
        "Does not aim to earn: in history the average result matches the main hedge.",
        "Keeps the hedge alive in a squeeze, so the next fall of NMR is still covered.",
        "Receives funding on the NMR short while the rate is positive.",
      ],
      ru: [
        "Не рассчитан на заработок: на истории средний итог такой же, как у основного хеджа.",
        "Сохраняет хедж во время сквиза, поэтому следующее падение NMR остаётся прикрытым.",
        "Получает фандинг по шорту NMR, пока ставка положительная.",
      ],
    },
    example: {
      en: "With $1 500 on Bybit and NMR at $7 the short is about 73 NMR against 84 in the main hedge. If NMR doubles, V3 cuts the short further and keeps the rest.",
      ru: "При $1 500 на Bybit и цене NMR $7 шорт составляет около 73 NMR против 84 у основного хеджа. Если NMR вырастет вдвое, V3 сократит шорт ещё и сохранит остаток.",
    },
    whenItShines: {
      en: "A sharp NMR rally followed by a fall: the main hedge may already be switched off by then, V3 is still running.",
      ru: "Резкий рост NMR, после которого цена падает: основной хедж к этому моменту может быть уже отключён, а V3 продолжает работать.",
    },
    risksAndGuards: {
      en: "The price of the reserve is a smaller short: in ordinary months V3 covers less of a fall. A price gap within one 4-hour bar can still reach the floor and close the position. Paper only, with the same 30-day check that the hedge was really on.",
      ru: "Цена резерва — меньший шорт: в обычные месяцы V3 закрывает меньшую часть падения. Скачок цены внутри одного 4-часового бара всё ещё может дойти до порога и закрыть позицию. Только бумажный режим и та же 30-дневная проверка, что хедж действительно работал.",
    },
  },
  nmr_hedge_v3_grid_paper: {
    group: "hedge",
    tagline: {
      en: "V3 that takes profit like a grid bot: it closes the shorts in steps as the price falls and opens them again as it rises.",
      ru: "V3, которая фиксирует прибыль как сеточный бот: закрывает шорты шагами, пока цена падает, и открывает снова, когда она растёт.",
    },
    neutrality: {
      en: "Observation book — 0% of the fund. It follows the same 112.16 NMR as the other two Counter-NMR hedges, so they must not be added up.",
      ru: "Портфель под наблюдением — 0% фонда. Он защищает те же 112,16 NMR, что и два других хеджа Counter-NMR, поэтому складывать их нельзя.",
    },
    howItWorks: {
      en: "The signals, the margin reserve and the schedule are those of V3. Two grids are added. NMR: every 5% below the price of the first day takes a twelfth off the short, down to half of it after six steps; the same steps back up restore it. Market: every 5% that BTC, ETH and SOL fall from the entry of the Hyperliquid short closes a sixth of that short. The grids never make a short larger than in V3.",
      ru: "Сигналы, резерв маржи и расписание те же, что у V3. Добавлены две сетки. NMR: каждые 5% ниже цены первого дня убирают двенадцатую часть шорта, после шести шагов остаётся половина; на обратном пути те же шаги его возвращают. Рынок: каждые 5% падения BTC, ETH и SOL от входа закрывают шестую часть шорта на Hyperliquid. Больше, чем в V3, шорт из-за сеток не бывает.",
    },
    howItEarns: {
      en: [
        "Takes part of the profit before a rebound: small coins often return after a fall.",
        "Closes the market short on the way down instead of waiting for the trend signal to end after the bounce.",
        "Is still insurance: in history the average year stays slightly negative.",
      ],
      ru: [
        "Забирает часть прибыли до отскока: небольшие монеты после падения часто возвращаются.",
        "Закрывает шорт рынка по пути вниз, а не ждёт конца трендового сигнала уже после отскока.",
        "Остаётся страховкой: на истории средний год немного отрицательный.",
      ],
    },
    example: {
      en: "The book starts with NMR at $7 and a short of 73 NMR. At $6 three steps are done and the wanted share is 56% of the tokens instead of 75%. If NMR returns to $7, the short is restored.",
      ru: "Портфель стартует при цене NMR $7 с шортом 73 NMR. При $6 пройдено три шага, и нужная доля шорта 56% токенов вместо 75%. Если NMR вернётся к $7, шорт восстановится.",
    },
    whenItShines: {
      en: "NMR and the market swing widely but come back.",
      ru: "NMR и рынок сильно колеблются, но возвращаются.",
    },
    risksAndGuards: {
      en: "The price is a weaker hedge in a one-way crash: the short is smaller exactly when the fall continues. The grid of NMR is tied to the first price and does not move. Few market downtrends stand behind the second grid, so its benefit is less certain. Paper only, with the same 30-day check.",
      ru: "Цена сетки — более слабая защита в безостановочном обвале: шорт меньше как раз тогда, когда падение продолжается. Сетка NMR привязана к первой цене и не сдвигается. За второй сеткой стоит мало рыночных спадов, поэтому её польза доказана слабее. Только бумажный режим и та же 30-дневная проверка.",
    },
  },
};

/** Full guides in the display order defined by `STRATEGY_GUIDE_META`. */
export const STRATEGY_GUIDES: readonly StrategyGuide[] = STRATEGY_GUIDE_META.map((meta) => ({
  ...meta,
  ...GUIDE_BODIES[meta.id],
}));

const GUIDE_LOOKUP: ReadonlyMap<string, StrategyGuide> = (() => {
  const map = new Map<string, StrategyGuide>();
  for (const guide of STRATEGY_GUIDES) {
    map.set(guide.id, guide);
    for (const alias of guide.aliases ?? []) {
      map.set(alias, guide);
    }
  }
  return map;
})();

export function getStrategyGuide(rawId: string | null | undefined): StrategyGuide | undefined {
  if (!rawId) return undefined;
  return GUIDE_LOOKUP.get(rawId);
}

/** Human name of a fund sleeve or strategy id: the guide title without its parenthesised note, else the id. */
export function sleeveDisplayName(rawName: string, lang: "en" | "ru"): string {
  const guide = getStrategyGuide(rawName);
  if (guide) {
    const full = lang === "ru" ? guide.title.ru : guide.title.en;
    return full.replace(/\s*\([^)]*\)\s*/g, "").trim();
  }
  return humanSleeveName(rawName, lang);
}
