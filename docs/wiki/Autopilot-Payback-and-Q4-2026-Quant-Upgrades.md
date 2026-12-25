# Фонд Autopilot, окупаемость и Quant R&D осени 2026

Как устроен бумажный фонд **`hyperliquid-quant-defi`**: политика, решение по шагам, защита, проверка новых идей. Ниже — неттинг, окупаемость, симулятор и работы `q-fin.TR`, внедрённые осенью 2026 года.

Простое объяснение с живыми долями: [hl.rogozhkin.com/wiki](https://hl.rogozhkin.com/wiki).

---

## 1. Политика фонда: V5 Graduated

Политика — это файл **`config/portfolios/autopilot.yaml`**. Его читают и тик фонда, и минутный контроль риска. Изменить аллокатор или лимит можно только через PR к этому файлу. Потолки `SAFETY_CEILINGS` и `MAX_ACTIVE_SLEEVE_WEIGHT` заданы в коде (`autopilot/risk_budget.py`): файл с лимитом выше потолка отклоняется, и фонд не тикает.

<!-- fund-policy:start -->
| Правило | Значение |
|---|---|
| Аллокатор | `v5_live_graduated`, цель по волатильности 4% годовых |
| Ядро Yield Stack | 40% |
| Активные стратегии | до 55%, каждая до 30% |
| Резерв Tier-0 | не меньше 5% |
| Portable Alpha overlay | выключен |
| Пул альф: тень → Sandbox → Core | 0% → до 6% → до 15% |
| Все XS-корзины и пул альф | не больше 20% |
| Одна монета / нетто-дельта | 3.5% / 3% |
| Одна монета: вес × дневная волатильность | не больше 0.15% |
| Убыток за день: freeze / defensive | 0.4% / 0.8% |
| Просадка от пика: defensive | 2.5% |
| Просадка стратегии: вес ×½ / 0 | 6% / 12% |
| Коридор: одна стратегия / сумма | 5% / 10% |
| Пауза / шаг ребаланса | 12 ч / 12% |
| Окупаемость комиссий | не дольше 14 дней |
<!-- fund-policy:end -->

> Таблицу сверяет с конфигом и кодом тест `tests/invariants/test_fund_wiki_policy_mirror.py`. Те же числа показывает страница `/wiki` (`frontend/src/fundPolicy.json`).

### Из чего состоит фонд

- **Ядро** — `hyperevm_yield_stack`: ставки по стейблкоинам и Pendle PT ([подробнее](HIP3-Boros-and-HyperEVM-Yield-Stack)).
- **Активные стратегии** — `xs_funding_shock_paper`, `xs_funding_vr_paper`, `xs_clv_pressure_paper`, `cex_dex_paper`, `micro_alpha_paper`. Веса даёт `VolTargetSharpePolicy`: доходность сверх Tier-0 и волатильность за окно истории. XS-корзины дополнительно проверяются по монетам, которые они держат сейчас (`limit_holdings_vol`, `portfolio/coin_risk.py`): корзины с разной историей могут оказаться одной ставкой. Если волатильность этого набора монет выше цели, все XS уменьшаются вместе, а захеджированный carry остаётся.
- **Пул отобранных альф** — `promoted_alpha_pool_paper`: 0% в тени, затем ступени Sandbox и Core по живому результату.
- **Резерв Tier-0** — `tier0_lending_reserve`: сюда уходит вес, снятый со стратегий.
- Остальные книги (Spot+Perp, 5-DEX, HIP-3, Boros, Stat-Arb, MM, метамодель и экспериментальные) работают как исследования и доли в фонде не имеют.

### Тик фонда

В проде фонд тикает каждый час в `:40` (`HL_AUTOPILOT_HOURLY=true`), по умолчанию в коде — раз в 4 часа.

1. **Проверки на входе:** повтор тика, стоп-кран, состояние резерва, NAV Guard (скачок NAV должен подтвердиться через час, кроме падения от депега, которое уже подтвердили два замера цены).
2. **Целевые веса** и тормоз по просадке каждой стратегии.
3. **Лимиты риска:** XS-корзины вместе, одна монета (по доле и по доле × волатильность), нетто-дельта, убыток за день и от пика. Корзины режутся целиком, одна нога хеджа отдельно не продаётся. Чтобы до этого не доходило из-за одной резкой монеты, корзина, в которой есть деньги фонда, сама держит каждую ногу не больше 95% лимита на монету, делённых на потолок XS: при волатильности 20% в день это около 3.6% корзины (`apps/xsec/fund_limits.py`).
4. **Стоит ли торговать:** коридор отклонения, пауза, максимальный шаг, срок окупаемости комиссий, `regime_shift_guard`. Защитные сокращения проходят без этих проверок: лимиты риска, тормоз просадки (вдвое меньше становится вес, который дал аллокатор) и цель по волатильности для XS (книги продаются, когда их вес выше цели больше чем на 10%). Деньги от них идут в Tier-0, в стек только до его цели.
5. **Взаимозачёт и запись:** встречные ордера стратегий гасят друг друга до округления, комиссия берётся с разницы.

### Защита между тиками

| Контроль | Частота | Что делает |
|---|---|---|
| `live_stop_watch.py` | 15 секунд | Сверяет стопы XS-книг с живыми ценами и запускает тик `--exit-only` |
| `_watch_paper_risk` | 1 минута | Переоценивает позиции; при смене режима или пробое лимита будит внеочередной тик |
| `_watch_reserve_peg` | 1 минута | Записывает курс USDT0/USDC; `reserve_guard.py` останавливает вложения в резерв при отклонении больше 50 б.п. или устаревших сканах HyperEVM. Аварию протокола не видит |
| `_watch_issuer_prices` | 10 минут | Сверяет цены стейблкоинов под Pendle PT; если лот пора продать по депегу, будит внеочередной тик ([подробнее](HIP3-Boros-and-HyperEVM-Yield-Stack)) |
| `hl_circuit_breaker.py` | при проверках воркера | Общий стоп-кран: фонд и бумажные книги стратегий не открывают новых позиций и не увеличивают старые, а выходы, стопы, тримы, фандинг и учёт работают. Проблемы тестового счёта (просадка, предел капитала, сверка, отрыв mark от oracle) останавливают только Testnet; список причин — `execution/fund_halt.py`. Скан стресса H6 старше 45 минут тоже останавливает новые позиции, пока не заработает снова |

Режимы бюджета убытка: `normal` → `freeze` (общий риск не растёт: carry может занять только то, что тот же ребаланс забирает у направленных рукавов) → `defensive` (XS, пул альф и Micro-Alpha продаются до нуля). Режим держится до полуночи UTC; `defensive` по просадке от пика — пока просадка не станет меньше порога.

### Виртуальные портфели, AI Арена и Promotion Gate

- Остальные файлы `config/portfolios/*.yaml` — виртуальные портфели. Задача `fund_portfolios` считает их после тика фонда на том же снимке книг.
- **AI Арена** (`autopilot/ai_council/`): отдельные модели, медиана, трёхэтапный совет и авто-чемпион. Решения готовит `ai_council_tick`, сам тик в сеть не ходит. Если решения нет или оно просрочено, портфель держит текущие веса. Включается `HL_AI_COUNCIL_ENABLED`, доступ к живому фонду по умолчанию закрыт.
- **Promotion Gate** (`autopilot/portfolios/promotion.py`): общая история с фондом (только дни с последней смены политики фонда или портфеля, у Арены ещё и с начала её периода), 95% ДИ перевеса выше нуля, перевес без лучшего дня, малая просадка и перевес при двойных издержках. `ready` ничего не переключает: политику меняет владелец через PR.

---

## 2. Кросс-рукавный неттинг и `Self-Trade Prevention` (`hl_portfolio_netting.py`)

1. **Внутренний неттинг дельты (`build_autopilot_netting_snapshot`):** агрегирует знаковые экспозиции всех рукавов (включая внутрирукавные пересечения пар в `stat_arb_paper`, например `HYPE/SOL` + `SOL/SUI`) и рассчитывает прямую экономию комиссий (`netting_efficiency_pct`).
2. **Межсубаккаунтный `STP` (`check_subaccount_stp_conflicts`):** при работе нескольких рукавов на изолированных адресах из `SubAccountRegistry` блокирует ордера-кандидаты, у которых лимитная цена пересекает или совпадает со встречной открытой котировкой соседнего суб-аккаунта (`mm_as_sleeve` vs `stat_arb_paper`).

---

## 3. `CEX × DEX`, `Stat-Arb` и отсев умирающих альтов

- **`hl_cex_dex_paper.py` (`HL` × 9 CEX, список в `HL_CEX_DEX_VENUES`):** дельта-нейтральный фандинг/базис с жёстким лимитом концентрации `<= 25%` капитала на одну CEX (MEXC и Kraken Futures `15%`, Phemex `20%`), комиссиями по тарифу каждой площадки, проверкой L2 VWAP глубины и параметром **`maker_subslot_lvr_bps`** (*Second Thoughts: 1s subslots*, `arXiv:2601.00738`). В `execution_stress.py` добавлены аналитическая оценка `estimate_subslot_maker_lvr_bps` и сценарий Монте-Карло `SUBSLOT_LVR_SCENARIO`.
- **`hl_stat_arb_paper.py` (Zero-Beta Pairs Stat-Arb):** коинтеграционный возврат к среднему на парах HyperCore с OU half-life фильтром, защитой от убегающего тренда (`max_entry_z`) и учётом полного времени окупаемости комиссий.
- **`universe_selection.py` (`compute_volume_decay_ratio`):** строго на train-окне (`hour_ms < split_hour_ms`, ноль look-ahead) измеряет удержание медианного объёма последних `7` дней к предыдущим `21` дням и при `reject_dying_alt_tail=True` отсекает затухающие пост-TGE токены (`retention < 0.35`).

---

## 4. Капитал, окупаемость и `Mainnet Go-Live Gate` (`hl_payback.py`)

Модуль питает эндпоинт `/api/v1/payback`, утренний Telegram-дайджест (`run_hl_payback_digest.py`) и рабочее пространство **«Окупаемость и капитал»**:
- Считает долларовую дистанцию до безубыточности, скорость чистого кэрри (`$/день` после post-bootstrap комиссий ротации), долю сделок, прошедших точку окупаемости входа+выхода, и 30d/90d веер сценариев (`p10 / p50 / p90`).
- Включает нелинейную оценку вогнутого импакта выхода **`estimate_concave_impact_bps`** ($\sigma \cdot (Q / V_{\text{top5}})^\eta$, $\eta = 0.5$) и диагностику 4 защит от тонкого стакана Testnet.
- **Rolling Mainnet Go-Live Gate:** автоматический чек-лист готовности каждого рукава к переходу на реальный капитал (минимальное окно наблюдения, положительный чистый кэрри после комиссий, контролируемая просадка и отсутствие алертов сверки).

---

## 4a. Симулятор сценариев `Autopilot` (`hl_autopilot_scenarios.py`)

Чтобы не ждать часами реального ребаланса, `scripts/analytics/run_hl_autopilot_scenarios.py` прогоняет **настоящий** `run_autopilot_tick` по сотням синтетических вариантов будущего на копии данных:
- **Старт:** замороженная копия входов (`freeze_inputs`) и состояния `hl_autopilot/` — живые леджеры не меняются (проверяется по инвентарю до/после).
- **Будущее:** совместный stationary bootstrap 4-часовых доходностей рукавов на общей календарной сетке по меткам времени тиков (сохраняет корреляции), OU-шум котировок кэрри и ставки Tier-0, блочный bootstrap дневных цен для CTA.
- **Стресс-сценарии:** `funding_reversal`, `crypto_crash`, `carry_decay`, `tier0_rate_cut` — на тех же случайных путях, что и базовый прогон.
- **Конфиг:** по умолчанию берётся продовый (`config/strategies/autopilot.yaml` через `--dump-config-json` тик-скрипта); `--candidate поле=значение` прогоняет кандидата на **тех же** путях и даёт парную разницу (`delta_excess_usd`, `prob_candidate_better`).
- **Отчёт:** `summary.json`, `paths.json` и `report.md` в `data/paper/hl_autopilot_scenarios/<UTC>/` — квантили доходности против Tier-0, вероятность обогнать Tier-0, просадка, число ребалансов и время до первого, причины пропусков, средние веса.

> **Ограничения:** дочерние стратегии не перемоделируются — используется их исторический профиль доходности; хвосты сверх истории задаются только стресс-сценариями. Это инструмент для сравнения поведения аллокатора и конфигов, а не прогноз доходности.

---

## 5. Сводная матрица внедрённых работ `q-fin.TR` (осень 2026)

| Источник / тренд (2026) | Где реализовано в `src/hl_quant/` | Ключевая функция / механизм |
|---|---|---|
| *Market Simulation under Adverse Selection* (`arXiv:2409.12721v2`) | `hl_mm_avellaneda_stoikov.py` | `kappa_non_adverse_per_bp`, `strict_adverse_fills=True`, `queue_aware_adverse_fills` |
| *Diagnosing & Guiding PPO in Broker-Trader Game* (окт. 2026) | `hl_mm_avellaneda_stoikov.py` | `signed_vpin` + `compute_informed_flow_surcharge` (непрерывная асимметрия $\alpha_{\text{tox}}$) |
| *Trading with Market Resistance & Concave Impact* (`arXiv:2601.03215`) | `hl_microstructure.py`, `hl_testnet_executor.py`, `hl_payback.py` | `estimate_book_replenishment_and_concave_impact`, `compute_resilience_child_slice_plan` |
| *Citadel `-3.3σ` CTA Positioning & DWF Token Shift* | `hl_autopilot.py`, `hl_hip3_paper.py`, `universe_selection.py` | `enable_cta_squeeze_guard`, `crowded_short_convexity_bonus_apr_pct`, `compute_volume_decay_ratio` |
| *1-Second Subslots & CEX-DEX Arbitrage* (`arXiv:2601.00738`) | `execution_stress.py`, `hl_cex_dex_paper.py` | `estimate_subslot_maker_lvr_bps`, `SUBSLOT_LVR_SCENARIO`, `maker_subslot_lvr_bps` |
| *47+ Jurisdictions Real-Time Algo Surveillance* | `hl_portfolio_netting.py`, `hl_testnet_executor.py` | `check_subaccount_stp_conflicts`, `surveillance_meta` в `audit.jsonl` |
| *Optimal MM in Prediction Markets* (`arXiv:2607.17991`, `2604.10005`) | `hl_boros_fixed_funding.py`, `hl_mm_avellaneda_stoikov.py` | `compute_boros_ttm_lock_hurdle_apr`, `compute_logit_outcome_quotes` (`[0, 1]`) |
| *Temporal KAN (`T-KAN`) for HFT LOB* (`arXiv:2601.02310`) | `hl_lob_tkan.py`, `hl_mm_avellaneda_stoikov.py` | `TemporalKANSplineForecaster` (`p50 = 7.46 µs`) + `RollingAlphaDecayMonitor` |
| *Causal Market Impact Estimation* (окт. 2026) | `hl_post_trade_attribution.py` | `vw_deconfounded_markout_bps` (очистка post-fill markout от `β_c * ΔBTC`) |
