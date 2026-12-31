# Операции: задачи `worker`, кроны и Agent Skills

Практическое руководство по запуску, контейнерному планировщику, локальным кронам, диагностике и проектным скиллам для ИИ-агентов (`.agents/skills/`).

---

## 1. Контракт безопасности

- Все боевые ордера жёстко привязаны к **`https://api.hyperliquid-testnet.xyz`** (мок-USDC, нулевой риск реальных средств).
- Секреты хранятся строго в локальном gitignored `.env` (см. шаблон `.env.example`):
  - `HL_TESTNET_PRIVATE_KEY` / `HL_TESTNET_ACCOUNT_ADDRESS` — API-кошелёк Testnet без права вывода;
  - `HL_TESTNET_MIN_TOP5_DEPTH_USD` (по умолчанию `500` в задачах воркера) — минимальная глубина топ-5 уровней стакана Testnet с каждой стороны для новых входов. Поверх неё всегда действует проверка «глубина ≥ 5 × размер ордера». Стаканы Testnet держат $500–3k даже на BTC/ETH, поэтому прежний порог $5k блокировал все монеты;
  - `HL_TESTNET_LIQUIDITY_CTX_SOURCE` (по умолчанию `mainnet`) — откуда берутся объём за 24ч и OI для порогов входа `HL_TESTNET_MIN_ENTRY_DAY_VOL_USD` ($50M) и `HL_TESTNET_MIN_ENTRY_OI_USD` ($15M). Берутся из публичного `info` Mainnet (только чтение), потому что на Testnet даже у BTC объём около $2M и с 1 по 17 декабря 2026 года фильтр токсичных активов блокировал все монеты. Цены, премия и фандинг по-прежнему берутся с Testnet. Монета, которой нет на Mainnet, и сбой чтения Mainnet блокируют новые входы. `testnet` возвращает прежнее поведение;
  - `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` / `TELEGRAM_THREAD_ID` — уведомления Telegram Bot API 10.1+ (`sendRichMessage`): автоматически переводятся в короткие сообщения простым русским языком без таблиц через `telegram_ai_explainer.py` (живой ИИ-разбор при наличии `GEMINI_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_API_KEY` / `ANTHROPIC_API_KEY`, либо встроенный русскоязычный анализатор; таблицы отключены по умолчанию — `HL_TELEGRAM_TABLE_MODE=never`, принудительный вывод — `always`).
- Все cron-обёртки используют атомарный ядровый `flock` через `python -m hl_quant.ops_lock` (`<repo>/.neira/state/locks/*.flock` — стабильный путь, общий для cron и интерактивного shell, в отличие от `${TMPDIR}` на macOS; автоматически освобождается ядром при `SIGKILL`/падении) — параллельные дубли и залипшие lock-файлы невозможны.
- Инсталляторы `scripts/ops/install_*cron*.sh` отказываются (exit 3) переустанавливать локальные cron-блоки, если в текущем crontab есть строки `# Disabled ... (cutover to Dokploy worker)` от `cutover_local_crons_to_dokploy.py`; принудительно — `HL_FORCE_LOCAL_CRONS=1`.

---

## 2. Задачи контейнера `worker`

Время запуска каждой задачи задаёт `src/hl_quant/common/job_schedule.py`, а команду, флаги, таймаут и условия допуска одно описание в `src/hl_quant/scheduling/jobs/`. В таблице значения по умолчанию; задачи с флагом или ключом в скобках без него выключены.

В проде контейнер видит только переменные, перечисленные в `worker.environment` файла `docker-compose.dokploy.yml`: их меняют во вкладке Environment в Dokploy. Остальные переменные из `scheduler_defaults.yaml` и `autopilot.yaml` там не действуют, их меняют только через PR.

При старте воркер проверяет эти переменные. Имена тех, чьё значение не читается (`ture` вместо `true`, `1,8` вместо `1.8`) или выше потолка в коде, он пишет в лог вместе с последствием (в публичном `/api/v1/scheduler/status` видно только их число, `env_unreadable_count`):

- флаг: действует значение из кода, у части флагов оно обратно проду;
- число: в аргументы задач идёт продовое значение по умолчанию, задача работает;
- лимит или фильтр входа Testnet: исполнитель не начинает цикл, сторож продолжает сокращать позиции;
- стоп или минимальный спред маркет-мейкера: он не котирует, остатки закрываются.

Потолки лимитов Testnet лежат в `src/hl_quant/risk/testnet_limits.py`: ордер $1000, пол потерь капитала 20%, просадка маркет-мейкера 20%. Большее число становится потолком.

| Группа | Задача | Cron (UTC) | Назначение |
|---|---|---|---|
| **Фонд и портфели** | `autopilot_allocator` | `40 */4 * * *` | Тик фонда. В проде каждый час (`HL_AUTOPILOT_HOURLY=true`) |
|  | `fund_portfolios` | `55 * * * *` | Виртуальные портфели и forward trial сразу после тика фонда; слот `:55` догоняет пропуск |
|  | `ai_council_tick` | `48 */3 * * *` | Решения AI Арены (`HL_AI_COUNCIL_ENABLED`) |
|  | `allocation_archive` | `46 * * * *` | Архив весов, позиций и рыночного контекста |
| **Книги стратегий** | `cex_dex_paper` | `19,49 * * * *` | Фандинг Hyperliquid против CEX |
|  | `cross_dex_paper` | `22,52 * * * *` | Hyperliquid против Lighter, Extended, Aster, Variational и GRVT |
|  | `spot_perp_paper` | `27,57 * * * *` | Спот + перп на HyperCore |
|  | `hip3_paper` | `24,54 * * * *` | Кросс-билдер арбитраж HIP-3 |
|  | `boros_paper` | `23 * * * *` | Pendle Boros: фиксированная ставка против плавающей |
|  | `micro_alpha_paper` | `1,5,15,56 * * * *` | Окна часового фандинга и отскоки от стен ликвидаций |
|  | `stat_arb_paper` | `29 * * * *` | Парный возврат к среднему |
|  | `xsec_alpha_paper` | `34 * * * *` | XS: остаточный разворот к BTC |
|  | `xs_funding_shock_paper` | `3 * * * *` | XS: шок фандинга |
|  | `xs_session_vol_paper` | `11 * * * *` | XS: сессия США и всплеск объёма |
|  | `xs_clv_pressure_paper` | `6 * * * *` | XS: давление свечей CLV-14 |
|  | `xs_funding_vr_paper` | `16 * * * *` | XS: расхождение фандинга с ценой и variance ratio |
|  | `promoted_alpha_pool_paper` | `12 * * * *` | Пул отобранных альф в песочнице |
|  | `listing_short_paper` | `38 * * * *` | Шорт новых листингов |
|  | `mm_paper_queue` | `11-59/15 * * * *` | Пассивный MM, очередь L2 |
| **Исследовательские книги, 0% фонда** | `metamodel_paper` | `5 */4 * * *` | Метамодель (`HL_ENABLE_METAMODEL_PAPER`) |
|  | `options_vrp_paper` | `21 * * * *` | Премия за волатильность опционов BTC/ETH; кондоры рискуют не более 8% капитала книги |
|  | `hip3_tradfi_mm_paper` | `28 * * * *` | MM на акциях HIP-3 |
|  | `hip3_equity_rv_paper` | `33 * * * *` | Относительная стоимость акций HIP-3 |
|  | `cex_dex_basis_paper` | `36 * * * *` | Возврат базиса CEX и Hyperliquid |
|  | `cex_dex_canary_dry` | `21,51 * * * *` | Холостой прогон CEX×DEX на Hyperliquid + Bybit: пишет ордера в журнал, не отправляет (`HL_CEX_DEX_CANARY_DRY`) |
|  | `crowding_fade_paper` | `43 * * * *` | Против перегруженных позиций |
|  | `hlp_flow_liq_paper` | `48 * * * *` | Инвентарь HLP и стены ликвидаций |
|  | `forward_paper_tracker` | `50 */4 * * *` | OOS-проверка кандидатов C3 |
|  | `nmr_hedge_paper` | `7 */4 * * *` | Бумажный журнал хеджа Counter-NMR (`Bybit UTA` + `HL Bear CTA`, 0% фонда) |
| **Быстрые выходы** | `carry_risk_monitor` | `12,42 * * * *` | Carry-книги, только выход |
|  | `stat_arb_exit_monitor` | `14,44,59 * * * *` | Stat-Arb, только выход |
| **Данные и сканеры** | `market_snapshot` | `50 * * * *` | Рынки Hyperliquid и прогноз фандинга |
|  | `onchain_events` | `*/15 * * * *` | События H2/H4/H5/H6 и PnL HLP |
|  | `cross_dex_scan` | `25,55 * * * *` | Фандинг и глубина на 5 DEX |
|  | `frontier_persistence` | `20,50 * * * *` | HIP-3, Boros и Yield Stack |
|  | `hyperevm_defi_scan` | `32 */4 * * *` | HyperEVM: L1Read, пулы, HLP |
|  | `hlp_delta_hedge` | `31 */4 * * *` | Нетто-дельта HLP |
|  | `liq_funding_alpha` | `35 */4 * * *` | Кластеры ликвидаций и окно `:00` |
|  | `mm_calibration` | `18 */2 * * *` | Калибровка κ по WebSocket |
|  | `settlement_study` | `34 5 * * *` | OOS-исследование фандинга `:00` |
|  | `uw_feed_daily` | `45 21 * * *` | Unusual Whales (`UW_API_KEY`) |
| **Сохранность данных** | `data_backup` | `58 10 * * *` | Проверенная копия данных фонда в отдельный том (`HL_BACKUP_DIR`), раздел 2b |
| **Testnet** | `testnet_executor` | `10 */4 * * *` | ALO-ребалансер (`HL_ENABLE_TESTNET_EXECUTION`) |
|  | `testnet_orphan_watchdog` | `7,22,37,52 * * * *` | Закрытие лишних позиций, reduce-only |
|  | `mm_testnet_live` | `8,23,38,53 * * * *` | MM на отдельном счёте |
|  | `testnet_risk_probe` | `2-59/15 * * * *` | Капитал, просадка, цена против оракула |
|  | `testnet_reconciliation` | `9-59/15 * * * *` | Сверка журнала с биржей |
|  | `testnet_attribution` | `22 */4 * * *` | Пост-трейд атрибуция |

В проде включён `HL_USE_XS_META_COMBINER=true`: книги `xs*` и пул альф не имеют своих слотов, их считает одна задача `xs_meta_combiner` (`5 * * * *`). Поэтому `/api/v1/scheduler/status` показывает меньше задач.

Живое состояние задач: раздел «Система» на Live Desk или `GET /api/v1/scheduler/status`.

---

## 2a. Семь локальных кронов (без Docker)

Нужны только там, где не запущен `worker`. На машине с кронами и воркером одновременно тики задвоятся.

| Расписание | Обёртка (`scripts/ops/`) | Назначение | Артефакты (`data/paper/`) |
|---|---|---|---|
| `50 * * * *` | `run_hyperliquid_snapshot_tick.sh` | Часовые снимки `predictedFundings` и состояния рынков | `data/raw/hyperliquid/snapshot/` |
| `5 */4 * * *` | `run_hl_metamodel_paper_tick.sh` | Observation-only shadow paper-трекер на измеренных `5.0 б.п.` | `data/paper/hl_metamodel/` |
| `10 */4 * * *` | `run_hl_testnet_executor_tick.sh` | Живой Testnet `ALO` ребалансер (`cross:3x`, `onlyIsolated` guard) | `data/paper/hl_testnet_audit.jsonl` |
| `17 */4 * * *` | `run_hl_cross_dex_paper_tick.sh` | Cross-DEX Paper v2 (`HL × Lighter × Extended`, Persistence + H1 Combo) | `data/paper/hl_cross_dex_paper/` |
| `20 */4 * * *` | `run_hl_frontier_persistence_tick.sh` | Frontier Persistence Tracker (`HIP-3` + `Pendle Boros` + `HyperEVM Yield Stack`) | `data/paper/hl_frontier_history/` |
| `*/15 * * * *` | `run_hl_onchain_event_tick.sh` | On-Chain Event Alpha (`H2/H4/H5/H6` + deposit-clean HLP PnL + 4ч cooldown + 6ч кэш китов) | `data/paper/hl_onchain_events/` |
| `0 6 * * *` (`09:00 UTC`) | `run_hl_testnet_attribution_daily.sh` | Пост-трейд атрибуция (`ALO Fill`, `ADL Rank`, `API Quota`) + авторефреш HTML-дашборда | `data/paper/hl_testnet_attribution/` |

### Единая установка / миграция всех 7 кронов

```bash
zsh scripts/ops/install_all_hl_crons.sh
```

Скрипт автоматически делает резервную копию текущего `crontab` в `.neira/temp/`, удаляет старые/дублирующиеся блоки Hyperliquid и устанавливает все 7 расписаний на текущий репозиторий (используя короткий временный путь `/tmp`, чтобы обойти 99-символьный лимит аргумента macOS BSD `crontab`).

---

## 2b. Резервная копия данных фонда

Задача `data_backup` раз в сутки, в 10:58 UTC, копирует `/app/data/paper` (книги, фонд, виртуальные портфели, журналы, order ledger) в отдельный том `hl-backups` (`/app/backups` в контейнере `worker`).

**От чего защищает.** От удаления или порчи тома `hl-data` и от ошибки в коде, которая испортила книги.

**От чего не защищает.** От потери сервера или его диска: копии лежат на том же сервере, наружу ничего не выгружается. Том `hl-backups` пропадёт и в том случае, если удалить приложение в Dokploy вместе с томами.

Рыночные снимки `/app/data/raw` в копию не входят: это сырьё для исследований, а не история фонда.

### Как устроено

- Каждая книга копируется под той же блокировкой, которую берёт её тик, поэтому половина тика в копию не попадает. Книга ждёт только копирования своих файлов. Книги без блокировки копируются в момент покоя и заново, если файл изменился.
- Новый архив сразу распаковывается во временную папку и читается: контрольные суммы, `state.json`, все parquet, целостность SQLite. Только после этого он получает имя `hl_data_ГГГГММДД_ЧЧММСС.tar.gz`. Рядом лежит `.json` с составом и суммами.
- История, которая больше не меняется, хранится один раз для всех копий: сжатые закрытые дни (`hl_ai_council/episodes`, `hl_allocation_archive/snapshots`), дневные свечи архива и ежедневные снимки внешних данных (`vintage`). Она лежит рядом с архивами в папке `history/`, имя файла это его SHA-256, а в `.json` копии записано, какие файлы ей нужны. Каждая новая копия сверяет их с рабочими данными и заменяет повреждённые. Файл удаляется, когда он не нужен ни одной сохранённой копии.
- Хранятся 7 последних дневных копий и по одной за последние 4 недели. Последняя полная копия не удаляется никогда.
- Новая копия сверяется со всеми сохранёнными: в ней должны быть все тики фонда, которые есть в них. Если истории стало меньше, задача падает каждый день, а копия с самой длинной потерянной историей не удаляется, пока история не восстановлена или потеря не подтверждена вручную. Новые тики потерянные не заменяют.
- Все копии вместе с `history/` занимают не больше `HL_BACKUP_MAX_TOTAL_GB` (10 ГБ). Копия не начнётся и остановится на ходу, если на диске останется меньше `HL_BACKUP_MIN_FREE_GB` (5 ГБ).
- Файлы ключей (`.env`, `*.pem`, `*.key`) и файлы, в которых встретилось значение секрета воркера, в архив не попадают.
- Том подключён только к `worker`. Между запусками папка закрыта на запись: это защита от случайной чистки другой задачей, но не от взлома контейнера.

### Где смотреть

- `/api/v1/scheduler/status`: задача `data_backup` и свежесть артефакта `data_backup` (не старше 30 часов).
- Диагностика, проверка `DATA_BACKUP`: возраст последней полной копии, число копий и занятое место.
- Ошибка задачи приходит в Telegram, как у остальных задач. Частые причины:

| Сообщение | Что делать |
|---|---|
| `not enough disk space` | Освободить место на сервере. Старые копии остались на месте |
| `not copied: <книга>/ (locked)` | Книга тикала дольше трёх минут. Обычно проходит на следующий день, можно запустить вручную |
| `the fund history shrank` или `the fund is gone` | Данные фонда пропали или сброшены. Сообщение повторяется каждый день, имя копии с полной историей указано в нём. Восстановить её (шаги ниже). Если фонд сбросили намеренно, подтвердить это командой `--accept-history-loss` |
| `<файл>: ...` | Файл испорчен и в рабочем томе. Восстановить его из более ранней копии |
| `files missing or damaged in history/` | Рядом с архивом нет папки `history/` или её файл испорчен. Следующая копия вернёт файл сама, если он цел в рабочих данных |
| `older copies are incomplete` | Новая копия полная. Испорчен файл `history/`, который нужен только старым копиям, а в рабочих данных его уже нет. Вернуть его можно лишь из копии на другом диске; иначе сообщение уйдёт вместе с этими копиями, не позже чем через четыре недели |

### Включить, запустить и проверить

На сервере всё включается само при выкатке: том создаётся из `docker-compose.dokploy.yml`, первая копия делается сразу после запуска `worker`. Без `HL_BACKUP_DIR` задача выключена.

```bash
# Копия прямо сейчас, через блокировку воркера
docker exec <worker> python -m hl_quant.scheduler --run-once data_backup

# Проверить последнюю копию (или другую: --archive /app/backups/hl_data_....tar.gz)
docker exec <worker> python scripts/ops/backup_hl_data.py --verify

# Фонд сброшен намеренно: сделать копию, больше не сверять её со старыми и разрешить ротации их удалить
docker exec <worker> python scripts/ops/backup_hl_data.py --data-root /app/data/paper --accept-history-loss

# Локально, вне Docker
.venv/bin/python scripts/ops/backup_hl_data.py --data-root data/paper --backup-dir ~/hl-backups
```

### Восстановить

Папка назначения должна быть пустой: рабочие данные скрипт не перезаписывает.

1. Остановить тех, кто пишет в данные: `docker stop <worker> <market-data>`.
2. Распаковать копию рядом с рабочей папкой. Имена томов показывает `docker volume ls`, образ тот же, что у `worker`. Копию, рядом с которой есть папка `history/`, распаковывает только сборка, которая сама её ведёт. Более старая ответит `does not match its checksums`, хотя копия цела: возьмите образ новее:

   ```bash
   docker run --rm -v <project>_hl-data:/app/data -v <project>_hl-backups:/app/backups:ro <образ worker> \
     python scripts/ops/backup_hl_data.py --backup-dir /app/backups --restore-to /app/data/paper-restored
   ```

   Неполную копию (в ней нет книги или книга менялась во время копирования) скрипт не распакует и назовёт причину. Другую копию задаёт `--archive`. Архив переносите вместе с файлом `.json` того же имени и папкой `history/`: без них нельзя узнать, полная ли копия, и вернуть закрытые дни, поэтому скрипт откажет. Если полной нет и нужно то, что есть, добавьте `--allow-partial`.

3. Поменять папки местами, старую не удалять, пока фонд не проверен:

   ```bash
   docker run --rm -v <project>_hl-data:/app/data <образ worker> \
     sh -c 'mv /app/data/paper /app/data/paper-broken; mv /app/data/paper-restored /app/data/paper'
   ```

4. Запустить контейнеры: `docker start <worker> <market-data>`. Тик, прерванный в момент копии, книга завершит сама при первом запуске.
5. Сверить капитал и время последнего тика на сайте с полем `fund` в `.json` рядом с архивом. Всё, что случилось после копии, потеряно: до суток истории.

---

## 2c. Версия формата `state.json` и откат

Первое поле в `state.json` книг, фонда и виртуальных портфелей: `state_format`, целое число. Файл без него записан до появления поля и считается версией 1. Сейчас у всех книг версия 1. Почему так устроено: `docs/adr/ADR-005-ledger-state-format-version.md`.

### Откат на прежнюю сборку

Перед откатом сравните версию в файле с той, которую читает прежняя сборка:

```bash
docker exec <worker> head -2 /app/data/paper/hl_autopilot/state.json
```

- **Версии совпадают.** Откатывайте как обычно. Книги и фонд сами завершат недописанный тик, для forward-трекера есть одна проверка, она ниже.
- **В файле версия новее.** Прежняя сборка остановит тик этой книги с ошибкой `StateFormatError: ... has state format 2, this build reads up to 1`. Файл она не изменит и книгу заново не начнёт, остальные книги работают дальше. Варианты:
  1. Вернуть новую сборку или выпустить исправление поверх неё. Так история не теряется, начинайте с этого.
  2. Восстановить папку книги из копии, сделанной до обновления (раздел 2b, вместо всей `paper` поменять местами только папку книги). Всё, что книга сделала после копии, пропадёт. Фонд увидит капитал книги на дату копии и запишет разницу себе в P&L.
- **Прежняя сборка старше самого поля.** Она версию не проверяет и молча прочитает любую. Откат на неё безопасен, только пока у всех книг версия 1.

Число в файле руками не меняйте: содержимое от этого не станет старым.

**Forward-трекер.** Сборка до ADR-005 не знает о папке недописанного тика и пишет файлы мимо неё. Если папка осталась, то после возврата новой сборки она либо заменит файлы старым тиком, либо остановит трекер с ошибкой `Invalid pending ledger artifact`.

```bash
docker exec <worker> ls -d /app/data/paper/hl_forward_paper/.pending-tick
```

- **Перед откатом** папка есть: один раз запустите задачу на текущей сборке, она допишет тик и уберёт папку.

  ```bash
  docker exec <worker> python -m hl_quant.scheduler --run-once forward_paper_tracker
  ```

- **Откат уже был,** а папка осталась: перед возвратом новой сборки переименуйте её, например в `pending-tick.old`.

**Сжатые дни.** Снимки `hl_allocation_archive` и эпизоды ИИ-арены старше трёх суток лежат в файлах `.xz`. Сборка, которая их ещё не сжимала, таких файлов не видит. Если она при этом строит учёт лотов Yield Stack заново, лоты старше трёх дней навсегда останутся без P&L (`older_than_archive`). Поэтому перед откатом на такую сборку остановите `worker` и верните последний месяц снимков в обычный вид, это около 200 МБ:

```bash
docker stop <worker>
docker run --rm -i -v <project>_hl-data:/app/data <образ worker до отката> python - <<'PY'
from pathlib import Path
from hl_quant.common.sealed_files import list_files, unseal_file

for day in list_files(Path("/app/data/paper/hl_allocation_archive/snapshots"), ".jsonl")[-31:]:
    unseal_file(day)
PY
```

Сжатые файлы остаются на месте: новая сборка после возврата сама уберёт лишнее. Эпизоды распаковывать не нужно, прежняя сборка только покажет меньшее их число. Копии с папкой `history/` она не проверит и не восстановит, для этого нужен образ новее (раздел 2b).

### Как повысить версию

Нужно, если прежний код поймёт новый файл неправильно: поле переименовано, у него другой смысл или единица измерения. Новое необязательное поле повышения не требует.

1. В модуле состояния книги объявите формат и шаг, который превращает состояние версии 1 в версию 2. Для фонда и виртуальных портфелей это `FUND_FORMAT` в `storage/fund_ledger.py`.

   ```python
   STATE_FORMAT = StateFormat(2, {1: _upgrade_1})
   ```

2. Передайте его как `state_format=STATE_FORMAT` во все вызовы `read_paper_state` и `commit_paper_tick` этой книги. Состояние XS-книг читает ещё и `hl_xs_meta_combiner.py`. Если пропустить запись, файл получит старую версию с новым содержимым.
3. Проверьте тех, кто открывает файл напрямую: API, метрики, диагностику и фонд. Они версию не проверяют, а до первого тика новой сборки на диске лежит старый файл.
4. Добавьте тест: файл версии 1, тик, файл версии 2, ещё один тик без повторного шага.
5. Перед выкаткой сделайте копию данных (`--run-once data_backup`): она понадобится, если откатываться всё же придётся.

---

## 3. Команды разработки и ручной диагностики

```bash
# Установка окружения
uv sync --extra dev --extra testnet

# Проверка линтера и всех unit-тестов (идентично GitHub Actions CI)
make lint
make test
make frontend-test
make frontend-build
make docker-up   # локальный запуск Nginx + React SPA + FastAPI на http://localhost:8080

# Безопасные 100% read-only живые сканы (без ключей API)
make scan-hip3
make scan-boros
make scan-evm
make bench-mm
.venv/bin/python scripts/analytics/run_cross_dex_arb_scan.py --min-day-vol-usd 500000 --top-n 10
.venv/bin/python scripts/analytics/run_hl_onchain_event_tick.py
.venv/bin/python scripts/analytics/run_hl_frontier_persistence_tick.py
.venv/bin/python scripts/analytics/run_hl_hip3_paper_tick.py

# Безопасный перенос локальных macOS-кронов на Dokploy worker (с бэкапом)
python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl-quant.example.com --apply

# Пересборка автономного HTML-дашборда и Grafana JSON
make dashboard
.venv/bin/python scripts/ops/build_grafana_dashboard.py

# Исторический A/B бэктест Spot+Perp (Baseline vs 7d-фильтр + HLP Auto-Sweep) за 60 дней
.venv/bin/python scripts/analytics/run_hl_spot_perp_backtest.py --coins BTC,ETH,SOL,HYPE,PAXG,ZEC --days 60

# Бэктест кросс-секционных (XS) книг боевым движком на истории Hyperliquid до дня их запуска.
# Пишет frontend/src/data/strategyBacktests.json: эту линию сайт рисует слева от старта реального теста.
# Перезапускайте только при смене настроек книги: Hyperliquid хранит около 208 дней часовых свечей
.venv/bin/python scripts/analytics/build_strategy_backtests.py --cache-dir /tmp/hl-history

# Монте-Карло симулятор Autopilot: 100 вариантов будущего × 14 дней + 4 стресс-сценария,
# сравнение текущего конфига с кандидатом (read-only: живые data/ не меняются)
.venv/bin/python scripts/analytics/run_hl_autopilot_scenarios.py --paths 100 --days 14 \
  --candidate max_rebalance_step_weight=0.12

# Ручная отправка утреннего Telegram-дайджеста окупаемости (в проде уходит автоматически >= 08:00 UTC)
.venv/bin/python scripts/analytics/run_hl_payback_digest.py

# Синхронизация docs/wiki/*.md -> GitHub Wiki
zsh scripts/ops/publish_wiki.sh
```

---

## 4. Проектные скиллы для ИИ-агентов (`.agents/skills/`)

Репозиторий включает **5 модульных runbook-скиллов** (автоматически обнаруживаются Antigravity, Claude Code, Codex и Gemini CLI по принципу progressive disclosure):
1. **`hl-mm-and-microstructure`** (`.agents/skills/hl-mm-and-microstructure/SKILL.md`) — запись `bbo + l2Book`, калибровка $(\kappa, \kappa_{\text{non-adv}})$ и `replenishment_half_life_sec`, обучение `< 20 µs` `T-KAN` (`hl_lob_tkan.py`), запуск MM / `ALO` экзекутора с `STP`, `surveillance_meta` и `ex-BTC` атрибуцией.
2. **`hl-carry-hip3-and-boros`** (`.agents/skills/hl-carry-hip3-and-boros/SKILL.md`) — дельта-нейтральные рукава (`Spot+Perp`, `5-DEX`, `CEX×DEX` с `maker_subslot_lvr_bps`, `Stat-Arb`), `HIP-3` split-margin и сессии `23x5`/`KRX`, `Pendle Boros` TTM-пороги, логит-котирование `[0, 1]`, политика фонда `Autopilot`, Yield Stack и `Payback`.
3. **`hl-live-desk-and-observability`** (`.agents/skills/hl-live-desk-and-observability/SKILL.md`) — маршруты FastAPI (`ARTIFACT_SLA_MINUTES`), метрики OpenMetrics, Grafana, Live Desk (`Simple/PRO`, `SIWE`), страница `/wiki` и хроника `/whats-new`.
4. **`hl-pr-release-and-dokploy`** (`.agents/skills/hl-pr-release-and-dokploy/SKILL.md`) — работа в изолированном `git worktree` при грязном дереве, прохождение обязательных проверок `Protect main (PR + CI)`, публикация Wiki и выкатка/откат неизменяемых образов `:sha-*` в Dokploy.
5. **`hl-alpha-research-protocol`** (`.agents/skills/hl-alpha-research-protocol/SKILL.md`) — поиск новых источников доходности с лимитом попыток, трёхэтапным отбором и проверкой пользы для фонда.
