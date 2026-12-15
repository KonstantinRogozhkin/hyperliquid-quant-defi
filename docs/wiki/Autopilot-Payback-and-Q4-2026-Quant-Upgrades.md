# Autopilot Аллокатор, Окупаемость (`Payback Gate`) и Quant R&D осени 2026

Страница объединяет портфельный слой **`hyperliquid-quant-defi`** (`hl_autopilot.py`, `hl_payback.py`, `hl_portfolio_netting.py`, `hl_stat_arb_paper.py`, `hl_cex_dex_paper.py`) и пакет микроструктурных улучшений осени 2026 года (`PR #77`, `PR #78`, `PR #79`).

---

## 1. Мульти-стратегийный аллокатор `Autopilot` (`hl_autopilot.py`)

> Код аллокатора лежит в пакете `src/hl_quant/autopilot/` (`config`, `sleeve_metrics`, `caps`, `weights`, `tick` и др.); `hl_autopilot.py` остаётся публичной точкой входа и реэкспортирует его.

Вдохновлён институциональной архитектурой *Neutral Autopilot*:
- **Рыночно-нейтральное ядро (`80–85%`):** объединяет проверенные рукава `spot_perp_paper`, `cross_dex_paper`, `cex_dex_paper`, `stat_arb_paper`, `hip3_paper` и `mm_as_sleeve` через shrinkage inverse-volatility risk-parity с капом `<= 40%` на один рукав. Экспериментальные высокооборотные контуры (`metamodel_paper`) изолированы в UI **Sandbox** (`0%` веса при `Sharpe < 0.50`).
- **Двухуровневый резерв ликвидности (`>= 10–15%`) и `Idle HLP Auto-Sweep`:** горячий буфер `Tier-0 Lending / USDC` + доходный резерв `HLP` (`<= 10%` базово, с авто-переливом временно простаивающего кэша до `65%` потолка при сохранении мгновенной маржи под новые входы).
- **Рукав `Crisis-CTA` (`<= 5%`) с защитой от шорт-сквиза (`Citadel -3.0σ Guard`):**
  - Строит мульти-горизонтный `10d/20d/40d` TSMOM сигнал (`compute_tsmom_signal_with_zscore`) по `BTC, ETH, SOL, HYPE, PAXG` и ликвидным `HIP-3` акциям (`NVDA`, `MU`).
  - **Squeeze Guard (`enable_cta_squeeze_guard=True`):** когда средний z-score тренда проваливается ниже **`-3.0σ`** одновременно с экстремально отрицательным фандингом (`<= -25% APR`), целевой шорт-вес принудительно урезается на `50%` *после* применения лимита `cta_max_asset_weight`, защищая портфель от резких short-covering ралли на корпоративных байбэках.
- **Deadband & Payback Rebalancing:** пропускает платные ребалансировки внутри коридора `3.0%`, если прирост ожидаемого кэрри не окупает `5.0 б.п.` транзакционных издержек.

---

## 2. Кросс-рукавный неттинг и `Self-Trade Prevention` (`hl_portfolio_netting.py`)

1. **Внутренний неттинг дельты (`build_autopilot_netting_snapshot`):** агрегирует знаковые экспозиции всех рукавов (включая внутрирукавные пересечения пар в `stat_arb_paper`, например `HYPE/SOL` + `SOL/SUI`) и рассчитывает прямую экономию комиссий (`netting_efficiency_pct`).
2. **Межсубаккаунтный `STP` (`check_subaccount_stp_conflicts`):** при работе нескольких рукавов на изолированных адресах из `SubAccountRegistry` блокирует ордера-кандидаты, чья лимитная цена пересекает или совпадает со встречной открытой котировкой соседнего суб-аккаунта (`mm_as_sleeve` vs `stat_arb_paper`).

---

## 3. `CEX × DEX`, `Stat-Arb` и отсев умирающих альтов

- **`hl_cex_dex_paper.py` (`HL × {OKX, Bybit, Binance}`):** дельта-нейтральный фандинг/базис с жёстким лимитом концентрации `<= 25%` капитала на одну CEX, проверкой L2 VWAP глубины и параметром **`maker_subslot_lvr_bps`** (*Second Thoughts: 1s subslots*, `arXiv:2601.00738`). В `execution_stress.py` добавлены аналитическая оценка `estimate_subslot_maker_lvr_bps` и сценарий Монте-Карло `SUBSLOT_LVR_SCENARIO`.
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
