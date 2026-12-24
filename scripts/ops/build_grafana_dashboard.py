#!/usr/bin/env python3
"""Generate the institutional 8-row Grafana v2 dashboard JSON for Hyperliquid Quant DeFi.

Produces ``docs/grafana/hyperliquid_quant_defi_dashboard.json`` with:
- Zero overlapping grid coordinates
- ``instant: true`` on all Stat / Table / BarGauge queries (eliminating single-scrape 'No data')
- ``max by (...)`` Prometheus table aggregations + ``merge`` transformations so all multi-metric
  tables (All-Strategies Leaderboard, Autopilot Sleeves, Testnet Positions, Boros Fixed Funding,
  Worker Jobs) join cleanly into one row per entity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DS = {"type": "prometheus", "uid": "${datasource}"}


def _target(
    ref_id: str,
    expr: str,
    *,
    legend: str = "",
    instant: bool = False,
    table: bool = False,
) -> dict[str, Any]:
    t: dict[str, Any] = {
        "refId": ref_id,
        "expr": expr,
        "datasource": DS,
    }
    if legend:
        t["legendFormat"] = legend
    if instant:
        t["instant"] = True
        t["range"] = False
    if table:
        t["format"] = "table"
    return t


def _stat(
    pid: int,
    title: str,
    expr: str,
    x: int,
    y: int,
    w: int,
    h: int = 4,
    *,
    description: str | None = None,
    unit: str | None = None,
    decimals: int | None = None,
    mappings: list[dict[str, Any]] | None = None,
    thresholds: list[dict[str, Any]] | None = None,
    color_mode: str = "value",
) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    if unit:
        defaults["unit"] = unit
    if decimals is not None:
        defaults["decimals"] = decimals
    if mappings:
        defaults["mappings"] = mappings
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
    panel: dict[str, Any] = {
        "id": pid,
        "type": "stat",
        "title": title,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": [_target("A", expr, instant=True)],
        "options": {
            "reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": ""},
            "orientation": "auto",
            "textMode": "auto",
            "colorMode": color_mode,
            "graphMode": "none",
            "justifyMode": "auto",
        },
        "fieldConfig": {"defaults": defaults, "overrides": []},
    }
    if description:
        panel["description"] = description
    return panel


def _row(pid: int, title: str, y: int) -> dict[str, Any]:
    return {
        "id": pid,
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
    }


def _timeseries(
    pid: int,
    title: str,
    targets: list[dict[str, Any]],
    x: int,
    y: int,
    w: int,
    h: int = 7,
    *,
    description: str | None = None,
    unit: str | None = None,
    decimals: int | None = None,
    thresholds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "custom": {
            "drawStyle": "line",
            "lineInterpolation": "smooth",
            "lineWidth": 2,
            "fillOpacity": 10,
            "showPoints": "auto",
            "spanNulls": True,
        }
    }
    if unit:
        defaults["unit"] = unit
    if decimals is not None:
        defaults["decimals"] = decimals
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
    panel: dict[str, Any] = {
        "id": pid,
        "type": "timeseries",
        "title": title,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": targets,
        "options": {
            "legend": {"displayMode": "table", "placement": "bottom", "calcs": ["lastNotNull", "min", "max"]},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
        "fieldConfig": {"defaults": defaults, "overrides": []},
    }
    if description:
        panel["description"] = description
    return panel


def _bargauge(
    pid: int,
    title: str,
    targets: list[dict[str, Any]],
    x: int,
    y: int,
    w: int,
    h: int = 7,
    *,
    description: str | None = None,
    unit: str | None = None,
    thresholds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    if unit:
        defaults["unit"] = unit
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
    panel: dict[str, Any] = {
        "id": pid,
        "type": "bargauge",
        "title": title,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": targets,
        "options": {
            "reduceOptions": {"values": False, "calcs": ["lastNotNull"], "fields": ""},
            "orientation": "horizontal",
            "displayMode": "gradient",
            "showUnfilled": True,
        },
        "fieldConfig": {"defaults": defaults, "overrides": []},
    }
    if description:
        panel["description"] = description
    return panel


def _override(field_name: str, props: list[dict[str, Any]]) -> dict[str, Any]:
    return {"matcher": {"id": "byName", "options": field_name}, "properties": props}


def _strategy_leaderboard_table(
    pid: int,
    title: str,
    description: str,
    category_regex: str,
    x: int,
    y: int,
    w: int,
    h: int,
) -> dict[str, Any]:
    sel = f'{{category=~"{category_regex}"}}'
    return {
        "id": pid,
        "type": "table",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": [
            _target("A", f"max by (strategy, category, mode) (hl_strategy_status_ok{sel})", instant=True, table=True),
            _target("B", f"max by (strategy, category, mode) (hl_strategy_equity_usd{sel})", instant=True, table=True),
            _target("C", f"max by (strategy, category, mode) (hl_strategy_return_pct{sel})", instant=True, table=True),
            _target("D", f"max by (strategy, category, mode) (hl_strategy_net_return_pct{sel})", instant=True, table=True),
            _target("E", f"max by (strategy, category, mode) (hl_strategy_net_pnl_usd{sel})", instant=True, table=True),
            _target("F", f"max by (strategy, category, mode) (hl_strategy_funding_pnl_usd{sel})", instant=True, table=True),
            _target("G", f"max by (strategy, category, mode) (hl_strategy_costs_usd{sel})", instant=True, table=True),
            _target("H", f"max by (strategy, category, mode) (hl_strategy_live_apr_pct{sel})", instant=True, table=True),
            _target("I", f"max by (strategy, category, mode) (hl_strategy_open_positions{sel})", instant=True, table=True),
            _target("J", f"max by (strategy, category, mode) (hl_strategy_leverage{sel})", instant=True, table=True),
            _target("K", f"max by (strategy, category, mode) (hl_strategy_max_dd_pct{sel})", instant=True, table=True),
            _target("L", f"max by (strategy, category, mode) (hl_strategy_share_price{sel})", instant=True, table=True),
        ],
        "transformations": [
            {"id": "merge", "options": {}},
            {
                "id": "organize",
                "options": {
                    "excludeByName": {"Time": True},
                    "renameByName": {
                        "strategy": "Strategy",
                        "category": "Category",
                        "mode": "Mode",
                        "Value #A": "Status",
                        "Value #B": "Equity ($)",
                        "Value #C": "Gross Ret %",
                        "Value #D": "Net HWM %",
                        "Value #E": "Net PnL ($)",
                        "Value #F": "Funding/Yield ($)",
                        "Value #G": "Costs ($)",
                        "Value #H": "Capital-Weighted Live Carry APR %",
                        "Value #I": "Positions",
                        "Value #J": "Leverage",
                        "Value #K": "Max DD %",
                        "Value #L": "Share Px",
                    },
                },
            },
        ],
        "options": {"showHeader": True, "sortBy": [{"displayName": "Capital-Weighted Live Carry APR %", "desc": True}]},
        "fieldConfig": {
            "defaults": {"custom": {"align": "auto", "cellOptions": {"type": "auto"}}},
            "overrides": [
                _override(
                    "Status",
                    [
                        {
                            "id": "mappings",
                            "value": [
                                {
                                    "type": "value",
                                    "options": {
                                        "1": {"text": "OK", "color": "green"},
                                        "0": {"text": "ALERT", "color": "red"},
                                    },
                                }
                            ],
                        },
                        {"id": "custom.cellOptions", "value": {"type": "color-background"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 1}]}},
                    ],
                ),
                _override("Equity ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 2}]),
                _override(
                    "Gross Ret %",
                    [
                        {"id": "unit", "value": "percent"},
                        {"id": "decimals", "value": 3},
                        {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 0}]}},
                    ],
                ),
                _override(
                    "Net HWM %",
                    [
                        {"id": "unit", "value": "percent"},
                        {"id": "decimals", "value": 3},
                        {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 0}]}},
                    ],
                ),
                _override(
                    "Net PnL ($)",
                    [
                        {"id": "unit", "value": "currencyUSD"},
                        {"id": "decimals", "value": 2},
                        {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 0}]}},
                    ],
                ),
                _override("Funding/Yield ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 2}]),
                _override("Costs ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 2}]),
                _override(
                    "Capital-Weighted Live Carry APR %",
                    [
                        {"id": "unit", "value": "percent"},
                        {"id": "decimals", "value": 2},
                        {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "text", "value": None}, {"color": "green", "value": 5}]}},
                    ],
                ),
                _override("Positions", [{"id": "decimals", "value": 0}]),
                _override(
                    "Leverage",
                    [
                        {"id": "decimals", "value": 2},
                        {"id": "unit", "value": "suffix:x"},
                        {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "yellow", "value": 2.0}, {"color": "red", "value": 3.0}]}},
                    ],
                ),
                _override(
                    "Max DD %",
                    [
                        {"id": "unit", "value": "percent"},
                        {"id": "decimals", "value": 2},
                        {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "yellow", "value": 2.0}, {"color": "red", "value": 5.0}]}},
                    ],
                ),
                _override("Share Px", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 4}]),
            ],
        },
    }


PANEL_RU_DESCRIPTIONS: dict[str, str] = {
    "Worker Status": "Показывает, жив ли фоновый воркер планировщика: UP — пульс свежий (<=5 мин), DOWN — воркер остановлен или завис.",
    "Heartbeat Age": "Сколько секунд прошло с последнего сигнала жизни воркера. Норма — до 60 сек; выше 300 сек срабатывает алерт.",
    "Healthy Jobs": "Доля активных фоновых задач, которые завершились без ошибок и не зависли.",
    "Failed Jobs": "Количество задач планировщика, завершившихся с ошибкой на последнем запуске. В идеале — 0.",
    "Testnet Last Cycle": "Статус последнего цикла исполнения ордеров на Testnet (OK или ERROR/остановлен).",
    "NAV Guard Active": "Сработал ли защитный ограничитель скачков капитала (NAV Sanity Guard), который блокирует аномальные переоценки и новые входы.",
    "Open Positions (Core)": "Общее число открытых позиций/пар по основным капитальным стратегиям портфеля (без учёта песочницы).",
    "HLP Vault TVL": "Текущий объём средств (TVL) в основном пуле ликвидности Hyperliquid HLP.",
    "Core Portfolio — Live Results, Capital-Weighted Live Carry APR %, Leverage & Risk Leaderboard": "Сводная таблица всех основных стратегий: капитал, доходность, чистый PnL, текущая годовая ставка (Live APR), число позиций, плечо и просадка. Live APR фонда складывается из рукавов с наблюдаемой ставкой; вес остальных (XS, Micro-Alpha и др.) показывает hl_autopilot_live_apr_uncovered_weight_pct.",
    "Core Portfolio — Normalized NAV Share Price ($1.00 = Inception)": "Динамика цены пая каждой основной стратегии от старта $1.00. Позволяет напрямую сравнивать доходность стратегий с разным капиталом.",
    "Cumulative Return % — Core Strategies vs Crypto & Gold Benchmarks (1Y)": "Накопленная доходность основных стратегий в процентах в сравнении с простым удержанием BTC, ETH, HYPE и золота (PAXG).",
    "Autopilot Gross Equity": "Полный капитал мастер-портфеля Capital Autopilot до вычета комиссий за управление и успех.",
    "Autopilot Net (HWM)": "Чистый капитал мастер-портфеля после вычета комиссий (с учётом High-Water Mark — комиссия за успех берётся только выше исторического пика).",
    "Autopilot Leverage": "Суммарное валовое плечо мастер-портфеля с учётом всех вложенных стратегий.",
    "Max Drift (Deadband 3%)": "Максимальное отклонение фактического веса стратегии от целевого. Ребаланс запускается, когда отклонение превышает порог 3%.",
    "CTA Sleeve % (Cap <=10%)": "Фактическая доля направленного трендового слива Crisis-Alpha CTA в мастер-портфеле (жёсткий лимит — не выше 10%).",
    "Net Directional Exposure": "Чистая направленная позиция портфеля (лонг минус шорт) в % от капитала. Для рыночно-нейтрального портфеля должна быть близка к 0%.",
    "Autopilot Sleeve Allocations — Target vs Actual vs Deadband Drift": "Сравнение целевых и фактических весов каждого слива в Autopilot, их отклонений (Drift %) и суммы в долларах.",
    "Crisis-Alpha CTA Sleeve — Multi-Horizon TSMOM Signals & Weights": "Текущие трендовые сигналы (TSMOM) и веса в долларах/процентах по активам внутри защитного слива Crisis-Alpha CTA.",
    "Spot+Perp Equity": "Текущий капитал бумажного портфеля Spot+Perp (+резерв HLP).",
    "Spot+Perp Blended APR": "Текущая взвешенная годовая доходность Spot+Perp с учётом заработка от фандинга и резерва в HLP.",
    "10% HLP Reserve": "Сумма резервных средств внутри Spot+Perp, размещённая в HLP под базовую доходность.",
    "Spot+Perp Net Delta %": "Остаточный перекос между спотом и перпом в стратегии Spot+Perp. В норме около 0% (полный хедж).",
    "Spot+Perp Min Liq Dist": "Запас хода цены до ближайшей ликвидации короткой перп-ноги в процентах. Чем больше — тем безопаснее.",
    "HIP-3 Margin Utilization": "Какая доля капитала стратегии HIP-3 сейчас заблокирована в марже открытых позиций.",
    "Capital-Weighted Live Carry APR % vs Open-Pair Spread APR — Spot+Perp, HIP-3 & Cross-DEX": "Сравнение реальной годовой доходности на весь капитал с доходностью только по открытым парам.",
    "Carry PnL Attribution — Cumulative Funding vs Basis MTM vs Costs (USD)": "Из чего сложился результат carry-стратегий: накопленный фандинг, переоценка базиса и уплаченные комиссии.",
    "Open HyperCore Spot+Perp Carry Positions": "Список открытых пар Spot+Perp с размером позиции, текущей ставкой APR, плечом и нереализованным PnL.",
    "HIP-3 Oracle Divergence (bps) — Active & Watchlist Pairs (Guard: 15 / 35 bps)": "Расхождение цен оракулов между билдерами HIP-3 в базисных пунктах. Защита блокирует вход >15 bps и закрывает >35 bps.",
    "Testnet Equity & High-Water Mark (USD)": "Динамика баланса живого аккаунта Testnet и его исторического максимума (HWM).",
    "Live Drawdown vs HWM": "Текущая просадка Testnet от исторического пика капитала в процентах.",
    "Orphan Notional (no 2-sided book)": "Объём зависших («сиротских») позиций на Testnet без парного хеджа, требующих принудительного закрытия.",
    "Testnet Net PnL": "Чистая прибыль/убыток тестового исполнителя за всё время после комиссий.",
    "ALO Fill Rate": "Доля лимитных ALO-ордеров (Post-Only), которые успешно исполнились без отклонения за пересечение стакана.",
    "Maker Share": "Доля сделок на Testnet, исполненных как мейкер (с минимальной или отрицательной комиссией).",
    "VW Markout (bps)": "Средневзвешенный маркаут после сделки в базисных пунктах: плюс означает, что цена пошла в нашу пользу; минус — токсичный поток.",
    "Min Liq Distance": "Минимальное расстояние до ликвидации среди всех открытых позиций на Testnet.",
    "API Reqs / $ Vol": "Количество API-запросов на каждый доллар проторгованного объёма. Помогает контролировать лимиты биржи.",
    "Skipped Unquoted": "Сколько монет было пропущено при котировании из-за отсутствия ликвидности или сработавших фильтров.",
    "Testnet Per-Coin Positions, Net PnL, Maker %, Liq Distance & ADL Rank": "Детальная таблица по каждой монете на Testnet: размер позиции, PnL, доля мейкера, дистанция до ликвидации и риск автоделевериджинга (ADL).",
    "HLP Benchmark APR": "Текущая годовая доходность пассивного вложения в пул HLP на Hyperliquid (базовый ориентир для всех стратегий).",
    "Best Composable Loop": "Лучшая чистая доходность (APR) среди дельта-нейтральных цепочек на HyperEVM (LST + лендинг + шорт перп / Boros).",
    "HLP All-Time MM PnL": "Совокупный исторический результат маркет-мейкинга пула HLP на Hyperliquid.",
    "Boros Active HL Markets": "Число активных рынков фиксированной ставки фандинга Hyperliquid на протоколе Pendle Boros.",
    "USDT0 Peg Discount (bps)": "Отклонение курса USDT0 от $1 на HyperEVM в базисных пунктах. Помогает ловить дисконт при входе и выходе.",
    "L1Read Max Drift (bps)": "Максимальная задержка/рассинхронизация цен между HyperCore (L1) и HyperEVM (L1Read precompile) в bps.",
    "HLP APR vs Best HyperEVM Composable Yield Stack (%)": "Сравнение доходности пассивного HLP и лучшей стратегии HyperEVM Yield Stack во времени.",
    "Pendle Boros — Live Fixed-Funding Bid APR vs Floating Spread": "Таблица рынков Pendle Boros: фиксированная ставка покупателя (Bid APR), текущий плавающий фандинг и разница (спред).",
    "H2 Whale Liquidation Walls (0–5% from Mark, USD)": "Объём крупных кластеров ликвидаций (стен) в пределах 0–5% от текущей цены, от которых работает стратегия отскока H2.",
    "Avellaneda-Stoikov Empirical Kappa (/bp) & R²": "Откалиброванная плотность потока заявок (kappa) и качество подгонки модели (R²) по монетам для маркет-мейкера.",
    "AS-MM Latency p50": "Медианная задержка расчёта котировок маркет-мейкера в микросекундах.",
    "AS-MM Latency p99": "99-й перцентиль задержки расчёта котировок маркет-мейкера в микросекундах (хвостовые тормоза).",
    "AS-MM Throughput": "Пропускная способность движка маркет-мейкера (тиков в секунду).",
    "HIP-3 24h Builder Vol": "Суточный объём торгов на рынках билдеров HIP-3 в долларах.",
    "5-DEX Top Spread APR": "Максимальный годовой спред фандинга, найденный сканером между Hyperliquid и 4 другими DEX/CEX.",
    "Spot+Perp L2 Eligible": "Сколько пар Spot+Perp прямо сейчас проходят все фильтры ликвидности и проскальзывания стакана (L2).",
    "All 16 UTC Worker Jobs — Live Status, Runs & Duration": "Таблица всех фоновых задач воркера: расписание, статус последнего прогона, число успехов/ошибок и длительность.",
    "Artifact Freshness Age (min · Intraday)": "Возраст выходных файлов (артефактов) в минутах. Красный цвет — данные устарели дольше допустимого SLA.",
    "Autopilot Breakeven Gap": "Сколько долларов ещё нужно заработать портфелю, чтобы полностью окупить все затраты на вход и выход (Payback).",
    "Autopilot Net Carry ($/day)": "Текущая скорость чистого ежедневного заработка портфеля ($/день) после комиссий.",
    "Autopilot HLP Reserve": "Суммарный капитал в резерве HLP по данным модуля Payback.",
    "Mainnet Go-Live Readiness": "Интегральная оценка готовности к переходу на реальный Mainnet (0–100%) по объективным критериям стабильности и окупаемости.",
    "Net Carry Velocity by Core Strategy ($/day)": "Дневная скорость чистого заработка в долларах по каждой основной стратегии.",
    "Entry + Exit Fee Budget Recovered (% · Core)": "Какой процент комиссий за вход и выход уже окупился заработанным фандингом/доходностью (100% = полная окупаемость).",
    "Experiments & R&D Sandbox — Isolated Leaderboard (0% Weight in Capital Autopilot)": "Таблица экспериментальных стратегий с 0% весом в Autopilot (Metamodel, Live Testnet ALO, Paper MM Queue).",
    "Experimental Open Positions": "Количество открытых позиций в экспериментальных/тестовых стратегиях.",
    "Experiments & Sandbox — Normalized NAV Share Price ($1.00 = Inception)": "Цена пая экспериментальных стратегий (от $1.00) для оценки R&D без влияния на основной капитал.",
    "Experiments & Sandbox — Cumulative Return %": "Накопленная доходность экспериментальных стратегий в процентах.",
    # New Row 11 & 12 widgets
    "Look-Through Idle Cash (0%)": "Реальная доля денег по всему портфелю (включая кэш внутри стратегий), которая прямо сейчас лежит мёртвым грузом под 0%.",
    "Look-Through HLP Share": "Сквозная доля капитала в HLP по всему портфелю: мастер-резерв Autopilot плюс внутренний HLP внутри Spot+Perp.",
    "Expected Blended Net APR": "Расчётная взвешенная чистая годовая доходность всего портфеля прямо сейчас с учётом фактической загрузки денег.",
    "Portfolio Net BTC Beta": "Сквозная чувствительность всего портфеля к движению цены BTC. Для нейтрального портфеля должна быть близка к 0.",
    "Autopilot Cum. Turnover ($)": "Накопленный оборот ребалансировок мастер-портфеля в долларах (показывает, сколько капитала перекладывалось).",
    "HLP Delta-Hedge Ratio": "Какой процент направленной дельты пула HLP фактически перекрыт перп-хеджем (100% = полный хедж).",
    "Воронка отказов по гейтам (Gate Rejections)": "Сколько перспективных сигналов было отсеяно фильтрами и по какой причине (проскальзывание, база, стабильность, лимит маржи).",
    "Причины закрытия сделок (Trade Exits)": "Статистика причин закрытия позиций (переворот спреда, падение APR ниже порога, стоп-лосс, таймаут). Помогает выявить преждевременные выходы.",
    "P&L Bridge по сливам Autopilot ($)": "Вклад каждой отдельной стратегии в итоговый долларовый результат мастер-портфеля Autopilot (кто заработал, а кто проел прибыль).",
    "Медианное время удержания сделок (p50, часы)": "Медианная длительность удержания закрытых сделок в часах. Слишком короткое время (<6ч) говорит о лишнем дёргании (whipsaw) и сливе на комиссиях.",
    "A-S MM v3 — Разложение PnL ($)": "Разбивка результата маркет-мейкера на 5 частей: заработок на спреде, потери на токсичном потоке, переоценка инвентаря, комиссии мейкера и фандинг.",
    "A-S MM v3 — Кривая маркаута (1s–60s, bps)": "Поведение цены после исполнения котировок на горизонтах от 1 до 60 секунд. Отличает быстрый шум стакана от реального токсичного потока.",
    "MM Calibration Non-Zero Max Depth (bps)": "Максимальная глубина стакана (bps), где калибровка нашла реальные сделки. Значение 0 означает сбой калибровки (как на HYPE).",
    "HyperEVM Yield Stack — Net APR по пулам (%)": "Чистая доходность по каждому конкретному пулу и протоколу HyperEVM (с учётом типа ставки — фиксированная Boros или плавающая).",
    "Воронка исполнения ордеров (Execution Funnel)": "Путь ордеров на бирже за последние 7 дней: отправлено, отклонено ALO (пересечение), отменено по таймауту, исполнено полностью.",
    "Запас маржи по биржам (%)": "Сколько свободного запаса маржи (%) осталось на каждой подключённой бирже (HL, Binance, Bybit, OKX, Lighter, Extended).",
    "Micro-Alpha Net Capture 5m (bps)": "Средний чистый захват движения через 5 минут после часового расчёта (:00 settlement) в базисных пунктах.",
    "HLP Residual Delta ($)": "Неперекрытый остаток направленного риска HLP в долларах после учёта дельта-хеджа.",
    "HyperEVM RPC Latency p95 (ms)": "95-й перцентиль времени отклика RPC-узла HyperEVM в миллисекундах. Выше 150 мс — риск проскальзывания и устаревания данных.",
    "Tracking Error — Missed Fills (bps)": "Потери живого исполнения на Testnet относительно бумажной модели из-за пропущенных заливок (missed fills) в bps. Нет данных, пока отчёт Testnet не содержит tracking_error_components_bps.",
}


def build_dashboard() -> dict[str, Any]:
    panels: list[dict[str, Any]] = []
    pid = 0

    def next_id() -> int:
        nonlocal pid
        pid += 1
        return pid

    # =========================================================================
    # ROW 1: Executive Desk & Worker Health (y=0..4)
    # =========================================================================
    panels.append(_row(next_id(), "1. Executive Desk & Worker Health", 0))
    panels.append(
        _stat(
            next_id(),
            "Worker Status",
            "hl_worker_up",
            0,
            1,
            3,
            mappings=[{"type": "value", "options": {"1": {"text": "ONLINE", "color": "green"}, "0": {"text": "DOWN", "color": "red"}}}],
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 1}],
            color_mode="background",
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Heartbeat Age",
            "hl_worker_heartbeat_age_seconds",
            3,
            1,
            3,
            unit="s",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 120}, {"color": "red", "value": 300}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Healthy Jobs",
            "hl_worker_jobs_healthy_ratio",
            6,
            1,
            3,
            unit="percentunit",
            decimals=0,
            thresholds=[{"color": "blue", "value": None}, {"color": "green", "value": 0.9}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Failed Jobs",
            "sum(hl_worker_job_failed)",
            9,
            1,
            3,
            decimals=0,
            thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
            color_mode="background",
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Testnet Last Cycle",
            "hl_testnet_last_cycle_ok",
            12,
            1,
            3,
            mappings=[{"type": "value", "options": {"1": {"text": "OK", "color": "green"}, "0": {"text": "KILL-SWITCH", "color": "red"}}}],
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 1}],
            color_mode="background",
        )
    )
    panels.append(
        _stat(
            next_id(),
            "NAV Guard Active",
            "hl_desk_nav_guard_active",
            15,
            1,
            3,
            decimals=0,
            mappings=[{"type": "value", "options": {"0": {"text": "OK", "color": "green"}, "1": {"text": "ACTIVE", "color": "red"}}}],
            thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
            color_mode="background",
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Open Positions (Core)",
            "hl_desk_total_open_positions",
            18,
            1,
            3,
            decimals=0,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "HLP Vault TVL",
            "hl_hlp_tvl_usd",
            21,
            1,
            3,
            unit="currencyUSD",
        )
    )

    # =========================================================================
    # ROW 2: CORE PORTFOLIO LEADERBOARD & LIVE PERFORMANCE TRACKING (y=5..22)
    # =========================================================================
    panels.append(_row(next_id(), "2. Core Portfolio — Live Leaderboard & Performance Tracking", 5))
    panels.append(
        _strategy_leaderboard_table(
            next_id(),
            "Core Portfolio — Live Results, Capital-Weighted Live Carry APR %, Leverage & Risk Leaderboard",
            "Core capital-allocated sleeves across Capital Autopilot, HyperCore Spot+Perp (+10% HLP), Stat-Arb, CEX-DEX, Cross-DEX v2, HIP-3 Split-Margin, Boros, Micro-Alpha, Crisis-CTA, and HLP Benchmark.",
            "Master Vault|Market Neutral|Stat-Arb|Rates|MicroAlpha|Event Driven|Directional CTA|Benchmark",
            0,
            6,
            24,
            9,
        )
    )

    panels.append(
        _timeseries(
            next_id(),
            "Core Portfolio — Normalized NAV Share Price ($1.00 = Inception)",
            [
                _target("A", 'hl_strategy_share_price{category=~"Master Vault|Market Neutral|Stat-Arb|Rates|MicroAlpha|Event Driven|Directional CTA"}', legend="{{strategy}} ({{category}})"),
            ],
            0,
            15,
            12,
            h=8,
            unit="currencyUSD",
            decimals=4,
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Cumulative Return % — Core Strategies vs Crypto & Gold Benchmarks (1Y)",
            [
                _target("A", 'hl_strategy_return_pct{category=~"Master Vault|Market Neutral|Stat-Arb|Rates|MicroAlpha|Event Driven|Directional CTA"}', legend="{{strategy}}"),
                _target("B", "hl_benchmark_return_pct", legend="Benchmark {{asset}} (1Y)"),
            ],
            12,
            15,
            12,
            h=8,
            unit="percent",
            decimals=2,
        )
    )


    # =========================================================================
    # ROW 3: Capital Autopilot Master Vault & Crisis-Alpha CTA (y=23..35)
    # =========================================================================
    panels.append(_row(next_id(), "3. Capital Autopilot Master Vault & Crisis-Alpha CTA (<=5% Cap)", 23))
    panels.append(_stat(next_id(), "Autopilot Gross Equity", "hl_autopilot_gross_equity_usd", 0, 24, 4, unit="currencyUSD"))
    panels.append(_stat(next_id(), "Autopilot Net (HWM)", "hl_autopilot_net_equity_usd", 4, 24, 4, unit="currencyUSD"))
    panels.append(
        _stat(
            next_id(),
            "Autopilot Leverage",
            "hl_autopilot_gross_leverage",
            8,
            24,
            4,
            decimals=2,
            unit="suffix:x",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 2.0}, {"color": "red", "value": 3.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Max Drift (Deadband 3%)",
            "hl_autopilot_max_drift_pct",
            12,
            24,
            4,
            unit="percent",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 2.5}, {"color": "red", "value": 5.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "CTA Sleeve % (Cap <=10%)",
            "hl_autopilot_directional_sleeve_pct",
            16,
            24,
            4,
            unit="percent",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 10.1}, {"color": "red", "value": 11.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Net Directional Exposure",
            "hl_autopilot_directional_exposure_pct",
            20,
            24,
            4,
            unit="percent",
            decimals=2,
        )
    )

    panels.append(
        {
            "id": next_id(),
            "type": "table",
            "title": "Autopilot Sleeve Allocations — Target vs Actual vs Deadband Drift",
            "datasource": DS,
            "gridPos": {"h": 7, "w": 12, "x": 0, "y": 28},
            "targets": [
                _target("A", "max by (sleeve, category) (hl_autopilot_sleeve_target_pct)", instant=True, table=True),
                _target("B", "max by (sleeve, category) (hl_autopilot_sleeve_actual_pct)", instant=True, table=True),
                _target("C", "max by (sleeve, category) (hl_autopilot_sleeve_drift_pct)", instant=True, table=True),
                _target("D", "max by (sleeve, category) (hl_autopilot_sleeve_allocation_usd)", instant=True, table=True),
            ],
            "transformations": [
                {"id": "merge", "options": {}},
                {
                    "id": "organize",
                    "options": {
                        "excludeByName": {"Time": True},
                        "renameByName": {
                            "sleeve": "Sleeve",
                            "category": "Category",
                            "Value #A": "Target %",
                            "Value #B": "Actual %",
                            "Value #C": "Drift %",
                            "Value #D": "Allocation ($)",
                        },
                    },
                },
            ],
            "fieldConfig": {
                "defaults": {},
                "overrides": [
                    _override("Target %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 1}]),
                    _override("Actual %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 1}]),
                    _override("Drift %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 2}]),
                    _override("Allocation ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 0}]),
                ],
            },
        }
    )
    panels.append(
        {
            "id": next_id(),
            "type": "table",
            "title": "Crisis-Alpha CTA Sleeve — Multi-Horizon TSMOM Signals & Weights",
            "datasource": DS,
            "gridPos": {"h": 7, "w": 12, "x": 12, "y": 28},
            "targets": [
                _target("A", "max by (coin) (hl_autopilot_cta_signal)", instant=True, table=True),
                _target("B", "max by (coin) (hl_autopilot_cta_weight)", instant=True, table=True),
                _target("C", "max by (coin) (hl_autopilot_cta_ann_vol_pct)", instant=True, table=True),
            ],
            "transformations": [
                {"id": "merge", "options": {}},
                {
                    "id": "organize",
                    "options": {
                        "excludeByName": {"Time": True},
                        "renameByName": {
                            "coin": "Asset",
                            "Value #A": "TSMOM Signal",
                            "Value #B": "CTA Weight",
                            "Value #C": "20D Ann Vol %",
                        },
                    },
                },
            ],
            "fieldConfig": {
                "defaults": {},
                "overrides": [
                    _override(
                        "TSMOM Signal",
                        [
                            {"id": "decimals", "value": 3},
                            {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                            {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 0}]}},
                        ],
                    ),
                    _override("CTA Weight", [{"id": "unit", "value": "percentunit"}, {"id": "decimals", "value": 1}]),
                    _override("20D Ann Vol %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 1}]),
                ],
            },
        }
    )

    # =========================================================================
    # ROW 4: HyperCore Spot+Perp (+10% HLP), HIP-3 & Cross-DEX Carry (y=35..54)
    # =========================================================================
    panels.append(_row(next_id(), "4. HyperCore Spot+Perp (+10% HLP), HIP-3 Split-Margin & Cross-DEX v2", 35))
    panels.append(_stat(next_id(), "Spot+Perp Equity", "hl_spot_perp_equity_usd", 0, 36, 4, unit="currencyUSD"))
    panels.append(_stat(next_id(), "Spot+Perp Blended APR", "hl_spot_perp_blended_apr_pct", 4, 36, 4, unit="percent"))
    panels.append(_stat(next_id(), "10% HLP Reserve", "hl_spot_perp_hlp_reserve_usd", 8, 36, 4, unit="currencyUSD"))
    panels.append(
        _stat(
            next_id(),
            "Spot+Perp Net Delta %",
            "hl_spot_perp_net_delta_pct",
            12,
            36,
            4,
            unit="percent",
            decimals=3,
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": -1.0}, {"color": "red", "value": 1.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Spot+Perp Min Liq Dist",
            "hl_spot_perp_min_perp_liq_distance_pct",
            16,
            36,
            4,
            unit="percent",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 20}, {"color": "green", "value": 35}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "HIP-3 Margin Utilization",
            "hl_hip3_paper_margin_utilization_pct",
            20,
            36,
            4,
            unit="percent",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 65}, {"color": "red", "value": 80}],
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Capital-Weighted Live Carry APR % vs Open-Pair Spread APR — Spot+Perp, HIP-3 & Cross-DEX",
            [
                _target("A", 'hl_strategy_live_apr_pct{strategy=~"spot_perp_hlp|hip3_split_margin|cross_dex_v2"}', legend="Capital-Weighted {{strategy}}"),
                _target("B", "hl_hip3_paper_avg_pair_apr_pct", legend="HIP-3 Avg Open Pair APR"),
                _target("C", "hl_cross_dex_paper_avg_pair_apr_pct", legend="Cross-DEX Avg Open Pair APR"),
                _target("D", "hl_spot_perp_position_live_apr_pct", legend="Spot+Perp {{symbol}}"),
                _target("E", "hl_hip3_paper_pair_live_apr_pct", legend="HIP-3 {{symbol}} ({{short_dex}}/{{long_dex}})"),
                _target("F", "hl_cross_dex_paper_pair_live_apr_pct", legend="Cross-DEX {{coin}} ({{other_dex}})"),
            ],
            0,
            40,
            12,
            h=7,
            description="Compares Capital-Weighted Live Carry APR % (deployed leg notional * spread APR / strategy equity, accounting for idle cash buffers) against unweighted open-pair average APR (hl_hip3_paper_avg_pair_apr_pct, hl_cross_dex_paper_avg_pair_apr_pct) and per-pair spread APRs.",
            unit="percent",
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Carry PnL Attribution — Cumulative Funding vs Basis MTM vs Costs (USD)",
            [
                _target("A", "(sum(hl_spot_perp_funding_usd) or vector(0)) + (sum(hl_spot_perp_hlp_yield_usd) or vector(0))", legend="Spot+Perp Funding+HLP"),
                _target("B", "hl_hip3_paper_funding_usd", legend="HIP-3 Funding"),
                _target("C", "hl_cross_dex_paper_funding_usd", legend="Cross-DEX Funding"),
                _target(
                    "D",
                    "(sum(hl_spot_perp_basis_mtm_usd) or vector(0)) + (sum(hl_hip3_paper_basis_mtm_usd) or vector(0)) + (sum(hl_cross_dex_paper_basis_mtm_usd) or vector(0))",
                    legend="Total Basis MTM",
                ),
                _target(
                    "E",
                    "-((sum(hl_spot_perp_costs_usd) or vector(0)) + (sum(hl_hip3_paper_costs_usd) or vector(0)) + (sum(hl_cross_dex_paper_costs_usd) or vector(0)))",
                    legend="Total Carry Costs",
                ),
            ],
            12,
            40,
            12,
            h=7,
            unit="currencyUSD",
        )
    )
    panels.append(
        {
            "id": next_id(),
            "type": "table",
            "title": "Open HyperCore Spot+Perp Carry Positions",
            "datasource": DS,
            "gridPos": {"h": 7, "w": 12, "x": 0, "y": 47},
            "targets": [
                _target("A", "max by (symbol, spot_pair, tier) (hl_spot_perp_position_notional_usd)", instant=True, table=True),
                _target("B", "max by (symbol, spot_pair, tier) (hl_spot_perp_position_live_apr_pct)", instant=True, table=True),
                _target("C", "max by (symbol, spot_pair, tier) (hl_spot_perp_position_perp_lev)", instant=True, table=True),
                _target("D", "max by (symbol, spot_pair, tier) (hl_spot_perp_position_net_pnl_usd)", instant=True, table=True),
            ],
            "transformations": [
                {"id": "merge", "options": {}},
                {
                    "id": "organize",
                    "options": {
                        "excludeByName": {"Time": True},
                        "renameByName": {
                            "symbol": "Asset",
                            "spot_pair": "Spot Pair",
                            "tier": "Tier",
                            "Value #A": "Notional ($)",
                            "Value #B": "Live APR %",
                            "Value #C": "Perp Lev",
                            "Value #D": "Net PnL ($)",
                        },
                    },
                },
            ],
            "fieldConfig": {
                "defaults": {},
                "overrides": [
                    _override("Notional ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 0}]),
                    _override("Live APR %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 2}]),
                    _override("Perp Lev", [{"id": "unit", "value": "suffix:x"}, {"id": "decimals", "value": 2}]),
                    _override("Net PnL ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 2}]),
                ],
            },
        }
    )
    panels.append(
        _timeseries(
            next_id(),
            "HIP-3 Oracle Divergence (bps) — Active & Watchlist Pairs (Guard: 15 / 35 bps)",
            [
                _target("A", "hl_hip3_paper_pair_oracle_div_bps", legend="Open {{symbol}}"),
                _target("B", "hl_hip3_persistence_oracle_div_bps", legend="Watch {{symbol}}"),
            ],
            12,
            47,
            12,
            h=7,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 15}, {"color": "red", "value": 30}],
        )
    )

    # =========================================================================
    # ROW 5: Live Testnet ALO Execution & Per-Coin Risk Hygiene (y=54..69)
    # =========================================================================
    panels.append(_row(next_id(), "5. Live Testnet ALO Execution & Per-Coin Risk Hygiene", 54))
    panels.append(
        _timeseries(
            next_id(),
            "Testnet Equity & High-Water Mark (USD)",
            [
                _target("A", "hl_testnet_equity_usd", legend="Equity USD (4h attribution)"),
                _target("B", "hl_testnet_hwm_usd", legend="HWM USD"),
                _target("C", "hl_testnet_live_equity_usd", legend="Live Equity USD (15m probe)"),
            ],
            0,
            55,
            8,
            h=7,
            unit="currencyUSD",
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Live Drawdown vs HWM",
            "hl_testnet_drawdown_pct",
            8,
            55,
            4,
            h=3,
            unit="percent",
            decimals=2,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 2.0}, {"color": "red", "value": 3.5}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Orphan Notional (no 2-sided book)",
            "hl_testnet_live_orphan_notional_usd",
            8,
            58,
            4,
            h=4,
            unit="currencyUSD",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 1}, {"color": "red", "value": 150}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Testnet Net PnL",
            "hl_testnet_net_pnl_usd",
            12,
            55,
            3,
            h=3,
            unit="currencyUSD",
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "ALO Fill Rate",
            "hl_testnet_alo_fill_rate_pct",
            15,
            55,
            3,
            h=3,
            unit="percent",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 70}, {"color": "green", "value": 85}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Maker Share",
            "hl_testnet_maker_share_pct",
            18,
            55,
            3,
            h=3,
            unit="percent",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 80}, {"color": "green", "value": 90}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "VW Markout (bps)",
            "hl_testnet_vw_markout_bps",
            21,
            55,
            3,
            h=3,
            decimals=2,
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Min Liq Distance",
            "hl_testnet_min_liq_distance_pct",
            12,
            58,
            4,
            h=4,
            unit="percent",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 30}, {"color": "green", "value": 50}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "API Reqs / $ Vol",
            "hl_testnet_api_reqs_per_usd_vol",
            16,
            58,
            4,
            h=4,
            decimals=4,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 0.5}, {"color": "red", "value": 0.85}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Skipped Unquoted",
            "hl_testnet_last_cycle_skipped_unquoted",
            20,
            58,
            4,
            h=4,
            decimals=0,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 3}, {"color": "red", "value": 8}],
        )
    )
    panels.append(
        {
            "id": next_id(),
            "type": "table",
            "title": "Testnet Per-Coin Positions, Net PnL, Maker %, Liq Distance & ADL Rank",
            "datasource": DS,
            "gridPos": {"h": 7, "w": 24, "x": 0, "y": 62},
            "targets": [
                _target("A", "max by (coin, leverage_mode) (hl_testnet_position_usd)", instant=True, table=True),
                _target("B", "max by (coin, leverage_mode) (hl_testnet_position_net_pnl_usd)", instant=True, table=True),
                _target("C", "max by (coin, leverage_mode) (hl_testnet_position_maker_share_pct)", instant=True, table=True),
                _target("D", "max by (coin, leverage_mode) (hl_testnet_position_liq_distance_pct)", instant=True, table=True),
                _target("E", "max by (coin, leverage_mode) (hl_testnet_position_adl_rank)", instant=True, table=True),
            ],
            "transformations": [
                {"id": "merge", "options": {}},
                {
                    "id": "organize",
                    "options": {
                        "excludeByName": {"Time": True},
                        "renameByName": {
                            "coin": "Coin",
                            "leverage_mode": "Margin Mode",
                            "Value #A": "Position ($)",
                            "Value #B": "Net PnL ($)",
                            "Value #C": "Maker %",
                            "Value #D": "Liq Dist %",
                            "Value #E": "ADL Rank",
                        },
                    },
                },
            ],
            "options": {"showHeader": True, "sortBy": [{"displayName": "Position ($)", "desc": True}]},
            "fieldConfig": {
                "defaults": {},
                "overrides": [
                    _override("Position ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 2}]),
                    _override("Net PnL ($)", [{"id": "unit", "value": "currencyUSD"}, {"id": "decimals", "value": 3}]),
                    _override("Maker %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 1}]),
                    _override(
                        "Liq Dist %",
                        [
                            {"id": "unit", "value": "percent"},
                            {"id": "decimals", "value": 1},
                            {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                            {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "yellow", "value": 25}, {"color": "green", "value": 50}]}},
                        ],
                    ),
                    _override(
                        "ADL Rank",
                        [
                            {"id": "decimals", "value": 2},
                            {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                            {"id": "thresholds", "value": {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "yellow", "value": 2.0}, {"color": "red", "value": 4.0}]}},
                        ],
                    ),
                ],
            },
        }
    )

    # =========================================================================
    # ROW 6: Frontier Yield — Pendle Boros, HyperEVM Chain 999 & HLP (y=69..81)
    # =========================================================================
    panels.append(_row(next_id(), "6. Frontier Yield: Pendle Boros Fixed Funding, HyperEVM (999) & HLP", 69))
    panels.append(_stat(next_id(), "HLP Benchmark APR", "hl_hlp_apr_pct", 0, 70, 4, unit="percent"))
    panels.append(_stat(next_id(), "Best Composable Loop", "hl_yield_stack_best_net_apr_pct", 4, 70, 4, unit="percent"))
    panels.append(_stat(next_id(), "HLP All-Time MM PnL", "hl_hlp_cum_pnl_usd", 8, 70, 4, unit="currencyUSD"))
    panels.append(_stat(next_id(), "Boros Active HL Markets", "hl_boros_hl_spread_markets", 12, 70, 4, decimals=0))
    panels.append(_stat(next_id(), "USDT0 Peg Discount (bps)", "hl_hyperevm_usdt0_peg_discount_bps", 16, 70, 4, decimals=2))
    panels.append(
        _stat(
            next_id(),
            "L1Read Max Drift (bps)",
            "hl_hyperevm_l1_read_max_drift_bps",
            20,
            70,
            4,
            decimals=2,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 5}, {"color": "red", "value": 20}],
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "HLP APR vs Best HyperEVM Composable Yield Stack (%)",
            [
                _target("A", "hl_hlp_apr_pct", legend="HLP Benchmark APR"),
                _target("B", "hl_yield_stack_best_net_apr_pct", legend="Best Composable Loop APR"),
                _target("C", "hl_spot_perp_blended_apr_pct", legend="Spot+Perp (+10% HLP) Blended APR"),
            ],
            0,
            74,
            12,
            h=7,
            unit="percent",
        )
    )
    panels.append(
        {
            "id": next_id(),
            "type": "table",
            "title": "Pendle Boros — Live Fixed-Funding Bid APR vs Floating Spread",
            "datasource": DS,
            "gridPos": {"h": 7, "w": 12, "x": 12, "y": 74},
            "targets": [
                _target("A", "max by (market_id, symbol, underlying) (hl_boros_fixed_bid_apr_pct)", instant=True, table=True),
                _target("B", "max by (market_id, symbol, underlying) (hl_boros_fixed_minus_float_pct)", instant=True, table=True),
                _target("C", "max by (market_id, symbol, underlying) (hl_boros_days_to_maturity)", instant=True, table=True),
            ],
            "transformations": [
                {"id": "merge", "options": {}},
                {
                    "id": "organize",
                    "options": {
                        "excludeByName": {"Time": True},
                        "renameByName": {
                            "market_id": "ID",
                            "symbol": "Boros Market",
                            "underlying": "Asset",
                            "Value #A": "Fixed Bid APR %",
                            "Value #B": "Fix − Float %",
                            "Value #C": "Days to Mat",
                        },
                    },
                },
            ],
            "options": {"showHeader": True, "sortBy": [{"displayName": "Fixed Bid APR %", "desc": True}]},
            "fieldConfig": {
                "defaults": {},
                "overrides": [
                    _override("Fixed Bid APR %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 2}]),
                    _override("Fix − Float %", [{"id": "unit", "value": "percent"}, {"id": "decimals", "value": 2}]),
                    _override("Days to Mat", [{"id": "decimals", "value": 1}]),
                ],
            },
        }
    )

    # =========================================================================
    # ROW 7: On-Chain Alpha (H2/H4/H5/H6) & Avellaneda-Stoikov MM (y=81..93)
    # =========================================================================
    panels.append(_row(next_id(), "7. On-Chain Alpha (H2/H4/H5/H6) & Avellaneda-Stoikov MM Calibration", 81))
    panels.append(
        _timeseries(
            next_id(),
            "H2 Whale Liquidation Walls (0–5% from Mark, USD)",
            [
                _target("A", "hl_onchain_h2_liq_0_5_usd", legend="{{coin}} (0–5%)"),
            ],
            0,
            82,
            12,
            h=7,
            unit="currencyUSD",
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Avellaneda-Stoikov Empirical Kappa (/bp) & R²",
            [
                _target("A", "hl_mm_calibration_kappa", legend="{{coin}} kappa"),
                _target("B", "hl_mm_calibration_r2", legend="{{coin}} R²"),
            ],
            12,
            82,
            12,
            h=7,
        )
    )
    panels.append(_stat(next_id(), "AS-MM Latency p50", "hl_mm_tick_to_quote_p50_us", 0, 89, 4, unit="µs", decimals=2))
    panels.append(_stat(next_id(), "AS-MM Latency p99", "hl_mm_tick_to_quote_p99_us", 4, 89, 4, unit="µs", decimals=2))
    panels.append(_stat(next_id(), "AS-MM Throughput", "hl_mm_throughput_ticks_per_sec", 8, 89, 4, decimals=0, unit="suffix: tps"))
    panels.append(_stat(next_id(), "HIP-3 24h Builder Vol", "hl_hip3_day_volume_usd", 12, 89, 4, unit="currencyUSD"))
    panels.append(_stat(next_id(), "5-DEX Top Spread APR", "hl_cross_dex_scan_top_apr_pct", 16, 89, 4, unit="percent"))
    panels.append(_stat(next_id(), "Spot+Perp L2 Eligible", "hl_spot_perp_scan_eligible_pairs", 20, 89, 4, decimals=0))

    # =========================================================================
    # ROW 8: Scheduler Jobs & Artifact Freshness Audit (y=93..102)
    # =========================================================================
    panels.append(_row(next_id(), "8. Scheduler Jobs (16 UTC Crons) & Artifact Freshness", 93))
    panels.append(
        {
            "id": next_id(),
            "type": "table",
            "title": "All 16 UTC Worker Jobs — Live Status, Runs & Duration",
            "datasource": DS,
            "gridPos": {"h": 8, "w": 12, "x": 0, "y": 94},
            "targets": [
                _target(
                    "A",
                    "max by (worker_job) (hl_worker_job_enabled * (1 + hl_worker_job_ok + 2 * hl_worker_job_interrupted + 3 * hl_worker_job_failed))",
                    instant=True,
                    table=True,
                ),
                _target("B", "max by (worker_job) (hl_worker_job_enabled)", instant=True, table=True),
                _target("C", "max by (worker_job) (hl_worker_job_runs_ok_total)", instant=True, table=True),
                _target("D", "max by (worker_job) (hl_worker_job_runs_failed_total)", instant=True, table=True),
                _target("E", "max by (worker_job) (hl_worker_job_last_duration_seconds)", instant=True, table=True),
            ],
            "transformations": [
                {"id": "merge", "options": {}},
                {
                    "id": "organize",
                    "options": {
                        "excludeByName": {"Time": True},
                        "renameByName": {
                            "worker_job": "Job",
                            "Value #A": "Status",
                            "Value #B": "Enabled",
                            "Value #C": "Total OK",
                            "Value #D": "Total Fail",
                            "Value #E": "Duration (s)",
                        },
                    },
                },
            ],
            "fieldConfig": {
                "defaults": {},
                "overrides": [
                    _override(
                        "Status",
                        [
                            {
                                "id": "mappings",
                                "value": [
                                    {
                                        "type": "value",
                                        "options": {
                                            "0": {"text": "DISABLED", "color": "semi-dark-blue"},
                                            "1": {"text": "IDLE / RUN", "color": "blue"},
                                            "2": {"text": "OK", "color": "green"},
                                            "3": {"text": "INTERRUPTED", "color": "yellow"},
                                            "4": {"text": "FAIL", "color": "red"},
                                        },
                                    }
                                ],
                            },
                            {"id": "custom.cellOptions", "value": {"type": "color-background"}},
                            {
                                "id": "thresholds",
                                "value": {
                                    "mode": "absolute",
                                    "steps": [
                                        {"color": "semi-dark-blue", "value": None},
                                        {"color": "blue", "value": 1},
                                        {"color": "green", "value": 2},
                                        {"color": "yellow", "value": 3},
                                        {"color": "red", "value": 4},
                                    ],
                                },
                            },
                        ],
                    ),
                    _override("Duration (s)", [{"id": "unit", "value": "s"}, {"id": "decimals", "value": 1}]),
                ],
            },
        }
    )
    panels.append(
        _bargauge(
            next_id(),
            "Artifact Freshness Age (min · Intraday)",
            [_target("A", 'hl_artifact_age_minutes{artifact!~"mm_calibration|settlement_study|benchmarks"}', legend="{{artifact}}", instant=True)],
            12,
            94,
            12,
            h=8,
            unit="m",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 270}, {"color": "red", "value": 720}],
        )
    )

    # =========================================================================
    # ROW 9: Capital Payback, HLP Auto-Sweep & Mainnet Go-Live Gate (y=102..114)
    # =========================================================================
    panels.append(_row(next_id(), "9. Capital Payback, HLP Auto-Sweep & Mainnet Go-Live Gate", 102))
    panels.append(
        _stat(
            next_id(),
            "Autopilot Breakeven Gap",
            'hl_payback_breakeven_required_usd{strategy="autopilot"}',
            0,
            103,
            6,
            unit="currencyUSD",
            decimals=2,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 1.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Autopilot Net Carry ($/day)",
            'hl_payback_net_carry_per_day_usd{strategy="autopilot"}',
            6,
            103,
            6,
            unit="currencyUSD",
            decimals=2,
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Autopilot HLP Reserve",
            'hl_payback_reserve_notional_usd{strategy="autopilot"}',
            12,
            103,
            6,
            unit="currencyUSD",
            decimals=0,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Mainnet Go-Live Readiness",
            "hl_payback_golive_readiness_pct",
            18,
            103,
            6,
            unit="percent",
            decimals=0,
            thresholds=[{"color": "yellow", "value": None}, {"color": "blue", "value": 50}, {"color": "green", "value": 100}],
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Net Carry Velocity by Core Strategy ($/day)",
            [
                _target(
                    "A",
                    'hl_payback_net_carry_per_day_usd{strategy!~"metamodel_paper|testnet_alo_live|mm_paper_queue"}',
                    legend="{{strategy}}",
                )
            ],
            0,
            107,
            12,
            h=7,
            unit="currencyUSD",
            decimals=2,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Entry + Exit Fee Budget Recovered (% · Core)",
            [
                _target(
                    "A",
                    'hl_payback_fees_recovered_pct{strategy!~"metamodel_paper|testnet_alo_live|mm_paper_queue"}',
                    legend="{{strategy}}",
                    instant=True,
                )
            ],
            12,
            107,
            12,
            h=7,
            unit="percent",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 40}, {"color": "green", "value": 100}],
        )
    )

    # =========================================================================
    # ROW 10: Experiments & R&D Sandbox (0% Autopilot Weight) (y=114..129)
    # =========================================================================
    panels.append(
        _row(
            next_id(),
            "10. Experiments & R&D Sandbox (0% Autopilot Weight — Metamodel, Testnet ALO & MM Queue)",
            114,
        )
    )
    panels.append(
        _strategy_leaderboard_table(
            next_id(),
            "Experiments & R&D Sandbox — Isolated Leaderboard (0% Weight in Capital Autopilot)",
            "Experimental and execution-validation sleeves (Metamodel 5bps Observation, Live Testnet ALO, Avellaneda-Stoikov MM Queue Simulator). Zero weight in Capital Autopilot and excluded from Core NAV scaling.",
            "Observation|Live Testnet|Experiments",
            0,
            115,
            20,
            7,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Experimental Open Positions",
            "hl_desk_experimental_open_positions",
            20,
            115,
            4,
            h=7,
            decimals=0,
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Experiments & Sandbox — Normalized NAV Share Price ($1.00 = Inception)",
            [
                _target(
                    "A",
                    'hl_strategy_share_price{category=~"Observation|Live Testnet|Experiments"}',
                    legend="{{strategy}} ({{category}})",
                )
            ],
            0,
            122,
            12,
            h=7,
            unit="currencyUSD",
            decimals=4,
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Experiments & Sandbox — Cumulative Return %",
            [
                _target(
                    "A",
                    'hl_strategy_return_pct{category=~"Observation|Live Testnet|Experiments"}',
                    legend="{{strategy}}",
                )
            ],
            12,
            122,
            12,
            h=7,
            unit="percent",
            decimals=2,
        )
    )

    # =========================================================================
    # ROW 11: Signal Funnel, Trade Exits & Look-Through Allocation (y=129..147)
    # =========================================================================
    panels.append(
        _row(
            next_id(),
            "11. Воронка сигналов, причины выходов и сквозная аллокация (Look-Through)",
            129,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Look-Through Idle Cash (0%)",
            "hl_portfolio_lookthrough_idle_cash_pct",
            0,
            130,
            4,
            unit="percent",
            decimals=2,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 15.0}, {"color": "red", "value": 30.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Look-Through HLP Share",
            "hl_portfolio_lookthrough_hlp_pct",
            4,
            130,
            4,
            unit="percent",
            decimals=2,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Expected Blended Net APR",
            "hl_portfolio_expected_blended_net_apr_pct",
            8,
            130,
            4,
            unit="percent",
            decimals=2,
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 5.0}, {"color": "green", "value": 10.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Portfolio Net BTC Beta",
            "hl_portfolio_net_btc_beta",
            12,
            130,
            4,
            decimals=3,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Autopilot Cum. Turnover ($)",
            "hl_autopilot_cum_turnover_usd",
            16,
            130,
            4,
            unit="currencyUSD",
            decimals=0,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "HLP Delta-Hedge Ratio",
            "hl_hlp_hedge_ratio_pct",
            20,
            130,
            4,
            unit="percent",
            decimals=1,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Воронка отказов по гейтам (Gate Rejections)",
            [_target("A", "hl_strategy_gate_rejections_total", legend="{{strategy}} · {{reason}}", instant=True)],
            0,
            134,
            12,
            h=7,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Причины закрытия сделок (Trade Exits)",
            [_target("A", "hl_strategy_trade_exits_total", legend="{{strategy}} · {{reason}}", instant=True)],
            12,
            134,
            12,
            h=7,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "P&L Bridge по сливам Autopilot ($)",
            [_target("A", "hl_autopilot_sleeve_pnl_usd", legend="{{sleeve}}", instant=True)],
            0,
            141,
            12,
            h=7,
            unit="currencyUSD",
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Медианное время удержания сделок (p50, часы)",
            [_target("A", "histogram_quantile(0.5, sum by (strategy, le) (hl_strategy_hold_hours_bucket))", legend="{{strategy}}", instant=True)],
            12,
            141,
            12,
            h=7,
            unit="h",
        )
    )

    # =========================================================================
    # ROW 12: A-S MM v3 Decomposition, Sleeves & Execution Funnel (y=148..174)
    # =========================================================================
    panels.append(
        _row(
            next_id(),
            "12. Декомпозиция A-S MM v3, Сливы (Boros / Micro-Alpha / HyperEVM) и Исполнение",
            148,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "A-S MM v3 — Разложение PnL ($)",
            [_target("A", "hl_mm_pnl_component_usd", legend="{{coin}} · {{component}}", instant=True)],
            0,
            149,
            12,
            h=7,
            unit="currencyUSD",
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "A-S MM v3 — Кривая маркаута (1s–60s, bps)",
            [_target("A", "hl_mm_markout_bps", legend="{{coin}} · {{horizon}}", instant=True)],
            12,
            149,
            12,
            h=7,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "MM Calibration Non-Zero Max Depth (bps)",
            [_target("A", "hl_mm_calibration_nonzero_max_depth_bps", legend="{{coin}}", instant=True)],
            0,
            156,
            12,
            h=7,
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.5}],
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "HyperEVM Yield Stack — Net APR по пулам (%)",
            [_target("A", "hl_hyperevm_yield_stack_net_apr_pct", legend="{{strategy}} ({{rate_type}})", instant=True)],
            12,
            156,
            12,
            h=7,
            unit="percent",
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Воронка исполнения ордеров (Execution Funnel)",
            [_target("A", "hl_exec_orders_total", legend="{{venue}} · {{status}}", instant=True)],
            0,
            163,
            12,
            h=7,
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Запас маржи по биржам (%)",
            [_target("A", "hl_venue_margin_headroom_pct", legend="{{venue}}", instant=True)],
            12,
            163,
            12,
            h=7,
            unit="percent",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 30.0}, {"color": "green", "value": 60.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Micro-Alpha Net Capture 5m (bps)",
            'hl_micro_alpha_avg_net_capture_bps{horizon="5m"}',
            0,
            170,
            6,
            decimals=2,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "HLP Residual Delta ($)",
            "hl_hlp_residual_delta_usd",
            6,
            170,
            6,
            unit="currencyUSD",
            decimals=0,
        )
    )
    panels.append(
        _stat(
            next_id(),
            "HyperEVM RPC Latency p95 (ms)",
            "hl_hyperevm_rpc_latency_p95_ms",
            12,
            170,
            6,
            unit="ms",
            decimals=1,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 100.0}, {"color": "red", "value": 150.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Tracking Error — Missed Fills (bps)",
            'hl_exec_tracking_error_component_bps{component="missed_fills"}',
            18,
            170,
            6,
            decimals=1,
        )
    )

    # Row 9: Doctor Self-Audit Invariants, Capital-Adjusted ROE, Idle Cash & MM Diagnostics
    panels.append(_row(next_id(), "Диагностика Doctor, Capital ROE и Микроструктура MM (10 инвариантов)", 174))
    panels.append(
        _stat(
            next_id(),
            "Doctor — Критические нарушения (CRIT)",
            "hl_doctor_critical_checks_total",
            0,
            175,
            6,
            decimals=0,
            description="Число активных CRIT-нарушений самоаудита /api/v1/diagnostics/doctor (цель: 0).",
            thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Doctor — Предупреждения (WARN)",
            "hl_doctor_warning_checks_total",
            6,
            175,
            6,
            decimals=0,
            description="Число активных WARN-предупреждений самоаудита /api/v1/diagnostics/doctor.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 1}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "MM — Доля активных монет (Quoting Ratio)",
            "hl_mm_active_quoting_ratio",
            12,
            175,
            6,
            decimals=2,
            description="Доля монет вселенной MM, активно котирующихся без паузы (алерт < 0.50).",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 0.5}, {"color": "green", "value": 0.75}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "MM — Отношение жизни котировок к калибровке",
            "hl_mm_horizon_to_calib_ratio",
            18,
            175,
            6,
            decimals=2,
            description="Отношение медианного времени жизни котировок p50 к окну калибровки токсичности (алерт > 2.0x).",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 1.5}, {"color": "red", "value": 2.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Autopilot — Оборот от скачков целей 24ч (%)",
            "hl_autopilot_target_jump_turnover_24h_pct",
            0,
            179,
            8,
            unit="percent",
            decimals=2,
            description="Оборот ребалансировок Autopilot за 24ч, вызванный скачками целевых весов оптимизатора.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 10.0}, {"color": "red", "value": 20.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Autopilot — Неатрибутированный PnL (|USD|)",
            "hl_autopilot_unattributed_pnl_abs_usd",
            8,
            179,
            8,
            unit="currencyUSD",
            decimals=2,
            description="Модуль необъяснённого PnL мастера относительно суммы сливов и комиссий (алерт > $5).",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 2.0}, {"color": "red", "value": 5.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Live Account — Остаточная дельта ALO (%)",
            "max(abs(hl_live_unhedged_residual_delta_pct))",
            16,
            179,
            8,
            unit="percent",
            decimals=2,
            description="Максимальный перекос нетто-дельты живого аккаунта из-за асимметричного исполнения ALO-ног.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 2.5}, {"color": "red", "value": 5.0}],
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Carry — Избыточный ROE сверх Tier-0 (%)",
            [_target("A", "hl_position_excess_roe_vs_tier0_pct", legend="{{strategy}} · {{coin}}", instant=True)],
            0,
            183,
            12,
            h=7,
            unit="percent",
            description="Capital-Adjusted ROE открытых Carry-позиций сверх ставки резерва Tier-0 (< 0% означает убыток к резерву).",
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.0}],
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Простой кэша (0% APR) внутри сливов ($)",
            [_target("A", "hl_sleeve_idle_uninvested_cash_usd", legend="{{strategy}}", instant=True)],
            12,
            183,
            12,
            h=7,
            unit="currencyUSD",
            description="Объём неинвестированного кэша под 0% годовых внутри каждого слива без свипа в HLP/Tier-0.",
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Проходимость гейтов за 24ч (%)",
            [_target("A", "hl_gate_pass_rate_24h_pct", legend="{{strategy}}", instant=True)],
            0,
            190,
            8,
            h=7,
            unit="percent",
            description="Доля сигналов, прошедших входные фильтры стратегии за 24ч (0% указывает на пережатые гейты).",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 1.0}, {"color": "green", "value": 5.0}],
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "Преждевременные выходы за 24ч (< 25% payback)",
            [_target("A", "hl_trade_premature_exits_24h_total", legend="{{strategy}}", instant=True)],
            8,
            190,
            8,
            h=7,
            description="Число закрытых за 24ч сделок раньше 25% срока окупаемости комиссий без риск-стопа.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 1}, {"color": "red", "value": 3}],
        )
    )
    panels.append(
        _bargauge(
            next_id(),
            "MM — Активный IC модели T-KAN по монетам",
            [_target("A", "hl_mm_tkan_active_ic", legend="{{coin}}", instant=True)],
            16,
            190,
            8,
            h=7,
            description="Текущий Information Coefficient (IC) T-KAN микропрайса по каждой монете MM.",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 0.01}, {"color": "green", "value": 0.05}],
        )
    )

    # Row 10: Execution & Paper-vs-Live SLOs (Silent-Degradation Guardrails) (y=197..209)
    panels.append(_row(next_id(), "10. Execution & Paper-vs-Live SLOs (Контроль скрытой деградации)", 197))
    panels.append(
        _stat(
            next_id(),
            "Paper vs Live Shortfall (bps)",
            "hl_quant_paper_vs_live_shortfall_bps",
            0,
            198,
            6,
            decimals=2,
            description="Отставание живого исполнения от бумажной модели (Implementation Shortfall, bps) за 7 дней. Нет данных, если Testnet и бумажная книга торгуют разные сигналы. Алерт при |shortfall| > 15 bps.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 10.0}, {"color": "red", "value": 15.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Execution Signal-to-ACK p95 (ms)",
            'hl_quant_execution_signal_to_ack_ms{stat="p95"}',
            6,
            198,
            6,
            unit="ms",
            decimals=1,
            description="95-й перцентиль задержки от генерации сигнала до подтверждения ордера биржей (Signal-to-ACK, мс). Алерт > 500 мс.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 250.0}, {"color": "red", "value": 500.0}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "ALO Reject / Cancel Ratio",
            "hl_quant_alo_reject_cancel_ratio",
            12,
            198,
            6,
            unit="percentunit",
            decimals=1,
            description="Доля отклонённых или отменённых Post-Only (ALO) ордеров в диапазоне [0, 1]. Алерт > 35% (0.35).",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 0.2}, {"color": "red", "value": 0.35}],
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Execution Signal-to-ACK Latency SLO (p50 / p95 / latest, ms)",
            [
                _target("A", 'hl_quant_execution_signal_to_ack_ms{stat="p50"}', legend="p50 (ms)"),
                _target("B", 'hl_quant_execution_signal_to_ack_ms{stat="p95"}', legend="p95 (ms)"),
                _target("C", 'hl_quant_execution_signal_to_ack_ms{stat="latest"}', legend="latest (ms)"),
            ],
            0,
            202,
            12,
            h=7,
            unit="ms",
            decimals=1,
            description="Динамика задержки исполнения ордеров Signal-to-ACK (p50, p95, latest) в миллисекундах для раннего выявления деградации тракта.",
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Paper-vs-Live Shortfall (bps) & ALO Reject/Cancel Ratio (%)",
            [
                _target("A", "hl_quant_paper_vs_live_shortfall_bps", legend="Paper vs Live Shortfall (bps)"),
                _target("B", "hl_quant_alo_reject_cancel_ratio * 100", legend="ALO Reject/Cancel (%)"),
            ],
            12,
            202,
            12,
            h=7,
            decimals=2,
            description="Совместный график расхождения Paper vs Live (bps) и доли отклонённых/отменённых ALO-ордеров (%) для обнаружения скрытой деградации исполнения.",
        )
    )
    panels.append(
        _stat(
            next_id(),
            "RL Ensemble Active Components",
            "hl_rl_ensemble_active_components",
            0,
            209,
            6,
            decimals=0,
            description="Число активных ортогональных компонентов в 4-чемпионном RL-ансамбле xsec_alpha_paper (цель: 4).",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 2}, {"color": "green", "value": 4}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "MM Fresh Calibrated Coins",
            "hl_mm_fresh_calibrated_coins",
            6,
            209,
            6,
            decimals=0,
            description="Число свежих нетоксичных монет MM в hl_mm_universe.json, прошедших калибровку kappa/R².",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 1}, {"color": "green", "value": 2}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Autopilot Idle Sleeve Capital",
            "hl_autopilot_idle_capital_weight",
            12,
            209,
            6,
            unit="percentunit",
            decimals=1,
            description="Доля капитала Autopilot в торговых рукавах с нулевым развёртыванием позиций (цель < 5%).",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 0.05}, {"color": "red", "value": 0.12}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "OrderLedger DB Size (MB)",
            "hl_order_ledger_db_size_mb",
            18,
            209,
            6,
            decimals=2,
            unit="decmbytes",
            description="Размер текущей базы SQLite OrderLedger (МБ); авторотация срабатывает при превышении лимита.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 20.0}, {"color": "red", "value": 30.0}],
        )
    )

    trial_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in panels)
    panels.append(_row(next_id(), "11. Autopilot Risk Profiles — Forward Trial (A–N, portfolios trial_*)", trial_y))
    panels.append(
        _timeseries(
            next_id(),
            "Forward Trial: Excess over Tier-0 by Profile",
            [_target("A", "max by (profile) (hl_autopilot_trial_excess_usd)", legend="{{profile}}")],
            0,
            trial_y + 1,
            12,
            8,
            unit="currencyUSD",
            decimals=0,
            description="Результат каждого профиля риска сверх Tier-0 на одних и тех же замороженных входах; каждый профиль — виртуальный портфель trial_<буква> (его тики и NAV — в разделе виртуальных портфелей фонда). N ближе всего к боевому фонду, F — его контроль.",
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Forward Trial: Candidate minus Baseline",
            [_target("A", "max by (comparison) (hl_autopilot_trial_delta_excess_usd)", legend="{{comparison}}")],
            12,
            trial_y + 1,
            12,
            8,
            unit="currencyUSD",
            decimals=0,
            description="Разница результата сверх Tier-0 в заранее заданных парах (F-B — удвоенный риск против базового, N-F — нейтральный профиль против F).",
        )
    )

    pf_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in panels)
    panels.append(_row(next_id(), "12. Fund Portfolios — Virtual Allocators (config/portfolios)", pf_y))
    panels.append(
        _timeseries(
            next_id(),
            "Fund Portfolios: Net Return by Portfolio",
            [_target("A", "max by (portfolio_id) (hl_fund_portfolio_net_return_pct)", legend="{{portfolio_id}}")],
            0,
            pf_y + 1,
            12,
            8,
            unit="percent",
            decimals=2,
            description="Доходность после комиссий каждого виртуального портфеля фонда (свой аллокатор на общих книгах).",
        )
    )
    panels.append(
        _timeseries(
            next_id(),
            "Fund Portfolios: Last Tick Age",
            [_target("A", "max by (portfolio_id) (hl_fund_portfolio_last_tick_age_seconds)", legend="{{portfolio_id}}")],
            12,
            pf_y + 1,
            12,
            8,
            unit="s",
            decimals=0,
            description="Сколько секунд назад портфель последний раз зафиксировал тик; больше 3 ч — портфель завис.",
        )
    )

    peg_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in panels)
    panels.append(_row(next_id(), "13. Yield Stack — стейблкоины эмитентов", peg_y))
    panels.append(
        _timeseries(
            next_id(),
            "Цена стейблкоина по эмитентам ($)",
            [_target("A", "min by (issuer) (hl_yield_stack_issuer_price_usd)", legend="{{issuer}}")],
            0,
            peg_y + 1,
            18,
            8,
            decimals=3,
            description="Цена, подтверждённая двумя источниками. Ниже $0.99 фонд не докупает эмитента, ниже $0.97 на двух замерах подряд продаёт лот. Пока источники расходятся, подтверждённой цены нет и новых точек тоже.",
            thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 0.97}, {"color": "green", "value": 0.99}],
        )
    )
    panels.append(
        _stat(
            next_id(),
            "Возраст замеров стейблкоинов",
            "time() - max(hl_yield_stack_issuer_prices_observed_ms) / 1000",
            18,
            peg_y + 1,
            6,
            8,
            unit="s",
            decimals=0,
            description="Воркер замеряет цены раз в 10 минут. Через час без замеров фонд не докупает PT, а стоп при обесценивании не работает.",
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 1500}, {"color": "red", "value": 3600}],
        )
    )

    for _p in panels:
        if _p.get("type") != "row":
            _ru = PANEL_RU_DESCRIPTIONS.get(str(_p.get("title") or ""))
            if _ru:
                _p["description"] = _ru
            elif not _p.get("description"):
                _p["description"] = f"Метрика панели «{_p.get('title')}» в реальном времени."

    return {
        "uid": "hl-quant-defi-overview",
        "title": "Hyperliquid Quant DeFi — Live Telemetry",
        "description": "Institutional 24/7 Hyperliquid Quant DeFi desk telemetry: Unified All-Strategies Leaderboard, Capital Autopilot (+ <=5% Crisis-CTA), HyperCore Spot+Perp (+10% HLP), HIP-3 Split-Margin, Cross-DEX v2, Testnet ALO Execution, Pendle Boros, HyperEVM Chain 999, On-Chain Alpha & Avellaneda-Stoikov MM.",
        "tags": ["hyperliquid", "quant", "defi", "hip3", "testnet", "autopilot", "spot-perp"],
        "timezone": "utc",
        "schemaVersion": 39,
        "version": 2,
        "refresh": "1m",
        "editable": True,
        "time": {"from": "now-24h", "to": "now"},
        "templating": {
            "list": [
                {
                    "name": "datasource",
                    "label": "Prometheus / VictoriaMetrics",
                    "type": "datasource",
                    "query": "prometheus",
                    "refresh": 1,
                    "hide": 0,
                }
            ]
        },
        "panels": panels,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = root / "docs" / "grafana" / "hyperliquid_quant_defi_dashboard.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    dash = build_dashboard()
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dash, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(f"Wrote {out} ({len(dash['panels'])} panels)")


if __name__ == "__main__":
    main()
