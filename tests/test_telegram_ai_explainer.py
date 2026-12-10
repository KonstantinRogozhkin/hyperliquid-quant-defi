from __future__ import annotations

import json
import httpx
import pytest

from hl_quant import paper_tracker as pt
from hl_quant import telegram_ai_explainer as tae


SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML = (
    "<h1>🛰️ On-Chain Event Alpha (H2+H4+H5+H6) · 2026-11-28 23:45 UTC</h1>"
    "<p><b>Триггеры:</b> H2=1 · H4=0 · H5=0 · H6=0 · MM PnL: <b>CALM</b><br>"
    "Накоплено записей: H2=540, H4=1858, H5=2220, H6=621</p>"
    "<table bordered striped>"
    '<tr><th align="left">Гипотеза</th><th align="left">Сигнал / Объект</th><th align="right">Метрика</th></tr>'
    '<tr><td align="left"><b>H2 Ликв.</b></td><td align="left">BTC (Upside Squeeze Magnet (Шорт-ликвидации))</td><td align="right"><b>$140.69M</b> · 2.7%</td></tr>'
    '<tr><td align="left"><b>H2 Ликв.</b></td><td align="left">ZEC (Downside Cascade Magnet (Лонг-ликвидации))</td><td align="right"><b>$1.65M</b> · 7.9%</td></tr>'
    '<tr><td align="left"><b>H4 EVM</b></td><td align="left">UETH/USDT0 30bp</td><td align="right">Peg -15.6 / Net <b>-22.4 б.п.</b></td></tr>'
    '<tr><td align="left"><b>H5 HLP</b></td><td align="left">PNUT (HLP_LONG)</td><td align="right"><b>$+10.4k</b> (0.007%)</td></tr>'
    '<tr><td align="left"><b>H5 HLP</b></td><td align="left">kLUNC (HLP_SHORT)</td><td align="right"><b>$-10.0k</b> (0.007%)</td></tr>'
    '<tr><td align="left"><b>H6 Стресс</b></td><td align="left">WCT (CROWDED_FUNDING_BASIS)</td><td align="right">Mid–Mark -11.2 · Mark–Orc <b>-188.1 б.п.</b></td></tr>'
    "</table>"
    "<footer>100% read-only логгер событий L1 + HyperEVM + HLP + BookMid/Mark/Oracle с авторазметкой +15m/+1h/+4h</footer>"
)


SAMPLE_ONCHAIN_TWO_LONG_TRIGGERS_HTML = (
    "<h1>🛰️ On-Chain Event Alpha (H2+H4+H5+H6) · 2026-12-10 16:30 UTC</h1>"
    "<p><b>Триггеры:</b> H2=2 · H4=0 · H5=0 · H6=0 · MM PnL: <b>CALM</b><br>"
    "Накоплено записей: H2=612, H4=1920, H5=2310, H6=680</p>"
    "<table bordered striped>"
    '<tr><th align="left">Гипотеза</th><th align="left">Сигнал / Объект</th><th align="right">Метрика</th></tr>'
    '<tr><td align="left"><b>H2 Ликв.</b></td><td align="left">BTC (Downside Cascade Magnet (Лонг-ликвидации))</td><td align="right"><b>$49.06M</b> · 6.0%</td></tr>'
    '<tr><td align="left"><b>H2 Ликв.</b></td><td align="left">ETH (Downside Cascade Magnet (Лонг-ликвидации))</td><td align="right"><b>$17.18M</b> · 2.7%</td></tr>'
    '<tr><td align="left"><b>H4 EVM</b></td><td align="left">UETH/USDT0 30bp</td><td align="right">Peg -32.9 / Net <b>-5.1 б.п.</b></td></tr>'
    '<tr><td align="left"><b>H5 HLP</b></td><td align="left">UMA (HLP_LONG)</td><td align="right"><b>$+24.3k</b> (0.017%)</td></tr>'
    '<tr><td align="left"><b>H5 HLP</b></td><td align="left">FET (HLP_SHORT)</td><td align="right"><b>$-20.8k</b> (0.015%)</td></tr>'
    '<tr><td align="left"><b>H6 Стресс</b></td><td align="left">LIT (BOOK_STRESS)</td><td align="right">Mid–Mark +23.9 · Mark–Orc <b>-8.0 б.п.</b></td></tr>'
    '<tr><td align="left"><b>H6 Стресс</b></td><td align="left">TRUMP (ORACLE_DECOUPLING)</td><td align="right">Mid–Mark -5.0 · Mark–Orc <b>-15.6 б.п.</b></td></tr>'
    "</table>"
    "<footer>100% read-only логгер событий L1 + HyperEVM + HLP + BookMid/Mark/Oracle с авторазметкой +15m/+1h/+4h</footer>"
)


def test_deterministic_onchain_single_trigger_writes_short_human_essence_without_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    out = tae.humanize_telegram_rich_html(SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML)
    assert "<h1>🛰️ Близкие ликвидации: BTC</h1>" in out
    assert "UTC</h1>" not in out
    assert "<b>BTC</b>" in out
    assert "$141 млн" in out
    assert "2.7%" in out
    assert "магнит вверх" in out
    assert "<table" not in out
    assert "Подробная таблица показателей" not in out
    # Non-triggered coins and verbose boilerplate must not clutter the message
    assert "PNUT" not in out
    assert "CROWDED_FUNDING_BASIS" not in out
    assert "15 минут, 1 час и 4 часа" not in out


def test_deterministic_onchain_two_long_triggers_combines_coins_and_never_sends_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")
    # Even if legacy HL_TELEGRAM_TABLE_MODE=auto is still set in server .env, tables stay off!
    monkeypatch.setenv("HL_TELEGRAM_TABLE_MODE", "auto")

    out = tae.humanize_telegram_rich_html(SAMPLE_ONCHAIN_TWO_LONG_TRIGGERS_HTML)
    assert "<h1>🛰️ Близкие ликвидации: BTC, ETH</h1>" in out
    assert "по <b>BTC</b> — на <b>$49 млн</b> (при падении на <b>6%</b>)" in out
    assert "по <b>ETH</b> — на <b>$17.2 млн</b> (при падении на <b>2.7%</b>)" in out
    assert "<table" not in out
    assert "Подробная таблица показателей" not in out
    assert "UMA" not in out
    assert "TRUMP" not in out
    assert "<footer>Только наблюдение · без сделок</footer>" in out


def test_deterministic_onchain_multi_hypothesis_explains_plainly_without_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    multi_html = SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML.replace(
        "H2=1 · H4=0 · H5=0 · H6=0 · MM PnL: <b>CALM</b>",
        "H2=1 · H4=0 · H5=0 · H6=1 · MM PnL: <b>TOXIC_INFORMED_FLOW</b>",
    )
    out = tae.humanize_telegram_rich_html(multi_html)
    assert "<h1>🛰️ Сигнал на рынке: BTC, WCT</h1>" in out
    assert "<b>BTC</b>" in out
    assert "<b>WCT</b>" in out
    assert "-1.88%" in out  # -188.1 bps converted to plain percent
    assert "теряет прибыль последние 15 минут" in out
    assert "<table" not in out


def test_gemini_ai_explainer_end_to_end_and_header_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestSecretKey1234567890")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    captured_ai: dict[str, object] = {}
    captured_tg: dict[str, object] = {}

    def ai_handler(req: httpx.Request) -> httpx.Response:
        captured_ai["url"] = str(req.url)
        captured_ai["api_key_header"] = req.headers.get("x-goog-api-key")
        captured_ai["body"] = json.loads(req.content.decode())
        llm_json = {
            "title": "🛰️ Крупные шорты по BTC · 23:45 UTC",
            "paragraphs": [
                "Сверху по **BTC** скопились шорты на **$141 млн** всего в **2.7%** выше рынка — при росте это может вызвать быстрый шорт-сквиз.",
            ],
            "include_table": True,
            "footer": "Только наблюдение · без сделок",
        }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(llm_json, ensure_ascii=False)}]}}]},
        )

    def tg_handler(req: httpx.Request) -> httpx.Response:
        captured_tg["payload"] = json.loads(req.content.decode())
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 999}})

    resp = pt.send_telegram_rich_message(
        SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
        bot_token="123456:ABCDEF_test_token_1234567890",
        chat_id="777",
        transport=httpx.MockTransport(tg_handler),
        humanize=True,
        ai_transport=httpx.MockTransport(ai_handler),
    )
    assert resp == {"ok": True, "message_id": 999}
    # API key must never leak into URL query parameters
    assert "AIzaTestSecretKey" not in str(captured_ai["url"])
    assert captured_ai["api_key_header"] == "AIzaTestSecretKey1234567890"

    sent_html = captured_tg["payload"]["rich_message"]["html"]  # type: ignore[index]
    # Timestamp stripped from title and table suppressed even if LLM returned include_table=True
    assert "<h1>🛰️ Крупные шорты по BTC</h1>" in sent_html
    assert "<b>BTC</b>" in sent_html
    assert "<b>$141 млн</b>" in sent_html
    assert "<table" not in sent_html


def test_openai_provider_table_modes_and_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-TestSecretOpenAIKey123456789")

    def ok_openai(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer sk-TestSecretOpenAIKey123456789"
        content = json.dumps(
            {
                "title": "🛰️ Несколько сигналов Hyperliquid",
                "paragraphs": ["По рынку сразу два заметных движения по BTC и WCT."],
                "include_table": True,
            },
            ensure_ascii=False,
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    # Default and auto modes both suppress HTML tables
    for mode in ("never", "auto"):
        monkeypatch.setenv("HL_TELEGRAM_TABLE_MODE", mode)
        no_table = tae.humanize_telegram_rich_html(
            SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
            ai_transport=httpx.MockTransport(ok_openai),
        )
        assert "<table" not in no_table
        assert "Подробная таблица показателей" not in no_table

    # Explicit HL_TELEGRAM_TABLE_MODE=always still supports forced raw debug table opt-in
    monkeypatch.setenv("HL_TELEGRAM_TABLE_MODE", "always")
    forced_table = tae.humanize_telegram_rich_html(
        SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
        ai_transport=httpx.MockTransport(ok_openai),
    )
    assert "<table bordered striped>" in forced_table
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    # When LLM returns 503 error, falls back cleanly to built-in plain-Russian analyzer without crashing
    def failing_openai(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream overloaded sk-TestSecretOpenAIKey123456789")

    fallback = tae.humanize_telegram_rich_html(
        SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
        ai_transport=httpx.MockTransport(failing_openai),
    )
    assert "Близкие ликвидации: BTC" in fallback
    assert "<b>BTC</b>" in fallback
    assert "<table" not in fallback
    assert "sk-TestSecret" not in fallback


def test_deterministic_explainers_cover_all_scheduled_dokploy_reports_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    # Exact screenshot case: Spot+Perp with pennies, 0 slots, and weird "$+28.62"
    spot_perp_html = (
        "<h1>⚡ HyperCore Spot+Perp + 10% HLP · 2026-12-10 16:27 UTC</h1>"
        "<p>Equity: <b>$100,090.74</b> (+0.091%) · Blended APR: <b>+6.12%</b> · Slots: <b>0</b> · HLP: <b>$10,009</b> (+14.2%)</p>"
        "<p>Leverage: <b>0.00x</b> · Delta: +0.000% · Funding $+28.62 · HLP $+62.12</p>"
    )
    sp_out = tae.humanize_telegram_rich_html(spot_perp_html)
    assert "<h1>⚡ Спот + Фьючерс</h1>" in sp_out
    assert "<b>$100 091</b>" in sp_out
    assert "<b>+0.09%</b>" in sp_out
    assert "<b>+6.1% годовых</b>" in sp_out
    assert "<b>+$29</b>" in sp_out
    assert "$+28.62" not in sp_out
    assert "покупка спота со страховкой фьючерсом" not in sp_out
    assert "<table" not in sp_out

    autopilot_html = (
        "<h1>🧭 Neutral Autopilot Master · 2026-11-28 20:00 UTC</h1>"
        "<p>Gross: <b>$101,250.00</b> (+1.250%) · Net HWM: <b>$101,000.00</b> (+1.000%)</p>"
        "<p>Lev: <b>1.35x</b> · CTA: <b>20.0%</b> (dir +4.50%) · Reserve: <b>15.0%</b> · Drift: 0.40%</p>"
    )
    ap_out = tae.humanize_telegram_rich_html(autopilot_html)
    assert "<h1>🧭 Автопилот портфеля</h1>" in ap_out
    assert "<b>$101 000</b>" in ap_out
    assert "<b>+1%</b>" in ap_out
    assert "<b>1.35x</b>" in ap_out
    assert "<b>15%</b>" in ap_out
    assert "<table" not in ap_out

    payback_html = (
        "<h1>💰 Окупаемость и капитал · 2026-12-10T00:05:00Z</h1>"
        "<p><b>Автопилот ($250,000):</b> <b>$251,420.50</b> · плюс <b>+$1,420.50</b>"
        "<br><b>Чистая скорость:</b> <b>+$185/день</b> · В плюсе над стартом"
        "<br><b>Резерв HLP:</b> $37,500 · <b>Окупаемость закрытых пар:</b> 14/18 (78%)</p>"
        "<table bordered striped>"
        "<tr><th>Портфель</th><th>Баланс</th><th>Ход $/дн</th><th>Статус</th></tr>"
        "<tr><td><b>Автопилот</b></td><td>$251,420.50</td><td>+$185</td><td>В плюсе</td></tr>"
        "<tr><td><b>Спот + Фьючерс</b></td><td>$100,090.74</td><td>+$17</td><td>В плюсе</td></tr>"
        "<tr><td><b>Стат-арбитраж</b></td><td>$101,200.00</td><td>+$45</td><td>В плюсе</td></tr>"
        "</table>"
    )
    pb_out = tae.humanize_telegram_rich_html(payback_html)
    assert "<h1>💰 Капитал и окупаемость</h1>" in pb_out
    assert "<b>$251 421</b>" in pb_out
    assert "<b>+$185 в день</b>" in pb_out
    assert "<b>14 из 18 (78%)</b>" in pb_out
    assert "<b>Спот + Фьючерс</b> ($100 091, +$17/день)" in pb_out
    assert "<table" not in pb_out

    cross_dex_html = (
        "<h1>🔀 Cross-DEX Paper v2 (HL × Lighter × Extended) · 10.12.2026</h1>"
        "<p>🟢 <b>Депозит Paper (16:00 UTC):</b> $100,420.30 (+0.420%)<br>"
        "<b>Активных пар:</b> 4 · Funding +180.00$ · Basis +12.00$ · L2/Fees −18.00$</p>"
        "<table bordered striped>"
        "<tr><th>Монета</th><th>Пара / Тип</th><th>Спред APR</th><th>Slip L2</th><th>Net PnL</th></tr>"
        "<tr><td><b>ETH</b></td><td>Шорт HL / Лонг LT</td><td><b>+24.2%</b></td><td>1.8 б.п.</td><td>🟢 +65.40$</td></tr>"
        "<tr><td><b>SOL</b></td><td>Шорт HL / Лонг EXT</td><td><b>+18.6%</b></td><td>2.1 б.п.</td><td>🟢 +31.10$</td></tr>"
        "<tr><td><b>BTC</b></td><td>Лонг HL / Шорт LT</td><td><b>+14.0%</b></td><td>1.1 б.п.</td><td>🟢 +22.00$</td></tr>"
        "<tr><td><b>HYPE</b></td><td>Шорт HL / Лонг LT</td><td><b>+29.0%</b></td><td>3.0 б.п.</td><td>🔴 -4.20$</td></tr>"
        "</table>"
    )
    cd_out = tae.humanize_telegram_rich_html(cross_dex_html)
    assert "<h1>🔀 Межбиржевой арбитраж</h1>" in cd_out
    assert "<b>$100 420</b>" in cd_out
    assert "<b>4 связки</b>" in cd_out
    assert "<b>ETH</b> (+24% годовых, +$65)" in cd_out
    assert "и др." in cd_out
    assert "<table" not in cd_out

    worker_html = (
        "<h1>🚨 hl-worker: сбой onchain_events</h1>"
        "<p><b>Время:</b> 2026-11-28 23:45:00 UTC · <b>SHA:</b> <code>abcdef123456</code><br>"
        "<b>Расписание:</b> <code>*/15 * * * *</code> · <b>Exit code:</b> <code>1</code> · <b>Попыток:</b> 2 · <b>Время:</b> 4.2s</p>"
        "<p><b>Ошибка:</b> <code>HTTP 502 Bad Gateway</code></p>"
        "<footer>Автоматический watchdog hl_quant.scheduler</footer>"
    )
    wk_out = tae.humanize_telegram_rich_html(worker_html)
    assert "<h1>🚨 Сбой фоновой задачи</h1>" in wk_out
    assert "мониторинг рынка (onchain_events)" in wk_out
    assert "HTTP 502 Bad Gateway" in wk_out
    assert "<table" not in wk_out

    testnet_html = (
        "<h1>🧪 Hyperliquid Testnet · 10.12.2026</h1>"
        "<p>🟢 <b>Баланс Testnet:</b> $995.40 (пик $1,000.00, просадка 0.46%)<br>"
        "<b>Цикл (16:00 UTC):</b> отменено 4 · выставлено ALO: <b>6</b> (на $1,200)</p>"
        "<table bordered striped>"
        "<tr><th>Монета</th><th>Ордер ALO</th><th>Сумма</th><th>Цена</th><th>Статус</th></tr>"
        "<tr><td><b>BTC</b></td><td>🟢 Купить</td><td>$200</td><td>$98,000</td><td>resting</td></tr>"
        "<tr><td><b>ETH</b></td><td>🔴 Продать</td><td>$200</td><td>$3,600</td><td>resting</td></tr>"
        "<tr><td><b>SOL</b></td><td>🟢 Купить</td><td>$200</td><td>$210</td><td>resting</td></tr>"
        "</table>"
        "<footer>Hyperliquid Testnet (mock USDC) · post-only ALO · реальные деньги не используются</footer>"
    )
    tn_out = tae.humanize_telegram_rich_html(testnet_html)
    assert "<h1>🧪 Торговля на Testnet</h1>" in tn_out
    assert "<b>$995</b>" in tn_out
    assert "<b>6 лимитных ордеров</b>" in tn_out
    assert "<table" not in tn_out

    attr_html = (
        "<h1>🧾 Атрибуция сделок Testnet · 10.12.2026</h1>"
        "<p>🟢 <b>Итого PnL:</b> +14.25$ (цена +10.10$, фандинг +5.00$, комиссии -0.85$)<br>"
        "<b>Исполнение (00:10 UTC):</b> Maker <b>94%</b> · комиссия 1.50 б.п. · ALO Fill 82% (9/11)</p>"
        "<table bordered striped>"
        "<tr><th>Монета</th><th>Позиция</th><th>PnL</th><th>Markout</th><th>До ликв.</th></tr>"
        "<tr><td><b>ETH</b></td><td>🟢 Лонг $400</td><td>🟢 +9.20$</td><td>+2.1</td><td>28.0%</td></tr>"
        "<tr><td><b>BTC</b></td><td>🔴 Шорт $400</td><td>🟢 +6.10$</td><td>+1.4</td><td>31.0%</td></tr>"
        "<tr><td><b>SOL</b></td><td>⚪ Закрыта</td><td>🔴 -1.05$</td><td>-0.8</td><td>—</td></tr>"
        "</table>"
    )
    at_out = tae.humanize_telegram_rich_html(attr_html)
    assert "<h1>🧾 Итоги сделок на Testnet</h1>" in at_out
    assert "<b>+$14</b>" in at_out
    assert "-$0.85" in at_out
    assert "<b>ETH</b> (+$9)" in at_out
    assert "<table" not in at_out

