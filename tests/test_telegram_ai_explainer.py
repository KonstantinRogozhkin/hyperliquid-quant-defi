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
    '<table bordered striped>'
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


def test_deterministic_onchain_single_trigger_hides_table_and_explains_plainly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    out = tae.humanize_telegram_rich_html(SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML)
    assert "<h1>🛰️ Сигнал на рынке Hyperliquid · 2026-11-28 23:45 UTC</h1>" in out
    assert "<b>BTC</b>" in out
    assert "$140.69M" in out
    assert "2.7%" in out
    assert "магнит вверх" in out
    assert "делать ничего не нужно" in out or "действий от вас не требуется" in out
    # Single trigger -> noisy multi-hypothesis table must be omitted by default
    assert "<table" not in out
    # Non-triggered coins (ZEC, PNUT, WCT) should not clutter the single-signal summary
    assert "PNUT" not in out
    assert "CROWDED_FUNDING_BASIS" not in out


def test_deterministic_onchain_multi_trigger_attaches_table_when_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")
    multi_html = SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML.replace(
        "H2=1 · H4=0 · H5=0 · H6=0 · MM PnL: <b>CALM</b>",
        "H2=1 · H4=0 · H5=0 · H6=1 · MM PnL: <b>TOXIC_INFORMED_FLOW</b>",
    )
    out = tae.humanize_telegram_rich_html(multi_html)
    assert "<b>BTC</b>" in out
    assert "<b>WCT</b>" in out
    assert "-1.88%" in out  # -188.1 bps converted to plain percent!
    assert "<table bordered striped>" in out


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
            "title": "🛰️ Крупные шорты по BTC рядом с ликвидацией · 23:45 UTC",
            "paragraphs": [
                "У крупных игроков по **BTC** скопились шорты на **$140.69M** всего в **2.7%** выше текущей цены — при росте это может вызвать быстрый шорт-сквиз.",
                "Остальные показатели биржи в норме. Это режим наблюдения без сделок, реальные деньги не задействованы.",
            ],
            "include_table": False,
            "footer": "Автоматический мониторинг Hyperliquid",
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
    assert "Крупные шорты по BTC" in sent_html
    assert "<b>BTC</b>" in sent_html
    assert "<b>$140.69M</b>" in sent_html
    assert "<table" not in sent_html


def test_openai_provider_and_graceful_fallback_on_llm_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-TestSecretOpenAIKey123456789")

    def ok_openai(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer sk-TestSecretOpenAIKey123456789"
        content = json.dumps(
            {
                "title": "🛰️ Несколько сигналов Hyperliquid",
                "paragraphs": ["Обнаружено сразу два важных отклонения, таблица приложена ниже."],
                "include_table": True,
            },
            ensure_ascii=False,
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with_table = tae.humanize_telegram_rich_html(
        SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
        ai_transport=httpx.MockTransport(ok_openai),
    )
    assert "Подробная таблица показателей" in with_table
    assert "<table bordered striped>" in with_table

    # Table override HL_TELEGRAM_TABLE_MODE=never suppresses table even when AI says include_table=True
    monkeypatch.setenv("HL_TELEGRAM_TABLE_MODE", "never")
    no_table = tae.humanize_telegram_rich_html(
        SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
        ai_transport=httpx.MockTransport(ok_openai),
    )
    assert "<table" not in no_table
    monkeypatch.delenv("HL_TELEGRAM_TABLE_MODE", raising=False)

    # When LLM returns 503 error, falls back cleanly to built-in plain-Russian analyzer without crashing
    def failing_openai(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream overloaded sk-TestSecretOpenAIKey123456789")

    fallback = tae.humanize_telegram_rich_html(
        SAMPLE_ONCHAIN_SINGLE_TRIGGER_HTML,
        ai_transport=httpx.MockTransport(failing_openai),
    )
    assert "Сигнал на рынке Hyperliquid" in fallback
    assert "<b>BTC</b>" in fallback
    assert "sk-TestSecret" not in fallback


def test_deterministic_explainers_cover_all_scheduled_dokploy_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_TELEGRAM_AI_ENABLED", "false")

    autopilot_html = (
        "<h1>🧭 Neutral Autopilot Master · 2026-11-28 20:00 UTC</h1>"
        "<p>Gross: <b>$101,250.00</b> (+1.250%) · Net HWM: <b>$101,000.00</b> (+1.000%)</p>"
        "<p>Lev: <b>1.35x</b> · CTA: <b>20.0%</b> (dir +4.50%) · Reserve: <b>15.0%</b> · Drift: 0.40%</p>"
    )
    ap_out = tae.humanize_telegram_rich_html(autopilot_html)
    assert "Сводка автопилота портфеля" in ap_out
    assert "$101,000.00" in ap_out
    assert "1.35x" in ap_out
    assert "<table" not in ap_out

    spot_perp_html = (
        "<h1>⚡ HyperCore Spot+Perp + 10% HLP · 2026-11-28 20:00 UTC</h1>"
        "<p>Equity: <b>$100,840.00</b> (+0.840%) · Blended APR: <b>+18.40%</b> · Slots: <b>4</b> · HLP: <b>$10,084</b> (+14.2%)</p>"
        "<p>Leverage: <b>0.90x</b> · Delta: +0.010% · Funding $+720.00 · HLP $+120.00</p>"
    )
    sp_out = tae.humanize_telegram_rich_html(spot_perp_html)
    assert "Спот + Фьючерс" in sp_out
    assert "+18.40% годовых" in sp_out

    worker_html = (
        "<h1>🚨 hl-worker: сбой onchain_events</h1>"
        "<p><b>Время:</b> 2026-11-28 23:45:00 UTC · <b>SHA:</b> <code>abcdef123456</code><br>"
        "<b>Расписание:</b> <code>*/15 * * * *</code> · <b>Exit code:</b> <code>1</code> · <b>Попыток:</b> 2 · <b>Время:</b> 4.2s</p>"
        "<p><b>Ошибка:</b> <code>HTTP 502 Bad Gateway</code></p>"
        "<footer>Автоматический watchdog hl_quant.scheduler</footer>"
    )
    wk_out = tae.humanize_telegram_rich_html(worker_html)
    assert "Сбой фоновой задачи" in wk_out
    assert "HTTP 502 Bad Gateway" in wk_out
    assert "<table" not in wk_out
