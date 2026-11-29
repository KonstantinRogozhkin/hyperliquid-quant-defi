"""Plain-Russian AI & rule-based explainer for outgoing Telegram Rich HTML reports.

Intercepts technical Hyperliquid quantitative tables before they are sent to Telegram,
analyzes the metrics (via Gemini / OpenAI / OpenRouter / Anthropic when an API key is
configured, with a zero-dependency plain-Russian analyzer fallback), explains in simple
everyday language what happened and whether any action is needed, and attaches the
underlying HTML table only when genuinely helpful.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import os
from pathlib import Path
import re
from typing import Any

import httpx

_TAG_RE = re.compile(r"<[^>]+>")
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
_P_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.IGNORECASE | re.DOTALL)
_FOOTER_RE = re.compile(r"<footer[^>]*>(.*?)</footer>", re.IGNORECASE | re.DOTALL)
_TABLE_RE = re.compile(r"(<table\b[^>]*>.*?</table>)", re.IGNORECASE | re.DOTALL)
_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_TH_RE = re.compile(r"<th[^>]*>(.*?)</th>", re.IGNORECASE | re.DOTALL)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_BPS_RE = re.compile(r"([+-−]?\d+(?:[.,]\d+)?)\s*(?:б\.п\.|bps\b)", re.IGNORECASE)
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{16,}|bot\d+:[A-Za-z0-9_-]{16,})")

_SYSTEM_PROMPT_RU = (
    "Ты — личный финансовый ассистент владельца системы мониторинга Hyperliquid. "
    "Владелец не хочет читать сложные квантовые таблицы, коды гипотез и биржевой жаргон. "
    "Проанализируй технический отчёт (и таблицу, которую бот собирался отправить) и объясни "
    "простым, живым русским языком, что там происходит.\n\n"
    "Правила:\n"
    "1. Никакого непонятного жаргона без расшифровки: НЕ пиши голые коды H2/H4/H5/H6, HWM, CTA, "
    "ALO, Markout, CROWDED_FUNDING_BASIS, MM PnL: CALM. Переводи базисные пункты (б.п. / bps) "
    "в обычные проценты (100 б.п. = 1%, -22.4 б.п. = -0.22%, -188.1 б.п. = -1.88%).\n"
    "2. Если сработал всего один сигнал, расскажи только про него и одной фразой отметь, что "
    "остальные показатели спокойны — не перечисляй нулевые или пустые строки таблицы.\n"
    "3. Обязательно поясни в 2–3 коротких абзацах:\n"
    "   - Что именно произошло и какие главные цифры.\n"
    "   - Что это значит на практике (куда это может толкнуть цену или в плюсе/минусе счёт).\n"
    "   - Нужно ли делать что-то руками (если в отчёте read-only логгер, бумажный счёт Paper или "
    "тестовая сеть Testnet — прямо скажи, что реальные деньги не задействованы и действий не требуется).\n"
    "4. Поле include_table ставь в false для одиночных сигналов, спокойных сводок, коротких отчётов "
    "и уведомлений воркера. Ставь include_table в true ТОЛЬКО если таблица реально нужна глазами "
    "(сработало сразу 2+ тревожных сигнала, есть ошибки ордеров/рисков или открыто много позиций, "
    "где важна детальная разбивка по монетам).\n\n"
    "Верни СТРОГО валидный JSON-объект без обёрток:\n"
    '{"title": "Короткий понятный заголовок с эмодзи и временем", '
    '"paragraphs": ["Абзац 1...", "Абзац 2..."], '
    '"include_table": false, '
    '"footer": "Короткая понятная подпись в одну строку"}'
)


@dataclass(frozen=True, slots=True)
class ParsedRichReport:
    title: str
    paragraphs: list[str]
    table_html: str | None
    headers: list[str]
    rows: list[list[str]]
    footer: str
    plain_text: str


@dataclass(frozen=True, slots=True)
class ExplainedReport:
    title: str
    paragraphs: list[str]
    include_table: bool
    footer: str
    source: str  # "ai" | "deterministic"


@dataclass(frozen=True, slots=True)
class AIConfig:
    provider: str  # "gemini" | "openai" | "openrouter" | "anthropic"
    api_key: str
    model: str
    base_url: str
    timeout_s: float = 12.0


def _strip_html(fragment: str) -> str:
    with_newlines = _BR_RE.sub("\n", fragment)
    no_tags = _TAG_RE.sub("", with_newlines)
    unescaped = html.unescape(no_tags)
    lines = [" ".join(ln.split()) for ln in unescaped.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _redact_ai_error(text: str, api_key: str = "") -> str:
    out = _SECRET_RE.sub("[REDACTED]", text)
    if api_key and len(api_key) >= 6:
        out = out.replace(api_key, "[REDACTED]")
    return out[:240]


def _bps_to_pct_str(raw_num: str) -> str:
    cleaned = raw_num.replace("−", "-").replace(",", ".")
    try:
        val = float(cleaned) / 100.0
    except ValueError:
        return raw_num
    sign = "+" if raw_num.startswith("+") and val > 0 else ""
    if abs(val) >= 1.0:
        return f"{sign}{val:.2f}%"
    return f"{sign}{val:.2f}%"


def convert_bps_in_text(text: str) -> str:
    """Replace ``X б.п.`` / ``X bps`` with human-readable percentages (``100 б.п.`` -> ``1.00%``)."""
    return _BPS_RE.sub(lambda m: _bps_to_pct_str(m.group(1)), text)


def parse_rich_html_report(rich_html: str) -> ParsedRichReport:
    """Parse a Telegram ``sendRichMessage`` HTML payload into structured text + table rows."""
    h1_match = _H1_RE.search(rich_html)
    title = _strip_html(h1_match.group(1)) if h1_match else "Уведомление Hyperliquid"

    paragraphs = [_strip_html(m.group(1)) for m in _P_RE.finditer(rich_html)]
    paragraphs = [p for p in paragraphs if p]

    footer_match = _FOOTER_RE.search(rich_html)
    footer = _strip_html(footer_match.group(1)) if footer_match else ""

    table_match = _TABLE_RE.search(rich_html)
    table_html = table_match.group(1) if table_match else None
    headers: list[str] = []
    rows: list[list[str]] = []
    if table_html:
        for tr_m in _TR_RE.finditer(table_html):
            tr_body = tr_m.group(1)
            ths = [_strip_html(th.group(1)) for th in _TH_RE.finditer(tr_body)]
            if ths and not headers:
                headers = ths
                continue
            tds = [_strip_html(td.group(1)) for td in _TD_RE.finditer(tr_body)]
            if tds:
                rows.append(tds)

    plain_parts = [f"Заголовок: {title}"]
    for p in paragraphs:
        plain_parts.append(p)
    if headers or rows:
        plain_parts.append("\nТаблица показателей:")
        if headers:
            plain_parts.append(" | ".join(headers))
        for r in rows:
            plain_parts.append(" | ".join(r))
    if footer:
        plain_parts.append(f"\nПодпись: {footer}")

    return ParsedRichReport(
        title=title,
        paragraphs=paragraphs,
        table_html=table_html,
        headers=headers,
        rows=rows,
        footer=footer,
        plain_text="\n".join(plain_parts),
    )


def _read_env_map(env_paths: tuple[Path, ...] = ()) -> dict[str, str]:
    merged: dict[str, str] = {}
    candidates = list(env_paths) + [Path.cwd() / ".env"]
    for p in candidates:
        if not p.is_file():
            continue
        try:
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                val = v.strip().strip('"').strip("'")
                if k and val and k not in merged:
                    merged[k] = val
        except OSError:
            continue
    for k, v in os.environ.items():
        if v and v.strip():
            merged[k] = v.strip()
    return merged


def _is_truthy(val: str | None, *, default: bool = True) -> bool:
    if val is None or not val.strip():
        return default
    s = val.strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return default


def resolve_ai_config(env_paths: tuple[Path, ...] = ()) -> AIConfig | None:
    """Resolve optional LLM credentials for Telegram report explanation."""
    env = _read_env_map(env_paths)
    if not _is_truthy(env.get("HL_TELEGRAM_AI_ENABLED"), default=True):
        return None

    try:
        timeout_s = max(3.0, min(30.0, float(env.get("HL_TELEGRAM_AI_TIMEOUT_S", "12.0"))))
    except ValueError:
        timeout_s = 12.0

    explicit_provider = env.get("HL_TELEGRAM_AI_PROVIDER", "").strip().lower()
    custom_model = env.get("HL_TELEGRAM_AI_MODEL", "").strip()
    custom_base = env.get("HL_TELEGRAM_AI_BASE_URL", "").strip().rstrip("/")

    gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or ""
    openai_key = env.get("OPENAI_API_KEY") or ""
    openrouter_key = env.get("OPENROUTER_API_KEY") or ""
    anthropic_key = env.get("ANTHROPIC_API_KEY") or ""

    provider_order = (
        [explicit_provider]
        if explicit_provider in {"gemini", "openai", "openrouter", "anthropic"}
        else ["gemini", "openai", "openrouter", "anthropic"]
    )

    for prov in provider_order:
        if prov == "gemini" and gemini_key:
            return AIConfig(
                provider="gemini",
                api_key=gemini_key,
                model=custom_model or "gemini-2.5-flash",
                base_url=custom_base or "https://generativelanguage.googleapis.com/v1beta",
                timeout_s=timeout_s,
            )
        if prov == "openai" and openai_key:
            return AIConfig(
                provider="openai",
                api_key=openai_key,
                model=custom_model or "gpt-4o-mini",
                base_url=custom_base or "https://api.openai.com/v1",
                timeout_s=timeout_s,
            )
        if prov == "openrouter" and openrouter_key:
            return AIConfig(
                provider="openrouter",
                api_key=openrouter_key,
                model=custom_model or "google/gemini-2.5-flash",
                base_url=custom_base or "https://openrouter.ai/api/v1",
                timeout_s=timeout_s,
            )
        if prov == "anthropic" and anthropic_key:
            return AIConfig(
                provider="anthropic",
                api_key=anthropic_key,
                model=custom_model or "claude-haiku-4-5",
                base_url=custom_base or "https://api.anthropic.com/v1",
                timeout_s=timeout_s,
            )
    return None


def _parse_llm_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response is not a JSON object")
    return data


def analyze_report_with_llm(
    parsed: ParsedRichReport,
    cfg: AIConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> ExplainedReport:
    """Ask the configured LLM to analyze the report/table and explain it in plain Russian."""
    user_prompt = f"Проанализируй этот отчёт и объясни его простым языком:\n\n{parsed.plain_text}"

    with httpx.Client(timeout=cfg.timeout_s, transport=transport) as client:
        if cfg.provider == "gemini":
            url = f"{cfg.base_url}/models/{cfg.model}:generateContent"
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT_RU}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            }
            resp = client.post(
                url,
                headers={"x-goog-api-key": cfg.api_key, "Content-Type": "application/json"},
                json=payload,
            )
            if resp.is_error:
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {_redact_ai_error(resp.text, cfg.api_key)}")
            body = resp.json()
            candidates = body.get("candidates") or []
            parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
            raw_text = "".join(str(p.get("text") or "") for p in parts)
        elif cfg.provider in {"openai", "openrouter"}:
            url = f"{cfg.base_url}/chat/completions"
            payload = {
                "model": cfg.model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT_RU},
                    {"role": "user", "content": user_prompt},
                ],
            }
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            if resp.is_error:
                raise RuntimeError(f"{cfg.provider} HTTP {resp.status_code}: {_redact_ai_error(resp.text, cfg.api_key)}")
            body = resp.json()
            choices = body.get("choices") or []
            raw_text = str(((choices[0].get("message") or {}).get("content") or "")) if choices else ""
        elif cfg.provider == "anthropic":
            url = f"{cfg.base_url}/messages"
            payload = {
                "model": cfg.model,
                "max_tokens": 900,
                "temperature": 0.2,
                "system": _SYSTEM_PROMPT_RU,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            resp = client.post(
                url,
                headers={
                    "x-api-key": cfg.api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if resp.is_error:
                raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {_redact_ai_error(resp.text, cfg.api_key)}")
            body = resp.json()
            blocks = body.get("content") or []
            raw_text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict))
        else:
            raise ValueError(f"Unsupported AI provider: {cfg.provider}")

    data = _parse_llm_json(raw_text)
    title = str(data.get("title") or parsed.title).strip() or parsed.title
    raw_paras = data.get("paragraphs")
    if isinstance(raw_paras, str) and raw_paras.strip():
        paragraphs = [p.strip() for p in raw_paras.split("\n\n") if p.strip()]
    elif isinstance(raw_paras, list):
        paragraphs = [str(p).strip() for p in raw_paras if str(p).strip()]
    else:
        paragraphs = []
    if not paragraphs:
        raise ValueError("LLM returned empty summary paragraphs")

    include_table = bool(data.get("include_table", False))
    footer = str(data.get("footer") or "").strip() or _default_plain_footer(parsed)
    return ExplainedReport(
        title=title,
        paragraphs=paragraphs[:4],
        include_table=include_table,
        footer=footer,
        source="ai",
    )


# --------------------------------------------------------------------------- Built-in Plain-Russian Analyst


def _extract_time_suffix(title: str) -> str:
    if "·" in title:
        return " · " + title.split("·", 1)[1].strip()
    return ""


def _default_plain_footer(parsed: ParsedRichReport) -> str:
    low = (parsed.title + " " + parsed.footer).lower()
    if "testnet" in low:
        return "Тестовая сеть Hyperliquid (учебные монеты, реальные деньги не задействованы)"
    if "read-only" in low or "бумажн" in low or "paper" in low or "autopilot" in low or "spot+perp" in low:
        return "Автоматический мониторинг и виртуальный расчёт · реальные деньги не рискуют"
    return parsed.footer or "Автоматическая сводка Hyperliquid"


def _describe_h2_row(obj_cell: str, metric_cell: str) -> str:
    coin = obj_cell.split("(", 1)[0].strip() or obj_cell
    parts = [p.strip() for p in metric_cell.split("·")]
    usd_txt = parts[0] if parts else metric_cell
    dist_txt = parts[1] if len(parts) > 1 else ""
    dist_clause = f" примерно на {dist_txt}" if dist_txt and dist_txt != "—" else ""
    if "Шорт" in obj_cell or "Upside" in obj_cell:
        return (
            f"По **{coin}** крупные игроки открыли много шортов (ставок на падение): "
            f"если цена поднимется{dist_clause}, начнётся принудительное закрытие их позиций на сумму **{usd_txt}**. "
            "Такая «стенка» работает как магнит вверх — выкуп шортов может резко ускорить рост цены."
        )
    if "Лонг" in obj_cell or "Downside" in obj_cell:
        return (
            f"По **{coin}** у крупных игроков скопились лонги (ставки на рост) с близким порогом ликвидации: "
            f"при падении цены{dist_clause} принудительно закроются позиции на **{usd_txt}**, "
            "что может усилить движение вниз."
        )
    return (
        f"По **{coin}** рядом с текущей ценой ({dist_txt or 'вблизи рынка'}) скопились крупные позиции китов "
        f"под ликвидацию на сумму **{usd_txt}**, что повышает риск резкого импульса."
    )


def _describe_h4_row(obj_cell: str, metric_cell: str) -> str:
    clean_metric = convert_bps_in_text(metric_cell)
    m_net = re.search(r"Net\s*([+-−]?\d+(?:\.\d+)?%)", clean_metric, re.IGNORECASE)
    net_txt = m_net.group(1) if m_net else clean_metric
    return (
        f"В пуле **{obj_cell}** сети HyperEVM цена заметно разошлась с основной биржей Hyperliquid "
        f"(чистая разница после комиссий около **{net_txt}**)."
    )


def _describe_h5_row(obj_cell: str, metric_cell: str) -> str:
    coin = obj_cell.split("(", 1)[0].strip() or obj_cell
    side = "в лонг (на рост)" if "LONG" in obj_cell.upper() else "в шорт (на падение)"
    return (
        f"Хранилище маркетмейкера биржи (HLP) накопило нетипично крупную позицию по **{coin}** {side}: **{metric_cell}**."
    )


def _describe_h6_row(obj_cell: str, metric_cell: str) -> str:
    coin = obj_cell.split("(", 1)[0].strip() or obj_cell
    clean_m = convert_bps_in_text(metric_cell)
    m_orc = re.search(r"Mark[–-]Orc\s*([+-−]?\d+(?:\.\d+)?%)", clean_m)
    m_mid = re.search(r"Mid[–-]Mark\s*([+-−]?\d+(?:\.\d+)?%)", clean_m)
    orc_txt = m_orc.group(1) if m_orc else clean_m
    mid_txt = m_mid.group(1) if m_mid else clean_m
    if "CRASH_BOOK_STRESS" in obj_cell:
        return (
            f"По **{coin}** произошёл резкий провал заявок в стакане: цена сделок оторвалась от расчётной на **{mid_txt}** "
            "— признак острой нехватки ликвидности или волны ликвидаций."
        )
    if "CROWDED_FUNDING_BASIS" in obj_cell:
        return (
            f"Фьючерс **{coin}** отклонился от внешней спотовой цены на **{orc_txt}** из-за сильного перекоса "
            "шортов/лонгов и экстремальной ставки финансирования."
        )
    return (
        f"На фьючерсе **{coin}** замечено расхождение цены биржи со спотовым оракулом на **{orc_txt}**."
    )


def _explain_onchain_event_alpha(parsed: ParsedRichReport) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    joined_p = "\n".join(parsed.paragraphs)

    counts = {"H2": 0, "H4": 0, "H5": 0, "H6": 0}
    for k in counts:
        m = re.search(rf"\b{k}\s*=\s*(\d+)", joined_p)
        if m:
            counts[k] = int(m.group(1))

    mm_match = re.search(r"MM PnL:\s*([A-Z_]+)", joined_p)
    mm_regime = mm_match.group(1) if mm_match else "CALM"

    grouped: dict[str, list[tuple[str, str]]] = {"H2": [], "H4": [], "H5": [], "H6": []}
    for r in parsed.rows:
        if len(r) < 3:
            continue
        hyp, obj, met = r[0], r[1], r[2]
        for k in grouped:
            if hyp.startswith(k):
                grouped[k].append((obj, met))
                break

    findings: list[str] = []
    for obj, met in grouped["H2"][: counts["H2"]]:
        findings.append(_describe_h2_row(obj, met))
    for obj, met in grouped["H4"][: counts["H4"]]:
        findings.append(_describe_h4_row(obj, met))
    for obj, met in grouped["H5"][: counts["H5"]]:
        findings.append(_describe_h5_row(obj, met))
    for obj, met in grouped["H6"][: counts["H6"]]:
        findings.append(_describe_h6_row(obj, met))

    if mm_regime == "TOXIC_INFORMED_FLOW":
        findings.append(
            "Хранилище маркетмейкера HLP ощутимо теряет прибыль за последние 15 минут — на рынке идёт сильный поток крупных направленных сделок."
        )
    elif mm_regime == "MECHANICAL_CASCADE_CANDIDATE":
        findings.append(
            "Хранилище маркетмейкера HLP резко заработало на быстром движении BTC — это похоже на механическую волну принудительных ликвидаций."
        )

    total_triggers = sum(counts.values()) + (1 if mm_regime != "CALM" else 0)
    quiet_parts: list[str] = []
    if counts["H2"] == 0:
        quiet_parts.append("опасных близких ликвидаций у китов нет")
    if counts["H4"] == 0:
        quiet_parts.append("выгодного арбитража с сетью HyperEVM нет")
    if counts["H5"] == 0 and mm_regime == "CALM":
        quiet_parts.append("маркетмейкер HLP торгует спокойно без перекосов")
    if counts["H6"] == 0:
        quiet_parts.append("стакан и ценовые оракулы работают без сбоев")

    if not findings:
        # Manual / forced summary when 0 alerts triggered
        lead = "На бирже Hyperliquid сейчас всё спокойно — ни один порог тревоги не сработал."
        if grouped["H2"]:
            obj, met = grouped["H2"][0]
            lead += " Ближайшее крупное скопление ликвидаций: " + _describe_h2_row(obj, met)
        second = (
            "Это информационный срез без реальных сделок: деньги не задействованы и делать ничего не нужно."
        )
        return ExplainedReport(
            title=f"🛰️ Спокойный рынок Hyperliquid{time_sfx}",
            paragraphs=[lead, second],
            include_table=False,
            footer=_default_plain_footer(parsed),
            source="deterministic",
        )

    quiet_txt = (
        "Остальной рынок спокоен (" + ", ".join(quiet_parts) + "). "
        if quiet_parts
        else ""
    )
    tail = (
        f"{quiet_txt}Это автоматический режим наблюдения: бот сам не открывает сделок и не рискует деньгами, "
        "а через 15 минут, 1 час и 4 часа проверит, как отреагировала цена. Никаких действий от вас не требуется."
    )
    paragraphs = findings[:3] + [tail]
    return ExplainedReport(
        title=f"🛰️ Сигнал на рынке Hyperliquid{time_sfx}",
        paragraphs=paragraphs,
        include_table=(total_triggers >= 2),
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_paper_tracker(parsed: ParsedRichReport) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    body = " ".join(parsed.paragraphs)
    eq_m = re.search(r"Бумажный счёт:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    step_m = re.search(r"За шаг:\s*([+-]?[\d,.]+\$)", body)
    coins_m = re.search(r"В работе:\s*(\d+)\s*монет\s*на\s*(\$[\d,]+)", body)

    if eq_m:
        lead = f"Виртуальный портфель сейчас составляет **{eq_m.group(1)}** (общий результат **{eq_m.group(2)}** от старта)."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Обновлён виртуальный портфель Hyperliquid."
    if step_m:
        lead += f" За последний шаг счёт изменился на **{step_m.group(1)}**."
    if coins_m:
        lead += f" Сейчас в виртуальной работе **{coins_m.group(1)} монет** на сумму **{coins_m.group(2)}**."

    second = ""
    if 1 <= len(parsed.rows) <= 2:
        items = [f"**{r[0]}** ({r[1]}, результат {r[3]})" for r in parsed.rows if len(r) >= 4]
        if items:
            second = "Открытые виртуальные позиции: " + "; ".join(items) + ". "
    second += "Это бумажный тест стратегии на живых котировках — реальные деньги не используются, делать ничего не нужно."

    return ExplainedReport(
        title=f"📈 Виртуальный портфель Hyperliquid{time_sfx}",
        paragraphs=[lead, second],
        include_table=(len(parsed.rows) >= 3),
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_autopilot(parsed: ParsedRichReport) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    body = " ".join(parsed.paragraphs)
    net_m = re.search(r"Net HWM:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    lev_m = re.search(r"Lev:\s*([\d.]+x)", body)
    res_m = re.search(r"Reserve:\s*([\d.]+%)", body)

    if net_m:
        lead = f"Сводный виртуальный портфель автопилота оценивается в **{net_m.group(1)}** (чистая доходность **{net_m.group(2)}**)."
    else:
        lead = convert_bps_in_text(body)
    details: list[str] = []
    if lev_m:
        details.append(f"текущее плечо **{lev_m.group(1)}**")
    if res_m:
        details.append(f"в защитном резерве **{res_m.group(1)}** капитала")
    second = (
        ("Риск под контролем: " + ", ".join(details) + ". " if details else "")
        + "Это расчётный автопилот без реальных сделок — вашего вмешательства не требуется."
    )
    return ExplainedReport(
        title=f"🧭 Сводка автопилота портфеля{time_sfx}",
        paragraphs=[lead, second],
        include_table=False,
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_spot_perp(parsed: ParsedRichReport) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    body = " ".join(parsed.paragraphs)
    eq_m = re.search(r"Equity:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    apr_m = re.search(r"Blended APR:\s*([+-]?\d+(?:\.\d+)?%)", body)
    slots_m = re.search(r"Slots:\s*(\d+)", body)
    fund_m = re.search(r"Funding\s*(\$[+-]?[\d,.]+|[+-]?\$?[\d,.]+)", body)

    if eq_m:
        lead = (
            f"Нейтральная бумажная стратегия (покупка спота со страховкой фьючерсом + 10% в хранилище HLP) "
            f"сейчас показывает баланс **{eq_m.group(1)}** (**{eq_m.group(2)}** с начала расчёта)."
        )
    else:
        lead = convert_bps_in_text(body)
    if apr_m:
        lead += f" Текущая расчётная доходность портфеля — **{apr_m.group(1)} годовых**."
    extra: list[str] = []
    if slots_m:
        extra.append(f"в портфеле **{slots_m.group(1)}** монет")
    if fund_m:
        extra.append(f"накопленный фандинг **{fund_m.group(1)}**")
    second = (
        ("Показатели: " + ", ".join(extra) + ". " if extra else "")
        + "Расчёт ведётся в виртуальном режиме без риска реальных средств."
    )
    return ExplainedReport(
        title=f"⚡ Доходность стратегии Спот + Фьючерс{time_sfx}",
        paragraphs=[lead, second],
        include_table=False,
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_dual_leg_paper(parsed: ParsedRichReport, label: str) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    body = " ".join(parsed.paragraphs)
    dep_m = re.search(r"\$[\d,]+(?:\.\d+)?\s*\([+-]?\d+(?:\.\d+)?%\)", body)
    pairs_m = re.search(r"(?:Активных пар|Пар):\s*(\d+)", body)

    if dep_m:
        lead = f"Виртуальный тест межбиржевого арбитража ({label}) идёт с балансом **{dep_m.group(0)}**."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else f"Обновлён тест {label}."
    if pairs_m:
        lead += f" Активных связок сейчас: **{pairs_m.group(1)}**."

    second = ""
    if 1 <= len(parsed.rows) <= 2:
        items = [f"**{r[0]}** (доходность {r[2]}, итог {r[4]})" for r in parsed.rows if len(r) >= 5]
        if items:
            second = "Текущие связки: " + "; ".join(items) + ". "
    second += "Реальные деньги не задействованы — это проверка стратегии на живом стакане."
    return ExplainedReport(
        title=f"🔀 Виртуальный арбитраж ({label}){time_sfx}",
        paragraphs=[lead, second],
        include_table=(len(parsed.rows) >= 3),
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_testnet_executor(parsed: ParsedRichReport) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    body = "\n".join(parsed.paragraphs)
    bal_m = re.search(r"Баланс Testnet:\s*(\$[\d,]+(?:\.\d+)?)\s*\(пик\s*(\$[\d,]+(?:\.\d+)?),\s*просадка\s*([\d.]+%)\)", body)
    ord_m = re.search(r"отменено\s*(\d+)\s*·\s*выставлено ALO:\s*(\d+)\s*\(на\s*(\$[\d,]+)\)", body)
    has_kill = "Kill-switch" in body

    if bal_m:
        lead = (
            f"На учебном счёте Hyperliquid Testnet сейчас **{bal_m.group(1)}** "
            f"(максимум был {bal_m.group(2)}, текущая просадка **{bal_m.group(3)}**)."
        )
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Выполнен цикл на Hyperliquid Testnet."
    if ord_m:
        lead += (
            f" За этот шаг бот отменил {ord_m.group(1)} старых заявок и выставил **{ord_m.group(2)} лимитных ордеров** "
            f"на сумму **{ord_m.group(3)}**."
        )

    notes: list[str] = []
    for p in parsed.paragraphs[1:]:
        if "Kill-switch" in p:
            notes.append("⚠️ Сработала автоматическая защита от просадки — бот перешёл в режим безопасного сокращения позиций.")
        elif "Пропущены" in p or "Блок тонкого стакана" in p:
            notes.append(convert_bps_in_text(p))
    has_err = any(len(r) >= 5 and "err" in r[4].lower() for r in parsed.rows)
    notes.append("Все операции идут на тестовой сети с учебными монетами — реальные деньги не рискуют.")

    return ExplainedReport(
        title=f"🧪 Ребалансировка на Testnet{time_sfx}",
        paragraphs=[lead, " ".join(notes)],
        include_table=(has_kill or has_err or len(parsed.rows) >= 3),
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_testnet_attribution(parsed: ParsedRichReport) -> ExplainedReport:
    time_sfx = _extract_time_suffix(parsed.title)
    body = "\n".join(parsed.paragraphs)
    pnl_m = re.search(r"Итого PnL:\s*([+-]?[\d,.]+\$)\s*\(([^)]+)\)", body)
    has_warn = any("Риск" in p for p in parsed.paragraphs)

    if pnl_m:
        lead = f"Ежедневный разбор сделок на учебном счёте Testnet: общий результат **{pnl_m.group(1)}** ({pnl_m.group(2)})."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Готов разбор сделок на Testnet."

    warns = [p for p in parsed.paragraphs[1:] if "Риск" in p]
    second = (
        (" ".join(warns) + " ") if warns else "Опасных приближений к ликвидации на учебном счёте нет. "
    ) + "Это отчёт по тестовой сети без участия реальных средств."

    return ExplainedReport(
        title=f"🧾 Итоги сделок на Testnet{time_sfx}",
        paragraphs=[lead, second],
        include_table=(has_warn or len(parsed.rows) >= 3),
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _explain_worker_alert(parsed: ParsedRichReport) -> ExplainedReport:
    recovered = "восстановлен" in parsed.title.lower()
    job_name = parsed.title.split("hl-worker:", 1)[-1].strip()
    if recovered:
        lead = f"Фоновая задача на сервере Dokploy (**{job_name}**) снова работает штатно после прошлого сбоя."
        second = "Никаких действий не требуется — расписание продолжает выполняться автоматически."
        title = f"🟢 Работа восстановлена ({job_name})"
    else:
        err_p = next((p for p in parsed.paragraphs if "Ошибка:" in p), "")
        lead = f"На сервере Dokploy фоновая задача (**{job_name}**) завершилась с ошибкой."
        second = (
            (f"{err_p}. " if err_p else "")
            + "Планировщик автоматически повторит запуск по расписанию (повторные уведомления приглушены на 1 час)."
        )
        title = f"🚨 Сбой фоновой задачи ({job_name})"
    return ExplainedReport(
        title=title,
        paragraphs=[lead, second],
        include_table=False,
        footer="Мониторинг фонового сервера Dokploy",
        source="deterministic",
    )


def analyze_report_deterministically(parsed: ParsedRichReport) -> ExplainedReport:
    """Built-in plain-Russian report translator used when no LLM key is set or LLM is unreachable."""
    t = parsed.title
    if "On-Chain Event Alpha" in t:
        return _explain_onchain_event_alpha(parsed)
    if "📈 Hyperliquid" in t:
        return _explain_paper_tracker(parsed)
    if "Neutral Autopilot" in t:
        return _explain_autopilot(parsed)
    if "Spot+Perp" in t:
        return _explain_spot_perp(parsed)
    if "Cross-DEX Paper" in t:
        return _explain_dual_leg_paper(parsed, "Hyperliquid × Lighter × Extended")
    if "HIP-3 Split-Margin" in t:
        return _explain_dual_leg_paper(parsed, "HIP-3")
    if "Hyperliquid Testnet" in t:
        return _explain_testnet_executor(parsed)
    if "Атрибуция сделок Testnet" in t:
        return _explain_testnet_attribution(parsed)
    if "hl-worker:" in t:
        return _explain_worker_alert(parsed)

    paragraphs = [convert_bps_in_text(p) for p in parsed.paragraphs if p]
    if not paragraphs and parsed.rows:
        top = [f"**{r[0]}**: {', '.join(convert_bps_in_text(c) for c in r[1:])}" for r in parsed.rows[:2] if r]
        paragraphs = ["Главные показатели отчёта: " + "; ".join(top) + "."]
    if not paragraphs:
        paragraphs = ["Получено плановое обновление мониторинга Hyperliquid."]
    paragraphs.append("Это информационная сводка мониторинга — ручных действий не требуется.")
    return ExplainedReport(
        title=parsed.title,
        paragraphs=paragraphs[:3],
        include_table=(len(parsed.rows) >= 4),
        footer=_default_plain_footer(parsed),
        source="deterministic",
    )


def _format_safe_paragraph_html(text: str) -> str:
    escaped = html.escape(text.strip())
    with_bold = _MD_BOLD_RE.sub(r"<b>\1</b>", escaped)
    with_br = with_bold.replace("\n", "<br>")
    return f"<p>{with_br}</p>"


def render_explained_rich_html(
    explained: ExplainedReport,
    parsed: ParsedRichReport,
    *,
    table_mode: str = "auto",
) -> str:
    """Render an ``ExplainedReport`` back into valid Telegram ``sendRichMessage`` HTML."""
    mode = (table_mode or "auto").strip().lower()
    if mode == "never":
        want_table = False
    elif mode == "always":
        want_table = parsed.table_html is not None
    else:
        want_table = explained.include_table and (parsed.table_html is not None)

    parts = [f"<h1>{html.escape(explained.title)}</h1>"]
    for p in explained.paragraphs:
        if p and p.strip():
            parts.append(_format_safe_paragraph_html(p))
    if want_table and parsed.table_html:
        parts.append("<p><b>Подробная таблица показателей:</b></p>")
        parts.append(parsed.table_html)
    if explained.footer:
        parts.append(f"<footer>{html.escape(explained.footer)}</footer>")
    return "".join(parts)


def humanize_telegram_rich_html(
    rich_html: str,
    *,
    env_paths: tuple[Path, ...] = (),
    ai_transport: httpx.BaseTransport | None = None,
) -> str:
    """Analyze outgoing Rich HTML via AI (or built-in plain-Russian fallback) before Telegram send."""
    if not rich_html or not rich_html.strip():
        return rich_html

    env = _read_env_map(env_paths)
    table_mode = env.get("HL_TELEGRAM_TABLE_MODE", "auto")
    parsed = parse_rich_html_report(rich_html)

    cfg = resolve_ai_config(env_paths)
    explained: ExplainedReport | None = None
    if cfg is not None:
        try:
            explained = analyze_report_with_llm(parsed, cfg, transport=ai_transport)
        except Exception:
            explained = None

    if explained is None:
        explained = analyze_report_deterministically(parsed)

    return render_explained_rich_html(explained, parsed, table_mode=table_mode)
