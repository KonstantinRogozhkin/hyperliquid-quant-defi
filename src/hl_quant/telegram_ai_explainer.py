"""Plain-Russian AI & rule-based explainer for outgoing Telegram Rich HTML reports.

Intercepts technical Hyperliquid quantitative reports before they are sent to Telegram,
distills them (via Gemini / OpenAI / OpenRouter / Anthropic when an API key is configured,
with a zero-dependency plain-Russian fallback) into short, conversational messages with
only the essential takeaway, and strips noisy HTML tables by default.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant.common.dotenv import dotenv_disabled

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
_BPS_RE = re.compile(r"([+\-−]?\d+(?:[.,]\d+)?)\s*(?:б\.п\.|bps\b)", re.IGNORECASE)
_BPS_RANGE_RE = re.compile(
    r"([+\-−]?\d+(?:[.,]\d+)?)(\s*[–/]\s*)([+\-−]?\d+(?:[.,]\d+)?\s*(?:б\.п\.|bps\b))", re.IGNORECASE
)
_WEIRD_USD_RE = re.compile(
    r"(?:\$([+\-−])\s*(\d[\d,]*(?:\.\d+)?[kKmMbB]?))|(?:([+\-−]?\d[\d,]*(?:\.\d+)?)\$)"
)
_TIME_SUFFIX_RE = re.compile(
    r"\s*·\s*(?:\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}(?:\.\d{4})?|\d{1,2}:\d{2})[^·]*$",
    re.IGNORECASE,
)
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{16,}|bot\d+:[A-Za-z0-9_-]{16,})")

_JOB_LABELS_RU: dict[str, str] = {
    "onchain_events": "мониторинг рынка (onchain_events)",
    "spot_perp_paper": "Спот + Фьючерс (spot_perp_paper)",
    "autopilot_allocator": "автопилот портфеля (autopilot_allocator)",
    "autopilot": "автопилот портфеля (autopilot)",
    "metamodel_paper": "виртуальный портфель (metamodel_paper)",
    "cross_dex_paper": "межбиржевой арбитраж (cross_dex_paper)",
    "hip3_paper": "арбитраж HIP-3 (hip3_paper)",
    "testnet_executor": "торговля на Testnet (testnet_executor)",
    "testnet_attribution": "разбор сделок Testnet (testnet_attribution)",
    "stat_arb_paper": "парный арбитраж (stat_arb_paper)",
    "boros_paper": "ставки Boros (boros_paper)",
    "micro_alpha_paper": "сбор фандинга (micro_alpha_paper)",
}

_SYSTEM_PROMPT_RU = (
    "Ты пишешь короткие человеческие уведомления в Telegram для владельца торговой системы Hyperliquid. "
    "Никаких таблиц, канцелярита, длинных лекций и биржевого жаргона — пиши только саму суть простыми словами, "
    "как живой толковый помощник в мессенджере.\n\n"
    "Правила:\n"
    "1. Коротко и по делу: 1–2 небольших абзаца (всего 2–4 коротких предложения). Не объясняй каждый раз, "
    "как устроена стратегия, и не пиши длинные оговорки вроде «бот проверит цену через 15 минут, реальные деньги "
    "не рискуют, никаких действий от вас не требуется».\n"
    "2. Никакого технического шума: НЕ используй коды H2/H4/H5/H6, HWM, CTA, ALO, Markout, Peg, "
    "CROWDED_FUNDING_BASIS, MM PnL: CALM. Переводи базисные пункты (б.п. / bps) в обычные проценты "
    "(100 б.п. = 1%, -22.4 б.п. = -0.22%, -188.1 б.п. = -1.88%).\n"
    "3. Человеческие числа: суммы от $1 пиши без копеек ($100 091, +$29, $49 млн, $17.2 млн), "
    "убирай лишние нули в процентах (6.0% -> 6%, +0.091% -> +0.09%, +6.12% -> +6.1%).\n"
    "4. Без повторов: если сработал одинаковый сигнал сразу по 2–3 монетам (например, близкие ликвидации по BTC и ETH), "
    "объедини их в одно живое предложение. Спокойные и нулевые строки не перечисляй.\n"
    "5. Заголовок (title) — короткий (3–6 слов с одним эмодзи), сразу про суть, БЕЗ даты и времени UTC. "
    "Поле include_table ВСЕГДА false. Поле footer — короткая пометка в 3–4 слова "
    "(«Только наблюдение · без сделок», «Виртуальный счёт · без реальных денег» или «Тестовая сеть · учебные монеты»).\n\n"
    "Верни СТРОГО валидный JSON-объект без обёрток:\n"
    '{"title": "🛰️ Близкие ликвидации: BTC и ETH", '
    '"paragraphs": ["Короткая суть человеческим языком..."], '
    '"include_table": false, '
    '"footer": "Только наблюдение · без сделок"}'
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


def _strip_time_suffix(title: str) -> str:
    cleaned = _TIME_SUFFIX_RE.sub("", title.strip()).strip()
    return cleaned or title.strip()


def _redact_ai_error(text: str, api_key: str = "") -> str:
    out = _SECRET_RE.sub("[REDACTED]", text)
    if api_key and len(api_key) >= 6:
        out = out.replace(api_key, "[REDACTED]")
    return out[:240]


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    n_abs = abs(n) % 100
    n1 = n_abs % 10
    if 11 <= n_abs <= 19:
        return many
    if n1 == 1:
        return one
    if 2 <= n1 <= 4:
        return few
    return many


def _ru_count(n: int, one: str, few: str, many: str) -> str:
    return f"{n} {_ru_plural(n, one, few, many)}"


def _format_pct_value(val: float, *, signed: bool = False) -> str:
    abs_v = abs(val)
    if abs_v < 0.005:
        return "0%"
    prefix = "-" if val < 0 else ("+" if signed and val > 0 else "")
    if abs_v >= 20.0:
        num = f"{math.floor(abs_v + 0.5):.0f}"
    elif abs_v >= 1.0:
        num = f"{abs_v:.1f}".rstrip("0").rstrip(".")
    else:
        num = f"{abs_v:.2f}".rstrip("0").rstrip(".")
    if num in {"0", "-0"}:
        return "0%"
    return f"{prefix}{num}%"


def _human_pct_str(raw: str, *, signed: bool | None = None) -> str:
    s = raw.strip().replace("−", "-").replace(",", ".")
    if s.endswith("%"):
        s = s[:-1].strip()
    had_plus = s.startswith("+")
    try:
        val = float(s)
    except ValueError:
        return raw.strip()
    use_sign = had_plus if signed is None else signed
    return _format_pct_value(val, signed=use_sign)


def _bps_to_pct_str(raw_num: str) -> str:
    cleaned = raw_num.strip().replace("−", "-").replace(",", ".")
    try:
        val = float(cleaned) / 100.0
    except ValueError:
        return raw_num
    abs_v = abs(val)
    if abs_v < 0.005:
        return "0%"
    sign = "-" if val < 0 else ("+" if cleaned.startswith("+") and val > 0 else "")
    if abs_v >= 10.0:
        num = f"{abs_v:.1f}".rstrip("0").rstrip(".")
    else:
        num = f"{abs_v:.2f}".rstrip("0").rstrip(".")
    return f"{sign}{num}%"


def _format_usd_value(val: float, *, signed: bool = False, compact_thousands: bool = False) -> str:
    abs_v = abs(val)
    if abs_v < 0.05:
        return "$0"
    prefix = "-" if val < 0 else ("+" if signed and val > 0 else "")
    if abs_v >= 1_000_000_000.0:
        b = abs_v / 1_000_000_000.0
        num = f"{math.floor(b + 0.5):.0f}" if b >= 20.0 else f"{b:.1f}".rstrip("0").rstrip(".")
        return f"{prefix}${num} млрд"
    if abs_v >= 1_000_000.0:
        m = abs_v / 1_000_000.0
        num = f"{math.floor(m + 0.5):.0f}" if m >= 20.0 else f"{m:.1f}".rstrip("0").rstrip(".")
        return f"{prefix}${num} млн"
    if compact_thousands and abs_v >= 1_000.0:
        k = abs_v / 1_000.0
        num = f"{math.floor(k + 0.5):.0f}" if k >= 20.0 else f"{k:.1f}".rstrip("0").rstrip(".")
        return f"{prefix}${num} тыс."
    if abs_v >= 1.0:
        rounded = math.floor(abs_v + 0.5)
        if rounded == 0:
            return "$0"
        grouped = f"{rounded:,}".replace(",", " ")
        return f"{prefix}${grouped}"
    num = f"{abs_v:.2f}".rstrip("0").rstrip(".")
    return f"{prefix}${num}"


def _human_usd_str(raw: str, *, signed: bool | None = None, compact_thousands: bool = False) -> str:
    s = raw.strip().replace("−", "-")
    # Strip status dots like "🟢 +12.4$"
    s = re.sub(r"^[🟢🔴⚪]+\s*", "", s).strip()
    mult = 1.0
    lower_s = s.lower()
    if lower_s.endswith("b"):
        mult = 1_000_000_000.0
        s = s[:-1]
    elif lower_s.endswith("m"):
        mult = 1_000_000.0
        s = s[:-1]
    elif lower_s.endswith("k"):
        mult = 1_000.0
        s = s[:-1]
    had_plus = "+" in s
    had_minus = "-" in s
    digits = s.replace("$", "").replace("+", "").replace("-", "").replace(",", "").replace(" ", "").strip()
    try:
        val = float(digits) * mult
    except ValueError:
        return raw.strip()
    if had_minus:
        val = -val
    use_sign = had_plus if signed is None else signed
    return _format_usd_value(val, signed=use_sign, compact_thousands=compact_thousands)


def convert_bps_in_text(text: str) -> str:
    """Replace ``X б.п.`` / ``X bps`` with human-readable percentages and fix ``$+28.62`` / ``+14.2$`` USD forms."""
    # "0.5–2 bps": the unit belongs to both ends of the range.
    out = _BPS_RANGE_RE.sub(lambda m: f"{_bps_to_pct_str(m.group(1))}{m.group(2)}{m.group(3)}", text)
    out = _BPS_RE.sub(lambda m: _bps_to_pct_str(m.group(1)), out)

    def _fix_usd(m: re.Match[str]) -> str:
        if m.group(1) and m.group(2):
            raw_tok = f"{m.group(1)}${m.group(2)}"
            return _human_usd_str(raw_tok, compact_thousands=m.group(2).lower().endswith("k"))
        if m.group(3):
            return _human_usd_str(f"${m.group(3)}")
        return m.group(0)

    return _WEIRD_USD_RE.sub(_fix_usd, out)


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
        plain_parts.append("\nДанные из таблицы (не отправляй таблицу, выдели только суть):")
        if headers:
            plain_parts.append(" | ".join(headers))
        for r in rows:
            plain_parts.append(" | ".join(r))
    if footer:
        plain_parts.append(f"\nРежим: {footer}")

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
    # HL_DISABLE_DOTENV (set for the pytest session) skips every ``.env`` file, cwd fallback included.
    candidates = [] if dotenv_disabled() else list(env_paths) + [Path.cwd() / ".env"]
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
    """Ask the configured LLM to summarize the report in concise, everyday Russian without tables."""
    user_prompt = (
        "Перескажи только главную суть этого отчёта простым живым языком без таблиц "
        f"(данные ниже — входной отчёт):\n\n{parsed.plain_text}"
    )

    with make_client(timeout=cfg.timeout_s, transport=transport, retries=0) as client:
        if cfg.provider == "gemini":
            url = f"{cfg.base_url}/models/{cfg.model}:generateContent"
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT_RU}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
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
                "max_tokens": 700,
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
    raw_title = str(data.get("title") or parsed.title).strip() or parsed.title
    title = _strip_time_suffix(raw_title)
    raw_paras = data.get("paragraphs")
    if isinstance(raw_paras, str) and raw_paras.strip():
        paragraphs = [convert_bps_in_text(p.strip()) for p in raw_paras.split("\n\n") if p.strip()]
    elif isinstance(raw_paras, list):
        paragraphs = [convert_bps_in_text(str(p).strip()) for p in raw_paras if str(p).strip()]
    else:
        paragraphs = []
    if not paragraphs:
        raise ValueError("LLM returned empty summary paragraphs")

    footer = str(data.get("footer") or "").strip() or _default_plain_footer(parsed)
    return ExplainedReport(
        title=title,
        paragraphs=paragraphs[:3],
        include_table=False,
        footer=footer,
        source="ai",
    )


# --------------------------------------------------------------------------- Built-in Plain-Russian Analyst


def _default_plain_footer(parsed: ParsedRichReport) -> str:
    low = (parsed.title + " " + parsed.footer).lower()
    if "testnet" in low:
        return "Тестовая сеть · учебные монеты"
    if "логгер" in low or "on-chain event" in low or "карта ликвидаций" in low:
        return "Только наблюдение · без сделок"
    if (
        "бумажн" in low
        or "paper" in low
        or "autopilot" in low
        or "spot+perp" in low
        or "окупаемость" in low
        or "read-only" in low
    ):
        return "Виртуальный счёт · без реальных денег"
    return "Сводка мониторинга Hyperliquid"


def _parse_h2_item(obj_cell: str, metric_cell: str) -> tuple[str, str, str, str]:
    coin = obj_cell.split("(", 1)[0].strip() or obj_cell
    parts = [p.strip() for p in metric_cell.split("·")]
    usd_txt = _human_usd_str(parts[0]) if parts else _human_usd_str(metric_cell)
    raw_dist = parts[1] if len(parts) > 1 else ""
    dist_txt = _human_pct_str(raw_dist) if raw_dist and raw_dist != "—" else ""
    if "Шорт" in obj_cell or "Upside" in obj_cell:
        kind = "short"
    elif "Лонг" in obj_cell or "Downside" in obj_cell:
        kind = "long"
    else:
        kind = "mixed"
    return coin, kind, usd_txt, dist_txt


def _summarize_h2_group(rows: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Group whale liquidation rows into natural human sentences without duplicate templates."""
    shorts: list[tuple[str, str, str]] = []
    longs: list[tuple[str, str, str]] = []
    mixed: list[tuple[str, str, str]] = []
    coins: list[str] = []

    for obj, met in rows:
        coin, kind, usd_txt, dist_txt = _parse_h2_item(obj, met)
        if coin not in coins:
            coins.append(coin)
        if kind == "short":
            shorts.append((coin, usd_txt, dist_txt))
        elif kind == "long":
            longs.append((coin, usd_txt, dist_txt))
        else:
            mixed.append((coin, usd_txt, dist_txt))

    sentences: list[str] = []
    if len(shorts) == 1:
        coin, usd_txt, dist_txt = shorts[0]
        dist_part = f" на **{dist_txt}**" if dist_txt else ""
        sentences.append(
            f"По **{coin}** сверху скопились шорты крупных игроков на **{usd_txt}**: "
            f"если цена подрастёт{dist_part}, их начнёт принудительно выкупать — это работает как магнит вверх и может резко ускорить рост."
        )
    elif len(shorts) >= 2:
        items = ", ".join(
            f"по **{c}** — на **{u}** (при росте на **{d}**)" if d else f"по **{c}** — на **{u}**"
            for c, u, d in shorts
        )
        sentences.append(
            f"У крупных игроков скопились шорты близко к ликвидации: {items}. "
            "Если рынок пойдёт вверх, принудительный выкуп может резко ускорить рост."
        )

    if len(longs) == 1:
        coin, usd_txt, dist_txt = longs[0]
        dist_part = f" на **{dist_txt}**" if dist_txt else ""
        sentences.append(
            f"По **{coin}** у крупных игроков скопились лонги на **{usd_txt}** близко к ликвидации: "
            f"при снижении цены{dist_part} их закроет по рынку, что может усилить падение."
        )
    elif len(longs) >= 2:
        items = ", ".join(
            f"по **{c}** — на **{u}** (при падении на **{d}**)" if d else f"по **{c}** — на **{u}**"
            for c, u, d in longs
        )
        sentences.append(
            f"У крупных игроков накопилось много лонгов близко к ликвидации: {items}. "
            "Если цена пойдёт вниз, их принудительное закрытие может ускорить пролив."
        )

    if mixed:
        items = ", ".join(
            f"**{c}** (**{u}**, около **{d}**)" if d else f"**{c}** (**{u}**)"
            for c, u, d in mixed
        )
        sentences.append(f"Рядом с текущей ценой скопились крупные позиции под ликвидацию: {items}.")

    return coins, sentences


def _summarize_h4_group(rows: list[tuple[str, str]]) -> str:
    items: list[tuple[str, str]] = []
    for obj_cell, metric_cell in rows:
        clean_metric = convert_bps_in_text(metric_cell)
        m_net = re.search(r"Net\s*([+\-−]?\d+(?:\.\d+)?%)", clean_metric, re.IGNORECASE)
        net_txt = m_net.group(1) if m_net else clean_metric
        pool_short = obj_cell.replace(" 30bp", "").replace(" 5bp", "").strip()
        items.append((pool_short, net_txt))
    if len(items) == 1:
        pool, net_txt = items[0]
        return f"В сети HyperEVM цена в пуле **{pool}** разошлась с биржей на **{net_txt}** чистыми после комиссий."
    joined = ", ".join(f"**{p}** (**{n}**)" for p, n in items)
    return f"В пулах HyperEVM заметное расхождение цены с основной биржей: {joined}."


def _summarize_h5_group(rows: list[tuple[str, str]]) -> tuple[list[str], str]:
    coins: list[str] = []
    items: list[str] = []
    for obj_cell, metric_cell in rows:
        coin = obj_cell.split("(", 1)[0].strip() or obj_cell
        if coin not in coins:
            coins.append(coin)
        side = "в лонг" if "LONG" in obj_cell.upper() else "в шорт"
        usd_part = metric_cell.split("(", 1)[0].strip()
        human_usd = _human_usd_str(usd_part, compact_thousands=True)
        items.append(f"**{coin}** {side} (**{human_usd}**)")
    if len(items) == 1:
        return coins, f"Маркетмейкер биржи (HLP) набрал нетипично крупную позицию по {items[0]}."
    return coins, "Маркетмейкер биржи (HLP) набрал крупные позиции: " + ", ".join(items) + "."


def _describe_h6_row(obj_cell: str, metric_cell: str) -> tuple[str, str]:
    coin = obj_cell.split("(", 1)[0].strip() or obj_cell
    # The report prints one unit for both numbers: "Mid–Mark +45.0 · Mark–Orc -12.3 б.п.".
    with_unit = re.sub(r"(Mid[–-]Mark\s*[+\-−]?\d+(?:\.\d+)?)(?=\s*·)", r"\1 б.п.", metric_cell)
    clean_m = convert_bps_in_text(with_unit)
    m_orc = re.search(r"Mark[–-]Orc\s*([+\-−]?\d+(?:\.\d+)?%)", clean_m)
    m_mid = re.search(r"Mid[–-]Mark\s*([+\-−]?\d+(?:\.\d+)?%)", clean_m)
    orc_txt = m_orc.group(1) if m_orc else clean_m
    mid_txt = m_mid.group(1) if m_mid else clean_m
    if "BOOK_STRESS" in obj_cell:
        return (
            coin,
            f"По **{coin}** резко просел стакан — цена сделок оторвалась от расчётной на **{mid_txt}**, в стакане мало ликвидности.",
        )
    if "CROWDED_FUNDING_BASIS" in obj_cell:
        return (
            coin,
            f"Фьючерс **{coin}** ушёл от спотовой цены на **{orc_txt}** из-за сильного перекоса позиций и дорогого фандинга.",
        )
    return (
        coin,
        f"Фьючерс **{coin}** разошёлся со спотовой ценой оракула на **{orc_txt}**.",
    )


def _explain_onchain_event_alpha(parsed: ParsedRichReport) -> ExplainedReport:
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
    active_coins: list[str] = []

    h2_triggered = grouped["H2"][: counts["H2"]]
    if h2_triggered:
        h2_coins, h2_sentences = _summarize_h2_group(h2_triggered)
        for c in h2_coins:
            if c not in active_coins:
                active_coins.append(c)
        findings.extend(h2_sentences)

    h4_triggered = grouped["H4"][: counts["H4"]]
    if h4_triggered:
        findings.append(_summarize_h4_group(h4_triggered))

    h5_triggered = grouped["H5"][: counts["H5"]]
    if h5_triggered:
        h5_coins, h5_sentence = _summarize_h5_group(h5_triggered)
        for c in h5_coins:
            if c not in active_coins:
                active_coins.append(c)
        findings.append(h5_sentence)

    for obj, met in grouped["H6"][: counts["H6"]]:
        c, sentence = _describe_h6_row(obj, met)
        if c not in active_coins:
            active_coins.append(c)
        findings.append(sentence)

    if mm_regime == "TOXIC_INFORMED_FLOW":
        findings.append(
            "Хранилище HLP заметно теряет прибыль последние 15 минут — по рынку идёт сильный поток крупных направленных сделок."
        )
    elif mm_regime == "MECHANICAL_CASCADE_CANDIDATE":
        findings.append(
            "Хранилище HLP резко заработало на быстром движении BTC — похоже на волну принудительных ликвидаций."
        )

    if not findings:
        lead = "На Hyperliquid сейчас всё спокойно — резких перекосов и тревожных сигналов нет."
        if grouped["H2"]:
            _, near_sentences = _summarize_h2_group(grouped["H2"][:1])
            if near_sentences:
                lead += " " + near_sentences[0]
        return ExplainedReport(
            title="🛰️ На рынке спокойно",
            paragraphs=[lead],
            include_table=False,
            footer="Только наблюдение · без сделок",
            source="deterministic",
        )

    only_h2 = bool(h2_triggered) and counts["H4"] == 0 and counts["H5"] == 0 and counts["H6"] == 0 and mm_regime == "CALM"
    if only_h2 and active_coins:
        title = f"🛰️ Близкие ликвидации: {', '.join(active_coins[:3])}"
    elif active_coins:
        title = f"🛰️ Сигнал на рынке: {', '.join(active_coins[:3])}"
    else:
        title = "🛰️ Сигнал на рынке Hyperliquid"

    return ExplainedReport(
        title=title,
        paragraphs=findings[:3],
        include_table=False,
        footer="Только наблюдение · без сделок",
        source="deterministic",
    )


def _explain_paper_tracker(parsed: ParsedRichReport) -> ExplainedReport:
    body = " ".join(parsed.paragraphs)
    eq_m = re.search(r"Бумажный счёт:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    day_m = re.search(r"24ч:\s*([+\-−]?[\d,.]+\$)", body)
    step_m = re.search(r"За шаг:\s*([+\-−]?[\d,.]+\$)", body)
    coins_m = re.search(r"В работе:\s*(\d+)\s*монет\s*на\s*(\$[\d,]+)", body)

    if eq_m:
        eq_txt = _human_usd_str(eq_m.group(1))
        ret_txt = _human_pct_str(eq_m.group(2))
        lead = f"На счёте **{eq_txt}** (**{ret_txt}** со старта)"
        tail_bits: list[str] = []
        if step_m:
            tail_bits.append(f"за шаг **{_human_usd_str(step_m.group(1), signed=True)}**")
        if day_m:
            tail_bits.append(f"за сутки **{_human_usd_str(day_m.group(1), signed=True)}**")
        if tail_bits:
            lead += ", " + ", ".join(tail_bits)
        lead += "."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Обновлён виртуальный портфель."

    paragraphs = [lead]
    if coins_m:
        n_coins = int(coins_m.group(1))
        if n_coins == 0:
            paragraphs.append("Открытых позиций сейчас нет — портфель ждёт сигнала.")
        else:
            dep_txt = _human_usd_str(coins_m.group(2))
            pos_line = f"В работе **{_ru_count(n_coins, 'монета', 'монеты', 'монет')}** на **{dep_txt}**"
            top_items = [
                f"**{r[0]}** ({_human_usd_str(r[3], signed=True)})"
                for r in parsed.rows[:3]
                if len(r) >= 4 and r[0]
            ]
            if top_items:
                suffix = " и др." if len(parsed.rows) > 3 else ""
                pos_line += ": " + ", ".join(top_items) + suffix
            paragraphs.append(pos_line + ".")

    return ExplainedReport(
        title="📈 Виртуальный портфель",
        paragraphs=paragraphs,
        include_table=False,
        footer="Виртуальный счёт · без реальных денег",
        source="deterministic",
    )


def _explain_autopilot(parsed: ParsedRichReport) -> ExplainedReport:
    body = " ".join(parsed.paragraphs)
    net_m = re.search(r"Net HWM:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    lev_m = re.search(r"Lev:\s*([\d.]+x)", body)
    res_m = re.search(r"Reserve:\s*([\d.]+%)", body)

    if net_m:
        eq_txt = _human_usd_str(net_m.group(1))
        ret_txt = _human_pct_str(net_m.group(2))
        lead = f"Чистый баланс автопилота — **{eq_txt}** (**{ret_txt}** со старта)."
    else:
        lead = convert_bps_in_text(body)

    details: list[str] = []
    if lev_m:
        lev_clean = lev_m.group(1).replace(".00x", "x")
        details.append(f"рабочее плечо **{lev_clean}**")
    if res_m:
        details.append(f"в защитном резерве **{_human_pct_str(res_m.group(1))}** капитала")
    if details:
        lead += " Сейчас " + ", ".join(details) + "."

    return ExplainedReport(
        title="🧭 Автопилот портфеля",
        paragraphs=[lead],
        include_table=False,
        footer="Виртуальный счёт · без реальных денег",
        source="deterministic",
    )


def _explain_spot_perp(parsed: ParsedRichReport) -> ExplainedReport:
    body = " ".join(parsed.paragraphs)
    eq_m = re.search(r"Equity:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    apr_m = re.search(r"Blended APR:\s*([+-]?\d+(?:\.\d+)?%)", body)
    slots_m = re.search(r"Slots:\s*(\d+)", body)
    fund_m = re.search(r"Funding\s*(\$[+\-−]?[\d,.]+|[+\-−]?\$?[\d,.]+)", body)

    if eq_m:
        eq_txt = _human_usd_str(eq_m.group(1))
        ret_txt = _human_pct_str(eq_m.group(2))
        lead = f"На счёте **{eq_txt}** (**{ret_txt}** со старта)"
        if apr_m:
            lead += f", текущая доходность около **{_human_pct_str(apr_m.group(1))} годовых**"
        lead += "."
    else:
        lead = convert_bps_in_text(body)

    extra_parts: list[str] = []
    if slots_m:
        n_slots = int(slots_m.group(1))
        if n_slots == 0:
            extra_parts.append("Открытых позиций по монетам сейчас нет")
        else:
            extra_parts.append(f"В работе **{_ru_count(n_slots, 'монета', 'монеты', 'монет')}**")
    if fund_m:
        fund_txt = _human_usd_str(fund_m.group(1), signed=True)
        if extra_parts:
            extra_parts.append(f"на фандинге собрано **{fund_txt}**")
        else:
            extra_parts.append(f"На фандинге собрано **{fund_txt}**")

    paragraphs = [lead]
    if extra_parts:
        paragraphs.append(", ".join(extra_parts) + ".")

    return ExplainedReport(
        title="⚡ Спот + Фьючерс",
        paragraphs=paragraphs,
        include_table=False,
        footer="Виртуальный счёт · без реальных денег",
        source="deterministic",
    )


def _explain_payback_digest(parsed: ParsedRichReport) -> ExplainedReport:
    body = " ".join(parsed.paragraphs)
    ap_m = re.search(r"Автопилот\s*\([^)]+\):\s*(\$[\d,]+(?:\.\d+)?)", body)
    plus_m = re.search(r"плюс\s*([+\-−]?\$[\d,]+(?:\.\d+)?)", body)
    gap_m = re.search(r"до нуля\s*([+\-−]?\$[\d,]+(?:\.\d+)?)", body)
    pace_m = re.search(r"Чистая скорость:\s*([+\-−]?\$[\d,]+(?:\.\d+)?)/день", body)
    hit_m = re.search(r"Окупаемость закрытых пар:\s*(\d+)/(\d+)\s*\((\d+%)\)", body)

    if ap_m:
        eq_txt = _human_usd_str(ap_m.group(1))
        if plus_m:
            delta_clause = f" (в плюсе на **{_human_usd_str(plus_m.group(1), signed=True)}** от старта)"
        elif gap_m:
            delta_clause = f" (до выхода в плюс осталось **{_human_usd_str(gap_m.group(1))}**)"
        else:
            delta_clause = ""
        lead = f"Главный портфель — **{eq_txt}**{delta_clause}"
        if pace_m:
            lead += f", текущий темп **{_human_usd_str(pace_m.group(1), signed=True)} в день**"
        lead += "."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Готова ежедневная сводка по капиталу."

    if hit_m and int(hit_m.group(2)) > 0:
        lead += f" Из закрытых сделок комиссию входа окупили **{hit_m.group(1)} из {hit_m.group(2)} ({hit_m.group(3)})**."

    paragraphs = [lead]
    sleeve_items: list[str] = []
    for r in parsed.rows:
        if len(r) < 3:
            continue
        name, bal, pace = r[0].strip(), r[1].strip(), r[2].strip()
        if "автопилот" in name.lower():
            continue
        bal_h = _human_usd_str(bal)
        pace_h = _human_usd_str(pace, signed=True)
        if bal_h == "$0" and pace_h == "$0":
            continue
        sleeve_items.append(f"**{name}** ({bal_h}, {pace_h}/день)")
        if len(sleeve_items) >= 3:
            break
    if sleeve_items:
        paragraphs.append("По отдельным стратегиям: " + ", ".join(sleeve_items) + ".")

    return ExplainedReport(
        title="💰 Капитал и окупаемость",
        paragraphs=paragraphs,
        include_table=False,
        footer="Ежедневная сводка · виртуальный счёт",
        source="deterministic",
    )


def _explain_dual_leg_paper(parsed: ParsedRichReport, title: str) -> ExplainedReport:
    body = " ".join(parsed.paragraphs)
    dep_m = re.search(r"(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    pairs_m = re.search(r"(?:Активных пар|Пар):\s*(\d+)", body)

    if dep_m:
        eq_txt = _human_usd_str(dep_m.group(1))
        ret_txt = _human_pct_str(dep_m.group(2))
        lead = f"На счёте **{eq_txt}** (**{ret_txt}** со старта)"
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Обновлён портфель арбитража"

    n_pairs = int(pairs_m.group(1)) if pairs_m else len(parsed.rows)
    if n_pairs == 0:
        lead = lead.rstrip(".") + ", активных связок сейчас нет."
        paragraphs = [lead]
    else:
        lead = lead.rstrip(".") + f", в работе **{_ru_count(n_pairs, 'связка', 'связки', 'связок')}**."
        paragraphs = [lead]
        items: list[str] = []
        for r in parsed.rows[:3]:
            if len(r) >= 5:
                coin = r[0].split("(", 1)[0].strip() or r[0]
                apr_txt = _human_pct_str(r[2])
                pnl_txt = _human_usd_str(r[4], signed=True)
                items.append(f"**{coin}** ({apr_txt} годовых, {pnl_txt})")
        if items:
            suffix = " и др." if len(parsed.rows) > 3 else ""
            paragraphs.append("Текущие пары: " + ", ".join(items) + suffix + ".")

    return ExplainedReport(
        title=title,
        paragraphs=paragraphs,
        include_table=False,
        footer="Виртуальный счёт · без реальных денег",
        source="deterministic",
    )


def _explain_sleeve_paper(parsed: ParsedRichReport, title: str, yield_word: str) -> ExplainedReport:
    body = " ".join(parsed.paragraphs)
    eq_m = re.search(r"Equity:\s*(\$[\d,]+(?:\.\d+)?)\s*\(([+-]?\d+(?:\.\d+)?%)\)", body)
    pos_m = re.search(r"Positions:\s*(\d+)", body)
    earn_m = re.search(r"(?:Funding|Settlement)\s*([+\-−]?[\d,.]+\$)", body)
    cost_m = re.search(r"Costs\s*([+\-−]?[\d,.]+\$)", body)

    if eq_m:
        lead = f"На счёте **{_human_usd_str(eq_m.group(1))}** (**{_human_pct_str(eq_m.group(2))}** со старта)"
    else:
        lead = convert_bps_in_text(body).rstrip(".")

    if pos_m:
        n_pos = int(pos_m.group(1))
        if n_pos == 0:
            lead += ", открытых позиций сейчас нет."
        else:
            lead += f", открыто **{_ru_count(n_pos, 'позиция', 'позиции', 'позиций')}**."
    else:
        lead += "."

    paragraphs = [lead]
    if earn_m:
        line = f"На {yield_word} заработано **{_human_usd_str(earn_m.group(1), signed=True)}**"
        if cost_m:
            line += f" (комиссии **{_human_usd_str(cost_m.group(1), signed=True)}**)"
        paragraphs.append(line + ".")

    return ExplainedReport(
        title=title,
        paragraphs=paragraphs,
        include_table=False,
        footer="Виртуальный счёт · без реальных денег",
        source="deterministic",
    )


def _explain_testnet_executor(parsed: ParsedRichReport) -> ExplainedReport:
    body = "\n".join(parsed.paragraphs)
    bal_m = re.search(
        r"Баланс Testnet:\s*(\$[\d,]+(?:\.\d+)?)\s*\(пик\s*(\$[\d,]+(?:\.\d+)?),\s*просадка\s*([\d.]+%)\)",
        body,
    )
    ord_m = re.search(r"отменено\s*(\d+)\s*·\s*выставлено ALO:\s*(\d+)\s*\(на\s*(\$[\d,]+)\)", body)
    has_kill = "Kill-switch" in body

    if bal_m:
        bal_txt = _human_usd_str(bal_m.group(1))
        dd_txt = _human_pct_str(bal_m.group(3), signed=False)
        dd_clause = f" (просадка от пика **{dd_txt}**)" if dd_txt != "0%" else ""
        lead = f"На учебном счёте **{bal_txt}**{dd_clause}."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Выполнен шаг на Testnet."

    if ord_m:
        canc = int(ord_m.group(1))
        placed = int(ord_m.group(2))
        notional = _human_usd_str(ord_m.group(3))
        if placed == 0 and canc == 0:
            lead += " Новых заявок на этом шаге не выставлялось."
        elif placed > 0:
            canc_part = f"снял {canc} старых и " if canc > 0 else ""
            lead += (
                f" За шаг бот {canc_part}выставил "
                f"**{_ru_count(placed, 'лимитный ордер', 'лимитных ордера', 'лимитных ордеров')}** на **{notional}**."
            )
        else:
            lead += f" За шаг снято **{_ru_count(canc, 'старая заявка', 'старые заявки', 'старых заявок')}**."

    notes: list[str] = []
    if has_kill:
        notes.append("⚠️ Сработала защита от риска — бот перешёл на аккуратное сокращение позиций.")
    err_coins = [r[0] for r in parsed.rows if len(r) >= 5 and "err" in r[4].lower() and r[0]]
    if err_coins:
        notes.append(f"Не прошли заявки по **{', '.join(err_coins[:3])}**.")
    elif any("Пропущены" in p or "Блок тонкого стакана" in p for p in parsed.paragraphs[1:]):
        notes.append("Монеты с пустым или слишком тонким стаканом автоматически пропущены.")

    paragraphs = [lead]
    if notes:
        paragraphs.append(" ".join(notes))

    return ExplainedReport(
        title="🛑 Защита на Testnet" if has_kill else "🧪 Торговля на Testnet",
        paragraphs=paragraphs,
        include_table=False,
        footer="Тестовая сеть · учебные монеты",
        source="deterministic",
    )


def _explain_testnet_attribution(parsed: ParsedRichReport) -> ExplainedReport:
    body = "\n".join(parsed.paragraphs)
    pnl_m = re.search(r"Итого PnL:\s*([+\-−]?[\d,.]+\$)\s*\(([^)]+)\)", body)
    maker_m = re.search(r"Maker\s*(\d+%)", body)

    if pnl_m:
        tot_txt = _human_usd_str(pnl_m.group(1), signed=True)
        breakdown = convert_bps_in_text(pnl_m.group(2))
        lead = f"Итог на учебном счёте — **{tot_txt}** ({breakdown})."
        if maker_m:
            lead += f" Лимитными ордерами прошло **{maker_m.group(1)}** объёма."
    else:
        lead = convert_bps_in_text(parsed.paragraphs[0]) if parsed.paragraphs else "Готов разбор сделок на Testnet."

    paragraphs = [lead]
    warns = [convert_bps_in_text(p) for p in parsed.paragraphs[1:] if "Риск" in p]
    if warns:
        paragraphs.append(" ".join(warns))
    elif parsed.rows:
        coin_bits = [
            f"**{r[0]}** ({_human_usd_str(r[2], signed=True)})"
            for r in parsed.rows[:3]
            if len(r) >= 3 and r[0]
        ]
        if coin_bits:
            suffix = " и др." if len(parsed.rows) > 3 else ""
            paragraphs.append("По монетам: " + ", ".join(coin_bits) + suffix + ".")

    return ExplainedReport(
        title="🧾 Итоги сделок на Testnet",
        paragraphs=paragraphs,
        include_table=False,
        footer="Тестовая сеть · учебные монеты",
        source="deterministic",
    )


def _explain_worker_alert(parsed: ParsedRichReport) -> ExplainedReport:
    recovered = "восстановлен" in parsed.title.lower()
    raw_tail = parsed.title.split("hl-worker:", 1)[-1].strip()
    job_slug = re.sub(r"^(?:сбой|восстановлен)\s+", "", raw_tail, flags=re.IGNORECASE).strip() or raw_tail
    human_job = _JOB_LABELS_RU.get(job_slug, job_slug)

    if recovered:
        return ExplainedReport(
            title="🟢 Сбой устранён",
            paragraphs=[f"Фоновая задача **{human_job}** снова работает нормально, делать ничего не нужно."],
            include_table=False,
            footer="Сервер мониторинга",
            source="deterministic",
        )

    err_p = next((p for p in parsed.paragraphs if "Ошибка:" in p), "")
    err_clean = err_p.split("Ошибка:", 1)[-1].strip() if "Ошибка:" in err_p else ""
    err_clause = f": **{err_clean}**" if err_clean else ""
    return ExplainedReport(
        title="🚨 Сбой фоновой задачи",
        paragraphs=[
            f"Задача **{human_job}** завершилась с ошибкой{err_clause}. "
            "Сервер сам повторит запуск по расписанию (повторные уведомления приглушены на час)."
        ],
        include_table=False,
        footer="Сервер мониторинга",
        source="deterministic",
    )


def _explain_mm_session(parsed: ParsedRichReport) -> ExplainedReport:
    kv = {r[0]: r[1] for r in parsed.rows if len(r) >= 2}
    coin_raw = kv.get("Монета / режим", "").split("(", 1)[0].strip()
    fills_raw = kv.get("Сделки / оборот / Maker", "")
    pnl_raw = kv.get("Итог PnL / Markout +5s", "").split("·", 1)[0].strip()

    title = f"📐 Маркет-мейкер ({coin_raw})" if coin_raw else "📐 Сессия маркет-мейкера"
    bits: list[str] = []
    if pnl_raw:
        bits.append(f"результат **{_human_usd_str(pnl_raw, signed=True)}**")
    if fills_raw:
        parts = [p.strip() for p in fills_raw.split("·")]
        if len(parts) >= 2:
            fills_cnt = parts[0].split("(", 1)[0].strip()
            bits.append(f"сделок: **{fills_cnt}** на **{_human_usd_str(parts[1])}**")
    lead = (
        f"Завершена сессия маркет-мейкера{f' по **{coin_raw}**' if coin_raw else ''}: " + ", ".join(bits) + "."
        if bits
        else "Завершена сессия маркет-мейкера на Testnet."
    )
    paragraphs = [lead]
    warn = next((p for p in parsed.paragraphs if "Внимание" in p or "Dead Man" in p), "")
    if warn:
        paragraphs.append("⚠️ Не все заявки подтверждены снятыми — включён авто-таймер отмены ордеров на бирже.")
    return ExplainedReport(
        title=title,
        paragraphs=paragraphs,
        include_table=False,
        footer="Тестовая сеть · учебные монеты",
        source="deterministic",
    )


def analyze_report_deterministically(parsed: ParsedRichReport) -> ExplainedReport:
    """Built-in plain-Russian report translator used when no LLM key is set or LLM is unreachable."""
    t = parsed.title
    if "On-Chain Event Alpha" in t:
        return _explain_onchain_event_alpha(parsed)
    if "📈 Hyperliquid" in t:
        return _explain_paper_tracker(parsed)
    if "Capital Autopilot" in t or "Neutral Autopilot" in t:  # old title kept for reports sent before the rename
        return _explain_autopilot(parsed)
    if "Spot+Perp" in t:
        return _explain_spot_perp(parsed)
    if "Окупаемость и капитал" in t:
        return _explain_payback_digest(parsed)
    if "Cross-DEX Paper" in t:
        return _explain_dual_leg_paper(parsed, "🔀 Межбиржевой арбитраж")
    if "HIP-3 Split-Margin" in t:
        return _explain_dual_leg_paper(parsed, "🏛️ Арбитраж HIP-3")
    if "Pendle Boros Paper" in t:
        return _explain_sleeve_paper(parsed, "🔒 Фиксированные ставки Boros", "ставках")
    if "Micro-Alpha Paper" in t:
        return _explain_sleeve_paper(parsed, "⚡ Сбор фандинга по часам", "выплатах фандинга")
    if "Hyperliquid Testnet" in t:
        return _explain_testnet_executor(parsed)
    if "Атрибуция сделок Testnet" in t:
        return _explain_testnet_attribution(parsed)
    if "hl-worker:" in t:
        return _explain_worker_alert(parsed)
    if "Маркет-мейкер A–S" in t:
        return _explain_mm_session(parsed)

    clean_title = _strip_time_suffix(parsed.title)
    paragraphs = [convert_bps_in_text(p) for p in parsed.paragraphs if p]
    if parsed.rows:
        top = [
            f"**{r[0]}** ({', '.join(convert_bps_in_text(c) for c in r[1:3] if c)})"
            for r in parsed.rows[:3]
            if r and r[0]
        ]
        if top:
            row_summary = "Главное: " + ", ".join(top) + "."
            if len(paragraphs) < 2:
                paragraphs.append(row_summary)
    if not paragraphs:
        paragraphs = ["Обновлены показатели мониторинга Hyperliquid."]

    return ExplainedReport(
        title=clean_title,
        paragraphs=paragraphs[:2],
        include_table=False,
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
    table_mode: str = "never",
) -> str:
    """Render an ``ExplainedReport`` back into valid Telegram ``sendRichMessage`` HTML.

    Tables are suppressed by default (including legacy ``auto`` mode) and are only attached
    when ``table_mode == "always"`` is explicitly requested.
    """
    mode = (table_mode or "never").strip().lower()
    want_table = (mode == "always") and (parsed.table_html is not None)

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
    table_mode = env.get("HL_TELEGRAM_TABLE_MODE", "never")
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
