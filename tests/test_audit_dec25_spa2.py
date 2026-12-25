"""Regression tests for the 25 December audit: the spreads API filters and texts that quote running rules."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import live_desk as ld
from hl_quant.api.app import create_app
from hl_quant.api.live_service_base import VENUE_LABELS
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig
from hl_quant.scheduling import commands
from scripts.analytics import run_hl_cross_dex_paper_tick as cross_dex_cli

ROOT = Path(__file__).resolve().parents[1]
CROSS_DEX_PAGE = ROOT / "docs" / "wiki" / "Hyperliquid-Paper-Tracker-and-Cross-DEX.md"
RULES_START, RULES_END = "<!-- cross-dex-rules:start -->\n", "<!-- cross-dex-rules:end -->"


def _default_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)


def _cross_dex_rules(cmd: list[str]) -> str:
    """The rules table of the wiki page: the scheduler's command over the script defaults."""
    cfg = CrossDexPaperConfig()
    params = inspect.signature(cross_dex_cli.main).parameters

    def flag(name: str) -> float:
        option = "--" + name.replace("_", "-")
        return float(cmd[cmd.index(option) + 1]) if option in cmd else float(params[name].default.default)

    dexes = ["lighter", "extended", *(d for d in ("aster", "variational", "grvt", "paradex", "dydx") if f"--enable-{d}" in cmd)]
    leg = f"{flag('slot_notional_usd'):,.0f}".replace(",", " ")
    rows = [
        ("Встречные биржи", ", ".join(VENUE_LABELS[d] for d in dexes)),
        ("Вход: спред", f"от {flag('entry_apr_pct'):g}% APR, {flag('min_persistence_ticks'):g} тика подряд"),
        ("Вход: окупаемость", f"до {cfg.streak_relaxed_max_breakeven_hours:g} ч"),
        (
            "Пробный вход без подтверждения",
            f"спред от {flag('entry_apr_pct') * cfg.soft_persistence_hurdle_mult:g}% APR, "
            f"окупаемость до {cfg.max_breakeven_hours_maker:g} ч, {cfg.soft_persistence_starter_scale * 100:g}% размера",
        ),
        ("Вход: проскальзывание L2", f"до {flag('max_l2_slip_bps'):g} б.п."),
        ("Размер", f"до {flag('max_slots'):g} пар по {leg} USD на ногу"),
        ("Выход сразу", f"спред {flag('emergency_flip_apr_pct'):g}% APR и ниже"),
        (
            f"Выход после {flag('hard_flip_confirm_ticks'):g} тиков",
            f"спред {flag('hard_flip_apr_pct'):g}% APR и ниже",
        ),
        (
            f"Выход после {cfg.sustained_negative_confirm_ticks} тиков",
            f"спред {cfg.sustained_negative_apr_pct:g}% APR и ниже, пара открыта {cfg.sustained_negative_min_hold_hours:g} ч и дольше",
        ),
        (
            "Мягкий выход по среднему спреду",
            f"не раньше {flag('min_hold_hours_before_soft_exit'):g} ч и {flag('min_payback_hold_mult'):g} срока окупаемости",
        ),
    ]
    return "| Правило | Значение |\n|---|---|\n" + "".join(f"| {name} | {value} |\n" for name, value in rows)


def test_wiki_quotes_the_cross_dex_rules_the_scheduler_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _default_env(monkeypatch)
    expected = _cross_dex_rules(commands.build_carry_sleeve_cmd("cross_dex_paper", ROOT, tmp_path))
    compose = (ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8")
    assert "HL_ENABLE_SOFT_PERSISTENCE_ENTRY:-true" in compose  # the trial entry of the table
    page = CROSS_DEX_PAGE.read_text(encoding="utf-8")
    assert RULES_START in page, f"add the rules table to {CROSS_DEX_PAGE.name}:\n{expected}"
    actual = page.split(RULES_START, 1)[1].split(RULES_END, 1)[0]
    assert actual == expected, f"replace the rules table in {CROSS_DEX_PAGE.name} with:\n{expected}"


def test_job_descriptions_do_not_quote_retired_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.scheduler import build_job_specs

    _default_env(monkeypatch)
    for hourly in ("false", "true"):
        monkeypatch.setenv("HL_AUTOPILOT_HOURLY", hourly)
        text = {job.name: job.description for job in build_job_specs()}
        assert "CTA" not in text["autopilot_allocator"]  # not among the sleeves the fund may hold
        assert "HLP" not in text["spot_perp_paper"]  # HL_SPOT_PERP_HLP_RESERVE_SHARE is 0
        assert "OKX" not in text["cex_dex_paper"]  # nine exchanges, not these three


def _quote(venue: str, coin: str, apr: float) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=coin,
        mark_px=100.0,
        funding_apr_pct=apr,
        funding_rate_h=apr / 100.0 / 8760.0,
        day_vol_usd=9e6,
        oi_usd=5e6,
        spread_bps=1.0,
    )


def test_spreads_are_filtered_before_the_row_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The all-venues scan answered "no pairs" for BTC: the 500-row limit was applied first, the filters after it."""
    coins = {f"ALT{i}": 300.0 + i for i in range(10)} | {"BTC": 25.0}
    quotes: dict[str, dict[str, Any]] = {
        "hyperliquid": {c: _quote("hyperliquid", c, 0.0) for c in coins},
        "okx": {c: _quote("okx", c, apr) for c, apr in coins.items()},
        "aster": {"BTC": _quote("aster", "BTC", 60.0)},
    }
    monkeypatch.setattr(ld.LiveDeskService, "_venue_fetchers", lambda _self: {v: (lambda _c, v=v: quotes[v]) for v in quotes})
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
    svc = ld.LiveDeskService(http_client=httpx.Client(transport=transport))

    def pairs(**kw: Any) -> tuple[list[tuple[str, str]], int]:
        res = svc.get_live_arb_spreads(include_cross_venue=True, limit=3, **kw)
        return [(r["coin"], r["venue"]) for r in res["rows"]], res["total_candidates"]

    try:
        assert "BTC" not in {coin for coin, _ in pairs()[0]}
        assert pairs(coin="btc") == ([("BTC", "aster"), ("BTC", "okx:aster"), ("BTC", "okx")], 3)
        assert pairs(coin="btc", min_spread_apr_pct=30.0) == ([("BTC", "aster"), ("BTC", "okx:aster")], 2)
        assert pairs(venue="aster") == ([("BTC", "aster"), ("BTC", "okx:aster")], 2)
        # The background refresh and other readers keep the whole list
        assert pairs()[1] == 13
        api = TestClient(create_app(data_root=tmp_path, live_service=svc))
        query = "include_cross_venue=true&limit=3&coin=btc&venue=okx&min_spread_apr_pct=30"
        assert [r["venue"] for r in api.get(f"/api/v1/live/arb-spreads?{query}").json()["rows"]] == ["okx:aster"]
    finally:
        svc.close()


def test_docs_name_no_fixed_number_of_spread_venues() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\b8[- ]Venue", readme, re.IGNORECASE)
    assert "Production runs all" not in readme  # HL_USE_XS_META_COMBINER folds several jobs into one
