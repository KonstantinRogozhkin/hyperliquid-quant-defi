"""Panel builders of the Grafana dashboard (``scripts/ops/build_grafana_dashboard.py``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

DS = {"type": "prometheus", "uid": "${datasource}"}


def target(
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


def stat(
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
        "targets": [target("A", expr, instant=True)],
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


def row(pid: int, title: str, y: int) -> dict[str, Any]:
    return {
        "id": pid,
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
    }


def timeseries(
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


def bargauge(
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


def override(field_name: str, props: list[dict[str, Any]]) -> dict[str, Any]:
    return {"matcher": {"id": "byName", "options": field_name}, "properties": props}


def guard_row(next_id: Callable[[], int], y: int) -> list[dict[str, Any]]:
    """Circuit breaker of the fund and of the desk, and ``/metrics`` sections that failed to build."""
    halted = [{"type": "value", "options": {"0": {"text": "OK", "color": "green"}, "1": {"text": "СТОП", "color": "red"}}}]
    panels = [row(next_id(), "14. Стоп-кран и сборка метрик", y)]
    for col, (title, metric, mappings, description) in enumerate(
        (
            ("Стоп-кран: фонд", "hl_fund_circuit_breaker_tripped", halted, "Стоп-кран запрещает фонду и его книгам открывать и увеличивать позиции (алерт HLFundCircuitBreakerTripped)."),
            ("Стоп-кран: общий", "hl_global_circuit_breaker_tripped", halted, "Общий стоп-кран вместе с Testnet. Если рядом у фонда OK, остановлен только Testnet."),
            ("Ошибки сборки метрик", "hl_metrics_render_errors", None, "Сколько разделов /api/v1/metrics не собралось. Пока их больше нуля, алерты doctor и инвариантов могут молчать."),
        )
    ):
        panels.append(
            stat(
                next_id(),
                title,
                metric,
                col * 8,
                y + 1,
                8,
                decimals=0,
                description=description,
                mappings=mappings,
                thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
                color_mode="background",
            )
        )
    return panels
