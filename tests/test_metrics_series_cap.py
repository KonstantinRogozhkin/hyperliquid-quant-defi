"""Per-family cardinality cap of the Prometheus exporter."""

from __future__ import annotations

import pytest

from hl_quant.telemetry.core import MAX_SERIES_PER_FAMILY, _PromBuilder


def test_series_past_the_cap_are_dropped_and_counted() -> None:
    b = _PromBuilder(max_series_per_family=3)
    for i in range(5):
        b.emit("hl_x_coin_usd", i, labels={"coin": f"C{i}"})
    b.emit_histogram("hl_y_ms", [1.0, 2.0], (1.0,), labels={"coin": "A"})
    text = b.render()
    assert text.count("hl_x_coin_usd{") == 3
    assert 'hl_metrics_series_dropped_total{family="hl_x_coin_usd"} 2' in text
    assert 'family="hl_y_ms"' not in text


def test_nothing_extra_is_rendered_below_the_cap() -> None:
    b = _PromBuilder()
    b.emit("hl_a", 1.0, labels={"coin": "BTC"})
    assert "hl_metrics_series_dropped_total" not in b.render()
    assert b.max_series_per_family == MAX_SERIES_PER_FAMILY


@pytest.mark.parametrize(("raw", "cap"), [("50", 50), ("bad", MAX_SERIES_PER_FAMILY), ("0", 1), ("", MAX_SERIES_PER_FAMILY)])
def test_cap_reads_the_env(monkeypatch: pytest.MonkeyPatch, raw: str, cap: int) -> None:
    monkeypatch.setenv("HL_METRICS_MAX_SERIES_PER_FAMILY", raw)
    assert _PromBuilder().max_series_per_family == cap
