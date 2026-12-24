"""A failed refresh cannot erase a manual stop or publish an optimistic status."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from hl_quant import hl_circuit_breaker as cb
from hl_quant.common.io import write_json_atomic

T0 = 1_796_000_000_000


def test_transient_read_error_preserves_manual_stop(tmp_path, monkeypatch):
    risk = tmp_path / "hl_testnet_risk/latest.json"
    path = tmp_path / "circuit_breaker.json"
    write_json_atomic(risk, {"drawdown_pct": 12, "kill_switch_drawdown_pct": 10})
    assert cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)["manual_ack_required"]
    before = path.read_bytes()
    write_json_atomic(risk, {"drawdown_pct": 0})
    read = Path.read_text

    def unavailable(self, *args, **kwargs):
        if self == path:
            raise OSError("transient read failure")
        return read(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", unavailable)
        assert cb.is_entries_halted(tmp_path)[0]
        with pytest.raises(OSError):
            cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 1)

    assert path.read_bytes() == before
    assert cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 2)["manual_ack_required"]
    cb.clear_circuit_breaker(tmp_path, now_ms=T0 + 3)
    assert not cb.is_entries_halted(tmp_path, now_ms=T0 + 4)[0]


@pytest.mark.parametrize("text", ["{", "null", "[]", "{}", '{"tripped":0}', '{"tripped":false,"manual_ack_required":true}'])
def test_invalid_latch_requires_explicit_recovery(tmp_path, text):
    path = tmp_path / "circuit_breaker.json"
    path.write_text(text)
    assert cb.is_entries_halted(tmp_path) == (True, "corrupt_circuit_breaker_state")
    with pytest.raises(ValueError):
        cb.evaluate_global_circuit_breaker(tmp_path)
    assert path.read_text() == text
    cb.clear_circuit_breaker(tmp_path)
    assert not cb.is_entries_halted(tmp_path)[0]


def test_concurrent_refreshes_cannot_overwrite_a_new_stop(tmp_path, monkeypatch):
    risk = tmp_path / "hl_testnet_risk/latest.json"
    write_json_atomic(risk, {"drawdown_pct": 12})
    writing, resume, started = Event(), Event(), Event()
    original = cb._write_json_atomic

    def hold_first_write(path, payload):
        if payload["evaluated_at_ms"] == T0:
            writing.set()
            assert resume.wait(5)
        original(path, payload)

    def second_refresh():
        started.set()
        return cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 1)

    monkeypatch.setattr(cb, "_write_json_atomic", hold_first_write)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cb.evaluate_global_circuit_breaker, tmp_path, now_ms=T0)
        assert writing.wait(5)
        write_json_atomic(risk, {"drawdown_pct": 0})
        second = pool.submit(second_refresh)
        assert started.wait(5)
        resume.set()
        assert first.result()["manual_ack_required"]
        assert second.result()["manual_ack_required"]
    assert json.loads((tmp_path / "circuit_breaker.json").read_text())["manual_ack_required"]


def test_low_latency_runner_fails_closed_on_stat_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner

    runner = SimpleNamespace(data_root=tmp_path, _cb_stat_cache=None)
    check = LowLatencyExecutionRunner._check_circuit_breaker
    assert not check(runner, T0)[0]
    original = Path.lstat

    def stat_error(self):
        if self.name == "circuit_breaker.json":
            raise PermissionError
        return original(self)

    monkeypatch.setattr(Path, "lstat", stat_error)
    assert check(runner, T0 + 1) == (True, "corrupt_circuit_breaker_state")
