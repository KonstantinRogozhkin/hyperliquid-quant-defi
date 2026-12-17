"""Edge-case contract tests for ``hl_quant.common.num`` / ``hl_quant.common.io``."""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import stat

import numpy as np
import pytest

import hl_quant.common as common_pkg
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int, opt_finite_float

# --------------------------------------------------------------------------- as_float


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1.0),
        (-2.5, -2.5),
        (0, 0.0),
        ("1.5", 1.5),
        (" 2 ", 2.0),
        ("1e3", 1000.0),
        (Decimal("0.25"), 0.25),
        (np.float64(3.5), 3.5),
        (np.int64(7), 7.0),
    ],
)
def test_as_float_accepts_finite_numerics(value: object, expected: float) -> None:
    assert as_float(value) == expected
    assert isinstance(as_float(value), float)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float64("nan"),
        "nan",
        "inf",
        "-Infinity",
        "",
        "abc",
        "1,5",
        [1.0],
        {"v": 1},
        object(),
    ],
)
def test_as_float_rejects_garbage_bool_and_non_finite(value: object) -> None:
    assert as_float(value) == 0.0
    assert as_float(value, 42.0) == 42.0


def test_as_float_default_is_returned_verbatim() -> None:
    sentinel_nan = as_float(None, float("nan"))
    assert sentinel_nan != sentinel_nan  # NaN default passes through unvalidated


def test_as_float_overflow_propagates_like_original_copies() -> None:
    with pytest.raises(OverflowError):
        as_float(10**400)


# --------------------------------------------------------------------------- opt_finite_float


def test_opt_finite_float_contract() -> None:
    assert opt_finite_float(0) == 0.0
    assert opt_finite_float("2.5") == 2.5
    assert opt_finite_float(np.float32(1.5)) == 1.5
    for bad in (None, True, False, np.bool_(True), float("nan"), float("inf"), "x", "", [], {}):
        assert opt_finite_float(bad) is None, bad


# --------------------------------------------------------------------------- as_int


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (5, 5),
        (2.99, 2),
        (-2.99, -2),
        ("3.9", 3),
        ("12", 12),
        (np.int64(4), 4),
        (np.float64(4.7), 4),
    ],
)
def test_as_int_truncates_finite_values(value: object, expected: int) -> None:
    out = as_int(value)
    assert out == expected
    assert type(out) is int


@pytest.mark.parametrize(
    "value",
    [None, True, False, np.bool_(True), float("nan"), float("inf"), "nan", "x", "", [], object()],
)
def test_as_int_rejects_garbage(value: object) -> None:
    assert as_int(value) == 0
    assert as_int(value, 9) == 9


def test_as_int_goes_through_float_precision() -> None:
    assert as_int(2**53 + 1) == 2**53


# --------------------------------------------------------------------------- read_json_safe


def test_read_json_safe_missing_dir_broken_and_non_dict(tmp_path: Path) -> None:
    sentinel: dict[str, int] = {"fallback": 1}
    assert read_json_safe(tmp_path / "missing.json") is None
    assert read_json_safe(tmp_path / "missing.json", sentinel) is sentinel
    assert read_json_safe(tmp_path, sentinel) is sentinel  # directory, not file

    broken = tmp_path / "broken.json"
    broken.write_text('{"a": 1', encoding="utf-8")
    assert read_json_safe(broken) is None
    assert read_json_safe(broken, sentinel) is sentinel

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert read_json_safe(empty, sentinel) is sentinel

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b'{"a": "\xff\xfe"}')
    assert read_json_safe(bad_utf8, sentinel) is sentinel

    for non_dict in ("[1, 2]", "3", '"s"', "null"):
        p = tmp_path / "non_dict.json"
        p.write_text(non_dict, encoding="utf-8")
        assert read_json_safe(p, sentinel) is sentinel, non_dict


def test_read_json_safe_returns_dict_and_accepts_str_path(tmp_path: Path) -> None:
    p = tmp_path / "ok.json"
    p.write_text('{"a": 1, "b": {"c": [1, 2]}}', encoding="utf-8")
    assert read_json_safe(p) == {"a": 1, "b": {"c": [1, 2]}}
    assert read_json_safe(str(p)) == {"a": 1, "b": {"c": [1, 2]}}


# --------------------------------------------------------------------------- write_json_atomic


def test_write_json_atomic_majority_format_and_parent_mkdir(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deeper" / "state.json"
    payload = {"b": 1, "a": Path("/x"), "n": float("nan")}
    write_json_atomic(target, payload)
    text = target.read_text(encoding="utf-8")
    assert text == json.dumps(payload, indent=2, default=str)
    assert not text.endswith("\n")
    assert list(target.parent.iterdir()) == [target]


def test_write_json_atomic_custom_indent_and_strict_default(tmp_path: Path) -> None:
    target = tmp_path / "compact.json"
    write_json_atomic(target, {"a": 1}, indent=None)
    assert target.read_text(encoding="utf-8") == '{"a": 1}'
    with pytest.raises(TypeError):
        write_json_atomic(target, {"a": object()}, json_default=None)
    assert target.read_text(encoding="utf-8") == '{"a": 1}'


def test_write_json_atomic_serialization_failure_leaves_target_untouched(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    write_json_atomic(target, {"version": 1})
    before = target.read_text(encoding="utf-8")

    def _boom(_obj: object) -> object:
        raise RuntimeError("serialization failed")

    with pytest.raises(RuntimeError, match="serialization failed"):
        write_json_atomic(target, {"version": 2, "bad": object()}, json_default=_boom)

    assert target.read_text(encoding="utf-8") == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json"]


def test_write_json_atomic_replace_failure_cleans_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "state.json"
    write_json_atomic(target, {"version": 1})

    def _fail_replace(_src: object, _dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("hl_quant.common.io.os.replace", _fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        write_json_atomic(target, {"version": 2})

    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json"]


def test_write_json_atomic_overwrites_and_respects_umask(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    write_json_atomic(target, {"v": 1})
    write_json_atomic(str(target), {"v": 2})
    assert read_json_safe(target) == {"v": 2}
    if os.name == "posix":
        mode = stat.S_IMODE(target.stat().st_mode)
        umask = os.umask(0)
        os.umask(umask)
        assert mode == (0o666 & ~umask)


# --------------------------------------------------------------------------- package surface


def test_common_package_reexports_and_lazy_config_loader() -> None:
    assert common_pkg.as_float is as_float
    assert common_pkg.as_int is as_int
    assert common_pkg.opt_finite_float is opt_finite_float
    assert common_pkg.read_json_safe is read_json_safe
    assert common_pkg.write_json_atomic is write_json_atomic

    from hl_quant.common import config_loader

    assert common_pkg.load_yaml_config is config_loader.load_yaml_config
    with pytest.raises(AttributeError):
        _ = common_pkg.definitely_not_exported  # type: ignore[attr-defined]


def test_legacy_private_aliases_preserve_identity() -> None:
    from hl_quant import instrument_registry
    from hl_quant.diagnostics import standards
    from hl_quant.domain import instruments

    assert instruments._f is as_float
    assert instruments._opt_f is opt_finite_float
    assert instruments._int_safe is as_int
    assert instrument_registry._atomic_write_json is write_json_atomic
    assert instrument_registry._f is as_float
    assert standards._read_json is read_json_safe


def test_root_module_private_aliases_preserve_identity() -> None:
    from hl_quant import (
        hl_autopilot,
        hl_boros_paper,
        hl_cex_dex_paper,
        hl_hip3_builder_arb,
        hl_micro_alpha_paper,
        hl_spot_perp_arb,
        hl_spot_perp_backtest,
        hl_stat_arb_paper,
        paper_tracker,
    )

    for mod in (
        hl_autopilot,
        hl_boros_paper,
        hl_cex_dex_paper,
        hl_hip3_builder_arb,
        hl_spot_perp_arb,
        hl_stat_arb_paper,
    ):
        assert mod._f is as_float
    assert hl_spot_perp_backtest._f is as_float
    assert hl_boros_paper._opt_f is opt_finite_float
    for mod in (hl_micro_alpha_paper, paper_tracker):
        assert mod._f is as_float
        assert mod._opt_f is opt_finite_float
        # These copies short-circuit plain ``int`` (no float round-trip, no OverflowError),
        # so they intentionally stay local and differ from ``as_int``.
        assert mod._int_safe is not as_int
        assert mod._int_safe(2**53 + 1) == 2**53 + 1
        assert mod._int_safe(10**400) == 10**400
