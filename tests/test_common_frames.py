"""Research inputs retain time and instrument labels across NumPy and pandas."""

import numpy as np
import pandas as pd
import pytest

from hl_quant.common.frames import labelled_ufunc, string_records
from hl_quant.common.num import strict_float


@pytest.mark.parametrize("op", [np.log, np.log1p, np.sqrt, np.sign, np.tanh])
def test_labelled_ufunc_preserves_unsorted_labels_and_missing_observations(op: np.ufunc) -> None:
    times = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")[::-1]
    frame = pd.DataFrame([[0.1, 2.0], [np.nan, 3.0]], columns=["SOL", "BTC"], index=times)
    expected = pd.DataFrame(op(frame.to_numpy()), columns=frame.columns, index=frame.index)
    pd.testing.assert_frame_equal(labelled_ufunc(op, frame), expected)
    pd.testing.assert_series_equal(labelled_ufunc(op, frame["SOL"]), expected["SOL"])


def test_records_keep_raw_numeric_precision() -> None:
    frame = pd.DataFrame([{"alpha": 0.00000012345, "funding": -12.56789}])
    assert string_records(frame) == [{"alpha": 0.00000012345, "funding": -12.56789}]
    assert string_records(frame.iloc[:0]) == []


def test_required_numeric_scalar_rejects_missing_prices_without_filling_zero() -> None:
    assert strict_float(np.float64(1.5)) == 1.5
    assert strict_float("-1.25") == -1.25
    assert np.isnan(strict_float(float("nan")))
    with pytest.raises(TypeError):
        strict_float(None)
    with pytest.raises(ValueError):
        strict_float("no price")
