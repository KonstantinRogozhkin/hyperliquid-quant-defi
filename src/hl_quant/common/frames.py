"""Pandas boundaries for labelled research inputs and JSON record exports."""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
import pandas as pd

_Frame = TypeVar("_Frame", pd.Series, pd.DataFrame)


def labelled_ufunc(op: np.ufunc, frame: _Frame) -> _Frame:
    """Apply one NumPy operation without losing the time index or asset labels."""
    result = op(frame)
    if isinstance(frame, pd.DataFrame) and isinstance(result, pd.DataFrame):
        return result
    if isinstance(frame, pd.Series) and isinstance(result, pd.Series):
        return result
    raise TypeError(f"{op.__name__} did not preserve the pandas container")


def string_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Expose rows as JSON objects whose field names are always strings."""
    return [{str(key): value for key, value in row.items()} for row in frame.to_dict(orient="records")]
