"""Compare finite numeric results from independent CPU runs."""

import json
from pathlib import Path

import numpy as np

CPU_ATOL = json.loads(Path(__file__).with_name("verification.json").read_text())[
    "absoluteTolerance"
]


def compare_numeric(actual, expected, name, shape=None):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.dtype.kind not in "fiu" or expected.dtype.kind not in "fiu":
        raise ValueError(f"{name}: expected numeric values")
    if actual.shape != expected.shape or (shape is not None and actual.shape != shape):
        raise ValueError(f"{name}: numeric dimensions differ")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: non-finite numeric values")
    error = float(
        np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
    )
    if error > CPU_ATOL:
        raise ValueError(
            f"{name}: maximum absolute error {error:g} exceeds {CPU_ATOL:g}"
        )
    return error
